/*
 * LATM/LOAS to raw AAC bitstream filter
 * Copyright (c) 2026 Resolume
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Extract raw AAC payloads from LATM (AudioSyncStream/LOAS) packets as
 * found in DVB transport streams, and export the in-band
 * AudioSpecificConfig as extradata, so the stream can be muxed into
 * MP4/MOV-style containers without re-encoding.
 *
 * Handles the DVB broadcast profile of LATM: audioMuxVersionA == 0,
 * one program, one layer, no subframes.
 */

#include "libavutil/mem.h"
#include "libavcodec/defs.h"
#include "libavcodec/bsf.h"
#include "libavcodec/bsf_internal.h"
#include "libavcodec/get_bits.h"
#include "libavcodec/put_bits.h"
#include "libavcodec/mpeg4audio.h"

#define LOAS_SYNC_WORD 0x2b7

#define MAX_ASC_SIZE 64

static const int mpeg4audio_sample_rates[16] = {
    96000, 88200, 64000, 48000, 44100, 32000,
    24000, 22050, 16000, 12000, 11025, 8000, 7350
};

typedef struct ASCInfo {
    int object_type;
    int sampling_index;
    int sample_rate;
    int chan_config;
    int frame_length_flag;
    // AAC-LC with a trivial GASpecificConfig, eligible for rewriting
    // into an explicitly signalled HE-AAC config
    int upgradable;
} ASCInfo;

typedef struct LATM2AACContext {
    int have_config;
    int frame_length_type;
    int frame_length;
    uint8_t asc[MAX_ASC_SIZE];
    int asc_size;
    int extradata_sent;
} LATM2AACContext;

static uint32_t latm_get_value(GetBitContext *gb)
{
    int length = get_bits(gb, 2);

    return get_bits_long(gb, (length + 1) * 8);
}

static int latm_get_object_type(GetBitContext *gb)
{
    int object_type = get_bits(gb, 5);
    if (object_type == AOT_ESCAPE)
        object_type = 32 + get_bits(gb, 6);
    return object_type;
}

/**
 * Parse an inline AudioSpecificConfig just far enough to find its end.
 * Unlike ff_mpeg4audio_get_config_gb() this consumes the complete
 * GASpecificConfig, which is required to keep bitstream sync with the
 * remainder of the StreamMuxConfig.
 */
static int parse_audio_specific_config(AVBSFContext *ctx, GetBitContext *gb,
                                       ASCInfo *info)
{
    int object_type, sampling_index, chan_config;
    int explicit_sbr = 0;

    object_type = latm_get_object_type(gb);
    sampling_index = get_bits(gb, 4);
    if (sampling_index == 0xf)
        skip_bits(gb, 24);
    chan_config = get_bits(gb, 4);

    info->object_type    = object_type;
    info->sampling_index = sampling_index;
    info->sample_rate    = sampling_index < 0xf ?
                           mpeg4audio_sample_rates[sampling_index] : 0;
    info->chan_config    = chan_config;

    if (object_type == AOT_SBR || object_type == AOT_PS) {
        // explicit SBR/PS signalling: extension sample rate, then the
        // actual object type
        explicit_sbr = 1;
        sampling_index = get_bits(gb, 4);
        if (sampling_index == 0xf)
            skip_bits(gb, 24);
        object_type = latm_get_object_type(gb);
        if (object_type == AOT_ER_BSAC)
            skip_bits(gb, 4);
    }

    switch (object_type) {
    case AOT_AAC_MAIN:
    case AOT_AAC_LC:
    case AOT_AAC_SSR:
    case AOT_AAC_LTP:
    case AOT_AAC_SCALABLE:
    case AOT_TWINVQ:
    case AOT_ER_AAC_LC:
    case AOT_ER_AAC_LTP:
    case AOT_ER_AAC_SCALABLE:
    case AOT_ER_TWINVQ:
    case AOT_ER_BSAC:
    case AOT_ER_AAC_LD:
        // GASpecificConfig
        info->frame_length_flag = get_bits1(gb);
        if (get_bits1(gb)) {                // dependsOnCoreCoder
            skip_bits(gb, 14);              // coreCoderDelay
        } else if (object_type == AOT_AAC_LC && !explicit_sbr && chan_config)
            info->upgradable = 1;
        {
            int extension_flag = get_bits1(gb);

            if (!chan_config) {
                avpriv_report_missing_feature(ctx, "PCE-based channel configuration in LATM");
                return AVERROR_PATCHWELCOME;
            }
            if (object_type == AOT_AAC_SCALABLE ||
                object_type == AOT_ER_AAC_SCALABLE)
                skip_bits(gb, 3);           // layerNr
            if (extension_flag) {
                info->upgradable = 0;
                if (object_type == AOT_ER_BSAC)
                    skip_bits(gb, 16);      // numOfSubFrame + layer_length
                if (object_type == AOT_ER_AAC_LC ||
                    object_type == AOT_ER_AAC_LTP ||
                    object_type == AOT_ER_AAC_SCALABLE ||
                    object_type == AOT_ER_AAC_LD)
                    skip_bits(gb, 3);       // resilience flags
                skip_bits(gb, 1);           // extensionFlag3
            }
        }
        break;
    default:
        avpriv_report_missing_feature(ctx, "LATM audio object type %d", object_type);
        return AVERROR_PATCHWELCOME;
    }

    if (get_bits_left(gb) < 0)
        return AVERROR_INVALIDDATA;

    return 0;
}

/**
 * Copy nbits bits starting at bit position start_bit of gb's buffer into
 * dst, MSB first, zero-padding the final byte.
 */
static void copy_bits(uint8_t *dst, GetBitContext *gb, int start_bit, int nbits)
{
    GetBitContext gbc = *gb;
    int nbytes = (nbits + 7) >> 3;

    skip_bits_long(&gbc, start_bit - get_bits_count(&gbc));
    for (int i = 0; i < nbytes; i++) {
        int n = FFMIN(nbits - 8 * i, 8);
        dst[i] = get_bits(&gbc, n) << (8 - n);
    }
}

/**
 * Detect SBR/PS that is only implicitly signalled in the LATM config,
 * using the stream parameters the caller obtained by probing (the LATM
 * decoder reports AV_PROFILE_AAC_HE* and the SBR output sample rate).
 * Returns the extension sampling frequency index, or -1 when no
 * (rewritable) implicit SBR was detected.
 */
static int detect_implicit_sbr(AVBSFContext *ctx, const ASCInfo *info, int *ps)
{
    int ext_rate;

    *ps = 0;
    if (!info->upgradable || !info->sample_rate ||
        info->sample_rate > 24000)
        return -1;

    if (ctx->par_in->profile == AV_PROFILE_AAC_HE_V2)
        *ps = 1;
    else if (ctx->par_in->profile != AV_PROFILE_AAC_HE &&
             ctx->par_in->sample_rate != 2 * info->sample_rate)
        return -1;

    ext_rate = 2 * info->sample_rate;
    for (int i = 0; i < 13; i++)
        if (mpeg4audio_sample_rates[i] == ext_rate)
            return i;
    return -1;
}

static int build_explicit_asc(uint8_t *asc, const ASCInfo *info,
                              int ext_sampling_index, int ps)
{
    PutBitContext pb;

    init_put_bits(&pb, asc, MAX_ASC_SIZE);
    put_bits(&pb, 5, ps ? AOT_PS : AOT_SBR);
    put_bits(&pb, 4, info->sampling_index);
    put_bits(&pb, 4, info->chan_config);
    put_bits(&pb, 4, ext_sampling_index);
    put_bits(&pb, 5, AOT_AAC_LC);
    put_bits(&pb, 1, info->frame_length_flag);
    put_bits(&pb, 2, 0);        // dependsOnCoreCoder, extensionFlag
    flush_put_bits(&pb);

    return put_bytes_output(&pb);
}

static int read_stream_mux_config(AVBSFContext *ctx, GetBitContext *gb)
{
    LATM2AACContext *s = ctx->priv_data;
    int audio_mux_version = get_bits1(gb);
    int audio_mux_version_A = 0;
    int asc_start, asc_bits, asc_size, ret;
    ASCInfo info = { 0 };
    uint8_t asc[MAX_ASC_SIZE];

    if (audio_mux_version)
        audio_mux_version_A = get_bits1(gb);
    if (audio_mux_version_A) {
        avpriv_report_missing_feature(ctx, "LATM audioMuxVersionA");
        return AVERROR_PATCHWELCOME;
    }

    if (audio_mux_version)
        latm_get_value(gb);                 // taraBufferFullness

    skip_bits(gb, 1);                       // allStreamsSameTimeFraming
    if (get_bits(gb, 6)) {                  // numSubFrames
        avpriv_report_missing_feature(ctx, "LATM subframes");
        return AVERROR_PATCHWELCOME;
    }
    if (get_bits(gb, 4)) {                  // numProgram
        avpriv_report_missing_feature(ctx, "Multiple programs");
        return AVERROR_PATCHWELCOME;
    }
    if (get_bits(gb, 3)) {                  // numLayer
        avpriv_report_missing_feature(ctx, "Multiple layers");
        return AVERROR_PATCHWELCOME;
    }

    asc_start = get_bits_count(gb);
    if (!audio_mux_version) {
        ret = parse_audio_specific_config(ctx, gb, &info);
        if (ret < 0)
            return ret;
        asc_bits = get_bits_count(gb) - asc_start;
    } else {
        GetBitContext gbc;

        asc_bits = latm_get_value(gb);
        asc_start = get_bits_count(gb);
        if (asc_bits > get_bits_left(gb))
            return AVERROR_INVALIDDATA;
        // the explicit length keeps us in sync even if the ASC itself
        // is not understood; then just keep the config verbatim
        gbc = *gb;
        if (parse_audio_specific_config(ctx, &gbc, &info) < 0)
            info = (ASCInfo){ 0 };
        skip_bits_long(gb, asc_bits);
    }

    asc_size = (asc_bits + 7) >> 3;
    if (asc_size <= 0 || asc_size > MAX_ASC_SIZE)
        return AVERROR_INVALIDDATA;
    copy_bits(asc, gb, asc_start, asc_bits);

    // Broadcast LATM signals HE-AAC implicitly: the config just says
    // AAC-LC at the core sample rate and decoders are expected to sniff
    // the SBR extension from the payload. Several decoders (notably
    // Apple AudioToolbox, used by Safari) do not, and would decode only
    // the low band at half rate. Since we know from probing whether SBR
    // is present, rewrite the config with explicit hierarchical
    // signalling. The AAC payload itself is never touched.
    {
        int ps, ext_sampling_index = detect_implicit_sbr(ctx, &info, &ps);

        if (ext_sampling_index >= 0) {
            asc_size = build_explicit_asc(asc, &info, ext_sampling_index, ps);
            av_log(ctx, AV_LOG_VERBOSE,
                   "rewriting implicit %s signalling as explicit\n",
                   ps ? "HE-AACv2" : "HE-AAC");
        }
    }

    if (!s->have_config || asc_size != s->asc_size ||
        memcmp(asc, s->asc, asc_size)) {
        memcpy(s->asc, asc, asc_size);
        s->asc_size = asc_size;
        s->extradata_sent = 0;
    }

    s->frame_length_type = get_bits(gb, 3);
    switch (s->frame_length_type) {
    case 0:
        skip_bits(gb, 8);                   // latmBufferFullness
        break;
    case 1:
        s->frame_length = get_bits(gb, 9);
        break;
    default:
        // CELP/HVXC payloads cannot be repacketized to raw AAC
        avpriv_report_missing_feature(ctx, "LATM frameLengthType %d",
                                      s->frame_length_type);
        return AVERROR_PATCHWELCOME;
    }

    if (get_bits1(gb)) {                    // otherDataPresent
        if (audio_mux_version) {
            latm_get_value(gb);             // otherDataLenBits
        } else {
            int esc;
            do {
                if (get_bits_left(gb) < 9)
                    return AVERROR_INVALIDDATA;
                esc = get_bits1(gb);
                skip_bits(gb, 8);
            } while (esc);
        }
    }

    if (get_bits1(gb))                      // crcCheckPresent
        skip_bits(gb, 8);                   // configCRC

    if (get_bits_left(gb) < 0)
        return AVERROR_INVALIDDATA;

    s->have_config = 1;

    return 0;
}

static int read_payload_length_info(AVBSFContext *ctx, GetBitContext *gb)
{
    LATM2AACContext *s = ctx->priv_data;

    if (s->frame_length_type == 0) {
        int mux_slot_length = 0, tmp;
        do {
            if (get_bits_left(gb) < 8)
                return AVERROR_INVALIDDATA;
            tmp = get_bits(gb, 8);
            mux_slot_length += tmp;
        } while (tmp == 255);
        return mux_slot_length;
    } else { // frame_length_type == 1, checked in read_stream_mux_config()
        return s->frame_length;
    }
}

static int latm2aac_filter(AVBSFContext *ctx, AVPacket *pkt)
{
    LATM2AACContext *s = ctx->priv_data;
    GetBitContext gb;
    AVBufferRef *buf;
    int muxlength, payload_bytes, ret;

    ret = ff_bsf_get_packet_ref(ctx, pkt);
    if (ret < 0)
        return ret;

    ret = init_get_bits8(&gb, pkt->data, pkt->size);
    if (ret < 0)
        goto fail;

    ret = AVERROR_INVALIDDATA;
    if (get_bits(&gb, 11) != LOAS_SYNC_WORD) {
        av_log(ctx, AV_LOG_ERROR, "no LOAS sync word\n");
        goto fail;
    }

    muxlength = get_bits(&gb, 13) + 3;
    if (muxlength > pkt->size)
        goto fail;

    // AudioMuxElement(muxConfigPresent == 1)
    if (!get_bits1(&gb)) {                  // useSameStreamMux
        ret = read_stream_mux_config(ctx, &gb);
        if (ret < 0)
            goto fail;
    } else if (!s->have_config) {
        // joined mid-stream before the first StreamMuxConfig: drop
        av_packet_unref(pkt);
        return AVERROR(EAGAIN);
    }

    payload_bytes = read_payload_length_info(ctx, &gb);
    if (payload_bytes < 0) {
        ret = payload_bytes;
        goto fail;
    }
    ret = AVERROR_INVALIDDATA;
    if (payload_bytes == 0 || payload_bytes * 8LL > get_bits_left(&gb))
        goto fail;

    // the payload is usually not byte aligned within the AudioMuxElement,
    // so it has to be copied bit by bit into a fresh buffer
    buf = av_buffer_alloc(payload_bytes + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!buf) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    copy_bits(buf->data, &gb, get_bits_count(&gb), payload_bytes * 8);
    memset(buf->data + payload_bytes, 0, AV_INPUT_BUFFER_PADDING_SIZE);

    av_buffer_unref(&pkt->buf);
    pkt->buf  = buf;
    pkt->data = buf->data;
    pkt->size = payload_bytes;

    if (!s->extradata_sent) {
        uint8_t *extradata = av_packet_new_side_data(pkt, AV_PKT_DATA_NEW_EXTRADATA,
                                                     s->asc_size);
        if (!extradata) {
            ret = AVERROR(ENOMEM);
            goto fail;
        }
        memcpy(extradata, s->asc, s->asc_size);
        s->extradata_sent = 1;
    }

    return 0;

fail:
    av_packet_unref(pkt);
    return ret;
}

static av_cold int latm2aac_init(AVBSFContext *ctx)
{
    LATM2AACContext *s = ctx->priv_data;

    ctx->par_out->codec_id  = AV_CODEC_ID_AAC;
    ctx->par_out->codec_tag = 0;

    // When the caller probed the stream, the LATM decoder has already
    // exported the in-band AudioSpecificConfig as extradata. Rewrite it
    // here so muxers see the final config before writing their header
    // (mov/mp4 ignore extradata updates via packet side data once
    // extradata is present).
    if (ctx->par_in->extradata_size) {
        GetBitContext gb;
        ASCInfo info = { 0 };
        int ps, ext_sampling_index;
        int ret = init_get_bits8(&gb, ctx->par_in->extradata,
                                 ctx->par_in->extradata_size);
        if (ret < 0)
            return ret;

        if (ctx->par_in->extradata_size <= MAX_ASC_SIZE &&
            parse_audio_specific_config(ctx, &gb, &info) >= 0 &&
            (ext_sampling_index = detect_implicit_sbr(ctx, &info, &ps)) >= 0) {
            s->asc_size = build_explicit_asc(s->asc, &info,
                                             ext_sampling_index, ps);
            av_log(ctx, AV_LOG_VERBOSE,
                   "rewriting implicit %s signalling as explicit\n",
                   ps ? "HE-AACv2" : "HE-AAC");

            av_freep(&ctx->par_out->extradata);
            ctx->par_out->extradata = av_mallocz(s->asc_size +
                                                 AV_INPUT_BUFFER_PADDING_SIZE);
            if (!ctx->par_out->extradata) {
                ctx->par_out->extradata_size = 0;
                return AVERROR(ENOMEM);
            }
            memcpy(ctx->par_out->extradata, s->asc, s->asc_size);
            ctx->par_out->extradata_size = s->asc_size;
        } else if (ctx->par_in->extradata_size <= MAX_ASC_SIZE) {
            memcpy(s->asc, ctx->par_in->extradata,
                   ctx->par_in->extradata_size);
            s->asc_size = ctx->par_in->extradata_size;
        } else {
            return 0;
        }
        s->extradata_sent = 1;
    }

    return 0;
}

const FFBitStreamFilter ff_latm2aac_bsf = {
    .p.name         = "latm2aac",
    .p.codec_ids    = (const enum AVCodecID []){ AV_CODEC_ID_AAC_LATM, AV_CODEC_ID_NONE },
    .priv_data_size = sizeof(LATM2AACContext),
    .init           = latm2aac_init,
    .filter         = latm2aac_filter,
};
