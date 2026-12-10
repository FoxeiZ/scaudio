#include <aaudio/AAudio.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_CHANNELS 2
#define RING_SAFETY_MARGIN 4U
#define SC_PERF_NONE 0
#define SC_PERF_POWER_SAVING 1
#define SC_PERF_LOW_LATENCY 2

typedef struct {
    int64_t frames_read;
    int64_t frames_written;
    int64_t timestamp_frame;
    int64_t timestamp_ns;
    uint64_t ring_write_pos;
    uint64_t ring_read_pos;
    uint64_t underrun_frames;
    int32_t xrun_count;
    int32_t actual_sample_rate;
    int32_t actual_channels;
    int32_t frames_per_burst;
    int32_t sharing_mode;
    int32_t last_error;
} ScAudioStats;

typedef struct {
    AAudioStream *stream;
    int32_t req_sample_rate;
    int32_t actual_sample_rate;
    int32_t channels;
    int32_t frames_per_burst;
    int32_t sharing_mode;
    double base_ratio;
    float *ring;
    uint32_t ring_cap_frames;
    uint32_t ring_mask;
    _Atomic uint64_t write_pos;
    _Atomic uint64_t read_pos;
    _Atomic uint64_t flush_target_pos;
    _Atomic uint32_t flush_seq;
    _Atomic uint64_t underrun_frames;
    _Atomic int32_t ppm_x1000;
    _Atomic int32_t last_error;
    double frac_pos;
    uint32_t local_flush_seq;
} ScAudioCtx;

static uint32_t next_pow2(uint32_t v)
{
    uint32_t p = 1024U;
    while (p < v && p < (1U << 20)) {
        p <<= 1U;
    }
    return p;
}

static inline float hermite_sample(const float *ring, uint32_t mask, int32_t ch, int32_t nch, uint64_t idx, double t)
{
    float ft = (float)t;
    float y0 = ring[((idx - 1U) & mask) * (uint32_t)nch + (uint32_t)ch];
    float y1 = ring[(idx & mask) * (uint32_t)nch + (uint32_t)ch];
    float y2 = ring[((idx + 1U) & mask) * (uint32_t)nch + (uint32_t)ch];
    float y3 = ring[((idx + 2U) & mask) * (uint32_t)nch + (uint32_t)ch];

    float c0 = y1;
    float c1 = 0.5f * (y2 - y0);
    float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
    return ((c3 * ft + c2) * ft + c1) * ft + c0;
}

static aaudio_data_callback_result_t on_audio_data(
    AAudioStream *stream,
    void *user_data,
    void *audio_data,
    int32_t num_frames)
{
    (void)stream;
    ScAudioCtx *ctx = (ScAudioCtx *)user_data;
    float *out = (float *)audio_data;
    int32_t nch = ctx->channels;

    uint32_t flush_seq = atomic_load_explicit(&ctx->flush_seq, memory_order_acquire);
    uint64_t wp = atomic_load_explicit(&ctx->write_pos, memory_order_acquire);
    uint64_t rp = atomic_load_explicit(&ctx->read_pos, memory_order_relaxed);
    if (flush_seq != ctx->local_flush_seq) {
        rp = atomic_load_explicit(&ctx->flush_target_pos, memory_order_acquire);
        if (rp > wp) {
            rp = wp;
        }
        ctx->frac_pos = 0.0;
        ctx->local_flush_seq = flush_seq;
    }

    int32_t ppm_x1000 = atomic_load_explicit(&ctx->ppm_x1000, memory_order_relaxed);
    double step = ctx->base_ratio * (1.0 + (double)ppm_x1000 * 1e-9);
    uint64_t idx = rp;
    uint64_t underruns = 0;

    if (ppm_x1000 == 0 && ctx->base_ratio == 1.0 && ctx->frac_pos == 0.0) {
        for (int32_t f = 0; f < num_frames; ++f) {
            uint64_t avail = (wp > idx) ? (wp - idx) : 0U;
            if (avail == 0U) {
                for (int32_t ch = 0; ch < nch; ++ch) {
                    out[f * nch + ch] = 0.0f;
                }
                underruns++;
                continue;
            }
            uint32_t slot = (uint32_t)(idx & ctx->ring_mask);
            for (int32_t ch = 0; ch < nch; ++ch) {
                out[f * nch + ch] = ctx->ring[slot * (uint32_t)nch + (uint32_t)ch];
            }
            idx++;
        }
        atomic_store_explicit(&ctx->read_pos, idx, memory_order_release);
        if (underruns > 0U) {
            atomic_fetch_add_explicit(&ctx->underrun_frames, underruns, memory_order_relaxed);
        }
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    for (int32_t f = 0; f < num_frames; ++f) {
        uint64_t avail = (wp > idx) ? (wp - idx) : 0U;
        if (avail < 2U) {
            for (int32_t ch = 0; ch < nch; ++ch) {
                out[f * nch + ch] = 0.0f;
            }
            underruns++;
            continue;
        }

        double t = ctx->frac_pos;
        if (idx > 0U && avail >= 3U) {
            for (int32_t ch = 0; ch < nch; ++ch) {
                out[f * nch + ch] = hermite_sample(ctx->ring, ctx->ring_mask, ch, nch, idx, t);
            }
        } else {
            for (int32_t ch = 0; ch < nch; ++ch) {
                float s0 = ctx->ring[(idx & ctx->ring_mask) * (uint32_t)nch + (uint32_t)ch];
                float s1 = ctx->ring[((idx + 1U) & ctx->ring_mask) * (uint32_t)nch + (uint32_t)ch];
                out[f * nch + ch] = (float)(s0 + (s1 - s0) * t);
            }
        }

        ctx->frac_pos += step;
        while (ctx->frac_pos >= 1.0) {
            ctx->frac_pos -= 1.0;
            idx++;
        }
    }

    atomic_store_explicit(&ctx->read_pos, idx, memory_order_release);
    if (underruns > 0U) {
        atomic_fetch_add_explicit(&ctx->underrun_frames, underruns, memory_order_relaxed);
    }
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static void on_audio_error(AAudioStream *stream, void *user_data, aaudio_result_t error)
{
    (void)stream;
    ScAudioCtx *ctx = (ScAudioCtx *)user_data;
    atomic_store_explicit(&ctx->last_error, (int32_t)error, memory_order_release);
}

static aaudio_performance_mode_t map_perf_mode(int32_t perf_mode)
{
    if (perf_mode == SC_PERF_NONE) {
        return AAUDIO_PERFORMANCE_MODE_NONE;
    }
    if (perf_mode == SC_PERF_POWER_SAVING) {
        return AAUDIO_PERFORMANCE_MODE_POWER_SAVING;
    }
    return AAUDIO_PERFORMANCE_MODE_LOW_LATENCY;
}

static aaudio_result_t open_aaudio_stream(
    ScAudioCtx *ctx,
    int32_t sample_rate,
    int32_t channels,
    aaudio_sharing_mode_t sharing_mode,
    aaudio_performance_mode_t perf_mode)
{
    AAudioStreamBuilder *builder = NULL;
    aaudio_result_t res = AAudio_createStreamBuilder(&builder);
    if (res != AAUDIO_OK || !builder) {
        return res != AAUDIO_OK ? res : AAUDIO_ERROR_NULL;
    }

    AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
    AAudioStreamBuilder_setSampleRate(builder, sample_rate);
    AAudioStreamBuilder_setChannelCount(builder, channels);
    AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setPerformanceMode(builder, perf_mode);
    AAudioStreamBuilder_setSharingMode(builder, sharing_mode);
    AAudioStreamBuilder_setDataCallback(builder, on_audio_data, ctx);
    AAudioStreamBuilder_setErrorCallback(builder, on_audio_error, ctx);

    res = AAudioStreamBuilder_openStream(builder, &ctx->stream);
    AAudioStreamBuilder_delete(builder);
    return res;
}

ScAudioCtx *sc_audio_open_ex(int32_t sample_rate, int32_t channels, uint32_t min_ring_frames, int32_t perf_mode)
{
    if (channels <= 0 || channels > MAX_CHANNELS || sample_rate <= 0) {
        return NULL;
    }
    ScAudioCtx *ctx = (ScAudioCtx *)calloc(1, sizeof(ScAudioCtx));
    if (!ctx) {
        return NULL;
    }

    ctx->req_sample_rate = sample_rate;
    ctx->channels = channels;
    ctx->ring_cap_frames = next_pow2(min_ring_frames > 0U ? min_ring_frames : 32768U);
    ctx->ring_mask = ctx->ring_cap_frames - 1U;
    ctx->ring = (float *)calloc((size_t)ctx->ring_cap_frames * (size_t)channels, sizeof(float));
    if (!ctx->ring) {
        free(ctx);
        return NULL;
    }

    aaudio_performance_mode_t aaudio_perf = map_perf_mode(perf_mode);
    aaudio_result_t res = AAUDIO_ERROR_INVALID_STATE;
    if (perf_mode == SC_PERF_LOW_LATENCY) {
        res = open_aaudio_stream(ctx, sample_rate, channels, AAUDIO_SHARING_MODE_EXCLUSIVE, aaudio_perf);
    }
    if (res != AAUDIO_OK || !ctx->stream) {
        ctx->stream = NULL;
        res = open_aaudio_stream(ctx, sample_rate, channels, AAUDIO_SHARING_MODE_SHARED, aaudio_perf);
    }
    if ((res != AAUDIO_OK || !ctx->stream) && aaudio_perf != AAUDIO_PERFORMANCE_MODE_NONE) {
        ctx->stream = NULL;
        res = open_aaudio_stream(ctx, sample_rate, channels, AAUDIO_SHARING_MODE_SHARED, AAUDIO_PERFORMANCE_MODE_NONE);
    }
    if (res != AAUDIO_OK || !ctx->stream) {
        free(ctx->ring);
        free(ctx);
        return NULL;
    }

    ctx->actual_sample_rate = AAudioStream_getSampleRate(ctx->stream);
    ctx->channels = AAudioStream_getChannelCount(ctx->stream);
    ctx->frames_per_burst = AAudioStream_getFramesPerBurst(ctx->stream);
    ctx->sharing_mode = (int32_t)AAudioStream_getSharingMode(ctx->stream);
    ctx->base_ratio = (double)sample_rate / (double)ctx->actual_sample_rate;

    res = AAudioStream_requestStart(ctx->stream);
    if (res != AAUDIO_OK) {
        AAudioStream_close(ctx->stream);
        free(ctx->ring);
        free(ctx);
        return NULL;
    }
    return ctx;
}

ScAudioCtx *sc_audio_open(int32_t sample_rate, int32_t channels, uint32_t min_ring_frames)
{
    return sc_audio_open_ex(sample_rate, channels, min_ring_frames, SC_PERF_LOW_LATENCY);
}

int32_t sc_audio_write_i16(ScAudioCtx *ctx, const int16_t *pcm, int32_t num_frames)
{
    if (!ctx || !pcm || num_frames <= 0) {
        return 0;
    }
    uint64_t rp = atomic_load_explicit(&ctx->read_pos, memory_order_acquire);
    uint64_t wp = atomic_load_explicit(&ctx->write_pos, memory_order_relaxed);
    uint64_t used = wp - rp;
    uint64_t free_frames = (ctx->ring_cap_frames > used + RING_SAFETY_MARGIN)
        ? (ctx->ring_cap_frames - RING_SAFETY_MARGIN - used)
        : 0U;
    uint32_t to_write = ((uint64_t)num_frames <= free_frames) ? (uint32_t)num_frames : (uint32_t)free_frames;
    int32_t nch = ctx->channels;

    const float scale = 1.0f / 32768.0f;
    for (uint32_t i = 0; i < to_write; ++i) {
        uint32_t slot = (uint32_t)((wp + i) & ctx->ring_mask);
        for (int32_t ch = 0; ch < nch; ++ch) {
            ctx->ring[slot * (uint32_t)nch + (uint32_t)ch] = (float)pcm[i * (uint32_t)nch + (uint32_t)ch] * scale;
        }
    }
    atomic_store_explicit(&ctx->write_pos, wp + to_write, memory_order_release);
    return (int32_t)to_write;
}

int32_t sc_audio_write_zeros(ScAudioCtx *ctx, int32_t num_frames)
{
    if (!ctx || num_frames <= 0) {
        return 0;
    }
    uint64_t rp = atomic_load_explicit(&ctx->read_pos, memory_order_acquire);
    uint64_t wp = atomic_load_explicit(&ctx->write_pos, memory_order_relaxed);
    uint64_t used = wp - rp;
    uint64_t free_frames = (ctx->ring_cap_frames > used + RING_SAFETY_MARGIN)
        ? (ctx->ring_cap_frames - RING_SAFETY_MARGIN - used)
        : 0U;
    uint32_t to_write = ((uint64_t)num_frames <= free_frames) ? (uint32_t)num_frames : (uint32_t)free_frames;
    int32_t nch = ctx->channels;

    for (uint32_t i = 0; i < to_write; ++i) {
        uint32_t slot = (uint32_t)((wp + i) & ctx->ring_mask);
        for (int32_t ch = 0; ch < nch; ++ch) {
            ctx->ring[slot * (uint32_t)nch + (uint32_t)ch] = 0.0f;
        }
    }
    atomic_store_explicit(&ctx->write_pos, wp + to_write, memory_order_release);
    return (int32_t)to_write;
}

void sc_audio_flush(ScAudioCtx *ctx)
{
    if (!ctx) {
        return;
    }
    uint64_t wp = atomic_load_explicit(&ctx->write_pos, memory_order_acquire);
    atomic_store_explicit(&ctx->flush_target_pos, wp, memory_order_release);
    atomic_fetch_add_explicit(&ctx->flush_seq, 1U, memory_order_release);
}

void sc_audio_set_rate_ppm(ScAudioCtx *ctx, double ppm)
{
    if (!ctx) {
        return;
    }
    if (ppm > 500.0) {
        ppm = 500.0;
    } else if (ppm < -500.0) {
        ppm = -500.0;
    }
    int32_t scaled = (int32_t)llround(ppm * 1000.0);
    atomic_store_explicit(&ctx->ppm_x1000, scaled, memory_order_relaxed);
}

void sc_audio_get_stats(ScAudioCtx *ctx, ScAudioStats *out)
{
    if (!ctx || !out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->frames_read = AAudioStream_getFramesRead(ctx->stream);
    out->frames_written = AAudioStream_getFramesWritten(ctx->stream);
    out->xrun_count = AAudioStream_getXRunCount(ctx->stream);
    uint64_t rp = atomic_load_explicit(&ctx->read_pos, memory_order_acquire);
    uint64_t flush_target = atomic_load_explicit(&ctx->flush_target_pos, memory_order_acquire);
    if (flush_target > rp) {
        rp = flush_target;
    }
    out->ring_write_pos = atomic_load_explicit(&ctx->write_pos, memory_order_acquire);
    out->ring_read_pos = rp;
    out->underrun_frames = atomic_load_explicit(&ctx->underrun_frames, memory_order_relaxed);
    out->actual_sample_rate = ctx->actual_sample_rate;
    out->actual_channels = ctx->channels;
    out->frames_per_burst = ctx->frames_per_burst;
    out->sharing_mode = ctx->sharing_mode;
    out->last_error = atomic_load_explicit(&ctx->last_error, memory_order_acquire);

    int64_t ts_frame = 0;
    int64_t ts_ns = 0;
    if (AAudioStream_getTimestamp(ctx->stream, CLOCK_MONOTONIC, &ts_frame, &ts_ns) == AAUDIO_OK) {
        out->timestamp_frame = ts_frame;
        out->timestamp_ns = ts_ns;
    } else {
        out->timestamp_frame = -1;
        out->timestamp_ns = 0;
    }
}

void sc_audio_close(ScAudioCtx *ctx)
{
    if (!ctx) {
        return;
    }
    if (ctx->stream) {
        AAudioStream_requestStop(ctx->stream);
        AAudioStream_close(ctx->stream);
    }
    free(ctx->ring);
    free(ctx);
}
