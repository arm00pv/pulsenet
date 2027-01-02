/*
 * PulseNet v0.8.0 (`Tri-LDS v3`) Zero-Dependency C11 Edge Runner
 * - Supports `.pnet v2` (Liquid-Delta) AND `.pnet v3` (Multi-Head Liquid-Delta + 1.58-bit SwiGLU FFN)
 * - Native BloodTok `.btok` v1 BPE Subword Encoder & Decoder (`--btok vocab.btok`)
 * - ARM64 NEON SIMD + 4-Core POSIX pthread Persistent Thread Pool (3x-5x speedup on Raspberry Pi 4!)
 *
 * Build on Raspberry Pi 4 (Cortex-A72 ARMv8.0-A):
 *   gcc -O3 -mcpu=cortex-a72 -pthread pulsenet_edge_runner.c -lm -o pulsenet-edge
 */

#include <math.h>
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
typedef int sock_t;
#define SOCK_INVALID (-1)
#define sock_close(s) close(s)
#else
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET sock_t;
#define SOCK_INVALID INVALID_SOCKET
#define sock_close(s) closesocket(s)
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER ctr;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PULSENET_HAS_NEON 1
#else
#define PULSENET_HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define PULSENET_HAS_AVX2 1
#else
#define PULSENET_HAS_AVX2 0
#endif

typedef struct {
    uint32_t rows, cols;
    float scale;
    uint32_t packed_len;
    uint8_t *packed;
} TernaryMatrix;

typedef struct {
    uint32_t rows, cols;
    float *row_scales;
    int8_t *weights;
} Int8Matrix;

typedef struct {
    TernaryMatrix w_k, w_v, w_q, w_alpha, w_beta, w_out;
    TernaryMatrix w_gate, w_up, w_down;
    float *w_conv; /* Optional Tri-LDS v5 (flags & 8u): [3 * d_model] */
} TernaryLayer;

typedef struct {
    uint32_t vocab_size, d_model, n_layers, n_heads, d_ff, seed;
    int householder;
    int bi_head;
    int conv1d_io;
    int use_v5;
    float *embed;
    TernaryLayer *layers;
    float *q_pool; /* Optional Tri-LDS v5 (flags & 8u): [d_model] */
    Int8Matrix lm_head;
    float *lm_bias;
} PulseModel;

typedef struct {
    uint32_t vocab_size;
    uint32_t merge_count;
    uint32_t *merge_l;
    uint32_t *merge_r;
    uint64_t *ht_keys;
    uint32_t *ht_vals;
    uint32_t ht_mask;
    uint8_t **pieces;
    uint32_t *lens;
} BtokVocab;

/* =========================================================================
 * Lightweight Persistent Multi-Core Thread Pool (POSIX + Win32 SRWLOCK!)
 * ========================================================================= */
#define MAX_THREADS 8

#if PULSENET_HAS_AVX2
#define TMAC_K 8u
#else
#define TMAC_K 4u
#endif

typedef struct {
    int kind; /* 1 = ternary, 2 = int8, 3 = batched SIMD T-MAC */
    const TernaryMatrix *tm;
    const Int8Matrix *im;
    const float *x;
    const float *lut_lo;
    const float *lut_hi;
    float *out;
    uint32_t total_rows;
    size_t out_stride;
    size_t cnt;
} MatvecJob;

#ifndef _WIN32
static pthread_t g_workers[MAX_THREADS];
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
#else
static HANDLE g_workers[MAX_THREADS];
static SRWLOCK g_mtx = SRWLOCK_INIT;
static CONDITION_VARIABLE g_cv_start = CONDITION_VARIABLE_INIT;
static CONDITION_VARIABLE g_cv_done = CONDITION_VARIABLE_INIT;
#endif
static MatvecJob g_job;
static uint64_t g_gen = 0;
static int g_active_workers = 0;
static int g_stop = 0;
static int g_num_threads = 1;

/* Fast 4-weight-per-byte LUT + unrolled addition/subtraction-only BitLinear inner loop */
static void bitlinear_rows(const TernaryMatrix *m, const float *x, float *out, uint32_t r0, uint32_t r1) {
    uint32_t cols = m->cols;
    float scale = m->scale;
    const uint8_t *packed = m->packed;

    for (uint32_t r = r0; r < r1; r++) {
        size_t base = (size_t)r * cols;
        float acc = 0.0f;
        uint32_t c = 0;

        /* Fast aligned 4-trit-per-byte path (1 byte = 4 consecutive weights when base is byte-aligned!) */
        if ((base & 3u) == 0u) {
            const uint8_t *p = packed + (base >> 2);
            uint32_t n4 = cols >> 2;
#if PULSENET_HAS_NEON
            float32x4_t vacc = vdupq_n_f32(0.0f);
            static const float trit_tbl[4] = {0.0f, 1.0f, -1.0f, 0.0f};
            for (uint32_t i = 0; i < n4; i++, c += 4) {
                uint8_t b = p[i];
                if (b == 0u) continue;
                float wv[4] = {
                    trit_tbl[b & 3u],
                    trit_tbl[(b >> 2) & 3u],
                    trit_tbl[(b >> 4) & 3u],
                    trit_tbl[(b >> 6) & 3u]
                };
                float32x4_t vx = vld1q_f32(x + c);
                float32x4_t vw = vld1q_f32(wv);
                vacc = vmlaq_f32(vacc, vx, vw);
            }
            acc = vaddvq_f32(vacc);
#elif PULSENET_HAS_AVX2
            /* 8-wide AVX2 BitLinear LUT kernel: 2 packed bytes -> 8 ternary floats per cycle! */
            static float avx_lut[256][4];
            static int avx_lut_init = 0;
            if (!avx_lut_init) {
                static const float tt[4] = {0.0f, 1.0f, -1.0f, 0.0f};
                for (int b = 0; b < 256; b++) {
                    avx_lut[b][0] = tt[b & 3];
                    avx_lut[b][1] = tt[(b >> 2) & 3];
                    avx_lut[b][2] = tt[(b >> 4) & 3];
                    avx_lut[b][3] = tt[(b >> 6) & 3];
                }
                avx_lut_init = 1;
            }
            __m256 vacc = _mm256_setzero_ps();
            uint32_t i = 0;
            for (; i + 1 < n4; i += 2, c += 8) {
                uint8_t b0 = p[i], b1 = p[i + 1];
                if ((b0 | b1) == 0u) continue;
                __m128 wlo = _mm_loadu_ps(avx_lut[b0]);
                __m128 whi = _mm_loadu_ps(avx_lut[b1]);
                __m256 vw = _mm256_insertf128_ps(_mm256_castps128_ps256(wlo), whi, 1);
                __m256 vx = _mm256_loadu_ps(x + c);
                vacc = _mm256_fmadd_ps(vx, vw, vacc);
            }
            __m128 lo = _mm256_castps256_ps128(vacc);
            __m128 hi = _mm256_extractf128_ps(vacc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
            for (; i < n4; i++, c += 4) {
                uint8_t b = p[i];
                if (b == 0u) continue;
                const float *w4 = avx_lut[b];
                acc += w4[0] * x[c] + w4[1] * x[c + 1] + w4[2] * x[c + 2] + w4[3] * x[c + 3];
            }
#else
            for (uint32_t i = 0; i < n4; i++, c += 4) {
                uint8_t b = p[i];
                if (b == 0u) continue;
                uint8_t c0 = b & 3u, c1 = (b >> 2) & 3u, c2 = (b >> 4) & 3u, c3 = (b >> 6) & 3u;
                if (c0 == 1u) acc += x[c]; else if (c0 == 2u) acc -= x[c];
                if (c1 == 1u) acc += x[c + 1]; else if (c1 == 2u) acc -= x[c + 1];
                if (c2 == 1u) acc += x[c + 2]; else if (c2 == 2u) acc -= x[c + 2];
                if (c3 == 1u) acc += x[c + 3]; else if (c3 == 2u) acc -= x[c + 3];
            }
#endif
        }
        for (; c < cols; c++) {
            size_t idx = base + c;
            uint8_t code = (packed[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
            if (code == 1u) acc += x[c];
            else if (code == 2u) acc -= x[c];
        }
        out[r] = acc * scale;
    }
}

static void int8_rows(const Int8Matrix *m, const float *x, float *out, uint32_t r0, uint32_t r1) {
    uint32_t cols = m->cols;
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *row = m->weights + (size_t)r * cols;
        float acc = 0.0f;
        uint32_t c = 0;
#if PULSENET_HAS_NEON
        float32x4_t vacc0 = vdupq_n_f32(0.0f);
        float32x4_t vacc1 = vdupq_n_f32(0.0f);
        for (; c + 8 <= cols; c += 8) {
            int8x8_t w8 = vld1_s8(row + c);
            int16x8_t w16 = vmovl_s8(w8);
            int32x4_t w32_lo = vmovl_s16(vget_low_s16(w16));
            int32x4_t w32_hi = vmovl_s16(vget_high_s16(w16));
            vacc0 = vmlaq_f32(vacc0, vcvtq_f32_s32(w32_lo), vld1q_f32(x + c));
            vacc1 = vmlaq_f32(vacc1, vcvtq_f32_s32(w32_hi), vld1q_f32(x + c + 4));
        }
        acc = vaddvq_f32(vaddq_f32(vacc0, vacc1));
#elif PULSENET_HAS_AVX2
        __m256 vacc = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
            __m128i w8 = _mm_loadl_epi64((const __m128i *)(row + c));
            __m256i w32 = _mm256_cvtepi8_epi32(w8);
            __m256 wf = _mm256_cvtepi32_ps(w32);
            __m256 vx = _mm256_loadu_ps(x + c);
            vacc = _mm256_fmadd_ps(wf, vx, vacc);
        }
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        acc = _mm_cvtss_f32(s4);
#endif
        for (; c < cols; c++) acc += (float)row[c] * x[c];
        out[r] = acc * m->row_scales[r];
    }
}

/* =========================================================================
 * Batched 2-Trit Nibble `T-MAC` SIMD Kernel (`8` tokens/load on AVX2, `4` tokens/load on ARM64 NEON!)
 * Zero multiplies, zero shifts, zero branches in the inner ternary loop; 100% L2-resident!
 * ========================================================================= */
static void tmac_build_batch_lut(const float *X, uint32_t cols, size_t cnt, float *lut_lo, float *lut_hi) {
    uint32_t n4 = cols >> 2;
    float x0[TMAC_K], x1[TMAC_K], x2[TMAC_K], x3[TMAC_K];
    for (uint32_t bi = 0; bi < n4; bi++) {
        uint32_t base = bi << 2;
        for (size_t k = 0; k < TMAC_K; k++) {
            if (k < cnt) {
                const float *xk = X + k * cols + base;
                x0[k] = xk[0]; x1[k] = xk[1]; x2[k] = xk[2]; x3[k] = xk[3];
            } else {
                x0[k] = 0.0f; x1[k] = 0.0f; x2[k] = 0.0f; x3[k] = 0.0f;
            }
        }
        float *lo = lut_lo + (size_t)bi * (16u * TMAC_K);
        float *hi = lut_hi + (size_t)bi * (16u * TMAC_K);
        for (size_t k = 0; k < TMAC_K; k++) {
            float a = x0[k], b = x1[k], na = -a, nb = -b;
            lo[0 * TMAC_K + k] = 0.0f;    lo[1 * TMAC_K + k] = a;        lo[2 * TMAC_K + k] = na;       lo[3 * TMAC_K + k] = 0.0f;
            lo[4 * TMAC_K + k] = b;       lo[5 * TMAC_K + k] = b + a;    lo[6 * TMAC_K + k] = b + na;   lo[7 * TMAC_K + k] = b;
            lo[8 * TMAC_K + k] = nb;      lo[9 * TMAC_K + k] = nb + a;   lo[10 * TMAC_K + k] = nb + na; lo[11 * TMAC_K + k] = nb;
            lo[12 * TMAC_K + k] = 0.0f;   lo[13 * TMAC_K + k] = a;       lo[14 * TMAC_K + k] = na;      lo[15 * TMAC_K + k] = 0.0f;

            float c = x2[k], d = x3[k], nc = -c, nd = -d;
            hi[0 * TMAC_K + k] = 0.0f;    hi[1 * TMAC_K + k] = c;        hi[2 * TMAC_K + k] = nc;       hi[3 * TMAC_K + k] = 0.0f;
            hi[4 * TMAC_K + k] = d;       hi[5 * TMAC_K + k] = d + c;    hi[6 * TMAC_K + k] = d + nc;   hi[7 * TMAC_K + k] = d;
            hi[8 * TMAC_K + k] = nd;      hi[9 * TMAC_K + k] = nd + c;   hi[10 * TMAC_K + k] = nd + nc; hi[11 * TMAC_K + k] = nd;
            hi[12 * TMAC_K + k] = 0.0f;   hi[13 * TMAC_K + k] = c;       hi[14 * TMAC_K + k] = nc;      hi[15 * TMAC_K + k] = 0.0f;
        }
    }
}

static void bitlinear_tmac_batch_rows(const TernaryMatrix *m, const float *lut_lo, const float *lut_hi,
                                      float *out, size_t out_stride, size_t cnt, uint32_t r0, uint32_t r1) {
    uint32_t n4 = m->cols >> 2;
    float scale = m->scale;
    const uint8_t *packed = m->packed;
#if PULSENET_HAS_AVX2
    const uint32_t B_BLK = 16u; /* 16 * 16 * 8 * 4 * 2 = 16 KiB -> 100% L1D-resident! */
#else
    const uint32_t B_BLK = 32u; /* 32 * 16 * 4 * 4 * 2 = 16 KiB -> 100% L1D-resident on Pi 4 Cortex-A72! */
#endif
    float acc[64u * TMAC_K];
    for (uint32_t rb = r0; rb < r1; rb += 64u) {
        uint32_t r_end = (rb + 64u < r1) ? (rb + 64u) : r1;
        uint32_t r_cnt = r_end - rb;
        memset(acc, 0, (size_t)r_cnt * TMAC_K * sizeof(float));
        for (uint32_t b0 = 0; b0 < n4; b0 += B_BLK) {
            uint32_t b1 = (b0 + B_BLK < n4) ? (b0 + B_BLK) : n4;
            for (uint32_t ri = 0; ri < r_cnt; ri++) {
                const uint8_t *p = packed + (size_t)(rb + ri) * n4;
#if PULSENET_HAS_AVX2
                __m256 a0 = _mm256_loadu_ps(acc + (size_t)ri * 8u);
                __m256 a1 = _mm256_setzero_ps();
                const float *llo = lut_lo + (size_t)b0 * 128u;
                const float *lhi = lut_hi + (size_t)b0 * 128u;
                for (uint32_t bi = b0; bi < b1; bi++, llo += 128u, lhi += 128u) {
                    uint8_t b = p[bi];
                    a0 = _mm256_add_ps(a0, _mm256_loadu_ps(llo + ((size_t)(b & 0x0Fu) << 3)));
                    a1 = _mm256_add_ps(a1, _mm256_loadu_ps(lhi + ((size_t)(b >> 4) << 3)));
                }
                _mm256_storeu_ps(acc + (size_t)ri * 8u, _mm256_add_ps(a0, a1));
#elif PULSENET_HAS_NEON
                float32x4_t a0 = vld1q_f32(acc + (size_t)ri * 4u);
                float32x4_t a1 = vdupq_n_f32(0.0f);
                const float *llo = lut_lo + (size_t)b0 * 64u;
                const float *lhi = lut_hi + (size_t)b0 * 64u;
                for (uint32_t bi = b0; bi < b1; bi++, llo += 64u, lhi += 64u) {
                    uint8_t b = p[bi];
                    a0 = vaddq_f32(a0, vld1q_f32(llo + ((size_t)(b & 0x0Fu) << 2)));
                    a1 = vaddq_f32(a1, vld1q_f32(lhi + ((size_t)(b >> 4) << 2)));
                }
                vst1q_f32(acc + (size_t)ri * 4u, vaddq_f32(a0, a1));
#else
                float *dst = acc + (size_t)ri * 4u;
                const float *llo = lut_lo + (size_t)b0 * 64u;
                const float *lhi = lut_hi + (size_t)b0 * 64u;
                for (uint32_t bi = b0; bi < b1; bi++, llo += 64u, lhi += 64u) {
                    uint8_t b = p[bi];
                    const float *v0 = llo + ((size_t)(b & 0x0Fu) << 2);
                    const float *v1 = lhi + ((size_t)(b >> 4) << 2);
                    for (size_t k = 0; k < cnt; k++) dst[k] += v0[k] + v1[k];
                }
#endif
            }
        }
        for (uint32_t ri = 0; ri < r_cnt; ri++) {
            const float *src = acc + (size_t)ri * TMAC_K;
            uint32_t r = rb + ri;
            for (size_t k = 0; k < cnt; k++) out[k * out_stride + r] = src[k] * scale;
        }
    }
}

#ifndef _WIN32
static void *worker_loop(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mtx);
        while (!g_stop && g_gen == my_gen) pthread_cond_wait(&g_cv_start, &g_mtx);
        if (g_stop) {
            pthread_mutex_unlock(&g_mtx);
            return NULL;
        }
        my_gen = g_gen;
        MatvecJob job = g_job;
        int nt = g_num_threads;
        pthread_mutex_unlock(&g_mtx);

        uint32_t r0 = (job.total_rows * (uint32_t)tid) / (uint32_t)nt;
        uint32_t r1 = (job.total_rows * (uint32_t)(tid + 1)) / (uint32_t)nt;
        if (job.kind == 1) bitlinear_rows(job.tm, job.x, job.out, r0, r1);
        else if (job.kind == 3) bitlinear_tmac_batch_rows(job.tm, job.lut_lo, job.lut_hi, job.out, job.out_stride, job.cnt, r0, r1);
        else int8_rows(job.im, job.x, job.out, r0, r1);

        pthread_mutex_lock(&g_mtx);
        g_active_workers--;
        if (g_active_workers == 0) pthread_cond_signal(&g_cv_done);
        pthread_mutex_unlock(&g_mtx);
    }
}

static void pool_init(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    g_num_threads = nthreads;
    for (int t = 1; t < g_num_threads; t++) {
        pthread_create(&g_workers[t], NULL, worker_loop, (void *)(intptr_t)t);
    }
}

static void pool_shutdown(void) {
    if (g_num_threads <= 1) return;
    pthread_mutex_lock(&g_mtx);
    g_stop = 1;
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mtx);
    for (int t = 1; t < g_num_threads; t++) pthread_join(g_workers[t], NULL);
}

static void bitlinear_matvec(const TernaryMatrix *m, const float *x, float *out) {
    if (g_num_threads <= 1 || m->rows < 64) {
        bitlinear_rows(m, x, out, 0, m->rows);
        return;
    }
    pthread_mutex_lock(&g_mtx);
    g_job.kind = 1;
    g_job.tm = m;
    g_job.x = x;
    g_job.out = out;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    bitlinear_rows(m, x, out, 0, r1);

    pthread_mutex_lock(&g_mtx);
    while (g_active_workers > 0) pthread_cond_wait(&g_cv_done, &g_mtx);
    pthread_mutex_unlock(&g_mtx);
}

static void int8_matvec(const Int8Matrix *m, const float *x, float *out) {
    if (g_num_threads <= 1 || m->rows < 64) {
        int8_rows(m, x, out, 0, m->rows);
        return;
    }
    pthread_mutex_lock(&g_mtx);
    g_job.kind = 2;
    g_job.im = m;
    g_job.x = x;
    g_job.out = out;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    int8_rows(m, x, out, 0, r1);

    pthread_mutex_lock(&g_mtx);
    while (g_active_workers > 0) pthread_cond_wait(&g_cv_done, &g_mtx);
    pthread_mutex_unlock(&g_mtx);
}

static void bitlinear_tmac_batch(const TernaryMatrix *m, const float *lut_lo, const float *lut_hi,
                                 float *out, size_t out_stride, size_t cnt) {
    if (g_num_threads <= 1 || m->rows < 64) {
        bitlinear_tmac_batch_rows(m, lut_lo, lut_hi, out, out_stride, cnt, 0, m->rows);
        return;
    }
    pthread_mutex_lock(&g_mtx);
    g_job.kind = 3;
    g_job.tm = m;
    g_job.lut_lo = lut_lo;
    g_job.lut_hi = lut_hi;
    g_job.out = out;
    g_job.out_stride = out_stride;
    g_job.cnt = cnt;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    bitlinear_tmac_batch_rows(m, lut_lo, lut_hi, out, out_stride, cnt, 0, r1);

    pthread_mutex_lock(&g_mtx);
    while (g_active_workers > 0) pthread_cond_wait(&g_cv_done, &g_mtx);
    pthread_mutex_unlock(&g_mtx);
}
#else
static DWORD WINAPI win_worker_loop(LPVOID arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_gen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&g_mtx);
        while (!g_stop && g_gen == my_gen) SleepConditionVariableSRW(&g_cv_start, &g_mtx, INFINITE, 0);
        if (g_stop) {
            ReleaseSRWLockExclusive(&g_mtx);
            return 0;
        }
        my_gen = g_gen;
        MatvecJob job = g_job;
        int nt = g_num_threads;
        ReleaseSRWLockExclusive(&g_mtx);

        uint32_t r0 = (job.total_rows * (uint32_t)tid) / (uint32_t)nt;
        uint32_t r1 = (job.total_rows * (uint32_t)(tid + 1)) / (uint32_t)nt;
        if (job.kind == 1) bitlinear_rows(job.tm, job.x, job.out, r0, r1);
        else if (job.kind == 3) bitlinear_tmac_batch_rows(job.tm, job.lut_lo, job.lut_hi, job.out, job.out_stride, job.cnt, r0, r1);
        else int8_rows(job.im, job.x, job.out, r0, r1);

        AcquireSRWLockExclusive(&g_mtx);
        g_active_workers--;
        if (g_active_workers == 0) WakeConditionVariable(&g_cv_done);
        ReleaseSRWLockExclusive(&g_mtx);
    }
}

static void pool_init(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    g_num_threads = nthreads;
    for (int t = 1; t < g_num_threads; t++) {
        g_workers[t] = CreateThread(NULL, 0, win_worker_loop, (LPVOID)(intptr_t)t, 0, NULL);
    }
}

static void pool_shutdown(void) {
    if (g_num_threads <= 1) return;
    AcquireSRWLockExclusive(&g_mtx);
    g_stop = 1;
    WakeAllConditionVariable(&g_cv_start);
    ReleaseSRWLockExclusive(&g_mtx);
    for (int t = 1; t < g_num_threads; t++) {
        WaitForSingleObject(g_workers[t], INFINITE);
        CloseHandle(g_workers[t]);
    }
}

static void bitlinear_matvec(const TernaryMatrix *m, const float *x, float *out) {
    if (g_num_threads <= 1 || m->rows < 64) {
        bitlinear_rows(m, x, out, 0, m->rows);
        return;
    }
    AcquireSRWLockExclusive(&g_mtx);
    g_job.kind = 1;
    g_job.tm = m;
    g_job.x = x;
    g_job.out = out;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    WakeAllConditionVariable(&g_cv_start);
    ReleaseSRWLockExclusive(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    bitlinear_rows(m, x, out, 0, r1);

    AcquireSRWLockExclusive(&g_mtx);
    while (g_active_workers > 0) SleepConditionVariableSRW(&g_cv_done, &g_mtx, INFINITE, 0);
    ReleaseSRWLockExclusive(&g_mtx);
}

static void int8_matvec(const Int8Matrix *m, const float *x, float *out) {
    if (g_num_threads <= 1 || m->rows < 64) {
        int8_rows(m, x, out, 0, m->rows);
        return;
    }
    AcquireSRWLockExclusive(&g_mtx);
    g_job.kind = 2;
    g_job.im = m;
    g_job.x = x;
    g_job.out = out;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    WakeAllConditionVariable(&g_cv_start);
    ReleaseSRWLockExclusive(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    int8_rows(m, x, out, 0, r1);

    AcquireSRWLockExclusive(&g_mtx);
    while (g_active_workers > 0) SleepConditionVariableSRW(&g_cv_done, &g_mtx, INFINITE, 0);
    ReleaseSRWLockExclusive(&g_mtx);
}

static void bitlinear_tmac_batch(const TernaryMatrix *m, const float *lut_lo, const float *lut_hi,
                                 float *out, size_t out_stride, size_t cnt) {
    if (g_num_threads <= 1 || m->rows < 64) {
        bitlinear_tmac_batch_rows(m, lut_lo, lut_hi, out, out_stride, cnt, 0, m->rows);
        return;
    }
    AcquireSRWLockExclusive(&g_mtx);
    g_job.kind = 3;
    g_job.tm = m;
    g_job.lut_lo = lut_lo;
    g_job.lut_hi = lut_hi;
    g_job.out = out;
    g_job.out_stride = out_stride;
    g_job.cnt = cnt;
    g_job.total_rows = m->rows;
    g_active_workers = g_num_threads - 1;
    g_gen++;
    WakeAllConditionVariable(&g_cv_start);
    ReleaseSRWLockExclusive(&g_mtx);

    uint32_t r1 = m->rows / (uint32_t)g_num_threads;
    bitlinear_tmac_batch_rows(m, lut_lo, lut_hi, out, out_stride, cnt, 0, r1);

    AcquireSRWLockExclusive(&g_mtx);
    while (g_active_workers > 0) SleepConditionVariableSRW(&g_cv_done, &g_mtx, INFINITE, 0);
    ReleaseSRWLockExclusive(&g_mtx);
}
#endif

/* =========================================================================
 * Binary Loaders (`.btok v1` & `.pnet v2/v3`)
 * ========================================================================= */
static uint32_t rd_u32(const uint8_t *b, size_t *p) {
    uint32_t v = (uint32_t)b[*p] | ((uint32_t)b[*p + 1] << 8) |
                 ((uint32_t)b[*p + 2] << 16) | ((uint32_t)b[*p + 3] << 24);
    *p += 4;
    return v;
}

static float rd_f32(const uint8_t *b, size_t *p) {
    uint32_t bits = rd_u32(b, p);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static int load_btok(const char *path, BtokVocab *v) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 48) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);
    if (memcmp(buf, "BTOK", 4) != 0) { free(buf); return -4; }
    size_t pos = 4;
    uint32_t ver = rd_u32(buf, &pos);
    if (ver != 1) { free(buf); return -5; }
    uint32_t nlen = rd_u32(buf, &pos);
    pos += nlen;
    uint32_t mcount = rd_u32(buf, &pos);
    v->merge_count = mcount;
    v->merge_l = (uint32_t *)calloc(mcount + 1, sizeof(uint32_t));
    v->merge_r = (uint32_t *)calloc(mcount + 1, sizeof(uint32_t));
    uint32_t cap = 256 + mcount + 64;
    v->pieces = (uint8_t **)calloc(cap, sizeof(uint8_t *));
    v->lens = (uint32_t *)calloc(cap, sizeof(uint32_t));
    for (uint32_t b = 0; b < 256; b++) {
        v->pieces[b] = (uint8_t *)malloc(1);
        v->pieces[b][0] = (uint8_t)b;
        v->lens[b] = 1;
    }
    uint32_t ht_cap = 1024;
    while (ht_cap < (mcount + 16u) * 2u) ht_cap <<= 1;
    v->ht_mask = ht_cap - 1u;
    v->ht_keys = (uint64_t *)calloc(ht_cap, sizeof(uint64_t));
    v->ht_vals = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    uint32_t cur = 256;
    for (uint32_t i = 0; i < mcount; i++) {
        uint32_t l = rd_u32(buf, &pos);
        uint32_t r = rd_u32(buf, &pos);
        v->merge_l[i] = l;
        v->merge_r[i] = r;
        uint64_t pk = (((uint64_t)l << 32) | (uint64_t)r) + 1ULL;
        uint32_t slot = (uint32_t)((pk * 11400714819323198485ULL) >> 32) & v->ht_mask;
        while (v->ht_keys[slot] != 0ULL && v->ht_keys[slot] != pk) slot = (slot + 1u) & v->ht_mask;
        if (v->ht_keys[slot] == 0ULL) {
            v->ht_keys[slot] = pk;
            v->ht_vals[slot] = cur;
        }
        uint32_t tot = v->lens[l] + v->lens[r];
        v->pieces[cur] = (uint8_t *)malloc(tot);
        memcpy(v->pieces[cur], v->pieces[l], v->lens[l]);
        memcpy(v->pieces[cur] + v->lens[l], v->pieces[r], v->lens[r]);
        v->lens[cur] = tot;
        cur++;
    }
    uint32_t scount = rd_u32(buf, &pos);
    for (uint32_t i = 0; i < scount && cur < cap; i++) {
        uint32_t sl = rd_u32(buf, &pos);
        v->pieces[cur] = (uint8_t *)malloc(sl);
        memcpy(v->pieces[cur], buf + pos, sl);
        v->lens[cur] = sl;
        pos += sl;
        cur++;
    }
    v->vocab_size = cur;
    free(buf);
    return 0;
}

static inline uint32_t btok_lookup_pair(const BtokVocab *v, uint32_t l, uint32_t r) {
    uint64_t pk = (((uint64_t)l << 32) | (uint64_t)r) + 1ULL;
    uint32_t slot = (uint32_t)((pk * 11400714819323198485ULL) >> 32) & v->ht_mask;
    while (v->ht_keys[slot] != 0ULL) {
        if (v->ht_keys[slot] == pk) return v->ht_vals[slot];
        slot = (slot + 1u) & v->ht_mask;
    }
    return 0xFFFFFFFFu;
}

static size_t encode_btok(const BtokVocab *v, const char *text, uint32_t *out_ids) {
    if (strncmp(text, "#IDS:", 5) == 0) {
        size_t out_n = 0;
        const char *p = text + 5;
        while (*p && out_n < 1024) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            char *ep = NULL;
            unsigned long val = strtoul(p, &ep, 10);
            if (ep == p) break;
            out_ids[out_n++] = (uint32_t)val;
            p = ep;
        }
        if (out_n == 0) { out_ids[0] = 0; return 1; }
        return out_n;
    }
    size_t n = strlen(text);
    for (size_t i = 0; i < n; i++) out_ids[i] = (uint8_t)text[i];
    if (v->ht_keys == NULL || v->merge_count == 0) return n;
    while (n >= 2) {
        uint32_t best = 0xFFFFFFFFu, bl = 0, br = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank = btok_lookup_pair(v, out_ids[i], out_ids[i + 1]);
            if (rank < best) { best = rank; bl = out_ids[i]; br = out_ids[i + 1]; }
        }
        if (best == 0xFFFFFFFFu) break;
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && out_ids[i] == bl && out_ids[i + 1] == br) {
                out_ids[w++] = best;
                i += 2;
            } else {
                out_ids[w++] = out_ids[i++];
            }
        }
        n = w;
    }
    return n;
}

static TernaryMatrix rd_tmat(const uint8_t *b, size_t *p) {
    TernaryMatrix m;
    m.rows = rd_u32(b, p);
    m.cols = rd_u32(b, p);
    m.scale = rd_f32(b, p);
    m.packed_len = rd_u32(b, p);
    m.packed = (uint8_t *)malloc(m.packed_len);
    memcpy(m.packed, b + *p, m.packed_len);
    *p += m.packed_len;
    return m;
}

static Int8Matrix rd_i8mat(const uint8_t *b, size_t *p) {
    Int8Matrix m;
    m.rows = rd_u32(b, p);
    m.cols = rd_u32(b, p);
    m.row_scales = (float *)malloc((size_t)m.rows * sizeof(float));
    for (uint32_t r = 0; r < m.rows; r++) m.row_scales[r] = rd_f32(b, p);
    size_t n = (size_t)m.rows * m.cols;
    m.weights = (int8_t *)malloc(n);
    memcpy(m.weights, b + *p, n);
    *p += n;
    return m;
}

static int load_pnet(const char *path, PulseModel *m) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 60) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);

    if (memcmp(buf, "PNET", 4) != 0) { free(buf); return -4; }
    size_t pos = 4;
    uint32_t ver = rd_u32(buf, &pos);
    if (ver != 2 && ver != 3 && ver != 4) { free(buf); return -5; }
    m->vocab_size = rd_u32(buf, &pos);
    m->d_model = rd_u32(buf, &pos);
    m->n_layers = rd_u32(buf, &pos);
    m->n_heads = rd_u32(buf, &pos);
    m->d_ff = (ver >= 3) ? rd_u32(buf, &pos) : 0;
    m->seed = rd_u32(buf, &pos);
    uint32_t flags = (ver == 4) ? rd_u32(buf, &pos) : 0;
    m->householder = ((flags & 1u) != 0u) ? 1 : 0;
    m->bi_head = ((flags & 2u) != 0u) ? 1 : 0;
    m->conv1d_io = ((flags & 4u) != 0u) ? 1 : 0;
    m->use_v5 = ((flags & 8u) != 0u) ? 1 : 0;
    m->q_pool = NULL;
    int int8_embed = ((flags & 16u) != 0u) ? 1 : 0;

    size_t emb_n = (size_t)m->vocab_size * m->d_model;
    m->embed = (float *)malloc(emb_n * sizeof(float));
    if (int8_embed) {
        Int8Matrix qemb = rd_i8mat(buf, &pos);
        for (uint32_t r = 0; r < qemb.rows && r < m->vocab_size; r++) {
            float sc = qemb.row_scales[r];
            size_t base = (size_t)r * m->d_model;
            for (uint32_t c = 0; c < m->d_model; c++) {
                m->embed[base + c] = (float)qemb.weights[base + c] * sc;
            }
        }
        free(qemb.row_scales);
        free(qemb.weights);
    } else {
        for (size_t i = 0; i < emb_n; i++) m->embed[i] = rd_f32(buf, &pos);
    }

    m->layers = (TernaryLayer *)calloc(m->n_layers, sizeof(TernaryLayer));
    for (uint32_t l = 0; l < m->n_layers; l++) {
        m->layers[l].w_k = rd_tmat(buf, &pos);
        m->layers[l].w_v = rd_tmat(buf, &pos);
        m->layers[l].w_q = rd_tmat(buf, &pos);
        m->layers[l].w_alpha = rd_tmat(buf, &pos);
        m->layers[l].w_beta = rd_tmat(buf, &pos);
        m->layers[l].w_out = rd_tmat(buf, &pos);
        if (m->d_ff > 0) {
            m->layers[l].w_gate = rd_tmat(buf, &pos);
            m->layers[l].w_up = rd_tmat(buf, &pos);
            m->layers[l].w_down = rd_tmat(buf, &pos);
        }
        m->layers[l].w_conv = NULL;
    }
    if (m->use_v5) {
        size_t clen = (size_t)3 * m->d_model;
        for (uint32_t l = 0; l < m->n_layers; l++) {
            m->layers[l].w_conv = (float *)malloc(clen * sizeof(float));
            for (size_t i = 0; i < clen; i++) m->layers[l].w_conv[i] = rd_f32(buf, &pos);
        }
        m->q_pool = (float *)malloc((size_t)m->d_model * sizeof(float));
        for (uint32_t i = 0; i < m->d_model; i++) m->q_pool[i] = rd_f32(buf, &pos);
    }
    m->lm_head = rd_i8mat(buf, &pos);
    m->lm_bias = (float *)malloc((size_t)m->vocab_size * sizeof(float));
    for (uint32_t i = 0; i < m->vocab_size; i++) m->lm_bias[i] = rd_f32(buf, &pos);
    free(buf);
    return 0;
}

static void rmsnorm(const float *x, float *out, uint32_t n) {
    float sq = 0.0f;
    for (uint32_t i = 0; i < n; i++) sq += x[i] * x[i];
    float inv = 1.0f / sqrtf(sq / (float)n + 1e-5f);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * inv;
}

static float sigmoidf(float x) {
    if (x > 20.0f) x = 20.0f;
    if (x < -20.0f) x = -20.0f;
    float y = 1.0f / (1.0f + expf(-x));
    return y < 1e-4f ? 1e-4f : (y > 0.9999f ? 0.9999f : y);
}

static void forward_step_hidden(const PulseModel *m, float *state, uint32_t tok, float *out_hnorm, float *scratch) {
    uint32_t d = m->d_model, H = m->n_heads, hd = d / H, dff = m->d_ff;
    float inv_norm = m->householder ? 1.0f : (1.0f / ((float)hd + 1.0f));
    float beta_span = m->householder ? 1.92f : 0.46f;
    float *h = scratch;
    float *xn = h + d;
    float *k_raw = xn + d;
    float *k = k_raw + d;
    float *v = k + d;
    float *q_raw = v + d;
    float *q = q_raw + d;
    float *a_raw = q + d;
    float *b_raw = a_raw + d;
    float *read_y = b_raw + d;
    float *proj = read_y + d;
    float *g_vec = proj + d;
    float *u_vec = g_vec + (dff > 0 ? dff : 1);

    memcpy(h, m->embed + (size_t)(tok % m->vocab_size) * d, d * sizeof(float));
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const TernaryLayer *lay = &m->layers[l];
        rmsnorm(h, xn, d);
        bitlinear_matvec(&lay->w_k, xn, k_raw);
        rmsnorm(k_raw, k, d);
        bitlinear_matvec(&lay->w_v, xn, v);
        bitlinear_matvec(&lay->w_q, xn, q_raw);
        rmsnorm(q_raw, q, d);
        bitlinear_matvec(&lay->w_alpha, xn, a_raw);
        bitlinear_matvec(&lay->w_beta, xn, b_raw);

        float *lstate = state + (size_t)l * H * hd * hd;
        for (uint32_t hi = 0; hi < H; hi++) {
            float *S = lstate + (size_t)hi * hd * hd;
            uint32_t off = hi * hd;
            float h_bias = 1.8f - (float)hi * 0.45f;
            float k_scale = 1.0f;
            if (m->householder) {
                float ksq = 0.0f;
                for (uint32_t c = 0; c < hd; c++) ksq += k[off + c] * k[off + c];
                k_scale = 1.0f / sqrtf(ksq + 1e-6f);
            }
            for (uint32_t r = 0; r < hd; r++) {
                float *row = S + (size_t)r * hd;
                float pred = 0.0f;
                for (uint32_t c = 0; c < hd; c++) pred += row[c] * (k[off + c] * k_scale);
                float alpha = 0.2f + 0.78f * sigmoidf(a_raw[off + r] + h_bias);
                float beta = 0.04f + beta_span * sigmoidf(b_raw[off + r]);
                float err = v[off + r] - pred;
                float q_acc = 0.0f;
                for (uint32_t c = 0; c < hd; c++) {
                    float u = alpha * row[c] + beta * err * (k[off + c] * k_scale) * inv_norm;
                    if (u > 8.0f) u = 8.0f;
                    else if (u < -8.0f) u = -8.0f;
                    row[c] = u;
                    q_acc += u * q[off + c];
                }
                read_y[off + r] = q_acc * sigmoidf(q_acc);
            }
        }
        bitlinear_matvec(&lay->w_out, read_y, proj);
        for (uint32_t j = 0; j < d; j++) h[j] += proj[j];

        if (dff > 0) {
            rmsnorm(h, xn, d);
            bitlinear_matvec(&lay->w_gate, xn, g_vec);
            bitlinear_matvec(&lay->w_up, xn, u_vec);
            for (uint32_t j = 0; j < dff; j++) g_vec[j] = (g_vec[j] * sigmoidf(g_vec[j])) * u_vec[j];
            bitlinear_matvec(&lay->w_down, g_vec, proj);
            for (uint32_t j = 0; j < d; j++) h[j] += proj[j];
        }
    }
    rmsnorm(h, out_hnorm, d);
}

static void apply_conv1d_io_inplace(float *seq, size_t n, uint32_t d) {
    float *tmp = (float *)malloc(n * d * sizeof(float));
    for (size_t t = 0; t < n; t++) {
        for (uint32_t j = 0; j < d; j++) {
            float c = 0.50f * seq[t * d + j];
            if (t > 0) c += 0.25f * seq[(t - 1) * d + j];
            if (t + 1 < n) c += 0.25f * seq[(t + 1) * d + j];
            tmp[t * d + j] = c;
        }
    }
    memcpy(seq, tmp, n * d * sizeof(float));
    free(tmp);
}

static void apply_shortconv3_inplace(float *xn, const float *wconv, size_t n, uint32_t d) {
    float *tmp = (float *)malloc(n * d * sizeof(float));
    const float *w0 = wconv;
    const float *w1 = wconv + d;
    const float *w2 = wconv + (size_t)2 * d;
    for (size_t t = 0; t < n; t++) {
        const float *cur = xn + t * d;
        const float *prv = (t > 0) ? (xn + (t - 1) * d) : NULL;
        const float *nxt = (t + 1 < n) ? (xn + (t + 1) * d) : NULL;
        float *dst = tmp + t * d;
        for (uint32_t j = 0; j < d; j++) {
            float v = (1.0f + w1[j]) * cur[j];
            if (prv) v += w0[j] * prv[j];
            if (nxt) v += w2[j] * nxt[j];
            dst[j] = v;
        }
    }
    memcpy(xn, tmp, n * d * sizeof(float));
    free(tmp);
}

static void pool_v5_attn_4band_l2(const float *h_seq, const float *q_pool, size_t n, uint32_t d,
                                  float pool_mean_w, float *out_vec) {
    const uint32_t blo[4] = {0u, 128u, 256u, 512u};
    const uint32_t bhi[4] = {128u, 256u, 512u, 768u};
    const float isq[4] = {0.0883883476f, 0.0883883476f, 0.0625f, 0.0625f};
    float *alpha = (float *)malloc((size_t)4 * n * sizeof(float));
    for (int k = 0; k < 4; k++) {
        uint32_t lo = blo[k], hi = (bhi[k] <= d) ? bhi[k] : d;
        float *ak = alpha + (size_t)k * n;
        float mx = -1e30f;
        for (size_t t = 0; t < n; t++) {
            const float *ht = h_seq + t * d;
            float dot = 0.0f;
            for (uint32_t j = lo; j < hi; j++) dot += ht[j] * q_pool[j];
            float lg = dot * isq[k];
            ak[t] = lg;
            if (lg > mx) mx = lg;
        }
        float sum = 0.0f;
        for (size_t t = 0; t < n; t++) {
            float e = expf(ak[t] - mx);
            ak[t] = e;
            sum += e;
        }
        float inv_s = 1.0f / (sum + 1e-12f);
        for (size_t t = 0; t < n; t++) ak[t] *= inv_s;
    }
    float mw = pool_mean_w < 0.0f ? 0.0f : (pool_mean_w > 1.0f ? 1.0f : pool_mean_w);
    float xw = 1.0f - mw;
    float sq = 0.0f;
    for (uint32_t j = 0; j < d; j++) {
        int k = (j < 128u) ? 0 : ((j < 256u) ? 1 : ((j < 512u) ? 2 : 3));
        const float *ak = alpha + (size_t)k * n;
        float acc = 0.0f, mx = -1e30f;
        for (size_t t = 0; t < n; t++) {
            float v = h_seq[t * d + j];
            acc += ak[t] * v;
            if (v > mx) mx = v;
        }
        float val = mw * acc + xw * mx;
        out_vec[j] = val;
        sq += val * val;
    }
    free(alpha);
    if (sq > 1e-12f) {
        float inv_norm = 1.0f / sqrtf(sq + 1e-8f);
        for (uint32_t j = 0; j < d; j++) out_vec[j] *= inv_norm;
    }
}

/* Full-sequence Split-Head Untied Bidirectional `Bi-Head Tri-LDS v4/v5` (+ optional `Conv1D_IO` / `k=3 short-conv`)
 * Accelerated with Batched 2-Trit Nibble `T-MAC` SIMD (`8` tokens/load AVX2, `4` tokens/load ARM64 NEON)! */
static void forward_sequence_bihead(const PulseModel *m, const uint32_t *pids, size_t n,
                                    float *out_seq, float *scratch) {
    (void)scratch;
    uint32_t d = m->d_model, H = m->n_heads, hd = d / H, dff = m->d_ff;
    uint32_t h_half = H >> 1;
    float inv_norm = m->householder ? 1.0f : (1.0f / ((float)hd + 1.0f));
    float beta_span = m->householder ? 1.92f : 0.46f;
    uint32_t max_cols = dff > d ? dff : d;
    int can_tmac = ((d & 3u) == 0u) && (dff == 0 || (dff & 3u) == 0u);

    float *XN = (float *)malloc(n * d * sizeof(float));
    float *K = (float *)malloc(n * d * sizeof(float));
    float *V = (float *)malloc(n * d * sizeof(float));
    float *Q = (float *)malloc(n * d * sizeof(float));
    float *A = (float *)malloc(n * d * sizeof(float));
    float *B = (float *)malloc(n * d * sizeof(float));
    float *Y = (float *)malloc(n * d * sizeof(float));
    float *PROJ = (float *)malloc(n * d * sizeof(float));
    float *SWI_G = dff > 0 ? (float *)malloc(n * dff * sizeof(float)) : NULL;
    float *SWI_U = dff > 0 ? (float *)malloc(n * dff * sizeof(float)) : NULL;
    float *S = (float *)malloc((size_t)H * hd * hd * sizeof(float));
    float *lut_lo = can_tmac ? (float *)malloc((size_t)(max_cols >> 2) * 16u * TMAC_K * sizeof(float)) : NULL;
    float *lut_hi = can_tmac ? (float *)malloc((size_t)(max_cols >> 2) * 16u * TMAC_K * sizeof(float)) : NULL;

    for (size_t t = 0; t < n; t++) {
        memcpy(out_seq + t * d, m->embed + (size_t)(pids[t] % m->vocab_size) * d, d * sizeof(float));
    }
    if (m->conv1d_io) apply_conv1d_io_inplace(out_seq, n, d);
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const TernaryLayer *lay = &m->layers[l];
        for (size_t t = 0; t < n; t++) rmsnorm(out_seq + t * d, XN + t * d, d);
        if (m->use_v5 && lay->w_conv) apply_shortconv3_inplace(XN, lay->w_conv, n, d);
        if (can_tmac) {
            for (size_t t0 = 0; t0 < n; t0 += TMAC_K) {
                size_t cnt = (n - t0) < TMAC_K ? (n - t0) : TMAC_K;
                tmac_build_batch_lut(XN + t0 * d, d, cnt, lut_lo, lut_hi);
                bitlinear_tmac_batch(&lay->w_k, lut_lo, lut_hi, K + t0 * d, d, cnt);
                bitlinear_tmac_batch(&lay->w_v, lut_lo, lut_hi, V + t0 * d, d, cnt);
                bitlinear_tmac_batch(&lay->w_q, lut_lo, lut_hi, Q + t0 * d, d, cnt);
                bitlinear_tmac_batch(&lay->w_alpha, lut_lo, lut_hi, A + t0 * d, d, cnt);
                bitlinear_tmac_batch(&lay->w_beta, lut_lo, lut_hi, B + t0 * d, d, cnt);
            }
            for (size_t t = 0; t < n; t++) {
                rmsnorm(K + t * d, K + t * d, d);
                rmsnorm(Q + t * d, Q + t * d, d);
            }
        } else {
            for (size_t t = 0; t < n; t++) {
                bitlinear_matvec(&lay->w_k, XN + t * d, K + t * d); rmsnorm(K + t * d, K + t * d, d);
                bitlinear_matvec(&lay->w_v, XN + t * d, V + t * d);
                bitlinear_matvec(&lay->w_q, XN + t * d, Q + t * d); rmsnorm(Q + t * d, Q + t * d, d);
                bitlinear_matvec(&lay->w_alpha, XN + t * d, A + t * d);
                bitlinear_matvec(&lay->w_beta, XN + t * d, B + t * d);
            }
        }
        memset(S, 0, (size_t)H * hd * hd * sizeof(float));
        for (uint32_t hi = 0; hi < H; hi++) {
            int is_bwd = m->bi_head && (hi >= h_half);
            float *Sh = S + (size_t)hi * hd * hd;
            uint32_t off = hi * hd;
            float h_bias = 1.8f - (float)hi * 0.45f;
            for (size_t s = 0; s < n; s++) {
                size_t t = is_bwd ? (n - 1 - s) : s;
                const float *kt = K + t * d + off;
                const float *vt = V + t * d + off;
                const float *qt = Q + t * d + off;
                const float *at = A + t * d + off;
                const float *bt = B + t * d + off;
                float *yt = Y + t * d + off;
                float k_scale = 1.0f;
                if (m->householder) {
                    float ksq = 0.0f;
                    for (uint32_t c = 0; c < hd; c++) ksq += kt[c] * kt[c];
                    k_scale = 1.0f / sqrtf(ksq + 1e-6f);
                }
                for (uint32_t r = 0; r < hd; r++) {
                    float *row = Sh + (size_t)r * hd;
                    float pred = 0.0f;
                    for (uint32_t c = 0; c < hd; c++) pred += row[c] * (kt[c] * k_scale);
                    float alpha = 0.2f + 0.78f * sigmoidf(at[r] + h_bias);
                    float beta = 0.04f + beta_span * sigmoidf(bt[r]);
                    float err = vt[r] - pred;
                    float q_acc = 0.0f;
                    for (uint32_t c = 0; c < hd; c++) {
                        float u = alpha * row[c] + beta * err * (kt[c] * k_scale) * inv_norm;
                        if (u > 8.0f) u = 8.0f;
                        else if (u < -8.0f) u = -8.0f;
                        row[c] = u;
                        q_acc += u * qt[c];
                    }
                    yt[r] = q_acc * sigmoidf(q_acc);
                }
            }
        }
        if (can_tmac) {
            for (size_t t0 = 0; t0 < n; t0 += TMAC_K) {
                size_t cnt = (n - t0) < TMAC_K ? (n - t0) : TMAC_K;
                tmac_build_batch_lut(Y + t0 * d, d, cnt, lut_lo, lut_hi);
                bitlinear_tmac_batch(&lay->w_out, lut_lo, lut_hi, PROJ + t0 * d, d, cnt);
            }
            for (size_t i = 0; i < n * d; i++) out_seq[i] += PROJ[i];
            if (dff > 0) {
                for (size_t t = 0; t < n; t++) rmsnorm(out_seq + t * d, XN + t * d, d);
                for (size_t t0 = 0; t0 < n; t0 += TMAC_K) {
                    size_t cnt = (n - t0) < TMAC_K ? (n - t0) : TMAC_K;
                    tmac_build_batch_lut(XN + t0 * d, d, cnt, lut_lo, lut_hi);
                    bitlinear_tmac_batch(&lay->w_gate, lut_lo, lut_hi, SWI_G + t0 * dff, dff, cnt);
                    bitlinear_tmac_batch(&lay->w_up, lut_lo, lut_hi, SWI_U + t0 * dff, dff, cnt);
                }
                for (size_t i = 0; i < n * dff; i++) {
                    float g = SWI_G[i];
                    SWI_G[i] = (g * sigmoidf(g)) * SWI_U[i];
                }
                for (size_t t0 = 0; t0 < n; t0 += TMAC_K) {
                    size_t cnt = (n - t0) < TMAC_K ? (n - t0) : TMAC_K;
                    tmac_build_batch_lut(SWI_G + t0 * dff, dff, cnt, lut_lo, lut_hi);
                    bitlinear_tmac_batch(&lay->w_down, lut_lo, lut_hi, PROJ + t0 * d, d, cnt);
                }
                for (size_t i = 0; i < n * d; i++) out_seq[i] += PROJ[i];
            }
        } else {
            for (size_t t = 0; t < n; t++) {
                float *ht = out_seq + t * d;
                bitlinear_matvec(&lay->w_out, Y + t * d, PROJ + t * d);
                for (uint32_t j = 0; j < d; j++) ht[j] += PROJ[t * d + j];
                if (dff > 0) {
                    rmsnorm(ht, XN + t * d, d);
                    bitlinear_matvec(&lay->w_gate, XN + t * d, SWI_G + t * dff);
                    bitlinear_matvec(&lay->w_up, XN + t * d, SWI_U + t * dff);
                    for (uint32_t j = 0; j < dff; j++) SWI_G[t * dff + j] = (SWI_G[t * dff + j] * sigmoidf(SWI_G[t * dff + j])) * SWI_U[t * dff + j];
                    bitlinear_matvec(&lay->w_down, SWI_G + t * dff, PROJ + t * d);
                    for (uint32_t j = 0; j < d; j++) ht[j] += PROJ[t * d + j];
                }
            }
        }
    }
    if (m->conv1d_io) apply_conv1d_io_inplace(out_seq, n, d);
    for (size_t t = 0; t < n; t++) {
        rmsnorm(out_seq + t * d, out_seq + t * d, d);
    }
    free(lut_hi); free(lut_lo); free(S); free(SWI_U); free(SWI_G); free(PROJ); free(Y); free(B); free(A); free(Q); free(V); free(K); free(XN);
}

static uint32_t forward_step(const PulseModel *m, float *state, uint32_t tok, float *logits, float *scratch) {
    float *xn = scratch + m->d_model;
    forward_step_hidden(m, state, tok, xn, scratch);
    int8_matvec(&m->lm_head, xn, logits);
    uint32_t best = 0;
    float best_v = logits[0] + m->lm_bias[0];
    for (uint32_t i = 0; i < m->vocab_size; i++) {
        logits[i] += m->lm_bias[i];
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

static size_t embed_text_vec(const PulseModel *m, const BtokVocab *btok, int has_btok,
                             const char *text, float *state, size_t state_n,
                             float *out_vec, float *scratch, int bidir, float pool_mean_w) {
    memset(state, 0, state_n * sizeof(float));
    memset(out_vec, 0, m->d_model * sizeof(float));
    size_t plen = strlen(text);
    uint32_t *pids = (uint32_t *)malloc((plen + 1) * sizeof(uint32_t));
    size_t n = plen;
    if (has_btok) n = encode_btok(btok, text, pids);
    else for (size_t i = 0; i < plen; i++) pids[i] = (uint8_t)text[i];
    if (n == 0) { free(pids); return 0; }
    float *max_acc = (float *)malloc(m->d_model * sizeof(float));
    for (uint32_t j = 0; j < m->d_model; j++) max_acc[j] = -1e30f;

    if (m->bi_head || m->conv1d_io || m->use_v5) {
        float *h_seq = (float *)malloc(n * m->d_model * sizeof(float));
        forward_sequence_bihead(m, pids, n, h_seq, scratch);
        if (m->use_v5 && m->q_pool) {
            pool_v5_attn_4band_l2(h_seq, m->q_pool, n, m->d_model, pool_mean_w, out_vec);
            free(h_seq);
            free(max_acc);
            free(pids);
            return n;
        }
        for (size_t i = 0; i < n; i++) {
            const float *hi = h_seq + i * m->d_model;
            for (uint32_t j = 0; j < m->d_model; j++) {
                out_vec[j] += hi[j];
                if (hi[j] > max_acc[j]) max_acc[j] = hi[j];
            }
        }
        free(h_seq);
    } else {
        float *hnorm = (float *)malloc(m->d_model * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            forward_step_hidden(m, state, pids[i], hnorm, scratch);
            for (uint32_t j = 0; j < m->d_model; j++) {
                out_vec[j] += hnorm[j];
                if (hnorm[j] > max_acc[j]) max_acc[j] = hnorm[j];
            }
        }
        if (bidir) {
            memset(state, 0, state_n * sizeof(float));
            for (size_t i = 0; i < n; i++) {
                forward_step_hidden(m, state, pids[n - 1 - i], hnorm, scratch);
                for (uint32_t j = 0; j < m->d_model; j++) {
                    out_vec[j] += hnorm[j];
                    if (hnorm[j] > max_acc[j]) max_acc[j] = hnorm[j];
                }
            }
        }
        free(hnorm);
    }
    free(pids);
    float inv_n = 1.0f / (float)((!m->bi_head && bidir) ? (2 * n) : n);
    float mw = pool_mean_w < 0.0f ? 0.0f : (pool_mean_w > 1.0f ? 1.0f : pool_mean_w);
    float xw = 1.0f - mw;
    float sq = 0.0f;
    for (uint32_t j = 0; j < m->d_model; j++) {
        float val = mw * (out_vec[j] * inv_n) + xw * max_acc[j];
        out_vec[j] = val;
        sq += val * val;
    }
    free(max_acc);
    if (sq > 1e-12f) {
        float inv_norm = 1.0f / sqrtf(sq);
        for (uint32_t j = 0; j < m->d_model; j++) out_vec[j] *= inv_norm;
    }
    return n;
}

/* Native `Pulse-ColLDS` Multi-Vector Encoder: single-vector (`d_model`) + `K <= max_k` L2-normalized `lm_dim` landmarks in ONE O(N) pass! */
static size_t embed_text_collds(const PulseModel *m, const BtokVocab *btok, int has_btok,
                                const char *text, float *state, size_t state_n,
                                float *out_single, float *out_lm, uint32_t max_k, uint32_t lm_dim, uint32_t lm_off,
                                uint32_t *out_k, float *scratch, float pool_mean_w) {
    memset(state, 0, state_n * sizeof(float));
    memset(out_single, 0, m->d_model * sizeof(float));
    *out_k = 0;
    size_t plen = strlen(text);
    uint32_t *pids = (uint32_t *)malloc((plen + 1) * sizeof(uint32_t));
    size_t n = plen;
    if (has_btok) n = encode_btok(btok, text, pids);
    else for (size_t i = 0; i < plen; i++) pids[i] = (uint8_t)text[i];
    if (n == 0) { free(pids); return 0; }
    uint32_t d = m->d_model;
    float *h_seq = (float *)malloc(n * d * sizeof(float));
    if (m->bi_head || m->conv1d_io || m->use_v5) {
        forward_sequence_bihead(m, pids, n, h_seq, scratch);
    } else {
        for (size_t i = 0; i < n; i++) forward_step_hidden(m, state, pids[i], h_seq + i * d, scratch);
    }
    free(pids);
    if (m->use_v5 && m->q_pool) {
        pool_v5_attn_4band_l2(h_seq, m->q_pool, n, d, pool_mean_w, out_single);
    } else {
        float *max_acc = (float *)malloc(d * sizeof(float));
        for (uint32_t j = 0; j < d; j++) max_acc[j] = -1e30f;
        for (size_t i = 0; i < n; i++) {
            const float *hi = h_seq + i * d;
            for (uint32_t j = 0; j < d; j++) {
                out_single[j] += hi[j];
                if (hi[j] > max_acc[j]) max_acc[j] = hi[j];
            }
        }
        float inv_n = 1.0f / (float)n;
        float mw = pool_mean_w < 0.0f ? 0.0f : (pool_mean_w > 1.0f ? 1.0f : pool_mean_w);
        float xw = 1.0f - mw;
        float sq = 0.0f;
        for (uint32_t j = 0; j < d; j++) {
            float val = mw * (out_single[j] * inv_n) + xw * max_acc[j];
            out_single[j] = val;
            sq += val * val;
        }
        free(max_acc);
        if (sq > 1e-12f) {
            float inv_norm = 1.0f / sqrtf(sq + 1e-8f);
            for (uint32_t j = 0; j < d; j++) out_single[j] *= inv_norm;
        }
    }
    uint32_t k_lim = max_k < 1 ? 1 : (max_k > 32 ? 32 : max_k);
    uint32_t off = (lm_off < d) ? lm_off : 0u;
    uint32_t md = lm_dim < 16 ? 16 : (lm_dim > (d - off) ? (d - off) : lm_dim);
    uint32_t n_seg = (uint32_t)(n < (size_t)k_lim ? n : (size_t)k_lim);
    *out_k = n_seg;
    for (uint32_t s = 0; s < n_seg; s++) {
        size_t t0 = ((size_t)s * n) / n_seg;
        size_t t1 = ((size_t)(s + 1) * n) / n_seg;
        if (t1 <= t0) t1 = t0 + 1;
        float inv = 1.0f / (float)(t1 - t0);
        float *dst = out_lm + (size_t)s * md;
        float lsq = 0.0f;
        for (uint32_t j = 0; j < md; j++) {
            float acc = 0.0f;
            for (size_t t = t0; t < t1; t++) acc += h_seq[t * d + off + j];
            float v = acc * inv;
            dst[j] = v;
            lsq += v * v;
        }
        if (lsq > 1e-12f) {
            float inv_ln = 1.0f / sqrtf(lsq + 1e-8f);
            for (uint32_t j = 0; j < md; j++) dst[j] *= inv_ln;
        }
    }
    free(h_seq);
    return n;
}

static float collds_maxsim_c(const float *q_lm, uint32_t qk, const float *d_lm, uint32_t dk, uint32_t md) {
    if (qk == 0 || dk == 0) return 0.0f;
    float sum = 0.0f;
    for (uint32_t i = 0; i < qk; i++) {
        const float *qv = q_lm + (size_t)i * md;
        float best = -1e30f;
        for (uint32_t j = 0; j < dk; j++) {
            const float *dv = d_lm + (size_t)j * md;
            float dot = 0.0f;
            for (uint32_t k = 0; k < md; k++) dot += qv[k] * dv[k];
            if (dot > best) best = dot;
        }
        sum += best;
    }
    return sum / (float)qk;
}

static float json_extract_f32(const char *json, const char *key, float def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    if ((*p < '0' || *p > '9') && *p != '-' && *p != '.') return def_val;
    return strtof(p, NULL);
}

/* =========================================================================
 * SIMD-Accelerated HTTP/1.1 Server (`--serve <port>`):
 *   GET  /health
 *   POST /v1/embeddings  (OpenAI-compatible + Matryoshka `dimensions`!)
 *   POST /api/embed      (Ollama/VaultIR-compatible alias!)
 * ========================================================================= */
static int json_parse_string_at(const char **pp, char *out, size_t cap) {
    const char *p = *pp;
    if (*p != '"') return 0;
    p++;
    size_t w = 0;
    while (*p && *p != '"') {
        char ch;
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') ch = '\n';
            else if (*p == 'r') ch = '\r';
            else if (*p == 't') ch = '\t';
            else ch = *p;
            p++;
        } else {
            ch = *p++;
        }
        if (w + 1 < cap) out[w++] = ch;
    }
    if (*p == '"') p++;
    out[w] = '\0';
    *pp = p;
    return 1;
}

/* Extracts either `"input":"str"` OR `"input":["str0","str1",...]` (up to max_items). */
static int json_extract_inputs(const char *json, const char *key, char **items, size_t item_cap, int max_items) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    if (*p == '"') {
        if (json_parse_string_at(&p, items[0], item_cap)) return 1;
        return 0;
    }
    if (*p == '[') {
        p++;
        int count = 0;
        while (*p && count < max_items) {
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n') p++;
            if (*p == ']' || *p == '\0') break;
            if (*p == '"') {
                if (json_parse_string_at(&p, items[count], item_cap)) count++;
            } else {
                break;
            }
        }
        return count;
    }
    return 0;
}

static uint32_t json_extract_u32(const char *json, const char *key, uint32_t def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n') p++;
    if (*p < '0' || *p > '9') return def_val;
    return (uint32_t)strtoul(p, NULL, 10);
}

static void send_all(sock_t fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(fd, buf + sent, (int)(len - sent), 0);
        if (n <= 0) break;
        sent += (size_t)n;
    }
}

static void send_http_json(sock_t fd, int code, const char *status, const char *body) {
    size_t blen = strlen(body);
    char hdr[384];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "X-PulseNet-Backend: %s-%dT\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        code, status, blen,
        PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads);
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, body, blen);
}

static int run_http_server(
    const PulseModel *m,
    const BtokVocab *btok,
    int has_btok,
    const char *model_path,
    int port,
    int bidir,
    float *state,
    size_t state_n,
    float *scratch
) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup failed\n");
        return 3;
    }
#endif
    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == SOCK_INVALID) {
        fprintf(stderr, "socket() failed\n");
        return 4;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 16) != 0) {
        fprintf(stderr, "bind/listen on 127.0.0.1:%d failed\n", port);
        sock_close(srv);
        return 5;
    }
    printf("PulseNet Edge SIMD Server (%s %dT) listening on http://127.0.0.1:%d\n",
           PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads, port);
    printf("  Model: %s (vocab=%u, d=%u, L=%u, H=%u, O(1) state=%zu B)\n",
           model_path, m->vocab_size, m->d_model, m->n_layers, m->n_heads, state_n * sizeof(float));
    fflush(stdout);

    const size_t REQ_CAP = 524288;
    const size_t ITEM_CAP = 16384;
    const int MAX_BATCH = 64;
    const size_t RESP_CAP = 1048576;
    char *req = (char *)malloc(REQ_CAP);
    char **items = (char **)malloc((size_t)MAX_BATCH * sizeof(char *));
    for (int bi = 0; bi < MAX_BATCH; bi++) items[bi] = (char *)malloc(ITEM_CAP);
    char *resp = (char *)malloc(RESP_CAP);
    float *vec = (float *)malloc((size_t)m->d_model * sizeof(float));

    for (;;) {
        sock_t cli = accept(srv, NULL, NULL);
        if (cli == SOCK_INVALID) continue;
        size_t total = 0;
        size_t content_len = 0;
        char *body_ptr = NULL;
        while (total + 1 < REQ_CAP) {
            int n = recv(cli, req + total, (int)(REQ_CAP - 1 - total), 0);
            if (n <= 0) break;
            total += (size_t)n;
            req[total] = '\0';
            if (!body_ptr) {
                char *sep = strstr(req, "\r\n\r\n");
                if (sep) {
                    body_ptr = sep + 4;
                    char *cl = strstr(req, "Content-Length:");
                    if (!cl) cl = strstr(req, "content-length:");
                    if (cl && cl < sep) content_len = (size_t)strtoul(cl + 15, NULL, 10);
                }
            }
            if (body_ptr && (total - (size_t)(body_ptr - req)) >= content_len) break;
        }
        if (total == 0) {
            sock_close(cli);
            continue;
        }
        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            snprintf(
                resp, RESP_CAP,
                "{\"status\":\"ok\",\"engine\":\"pulsenet-edge\",\"arch\":\"Bi-Head-Tri-LDS-v5-Hybrid-1.58bit\","
                "\"version\":\"1.5.0\",\"collds\":true,\"tmac_simd\":true,\"bi_head\":%s,\"householder\":%s,\"use_v5\":%s,\"backend\":\"%s-%dT\",\"vocab_size\":%u,\"d_model\":%u,"
                "\"n_layers\":%u,\"n_heads\":%u,\"o1_state_bytes\":%zu,\"kv_cache_bytes\":0}",
                m->bi_head ? "true" : "false", m->householder ? "true" : "false", m->use_v5 ? "true" : "false",
                PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads,
                m->vocab_size, m->d_model, m->n_layers, m->n_heads, state_n * sizeof(float));
            send_http_json(cli, 200, "OK", resp);
        } else if (strcmp(method, "POST") == 0 &&
                   (strcmp(path, "/v1/embeddings") == 0 || strcmp(path, "/api/embed") == 0) &&
                   body_ptr) {
            int n_items = json_extract_inputs(body_ptr, "input", items, ITEM_CAP, MAX_BATCH);
            if (n_items <= 0) { items[0][0] = '\0'; n_items = 1; }
            uint32_t req_dim = json_extract_u32(body_ptr, "dimensions", 0);
            uint32_t out_dim = (req_dim > 0 && req_dim < m->d_model) ? req_dim : m->d_model;
            int req_bidir = bidir || (strstr(body_ptr, "\"bidirectional\":true") != NULL) || (strstr(body_ptr, "\"bidirectional\": true") != NULL);
            float pool_w = m->bi_head ? 0.90f : 1.00f;
            if (strstr(body_ptr, "meanmax90") != NULL) pool_w = 0.90f;
            else if (strstr(body_ptr, "meanmax75") != NULL) pool_w = 0.75f;
            else if (strstr(body_ptr, "\"mean\"") != NULL) pool_w = 1.00f;
            size_t total_toks = 0;
            size_t pos = (size_t)snprintf(resp, RESP_CAP, "{\"object\":\"list\",\"data\":[");
            for (int bi = 0; bi < n_items && pos + 64 < RESP_CAP; bi++) {
                size_t ntok = embed_text_vec(m, btok, has_btok, items[bi], state, state_n, vec, scratch, req_bidir, pool_w);
                total_toks += ntok;
                if (out_dim < m->d_model) {
                    float sq = 0.0f;
                    for (uint32_t i = 0; i < out_dim; i++) sq += vec[i] * vec[i];
                    if (sq > 1e-12f) {
                        float inv = 1.0f / sqrtf(sq);
                        for (uint32_t i = 0; i < out_dim; i++) vec[i] *= inv;
                    }
                }
                pos += (size_t)snprintf(
                    resp + pos, RESP_CAP - pos,
                    "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":[",
                    bi ? "," : "", bi);
                for (uint32_t i = 0; i < out_dim && pos + 32 < RESP_CAP; i++) {
                    pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s%.5f", i ? "," : "", vec[i]);
                }
                pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "]}");
            }
            snprintf(
                resp + pos, RESP_CAP - pos,
                "],\"model\":\"pulse-embed-edge\",\"usage\":{\"prompt_tokens\":%zu,\"total_tokens\":%zu},\"dimensions\":%u}",
                total_toks, total_toks, out_dim);
            send_http_json(cli, 200, "OK", resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/collds") == 0 && body_ptr) {
            int n_items = json_extract_inputs(body_ptr, "input", items, ITEM_CAP, MAX_BATCH);
            if (n_items <= 0) { items[0][0] = '\0'; n_items = 1; }
            uint32_t max_k = json_extract_u32(body_ptr, "max_k", 16);
            if (max_k < 1) max_k = 1; else if (max_k > 32) max_k = 32;
            uint32_t lm_off = json_extract_u32(body_ptr, "landmark_offset", 0);
            if (lm_off >= m->d_model) lm_off = 0;
            uint32_t lm_dim = json_extract_u32(body_ptr, "landmark_dim", 256);
            if (lm_dim < 16) lm_dim = 16; else if (lm_dim > m->d_model - lm_off) lm_dim = m->d_model - lm_off;
            float *lm_buf = (float *)malloc((size_t)max_k * lm_dim * sizeof(float));
            size_t total_toks = 0;
            size_t pos = (size_t)snprintf(resp, RESP_CAP, "{\"object\":\"list\",\"data\":[");
            for (int bi = 0; bi < n_items && pos + 128 < RESP_CAP; bi++) {
                uint32_t k_out = 0;
                total_toks += embed_text_collds(m, btok, has_btok, items[bi], state, state_n, vec, lm_buf, max_k, lm_dim, lm_off, &k_out, scratch, 0.90f);
                pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s{\"object\":\"collds\",\"index\":%d,\"embedding\":[", bi ? "," : "", bi);
                for (uint32_t i = 0; i < m->d_model && pos + 24 < RESP_CAP; i++)
                    pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s%.4f", i ? "," : "", vec[i]);
                pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "],\"num_landmarks\":%u,\"landmark_dim\":%u,\"landmarks\":[", k_out, lm_dim);
                for (uint32_t s = 0; s < k_out && pos + 32 < RESP_CAP; s++) {
                    pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s[", s ? "," : "");
                    for (uint32_t j = 0; j < lm_dim && pos + 24 < RESP_CAP; j++)
                        pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s%.4f", j ? "," : "", lm_buf[(size_t)s * lm_dim + j]);
                    pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "]");
                }
                pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "]}");
            }
            free(lm_buf);
            snprintf(resp + pos, RESP_CAP - pos, "],\"model\":\"pulse-embed-edge\",\"usage\":{\"prompt_tokens\":%zu,\"total_tokens\":%zu}}", total_toks, total_toks);
            send_http_json(cli, 200, "OK", resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/collds/score") == 0 && body_ptr) {
            char *q_str = (char *)malloc(ITEM_CAP);
            q_str[0] = '\0';
            char *q_arr[1] = { q_str };
            json_extract_inputs(body_ptr, "query", q_arr, ITEM_CAP, 1);
            int n_docs = json_extract_inputs(body_ptr, "documents", items, ITEM_CAP, MAX_BATCH);
            float alpha = json_extract_f32(body_ptr, "alpha", 0.40f);
            if (alpha < 0.0f) alpha = 0.0f; else if (alpha > 1.0f) alpha = 1.0f;
            uint32_t max_k = json_extract_u32(body_ptr, "max_k", 16);
            if (max_k < 1) max_k = 1; else if (max_k > 32) max_k = 32;
            uint32_t lm_off = json_extract_u32(body_ptr, "landmark_offset", 0);
            if (lm_off >= m->d_model) lm_off = 0;
            uint32_t lm_dim = json_extract_u32(body_ptr, "landmark_dim", 256);
            if (lm_dim < 16) lm_dim = 16; else if (lm_dim > m->d_model - lm_off) lm_dim = m->d_model - lm_off;
            float *q_sv = (float *)malloc((size_t)m->d_model * sizeof(float));
            float *q_lm = (float *)malloc((size_t)max_k * lm_dim * sizeof(float));
            float *d_lm = (float *)malloc((size_t)max_k * lm_dim * sizeof(float));
            uint32_t qk = 0;
            size_t total_toks = embed_text_collds(m, btok, has_btok, q_str, state, state_n, q_sv, q_lm, max_k, lm_dim, lm_off, &qk, scratch, 0.90f);
            int idxs[64]; float hybs[64], sgls[64], mss[64];
            for (int i = 0; i < n_docs; i++) {
                uint32_t dk = 0;
                total_toks += embed_text_collds(m, btok, has_btok, items[i], state, state_n, vec, d_lm, max_k, lm_dim, lm_off, &dk, scratch, 0.90f);
                float sdot = 0.0f;
                for (uint32_t j = 0; j < m->d_model; j++) sdot += q_sv[j] * vec[j];
                float ms = collds_maxsim_c(q_lm, qk, d_lm, dk, lm_dim);
                idxs[i] = i; sgls[i] = sdot; mss[i] = ms; hybs[i] = alpha * sdot + (1.0f - alpha) * ms;
            }
            for (int i = 1; i < n_docs; i++) {
                int j = i;
                while (j > 0 && hybs[j] > hybs[j - 1]) {
                    int ti = idxs[j]; idxs[j] = idxs[j - 1]; idxs[j - 1] = ti;
                    float th = hybs[j]; hybs[j] = hybs[j - 1]; hybs[j - 1] = th;
                    float ts = sgls[j]; sgls[j] = sgls[j - 1]; sgls[j - 1] = ts;
                    float tm = mss[j]; mss[j] = mss[j - 1]; mss[j - 1] = tm;
                    j--;
                }
            }
            size_t pos = (size_t)snprintf(resp, RESP_CAP, "{\"object\":\"collds_ranking\",\"model\":\"pulse-embed-edge\",\"alpha\":%.3f,\"query_landmarks\":%u,\"landmark_dim\":%u,\"results\":[", alpha, qk, lm_dim);
            for (int r = 0; r < n_docs && pos + 128 < RESP_CAP; r++) {
                pos += (size_t)snprintf(resp + pos, RESP_CAP - pos, "%s{\"index\":%d,\"hybrid_score\":%.4f,\"single_score\":%.4f,\"maxsim_score\":%.4f}", r ? "," : "", idxs[r], hybs[r], sgls[r], mss[r]);
            }
            snprintf(resp + pos, RESP_CAP - pos, "],\"usage\":{\"total_tokens\":%zu}}", total_toks);
            free(d_lm); free(q_lm); free(q_sv); free(q_str);
            send_http_json(cli, 200, "OK", resp);
        } else {
            send_http_json(cli, 404, "Not Found", "{\"error\":\"Unknown endpoint\"}");
        }
        sock_close(cli);
    }
    free(vec);
    free(resp);
    for (int bi = 0; bi < MAX_BATCH; bi++) free(items[bi]);
    free(items);
    free(req);
    sock_close(srv);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.pnet> <prompt> [max_tokens] [--btok vocab.btok] [--threads 4] [--serve PORT]\n", argv[0]);
        return 1;
    }
    PulseModel m;
    if (load_pnet(argv[1], &m) != 0) {
        fprintf(stderr, "Failed to load .pnet checkpoint: %s\n", argv[1]);
        return 2;
    }
    const char *prompt = argv[2];
    int max_tok = argc >= 4 ? atoi(argv[3]) : 96;
    BtokVocab btok = {0};
    int has_btok = 0;
    int embed_mode = 0;
    int serve_port = 0;
    int bidir_mode = 0;
    float pool_mean_w = m.bi_head ? 0.90f : 1.00f;
    const char *compare_txt = NULL;
    int nthreads = 4;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--btok") == 0 && i + 1 < argc) {
            if (load_btok(argv[i + 1], &btok) == 0) has_btok = 1;
            i++;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthreads = atoi(argv[i + 1]);
            i++;
        } else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) {
            serve_port = atoi(argv[i + 1]);
            i++;
        } else if (strcmp(argv[i], "--bidir") == 0) {
            bidir_mode = 1;
        } else if (strcmp(argv[i], "--pool") == 0 && i + 1 < argc) {
            if (strcmp(argv[i + 1], "meanmax90") == 0) pool_mean_w = 0.90f;
            else if (strcmp(argv[i + 1], "meanmax75") == 0) pool_mean_w = 0.75f;
            else if (strcmp(argv[i + 1], "mean") == 0) pool_mean_w = 1.00f;
            i++;
        } else if (strcmp(argv[i], "--embed") == 0 && i + 1 < argc) {
            embed_mode = 1;
            prompt = argv[i + 1];
            i++;
        } else if (strcmp(argv[i], "--compare") == 0 && i + 1 < argc) {
            compare_txt = argv[i + 1];
            i++;
        }
    }
    pool_init(nthreads);

    size_t state_n = (size_t)m.n_layers * m.n_heads * (m.d_model / m.n_heads) * (m.d_model / m.n_heads);
    float *state = (float *)calloc(state_n, sizeof(float));
    float *logits = (float *)malloc((size_t)m.vocab_size * sizeof(float));
    float *scratch = (float *)malloc((size_t)(12 * m.d_model + 2 * (m.d_ff > 0 ? m.d_ff : 1)) * sizeof(float));

    if (serve_port > 0) {
        int rc = run_http_server(&m, &btok, has_btok, argv[1], serve_port, bidir_mode, state, state_n, scratch);
        pool_shutdown();
        free(state);
        free(logits);
        free(scratch);
        return rc;
    }

    if (embed_mode) {
        float *ea = (float *)malloc((size_t)m.d_model * sizeof(float));
        double t0 = now_ms();
        size_t n_a = embed_text_vec(&m, &btok, has_btok, prompt, state, state_n, ea, scratch, bidir_mode, pool_mean_w);
        double ms = now_ms() - t0;
        if (compare_txt) {
            float *eb = (float *)malloc((size_t)m.d_model * sizeof(float));
            size_t n_b = embed_text_vec(&m, &btok, has_btok, compare_txt, state, state_n, eb, scratch, bidir_mode, pool_mean_w);
            float dot = 0.0f;
            for (uint32_t j = 0; j < m.d_model; j++) dot += ea[j] * eb[j];
            printf("PulseNet Edge Embed (d=%u, %zu+%zu toks) | cosine_similarity = %.7f | %.2f ms/embed (%s %dT)\n",
                   m.d_model, n_a, n_b, dot, ms,
                   PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads);
            free(eb);
        } else {
            printf("PulseNet Edge Embed (d=%u, %zu toks) | head=[%.4f, %.4f, %.4f, %.4f] | %.2f ms/embed (%s %dT)\n",
                   m.d_model, n_a, ea[0], ea[1], ea[2], ea[3], ms,
                   PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads);
        }
        free(ea);
        pool_shutdown();
        free(state);
        free(logits);
        free(scratch);
        return 0;
    }

    double t0 = now_ms();
    uint32_t next_tok = 0;
    size_t plen = strlen(prompt);
    uint32_t *pids = (uint32_t *)malloc((plen + 1) * sizeof(uint32_t));
    size_t p_tok_n = plen;
    if (has_btok) {
        p_tok_n = encode_btok(&btok, prompt, pids);
    } else {
        for (size_t i = 0; i < plen; i++) pids[i] = (uint8_t)prompt[i];
    }
    for (size_t i = 0; i < p_tok_n; i++) next_tok = forward_step(&m, state, pids[i], logits, scratch);
    free(pids);

    printf("%s", prompt);
    for (int i = 0; i < max_tok; i++) {
        if (has_btok && next_tok < btok.vocab_size) {
            fwrite(btok.pieces[next_tok], 1, btok.lens[next_tok], stdout);
        } else if (next_tok >= 9 && next_tok <= 126) {
            putchar((int)next_tok);
        }
        next_tok = forward_step(&m, state, next_tok, logits, scratch);
    }
    double ms = now_ms() - t0;
    double tps = (double)(p_tok_n + (size_t)max_tok) / (ms / 1000.0);
    printf("\n\n[PulseNet Edge C11 v1.0.0 %s %dT] d=%u L=%u H=%u d_ff=%u | vocab=%u (%s) | O(1) state=%zu B (0 KV cache) | %.1f ms (%.1f tok/s)\n",
           PULSENET_HAS_NEON ? "NEON" : (PULSENET_HAS_AVX2 ? "AVX2" : "SCALAR"), g_num_threads,
           m.d_model, m.n_layers, m.n_heads, m.d_ff, m.vocab_size,
           has_btok ? "BloodTok BPE" : "byte", state_n * sizeof(float), ms, tps);
    pool_shutdown();
    free(state);
    free(logits);
    free(scratch);
    return 0;
}
