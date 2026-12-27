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
#include <pthread.h>
#include <time.h>
#else
#include <windows.h>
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
} TernaryLayer;

typedef struct {
    uint32_t vocab_size, d_model, n_layers, n_heads, d_ff, seed;
    float *embed;
    TernaryLayer *layers;
    Int8Matrix lm_head;
    float *lm_bias;
} PulseModel;

typedef struct {
    uint32_t vocab_size;
    uint32_t merge_count;
    uint32_t *merge_l;
    uint32_t *merge_r;
    uint8_t **pieces;
    uint32_t *lens;
} BtokVocab;

/* =========================================================================
 * Lightweight Persistent 4-Core Thread Pool (zero malloc per matvec!)
 * ========================================================================= */
#define MAX_THREADS 4

typedef struct {
    int kind; /* 1 = ternary, 2 = int8 */
    const TernaryMatrix *tm;
    const Int8Matrix *im;
    const float *x;
    float *out;
    uint32_t total_rows;
} MatvecJob;

#ifndef _WIN32
static pthread_t g_workers[MAX_THREADS];
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_start = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static MatvecJob g_job;
static uint64_t g_gen = 0;
static int g_active_workers = 0;
static int g_stop = 0;
#endif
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
#else
static void pool_init(int nthreads) { (void)nthreads; g_num_threads = 1; }
static void pool_shutdown(void) {}
static void bitlinear_matvec(const TernaryMatrix *m, const float *x, float *out) { bitlinear_rows(m, x, out, 0, m->rows); }
static void int8_matvec(const Int8Matrix *m, const float *x, float *out) { int8_rows(m, x, out, 0, m->rows); }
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
    uint32_t cur = 256;
    for (uint32_t i = 0; i < mcount; i++) {
        uint32_t l = rd_u32(buf, &pos);
        uint32_t r = rd_u32(buf, &pos);
        v->merge_l[i] = l;
        v->merge_r[i] = r;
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

static size_t encode_btok(const BtokVocab *v, const char *text, uint32_t *out_ids) {
    size_t n = strlen(text);
    for (size_t i = 0; i < n; i++) out_ids[i] = (uint8_t)text[i];
    for (uint32_t mi = 0; mi < v->merge_count && n >= 2; mi++) {
        uint32_t l = v->merge_l[mi], r = v->merge_r[mi], nid = 256u + mi;
        size_t w = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && out_ids[i] == l && out_ids[i + 1] == r) {
                out_ids[w++] = nid;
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
    if (ver != 2 && ver != 3) { free(buf); return -5; }
    m->vocab_size = rd_u32(buf, &pos);
    m->d_model = rd_u32(buf, &pos);
    m->n_layers = rd_u32(buf, &pos);
    m->n_heads = rd_u32(buf, &pos);
    m->d_ff = (ver == 3) ? rd_u32(buf, &pos) : 0;
    m->seed = rd_u32(buf, &pos);

    size_t emb_n = (size_t)m->vocab_size * m->d_model;
    m->embed = (float *)malloc(emb_n * sizeof(float));
    for (size_t i = 0; i < emb_n; i++) m->embed[i] = rd_f32(buf, &pos);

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
    float inv_norm = 1.0f / ((float)hd + 1.0f);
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
            for (uint32_t r = 0; r < hd; r++) {
                float *row = S + (size_t)r * hd;
                float pred = 0.0f;
                for (uint32_t c = 0; c < hd; c++) pred += row[c] * k[off + c];
                float alpha = 0.2f + 0.78f * sigmoidf(a_raw[off + r] + h_bias);
                float beta = 0.04f + 0.46f * sigmoidf(b_raw[off + r]);
                float err = v[off + r] - pred;
                float q_acc = 0.0f;
                for (uint32_t c = 0; c < hd; c++) {
                    float u = alpha * row[c] + beta * err * k[off + c] * inv_norm;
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
                             float *out_vec, float *scratch) {
    memset(state, 0, state_n * sizeof(float));
    memset(out_vec, 0, m->d_model * sizeof(float));
    size_t plen = strlen(text);
    uint32_t *pids = (uint32_t *)malloc((plen + 1) * sizeof(uint32_t));
    size_t n = plen;
    if (has_btok) n = encode_btok(btok, text, pids);
    else for (size_t i = 0; i < plen; i++) pids[i] = (uint8_t)text[i];
    float *hnorm = (float *)malloc(m->d_model * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        forward_step_hidden(m, state, pids[i], hnorm, scratch);
        for (uint32_t j = 0; j < m->d_model; j++) out_vec[j] += hnorm[j];
    }
    free(hnorm);
    free(pids);
    if (n > 0) {
        float inv_n = 1.0f / (float)n;
        float sq = 0.0f;
        for (uint32_t j = 0; j < m->d_model; j++) { out_vec[j] *= inv_n; sq += out_vec[j] * out_vec[j]; }
        if (sq > 1e-12f) {
            float inv_norm = 1.0f / sqrtf(sq);
            for (uint32_t j = 0; j < m->d_model; j++) out_vec[j] *= inv_norm;
        }
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.pnet> <prompt> [max_tokens] [--btok vocab.btok] [--threads 4]\n", argv[0]);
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
    const char *compare_txt = NULL;
    int nthreads = 4;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--btok") == 0 && i + 1 < argc) {
            if (load_btok(argv[i + 1], &btok) == 0) has_btok = 1;
            i++;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthreads = atoi(argv[i + 1]);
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

    if (embed_mode) {
        float *ea = (float *)malloc((size_t)m.d_model * sizeof(float));
        double t0 = now_ms();
        size_t n_a = embed_text_vec(&m, &btok, has_btok, prompt, state, state_n, ea, scratch);
        double ms = now_ms() - t0;
        if (compare_txt) {
            float *eb = (float *)malloc((size_t)m.d_model * sizeof(float));
            size_t n_b = embed_text_vec(&m, &btok, has_btok, compare_txt, state, state_n, eb, scratch);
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
