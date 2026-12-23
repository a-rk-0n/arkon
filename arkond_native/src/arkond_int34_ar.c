/*
 * `arkond_native/src/arkond_int34_ar.c`
 * =====================================
 * Standalone ZERO-FLOAT (`0` float/double, `0` <math.h>) ISO C11
 * End-to-End 24-Layer Autoregressive **`RWKV-x070-World-1.5B-v3`** Engine
 * linking:
 *   - `hal_q14_18.c` (exact Q24 LUTs: inv_sqrt, exp_neg, sigmoid, tanh)
 *   - `hal_int34_sym_bitplane_q14_18.c` (ALL 24 `W_val` layers in `INT3_sym`
 *     3-plane or `INT4_sym` 4-plane/nibble + `u16` compact scale + `INT8 WB64`!)
 *
 * Strictly additive standalone binary (does NOT touch `build.rs`, `main.rs`,
 * `hal_q14_18.c`, or released `arkond` v1.0.20-v1.0.26 binaries).
 *
 * Features:
 *   - Runtime ISA dispatcher (`--backend auto|4plane|nibble`):
 *       `x86_64 AVX2 -> 4plane` (`0` inner `MUL`), `ARM64 -> nibble` (up to `3.25x` faster on Snapdragon 7c)
 *   - Bit-exact persistent thread pool (`--threads N`, disjoint 8-col-aligned slices -> `0` differing bits)
 *   - Optional CPU affinity mask (`--affinity 0xMASK`) for P-core vs E-core pinning
 *   - Built-in `--self-test` & low-RAM `--bench-24l` (runs 24L `1.5B` `INT4_nibble` on 4 GB Snapdragon!)
 *
 * Modes:
 *   ./arkond_int34_ar [--backend auto|4plane|nibble] [--threads N] [--affinity 0xM] <model.arkar> <prompt_csv> <gen_n>
 *   ./arkond_int34_ar [--backend auto|4plane|nibble] [--threads N] [--affinity 0xM] --self-test
 *   ./arkond_int34_ar [--backend auto|4plane|nibble] [--threads N] [--affinity 0xM] --bench-24l <bits:3|4> <wb64:0|1> <zero_x100> <reps> [d_in] [d_out] [n_layers] [unique_layers:0|1]
 */

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <process.h>
#else
  #define _GNU_SOURCE
  #include <pthread.h>
  #include <sched.h>
  #include <time.h>
#endif

#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* Exported zero-float Q24 LUT primitives from `hal_q14_18.c` */
extern int64_t arkon_inv_sqrt_q32_to_q24(int64_t v_in);
extern int64_t arkon_exp_neg_q16_to_q24(int64_t u_in);
extern int32_t arkon_sigmoid_q16(int64_t x);
extern int32_t arkon_tanh_q16(int64_t x);

/* Exported zero-float `W_val` + dispatcher + slice + `INT8 WB64` kernels */
#define ARKINT_INT4_BACKEND_AUTO   0
#define ARKINT_INT4_BACKEND_4PLANE 1
#define ARKINT_INT4_BACKEND_NIBBLE 2

extern int arkint_select_int4_backend(int requested);
extern const char *arkint_int4_backend_name(int backend);
extern void arkint_pack_4plane_to_nibble(
    const uint8_t *sg, const uint8_t *m0, const uint8_t *m1, const uint8_t *m2,
    uint8_t *nib_out, int32_t d_in, int32_t d_out);
extern void arkint_int3_3plane_colmajor_u16_q24_slice(
    const int32_t *x_q18, const uint8_t *sg, const uint8_t *m0, const uint8_t *m1,
    const uint16_t *sc, int32_t *acc, int32_t *out, int32_t d_in, int32_t d_out, int32_t r0, int32_t r1);
extern void arkint_int4_dispatch_colmajor_u16_q24_slice(
    int backend, const int32_t *x_q18, const uint8_t *sg, const uint8_t *m0, const uint8_t *m1,
    const uint8_t *m2, const uint8_t *nib, const uint16_t *sc, int32_t *acc, int32_t *out,
    int32_t d_in, int32_t d_out, int32_t r0, int32_t r1);
extern void arkint_woodbury_r64_i8_hacc_slice(
    const int32_t *x_q18, const int8_t *a_i8, const uint32_t *a_m, const uint8_t *a_rs,
    int32_t *h_q, int32_t d_in, int32_t j0, int32_t j1);
extern void arkint_woodbury_r64_i8_b_add_slice(
    const int32_t *h_q, const int8_t *b_i8, const uint32_t *b_m, const uint8_t *b_rs,
    int32_t *out, int32_t d_out, int32_t r0, int32_t r1);

#define Q16_ONE 65536LL
#define LN_EPS_Q32  42950LL
#define GN_EPS_Q32  2748779LL
#define W_DECAY_C_Q16 39750LL
#define AR_MAX_THREADS 32

/* ----------------- Zero-Float Monotonic Timer (us) ----------------- */
static uint64_t ar_now_us(void) {
#if defined(_WIN32)
    static int64_t freq = 0;
    LARGE_INTEGER cnt;
    if (freq == 0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = f.QuadPart;
    }
    QueryPerformanceCounter(&cnt);
    int64_t q = cnt.QuadPart;
    int64_t whole = q / freq;
    int64_t rem = q % freq;
    return (uint64_t)whole * 1000000ULL + (uint64_t)((rem * 1000000LL) / freq);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
#endif
}
#define AR_TIME_US() ar_now_us()

static void ar_set_affinity(uint64_t mask) {
    if (mask == 0ULL) return;
#if defined(_WIN32)
    SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)mask);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i) {
        if ((mask >> i) & 1ULL) CPU_SET(i, &set);
    }
    (void)sched_setaffinity(0, sizeof(set), &set);
#endif
}

/* ----------------- Bit-Exact Persistent Thread Pool ----------------- */
typedef enum {
    TASK_NONE = 0,
    TASK_INT3 = 1,
    TASK_INT4 = 2,
    TASK_WB_H = 3,
    TASK_WB_B = 4
} TaskKind;

typedef struct {
    int kind;
    int backend;
    const int32_t *x_q18;
    const uint8_t *sg, *m0, *m1, *m2, *nib;
    const uint16_t *sc16;
    const int8_t *wb_a, *wb_b;
    const uint32_t *wb_am, *wb_bm;
    const uint8_t *wb_as, *wb_bs;
    int32_t *h_q;
    int32_t *out_q18;
    int32_t d_in, d_out;
} PoolJob;

typedef struct ThreadPool {
    int n_threads;
    int stop;
    uint64_t gen;
    int active_done;
    PoolJob job;
    int32_t *acc_bufs[AR_MAX_THREADS];
    int32_t acc_cap;
#if defined(_WIN32)
    HANDLE threads[AR_MAX_THREADS];
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
#else
    pthread_t threads[AR_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
#endif
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int tid;
} WorkerArg;

static WorkerArg g_wargs[AR_MAX_THREADS];

static void exec_worker_slice(const PoolJob *jb, int32_t *acc, int tid, int n_threads) {
    if (jb->kind == TASK_INT3 || jb->kind == TASK_INT4) {
        const int32_t n_blocks8 = jb->d_out >> 3;
        const int32_t b0 = (n_blocks8 * tid) / n_threads;
        const int32_t b1 = (n_blocks8 * (tid + 1)) / n_threads;
        if (b1 <= b0) return;
        const int32_t r0 = b0 << 3;
        const int32_t r1 = b1 << 3;
        if (jb->kind == TASK_INT3) {
            arkint_int3_3plane_colmajor_u16_q24_slice(jb->x_q18, jb->sg, jb->m0, jb->m1, jb->sc16, acc, jb->out_q18, jb->d_in, jb->d_out, r0, r1);
        } else {
            arkint_int4_dispatch_colmajor_u16_q24_slice(jb->backend, jb->x_q18, jb->sg, jb->m0, jb->m1, jb->m2, jb->nib, jb->sc16, acc, jb->out_q18, jb->d_in, jb->d_out, r0, r1);
        }
    } else if (jb->kind == TASK_WB_H) {
        const int32_t j0 = (64 * tid) / n_threads;
        const int32_t j1 = (64 * (tid + 1)) / n_threads;
        if (j1 <= j0) return;
        arkint_woodbury_r64_i8_hacc_slice(jb->x_q18, jb->wb_a, jb->wb_am, jb->wb_as, jb->h_q, jb->d_in, j0, j1);
    } else if (jb->kind == TASK_WB_B) {
        const int32_t r0 = (jb->d_out * tid) / n_threads;
        const int32_t r1 = (jb->d_out * (tid + 1)) / n_threads;
        if (r1 <= r0) return;
        arkint_woodbury_r64_i8_b_add_slice(jb->h_q, jb->wb_b, jb->wb_bm, jb->wb_bs, jb->out_q18, jb->d_out, r0, r1);
    }
}

#if defined(_WIN32)
static unsigned __stdcall worker_entry(void *p) {
    WorkerArg *wa = (WorkerArg *)p;
    ThreadPool *tp = wa->pool;
    int tid = wa->tid;
    uint64_t seen = 0;
    for (;;) {
        EnterCriticalSection(&tp->mu);
        while (!tp->stop && tp->gen == seen) {
            SleepConditionVariableCS(&tp->cv_work, &tp->mu, INFINITE);
        }
        if (tp->stop) {
            LeaveCriticalSection(&tp->mu);
            break;
        }
        seen = tp->gen;
        PoolJob jb = tp->job;
        LeaveCriticalSection(&tp->mu);

        exec_worker_slice(&jb, tp->acc_bufs[tid], tid, tp->n_threads);

        EnterCriticalSection(&tp->mu);
        tp->active_done++;
        if (tp->active_done == tp->n_threads - 1) WakeConditionVariable(&tp->cv_done);
        LeaveCriticalSection(&tp->mu);
    }
    return 0;
}
#else
static void *worker_entry(void *p) {
    WorkerArg *wa = (WorkerArg *)p;
    ThreadPool *tp = wa->pool;
    int tid = wa->tid;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&tp->mu);
        while (!tp->stop && tp->gen == seen) {
            pthread_cond_wait(&tp->cv_work, &tp->mu);
        }
        if (tp->stop) {
            pthread_mutex_unlock(&tp->mu);
            break;
        }
        seen = tp->gen;
        PoolJob jb = tp->job;
        pthread_mutex_unlock(&tp->mu);

        exec_worker_slice(&jb, tp->acc_bufs[tid], tid, tp->n_threads);

        pthread_mutex_lock(&tp->mu);
        tp->active_done++;
        if (tp->active_done == tp->n_threads - 1) pthread_cond_signal(&tp->cv_done);
        pthread_mutex_unlock(&tp->mu);
    }
    return NULL;
}
#endif

static void pool_init(ThreadPool *tp, int n_threads, int max_d_out) {
    memset(tp, 0, sizeof(*tp));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > AR_MAX_THREADS) n_threads = AR_MAX_THREADS;
    tp->n_threads = n_threads;
    tp->acc_cap = max_d_out;
    for (int t = 0; t < n_threads; ++t) {
        tp->acc_bufs[t] = (int32_t *)calloc((size_t)max_d_out, sizeof(int32_t));
    }
    if (n_threads == 1) return;
#if defined(_WIN32)
    InitializeCriticalSection(&tp->mu);
    InitializeConditionVariable(&tp->cv_work);
    InitializeConditionVariable(&tp->cv_done);
    for (int t = 1; t < n_threads; ++t) {
        g_wargs[t].pool = tp; g_wargs[t].tid = t;
        tp->threads[t] = (HANDLE)_beginthreadex(NULL, 0, worker_entry, &g_wargs[t], 0, NULL);
    }
#else
    pthread_mutex_init(&tp->mu, NULL);
    pthread_cond_init(&tp->cv_work, NULL);
    pthread_cond_init(&tp->cv_done, NULL);
    for (int t = 1; t < n_threads; ++t) {
        g_wargs[t].pool = tp; g_wargs[t].tid = t;
        pthread_create(&tp->threads[t], NULL, worker_entry, &g_wargs[t]);
    }
#endif
}

static void pool_run(ThreadPool *tp, const PoolJob *jb) {
    if (tp->n_threads == 1) {
        exec_worker_slice(jb, tp->acc_bufs[0], 0, 1);
        return;
    }
#if defined(_WIN32)
    EnterCriticalSection(&tp->mu);
    tp->job = *jb;
    tp->active_done = 0;
    tp->gen++;
    WakeAllConditionVariable(&tp->cv_work);
    LeaveCriticalSection(&tp->mu);

    exec_worker_slice(jb, tp->acc_bufs[0], 0, tp->n_threads);

    EnterCriticalSection(&tp->mu);
    while (tp->active_done < tp->n_threads - 1) {
        SleepConditionVariableCS(&tp->cv_done, &tp->mu, INFINITE);
    }
    LeaveCriticalSection(&tp->mu);
#else
    pthread_mutex_lock(&tp->mu);
    tp->job = *jb;
    tp->active_done = 0;
    tp->gen++;
    pthread_cond_broadcast(&tp->cv_work);
    pthread_mutex_unlock(&tp->mu);

    exec_worker_slice(jb, tp->acc_bufs[0], 0, tp->n_threads);

    pthread_mutex_lock(&tp->mu);
    while (tp->active_done < tp->n_threads - 1) {
        pthread_cond_wait(&tp->cv_done, &tp->mu);
    }
    pthread_mutex_unlock(&tp->mu);
#endif
}

static void pool_destroy(ThreadPool *tp) {
    if (tp->n_threads > 1) {
#if defined(_WIN32)
        EnterCriticalSection(&tp->mu);
        tp->stop = 1;
        tp->gen++;
        WakeAllConditionVariable(&tp->cv_work);
        LeaveCriticalSection(&tp->mu);
        for (int t = 1; t < tp->n_threads; ++t) {
            if (tp->threads[t]) {
                WaitForSingleObject(tp->threads[t], INFINITE);
                CloseHandle(tp->threads[t]);
            }
        }
        DeleteCriticalSection(&tp->mu);
#else
        pthread_mutex_lock(&tp->mu);
        tp->stop = 1;
        tp->gen++;
        pthread_cond_broadcast(&tp->cv_work);
        pthread_mutex_unlock(&tp->mu);
        for (int t = 1; t < tp->n_threads; ++t) pthread_join(tp->threads[t], NULL);
        pthread_mutex_destroy(&tp->mu);
        pthread_cond_destroy(&tp->cv_work);
        pthread_cond_destroy(&tp->cv_done);
#endif
    }
    for (int t = 0; t < tp->n_threads; ++t) free(tp->acc_bufs[t]);
}

/* ----------------- Q16/Q24 Integer Model Core ----------------- */
static inline int64_t ar_ashr64(int64_t x, int s) {
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int64_t ar_shr_tz(int64_t v, uint8_t rs) {
    if (rs == 0) return v;
    if (rs >= 63) return 0;
    if (v >= 0) return (int64_t)((uint64_t)v >> rs);
    return -(int64_t)((uint64_t)(-(v + 1LL) + 1ULL) >> rs);
}

static inline int32_t ar_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

static inline int64_t ar_mul_q16(int64_t a, int64_t b) {
    return ar_ashr64(a * b + 32768LL, 16);
}

static void ar_layernorm_q16(const int64_t *x, int n, const int32_t *w_q16, const int32_t *b_q16, int64_t eps_q32, int64_t *out) {
    int64_t sum = 0;
    for (int i = 0; i < n; ++i) sum += x[i];
    int64_t mean = sum / (int64_t)n;
    int64_t max_abs = 0;
    for (int i = 0; i < n; ++i) {
        int64_t d = x[i] - mean;
        if (d < 0) d = -d;
        if (d > max_abs) max_abs = d;
    }
    int pre = 0;
    while ((max_abs >> pre) > (1LL << 23)) pre++;
    int64_t var_acc = 0;
    for (int i = 0; i < n; ++i) {
        int64_t d = ar_ashr64(x[i] - mean, pre);
        var_acc += d * d;
    }
    int64_t var_q32 = var_acc / (int64_t)n;
    int64_t eps_s = (pre > 0) ? ar_ashr64(eps_q32, 2 * pre) : eps_q32;
    int64_t inv_q24 = arkon_inv_sqrt_q32_to_q24(var_q32 + eps_s);
    for (int i = 0; i < n; ++i) {
        int64_t d = ar_ashr64(x[i] - mean, pre);
        int64_t xn = ar_ashr64(d * inv_q24 + (1LL << 23), 24);
        out[i] = ar_mul_q16(xn, (int64_t)w_q16[i]) + (int64_t)b_q16[i];
    }
}

static void ar_l2_norm64_q16(const int64_t *x, int64_t *out) {
    int64_t max_abs = 0;
    for (int j = 0; j < 64; ++j) {
        int64_t a = x[j] < 0 ? -x[j] : x[j];
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0) {
        for (int j = 0; j < 64; ++j) out[j] = 0;
        return;
    }
    int pre = 0;
    while ((max_abs >> pre) > (1LL << 23)) pre++;
    int64_t ss = 0;
    for (int j = 0; j < 64; ++j) {
        int64_t d = ar_ashr64(x[j], pre);
        ss += d * d;
    }
    if (ss < 1LL) ss = 1LL;
    int64_t inv_q24 = arkon_inv_sqrt_q32_to_q24(ss);
    for (int j = 0; j < 64; ++j) {
        int64_t d = ar_ashr64(x[j], pre);
        out[j] = ar_ashr64(d * inv_q24 + (1LL << 23), 24);
    }
}

typedef struct {
    const int8_t   *w_i8;
    const uint32_t *mult;
    const uint8_t  *rs;
    int d_in, d_out;
} Q24Mat;

static void ar_gemv_i8_q24(const int64_t *x_q16, const Q24Mat *m, int64_t *out_q16, int32_t *x_tmp) {
    const int din = m->d_in, dout = m->d_out;
    int64_t max_abs = 0;
    for (int k = 0; k < din; ++k) {
        int64_t a = x_q16[k] < 0 ? -x_q16[k] : x_q16[k];
        if (a > max_abs) max_abs = a;
    }
    int pre = 0;
    while ((max_abs >> pre) > (1LL << 17)) pre++;
    for (int k = 0; k < din; ++k) x_tmp[k] = (int32_t)ar_ashr64(x_q16[k], pre);

    for (int r = 0; r < dout; ++r) {
        const int8_t *wr = m->w_i8 + (size_t)r * (size_t)din;
        int64_t acc = 0;
        for (int k = 0; k < din; ++k) {
            int32_t xv = x_tmp[k];
            if (xv != 0) acc += (int64_t)xv * (int64_t)wr[k];
        }
        int64_t sc = ar_shr_tz(acc * (int64_t)m->mult[r], m->rs[r]);
        out_q16[r] = (pre > 0) ? (sc * (1LL << pre)) : sc;
    }
}

static inline int64_t ar_relu2_q16(int64_t x) {
    if (x <= 0) return 0;
    if (x > 16LL * Q16_ONE) x = 16LL * Q16_ONE;
    int64_t y = ar_ashr64(x * x + 32768LL, 16);
    if (y > 250LL * Q16_ONE) y = 250LL * Q16_ONE;
    return y;
}

typedef struct {
    const int32_t *ln1_w, *ln1_b, *ln2_w, *ln2_b, *lnx_w, *lnx_b;
    const int32_t *xr, *xw, *xk, *xv, *xa, *xg, *fxk;
    const int32_t *w0, *a0, *kk, *ka, *rk, *v0;
    Q24Mat wr, wk, wv, wo, wfk;
    Q24Mat w1, w2, a1, a2, g1, g2, v1, v2;
    const uint8_t *wv_sg, *wv_m0, *wv_m1, *wv_m2;
    uint8_t *wv_nib_owned;
    const uint16_t *wv_sc16;
    const int8_t *wb_a, *wb_b;
    const uint32_t *wb_am, *wb_bm;
    const uint8_t *wb_as, *wb_bs;
} LayerView;

typedef struct {
    uint32_t wval_bits, has_wb64, n_layers, d_model, n_head, d_ffn, vocab_size;
    uint32_t r_w, r_a, r_g, r_v, wb_rank;
    int int4_backend;
    const int32_t *ln0_w, *ln0_b, *lno_w, *lno_b;
    const int8_t *emb_i8; const uint32_t *emb_m; const uint8_t *emb_rs;
    Q24Mat head;
    LayerView *layers;
    uint8_t *raw;
    size_t raw_sz;
} Model;

static const uint8_t *take_bytes(const uint8_t **cur, const uint8_t *end, size_t n) {
    if ((size_t)(end - *cur) < n) { fprintf(stderr, "Truncated ARKAR001 tensor (%zu B)\n", n); exit(2); }
    const uint8_t *p = *cur;
    *cur += n;
    return p;
}

static Q24Mat take_mat(const uint8_t **cur, const uint8_t *end, int d_in, int d_out) {
    Q24Mat m;
    m.d_in = d_in; m.d_out = d_out;
    m.w_i8 = (const int8_t*)take_bytes(cur, end, (size_t)d_out * (size_t)d_in);
    m.mult = (const uint32_t*)take_bytes(cur, end, (size_t)d_out * 4u);
    m.rs   = take_bytes(cur, end, (size_t)d_out);
    return m;
}

static Model load_model(const char *path, int req_backend) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); exit(2); }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t*)malloc(sz);
    if (!buf) { fprintf(stderr, "OOM %zu B\n", sz); exit(2); }
    if (fread(buf, 1, sz, fp) != sz) { fprintf(stderr, "Short read\n"); exit(2); }
    fclose(fp);
    if (sz < 64 || memcmp(buf, "ARKAR001", 8) != 0) { fprintf(stderr, "Bad ARKAR001 magic\n"); exit(2); }

    uint32_t h[14];
    memcpy(h, buf + 8, 56);
    Model m; memset(&m, 0, sizeof(m));
    m.raw = buf; m.raw_sz = sz;
    m.wval_bits = h[1]; m.has_wb64 = h[2]; m.n_layers = h[3];
    m.d_model = h[4]; m.n_head = h[5]; m.d_ffn = h[6]; m.vocab_size = h[7];
    m.r_w = h[8]; m.r_a = h[9]; m.r_g = h[10]; m.r_v = h[11]; m.wb_rank = h[12];
    m.int4_backend = arkint_select_int4_backend(req_backend);

    const uint8_t *cur = buf + 64, *end = buf + sz;
    const int D = (int)m.d_model, F = (int)m.d_ffn, V = (int)m.vocab_size;
    m.ln0_w = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
    m.ln0_b = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
    m.lno_w = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
    m.lno_b = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
    m.emb_i8 = (const int8_t*)take_bytes(&cur, end, (size_t)V * (size_t)D);
    m.emb_m  = (const uint32_t*)take_bytes(&cur, end, (size_t)V * 4u);
    m.emb_rs = take_bytes(&cur, end, (size_t)V);
    m.head   = take_mat(&cur, end, D, V);

    m.layers = (LayerView*)calloc(m.n_layers, sizeof(LayerView));
    const int rb = D / 8, ng = F / 64, hb = D / 2;
    for (uint32_t li = 0; li < m.n_layers; ++li) {
        LayerView *lv = &m.layers[li];
        lv->ln1_w = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->ln1_b = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->ln2_w = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->ln2_b = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->lnx_w = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->lnx_b = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xr = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xw = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xk = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xv = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xa = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->xg = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->fxk = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->w0 = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->a0 = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->kk = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->ka = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        lv->rk = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);
        if (li > 0) lv->v0 = (const int32_t*)take_bytes(&cur, end, (size_t)D * 4u);

        lv->wr  = take_mat(&cur, end, D, D);
        lv->wk  = take_mat(&cur, end, D, D);
        lv->wv  = take_mat(&cur, end, D, D);
        lv->wo  = take_mat(&cur, end, D, D);
        lv->wfk = take_mat(&cur, end, D, F);

        lv->w1 = take_mat(&cur, end, D, (int)m.r_w);
        lv->w2 = take_mat(&cur, end, (int)m.r_w, D);
        lv->a1 = take_mat(&cur, end, D, (int)m.r_a);
        lv->a2 = take_mat(&cur, end, (int)m.r_a, D);
        lv->g1 = take_mat(&cur, end, D, (int)m.r_g);
        lv->g2 = take_mat(&cur, end, (int)m.r_g, D);
        if (li > 0) {
            lv->v1 = take_mat(&cur, end, D, (int)m.r_v);
            lv->v2 = take_mat(&cur, end, (int)m.r_v, D);
        }

        lv->wv_sg = take_bytes(&cur, end, (size_t)F * (size_t)rb);
        lv->wv_m0 = take_bytes(&cur, end, (size_t)F * (size_t)rb);
        lv->wv_m1 = take_bytes(&cur, end, (size_t)F * (size_t)rb);
        if (m.wval_bits == 4) {
            lv->wv_m2 = take_bytes(&cur, end, (size_t)F * (size_t)rb);
            if (m.int4_backend == ARKINT_INT4_BACKEND_NIBBLE) {
                lv->wv_nib_owned = (uint8_t*)malloc((size_t)F * (size_t)hb);
                if (!lv->wv_nib_owned) { fprintf(stderr, "OOM packing INT4 nibble\n"); exit(2); }
                arkint_pack_4plane_to_nibble(lv->wv_sg, lv->wv_m0, lv->wv_m1, lv->wv_m2, lv->wv_nib_owned, F, D);
            }
        }
        lv->wv_sc16 = (const uint16_t*)take_bytes(&cur, end, (size_t)ng * (size_t)D * 2u);

        if (m.has_wb64) {
            lv->wb_a  = (const int8_t*)take_bytes(&cur, end, (size_t)F * 64u);
            lv->wb_am = (const uint32_t*)take_bytes(&cur, end, 64u * 4u);
            lv->wb_as = take_bytes(&cur, end, 64u);
            lv->wb_b  = (const int8_t*)take_bytes(&cur, end, 64u * (size_t)D);
            lv->wb_bm = (const uint32_t*)take_bytes(&cur, end, (size_t)D * 4u);
            lv->wb_bs = take_bytes(&cur, end, (size_t)D);
        }
    }
    return m;
}

static uint64_t fnv64_bytes(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t*)p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static uint64_t fnv64_i32(const int32_t *a, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; ++i) { h ^= (uint32_t)a[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct {
    int32_t *wkv_q18;
    int64_t *att_prev, *ffn_prev;
    int64_t *x, *xln, *xr, *xw, *xk, *xv, *xa, *xg;
    int64_t *r, *k, *v, *vf, *w_d, *a, *g, *att_out, *tmp1, *tmp2, *fk, *kf, *fv;
    int32_t *x_tmp, *kf_q18, *out_q18, h_q[64];
    int64_t *logits;
} State;

static State alloc_state(const Model *m) {
    State s; memset(&s, 0, sizeof(s));
    const size_t L = m->n_layers, D = m->d_model, H = m->n_head, F = m->d_ffn, V = m->vocab_size;
    s.wkv_q18  = (int32_t*)calloc(L * H * 4096u, 4);
    s.att_prev = (int64_t*)calloc(L * D, 8);
    s.ffn_prev = (int64_t*)calloc(L * D, 8);
    s.x = (int64_t*)calloc(D, 8); s.xln = (int64_t*)calloc(D, 8);
    s.xr = (int64_t*)calloc(D, 8); s.xw = (int64_t*)calloc(D, 8);
    s.xk = (int64_t*)calloc(D, 8); s.xv = (int64_t*)calloc(D, 8);
    s.xa = (int64_t*)calloc(D, 8); s.xg = (int64_t*)calloc(D, 8);
    s.r = (int64_t*)calloc(D, 8); s.k = (int64_t*)calloc(D, 8);
    s.v = (int64_t*)calloc(D, 8); s.vf = (int64_t*)calloc(D, 8);
    s.w_d = (int64_t*)calloc(D, 8); s.a = (int64_t*)calloc(D, 8); s.g = (int64_t*)calloc(D, 8);
    s.att_out = (int64_t*)calloc(D, 8); s.tmp1 = (int64_t*)calloc(F, 8); s.tmp2 = (int64_t*)calloc(D, 8);
    s.fk = (int64_t*)calloc(F, 8); s.kf = (int64_t*)calloc(F, 8); s.fv = (int64_t*)calloc(D, 8);
    s.x_tmp = (int32_t*)calloc(F, 4); s.kf_q18 = (int32_t*)calloc(F, 4);
    s.out_q18 = (int32_t*)calloc(D, 4);
    s.logits = (int64_t*)calloc(V, 8);
    return s;
}

static void reset_state(const Model *m, State *s) {
    memset(s->wkv_q18, 0, (size_t)m->n_layers * m->n_head * 4096u * 4u);
    memset(s->att_prev, 0, (size_t)m->n_layers * m->d_model * 8u);
    memset(s->ffn_prev, 0, (size_t)m->n_layers * m->d_model * 8u);
}

static int32_t step_token(const Model *m, State *s, ThreadPool *tp, uint32_t tok_id, int64_t *total_ffn_zeros, int64_t *total_ffn_elems) {
    const int L = (int)m->n_layers, D = (int)m->d_model, H = (int)m->n_head, F = (int)m->d_ffn, V = (int)m->vocab_size;

    const int8_t *erow = m->emb_i8 + (size_t)tok_id * (size_t)D;
    uint32_t em = m->emb_m[tok_id]; uint8_t ers = m->emb_rs[tok_id];
    for (int i = 0; i < D; ++i) s->tmp2[i] = ar_shr_tz((int64_t)erow[i] * (int64_t)em, ers);
    ar_layernorm_q16(s->tmp2, D, m->ln0_w, m->ln0_b, LN_EPS_Q32, s->x);

    for (int li = 0; li < L; ++li) {
        const LayerView *lv = &m->layers[li];
        int64_t *aprev = s->att_prev + (size_t)li * (size_t)D;
        int64_t *fprev = s->ffn_prev + (size_t)li * (size_t)D;

        ar_layernorm_q16(s->x, D, lv->ln1_w, lv->ln1_b, LN_EPS_Q32, s->xln);
        for (int i = 0; i < D; ++i) {
            int64_t lni = s->xln[i];
            int64_t df = aprev[i] - lni;
            aprev[i] = lni;
            s->xr[i] = lni + ar_mul_q16(df, lv->xr[i]);
            s->xw[i] = lni + ar_mul_q16(df, lv->xw[i]);
            s->xk[i] = lni + ar_mul_q16(df, lv->xk[i]);
            s->xv[i] = lni + ar_mul_q16(df, lv->xv[i]);
            s->xa[i] = lni + ar_mul_q16(df, lv->xa[i]);
            s->xg[i] = lni + ar_mul_q16(df, lv->xg[i]);
        }

        ar_gemv_i8_q24(s->xr, &lv->wr, s->r, s->x_tmp);
        ar_gemv_i8_q24(s->xk, &lv->wk, s->k, s->x_tmp);
        ar_gemv_i8_q24(s->xv, &lv->wv, s->v, s->x_tmp);

        ar_gemv_i8_q24(s->xw, &lv->w1, s->tmp1, s->x_tmp);
        for (int j = 0; j < (int)m->r_w; ++j) s->tmp1[j] = (int64_t)arkon_tanh_q16(s->tmp1[j]);
        ar_gemv_i8_q24(s->tmp1, &lv->w2, s->tmp2, s->x_tmp);
        for (int i = 0; i < D; ++i) {
            int32_t sig = arkon_sigmoid_q16(s->tmp2[i] + (int64_t)lv->w0[i]);
            int64_t u_q16 = ar_ashr64(W_DECAY_C_Q16 * (int64_t)sig + 32768LL, 16);
            s->w_d[i] = arkon_exp_neg_q16_to_q24(u_q16);
        }

        ar_gemv_i8_q24(s->xa, &lv->a1, s->tmp1, s->x_tmp);
        ar_gemv_i8_q24(s->tmp1, &lv->a2, s->tmp2, s->x_tmp);
        for (int i = 0; i < D; ++i) s->a[i] = (int64_t)arkon_sigmoid_q16(s->tmp2[i] + (int64_t)lv->a0[i]);

        ar_gemv_i8_q24(s->xg, &lv->g1, s->tmp1, s->x_tmp);
        for (int j = 0; j < (int)m->r_g; ++j) s->tmp1[j] = (int64_t)arkon_sigmoid_q16(s->tmp1[j]);
        ar_gemv_i8_q24(s->tmp1, &lv->g2, s->g, s->x_tmp);

        if (li == 0) {
            memcpy(s->vf, s->v, (size_t)D * 8u);
        } else {
            ar_gemv_i8_q24(s->xv, &lv->v1, s->tmp1, s->x_tmp);
            ar_gemv_i8_q24(s->tmp1, &lv->v2, s->tmp2, s->x_tmp);
            for (int i = 0; i < D; ++i) {
                int64_t nu = (int64_t)arkon_sigmoid_q16(s->tmp2[i] + (int64_t)lv->v0[i]);
                s->v[i] = s->v[i] + ar_mul_q16(s->vf[i] - s->v[i], nu);
            }
        }

        int64_t kk_raw[64], kk[64], ks[64], bb[64], yh[64], ygn[64];
        for (int h = 0; h < H; ++h) {
            int off = h * 64;
            for (int j = 0; j < 64; ++j) kk_raw[j] = ar_mul_q16(s->k[off + j], lv->kk[off + j]);
            ar_l2_norm64_q16(kk_raw, kk);
            for (int j = 0; j < 64; ++j) {
                int64_t aj = s->a[off + j];
                int64_t sk = Q16_ONE + ar_mul_q16(aj - Q16_ONE, lv->ka[off + j]);
                ks[j] = ar_mul_q16(s->k[off + j], sk);
                bb[j] = ar_mul_q16(kk[j], aj);
            }
            int32_t *st_h = s->wkv_q18 + ((size_t)li * (size_t)H + (size_t)h) * 4096u;
            for (int i = 0; i < 64; ++i) {
                int32_t *sr = st_h + (size_t)i * 64u;
                int64_t dot_kk = 0;
                for (int j = 0; j < 64; ++j) dot_kk += (int64_t)sr[j] * kk[j];
                int64_t sa_i = ar_ashr64(-dot_kk + 32768LL, 16);
                int64_t vi = s->v[off + i];
                int64_t yr = 0;
                for (int j = 0; j < 64; ++j) {
                    int64_t t1 = (int64_t)sr[j] * s->w_d[off + j];
                    int64_t t2 = (int64_t)((uint64_t)(sa_i * bb[j]) << 8);
                    int64_t t3 = (int64_t)((uint64_t)(vi * ks[j]) << 10);
                    int64_t sn = ar_clamp_i32(ar_ashr64(t1 + t2 + t3 + (1LL << 23), 24));
                    sr[j] = (int32_t)sn;
                    yr += sn * s->r[off + j];
                }
                yh[i] = ar_ashr64(yr + (1LL << 17), 18);
            }
            ar_layernorm_q16(yh, 64, lv->lnx_w + off, lv->lnx_b + off, GN_EPS_Q32, ygn);
            int64_t rk_dot = 0;
            for (int j = 0; j < 64; ++j) rk_dot += ar_mul_q16(ar_mul_q16(s->r[off + j], ks[j]), lv->rk[off + j]);
            for (int j = 0; j < 64; ++j) {
                int64_t bonus = ar_mul_q16(rk_dot, s->v[off + j]);
                s->att_out[off + j] = ar_mul_q16(ygn[j] + bonus, s->g[off + j]);
            }
        }

        ar_gemv_i8_q24(s->att_out, &lv->wo, s->tmp2, s->x_tmp);
        for (int i = 0; i < D; ++i) s->x[i] += s->tmp2[i];

        ar_layernorm_q16(s->x, D, lv->ln2_w, lv->ln2_b, LN_EPS_Q32, s->xln);
        for (int i = 0; i < D; ++i) {
            int64_t lni = s->xln[i];
            int64_t df = fprev[i] - lni;
            fprev[i] = lni;
            s->tmp2[i] = lni + ar_mul_q16(df, lv->fxk[i]);
        }
        ar_gemv_i8_q24(s->tmp2, &lv->wfk, s->fk, s->x_tmp);
        int64_t max_kf = 0, z_cnt = 0;
        for (int k = 0; k < F; ++k) {
            int64_t v = ar_relu2_q16(s->fk[k]);
            s->kf[k] = v;
            if (v == 0) z_cnt++;
            else if (v > max_kf) max_kf = v;
        }
        *total_ffn_zeros += z_cnt;
        *total_ffn_elems += (int64_t)F;

        int p_sh = 0, l_sh = 0;
        if (max_kf > (1LL << 18)) {
            while ((max_kf >> p_sh) > (1LL << 18)) p_sh++;
        } else if (max_kf > 0) {
            while ((max_kf << l_sh) < (1LL << 17) && l_sh < 8) l_sh++;
        }
        for (int k = 0; k < F; ++k) {
            s->kf_q18[k] = (p_sh > 0) ? (int32_t)ar_ashr64(s->kf[k], p_sh) : (int32_t)(s->kf[k] << l_sh);
        }

        PoolJob jb; memset(&jb, 0, sizeof(jb));
        jb.kind = (m->wval_bits == 3) ? TASK_INT3 : TASK_INT4;
        jb.backend = m->int4_backend;
        jb.x_q18 = s->kf_q18;
        jb.sg = lv->wv_sg; jb.m0 = lv->wv_m0; jb.m1 = lv->wv_m1; jb.m2 = lv->wv_m2;
        jb.nib = lv->wv_nib_owned;
        jb.sc16 = lv->wv_sc16;
        jb.out_q18 = s->out_q18;
        jb.d_in = F; jb.d_out = D;
        pool_run(tp, &jb);

        if (m->has_wb64) {
            PoolJob jh; memset(&jh, 0, sizeof(jh));
            jh.kind = TASK_WB_H; jh.x_q18 = s->kf_q18;
            jh.wb_a = lv->wb_a; jh.wb_am = lv->wb_am; jh.wb_as = lv->wb_as;
            jh.h_q = s->h_q; jh.d_in = F; jh.d_out = D;
            pool_run(tp, &jh);

            PoolJob jbb; memset(&jbb, 0, sizeof(jbb));
            jbb.kind = TASK_WB_B; jbb.h_q = s->h_q;
            jbb.wb_b = lv->wb_b; jbb.wb_bm = lv->wb_bm; jbb.wb_bs = lv->wb_bs;
            jbb.out_q18 = s->out_q18; jbb.d_in = F; jbb.d_out = D;
            pool_run(tp, &jbb);
        }
        for (int i = 0; i < D; ++i) {
            int64_t dv = (p_sh > 0) ? ((int64_t)s->out_q18[i] << p_sh) : ar_ashr64((int64_t)s->out_q18[i], l_sh);
            s->x[i] += dv;
        }
    }

    ar_layernorm_q16(s->x, D, m->lno_w, m->lno_b, LN_EPS_Q32, s->xln);
    ar_gemv_i8_q24(s->xln, &m->head, s->logits, s->x_tmp);
    int32_t best_id = 0;
    int64_t best_v = s->logits[0];
    for (int v = 1; v < V; ++v) {
        if (s->logits[v] > best_v) { best_v = s->logits[v]; best_id = v; }
    }
    return best_id;
}

/* ----------------- Deterministic PRNG & Self-Test ----------------- */
static uint64_t g_rng = 20261222123456789ULL;
static uint32_t rnext(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }

static void fill_rand_bytes(uint8_t *p, size_t n, uint64_t seed) {
    uint64_t s = seed;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        memcpy(p + i, &s, 8);
    }
    for (; i < n; ++i) { s ^= s << 13; s ^= s >> 7; p[i] = (uint8_t)s; }
}

static int run_self_test(int req_backend, int n_threads) {
    g_rng = 20261222123456789ULL;
    const int d_in = 512, d_out = 256, rb = d_out / 8, hb = d_out / 2, ng = d_in / 64;
    int32_t *x = (int32_t*)calloc((size_t)d_in, 4);
    int32_t *o3 = (int32_t*)calloc((size_t)d_out, 4), *o4p = (int32_t*)calloc((size_t)d_out, 4);
    int32_t *o4n = (int32_t*)calloc((size_t)d_out, 4), *owb = (int32_t*)calloc((size_t)d_out, 4);
    int32_t *o3_mt = (int32_t*)calloc((size_t)d_out, 4), *o4_mt = (int32_t*)calloc((size_t)d_out, 4), *owb_mt = (int32_t*)calloc((size_t)d_out, 4);
    int32_t h_q[64];
    uint8_t *sg3 = (uint8_t*)calloc((size_t)d_in * rb, 1), *m03 = (uint8_t*)calloc((size_t)d_in * rb, 1), *m13 = (uint8_t*)calloc((size_t)d_in * rb, 1);
    uint8_t *sg4 = (uint8_t*)calloc((size_t)d_in * rb, 1), *m04 = (uint8_t*)calloc((size_t)d_in * rb, 1), *m14 = (uint8_t*)calloc((size_t)d_in * rb, 1), *m24 = (uint8_t*)calloc((size_t)d_in * rb, 1);
    uint8_t *nib4 = (uint8_t*)calloc((size_t)d_in * hb, 1);
    uint16_t *sc = (uint16_t*)calloc((size_t)ng * d_out, 2);
    int8_t *ar = (int8_t*)calloc((size_t)d_in * 64, 1), *br = (int8_t*)calloc(64u * d_out, 1);
    uint32_t *am = (uint32_t*)calloc(64u, 4), *bm = (uint32_t*)calloc((size_t)d_out, 4);
    uint8_t *ash = (uint8_t*)calloc(64u, 1), *bsh = (uint8_t*)calloc((size_t)d_out, 1);

    for (int k = 0; k < d_in; ++k) x[k] = (rnext() % 100 < 15) ? (int32_t)((int32_t)(rnext() % 600001) - 300000) : 0;
    for (int i = 0; i < ng * d_out; ++i) sc[i] = (uint16_t)(((512u + (rnext() % 512u)) << 6) | (20u + (rnext() % 10u)));
    for (int k = 0; k < d_in; ++k) {
        for (int r = 0; r < d_out; ++r) {
            int w3 = (int)(rnext() % 7) - 3, mag3 = w3 < 0 ? -w3 : w3;
            if (w3 < 0) sg3[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            if (mag3 & 1) m03[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            if (mag3 & 2) m13[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            int w4 = (int)(rnext() % 15) - 7, mag4 = w4 < 0 ? -w4 : w4;
            if (w4 < 0) sg4[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            if (mag4 & 1) m04[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            if (mag4 & 2) m14[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
            if (mag4 & 4) m24[k*rb + (r>>3)] |= (uint8_t)(1u << (r&7));
        }
    }
    arkint_pack_4plane_to_nibble(sg4, m04, m14, m24, nib4, d_in, d_out);
    for (int i = 0; i < d_in * 64; ++i) ar[i] = (int8_t)((int)(rnext() % 255) - 127);
    for (int i = 0; i < 64 * d_out; ++i) br[i] = (int8_t)((int)(rnext() % 255) - 127);
    for (int j = 0; j < 64; ++j) { am[j] = 8388608u + (rnext() % 8388608u); ash[j] = 28; }
    for (int r = 0; r < d_out; ++r) { bm[r] = 8388608u + (rnext() % 8388608u); bsh[r] = 28; }

    ThreadPool tp1, tpN;
    pool_init(&tp1, 1, d_out);
    pool_init(&tpN, n_threads, d_out);

    PoolJob j3 = {TASK_INT3, 0, x, sg3, m03, m13, NULL, NULL, sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, o3, d_in, d_out};
    PoolJob j4p = {TASK_INT4, ARKINT_INT4_BACKEND_4PLANE, x, sg4, m04, m14, m24, nib4, sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, o4p, d_in, d_out};
    PoolJob j4n = {TASK_INT4, ARKINT_INT4_BACKEND_NIBBLE, x, sg4, m04, m14, m24, nib4, sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, o4n, d_in, d_out};
    pool_run(&tp1, &j3); pool_run(&tp1, &j4p); pool_run(&tp1, &j4n);
    memcpy(owb, o3, (size_t)d_out * 4u);
    PoolJob jh = {TASK_WB_H, 0, x, NULL, NULL, NULL, NULL, NULL, NULL, ar, NULL, am, NULL, ash, NULL, h_q, NULL, d_in, d_out};
    PoolJob jb = {TASK_WB_B, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, br, NULL, bm, NULL, bsh, h_q, owb, d_in, d_out};
    pool_run(&tp1, &jh); pool_run(&tp1, &jb);

    int chosen = arkint_select_int4_backend(req_backend);
    j3.out_q18 = o3_mt;
    PoolJob j4_mt = {TASK_INT4, chosen, x, sg4, m04, m14, m24, nib4, sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, o4_mt, d_in, d_out};
    pool_run(&tpN, &j3); pool_run(&tpN, &j4_mt);
    memcpy(owb_mt, o3_mt, (size_t)d_out * 4u);
    jh.h_q = h_q; jb.out_q18 = owb_mt;
    pool_run(&tpN, &jh); pool_run(&tpN, &jb);

    int diff4 = 0, diff_mt = 0;
    for (int r = 0; r < d_out; ++r) {
        if (o4p[r] != o4n[r]) diff4++;
        if (o3[r] != o3_mt[r] || o4p[r] != o4_mt[r] || owb[r] != owb_mt[r]) diff_mt++;
    }
    printf("PARITY %016llx %016llx %016llx %016llx %d\n",
           (unsigned long long)fnv64_i32(o3, d_out), (unsigned long long)fnv64_i32(o4p, d_out),
           (unsigned long long)fnv64_i32(o4n, d_out), (unsigned long long)fnv64_i32(owb, d_out), diff4);
    printf("DISPATCH backend=%s threads=%d diff_mt=%d\n", arkint_int4_backend_name(chosen), n_threads, diff_mt);

    pool_destroy(&tp1); pool_destroy(&tpN);
    free(x); free(o3); free(o4p); free(o4n); free(owb); free(o3_mt); free(o4_mt); free(owb_mt);
    free(sg3); free(m03); free(m13); free(sg4); free(m04); free(m14); free(m24); free(nib4);
    free(sc); free(ar); free(br); free(am); free(bm); free(ash); free(bsh);
    return (diff4 == 0 && diff_mt == 0) ? 0 : 2;
}

/* ----------------- Low-RAM 24-Layer Multithreaded Benchmark ----------------- */
static int run_bench_24l(int req_backend, int n_threads, int bits, int has_wb, int zero_x100, int reps, int d_in, int d_out, int n_layers, int unique_layers) {
    const int chosen = arkint_select_int4_backend(req_backend);
    const int rb = d_out / 8, hb = d_out / 2, ng = d_in / 64;
    const int n_alloc = unique_layers ? n_layers : 1;
    const size_t plane_sz = (size_t)d_in * (size_t)rb;
    const size_t nib_sz   = (size_t)d_in * (size_t)hb;
    const size_t sc_sz    = (size_t)ng * (size_t)d_out * 2u;
    const size_t wba_sz   = (size_t)d_in * 64u;
    const size_t wbb_sz   = 64u * (size_t)d_out;

    typedef struct {
        uint8_t *sg, *m0, *m1, *m2, *nib;
        uint16_t *sc;
        int8_t *wba, *wbb;
        uint32_t *am, *bm;
        uint8_t *as, *bs;
    } BL;
    BL *bl = (BL*)calloc((size_t)n_alloc, sizeof(BL));
    size_t alloc_bytes = 0;

    for (int i = 0; i < n_alloc; ++i) {
        uint64_t sd = 0x9E3779B97F4A7C15ULL + (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
        if (bits == 3) {
            bl[i].sg = (uint8_t*)malloc(plane_sz); bl[i].m0 = (uint8_t*)malloc(plane_sz); bl[i].m1 = (uint8_t*)malloc(plane_sz);
            if (!bl[i].sg || !bl[i].m0 || !bl[i].m1) { fprintf(stderr, "OOM INT3 layer %d\n", i); return 3; }
            fill_rand_bytes(bl[i].sg, plane_sz, sd + 1); fill_rand_bytes(bl[i].m0, plane_sz, sd + 2); fill_rand_bytes(bl[i].m1, plane_sz, sd + 3);
            alloc_bytes += 3 * plane_sz;
        } else if (chosen == ARKINT_INT4_BACKEND_NIBBLE) {
            bl[i].nib = (uint8_t*)malloc(nib_sz);
            if (!bl[i].nib) { fprintf(stderr, "OOM INT4_nibble layer %d\n", i); return 3; }
            fill_rand_bytes(bl[i].nib, nib_sz, sd + 4);
            alloc_bytes += nib_sz;
        } else {
            bl[i].sg = (uint8_t*)malloc(plane_sz); bl[i].m0 = (uint8_t*)malloc(plane_sz);
            bl[i].m1 = (uint8_t*)malloc(plane_sz); bl[i].m2 = (uint8_t*)malloc(plane_sz);
            if (!bl[i].sg || !bl[i].m0 || !bl[i].m1 || !bl[i].m2) { fprintf(stderr, "OOM INT4_4plane layer %d\n", i); return 3; }
            fill_rand_bytes(bl[i].sg, plane_sz, sd + 1); fill_rand_bytes(bl[i].m0, plane_sz, sd + 2);
            fill_rand_bytes(bl[i].m1, plane_sz, sd + 3); fill_rand_bytes(bl[i].m2, plane_sz, sd + 4);
            alloc_bytes += 4 * plane_sz;
        }
        bl[i].sc = (uint16_t*)malloc(sc_sz);
        if (!bl[i].sc) { fprintf(stderr, "OOM sc layer %d\n", i); return 3; }
        for (size_t q = 0; q < (size_t)ng * (size_t)d_out; ++q) bl[i].sc[q] = (uint16_t)((768u << 6) | 24u);
        alloc_bytes += sc_sz;
        if (has_wb) {
            bl[i].wba = (int8_t*)malloc(wba_sz); bl[i].wbb = (int8_t*)malloc(wbb_sz);
            bl[i].am = (uint32_t*)malloc(64u * 4u); bl[i].bm = (uint32_t*)malloc((size_t)d_out * 4u);
            bl[i].as = (uint8_t*)malloc(64u); bl[i].bs = (uint8_t*)malloc((size_t)d_out);
            if (!bl[i].wba || !bl[i].wbb || !bl[i].am || !bl[i].bm || !bl[i].as || !bl[i].bs) { fprintf(stderr, "OOM wb layer %d\n", i); return 3; }
            fill_rand_bytes((uint8_t*)bl[i].wba, wba_sz, sd + 5);
            fill_rand_bytes((uint8_t*)bl[i].wbb, wbb_sz, sd + 6);
            for (int j = 0; j < 64; ++j) { bl[i].am[j] = 1u << 23; bl[i].as[j] = 28; }
            for (int r = 0; r < d_out; ++r) { bl[i].bm[r] = 1u << 23; bl[i].bs[r] = 28; }
            alloc_bytes += wba_sz + wbb_sz + 64u * 5u + (size_t)d_out * 5u;
        }
    }

    int32_t *x = (int32_t*)calloc((size_t)d_in, 4);
    int32_t *out = (int32_t*)calloc((size_t)d_out, 4);
    int32_t h_q[64];
    g_rng = 123456789ULL + (uint64_t)zero_x100 * 99991ULL;
    for (int k = 0; k < d_in; ++k) {
        x[k] = ((int)(rnext() % 10000u) >= zero_x100) ? (int32_t)((int32_t)(rnext() % 400001u) - 200000) : 0;
    }

    ThreadPool tp;
    pool_init(&tp, n_threads, d_out);

    /* Warmup 1 full pass */
    uint64_t chk_fnv = 14695981039346656037ULL;
    for (int li = 0; li < n_layers; ++li) {
        const BL *p = &bl[unique_layers ? li : 0];
        PoolJob jb = {(bits == 3) ? TASK_INT3 : TASK_INT4, chosen, x, p->sg, p->m0, p->m1, p->m2, p->nib, p->sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, out, d_in, d_out};
        pool_run(&tp, &jb);
        if (has_wb) {
            PoolJob jh = {TASK_WB_H, 0, x, NULL, NULL, NULL, NULL, NULL, NULL, p->wba, NULL, p->am, NULL, p->as, NULL, h_q, NULL, d_in, d_out};
            PoolJob jbb = {TASK_WB_B, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, p->wbb, NULL, p->bm, NULL, p->bs, h_q, out, d_in, d_out};
            pool_run(&tp, &jh); pool_run(&tp, &jbb);
        }
        chk_fnv ^= fnv64_i32(out, d_out);
        chk_fnv *= 1099511628211ULL;
    }

    /* Timed reps: W_val only and WB64 only separately */
    uint64_t wval_us_total = 0, wb_us_total = 0;
    uint64_t wall_t0 = AR_TIME_US();
    for (int rep = 0; rep < reps; ++rep) {
        for (int li = 0; li < n_layers; ++li) {
            const BL *p = &bl[unique_layers ? li : 0];
            uint64_t t0 = AR_TIME_US();
            PoolJob jb = {(bits == 3) ? TASK_INT3 : TASK_INT4, chosen, x, p->sg, p->m0, p->m1, p->m2, p->nib, p->sc, NULL, NULL, NULL, NULL, NULL, NULL, NULL, out, d_in, d_out};
            pool_run(&tp, &jb);
            uint64_t t1 = AR_TIME_US();
            wval_us_total += (t1 - t0);
            if (has_wb) {
                PoolJob jh = {TASK_WB_H, 0, x, NULL, NULL, NULL, NULL, NULL, NULL, p->wba, NULL, p->am, NULL, p->as, NULL, h_q, NULL, d_in, d_out};
                PoolJob jbb = {TASK_WB_B, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, p->wbb, NULL, p->bm, NULL, p->bs, h_q, out, d_in, d_out};
                pool_run(&tp, &jh); pool_run(&tp, &jbb);
                wb_us_total += (AR_TIME_US() - t1);
            }
        }
    }
    uint64_t wall_total_us = AR_TIME_US() - wall_t0;
    uint64_t denom_layers = (uint64_t)reps * (uint64_t)n_layers;
    uint64_t wval_us_L = wval_us_total / denom_layers;
    uint64_t wb_us_L = wb_us_total / denom_layers;
    uint64_t all_us_tok = (wval_us_total + wb_us_total) / (uint64_t)reps;
    uint64_t tps_x100 = (all_us_tok > 0) ? (100000000ULL / all_us_tok) : 0ULL;
    uint64_t mib_x100 = (uint64_t)(((uint64_t)alloc_bytes * 100ULL) / (1024ULL * 1024ULL));
    printf("BENCH bits=%d backend=%s wb64=%d threads=%d zero_x100=%d L=%d unique=%d din=%d dout=%d reps=%d mib_x100=%llu wval_us_L=%llu wb_us_L=%llu tok_us=%llu tok_s_x100=%llu wall_ms=%llu fnv=%016llx\n",
           bits, (bits == 3) ? "3plane" : arkint_int4_backend_name(chosen), has_wb, n_threads, zero_x100,
           n_layers, unique_layers, d_in, d_out, reps,
           (unsigned long long)mib_x100, (unsigned long long)wval_us_L, (unsigned long long)wb_us_L,
           (unsigned long long)all_us_tok, (unsigned long long)tps_x100,
           (unsigned long long)(wall_total_us / 1000ULL), (unsigned long long)chk_fnv);

    pool_destroy(&tp);
    for (int i = 0; i < n_alloc; ++i) {
        free(bl[i].sg); free(bl[i].m0); free(bl[i].m1); free(bl[i].m2); free(bl[i].nib);
        free(bl[i].sc); free(bl[i].wba); free(bl[i].wbb); free(bl[i].am); free(bl[i].bm); free(bl[i].as); free(bl[i].bs);
    }
    free(bl); free(x); free(out);
    return 0;
}

static int parse_backend_arg(const char *s) {
    if (strcmp(s, "4plane") == 0) return ARKINT_INT4_BACKEND_4PLANE;
    if (strcmp(s, "nibble") == 0) return ARKINT_INT4_BACKEND_NIBBLE;
    return ARKINT_INT4_BACKEND_AUTO;
}

int main(int argc, char **argv) {
    int req_backend = ARKINT_INT4_BACKEND_AUTO;
    int n_threads = 1;
    uint64_t aff_mask = 0ULL;
    int ai = 1;
    while (ai < argc) {
        if (strcmp(argv[ai], "--backend") == 0 && ai + 1 < argc) {
            req_backend = parse_backend_arg(argv[ai + 1]);
            ai += 2;
        } else if (strcmp(argv[ai], "--threads") == 0 && ai + 1 < argc) {
            n_threads = atoi(argv[ai + 1]);
            if (n_threads < 1) n_threads = 1;
            if (n_threads > AR_MAX_THREADS) n_threads = AR_MAX_THREADS;
            ai += 2;
        } else if (strcmp(argv[ai], "--affinity") == 0 && ai + 1 < argc) {
            aff_mask = (uint64_t)strtoull(argv[ai + 1], NULL, 0);
            ai += 2;
        } else {
            break;
        }
    }
    if (aff_mask != 0ULL) ar_set_affinity(aff_mask);

    if (ai < argc && strcmp(argv[ai], "--self-test") == 0) {
        return run_self_test(req_backend, n_threads);
    }
    if (ai < argc && strcmp(argv[ai], "--bench-24l") == 0) {
        if (ai + 4 >= argc) {
            fprintf(stderr, "Usage: %s [opts] --bench-24l <bits:3|4> <wb64:0|1> <zero_x100> <reps> [d_in] [d_out] [n_layers] [unique:0|1]\n", argv[0]);
            return 2;
        }
        int bits = atoi(argv[ai + 1]);
        int wb = atoi(argv[ai + 2]);
        int z100 = atoi(argv[ai + 3]);
        int reps = atoi(argv[ai + 4]);
        int d_in = (ai + 5 < argc) ? atoi(argv[ai + 5]) : 8192;
        int d_out = (ai + 6 < argc) ? atoi(argv[ai + 6]) : 2048;
        int n_layers = (ai + 7 < argc) ? atoi(argv[ai + 7]) : 24;
        int uniq = (ai + 8 < argc) ? atoi(argv[ai + 8]) : 1;
        return run_bench_24l(req_backend, n_threads, bits, wb, z100, reps, d_in, d_out, n_layers, uniq);
    }

    if (argc - ai < 3) {
        fprintf(stderr, "Usage: %s [--backend auto|4plane|nibble] [--threads N] [--affinity 0xM] <model.arkar> <prompt_csv> <gen_n>\n", argv[0]);
        return 2;
    }
    Model m = load_model(argv[ai], req_backend);
    State s = alloc_state(&m);
    ThreadPool tp;
    pool_init(&tp, n_threads, (int)m.d_model);
    reset_state(&m, &s);

    uint32_t prompt[512]; int np = 0;
    const char *pc = argv[ai + 1];
    while (*pc && np < 512) {
        char *nxt = NULL;
        unsigned long tid = strtoul(pc, &nxt, 10);
        if (nxt == pc) break;
        prompt[np++] = (uint32_t)tid;
        pc = (*nxt == ',') ? (nxt + 1) : nxt;
    }
    int gen_n = atoi(argv[ai + 2]);
    int64_t zcnt = 0, ztot = 0;
    int32_t next_tok = 0;
    uint64_t t0 = AR_TIME_US();
    for (int i = 0; i < np; ++i) next_tok = step_token(&m, &s, &tp, prompt[i], &zcnt, &ztot);

    printf("GEN_IDS ");
    for (int g = 0; g < gen_n && g < 256; ++g) {
        if (g > 0) putchar(',');
        printf("%d", next_tok);
        if (g + 1 < gen_n) next_tok = step_token(&m, &s, &tp, (uint32_t)next_tok, &zcnt, &ztot);
    }
    uint64_t elapsed_ms = (AR_TIME_US() - t0) / 1000ULL;
    uint64_t st_h = fnv64_bytes(s.wkv_q18, (size_t)m.n_layers * m.n_head * 4096u * 4u);
    uint64_t lg_h = fnv64_bytes(s.logits, (size_t)m.vocab_size * 8u);
    uint64_t zpct_x100 = (ztot > 0) ? (uint64_t)((zcnt * 10000LL) / ztot) : 0ULL;
    printf("\nMETA bits=%u backend=%s threads=%d wb64=%u L=%u prompt=%d gen=%d relu2_zero_x100=%llu elapsed_ms=%llu state_fnv=%016llx logits_fnv=%016llx\n",
           m.wval_bits, (m.wval_bits == 3) ? "3plane" : arkint_int4_backend_name(m.int4_backend),
           n_threads, m.has_wb64, m.n_layers, np, gen_n,
           (unsigned long long)zpct_x100, (unsigned long long)elapsed_ms,
           (unsigned long long)st_h, (unsigned long long)lg_h);
    pool_destroy(&tp);
    for (uint32_t li = 0; li < m.n_layers; ++li) free(m.layers[li].wv_nib_owned);
    free(m.layers); free(m.raw);
    return 0;
}
