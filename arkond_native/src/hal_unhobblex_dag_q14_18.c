/*
 * Step 43 — `arkond_native/src/hal_unhobblex_dag_q14_18.c`
 * ========================================================
 * Zero-Float Cross-ISA (`x86_64` == `ARM64`, `0` FP instructions in `objdump -d`)
 * Deterministic Multi-Core Parallelism & Certified Reach-Bound Pruning Kernels,
 * adapting the mathematical principles of `villevu/UnhobbleX` (MIT License) to
 * `Arkon`'s `Q14.18` fixed-point recurrent & addressable memory architecture:
 *
 *   1. `arkuhx_dag_exec_q18`:
 *      Barrier-Free Table-Order Slot-Conflict DAG Scheduler (`par_bl2_sph.c` principle)
 *      with Hybrid Spin-Then-Sleep Worker Pool (`parallel.h` / `par.c` principle).
 *      Guarantees `100.000000%` bit-identical final state (`0` differing bits across
 *      `1..16` threads and across `x86_64 == ARM64`) even on NON-COMMUTATIVE `Q14.18`
 *      saturating decay + delta updates!
 *   2. `arkuhx_transposed_gather_q18`:
 *      Lock-Free Scatter-to-Counting-Sort Ordered Gather (`par_273_dyn.c` principle)
 *      for multi-token `Top-2 MoE` / `L2 Product-Key` slot accumulation (`0` atomics in
 *      reduction, `0` differing bits).
 *   3. `arkuhx_reach_bound_argmax_q16`:
 *      Certified Conservative `L1 x L_inf` Reach-Bound Panel Pruning with built-in
 *      Shadow Verifier `bad_skips == 0` (`par_273_coll.c` `par_tricheck` principle).
 *   4. `arkuhx_head_stillness_step_q18`:
 *      `Mode 2 (Exact)` Zero-Delta Dormancy Skip (`0 LSB` error, `fluid_solver.h` exact
 *      shortcut) + `Mode 3 (Arkon+)` Kinetic Stillness Hysteresis Sleep with Periodic
 *      Support Probes (`me_shard_sleep.h` / `settled_liquid.h` principle).
 */

#if !defined(_WIN32)
  #ifndef _DEFAULT_SOURCE
    #define _DEFAULT_SOURCE
  #endif
  #ifndef _POSIX_C_SOURCE
    #define _POSIX_C_SOURCE 200809L
  #endif
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
  #include <pthread.h>
  #include <sched.h>
#endif

#if defined(_WIN32)
  #define ARKON_UHX_API __declspec(dllexport)
  #if defined(_MSC_VER) && !defined(__clang__) && !defined(__restrict__)
    #define __restrict__ __restrict
  #endif
#else
  #define ARKON_UHX_API __attribute__((visibility("default")))
#endif

#define ARKUHX_Q18_ONE 262144LL
#define ARKUHX_Q24_ONE 16777216LL

#if defined(__x86_64__) || defined(__i386__)
  static inline void arkuhx_cpu_pause(void) { __asm__ __volatile__("pause" ::: "memory"); }
#elif defined(__aarch64__)
  static inline void arkuhx_cpu_pause(void) { __asm__ __volatile__("yield" ::: "memory"); }
#elif defined(__riscv)
  /* RISC-V `Zihintpause` (`pause`, FENCE-hint encoding `0x0100000F`, architectural NOP on pre-Zihintpause RV64 cores). */
  static inline void arkuhx_cpu_pause(void) { __asm__ __volatile__(".insn i 0x0F, 0, x0, x0, 0x010" ::: "memory"); }
#else
  static inline void arkuhx_cpu_pause(void) {}
#endif

static inline int64_t arkuhx_ashr64(int64_t x, int s) {
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int64_t arkuhx_iabs64(int64_t x) {
    if (x == (-9223372036854775807LL - 1LL)) return 9223372036854775807LL;
    return (x >= 0) ? x : -x;
}

#if defined(__SIZEOF_INT128__)
__extension__ typedef __int128 arkuhx_i128;
__extension__ typedef unsigned __int128 arkuhx_u128;
static inline arkuhx_i128 arkuhx_i128_from_i64(int64_t x) { return (arkuhx_i128)x; }
static inline arkuhx_i128 arkuhx_add128(arkuhx_i128 a, arkuhx_i128 b) {
    return (arkuhx_i128)((arkuhx_u128)a + (arkuhx_u128)b);
}
static inline arkuhx_i128 arkuhx_neg128(arkuhx_i128 a) {
    return (arkuhx_i128)((arkuhx_u128)0u - (arkuhx_u128)a);
}
static inline arkuhx_i128 arkuhx_mul128(int64_t a, int64_t b) {
    return (arkuhx_i128)a * (arkuhx_i128)b;
}
static inline arkuhx_i128 arkuhx_shl128(arkuhx_i128 x, int s) {
    if (s <= 0) return x;
    return (arkuhx_i128)((arkuhx_u128)x << s);
}
static inline int64_t arkuhx_sat_i128_to_i64(arkuhx_i128 v) {
    const arkuhx_i128 hi = (arkuhx_i128)9223372036854775807LL;
    const arkuhx_i128 lo = (arkuhx_i128)(-9223372036854775807LL);
    if (v > hi) return 9223372036854775807LL;
    if (v < lo) return -9223372036854775807LL;
    return (int64_t)v;
}
static inline arkuhx_i128 arkuhx_ashr128(arkuhx_i128 x, int s) {
    if (s <= 0) return x;
    if (s >= 126) return (x >= 0) ? (arkuhx_i128)0 : (arkuhx_i128)(-1);
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}
static inline int64_t arkuhx_round_rshift_i128(arkuhx_i128 val, int64_t sh) {
    if (sh >= 120) return 0LL;
    if (sh <= 0) return arkuhx_sat_i128_to_i64(val);
    int sh_s = (int)sh;
    arkuhx_i128 bias = ((arkuhx_i128)1) << (sh_s - 1);
    return arkuhx_sat_i128_to_i64(arkuhx_ashr128(val + bias, sh_s));
}
static inline int64_t arkuhx_ceil_rshift_i128(arkuhx_i128 val, int64_t sh) {
    if (sh >= 120) return (val > (arkuhx_i128)0) ? 1LL : 0LL;
    if (sh <= 0) return arkuhx_sat_i128_to_i64(val);
    int sh_s = (int)sh;
    arkuhx_i128 mask = (((arkuhx_i128)1) << sh_s) - (arkuhx_i128)1;
    return arkuhx_sat_i128_to_i64(arkuhx_ashr128(val + mask, sh_s));
}
#else
typedef struct { uint64_t lo; int64_t hi; } arkuhx_i128;
static inline arkuhx_i128 arkuhx_i128_from_i64(int64_t x) {
    arkuhx_i128 r;
    r.lo = (uint64_t)x;
    r.hi = (x < 0) ? -1LL : 0LL;
    return r;
}
static inline arkuhx_i128 arkuhx_add128(arkuhx_i128 a, arkuhx_i128 b) {
    arkuhx_i128 r;
    r.lo = a.lo + b.lo;
    uint64_t carry = (r.lo < a.lo) ? 1ULL : 0ULL;
    r.hi = (int64_t)((uint64_t)a.hi + (uint64_t)b.hi + carry);
    return r;
}
static inline arkuhx_i128 arkuhx_neg128(arkuhx_i128 a) {
    arkuhx_i128 r;
    r.lo = (~a.lo) + 1ULL;
    uint64_t carry = (r.lo == 0ULL) ? 1ULL : 0ULL;
    r.hi = (int64_t)((uint64_t)(~a.hi) + carry);
    return r;
}
static inline arkuhx_i128 arkuhx_mul128(int64_t a, int64_t b) {
    uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
    uint64_t a0 = ua & 0xFFFFFFFFULL, a1 = ua >> 32;
    uint64_t b0 = ub & 0xFFFFFFFFULL, b1 = ub >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t uhi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    if (a < 0) uhi -= ub;
    if (b < 0) uhi -= ua;
    arkuhx_i128 r;
    r.lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    r.hi = (int64_t)uhi;
    return r;
}
static inline arkuhx_i128 arkuhx_shl128(arkuhx_i128 x, int s) {
    if (s <= 0) return x;
    arkuhx_i128 r;
    if (s < 64) {
        r.lo = x.lo << s;
        r.hi = (int64_t)(((uint64_t)x.hi << s) | (x.lo >> (64 - s)));
    } else if (s < 127) {
        r.lo = 0ULL;
        r.hi = (int64_t)(x.lo << (s - 64));
    } else {
        r.lo = 0ULL;
        r.hi = 0LL;
    }
    return r;
}
static inline int64_t arkuhx_sat_i128_to_i64(arkuhx_i128 v) {
    if (v.hi > 0 || (v.hi == 0 && v.lo > 0x7FFFFFFFFFFFFFFFULL)) return 9223372036854775807LL;
    if (v.hi < -1 || (v.hi == -1 && v.lo < 0x8000000000000001ULL)) return -9223372036854775807LL;
    return (int64_t)v.lo;
}
static inline arkuhx_i128 arkuhx_ashr128(arkuhx_i128 x, int s) {
    if (s <= 0) return x;
    arkuhx_i128 r;
    if (s >= 126) {
        r.lo = (x.hi < 0) ? ~0ULL : 0ULL;
        r.hi = (x.hi < 0) ? -1LL : 0LL;
        return r;
    }
    if (s < 64) {
        r.lo = (x.lo >> s) | ((uint64_t)x.hi << (64 - s));
        r.hi = arkuhx_ashr64(x.hi, s);
    } else {
        r.lo = (uint64_t)arkuhx_ashr64(x.hi, s - 64);
        r.hi = (x.hi < 0) ? -1LL : 0LL;
    }
    return r;
}
static inline int64_t arkuhx_round_rshift_i128(arkuhx_i128 val, int64_t sh) {
    if (sh >= 120) return 0LL;
    if (sh <= 0) return arkuhx_sat_i128_to_i64(val);
    int sh_s = (int)sh;
    arkuhx_i128 bias = arkuhx_shl128(arkuhx_i128_from_i64(1LL), sh_s - 1);
    return arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(val, bias), sh_s));
}
static inline int64_t arkuhx_ceil_rshift_i128(arkuhx_i128 val, int64_t sh) {
    if (sh >= 120) return (val.hi > 0 || (val.hi == 0 && val.lo > 0ULL)) ? 1LL : 0LL;
    if (sh <= 0) return arkuhx_sat_i128_to_i64(val);
    int sh_s = (int)sh;
    arkuhx_i128 mask = arkuhx_add128(arkuhx_shl128(arkuhx_i128_from_i64(1LL), sh_s), arkuhx_i128_from_i64(-1LL));
    return arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(val, mask), sh_s));
}
#endif

static inline int32_t arkuhx_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

/* ============================================================================
 * 1. Barrier-Free Table-Order Conflict DAG + Hybrid Spin-Then-Sleep Pool
 * ============================================================================ */

typedef struct {
    int32_t slots[4];     /* up to 4 slot indices touched by this transaction (-1 if unused) */
    int32_t n_slots;      /* 1..4 */
    int32_t decay_q18;    /* non-commutative Q14.18 multiplicative decay */
    int32_t delta_q18;    /* non-commutative Q14.18 additive write impulse */
    int32_t work_iters;   /* deterministic inner-loop work per slot (models rank-r Woodbury/WKV tile) */
} ArkuhxSlotTask;
_Static_assert(sizeof(ArkuhxSlotTask) == 32, "ArkuhxSlotTask C11<->Rust ABI size == 32");

/* Applies one non-commutative fixed-point transition on slot `val`.
 * Order strictly matters: `f_B(f_A(x)) != f_A(f_B(x))` whenever `decay != Q18_ONE`! */
static inline int32_t arkuhx_apply_noncomm_op(int32_t cur_q18, int32_t decay_q18, int32_t delta_q18, int32_t iters) {
    int32_t v = cur_q18;
    int reps = (iters > 0) ? iters : 1;
    for (int r = 0; r < reps; ++r) {
        int64_t decayed = arkuhx_ashr64((int64_t)v * (int64_t)decay_q18 + (1LL << 17), 18);
        v = arkuhx_clamp_i32(decayed + (int64_t)delta_q18);
    }
    return v;
}

ARKON_UHX_API void arkuhx_dag_serial_ref_q18(
    int32_t* slots_q18,
    size_t n_slots_total,
    const ArkuhxSlotTask* tasks,
    size_t n_tasks
) {
    for (size_t i = 0u; i < n_tasks; ++i) {
        const ArkuhxSlotTask* t = &tasks[i];
        for (int k = 0; k < t->n_slots; ++k) {
            int32_t s = t->slots[k];
            if (s >= 0 && (size_t)s < n_slots_total) {
                slots_q18[s] = arkuhx_apply_noncomm_op(slots_q18[s], t->decay_q18, t->delta_q18, t->work_iters);
            }
        }
    }
}

#if !defined(_WIN32)
typedef struct {
    int32_t* slots_q18;
    size_t n_slots_total;
    const ArkuhxSlotTask* tasks;
    int n_tasks;
    int* pred_atomic;
    const int* succ_off;
    const int* succ_flat;
    int* ready_q;
    uint8_t* ready_valid;
    int head_atomic;
    int tail_atomic;
    int completed_atomic;
    int abort_atomic;
} ArkuhxDagJob;

static void arkuhx_dag_worker_loop(ArkuhxDagJob* j) {
    const int n = j->n_tasks;
    int spins = 0;
    int64_t total_yields = 0LL;
    for (;;) {
        if (__atomic_load_n(&j->abort_atomic, __ATOMIC_ACQUIRE) != 0) break;
        int done = __atomic_load_n(&j->completed_atomic, __ATOMIC_ACQUIRE);
        if (done >= n) break;

        /* Claim next queue index only when a ready task slot is actually published */
        int h = __atomic_load_n(&j->head_atomic, __ATOMIC_ACQUIRE);
        if (h < n && __atomic_load_n(&j->ready_valid[h], __ATOMIC_ACQUIRE) != 0u) {
            int expected = h;
            if (__atomic_compare_exchange_n(&j->head_atomic, &expected, h + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                spins = 0;
                total_yields = 0LL;
                int u = j->ready_q[expected];
                const ArkuhxSlotTask* t = &j->tasks[u];
                for (int k = 0; k < t->n_slots; ++k) {
                    int32_t s = t->slots[k];
                    if (s >= 0 && (size_t)s < j->n_slots_total) {
                        j->slots_q18[s] = arkuhx_apply_noncomm_op(
                            j->slots_q18[s], t->decay_q18, t->delta_q18, t->work_iters
                        );
                    }
                }
                /* Wake successors whose last conflicting predecessor just finished (`0` barriers!) */
                int e0 = j->succ_off[u];
                int e1 = j->succ_off[u + 1];
                for (int e = e0; e < e1; ++e) {
                    int v = j->succ_flat[e];
                    if (__atomic_sub_fetch(&j->pred_atomic[v], 1, __ATOMIC_ACQ_REL) == 0) {
                        int pos = __atomic_fetch_add(&j->tail_atomic, 1, __ATOMIC_ACQ_REL);
                        j->ready_q[pos] = v;
                        __atomic_store_n(&j->ready_valid[pos], 1u, __ATOMIC_RELEASE);
                    }
                }
                __atomic_fetch_add(&j->completed_atomic, 1, __ATOMIC_ACQ_REL);
                continue;
            }
        }
        /* Hybrid Spin-Then-Yield (`UnhobbleX` `parallel.h` pattern: 2000 pauses before OS yield) */
        if (spins < 2000) {
            arkuhx_cpu_pause();
            spins += 1;
        } else {
            sched_yield();
            spins = 0;
            total_yields += 1LL;
            if (total_yields > 2000000LL) { __atomic_store_n(&j->abort_atomic, 1, __ATOMIC_RELEASE); break; }
        }
    }
}

static void* arkuhx_dag_pthread_entry(void* arg) {
    arkuhx_dag_worker_loop((ArkuhxDagJob*)arg);
    return NULL;
}
#endif

ARKON_UHX_API int arkuhx_dag_exec_q18(
    int32_t* slots_q18,
    size_t n_slots_total,
    const ArkuhxSlotTask* tasks,
    size_t n_tasks,
    int n_threads,
    size_t min_tasks_for_parallel /* Cost-threshold serial gate (`g_min_us` analog) */
) {
    if (n_tasks == 0u || n_slots_total == 0u || !slots_q18 || !tasks) return 0;
    if (n_tasks > 16777216u || n_slots_total > 67108864u) return -1;
#if defined(_WIN32)
    (void)n_threads;
    (void)min_tasks_for_parallel;
    arkuhx_dag_serial_ref_q18(slots_q18, n_slots_total, tasks, n_tasks);
    return 0;
#else
    if (n_threads <= 1 || n_tasks < min_tasks_for_parallel) {
        arkuhx_dag_serial_ref_q18(slots_q18, n_slots_total, tasks, n_tasks);
        return 0;
    }
    if (n_threads > 16) n_threads = 16;

    const int n = (int)n_tasks;
    int* last_writer = (int*)malloc(n_slots_total * sizeof(int));
    int* pred        = (int*)calloc((size_t)n, sizeof(int));
    int* out_deg     = (int*)calloc((size_t)n, sizeof(int));
    /* Each task has at most 4 incoming dependencies (1 per touched slot) */
    int* edge_src    = (int*)malloc((size_t)n * 4u * sizeof(int));
    int* edge_dst    = (int*)malloc((size_t)n * 4u * sizeof(int));
    if (!last_writer || !pred || !out_deg || !edge_src || !edge_dst) {
        free(last_writer); free(pred); free(out_deg); free(edge_src); free(edge_dst);
        return -1;
    }
    for (size_t s = 0u; s < n_slots_total; ++s) last_writer[s] = -1;

    int n_edges = 0;
    for (int i = 0; i < n; ++i) {
        const ArkuhxSlotTask* t = &tasks[i];
        int seen_prev[4] = {-1, -1, -1, -1};
        int n_seen = 0;
        for (int k = 0; k < t->n_slots && k < 4; ++k) {
            int32_t s = t->slots[k];
            if (s < 0 || (size_t)s >= n_slots_total) continue;
            int prev = last_writer[s];
            if (prev >= 0 && prev != i) {
                int dup = 0;
                for (int m = 0; m < n_seen; ++m) if (seen_prev[m] == prev) dup = 1;
                if (!dup) {
                    seen_prev[n_seen++] = prev;
                    edge_src[n_edges] = prev;
                    edge_dst[n_edges] = i;
                    n_edges += 1;
                    out_deg[prev] += 1;
                    pred[i] += 1;
                }
            }
            last_writer[s] = i;
        }
    }

    int* succ_off  = (int*)malloc(((size_t)n + 1u) * sizeof(int));
    int* succ_cur  = (int*)malloc((size_t)n * sizeof(int));
    int* succ_flat = (int*)malloc(((size_t)n_edges + 1u) * sizeof(int));
    int* ready_q   = (int*)malloc((size_t)n * sizeof(int));
    uint8_t* r_val = (uint8_t*)calloc((size_t)n, sizeof(uint8_t));
    if (!succ_off || !succ_cur || !succ_flat || !ready_q || !r_val) {
        free(last_writer); free(pred); free(out_deg); free(edge_src); free(edge_dst);
        free(succ_off); free(succ_cur); free(succ_flat); free(ready_q); free(r_val);
        return -2;
    }

    succ_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        succ_off[i + 1] = succ_off[i] + out_deg[i];
        succ_cur[i] = succ_off[i];
    }
    for (int e = 0; e < n_edges; ++e) {
        int u = edge_src[e];
        succ_flat[succ_cur[u]++] = edge_dst[e];
    }

    int init_tail = 0;
    for (int i = 0; i < n; ++i) {
        if (pred[i] == 0) {
            ready_q[init_tail] = i;
            r_val[init_tail] = 1u;
            init_tail += 1;
        }
    }

    ArkuhxDagJob job;
    job.slots_q18        = slots_q18;
    job.n_slots_total    = n_slots_total;
    job.tasks            = tasks;
    job.n_tasks          = n;
    job.pred_atomic      = pred;
    job.succ_off         = succ_off;
    job.succ_flat        = succ_flat;
    job.ready_q          = ready_q;
    job.ready_valid      = r_val;
    job.head_atomic      = 0;
    job.tail_atomic      = init_tail;
    job.completed_atomic = 0;
    job.abort_atomic     = 0;

    pthread_t tids[16];
    int spawned = 0;
    for (int w = 1; w < n_threads; ++w) {
        if (pthread_create(&tids[w], NULL, arkuhx_dag_pthread_entry, &job) == 0) {
            spawned = w;
        } else {
            break;
        }
    }
    arkuhx_dag_worker_loop(&job);
    for (int w = 1; w <= spawned; ++w) {
        (void)pthread_join(tids[w], NULL);
    }

    free(last_writer); free(pred); free(out_deg); free(edge_src); free(edge_dst);
    free(succ_off); free(succ_cur); free(succ_flat); free(ready_q); free(r_val);
    return (__atomic_load_n(&job.abort_atomic, __ATOMIC_ACQUIRE) != 0) ? -3 : n_edges;
#endif
}

/* ============================================================================
 * 2. Scatter-to-Counting-Sort Ordered Transposed Gather (`par_273_dyn.c`)
 * ============================================================================ */

ARKON_UHX_API void arkuhx_transposed_gather_q18(
    const int32_t* __restrict__ token_slots_top2, /* [2 * n_tokens], slot indices in [0..n_slots) */
    const int32_t* __restrict__ token_vals_q18,   /* [2 * n_tokens], contributions in Q14.18 */
    size_t n_tokens,
    size_t n_slots,
    int64_t* __restrict__ out_slot_sums_q18       /* [n_slots] */
) {
    const size_t n_edges = 2u * n_tokens;
    size_t* counts = (size_t*)calloc(n_slots + 1u, sizeof(size_t));
    size_t* starts = (size_t*)malloc((n_slots + 1u) * sizeof(size_t));
    size_t* order  = (size_t*)malloc((n_edges + 1u) * sizeof(size_t));
    if (!counts || !starts || !order) {
        free(counts); free(starts); free(order);
        return;
    }

    for (size_t e = 0u; e < n_edges; ++e) {
        int32_t s = token_slots_top2[e];
        if (s >= 0 && (size_t)s < n_slots) counts[(size_t)s] += 1u;
    }
    starts[0] = 0u;
    for (size_t s = 0u; s < n_slots; ++s) {
        starts[s + 1u] = starts[s] + counts[s];
        counts[s] = starts[s];
    }
    /* Fill transposed index strictly in arrival order `e = 0 .. n_edges - 1` */
    for (size_t e = 0u; e < n_edges; ++e) {
        int32_t s = token_slots_top2[e];
        if (s >= 0 && (size_t)s < n_slots) {
            order[counts[(size_t)s]++] = e;
        }
    }
    /* Per-slot ordered gather (`0` locks, `0` atomics, bit-identical to serial scatter!) */
    for (size_t s = 0u; s < n_slots; ++s) {
        int64_t acc = 0LL;
        for (size_t p = starts[s]; p < starts[s + 1u]; ++p) {
            acc += (int64_t)token_vals_q18[order[p]];
        }
        out_slot_sums_q18[s] = acc;
    }

    free(counts);
    free(starts);
    free(order);
}

/* ============================================================================
 * 3. Certified Conservative `L1 x L_inf` Reach-Bound Panel Pruning (`par_273_coll.c`)
 * ============================================================================ */

ARKON_UHX_API void arkuhx_precompute_panel16_bounds_q16(
    const int8_t* __restrict__ w_i8,          /* [rows * d_model] in [-127, +127] */
    const int32_t* __restrict__ row_scale_q16,/* [rows] >= 0 */
    size_t rows,
    size_t d_model,
    int64_t* __restrict__ out_panel_bound_q16 /* [(rows + 15) / 16] */
) {
    const size_t npan = (rows + 15u) / 16u;
    for (size_t p = 0u; p < npan; ++p) {
        int64_t max_b = 0LL;
        for (size_t r = p * 16u; r < (p + 1u) * 16u && r < rows; ++r) {
            int64_t max_w = 0LL;
            const int8_t* wr = w_i8 + r * d_model;
            for (size_t j = 0u; j < d_model; ++j) {
                int64_t aw = arkuhx_iabs64((int64_t)wr[j]);
                if (aw > max_w) max_w = aw;
            }
            arkuhx_i128 rb128 = arkuhx_mul128(max_w, arkuhx_iabs64((int64_t)row_scale_q16[r]));
            int64_t rb = arkuhx_sat_i128_to_i64(rb128);
            if (rb > max_b) max_b = rb;
        }
        out_panel_bound_q16[p] = max_b;
    }
}

ARKON_UHX_API size_t arkuhx_reach_bound_argmax_q16(
    const int8_t* __restrict__ w_i8,
    const int32_t* __restrict__ row_scale_q16,
    const int64_t* __restrict__ panel_bound_q16,
    const size_t* __restrict__ panel_order_lpt, /* panels sorted brightest-bound-first */
    size_t rows,
    size_t d_model,
    const int64_t* __restrict__ x_q16,
    int check_mode,                             /* 1 = shadow-verify every skipped panel (`bad_skips == 0`) */
    size_t* __restrict__ panels_skipped_out,
    size_t* __restrict__ bad_skips_out
) {
    const size_t npan = (rows + 15u) / 16u;
    int64_t x_l1 = 0LL;
    for (size_t j = 0u; j < d_model; ++j) {
        x_l1 += arkuhx_iabs64(x_q16[j]);
    }

    size_t best_row = rows;
    int64_t best_logit = 0LL;
    int have_best = 0;
    size_t skipped = 0u;
    size_t bad = 0u;

    for (size_t ord = 0u; ord < npan; ++ord) {
        const size_t p = panel_order_lpt ? panel_order_lpt[ord] : ord;
        /* Rigorous Holder `L1-L_inf` upper bound on `(sum_j w[r,j]*x[j]) * scale[r] >> 16`:
         * `dot * scale <= x_l1 * panel_bound_q16[p]`. Because `ashr64(..., 16)` is monotonic,
         * `((x_l1 * panel_bound_q16[p]) >> 16) < best_logit` (or `<=` when `best_row < p*16`)
         * certifies ZERO rows in panel `p` can win argmax! */
        if (have_best) {
            arkuhx_i128 ub_raw = arkuhx_mul128(x_l1, panel_bound_q16[p]);
            int64_t ub_q16 = arkuhx_ceil_rshift_i128(ub_raw, 16);
            int can_tie_win = (p * 16u < best_row) ? 1 : 0;
            if (ub_q16 < best_logit || (!can_tie_win && ub_q16 <= best_logit)) {
                skipped += 1u;
                if (check_mode) {
                    for (size_t r = p * 16u; r < (p + 1u) * 16u && r < rows; ++r) {
                        const int8_t* wr = w_i8 + r * d_model;
                        int64_t dot = 0LL;
                        for (size_t j = 0u; j < d_model; ++j) dot += (int64_t)wr[j] * x_q16[j];
                        int64_t lv = arkuhx_round_rshift_i128(arkuhx_mul128(dot, (int64_t)row_scale_q16[r]), 16);
                        if (lv > best_logit || (lv == best_logit && r < best_row)) {
                            bad += 1u;
                        }
                    }
                }
                continue;
            }
        }

        for (size_t r = p * 16u; r < (p + 1u) * 16u && r < rows; ++r) {
            const int8_t* wr = w_i8 + r * d_model;
            int64_t dot = 0LL;
            for (size_t j = 0u; j < d_model; ++j) dot += (int64_t)wr[j] * x_q16[j];
            int64_t lv = arkuhx_round_rshift_i128(arkuhx_mul128(dot, (int64_t)row_scale_q16[r]), 16);
            if (!have_best || lv > best_logit || (lv == best_logit && r < best_row)) {
                have_best = 1;
                best_logit = lv;
                best_row = r;
            }
        }
    }

    if (panels_skipped_out) *panels_skipped_out = skipped;
    if (bad_skips_out) *bad_skips_out = bad;
    return have_best ? best_row : 0u;
}

/* ============================================================================
 * 4. Mode-2 Exact (`0 LSB`) vs Mode-3 Kinetic WKV-7 Head Stillness Step (`Q14.18`)
 *    Implements the exact mathematical shortcut (`d_q24 == Q24_ONE && bb == 0 && ks == 0`)
 *    and optional Mode-3 hysteresis sleep with periodic `1`-in-`probe_period` probes.
 * ============================================================================ */

typedef struct {
    int32_t exact_only;         /* 1 = Mode 2 Exact (`0` differing bits), 0 = Mode 3 Kinetic */
    int32_t still_linf_eps_q18; /* e.g. 512 (~0.00195 in Q14.18) */
    int32_t dwell_steps;        /* e.g. 3 consecutive low-velocity steps before sleep */
    int32_t probe_period;       /* e.g. 8 (periodic support probe) */
    int64_t wake_drive_q16;     /* e.g. 65536 (instant shock wake threshold) */
    int32_t step_clock;
    int32_t stable_count[512];
    uint8_t asleep[512];
    int64_t exact_col_skips;
    int64_t mode3_head_skips;
    int64_t probes_run;
    int64_t wakes;
} ArkuhxStillnessCtrl;

ARKON_UHX_API void arkuhx_stillness_init(
    ArkuhxStillnessCtrl* ctrl,
    int32_t exact_only,
    int32_t still_linf_eps_q18,
    int32_t dwell_steps,
    int32_t probe_period,
    int64_t wake_drive_q16
) {
    if (!ctrl) return;
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->exact_only = exact_only ? 1 : 0;
    ctrl->still_linf_eps_q18 = (still_linf_eps_q18 >= 0) ? still_linf_eps_q18 : 0;
    ctrl->dwell_steps = (dwell_steps > 0) ? dwell_steps : 1;
    ctrl->probe_period = (probe_period > 0) ? probe_period : 1;
    ctrl->wake_drive_q16 = (wake_drive_q16 >= 0) ? wake_drive_q16 : 0;
}

ARKON_UHX_API int32_t arkuhx_head_stillness_step_q18(
    ArkuhxStillnessCtrl* ctrl,
    int32_t n_heads,
    int32_t head_dim,
    int32_t* __restrict__ state_q18,     /* [n_heads * head_dim * head_dim] */
    const int64_t* __restrict__ d_q24,   /* [n_heads * head_dim] */
    const int64_t* __restrict__ kk_q16,  /* [n_heads * head_dim] */
    const int64_t* __restrict__ bb_q16,  /* [n_heads * head_dim] */
    const int64_t* __restrict__ v_q16,   /* [n_heads * head_dim] */
    const int64_t* __restrict__ ks_q16,  /* [n_heads * head_dim] */
    const int64_t* __restrict__ r_q16,   /* [n_heads * head_dim] */
    int64_t* __restrict__ y_out_q16      /* [n_heads * head_dim] */
) {
    if (!ctrl || !state_q18 || !d_q24 || !kk_q16 || !bb_q16 || !v_q16 || !ks_q16 || !r_q16 || !y_out_q16) return -1;
    if (n_heads <= 0 || n_heads > 512 || (head_dim != 64 && head_dim != 128)) return -2;

    ctrl->step_clock += 1;
    const size_t hd = (size_t)head_dim;
    const size_t hd2 = hd * hd;

    for (int32_t h = 0; h < n_heads; ++h) {
        const size_t voff = (size_t)h * hd;
        int32_t* __restrict__ s_head = state_q18 + (size_t)h * hd2;
        const int64_t* __restrict__ dh  = d_q24  + voff;
        const int64_t* __restrict__ kkh = kk_q16 + voff;
        const int64_t* __restrict__ bbh = bb_q16 + voff;
        const int64_t* __restrict__ vh  = v_q16  + voff;
        const int64_t* __restrict__ ksh = ks_q16 + voff;
        const int64_t* __restrict__ rh  = r_q16  + voff;
        int64_t* __restrict__ yh        = y_out_q16 + voff;

        int act_cols[128];
        int n_act = 0;
        for (size_t j = 0u; j < hd; ++j) {
            if (dh[j] == ARKUHX_Q24_ONE && bbh[j] == 0LL && ksh[j] == 0LL) {
                ctrl->exact_col_skips += 1LL;
            } else {
                act_cols[n_act++] = (int)j;
            }
        }

        if (n_act == 0) {
            /* Entire head is algebraically frozen (`0 LSB` difference vs full WKV-7 update!): readout only */
            for (size_t i = 0u; i < hd; ++i) {
                const int32_t* __restrict__ sr = s_head + i * hd;
                arkuhx_i128 y_raw = arkuhx_i128_from_i64(0LL);
                for (size_t j = 0u; j < hd; ++j) {
                    y_raw = arkuhx_add128(y_raw, arkuhx_mul128((int64_t)sr[j], rh[j]));
                }
                yh[i] = arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(y_raw, arkuhx_i128_from_i64(1LL << 17)), 18));
            }
            continue;
        }

        if (!ctrl->exact_only && ctrl->asleep[h]) {
            int64_t max_bb = 0LL, max_ks = 0LL;
            for (size_t j = 0u; j < hd; ++j) {
                int64_t ab = arkuhx_iabs64(bbh[j]);
                int64_t ak = arkuhx_iabs64(ksh[j]);
                if (ab > max_bb) max_bb = ab;
                if (ak > max_ks) max_ks = ak;
            }
            int is_probe = (((ctrl->step_clock + h) % ctrl->probe_period) == 0) ? 1 : 0;
            if (max_bb + max_ks > ctrl->wake_drive_q16) {
                ctrl->asleep[h] = 0u;
                ctrl->stable_count[h] = 0;
                ctrl->wakes += 1LL;
            } else if (!is_probe) {
                ctrl->mode3_head_skips += 1LL;
                for (size_t i = 0u; i < hd; ++i) {
                    const int32_t* __restrict__ sr = s_head + i * hd;
                    arkuhx_i128 y_raw = arkuhx_i128_from_i64(0LL);
                    for (size_t j = 0u; j < hd; ++j) {
                        y_raw = arkuhx_add128(y_raw, arkuhx_mul128((int64_t)sr[j], rh[j]));
                    }
                    yh[i] = arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(y_raw, arkuhx_i128_from_i64(1LL << 17)), 18));
                }
                continue;
            } else {
                ctrl->probes_run += 1LL;
            }
        }

        int64_t max_delta = 0LL;
        for (size_t i = 0u; i < hd; ++i) {
            int32_t* __restrict__ sr = s_head + i * hd;
            arkuhx_i128 dot_kk = arkuhx_i128_from_i64(0LL);
            for (size_t j = 0u; j < hd; ++j) {
                dot_kk = arkuhx_add128(dot_kk, arkuhx_mul128((int64_t)sr[j], kkh[j]));
            }
            int64_t sa_i = arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(arkuhx_neg128(dot_kk), arkuhx_i128_from_i64(1LL << 15)), 16));
            int64_t v_i  = vh[i];

            for (int c = 0; c < n_act; ++c) {
                int j = act_cols[c];
                int32_t old_s = sr[j];
                arkuhx_i128 t1 = arkuhx_mul128((int64_t)old_s, dh[j]);
                arkuhx_i128 t2 = arkuhx_shl128(arkuhx_mul128(sa_i, bbh[j]), 8);
                arkuhx_i128 t3 = arkuhx_shl128(arkuhx_mul128(v_i, ksh[j]), 10);
                arkuhx_i128 sn = arkuhx_ashr128(arkuhx_add128(arkuhx_add128(t1, t2), arkuhx_add128(t3, arkuhx_i128_from_i64(1LL << 23))), 24);
                int32_t new_s = arkuhx_clamp_i32(arkuhx_sat_i128_to_i64(sn));
                sr[j] = new_s;
                if (!ctrl->exact_only) {
                    int64_t dl = arkuhx_iabs64((int64_t)new_s - (int64_t)old_s);
                    if (dl > max_delta) max_delta = dl;
                }
            }

            arkuhx_i128 y_raw = arkuhx_i128_from_i64(0LL);
            for (size_t j = 0u; j < hd; ++j) {
                y_raw = arkuhx_add128(y_raw, arkuhx_mul128((int64_t)sr[j], rh[j]));
            }
            yh[i] = arkuhx_sat_i128_to_i64(arkuhx_ashr128(arkuhx_add128(y_raw, arkuhx_i128_from_i64(1LL << 17)), 18));
        }

        if (!ctrl->exact_only) {
            if (max_delta <= (int64_t)ctrl->still_linf_eps_q18) {
                ctrl->stable_count[h] += 1;
                if (ctrl->stable_count[h] >= ctrl->dwell_steps) {
                    ctrl->asleep[h] = 1u;
                }
            } else {
                if (ctrl->asleep[h]) ctrl->wakes += 1LL;
                ctrl->asleep[h] = 0u;
                ctrl->stable_count[h] = 0;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 5. Certified `.arkro` Dual-INT8 Readout Pruning:
 *    - `arkuhx_holder_dual_int8_argmax`: 1-Scalar Panel Hölder `L1 x L_inf`
 *    - `arkuhx_isrc_dual_int8_argmax`: Exact Integer Subspace-Residual Cauchy (`ISRC`)
 *      Decomposes `(w_r << 7) = P^T c_r + e_r` in exact integers with `E_r = ceil(||e_r||_2)`,
 *      guaranteeing `bad_skips == 0` and `100.000000%` bit-exact argmax token & logit parity
 *      with `arkon_hal_readout_logits_q14_18` (`0` floating-point instructions!).
 * ============================================================================ */

#if defined(__SIZEOF_INT128__)
static inline uint64_t arkuhx_isqrt_floor_u128(arkuhx_u128 n) {
    if (n < (arkuhx_u128)2u) return (uint64_t)n;
    int bits = 0;
    arkuhx_u128 tmp = n;
    while (tmp != (arkuhx_u128)0u) {
        bits += 1;
        tmp >>= 1;
    }
    int shift = (bits + 1) & ~1;
    arkuhx_u128 x = ((arkuhx_u128)1u) << (shift / 2);
    for (;;) {
        arkuhx_u128 nx = (x + n / x) >> 1;
        if (nx >= x) return (uint64_t)x;
        x = nx;
    }
}

static inline int64_t arkuhx_isqrt_ceil_u128(arkuhx_u128 n) {
    if (n == (arkuhx_u128)0u) return 0LL;
    uint64_t f = arkuhx_isqrt_floor_u128(n);
    arkuhx_u128 sq = (arkuhx_u128)f * (arkuhx_u128)f;
    return (sq < n) ? (int64_t)(f + 1ULL) : (int64_t)f;
}
#else
static inline int64_t arkuhx_isqrt_ceil_u128(uint64_t n) {
    if (n == 0ULL) return 0LL;
    uint64_t x = n;
    uint64_t y = (x + 1ULL) >> 1;
    while (y < x) { x = y; y = (x + n / x) >> 1; }
    return (x * x < n) ? (int64_t)(x + 1ULL) : (int64_t)x;
}
#endif

static int64_t arkuhx_quantize_act_dual_int8_14b(
    const int64_t* __restrict__ x_q16,
    int d_in,
    int32_t* __restrict__ out_x14
) {
    int64_t m = 0LL;
    for (int i = 0; i < d_in; ++i) {
        int64_t ax = arkuhx_iabs64(x_q16[i]);
        if (ax > m) m = ax;
    }
    int64_t b = 1LL;
    for (int bit = 1; bit < 14; ++bit) {
        int64_t thresh = 16319LL >> (14 - bit);
        if (m > thresh) b = (int64_t)(bit + 1);
    }
    for (int bit = 14; bit < 38; ++bit) {
        int64_t thresh = (int64_t)((uint64_t)16319ULL << (bit - 14));
        if (m > thresh) b = (int64_t)(bit + 1);
    }
    if (b < 14LL) {
        int lsh = (int)(14LL - b);
        for (int i = 0; i < d_in; ++i) {
            int64_t xn = (int64_t)((uint64_t)x_q16[i] << lsh);
            int64_t xh = arkuhx_ashr64(xn + 64LL, 7);
            if (xh > 127LL) xh = 127LL;
            if (xh < -127LL) xh = -127LL;
            int64_t xl = xn - (xh * 128LL);
            if (xl > 127LL) xl = 127LL;
            if (xl < -127LL) xl = -127LL;
            out_x14[i] = (int32_t)(xh * 128LL + xl);
        }
    } else {
        int rsh = (int)(b - 14LL);
        for (int i = 0; i < d_in; ++i) {
            int64_t xn = (rsh > 0) ? arkuhx_ashr64(x_q16[i] + ((int64_t)((uint64_t)1ULL << (rsh - 1))), rsh) : x_q16[i];
            int64_t xh = arkuhx_ashr64(xn + 64LL, 7);
            if (xh > 127LL) xh = 127LL;
            if (xh < -127LL) xh = -127LL;
            int64_t xl = xn - (xh * 128LL);
            if (xl > 127LL) xl = 127LL;
            if (xl < -127LL) xl = -127LL;
            out_x14[i] = (int32_t)(xh * 128LL + xl);
        }
    }
    return b;
}

typedef struct {
    int32_t vocab_size;
    int32_t d_model;
    int32_t rank_r;
    int8_t*  head_rm_i8;       /* [vocab_size * d_model] transposed row-major copy of .arkro head_i8 */
    int64_t* panel_smin;       /* [n_panels] min w_rshift in panel */
    int64_t* panel_bound_mult; /* [n_panels] max ceil(W_inf[r] * w_mult[r] / 2^{rsh - smin}) */
    int32_t* panel_order;      /* [n_panels] brightest-bound-first panel indices */
    int8_t*  basis_p_i8;       /* [rank_r * d_model] pure-integer deflated power-iteration directions */
    int16_t* coeff_c_i16;      /* [vocab_size * rank_r] integer subspace coefficients */
    int64_t* resid_e_ceil;     /* [vocab_size] exact ceil(||(w_r << 7) - P^T c_r||_2) */
} ArkuhxReadoutPruneIndex;

ARKON_UHX_API void arkuhx_free_readout_prune_index(ArkuhxReadoutPruneIndex* idx) {
    if (!idx) return;
    free(idx->head_rm_i8);
    free(idx->panel_smin);
    free(idx->panel_bound_mult);
    free(idx->panel_order);
    free(idx->basis_p_i8);
    free(idx->coeff_c_i16);
    free(idx->resid_e_ceil);
    memset(idx, 0, sizeof(*idx));
}

ARKON_UHX_API int32_t arkuhx_init_readout_prune_index(
    ArkuhxReadoutPruneIndex* idx,
    const int8_t* __restrict__ head_colmajor_i8, /* [d_model * vocab_size] from .arkro */
    const int64_t* __restrict__ head_mult_q24,   /* [vocab_size] */
    const int64_t* __restrict__ head_rshift,     /* [vocab_size] */
    int32_t vocab_size,
    int32_t d_model,
    int32_t rank_r
) {
    if (!idx || !head_colmajor_i8 || !head_mult_q24 || !head_rshift) return -1;
    if (vocab_size <= 0 || vocab_size > 524288 || d_model <= 0 || d_model > 32768 || rank_r < 0 || rank_r > 64) return -2;
    memset(idx, 0, sizeof(*idx));

    const size_t V = (size_t)vocab_size;
    const size_t D = (size_t)d_model;
    const size_t npan = (V + 15u) / 16u;
    const size_t R = (size_t)rank_r;

    idx->vocab_size = vocab_size;
    idx->d_model = d_model;
    idx->rank_r = rank_r;
    idx->head_rm_i8 = (int8_t*)malloc(V * D);
    idx->panel_smin = (int64_t*)malloc(npan * sizeof(int64_t));
    idx->panel_bound_mult = (int64_t*)malloc(npan * sizeof(int64_t));
    idx->panel_order = (int32_t*)malloc(npan * sizeof(int32_t));
    if (!idx->head_rm_i8 || !idx->panel_smin || !idx->panel_bound_mult || !idx->panel_order) {
        arkuhx_free_readout_prune_index(idx);
        return -3;
    }

    /* 1. Transpose `[D, V]` -> row-major `[V, D]` for cache-contiguous 16-row panel evaluation */
    for (size_t k = 0u; k < D; ++k) {
        const int8_t* src_col = head_colmajor_i8 + k * V;
        for (size_t r = 0u; r < V; ++r) {
            idx->head_rm_i8[r * D + k] = src_col[r];
        }
    }

    /* 2. Precompute exact 16-row Panel Hölder `L1 x L_inf` bounds & brightest-first LPT order */
    uint64_t* sort_keys = (uint64_t*)malloc(npan * sizeof(uint64_t));
    if (!sort_keys) {
        arkuhx_free_readout_prune_index(idx);
        return -3;
    }
    for (size_t p = 0u; p < npan; ++p) {
        size_t r0 = p * 16u;
        size_t r1 = (r0 + 16u < V) ? (r0 + 16u) : V;
        int64_t smin = head_rshift[r0];
        for (size_t r = r0 + 1u; r < r1; ++r) {
            if (head_rshift[r] < smin) smin = head_rshift[r];
        }
        if (smin < 0LL) smin = 0LL;
        int64_t max_bm = 0LL;
        for (size_t r = r0; r < r1; ++r) {
            const int8_t* wr = idx->head_rm_i8 + r * D;
            int64_t w_inf = 0LL;
            for (size_t k = 0u; k < D; ++k) {
                int64_t aw = arkuhx_iabs64((int64_t)wr[k]);
                if (aw > w_inf) w_inf = aw;
            }
            int64_t prod = w_inf * arkuhx_iabs64(head_mult_q24[r]);
            int ds = (int)(head_rshift[r] - smin);
            int64_t bm = (ds <= 0) ? prod : ((ds >= 62) ? 1LL : ((prod + ((int64_t)((uint64_t)1ULL << ds) - 1LL)) >> ds));
            if (bm > max_bm) max_bm = bm;
        }
        idx->panel_smin[p] = smin;
        idx->panel_bound_mult[p] = max_bm;
        idx->panel_order[p] = (int32_t)p;
        int norm_sh = (smin <= 24LL) ? (int)(24LL - smin) : 0;
        sort_keys[p] = (norm_sh > 0 && (uint64_t)max_bm < (1ULL << (63 - norm_sh)))
                     ? ((uint64_t)max_bm << norm_sh)
                     : (uint64_t)max_bm;
    }
    /* Deterministic insertion/shell sort descending by `sort_keys[p]`, tie-breaking on `p` */
    for (size_t gap = npan / 2u; gap > 0u; gap /= 2u) {
        for (size_t i = gap; i < npan; ++i) {
            int32_t tmp_p = idx->panel_order[i];
            uint64_t tmp_k = sort_keys[tmp_p];
            size_t j = i;
            while (j >= gap) {
                int32_t prv_p = idx->panel_order[j - gap];
                uint64_t prv_k = sort_keys[prv_p];
                if (prv_k > tmp_k || (prv_k == tmp_k && prv_p < tmp_p)) break;
                idx->panel_order[j] = prv_p;
                j -= gap;
            }
            idx->panel_order[j] = tmp_p;
        }
    }
    free(sort_keys);

    /* 3. Optional Rank-R Pure-Integer Subspace-Residual Cauchy (`ISRC`) Basis & Exact Residual Norms */
    if (R > 0u) {
        idx->basis_p_i8 = (int8_t*)calloc(R * D, sizeof(int8_t));
        idx->coeff_c_i16 = (int16_t*)calloc(V * R, sizeof(int16_t));
        idx->resid_e_ceil = (int64_t*)calloc(V, sizeof(int64_t));
        const size_t n_sub = (V <= 1024u) ? V : 1024u;
        const size_t stride = (V / n_sub > 0u) ? (V / n_sub) : 1u;
        int32_t* sub_res_q7 = (int32_t*)malloc(n_sub * D * sizeof(int32_t));
        int64_t* p_norm2 = (int64_t*)calloc(R, sizeof(int64_t));
        int64_t* vec_cur = (int64_t*)malloc(D * sizeof(int64_t));
        int64_t* vec_nxt = (int64_t*)malloc(D * sizeof(int64_t));
        if (!idx->basis_p_i8 || !idx->coeff_c_i16 || !idx->resid_e_ceil || !sub_res_q7 || !p_norm2 || !vec_cur || !vec_nxt) {
            free(sub_res_q7); free(p_norm2); free(vec_cur); free(vec_nxt);
            arkuhx_free_readout_prune_index(idx);
            return -4;
        }
        for (size_t s = 0u; s < n_sub; ++s) {
            const int8_t* wr = idx->head_rm_i8 + (s * stride) * D;
            for (size_t k = 0u; k < D; ++k) {
                sub_res_q7[s * D + k] = (int32_t)wr[k] * 128;
            }
        }
        /* Extract `R` deflated principal directions in pure integer arithmetic (`3` power steps per mode) */
        for (size_t m = 0u; m < R; ++m) {
            for (size_t k = 0u; k < D; ++k) {
                vec_cur[k] = (((k + m * 17u) & 1u) == 0u) ? 127LL : -127LL;
            }
            for (int it = 0; it < 3; ++it) {
                memset(vec_nxt, 0, D * sizeof(int64_t));
                for (size_t s = 0u; s < n_sub; ++s) {
                    const int32_t* sr = sub_res_q7 + s * D;
                    int64_t dot = 0LL;
                    for (size_t k = 0u; k < D; ++k) dot += (int64_t)sr[k] * vec_cur[k];
                    int64_t sc_dot = arkuhx_ashr64(dot, 14);
                    for (size_t k = 0u; k < D; ++k) vec_nxt[k] += sc_dot * (int64_t)sr[k];
                }
                int64_t mx = 1LL;
                for (size_t k = 0u; k < D; ++k) {
                    int64_t av = arkuhx_iabs64(vec_nxt[k]);
                    if (av > mx) mx = av;
                }
                for (size_t k = 0u; k < D; ++k) {
                    int64_t qv = (vec_nxt[k] * 127LL) / mx;
                    if (qv > 127LL) qv = 127LL;
                    if (qv < -127LL) qv = -127LL;
                    vec_cur[k] = qv;
                }
            }
            int64_t n2 = 0LL;
            int8_t* pm = idx->basis_p_i8 + m * D;
            for (size_t k = 0u; k < D; ++k) {
                int8_t pv = (int8_t)vec_cur[k];
                pm[k] = pv;
                n2 += (int64_t)pv * (int64_t)pv;
            }
            p_norm2[m] = (n2 > 0LL) ? n2 : 1LL;
            for (size_t s = 0u; s < n_sub; ++s) {
                int32_t* sr = sub_res_q7 + s * D;
                int64_t dot = 0LL;
                for (size_t k = 0u; k < D; ++k) dot += (int64_t)sr[k] * (int64_t)pm[k];
                int64_t c_val = (dot >= 0LL) ? ((dot + p_norm2[m] / 2LL) / p_norm2[m])
                                             : -(((-dot) + p_norm2[m] / 2LL) / p_norm2[m]);
                if (c_val > 32767LL) c_val = 32767LL;
                if (c_val < -32767LL) c_val = -32767LL;
                for (size_t k = 0u; k < D; ++k) {
                    int64_t nxt = (int64_t)sr[k] - c_val * (int64_t)pm[k];
                    sr[k] = arkuhx_clamp_i32(nxt);
                }
            }
        }
        /* Compute greedy deflated integer coefficients `C[r, m]` and EXACT residual ceiling L2 norm `E_r` for every vocabulary row `r` */
        int64_t* row_res = vec_cur;
        for (size_t r = 0u; r < V; ++r) {
            const int8_t* wr = idx->head_rm_i8 + r * D;
            for (size_t k = 0u; k < D; ++k) row_res[k] = (int64_t)wr[k] * 128LL;
            int16_t* cr = idx->coeff_c_i16 + r * R;
            for (size_t m = 0u; m < R; ++m) {
                const int8_t* pm = idx->basis_p_i8 + m * D;
                int64_t dot = 0LL;
                for (size_t k = 0u; k < D; ++k) dot += row_res[k] * (int64_t)pm[k];
                int64_t c_val = (dot >= 0LL) ? ((dot + p_norm2[m] / 2LL) / p_norm2[m])
                                             : -(((-dot) + p_norm2[m] / 2LL) / p_norm2[m]);
                if (c_val > 32767LL) c_val = 32767LL;
                if (c_val < -32767LL) c_val = -32767LL;
                cr[m] = (int16_t)c_val;
                for (size_t k = 0u; k < D; ++k) {
                    row_res[k] -= (int64_t)cr[m] * (int64_t)pm[k];
                }
            }
#if defined(__SIZEOF_INT128__)
            arkuhx_u128 err_sq = (arkuhx_u128)0u;
            for (size_t k = 0u; k < D; ++k) {
                int64_t ek = row_res[k];
                uint64_t aek = (uint64_t)arkuhx_iabs64(ek);
                err_sq += (arkuhx_u128)aek * (arkuhx_u128)aek;
            }
#else
            uint64_t err_sq = 0ULL;
            for (size_t k = 0u; k < D; ++k) {
                uint64_t aek = (uint64_t)arkuhx_iabs64(row_res[k]);
                err_sq += aek * aek;
            }
#endif
            idx->resid_e_ceil[r] = arkuhx_isqrt_ceil_u128(err_sq);
        }
        free(sub_res_q7);
        free(p_norm2);
        free(vec_cur);
        free(vec_nxt);
    }
    return 0;
}

static inline int64_t arkuhx_eval_exact_dual_int8_row(
    const int8_t* __restrict__ wr,
    const int32_t* __restrict__ x14,
    int d_model,
    int64_t mult_q24,
    int64_t rshift,
    int64_t base_sh,
    int64_t pen_q16
) {
    int64_t acc_14b = 0LL;
    int k = 0;
    for (; k + 4 <= d_model; k += 4) {
        acc_14b += (int64_t)wr[k + 0] * (int64_t)x14[k + 0]
                 + (int64_t)wr[k + 1] * (int64_t)x14[k + 1]
                 + (int64_t)wr[k + 2] * (int64_t)x14[k + 2]
                 + (int64_t)wr[k + 3] * (int64_t)x14[k + 3];
    }
    for (; k < d_model; ++k) {
        acc_14b += (int64_t)wr[k] * (int64_t)x14[k];
    }
    arkuhx_i128 prod = arkuhx_mul128(acc_14b, mult_q24);
    return arkuhx_round_rshift_i128(prod, base_sh + rshift) - pen_q16;
}

ARKON_UHX_API int32_t arkuhx_pruned_readout_argmax_q14_18(
    const ArkuhxReadoutPruneIndex* idx,
    const int64_t* __restrict__ x_ln_q16,        /* [d_model] post-ln_out Q16 vector */
    const int64_t* __restrict__ head_mult_q24,   /* [vocab_size] */
    const int64_t* __restrict__ head_rshift,     /* [vocab_size] */
    const uint8_t* __restrict__ rep_pen_mask,    /* [vocab_size], 1 if penalized else 0 (nullable) */
    int64_t rep_pen_q16,
    int32_t mode,                                /* 1 = 1-Scalar Panel Hölder, 2 = Rank-R ISRC Cauchy */
    int32_t check_mode,                          /* 1 = shadow-verify every skipped row (`bad_skips == 0`) */
    size_t* __restrict__ rows_skipped_out,
    size_t* __restrict__ bad_skips_out,
    int64_t* __restrict__ best_logit_out
) {
    if (!idx || !x_ln_q16 || !head_mult_q24 || !head_rshift) return -1;
    const int D = (int)idx->d_model;
    const size_t V = (size_t)idx->vocab_size;
    int32_t* x14 = (int32_t*)malloc((size_t)D * sizeof(int32_t));
    if (!x14) return -2;

    const int64_t b_raw = arkuhx_quantize_act_dual_int8_14b(x_ln_q16, D, x14);
    const int64_t b_scale = (b_raw > 38LL) ? 38LL : ((b_raw < 1LL) ? 1LL : b_raw);
    const int64_t base_sh = 38LL - b_scale;

    size_t best_r = V;
    int64_t best_lv = 0LL;
    int have_best = 0;
    size_t rows_skipped = 0u;
    size_t bad_skips = 0u;

    if (mode == 2 && idx->rank_r > 0 && idx->basis_p_i8 && idx->coeff_c_i16 && idx->resid_e_ceil) {
        const size_t R = (size_t)idx->rank_r;
        int64_t y_proj[64];
        for (size_t m = 0u; m < R; ++m) {
            const int8_t* pm = idx->basis_p_i8 + m * (size_t)D;
            int64_t s = 0LL;
            for (int k = 0; k < D; ++k) s += (int64_t)pm[k] * (int64_t)x14[k];
            y_proj[m] = s;
        }
#if defined(__SIZEOF_INT128__)
        arkuhx_u128 x2_sq = (arkuhx_u128)0u;
        for (int k = 0; k < D; ++k) {
            uint64_t ax = (uint64_t)arkuhx_iabs64((int64_t)x14[k]);
            x2_sq += (arkuhx_u128)ax * (arkuhx_u128)ax;
        }
#else
        uint64_t x2_sq = 0ULL;
        for (int k = 0; k < D; ++k) {
            uint64_t ax = (uint64_t)arkuhx_iabs64((int64_t)x14[k]);
            x2_sq += ax * ax;
        }
#endif
        const int64_t x_l2_ceil = arkuhx_isqrt_ceil_u128(x2_sq);

        /* Pass 1: Fast coarse `R`-MAC scan to find top-8 candidate rows and seed a sharp `best_lv` incumbent! */
        size_t seed_rows[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        int64_t seed_scores[8];
        int n_seeds = 0;
        int64_t* p_cache = (int64_t*)malloc(V * sizeof(int64_t));
        if (!p_cache) { free(x14); return -3; }

        for (size_t r = 0u; r < V; ++r) {
            const int16_t* cr = idx->coeff_c_i16 + r * R;
            int64_t pr = 0LL;
            for (size_t m = 0u; m < R; ++m) pr += (int64_t)cr[m] * y_proj[m];
            p_cache[r] = pr;
            /* Coarse scaled proxy score for seeding incumbent */
            int64_t approx_acc = arkuhx_ashr64(pr, 7);
            int64_t pen = (rep_pen_mask && rep_pen_mask[r]) ? rep_pen_q16 : 0LL;
            int64_t approx_lv = arkuhx_round_rshift_i128(arkuhx_mul128(approx_acc, head_mult_q24[r]), base_sh + head_rshift[r]) - pen;
            if (n_seeds < 8) {
                int pos = n_seeds++;
                while (pos > 0 && (approx_lv > seed_scores[pos - 1] || (approx_lv == seed_scores[pos - 1] && r < seed_rows[pos - 1]))) {
                    seed_scores[pos] = seed_scores[pos - 1];
                    seed_rows[pos] = seed_rows[pos - 1];
                    pos -= 1;
                }
                seed_scores[pos] = approx_lv;
                seed_rows[pos] = r;
            } else if (approx_lv > seed_scores[7] || (approx_lv == seed_scores[7] && r < seed_rows[7])) {
                int pos = 7;
                while (pos > 0 && (approx_lv > seed_scores[pos - 1] || (approx_lv == seed_scores[pos - 1] && r < seed_rows[pos - 1]))) {
                    seed_scores[pos] = seed_scores[pos - 1];
                    seed_rows[pos] = seed_rows[pos - 1];
                    pos -= 1;
                }
                seed_scores[pos] = approx_lv;
                seed_rows[pos] = r;
            }
        }

        uint8_t* evaluated = (uint8_t*)calloc(V, sizeof(uint8_t));
        if (!evaluated) { free(p_cache); free(x14); return -3; }

        for (int si = 0; si < n_seeds; ++si) {
            size_t r = seed_rows[si];
            if (evaluated[r]) continue;
            evaluated[r] = 1u;
            int64_t pen = (rep_pen_mask && rep_pen_mask[r]) ? rep_pen_q16 : 0LL;
            int64_t lv = arkuhx_eval_exact_dual_int8_row(
                idx->head_rm_i8 + r * (size_t)D, x14, D, head_mult_q24[r], head_rshift[r], base_sh, pen
            );
            if (!have_best || lv > best_lv || (lv == best_lv && r < best_r)) {
                have_best = 1;
                best_lv = lv;
                best_r = r;
            }
        }

        /* Pass 2: Certified ISRC pruning check across all remaining rows (`0` false skips mathematically guaranteed!
         * Both shifts use `arkuhx_ceil_rshift_i128` (strict ceiling toward +inf), strictly dominating `round_rshift_i128`!) */
        for (size_t r = 0u; r < V; ++r) {
            if (evaluated[r]) continue;
            int64_t pen = (rep_pen_mask && rep_pen_mask[r]) ? rep_pen_q16 : 0LL;
            arkuhx_i128 num128 = arkuhx_add128(arkuhx_i128_from_i64(p_cache[r]), arkuhx_mul128(idx->resid_e_ceil[r], x_l2_ceil));
            int64_t acc_ub = arkuhx_ceil_rshift_i128(num128, 7);
            int64_t ub_lv = arkuhx_ceil_rshift_i128(
                arkuhx_mul128(acc_ub, head_mult_q24[r]),
                base_sh + head_rshift[r]
            ) - pen;

            int can_tie_win = (r < best_r) ? 1 : 0;
            if (have_best && (ub_lv < best_lv || (!can_tie_win && ub_lv <= best_lv))) {
                rows_skipped += 1u;
                if (check_mode) {
                    int64_t true_lv = arkuhx_eval_exact_dual_int8_row(
                        idx->head_rm_i8 + r * (size_t)D, x14, D, head_mult_q24[r], head_rshift[r], base_sh, pen
                    );
                    if (true_lv > best_lv || (true_lv == best_lv && r < best_r)) {
                        bad_skips += 1u;
                    }
                }
                continue;
            }

            int64_t lv = arkuhx_eval_exact_dual_int8_row(
                idx->head_rm_i8 + r * (size_t)D, x14, D, head_mult_q24[r], head_rshift[r], base_sh, pen
            );
            if (!have_best || lv > best_lv || (lv == best_lv && r < best_r)) {
                have_best = 1;
                best_lv = lv;
                best_r = r;
            }
        }
        free(evaluated);
        free(p_cache);
    } else {
        /* Mode 1: 1-Scalar 16-Row Panel Hölder `L1 x L_inf` Pruning */
        int64_t x14_l1 = 0LL;
        for (int k = 0; k < D; ++k) x14_l1 += arkuhx_iabs64((int64_t)x14[k]);
        const size_t npan = (V + 15u) / 16u;
        for (size_t ord = 0u; ord < npan; ++ord) {
            const size_t p = (size_t)idx->panel_order[ord];
            const size_t r0 = p * 16u;
            const size_t r1 = (r0 + 16u < V) ? (r0 + 16u) : V;
            if (have_best) {
                arkuhx_i128 ub_prod = arkuhx_mul128(x14_l1, idx->panel_bound_mult[p]);
                int64_t ub_lv = arkuhx_ceil_rshift_i128(ub_prod, base_sh + idx->panel_smin[p]);
                int can_tie_win = (r0 < best_r) ? 1 : 0;
                if (ub_lv < best_lv || (!can_tie_win && ub_lv <= best_lv)) {
                    rows_skipped += (r1 - r0);
                    if (check_mode) {
                        for (size_t r = r0; r < r1; ++r) {
                            int64_t pen = (rep_pen_mask && rep_pen_mask[r]) ? rep_pen_q16 : 0LL;
                            int64_t true_lv = arkuhx_eval_exact_dual_int8_row(
                                idx->head_rm_i8 + r * (size_t)D, x14, D, head_mult_q24[r], head_rshift[r], base_sh, pen
                            );
                            if (true_lv > best_lv || (true_lv == best_lv && r < best_r)) {
                                bad_skips += 1u;
                            }
                        }
                    }
                    continue;
                }
            }
            for (size_t r = r0; r < r1; ++r) {
                int64_t pen = (rep_pen_mask && rep_pen_mask[r]) ? rep_pen_q16 : 0LL;
                int64_t lv = arkuhx_eval_exact_dual_int8_row(
                    idx->head_rm_i8 + r * (size_t)D, x14, D, head_mult_q24[r], head_rshift[r], base_sh, pen
                );
                if (!have_best || lv > best_lv || (lv == best_lv && r < best_r)) {
                    have_best = 1;
                    best_lv = lv;
                    best_r = r;
                }
            }
        }
    }

    free(x14);
    if (rows_skipped_out) *rows_skipped_out = rows_skipped;
    if (bad_skips_out) *bad_skips_out = bad_skips;
    if (best_logit_out) *best_logit_out = best_lv;
    return have_best ? (int32_t)best_r : 0;
}
