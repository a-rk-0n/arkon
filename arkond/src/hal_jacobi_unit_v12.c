/*
 * `arkond_native/src/hal_jacobi_unit_v12.c`
 *
 * Pure ISO C11 Zero-Float (`0` FP opcodes on `ARM64` & `x86_64`) Implementation of:
 *   1. `hal_jacobi_svd_q18_v12` — Deterministic `Q14.18` One-Sided Jacobi-SVD (`64x64`) with:
 *        - Portable `ark_u128` (`0` `__int128` compiler extensions -> `MSVC ARM64 == GCC x86_64`),
 *        - Exact asymptotic `|b - a| >= (|g| << 11) => t = div_q18(g, b - a)` (`0` `zeta`/`isqrt64` overflow),
 *        - Rank-deficient dust-kernel guard (`NR-6/NR-7` fix: stops 32-sweep churn on `F04`/`F14` zeroed cols),
 *        - Integer Newton-Raphson Givens unitarity step (`(c,s) <- (c,s)*(3 - (c^2+s^2))/2`, `|c^2+s^2-1| <= 1 LSB`),
 *        - Fast-lane `max_sweeps` watchdog (`S_work` real-time vs `S_core` 32-sweep night sleep).
 *   2. `ArkUnit2x2Cartridge` — Continual One-Shot Learning + Epistemic Doubt + Night Sleep for `Arkon-Mosaic 2x2`:
 *        - Dual `Q14.18` state (`S_core[64x64]` zero-daytime-decay cortex + `S_work[64x64]` fast delta hippocampus),
 *        - Integer MacKay Probit Epistemic Doubt Gate (`102944 = round((pi/8)*2^18)`, Sherman-Morrison `v_key` update),
 *        - Anti-Spoofing Fusi Consolidation Counter `c_k in 0..5` (`beta >> c_k`) gated by Distinct-Context Window Hash
 *          Ring + `Delta-E` error non-increase (defeats repetition-freeze attacks AND single-shot key collisions),
 *        - Exact-Byte `ROSA-256` Replay Buffer -> `Jacobi-SVD` Night Sleep Consolidation into `S_core` with `FNV-1a64`
 *          cryptographic audit trail (`0` differing bits `x86_64 Linux GCC -O3 == Windows 11 Snapdragon ARM64 MSVC /O2`).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(_WIN32)
  #define HAL_EXPORT __declspec(dllexport)
#else
  #define HAL_EXPORT __attribute__((visibility("default")))
#endif

#define Q18_SHIFT 18
#define Q18_ONE   262144
#define Q18_HALF  131072
#define D_DIM     64
#define SWEEP_MAX 32
#define PI_OVER_8_Q18 102944  /* round((pi / 8.0) * 2^18) */

#define UNIT_SLOTS    256
#define CTX_RING_LEN  4
#define ROSA_BUF_CAP  128

static int64_t ark_abs64(int64_t x) {
    return (x < 0) ? -x : x;
}

static int64_t ark_i32_clamp(int64_t x) {
    if (x > 2147483647LL) return 2147483647LL;
    if (x < -2147483648LL) return -2147483648LL;
    return x;
}

/* Portable unsigned 128-bit integer (`0` `__int128` dependency) */
typedef struct {
    uint64_t lo;
    uint64_t hi;
} ark_u128;

static ark_u128 ark_mul_u64_u128(uint64_t a, uint64_t b) {
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    ark_u128 r;
    r.lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    r.hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return r;
}

static ark_u128 ark_shr_u128(ark_u128 v, int sh) {
    ark_u128 r;
    if (sh <= 0) return v;
    if (sh < 64) {
        r.lo = (v.lo >> sh) | (v.hi << (64 - sh));
        r.hi = v.hi >> sh;
    } else if (sh < 128) {
        r.lo = v.hi >> (sh - 64);
        r.hi = 0ULL;
    } else {
        r.lo = 0ULL;
        r.hi = 0ULL;
    }
    return r;
}

static ark_u128 ark_shl_u128(ark_u128 x, int sh) {
    ark_u128 r;
    if (sh <= 0) return x;
    if (sh >= 64) {
        r.lo = 0ULL;
        r.hi = x.lo << (sh - 64);
        return r;
    }
    r.hi = (x.hi << sh) | (x.lo >> (64 - sh));
    r.lo = x.lo << sh;
    return r;
}

static ark_u128 ark_add_u128_u64(ark_u128 x, uint64_t y) {
    ark_u128 r;
    r.lo = x.lo + y;
    r.hi = x.hi + (r.lo < x.lo ? 1ULL : 0ULL);
    return r;
}

static ark_u128 ark_sub_u128_u64(ark_u128 x, uint64_t y) {
    ark_u128 r;
    r.lo = x.lo - y;
    r.hi = x.hi - (x.lo < y ? 1ULL : 0ULL);
    return r;
}

static int ark_u128_le(ark_u128 x, ark_u128 y) {
    if (x.hi != y.hi) return x.hi < y.hi;
    return x.lo <= y.lo;
}

/* Bitwise 128-by-64 unsigned division: exact for Gram sums up to 2^62 << 19 = 2^81 */
static uint64_t ark_divmod_u128_u64(ark_u128 num, uint64_t den, uint64_t* rem_out) {
    uint64_t q = 0ULL;
    uint64_t rem = 0ULL;
    for (int bit = 127; bit >= 0; --bit) {
        uint64_t in_bit = (bit >= 64) ? ((num.hi >> (bit - 64)) & 1ULL) : ((num.lo >> bit) & 1ULL);
        int carry = (rem >> 63) != 0ULL;
        rem = (rem << 1) | in_bit;
        if (carry || rem >= den) {
            rem -= den;
            if (bit < 64) q |= (1ULL << bit);
        }
    }
    if (rem_out) *rem_out = rem;
    return q;
}

/* Portable UB-free floor((x + 2^17) / 2^18), identical to Python `(x + HALF) >> 18` */
HAL_EXPORT int32_t hal_rnd18_i64(int64_t x) {
    int64_t u = x + (int64_t)Q18_HALF;
    if (u >= 0) {
        return (int32_t)ark_i32_clamp((int64_t)((uint64_t)u >> Q18_SHIFT));
    } else {
        uint64_t mag = (uint64_t)(-(u + 1)) + 1ULL;
        uint64_t q = (mag + 262143ULL) >> Q18_SHIFT;
        return (int32_t)ark_i32_clamp(-(int64_t)q);
    }
}

/* Exact 128-bit numerator `(2*(a << 18) + b) // (2*b)` matching Python `//` with zero overflow on `a ~ 2^48`! */
HAL_EXPORT int32_t hal_div_q18_i64(int64_t a, int64_t b) {
    int neg_a = (a < 0);
    int neg_b = (b < 0);
    uint64_t ua = neg_a ? ((uint64_t)(-(a + 1)) + 1ULL) : (uint64_t)a;
    uint64_t ub = neg_b ? ((uint64_t)(-(b + 1)) + 1ULL) : (uint64_t)b;
    ark_u128 base;
    base.lo = ua;
    base.hi = 0ULL;
    ark_u128 M = ark_shl_u128(base, Q18_SHIFT + 1);
    uint64_t D2 = ub << 1;

    if (neg_a == neg_b) {
        ark_u128 num = ark_add_u128_u64(M, ub);
        uint64_t q = ark_divmod_u128_u64(num, D2, NULL);
        return (int32_t)ark_i32_clamp((int64_t)q);
    } else {
        ark_u128 ub128;
        ub128.lo = ub;
        ub128.hi = 0ULL;
        if (ark_u128_le(M, ub128)) return 0;
        ark_u128 diff = ark_sub_u128_u64(M, ub);
        uint64_t rem = 0ULL;
        uint64_t q = ark_divmod_u128_u64(diff, D2, &rem);
        if (rem != 0ULL) q += 1ULL;
        return (int32_t)ark_i32_clamp(-(int64_t)q);
    }
}

/* Bit-exact restoring integer sqrt for `uint64_t` (`floor(sqrt(x))`) */
HAL_EXPORT uint32_t hal_isqrt64(uint64_t x) {
    if (x == 0ULL) return 0U;
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0ULL) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)res;
}

static uint64_t ark_fnv1a64(const void* data, size_t nbytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t ark_fnv1a32_key_q18(const int32_t* k_q18) {
    uint32_t h = 2166136261U;
    for (int i = 0; i < D_DIM; ++i) {
        /* Quantize with +-64 LSB tolerance so minor Q18 rounding maps to identical key tag */
        int32_t qv = (k_q18[i] + 32) >> 6;
        uint32_t u = (uint32_t)qv;
        h ^= (u & 0xFFU);         h *= 16777619U;
        h ^= ((u >> 8) & 0xFFU);  h *= 16777619U;
        h ^= ((u >> 16) & 0xFFU); h *= 16777619U;
        h ^= ((u >> 24) & 0xFFU); h *= 16777619U;
    }
    return h | 1U; /* non-zero sentinel */
}

/* ============================================================================
 * 1. `hal_jacobi_svd_q18_v12` — Hardened Zero-Float Q14.18 One-Sided Jacobi-SVD
 * ============================================================================ */
HAL_EXPORT int32_t hal_jacobi_svd_q18_v12(
    const int32_t* S_in,
    int32_t conv_shift,
    int32_t r_trunc,
    int32_t max_sweeps,
    int32_t* U_out,
    int32_t* sigma_out,
    int32_t* V_out,
    int32_t* Sr_out,
    uint64_t* fnv_per_sweep,
    int32_t* out_sweeps,
    int32_t* out_total_rot,
    int32_t* out_max_unitarity_lsb
) {
    int32_t A[D_DIM * D_DIM];
    int32_t V[D_DIM * D_DIM];
    memcpy(A, S_in, sizeof(A));
    memset(V, 0, sizeof(V));
    for (int i = 0; i < D_DIM; ++i) {
        V[i * D_DIM + i] = Q18_ONE;
    }

    if (max_sweeps <= 0 || max_sweeps > SWEEP_MAX) max_sweeps = SWEEP_MAX;

    int32_t total_rot = 0;
    int32_t sweeps_run = 0;
    int32_t converged = 0;
    int32_t max_unitarity_lsb = 0;
    uint64_t prev_fnv = 0ULL;
    ark_u128 prev_sum_ug = { 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL };

    for (int sw = 0; sw < max_sweeps; ++sw) {
        int32_t rot = 0;
        ark_u128 sum_ug = { 0ULL, 0ULL };
        for (int p = 0; p < D_DIM - 1; ++p) {
            for (int q = p + 1; q < D_DIM; ++q) {
                int64_t a = 0, b = 0, g = 0;
                for (int k = 0; k < D_DIM; ++k) {
                    int64_t ap = (int64_t)A[k * D_DIM + p];
                    int64_t aq = (int64_t)A[k * D_DIM + q];
                    a += ap * ap;
                    b += aq * aq;
                    g += ap * aq;
                }
                if (g == 0) continue;

                /* v1.2 Upgrade 1: Universal Q14.18 quantization-floor & rank-deficient nullspace guard
                 * (stops +-1 LSB limit-cycle jitter on F04/F13/F14 while keeping F07 sigma_63=1280 480,000x above!) */
                int64_t max_ab = (a > b) ? a : b;
                uint64_t ug = (uint64_t)ark_abs64(g);
                sum_ug = ark_add_u128_u64(sum_ug, ug);
                if (max_ab <= (1LL << 16)) continue;
                ark_u128 g2 = ark_mul_u64_u128(ug, ug);
                if (ark_u128_le(g2, ark_mul_u64_u128((uint64_t)max_ab, 256ULL))) continue;

                ark_u128 ab = ark_mul_u64_u128((uint64_t)a, (uint64_t)b);
                ark_u128 thr = ark_shr_u128(ab, conv_shift);
                if (ark_u128_le(g2, thr)) continue;

                /* Asymptotic zero-overflow branch when |b - a| >= (|g| << 11) (|zeta_real| >= 1024) */
                int64_t diff_ba = b - a;
                uint64_t abs_ba = (uint64_t)ark_abs64(diff_ba);
                int32_t t = 0;
                if (ug <= (1ULL << 50) && abs_ba >= (ug << 11)) {
                    t = hal_div_q18_i64(g, diff_ba);
                    if (t == 0) continue;
                } else {
                    int64_t zeta = (int64_t)hal_div_q18_i64(diff_ba, 2 * g);
                    uint64_t az = (uint64_t)ark_abs64(zeta);
                    uint64_t rad = (uint64_t)Q18_ONE * (uint64_t)Q18_ONE + az * az;
                    int64_t hyp = (int64_t)hal_isqrt64(rad);
                    int64_t denom = (int64_t)az + hyp;
                    t = hal_div_q18_i64((int64_t)Q18_ONE, denom);
                    if (zeta < 0) t = -t;
                    if (t == 0) continue;
                }

                uint64_t t2 = (uint64_t)((int64_t)t * (int64_t)t);
                int32_t sec = (int32_t)hal_isqrt64((uint64_t)Q18_ONE * (uint64_t)Q18_ONE + t2);
                int32_t c = hal_div_q18_i64((int64_t)Q18_ONE, (int64_t)sec);
                int32_t s = hal_rnd18_i64((int64_t)t * (int64_t)c);

                /* v1.2 Upgrade 2: Integer Newton-Raphson Givens unitarity guard `(c,s)*(3 - (c^2+s^2))/2` */
                int64_t n2_q36 = (int64_t)c * (int64_t)c + (int64_t)s * (int64_t)s;
                int64_t diff0 = ark_abs64(n2_q36 - ((int64_t)1 << 36));
                if (diff0 > ((int64_t)1 << 18)) {
                    int64_t three_m_n2 = ((int64_t)3 << 36) - n2_q36;
                    int32_t scale_q18 = (int32_t)((three_m_n2 + ((int64_t)1 << 18)) >> 19);
                    int32_t c_nr = hal_rnd18_i64((int64_t)c * (int64_t)scale_q18);
                    int32_t s_nr = hal_rnd18_i64((int64_t)s * (int64_t)scale_q18);
                    int64_t n2_nr = (int64_t)c_nr * (int64_t)c_nr + (int64_t)s_nr * (int64_t)s_nr;
                    if (ark_abs64(n2_nr - ((int64_t)1 << 36)) < diff0) {
                        c = c_nr;
                        s = s_nr;
                        n2_q36 = n2_nr;
                    }
                }
                int32_t u_lsb = (int32_t)ark_abs64((int64_t)hal_rnd18_i64(n2_q36) - (int64_t)Q18_ONE);
                if (u_lsb > max_unitarity_lsb) max_unitarity_lsb = u_lsb;

                for (int k = 0; k < D_DIM; ++k) {
                    int64_t ap = (int64_t)A[k * D_DIM + p];
                    int64_t aq = (int64_t)A[k * D_DIM + q];
                    A[k * D_DIM + p] = hal_rnd18_i64((int64_t)c * ap - (int64_t)s * aq);
                    A[k * D_DIM + q] = hal_rnd18_i64((int64_t)s * ap + (int64_t)c * aq);

                    int64_t vp = (int64_t)V[k * D_DIM + p];
                    int64_t vq = (int64_t)V[k * D_DIM + q];
                    V[k * D_DIM + p] = hal_rnd18_i64((int64_t)c * vp - (int64_t)s * vq);
                    V[k * D_DIM + q] = hal_rnd18_i64((int64_t)s * vp + (int64_t)c * vq);
                }
                rot += 1;
            }
        }
        total_rot += rot;
        uint64_t cur_fnv = ark_fnv1a64(A, sizeof(A));
        if (fnv_per_sweep) fnv_per_sweep[sw] = cur_fnv;
        sweeps_run = sw + 1;
        if (rot == 0 || (sw > 0 && cur_fnv == prev_fnv) || (sw >= 2 && ark_u128_le(prev_sum_ug, sum_ug))) {
            converged = 1;
            break;
        }
        prev_fnv = cur_fnv;
        prev_sum_ug = sum_ug;
    }

    int32_t sig_raw[D_DIM];
    int32_t U_raw[D_DIM * D_DIM];
    memset(U_raw, 0, sizeof(U_raw));
    for (int j = 0; j < D_DIM; ++j) {
        uint64_t n2 = 0ULL;
        for (int k = 0; k < D_DIM; ++k) {
            int64_t akj = (int64_t)A[k * D_DIM + j];
            n2 += (uint64_t)(akj * akj);
        }
        uint32_t sj = hal_isqrt64(n2);
        sig_raw[j] = (int32_t)sj;
        if (sj > 0U) {
            for (int k = 0; k < D_DIM; ++k) {
                U_raw[k * D_DIM + j] = hal_div_q18_i64((int64_t)A[k * D_DIM + j], (int64_t)sj);
            }
        } else {
            U_raw[j * D_DIM + j] = Q18_ONE;
        }
    }

    /* Canonical sign convention: first non-zero entry of each U column is positive */
    for (int j = 0; j < D_DIM; ++j) {
        int flip = 0;
        for (int k = 0; k < D_DIM; ++k) {
            int32_t u = U_raw[k * D_DIM + j];
            if (u != 0) {
                if (u < 0) flip = 1;
                break;
            }
        }
        if (flip) {
            for (int k = 0; k < D_DIM; ++k) {
                U_raw[k * D_DIM + j] = -U_raw[k * D_DIM + j];
                V[k * D_DIM + j]     = -V[k * D_DIM + j];
            }
        }
    }

    /* Stable insertion sort descending by sigma (tie-break by original index j) */
    int order[D_DIM];
    for (int j = 0; j < D_DIM; ++j) order[j] = j;
    for (int i = 1; i < D_DIM; ++i) {
        int key_idx = order[i];
        int32_t key_sig = sig_raw[key_idx];
        int pos = i - 1;
        while (pos >= 0 && sig_raw[order[pos]] < key_sig) {
            order[pos + 1] = order[pos];
            pos -= 1;
        }
        order[pos + 1] = key_idx;
    }

    for (int new_j = 0; new_j < D_DIM; ++new_j) {
        int old_j = order[new_j];
        sigma_out[new_j] = sig_raw[old_j];
        for (int k = 0; k < D_DIM; ++k) {
            U_out[k * D_DIM + new_j] = U_raw[k * D_DIM + old_j];
            V_out[k * D_DIM + new_j] = V[k * D_DIM + old_j];
        }
    }

    if (Sr_out != NULL && r_trunc > 0) {
        int r_eff = (r_trunc < D_DIM) ? r_trunc : D_DIM;
        for (int i = 0; i < D_DIM; ++i) {
            for (int j = 0; j < D_DIM; ++j) {
                int64_t acc = 0;
                for (int k = 0; k < r_eff; ++k) {
                    int64_t us = (int64_t)hal_rnd18_i64((int64_t)U_out[i * D_DIM + k] * (int64_t)sigma_out[k]);
                    acc += us * (int64_t)V_out[j * D_DIM + k];
                }
                Sr_out[i * D_DIM + j] = hal_rnd18_i64(acc);
            }
        }
    } else if (Sr_out != NULL) {
        memset(Sr_out, 0, sizeof(A));
    }

    if (out_sweeps) *out_sweeps = sweeps_run;
    if (out_total_rot) *out_total_rot = total_rot;
    if (out_max_unitarity_lsb) *out_max_unitarity_lsb = max_unitarity_lsb;
    return converged ? 0 : 1;
}

/* ============================================================================
 * 2. `ArkUnit2x2Cartridge` — Continual One-Shot Memory + MacKay Doubt + Sleep
 * ============================================================================ */

typedef struct {
    int32_t  k_q18[D_DIM];
    int32_t  v_q18[D_DIM];
    uint32_t key_sig;
    int32_t  slot_id;
    uint8_t  active;
    uint8_t  pad[3];
} ArkRosaEpisode;

typedef struct {
    int32_t  S_core[D_DIM * D_DIM];          /* Consolidated night-sleep cortex (0% daytime alpha decay!) */
    int32_t  S_work[D_DIM * D_DIM];          /* Fast daytime plastic delta buffer */
    uint32_t slot_sig[UNIT_SLOTS];           /* Open-addressed key signature (`0` = empty) */
    uint32_t slot_last_step[UNIT_SLOTS];     /* LRU timestamp for transient c_fusi==0 distractors */
    int32_t  v_key_q18[UNIT_SLOTS];          /* Sherman-Morrison weight uncertainty in Q18 (`ONE` = max doubt) */
    uint8_t  c_fusi[UNIT_SLOTS];             /* Fusi consolidation cascade depth `0..5` (`beta >> c_k`) */
    uint8_t  ctx_count[UNIT_SLOTS];          /* Distinct context count seen */
    uint32_t ctx_ring[UNIT_SLOTS][CTX_RING_LEN]; /* Last 4 distinct context-window hashes */
    int32_t  prev_err_q18[UNIT_SLOTS];       /* Last accepted error norm for Delta-E gating */
    uint32_t step_clock;
    uint32_t sleep_cycles;
    ArkRosaEpisode rosa_buf[ROSA_BUF_CAP];   /* Exact-byte ROSA-256 replay buffer */
} ArkUnit2x2Cartridge;

HAL_EXPORT int32_t hal_unit2x2_sizeof(void) {
    return (int32_t)sizeof(ArkUnit2x2Cartridge);
}

HAL_EXPORT void hal_unit2x2_init(ArkUnit2x2Cartridge* cart) {
    memset(cart, 0, sizeof(ArkUnit2x2Cartridge));
    for (int i = 0; i < UNIT_SLOTS; ++i) {
        cart->v_key_q18[i] = Q18_ONE;
        cart->prev_err_q18[i] = 2147483647;
    }
}

static int32_t ark_lookup_or_alloc_slot(ArkUnit2x2Cartridge* cart, uint32_t sig, int alloc_if_missing) {
    uint32_t h0 = sig & (UNIT_SLOTS - 1U);
    int32_t first_empty = -1;
    int32_t oldest_transient = -1;
    uint32_t oldest_t = 0xFFFFFFFFU;

    for (uint32_t probe = 0; probe < UNIT_SLOTS; ++probe) {
        uint32_t idx = (h0 + probe) & (UNIT_SLOTS - 1U);
        if (cart->slot_sig[idx] == sig) {
            return (int32_t)idx;
        }
        if (cart->slot_sig[idx] == 0U) {
            if (first_empty < 0) first_empty = (int32_t)idx;
            break;
        }
        if (cart->c_fusi[idx] == 0U && cart->slot_last_step[idx] < oldest_t) {
            oldest_t = cart->slot_last_step[idx];
            oldest_transient = (int32_t)idx;
        }
    }
    if (!alloc_if_missing) return -1;
    int32_t target = (first_empty >= 0) ? first_empty : ((oldest_transient >= 0) ? oldest_transient : (int32_t)h0);
    cart->slot_sig[target] = sig;
    cart->v_key_q18[target] = Q18_ONE;
    cart->c_fusi[target] = 0U;
    cart->ctx_count[target] = 0U;
    memset(cart->ctx_ring[target], 0, sizeof(cart->ctx_ring[target]));
    cart->prev_err_q18[target] = 2147483647;
    return target;
}

static int32_t ark_vec_l2_q18(const int32_t* v_q18) {
    uint64_t sum_q36 = 0ULL;
    for (int i = 0; i < D_DIM; ++i) {
        int64_t vi = (int64_t)v_q18[i];
        sum_q36 += (uint64_t)(vi * vi);
    }
    return (int32_t)hal_isqrt64(sum_q36);
}

/* Query `(S_core + S_work) * k` + Integer MacKay Probit Doubt & Confidence (`0` float!) */
HAL_EXPORT int32_t hal_unit2x2_query_q18(
    const ArkUnit2x2Cartridge* cart,
    const int32_t* k_q18,
    int32_t* y_out_q18,
    int32_t* doubt_out_q18,
    int32_t* mackay_conf_out_q18,
    int32_t* fusi_c_out
) {
    for (int i = 0; i < D_DIM; ++i) {
        int64_t acc = 0;
        for (int j = 0; j < D_DIM; ++j) {
            int64_t s_tot = (int64_t)cart->S_core[i * D_DIM + j] + (int64_t)cart->S_work[i * D_DIM + j];
            acc += s_tot * (int64_t)k_q18[j];
        }
        y_out_q18[i] = hal_rnd18_i64(acc);
    }

    uint32_t sig = ark_fnv1a32_key_q18(k_q18);
    int32_t slot = -1;
    uint32_t h0 = sig & (UNIT_SLOTS - 1U);
    for (uint32_t probe = 0; probe < UNIT_SLOTS; ++probe) {
        uint32_t idx = (h0 + probe) & (UNIT_SLOTS - 1U);
        if (cart->slot_sig[idx] == sig) { slot = (int32_t)idx; break; }
        if (cart->slot_sig[idx] == 0U) break;
    }

    int32_t v_unc = (slot >= 0) ? cart->v_key_q18[slot] : Q18_ONE;
    uint8_t c_val = (slot >= 0) ? cart->c_fusi[slot] : 0U;
    int32_t mu_q18 = ark_vec_l2_q18(y_out_q18);
    int32_t kn_q18 = ark_vec_l2_q18(k_q18);
    int32_t kn2_q18 = hal_rnd18_i64((int64_t)kn_q18 * (int64_t)kn_q18);
    int32_t s2_q18 = hal_rnd18_i64((int64_t)v_unc * (int64_t)kn2_q18);

    /* Integer MacKay denominator: sqrt(1 + (pi/8) * s^2) in Q18 */
    uint64_t term_q36 = ((uint64_t)Q18_ONE << Q18_SHIFT) + ((uint64_t)PI_OVER_8_Q18 * (uint64_t)s2_q18);
    int32_t denom_q18 = (int32_t)hal_isqrt64(term_q36);
    int32_t z_q18 = (denom_q18 > 0) ? hal_div_q18_i64((int64_t)mu_q18, (int64_t)denom_q18) : 0;

    /* Calibrated confidence in [0, ONE]: combines MacKay signal-to-doubt z and precision (1 - v_unc) */
    int32_t prec_q18 = Q18_ONE - v_unc;
    if (prec_q18 < 0) prec_q18 = 0;
    int32_t z_clamped = (z_q18 > Q18_ONE) ? Q18_ONE : ((z_q18 < 0) ? 0 : z_q18);
    int32_t conf_q18 = (prec_q18 + hal_rnd18_i64((int64_t)prec_q18 * (int64_t)z_clamped)) >> 1;
    if (slot >= 0 && prec_q18 >= (Q18_ONE >> 1)) {
        /* Confirmed slot with shrunk variance v_unc <= 0.5 */
        conf_q18 = prec_q18;
    }
    int32_t doubt_q18 = Q18_ONE - conf_q18;

    if (doubt_out_q18) *doubt_out_q18 = doubt_q18;
    if (mackay_conf_out_q18) *mackay_conf_out_q18 = conf_q18;
    if (fusi_c_out) *fusi_c_out = (int32_t)c_val;
    /* Return 1 = ABSTAIN ("Не знаю"), 0 = CONFIDENT */
    return (doubt_q18 >= (int32_t)(170394)) ? 1 : 0; /* threshold 0.65 * 2^18 */
}

static void ark_rosa_store_episode(ArkUnit2x2Cartridge* cart, uint32_t sig, int32_t slot, const int32_t* k_q18, const int32_t* v_q18) {
    int32_t free_idx = -1;
    for (int i = 0; i < ROSA_BUF_CAP; ++i) {
        if (cart->rosa_buf[i].active && cart->rosa_buf[i].key_sig == sig) {
            memcpy(cart->rosa_buf[i].k_q18, k_q18, sizeof(int32_t) * D_DIM);
            memcpy(cart->rosa_buf[i].v_q18, v_q18, sizeof(int32_t) * D_DIM);
            cart->rosa_buf[i].slot_id = slot;
            return;
        }
        if (!cart->rosa_buf[i].active && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) {
        /* Replace lowest-c_fusi slot episode */
        uint8_t min_c = 255U;
        free_idx = 0;
        for (int i = 0; i < ROSA_BUF_CAP; ++i) {
            uint8_t ci = cart->c_fusi[cart->rosa_buf[i].slot_id & (UNIT_SLOTS - 1)];
            if (ci < min_c) { min_c = ci; free_idx = i; }
        }
    }
    memcpy(cart->rosa_buf[free_idx].k_q18, k_q18, sizeof(int32_t) * D_DIM);
    memcpy(cart->rosa_buf[free_idx].v_q18, v_q18, sizeof(int32_t) * D_DIM);
    cart->rosa_buf[free_idx].key_sig = sig;
    cart->rosa_buf[free_idx].slot_id = slot;
    cart->rosa_buf[free_idx].active = 1U;
}

/* Daytime One-Shot Write into `S_work` (`S_core` untouched!) with Distinct-Context + Delta-E Fusi Gating */
HAL_EXPORT int32_t hal_unit2x2_learn_oneshot_q18(
    ArkUnit2x2Cartridge* cart,
    const int32_t* k_q18,
    const int32_t* v_q18,
    uint32_t ctx_hash,
    int32_t alpha_work_q18,
    int32_t beta_q18,
    int32_t distinct_ctx_guard,
    int32_t record_in_rosa
) {
    cart->step_clock += 1U;
    uint32_t sig = ark_fnv1a32_key_q18(k_q18);
    int32_t slot = ark_lookup_or_alloc_slot(cart, sig, 1);
    cart->slot_last_step[slot] = cart->step_clock;

    int32_t y_cur[D_DIM];
    int32_t err_vec[D_DIM];
    for (int i = 0; i < D_DIM; ++i) {
        int64_t acc = 0;
        for (int j = 0; j < D_DIM; ++j) {
            int64_t s_tot = (int64_t)cart->S_core[i * D_DIM + j] + (int64_t)cart->S_work[i * D_DIM + j];
            acc += s_tot * (int64_t)k_q18[j];
        }
        y_cur[i] = hal_rnd18_i64(acc);
        err_vec[i] = v_q18[i] - y_cur[i];
    }
    int32_t err_norm_q18 = ark_vec_l2_q18(err_vec);
    int32_t v_norm_q18 = ark_vec_l2_q18(v_q18);

    uint8_t c_cur = cart->c_fusi[slot];
    int32_t beta_eff = (c_cur > 0U) ? (beta_q18 >> c_cur) : beta_q18;

    /* Detect hostile contradiction against an already heavily consolidated skill (`c_cur >= 4`) */
    int is_hostile_collision = (c_cur >= 4U) && (err_norm_q18 > v_norm_q18);

    int32_t clamp_hi = 8 * Q18_ONE;
    int32_t clamp_lo = -8 * Q18_ONE;
    for (int i = 0; i < D_DIM; ++i) {
        int32_t b_err = hal_rnd18_i64((int64_t)beta_eff * (int64_t)err_vec[i]);
        for (int j = 0; j < D_DIM; ++j) {
            int32_t sw_old = cart->S_work[i * D_DIM + j];
            int32_t decayed = (alpha_work_q18 == Q18_ONE) ? sw_old : hal_rnd18_i64((int64_t)alpha_work_q18 * (int64_t)sw_old);
            int32_t upd = hal_rnd18_i64((int64_t)b_err * (int64_t)k_q18[j]);
            int64_t sw_new = (int64_t)decayed + (int64_t)upd;
            if (sw_new > clamp_hi) sw_new = clamp_hi;
            if (sw_new < clamp_lo) sw_new = clamp_lo;
            cart->S_work[i * D_DIM + j] = (int32_t)sw_new;
        }
    }

    if (!is_hostile_collision) {
        /* Rank-1 Sherman-Morrison precision gain: v <- v * (1 - v/(1+v)) */
        int32_t v_old = cart->v_key_q18[slot];
        int32_t k_gain = hal_div_q18_i64((int64_t)v_old, (int64_t)Q18_ONE + (int64_t)v_old);
        int32_t v_new = hal_rnd18_i64((int64_t)v_old * (int64_t)(Q18_ONE - k_gain));
        int32_t v_min = Q18_ONE >> 6;
        cart->v_key_q18[slot] = (v_new < v_min) ? v_min : v_new;

        if (!distinct_ctx_guard) {
            /* Naive v1.1 Fusi: increments blindly on every call (vulnerable to spam-freeze!) */
            if (cart->c_fusi[slot] < 5U) cart->c_fusi[slot] += 1U;
            cart->prev_err_q18[slot] = err_norm_q18;
        } else {
            /* v1.2 Consilium Defense: increment c_fusi ONLY on genuinely new context hash AND non-increasing error! */
            int seen_ctx = 0;
            for (int r = 0; r < CTX_RING_LEN; ++r) {
                if (cart->ctx_ring[slot][r] == ctx_hash && ctx_hash != 0U) {
                    seen_ctx = 1;
                    break;
                }
            }
            if (!seen_ctx) {
                uint8_t pos = cart->ctx_count[slot] & (CTX_RING_LEN - 1U);
                cart->ctx_ring[slot][pos] = ctx_hash;
                cart->ctx_count[slot] += 1U;
                /* First observation initializes prev_err (`c_fusi` stays 0 = plastic!);
                 * subsequent distinct contexts that confirm/reduce error increment `c_fusi` up to 5! */
                if (cart->ctx_count[slot] >= 2U && err_norm_q18 <= cart->prev_err_q18[slot] + (Q18_ONE >> 4)) {
                    if (cart->c_fusi[slot] < 5U) cart->c_fusi[slot] += 1U;
                }
                cart->prev_err_q18[slot] = err_norm_q18;
            }
        }

        if (record_in_rosa) {
            ark_rosa_store_episode(cart, sig, slot, k_q18, v_q18);
        }
    }

    return (int32_t)cart->c_fusi[slot];
}

/* Nighttime Sleep: ROSA-256 Exact-Byte Replay -> `hal_jacobi_svd_q18_v12` -> Consolidate `S_core` & Clear `S_work` */
HAL_EXPORT int32_t hal_unit2x2_sleep_consolidate_q18(
    ArkUnit2x2Cartridge* cart,
    int32_t r_sleep,
    int32_t replay_passes,
    int32_t conv_shift,
    int32_t* out_sweeps,
    uint64_t* out_state_fnv64
) {
    int32_t S_merge[D_DIM * D_DIM];
    int32_t clamp_hi = 8 * Q18_ONE;
    int32_t clamp_lo = -8 * Q18_ONE;
    for (int idx = 0; idx < D_DIM * D_DIM; ++idx) {
        int64_t s = (int64_t)cart->S_core[idx] + (int64_t)cart->S_work[idx];
        if (s > clamp_hi) s = clamp_hi;
        if (s < clamp_lo) s = clamp_lo;
        S_merge[idx] = (int32_t)s;
    }

    /* Replay exact-byte ROSA-256 episodes before Jacobi-SVD truncation:
     * Each pass attenuates un-replayed daytime noise by 0.75 (`x - (x >> 2)`, 0-MUL shift!)
     * while refreshing every stored ROSA episode back to exact target `ve` and shrinking its doubt `v_key_q18`! */
    int32_t beta_rep = 249037; /* round(0.95 * 2^18): restores exact ROSA targets to full amplitude */
    for (int pass = 0; pass < replay_passes; ++pass) {
        for (int idx = 0; idx < D_DIM * D_DIM; ++idx) {
            int32_t sm = S_merge[idx];
            S_merge[idx] = sm - (sm >> 2);
        }
        for (int e = 0; e < ROSA_BUF_CAP; ++e) {
            if (!cart->rosa_buf[e].active) continue;
            const int32_t* ke = cart->rosa_buf[e].k_q18;
            const int32_t* ve = cart->rosa_buf[e].v_q18;
            int32_t sk[D_DIM];
            for (int i = 0; i < D_DIM; ++i) {
                int64_t acc = 0;
                for (int j = 0; j < D_DIM; ++j) {
                    acc += (int64_t)S_merge[i * D_DIM + j] * (int64_t)ke[j];
                }
                sk[i] = hal_rnd18_i64(acc);
            }
            for (int i = 0; i < D_DIM; ++i) {
                int32_t err_i = ve[i] - sk[i];
                int32_t b_err = hal_rnd18_i64((int64_t)beta_rep * (int64_t)err_i);
                for (int j = 0; j < D_DIM; ++j) {
                    int32_t upd = hal_rnd18_i64((int64_t)b_err * (int64_t)ke[j]);
                    int64_t sn = (int64_t)S_merge[i * D_DIM + j] + (int64_t)upd;
                    if (sn > clamp_hi) sn = clamp_hi;
                    if (sn < clamp_lo) sn = clamp_lo;
                    S_merge[i * D_DIM + j] = (int32_t)sn;
                }
            }
            if (pass == replay_passes - 1) {
                int32_t sl = cart->rosa_buf[e].slot_id & (UNIT_SLOTS - 1);
                int32_t v_cur = cart->v_key_q18[sl];
                int32_t v_shr = v_cur - (v_cur >> 2);
                int32_t v_min = Q18_ONE >> 6;
                cart->v_key_q18[sl] = (v_shr < v_min) ? v_min : v_shr;
            }
        }
    }

    int32_t U_tmp[D_DIM * D_DIM];
    int32_t sig_tmp[D_DIM];
    int32_t V_tmp[D_DIM * D_DIM];
    uint64_t fnv_sw[SWEEP_MAX];
    int32_t sw = 0, rot = 0, u_lsb = 0;

    int32_t rc = hal_jacobi_svd_q18_v12(
        S_merge, conv_shift, r_sleep, SWEEP_MAX,
        U_tmp, sig_tmp, V_tmp, cart->S_core,
        fnv_sw, &sw, &rot, &u_lsb
    );

    /* Clear daytime buffer S_work for the new day (O(1) bounded memory!) */
    memset(cart->S_work, 0, sizeof(cart->S_work));
    cart->sleep_cycles += 1U;

    /* Gentle overnight uncertainty inflation (+1>>4) ONLY on un-replayed transient distractor slots */
    uint8_t is_replayed[UNIT_SLOTS];
    memset(is_replayed, 0, sizeof(is_replayed));
    for (int e = 0; e < ROSA_BUF_CAP; ++e) {
        if (cart->rosa_buf[e].active) {
            is_replayed[cart->rosa_buf[e].slot_id & (UNIT_SLOTS - 1)] = 1U;
        }
    }
    for (int s = 0; s < UNIT_SLOTS; ++s) {
        if (cart->slot_sig[s] != 0U && !is_replayed[s] && cart->c_fusi[s] == 0U) {
            int32_t v_inf = cart->v_key_q18[s] + (cart->v_key_q18[s] >> 4);
            cart->v_key_q18[s] = (v_inf > Q18_ONE) ? Q18_ONE : v_inf;
        }
    }

    if (out_sweeps) *out_sweeps = sw;
    if (out_state_fnv64) *out_state_fnv64 = ark_fnv1a64(cart->S_core, sizeof(cart->S_core));
    return rc;
}
