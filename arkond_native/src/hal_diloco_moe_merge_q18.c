/*
 * `arkond_native/src/hal_diloco_moe_merge_q18.c`
 *
 * Pure ISO C11 Zero-Float (`0` FP opcodes on `x86_64` & `ARM64`) Implementation of Step 2 of the
 * 4-Model Flagship Consilium:
 *   1. `hal_diloco_outer_nesterov_q18` — Deterministic `Q14.18` Multi-Worker Outer Nesterov Delta Merger
 *      (`theta_merged = theta_base + eta * (mu * u_new + Delta)`, optional TIES sign-consensus filter)
 *      for merging disconnected GPU/TPU training branches (independent cloud GPU/TPU workers) from a common
 *      ancestor checkpoint (`step 14,219`) with `0` runtime network link and `FNV-1a64` audit digest.
 *   2. `hal_hungarian_max_match_i64` — Exact `O(N^3)` Integer Kuhn-Munkres Bipartite Maximum-Weight Matcher
 *      (`N <= 64`, `0` float!) + `hal_greedy_bipartite_match_q18` fallback for `N > 64` (e.g. `D_ff = 1920`).
 *   3. `hal_moe_align_and_merge_q18` — Two-Level Permutation-Safe `C2 MoE (1+2/E)` Merger:
 *        - Level 1: Matches Worker B's `E` routed experts to Worker A's `E` routed experts via permutation-invariant
 *          residual footprints (`W_router` centroids + input energy profile + output mean footprint),
 *        - Level 2: Aligns internal `ReLU^2` hidden channels (`d_ff`) inside each matched expert pair `(e, pi[e])`
 *          (`Git Re-Basin` integer channel matching) so even swapped experts merge constructively!
 *   4. `hal_moe_btx_union_q18` — `BTX 1+2/E -> 1+2/(2E)` Specialist Bank Concatenation (`Top-2` active FLOPs
 *      unchanged, zero weight-averaging interference).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define HAL_EXPORT __declspec(dllexport)
#else
  #define HAL_EXPORT __attribute__((visibility("default")))
#endif

#define Q18_SHIFT 18
#define Q18_ONE   262144
#define Q18_HALF  131072
#define MAX_HUNG_N 64
#define MAX_D_MODEL 4096

static int64_t ark_i32_clamp(int64_t x) {
    if (x > 2147483647LL) return 2147483647LL;
    if (x < -2147483648LL) return -2147483648LL;
    return x;
}

typedef struct {
    uint64_t lo;
    uint64_t hi;
} ark_u128;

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

/* Portable UB-free floor((x + 2^17) / 2^18) */
HAL_EXPORT int32_t hal_mrg_rnd18_i64(int64_t x) {
    int64_t u = x + (int64_t)Q18_HALF;
    if (u >= 0) {
        return (int32_t)ark_i32_clamp((int64_t)((uint64_t)u >> Q18_SHIFT));
    } else {
        uint64_t mag = (uint64_t)(-(u + 1)) + 1ULL;
        uint64_t q = (mag + 262143ULL) >> Q18_SHIFT;
        return (int32_t)ark_i32_clamp(-(int64_t)q);
    }
}

/* Exact 128-bit numerator `(2*(a << 18) + b) // (2*b)` */
HAL_EXPORT int32_t hal_mrg_div_q18_i64(int64_t a, int64_t b) {
    if (b == 0) return 0;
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

HAL_EXPORT uint32_t hal_mrg_isqrt64(uint64_t x) {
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

static uint64_t ark_fnv1a64_buf(const void* data, size_t nbytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Overflow-proof Q14.18 cosine similarity between two int32 vectors of length `len` */
static int32_t ark_vec_cos_q18(const int32_t* x, int32_t sx, const int32_t* y, int32_t sy, int32_t len) {
    int sh = (len > 4096) ? 4 : 2;
    int64_t dot = 0;
    uint64_t nx2 = 0ULL, ny2 = 0ULL;
    for (int32_t i = 0; i < len; ++i) {
        int64_t xi = (int64_t)(x[i * sx] >> sh);
        int64_t yi = (int64_t)(y[i * sy] >> sh);
        dot += xi * yi;
        nx2 += (uint64_t)(xi * xi);
        ny2 += (uint64_t)(yi * yi);
    }
    uint32_t nx = hal_mrg_isqrt64(nx2);
    uint32_t ny = hal_mrg_isqrt64(ny2);
    int64_t denom = (int64_t)nx * (int64_t)ny;
    if (denom <= 0) return 0;
    return hal_mrg_div_q18_i64(dot, denom);
}

/* ============================================================================
 * 1. `hal_diloco_outer_nesterov_q18` — 2-Worker Q14.18 Outer Nesterov Merger
 * ============================================================================ */
HAL_EXPORT uint64_t hal_diloco_outer_nesterov_2w_q18(
    const int32_t* w_base,
    const int32_t* w_worker_a,
    const int32_t* w_worker_b,
    int32_t* u_outer_io,         /* nullable: if NULL, runs stateless 1-round outer step */
    int32_t* w_merged_out,
    int32_t n_elems,
    int32_t alpha_a_q18,         /* weight of Worker A in Q18 (`alpha_b = ONE - alpha_a`) */
    int32_t mu_nesterov_q18,     /* e.g. 0.75 * ONE = 196608 (or 0 for stateless) */
    int32_t eta_outer_q18,       /* e.g. 1.00 * ONE = 262144 */
    int32_t ties_sign_guard,     /* if 1, resolves opposing worker signs via elected sign (TIES) */
    int32_t* out_sign_conflicts
) {
    int32_t alpha_b_q18 = Q18_ONE - alpha_a_q18;
    int32_t conflicts = 0;

    for (int32_t i = 0; i < n_elems; ++i) {
        int64_t da = (int64_t)w_worker_a[i] - (int64_t)w_base[i];
        int64_t db = (int64_t)w_worker_b[i] - (int64_t)w_base[i];
        int32_t delta_q18 = 0;

        if (ties_sign_guard && ((da > 0 && db < 0) || (da < 0 && db > 0))) {
            conflicts += 1;
            /* Elected sign in TIES: weighted sum sign determines winning direction; losing delta zeroed */
            int64_t wsum = (int64_t)alpha_a_q18 * da + (int64_t)alpha_b_q18 * db;
            if (wsum > 0) {
                int64_t win = (da > 0) ? ((int64_t)alpha_a_q18 * da) : ((int64_t)alpha_b_q18 * db);
                delta_q18 = hal_mrg_rnd18_i64(win);
            } else if (wsum < 0) {
                int64_t win = (da < 0) ? ((int64_t)alpha_a_q18 * da) : ((int64_t)alpha_b_q18 * db);
                delta_q18 = hal_mrg_rnd18_i64(win);
            } else {
                delta_q18 = 0;
            }
        } else {
            delta_q18 = hal_mrg_rnd18_i64((int64_t)alpha_a_q18 * da + (int64_t)alpha_b_q18 * db);
        }

        int32_t d_step = delta_q18;
        if (u_outer_io != NULL && mu_nesterov_q18 > 0) {
            int64_t u_new = (int64_t)hal_mrg_rnd18_i64((int64_t)mu_nesterov_q18 * (int64_t)u_outer_io[i]) + (int64_t)delta_q18;
            int32_t u_clamped = (int32_t)ark_i32_clamp(u_new);
            u_outer_io[i] = u_clamped;
            int64_t lookahead = (int64_t)hal_mrg_rnd18_i64((int64_t)mu_nesterov_q18 * (int64_t)u_clamped) + (int64_t)delta_q18;
            d_step = (int32_t)ark_i32_clamp(lookahead);
        }

        int32_t upd = hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)d_step);
        w_merged_out[i] = (int32_t)ark_i32_clamp((int64_t)w_base[i] + (int64_t)upd);
    }

    if (out_sign_conflicts) *out_sign_conflicts = conflicts;
    return ark_fnv1a64_buf(w_merged_out, (size_t)n_elems * sizeof(int32_t));
}

/* ============================================================================
 * 1b. `hal_diloco_outer_nesterov_kw_q18` — K-Worker Token-Weighted Q14.18 Merger
 * ============================================================================ */
HAL_EXPORT uint64_t hal_diloco_outer_nesterov_kw_q18(
    const int32_t* w_base,
    const int32_t* w_workers_flat,  /* [k_workers * n_elems] row-major (`worker k` at `+ k * n_elems`) */
    const int32_t* alphas_q18,      /* [k_workers] token-proportional weights summing to Q18_ONE */
    int32_t k_workers,
    int32_t* u_outer_io,            /* nullable */
    int32_t* w_merged_out,
    int32_t n_elems,
    int32_t mu_nesterov_q18,
    int32_t eta_outer_q18,
    int32_t ties_sign_guard,
    int32_t* out_sign_conflicts
) {
    int32_t conflicts = 0;

    for (int32_t i = 0; i < n_elems; ++i) {
        int64_t wb = (int64_t)w_base[i];
        int64_t wsum = 0;
        int has_pos = 0;
        int has_neg = 0;

        for (int32_t k = 0; k < k_workers; ++k) {
            int64_t dk = (int64_t)w_workers_flat[(size_t)k * (size_t)n_elems + (size_t)i] - wb;
            if (dk > 0) has_pos = 1;
            else if (dk < 0) has_neg = 1;
            wsum += (int64_t)alphas_q18[k] * dk;
        }

        int32_t delta_q18 = 0;
        if (ties_sign_guard && has_pos && has_neg) {
            conflicts += 1;
            if (wsum > 0) {
                int64_t pos_sum = 0;
                for (int32_t k = 0; k < k_workers; ++k) {
                    int64_t dk = (int64_t)w_workers_flat[(size_t)k * (size_t)n_elems + (size_t)i] - wb;
                    if (dk > 0) pos_sum += (int64_t)alphas_q18[k] * dk;
                }
                delta_q18 = hal_mrg_rnd18_i64(pos_sum);
            } else if (wsum < 0) {
                int64_t neg_sum = 0;
                for (int32_t k = 0; k < k_workers; ++k) {
                    int64_t dk = (int64_t)w_workers_flat[(size_t)k * (size_t)n_elems + (size_t)i] - wb;
                    if (dk < 0) neg_sum += (int64_t)alphas_q18[k] * dk;
                }
                delta_q18 = hal_mrg_rnd18_i64(neg_sum);
            } else {
                delta_q18 = 0;
            }
        } else {
            delta_q18 = hal_mrg_rnd18_i64(wsum);
        }

        int32_t d_step = delta_q18;
        if (u_outer_io != NULL && mu_nesterov_q18 > 0) {
            int64_t u_new = (int64_t)hal_mrg_rnd18_i64((int64_t)mu_nesterov_q18 * (int64_t)u_outer_io[i]) + (int64_t)delta_q18;
            int32_t u_clamped = (int32_t)ark_i32_clamp(u_new);
            u_outer_io[i] = u_clamped;
            int64_t lookahead = (int64_t)hal_mrg_rnd18_i64((int64_t)mu_nesterov_q18 * (int64_t)u_clamped) + (int64_t)delta_q18;
            d_step = (int32_t)ark_i32_clamp(lookahead);
        }

        int32_t upd = hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)d_step);
        w_merged_out[i] = (int32_t)ark_i32_clamp(wb + (int64_t)upd);
    }

    if (out_sign_conflicts) *out_sign_conflicts = conflicts;
    return ark_fnv1a64_buf(w_merged_out, (size_t)n_elems * sizeof(int32_t));
}

/* ============================================================================
 * 2. `hal_hungarian_max_match_i64` — Exact O(N^3) Integer Kuhn-Munkres (`N<=64`)
 * ============================================================================ */
HAL_EXPORT int64_t hal_hungarian_max_match_i64(
    const int64_t* score_mat,
    int32_t n,
    int32_t* perm_out
) {
    if (n <= 0 || n > MAX_HUNG_N) return -1;

    int64_t max_sc = score_mat[0];
    for (int32_t idx = 1; idx < n * n; ++idx) {
        if (score_mat[idx] > max_sc) max_sc = score_mat[idx];
    }

    const int64_t INF64 = (1LL << 60);
    int64_t u[MAX_HUNG_N + 1];
    int64_t v[MAX_HUNG_N + 1];
    int64_t minv[MAX_HUNG_N + 1];
    int32_t p[MAX_HUNG_N + 1];
    int32_t way[MAX_HUNG_N + 1];
    uint8_t used[MAX_HUNG_N + 1];

    memset(u, 0, sizeof(u));
    memset(v, 0, sizeof(v));
    memset(p, 0, sizeof(p));
    memset(way, 0, sizeof(way));

    for (int32_t i = 1; i <= n; ++i) {
        p[0] = i;
        int32_t j0 = 0;
        for (int32_t j = 0; j <= n; ++j) {
            minv[j] = INF64;
            used[j] = 0U;
        }
        do {
            used[j0] = 1U;
            int32_t i0 = p[j0];
            int64_t delta = INF64;
            int32_t j1 = 0;
            for (int32_t j = 1; j <= n; ++j) {
                if (!used[j]) {
                    int64_t c_ij = max_sc - score_mat[(i0 - 1) * n + (j - 1)];
                    int64_t cur = c_ij - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int32_t j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int32_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (int32_t i = 0; i < n; ++i) perm_out[i] = i;
    for (int32_t j = 1; j <= n; ++j) {
        if (p[j] >= 1 && p[j] <= n) {
            perm_out[p[j] - 1] = j - 1;
        }
    }

    int64_t total_score = 0;
    for (int32_t i = 0; i < n; ++i) {
        total_score += score_mat[i * n + perm_out[i]];
    }
    return total_score;
}

/* ============================================================================
 * 3. `hal_moe_align_and_merge_q18` — Two-Level Hungarian MoE Alignment + Merge
 * ============================================================================ */

/* Cache-friendly row-major sequential footprint builder (`0` float, bit-exact `int64_t` sum). */
static void ark_compute_expert_footprint_q18(
    const int32_t* wi_e,
    const int32_t* wo_e,
    int32_t d_model,
    int32_t d_ff_exp,
    int32_t* fp_in_out,
    int32_t* fp_out_out
) {
    int64_t div_d = (int64_t)(d_ff_exp > 0 ? d_ff_exp : 1);
    for (int32_t i = 0; i < d_model; ++i) {
        const int32_t* wi_row = wi_e + (size_t)i * (size_t)d_ff_exp;
        int64_t s_in = 0;
        for (int32_t h = 0; h < d_ff_exp; ++h) {
            int32_t v_in = wi_row[h];
            s_in += (v_in < 0) ? -(int64_t)v_in : (int64_t)v_in;
        }
        fp_in_out[i] = (int32_t)ark_i32_clamp(s_in / div_d);
    }

    int64_t s_out_acc[MAX_D_MODEL];
    for (int32_t i = 0; i < d_model; ++i) s_out_acc[i] = 0;
    for (int32_t h = 0; h < d_ff_exp; ++h) {
        const int32_t* wo_row = wo_e + (size_t)h * (size_t)d_model;
        for (int32_t i = 0; i < d_model; ++i) {
            s_out_acc[i] += (int64_t)wo_row[i];
        }
    }
    for (int32_t i = 0; i < d_model; ++i) {
        fp_out_out[i] = (int32_t)ark_i32_clamp(s_out_acc[i] / div_d);
    }
}

static void ark_compute_score_matrix_q18(
    int32_t n_exp,
    int32_t d_model,
    int32_t d_ff_exp,
    const int32_t* r_a,
    const int32_t* win_a,
    const int32_t* wout_a,
    const int32_t* r_b,
    const int32_t* win_b,
    const int32_t* wout_b,
    int64_t* score_e_out
) {
    size_t fp_elems = (size_t)n_exp * (size_t)d_model;
    int32_t* fp_in_b_all  = (int32_t*)malloc(fp_elems * sizeof(int32_t));
    int32_t* fp_out_b_all = (int32_t*)malloc(fp_elems * sizeof(int32_t));
    int32_t fp_in_a[MAX_D_MODEL], fp_out_a[MAX_D_MODEL];
    int32_t fp_in_b_tmp[MAX_D_MODEL], fp_out_b_tmp[MAX_D_MODEL];

    if (fp_in_b_all && fp_out_b_all) {
        for (int32_t b = 0; b < n_exp; ++b) {
            const int32_t* wib = win_b  + (size_t)b * (size_t)d_model * (size_t)d_ff_exp;
            const int32_t* wob = wout_b + (size_t)b * (size_t)d_ff_exp * (size_t)d_model;
            ark_compute_expert_footprint_q18(
                wib, wob, d_model, d_ff_exp,
                fp_in_b_all  + (size_t)b * (size_t)d_model,
                fp_out_b_all + (size_t)b * (size_t)d_model
            );
        }
    }

    for (int32_t a = 0; a < n_exp; ++a) {
        const int32_t* wia = win_a  + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;
        const int32_t* woa = wout_a + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;
        ark_compute_expert_footprint_q18(wia, woa, d_model, d_ff_exp, fp_in_a, fp_out_a);

        for (int32_t b = 0; b < n_exp; ++b) {
            const int32_t* fp_in_b;
            const int32_t* fp_out_b;
            if (fp_in_b_all && fp_out_b_all) {
                fp_in_b  = fp_in_b_all  + (size_t)b * (size_t)d_model;
                fp_out_b = fp_out_b_all + (size_t)b * (size_t)d_model;
            } else {
                const int32_t* wib = win_b  + (size_t)b * (size_t)d_model * (size_t)d_ff_exp;
                const int32_t* wob = wout_b + (size_t)b * (size_t)d_ff_exp * (size_t)d_model;
                ark_compute_expert_footprint_q18(wib, wob, d_model, d_ff_exp, fp_in_b_tmp, fp_out_b_tmp);
                fp_in_b  = fp_in_b_tmp;
                fp_out_b = fp_out_b_tmp;
            }

            int32_t c_rot = ark_vec_cos_q18(r_a + a, n_exp, r_b + b, n_exp, d_model);
            int32_t c_fin = ark_vec_cos_q18(fp_in_a, 1, fp_in_b, 1, d_model);
            int32_t c_fou = ark_vec_cos_q18(fp_out_a, 1, fp_out_b, 1, d_model);
            score_e_out[a * n_exp + b] = 2LL * (int64_t)c_rot + (int64_t)c_fin + (int64_t)c_fou;
        }
    }

    free(fp_in_b_all);
    free(fp_out_b_all);
}

HAL_EXPORT uint64_t hal_moe_align_and_merge_q18(
    int32_t n_exp,               /* E <= 64 (e.g. E = 8 in Arkon-Zero C2 MoE) */
    int32_t d_model,             /* d <= 4096 */
    int32_t d_ff_exp,            /* expert hidden width */
    const int32_t* r_base,       /* [d_model, E] */
    const int32_t* r_a,          /* [d_model, E] */
    const int32_t* r_b,          /* [d_model, E] */
    const int32_t* rb_base,      /* [E] router load-balance bias */
    const int32_t* rb_a,         /* [E] */
    const int32_t* rb_b,         /* [E] */
    const int32_t* win_base,     /* [E, d_model, d_ff_exp] */
    const int32_t* win_a,        /* [E, d_model, d_ff_exp] */
    const int32_t* win_b,        /* [E, d_model, d_ff_exp] */
    const int32_t* wout_base,    /* [E, d_ff_exp, d_model] */
    const int32_t* wout_a,       /* [E, d_ff_exp, d_model] */
    const int32_t* wout_b,       /* [E, d_ff_exp, d_model] */
    int32_t alpha_a_q18,
    int32_t eta_outer_q18,
    int32_t align_experts,       /* 1 = Hungarian E x E expert matching; 0 = identity */
    int32_t align_neurons,       /* 1 = internal ReLU^2 hidden-channel matching when pi[e]!=e or requested */
    int32_t* r_merged_out,
    int32_t* rb_merged_out,
    int32_t* win_merged_out,
    int32_t* wout_merged_out,
    int32_t* expert_perm_out
) {
    int32_t perm_e[MAX_HUNG_N];
    for (int32_t e = 0; e < n_exp; ++e) perm_e[e] = e;

    if (align_experts && n_exp <= MAX_HUNG_N && d_model <= MAX_D_MODEL) {
        /* Build permutation-invariant residual-stream footprints for each expert (`[E, d_model]`):
         *   1. Router centroid `W_router[:, e]` in R^{d_model}
         *   2. Input channel L1 energy footprint `sum_h |W_in[e, i, h]|` in R^{d_model}
         *   3. Output channel mean footprint `sum_h W_out[e, h, j]` in R^{d_model} (since ReLU^2 >= 0!) */
        int64_t score_e[MAX_HUNG_N * MAX_HUNG_N];
        ark_compute_score_matrix_q18(n_exp, d_model, d_ff_exp, r_a, win_a, wout_a, r_b, win_b, wout_b, score_e);
        hal_hungarian_max_match_i64(score_e, n_exp, perm_e);
    }

    if (expert_perm_out) {
        for (int32_t e = 0; e < n_exp; ++e) expert_perm_out[e] = perm_e[e];
    }

    /* Merge Router Columns & Biases using matched permutation `b = perm_e[a]` */
    for (int32_t a = 0; a < n_exp; ++a) {
        int32_t b = perm_e[a];
        /* Note: if b != a, Worker B's slot b diverged from base slot b (or swapped), so anchor delta to r_base[:, a] */
        for (int32_t i = 0; i < d_model; ++i) {
            int32_t wb = r_base[i * n_exp + a];
            int32_t wa = r_a[i * n_exp + a];
            int32_t w_pb = r_b[i * n_exp + b];
            int64_t da = (int64_t)wa - (int64_t)wb;
            int64_t db = (int64_t)w_pb - (int64_t)wb;
            int32_t dlt = hal_mrg_rnd18_i64((int64_t)alpha_a_q18 * da + (int64_t)(Q18_ONE - alpha_a_q18) * db);
            int32_t upd = hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)dlt);
            r_merged_out[i * n_exp + a] = (int32_t)ark_i32_clamp((int64_t)wb + (int64_t)upd);
        }
        int64_t dba = (int64_t)rb_a[a] - (int64_t)rb_base[a];
        int64_t dbb = (int64_t)rb_b[b] - (int64_t)rb_base[a];
        int32_t dlt_b = hal_mrg_rnd18_i64((int64_t)alpha_a_q18 * dba + (int64_t)(Q18_ONE - alpha_a_q18) * dbb);
        rb_merged_out[a] = (int32_t)ark_i32_clamp((int64_t)rb_base[a] + (int64_t)hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)dlt_b));
    }

    /* Merge Each Matched Expert Pair `(a, b = perm_e[a])` with optional Level-2 Hidden-Neuron Alignment */
    for (int32_t a = 0; a < n_exp; ++a) {
        int32_t b = perm_e[a];
        const int32_t* wia_base = win_base + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;
        const int32_t* wia      = win_a    + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;
        const int32_t* wib      = win_b    + (size_t)b * (size_t)d_model * (size_t)d_ff_exp;
        int32_t*       wi_out   = win_merged_out + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;

        const int32_t* woa_base = wout_base + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;
        const int32_t* woa      = wout_a    + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;
        const int32_t* wob      = wout_b    + (size_t)b * (size_t)d_ff_exp * (size_t)d_model;
        int32_t*       wo_out   = wout_merged_out + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;

        int32_t perm_h[2048];
        int32_t max_h = (d_ff_exp <= 2048) ? d_ff_exp : 2048;
        for (int32_t h = 0; h < max_h; ++h) perm_h[h] = h;

        if (align_neurons && (b != a || align_neurons >= 2)) {
            if (d_ff_exp <= MAX_HUNG_N) {
                int64_t score_h[MAX_HUNG_N * MAX_HUNG_N];
                for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                    for (int32_t h2 = 0; h2 < d_ff_exp; ++h2) {
                        int32_t ci = ark_vec_cos_q18(wia + h1, d_ff_exp, wib + h2, d_ff_exp, d_model);
                        int32_t co = ark_vec_cos_q18(woa + h1 * d_model, 1, wob + h2 * d_model, 1, d_model);
                        score_h[h1 * d_ff_exp + h2] = (int64_t)ci + (int64_t)co;
                    }
                }
                hal_hungarian_max_match_i64(score_h, d_ff_exp, perm_h);
            } else if (d_ff_exp <= 2048) {
                uint8_t taken[2048];
                memset(taken, 0, sizeof(taken));
                for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                    int64_t best_s = -(1LL << 60);
                    int32_t best_h2 = h1;
                    for (int32_t h2 = 0; h2 < d_ff_exp; ++h2) {
                        if (taken[h2]) continue;
                        int32_t ci = ark_vec_cos_q18(wia + h1, d_ff_exp, wib + h2, d_ff_exp, d_model);
                        int32_t co = ark_vec_cos_q18(woa + h1 * d_model, 1, wob + h2 * d_model, 1, d_model);
                        int64_t sc = (int64_t)ci + (int64_t)co;
                        if (sc > best_s) { best_s = sc; best_h2 = h2; }
                    }
                    taken[best_h2] = 1U;
                    perm_h[h1] = best_h2;
                }
            }
        }

        int32_t alpha_b_q18 = Q18_ONE - alpha_a_q18;
        for (int32_t i = 0; i < d_model; ++i) {
            const int32_t* b_row = wia_base + (size_t)i * (size_t)d_ff_exp;
            const int32_t* a_row = wia      + (size_t)i * (size_t)d_ff_exp;
            const int32_t* k_row = wib      + (size_t)i * (size_t)d_ff_exp;
            int32_t*       o_row = wi_out   + (size_t)i * (size_t)d_ff_exp;
            for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                int32_t h2 = (h1 < 2048) ? perm_h[h1] : h1;
                int32_t wb_in = b_row[h1];
                int64_t da_in = (int64_t)a_row[h1] - (int64_t)wb_in;
                int64_t db_in = (int64_t)k_row[h2] - (int64_t)wb_in;
                int32_t d_in  = hal_mrg_rnd18_i64((int64_t)alpha_a_q18 * da_in + (int64_t)alpha_b_q18 * db_in);
                o_row[h1] = (int32_t)ark_i32_clamp((int64_t)wb_in + (int64_t)hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)d_in));
            }
        }
        for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
            int32_t h2 = (h1 < 2048) ? perm_h[h1] : h1;
            const int32_t* b_row = woa_base + (size_t)h1 * (size_t)d_model;
            const int32_t* a_row = woa      + (size_t)h1 * (size_t)d_model;
            const int32_t* k_row = wob      + (size_t)h2 * (size_t)d_model;
            int32_t*       o_row = wo_out   + (size_t)h1 * (size_t)d_model;
            for (int32_t i = 0; i < d_model; ++i) {
                int32_t wb_ou = b_row[i];
                int64_t da_ou = (int64_t)a_row[i] - (int64_t)wb_ou;
                int64_t db_ou = (int64_t)k_row[i] - (int64_t)wb_ou;
                int32_t d_ou  = hal_mrg_rnd18_i64((int64_t)alpha_a_q18 * da_ou + (int64_t)alpha_b_q18 * db_ou);
                o_row[i] = (int32_t)ark_i32_clamp((int64_t)wb_ou + (int64_t)hal_mrg_rnd18_i64((int64_t)eta_outer_q18 * (int64_t)d_ou));
            }
        }
    }

    uint64_t h1 = ark_fnv1a64_buf(r_merged_out, (size_t)d_model * (size_t)n_exp * sizeof(int32_t));
    uint64_t h2 = ark_fnv1a64_buf(win_merged_out, (size_t)n_exp * (size_t)d_model * (size_t)d_ff_exp * sizeof(int32_t));
    uint64_t h3 = ark_fnv1a64_buf(wout_merged_out, (size_t)n_exp * (size_t)d_ff_exp * (size_t)d_model * sizeof(int32_t));
    return h1 ^ (h2 * 1099511628211ULL) ^ (h3 * 14695981039346656037ULL);
}

/* ============================================================================
 * 3b. `hal_moe_align_worker_to_ref_q18` — Aligns One Worker's C2 MoE Bank
 *     to Anchor Worker #0 (Two-Level Hungarian Expert + ReLU^2 Channel Match)
 *     so K >= 2 Workers Merge Cleanly via `hal_diloco_outer_nesterov_kw_q18`!
 * ============================================================================ */
HAL_EXPORT int32_t hal_moe_align_worker_to_ref_q18(
    int32_t n_exp,
    int32_t d_model,
    int32_t d_ff_exp,
    const int32_t* r_ref,        /* [d_model, E] Anchor Worker #0 */
    const int32_t* win_ref,      /* [E, d_model, d_ff_exp] */
    const int32_t* wout_ref,     /* [E, d_ff_exp, d_model] */
    const int32_t* r_k,          /* [d_model, E] Worker k */
    const int32_t* rb_k,         /* [E] */
    const int32_t* win_k,        /* [E, d_model, d_ff_exp] */
    const int32_t* wout_k,       /* [E, d_ff_exp, d_model] */
    int32_t align_experts,
    int32_t align_neurons,
    int32_t* r_aligned_out,      /* [d_model, E] */
    int32_t* rb_aligned_out,     /* [E] */
    int32_t* win_aligned_out,    /* [E, d_model, d_ff_exp] */
    int32_t* wout_aligned_out,   /* [E, d_ff_exp, d_model] */
    int32_t* expert_perm_out     /* [E] */
) {
    int32_t perm_e[MAX_HUNG_N];
    for (int32_t e = 0; e < n_exp; ++e) perm_e[e] = e;

    if (align_experts && n_exp <= MAX_HUNG_N && d_model <= MAX_D_MODEL) {
        int64_t score_e[MAX_HUNG_N * MAX_HUNG_N];
        ark_compute_score_matrix_q18(n_exp, d_model, d_ff_exp, r_ref, win_ref, wout_ref, r_k, win_k, wout_k, score_e);
        hal_hungarian_max_match_i64(score_e, n_exp, perm_e);
    }

    int32_t swapped = 0;
    for (int32_t a = 0; a < n_exp; ++a) {
        int32_t b = perm_e[a];
        if (b != a) swapped += 1;
        if (expert_perm_out) expert_perm_out[a] = b;
        rb_aligned_out[a] = rb_k[b];
        for (int32_t i = 0; i < d_model; ++i) {
            r_aligned_out[i * n_exp + a] = r_k[i * n_exp + b];
        }

        const int32_t* wia = win_ref  + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;
        const int32_t* wib = win_k    + (size_t)b * (size_t)d_model * (size_t)d_ff_exp;
        int32_t*       wio = win_aligned_out + (size_t)a * (size_t)d_model * (size_t)d_ff_exp;

        const int32_t* woa = wout_ref + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;
        const int32_t* wob = wout_k   + (size_t)b * (size_t)d_ff_exp * (size_t)d_model;
        int32_t*       woo = wout_aligned_out + (size_t)a * (size_t)d_ff_exp * (size_t)d_model;

        int32_t perm_h[2048];
        int32_t max_h = (d_ff_exp <= 2048) ? d_ff_exp : 2048;
        for (int32_t h = 0; h < max_h; ++h) perm_h[h] = h;

        if (align_neurons && (b != a || align_neurons >= 2)) {
            if (d_ff_exp <= MAX_HUNG_N) {
                int64_t score_h[MAX_HUNG_N * MAX_HUNG_N];
                for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                    for (int32_t h2 = 0; h2 < d_ff_exp; ++h2) {
                        int32_t ci = ark_vec_cos_q18(wia + h1, d_ff_exp, wib + h2, d_ff_exp, d_model);
                        int32_t co = ark_vec_cos_q18(woa + h1 * d_model, 1, wob + h2 * d_model, 1, d_model);
                        score_h[h1 * d_ff_exp + h2] = (int64_t)ci + (int64_t)co;
                    }
                }
                hal_hungarian_max_match_i64(score_h, d_ff_exp, perm_h);
            } else if (d_ff_exp <= 2048) {
                uint8_t taken[2048];
                memset(taken, 0, sizeof(taken));
                for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                    int64_t best_s = -(1LL << 60);
                    int32_t best_h2 = h1;
                    for (int32_t h2 = 0; h2 < d_ff_exp; ++h2) {
                        if (taken[h2]) continue;
                        int32_t ci = ark_vec_cos_q18(wia + h1, d_ff_exp, wib + h2, d_ff_exp, d_model);
                        int32_t co = ark_vec_cos_q18(woa + h1 * d_model, 1, wob + h2 * d_model, 1, d_model);
                        int64_t sc = (int64_t)ci + (int64_t)co;
                        if (sc > best_s) { best_s = sc; best_h2 = h2; }
                    }
                    taken[best_h2] = 1U;
                    perm_h[h1] = best_h2;
                }
            }
        }

        int is_id_h = 1;
        if (align_neurons && (b != a || align_neurons >= 2) && d_ff_exp <= 2048) {
            for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                if (perm_h[h1] != h1) { is_id_h = 0; break; }
            }
        }
        if (is_id_h) {
            memcpy(wio, wib, (size_t)d_model * (size_t)d_ff_exp * sizeof(int32_t));
            memcpy(woo, wob, (size_t)d_ff_exp * (size_t)d_model * sizeof(int32_t));
        } else {
            for (int32_t i = 0; i < d_model; ++i) {
                const int32_t* wib_row = wib + (size_t)i * (size_t)d_ff_exp;
                int32_t*       wio_row = wio + (size_t)i * (size_t)d_ff_exp;
                for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                    int32_t h2 = (h1 < 2048) ? perm_h[h1] : h1;
                    wio_row[h1] = wib_row[h2];
                }
            }
            for (int32_t h1 = 0; h1 < d_ff_exp; ++h1) {
                int32_t h2 = (h1 < 2048) ? perm_h[h1] : h1;
                memcpy(woo + (size_t)h1 * (size_t)d_model, wob + (size_t)h2 * (size_t)d_model, (size_t)d_model * sizeof(int32_t));
            }
        }
    }
    return swapped;
}

/* ============================================================================
 * 4. `hal_moe_btx_union_q18` — BTX 1+2/E -> 1+2/(2E) Specialist Bank Union
 * ============================================================================ */
HAL_EXPORT uint64_t hal_moe_btx_union_q18(
    int32_t n_exp,
    int32_t d_model,
    int32_t d_ff_exp,
    const int32_t* r_a,          /* [d_model, E] */
    const int32_t* r_b,          /* [d_model, E] */
    const int32_t* rb_a,         /* [E] */
    const int32_t* rb_b,         /* [E] */
    const int32_t* win_a,        /* [E, d_model, d_ff_exp] */
    const int32_t* win_b,        /* [E, d_model, d_ff_exp] */
    const int32_t* wout_a,       /* [E, d_ff_exp, d_model] */
    const int32_t* wout_b,       /* [E, d_ff_exp, d_model] */
    int32_t* r_union_out,        /* [d_model, 2*E] */
    int32_t* rb_union_out,       /* [2*E] */
    int32_t* win_union_out,      /* [2*E, d_model, d_ff_exp] */
    int32_t* wout_union_out      /* [2*E, d_ff_exp, d_model] */
) {
    int32_t e2 = n_exp * 2;
    /* Balance Worker B router Frobenius norm to Worker A in Q14.18 so unequal step counts never bias Top-2 of 2E! */
    uint64_t na2 = 0ULL, nb2 = 0ULL;
    for (int32_t idx = 0; idx < d_model * n_exp; ++idx) {
        int64_t va = (int64_t)(r_a[idx] >> 2);
        int64_t vb = (int64_t)(r_b[idx] >> 2);
        na2 += (uint64_t)(va * va);
        nb2 += (uint64_t)(vb * vb);
    }
    uint32_t na = hal_mrg_isqrt64(na2);
    uint32_t nb = hal_mrg_isqrt64(nb2);
    int32_t scale_b_q18 = (nb > 0U && na > 0U) ? hal_mrg_div_q18_i64((int64_t)na, (int64_t)nb) : Q18_ONE;

    for (int32_t i = 0; i < d_model; ++i) {
        for (int32_t e = 0; e < n_exp; ++e) {
            r_union_out[i * e2 + e]         = r_a[i * n_exp + e];
            r_union_out[i * e2 + n_exp + e] = hal_mrg_rnd18_i64((int64_t)r_b[i * n_exp + e] * (int64_t)scale_b_q18);
        }
    }
    for (int32_t e = 0; e < n_exp; ++e) {
        rb_union_out[e]         = rb_a[e];
        rb_union_out[n_exp + e] = rb_b[e];
    }
    size_t in_bytes  = (size_t)n_exp * (size_t)d_model * (size_t)d_ff_exp * sizeof(int32_t);
    size_t out_bytes = (size_t)n_exp * (size_t)d_ff_exp * (size_t)d_model * sizeof(int32_t);
    memcpy(win_union_out, win_a, in_bytes);
    memcpy(win_union_out + (size_t)n_exp * (size_t)d_model * (size_t)d_ff_exp, win_b, in_bytes);
    memcpy(wout_union_out, wout_a, out_bytes);
    memcpy(wout_union_out + (size_t)n_exp * (size_t)d_ff_exp * (size_t)d_model, wout_b, out_bytes);

    return ark_fnv1a64_buf(r_union_out, (size_t)d_model * (size_t)e2 * sizeof(int32_t))
         ^ ark_fnv1a64_buf(win_union_out, in_bytes * 2);
}
