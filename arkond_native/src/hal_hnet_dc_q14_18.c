/*
 * H-Net Step 5 (SRC-027) — `arkond_native/src/hal_hnet_dc_q14_18.c`
 * =================================================================
 * Zero-Float Cross-ISA (`x86_64` == `ARM64`, `0` FP instructions in `objdump -d`)
 * Integer `Q14.18` Dynamic Chunking (`RoutingModule` + `CausalEMADeChunk`)
 * & `bs=1` Inner-Layer / `ARKTPN01` GEMV Skip Benchmark.
 *
 * Strict Hardware Determinism Invariants:
 *   1. ZERO `float`/`double` types, ZERO floating-point literals, ZERO `<math.h>`.
 *   2. Exact `ISQRT_INIT48_Q24[48]` table & 6-iteration Newton-Raphson `isqrt`
 *      matching `arkond_native/src/hal_q14_18.c` bit-for-bit.
 *   3. Exact integer cosine-similarity boundary router:
 *        `p_t = clamp((1 - cos(q(h_{t-1}), k(h_t))) / 2, 0, 1)` in `Q14.18`
 *        (`0..262144`), with optional RFC-3629 UTF-8 continuation-byte guard
 *        (`(raw_byte & 0xC0) != 0x80`).
 *   4. Exact integer `CausalEMADeChunk` step:
 *        `z_bar_t = p_t * z_hat_t + (1 - p_t) * z_bar_{t-1}` in `Q14.18`
 *        with `p_t` clamped to `[p_min_q18, Q18_ONE - p_min_q18]` (`p_min=26 ~ 1e-4`).
 *   5. `bs=1` inner-layer skip benchmark: runs `L_bytes` deterministic byte steps,
 *      executing outer encoder/decoder on every byte and skipping the inner
 *      multi-layer `int8/Q14.18` GEMV core whenever `boundary_mask == 0`!
 *      Measures REAL wall-clock microseconds & skip counts across compression
 *      ratios (`1.0x`, `2.5x`, `4.5x`, `7.6x`).
 */

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #define ARKHNET_API __declspec(dllexport)
#else
  #define ARKHNET_API __attribute__((visibility("default")))
#endif

#define ARKHNET_Q18_SHIFT 18
#define ARKHNET_Q24_SHIFT 24
#define ARKHNET_Q18_ONE   (1LL << ARKHNET_Q18_SHIFT)   /* 262,144 */
#define ARKHNET_Q24_ONE   (1LL << ARKHNET_Q24_SHIFT)   /* 16,777,216 */
#define ARKHNET_P_EPS_Q18 26LL                         /* round(1e-4 * 262144) */

/* Exact `ISQRT_INIT48_Q24[48]` verbatim from `arkond_native/src/hal_q14_18.c`. */
static const int64_t ARKHNET_ISQRT_INIT48_Q24[48] = {
    33042121LL, 32084174LL, 31204988LL, 30394330LL, 29643737LL, 28946140LL, 28295582LL, 27687003LL,
    27116076LL, 26579071LL, 26072756LL, 25594316LL, 25141284LL, 24711487LL, 24303004LL, 23914131LL,
    23543347LL, 23189291LL, 22850744LL, 22526603LL, 22215876LL, 21917663LL, 21631145LL, 21355578LL,
    21090281LL, 20834632LL, 20588060LL, 20350039LL, 20120088LL, 19897760LL, 19682643LL, 19474355LL,
    19272543LL, 19076877LL, 18887053LL, 18702784LL, 18523806LL, 18349870LL, 18180743LL, 18016208LL,
    17856061LL, 17700110LL, 17548175LL, 17400086LL, 17255685LL, 17114820LL, 16977349LL, 16843139LL,
};

static inline int64_t arkhnet_ashr64(int64_t x, int s) {
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int64_t arkhnet_shl64(int64_t x, int s) {
    if (s <= 0) return x;
    return (int64_t)((uint64_t)x << s);
}

static inline int64_t arkhnet_round_rshift_var(int64_t val, int64_t sh) {
    if (sh >= 62) return 0LL;
    int sh_safe = (sh <= 0) ? 0 : (int)sh;
    int64_t bias = (sh_safe > 0) ? arkhnet_shl64(1LL, sh_safe - 1) : 0LL;
    return arkhnet_ashr64(val + bias, sh_safe);
}

static inline int32_t arkhnet_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

/* Exact match of `arkon_inv_sqrt_q32_to_q24` in `hal_q14_18.c`. */
ARKHNET_API int64_t arkhnet_inv_sqrt_q32_to_q24(int64_t v_in) {
    int64_t v = (v_in >= 1LL) ? v_in : 1LL;
    int64_t msb = 0LL;
    for (int bit = 1; bit < 60; ++bit) {
        if (v >= arkhnet_shl64(1LL, bit)) msb = (int64_t)bit;
    }
    int64_t k = arkhnet_ashr64(msb - 28LL, 1);
    int64_t v_norm;
    if (k >= 0LL) {
        v_norm = arkhnet_ashr64(v, (int)(2LL * k));
    } else {
        v_norm = arkhnet_shl64(v, (int)(-2LL * k));
    }
    int64_t idx = arkhnet_ashr64(v_norm, 24) - 16LL;
    if (idx < 0LL) idx = 0LL;
    if (idx > 47LL) idx = 47LL;

    int64_t y = ARKHNET_ISQRT_INIT48_Q24[idx];
    const int64_t three_q24 = 3LL * ARKHNET_Q24_ONE;
    for (int it = 0; it < 6; ++it) {
        int64_t y_sq = arkhnet_ashr64(y * y + (1LL << 23), 24);
        int64_t p    = arkhnet_ashr64(v_norm * y_sq + (1LL << 29), 30);
        y            = arkhnet_ashr64(y * (three_q24 - p) + (1LL << 24), 25);
    }
    if (k <= 1LL) {
        return arkhnet_shl64(y, (int)(1LL - k));
    }
    return arkhnet_round_rshift_var(y, k - 1LL);
}

/*
 * Overflow-safe 64-bit Q14.18 cosine similarity between `a[0..d-1]` and `b[0..d-1]`.
 *
 * Uses exact bit-shift normalization into Q12/Q18 so `sum(a_i * b_i)` and `sum(a_i^2)`
 * NEVER overflow `int64_t` even for large `d` (`d <= 4096`) and full-range Q14.18 values.
 * Returns `cos_q18 ∈ [-262144, +262144]`.
 */
ARKHNET_API int32_t arkhnet_cosine_q18(
    const int32_t* a_q18,
    const int32_t* b_q18,
    int d
) {
    if (d <= 0) return ARKHNET_Q18_ONE;

    /* Shift both vectors down dynamically so max_abs <= 16383 -> square <= 2.68e8 -> sum(4096) <= 1.1e12 << 9e18 */
    int64_t max_abs_a = 0LL;
    int64_t max_abs_b = 0LL;
    for (int i = 0; i < d; ++i) {
        int64_t va = (int64_t)a_q18[i];
        int64_t vb = (int64_t)b_q18[i];
        if (va < 0LL) va = -va;
        if (vb < 0LL) vb = -vb;
        if (va > max_abs_a) max_abs_a = va;
        if (vb > max_abs_b) max_abs_b = vb;
    }
    if (max_abs_a == 0LL || max_abs_b == 0LL) {
        return 0; /* orthogonal fallback -> p_t = 0.5 */
    }

    int sh_a = 0;
    while ((max_abs_a >> sh_a) > 16383LL) ++sh_a;
    int sh_b = 0;
    while ((max_abs_b >> sh_b) > 16383LL) ++sh_b;

    int64_t dot = 0LL;
    int64_t na2 = 0LL;
    int64_t nb2 = 0LL;
    for (int i = 0; i < d; ++i) {
        int64_t va = arkhnet_ashr64((int64_t)a_q18[i], sh_a);
        int64_t vb = arkhnet_ashr64((int64_t)b_q18[i], sh_b);
        dot += va * vb;
        na2 += va * va;
        nb2 += vb * vb;
    }
    if (na2 <= 0LL || nb2 <= 0LL) return 0;

    /* Scale `na2`, `nb2` into `[2^24 .. 2^32]` for peak precision of `inv_sqrt_q32_to_q24`!
     * `na2` has an effective scale factor relative to Q32: we multiply by `2^(32 - s)` where `s` is even
     * so `sqrt(2^s) = 2^(s/2)` exactly cancels out when computing `dot * isqrt(na2) * isqrt(nb2)`!
     * Even simpler: choose integer shift `e_a` (even!) so `na2_q32 = na2 << (2*e_a)` or `>> (2*e_a)` in `[2^28..2^34]`. */
    int msb_a = 0;
    for (int bit = 1; bit < 60; ++bit) {
        if (na2 >= arkhnet_shl64(1LL, bit)) msb_a = bit;
    }
    int msb_b = 0;
    for (int bit = 1; bit < 60; ++bit) {
        if (nb2 >= arkhnet_shl64(1LL, bit)) msb_b = bit;
    }

    int half_a = (msb_a - 30) / 2; /* positive -> right-shift na2 by 2*half_a */
    int half_b = (msb_b - 30) / 2;
    int64_t na2_s = (half_a >= 0) ? arkhnet_ashr64(na2, 2 * half_a) : arkhnet_shl64(na2, -2 * half_a);
    int64_t nb2_s = (half_b >= 0) ? arkhnet_ashr64(nb2, 2 * half_b) : arkhnet_shl64(nb2, -2 * half_b);
    if (na2_s < 1LL) na2_s = 1LL;
    if (nb2_s < 1LL) nb2_s = 1LL;

    /* `isa_q24 ≈ 2^24 / sqrt(na2_s / 2^32) = 2^40 / sqrt(na2_s) = 2^(40 + half_a) / sqrt(na2)` */
    int64_t isa_q24 = arkhnet_inv_sqrt_q32_to_q24(na2_s);
    int64_t isb_q24 = arkhnet_inv_sqrt_q32_to_q24(nb2_s);

    /* Product `isa_q24 * isb_q24` represents `2^(80 + half_a + half_b) / sqrt(na2 * nb2)`.
     * Wait: `isa_q24` can be up to `2^26`, so `isa * isb <= 2^52`, shift down to Q24 first! */
    int64_t inv_norm_q24 = arkhnet_ashr64(isa_q24 * isb_q24 + (1LL << 23), 24);
    /* Wait: `inv_norm_q24` = `2^(56 + half_a + half_b) / sqrt(na2 * nb2)`.
     * Therefore `cos_q18 = dot * inv_norm_q24 * 2^(18 - 56 - half_a - half_b) = dot * inv_norm_q24 >> (38 + half_a + half_b)`.
     * Note `dot` up to `1.1e12` (`~2^40`) * `inv_norm_q24` (`~2^24`) would overflow int64!
     * Right-shift `dot` into <= `2^31` and reduce shift accordingly! */
    int dot_sh = 0;
    int64_t adot = (dot >= 0LL) ? dot : -dot;
    while ((adot >> dot_sh) > (1LL << 31)) ++dot_sh;
    int64_t dot_s = arkhnet_ashr64(dot, dot_sh);
    int total_rsh = 38 + half_a + half_b - dot_sh;

    int64_t cos_q18;
    if (total_rsh >= 0) {
        cos_q18 = arkhnet_round_rshift_var(dot_s * inv_norm_q24, (int64_t)total_rsh);
    } else {
        cos_q18 = arkhnet_shl64(dot_s * inv_norm_q24, -total_rsh);
    }
    if (cos_q18 >  ARKHNET_Q18_ONE) cos_q18 =  ARKHNET_Q18_ONE;
    if (cos_q18 < -ARKHNET_Q18_ONE) cos_q18 = -ARKHNET_Q18_ONE;
    return (int32_t)cos_q18;
}

/*
 * One-step integer H-Net `RoutingModule` (`0` float):
 *   - `has_seen == 0`: forces `p_q18 = ARKHNET_Q18_ONE`, `boundary = 1`
 *   - Otherwise computes `p_t = clamp((1 - cos(h_prev, h_cur)) / 2, 0, 1)`
 *   - If `enforce_utf8_atomic != 0` and `(raw_byte & 0xC0) == 0x80`, forces `boundary = 0`.
 *   - Copies `h_cur` into `h_prev_out` for streaming state continuity.
 */
ARKHNET_API int32_t arkhnet_routing_step_q18(
    const int32_t* h_prev_q18,
    const int32_t* h_cur_q18,
    int d,
    int has_seen,
    uint8_t raw_byte,
    int enforce_utf8_atomic,
    int32_t* out_p_q18,
    int32_t* h_prev_next_q18
) {
    int32_t p_q18;
    int32_t is_boundary;
    if (!has_seen) {
        p_q18 = (int32_t)ARKHNET_Q18_ONE;
        is_boundary = 1;
    } else {
        int32_t cos_q18 = arkhnet_cosine_q18(h_prev_q18, h_cur_q18, d);
        /* (1 - cos) / 2 in Q14.18 */
        int64_t num = ARKHNET_Q18_ONE - (int64_t)cos_q18;
        int64_t p64 = arkhnet_ashr64(num + 1LL, 1);
        if (p64 < 0LL) p64 = 0LL;
        if (p64 > ARKHNET_Q18_ONE) p64 = ARKHNET_Q18_ONE;
        p_q18 = (int32_t)p64;
        is_boundary = (p64 > (ARKHNET_Q18_ONE >> 1)) ? 1 : 0;
        if (enforce_utf8_atomic && ((raw_byte & 0xC0u) == 0x80u)) {
            is_boundary = 0;
        }
    }
    if (out_p_q18) *out_p_q18 = p_q18;
    if (h_prev_next_q18) {
        for (int i = 0; i < d; ++i) h_prev_next_q18[i] = h_cur_q18[i];
    }
    return is_boundary;
}

/*
 * Exact integer `CausalEMADeChunk` step (`0` float):
 *   - If `is_boundary == 0`: copies `last_val_q18` unchanged (exact skip!).
 *   - If `is_boundary != 0`: clamps `p_q18` into `[p_eps, Q18_ONE - p_eps]` and sets
 *     `z_bar_t = round((p * z_hat + (Q18_ONE - p) * z_last) / Q18_ONE)`.
 */
ARKHNET_API void arkhnet_dechunk_ema_step_q18(
    const int32_t* z_hat_q18,
    int32_t is_boundary,
    int32_t p_q18,
    int32_t* last_val_q18,
    int32_t* out_q18,
    int d
) {
    if (!is_boundary) {
        for (int i = 0; i < d; ++i) {
            out_q18[i] = last_val_q18[i];
        }
        return;
    }
    int64_t p = (int64_t)p_q18;
    if (p < ARKHNET_P_EPS_Q18) p = ARKHNET_P_EPS_Q18;
    if (p > (ARKHNET_Q18_ONE - ARKHNET_P_EPS_Q18)) p = ARKHNET_Q18_ONE - ARKHNET_P_EPS_Q18;
    int64_t one_m_p = ARKHNET_Q18_ONE - p;
    for (int i = 0; i < d; ++i) {
        int64_t acc = p * (int64_t)z_hat_q18[i] + one_m_p * (int64_t)last_val_q18[i];
        int32_t nxt = arkhnet_clamp_i32(arkhnet_ashr64(acc + (1LL << 17), ARKHNET_Q18_SHIFT));
        last_val_q18[i] = nxt;
        out_q18[i] = nxt;
    }
}

/*
 * `bs=1` deterministic integer pipeline simulating `H-RWKV-7` outer+inner execution:
 *   - Outer lightweight `INT8 -> INT64` mix runs on EVERY byte (`t = 0..n_bytes-1`)
 *   - Heavy inner `n_inner_layers` GEMV core (`d_inner x d_inner` integer MAC) runs ONLY
 *     when `is_boundary != 0`!
 *   - Returns exact `executed_inner_steps` and writes a deterministic `uint64_t` FNV-1a
 *     checksum over all emitted Q14.18 outputs so `x86_64 == ARM64` verifies `0` differing bits!
 */
ARKHNET_API uint64_t arkhnet_hnet_bs1_skip_sim_q18(
    int n_bytes,
    int d_outer,
    int d_inner,
    int n_inner_layers,
    const int32_t* boundary_flags,
    const int32_t* probs_q18,
    const int8_t* w_inner_i8,
    int32_t* state_out_q18,
    int* out_inner_exec_count
) {
    int exec_cnt = 0;
    int32_t z_last[512];
    int32_t z_hat[512];
    int32_t cur_out[512];
    int d = (d_outer > 512) ? 512 : d_outer;
    int di = (d_inner > 512) ? 512 : d_inner;

    for (int i = 0; i < d; ++i) {
        z_last[i] = 0;
        z_hat[i] = 0;
        cur_out[i] = 0;
    }

    uint64_t fnv = 14695981039346656037ULL;
    for (int t = 0; t < n_bytes; ++t) {
        /* Deterministic lightweight outer encoding pulse (runs on EVERY byte) */
        int32_t bflag = boundary_flags[t];
        int32_t p_q18 = probs_q18[t];
        for (int i = 0; i < d; ++i) {
            int32_t x = (int32_t)(((t * 131 + i * 17) & 0x3FF) - 512) * 16;
            z_hat[i] = arkhnet_clamp_i32(arkhnet_ashr64((int64_t)z_hat[i] * 3LL + (int64_t)x, 2));
        }

        if (bflag) {
            exec_cnt += 1;
            /* Heavy inner multi-layer integer GEMV stack (skipped on non-boundary bytes!) */
            for (int lay = 0; lay < n_inner_layers; ++lay) {
                for (int r = 0; r < di; ++r) {
                    int64_t acc = 0LL;
                    const int8_t* wrow = w_inner_i8 + ((size_t)(r % 64) * (size_t)di);
                    for (int c = 0; c < di; ++c) {
                        int32_t xv = z_hat[c % d];
                        acc += (int64_t)xv * (int64_t)wrow[c];
                    }
                    int32_t y = arkhnet_clamp_i32(arkhnet_ashr64(acc + 64LL, 7));
                    z_hat[r % d] = arkhnet_clamp_i32((int64_t)z_hat[r % d] + arkhnet_ashr64(y, 2));
                }
            }
        }

        arkhnet_dechunk_ema_step_q18(z_hat, bflag, p_q18, z_last, cur_out, d);
        for (int i = 0; i < d; ++i) {
            uint32_t u = (uint32_t)cur_out[i];
            fnv ^= (uint64_t)u;
            fnv *= 1099511628211ULL;
        }
    }

    if (state_out_q18) {
        for (int i = 0; i < d; ++i) state_out_q18[i] = cur_out[i];
    }
    if (out_inner_exec_count) *out_inner_exec_count = exec_cnt;
    return fnv;
}

/* ============================================================================
 * 6. H-Net v2 Low-Rank Identity-Residual Router (`I + U @ V`, Q14.18, 0 Float)
 *    Motivated by Step 6 spectral audit of `cartesia-ai/hnet_1stage_L.pt`
 *    (`top-5 SV = [160.08, 57.31, 26.34, 13.41, 3.57]`) and validated in the
 *    `H-RWKV-7 v2` duel (`4.0x` smaller at `d=256, r=32`, `8.0x` at `d=1024, r=64`).
 * ============================================================================ */

#define ARKHNET_MAX_LOWRANK_R 256
#define ARKHNET_MAX_ROUTER_D  1024

static inline int arkhnet_shift_for_limit(int64_t max_abs, int64_t limit) {
    int sh = 0;
    while (sh < 31 && arkhnet_ashr64(max_abs, sh) > limit) ++sh;
    return sh;
}

static inline int32_t arkhnet_scale_to_q18_clamp(int64_t acc, int rsh) {
    if (rsh >= 0) {
        return arkhnet_clamp_i32(arkhnet_round_rshift_var(acc, (int64_t)rsh));
    }
    int lsh = -rsh;
    if (lsh >= 31) {
        if (acc > 0LL) return  2147483647;
        if (acc < 0LL) return -2147483647;
        return 0;
    }
    int64_t pos_lim = 2147483647LL >> lsh;
    if (acc >  pos_lim) return  2147483647;
    if (acc < -pos_lim) return -2147483647;
    return (int32_t)arkhnet_shl64(acc, lsh);
}

/*
 * Computes `out = x + (x @ U) @ V` in strict overflow-safe ISO C11 `Q14.18` (`0` float):
 *   - `x_q18`: `[d]`
 *   - `u_q18`: `[d, r]` row-major (`U[i * r + k]`), may be NULL when `r == 0`
 *   - `v_q18`: `[r, d]` row-major (`V[k * d + j]`), may be NULL when `r == 0`
 *   - `z_scratch_q18`: optional `[r]` caller scratch (falls back to stack buffer for `r <= 256`)
 *   - Exact `step=0` identity invariant: if `r <= 0`, `u_q18 == NULL`, `v_q18 == NULL`,
 *     or all entries of `U` or `V` are `0`, returns `out_q18[i] == x_q18[i]` (`0 LSB`).
 */
ARKHNET_API int arkhnet_lowrank_id_proj_q18(
    const int32_t* x_q18,
    const int32_t* u_q18,
    const int32_t* v_q18,
    int d,
    int r,
    int32_t* z_scratch_q18,
    int32_t* out_q18
) {
    if (d <= 0 || !x_q18 || !out_q18) return -1;
    if (r <= 0 || !u_q18 || !v_q18) {
        for (int i = 0; i < d; ++i) out_q18[i] = x_q18[i];
        return 0;
    }

    int32_t z_stack[ARKHNET_MAX_LOWRANK_R];
    int32_t* z = z_scratch_q18;
    if (!z) {
        if (r > ARKHNET_MAX_LOWRANK_R) return -2;
        z = z_stack;
    }

    int64_t max_x = 0LL;
    for (int i = 0; i < d; ++i) {
        int64_t ax = (int64_t)x_q18[i];
        if (ax < 0LL) ax = -ax;
        if (ax > max_x) max_x = ax;
    }
    int64_t max_u = 0LL;
    size_t n_u = (size_t)d * (size_t)r;
    for (size_t idx = 0u; idx < n_u; ++idx) {
        int64_t au = (int64_t)u_q18[idx];
        if (au < 0LL) au = -au;
        if (au > max_u) max_u = au;
    }
    int64_t max_v = 0LL;
    size_t n_v = (size_t)r * (size_t)d;
    for (size_t idx = 0u; idx < n_v; ++idx) {
        int64_t av = (int64_t)v_q18[idx];
        if (av < 0LL) av = -av;
        if (av > max_v) max_v = av;
    }
    /* Exact identity fast-path (guarantees 0-MAC step=0 identity when V == 0!) */
    if (max_x == 0LL || max_u == 0LL || max_v == 0LL) {
        for (int i = 0; i < d; ++i) out_q18[i] = x_q18[i];
        return 0;
    }

    /* Limit shifted magnitudes to <= 2^22 so up to d=16384 products never overflow int64 (<= 2^58). */
    int64_t lim1 = (d <= 16384) ? (1LL << 22) : (1LL << 18);
    int sh_x = arkhnet_shift_for_limit(max_x, lim1);
    int sh_u = arkhnet_shift_for_limit(max_u, lim1);
    int rsh1 = ARKHNET_Q18_SHIFT - sh_x - sh_u;

    /* Stage 1: z[k] = sum_i x[i] * U[i, k] (cache-friendly outer-i / inner-k loop!) */
    int64_t z_acc[ARKHNET_MAX_LOWRANK_R];
    if (r <= ARKHNET_MAX_LOWRANK_R) {
        for (int k = 0; k < r; ++k) z_acc[k] = 0LL;
        for (int i = 0; i < d; ++i) {
            int64_t xi = arkhnet_ashr64((int64_t)x_q18[i], sh_x);
            if (xi == 0LL) continue;
            const int32_t* urow = u_q18 + ((size_t)i * (size_t)r);
            for (int k = 0; k < r; ++k) {
                z_acc[k] += xi * arkhnet_ashr64((int64_t)urow[k], sh_u);
            }
        }
        for (int k = 0; k < r; ++k) z[k] = arkhnet_scale_to_q18_clamp(z_acc[k], rsh1);
    } else {
        for (int k = 0; k < r; ++k) {
            int64_t acc = 0LL;
            for (int i = 0; i < d; ++i) {
                int64_t xi = arkhnet_ashr64((int64_t)x_q18[i], sh_x);
                acc += xi * arkhnet_ashr64((int64_t)u_q18[(size_t)i * (size_t)r + (size_t)k], sh_u);
            }
            z[k] = arkhnet_scale_to_q18_clamp(acc, rsh1);
        }
    }

    int64_t max_z = 0LL;
    for (int k = 0; k < r; ++k) {
        int64_t az = (int64_t)z[k];
        if (az < 0LL) az = -az;
        if (az > max_z) max_z = az;
    }
    if (max_z == 0LL) {
        for (int i = 0; i < d; ++i) out_q18[i] = x_q18[i];
        return 0;
    }

    int64_t lim2 = (r <= 16384) ? (1LL << 22) : (1LL << 18);
    int sh_z = arkhnet_shift_for_limit(max_z, lim2);
    int sh_v = arkhnet_shift_for_limit(max_v, lim2);
    int rsh2 = ARKHNET_Q18_SHIFT - sh_z - sh_v;

    /* Stage 2: out[j] = x[j] + sum_k z[k] * V[k, j] */
    for (int j = 0; j < d; ++j) {
        int64_t acc = 0LL;
        for (int k = 0; k < r; ++k) {
            int64_t zk = arkhnet_ashr64((int64_t)z[k], sh_z);
            if (zk == 0LL) continue;
            acc += zk * arkhnet_ashr64((int64_t)v_q18[(size_t)k * (size_t)d + (size_t)j], sh_v);
        }
        int32_t delta = arkhnet_scale_to_q18_clamp(acc, rsh2);
        out_q18[j] = arkhnet_clamp_i32((int64_t)x_q18[j] + (int64_t)delta);
    }
    return 0;
}

/*
 * Full-rank dense reference projection `out = x @ W` in `Q14.18` (`0` float),
 * strictly for paired latency & memory comparison against `arkhnet_lowrank_id_proj_q18`.
 */
ARKHNET_API int arkhnet_dense_proj_q18(
    const int32_t* x_q18,
    const int32_t* w_q18,
    int d,
    int32_t* out_q18
) {
    if (d <= 0 || !x_q18 || !w_q18 || !out_q18) return -1;
    int64_t max_x = 0LL;
    for (int i = 0; i < d; ++i) {
        int64_t ax = (int64_t)x_q18[i];
        if (ax < 0LL) ax = -ax;
        if (ax > max_x) max_x = ax;
    }
    int64_t max_w = 0LL;
    size_t n_w = (size_t)d * (size_t)d;
    for (size_t idx = 0u; idx < n_w; ++idx) {
        int64_t aw = (int64_t)w_q18[idx];
        if (aw < 0LL) aw = -aw;
        if (aw > max_w) max_w = aw;
    }
    if (max_x == 0LL || max_w == 0LL) {
        for (int j = 0; j < d; ++j) out_q18[j] = 0;
        return 0;
    }
    int64_t lim = (d <= 16384) ? (1LL << 22) : (1LL << 18);
    int sh_x = arkhnet_shift_for_limit(max_x, lim);
    int sh_w = arkhnet_shift_for_limit(max_w, lim);
    int rsh  = ARKHNET_Q18_SHIFT - sh_x - sh_w;

    for (int j = 0; j < d; ++j) {
        int64_t acc = 0LL;
        for (int i = 0; i < d; ++i) {
            acc += arkhnet_ashr64((int64_t)x_q18[i], sh_x)
                 * arkhnet_ashr64((int64_t)w_q18[(size_t)i * (size_t)d + (size_t)j], sh_w);
        }
        out_q18[j] = arkhnet_scale_to_q18_clamp(acc, rsh);
    }
    return 0;
}

/*
 * One-step integer H-Net v2 Low-Rank `RoutingModule` (`I + U @ V`, `0` float, `0` malloc):
 *   - `q_prev = h_prev + (h_prev @ U_q) @ V_q`
 *   - `k_cur  = h_cur  + (h_cur  @ U_k) @ V_k`
 *   - `p_t = clamp((1 - cos(q_prev, k_cur)) / 2, 0, Q18_ONE)`
 *   - `is_boundary = (p_t > Q18_ONE / 2)`, blocked on UTF-8 continuation bytes
 *     `(raw_byte & 0xC0) == 0x80` when `enforce_utf8_atomic != 0`.
 *   - Copies `h_cur_q18` into `h_prev_next_q18` for streaming continuity.
 *   - Optional caller buffers `q_scratch_q18[d]`, `k_scratch_q18[d]`, `z_scratch_q18[r]`;
 *     when NULL, uses stack storage up to `d <= 1024, r <= 256` (`0` heap alloc!).
 */
ARKHNET_API int32_t arkhnet_routing_lowrank_step_q18(
    const int32_t* h_prev_q18,
    const int32_t* h_cur_q18,
    const int32_t* u_q_q18,
    const int32_t* v_q_q18,
    const int32_t* u_k_q18,
    const int32_t* v_k_q18,
    int d,
    int r,
    int has_seen,
    uint8_t raw_byte,
    int enforce_utf8_atomic,
    int32_t* q_scratch_q18,
    int32_t* k_scratch_q18,
    int32_t* z_scratch_q18,
    int32_t* out_p_q18,
    int32_t* h_prev_next_q18
) {
    int32_t p_q18;
    int32_t is_boundary;
    if (!has_seen) {
        p_q18 = (int32_t)ARKHNET_Q18_ONE;
        is_boundary = 1;
    } else {
        int32_t q_stack[ARKHNET_MAX_ROUTER_D];
        int32_t k_stack[ARKHNET_MAX_ROUTER_D];
        int32_t* q_vec = q_scratch_q18;
        int32_t* k_vec = k_scratch_q18;
        if (!q_vec || !k_vec) {
            if (d > ARKHNET_MAX_ROUTER_D) return -1;
            if (!q_vec) q_vec = q_stack;
            if (!k_vec) k_vec = k_stack;
        }
        if (arkhnet_lowrank_id_proj_q18(h_prev_q18, u_q_q18, v_q_q18, d, r, z_scratch_q18, q_vec) != 0) {
            return -2;
        }
        if (arkhnet_lowrank_id_proj_q18(h_cur_q18, u_k_q18, v_k_q18, d, r, z_scratch_q18, k_vec) != 0) {
            return -3;
        }
        int32_t cos_q18 = arkhnet_cosine_q18(q_vec, k_vec, d);
        int64_t num = ARKHNET_Q18_ONE - (int64_t)cos_q18;
        int64_t p64 = arkhnet_ashr64(num + 1LL, 1);
        if (p64 < 0LL) p64 = 0LL;
        if (p64 > ARKHNET_Q18_ONE) p64 = ARKHNET_Q18_ONE;
        p_q18 = (int32_t)p64;
        is_boundary = (p64 > (ARKHNET_Q18_ONE >> 1)) ? 1 : 0;
        if (enforce_utf8_atomic && ((raw_byte & 0xC0u) == 0x80u)) {
            is_boundary = 0;
        }
    }
    if (out_p_q18) *out_p_q18 = p_q18;
    if (h_prev_next_q18) {
        for (int i = 0; i < d; ++i) h_prev_next_q18[i] = h_cur_q18[i];
    }
    return is_boundary;
}
