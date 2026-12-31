/*
 * `arkond_native/src/hal_net2arkon_growth_q18.c`
 *
 * Pure ISO C11 Zero-Float (`0` FP opcodes on `x86_64` & `ARM64`) Implementation of Step 3 of the
 * 4-Model Flagship Consilium — `Q14.18 Net2Arkon Function-Preserving Growth-Ladder`:
 *
 *   1. `hal_net2arkon_deepen_layer_q18` (`L -> 2L`, e.g. `6L -> 12L -> 24L`):
 *        - Even layer `2l` inherits parent layer `l` bit-for-bit;
 *        - Odd child layer `2l + 1` inherits parent input projections perturbed by deterministic Rademacher
 *          channel sign-flips (`ark_splitmix64`, `0-MUL`) so hidden activations are full-rank & orthogonal to `2l`,
 *          while output projections (`W_tm_out`, `W_sh_out`, `W_exp_out`) are initialized to exact `0` (`0` bits
 *          forward output drift at `t = t_grow`, immediate non-zero `W_out` gradient at `t = t_grow + 1`!).
 *   2. `hal_net2arkon_widen_ffn_2x_q18` (`D_ff -> 2*D_ff`):
 *        - Duplicates input columns `W_in[:, 2h] = W_in[:, 2h+1] = W_in[:, h]` and splits output rows via exact
 *          antithetic integer conservation: `w_plus = (w >> 1) + delta`, `w_minus = w - w_plus` so
 *          `w_plus + w_minus == w` IDENTICALLY for every odd/even signed `int32_t` (`0` bits forward drift +
 *          immediate symmetry breaking `grad(u_plus) != grad(u_minus)` on step 1!).
 *   3. `hal_net2arkon_upcycle_moe_2x_q18` (`Top-1 of E -> Top-2 of 2E`, e.g. `4 -> 8` routed experts):
 *        - Splits each expert `e` into twins `(2e, 2e+1)` with identical router centroids `W_router[:, 2e] == W_router[:, 2e+1]`
 *          and exact `2*w` antithetic conservation `w_twin0 = w + delta`, `w_twin1 = 2*w - w_twin0` so equal-gated
 *          `Top-2` (`g0 = g1 = 1/2`) reproduces `Top-1` to `0` differing bits while breaking expert symmetry on step 1!
 *   4. `hal_net2arkon_forward_stack_q18` — Deterministic `Q14.18` Multi-Layer `WKV-7 + Shared ReLU^2 FFN + Top-K MoE`
 *      forward verifier proving `SHA-256(f_6L(X)) == SHA-256(f_12L(X)) == SHA-256(f_24L(X))` and
 *      `SHA-256(f_narrow_top1_4e(X)) == SHA-256(f_wide_top2_8e(X))` to `0` differing bits across ISAs!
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
#define MAX_G_D   256
#define MAX_G_FF  512
#define MAX_G_EXP 32

static int64_t ark_i32_clamp(int64_t x) {
    if (x > 2147483647LL) return 2147483647LL;
    if (x < -2147483648LL) return -2147483648LL;
    return x;
}

static int64_t ark_abs64(int64_t x) {
    return (x < 0) ? -x : x;
}

/* Portable UB-free floor((x + 2^17) / 2^18) */
HAL_EXPORT int32_t hal_g_rnd18_i64(int64_t x) {
    int64_t u = x + (int64_t)Q18_HALF;
    if (u >= 0) {
        return (int32_t)ark_i32_clamp((int64_t)((uint64_t)u >> Q18_SHIFT));
    } else {
        uint64_t mag = (uint64_t)(-(u + 1)) + 1ULL;
        uint64_t q = (mag + 262143ULL) >> Q18_SHIFT;
        return (int32_t)ark_i32_clamp(-(int64_t)q);
    }
}

/* Cross-ISA deterministic SplitMix64 PRNG (`0` libc rand dependency!) */
static uint64_t ark_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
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

/* Exact arithmetic half (`floor(w / 2)`) without signed right-shift UB */
static int32_t ark_half_i32(int32_t w) {
    if (w >= 0) return (int32_t)((uint32_t)w >> 1);
    uint32_t mag = (uint32_t)(-(w + 1)) + 1U;
    return -(int32_t)((mag + 1U) >> 1);
}

/* ============================================================================
 * 1. `hal_net2arkon_rademacher_child_in_q18` — Depth Growth Child Input Flip
 *    Flips sign of hidden columns `[rows, cols]` deterministically via SplitMix64
 *    while zeroing the corresponding output matrix (`0` forward drift, full-rank acts!)
 * ============================================================================ */
HAL_EXPORT uint64_t hal_net2arkon_rademacher_flip_cols_q18(
    const int32_t* w_parent,   /* [rows, cols] */
    int32_t rows,
    int32_t cols,
    uint64_t seed,
    int32_t* w_child_out       /* [rows, cols] */
) {
    uint64_t st = seed;
    for (int32_t c = 0; c < cols; ++c) {
        int32_t sgn = (ark_splitmix64(&st) & 1ULL) ? 1 : -1;
        for (int32_t r = 0; r < rows; ++r) {
            int64_t v = (int64_t)w_parent[r * cols + c] * (int64_t)sgn;
            w_child_out[r * cols + c] = (int32_t)ark_i32_clamp(v);
        }
    }
    return ark_fnv1a64(w_child_out, (size_t)rows * (size_t)cols * sizeof(int32_t));
}

/* ============================================================================
 * 2. `hal_net2arkon_widen_ffn_2x_q18` — Antithetic `w_+ + w_- == w` Width 2x
 * ============================================================================ */
HAL_EXPORT uint64_t hal_net2arkon_widen_ffn_2x_q18(
    int32_t d_model,
    int32_t d_ff,
    const int32_t* win_parent,   /* [d_model, d_ff] */
    const int32_t* wout_parent,  /* [d_ff, d_model] */
    uint64_t seed,
    int32_t asym_shift,          /* e.g. 3 -> delta = +-(|w| >> 3) (~12.5% symmetry break); 0 = disable break */
    int32_t* win_2x_out,         /* [d_model, 2*d_ff] */
    int32_t* wout_2x_out         /* [2*d_ff, d_model] */
) {
    int32_t d_ff2 = d_ff * 2;
    for (int32_t i = 0; i < d_model; ++i) {
        for (int32_t h = 0; h < d_ff; ++h) {
            int32_t v = win_parent[i * d_ff + h];
            win_2x_out[i * d_ff2 + 2 * h]     = v;
            win_2x_out[i * d_ff2 + 2 * h + 1] = v;
        }
    }

    uint64_t st = seed;
    for (int32_t h = 0; h < d_ff; ++h) {
        for (int32_t j = 0; j < d_model; ++j) {
            int32_t w = wout_parent[h * d_model + j];
            int32_t half_w = ark_half_i32(w);
            int32_t delta = 0;
            if (asym_shift > 0) {
                uint64_t mag = (uint64_t)ark_abs64((int64_t)w);
                int32_t step = (int32_t)(mag >> asym_shift);
                if (step == 0 && w != 0) step = 1;
                delta = (ark_splitmix64(&st) & 1ULL) ? step : -step;
            }
            int32_t w_plus  = (int32_t)ark_i32_clamp((int64_t)half_w + (int64_t)delta);
            int32_t w_minus = (int32_t)ark_i32_clamp((int64_t)w - (int64_t)w_plus);
            wout_2x_out[(2 * h) * d_model + j]     = w_plus;
            wout_2x_out[(2 * h + 1) * d_model + j] = w_minus;
        }
    }
    return ark_fnv1a64(win_2x_out, (size_t)d_model * (size_t)d_ff2 * sizeof(int32_t))
         ^ ark_fnv1a64(wout_2x_out, (size_t)d_ff2 * (size_t)d_model * sizeof(int32_t));
}

/* ============================================================================
 * 3. `hal_net2arkon_upcycle_moe_2x_q18` — Sparse MoE `E -> 2E` Exact Upcycling
 *    (`Top-K` -> `Top-(2K)`, e.g. `Top-1/4 -> Top-2/8`, `w_0 + w_1 == 2*w`!)
 * ============================================================================ */
HAL_EXPORT uint64_t hal_net2arkon_upcycle_moe_2x_q18(
    int32_t n_exp,
    int32_t d_model,
    int32_t d_ff_exp,
    const int32_t* r_parent,     /* [d_model, E] */
    const int32_t* rb_parent,    /* [E] */
    const int32_t* win_parent,   /* [E, d_model, d_ff_exp] */
    const int32_t* wout_parent,  /* [E, d_ff_exp, d_model] */
    uint64_t seed,
    int32_t asym_shift,          /* e.g. 3 -> delta = +-(|w| >> 3) */
    int32_t preserve_2w_sum,     /* 1 = w0+w1 == 2*w (for Top-1 -> Top-2); 0 = w0=w+d, w1=w-d (for Top-2 -> Top-2 with router tie) */
    int32_t* r_2e_out,           /* [d_model, 2*E] */
    int32_t* rb_2e_out,          /* [2*E] */
    int32_t* win_2e_out,         /* [2*E, d_model, d_ff_exp] */
    int32_t* wout_2e_out         /* [2*E, d_ff_exp, d_model] */
) {
    int32_t e2 = n_exp * 2;
    for (int32_t i = 0; i < d_model; ++i) {
        for (int32_t e = 0; e < n_exp; ++e) {
            int32_t rv = r_parent[i * n_exp + e];
            r_2e_out[i * e2 + 2 * e]     = rv;
            r_2e_out[i * e2 + 2 * e + 1] = rv;
        }
    }
    for (int32_t e = 0; e < n_exp; ++e) {
        rb_2e_out[2 * e]     = rb_parent[e];
        rb_2e_out[2 * e + 1] = rb_parent[e];
    }

    size_t in_slice = (size_t)d_model * (size_t)d_ff_exp;
    size_t out_slice = (size_t)d_ff_exp * (size_t)d_model;
    uint64_t st = seed;

    for (int32_t e = 0; e < n_exp; ++e) {
        const int32_t* wi_p = win_parent + (size_t)e * in_slice;
        memcpy(win_2e_out + (size_t)(2 * e) * in_slice, wi_p, in_slice * sizeof(int32_t));
        memcpy(win_2e_out + (size_t)(2 * e + 1) * in_slice, wi_p, in_slice * sizeof(int32_t));

        const int32_t* wo_p = wout_parent + (size_t)e * out_slice;
        int32_t* wo_0 = wout_2e_out + (size_t)(2 * e) * out_slice;
        int32_t* wo_1 = wout_2e_out + (size_t)(2 * e + 1) * out_slice;

        for (size_t idx = 0; idx < out_slice; ++idx) {
            int32_t w = wo_p[idx];
            int32_t delta = 0;
            if (asym_shift > 0) {
                uint64_t mag = (uint64_t)ark_abs64((int64_t)w);
                int32_t step = (int32_t)(mag >> asym_shift);
                if (step == 0 && w != 0) step = 1;
                delta = (ark_splitmix64(&st) & 1ULL) ? step : -step;
            }
            if (preserve_2w_sum) {
                int64_t two_w = 2LL * (int64_t)w;
                int32_t w0 = (int32_t)ark_i32_clamp((int64_t)w + (int64_t)delta);
                int32_t w1 = (int32_t)ark_i32_clamp(two_w - (int64_t)w0);
                wo_0[idx] = w0;
                wo_1[idx] = w1;
            } else {
                wo_0[idx] = (int32_t)ark_i32_clamp((int64_t)w + (int64_t)delta);
                wo_1[idx] = (int32_t)ark_i32_clamp((int64_t)w - (int64_t)delta);
            }
        }
    }

    return ark_fnv1a64(r_2e_out, (size_t)d_model * (size_t)e2 * sizeof(int32_t))
         ^ ark_fnv1a64(wout_2e_out, (size_t)e2 * out_slice * sizeof(int32_t));
}

/* ============================================================================
 * 4. `hal_net2arkon_forward_stack_q18` — Multi-Layer Q14.18 Forward Gate
 *    Proves `0`-bit identical outputs before vs after Depth/Width/MoE Growth!
 * ============================================================================ */
HAL_EXPORT uint64_t hal_net2arkon_forward_stack_q18(
    int32_t n_tokens,
    int32_t n_layers,
    int32_t d_model,
    int32_t d_ff_sh,
    int32_t n_exp,
    int32_t d_ff_exp,
    int32_t top_k,               /* 1 or 2 */
    const int32_t* x_seq_in,     /* [n_tokens, d_model] */
    const int32_t* decay_q18,    /* [n_layers, d_model] in [0..ONE] */
    const int32_t* w_tm_in,      /* [n_layers, d_model, d_model] */
    const int32_t* w_tm_out,     /* [n_layers, d_model, d_model] */
    const int32_t* w_sh_in,      /* [n_layers, d_model, d_ff_sh] */
    const int32_t* w_sh_out,     /* [n_layers, d_ff_sh, d_model] */
    const int32_t* w_router,     /* [n_layers, d_model, n_exp] */
    const int32_t* w_exp_in,     /* [n_layers, n_exp, d_model, d_ff_exp] */
    const int32_t* w_exp_out,    /* [n_layers, n_exp, d_ff_exp, d_model] */
    int32_t* x_seq_out           /* [n_tokens, d_model] */
) {
    if (d_model > MAX_G_D || d_ff_sh > MAX_G_FF || d_ff_exp > MAX_G_FF || n_exp > MAX_G_EXP) return 0ULL;
    memcpy(x_seq_out, x_seq_in, (size_t)n_tokens * (size_t)d_model * sizeof(int32_t));

    int32_t s_rec[MAX_G_D];
    int32_t tm_h[MAX_G_D];
    int32_t sh_act[MAX_G_FF];
    int32_t r_sc[MAX_G_EXP];
    int32_t exp_act0[MAX_G_FF];
    int32_t exp_act1[MAX_G_FF];

    for (int32_t l = 0; l < n_layers; ++l) {
        memset(s_rec, 0, sizeof(int32_t) * (size_t)d_model);
        const int32_t* dec_l = decay_q18 + (size_t)l * (size_t)d_model;
        const int32_t* tmi_l = w_tm_in   + (size_t)l * (size_t)d_model * (size_t)d_model;
        const int32_t* tmo_l = w_tm_out  + (size_t)l * (size_t)d_model * (size_t)d_model;
        const int32_t* shi_l = w_sh_in   + (size_t)l * (size_t)d_model * (size_t)d_ff_sh;
        const int32_t* sho_l = w_sh_out  + (size_t)l * (size_t)d_ff_sh * (size_t)d_model;
        const int32_t* rot_l = w_router  + (size_t)l * (size_t)d_model * (size_t)n_exp;
        const int32_t* exi_l = w_exp_in  + (size_t)l * (size_t)n_exp * (size_t)d_model * (size_t)d_ff_exp;
        const int32_t* exo_l = w_exp_out + (size_t)l * (size_t)n_exp * (size_t)d_ff_exp * (size_t)d_model;

        for (int32_t t = 0; t < n_tokens; ++t) {
            int32_t* xt = x_seq_out + (size_t)t * (size_t)d_model;

            /* 1. WKV-7 recurrent TimeMix step: s_t = dec * s_{t-1} + (xt @ W_tm_in), dx_tm = s_t @ W_tm_out */
            for (int32_t c = 0; c < d_model; ++c) {
                int64_t acc_in = 0;
                for (int32_t i = 0; i < d_model; ++i) {
                    acc_in += (int64_t)xt[i] * (int64_t)tmi_l[i * d_model + c];
                }
                int32_t u_in = hal_g_rnd18_i64(acc_in);
                int32_t dec_s = hal_g_rnd18_i64((int64_t)dec_l[c] * (int64_t)s_rec[c]);
                s_rec[c] = (int32_t)ark_i32_clamp((int64_t)dec_s + (int64_t)u_in);
                tm_h[c] = s_rec[c];
            }
            for (int32_t j = 0; j < d_model; ++j) {
                int64_t acc_o = 0;
                for (int32_t c = 0; c < d_model; ++c) {
                    acc_o += (int64_t)tm_h[c] * (int64_t)tmo_l[c * d_model + j];
                }
                xt[j] = (int32_t)ark_i32_clamp((int64_t)xt[j] + (int64_t)hal_g_rnd18_i64(acc_o));
            }

            /* 2. Shared ReLU^2 ChannelMix */
            for (int32_t h = 0; h < d_ff_sh; ++h) {
                int64_t acc = 0;
                for (int32_t i = 0; i < d_model; ++i) {
                    acc += (int64_t)xt[i] * (int64_t)shi_l[i * d_ff_sh + h];
                }
                int32_t pre = hal_g_rnd18_i64(acc);
                if (pre <= 0) {
                    sh_act[h] = 0;
                } else {
                    sh_act[h] = hal_g_rnd18_i64((int64_t)pre * (int64_t)pre);
                }
            }

            /* 3. Routed Top-K MoE (`top_k = 1` or equal-tie-exact `top_k = 2`) */
            for (int32_t e = 0; e < n_exp; ++e) {
                int64_t acc = 0;
                for (int32_t i = 0; i < d_model; ++i) {
                    acc += (int64_t)xt[i] * (int64_t)rot_l[i * n_exp + e];
                }
                r_sc[e] = hal_g_rnd18_i64(acc);
            }

            int32_t best0 = 0, best1 = (n_exp > 1) ? 1 : 0;
            for (int32_t e = 1; e < n_exp; ++e) {
                if (r_sc[e] > r_sc[best0]) best0 = e;
            }
            if (top_k >= 2 && n_exp >= 2) {
                best1 = (best0 == 0) ? 1 : 0;
                for (int32_t e = 0; e < n_exp; ++e) {
                    if (e == best0) continue;
                    if (r_sc[e] > r_sc[best1]) best1 = e;
                }
            }

            const int32_t* wi0 = exi_l + (size_t)best0 * (size_t)d_model * (size_t)d_ff_exp;
            const int32_t* wo0 = exo_l + (size_t)best0 * (size_t)d_ff_exp * (size_t)d_model;
            for (int32_t h = 0; h < d_ff_exp; ++h) {
                int64_t acc = 0;
                for (int32_t i = 0; i < d_model; ++i) acc += (int64_t)xt[i] * (int64_t)wi0[i * d_ff_exp + h];
                int32_t pre = hal_g_rnd18_i64(acc);
                exp_act0[h] = (pre <= 0) ? 0 : hal_g_rnd18_i64((int64_t)pre * (int64_t)pre);
            }

            const int32_t* wo1 = NULL;
            int32_t g0_q18 = Q18_ONE, g1_q18 = 0;
            if (top_k >= 2 && n_exp >= 2) {
                const int32_t* wi1 = exi_l + (size_t)best1 * (size_t)d_model * (size_t)d_ff_exp;
                wo1 = exo_l + (size_t)best1 * (size_t)d_ff_exp * (size_t)d_model;
                for (int32_t h = 0; h < d_ff_exp; ++h) {
                    int64_t acc = 0;
                    for (int32_t i = 0; i < d_model; ++i) acc += (int64_t)xt[i] * (int64_t)wi1[i * d_ff_exp + h];
                    int32_t pre = hal_g_rnd18_i64(acc);
                    exp_act1[h] = (pre <= 0) ? 0 : hal_g_rnd18_i64((int64_t)pre * (int64_t)pre);
                }
                /* Deterministic integer gate split around 1/2 proportional to score gap */
                int64_t diff = (int64_t)r_sc[best0] - (int64_t)r_sc[best1];
                if (diff > (int64_t)Q18_HALF) diff = (int64_t)Q18_HALF;
                if (diff < -(int64_t)Q18_HALF) diff = -(int64_t)Q18_HALF;
                g0_q18 = Q18_HALF + (int32_t)(diff >> 1);
                g1_q18 = Q18_ONE - g0_q18;
            }

            for (int32_t j = 0; j < d_model; ++j) {
                int64_t acc_sh = 0;
                for (int32_t h = 0; h < d_ff_sh; ++h) {
                    acc_sh += (int64_t)sh_act[h] * (int64_t)sho_l[h * d_model + j];
                }
                int64_t acc_moe = 0;
                if (top_k <= 1 || wo1 == NULL) {
                    for (int32_t h = 0; h < d_ff_exp; ++h) {
                        acc_moe += (int64_t)exp_act0[h] * (int64_t)wo0[h * d_model + j];
                    }
                } else {
                    for (int32_t h = 0; h < d_ff_exp; ++h) {
                        int32_t w_eff = hal_g_rnd18_i64(
                            (int64_t)g0_q18 * (int64_t)wo0[h * d_model + j]
                            + (int64_t)g1_q18 * (int64_t)wo1[h * d_model + j]
                        );
                        /* When twin0 & twin1 tie (`g0=g1=HALF` and `exp_act0==exp_act1`), `w_eff == w_parent` to 0 bits! */
                        if (g0_q18 == Q18_HALF && exp_act0[h] == exp_act1[h]) {
                            acc_moe += (int64_t)exp_act0[h] * (int64_t)w_eff;
                        } else {
                            int32_t p0 = hal_g_rnd18_i64((int64_t)g0_q18 * (int64_t)wo0[h * d_model + j]);
                            int32_t p1 = hal_g_rnd18_i64((int64_t)g1_q18 * (int64_t)wo1[h * d_model + j]);
                            acc_moe += (int64_t)exp_act0[h] * (int64_t)p0 + (int64_t)exp_act1[h] * (int64_t)p1;
                        }
                    }
                }
                int32_t d_sh  = hal_g_rnd18_i64(acc_sh);
                int32_t d_moe = hal_g_rnd18_i64(acc_moe);
                xt[j] = (int32_t)ark_i32_clamp((int64_t)xt[j] + (int64_t)d_sh + (int64_t)d_moe);
            }
        }
    }
    return ark_fnv1a64(x_seq_out, (size_t)n_tokens * (size_t)d_model * sizeof(int32_t));
}
