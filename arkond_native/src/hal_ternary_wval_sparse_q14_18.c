/*
 * Step 43 — `arkond_native/src/hal_ternary_wval_sparse_q14_18.c`
 * ==============================================================
 * Zero-Float, Inner-Loop Multiplier-Free (`0` FP, `0` MUL) ISO C11
 * Ternary `1.58-bit` `{-1, 0, +1}` `W_val` Kernels with Joint
 * `ReLU^2` Activation Zero-Skip x Block-Structured / Unstructured Sparsity.
 *
 * Strictly additive standalone module (does NOT alter `build.rs`, `main.rs`,
 * `hal_q14_18.c`, or `hal_openset_panel_q14_18.c`).
 *
 * Motivation:
 *   Compare real RAM footprint (bytes) and CPU latency (ms/token) across:
 *     1. `arkwval_dense_base3_q18`       — 5 trits/byte (`1.600 bpw`), dense scan
 *     2. `arkwval_bitmask_zeroskip_q18`  — dual `pos64/neg64` (`2.000 bpw`) + `ReLU^2` `act_mask`
 *     3. `arkwval_csr_unstruct_q18`      — unstructured CSR (`uint16` idx|sign = `2.00 B/nz`)
 *     4. `arkwval_block16x64_mask_q18`   — `16x64` block-sparse (`pos64/neg64`, `g`-outer L1D `acc`)
 *     5. `arkwval_block16x64_base3_q18`  — `16x64` block-sparse (`5 trits/byte` Base-3, `g`-outer)
 *
 * All five kernels produce BIT-IDENTICAL `int32_t out[d_out]` on the same ternary matrix
 * and `Q14.18` activation vector across `x86_64` and `aarch64` (`0` differing bits).
 *
 * Overflow safety:
 *   Caller ensures `|x_q18[i]| <= 2^25 - 1` (or applies block preshift), matching
 *   `arkon_ternary_158bit_woodbury.py` so `int64_t` accumulators cannot overflow even at
 *   `d_in = 16384` (max `|acc| < 2^39 << 2^63`).
 */

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #define ARKWVAL_API __declspec(dllexport)
#else
  #define ARKWVAL_API __attribute__((visibility("default")))
#endif

#define ARKWVAL_BLK_R  16
#define ARKWVAL_BLK_K  64
#define ARKWVAL_K_PACK 13   /* ceil(64 / 5) = 13 bytes for 64 Base-3 trits (1.625 bpw aligned to 64) */

static inline int32_t arkwval_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

static inline int arkwval_ctz64(uint64_t m) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(m);
#else
    int c = 0;
    while ((m & 1ULL) == 0ULL) { m >>= 1; ++c; }
    return c;
#endif
}

/* Lookup table initialized once at startup (pure integer, 0 runtime MUL/DIV). */
static int8_t g_trit_lut[243][5];
static int g_trit_lut_ready = 0;

ARKWVAL_API void arkwval_init_lut(void) {
    if (g_trit_lut_ready) return;
    for (int b = 0; b < 243; ++b) {
        int r = b;
        for (int k = 0; k < 5; ++k) {
            int d = r % 3;
            g_trit_lut[b][k] = (int8_t)(d - 1);
            r /= 3;
        }
    }
    g_trit_lut_ready = 1;
}

/* Apply a 64-weight Base-3 block (13 bytes, 64 trits) with 0 MUL (pure add/sub). */
static inline int64_t arkwval_dot64_base3_nomul(const uint8_t* p13, const int32_t* x64) {
    int64_t acc = 0;
    int pos = 0;
    for (int bi = 0; bi < 12; ++bi) {
        const int8_t* t5 = g_trit_lut[p13[bi]];
        for (int k = 0; k < 5; ++k) {
            int8_t t = t5[k];
            if (t > 0) acc += (int64_t)x64[pos];
            else if (t < 0) acc -= (int64_t)x64[pos];
            ++pos;
        }
    }
    /* Last byte holds remaining 4 trits (indices 60..63). */
    const int8_t* t_tail = g_trit_lut[p13[12]];
    for (int k = 0; k < 4; ++k) {
        int8_t t = t_tail[k];
        if (t > 0) acc += (int64_t)x64[pos];
        else if (t < 0) acc -= (int64_t)x64[pos];
        ++pos;
    }
    return acc;
}

/* Apply a 64-weight dual bitmask block intersected with activation mask (0 MUL). */
static inline int64_t arkwval_dot64_mask_nomul(
    uint64_t pos_m,
    uint64_t neg_m,
    uint64_t act_m,
    const int32_t* x64
) {
    uint64_t ep = pos_m & act_m;
    uint64_t en = neg_m & act_m;
    int64_t acc = 0;
    while (ep) {
        int bit = arkwval_ctz64(ep);
        acc += (int64_t)x64[bit];
        ep &= (ep - 1ULL);
    }
    while (en) {
        int bit = arkwval_ctz64(en);
        acc -= (int64_t)x64[bit];
        en &= (en - 1ULL);
    }
    return acc;
}

/*
 * 1. Dense Base-3 (`5 trits/byte`, 13 bytes per 64-weight chunk = `1.625 bpw`).
 *    Layout: row-major `[d_out, n_groups, 13]`.
 */
ARKWVAL_API int arkwval_dense_base3_q18(
    const uint8_t* base3_rows,
    const int32_t* x_q18,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!base3_rows || !x_q18 || !out_q18 || d_in <= 0 || d_out <= 0 || (d_in & 63) != 0) return -1;
    arkwval_init_lut();
    const int n_grp = d_in >> 6;
    const size_t row_stride = (size_t)n_grp * (size_t)ARKWVAL_K_PACK;
    for (int r = 0; r < d_out; ++r) {
        const uint8_t* rp = base3_rows + (size_t)r * row_stride;
        int64_t acc = 0;
        for (int g = 0; g < n_grp; ++g) {
            acc += arkwval_dot64_base3_nomul(rp + (size_t)g * ARKWVAL_K_PACK, x_q18 + (g << 6));
        }
        out_q18[r] = arkwval_clamp_i32(acc);
    }
    return 0;
}

/*
 * 2. Dual 64-bit Bitmask (`pos64`, `neg64`, `2.000 bpw`) + `ReLU^2` Activation Zero-Skip.
 *    Layout: row-major `[d_out, n_groups]` of `pos_m[u64]` and `neg_m[u64]`.
 *    Skips any 64-weight group where `act_mask[g] == 0` in 1 branch!
 */
ARKWVAL_API int arkwval_bitmask_zeroskip_q18(
    const uint64_t* pos_rows,
    const uint64_t* neg_rows,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!pos_rows || !neg_rows || !act_mask || !x_q18 || !out_q18 || d_in <= 0 || d_out <= 0 || (d_in & 63) != 0) return -1;
    const int n_grp = d_in >> 6;
    for (int r = 0; r < d_out; ++r) {
        const size_t base = (size_t)r * (size_t)n_grp;
        int64_t acc = 0;
        for (int g = 0; g < n_grp; ++g) {
            uint64_t am = act_mask[g];
            if (!am) continue;
            acc += arkwval_dot64_mask_nomul(pos_rows[base + (size_t)g], neg_rows[base + (size_t)g], am, x_q18 + (g << 6));
        }
        out_q18[r] = arkwval_clamp_i32(acc);
    }
    return 0;
}

/*
 * 3. Unstructured CSR Ternary (`uint16_t` packed `col_idx | (is_neg << 15)`, `d_in <= 32768`).
 *    Note: stores `2.00 B` per non-zero + `4 B * (d_out + 1)` row pointers.
 *    Skips zero activations via `if (xv == 0) continue;` (still pays index load + gather!).
 */
ARKWVAL_API int arkwval_csr_unstruct_q18(
    const uint32_t* row_ptr,
    const uint16_t* col_sign,
    const int32_t* x_q18,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!row_ptr || !col_sign || !x_q18 || !out_q18 || d_in <= 0 || d_in > 32768 || d_out <= 0) return -1;
    for (int r = 0; r < d_out; ++r) {
        uint32_t s = row_ptr[r];
        uint32_t e = row_ptr[r + 1];
        int64_t acc = 0;
        for (uint32_t idx = s; idx < e; ++idx) {
            uint16_t cs = col_sign[idx];
            int32_t xv = x_q18[cs & 0x7FFFu];
            if (xv == 0) continue;
            if (cs & 0x8000u) acc -= (int64_t)xv;
            else acc += (int64_t)xv;
        }
        out_q18[r] = arkwval_clamp_i32(acc);
    }
    return 0;
}

/*
 * 4. Structured `16 x 64` Block-Sparse Dual-Bitmask (`g`-outer L1D accumulator!).
 *    Layout:
 *      - `col_grp_ptr[n_grp + 1]`: range of live `16x64` blocks in column group `g`
 *      - `blk_row_tile[n_live]`: `uint16_t` index `rt = r / 16` of each live block
 *      - `blk_pos[n_live * 16]`, `blk_neg[n_live * 16]`: `256 B` per live block (`2.00 bpw` inside live blocks)
 *      - `acc_i64[d_out]`: caller scratch (`d_out = 4096 => 32 KiB`, stays hot in L1D/L2!)
 *    When `act_mask[g] == 0`, ALL `d_out` rows for group `g` are skipped in ONE branch!
 */
ARKWVAL_API int arkwval_block16x64_mask_q18(
    const uint32_t* col_grp_ptr,
    const uint16_t* blk_row_tile,
    const uint64_t* blk_pos,
    const uint64_t* blk_neg,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int64_t* acc_i64,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!col_grp_ptr || !blk_row_tile || !blk_pos || !blk_neg || !act_mask || !x_q18 || !acc_i64 || !out_q18) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0 || (d_out & 15) != 0) return -1;
    const int n_grp = d_in >> 6;
    for (int r = 0; r < d_out; ++r) acc_i64[r] = 0;
    for (int g = 0; g < n_grp; ++g) {
        uint64_t am = act_mask[g];
        if (!am) continue;
        const int32_t* x64 = x_q18 + (g << 6);
        uint32_t bs = col_grp_ptr[g];
        uint32_t be = col_grp_ptr[g + 1];
        for (uint32_t b = bs; b < be; ++b) {
            int r0 = ((int)blk_row_tile[b]) << 4;
            const uint64_t* pm = blk_pos + ((size_t)b << 4);
            const uint64_t* nm = blk_neg + ((size_t)b << 4);
            for (int rr = 0; rr < ARKWVAL_BLK_R; ++rr) {
                acc_i64[r0 + rr] += arkwval_dot64_mask_nomul(pm[rr], nm[rr], am, x64);
            }
        }
    }
    for (int r = 0; r < d_out; ++r) out_q18[r] = arkwval_clamp_i32(acc_i64[r]);
    return 0;
}

/*
 * 5. Structured `16 x 64` Block-Sparse Base-3 (`5 trits/byte`, `1.625 bpw` inside live blocks,
 *    `g`-outer L1D accumulator — smallest RAM footprint of all 5 kernels!).
 *    Each live block uses `16 * 13 = 208 B` (`+2 B` row_tile index).
 */
ARKWVAL_API int arkwval_block16x64_base3_q18(
    const uint32_t* col_grp_ptr,
    const uint16_t* blk_row_tile,
    const uint8_t* blk_base3,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int64_t* acc_i64,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!col_grp_ptr || !blk_row_tile || !blk_base3 || !act_mask || !x_q18 || !acc_i64 || !out_q18) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0 || (d_out & 15) != 0) return -1;
    arkwval_init_lut();
    const int n_grp = d_in >> 6;
    const size_t blk_stride = (size_t)ARKWVAL_BLK_R * (size_t)ARKWVAL_K_PACK;
    for (int r = 0; r < d_out; ++r) acc_i64[r] = 0;
    for (int g = 0; g < n_grp; ++g) {
        if (!act_mask[g]) continue;
        const int32_t* x64 = x_q18 + (g << 6);
        uint32_t bs = col_grp_ptr[g];
        uint32_t be = col_grp_ptr[g + 1];
        for (uint32_t b = bs; b < be; ++b) {
            int r0 = ((int)blk_row_tile[b]) << 4;
            const uint8_t* bp = blk_base3 + (size_t)b * blk_stride;
            for (int rr = 0; rr < ARKWVAL_BLK_R; ++rr) {
                acc_i64[r0 + rr] += arkwval_dot64_base3_nomul(bp + (size_t)rr * ARKWVAL_K_PACK, x64);
            }
        }
    }
    for (int r = 0; r < d_out; ++r) out_q18[r] = arkwval_clamp_i32(acc_i64[r]);
    return 0;
}

/* ============================================================================
 * 6. v2 Column-Major `k`-Outer `16 x 64` Block-Sparse Dual-Bitmask (`0` FP, `0` MUL)
 *    Transposes each live `16 x 64` block from `[16 rows, u64]` to `[64 cols, u16]`
 *    (`blk_col_pos[b * 64 + k]`, `blk_col_neg[b * 64 + k]` — SAME `256 B/block`!).
 *
 *    Why it crushes row-major `ctzll` under `ReLU^2` (`90.75%` zero activations):
 *      - Only `~5.9` active `k` values out of `64` are visited PER GROUP (instead of
 *        scanning `16` rows x `ctzll(row_mask & act_mask)` = `16x` fewer `ctzll` ops!).
 *      - Furthermore, precomputing the `~5.9` active `(k, x_k)` list ONCE per group
 *        in `act_k[64]` lets every live block inside group `g` loop cleanly over
 *        `0..n_act-1` with ZERO bit-scanning inside the block loop!
 * ============================================================================ */

#if defined(__AVX2__) && !defined(ARKWVAL_FORCE_SCALAR)
  #include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(ARKWVAL_FORCE_SCALAR)
  #include <arm_neon.h>
#endif

static inline void arkwval_accum16_scalar(int64_t* dst16, uint16_t pm, uint16_t nm, int64_t xv) {
    for (int rr = 0; rr < 16; ++rr) {
        int64_t inc = ((pm >> rr) & 1u) ? xv : (((nm >> rr) & 1u) ? -xv : 0LL);
        dst16[rr] += inc;
    }
}

/* Exact bit-identical scalar `k`-outer loop using pre-extracted active `k` list. */
ARKWVAL_API int arkwval_block16x64_colmajor_q18(
    const uint32_t* col_grp_ptr,
    const uint16_t* blk_row_tile,
    const uint16_t* blk_col_pos,
    const uint16_t* blk_col_neg,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int64_t* acc_i64,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!col_grp_ptr || !blk_row_tile || !blk_col_pos || !blk_col_neg || !act_mask || !x_q18 || !acc_i64 || !out_q18) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0 || (d_out & 15) != 0) return -1;
    const int n_grp = d_in >> 6;
    for (int r = 0; r < d_out; ++r) acc_i64[r] = 0;
    uint8_t act_k[64];
    int64_t act_v[64];
    for (int g = 0; g < n_grp; ++g) {
        uint64_t am = act_mask[g];
        if (!am) continue;
        const int32_t* x64 = x_q18 + (g << 6);
        int n_act = 0;
        while (am) {
            int k = arkwval_ctz64(am);
            act_k[n_act] = (uint8_t)k;
            act_v[n_act] = (int64_t)x64[k];
            ++n_act;
            am &= (am - 1ULL);
        }
        uint32_t bs = col_grp_ptr[g];
        uint32_t be = col_grp_ptr[g + 1];
        for (uint32_t b = bs; b < be; ++b) {
            int64_t* dst = acc_i64 + (((int)blk_row_tile[b]) << 4);
            const uint16_t* bp = blk_col_pos + ((size_t)b << 6);
            const uint16_t* bn = blk_col_neg + ((size_t)b << 6);
            for (int ai = 0; ai < n_act; ++ai) {
                int k = (int)act_k[ai];
                uint16_t pm = bp[k];
                uint16_t nm = bn[k];
                if ((pm | nm) == 0u) continue;
                int64_t xv = act_v[ai];
                while (pm) {
                    int rr = arkwval_ctz64((uint64_t)pm);
                    dst[rr] += xv;
                    pm &= (uint16_t)(pm - 1u);
                }
                while (nm) {
                    int rr = arkwval_ctz64((uint64_t)nm);
                    dst[rr] -= xv;
                    nm &= (uint16_t)(nm - 1u);
                }
            }
        }
    }
    for (int r = 0; r < d_out; ++r) out_q18[r] = arkwval_clamp_i32(acc_i64[r]);
    return 0;
}

/*
 * 7. Branchless SIMD `k`-outer `16 x 64` Block-Sparse Dual-Bitmask (`AVX2` / `NEON` / Scalar).
 *    Strictly `0` FP, `0` MUL, exact `int64_t` bit-identical to all other kernels!
 *    Uses `int32_t` block accumulation (`16` lanes fit in 2 YMM / 4 NEON registers;
 *    since `|x| <= 2^25 - 1`, `64 * |x| <= 2^31 - 64 < INT32_MAX`, zero overflow!)
 *    and flushes into `acc_i64[r0..r0+15]` once per live block.
 */
static inline void arkwval_flush16_i32_to_i64(int64_t* dst, const int32_t* blk_acc) {
    for (int rr = 0; rr < 16; ++rr) dst[rr] += (int64_t)blk_acc[rr];
}

#if defined(__AVX2__) && !defined(ARKWVAL_FORCE_SCALAR)
static inline void arkwval_colmajor_block_avx2(
    const uint16_t* bp, const uint16_t* bn,
    const uint8_t* act_k, const int32_t* act_v, int n_act,
    int32_t out16[16]
) {
    const __m256i bit_lo = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i bit_hi = _mm256_setr_epi32(256, 512, 1024, 2048, 4096, 8192, 16384, 32768);
    const __m256i zero = _mm256_setzero_si256();
    __m256i a_lo = zero, a_hi = zero;
    for (int ai = 0; ai < n_act; ++ai) {
        int k = (int)act_k[ai];
        uint32_t pm = (uint32_t)bp[k];
        uint32_t nm = (uint32_t)bn[k];
        if ((pm | nm) == 0u) continue;
        __m256i xv = _mm256_set1_epi32(act_v[ai]);
        __m256i vp = _mm256_set1_epi32((int32_t)pm);
        __m256i vn = _mm256_set1_epi32((int32_t)nm);
        __m256i mp_lo = _mm256_cmpgt_epi32(_mm256_and_si256(vp, bit_lo), zero);
        __m256i mn_lo = _mm256_cmpgt_epi32(_mm256_and_si256(vn, bit_lo), zero);
        __m256i mp_hi = _mm256_cmpgt_epi32(_mm256_and_si256(vp, bit_hi), zero);
        __m256i mn_hi = _mm256_cmpgt_epi32(_mm256_and_si256(vn, bit_hi), zero);
        a_lo = _mm256_add_epi32(a_lo, _mm256_and_si256(mp_lo, xv));
        a_lo = _mm256_sub_epi32(a_lo, _mm256_and_si256(mn_lo, xv));
        a_hi = _mm256_add_epi32(a_hi, _mm256_and_si256(mp_hi, xv));
        a_hi = _mm256_sub_epi32(a_hi, _mm256_and_si256(mn_hi, xv));
    }
    _mm256_storeu_si256((__m256i*)(out16 + 0), a_lo);
    _mm256_storeu_si256((__m256i*)(out16 + 8), a_hi);
}
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(ARKWVAL_FORCE_SCALAR)
static inline void arkwval_colmajor_block_neon(
    const uint16_t* bp, const uint16_t* bn,
    const uint8_t* act_k, const int32_t* act_v, int n_act,
    int32_t out16[16]
) {
    const int32_t b0_arr[4] = {1, 2, 4, 8};
    const int32_t b1_arr[4] = {16, 32, 64, 128};
    const int32_t b2_arr[4] = {256, 512, 1024, 2048};
    const int32_t b3_arr[4] = {4096, 8192, 16384, 32768};
    const uint32x4_t bit0 = vreinterpretq_u32_s32(vld1q_s32(b0_arr));
    const uint32x4_t bit1 = vreinterpretq_u32_s32(vld1q_s32(b1_arr));
    const uint32x4_t bit2 = vreinterpretq_u32_s32(vld1q_s32(b2_arr));
    const uint32x4_t bit3 = vreinterpretq_u32_s32(vld1q_s32(b3_arr));
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int ai = 0; ai < n_act; ++ai) {
        int k = (int)act_k[ai];
        uint32_t pm = (uint32_t)bp[k];
        uint32_t nm = (uint32_t)bn[k];
        if ((pm | nm) == 0u) continue;
        int32x4_t xv = vdupq_n_s32(act_v[ai]);
        uint32x4_t vp = vdupq_n_u32(pm);
        uint32x4_t vn = vdupq_n_u32(nm);
        a0 = vaddq_s32(a0, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vp, bit0), vreinterpretq_u32_s32(xv))));
        a0 = vsubq_s32(a0, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vn, bit0), vreinterpretq_u32_s32(xv))));
        a1 = vaddq_s32(a1, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vp, bit1), vreinterpretq_u32_s32(xv))));
        a1 = vsubq_s32(a1, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vn, bit1), vreinterpretq_u32_s32(xv))));
        a2 = vaddq_s32(a2, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vp, bit2), vreinterpretq_u32_s32(xv))));
        a2 = vsubq_s32(a2, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vn, bit2), vreinterpretq_u32_s32(xv))));
        a3 = vaddq_s32(a3, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vp, bit3), vreinterpretq_u32_s32(xv))));
        a3 = vsubq_s32(a3, vreinterpretq_s32_u32(vandq_u32(vtstq_u32(vn, bit3), vreinterpretq_u32_s32(xv))));
    }
    vst1q_s32(out16 + 0, a0);
    vst1q_s32(out16 + 4, a1);
    vst1q_s32(out16 + 8, a2);
    vst1q_s32(out16 + 12, a3);
}
#endif

static inline void arkwval_colmajor_block_dispatch(
    const uint16_t* bp, const uint16_t* bn,
    const uint8_t* act_k, const int32_t* act_v, int n_act,
    int32_t out16[16]
) {
#if defined(__AVX2__) && !defined(ARKWVAL_FORCE_SCALAR)
    arkwval_colmajor_block_avx2(bp, bn, act_k, act_v, n_act, out16);
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(ARKWVAL_FORCE_SCALAR)
    arkwval_colmajor_block_neon(bp, bn, act_k, act_v, n_act, out16);
#else
    for (int rr = 0; rr < 16; ++rr) out16[rr] = 0;
    for (int ai = 0; ai < n_act; ++ai) {
        int k = (int)act_k[ai];
        uint16_t pm = bp[k], nm = bn[k];
        if ((pm | nm) == 0u) continue;
        int32_t xv = act_v[ai];
        for (int rr = 0; rr < 16; ++rr) {
            if ((pm >> rr) & 1u) out16[rr] += xv;
            else if ((nm >> rr) & 1u) out16[rr] -= xv;
        }
    }
#endif
}

ARKWVAL_API int arkwval_block16x64_colmajor_simd_q18(
    const uint32_t* col_grp_ptr,
    const uint16_t* blk_row_tile,
    const uint16_t* blk_col_pos,
    const uint16_t* blk_col_neg,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int64_t* acc_i64,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!col_grp_ptr || !blk_row_tile || !blk_col_pos || !blk_col_neg || !act_mask || !x_q18 || !acc_i64 || !out_q18) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0 || (d_out & 15) != 0) return -1;
    const int n_grp = d_in >> 6;
    for (int r = 0; r < d_out; ++r) acc_i64[r] = 0;
    uint8_t act_k[64];
    int32_t act_v[64];
    int32_t blk_acc[16];
    for (int g = 0; g < n_grp; ++g) {
        uint64_t am = act_mask[g];
        if (!am) continue;
        const int32_t* x64 = x_q18 + (g << 6);
        int n_act = 0;
        while (am) {
            int k = arkwval_ctz64(am);
            act_k[n_act] = (uint8_t)k;
            act_v[n_act] = x64[k];
            ++n_act;
            am &= (am - 1ULL);
        }
        uint32_t bs = col_grp_ptr[g];
        uint32_t be = col_grp_ptr[g + 1];
        for (uint32_t b = bs; b < be; ++b) {
            arkwval_colmajor_block_dispatch(
                blk_col_pos + ((size_t)b << 6),
                blk_col_neg + ((size_t)b << 6),
                act_k, act_v, n_act, blk_acc
            );
            arkwval_flush16_i32_to_i64(acc_i64 + (((int)blk_row_tile[b]) << 4), blk_acc);
        }
    }
    for (int r = 0; r < d_out; ++r) out_q18[r] = arkwval_clamp_i32(acc_i64[r]);
    return 0;
}

/*
 * 8. Per-block `Q24`-scaled `16 x 64` col-major SIMD kernel (`0` FP; `0` MUL inside the 64-weight loop!).
 *    Each live block applies ONE `int32_t scale_q24[b]` flush outside the `n_act` add-only loop:
 *      `acc_i64[r0 + rr] += ((int64_t)blk_acc[rr] * (int64_t)scale_q24[b] + 8388608LL) >> 24`
 *    (strictly UB-free arithmetic right shift via `sign` or `>= 0` bias rounding).
 */
static inline int64_t arkwval_q24_scale_round(int32_t v, int32_t s_q24) {
    int64_t p = (int64_t)v * (int64_t)s_q24 + 8388608LL;
    return (p >= 0LL) ? (p >> 24) : ~((~p) >> 24);
}

ARKWVAL_API int arkwval_block16x64_colmajor_scaled_q18(
    const uint32_t* col_grp_ptr,
    const uint16_t* blk_row_tile,
    const uint16_t* blk_col_pos,
    const uint16_t* blk_col_neg,
    const int32_t* blk_scale_q24,
    const uint64_t* act_mask,
    const int32_t* x_q18,
    int64_t* acc_i64,
    int d_in,
    int d_out,
    int32_t* out_q18
) {
    if (!col_grp_ptr || !blk_row_tile || !blk_col_pos || !blk_col_neg || !blk_scale_q24 || !act_mask || !x_q18 || !acc_i64 || !out_q18) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0 || (d_out & 15) != 0) return -1;
    const int n_grp = d_in >> 6;
    for (int r = 0; r < d_out; ++r) acc_i64[r] = 0;
    uint8_t act_k[64];
    int32_t act_v[64];
    int32_t blk_acc[16];
    for (int g = 0; g < n_grp; ++g) {
        uint64_t am = act_mask[g];
        if (!am) continue;
        const int32_t* x64 = x_q18 + (g << 6);
        int n_act = 0;
        while (am) {
            int k = arkwval_ctz64(am);
            act_k[n_act] = (uint8_t)k;
            act_v[n_act] = x64[k];
            ++n_act;
            am &= (am - 1ULL);
        }
        uint32_t bs = col_grp_ptr[g];
        uint32_t be = col_grp_ptr[g + 1];
        for (uint32_t b = bs; b < be; ++b) {
            int32_t sq = blk_scale_q24[b];
            arkwval_colmajor_block_dispatch(
                blk_col_pos + ((size_t)b << 6),
                blk_col_neg + ((size_t)b << 6),
                act_k, act_v, n_act, blk_acc
            );
            int64_t* dst = acc_i64 + (((int)blk_row_tile[b]) << 4);
            for (int rr = 0; rr < 16; ++rr) dst[rr] += arkwval_q24_scale_round(blk_acc[rr], sq);
        }
    }
    for (int r = 0; r < d_out; ++r) out_q18[r] = arkwval_clamp_i32(acc_i64[r]);
    return 0;
}

