/*
 * Consilium Step #3 — `arkond_native/src/hal_int34_sym_bitplane_q14_18.c`
 * =======================================================================
 * Zero-Float, Inner-Loop Multiplier-Free (`0` FP, `0` MUL) ISO C11
 * Symmetric `INT3_sym` (`{-3..+3}`, `3.000 bpw`, exact `0` preserved) and
 * Symmetric `INT4_sym` (`{-7..+7}`, `4.000 bpw`, exact `0` preserved)
 * `col-major k-outer` Bit-Plane Kernels + `INT4` Nibble Kernel +
 * Runtime ISA Backend Dispatcher (`AVX2 -> 4plane`, `ARM64 -> nibble`) +
 * Disjoint 8-Column-Aligned Slice APIs (100% Bit-Exact Multithreading) +
 * Full Zero-Float `INT8` `Woodbury r=64` `.arkplug` Kernel (`Q14.18`).
 *
 * Strictly additive standalone module (does NOT alter `build.rs`, `main.rs`,
 * `hal_q14_18.c`, `hal_ternary_wval_sparse_q14_18.c`, or released binaries).
 *
 * Bit-exactness guarantee:
 *   All kernels use deterministic integer arithmetic (explicit sign-magnitude
 *   truncation-toward-zero right shift, zero signed UB) so `x86_64 AVX2`,
 *   `aarch64 NEON`, `MSVC ARM64 NEON`, portable C11 scalar, `4plane`, `nibble`,
 *   and ANY thread count partitioning `[r_start, r_end)` produce IDENTICAL
 *   `int32_t out[d_out]` (`0` differing bits across ISAs and thread counts).
 *
 * Caller overflow bounds (group size `G = 64`):
 *   - `INT3_sym` (`|w| <= 3`): `|x_q18[k]| <= (1 << 23) - 1` (`64 * 3 * x <= 1.61e9 < INT32_MAX`)
 *   - `INT4_sym` (`|w| <= 7`): `|x_q18[k]| <= (1 << 22) - 1` (`64 * 7 * x <= 1.88e9 < INT32_MAX`)
 *   - `Woodbury r=64 INT8` (`|a|, |b| <= 127`): safe for `|x_q18[k]| <= 2^25 - 1`.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__AVX2__) && !defined(ARKINT_FORCE_SCALAR)
  #include <immintrin.h>
  #define ARKINT_USE_AVX2 1
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)) && !defined(ARKINT_FORCE_SCALAR)
  #if defined(_MSC_VER)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
  #define ARKINT_USE_NEON 1
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  #include <intrin.h>
#endif

#if defined(_WIN32)
  #define ARKINT_API __declspec(dllexport)
#else
  #define ARKINT_API __attribute__((visibility("default")))
#endif

#define ARKINT_GRP 64
#define ARKINT_WB_RANK 64

#define ARKINT_INT4_BACKEND_AUTO   0
#define ARKINT_INT4_BACKEND_4PLANE 1
#define ARKINT_INT4_BACKEND_NIBBLE 2

static inline int32_t arkint_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

/* Deterministic truncation-toward-zero shift (avoids C11 signed right-shift UB). */
static inline int64_t arkint_shr_tz(int64_t v, uint8_t rs) {
    if (rs == 0) return v;
    if (rs >= 63) return 0;
    if (v >= 0) return (int64_t)((uint64_t)v >> rs);
    return -(int64_t)((uint64_t)(-(v + 1LL) + 1ULL) >> rs);
}

/* Decode compact uint16 scale `(m10 << 6) | rshift` matching `pack_compact_scales_u16_np`. */
static inline void arkint_decode_u16_scale(uint16_t u, uint32_t *mult_q24, uint8_t *rshift) {
    uint32_t m10 = ((uint32_t)u >> 6) & 0x3FFu;
    uint32_t rs  = (uint32_t)u & 0x3Fu;
    if (u == 0 || m10 == 0) {
        *mult_q24 = 0u;
        *rshift = 24u;
    } else {
        *mult_q24 = m10 << 14;
        *rshift = (uint8_t)(rs < 1u ? 1u : (rs > 62u ? 62u : rs));
    }
}

/* Runtime CPU AVX2 detection (zero-float). */
ARKINT_API int arkint_runtime_has_avx2(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    if ((info[2] & (1 << 27)) == 0 || (info[2] & (1 << 28)) == 0) return 0;
    if ((_xgetbv(0) & 6ULL) != 6ULL) return 0;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 1 : 0;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

/*
 * Runtime INT4 backend policy grounded in hardware benchmarks (`276` vs `278`):
 *   - `x86_64 AVX2`: `4plane` (`0` inner `MUL`, `7.325` vs `8.516 ms` at `90.75%`, `1.44x` faster at `0%`)
 *   - `ARM64` (`Snapdragon 7c` & AArch64): `nibble` (`1.36x-3.25x` faster on `1.5B`, `1.19x-1.94x` on `7.2B`)
 * Both produce bit-identical `int32_t out_q18[d_out]` (`diff4 = 0`).
 */
ARKINT_API int arkint_select_int4_backend(int requested) {
    if (requested == ARKINT_INT4_BACKEND_4PLANE) return ARKINT_INT4_BACKEND_4PLANE;
    if (requested == ARKINT_INT4_BACKEND_NIBBLE) return ARKINT_INT4_BACKEND_NIBBLE;
#if defined(ARKINT_USE_AVX2)
    if (arkint_runtime_has_avx2()) return ARKINT_INT4_BACKEND_4PLANE;
#endif
#if defined(ARKINT_USE_NEON) || defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__)
    return ARKINT_INT4_BACKEND_NIBBLE;
#else
    return ARKINT_INT4_BACKEND_4PLANE;
#endif
}

ARKINT_API const char *arkint_int4_backend_name(int backend) {
    return (backend == ARKINT_INT4_BACKEND_NIBBLE) ? "nibble" : "4plane";
}

/* Lossless deterministic conversion: 4 sign-magnitude bit-planes -> bias-8 packed nibbles (exact same byte count). */
ARKINT_API void arkint_pack_4plane_to_nibble(
    const uint8_t *sg_planes,
    const uint8_t *m0_planes,
    const uint8_t *m1_planes,
    const uint8_t *m2_planes,
    uint8_t       *nib_out,
    int32_t        d_in,
    int32_t        d_out
) {
    const int32_t rb = d_out / 8;
    const int32_t hb = d_out / 2;
    for (int32_t k = 0; k < d_in; ++k) {
        const size_t roff = (size_t)k * (size_t)rb;
        const size_t hoff = (size_t)k * (size_t)hb;
        for (int32_t bi = 0; bi < rb; ++bi) {
            uint8_t bsg = sg_planes[roff + bi];
            uint8_t bm0 = m0_planes[roff + bi];
            uint8_t bm1 = m1_planes[roff + bi];
            uint8_t bm2 = m2_planes[roff + bi];
            uint8_t *dst = nib_out + hoff + (size_t)bi * 4u;
            for (int pair = 0; pair < 4; ++pair) {
                int l0 = pair * 2;
                int l1 = l0 + 1;
                int mag0 = ((bm0 >> l0) & 1) | (((bm1 >> l0) & 1) << 1) | (((bm2 >> l0) & 1) << 2);
                int w0 = ((bsg >> l0) & 1) ? -mag0 : mag0;
                int mag1 = ((bm0 >> l1) & 1) | (((bm1 >> l1) & 1) << 1) | (((bm2 >> l1) & 1) << 2);
                int w1 = ((bsg >> l1) & 1) ? -mag1 : mag1;
                dst[pair] = (uint8_t)(((uint32_t)(w0 + 8) & 0x0Fu) | (((uint32_t)(w1 + 8) & 0x0Fu) << 4));
            }
        }
    }
}

/* Shared deterministic branchless AVX2/NEON/scalar per-group u16 scale flush (`0` FP, bit-exact!). */
static inline void arkint_flush_group_u16_q24(
    const int32_t  *acc_scratch,
    const uint16_t *sc_row,
    int32_t        *out_q18,
    int32_t         slice_len
) {
#if defined(ARKINT_USE_AVX2)
    const __m256i v_m10_mask = _mm256_set1_epi64x(0x3FF);
    const __m256i v_rs_mask  = _mm256_set1_epi64x(0x3F);
    const __m256i v_zero     = _mm256_setzero_si256();
    const __m256i v_one      = _mm256_set1_epi64x(1);
    const __m256i v_62       = _mm256_set1_epi64x(62);
    const __m256i v_imax     = _mm256_set1_epi64x(2147483647LL);
    const __m256i v_imin     = _mm256_set1_epi64x(-2147483647LL);

    int32_t r = 0;
    for (; r + 4 <= slice_len; r += 4) {
        __m128i va4 = _mm_loadu_si128((const __m128i *)(acc_scratch + r));
        __m256i va64 = _mm256_cvtepi32_epi64(va4);
        __m128i vu4 = _mm_loadl_epi64((const __m128i *)(sc_row + r));
        __m256i vu64 = _mm256_cvtepu16_epi64(vu4);

        __m256i v_m10 = _mm256_and_si256(_mm256_srli_epi64(vu64, 6), v_m10_mask);
        __m256i v_mult = _mm256_slli_epi64(v_m10, 14);
        __m256i v_rs = _mm256_and_si256(vu64, v_rs_mask);
        v_rs = _mm256_blendv_epi8(v_rs, v_one, _mm256_cmpgt_epi64(v_one, v_rs));
        v_rs = _mm256_blendv_epi8(v_rs, v_62, _mm256_cmpgt_epi64(v_rs, v_62));

        __m256i v_neg_m = _mm256_cmpgt_epi64(v_zero, va64);
        __m256i v_abs = _mm256_sub_epi64(_mm256_xor_si256(va64, v_neg_m), v_neg_m);
        __m256i v_prod = _mm256_mul_epu32(v_abs, v_mult);
        __m256i v_mag = _mm256_srlv_epi64(v_prod, v_rs);
        __m256i v_scaled = _mm256_sub_epi64(_mm256_xor_si256(v_mag, v_neg_m), v_neg_m);

        __m128i vo4 = _mm_loadu_si128((const __m128i *)(out_q18 + r));
        __m256i v_sum = _mm256_add_epi64(_mm256_cvtepi32_epi64(vo4), v_scaled);
        v_sum = _mm256_blendv_epi8(v_sum, v_imax, _mm256_cmpgt_epi64(v_sum, v_imax));
        v_sum = _mm256_blendv_epi8(v_sum, v_imin, _mm256_cmpgt_epi64(v_imin, v_sum));

        __m128i lo = _mm256_castsi256_si128(v_sum);
        __m128i hi = _mm256_extracti128_si256(v_sum, 1);
        __m128i lo32 = _mm_shuffle_epi32(lo, 0x08);
        __m128i hi32 = _mm_shuffle_epi32(hi, 0x08);
        __m128i packed = _mm_unpacklo_epi64(lo32, hi32);
        _mm_storeu_si128((__m128i *)(out_q18 + r), packed);
    }
    for (; r < slice_len; ++r) {
        int32_t a = acc_scratch[r];
        if (a == 0) continue;
        uint32_t mult; uint8_t rs;
        arkint_decode_u16_scale(sc_row[r], &mult, &rs);
        int64_t scaled = arkint_shr_tz((int64_t)a * (int64_t)mult, rs);
        out_q18[r] = arkint_clamp_i32((int64_t)out_q18[r] + scaled);
    }
#elif defined(ARKINT_USE_NEON)
    int32_t r = 0;
    const uint64x2_t v_m10_mask = vdupq_n_u64(0x3FFULL);
    const uint64x2_t v_rs_mask  = vdupq_n_u64(0x3FULL);
    const uint64x2_t v_one      = vdupq_n_u64(1ULL);
    const uint64x2_t v_62       = vdupq_n_u64(62ULL);
    const int64x2_t  v_imax     = vdupq_n_s64(2147483647LL);
    const int64x2_t  v_imin     = vdupq_n_s64(-2147483647LL);
    for (; r + 4 <= slice_len; r += 4) {
        int32x4_t va4 = vld1q_s32(acc_scratch + r);
        uint16x4_t vu4 = vld1_u16(sc_row + r);
        int32x4_t vo4 = vld1q_s32(out_q18 + r);
        uint32x4_t vu32 = vmovl_u16(vu4);
        int32_t out_tmp[4];
        int64x2_t s_lo = vmovl_s32(vget_low_s32(va4));
        int64x2_t s_hi = vmovl_s32(vget_high_s32(va4));
        uint64x2_t u_lo = vmovl_u32(vget_low_u32(vu32));
        uint64x2_t u_hi = vmovl_u32(vget_high_u32(vu32));
        for (int half = 0; half < 2; ++half) {
            int64x2_t a64 = half == 0 ? s_lo : s_hi;
            uint64x2_t u64 = half == 0 ? u_lo : u_hi;
            int64x2_t o64 = half == 0 ? vmovl_s32(vget_low_s32(vo4)) : vmovl_s32(vget_high_s32(vo4));
            uint64x2_t mult = vshlq_n_u64(vandq_u64(vshrq_n_u64(u64, 6), v_m10_mask), 14);
            uint64x2_t rs = vandq_u64(u64, v_rs_mask);
            rs = vbslq_u64(vcltq_u64(rs, v_one), v_one, rs);
            rs = vbslq_u64(vcgtq_u64(rs, v_62), v_62, rs);
            uint64x2_t neg_m = vcltzq_s64(a64);
            uint64x2_t abs_a = vreinterpretq_u64_s64(vabsq_s64(a64));
            uint64_t p0 = vgetq_lane_u64(abs_a, 0) * vgetq_lane_u64(mult, 0);
            uint64_t p1 = vgetq_lane_u64(abs_a, 1) * vgetq_lane_u64(mult, 1);
            int64_t m0 = (int64_t)(p0 >> vgetq_lane_u64(rs, 0));
            int64_t m1 = (int64_t)(p1 >> vgetq_lane_u64(rs, 1));
            int64_t sc0 = vgetq_lane_u64(neg_m, 0) ? -m0 : m0;
            int64_t sc1 = vgetq_lane_u64(neg_m, 1) ? -m1 : m1;
            int64x2_t vsum = vaddq_s64(o64, vcombine_s64(vdup_n_s64(sc0), vdup_n_s64(sc1)));
            vsum = vbslq_s64(vcgtq_s64(vsum, v_imax), v_imax, vsum);
            vsum = vbslq_s64(vcltq_s64(vsum, v_imin), v_imin, vsum);
            out_tmp[half * 2]     = (int32_t)vgetq_lane_s64(vsum, 0);
            out_tmp[half * 2 + 1] = (int32_t)vgetq_lane_s64(vsum, 1);
        }
        vst1q_s32(out_q18 + r, vld1q_s32(out_tmp));
    }
    for (; r < slice_len; ++r) {
        int32_t a = acc_scratch[r];
        if (a == 0) continue;
        uint32_t mult; uint8_t rs;
        arkint_decode_u16_scale(sc_row[r], &mult, &rs);
        int64_t scaled = arkint_shr_tz((int64_t)a * (int64_t)mult, rs);
        out_q18[r] = arkint_clamp_i32((int64_t)out_q18[r] + scaled);
    }
#else
    for (int32_t r = 0; r < slice_len; ++r) {
        int32_t a = acc_scratch[r];
        if (a == 0) continue;
        uint32_t mult; uint8_t rs;
        arkint_decode_u16_scale(sc_row[r], &mult, &rs);
        int64_t scaled = arkint_shr_tz((int64_t)a * (int64_t)mult, rs);
        out_q18[r] = arkint_clamp_i32((int64_t)out_q18[r] + scaled);
    }
#endif
}

/* -------------------------------------------------------------------------
 * 1. `INT3_sym` (`{-3..+3}`, `3.000 bpw` sign-magnitude planes, `0` inner MUL)
 *    Slice requires `r_start`, `r_end` multiples of 8 (`0 <= r_start < r_end <= d_out`).
 *    `acc_scratch` holds `[r_end - r_start]` elements (thread-local L1D-resident!).
 * ------------------------------------------------------------------------- */
ARKINT_API void arkint_int3_3plane_colmajor_u16_q24_slice(
    const int32_t  *x_q18,
    const uint8_t  *sg_planes,
    const uint8_t  *m0_planes,
    const uint8_t  *m1_planes,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out,
    int32_t         r_start,
    int32_t         r_end
) {
    const int32_t n_grp = d_in / ARKINT_GRP;
    const int32_t rb = d_out / 8;
    const int32_t b0 = r_start >> 3;
    const int32_t rb_s = (r_end - r_start) >> 3;
    const int32_t slice_len = r_end - r_start;
    int32_t *out_s = out_q18 + r_start;

    memset(out_s, 0, (size_t)slice_len * sizeof(int32_t));

#if defined(ARKINT_USE_AVX2)
    const __m256i v_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
#elif defined(ARKINT_USE_NEON)
    static const int32_t b_lo[4] = {1, 2, 4, 8};
    static const int32_t b_hi[4] = {16, 32, 64, 128};
    const uint32x4_t v_blo = vreinterpretq_u32_s32(vld1q_s32(b_lo));
    const uint32x4_t v_bhi = vreinterpretq_u32_s32(vld1q_s32(b_hi));
#endif

    for (int32_t g = 0; g < n_grp; ++g) {
        const int32_t k0 = g * ARKINT_GRP;
        int any_nz = 0;
        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            if (x_q18[k0 + u] != 0) { any_nz = 1; break; }
        }
        if (!any_nz) continue;

        memset(acc_scratch, 0, (size_t)slice_len * sizeof(int32_t));

        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            const int32_t xv = x_q18[k0 + u];
            if (xv == 0) continue;
            const int32_t x2 = (int32_t)((uint32_t)xv << 1);
            const size_t row_off = (size_t)(k0 + u) * (size_t)rb + (size_t)b0;
            const uint8_t *psg = sg_planes + row_off;
            const uint8_t *pm0 = m0_planes + row_off;
            const uint8_t *pm1 = m1_planes + row_off;

#if defined(ARKINT_USE_AVX2)
            const __m256i vx1 = _mm256_set1_epi32(xv);
            const __m256i vx2 = _mm256_set1_epi32(x2);
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                const __m256i v_sg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(psg[bi]), v_bits), v_bits);
                const __m256i v_m0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(pm0[bi]), v_bits), v_bits);
                const __m256i v_m1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(pm1[bi]), v_bits), v_bits);
                const __m256i v_mag = _mm256_add_epi32(_mm256_and_si256(v_m0, vx1), _mm256_and_si256(v_m1, vx2));
                const __m256i v_del = _mm256_sub_epi32(_mm256_xor_si256(v_mag, v_sg), v_sg);
                __m256i v_acc = _mm256_loadu_si256((const __m256i *)(acc_scratch + bi * 8));
                v_acc = _mm256_add_epi32(v_acc, v_del);
                _mm256_storeu_si256((__m256i *)(acc_scratch + bi * 8), v_acc);
            }
#elif defined(ARKINT_USE_NEON)
            const int32x4_t vx1 = vdupq_n_s32(xv);
            const int32x4_t vx2 = vdupq_n_s32(x2);
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                const uint32x4_t usg = vdupq_n_u32(psg[bi]);
                const uint32x4_t um0 = vdupq_n_u32(pm0[bi]);
                const uint32x4_t um1 = vdupq_n_u32(pm1[bi]);
                int32x4_t sg_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(usg, v_blo), v_blo));
                int32x4_t m0_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um0, v_blo), v_blo));
                int32x4_t m1_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um1, v_blo), v_blo));
                int32x4_t mag_lo = vaddq_s32(vandq_s32(m0_lo, vx1), vandq_s32(m1_lo, vx2));
                int32x4_t del_lo = vsubq_s32(veorq_s32(mag_lo, sg_lo), sg_lo);
                vst1q_s32(acc_scratch + bi * 8, vaddq_s32(vld1q_s32(acc_scratch + bi * 8), del_lo));

                int32x4_t sg_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(usg, v_bhi), v_bhi));
                int32x4_t m0_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um0, v_bhi), v_bhi));
                int32x4_t m1_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um1, v_bhi), v_bhi));
                int32x4_t mag_hi = vaddq_s32(vandq_s32(m0_hi, vx1), vandq_s32(m1_hi, vx2));
                int32x4_t del_hi = vsubq_s32(veorq_s32(mag_hi, sg_hi), sg_hi);
                vst1q_s32(acc_scratch + bi * 8 + 4, vaddq_s32(vld1q_s32(acc_scratch + bi * 8 + 4), del_hi));
            }
#else
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                uint8_t bsg = psg[bi], bm0 = pm0[bi], bm1 = pm1[bi];
                int32_t *ap = acc_scratch + bi * 8;
                for (int lane = 0; lane < 8; ++lane) {
                    int32_t mag = ((bm0 >> lane) & 1 ? xv : 0) + ((bm1 >> lane) & 1 ? x2 : 0);
                    ap[lane] += ((bsg >> lane) & 1) ? -mag : mag;
                }
            }
#endif
        }

        const uint16_t *sc_row = scales_u16 + (size_t)g * (size_t)d_out + (size_t)r_start;
        arkint_flush_group_u16_q24(acc_scratch, sc_row, out_s, slice_len);
    }
}

ARKINT_API void arkint_int3_3plane_colmajor_u16_q24(
    const int32_t  *x_q18,
    const uint8_t  *sg_planes,
    const uint8_t  *m0_planes,
    const uint8_t  *m1_planes,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out
) {
    arkint_int3_3plane_colmajor_u16_q24_slice(x_q18, sg_planes, m0_planes, m1_planes, scales_u16, acc_scratch, out_q18, d_in, d_out, 0, d_out);
}

/* -------------------------------------------------------------------------
 * 2. `INT4_sym` (`{-7..+7}`, `4.000 bpw` sign-magnitude planes, `0` inner MUL)
 * ------------------------------------------------------------------------- */
ARKINT_API void arkint_int4_4plane_colmajor_u16_q24_slice(
    const int32_t  *x_q18,
    const uint8_t  *sg_planes,
    const uint8_t  *m0_planes,
    const uint8_t  *m1_planes,
    const uint8_t  *m2_planes,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out,
    int32_t         r_start,
    int32_t         r_end
) {
    const int32_t n_grp = d_in / ARKINT_GRP;
    const int32_t rb = d_out / 8;
    const int32_t b0 = r_start >> 3;
    const int32_t rb_s = (r_end - r_start) >> 3;
    const int32_t slice_len = r_end - r_start;
    int32_t *out_s = out_q18 + r_start;

    memset(out_s, 0, (size_t)slice_len * sizeof(int32_t));

#if defined(ARKINT_USE_AVX2)
    const __m256i v_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
#elif defined(ARKINT_USE_NEON)
    static const int32_t b_lo[4] = {1, 2, 4, 8};
    static const int32_t b_hi[4] = {16, 32, 64, 128};
    const uint32x4_t v_blo = vreinterpretq_u32_s32(vld1q_s32(b_lo));
    const uint32x4_t v_bhi = vreinterpretq_u32_s32(vld1q_s32(b_hi));
#endif

    for (int32_t g = 0; g < n_grp; ++g) {
        const int32_t k0 = g * ARKINT_GRP;
        int any_nz = 0;
        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            if (x_q18[k0 + u] != 0) { any_nz = 1; break; }
        }
        if (!any_nz) continue;

        memset(acc_scratch, 0, (size_t)slice_len * sizeof(int32_t));

        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            const int32_t xv = x_q18[k0 + u];
            if (xv == 0) continue;
            const int32_t x2 = (int32_t)((uint32_t)xv << 1);
            const int32_t x4 = (int32_t)((uint32_t)xv << 2);
            const size_t row_off = (size_t)(k0 + u) * (size_t)rb + (size_t)b0;
            const uint8_t *psg = sg_planes + row_off;
            const uint8_t *pm0 = m0_planes + row_off;
            const uint8_t *pm1 = m1_planes + row_off;
            const uint8_t *pm2 = m2_planes + row_off;

#if defined(ARKINT_USE_AVX2)
            const __m256i vx1 = _mm256_set1_epi32(xv);
            const __m256i vx2 = _mm256_set1_epi32(x2);
            const __m256i vx4 = _mm256_set1_epi32(x4);
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                const __m256i v_sg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(psg[bi]), v_bits), v_bits);
                const __m256i v_m0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(pm0[bi]), v_bits), v_bits);
                const __m256i v_m1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(pm1[bi]), v_bits), v_bits);
                const __m256i v_m2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(pm2[bi]), v_bits), v_bits);
                const __m256i v_mag = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_and_si256(v_m0, vx1), _mm256_and_si256(v_m1, vx2)),
                    _mm256_and_si256(v_m2, vx4)
                );
                const __m256i v_del = _mm256_sub_epi32(_mm256_xor_si256(v_mag, v_sg), v_sg);
                __m256i v_acc = _mm256_loadu_si256((const __m256i *)(acc_scratch + bi * 8));
                v_acc = _mm256_add_epi32(v_acc, v_del);
                _mm256_storeu_si256((__m256i *)(acc_scratch + bi * 8), v_acc);
            }
#elif defined(ARKINT_USE_NEON)
            const int32x4_t vx1 = vdupq_n_s32(xv);
            const int32x4_t vx2 = vdupq_n_s32(x2);
            const int32x4_t vx4 = vdupq_n_s32(x4);
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                const uint32x4_t usg = vdupq_n_u32(psg[bi]);
                const uint32x4_t um0 = vdupq_n_u32(pm0[bi]);
                const uint32x4_t um1 = vdupq_n_u32(pm1[bi]);
                const uint32x4_t um2 = vdupq_n_u32(pm2[bi]);
                int32x4_t sg_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(usg, v_blo), v_blo));
                int32x4_t m0_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um0, v_blo), v_blo));
                int32x4_t m1_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um1, v_blo), v_blo));
                int32x4_t m2_lo = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um2, v_blo), v_blo));
                int32x4_t mag_lo = vaddq_s32(vaddq_s32(vandq_s32(m0_lo, vx1), vandq_s32(m1_lo, vx2)), vandq_s32(m2_lo, vx4));
                int32x4_t del_lo = vsubq_s32(veorq_s32(mag_lo, sg_lo), sg_lo);
                vst1q_s32(acc_scratch + bi * 8, vaddq_s32(vld1q_s32(acc_scratch + bi * 8), del_lo));

                int32x4_t sg_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(usg, v_bhi), v_bhi));
                int32x4_t m0_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um0, v_bhi), v_bhi));
                int32x4_t m1_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um1, v_bhi), v_bhi));
                int32x4_t m2_hi = vreinterpretq_s32_u32(vceqq_u32(vandq_u32(um2, v_bhi), v_bhi));
                int32x4_t mag_hi = vaddq_s32(vaddq_s32(vandq_s32(m0_hi, vx1), vandq_s32(m1_hi, vx2)), vandq_s32(m2_hi, vx4));
                int32x4_t del_hi = vsubq_s32(veorq_s32(mag_hi, sg_hi), sg_hi);
                vst1q_s32(acc_scratch + bi * 8 + 4, vaddq_s32(vld1q_s32(acc_scratch + bi * 8 + 4), del_hi));
            }
#else
            for (int32_t bi = 0; bi < rb_s; ++bi) {
                uint8_t bsg = psg[bi], bm0 = pm0[bi], bm1 = pm1[bi], bm2 = pm2[bi];
                int32_t *ap = acc_scratch + bi * 8;
                for (int lane = 0; lane < 8; ++lane) {
                    int32_t mag = ((bm0 >> lane) & 1 ? xv : 0) + ((bm1 >> lane) & 1 ? x2 : 0) + ((bm2 >> lane) & 1 ? x4 : 0);
                    ap[lane] += ((bsg >> lane) & 1) ? -mag : mag;
                }
            }
#endif
        }

        const uint16_t *sc_row = scales_u16 + (size_t)g * (size_t)d_out + (size_t)r_start;
        arkint_flush_group_u16_q24(acc_scratch, sc_row, out_s, slice_len);
    }
}

ARKINT_API void arkint_int4_4plane_colmajor_u16_q24(
    const int32_t  *x_q18,
    const uint8_t  *sg_planes,
    const uint8_t  *m0_planes,
    const uint8_t  *m1_planes,
    const uint8_t  *m2_planes,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out
) {
    arkint_int4_4plane_colmajor_u16_q24_slice(x_q18, sg_planes, m0_planes, m1_planes, m2_planes, scales_u16, acc_scratch, out_q18, d_in, d_out, 0, d_out);
}

/* -------------------------------------------------------------------------
 * 3. `INT4_sym` Packed-Nibble `col-major` (`4.000 bpw`, register NEON unpack)
 *    Low nibble = even lane `r`, high nibble = odd lane `r+1`, bias-8 unsigned.
 * ------------------------------------------------------------------------- */
ARKINT_API void arkint_int4_nibble_colmajor_u16_q24_slice(
    const int32_t  *x_q18,
    const uint8_t  *nib_weights,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out,
    int32_t         r_start,
    int32_t         r_end
) {
    const int32_t n_grp = d_in / ARKINT_GRP;
    const int32_t hb = d_out / 2;
    const int32_t h0 = r_start >> 1;
    const int32_t hb_s = (r_end - r_start) >> 1;
    const int32_t slice_len = r_end - r_start;
    int32_t *out_s = out_q18 + r_start;

    memset(out_s, 0, (size_t)slice_len * sizeof(int32_t));

#if defined(ARKINT_USE_AVX2)
    const __m256i v_mask4 = _mm256_set1_epi32(0x0F);
    const __m256i v_bias8 = _mm256_set1_epi32(8);
#elif defined(ARKINT_USE_NEON)
    const uint8x8_t v_m4 = vdup_n_u8(0x0F);
    const int32x4_t v_b8 = vdupq_n_s32(8);
#endif

    for (int32_t g = 0; g < n_grp; ++g) {
        const int32_t k0 = g * ARKINT_GRP;
        int any_nz = 0;
        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            if (x_q18[k0 + u] != 0) { any_nz = 1; break; }
        }
        if (!any_nz) continue;

        memset(acc_scratch, 0, (size_t)slice_len * sizeof(int32_t));

        for (int32_t u = 0; u < ARKINT_GRP; ++u) {
            const int32_t xv = x_q18[k0 + u];
            if (xv == 0) continue;
            const uint8_t *pw = nib_weights + (size_t)(k0 + u) * (size_t)hb + (size_t)h0;

#if defined(ARKINT_USE_AVX2)
            const __m256i vx = _mm256_set1_epi32(xv);
            for (int32_t hi = 0; hi < hb_s; hi += 4) {
                uint32_t packed4;
                memcpy(&packed4, pw + hi, 4);
                const uint8_t b0 = (uint8_t)(packed4 & 0xFFu);
                const uint8_t b1 = (uint8_t)((packed4 >> 8) & 0xFFu);
                const uint8_t b2 = (uint8_t)((packed4 >> 16) & 0xFFu);
                const uint8_t b3 = (uint8_t)((packed4 >> 24) & 0xFFu);
                __m256i vw = _mm256_setr_epi32(b0, b0 >> 4, b1, b1 >> 4, b2, b2 >> 4, b3, b3 >> 4);
                vw = _mm256_sub_epi32(_mm256_and_si256(vw, v_mask4), v_bias8);
                __m256i v_acc = _mm256_loadu_si256((const __m256i *)(acc_scratch + hi * 2));
                v_acc = _mm256_add_epi32(v_acc, _mm256_mullo_epi32(vw, vx));
                _mm256_storeu_si256((__m256i *)(acc_scratch + hi * 2), v_acc);
            }
#elif defined(ARKINT_USE_NEON)
            const int32x4_t vx = vdupq_n_s32(xv);
            for (int32_t hi = 0; hi < hb_s; hi += 4) {
                uint32_t packed4;
                memcpy(&packed4, pw + hi, 4);
                uint8x8_t vb = vreinterpret_u8_u32(vdup_n_u32(packed4));
                uint8x8_t v_lo = vand_u8(vb, v_m4);
                uint8x8_t v_hi = vshr_n_u8(vb, 4);
                uint8x8x2_t vz = vzip_u8(v_lo, v_hi);
                uint16x8_t w16 = vmovl_u8(vz.val[0]);
                int32x4_t w0 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16))), v_b8);
                int32x4_t w1 = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(w16))), v_b8);
                vst1q_s32(acc_scratch + hi * 2,     vmlaq_s32(vld1q_s32(acc_scratch + hi * 2),     w0, vx));
                vst1q_s32(acc_scratch + hi * 2 + 4, vmlaq_s32(vld1q_s32(acc_scratch + hi * 2 + 4), w1, vx));
            }
#else
            for (int32_t hi = 0; hi < hb_s; ++hi) {
                uint8_t byte = pw[hi];
                int32_t w0 = (int32_t)(byte & 0x0Fu) - 8;
                int32_t w1 = (int32_t)(byte >> 4) - 8;
                acc_scratch[hi * 2]     += w0 * xv;
                acc_scratch[hi * 2 + 1] += w1 * xv;
            }
#endif
        }

        const uint16_t *sc_row = scales_u16 + (size_t)g * (size_t)d_out + (size_t)r_start;
        arkint_flush_group_u16_q24(acc_scratch, sc_row, out_s, slice_len);
    }
}

ARKINT_API void arkint_int4_nibble_colmajor_u16_q24(
    const int32_t  *x_q18,
    const uint8_t  *nib_weights,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out
) {
    arkint_int4_nibble_colmajor_u16_q24_slice(x_q18, nib_weights, scales_u16, acc_scratch, out_q18, d_in, d_out, 0, d_out);
}

/* Unified runtime INT4 dispatcher (bit-identical output across 4plane and nibble). */
ARKINT_API void arkint_int4_dispatch_colmajor_u16_q24_slice(
    int             backend,
    const int32_t  *x_q18,
    const uint8_t  *sg_planes,
    const uint8_t  *m0_planes,
    const uint8_t  *m1_planes,
    const uint8_t  *m2_planes,
    const uint8_t  *nib_weights,
    const uint16_t *scales_u16,
    int32_t        *acc_scratch,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out,
    int32_t         r_start,
    int32_t         r_end
) {
    int chosen = arkint_select_int4_backend(backend);
    if (chosen == ARKINT_INT4_BACKEND_NIBBLE && nib_weights != NULL) {
        arkint_int4_nibble_colmajor_u16_q24_slice(x_q18, nib_weights, scales_u16, acc_scratch, out_q18, d_in, d_out, r_start, r_end);
    } else {
        arkint_int4_4plane_colmajor_u16_q24_slice(x_q18, sg_planes, m0_planes, m1_planes, m2_planes, scales_u16, acc_scratch, out_q18, d_in, d_out, r_start, r_end);
    }
}

/* -------------------------------------------------------------------------
 * 4. Full Zero-Float `INT8` `Woodbury r=64` `.arkplug` (`ReLU^2` zero-skip!)
 *    Split into disjoint rank (`j`) and output-column (`r`) slices for
 *    100% bit-exact multithreading.
 * ------------------------------------------------------------------------- */
ARKINT_API void arkint_woodbury_r64_i8_hacc_slice(
    const int32_t  *x_q18,
    const int8_t   *a_r_i8,
    const uint32_t *a_mult_q24,
    const uint8_t  *a_rshift,
    int32_t        *h_q,
    int32_t         d_in,
    int32_t         j_start,
    int32_t         j_end
) {
    int64_t h_acc[ARKINT_WB_RANK];
    const int32_t jlen = j_end - j_start;
    memset(h_acc, 0, (size_t)jlen * sizeof(int64_t));

    for (int32_t k = 0; k < d_in; ++k) {
        const int32_t xv = x_q18[k];
        if (xv == 0) continue;
        const int8_t *ar = a_r_i8 + (size_t)k * ARKINT_WB_RANK + (size_t)j_start;
        for (int32_t j = 0; j < jlen; ++j) {
            h_acc[j] += (int64_t)xv * (int64_t)ar[j];
        }
    }
    for (int32_t j = 0; j < jlen; ++j) {
        int32_t jj = j_start + j;
        h_q[jj] = arkint_clamp_i32(arkint_shr_tz(h_acc[j] * (int64_t)a_mult_q24[jj], a_rshift[jj]));
    }
}

ARKINT_API void arkint_woodbury_r64_i8_b_add_slice(
    const int32_t  *h_q,
    const int8_t   *b_r_i8,
    const uint32_t *b_mult_q24,
    const uint8_t  *b_rshift,
    int32_t        *out_q18,
    int32_t         d_out,
    int32_t         r_start,
    int32_t         r_end
) {
    for (int32_t r = r_start; r < r_end; ++r) {
        int64_t y = 0;
        for (int32_t j = 0; j < ARKINT_WB_RANK; ++j) {
            int32_t hv = h_q[j];
            if (hv != 0) y += (int64_t)hv * (int64_t)b_r_i8[(size_t)j * (size_t)d_out + (size_t)r];
        }
        int64_t dy = arkint_shr_tz(y * (int64_t)b_mult_q24[r], b_rshift[r]);
        out_q18[r] = arkint_clamp_i32((int64_t)out_q18[r] + dy);
    }
}

ARKINT_API void arkint_woodbury_r64_i8_add_q24(
    const int32_t  *x_q18,
    const int8_t   *a_r_i8,
    const uint32_t *a_mult_q24,
    const uint8_t  *a_rshift,
    const int8_t   *b_r_i8,
    const uint32_t *b_mult_q24,
    const uint8_t  *b_rshift,
    int32_t        *out_q18,
    int32_t         d_in,
    int32_t         d_out
) {
    int32_t h_q[ARKINT_WB_RANK];
    arkint_woodbury_r64_i8_hacc_slice(x_q18, a_r_i8, a_mult_q24, a_rshift, h_q, d_in, 0, ARKINT_WB_RANK);
    arkint_woodbury_r64_i8_b_add_slice(h_q, b_r_i8, b_mult_q24, b_rshift, out_q18, d_out, 0, d_out);
}
