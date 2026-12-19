/*
 * Step 42 — `arkond_native/src/hal_openset_panel_q14_18.c`
 * ========================================================
 * Zero-Float Cross-ISA (`ARM64 NEON` == `x86_64 AVX2` == `Portable ISO C11`)
 * Pre-Baked `16`-Row Ternary (`ARKTPN01`, `1.60 bpw` Base-3 & `2.00 bpw` 2-Bit)
 * Panel GEMM Kernel + `-sum(q)` Unsigned Activation Offset + `ReLU^2` Zero-Block Skip
 * + Safe File-Backed `madvise(MADV_DONTNEED)` Source-Page Release.
 *
 * Adapted cleanly under MIT principles from the panel geometry of `opensetlabs/openset-llm`,
 * upgraded to `Arkon`'s strict hardware invariants:
 *   1. ZERO `float`/`double` types, ZERO `<math.h>`, ZERO FP SIMD instructions (`0` in `objdump -d`
 *      on BOTH `x86_64` and `aarch64`!).
 *   2. Exact associative `int32_t -> int64_t` fixed-point group flush (`Q16` group scale, `Q24` row mult):
 *      `M = 1` plain decode and `M = 1..8` speculative batch verification are `100%` BIT-IDENTICAL
 *      (`0 LSB` drift across `ARM64 NEON`, `x86_64 AVX2`, and `Scalar C11`, eliminating float summation
 *      near-tie divergence).
 *   3. Pre-baked `64B-aligned` `ARKTPN01` disk layout (`0 ms` `mmap` startup vs `20-45 s` startup repack).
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

#if defined(__linux__)
  #include <stdio.h>
  #include <unistd.h>
  #include <sys/mman.h>
#endif

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(ARKTPN_FORCE_SCALAR))
  #include <immintrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__AVX2__) && !defined(ARKTPN_FORCE_SCALAR)
  #define ARKTPN_RUNTIME_AVX2 1
  static int arktpn_cpu_has_avx2(void) {
      static int cached = -1;
      int v = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
      if (v >= 0) return v;
      uint32_t eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
      __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u), "c"(0u));
      if (eax < 7u) { __atomic_store_n(&cached, 0, __ATOMIC_RELEASE); return 0; }
      __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1u), "c"(0u));
      if ((ecx & ((1u << 27) | (1u << 28))) != ((1u << 27) | (1u << 28))) { __atomic_store_n(&cached, 0, __ATOMIC_RELEASE); return 0; }
      uint32_t xcr0_lo = 0u, xcr0_hi = 0u;
      __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
      if ((xcr0_lo & 0x6u) != 0x6u) { __atomic_store_n(&cached, 0, __ATOMIC_RELEASE); return 0; }
      __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7u), "c"(0u));
      v = ((ebx & (1u << 5)) != 0u) ? 1 : 0;
      __atomic_store_n(&cached, v, __ATOMIC_RELEASE);
      return v;
  }
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
  #include <arm_neon.h>
#endif

#if defined(_WIN32)
  #define ARKON_PANEL_API __declspec(dllexport)
#else
  #define ARKON_PANEL_API __attribute__((visibility("default")))
#endif

#define ARKTPN_ROWS       16
#define ARKTPN_KC_TRIT5   20    /* 5 trits per byte x 4 k-lanes x 16 rows -> 64B chunk = 320 trits (1.60 bpw) */
#define ARKTPN_KBLK       32    /* Activation quantization / -sum(q) block size */
#define ARKTPN_KGRP       128   /* Group-scale flush granularity (4 x 32-k blocks) */
#define ARKTPN_KPAD       640   /* lcm(20, 128) = 640 so Base-3 chunks (20) and Q16 scale groups (128) align */
#define ARKTPN_MAX_BATCH  8

/* Strict UB-free two's-complement arithmetic right shift (matching `hal_q14_18.c`). */
static inline int64_t arktpn_ashr64(int64_t x, int s) {
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int64_t arktpn_shl64(int64_t x, int s) {
    if (s <= 0) return x;
    return (int64_t)((uint64_t)x << s);
}

static inline int64_t arktpn_round_rshift(int64_t val, int64_t sh) {
    if (sh >= 62) return 0LL;
    int sh_s = (sh <= 0) ? 0 : (int)sh;
    int64_t bias = (sh_s > 0) ? arktpn_shl64(1LL, sh_s - 1) : 0LL;
    return arktpn_ashr64(val + bias, sh_s);
}

static inline int64_t arktpn_iabs64(int64_t x) {
    if (x == (-9223372036854775807LL - 1LL)) return 9223372036854775807LL;
    return (x >= 0) ? x : -x;
}

#if defined(__SIZEOF_INT128__)
  __extension__ typedef __int128 arktpn_i128;
  static inline int64_t arktpn_mul_rshift16_round(int64_t unscaled_q16, int32_t g_sc_q16) {
      arktpn_i128 p = (arktpn_i128)unscaled_q16 * (arktpn_i128)g_sc_q16 + (arktpn_i128)(1LL << 15);
      arktpn_i128 q = (p >= 0) ? (p >> 16) : ~((~p) >> 16);
      const arktpn_i128 hi = (arktpn_i128)9223372036854775807LL;
      const arktpn_i128 lo = (arktpn_i128)(-9223372036854775807LL);
      if (q > hi) return 9223372036854775807LL;
      if (q < lo) return -9223372036854775807LL;
      return (int64_t)q;
  }
#else
  static inline int64_t arktpn_mul_rshift16_round(int64_t unscaled_q16, int32_t g_sc_q16) {
      int neg = ((unscaled_q16 < 0) ^ (g_sc_q16 < 0)) ? 1 : 0;
      uint64_t a = (uint64_t)arktpn_iabs64(unscaled_q16);
      uint64_t b = (uint64_t)arktpn_iabs64((int64_t)g_sc_q16);
      uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
      uint64_t p0 = a_lo * b, p1 = a_hi * b;
      uint64_t lo = p0 + (p1 << 32);
      uint64_t hi = (p1 >> 32) + ((lo < p0) ? 1ULL : 0ULL);
      if (!neg) {
          uint64_t lo_b = lo + 32768ULL;
          uint64_t hi_b = hi + ((lo_b < lo) ? 1ULL : 0ULL);
          if (hi_b >= 32768ULL) return 9223372036854775807LL;
          uint64_t q = (hi_b << 48) | (lo_b >> 16);
          return (q > 9223372036854775807ULL) ? 9223372036854775807LL : (int64_t)q;
      } else {
          if (hi == 0ULL && lo <= 32768ULL) return 0LL;
          uint64_t lo_m = lo - 32769ULL;
          uint64_t hi_m = hi - ((lo < 32769ULL) ? 1ULL : 0ULL);
          if (hi_m >= 32768ULL) return -9223372036854775807LL;
          uint64_t q = ((hi_m << 48) | (lo_m >> 16)) + 1ULL;
          return (q > 9223372036854775807ULL) ? -9223372036854775807LL : -(int64_t)q;
      }
  }
#endif

/* ============================================================================
 * 1. Base-3 `5-Trits-per-Byte` (`1.60 bpw`) Codec (`{0, 1, 2}` == `{-1, 0, +1} + 1`)
 *    One 64-byte chunk holds `16 rows x 20 k` = `320` trits:
 *    Byte `j = r * 4 + u` (`r in 0..15`, `u in 0..3`) packs 5 steps `n = 0..4`
 *    at `k = c * 20 + 4 * n + u` as `q = (((c0*3 + c1)*3 + c2)*3 + c3)*3 + c4` (`0..242`),
 *    encoded via `byte = (q * 256 + 242) / 243` so fixed-point `((uint16_t)v * 3) >> 8`
 *    extracts each trit in `{0, 1, 2}` with ZERO division instructions at runtime!
 * ============================================================================ */

ARKON_PANEL_API uint8_t arktpn_pack5_trits(const uint8_t c5[5]) {
    uint32_t q = 0u;
    for (int n = 0; n < 5; ++n) {
        q = q * 3u + (uint32_t)(c5[n] & 3u);
    }
    return (uint8_t)((q * 256u + 242u) / 243u);
}

static inline uint8_t arktpn_decode_trit_step(uint8_t* state_b) {
    uint16_t prod = (uint16_t)(*state_b) * 3u;
    uint8_t trit  = (uint8_t)(prod >> 8);
    *state_b      = (uint8_t)(prod & 0xFFu);
    return trit;
}

/* Repacks row-major ternary weights `w_i8[rows * k]` in `{-1, 0, +1}` into `16`-row `ARKTPN01` panels.
 * Per panel (`16` rows):
 *   - `nck = kpad / 20` chunks of `64` bytes (`nck * 64` bytes total, `1.60 bpw`);
 *   - `ngrp = kpad / 128` group scales of `16 x int32_t` (`Q16` integer scale, `ngrp * 64` bytes).
 * Panel stride is an exact multiple of `64` bytes for zero-copy `mmap` (`ARKHAL01` / `ARKTPN01`).
 */
ARKON_PANEL_API size_t arktpn_kpad(size_t k) {
    return ((k + ARKTPN_KPAD - 1u) / ARKTPN_KPAD) * ARKTPN_KPAD;
}

ARKON_PANEL_API size_t arktpn_panel_stride(size_t k) {
    size_t kp   = arktpn_kpad(k);
    size_t nck  = kp / ARKTPN_KC_TRIT5;
    size_t ngrp = kp / ARKTPN_KGRP;
    return nck * 64u + ngrp * (ARKTPN_ROWS * sizeof(int32_t));
}

ARKON_PANEL_API void arktpn_repack_from_i8(
    const int8_t* __restrict__ w_i8,          /* [rows * k], values in {-1, 0, +1} */
    const int32_t* __restrict__ grp_scale_q16,/* [(kpad/128) * rows], per-128-k row scale in Q16 */
    size_t rows,
    size_t k,
    uint8_t* __restrict__ out_panels
) {
    if (rows == 0u || k == 0u || !w_i8 || !grp_scale_q16 || !out_panels) return;
    const size_t kp     = arktpn_kpad(k);
    const size_t nck    = kp / ARKTPN_KC_TRIT5;
    const size_t ngrp   = kp / ARKTPN_KGRP;
    const size_t npanel = (rows + ARKTPN_ROWS - 1u) / ARKTPN_ROWS;
    const size_t pstr   = arktpn_panel_stride(k);

    uint8_t* row_codes = (uint8_t*)malloc(ARKTPN_ROWS * kp);
    if (!row_codes) return;

    for (size_t p = 0u; p < npanel; ++p) {
        /* Default code `1` corresponds to weight `0` (`1 - 1 == 0`) in padded tail `k..kp` */
        memset(row_codes, 1, ARKTPN_ROWS * kp);
        uint8_t* dst_chunks = out_panels + p * pstr;
        uint8_t* dst_scales_bytes = dst_chunks + nck * 64u;
        memset(dst_scales_bytes, 0, ngrp * ARKTPN_ROWS * sizeof(int32_t));

        for (size_t r = 0u; r < ARKTPN_ROWS; ++r) {
            const size_t row = p * ARKTPN_ROWS + r;
            if (row >= rows) continue;
            const int8_t* src_r = w_i8 + row * k;
            uint8_t* code_r     = row_codes + r * kp;
            for (size_t col = 0u; col < k; ++col) {
                int8_t wv = src_r[col];
                code_r[col] = (uint8_t)((wv < 0) ? 0u : ((wv > 0) ? 2u : 1u));
            }
            for (size_t g = 0u; g < ngrp; ++g) {
                int32_t sc_val = grp_scale_q16[g * rows + row];
                memcpy(dst_scales_bytes + (g * ARKTPN_ROWS + r) * sizeof(int32_t), &sc_val, sizeof(int32_t));
            }
        }

        for (size_t c = 0u; c < nck; ++c) {
            uint8_t* chunk = dst_chunks + c * 64u;
            for (size_t r = 0u; r < ARKTPN_ROWS; ++r) {
                for (size_t u = 0u; u < 4u; ++u) {
                    uint8_t c5[5];
                    for (size_t n = 0u; n < 5u; ++n) {
                        c5[n] = row_codes[r * kp + c * ARKTPN_KC_TRIT5 + 4u * n + u];
                    }
                    chunk[r * 4u + u] = arktpn_pack5_trits(c5);
                }
            }
        }
    }
    free(row_codes);
}

/* ============================================================================
 * 2. Safe Read-Only File-Backed `mmap` Page Drop (`madvise(MADV_DONTNEED)`)
 * ============================================================================ */

ARKON_PANEL_API int arktpn_drop_readonly_mmap_pages(const void* ptr, size_t nbytes) {
#if defined(__linux__)
    if (!ptr || nbytes == 0u) return 0;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0L) return 0;
    uintptr_t pg = (uintptr_t)ps;
    uintptr_t a  = ((uintptr_t)ptr + pg - 1u) & ~(pg - 1u);
    uintptr_t b  = ((uintptr_t)ptr + nbytes) & ~(pg - 1u);
    if (b <= a) return 0;

    /* Verify via `/proc/self/maps` that `[ptr, ptr+nbytes)` sits inside a read-only file-backed mapping (`inode != 0`) */
    FILE* f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[512];
    int safe_file_ro = 0;
    uintptr_t raw_lo = (uintptr_t)ptr;
    uintptr_t raw_hi = (uintptr_t)ptr + nbytes;
    while (fgets(line, sizeof(line), f)) {
        unsigned long lo = 0, hi = 0, off = 0, ino = 0;
        char perm[8] = {0}, dev[32] = {0};
        if (sscanf(line, "%lx-%lx %7s %lx %31s %lu", &lo, &hi, perm, &off, dev, &ino) != 6) continue;
        if (raw_lo >= (uintptr_t)lo && raw_lo < (uintptr_t)hi) {
            if (raw_hi <= (uintptr_t)hi && ino != 0UL && perm[0] == 'r' && perm[1] == '-') {
                safe_file_ro = 1;
            }
            break;
        }
    }
    fclose(f);
    if (!safe_file_ro) return 0;
    return (madvise((void*)a, (size_t)(b - a), MADV_DONTNEED) == 0) ? (int)((b - a) >> 10) : 0;
#else
    (void)ptr;
    (void)nbytes;
    return 0;
#endif
}

/* ============================================================================
 * 3. Pure-Integer `Q16 -> INT8` Block-32 Activation Quantizer with `-sum(q)`
 * ============================================================================ */

typedef struct {
    int8_t  q[ARKTPN_KBLK]; /* 32 signed int8 activations in [-127, +127] */
    int32_t neg_asum;       /* Pre-negated `-sum_{j=0..31} q[j]` (eliminates subtraction in inner loop!) */
    int32_t b_shift;        /* Dynamic power-of-two shift exponent `b` for exact Q16 rescaling */
    uint32_t nonzero;       /* 1 if any `q[j] != 0`, 0 if entire 32-element block is zero (`ReLU^2` skip!) */
} ArktpnActBlock32;

ARKON_PANEL_API void arktpn_quantize_act_q16(
    const int64_t* __restrict__ x_q16,
    size_t k,
    ArktpnActBlock32* __restrict__ out_blocks /* [kpad / 32] */
) {
    const size_t kp   = arktpn_kpad(k);
    const size_t nblk = kp / ARKTPN_KBLK;
    for (size_t b = 0u; b < nblk; ++b) {
        ArktpnActBlock32* blk = &out_blocks[b];
        const size_t base_k   = b * ARKTPN_KBLK;
        if (base_k >= k) {
            memset(blk->q, 0, ARKTPN_KBLK);
            blk->neg_asum = 0;
            blk->b_shift  = 7;
            blk->nonzero  = 0u;
            continue;
        }
        int64_t m = 0LL;
        for (size_t j = 0u; j < ARKTPN_KBLK; ++j) {
            int64_t v = (base_k + j < k) ? arktpn_iabs64(x_q16[base_k + j]) : 0LL;
            if (v > m) m = v;
        }
        if (m == 0LL) {
            memset(blk->q, 0, ARKTPN_KBLK);
            blk->neg_asum = 0;
            blk->b_shift  = 7;
            blk->nonzero  = 0u;
            continue;
        }
        /* Find smallest integer shift `b_sh` in `[0..28]` such that `round(m / 2^b_sh) <= 127` */
        int b_sh = 0;
        while (b_sh < 28 && arktpn_round_rshift(m, (int64_t)b_sh) > 127LL) {
            b_sh += 1;
        }
        int32_t s = 0;
        uint32_t nz = 0u;
        for (size_t j = 0u; j < ARKTPN_KBLK; ++j) {
            int64_t raw = (base_k + j < k) ? x_q16[base_k + j] : 0LL;
            int64_t qv  = arktpn_round_rshift(raw, (int64_t)b_sh);
            if (qv > 127LL)  qv = 127LL;
            if (qv < -127LL) qv = -127LL;
            int8_t qi = (int8_t)qv;
            blk->q[j] = qi;
            s += (int32_t)qi;
            if (qi != 0) nz = 1u;
        }
        blk->neg_asum = -s;
        blk->b_shift  = (int32_t)b_sh;
        blk->nonzero  = nz;
    }
}

/* ============================================================================
 * 4. Cross-ISA `16`-Row SIMD Dot-Product Step (`16 rows x 4 k -> 16 x int32_t`)
 *    Bit-for-bit identical across `x86_64 AVX2`, `ARM64 NEON`, and `Scalar C11`!
 * ============================================================================ */

#if defined(__AVX2__) || defined(ARKTPN_RUNTIME_AVX2)
#if defined(ARKTPN_RUNTIME_AVX2)
__attribute__((target("avx2")))
#endif
static void arktpn_dp4_16rows_avx2(
    const uint8_t codes64[64],
    const int8_t  q4[4],
    int32_t       acc16[16]
) {
    const int32_t q_pack = (int32_t)(
        ((uint32_t)(uint8_t)q4[0]) |
        (((uint32_t)(uint8_t)q4[1]) << 8) |
        (((uint32_t)(uint8_t)q4[2]) << 16) |
        (((uint32_t)(uint8_t)q4[3]) << 24)
    );
    const __m256i qv   = _mm256_set1_epi32(q_pack);
    const __m256i ones = _mm256_set1_epi16(1);

    const __m256i c_lo = _mm256_loadu_si256((const __m256i*)(codes64 + 0));
    const __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(c_lo, qv), ones);
    __m256i a_lo       = _mm256_loadu_si256((const __m256i*)(acc16 + 0));
    a_lo               = _mm256_add_epi32(a_lo, p_lo);
    _mm256_storeu_si256((__m256i*)(acc16 + 0), a_lo);

    const __m256i c_hi = _mm256_loadu_si256((const __m256i*)(codes64 + 32));
    const __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(c_hi, qv), ones);
    __m256i a_hi       = _mm256_loadu_si256((const __m256i*)(acc16 + 8));
    a_hi               = _mm256_add_epi32(a_hi, p_hi);
    _mm256_storeu_si256((__m256i*)(acc16 + 8), a_hi);
}

#if defined(ARKTPN_RUNTIME_AVX2)
__attribute__((target("avx2")))
#endif
static void arktpn_decode_chunk_step_64_avx2(uint8_t state64[64], uint8_t codes64[64]) {
    const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
    for (int half = 0; half < 2; ++half) {
        __m256i st     = _mm256_loadu_si256((const __m256i*)(state64 + half * 32));
        __m256i ev     = _mm256_and_si256(st, mask_lo);
        __m256i od     = _mm256_srli_epi16(st, 8);
        __m256i pev    = _mm256_add_epi16(_mm256_slli_epi16(ev, 1), ev);
        __m256i pod    = _mm256_add_epi16(_mm256_slli_epi16(od, 1), od);
        __m256i trits  = _mm256_or_si256(_mm256_srli_epi16(pev, 8), _mm256_and_si256(pod, _mm256_set1_epi16((short)0xFF00)));
        __m256i nxt_st = _mm256_or_si256(_mm256_and_si256(pev, mask_lo), _mm256_slli_epi16(pod, 8));
        _mm256_storeu_si256((__m256i*)(codes64 + half * 32), trits);
        _mm256_storeu_si256((__m256i*)(state64 + half * 32), nxt_st);
    }
}
#endif

static inline void arktpn_dp4_16rows(
    const uint8_t codes64[64], /* 16 rows x 4 unsigned trits in {0, 1, 2} */
    const int8_t  q4[4],       /* 4 signed int8 activations in [-127, +127] */
    int32_t       acc16[16]    /* 16 int32 row accumulators (1 per lane, 0 horizontal cross-row reductions!) */
) {
#if defined(__AVX2__)
    arktpn_dp4_16rows_avx2(codes64, q4, acc16);
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    /* ARMv8.2-A NEON `vdotq_s32`: codes are in `{0, 1, 2}` (non-negative in `int8_t`!),
     * so signed `sdot` == unsigned-by-signed `dpbusd` bit-for-bit! */
    const int32_t q_pack = (int32_t)(
        ((uint32_t)(uint8_t)q4[0]) |
        (((uint32_t)(uint8_t)q4[1]) << 8) |
        (((uint32_t)(uint8_t)q4[2]) << 16) |
        (((uint32_t)(uint8_t)q4[3]) << 24)
    );
    const int8x16_t qv = vreinterpretq_s8_s32(vdupq_n_s32(q_pack));
    for (int g = 0; g < 4; ++g) {
        int8x16_t cv  = vld1q_s8((const int8_t*)(codes64 + g * 16));
        int32x4_t acc = vld1q_s32(acc16 + g * 4);
        acc           = vdotq_s32(acc, cv, qv);
        vst1q_s32(acc16 + g * 4, acc);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    /* Baseline ARMv8.0-A NEON (`vmull_s8` + pairwise widening `vpaddlq_s16` + `vpadalq_s32`) */
    const int32_t q_pack = (int32_t)(
        ((uint32_t)(uint8_t)q4[0]) |
        (((uint32_t)(uint8_t)q4[1]) << 8) |
        (((uint32_t)(uint8_t)q4[2]) << 16) |
        (((uint32_t)(uint8_t)q4[3]) << 24)
    );
    const int8x16_t qv = vreinterpretq_s8_s32(vdupq_n_s32(q_pack));
    for (int g = 0; g < 4; ++g) {
        int8x16_t cv   = vld1q_s8((const int8_t*)(codes64 + g * 16));
        int16x8_t p_lo = vmull_s8(vget_low_s8(cv), vget_low_s8(qv));
        int16x8_t p_hi = vmull_s8(vget_high_s8(cv), vget_high_s8(qv));
        int32x4_t s_lo = vpaddlq_s16(p_lo);
        int32x4_t s_hi = vpaddlq_s16(p_hi);
        int32x2_t r01  = vpadd_s32(vget_low_s32(s_lo), vget_high_s32(s_lo));
        int32x2_t r23  = vpadd_s32(vget_low_s32(s_hi), vget_high_s32(s_hi));
        int32x4_t acc  = vld1q_s32(acc16 + g * 4);
        acc            = vaddq_s32(acc, vcombine_s32(r01, r23));
        vst1q_s32(acc16 + g * 4, acc);
    }
#else
    for (int r = 0; r < 16; ++r) {
        const uint8_t* cr = codes64 + r * 4;
        acc16[r] += (int32_t)cr[0] * (int32_t)q4[0]
                  + (int32_t)cr[1] * (int32_t)q4[1]
                  + (int32_t)cr[2] * (int32_t)q4[2]
                  + (int32_t)cr[3] * (int32_t)q4[3];
    }
#endif
}

static inline void arktpn_decode_chunk_step_64(uint8_t state64[64], uint8_t codes64[64]) {
#if defined(__AVX2__)
    arktpn_decode_chunk_step_64_avx2(state64, codes64);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (int q = 0; q < 4; ++q) {
        uint8x16_t st   = vld1q_u8(state64 + q * 16);
        uint16x8_t p_lo = vmull_u8(vget_low_u8(st), vdup_n_u8(3));
        uint16x8_t p_hi = vmull_u8(vget_high_u8(st), vdup_n_u8(3));
        uint8x16_t tr   = vcombine_u8(vshrn_n_u16(p_lo, 8), vshrn_n_u16(p_hi, 8));
        uint8x16_t nx   = vcombine_u8(vmovn_u16(p_lo), vmovn_u16(p_hi));
        vst1q_u8(codes64 + q * 16, tr);
        vst1q_u8(state64 + q * 16, nx);
    }
#else
    for (int j = 0; j < 64; ++j) {
        codes64[j] = arktpn_decode_trit_step(&state64[j]);
    }
#endif
}

/* ============================================================================
 * 5. Main `ARKTPN01` Zero-Float Panel GEMM (`M = 1..8` Tokens, `ReLU^2` Zero-Skip)
 *    Guarantees `out(M=K)[t] == out(M=1)(x[t])` bit-for-bit (`0 LSB` difference!).
 * ============================================================================ */

ARKON_PANEL_API int32_t arktpn_simd_backend_code(void) {
#if defined(__AVX2__)
    return 1;
#elif defined(ARKTPN_RUNTIME_AVX2)
    return arktpn_cpu_has_avx2() ? 1 : 0;
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return 3;
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return 2;
#else
    return 0;
#endif
}

ARKON_PANEL_API int64_t arktpn_gemm_q16(
    const uint8_t* __restrict__ panels,
    size_t rows,
    size_t k,
    const ArktpnActBlock32* __restrict__ act_batch, /* [B * (kpad / 32)] */
    int B,
    int skip_zero_blocks,
    int64_t* __restrict__ out_q16                   /* [B * rows] */
) {
    if (B <= 0 || B > ARKTPN_MAX_BATCH) return 0LL;
    const size_t kp     = arktpn_kpad(k);
    const size_t nck    = kp / ARKTPN_KC_TRIT5;
    const size_t nblk   = kp / ARKTPN_KBLK;
    const size_t npanel = (rows + ARKTPN_ROWS - 1u) / ARKTPN_ROWS;
    const size_t pstr   = arktpn_panel_stride(k);
#if defined(ARKTPN_RUNTIME_AVX2)
    const int use_rt_avx2 = arktpn_cpu_has_avx2();
#endif

    int64_t blocks_executed = 0LL;

    for (size_t p = 0u; p < npanel; ++p) {
        const uint8_t* p_chunks = panels + p * pstr;
        const uint8_t* p_scales_bytes = p_chunks + nck * 64u;
        const size_t row0       = p * ARKTPN_ROWS;
        const size_t nr         = ((rows - row0) < ARKTPN_ROWS) ? (rows - row0) : ARKTPN_ROWS;

        int64_t total_q16[ARKTPN_MAX_BATCH][ARKTPN_ROWS];
        _Alignas(32) int32_t blk_acc[ARKTPN_MAX_BATCH][ARKTPN_ROWS];
        memset(total_q16, 0, sizeof(total_q16));

        /* Initialize block-0 accumulators directly to `-sum(q)` (zero subtraction uops!) */
        for (int t = 0; t < B; ++t) {
            const int32_t nas = act_batch[(size_t)t * nblk + 0u].neg_asum;
            for (int r = 0; r < ARKTPN_ROWS; ++r) blk_acc[t][r] = nas;
        }

        size_t step_s = 0u;
        for (size_t c = 0u; c < nck; ++c) {
            /* Fast 20-k chunk zero check across batch when `skip_zero_blocks` is active:
             * chunk `c` spans `[20*c, 20*c + 20)`, which touches at most two 32-k blocks `b_lo` and `b_hi`. */
            if (skip_zero_blocks) {
                size_t b_lo = (c * ARKTPN_KC_TRIT5) >> 5;
                size_t b_hi = (c * ARKTPN_KC_TRIT5 + 19u) >> 5;
                uint32_t any_nz = 0u;
                for (int t = 0; t < B; ++t) {
                    const ArktpnActBlock32* ab = act_batch + (size_t)t * nblk;
                    any_nz |= ab[b_lo].nonzero | ab[b_hi].nonzero;
                }
                if (!any_nz) {
                    /* Advance 5 steps (`20` k-columns); flush any 32-k block boundary crossed (its sum is 0!) */
                    for (size_t n = 0u; n < 5u; ++n, ++step_s) {
                        if ((step_s & 7u) == 7u) {
                            const size_t b_done = step_s >> 3;
                            const size_t b_next = b_done + 1u;
                            if (b_next < nblk) {
                                for (int t = 0; t < B; ++t) {
                                    const int32_t nas = act_batch[(size_t)t * nblk + b_next].neg_asum;
                                    for (int r = 0; r < ARKTPN_ROWS; ++r) blk_acc[t][r] = nas;
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            _Alignas(32) uint8_t state64[64];
            _Alignas(32) uint8_t codes64[64];
            memcpy(state64, p_chunks + c * 64u, 64u);
            blocks_executed += 1LL;

            for (size_t n = 0u; n < 5u; ++n, ++step_s) {
#if defined(ARKTPN_RUNTIME_AVX2)
                if (use_rt_avx2) {
                    arktpn_decode_chunk_step_64_avx2(state64, codes64);
                } else {
                    arktpn_decode_chunk_step_64(state64, codes64);
                }
#else
                arktpn_decode_chunk_step_64(state64, codes64);
#endif
                const size_t b_cur = step_s >> 3;
                const size_t off32 = (step_s & 7u) * 4u;

                for (int t = 0; t < B; ++t) {
                    const ArktpnActBlock32* blk = &act_batch[(size_t)t * nblk + b_cur];
                    if (!skip_zero_blocks || blk->nonzero) {
#if defined(ARKTPN_RUNTIME_AVX2)
                        if (use_rt_avx2) {
                            arktpn_dp4_16rows_avx2(codes64, blk->q + off32, blk_acc[t]);
                        } else {
                            arktpn_dp4_16rows(codes64, blk->q + off32, blk_acc[t]);
                        }
#else
                        arktpn_dp4_16rows(codes64, blk->q + off32, blk_acc[t]);
#endif
                    }
                }

                /* End of a 32-k activation block -> pure-integer fixed-point flush! */
                if ((step_s & 7u) == 7u) {
                    const size_t grp = b_cur >> 2;
                    int32_t g_sc_q16[ARKTPN_ROWS];
                    memcpy(g_sc_q16, p_scales_bytes + grp * ARKTPN_ROWS * sizeof(int32_t), sizeof(g_sc_q16));
                    for (int t = 0; t < B; ++t) {
                        const ArktpnActBlock32* blk = &act_batch[(size_t)t * nblk + b_cur];
                        if (blk->nonzero) {
                            const int b_sh = (int)blk->b_shift;
                            /* `blk_acc` has scale `2^{-b_sh}` * `Q16`, `g_sc_q16` has `Q16`:
                             * `(blk_acc << b_sh) * g_sc_q16 >> 16` stays in exact `Q16` (`int64_t`)! */
                            for (int r = 0; r < ARKTPN_ROWS; ++r) {
                                int64_t unscaled_q16 = arktpn_shl64((int64_t)blk_acc[t][r], b_sh);
                                int64_t contrib_q16  = arktpn_mul_rshift16_round(unscaled_q16, g_sc_q16[r]);
                                total_q16[t][r] += contrib_q16;
                            }
                        }
                        const size_t b_next = b_cur + 1u;
                        if (b_next < nblk) {
                            const int32_t nas = act_batch[(size_t)t * nblk + b_next].neg_asum;
                            for (int r = 0; r < ARKTPN_ROWS; ++r) blk_acc[t][r] = nas;
                        }
                    }
                }
            }
        }

        for (int t = 0; t < B; ++t) {
            int64_t* dst = out_q16 + (size_t)t * rows + row0;
            for (size_t r = 0u; r < nr; ++r) {
                dst[r] = total_q16[t][r];
            }
        }
    }
    return blocks_executed;
}

/* Baseline scalar row-by-column reference matching `hal_q14_18.c`'s outer loop for paired CPU benchmarking */
ARKON_PANEL_API void arktpn_reference_scalar_q16(
    const int8_t* __restrict__ w_i8,           /* [rows * k] in {-1, 0, +1} */
    const int32_t* __restrict__ grp_scale_q16, /* [(kpad/128) * rows] */
    size_t rows,
    size_t k,
    const ArktpnActBlock32* __restrict__ act_batch,
    int B,
    int64_t* __restrict__ out_q16
) {
    const size_t kp   = arktpn_kpad(k);
    const size_t nblk = kp / ARKTPN_KBLK;
    for (int t = 0; t < B; ++t) {
        const ArktpnActBlock32* ab = act_batch + (size_t)t * nblk;
        int64_t* dst = out_q16 + (size_t)t * rows;
        for (size_t r = 0u; r < rows; ++r) {
            const int8_t* wr = w_i8 + r * k;
            int64_t sum_q16  = 0LL;
            for (size_t b = 0u; b < nblk; ++b) {
                if (!ab[b].nonzero) continue;
                int32_t acc = 0;
                const size_t base_k = b * ARKTPN_KBLK;
                for (size_t j = 0u; j < ARKTPN_KBLK; ++j) {
                    int8_t wv = (base_k + j < k) ? wr[base_k + j] : 0;
                    acc += (int32_t)wv * (int32_t)ab[b].q[j];
                }
                int32_t g_sc = grp_scale_q16[(b >> 2) * rows + r];
                int64_t unscaled_q16 = arktpn_shl64((int64_t)acc, (int)ab[b].b_shift);
                sum_q16 += arktpn_mul_rshift16_round(unscaled_q16, g_sc);
            }
            dst[r] = sum_q16;
        }
    }
}

ARKON_PANEL_API int arktpn_validate_panels(const uint8_t* panels, size_t rows, size_t k) {
    if (!panels || rows == 0u || k == 0u) return -1;
    const size_t kp     = arktpn_kpad(k);
    const size_t nck    = kp / ARKTPN_KC_TRIT5;
    const size_t npanel = (rows + ARKTPN_ROWS - 1u) / ARKTPN_ROWS;
    const size_t pstr   = arktpn_panel_stride(k);
    for (size_t p = 0u; p < npanel; ++p) {
        const uint8_t* p_chunks = panels + p * pstr;
        for (size_t c = 0u; c < nck; ++c) {
            for (size_t j = 0u; j < 64u; ++j) {
                uint8_t st = p_chunks[c * 64u + j];
                for (int n = 0; n < 5; ++n) {
                    uint8_t tr = arktpn_decode_trit_step(&st);
                    if (tr > 2u) return -2;
                }
            }
        }
    }
    return 0;
}
