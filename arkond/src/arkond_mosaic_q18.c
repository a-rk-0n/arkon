/*
 * `arkond_native/src/arkond_mosaic_q18.c` (v3.0 — Zero-Float Q14.18 Bilateral 2x2 + VROOOM-Sched + ARKPWR02 MMAP)
 * ===============================================================================================================
 * Strict Hardware & Determinism Invariants:
 *   1. ZERO floating-point types (`float`/`double`), ZERO floating-point literals, ZERO `<math.h>`
 *      anywhere in this translation unit (`0` SSE/AVX/NEON FP instructions in `objdump -d` & `dumpbin /disasm`).
 *   2. ZERO integer multiply (`mul`/`madd`/`msub`/`imul`/`vpmull*`) and ZERO FP instructions in all 6
 *      `0-MUL` kernels (`arkon_q18_xor_flip512`, `arkon_q18_quarter_turn_rot32`, `arkon_q18_power_dot64`,
 *      `arkon_q18_power_tile32_dot64_neon`, `arkon_q18_power_tile32_dot64_avx2`, `arkon_q18_rosa256_shiftxor`).
 *   3. `ArkThreadPoolV3` (`VROOOM-Sched` P0/P1):
 *      - `128`-byte cache-line isolation across 4-slot lock-free epoch ring, `job_epoch`, and `sleeping_workers`;
 *      - Symmetric `SeqCst` Dekker StoreLoad barrier closing the ARMv8 weak-memory missed-wakeup window;
 *      - `wake_n(min(total_tiles - 1, sleeping))` avoiding thundering herd on 2..4 tile dispatches;
 *      - Per-worker `64B`-aligned L1 `ArkWorkerScratch` (`0` stack vector spills, `0` inner mallocs);
 *      - Unified `Win32` (`CRITICAL_SECTION` + `CONDITION_VARIABLE`) and `POSIX` (`pthread`) backends.
 *   4. `4 GB` Snapdragon 7c Anti-Swap Architecture:
 *      - `ARKPWR02` (`b"ARKPWR02"`) pre-tiled `64B`/`64KiB`-aligned read-only `--mmap` container (`0 B` pagefile commit);
 *      - `64 KiB` physical page discard (`DiscardVirtualMemory`/`VirtualUnlock` on Win32, `madvise(MADV_DONTNEED)` on Linux)
 *        for inactive bricks among `B1..B10` (`5` slots per hemisphere, including `B9/B10` Echo-Step-Probe Step-Commit);
 *      - Chunked prefill `T_chunk = 32` with fallible `"No-OOM"` step-down (`32 -> 8 -> 1` -> `ARK_MOSAIC_ERR_OOM`);
 *      - Lazy allocation of auxiliary `Q14.18` state buffers (`s_scar`, `s_pad`, `s_pad_ag`).
 *   5. Coupled `ArkUnit2x2Cartridge` (`hal_jacobi_unit_v12.c`: `/teach`, `/mem`, `/sleep` consolidation).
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
#include <stdio.h>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
  #include <intrin.h>
  #define ARKM_API          __declspec(dllexport)
  #define ARKM_NOINLINE     __declspec(noinline)
  #define ARKM_FORCEINLINE  __forceinline
  #define ARKM_MAYBE_UNUSED
  #define ARKM_ALIGN128     __declspec(align(128))
  #define ARKM_ALIGN64      __declspec(align(64))
  static __forceinline int arkm_ctz64(uint64_t x) {
      unsigned long idx = 0;
      _BitScanForward64(&idx, x);
      return (int)idx;
  }
#else
  #include <fcntl.h>
  #include <pthread.h>
  #include <sched.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #if defined(__linux__) && (defined(__aarch64__) || defined(__riscv))
    #include <sys/auxv.h>
  #endif
  #include <time.h>
  #include <unistd.h>
  #define ARKM_API          __attribute__((visibility("default")))
  #define ARKM_NOINLINE     __attribute__((noinline))
  #define ARKM_FORCEINLINE  inline __attribute__((always_inline))
  #define ARKM_MAYBE_UNUSED __attribute__((unused))
  #define ARKM_ALIGN128     __attribute__((aligned(128)))
  #define ARKM_ALIGN64      __attribute__((aligned(64)))
  #if defined(__riscv) && !defined(__riscv_zbb)
    /* Pure-shift 6-step `0-MUL` `ctz64` for `RV64GC` (avoids libgcc `__ctzdi2` / De Bruijn `mul` when `Zbb` is off). */
    static inline int arkm_ctz64(uint64_t x) {
        int n = 0;
        if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32; x >>= 32; }
        if ((x & 0xFFFFULL) == 0ULL)     { n += 16; x >>= 16; }
        if ((x & 0xFFULL) == 0ULL)       { n += 8;  x >>= 8;  }
        if ((x & 0xFULL) == 0ULL)        { n += 4;  x >>= 4;  }
        if ((x & 0x3ULL) == 0ULL)        { n += 2;  x >>= 2;  }
        if ((x & 0x1ULL) == 0ULL)        { n += 1; }
        return n;
    }
  #else
    static inline int arkm_ctz64(uint64_t x) { return __builtin_ctzll(x); }
  #endif
#endif

#if (defined(_M_ARM64) || defined(__aarch64__)) && !defined(ARKM_FORCE_SCALAR)
  #if defined(_MSC_VER)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
  #define ARKM_HAS_NEON 1
#else
  #define ARKM_HAS_NEON 0
#endif

#if defined(__AVX2__) && !defined(ARKM_FORCE_SCALAR)
  #include <immintrin.h>
  #define ARKM_HAS_AVX2 1
#else
  #define ARKM_HAS_AVX2 0
#endif

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__GNUC__) && !defined(ARKM_FORCE_SCALAR)
  #define ARKM_HAS_RVV10 1
#else
  #define ARKM_HAS_RVV10 0
#endif

#define ARKM_HAS_TBL3 (ARKM_HAS_NEON || ARKM_HAS_AVX2 || ARKM_HAS_RVV10)

/* Exported zero-float Q24/Q16 LUT primitives from `hal_q14_18.c` */
extern int64_t arkon_inv_sqrt_q32_to_q24(int64_t v_in);
extern int64_t arkon_exp_neg_q16_to_q24(int64_t u_in);
extern int32_t arkon_sigmoid_q16(int64_t x);
extern int32_t arkon_tanh_q16(int64_t x);
extern int32_t arkon_softplus_q16(int64_t z);

/* Exported zero-float continual memory cartridge primitives from `hal_jacobi_unit_v12.c` */
#define ARKM_UNIT_D       64
#define ARKM_UNIT_SLOTS   256
#define ARKM_CTX_RING     4
#define ARKM_ROSA_CAP     128

typedef struct {
    int32_t  k_q18[ARKM_UNIT_D];
    int32_t  v_q18[ARKM_UNIT_D];
    uint32_t key_sig;
    int32_t  slot_id;
    uint8_t  active;
    uint8_t  pad[3];
} ArkmRosaEpisodeRef;

typedef struct {
    int32_t  S_core[ARKM_UNIT_D * ARKM_UNIT_D];
    int32_t  S_work[ARKM_UNIT_D * ARKM_UNIT_D];
    uint32_t slot_sig[ARKM_UNIT_SLOTS];
    uint32_t slot_last_step[ARKM_UNIT_SLOTS];
    int32_t  v_key_q18[ARKM_UNIT_SLOTS];
    uint8_t  c_fusi[ARKM_UNIT_SLOTS];
    uint8_t  ctx_count[ARKM_UNIT_SLOTS];
    uint32_t ctx_ring[ARKM_UNIT_SLOTS][ARKM_CTX_RING];
    int32_t  prev_err_q18[ARKM_UNIT_SLOTS];
    uint32_t step_clock;
    uint32_t sleep_cycles;
    ArkmRosaEpisodeRef rosa_buf[ARKM_ROSA_CAP];
} ArkmUnit2x2Cartridge;

extern int32_t hal_unit2x2_sizeof(void);
extern void    hal_unit2x2_init(ArkmUnit2x2Cartridge* cart);
extern int32_t hal_unit2x2_query_q18(
    const ArkmUnit2x2Cartridge* cart, const int32_t* k_q18,
    int32_t* y_out_q18, int32_t* doubt_out_q18,
    int32_t* mackay_conf_out_q18, int32_t* fusi_c_out);
extern int32_t hal_unit2x2_learn_oneshot_q18(
    ArkmUnit2x2Cartridge* cart, const int32_t* k_q18, const int32_t* v_q18,
    uint32_t ctx_hash, int32_t alpha_work_q18, int32_t beta_q18,
    int32_t distinct_ctx_guard, int32_t record_in_rosa);
extern int32_t hal_unit2x2_sleep_consolidate_q18(
    ArkmUnit2x2Cartridge* cart, int32_t r_sleep, int32_t replay_passes,
    int32_t conv_shift, int32_t* out_sweeps, uint64_t* out_state_fnv64);
extern int32_t hal_div_q18_i64(int64_t a, int64_t b);

/* Error & status codes (`No-OOM` policy) */
#define ARK_MOSAIC_OK             0
#define ARK_MOSAIC_ERR_NULL      -1
#define ARK_MOSAIC_ERR_OOM       -2
#define ARK_MOSAIC_ERR_IO        -3
#define ARK_MOSAIC_ERR_BAD_MAGIC -4
#define ARK_MOSAIC_ERR_BOUNDS    -5

#define ARKM_Q16_SHIFT 16
#define ARKM_Q18_SHIFT 18
#define ARKM_Q20_SHIFT 20
#define ARKM_Q24_SHIFT 24
#define ARKM_Q16_ONE   (1LL << 16)
#define ARKM_Q18_ONE   (1LL << 18)
#define ARKM_Q20_ONE   (1LL << 20)
#define ARKM_Q24_ONE   (1LL << 24)
#define ARKM_LN2_Q24   11629080LL

/* Exact `LN_ONE_PLUS_256_Q24[0..256]` for zero-float `ln(sum_exp)` & `JSD` */
static const int64_t ARKM_LN1P_256_Q24[257] = {
    0LL, 65408LL, 130563LL, 195465LL, 260117LL, 324521LL, 388679LL, 452592LL,
    516263LL, 579693LL, 642884LL, 705838LL, 768556LL, 831042LL, 893295LL, 955318LL,
    1017112LL, 1078680LL, 1140023LL, 1201142LL, 1262040LL, 1322717LL, 1383175LL, 1443417LL,
    1503443LL, 1563254LL, 1622854LL, 1682242LL, 1741421LL, 1800392LL, 1859157LL, 1917716LL,
    1976071LL, 2034225LL, 2092177LL, 2149930LL, 2207485LL, 2264843LL, 2322006LL, 2378974LL,
    2435750LL, 2492334LL, 2548728LL, 2604933LL, 2660951LL, 2716782LL, 2772428LL, 2827890LL,
    2883169LL, 2938267LL, 2993184LL, 3047922LL, 3102482LL, 3156865LL, 3211073LL, 3265106LL,
    3318965LL, 3372652LL, 3426168LL, 3479514LL, 3532691LL, 3585699LL, 3638541LL, 3691217LL,
    3743728LL, 3796075LL, 3848259LL, 3900281LL, 3952143LL, 4003845LL, 4055388LL, 4106773LL,
    4158001LL, 4209073LL, 4259990LL, 4310753LL, 4361364LL, 4411821LL, 4462128LL, 4512284LL,
    4562291LL, 4612149LL, 4661859LL, 4711422LL, 4760840LL, 4810112LL, 4859240LL, 4908225LL,
    4957067LL, 5005767LL, 5054326LL, 5102746LL, 5151025LL, 5199167LL, 5247170LL, 5295037LL,
    5342767LL, 5390362LL, 5437822LL, 5485149LL, 5532342LL, 5579403LL, 5626332LL, 5673131LL,
    5719799LL, 5766338LL, 5812748LL, 5859030LL, 5905184LL, 5951213LL, 5997115LL, 6042892LL,
    6088544LL, 6134072LL, 6179477LL, 6224760LL, 6269921LL, 6314960LL, 6359879LL, 6404678LL,
    6449358LL, 6493919LL, 6538362LL, 6582688LL, 6626896LL, 6670989LL, 6714966LL, 6758828LL,
    6802576LL, 6846210LL, 6889730LL, 6933138LL, 6976434LL, 7019619LL, 7062693LL, 7105656LL,
    7148510LL, 7191254LL, 7233890LL, 7276418LL, 7318838LL, 7361152LL, 7403359LL, 7445460LL,
    7487455LL, 7529346LL, 7571132LL, 7612815LL, 7654394LL, 7695870LL, 7737245LL, 7778517LL,
    7819688LL, 7860758LL, 7901728LL, 7942599LL, 7983370LL, 8024042LL, 8064615LL, 8105091LL,
    8145469LL, 8185751LL, 8225936LL, 8266025LL, 8306018LL, 8345917LL, 8385720LL, 8425430LL,
    8465045LL, 8504567LL, 8543997LL, 8583334LL, 8622579LL, 8661732LL, 8700794LL, 8739766LL,
    8778647LL, 8817438LL, 8856140LL, 8894753LL, 8933277LL, 8971713LL, 9010061LL, 9048321LL,
    9086495LL, 9124581LL, 9162582LL, 9200496LL, 9238326LL, 9276070LL, 9313729LL, 9351304LL,
    9388795LL, 9426202LL, 9463527LL, 9500768LL, 9537927LL, 9575003LL, 9611998LL, 9648912LL,
    9685745LL, 9722496LL, 9759168LL, 9795760LL, 9832271LL, 9868704LL, 9905058LL, 9941333LL,
    9977530LL, 10013648LL, 10049690LL, 10085654LL, 10121541LL, 10157351LL, 10193086LL, 10228744LL,
    10264327LL, 10299834LL, 10335266LL, 10370624LL, 10405907LL, 10441117LL, 10476252LL, 10511314LL,
    10546303LL, 10581219LL, 10616063LL, 10650835LL, 10685534LL, 10720162LL, 10754719LL, 10789204LL,
    10823619LL, 10857963LL, 10892237LL, 10926442LL, 10960577LL, 10994642LL, 11028638LL, 11062566LL,
    11096425LL, 11130216LL, 11163939LL, 11197595LL, 11231183LL, 11264704LL, 11298158LL, 11331545LL,
    11364866LL, 11398122LL, 11431311LL, 11464435LL, 11497493LL, 11530487LL, 11563416LL, 11596280LL,
    11629080LL
};

/* UB-free arithmetic shifts, safe magnitudes, & clamping (`arkond v3.1` Correctness Firewall) */
static inline uint32_t arkm_abs_u32(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (x < 0) ? (0u - u) : u;
}

static inline int64_t arkm_ashr64(int64_t x, int s) {
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int32_t arkm_ashr32(int32_t x, int s) {
    if (s <= 0) return x;
    if (s >= 31) return (x >= 0) ? 0 : -1;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int32_t arkm_clamp_i32(int64_t v) {
    if (v >  2147483647LL) return  2147483647;
    if (v < -2147483647LL) return -2147483647;
    return (int32_t)v;
}

static inline int32_t arkm_scale_shift_clamp_i32(int64_t val, int32_t rsh) {
    if (rsh >= 0) return arkm_clamp_i32(arkm_ashr64(val, rsh));
    int32_t lsh = -rsh;
    if (lsh >= 31) {
        if (val > 0LL) return 2147483647;
        if (val < 0LL) return -2147483647;
        return 0;
    }
    int64_t limit = 2147483647LL >> lsh;
    if (val > limit)  return  2147483647;
    if (val < -limit) return -2147483647;
    if (val >= 0LL) {
        return arkm_clamp_i32((int64_t)(((uint64_t)val) << lsh));
    }
    uint64_t mag = 0ULL - (uint64_t)val;
    return arkm_clamp_i32(-(int64_t)(mag << lsh));
}

static inline int32_t arkm_clamp_q18_8191(int64_t v) {
    const int64_t hi = 8191LL * ARKM_Q18_ONE;
    const int64_t lo = -8191LL * ARKM_Q18_ONE;
    if (v > hi) return (int32_t)hi;
    if (v < lo) return (int32_t)lo;
    return (int32_t)v;
}

static inline int32_t arkm_mul_q18(int32_t a, int32_t b) {
    return arkm_clamp_i32(arkm_ashr64((int64_t)a * (int64_t)b + (1LL << 17), 18));
}

static void* arkm_alloc_aligned(size_t sz, size_t align) {
    size_t a = (sz + (align - 1u)) & ~(align - 1u);
    if (a == 0u) a = align;
#if defined(_WIN32)
    return _aligned_malloc(a, align);
#else
    void* p = NULL;
    if (posix_memalign(&p, align, a) != 0) return NULL;
    return p;
#endif
}

static void arkm_free_aligned(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* OS demand-zero page allocation (`0 ms` upfront `memset` on 86 MiB state/workspace -> `< 25 ms` 1.49B cold boot!). */
static void* arkm_alloc_zeroed_pages(size_t sz) {
    if (sz == 0u) return NULL;
#if defined(_WIN32)
    return VirtualAlloc(NULL, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? NULL : p;
#endif
}

static void arkm_free_zeroed_pages(void* p, size_t sz) {
    if (!p) return;
#if defined(_WIN32)
    (void)sz;
    (void)VirtualFree(p, 0, MEM_RELEASE);
#else
    if (sz > 0u) (void)munmap(p, sz);
#endif
}

static uint64_t arkm_now_us(void) {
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
    return (uint64_t)(q / freq) * 1000000ULL + (uint64_t)(((q % freq) * 1000000LL) / freq);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
#endif
}

/* Pure-integer IEEE-754 binary32 (`uint32_t` bits) -> `round_half_even(f * 2^shift)` (`0` FP instructions!).
 * Reproduces `(int32_t)llrint((double)f * (double)(1 << shift))` to `0` differing bits across all finite f32! */
ARKM_API int32_t arkon_q18_f32bits_to_fixed_rne(uint32_t bits, int shift) {
    uint32_t sign = (bits >> 31) & 1u;
    int exp = (int)((bits >> 23) & 0xFFu);
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 255) return 0;
    uint64_t sig = (exp == 0) ? (uint64_t)mant : ((1ULL << 23) | (uint64_t)mant);
    int eff_exp = ((exp == 0) ? -126 : (exp - 127)) - 23 + shift;
    if (sig == 0ULL) return 0;
    int64_t mag = 0LL;
    if (eff_exp >= 0) {
        if (eff_exp >= 31) mag = 2147483647LL;
        else {
            uint64_t v = sig << eff_exp;
            mag = (v > 2147483647ULL) ? 2147483647LL : (int64_t)v;
        }
    } else {
        int r = -eff_exp;
        if (r > 32) {
            mag = 0LL;
        } else {
            uint64_t q = (r == 64) ? 0ULL : (sig >> r);
            uint64_t mask = (1ULL << r) - 1ULL;
            uint64_t rem = sig & mask;
            uint64_t half = 1ULL << (r - 1);
            if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
                q += 1ULL;
            }
            mag = (q > 2147483647ULL) ? 2147483647LL : (int64_t)q;
        }
    }
    return (int32_t)(sign ? -mag : mag);
}

/* Pure-integer natural log `ln(sum_q24 / 2^24)` returned in `Q16` (`1.0 = 65536`, `0` FP!). */
static int64_t arkm_ln_q24_to_q16(int64_t sum_q24) {
    if (sum_q24 <= 1LL) return -20LL * ARKM_Q16_ONE;
    int msb = 0;
    for (int b = 1; b < 62; ++b) {
        if (sum_q24 >= (1LL << b)) msb = b;
    }
    /* Normalize into `[2^24 .. 2^25)` so `sum_q24 = 2^(msb - 24) * norm_q24` */
    int k = msb - 24;
    int64_t norm_q24 = (k >= 0) ? (sum_q24 >> k) : (sum_q24 << (-k));
    int64_t frac_q24 = norm_q24 - ARKM_Q24_ONE;
    if (frac_q24 < 0LL) frac_q24 = 0LL;
    int64_t h = frac_q24 >> 16;
    if (h > 255LL) h = 255LL;
    int64_t r = (frac_q24 >> 8) & 0xFFLL;
    int64_t l0 = ARKM_LN1P_256_Q24[h];
    int64_t l1 = ARKM_LN1P_256_Q24[h + 1];
    int64_t ln1p_q24 = ((256LL - r) * l0 + r * l1 + 128LL) >> 8;
    int64_t tot_q24 = (int64_t)k * ARKM_LN2_Q24 + ln1p_q24;
    return arkm_ashr64(tot_q24 + 128LL, 8);
}

/* ============================================================================
 * SECTION 1: Audited `0-MUL` Kernels (`0` `mul`/`madd`/`imul`/`pmull`, `0` FP!)
 * ============================================================================ */

ARKM_API ARKM_NOINLINE
void arkon_q18_xor_flip512(const int32_t* x_in, const uint64_t* neg_mask8, int32_t* x_out) {
    for (int b = 0; b < 8; ++b) {
        uint64_t m64 = neg_mask8[b];
        int base = b << 6;
        for (int u = 0; u < 64; ++u) {
            int32_t bit = (int32_t)((m64 >> u) & 1ULL);
            int32_t mask = -bit;
            x_out[base + u] = (x_in[base + u] ^ mask) - mask;
        }
    }
}

ARKM_API ARKM_NOINLINE
void arkon_q18_quarter_turn_rot32(const int32_t* u_in, int32_t t_pos, int32_t* u_out) {
    for (int p = 0; p < 8; ++p) {
        int m = 0;
        if (p < 2)      m = (t_pos << 1) & 3;
        else if (p < 4) m = t_pos & 3;
        else if (p < 6) m = (t_pos >> 1) & 3;
        else            m = (t_pos >> 2) & 3;
        int32_t re = u_in[p << 1];
        int32_t im = u_in[(p << 1) + 1];
        if (m == 0)      { u_out[p << 1] =  re; u_out[(p << 1) + 1] =  im; }
        else if (m == 1) { u_out[p << 1] = -im; u_out[(p << 1) + 1] =  re; }
        else if (m == 2) { u_out[p << 1] = -re; u_out[(p << 1) + 1] = -im; }
        else             { u_out[p << 1] =  im; u_out[(p << 1) + 1] = -re; }
    }
    for (int c = 16; c < 32; ++c) u_out[c] = u_in[c];
}

ARKM_API ARKM_NOINLINE
int32_t arkon_q18_power_dot64(
    const int32_t* x_q64,
    uint64_t act_nz_mask,
    uint64_t pos_mask,
    uint64_t neg_mask,
    uint64_t shift_lo,
    uint64_t shift_hi
) {
    int32_t acc = 0;
    uint64_t eff_pos = pos_mask & act_nz_mask;
    while (eff_pos) {
        int u = arkm_ctz64(eff_pos);
        int k = (int)(((shift_lo >> u) & 1ULL) | (((shift_hi >> u) & 1ULL) << 1));
        acc += arkm_ashr32(x_q64[u], k);
        eff_pos &= (eff_pos - 1ULL);
    }
    uint64_t eff_neg = neg_mask & act_nz_mask;
    while (eff_neg) {
        int u = arkm_ctz64(eff_neg);
        int k = (int)(((shift_lo >> u) & 1ULL) | (((shift_hi >> u) & 1ULL) << 1));
        acc -= arkm_ashr32(x_q64[u], k);
        eff_neg &= (eff_neg - 1ULL);
    }
    return acc;
}

ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_scalar(
    const int32_t* x_grp,
    const uint32_t* w_tile_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
    memset(out_acc32, 0, 32 * sizeof(int32_t));
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        const uint32_t* wp = w_tile_u32 + ((size_t)u << 2);
        for (int s = 0; s < 8; ++s) {
            int sh_n = s << 2;
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t nib = (wp[lane] >> sh_n) & 0xFu;
                if (nib & 4u) {
                    int32_t v = arkm_ashr32(xu, (int)(nib & 3u));
                    out_acc32[(s << 2) + lane] += (nib & 8u) ? -v : v;
                }
            }
        }
    }
}

/* Strided `0-MUL` scalar helper (`row_stride_u32 = 32u` for `wide256` `128 B/u` blocks; `0`-bit exact!) */
static void arkon_q18_power_tile32_strided_scalar(
    const int32_t* x_grp,
    const uint32_t* w_base_u32,
    size_t row_stride_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
    memset(out_acc32, 0, 32 * sizeof(int32_t));
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        const uint32_t* wp = w_base_u32 + (size_t)u * row_stride_u32;
        for (int s = 0; s < 8; ++s) {
            int sh_n = s << 2;
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t nib = (wp[lane] >> sh_n) & 0xFu;
                if (nib & 4u) {
                    int32_t v = arkm_ashr32(xu, (int)(nib & 3u));
                    out_acc32[(s << 2) + lane] += (nib & 8u) ? -v : v;
                }
            }
        }
    }
}

/* `arkond v3.9` Pure-NEON `Base-9` Byte-Plane `TBL` `0-MUL` Engine (`0` MUL, `0` FP, `0`-bit exact!):
 *   1. Biased `+0x800000` 3-Plane `TBL` (`tbl3_bias_u2_neon`, `3.63x` on Oryon / `4.98x` on Snap7c!)
 *      deletes plane 3 completely whenever all active `xu` satisfy `-8388607 <= xu <= +8388607`.
 *   2. Full 4-Plane `TBL` (`tbl4_aos_neon` & in-reg `vqtbl2q_u8` fallback) is exact for ALL `2^32` `int32_t`.
 *   3. Pure-NEON `4x4` `vtrn1q_s32`/`vzip*q_s64` transpose flush eliminates all stack store-reload stalls. */
#if ARKM_HAS_TBL3
typedef struct ARKM_ALIGN64 {
    uint8_t t[64][48]; /* Compact biased +0x800000 3-plane tables (100.0% hit on Gen-2; -25% bytes vs 64B!) */
    uint8_t act_u[64];
    int32_t n_act;
    int32_t bias3_ok;
} ArkTblGroupBias3_48;
#endif

#if ARKM_HAS_NEON

static ARKM_FORCEINLINE void arkm_combine_half_vec(
    uint16x8_t p0, uint16x8_t p1, uint16x8_t p2, int16x8_t p3,
    int32x4_t* r0, int32x4_t* r1
) {
    uint32x4_t a = vaddq_u32(vmovl_u16(vget_low_u16(p0)),
                   vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(p1)), 8),
                             vshlq_n_u32(vmovl_u16(vget_low_u16(p2)), 16)));
    uint32x4_t b = vaddq_u32(vmovl_high_u16(p0),
                   vaddq_u32(vshlq_n_u32(vmovl_high_u16(p1), 8),
                             vshlq_n_u32(vmovl_high_u16(p2), 16)));
    *r0 = vaddq_s32(vreinterpretq_s32_u32(a), vshlq_n_s32(vmovl_s16(vget_low_s16(p3)), 24));
    *r1 = vaddq_s32(vreinterpretq_s32_u32(b), vshlq_n_s32(vmovl_high_s16(p3), 24));
}

static ARKM_FORCEINLINE void arkm_combine_half_bias3_vec(
    uint16x8_t p0, uint16x8_t p1, uint16x8_t p2, int32x4_t vbias,
    int32x4_t* r0, int32x4_t* r1
) {
    int32x4_t a = vreinterpretq_s32_u32(
                  vaddq_u32(vmovl_u16(vget_low_u16(p0)),
                  vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(p1)), 8),
                            vshlq_n_u32(vmovl_u16(vget_low_u16(p2)), 16))));
    int32x4_t b = vreinterpretq_s32_u32(
                  vaddq_u32(vmovl_high_u16(p0),
                  vaddq_u32(vshlq_n_u32(vmovl_high_u16(p1), 8),
                            vshlq_n_u32(vmovl_high_u16(p2), 16))));
    *r0 = vsubq_s32(a, vbias);
    *r1 = vsubq_s32(b, vbias);
}

static ARKM_FORCEINLINE void arkm_transpose_store_s8(
    int32x4_t l0, int32x4_t l1, int32x4_t l2, int32x4_t l3, int32_t* out_base
) {
    int32x4_t t0 = vtrn1q_s32(l0, l1);
    int32x4_t t1 = vtrn2q_s32(l0, l1);
    int32x4_t t2 = vtrn1q_s32(l2, l3);
    int32x4_t t3 = vtrn2q_s32(l2, l3);
    int64x2_t s0 = vzip1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2));
    int64x2_t s1 = vzip1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3));
    int64x2_t s2 = vzip2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2));
    int64x2_t s3 = vzip2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3));
    vst1q_s32(out_base +  0, vreinterpretq_s32_s64(s0));
    vst1q_s32(out_base +  8, vreinterpretq_s32_s64(s1));
    vst1q_s32(out_base + 16, vreinterpretq_s32_s64(s2));
    vst1q_s32(out_base + 24, vreinterpretq_s32_s64(s3));
}

/* `arkond v3.13`: NEON `48B` Biased `+0x800000` Table Builder (`vshlq_s32` + zero-free fast path!)
 * `0` MUL, `0` FP, `0` stack `va[4]` reload, `100.000%` Positive-Allowlist clean. */
static void arkm_build_tbl_bias3_neon48(
    const int32_t* x_grp, int32_t group_len, int32_t use_zero_skip, ArkTblGroupBias3_48* g
) {
    static const uint8_t z0_a[16] = { 32,32,32,32,  0, 4, 8,12, 32,32,32,32, 16,20,24,28 };
    static const uint8_t z1_a[16] = { 32,32,32,32,  1, 5, 9,13, 32,32,32,32, 17,21,25,29 };
    static const uint8_t z2_a[16] = { 32,32,32,32,  2, 6,10,14, 32,32,32,32, 18,22,26,30 };
    static const uint8_t b2_a[16] = { 0x80,0x80,0x80,0x80, 0,0,0,0, 0x80,0x80,0x80,0x80, 0,0,0,0 };
    static const int32_t shv_a[4] = { 0, -1, -2, -3 };
    const uint8x16_t z0 = vld1q_u8(z0_a), z1 = vld1q_u8(z1_a), z2 = vld1q_u8(z2_a), b2 = vld1q_u8(b2_a);
    const int32x4_t shv = vld1q_s32(shv_a);
    const int32x4_t bias = vdupq_n_s32(8388608);
    uint8_t* dst = g->t[0];
    if (group_len == 64) {
        const int32x4_t lo_b = vdupq_n_s32(-8388607), hi_b = vdupq_n_s32(8388607);
        uint32x4_t bad = vdupq_n_u32(0), anyz = vdupq_n_u32(0);
        for (int32_t u = 0; u < 64; u += 4) {
            int32x4_t x4 = vld1q_s32(x_grp + u);
            bad = vorrq_u32(bad, vorrq_u32(vcltq_s32(x4, lo_b), vcgtq_s32(x4, hi_b)));
            anyz = vorrq_u32(anyz, vceqzq_s32(x4));
        }
        if (vmaxvq_u32(bad)) {
            g->n_act = -1;
            g->bias3_ok = 0;
            return;
        }
        if (!use_zero_skip || !vmaxvq_u32(anyz)) {
            static const uint8_t id64[64] = {
                 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,
                16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
                32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
                48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
            };
            for (int32_t u = 0; u < 64; ++u) {
                int32x4_t vp = vshlq_s32(vdupq_n_s32(x_grp[u]), shv);
                int32x4_t vn = vnegq_s32(vp);
                uint8x16x2_t pair;
                pair.val[0] = vreinterpretq_u8_s32(vaddq_s32(vp, bias));
                pair.val[1] = vreinterpretq_u8_s32(vaddq_s32(vn, bias));
                vst1q_u8(dst +  0, vqtbl2q_u8(pair, z0));
                vst1q_u8(dst + 16, vqtbl2q_u8(pair, z1));
                vst1q_u8(dst + 32, vorrq_u8(vqtbl2q_u8(pair, z2), b2));
                dst += 48;
            }
            vst1q_u8(g->act_u +  0, vld1q_u8(id64 +  0));
            vst1q_u8(g->act_u + 16, vld1q_u8(id64 + 16));
            vst1q_u8(g->act_u + 32, vld1q_u8(id64 + 32));
            vst1q_u8(g->act_u + 48, vld1q_u8(id64 + 48));
            g->n_act = 64;
            g->bias3_ok = 1;
            return;
        }
    }
    int32_t na = 0;
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        if (xu < -8388607 || xu > 8388607) {
            g->n_act = -1;
            g->bias3_ok = 0;
            return;
        }
        int32x4_t vp = vshlq_s32(vdupq_n_s32(xu), shv);
        int32x4_t vn = vnegq_s32(vp);
        uint8x16x2_t pair;
        pair.val[0] = vreinterpretq_u8_s32(vaddq_s32(vp, bias));
        pair.val[1] = vreinterpretq_u8_s32(vaddq_s32(vn, bias));
        vst1q_u8(dst +  0, vqtbl2q_u8(pair, z0));
        vst1q_u8(dst + 16, vqtbl2q_u8(pair, z1));
        vst1q_u8(dst + 32, vorrq_u8(vqtbl2q_u8(pair, z2), b2));
        dst += 48;
        g->act_u[na++] = (uint8_t)u;
    }
    g->n_act = na;
    g->bias3_ok = 1;
}

/* `arkond v3.13`: Linear `64 B`/iter `n_act == 64` `NEON TBL` `0-MUL` Kernel (~75% of all Mode 1 groups!)
 * Zero `act_u` gather, exact 1 cache line (64 B = 4 weight rows) per iteration, `0` MUL, `0` FP, `0`-bit exact! */
ARKM_NOINLINE
static void arkm_tile32_tbl3_bias_dense64_neon(
    const ArkTblGroupBias3_48* g, const uint8_t* wp, int32_t* out_acc32
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
    uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
    uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
    const uint8_t* tp = g->t[0];
    for (int32_t i = 0; i < 16; ++i) {
        uint8x16_t w0 = vld1q_u8(wp), w1 = vld1q_u8(wp + 16), w2 = vld1q_u8(wp + 32), w3 = vld1q_u8(wp + 48);
        wp += 64;
        #define ARKM_D64_STEP(WV, OFF) do { \
            uint8x16_t t0_ = vld1q_u8(tp + (OFF)), t1_ = vld1q_u8(tp + (OFF) + 16), t2_ = vld1q_u8(tp + (OFF) + 32); \
            uint8x16_t nl_ = vandq_u8((WV), m0f), nh_ = vshrq_n_u8((WV), 4); \
            uint8x16_t l0_ = vqtbl1q_u8(t0_, nl_), h0_ = vqtbl1q_u8(t0_, nh_); \
            uint8x16_t l1_ = vqtbl1q_u8(t1_, nl_), h1_ = vqtbl1q_u8(t1_, nh_); \
            uint8x16_t l2_ = vqtbl1q_u8(t2_, nl_), h2_ = vqtbl1q_u8(t2_, nh_); \
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0_)); lo0b = vaddw_high_u8(lo0b, l0_); \
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1_)); lo1b = vaddw_high_u8(lo1b, l1_); \
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2_)); lo2b = vaddw_high_u8(lo2b, l2_); \
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0_)); hi0b = vaddw_high_u8(hi0b, h0_); \
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1_)); hi1b = vaddw_high_u8(hi1b, h1_); \
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2_)); hi2b = vaddw_high_u8(hi2b, h2_); \
        } while (0)
        ARKM_D64_STEP(w0, 0); ARKM_D64_STEP(w1, 48); ARKM_D64_STEP(w2, 96); ARKM_D64_STEP(w3, 144);
        #undef ARKM_D64_STEP
        tp += 192;
    }
    int32x4_t vbias = vdupq_n_s32(64 << 23);
    int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
    arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
    arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
    arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
    arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
    arkm_transpose_store_s8(l0, l1, l2, l3, out_acc32 + 0);
    arkm_transpose_store_s8(h0, h1, h2, h3, out_acc32 + 4);
}

/* `arkond v3.21` (`#C`): 1-Pass `T=2` `NEON TBL` `dense64` `0-MUL` Kernel (`24` acc Q-regs + `m0f` + `wb,nl,nh` + `t0/t1,l,h` = `30` live regs, `0` spills!).
 * Shares every `wb`, `nl`, `nh` load/unpack across 2 tokens (`PF32`, `Mode 1E Lazy R Catch-Up`, `verify_draft_k`), `0` MUL, `0` FP, `0`-bit exact! */
ARKM_NOINLINE
static void arkm_tile32_tbl3_bias_dense64_t2_neon(
    const ArkTblGroupBias3_48* g0,
    const ArkTblGroupBias3_48* g1,
    const uint8_t* wp,
    int32_t* out0,
    int32_t* out1
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint16x8_t a0_lo0a = vdupq_n_u16(0), a0_lo0b = vdupq_n_u16(0), a0_lo1a = vdupq_n_u16(0), a0_lo1b = vdupq_n_u16(0);
    uint16x8_t a0_lo2a = vdupq_n_u16(0), a0_lo2b = vdupq_n_u16(0), a0_hi0a = vdupq_n_u16(0), a0_hi0b = vdupq_n_u16(0);
    uint16x8_t a0_hi1a = vdupq_n_u16(0), a0_hi1b = vdupq_n_u16(0), a0_hi2a = vdupq_n_u16(0), a0_hi2b = vdupq_n_u16(0);
    uint16x8_t a1_lo0a = vdupq_n_u16(0), a1_lo0b = vdupq_n_u16(0), a1_lo1a = vdupq_n_u16(0), a1_lo1b = vdupq_n_u16(0);
    uint16x8_t a1_lo2a = vdupq_n_u16(0), a1_lo2b = vdupq_n_u16(0), a1_hi0a = vdupq_n_u16(0), a1_hi0b = vdupq_n_u16(0);
    uint16x8_t a1_hi1a = vdupq_n_u16(0), a1_hi1b = vdupq_n_u16(0), a1_hi2a = vdupq_n_u16(0), a1_hi2b = vdupq_n_u16(0);
    const uint8_t* tp0 = g0->t[0];
    const uint8_t* tp1 = g1->t[0];
    for (int32_t u = 0; u < 64; ++u, wp += 16, tp0 += 48, tp1 += 48) {
        uint8x16_t wb = vld1q_u8(wp);
        uint8x16_t nl = vandq_u8(wb, m0f);
        uint8x16_t nh = vshrq_n_u8(wb, 4);
        #define ARKM_D64_T2_PLANE(OFF, P) do { \
            uint8x16_t t0_ = vld1q_u8(tp0 + (OFF)); \
            uint8x16_t t1_ = vld1q_u8(tp1 + (OFF)); \
            uint8x16_t l0_ = vqtbl1q_u8(t0_, nl), h0_ = vqtbl1q_u8(t0_, nh); \
            a0_lo##P##a = vaddw_u8(a0_lo##P##a, vget_low_u8(l0_)); a0_lo##P##b = vaddw_high_u8(a0_lo##P##b, l0_); \
            a0_hi##P##a = vaddw_u8(a0_hi##P##a, vget_low_u8(h0_)); a0_hi##P##b = vaddw_high_u8(a0_hi##P##b, h0_); \
            uint8x16_t l1_ = vqtbl1q_u8(t1_, nl), h1_ = vqtbl1q_u8(t1_, nh); \
            a1_lo##P##a = vaddw_u8(a1_lo##P##a, vget_low_u8(l1_)); a1_lo##P##b = vaddw_high_u8(a1_lo##P##b, l1_); \
            a1_hi##P##a = vaddw_u8(a1_hi##P##a, vget_low_u8(h1_)); a1_hi##P##b = vaddw_high_u8(a1_hi##P##b, h1_); \
        } while (0)
        ARKM_D64_T2_PLANE(0,  0);
        ARKM_D64_T2_PLANE(16, 1);
        ARKM_D64_T2_PLANE(32, 2);
        #undef ARKM_D64_T2_PLANE
    }
    int32x4_t vbias = vdupq_n_s32(64 << 23);
    int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
    arkm_combine_half_bias3_vec(a0_lo0a, a0_lo1a, a0_lo2a, vbias, &l0, &l1);
    arkm_combine_half_bias3_vec(a0_lo0b, a0_lo1b, a0_lo2b, vbias, &l2, &l3);
    arkm_combine_half_bias3_vec(a0_hi0a, a0_hi1a, a0_hi2a, vbias, &h0, &h1);
    arkm_combine_half_bias3_vec(a0_hi0b, a0_hi1b, a0_hi2b, vbias, &h2, &h3);
    arkm_transpose_store_s8(l0, l1, l2, l3, out0 + 0);
    arkm_transpose_store_s8(h0, h1, h2, h3, out0 + 4);
    arkm_combine_half_bias3_vec(a1_lo0a, a1_lo1a, a1_lo2a, vbias, &l0, &l1);
    arkm_combine_half_bias3_vec(a1_lo0b, a1_lo1b, a1_lo2b, vbias, &l2, &l3);
    arkm_combine_half_bias3_vec(a1_hi0a, a1_hi1a, a1_hi2a, vbias, &h0, &h1);
    arkm_combine_half_bias3_vec(a1_hi0b, a1_hi1b, a1_hi2b, vbias, &h2, &h3);
    arkm_transpose_store_s8(l0, l1, l2, l3, out1 + 0);
    arkm_transpose_store_s8(h0, h1, h2, h3, out1 + 4);
}

ARKM_NOINLINE
static void arkm_tile32_tbl3_bias_u2_neon(
    const ArkTblGroupBias3_48* g, const uint32_t* w_tile_u32, int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        memset(out_acc32, 0, 32 * sizeof(int32_t));
        return;
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
    uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
    uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
    int32_t i = 0;
    const uint8_t* t_ptr = g->t[0];
    for (; i + 1 < na; i += 2) {
        const uint8_t* tpa = t_ptr;
        const uint8_t* tpb = t_ptr + 48;
        t_ptr += 96;
        uint8x16_t wba = vld1q_u8((const uint8_t*)(w_tile_u32 + ((size_t)g->act_u[i] << 2)));
        uint8x16_t wbb = vld1q_u8((const uint8_t*)(w_tile_u32 + ((size_t)g->act_u[i + 1] << 2)));
        uint8x16_t ta0 = vld1q_u8(tpa), ta1 = vld1q_u8(tpa + 16), ta2 = vld1q_u8(tpa + 32);
        uint8x16_t tb0 = vld1q_u8(tpb), tb1 = vld1q_u8(tpb + 16), tb2 = vld1q_u8(tpb + 32);
        uint8x16_t nla = vandq_u8(wba, m0f), nha = vshrq_n_u8(wba, 4);
        uint8x16_t nlb = vandq_u8(wbb, m0f), nhb = vshrq_n_u8(wbb, 4);
        uint8x16_t la0 = vqtbl1q_u8(ta0, nla), ha0 = vqtbl1q_u8(ta0, nha);
        uint8x16_t la1 = vqtbl1q_u8(ta1, nla), ha1 = vqtbl1q_u8(ta1, nha);
        uint8x16_t la2 = vqtbl1q_u8(ta2, nla), ha2 = vqtbl1q_u8(ta2, nha);
        lo0a = vaddw_u8(lo0a, vget_low_u8(la0)); lo0b = vaddw_high_u8(lo0b, la0);
        lo1a = vaddw_u8(lo1a, vget_low_u8(la1)); lo1b = vaddw_high_u8(lo1b, la1);
        lo2a = vaddw_u8(lo2a, vget_low_u8(la2)); lo2b = vaddw_high_u8(lo2b, la2);
        hi0a = vaddw_u8(hi0a, vget_low_u8(ha0)); hi0b = vaddw_high_u8(hi0b, ha0);
        hi1a = vaddw_u8(hi1a, vget_low_u8(ha1)); hi1b = vaddw_high_u8(hi1b, ha1);
        hi2a = vaddw_u8(hi2a, vget_low_u8(ha2)); hi2b = vaddw_high_u8(hi2b, ha2);
        uint8x16_t lb0 = vqtbl1q_u8(tb0, nlb), hb0 = vqtbl1q_u8(tb0, nhb);
        uint8x16_t lb1 = vqtbl1q_u8(tb1, nlb), hb1 = vqtbl1q_u8(tb1, nhb);
        uint8x16_t lb2 = vqtbl1q_u8(tb2, nlb), hb2 = vqtbl1q_u8(tb2, nhb);
        lo0a = vaddw_u8(lo0a, vget_low_u8(lb0)); lo0b = vaddw_high_u8(lo0b, lb0);
        lo1a = vaddw_u8(lo1a, vget_low_u8(lb1)); lo1b = vaddw_high_u8(lo1b, lb1);
        lo2a = vaddw_u8(lo2a, vget_low_u8(lb2)); lo2b = vaddw_high_u8(lo2b, lb2);
        hi0a = vaddw_u8(hi0a, vget_low_u8(hb0)); hi0b = vaddw_high_u8(hi0b, hb0);
        hi1a = vaddw_u8(hi1a, vget_low_u8(hb1)); hi1b = vaddw_high_u8(hi1b, hb1);
        hi2a = vaddw_u8(hi2a, vget_low_u8(hb2)); hi2b = vaddw_high_u8(hi2b, hb2);
    }
    if (i < na) {
        const uint8_t* tp = t_ptr;
        uint8x16_t wb = vld1q_u8((const uint8_t*)(w_tile_u32 + ((size_t)g->act_u[i] << 2)));
        uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
        uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
        uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
        uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
        uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
        lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
        lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
        lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
        hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
        hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
        hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
    }
    int32x4_t vbias = vdupq_n_s32((int32_t)((uint32_t)na << 23));
    int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
    arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
    arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
    arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
    arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
    arkm_transpose_store_s8(l0, l1, l2, l3, out_acc32 + 0);
    arkm_transpose_store_s8(h0, h1, h2, h3, out_acc32 + 4);
}

/* `arkond v3.19`: `wide256` (`128 B/u` = 1 Oryon cache line!) Split-Half (`4` tiles = `128` cols) Biased 3-Plane
 * `NEON TBL` `0-MUL` Kernel! (`60` work units on `out6` instead of `30` -> verified `-17.5%` vs `c32 static`,
 * `-9.4%` vs `c32 dyn4` on Snapdragon X Oryon!) Shift-only addressing, `0` MUL, `0` FP! */
ARKM_NOINLINE
static void arkm_tile256_wide_tbl3_bias_neon(
    const ArkTblGroupBias3_48* g, const uint8_t* w_blk128, int32_t half, int32_t* out_acc128
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        int32x4_t z4 = vdupq_n_s32(0);
        for (int32_t k = 0; k < 128; k += 8) {
            vst1q_s32(out_acc128 + k, z4);
            vst1q_s32(out_acc128 + k + 4, z4);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t vbias = vdupq_n_s32((int32_t)((uint32_t)na << 23));
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    if (na == 64) {
        for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
            uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
            uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
            uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
            const uint8_t* tp = g->t[0];
            const uint8_t* bp = base_h + ((size_t)tk_l << 4);
            for (int32_t u = 0; u < 64; ++u, tp += 48, bp += 128) {
                uint8x16_t wb = vld1q_u8(bp);
                uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
                uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
                uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
                uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
                uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
                lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
                lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
                lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
                hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
                hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
                hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
            }
            int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
            arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
            arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
            arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
            arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
            int32_t* o = out_acc128 + ((size_t)tk_l << 5);
            arkm_transpose_store_s8(l0, l1, l2, l3, o + 0);
            arkm_transpose_store_s8(h0, h1, h2, h3, o + 4);
        }
        return;
    }
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
        uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
        uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
        const uint8_t* tp = g->t[0];
        const uint8_t* base_t = base_h + ((size_t)tk_l << 4);
        int32_t i = 0;
        for (; i + 1 < na; i += 2) {
            const uint8_t* tpa = tp;
            const uint8_t* tpb = tp + 48;
            tp += 96;
            uint8x16_t wba = vld1q_u8(base_t + ((size_t)g->act_u[i] << 7));
            uint8x16_t wbb = vld1q_u8(base_t + ((size_t)g->act_u[i + 1] << 7));
            uint8x16_t ta0 = vld1q_u8(tpa), ta1 = vld1q_u8(tpa + 16), ta2 = vld1q_u8(tpa + 32);
            uint8x16_t tb0 = vld1q_u8(tpb), tb1 = vld1q_u8(tpb + 16), tb2 = vld1q_u8(tpb + 32);
            uint8x16_t nla = vandq_u8(wba, m0f), nha = vshrq_n_u8(wba, 4);
            uint8x16_t nlb = vandq_u8(wbb, m0f), nhb = vshrq_n_u8(wbb, 4);
            uint8x16_t la0 = vqtbl1q_u8(ta0, nla), ha0 = vqtbl1q_u8(ta0, nha);
            uint8x16_t la1 = vqtbl1q_u8(ta1, nla), ha1 = vqtbl1q_u8(ta1, nha);
            uint8x16_t la2 = vqtbl1q_u8(ta2, nla), ha2 = vqtbl1q_u8(ta2, nha);
            lo0a = vaddw_u8(lo0a, vget_low_u8(la0)); lo0b = vaddw_high_u8(lo0b, la0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(la1)); lo1b = vaddw_high_u8(lo1b, la1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(la2)); lo2b = vaddw_high_u8(lo2b, la2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(ha0)); hi0b = vaddw_high_u8(hi0b, ha0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(ha1)); hi1b = vaddw_high_u8(hi1b, ha1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(ha2)); hi2b = vaddw_high_u8(hi2b, ha2);
            uint8x16_t lb0 = vqtbl1q_u8(tb0, nlb), hb0 = vqtbl1q_u8(tb0, nhb);
            uint8x16_t lb1 = vqtbl1q_u8(tb1, nlb), hb1 = vqtbl1q_u8(tb1, nhb);
            uint8x16_t lb2 = vqtbl1q_u8(tb2, nlb), hb2 = vqtbl1q_u8(tb2, nhb);
            lo0a = vaddw_u8(lo0a, vget_low_u8(lb0)); lo0b = vaddw_high_u8(lo0b, lb0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(lb1)); lo1b = vaddw_high_u8(lo1b, lb1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(lb2)); lo2b = vaddw_high_u8(lo2b, lb2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(hb0)); hi0b = vaddw_high_u8(hi0b, hb0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(hb1)); hi1b = vaddw_high_u8(hi1b, hb1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(hb2)); hi2b = vaddw_high_u8(hi2b, hb2);
        }
        if (i < na) {
            uint8x16_t wb = vld1q_u8(base_t + ((size_t)g->act_u[i] << 7));
            uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
            uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
            uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
            uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
            uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
        }
        int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
        arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
        arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
        arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
        arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
        int32_t* o = out_acc128 + ((size_t)tk_l << 5);
        arkm_transpose_store_s8(l0, l1, l2, l3, o + 0);
        arkm_transpose_store_s8(h0, h1, h2, h3, o + 4);
    }
}

/* `arkond v3.21` (`#C`): 1-Pass `T=2` `wide256` `dense64` `NEON TBL` `0-MUL` Kernel (`128 B/u`, `0` spills!) */
ARKM_NOINLINE
static void arkm_tile256_wide_tbl3_bias_dense64_t2_neon(
    const ArkTblGroupBias3_48* g0,
    const ArkTblGroupBias3_48* g1,
    const uint8_t* w_blk128,
    int32_t half,
    int32_t* out_acc128_0,
    int32_t* out_acc128_1
) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t vbias = vdupq_n_s32(64 << 23);
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        uint16x8_t a0_lo0a = vdupq_n_u16(0), a0_lo0b = vdupq_n_u16(0), a0_lo1a = vdupq_n_u16(0), a0_lo1b = vdupq_n_u16(0);
        uint16x8_t a0_lo2a = vdupq_n_u16(0), a0_lo2b = vdupq_n_u16(0), a0_hi0a = vdupq_n_u16(0), a0_hi0b = vdupq_n_u16(0);
        uint16x8_t a0_hi1a = vdupq_n_u16(0), a0_hi1b = vdupq_n_u16(0), a0_hi2a = vdupq_n_u16(0), a0_hi2b = vdupq_n_u16(0);
        uint16x8_t a1_lo0a = vdupq_n_u16(0), a1_lo0b = vdupq_n_u16(0), a1_lo1a = vdupq_n_u16(0), a1_lo1b = vdupq_n_u16(0);
        uint16x8_t a1_lo2a = vdupq_n_u16(0), a1_lo2b = vdupq_n_u16(0), a1_hi0a = vdupq_n_u16(0), a1_hi0b = vdupq_n_u16(0);
        uint16x8_t a1_hi1a = vdupq_n_u16(0), a1_hi1b = vdupq_n_u16(0), a1_hi2a = vdupq_n_u16(0), a1_hi2b = vdupq_n_u16(0);
        const uint8_t* tp0 = g0->t[0];
        const uint8_t* tp1 = g1->t[0];
        const uint8_t* bp = base_h + ((size_t)tk_l << 4);
        for (int32_t u = 0; u < 64; ++u, bp += 128, tp0 += 48, tp1 += 48) {
            uint8x16_t wb = vld1q_u8(bp);
            uint8x16_t nl = vandq_u8(wb, m0f);
            uint8x16_t nh = vshrq_n_u8(wb, 4);
            #define ARKM_W256_T2_PLANE(OFF, P) do { \
                uint8x16_t t0_ = vld1q_u8(tp0 + (OFF)); \
                uint8x16_t t1_ = vld1q_u8(tp1 + (OFF)); \
                uint8x16_t l0_ = vqtbl1q_u8(t0_, nl), h0_ = vqtbl1q_u8(t0_, nh); \
                a0_lo##P##a = vaddw_u8(a0_lo##P##a, vget_low_u8(l0_)); a0_lo##P##b = vaddw_high_u8(a0_lo##P##b, l0_); \
                a0_hi##P##a = vaddw_u8(a0_hi##P##a, vget_low_u8(h0_)); a0_hi##P##b = vaddw_high_u8(a0_hi##P##b, h0_); \
                uint8x16_t l1_ = vqtbl1q_u8(t1_, nl), h1_ = vqtbl1q_u8(t1_, nh); \
                a1_lo##P##a = vaddw_u8(a1_lo##P##a, vget_low_u8(l1_)); a1_lo##P##b = vaddw_high_u8(a1_lo##P##b, l1_); \
                a1_hi##P##a = vaddw_u8(a1_hi##P##a, vget_low_u8(h1_)); a1_hi##P##b = vaddw_high_u8(a1_hi##P##b, h1_); \
            } while (0)
            ARKM_W256_T2_PLANE(0,  0);
            ARKM_W256_T2_PLANE(16, 1);
            ARKM_W256_T2_PLANE(32, 2);
            #undef ARKM_W256_T2_PLANE
        }
        int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
        int32_t* o0 = out_acc128_0 + ((size_t)tk_l << 5);
        int32_t* o1 = out_acc128_1 + ((size_t)tk_l << 5);
        arkm_combine_half_bias3_vec(a0_lo0a, a0_lo1a, a0_lo2a, vbias, &l0, &l1);
        arkm_combine_half_bias3_vec(a0_lo0b, a0_lo1b, a0_lo2b, vbias, &l2, &l3);
        arkm_combine_half_bias3_vec(a0_hi0a, a0_hi1a, a0_hi2a, vbias, &h0, &h1);
        arkm_combine_half_bias3_vec(a0_hi0b, a0_hi1b, a0_hi2b, vbias, &h2, &h3);
        arkm_transpose_store_s8(l0, l1, l2, l3, o0 + 0);
        arkm_transpose_store_s8(h0, h1, h2, h3, o0 + 4);
        arkm_combine_half_bias3_vec(a1_lo0a, a1_lo1a, a1_lo2a, vbias, &l0, &l1);
        arkm_combine_half_bias3_vec(a1_lo0b, a1_lo1b, a1_lo2b, vbias, &l2, &l3);
        arkm_combine_half_bias3_vec(a1_hi0a, a1_hi1a, a1_hi2a, vbias, &h0, &h1);
        arkm_combine_half_bias3_vec(a1_hi0b, a1_hi1b, a1_hi2b, vbias, &h2, &h3);
        arkm_transpose_store_s8(l0, l1, l2, l3, o1 + 0);
        arkm_transpose_store_s8(h0, h1, h2, h3, o1 + 4);
    }
}

/* `arkond v3.11`: 2-Pass `lo`/`hi` Biased 3-Plane `NEON TBL` (`6` acc Q-regs for narrow/low-PRF cores).
 * Note: with compact `48B` tables & running pointers `t_ptr += 48`, 1-pass `u2` wins 8/8 cores on Snap7c & Oryon;
 * kept behind `arkm_autocal_tbl3_sp()` (`0` `smaddl`/`madd`, `0` MUL, `0` FP, `0`-bit identical to `u2` & `scalar`!). */
ARKM_NOINLINE
static void arkm_tile32_tbl3_bias_sp_neon(
    const ArkTblGroupBias3_48* g, const uint32_t* w_tile_u32, int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        memset(out_acc32, 0, 32 * sizeof(int32_t));
        return;
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t vbias = vdupq_n_s32((int32_t)((uint32_t)na << 23));
    for (int pass = 0; pass < 2; ++pass) {
        uint16x8_t a0a = vdupq_n_u16(0), a0b = vdupq_n_u16(0);
        uint16x8_t a1a = vdupq_n_u16(0), a1b = vdupq_n_u16(0);
        uint16x8_t a2a = vdupq_n_u16(0), a2b = vdupq_n_u16(0);
        const uint8_t* tp = g->t[0];
        for (int32_t i = 0; i < na; ++i) {
            uint8x16_t wb = vld1q_u8((const uint8_t*)(w_tile_u32 + ((size_t)g->act_u[i] << 2)));
            uint8x16_t nib = pass ? vshrq_n_u8(wb, 4) : vandq_u8(wb, m0f);
            uint8x16_t l0 = vqtbl1q_u8(vld1q_u8(tp),      nib);
            uint8x16_t l1 = vqtbl1q_u8(vld1q_u8(tp + 16), nib);
            uint8x16_t l2 = vqtbl1q_u8(vld1q_u8(tp + 32), nib);
            tp += 48;
            a0a = vaddw_u8(a0a, vget_low_u8(l0)); a0b = vaddw_high_u8(a0b, l0);
            a1a = vaddw_u8(a1a, vget_low_u8(l1)); a1b = vaddw_high_u8(a1b, l1);
            a2a = vaddw_u8(a2a, vget_low_u8(l2)); a2b = vaddw_high_u8(a2b, l2);
        }
        int32x4_t x0, x1, x2, x3;
        arkm_combine_half_bias3_vec(a0a, a1a, a2a, vbias, &x0, &x1);
        arkm_combine_half_bias3_vec(a0b, a1b, a2b, vbias, &x2, &x3);
        arkm_transpose_store_s8(x0, x1, x2, x3, out_acc32 + (pass ? 4 : 0));
    }
}

/* One-time L1 self-calibration (`~0.5-1 ms`, pure integer time compare, `0` FP, `0` MUL, thread-safe atomic cache):
 * selects `sp` (`2`-pass) only if faster than `u2` (`1`-pass) on the host core (`u2` wins Snap7c 8/8 & Oryon). */
static int32_t arkm_autocal_tbl3_sp(void) {
#if defined(_WIN32)
    static volatile LONG cached = -1;
    LONG prev = InterlockedCompareExchange(&cached, -1, -1);
    if (prev >= 0) return (int32_t)prev;
#else
    static int32_t cached = -1;
    int32_t prev = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (prev >= 0) return prev;
#endif
    int32_t x_cal[64];
    uint32_t w_cal[64 * 4];
    for (int i = 0; i < 64; ++i) {
        x_cal[i] = (i % 6 == 0) ? 0 : (i * 12345 - 400000);
        for (int l = 0; l < 4; ++l) w_cal[i * 4 + l] = 0xD57C4F10u ^ (uint32_t)(i * 2654435761u + l * 40503u);
    }
    ArkTblGroupBias3_48 g;
    arkm_build_tbl_bias3_neon48(x_cal, 64, 1, &g);
    int32_t o[32];
    volatile int32_t sink = 0;
    for (int r = 0; r < 64; ++r) {
        arkm_tile32_tbl3_bias_u2_neon(&g, w_cal, o); sink ^= o[0];
        arkm_tile32_tbl3_bias_sp_neon(&g, w_cal, o); sink ^= o[0];
    }
    uint64_t best_u2 = ~0ULL, best_sp = ~0ULL;
    for (int rep = 0; rep < 3; ++rep) {
        uint64_t t0 = arkm_now_us();
        for (int r = 0; r < 256; ++r) { arkm_tile32_tbl3_bias_u2_neon(&g, w_cal, o); sink ^= o[0]; }
        uint64_t dt_u2 = arkm_now_us() - t0;
        if (dt_u2 < best_u2) best_u2 = dt_u2;
        t0 = arkm_now_us();
        for (int r = 0; r < 256; ++r) { arkm_tile32_tbl3_bias_sp_neon(&g, w_cal, o); sink ^= o[0]; }
        uint64_t dt_sp = arkm_now_us() - t0;
        if (dt_sp < best_sp) best_sp = dt_sp;
    }
    (void)sink;
    int32_t pick = (best_sp < best_u2) ? 1 : 0;
#if defined(_WIN32)
    InterlockedExchange(&cached, (LONG)pick);
#else
    __atomic_store_n(&cached, pick, __ATOMIC_RELEASE);
#endif
    return pick;
}
#endif

ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_neon(
    const int32_t* x_grp,
    const uint32_t* w_tile_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
#if ARKM_HAS_NEON
    memset(out_acc32, 0, 32 * sizeof(int32_t));
    if (group_len <= 0) return;
    static const uint8_t z0_a[16] = { 32,32,32,32,  0, 4, 8,12, 32,32,32,32, 16,20,24,28 };
    static const uint8_t z1_a[16] = { 32,32,32,32,  1, 5, 9,13, 32,32,32,32, 17,21,25,29 };
    static const uint8_t z2_a[16] = { 32,32,32,32,  2, 6,10,14, 32,32,32,32, 18,22,26,30 };
    static const uint8_t z3_a[16] = { 32,32,32,32,  3, 7,11,15, 32,32,32,32, 19,23,27,31 };
    const uint8x16_t z0 = vld1q_u8(z0_a), z1 = vld1q_u8(z1_a), z2 = vld1q_u8(z2_a), z3 = vld1q_u8(z3_a);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (int32_t g0 = 0; g0 < group_len; g0 += 64) {
        int32_t g1 = g0 + 64;
        if (g1 > group_len) g1 = group_len;
        uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
        uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
        uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
        int16x8_t  lo3a = vdupq_n_s16(0), lo3b = vdupq_n_s16(0), hi3a = vdupq_n_s16(0), hi3b = vdupq_n_s16(0);
        for (int32_t u = g0; u < g1; ++u) {
            int32_t xu = x_grp[u];
            if (use_zero_skip && xu == 0) continue;
            uint32_t vp_a[4] = { (uint32_t)xu, (uint32_t)(xu >> 1), (uint32_t)(xu >> 2), (uint32_t)(xu >> 3) };
            uint32x4_t vp = vld1q_u32(vp_a);
            uint32x4_t vn = vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(vp)));
            uint8x16x2_t pair;
            pair.val[0] = vreinterpretq_u8_u32(vp);
            pair.val[1] = vreinterpretq_u8_u32(vn);
            uint8x16_t t0 = vqtbl2q_u8(pair, z0);
            uint8x16_t t1 = vqtbl2q_u8(pair, z1);
            uint8x16_t t2 = vqtbl2q_u8(pair, z2);
            int8x16_t  t3 = vreinterpretq_s8_u8(vqtbl2q_u8(pair, z3));
            uint8x16_t wb = vld1q_u8((const uint8_t*)(w_tile_u32 + ((size_t)u << 2)));
            uint8x16_t nl = vandq_u8(wb, m0f);
            uint8x16_t nh = vshrq_n_u8(wb, 4);
            uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
            uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
            uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
            int8x16_t  l3 = vqtbl1q_s8(t3, nl), h3 = vqtbl1q_s8(t3, nh);
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
            lo3a = vaddw_s8(lo3a, vget_low_s8(l3)); lo3b = vaddw_high_s8(lo3b, l3);
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
            hi3a = vaddw_s8(hi3a, vget_low_s8(h3)); hi3b = vaddw_high_s8(hi3b, h3);
        }
        int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
        arkm_combine_half_vec(lo0a, lo1a, lo2a, lo3a, &l0, &l1);
        arkm_combine_half_vec(lo0b, lo1b, lo2b, lo3b, &l2, &l3);
        arkm_combine_half_vec(hi0a, hi1a, hi2a, hi3a, &h0, &h1);
        arkm_combine_half_vec(hi0b, hi1b, hi2b, hi3b, &h2, &h3);
        if (g0 == 0) {
            arkm_transpose_store_s8(l0, l1, l2, l3, out_acc32 + 0);
            arkm_transpose_store_s8(h0, h1, h2, h3, out_acc32 + 4);
        } else {
            int32_t tmp[32];
            arkm_transpose_store_s8(l0, l1, l2, l3, tmp + 0);
            arkm_transpose_store_s8(h0, h1, h2, h3, tmp + 4);
            for (int k = 0; k < 32; ++k) out_acc32[k] += tmp[k];
        }
    }
#else
    arkon_q18_power_tile32_dot64_scalar(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#endif
}

/* `arkond v3.13`: SIMD `x86_64 AVX2` `48B` Biased `+0x800000` Builder + `even/odd` `vpshufb` `0-MUL` Twin!
 * Cuts port-5 `vpunpck*` ops inside inner loop from `6` to `0` (`vpand` + `vpsrlw`), eliminates 24 scalar byte stores! */
#if ARKM_HAS_AVX2
static void arkm_build_tbl_bias3_avx2_48(
    const int32_t* x_grp, int32_t group_len, int32_t use_zero_skip, ArkTblGroupBias3_48* g
) {
    const __m128i shv = _mm_setr_epi32(0, 1, 2, 3);
    const __m128i vbias = _mm_set1_epi32(8388608);
    const __m128i vzero = _mm_setzero_si128();
    const __m128i z0p = _mm_setr_epi8(-1,-1,-1,-1,  0, 4, 8,12, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i z0n = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,  0, 4, 8,12);
    const __m128i z1p = _mm_setr_epi8(-1,-1,-1,-1,  1, 5, 9,13, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i z1n = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,  1, 5, 9,13);
    const __m128i z2p = _mm_setr_epi8(-1,-1,-1,-1,  2, 6,10,14, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i z2n = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,  2, 6,10,14);
    const __m128i b2m = _mm_setr_epi8(-128,-128,-128,-128, 0,0,0,0, -128,-128,-128,-128, 0,0,0,0);
    int32_t na = 0;
    uint8_t* dst = g->t[0];
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        if (xu < -8388607 || xu > 8388607) {
            g->n_act = -1;
            g->bias3_ok = 0;
            return;
        }
        __m128i vp = _mm_srav_epi32(_mm_set1_epi32(xu), shv);
        __m128i vn = _mm_sub_epi32(vzero, vp);
        __m128i bp = _mm_add_epi32(vp, vbias);
        __m128i bn = _mm_add_epi32(vn, vbias);
        _mm_storeu_si128((__m128i*)(dst +  0), _mm_or_si128(_mm_shuffle_epi8(bp, z0p), _mm_shuffle_epi8(bn, z0n)));
        _mm_storeu_si128((__m128i*)(dst + 16), _mm_or_si128(_mm_shuffle_epi8(bp, z1p), _mm_shuffle_epi8(bn, z1n)));
        _mm_storeu_si128((__m128i*)(dst + 32), _mm_or_si128(b2m, _mm_or_si128(_mm_shuffle_epi8(bp, z2p), _mm_shuffle_epi8(bn, z2n))));
        dst += 48;
        g->act_u[na++] = (uint8_t)u;
    }
    g->n_act = na;
    g->bias3_ok = 1;
}

static inline void arkm_avx2_combine_transpose_store_s8(
    __m128i p0_01, __m128i p1_01, __m128i p2_01,
    __m128i p0_23, __m128i p1_23, __m128i p2_23,
    __m128i vbias, int32_t* out_base
) {
    __m128i l0 = _mm_sub_epi32(_mm_add_epi32(_mm_cvtepu16_epi32(p0_01),
                 _mm_add_epi32(_mm_slli_epi32(_mm_cvtepu16_epi32(p1_01), 8),
                               _mm_slli_epi32(_mm_cvtepu16_epi32(p2_01), 16))), vbias);
    __m128i l1 = _mm_sub_epi32(_mm_add_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p0_01, 8)),
                 _mm_add_epi32(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p1_01, 8)), 8),
                               _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p2_01, 8)), 16))), vbias);
    __m128i l2 = _mm_sub_epi32(_mm_add_epi32(_mm_cvtepu16_epi32(p0_23),
                 _mm_add_epi32(_mm_slli_epi32(_mm_cvtepu16_epi32(p1_23), 8),
                               _mm_slli_epi32(_mm_cvtepu16_epi32(p2_23), 16))), vbias);
    __m128i l3 = _mm_sub_epi32(_mm_add_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p0_23, 8)),
                 _mm_add_epi32(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p1_23, 8)), 8),
                               _mm_slli_epi32(_mm_cvtepu16_epi32(_mm_srli_si128(p2_23, 8)), 16))), vbias);
    __m128i t0 = _mm_unpacklo_epi32(l0, l1);
    __m128i t1 = _mm_unpackhi_epi32(l0, l1);
    __m128i t2 = _mm_unpacklo_epi32(l2, l3);
    __m128i t3 = _mm_unpackhi_epi32(l2, l3);
    _mm_storeu_si128((__m128i*)(out_base +  0), _mm_unpacklo_epi64(t0, t2));
    _mm_storeu_si128((__m128i*)(out_base +  8), _mm_unpackhi_epi64(t0, t2));
    _mm_storeu_si128((__m128i*)(out_base + 16), _mm_unpacklo_epi64(t1, t3));
    _mm_storeu_si128((__m128i*)(out_base + 24), _mm_unpackhi_epi64(t1, t3));
}

ARKM_NOINLINE
static void arkm_tile32_tbl3_bias_avx2(
    const ArkTblGroupBias3_48* g, const uint32_t* w_tile_u32, int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        memset(out_acc32, 0, 32 * sizeof(int32_t));
        return;
    }
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    const __m256i z256 = _mm256_setzero_si256();
    __m256i e0 = z256, o0 = z256, e1 = z256, o1 = z256, e2 = z256, o2 = z256;
    const uint8_t* tp = g->t[0];
    if (na == 64) {
        const uint8_t* wp = (const uint8_t*)w_tile_u32;
        for (int32_t i = 0; i < 64; ++i) {
            __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)wp));
            wp += 16;
            __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
            __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
            __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
            __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
            tp += 48;
            __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
            __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
            __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
            e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
            o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
            e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
            o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
            e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
            o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
        }
    } else {
        for (int32_t i = 0; i < na; ++i) {
            __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(w_tile_u32 + ((size_t)g->act_u[i] << 2))));
            __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
            __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
            __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
            __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
            tp += 48;
            __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
            __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
            __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
            e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
            o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
            e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
            o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
            e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
            o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
        }
    }
    __m256i p0_lo = _mm256_unpacklo_epi16(e0, o0), p0_hi = _mm256_unpackhi_epi16(e0, o0);
    __m256i p1_lo = _mm256_unpacklo_epi16(e1, o1), p1_hi = _mm256_unpackhi_epi16(e1, o1);
    __m256i p2_lo = _mm256_unpacklo_epi16(e2, o2), p2_hi = _mm256_unpackhi_epi16(e2, o2);
    __m128i vbias = _mm_set1_epi32((int32_t)((uint32_t)na << 23));
    arkm_avx2_combine_transpose_store_s8(
        _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
        _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
        vbias, out_acc32 + 0);
    arkm_avx2_combine_transpose_store_s8(
        _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
        _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
        vbias, out_acc32 + 4);
}

/* `arkond v3.19`: `wide256` (`128 B/u`) Split-Half (`4` tiles = `128` cols) Biased 3-Plane
 * `x86_64 AVX2` `vpshufb` `0-MUL` Twin (`0`-bit exact! Compiler barrier blocks GCC `rep stosq` emission!). */
ARKM_NOINLINE
static void arkm_tile256_wide_tbl3_bias_avx2(
    const ArkTblGroupBias3_48* g, const uint8_t* w_blk128, int32_t half, int32_t* out_acc128
) {
    int32_t na = g->n_act;
    const __m256i z256 = _mm256_setzero_si256();
    if (na <= 0) {
        for (int32_t k = 0; k < 128; k += 8) {
            _mm256_storeu_si256((__m256i*)(out_acc128 + k), z256);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    __m128i vbias = _mm_set1_epi32((int32_t)((uint32_t)na << 23));
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        __m256i e0 = z256, o0 = z256, e1 = z256, o1 = z256, e2 = z256, o2 = z256;
        const uint8_t* tp = g->t[0];
        const uint8_t* base_t = base_h + ((size_t)tk_l << 4);
        if (na == 64) {
            const uint8_t* wp = base_t;
            for (int32_t i = 0; i < 64; ++i, wp += 128, tp += 48) {
                __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)wp));
                __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
                __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
                __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
                __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
                __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
                __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
                __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
                e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
                o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
                e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
                o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
                e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
                o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
            }
        } else {
            for (int32_t i = 0; i < na; ++i, tp += 48) {
                __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(base_t + ((size_t)g->act_u[i] << 7))));
                __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
                __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
                __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
                __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
                __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
                __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
                __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
                e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
                o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
                e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
                o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
                e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
                o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
            }
        }
        __m256i p0_lo = _mm256_unpacklo_epi16(e0, o0), p0_hi = _mm256_unpackhi_epi16(e0, o0);
        __m256i p1_lo = _mm256_unpacklo_epi16(e1, o1), p1_hi = _mm256_unpackhi_epi16(e1, o1);
        __m256i p2_lo = _mm256_unpacklo_epi16(e2, o2), p2_hi = _mm256_unpackhi_epi16(e2, o2);
        int32_t* o = out_acc128 + ((size_t)tk_l << 5);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
            _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
            vbias, o + 0);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
            _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
            vbias, o + 4);
    }
}

/* `arkond v3.24` (`P1`): 1-Pass `T=2` `dense64` `x86_64 AVX2` `vpshufb` `0-MUL` Parity Kernels (`12` acc YMMs + `4` temp YMMs = `16` YMMs, `0` spills!) */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_dense64_t2_avx2(
    const ArkTblGroupBias3_48* g0,
    const ArkTblGroupBias3_48* g1,
    const uint8_t* w_tile_u8,
    int32_t* out_acc32_0,
    int32_t* out_acc32_1
) {
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    const __m256i z256 = _mm256_setzero_si256();
    __m256i a0_e0 = z256, a0_o0 = z256, a0_e1 = z256, a0_o1 = z256, a0_e2 = z256, a0_o2 = z256;
    __m256i a1_e0 = z256, a1_o0 = z256, a1_e1 = z256, a1_o1 = z256, a1_e2 = z256, a1_o2 = z256;
    const uint8_t* wp  = w_tile_u8;
    const uint8_t* tp0 = g0->t[0];
    const uint8_t* tp1 = g1->t[0];
    for (int32_t i = 0; i < 64; ++i, wp += 16, tp0 += 48, tp1 += 48) {
        __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)wp));
        __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), _mm256_set1_epi8(0x0F));
        #define ARKM_AVX2_T2_PLANE(OFF, P) do { \
            __m256i b0_ = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp0 + (OFF)))), nlh); \
            a0_e##P = _mm256_add_epi16(a0_e##P, _mm256_and_si256(b0_, m_lo)); \
            a0_o##P = _mm256_add_epi16(a0_o##P, _mm256_srli_epi16(b0_, 8)); \
            __m256i b1_ = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp1 + (OFF)))), nlh); \
            a1_e##P = _mm256_add_epi16(a1_e##P, _mm256_and_si256(b1_, m_lo)); \
            a1_o##P = _mm256_add_epi16(a1_o##P, _mm256_srli_epi16(b1_, 8)); \
        } while (0)
        ARKM_AVX2_T2_PLANE(0,  0);
        ARKM_AVX2_T2_PLANE(16, 1);
        ARKM_AVX2_T2_PLANE(32, 2);
        #undef ARKM_AVX2_T2_PLANE
    }
    __m128i vbias = _mm_set1_epi32((int32_t)(64u << 23));
    {
        __m256i p0_lo = _mm256_unpacklo_epi16(a0_e0, a0_o0), p0_hi = _mm256_unpackhi_epi16(a0_e0, a0_o0);
        __m256i p1_lo = _mm256_unpacklo_epi16(a0_e1, a0_o1), p1_hi = _mm256_unpackhi_epi16(a0_e1, a0_o1);
        __m256i p2_lo = _mm256_unpacklo_epi16(a0_e2, a0_o2), p2_hi = _mm256_unpackhi_epi16(a0_e2, a0_o2);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
            _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
            vbias, out_acc32_0 + 0);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
            _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
            vbias, out_acc32_0 + 4);
    }
    {
        __m256i p0_lo = _mm256_unpacklo_epi16(a1_e0, a1_o0), p0_hi = _mm256_unpackhi_epi16(a1_e0, a1_o0);
        __m256i p1_lo = _mm256_unpacklo_epi16(a1_e1, a1_o1), p1_hi = _mm256_unpackhi_epi16(a1_e1, a1_o1);
        __m256i p2_lo = _mm256_unpacklo_epi16(a1_e2, a1_o2), p2_hi = _mm256_unpackhi_epi16(a1_e2, a1_o2);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
            _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
            vbias, out_acc32_1 + 0);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
            _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
            vbias, out_acc32_1 + 4);
    }
}

ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_dense64_t2_avx2(
    const ArkTblGroupBias3_48* g0,
    const ArkTblGroupBias3_48* g1,
    const uint8_t* w_blk128,
    int32_t half,
    int32_t* out_acc128_0,
    int32_t* out_acc128_1
) {
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    const __m256i z256 = _mm256_setzero_si256();
    __m128i vbias = _mm_set1_epi32((int32_t)(64u << 23));
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        __m256i a0_e0 = z256, a0_o0 = z256, a0_e1 = z256, a0_o1 = z256, a0_e2 = z256, a0_o2 = z256;
        __m256i a1_e0 = z256, a1_o0 = z256, a1_e1 = z256, a1_o1 = z256, a1_e2 = z256, a1_o2 = z256;
        const uint8_t* tp0 = g0->t[0];
        const uint8_t* tp1 = g1->t[0];
        const uint8_t* wp  = base_h + ((size_t)tk_l << 4);
        for (int32_t i = 0; i < 64; ++i, wp += 128, tp0 += 48, tp1 += 48) {
            __m256i w2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)wp));
            __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), _mm256_set1_epi8(0x0F));
            #define ARKM_AVX2_W256_T2_PLANE(OFF, P) do { \
                __m256i b0_ = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp0 + (OFF)))), nlh); \
                a0_e##P = _mm256_add_epi16(a0_e##P, _mm256_and_si256(b0_, m_lo)); \
                a0_o##P = _mm256_add_epi16(a0_o##P, _mm256_srli_epi16(b0_, 8)); \
                __m256i b1_ = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp1 + (OFF)))), nlh); \
                a1_e##P = _mm256_add_epi16(a1_e##P, _mm256_and_si256(b1_, m_lo)); \
                a1_o##P = _mm256_add_epi16(a1_o##P, _mm256_srli_epi16(b1_, 8)); \
            } while (0)
            ARKM_AVX2_W256_T2_PLANE(0,  0);
            ARKM_AVX2_W256_T2_PLANE(16, 1);
            ARKM_AVX2_W256_T2_PLANE(32, 2);
            #undef ARKM_AVX2_W256_T2_PLANE
        }
        int32_t* o0 = out_acc128_0 + ((size_t)tk_l << 5);
        int32_t* o1 = out_acc128_1 + ((size_t)tk_l << 5);
        {
            __m256i p0_lo = _mm256_unpacklo_epi16(a0_e0, a0_o0), p0_hi = _mm256_unpackhi_epi16(a0_e0, a0_o0);
            __m256i p1_lo = _mm256_unpacklo_epi16(a0_e1, a0_o1), p1_hi = _mm256_unpackhi_epi16(a0_e1, a0_o1);
            __m256i p2_lo = _mm256_unpacklo_epi16(a0_e2, a0_o2), p2_hi = _mm256_unpackhi_epi16(a0_e2, a0_o2);
            arkm_avx2_combine_transpose_store_s8(
                _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
                _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
                vbias, o0 + 0);
            arkm_avx2_combine_transpose_store_s8(
                _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
                _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
                vbias, o0 + 4);
        }
        {
            __m256i p0_lo = _mm256_unpacklo_epi16(a1_e0, a1_o0), p0_hi = _mm256_unpackhi_epi16(a1_e0, a1_o0);
            __m256i p1_lo = _mm256_unpacklo_epi16(a1_e1, a1_o1), p1_hi = _mm256_unpackhi_epi16(a1_e1, a1_o1);
            __m256i p2_lo = _mm256_unpacklo_epi16(a1_e2, a1_o2), p2_hi = _mm256_unpackhi_epi16(a1_e2, a1_o2);
            arkm_avx2_combine_transpose_store_s8(
                _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
                _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
                vbias, o1 + 0);
            arkm_avx2_combine_transpose_store_s8(
                _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
                _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
                vbias, o1 + 4);
        }
    }
}
#endif

/* `x86_64 AVX2` `0-MUL` Twin (`_mm256_srav_epi32` + bitwise mask/xor/add/sub, `0` `imul`/`pmull`, `0` FP!).
 * Produces `100.000000%` bit-identical `out_acc32[0..31]` to `ARM64 NEON` and `Scalar C11`. */
ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_avx2(
    const int32_t* x_grp,
    const uint32_t* w_tile_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
#if ARKM_HAS_AVX2
    __m256i acc01 = _mm256_setzero_si256();
    __m256i acc23 = _mm256_setzero_si256();
    __m256i acc45 = _mm256_setzero_si256();
    __m256i acc67 = _mm256_setzero_si256();

    const __m256i v_pre01 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i m03     = _mm256_set1_epi32(3);
    const __m256i m04     = _mm256_set1_epi32(4);
    const __m256i m08     = _mm256_set1_epi32(8);

    #define ARKM_AVX2_NIB_ACC(ACC_V, W_S) do { \
        __m256i k_   = _mm256_and_si256((W_S), m03); \
        __m256i nz_b = _mm256_and_si256((W_S), m04); \
        __m256i sg_b = _mm256_and_si256((W_S), m08); \
        __m256i nzm_ = _mm256_cmpeq_epi32(nz_b, m04); \
        __m256i ctl_ = _mm256_and_si256(_mm256_sub_epi32(nz_b, sg_b), nzm_); \
        __m256i sh_  = _mm256_srav_epi32(vx, k_); \
        (ACC_V)      = _mm256_add_epi32((ACC_V), _mm256_sign_epi32(sh_, ctl_)); \
    } while (0)

    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        __m256i vx = _mm256_set1_epi32(xu);
        __m128i w128 = _mm_loadu_si128((const __m128i*)(w_tile_u32 + ((size_t)u << 2)));
        __m256i w256 = _mm256_broadcastsi128_si256(w128);
        __m256i ws01 = _mm256_srlv_epi32(w256, v_pre01);
        ARKM_AVX2_NIB_ACC(acc01, ws01);
        ARKM_AVX2_NIB_ACC(acc23, _mm256_srli_epi32(ws01, 8));
        ARKM_AVX2_NIB_ACC(acc45, _mm256_srli_epi32(ws01, 16));
        ARKM_AVX2_NIB_ACC(acc67, _mm256_srli_epi32(ws01, 24));
    }
    #undef ARKM_AVX2_NIB_ACC

    _mm256_storeu_si256((__m256i*)(out_acc32 +  0), acc01);
    _mm256_storeu_si256((__m256i*)(out_acc32 +  8), acc23);
    _mm256_storeu_si256((__m256i*)(out_acc32 + 16), acc45);
    _mm256_storeu_si256((__m256i*)(out_acc32 + 24), acc67);
#else
    arkon_q18_power_tile32_dot64_scalar(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#endif
}

/* ============================================================================
 * `arkond v1.0.30`: `RISC-V 64` (`RV64GC` + Runtime-Dispatched Ratified `RVV 1.0` `vrgather.vv` `0-MUL` Twin)
 *   - Base binary targets `-march=rv64gc -mabi=lp64d -mstrict-align` (`100%` `SIGILL`-free on T-Head `TH1520 C910`
 *     where draft `RVV 0.7.1` is disabled in Linux due to `GhostWrite`, and `0` misaligned SBI traps on `U74`/`C910`).
 *   - Ratified `RVV 1.0` `0-MUL` kernels use scoped `.option push; .option arch, +v; ... .option pop` (`VLEN`-agnostic
 *     across `VLEN = 128`, `256` on `SpacemiT K1 X60`, `512+`), dispatched via Linux `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`).
 * ============================================================================ */
#if ARKM_HAS_RVV10 && defined(__linux__)
static int arkm_ci_contains_ascii(const char* hay, size_t n, const char* needle) {
    size_t m = 0u;
    while (needle[m] != '\0') m++;
    if (m == 0u || n < m) return 0;
    for (size_t i = 0u; i + m <= n; ++i) {
        size_t j = 0u;
        for (; j < m; ++j) {
            unsigned char c = (unsigned char)hay[i + j];
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (c != (unsigned char)needle[j]) break;
        }
        if (j == m) return 1;
    }
    return 0;
}
#endif

ARKM_API int32_t arkon_q18_has_rvv10(void) {
#if ARKM_HAS_RVV10 && defined(__linux__)
    static int32_t s_cached = 0; /* 0 = unprobed, 1 = no RVV 1.0, 2 = ratified RVV 1.0 */
    int32_t cur = __atomic_load_n(&s_cached, __ATOMIC_ACQUIRE);
    if (cur != 0) return (cur == 2) ? 1 : 0;

    const char* env_sc = getenv("ARKOND_FORCE_SCALAR");
    if (env_sc && env_sc[0] == '1') {
        __atomic_store_n(&s_cached, 1, __ATOMIC_RELEASE);
        return 0;
    }
    const char* env_rv = getenv("ARKOND_FORCE_RVV10");
    if (env_rv && env_rv[0] == '1') {
        __atomic_store_n(&s_cached, 2, __ATOMIC_RELEASE);
        return 1;
    }

    /* Primary Linux 6.4+ check: `__NR_riscv_hwprobe` (258), `RISCV_HWPROBE_KEY_IMA_EXT_0` (4), `RISCV_HWPROBE_IMA_V` (1<<2).
     * Authoritatively reports `0` on T-Head `TH1520 C910` (`RVV 0.7.1` / `GhostWrite`) and `1` on `SpacemiT K1 X60` (`RVV 1.0`). */
    struct {
        int64_t  key;
        uint64_t value;
    } pair;
    pair.key = 4;
    pair.value = 0ULL;
    {
        register long a0 __asm__("a0") = (long)(uintptr_t)&pair;
        register long a1 __asm__("a1") = 1L;
        register long a2 __asm__("a2") = 0L;
        register long a3 __asm__("a3") = 0L;
        register long a4 __asm__("a4") = 0L;
        register long a7 __asm__("a7") = 258L;
        __asm__ __volatile__(
            "ecall"
            : "+r"(a0)
            : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a7)
            : "memory"
        );
        if (a0 == 0L) {
            int32_t ok = ((pair.value & (1ULL << 2)) != 0ULL) ? 1 : 0;
            __atomic_store_n(&s_cached, ok ? 2 : 1, __ATOMIC_RELEASE);
            return ok;
        }
    }

    /* Fallback when `riscv_hwprobe` returns `-ENOSYS` (e.g. older kernel or user-mode QEMU):
     * block pre-ratified T-Head `XTheadVector 0.7.1` cores before inspecting `AT_HWCAP` `'V'`. */
    {
        int fd = open("/proc/cpuinfo", O_RDONLY);
        if (fd >= 0) {
            char buf[4096];
            ssize_t nr = read(fd, buf, sizeof(buf) - 1u);
            close(fd);
            if (nr > 0) {
                size_t n = (size_t)nr;
                buf[n] = '\0';
                if (arkm_ci_contains_ascii(buf, n, "thead") ||
                    arkm_ci_contains_ascii(buf, n, "xthead") ||
                    arkm_ci_contains_ascii(buf, n, "th1520") ||
                    arkm_ci_contains_ascii(buf, n, "c910") ||
                    arkm_ci_contains_ascii(buf, n, "c906") ||
                    arkm_ci_contains_ascii(buf, n, "c920") ||
                    arkm_ci_contains_ascii(buf, n, "cpu-vector") ||
                    arkm_ci_contains_ascii(buf, n, "0.7.1")) {
                    __atomic_store_n(&s_cached, 1, __ATOMIC_RELEASE);
                    return 0;
                }
            }
        }
    }
    {
        unsigned long hwcap = getauxval(16UL /* AT_HWCAP */);
        int32_t ok = ((hwcap & (1UL << ('V' - 'A'))) != 0UL) ? 1 : 0;
        __atomic_store_n(&s_cached, ok ? 2 : 1, __ATOMIC_RELEASE);
        return ok;
    }
#else
    return 0;
#endif
}

static ARKM_FORCEINLINE int32_t arkm_runtime_use_tbl3(int32_t force_scalar) {
    if (force_scalar) return 0;
#if ARKM_HAS_NEON || ARKM_HAS_AVX2
    return 1;
#elif ARKM_HAS_RVV10
    return arkon_q18_has_rvv10();
#else
    return 0;
#endif
}

#if ARKM_HAS_RVV10
static void arkm_build_tbl_bias3_rv64_48(
    const int32_t* x_grp, int32_t group_len, int32_t use_zero_skip, ArkTblGroupBias3_48* g
) {
    int32_t na = 0;
    uint8_t* dst = g->t[0];
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu = x_grp[u];
        if (use_zero_skip && xu == 0) continue;
        if (xu < -8388607 || xu > 8388607) {
            g->n_act = -1;
            g->bias3_ok = 0;
            return;
        }
        memset(dst, 0, 32u);
        dst[32] = 0x80u; dst[33] = 0x80u; dst[34] = 0x80u; dst[35] = 0x80u;
        dst[40] = 0x80u; dst[41] = 0x80u; dst[42] = 0x80u; dst[43] = 0x80u;
        for (int k = 0; k < 4; ++k) {
            int32_t pk = arkm_ashr32(xu, k);
            uint32_t bp = (uint32_t)(pk + 8388608);
            uint32_t bn = (uint32_t)(-pk + 8388608);
            dst[ 4 + k] = (uint8_t)(bp & 0xFFu);
            dst[20 + k] = (uint8_t)((bp >> 8) & 0xFFu);
            dst[36 + k] = (uint8_t)((bp >> 16) & 0xFFu);
            dst[12 + k] = (uint8_t)(bn & 0xFFu);
            dst[28 + k] = (uint8_t)((bn >> 8) & 0xFFu);
            dst[44 + k] = (uint8_t)((bn >> 16) & 0xFFu);
        }
        dst += 48u;
        g->act_u[na++] = (uint8_t)u;
    }
    g->n_act = na;
    g->bias3_ok = 1;
}

/* `VLEN`-agnostic (`VLEN = 128`, `256` on `SpacemiT K1 X60`, `512+`) ratified `RVV 1.0` `vrgather.vv + vwaddu.wv`
 * 3-plane `0-MUL` accumulator (`vl = 16` fixed -> `100.000%` independent of hardware `VLEN >= 128`!). */
static ARKM_FORCEINLINE void arkm_rvv10_tbl3_exec32(
    int32_t na,
    const uint8_t* tp_in,
    const uint8_t* w_base,
    const uint8_t* act_u,
    size_t param_stride_or_shift,
    int32_t* out_acc32
) {
    static const uint32_t ARKM_ALIGN64 perm16[16] = {
        0u, 4u, 8u, 12u,  1u, 5u, 9u, 13u,  2u, 6u, 10u, 14u,  3u, 7u, 11u, 15u
    };
    ARKM_ALIGN64 int32_t tmp32[32];
    int32_t bias32 = (int32_t)((uint32_t)na << 23);
    int64_t rem = (int64_t)na;
    const uint8_t* tp = tp_in;
    const uint8_t* wp = w_base;
    const uint8_t* ap = act_u;
    int32_t* tlo = tmp32;
    int32_t* thi = tmp32 + 16;
    int32_t* outp = out_acc32;
    uint64_t s0 = 0ULL, s1 = 0ULL;

    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli    zero, 16, e16, m2, ta, ma\n\t"
        "vmv.v.i     v8, 0\n\t"
        "vmv.v.i     v10, 0\n\t"
        "vmv.v.i     v12, 0\n\t"
        "vmv.v.i     v14, 0\n\t"
        "vmv.v.i     v16, 0\n\t"
        "vmv.v.i     v18, 0\n\t"
        "vsetivli    zero, 16, e8, m1, ta, ma\n\t"
        "1:\n\t"
        "beqz        %[ap], 2f\n\t"
        "lbu         %[s1], 0(%[ap])\n\t"
        "addi        %[ap], %[ap], 1\n\t"
        "sll         %[s1], %[s1], %[prm]\n\t"
        "add         %[s0], %[wp], %[s1]\n\t"
        "j           3f\n\t"
        "2:\n\t"
        "mv          %[s0], %[wp]\n\t"
        "add         %[wp], %[wp], %[prm]\n\t"
        "3:\n\t"
        "vle8.v      v0, (%[s0])\n\t"
        "vand.vi     v1, v0, 15\n\t"
        "vsrl.vi     v2, v0, 4\n\t"
        "vle8.v      v3, (%[tp])\n\t"
        "addi        %[tp], %[tp], 16\n\t"
        "vle8.v      v4, (%[tp])\n\t"
        "addi        %[tp], %[tp], 16\n\t"
        "vle8.v      v5, (%[tp])\n\t"
        "addi        %[tp], %[tp], 16\n\t"
        "vrgather.vv v6, v3, v1\n\t"
        "vrgather.vv v7, v3, v2\n\t"
        "vwaddu.wv   v8, v8, v6\n\t"
        "vwaddu.wv   v14, v14, v7\n\t"
        "vrgather.vv v6, v4, v1\n\t"
        "vrgather.vv v7, v4, v2\n\t"
        "vwaddu.wv   v10, v10, v6\n\t"
        "vwaddu.wv   v16, v16, v7\n\t"
        "vrgather.vv v6, v5, v1\n\t"
        "vrgather.vv v7, v5, v2\n\t"
        "vwaddu.wv   v12, v12, v6\n\t"
        "vwaddu.wv   v18, v18, v7\n\t"
        "addi        %[rem], %[rem], -1\n\t"
        "bnez        %[rem], 1b\n\t"
        "vsetivli    zero, 16, e32, m4, ta, ma\n\t"
        "vle32.v     v28, (%[perm])\n\t"
        "vzext.vf2   v20, v8\n\t"
        "vzext.vf2   v24, v10\n\t"
        "vsll.vi     v24, v24, 8\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vzext.vf2   v24, v12\n\t"
        "vsll.vi     v24, v24, 16\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vsub.vx     v20, v20, %[bias]\n\t"
        "vrgather.vv v24, v20, v28\n\t"
        "vse32.v     v24, (%[tlo])\n\t"
        "vzext.vf2   v20, v14\n\t"
        "vzext.vf2   v24, v16\n\t"
        "vsll.vi     v24, v24, 8\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vzext.vf2   v24, v18\n\t"
        "vsll.vi     v24, v24, 16\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vsub.vx     v20, v20, %[bias]\n\t"
        "vrgather.vv v24, v20, v28\n\t"
        "vse32.v     v24, (%[thi])\n\t"
        "vsetivli    zero, 4, e32, m1, ta, ma\n\t"
        "li          %[rem], 4\n\t"
        "4:\n\t"
        "vle32.v     v0, (%[tlo])\n\t"
        "vle32.v     v1, (%[thi])\n\t"
        "addi        %[tlo], %[tlo], 16\n\t"
        "addi        %[thi], %[thi], 16\n\t"
        "vse32.v     v0, (%[outp])\n\t"
        "addi        %[outp], %[outp], 16\n\t"
        "vse32.v     v1, (%[outp])\n\t"
        "addi        %[outp], %[outp], 16\n\t"
        "addi        %[rem], %[rem], -1\n\t"
        "bnez        %[rem], 4b\n\t"
        ".option pop\n\t"
        : [rem]  "+&r"(rem),
          [tp]   "+&r"(tp),
          [wp]   "+&r"(wp),
          [ap]   "+&r"(ap),
          [tlo]  "+&r"(tlo),
          [thi]  "+&r"(thi),
          [outp] "+&r"(outp),
          [s0]   "=&r"(s0),
          [s1]   "=&r"(s1)
        : [prm]  "r"(param_stride_or_shift),
          [perm] "r"(perm16),
          [bias] "r"((int64_t)bias32)
        : "memory"
    );
}

/* Exported Default-DENY Positive-Allowlist Audited `RVV 1.0` `vrgather.vv` `0-MUL` `32-col` Kernel! */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_rvv10(
    const ArkTblGroupBias3_48* g, const uint32_t* w_tile_u32, int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        for (int32_t k = 0; k < 32; ++k) {
            out_acc32[k] = 0;
            __asm__ __volatile__("" ::: "memory");
        }
        return;
    }
    if (na == 64) {
        arkm_rvv10_tbl3_exec32(64, g->t[0], (const uint8_t*)w_tile_u32, NULL, 16u, out_acc32);
    } else {
        arkm_rvv10_tbl3_exec32(na, g->t[0], (const uint8_t*)w_tile_u32, g->act_u, 4u, out_acc32);
    }
}

/* Exported Default-DENY Positive-Allowlist Audited `RVV 1.0` `vrgather.vv` `0-MUL` `wide256` Split-Half (`128` cols) Kernel! */
ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_rvv10(
    const ArkTblGroupBias3_48* g, const uint8_t* w_blk128, int32_t half, int32_t* out_acc128
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        for (int32_t k = 0; k < 128; ++k) {
            out_acc128[k] = 0;
            __asm__ __volatile__("" ::: "memory");
        }
        return;
    }
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        const uint8_t* base_t = base_h + ((size_t)tk_l << 4);
        int32_t* o = out_acc128 + ((size_t)tk_l << 5);
        if (na == 64) {
            arkm_rvv10_tbl3_exec32(64, g->t[0], base_t, NULL, 128u, o);
        } else {
            arkm_rvv10_tbl3_exec32(na, g->t[0], base_t, g->act_u, 7u, o);
        }
    }
}

/* `VLEN`-agnostic (`VLEN >= 128`) `RVV 1.0` 3-plane combine & 4x4 interleave epilogue for `raw6[6][16]` (`0-MUL`). */
static ARKM_FORCEINLINE void arkm_rvv10_combine_planes_to_out32(
    const uint16_t raw6[6 * 16],
    int32_t bias32,
    int32_t* out_acc32
) {
    static const uint32_t ARKM_ALIGN64 perm16[16] = {
        0u, 4u, 8u, 12u,  1u, 5u, 9u, 13u,  2u, 6u, 10u, 14u,  3u, 7u, 11u, 15u
    };
    ARKM_ALIGN64 int32_t tmp32[32];
    const uint16_t* rp = raw6;
    int32_t* tlo = tmp32;
    int32_t* thi = tmp32 + 16;
    int32_t* outp = out_acc32;
    int64_t rem = 4;

    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli    zero, 16, e16, m2, ta, ma\n\t"
        "vle16.v     v8, (%[rp])\n\t"
        "addi        %[rp], %[rp], 32\n\t"
        "vle16.v     v10, (%[rp])\n\t"
        "addi        %[rp], %[rp], 32\n\t"
        "vle16.v     v12, (%[rp])\n\t"
        "addi        %[rp], %[rp], 32\n\t"
        "vle16.v     v14, (%[rp])\n\t"
        "addi        %[rp], %[rp], 32\n\t"
        "vle16.v     v16, (%[rp])\n\t"
        "addi        %[rp], %[rp], 32\n\t"
        "vle16.v     v18, (%[rp])\n\t"
        "vsetivli    zero, 16, e32, m4, ta, ma\n\t"
        "vle32.v     v28, (%[perm])\n\t"
        "vzext.vf2   v20, v8\n\t"
        "vzext.vf2   v24, v10\n\t"
        "vsll.vi     v24, v24, 8\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vzext.vf2   v24, v12\n\t"
        "vsll.vi     v24, v24, 16\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vsub.vx     v20, v20, %[bias]\n\t"
        "vrgather.vv v24, v20, v28\n\t"
        "vse32.v     v24, (%[tlo])\n\t"
        "vzext.vf2   v20, v14\n\t"
        "vzext.vf2   v24, v16\n\t"
        "vsll.vi     v24, v24, 8\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vzext.vf2   v24, v18\n\t"
        "vsll.vi     v24, v24, 16\n\t"
        "vadd.vv     v20, v20, v24\n\t"
        "vsub.vx     v20, v20, %[bias]\n\t"
        "vrgather.vv v24, v20, v28\n\t"
        "vse32.v     v24, (%[thi])\n\t"
        "vsetivli    zero, 4, e32, m1, ta, ma\n\t"
        "1:\n\t"
        "vle32.v     v0, (%[tlo])\n\t"
        "vle32.v     v1, (%[thi])\n\t"
        "addi        %[tlo], %[tlo], 16\n\t"
        "addi        %[thi], %[thi], 16\n\t"
        "vse32.v     v0, (%[outp])\n\t"
        "addi        %[outp], %[outp], 16\n\t"
        "vse32.v     v1, (%[outp])\n\t"
        "addi        %[outp], %[outp], 16\n\t"
        "addi        %[rem], %[rem], -1\n\t"
        "bnez        %[rem], 1b\n\t"
        ".option pop\n\t"
        : [rp]   "+&r"(rp),
          [tlo]  "+&r"(tlo),
          [thi]  "+&r"(thi),
          [outp] "+&r"(outp),
          [rem]  "+&r"(rem)
        : [perm] "r"(perm16),
          [bias] "r"((int64_t)bias32)
        : "memory"
    );
}

/* Weight-stationary 2-token dense `na == 64` `RVV 1.0` `vrgather.vv + vwaddu.wv` `0-MUL` core (loads `w` ONCE!). */
static ARKM_FORCEINLINE void arkm_rvv10_tbl3_exec32_dense64_t2(
    const uint8_t* tp0_in,
    const uint8_t* tp1_in,
    const uint8_t* w_base,
    size_t w_stride,
    int32_t* out0,
    int32_t* out1
) {
    ARKM_ALIGN64 uint16_t raw0[6 * 16];
    ARKM_ALIGN64 uint16_t raw1[6 * 16];
    const uint8_t* tp0 = tp0_in;
    const uint8_t* tp1 = tp1_in;
    const uint8_t* wp  = w_base;
    uint16_t* r0       = raw0;
    uint16_t* r1       = raw1;
    int64_t rem        = 64;

    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli    zero, 16, e16, m2, ta, ma\n\t"
        "vmv.v.i     v8, 0\n\t"
        "vmv.v.i     v10, 0\n\t"
        "vmv.v.i     v12, 0\n\t"
        "vmv.v.i     v14, 0\n\t"
        "vmv.v.i     v16, 0\n\t"
        "vmv.v.i     v18, 0\n\t"
        "vmv.v.i     v20, 0\n\t"
        "vmv.v.i     v22, 0\n\t"
        "vmv.v.i     v24, 0\n\t"
        "vmv.v.i     v26, 0\n\t"
        "vmv.v.i     v28, 0\n\t"
        "vmv.v.i     v30, 0\n\t"
        "vsetivli    zero, 16, e8, m1, ta, ma\n\t"
        "1:\n\t"
        "vle8.v      v0, (%[wp])\n\t"
        "add         %[wp], %[wp], %[str]\n\t"
        "vand.vi     v1, v0, 15\n\t"
        "vsrl.vi     v2, v0, 4\n\t"
        "vle8.v      v3, (%[tp0])\n\t"
        "addi        %[tp0], %[tp0], 16\n\t"
        "vle8.v      v4, (%[tp0])\n\t"
        "addi        %[tp0], %[tp0], 16\n\t"
        "vle8.v      v5, (%[tp0])\n\t"
        "addi        %[tp0], %[tp0], 16\n\t"
        "vrgather.vv v6, v3, v1\n\t"
        "vrgather.vv v7, v3, v2\n\t"
        "vwaddu.wv   v8, v8, v6\n\t"
        "vwaddu.wv   v14, v14, v7\n\t"
        "vrgather.vv v6, v4, v1\n\t"
        "vrgather.vv v7, v4, v2\n\t"
        "vwaddu.wv   v10, v10, v6\n\t"
        "vwaddu.wv   v16, v16, v7\n\t"
        "vrgather.vv v6, v5, v1\n\t"
        "vrgather.vv v7, v5, v2\n\t"
        "vwaddu.wv   v12, v12, v6\n\t"
        "vwaddu.wv   v18, v18, v7\n\t"
        "vle8.v      v3, (%[tp1])\n\t"
        "addi        %[tp1], %[tp1], 16\n\t"
        "vle8.v      v4, (%[tp1])\n\t"
        "addi        %[tp1], %[tp1], 16\n\t"
        "vle8.v      v5, (%[tp1])\n\t"
        "addi        %[tp1], %[tp1], 16\n\t"
        "vrgather.vv v6, v3, v1\n\t"
        "vrgather.vv v7, v3, v2\n\t"
        "vwaddu.wv   v20, v20, v6\n\t"
        "vwaddu.wv   v26, v26, v7\n\t"
        "vrgather.vv v6, v4, v1\n\t"
        "vrgather.vv v7, v4, v2\n\t"
        "vwaddu.wv   v22, v22, v6\n\t"
        "vwaddu.wv   v28, v28, v7\n\t"
        "vrgather.vv v6, v5, v1\n\t"
        "vrgather.vv v7, v5, v2\n\t"
        "vwaddu.wv   v24, v24, v6\n\t"
        "vwaddu.wv   v30, v30, v7\n\t"
        "addi        %[rem], %[rem], -1\n\t"
        "bnez        %[rem], 1b\n\t"
        "vsetivli    zero, 16, e16, m2, ta, ma\n\t"
        "vse16.v     v8, (%[r0])\n\t"
        "addi        %[r0], %[r0], 32\n\t"
        "vse16.v     v10, (%[r0])\n\t"
        "addi        %[r0], %[r0], 32\n\t"
        "vse16.v     v12, (%[r0])\n\t"
        "addi        %[r0], %[r0], 32\n\t"
        "vse16.v     v14, (%[r0])\n\t"
        "addi        %[r0], %[r0], 32\n\t"
        "vse16.v     v16, (%[r0])\n\t"
        "addi        %[r0], %[r0], 32\n\t"
        "vse16.v     v18, (%[r0])\n\t"
        "vse16.v     v20, (%[r1])\n\t"
        "addi        %[r1], %[r1], 32\n\t"
        "vse16.v     v22, (%[r1])\n\t"
        "addi        %[r1], %[r1], 32\n\t"
        "vse16.v     v24, (%[r1])\n\t"
        "addi        %[r1], %[r1], 32\n\t"
        "vse16.v     v26, (%[r1])\n\t"
        "addi        %[r1], %[r1], 32\n\t"
        "vse16.v     v28, (%[r1])\n\t"
        "addi        %[r1], %[r1], 32\n\t"
        "vse16.v     v30, (%[r1])\n\t"
        ".option pop\n\t"
        : [rem] "+&r"(rem),
          [tp0] "+&r"(tp0),
          [tp1] "+&r"(tp1),
          [wp]  "+&r"(wp),
          [r0]  "+&r"(r0),
          [r1]  "+&r"(r1)
        : [str] "r"(w_stride)
        : "memory"
    );
    const int32_t bias64 = (int32_t)(64u << 23);
    arkm_rvv10_combine_planes_to_out32(raw0, bias64, out0);
    arkm_rvv10_combine_planes_to_out32(raw1, bias64, out1);
}

/* Exported Default-DENY Positive-Allowlist Audited `RVV 1.0` Dense-64 `T2` `0-MUL` `32-col` Kernel! */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_dense64_t2_rvv10(
    const ArkTblGroupBias3_48* g0, const ArkTblGroupBias3_48* g1,
    const uint32_t* w_tile_u32, int32_t* out0, int32_t* out1
) {
    arkm_rvv10_tbl3_exec32_dense64_t2(g0->t[0], g1->t[0], (const uint8_t*)w_tile_u32, 16u, out0, out1);
}

/* Exported Default-DENY Positive-Allowlist Audited `RVV 1.0` Dense-64 `T2` `0-MUL` `wide256` Split-Half (`128` cols) Kernel! */
ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_dense64_t2_rvv10(
    const ArkTblGroupBias3_48* g0, const ArkTblGroupBias3_48* g1,
    const uint8_t* w_blk128, int32_t half, int32_t* out0_128, int32_t* out1_128
) {
    const uint8_t* base_h = w_blk128 + ((size_t)half << 6);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
        size_t off = (size_t)tk_l << 5;
        arkm_rvv10_tbl3_exec32_dense64_t2(
            g0->t[0], g1->t[0], base_h + ((size_t)tk_l << 4), 128u, out0_128 + off, out1_128 + off);
    }
}
#endif

#if ARKM_HAS_TBL3
static ARKM_FORCEINLINE void arkm_build_tbl_bias3_auto48(
    const int32_t* x_grp, int32_t group_len, int32_t use_zero_skip, ArkTblGroupBias3_48* g
) {
#if ARKM_HAS_NEON
    arkm_build_tbl_bias3_neon48(x_grp, group_len, use_zero_skip, g);
#elif ARKM_HAS_AVX2
    arkm_build_tbl_bias3_avx2_48(x_grp, group_len, use_zero_skip, g);
#else
    arkm_build_tbl_bias3_rv64_48(x_grp, group_len, use_zero_skip, g);
#endif
}
#endif

/* `RISC-V 64 RVV 1.0` `0-MUL` Shift-Add Twin (`vsra.vv` + bitwise mask/xor/add/sub, `0` `mul*`/`vmul*`, `0` FP!).
 * Exact for ALL `2^32` `int32_t` activations (`|xu| > 8388607` fallback + standalone `0-MUL` kernel). */
ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_rvv10(
    const int32_t* x_grp,
    const uint32_t* w_tile_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
#if ARKM_HAS_RVV10
    const int32_t* xp = x_grp;
    const uint32_t* wp = w_tile_u32;
    int64_t rem = (int64_t)group_len;
    int32_t* outp = out_acc32;
    int64_t xu = 0;

    #define ARKM_RVV10_NIB_STEP(VACC) \
        "vand.vi  v18, v17, 3\n\t" \
        "vsra.vv  v21, v16, v18\n\t" \
        "vand.vi  v20, v17, 8\n\t" \
        "vsrl.vi  v20, v20, 3\n\t" \
        "vrsub.vi v20, v20, 0\n\t" \
        "vxor.vv  v21, v21, v20\n\t" \
        "vsub.vv  v21, v21, v20\n\t" \
        "vand.vi  v19, v17, 4\n\t" \
        "vsrl.vi  v19, v19, 2\n\t" \
        "vrsub.vi v19, v19, 0\n\t" \
        "vand.vv  v21, v21, v19\n\t" \
        "vadd.vv  " #VACC ", " #VACC ", v21\n\t"

    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli zero, 4, e32, m1, ta, ma\n\t"
        "vmv.v.i  v8, 0\n\t"
        "vmv.v.i  v9, 0\n\t"
        "vmv.v.i  v10, 0\n\t"
        "vmv.v.i  v11, 0\n\t"
        "vmv.v.i  v12, 0\n\t"
        "vmv.v.i  v13, 0\n\t"
        "vmv.v.i  v14, 0\n\t"
        "vmv.v.i  v15, 0\n\t"
        "blez     %[rem], 3f\n\t"
        "1:\n\t"
        "lw       %[xu], 0(%[xp])\n\t"
        "addi     %[xp], %[xp], 4\n\t"
        "beqz     %[zs], 2f\n\t"
        "beqz     %[xu], 4f\n\t"
        "2:\n\t"
        "vmv.v.x  v16, %[xu]\n\t"
        "vle32.v  v17, (%[wp])\n\t"
        ARKM_RVV10_NIB_STEP(v8)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v9)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v10)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v11)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v12)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v13)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v14)
        "vsrl.vi  v17, v17, 4\n\t"
        ARKM_RVV10_NIB_STEP(v15)
        "4:\n\t"
        "addi     %[wp], %[wp], 16\n\t"
        "addi     %[rem], %[rem], -1\n\t"
        "bnez     %[rem], 1b\n\t"
        "3:\n\t"
        "vse32.v  v8,  (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v9,  (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v10, (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v11, (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v12, (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v13, (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v14, (%[outp])\n\t"
        "addi     %[outp], %[outp], 16\n\t"
        "vse32.v  v15, (%[outp])\n\t"
        ".option pop\n\t"
        : [xp]   "+&r"(xp),
          [wp]   "+&r"(wp),
          [rem]  "+&r"(rem),
          [outp] "+&r"(outp),
          [xu]   "=&r"(xu)
        : [zs]   "r"((int64_t)use_zero_skip)
        : "memory"
    );
    #undef ARKM_RVV10_NIB_STEP
#else
    arkon_q18_power_tile32_dot64_scalar(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#endif
}

/* Precomputed `64-bit` group nonzero mask builder (eliminates `40x` redundant `xu==0` checks across output tiles!) */
static inline uint64_t arkm_group_nz_mask64(const int32_t* x_grp, int32_t group_len, int32_t use_zero_skip) {
    if (!use_zero_skip || group_len > 64) return 0xFFFFFFFFFFFFFFFFULL;
    uint64_t m = 0ULL;
    for (int32_t u = 0; u < group_len; ++u) {
        if (x_grp[u] != 0) m |= (1ULL << u);
    }
    return m;
}

static void arkm_build_all_group_nz_masks(
    const int32_t* x_td, int32_t T, int32_t d_in, int32_t gl, int32_t ng, int32_t use_zero_skip, uint64_t* out_masks
) {
    if (!use_zero_skip || gl > 64) {
        size_t n = (size_t)T * (size_t)ng;
        for (size_t i = 0; i < n; ++i) out_masks[i] = 0xFFFFFFFFFFFFFFFFULL;
        return;
    }
    for (int32_t t = 0; t < T; ++t) {
        const int32_t* xt = x_td + (size_t)t * (size_t)d_in;
        uint64_t* mt = out_masks + (size_t)t * (size_t)ng;
        for (int32_t b = 0; b < ng; ++b) {
            mt[b] = arkm_group_nz_mask64(xt + (size_t)b * (size_t)gl, gl, 1);
        }
    }
}

/* `arkond v3.1` Weight-Stationary `T2` Micro-Batch `0-MUL` Kernels (decode `wt` ONCE for 2 tokens, `0` spills!) */
ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_t2_scalar(
    const int32_t* x0_grp, const int32_t* x1_grp,
    const uint32_t* w_tile_u32, int32_t group_len,
    int32_t use_zero_skip, uint64_t nz_mask0, uint64_t nz_mask1,
    int32_t* out_acc0, int32_t* out_acc1
) {
    for (int c = 0; c < 32; ++c) { out_acc0[c] = 0; out_acc1[c] = 0; }
    if (use_zero_skip && group_len <= 64) {
        uint64_t both = nz_mask0 | nz_mask1;
        while (both != 0ULL) {
            int u = arkm_ctz64(both);
            both &= (both - 1ULL);
            if (u >= group_len) break;
            int32_t xu0 = x0_grp[u], xu1 = x1_grp[u];
            const uint32_t* wp = w_tile_u32 + ((size_t)u << 2);
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t word = wp[lane];
                for (int nib_i = 0; nib_i < 8; ++nib_i) {
                    uint32_t nib = (word >> (nib_i << 2)) & 0xFu;
                    if (!(nib & 4u)) continue;
                    int k = (int)(nib & 3u);
                    int32_t sg = (nib & 8u) ? -1 : 0;
                    int c = (nib_i << 2) + lane;
                    if (xu0 != 0) {
                        int32_t sh0 = arkm_ashr32(xu0, k);
                        out_acc0[c] += (sh0 ^ sg) - sg;
                    }
                    if (xu1 != 0) {
                        int32_t sh1 = arkm_ashr32(xu1, k);
                        out_acc1[c] += (sh1 ^ sg) - sg;
                    }
                }
            }
        }
        return;
    }
    for (int32_t u = 0; u < group_len; ++u) {
        int32_t xu0 = x0_grp[u], xu1 = x1_grp[u];
        if (use_zero_skip && xu0 == 0 && xu1 == 0) continue;
        const uint32_t* wp = w_tile_u32 + ((size_t)u << 2);
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t word = wp[lane];
            for (int nib_i = 0; nib_i < 8; ++nib_i) {
                uint32_t nib = (word >> (nib_i << 2)) & 0xFu;
                if (!(nib & 4u)) continue;
                int k = (int)(nib & 3u);
                int32_t sg = (nib & 8u) ? -1 : 0;
                int c = (nib_i << 2) + lane;
                if (xu0 != 0) { int32_t sh0 = arkm_ashr32(xu0, k); out_acc0[c] += (sh0 ^ sg) - sg; }
                if (xu1 != 0) { int32_t sh1 = arkm_ashr32(xu1, k); out_acc1[c] += (sh1 ^ sg) - sg; }
            }
        }
    }
}

ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_t2_neon(
    const int32_t* x0_grp, const int32_t* x1_grp,
    const uint32_t* w_tile_u32, int32_t group_len,
    int32_t use_zero_skip, uint64_t nz_mask0, uint64_t nz_mask1,
    int32_t* out_acc0, int32_t* out_acc1
) {
#if ARKM_HAS_NEON
    int32x4_t a0_0 = vdupq_n_s32(0), a0_1 = vdupq_n_s32(0), a0_2 = vdupq_n_s32(0), a0_3 = vdupq_n_s32(0);
    int32x4_t a0_4 = vdupq_n_s32(0), a0_5 = vdupq_n_s32(0), a0_6 = vdupq_n_s32(0), a0_7 = vdupq_n_s32(0);
    int32x4_t a1_0 = vdupq_n_s32(0), a1_1 = vdupq_n_s32(0), a1_2 = vdupq_n_s32(0), a1_3 = vdupq_n_s32(0);
    int32x4_t a1_4 = vdupq_n_s32(0), a1_5 = vdupq_n_s32(0), a1_6 = vdupq_n_s32(0), a1_7 = vdupq_n_s32(0);
    const uint32x4_t m03 = vdupq_n_u32(3u);
    const uint32x4_t m04 = vdupq_n_u32(4u);
    const uint32x4_t m08 = vdupq_n_u32(8u);

    #define ARKM_NEON_T2_ACC(A0, A1, WS) do { \
        int32x4_t nk_  = vnegq_s32(vreinterpretq_s32_u32(vandq_u32((WS), m03))); \
        int32x4_t nz_  = vreinterpretq_s32_u32(vtstq_u32((WS), m04)); \
        int32x4_t sg_  = vreinterpretq_s32_u32(vtstq_u32((WS), m08)); \
        int32x4_t sh0_ = vandq_s32(vshlq_s32(vx0, nk_), nz_); \
        int32x4_t sh1_ = vandq_s32(vshlq_s32(vx1, nk_), nz_); \
        (A0) = vaddq_s32((A0), vsubq_s32(veorq_s32(sh0_, sg_), sg_)); \
        (A1) = vaddq_s32((A1), vsubq_s32(veorq_s32(sh1_, sg_), sg_)); \
    } while (0)

    if (use_zero_skip && group_len <= 64) {
        uint64_t both = nz_mask0 | nz_mask1;
        while (both != 0ULL) {
            int u = arkm_ctz64(both);
            both &= (both - 1ULL);
            if (u >= group_len) break;
            int32x4_t vx0 = vdupq_n_s32(x0_grp[u]);
            int32x4_t vx1 = vdupq_n_s32(x1_grp[u]);
            uint32x4_t wp = vld1q_u32(w_tile_u32 + ((size_t)u << 2));
            ARKM_NEON_T2_ACC(a0_0, a1_0, wp);
            ARKM_NEON_T2_ACC(a0_1, a1_1, vshrq_n_u32(wp, 4));
            ARKM_NEON_T2_ACC(a0_2, a1_2, vshrq_n_u32(wp, 8));
            ARKM_NEON_T2_ACC(a0_3, a1_3, vshrq_n_u32(wp, 12));
            ARKM_NEON_T2_ACC(a0_4, a1_4, vshrq_n_u32(wp, 16));
            ARKM_NEON_T2_ACC(a0_5, a1_5, vshrq_n_u32(wp, 20));
            ARKM_NEON_T2_ACC(a0_6, a1_6, vshrq_n_u32(wp, 24));
            ARKM_NEON_T2_ACC(a0_7, a1_7, vshrq_n_u32(wp, 28));
        }
    } else {
        for (int32_t u = 0; u < group_len; ++u) {
            int32_t xu0 = x0_grp[u], xu1 = x1_grp[u];
            if (use_zero_skip && xu0 == 0 && xu1 == 0) continue;
            int32x4_t vx0 = vdupq_n_s32(xu0);
            int32x4_t vx1 = vdupq_n_s32(xu1);
            uint32x4_t wp = vld1q_u32(w_tile_u32 + ((size_t)u << 2));
            ARKM_NEON_T2_ACC(a0_0, a1_0, wp);
            ARKM_NEON_T2_ACC(a0_1, a1_1, vshrq_n_u32(wp, 4));
            ARKM_NEON_T2_ACC(a0_2, a1_2, vshrq_n_u32(wp, 8));
            ARKM_NEON_T2_ACC(a0_3, a1_3, vshrq_n_u32(wp, 12));
            ARKM_NEON_T2_ACC(a0_4, a1_4, vshrq_n_u32(wp, 16));
            ARKM_NEON_T2_ACC(a0_5, a1_5, vshrq_n_u32(wp, 20));
            ARKM_NEON_T2_ACC(a0_6, a1_6, vshrq_n_u32(wp, 24));
            ARKM_NEON_T2_ACC(a0_7, a1_7, vshrq_n_u32(wp, 28));
        }
    }
    #undef ARKM_NEON_T2_ACC

    vst1q_s32(out_acc0 +  0, a0_0); vst1q_s32(out_acc0 +  4, a0_1);
    vst1q_s32(out_acc0 +  8, a0_2); vst1q_s32(out_acc0 + 12, a0_3);
    vst1q_s32(out_acc0 + 16, a0_4); vst1q_s32(out_acc0 + 20, a0_5);
    vst1q_s32(out_acc0 + 24, a0_6); vst1q_s32(out_acc0 + 28, a0_7);
    vst1q_s32(out_acc1 +  0, a1_0); vst1q_s32(out_acc1 +  4, a1_1);
    vst1q_s32(out_acc1 +  8, a1_2); vst1q_s32(out_acc1 + 12, a1_3);
    vst1q_s32(out_acc1 + 16, a1_4); vst1q_s32(out_acc1 + 20, a1_5);
    vst1q_s32(out_acc1 + 24, a1_6); vst1q_s32(out_acc1 + 28, a1_7);
#else
    arkon_q18_power_tile32_dot64_t2_scalar(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
#endif
}

ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_t2_avx2(
    const int32_t* x0_grp, const int32_t* x1_grp,
    const uint32_t* w_tile_u32, int32_t group_len,
    int32_t use_zero_skip, uint64_t nz_mask0, uint64_t nz_mask1,
    int32_t* out_acc0, int32_t* out_acc1
) {
#if ARKM_HAS_AVX2
    __m256i a0_01 = _mm256_setzero_si256(), a0_23 = _mm256_setzero_si256();
    __m256i a0_45 = _mm256_setzero_si256(), a0_67 = _mm256_setzero_si256();
    __m256i a1_01 = _mm256_setzero_si256(), a1_23 = _mm256_setzero_si256();
    __m256i a1_45 = _mm256_setzero_si256(), a1_67 = _mm256_setzero_si256();

    const __m256i v_pre01 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i m03     = _mm256_set1_epi32(3);
    const __m256i m04     = _mm256_set1_epi32(4);
    const __m256i m08     = _mm256_set1_epi32(8);

    #define ARKM_AVX2_T2_ACC(A0, A1, WS) do { \
        __m256i k_   = _mm256_and_si256((WS), m03); \
        __m256i nz_b = _mm256_and_si256((WS), m04); \
        __m256i sg_b = _mm256_and_si256((WS), m08); \
        __m256i nzm_ = _mm256_cmpeq_epi32(nz_b, m04); \
        __m256i ctl_ = _mm256_and_si256(_mm256_sub_epi32(nz_b, sg_b), nzm_); \
        (A0) = _mm256_add_epi32((A0), _mm256_sign_epi32(_mm256_srav_epi32(vx0, k_), ctl_)); \
        (A1) = _mm256_add_epi32((A1), _mm256_sign_epi32(_mm256_srav_epi32(vx1, k_), ctl_)); \
    } while (0)

    if (use_zero_skip && group_len <= 64) {
        uint64_t both = nz_mask0 | nz_mask1;
        while (both != 0ULL) {
            int u = arkm_ctz64(both);
            both &= (both - 1ULL);
            if (u >= group_len) break;
            __m256i vx0 = _mm256_set1_epi32(x0_grp[u]);
            __m256i vx1 = _mm256_set1_epi32(x1_grp[u]);
            __m128i w128 = _mm_loadu_si128((const __m128i*)(w_tile_u32 + ((size_t)u << 2)));
            __m256i ws01 = _mm256_srlv_epi32(_mm256_broadcastsi128_si256(w128), v_pre01);
            ARKM_AVX2_T2_ACC(a0_01, a1_01, ws01);
            ARKM_AVX2_T2_ACC(a0_23, a1_23, _mm256_srli_epi32(ws01, 8));
            ARKM_AVX2_T2_ACC(a0_45, a1_45, _mm256_srli_epi32(ws01, 16));
            ARKM_AVX2_T2_ACC(a0_67, a1_67, _mm256_srli_epi32(ws01, 24));
        }
    } else {
        for (int32_t u = 0; u < group_len; ++u) {
            int32_t xu0 = x0_grp[u], xu1 = x1_grp[u];
            if (use_zero_skip && xu0 == 0 && xu1 == 0) continue;
            __m256i vx0 = _mm256_set1_epi32(xu0);
            __m256i vx1 = _mm256_set1_epi32(xu1);
            __m128i w128 = _mm_loadu_si128((const __m128i*)(w_tile_u32 + ((size_t)u << 2)));
            __m256i ws01 = _mm256_srlv_epi32(_mm256_broadcastsi128_si256(w128), v_pre01);
            ARKM_AVX2_T2_ACC(a0_01, a1_01, ws01);
            ARKM_AVX2_T2_ACC(a0_23, a1_23, _mm256_srli_epi32(ws01, 8));
            ARKM_AVX2_T2_ACC(a0_45, a1_45, _mm256_srli_epi32(ws01, 16));
            ARKM_AVX2_T2_ACC(a0_67, a1_67, _mm256_srli_epi32(ws01, 24));
        }
    }
    #undef ARKM_AVX2_T2_ACC

    _mm256_storeu_si256((__m256i*)(out_acc0 +  0), a0_01);
    _mm256_storeu_si256((__m256i*)(out_acc0 +  8), a0_23);
    _mm256_storeu_si256((__m256i*)(out_acc0 + 16), a0_45);
    _mm256_storeu_si256((__m256i*)(out_acc0 + 24), a0_67);
    _mm256_storeu_si256((__m256i*)(out_acc1 +  0), a1_01);
    _mm256_storeu_si256((__m256i*)(out_acc1 +  8), a1_23);
    _mm256_storeu_si256((__m256i*)(out_acc1 + 16), a1_45);
    _mm256_storeu_si256((__m256i*)(out_acc1 + 24), a1_67);
#else
    arkon_q18_power_tile32_dot64_t2_scalar(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
#endif
}

#if ARKM_HAS_RVV10
/* Exported Default-DENY Positive-Allowlist Audited `RVV 1.0` Weight-Stationary `T2` `0-MUL` `vsra.vv` Twin! */
ARKM_API ARKM_NOINLINE
void arkon_q18_power_tile32_dot64_t2_rvv10(
    const int32_t* x0_grp, const int32_t* x1_grp,
    const uint32_t* w_tile_u32, int32_t group_len,
    int32_t use_zero_skip, uint64_t nz_mask0, uint64_t nz_mask1,
    int32_t* out_acc0, int32_t* out_acc1
) {
    (void)nz_mask0;
    (void)nz_mask1;
    const int32_t* xp0 = x0_grp;
    const int32_t* xp1 = x1_grp;
    const uint32_t* wp = w_tile_u32;
    int64_t rem = (int64_t)group_len;
    int32_t* op0 = out_acc0;
    int32_t* op1 = out_acc1;
    int64_t xu0 = 0, xu1 = 0;

    #define ARKM_RVV10_T2_NIB_STEP(A0, A1) \
        "vand.vi  v19, v18, 3\n\t"         \
        "vand.vi  v20, v18, 4\n\t"         \
        "vsrl.vi  v20, v20, 2\n\t"         \
        "vrsub.vi v20, v20, 0\n\t"         \
        "vand.vi  v21, v18, 8\n\t"         \
        "vsrl.vi  v21, v21, 3\n\t"         \
        "vrsub.vi v21, v21, 0\n\t"         \
        "vsra.vv  v22, v16, v19\n\t"       \
        "vxor.vv  v22, v22, v21\n\t"       \
        "vsub.vv  v22, v22, v21\n\t"       \
        "vand.vv  v22, v22, v20\n\t"       \
        "vadd.vv  " #A0 ", " #A0 ", v22\n\t" \
        "vsra.vv  v23, v17, v19\n\t"       \
        "vxor.vv  v23, v23, v21\n\t"       \
        "vsub.vv  v23, v23, v21\n\t"       \
        "vand.vv  v23, v23, v20\n\t"       \
        "vadd.vv  " #A1 ", " #A1 ", v23\n\t"

    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli zero, 4, e32, m1, ta, ma\n\t"
        "vmv.v.i  v0, 0\n\t"
        "vmv.v.i  v1, 0\n\t"
        "vmv.v.i  v2, 0\n\t"
        "vmv.v.i  v3, 0\n\t"
        "vmv.v.i  v4, 0\n\t"
        "vmv.v.i  v5, 0\n\t"
        "vmv.v.i  v6, 0\n\t"
        "vmv.v.i  v7, 0\n\t"
        "vmv.v.i  v8, 0\n\t"
        "vmv.v.i  v9, 0\n\t"
        "vmv.v.i  v10, 0\n\t"
        "vmv.v.i  v11, 0\n\t"
        "vmv.v.i  v12, 0\n\t"
        "vmv.v.i  v13, 0\n\t"
        "vmv.v.i  v14, 0\n\t"
        "vmv.v.i  v15, 0\n\t"
        "blez     %[rem], 3f\n\t"
        "1:\n\t"
        "lw       %[xu0], 0(%[xp0])\n\t"
        "lw       %[xu1], 0(%[xp1])\n\t"
        "addi     %[xp0], %[xp0], 4\n\t"
        "addi     %[xp1], %[xp1], 4\n\t"
        "beqz     %[zs], 2f\n\t"
        "or       %[xu0], %[xu0], %[xu1]\n\t"
        "beqz     %[xu0], 4f\n\t"
        "lw       %[xu0], -4(%[xp0])\n\t"
        "2:\n\t"
        "vmv.v.x  v16, %[xu0]\n\t"
        "vmv.v.x  v17, %[xu1]\n\t"
        "vle32.v  v18, (%[wp])\n\t"
        ARKM_RVV10_T2_NIB_STEP(v0, v8)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v1, v9)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v2, v10)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v3, v11)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v4, v12)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v5, v13)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v6, v14)
        "vsrl.vi  v18, v18, 4\n\t"
        ARKM_RVV10_T2_NIB_STEP(v7, v15)
        "4:\n\t"
        "addi     %[wp], %[wp], 16\n\t"
        "addi     %[rem], %[rem], -1\n\t"
        "bnez     %[rem], 1b\n\t"
        "3:\n\t"
        "vse32.v  v0,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v1,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v2,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v3,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v4,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v5,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v6,  (%[op0])\n\t"
        "addi     %[op0], %[op0], 16\n\t"
        "vse32.v  v7,  (%[op0])\n\t"
        "vse32.v  v8,  (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v9,  (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v10, (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v11, (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v12, (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v13, (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v14, (%[op1])\n\t"
        "addi     %[op1], %[op1], 16\n\t"
        "vse32.v  v15, (%[op1])\n\t"
        ".option pop\n\t"
        : [xp0] "+&r"(xp0),
          [xp1] "+&r"(xp1),
          [wp]  "+&r"(wp),
          [rem] "+&r"(rem),
          [op0] "+&r"(op0),
          [op1] "+&r"(op1),
          [xu0] "=&r"(xu0),
          [xu1] "=&r"(xu1)
        : [zs]  "r"((int64_t)use_zero_skip)
        : "memory"
    );
    #undef ARKM_RVV10_T2_NIB_STEP
}
#endif

static inline void arkon_q18_power_tile32_dot64_t2_auto(
    const int32_t* x0_grp, const int32_t* x1_grp,
    const uint32_t* w_tile_u32, int32_t group_len,
    int32_t use_zero_skip, uint64_t nz_mask0, uint64_t nz_mask1,
    int32_t* out_acc0, int32_t* out_acc1
) {
#if ARKM_HAS_NEON
    arkon_q18_power_tile32_dot64_t2_neon(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
#elif ARKM_HAS_AVX2
    arkon_q18_power_tile32_dot64_t2_avx2(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
#elif ARKM_HAS_RVV10
    if (arkon_q18_has_rvv10()) {
        arkon_q18_power_tile32_dot64_t2_rvv10(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
    } else {
        arkon_q18_power_tile32_dot64_t2_scalar(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
    }
#else
    arkon_q18_power_tile32_dot64_t2_scalar(x0_grp, x1_grp, w_tile_u32, group_len, use_zero_skip, nz_mask0, nz_mask1, out_acc0, out_acc1);
#endif
}

static inline void arkon_q18_power_tile32_dot64_auto(
    const int32_t* x_grp,
    const uint32_t* w_tile_u32,
    int32_t group_len,
    int32_t use_zero_skip,
    int32_t* out_acc32
) {
#if ARKM_HAS_NEON
    arkon_q18_power_tile32_dot64_neon(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#elif ARKM_HAS_AVX2
    arkon_q18_power_tile32_dot64_avx2(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#elif ARKM_HAS_RVV10
    if (arkon_q18_has_rvv10()) {
        arkon_q18_power_tile32_dot64_rvv10(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
    } else {
        arkon_q18_power_tile32_dot64_scalar(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
    }
#else
    arkon_q18_power_tile32_dot64_scalar(x_grp, w_tile_u32, group_len, use_zero_skip, out_acc32);
#endif
}

ARKM_API const char* arkon_q18_simd_backend_name(void) {
#if ARKM_HAS_NEON
    return "arm64_neon_0mul";
#elif ARKM_HAS_AVX2
    return "x86_64_avx2_0mul";
#elif ARKM_HAS_RVV10
    return arkon_q18_has_rvv10() ? "riscv64_rvv_0mul" : "riscv64gc_scalar_0mul";
#elif defined(__riscv) && (__riscv_xlen == 64)
    return "riscv64gc_scalar_0mul";
#else
    return "scalar_c11_0mul";
#endif
}

ARKM_API ARKM_NOINLINE
void arkon_q18_rosa256_shiftxor(const int32_t* row, int32_t T, int32_t* out_ptr_tok, int32_t* out_order) {
    enum { HT_SIZE = 8192, HT_MASK = 8191 };
    int32_t ht3_pos[HT_SIZE];
    uint32_t ht3_tag[HT_SIZE];
    memset(out_ptr_tok, 0, (size_t)T * sizeof(int32_t));
    memset(out_order, 0, (size_t)T * sizeof(int32_t));
    memset(ht3_tag, 0, sizeof(ht3_tag));
    for (int32_t t = 2; t < T; ++t) {
        uint32_t a = (uint32_t)row[t - 2], b = (uint32_t)row[t - 1], c = (uint32_t)row[t];
        uint32_t h3 = ((a << 11) ^ (a >> 3)) ^ ((b << 5) ^ (b << 2) ^ (b >> 7)) ^ (c ^ (c << 13));
        uint32_t tag3 = (h3 | 1u);
        int best_mlen = 0;
        int32_t best_p = -1;
        for (uint32_t pr = 0; pr < 4; ++pr) {
            uint32_t s3 = (h3 + pr) & HT_MASK;
            if (ht3_tag[s3] == 0u) break;
            if (ht3_tag[s3] == tag3) {
                int32_t p = ht3_pos[s3];
                if (p >= 2 && (p + 1) < t && row[p] == row[t] && row[p - 1] == row[t - 1] && row[p - 2] == row[t - 2]) {
                    int mlen = 3;
                    while (mlen < 10 && p >= mlen && t >= mlen && row[p - mlen] == row[t - mlen]) mlen++;
                    if (mlen > best_mlen || (mlen == best_mlen && p > best_p)) { best_mlen = mlen; best_p = p; }
                }
            }
        }
        if (best_p >= 2) {
            out_ptr_tok[t] = row[best_p + 1];
            out_order[t] = (best_mlen >= 5) ? 4 : ((best_mlen == 4) ? 3 : 2);
        }
        if (t >= 3) {
            int32_t ins = t - 1;
            uint32_t ia = (uint32_t)row[ins - 2], ib = (uint32_t)row[ins - 1], ic = (uint32_t)row[ins];
            uint32_t ih3 = ((ia << 11) ^ (ia >> 3)) ^ ((ib << 5) ^ (ib << 2) ^ (ib >> 7)) ^ (ic ^ (ic << 13));
            uint32_t itag3 = (ih3 | 1u), slot3 = ih3 & HT_MASK;
            for (uint32_t pr = 0; pr < 4; ++pr) {
                uint32_t s3 = (ih3 + pr) & HT_MASK;
                if (ht3_tag[s3] == 0u || ht3_tag[s3] == itag3) { slot3 = s3; break; }
            }
            ht3_tag[slot3] = itag3;
            ht3_pos[slot3] = ins;
        }
    }
}

/* ============================================================================
 * SECTION 2: `ArkThreadPoolV3` (`VROOOM-Sched`: 128B CachePadded + Dekker SeqCst
 *            + `wake_n` + Per-Worker 64B L1 Scratchpads + Win32 & POSIX pthread)
 * ============================================================================ */

#define ARKM_MAX_THREADS 16
#define ARKM_RING_SIZE   8
#define ARKM_RING_MASK   7

typedef struct ARKM_ALIGN128 {
    int32_t acc32[32];
    int32_t acc32_b[32];
    int64_t sum64[32];
    int32_t tmp_vec[256];
    int32_t lora_up[2048];
    int32_t lora_down[64];
    ARKM_ALIGN64 uint8_t w_unp[64 * 128];
} ArkWorkerScratchV3;

typedef void (*ArkTileFnV3)(void* ctx, int32_t tile_idx, ArkWorkerScratchV3* scratch);

/* Cross-platform true SeqCst atomics (ARM64 MSVC `/volatile:iso` safe!) & CPU yield */
#if defined(_WIN32)
  #include <intrin.h>
  typedef volatile LONG   arkm_atomic_i32;
  typedef volatile LONG64 arkm_atomic_i64;
  static __forceinline void arkm_seq_cst_fence(void) { MemoryBarrier(); }
  /* Shared-read Acquire loads (`ldar` on ARM64 MSVC, volatile load on x64 MSVC): ZERO exclusive
   * `CASAL` cache-line invalidation storms across multi-cluster Oryon cores!
   * Dekker StoreLoad edges keep explicit `arkm_seq_cst_fence()` (`dmb ish` / `lock or`). */
  static __forceinline int32_t arkm_atomic_load(const arkm_atomic_i32* p) {
  #if defined(_M_ARM64)
      return (int32_t)__ldar32((volatile unsigned __int32*)p);
  #else
      int32_t v = (int32_t)*p;
      _ReadWriteBarrier();
      return v;
  #endif
  }
  static __forceinline void arkm_atomic_store(arkm_atomic_i32* p, int32_t v) {
  #if defined(_M_ARM64)
      __stlr32((volatile unsigned __int32*)p, (unsigned __int32)v);
  #else
      InterlockedExchange((LONG*)p, (LONG)v);
  #endif
  }
  static __forceinline int32_t arkm_atomic_fetch_add(arkm_atomic_i32* p, int32_t d) {
      return (int32_t)InterlockedExchangeAdd((LONG*)p, (LONG)d);
  }
  static __forceinline int64_t arkm_atomic_load64(const arkm_atomic_i64* p) {
  #if defined(_M_ARM64)
      return (int64_t)__ldar64((volatile unsigned __int64*)p);
  #else
      int64_t v = (int64_t)ReadNoFence64(p);
      _ReadWriteBarrier();
      return v;
  #endif
  }
  static __forceinline void arkm_atomic_store64(arkm_atomic_i64* p, int64_t v) {
  #if defined(_M_ARM64)
      __stlr64((volatile unsigned __int64*)p, (unsigned __int64)v);
  #else
      InterlockedExchange64((volatile LONG64*)p, (LONG64)v);
  #endif
  }
  static __forceinline void arkm_cpu_relax(void) { YieldProcessor(); }
#else
  typedef volatile int32_t arkm_atomic_i32;
  typedef volatile int64_t arkm_atomic_i64;
  static inline void arkm_seq_cst_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
  /* `arkond v3.23`: Match Win32 ARM64 `ldar`/`stlr` Acquire/Release fast-path on POSIX (`0` redundant x86 `xchg` locks!),
   * keeping explicit `arkm_seq_cst_fence()` on Dekker StoreLoad sleep/wake edges. */
  static inline int32_t arkm_atomic_load(const arkm_atomic_i32* p) {
      return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static inline void arkm_atomic_store(arkm_atomic_i32* p, int32_t v) {
      __atomic_store_n(p, v, __ATOMIC_RELEASE);
  }
  static inline int32_t arkm_atomic_fetch_add(arkm_atomic_i32* p, int32_t d) {
      return __atomic_fetch_add(p, d, __ATOMIC_ACQ_REL);
  }
  static inline int64_t arkm_atomic_load64(const arkm_atomic_i64* p) {
      return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static inline void arkm_atomic_store64(arkm_atomic_i64* p, int64_t v) {
      __atomic_store_n(p, v, __ATOMIC_RELEASE);
  }
  static inline void arkm_cpu_relax(void) {
  #if defined(__x86_64__) || defined(__i386__)
      __asm__ __volatile__("pause" ::: "memory");
  #elif defined(__aarch64__)
      __asm__ __volatile__("yield" ::: "memory");
  #elif defined(__riscv)
      /* `Zihintpause` `pause` (`fence w, 0` encoding = architectural `NOP` on pre-Zihintpause RV64GC, `0` syscall overhead!) */
      __asm__ __volatile__(".insn i 0x0F, 0, x0, x0, 0x010" ::: "memory");
  #else
      sched_yield();
  #endif
  }
#endif

/* 128-byte isolated ring slot (`v3.18` static-team `active_act` + atomic `epoch_tag`): read-only `desc`, dedicated `refs`, `steal`, `done` lines */
typedef struct {
    ARKM_ALIGN128 struct {
        ArkTileFnV3     job_fn;
        void*           job_ctx;
        arkm_atomic_i64 epoch_tag;
        int32_t         total_tiles;
        int32_t         grain;
        int32_t         max_helpers;
        int32_t         active_act;
        int32_t         is_static;
        uint8_t         _pad0[128 - sizeof(ArkTileFnV3) - sizeof(void*) - sizeof(int64_t) - 5 * sizeof(int32_t)];
    } desc;
    ARKM_ALIGN128 struct {
        arkm_atomic_i32 active_refs;
        uint8_t         _pad_r[128 - sizeof(int32_t)];
    } refs;
    ARKM_ALIGN128 struct {
        arkm_atomic_i32 next_tile;
        uint8_t         _pad1[128 - sizeof(int32_t)];
    } steal;
    ARKM_ALIGN128 struct {
        arkm_atomic_i32 tiles_done;
        uint8_t         _pad2[128 - sizeof(int32_t)];
    } done;
} ArkEpochSlotV3;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert((offsetof(ArkEpochSlotV3, refs)  % 128u) == 0u, "refs 128B align");
_Static_assert((offsetof(ArkEpochSlotV3, steal) % 128u) == 0u, "steal 128B align");
_Static_assert((offsetof(ArkEpochSlotV3, done)  % 128u) == 0u, "done 128B align");
#endif

struct ArkThreadPoolV3;
typedef struct {
    struct ArkThreadPoolV3* pool;
    int32_t worker_id;
} ArkWorkerArgV3;

typedef struct ArkThreadPoolV3 {
    ARKM_ALIGN128 struct {
        arkm_atomic_i64 job_epoch;
        uint8_t         _pad_ep[128 - sizeof(int64_t)];
    } ctrl;
    ARKM_ALIGN128 struct {
        arkm_atomic_i64 team_epoch;
        arkm_atomic_i32 burst_active;
        arkm_atomic_i32 shutdown;
        arkm_atomic_i32 spin_limit;
        arkm_atomic_i32 active_threads;
        int32_t         n_threads;
        uint8_t         _pad_cfg[128 - sizeof(int64_t) - 5 * sizeof(int32_t)];
    } cfg;
    ARKM_ALIGN128 struct {
        arkm_atomic_i32 sleeping_workers; /* ONLY eligible workers `1 <= wid < active_threads` on `cv_start`! */
        uint8_t         _pad_sl[128 - sizeof(int32_t)];
    } dekker;
    ARKM_ALIGN128 struct {
        arkm_atomic_i32 parked_workers;   /* Excess workers `wid >= active_threads` parked on `cv_park`! */
        uint8_t         _pad_pk[128 - sizeof(int32_t)];
    } dekker_park;
    ArkEpochSlotV3 rings[ARKM_RING_SIZE];
    ArkWorkerScratchV3 scratch[ARKM_MAX_THREADS];
    ArkWorkerArgV3 wargs[ARKM_MAX_THREADS];
    arkm_atomic_i32 team_state[ARKM_MAX_THREADS]; /* 0 = active team, 1 = parked on cv_park */
    int32_t thread_ok[ARKM_MAX_THREADS];
#if defined(_WIN32)
    CRITICAL_SECTION   cs;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_park;
    HANDLE             threads[ARKM_MAX_THREADS];
#else
    pthread_mutex_t    mu;
    pthread_cond_t     cv_start;
    pthread_cond_t     cv_park;
    pthread_t          threads[ARKM_MAX_THREADS];
#endif
} ArkThreadPoolV3;

static int32_t arkm_pool_active_threads(const ArkThreadPoolV3* p) {
    if (!p) return 1;
    int32_t a = arkm_atomic_load(&p->cfg.active_threads);
    if (a < 1) a = 1;
    if (a > p->cfg.n_threads) a = p->cfg.n_threads;
    return a;
}

/* `arkond v3.19`: Static-team switch with per-worker `team_state[]` handshake (0-deadlock for static dispatch!) */
static void arkm_pool_set_active_threads(ArkThreadPoolV3* p, int32_t new_act) {
    if (!p || p->cfg.n_threads <= 1) return;
    if (new_act < 1) new_act = 1;
    if (new_act > p->cfg.n_threads) new_act = p->cfg.n_threads;
    if (arkm_atomic_load(&p->cfg.active_threads) == new_act) return;
#if defined(_WIN32)
    EnterCriticalSection(&p->cs);
    arkm_atomic_store(&p->cfg.active_threads, new_act);
    arkm_atomic_store64(&p->cfg.team_epoch, arkm_atomic_load64(&p->cfg.team_epoch) + 1);
    WakeAllConditionVariable(&p->cv_start);
    WakeAllConditionVariable(&p->cv_park);
    LeaveCriticalSection(&p->cs);
    if (new_act < p->cfg.n_threads) {
        int32_t want_park = p->cfg.n_threads - new_act;
        for (int32_t sp = 0; sp < 2000; ++sp) {
            if (arkm_atomic_load(&p->dekker_park.parked_workers) >= want_park) break;
            if ((sp & 31) == 31) SwitchToThread();
            else arkm_cpu_relax();
        }
    }
#else
    pthread_mutex_lock(&p->mu);
    arkm_atomic_store(&p->cfg.active_threads, new_act);
    arkm_atomic_store64(&p->cfg.team_epoch, arkm_atomic_load64(&p->cfg.team_epoch) + 1);
    pthread_cond_broadcast(&p->cv_start);
    pthread_cond_broadcast(&p->cv_park);
    pthread_mutex_unlock(&p->mu);
#endif
    /* Wait until every active worker `1..new_act-1` has exited `cv_park` (prevents `seen_epoch` skip in `run_static`!)
     * and every excess worker `new_act..n_threads-1` has entered `cv_park`. */
    for (int32_t sp = 0; ; ++sp) {
        if (arkm_atomic_load(&p->cfg.shutdown) != 0) break;
        int32_t unpark_ok = 1;
        for (int32_t w = 1; w < new_act; ++w) {
            if (p->thread_ok[w] && arkm_atomic_load(&p->team_state[w]) != 0) { unpark_ok = 0; break; }
        }
        int32_t park_ok = 1;
        if (sp < 200000) {
            for (int32_t w = new_act; w < p->cfg.n_threads; ++w) {
                if (p->thread_ok[w] && arkm_atomic_load(&p->team_state[w]) == 0) { park_ok = 0; break; }
            }
        }
        if (unpark_ok && park_ok) break;
        if (sp < 2048) arkm_cpu_relax();
        else {
#if defined(_WIN32)
            Sleep(0);
#else
            sched_yield();
#endif
        }
    }
}

static int32_t arkm_detect_hw_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int32_t n = (int32_t)si.dwNumberOfProcessors;
#else
    long nl = sysconf(_SC_NPROCESSORS_ONLN);
    int32_t n = (nl > 0) ? (int32_t)nl : 4;
    /* Clamp to Linux cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) quota with 0 FP! */
    FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r");
    if (f) {
        char qb[64];
        long long period = 0;
        if (fscanf(f, "%63s %lld", qb, &period) == 2 && qb[0] != 'm' && period > 0) {
            long long quota = strtoll(qb, NULL, 10);
            if (quota > 0) {
                int32_t cg = (int32_t)((quota + period - 1) / period);
                if (cg < 1) cg = 1;
                if (cg < n) n = cg;
            }
        }
        fclose(f);
    } else {
        FILE* fq = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
        FILE* fp = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
        if (fq && fp) {
            long long quota = 0, period = 0;
            if (fscanf(fq, "%lld", &quota) == 1 && fscanf(fp, "%lld", &period) == 1 && quota > 0 && period > 0) {
                int32_t cg = (int32_t)((quota + period - 1) / period);
                if (cg < 1) cg = 1;
                if (cg < n) n = cg;
            }
        }
        if (fq) fclose(fq);
        if (fp) fclose(fp);
    }
#endif
    if (n < 1) n = 1;
    if (n > ARKM_MAX_THREADS) n = ARKM_MAX_THREADS;
    return n;
}

static int32_t arkm_worker_exec_epoch(ArkThreadPoolV3* p, int64_t cur_ep, int32_t wid) {
    if (wid >= arkm_pool_active_threads(p)) return 0;
    if (arkm_atomic_load64(&p->ctrl.job_epoch) != cur_ep) return 0;
    ArkEpochSlotV3* slot = &p->rings[(size_t)cur_ep & ARKM_RING_MASK];
    arkm_atomic_fetch_add(&slot->refs.active_refs, 1);
    arkm_seq_cst_fence();
    int32_t participated = 0;
    if (arkm_atomic_load64(&p->ctrl.job_epoch) == cur_ep &&
        arkm_atomic_load64(&slot->desc.epoch_tag) == cur_ep &&
        wid < slot->desc.active_act) {
        participated = 1;
        int32_t tot = slot->desc.total_tiles;
        int32_t grain = (slot->desc.grain > 0) ? slot->desc.grain : 1;
        if (arkm_atomic_load(&slot->done.tiles_done) < tot) {
            ArkTileFnV3 fn = slot->desc.job_fn;
            void* ctx = slot->desc.job_ctx;
            ArkWorkerScratchV3* sc = &p->scratch[wid];
            if (slot->desc.is_static) {
                int32_t act = slot->desc.active_act;
                int32_t q = tot / act;
                int32_t r = tot - q * act;
                int32_t t0 = wid * q + (wid < r ? wid : r);
                int32_t cnt = q + (wid < r ? 1 : 0);
                if (cnt > 0) {
                    int32_t t1 = t0 + cnt;
                    for (int32_t t = t0; t < t1; ++t) {
                        fn(ctx, t, sc);
                    }
                    arkm_atomic_fetch_add(&slot->done.tiles_done, cnt);
                }
            } else {
                int32_t my_done = 0;
                for (;;) {
                    /* Shared-read pre-check avoids unnecessary RMW atomic traffic when all tiles are already claimed! */
                    if (arkm_atomic_load(&slot->steal.next_tile) >= tot) break;
                    int32_t t0 = arkm_atomic_fetch_add(&slot->steal.next_tile, grain);
                    if (t0 >= tot) break;
                    int32_t t1 = t0 + grain;
                    if (t1 > tot) t1 = tot;
                    for (int32_t t = t0; t < t1; ++t) {
                        fn(ctx, t, sc);
                        my_done++;
                    }
                }
                if (my_done > 0) {
                    arkm_atomic_fetch_add(&slot->done.tiles_done, my_done);
                }
            }
        }
    }
    arkm_atomic_fetch_add(&slot->refs.active_refs, -1);
    return participated;
}

#if defined(_WIN32)
static DWORD WINAPI arkm_worker_loop_v3(LPVOID param) {
    ArkWorkerArgV3* wa = (ArkWorkerArgV3*)param;
    ArkThreadPoolV3* p = wa->pool;
    int32_t wid = wa->worker_id;
    int64_t seen_epoch = 0;
    int32_t spin_idle = 0;
    for (;;) {
        if (arkm_atomic_load(&p->cfg.shutdown) != 0) return 0;
        if (wid >= arkm_atomic_load(&p->cfg.active_threads)) {
            spin_idle = 0;
            int32_t slept = 0;
            EnterCriticalSection(&p->cs);
            arkm_atomic_store(&p->team_state[wid], 1);
            arkm_atomic_fetch_add(&p->dekker_park.parked_workers, 1);
            while (arkm_atomic_load(&p->cfg.shutdown) == 0 &&
                   wid >= arkm_atomic_load(&p->cfg.active_threads)) {
                slept = 1;
                SleepConditionVariableCS(&p->cv_park, &p->cs, INFINITE);
            }
            if (slept) {
                seen_epoch = arkm_atomic_load64(&p->ctrl.job_epoch);
            }
            arkm_seq_cst_fence();
            arkm_atomic_fetch_add(&p->dekker_park.parked_workers, -1);
            arkm_atomic_store(&p->team_state[wid], 0);
            LeaveCriticalSection(&p->cs);
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return 0;
            continue;
        }
        int64_t cur_ep = arkm_atomic_load64(&p->ctrl.job_epoch);
        if (cur_ep == seen_epoch) {
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return 0;
            int32_t lim = arkm_atomic_load(&p->cfg.spin_limit);
            if (arkm_atomic_load(&p->cfg.burst_active) != 0 && spin_idle < lim) {
                spin_idle++;
                arkm_cpu_relax();
                continue;
            }
            spin_idle = 0;
            /* Symmetric Dekker StoreLoad Sleep Protocol (eligible team `[1..active_threads-1]` only!) */
            arkm_atomic_fetch_add(&p->dekker.sleeping_workers, 1);
            arkm_seq_cst_fence();
            if (arkm_atomic_load64(&p->ctrl.job_epoch) != seen_epoch ||
                arkm_atomic_load(&p->cfg.shutdown) != 0 ||
                wid >= arkm_atomic_load(&p->cfg.active_threads)) {
                arkm_atomic_fetch_add(&p->dekker.sleeping_workers, -1);
                continue;
            }
            EnterCriticalSection(&p->cs);
            while (arkm_atomic_load64(&p->ctrl.job_epoch) == seen_epoch &&
                   arkm_atomic_load(&p->cfg.shutdown) == 0 &&
                   wid < arkm_atomic_load(&p->cfg.active_threads)) {
                SleepConditionVariableCS(&p->cv_start, &p->cs, INFINITE);
            }
            LeaveCriticalSection(&p->cs);
            arkm_atomic_fetch_add(&p->dekker.sleeping_workers, -1);
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return 0;
            continue;
        }
        seen_epoch = cur_ep;
        spin_idle = arkm_worker_exec_epoch(p, cur_ep, wid) ? 0 : arkm_atomic_load(&p->cfg.spin_limit);
    }
}
#else
static void* arkm_worker_loop_v3(void* param) {
    ArkWorkerArgV3* wa = (ArkWorkerArgV3*)param;
    ArkThreadPoolV3* p = wa->pool;
    int32_t wid = wa->worker_id;
    int64_t seen_epoch = 0;
    int32_t spin_idle = 0;
    for (;;) {
        if (arkm_atomic_load(&p->cfg.shutdown) != 0) return NULL;
        if (wid >= arkm_atomic_load(&p->cfg.active_threads)) {
            spin_idle = 0;
            int32_t slept = 0;
            pthread_mutex_lock(&p->mu);
            arkm_atomic_store(&p->team_state[wid], 1);
            arkm_atomic_fetch_add(&p->dekker_park.parked_workers, 1);
            while (arkm_atomic_load(&p->cfg.shutdown) == 0 &&
                   wid >= arkm_atomic_load(&p->cfg.active_threads)) {
                slept = 1;
                pthread_cond_wait(&p->cv_park, &p->mu);
            }
            if (slept) {
                seen_epoch = arkm_atomic_load64(&p->ctrl.job_epoch);
            }
            arkm_seq_cst_fence();
            arkm_atomic_fetch_add(&p->dekker_park.parked_workers, -1);
            arkm_atomic_store(&p->team_state[wid], 0);
            pthread_mutex_unlock(&p->mu);
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return NULL;
            continue;
        }
        int64_t cur_ep = arkm_atomic_load64(&p->ctrl.job_epoch);
        if (cur_ep == seen_epoch) {
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return NULL;
            int32_t lim = arkm_atomic_load(&p->cfg.spin_limit);
            if (arkm_atomic_load(&p->cfg.burst_active) != 0 && spin_idle < lim) {
                spin_idle++;
                arkm_cpu_relax();
                continue;
            }
            spin_idle = 0;
            /* Symmetric Dekker StoreLoad Sleep Protocol (eligible team `[1..active_threads-1]` only!) */
            arkm_atomic_fetch_add(&p->dekker.sleeping_workers, 1);
            arkm_seq_cst_fence();
            if (arkm_atomic_load64(&p->ctrl.job_epoch) != seen_epoch ||
                arkm_atomic_load(&p->cfg.shutdown) != 0 ||
                wid >= arkm_atomic_load(&p->cfg.active_threads)) {
                arkm_atomic_fetch_add(&p->dekker.sleeping_workers, -1);
                continue;
            }
            pthread_mutex_lock(&p->mu);
            while (arkm_atomic_load64(&p->ctrl.job_epoch) == seen_epoch &&
                   arkm_atomic_load(&p->cfg.shutdown) == 0 &&
                   wid < arkm_atomic_load(&p->cfg.active_threads)) {
                pthread_cond_wait(&p->cv_start, &p->mu);
            }
            pthread_mutex_unlock(&p->mu);
            arkm_atomic_fetch_add(&p->dekker.sleeping_workers, -1);
            if (arkm_atomic_load(&p->cfg.shutdown) != 0) return NULL;
            continue;
        }
        seen_epoch = cur_ep;
        spin_idle = arkm_worker_exec_epoch(p, cur_ep, wid) ? 0 : arkm_atomic_load(&p->cfg.spin_limit);
    }
}
#endif

#if defined(_WIN32)
/* Disable Windows 11 EcoQoS / `Battery Balanced` efficiency throttling (e.g. Snapdragon X Cluster-1
 * parking from `25 ms` -> `37..41 ms` after Request 1!). `ABOVE_NORMAL_PRIORITY_CLASS` stays polite
 * to interactive desktop UI while keeping all 8 cores awake (`+44%..+49%` sustained M3, `+30%` M1E). */
static void arkm_win32_disable_ecoqos_once(void) {
    static int32_t done = 0;
    if (done || getenv("ARKOND_NORMAL_PRIO")) return;
    done = 1;
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    typedef BOOL (WINAPI *FnSetProcInfo)(HANDLE, int, LPVOID, DWORD);
    HMODULE hk = GetModuleHandleA("kernel32.dll");
    if (hk) {
        FnSetProcInfo fn = (FnSetProcInfo)(void*)GetProcAddress(hk, "SetProcessInformation");
        if (fn) {
            struct { ULONG Version; ULONG ControlMask; ULONG StateMask; } pts;
            pts.Version = 1;
            pts.ControlMask = 1; /* PROCESS_POWER_THROTTLING_EXECUTION_SPEED */
            pts.StateMask = 0;   /* OFF: prevent EcoQoS background throttling */
            fn(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &pts, (DWORD)sizeof(pts));
        }
    }
}
#endif

static void arkm_pool_init(ArkThreadPoolV3* p, int32_t n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > ARKM_MAX_THREADS) n_threads = ARKM_MAX_THREADS;
    p->cfg.n_threads = n_threads;
    arkm_atomic_store(&p->cfg.active_threads, n_threads);
    arkm_atomic_store(&p->cfg.spin_limit, 4096);
    int32_t spawned = 1;
#if defined(_WIN32)
    if (n_threads >= 4) arkm_win32_disable_ecoqos_once();
    InitializeCriticalSection(&p->cs);
    InitializeConditionVariable(&p->cv_start);
    InitializeConditionVariable(&p->cv_park);
    for (int32_t i = 1; i < n_threads; ++i) {
        p->wargs[i].pool = p;
        p->wargs[i].worker_id = i;
        p->threads[i] = CreateThread(NULL, 0, arkm_worker_loop_v3, &p->wargs[i], 0, NULL);
        if (!p->threads[i]) break;
        p->thread_ok[i] = 1;
        spawned++;
    }
#else
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_park, NULL);
    for (int32_t i = 1; i < n_threads; ++i) {
        p->wargs[i].pool = p;
        p->wargs[i].worker_id = i;
        if (pthread_create(&p->threads[i], NULL, arkm_worker_loop_v3, &p->wargs[i]) != 0) break;
        p->thread_ok[i] = 1;
        spawned++;
    }
#endif
    p->cfg.n_threads = spawned;
    arkm_atomic_store(&p->cfg.active_threads, spawned);
}

static void arkm_pool_begin_burst(ArkThreadPoolV3* p) {
    if (p->cfg.n_threads <= 1) return;
    arkm_atomic_store(&p->cfg.burst_active, 1);
}

static void arkm_pool_end_burst(ArkThreadPoolV3* p) {
    if (p->cfg.n_threads <= 1) return;
    arkm_atomic_store(&p->cfg.burst_active, 0);
}

static void arkm_pool_destroy(ArkThreadPoolV3* p) {
    if (!p) return;
    if (p->cfg.n_threads > 1) {
        arkm_atomic_store(&p->cfg.shutdown, 1);
        arkm_atomic_store(&p->cfg.burst_active, 0);
        arkm_seq_cst_fence();
#if defined(_WIN32)
        EnterCriticalSection(&p->cs);
        WakeAllConditionVariable(&p->cv_start);
        WakeAllConditionVariable(&p->cv_park);
        LeaveCriticalSection(&p->cs);
        for (int32_t i = 1; i < p->cfg.n_threads; ++i) {
            if (p->thread_ok[i] && p->threads[i]) {
                WaitForSingleObject(p->threads[i], INFINITE);
                CloseHandle(p->threads[i]);
                p->threads[i] = NULL;
                p->thread_ok[i] = 0;
            }
        }
#else
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_start);
        pthread_cond_broadcast(&p->cv_park);
        pthread_mutex_unlock(&p->mu);
        for (int32_t i = 1; i < p->cfg.n_threads; ++i) {
            if (p->thread_ok[i]) {
                pthread_join(p->threads[i], NULL);
                p->thread_ok[i] = 0;
            }
        }
#endif
    }
#if defined(_WIN32)
    DeleteCriticalSection(&p->cs);
#else
    pthread_cond_destroy(&p->cv_park);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
#endif
    p->cfg.n_threads = 0;
}

static void arkm_pool_wake_n(ArkThreadPoolV3* p, int32_t wake_k, int32_t sleeping_est) {
    if (wake_k <= 0) return;
#if defined(_WIN32)
    EnterCriticalSection(&p->cs);
    if (wake_k >= sleeping_est) {
        WakeAllConditionVariable(&p->cv_start);
    } else {
        for (int32_t i = 0; i < wake_k; ++i) {
            WakeConditionVariable(&p->cv_start);
        }
    }
    LeaveCriticalSection(&p->cs);
#else
    pthread_mutex_lock(&p->mu);
    if (wake_k >= sleeping_est) {
        pthread_cond_broadcast(&p->cv_start);
    } else {
        for (int32_t i = 0; i < wake_k; ++i) {
            pthread_cond_signal(&p->cv_start);
        }
    }
    pthread_mutex_unlock(&p->mu);
#endif
}

static void arkm_pool_run_grain_capped(ArkThreadPoolV3* p, int32_t total_tiles, int32_t grain, int32_t max_act, ArkTileFnV3 fn, void* ctx) {
    if (total_tiles <= 0) return;
    if (grain < 1) grain = 1;
    int32_t act = arkm_pool_active_threads(p);
    if (max_act > 0 && act > max_act) act = max_act;
    if (act <= 1 || total_tiles == 1) {
        for (int32_t t = 0; t < total_tiles; ++t) fn(ctx, t, &p->scratch[0]);
        return;
    }
    int32_t max_helpers = act - 1;
    int64_t new_ep = arkm_atomic_load64(&p->ctrl.job_epoch) + 1;
    ArkEpochSlotV3* slot = &p->rings[(size_t)new_ep & ARKM_RING_MASK];
    while (arkm_atomic_load(&slot->refs.active_refs) != 0) {
        arkm_cpu_relax();
    }
    slot->desc.job_fn = fn;
    slot->desc.job_ctx = ctx;
    arkm_atomic_store64(&slot->desc.epoch_tag, new_ep);
    slot->desc.total_tiles = total_tiles;
    slot->desc.grain = grain;
    slot->desc.max_helpers = max_helpers;
    slot->desc.active_act = act;
    slot->desc.is_static = 0;
    arkm_atomic_store(&slot->steal.next_tile, 0);
    arkm_atomic_store(&slot->done.tiles_done, 0);
    arkm_seq_cst_fence();

    /* Publish 64-bit epoch & execute symmetric Dekker StoreLoad fence before reading eligible sleeping_workers */
    arkm_atomic_store64(&p->ctrl.job_epoch, new_ep);
    arkm_seq_cst_fence();
    int32_t sl = arkm_atomic_load(&p->dekker.sleeping_workers);
    if (sl > 0) {
        int32_t need_helpers = ((total_tiles + grain - 1) / grain) - 1;
        if (need_helpers > max_helpers) need_helpers = max_helpers;
        int32_t awake_elig = max_helpers - sl;
        if (awake_elig < 0) awake_elig = 0;
        int32_t wake_k = need_helpers - awake_elig;
        if (wake_k > sl) wake_k = sl;
        if (wake_k > 0) arkm_pool_wake_n(p, wake_k, sl);
    }

    /* Main dispatcher participates using scratch[0] */
    int32_t my_done = 0;
    for (;;) {
        int32_t t0 = arkm_atomic_fetch_add(&slot->steal.next_tile, grain);
        if (t0 >= total_tiles) break;
        int32_t t1 = t0 + grain;
        if (t1 > total_tiles) t1 = total_tiles;
        for (int32_t t = t0; t < t1; ++t) {
            fn(ctx, t, &p->scratch[0]);
            my_done++;
        }
    }
    if (my_done > 0) {
        arkm_atomic_fetch_add(&slot->done.tiles_done, my_done);
    }

    while (arkm_atomic_load(&slot->done.tiles_done) < total_tiles) {
        arkm_cpu_relax();
    }
    arkm_seq_cst_fence();
}

static void arkm_pool_run_grain(ArkThreadPoolV3* p, int32_t total_tiles, int32_t grain, ArkTileFnV3 fn, void* ctx) {
    arkm_pool_run_grain_capped(p, total_tiles, grain, 0, fn, ctx);
}

/* `arkond v3.19`: Zero-contention static contiguous range dispatch (`0` `steal.next_tile` RMW bounces!) */
static void arkm_pool_run_static(ArkThreadPoolV3* p, int32_t total_tiles, ArkTileFnV3 fn, void* ctx) {
    if (total_tiles <= 0) return;
    int32_t act = arkm_pool_active_threads(p);
    if (act <= 1 || total_tiles == 1) {
        for (int32_t t = 0; t < total_tiles; ++t) fn(ctx, t, &p->scratch[0]);
        return;
    }
    int32_t max_helpers = act - 1;
    int64_t new_ep = arkm_atomic_load64(&p->ctrl.job_epoch) + 1;
    ArkEpochSlotV3* slot = &p->rings[(size_t)new_ep & ARKM_RING_MASK];
    while (arkm_atomic_load(&slot->refs.active_refs) != 0) {
        arkm_cpu_relax();
    }
    slot->desc.job_fn = fn;
    slot->desc.job_ctx = ctx;
    arkm_atomic_store64(&slot->desc.epoch_tag, new_ep);
    slot->desc.total_tiles = total_tiles;
    slot->desc.grain = 1;
    slot->desc.max_helpers = max_helpers;
    slot->desc.active_act = act;
    slot->desc.is_static = 1;
    arkm_atomic_store(&slot->steal.next_tile, total_tiles);
    arkm_atomic_store(&slot->done.tiles_done, 0);
    arkm_seq_cst_fence();

    arkm_atomic_store64(&p->ctrl.job_epoch, new_ep);
    arkm_seq_cst_fence();
    int32_t sl = arkm_atomic_load(&p->dekker.sleeping_workers);
    if (sl > 0) {
        /* Always wake ALL sleeping eligible workers so `wid` with assigned static slice `[t0..t1)` is never missed! */
        arkm_pool_wake_n(p, sl, sl);
    }

    int32_t q = total_tiles / act;
    int32_t r = total_tiles - q * act;
    int32_t cnt = q + (0 < r ? 1 : 0);
    for (int32_t t = 0; t < cnt; ++t) {
        fn(ctx, t, &p->scratch[0]);
    }
    if (cnt > 0) {
        arkm_atomic_fetch_add(&slot->done.tiles_done, cnt);
    }

    while (arkm_atomic_load(&slot->done.tiles_done) < total_tiles) {
        arkm_cpu_relax();
    }
    arkm_seq_cst_fence();
}

static void arkm_pool_run(ArkThreadPoolV3* p, int32_t total_tiles, ArkTileFnV3 fn, void* ctx) {
    arkm_pool_run_static(p, total_tiles, fn, ctx);
}

/* ============================================================================
 * SECTION 3: `ArkPowerMatQ18`, `ARKPWR02` Zero-Copy `--mmap`, & `64 KiB` Discard
 * ============================================================================ */

typedef struct {
    int32_t   d_in;
    int32_t   d_out;
    int32_t   d_out_pad32;
    int32_t   n_tiles32;
    int32_t   group_len;
    int32_t   n_groups;
    int32_t   is_mmap_view;
    int32_t   is_aosoa;     /* ARKPWR03: interleaved [w_tiles | alpha] per (tile, group) */
    int32_t   alpha_is_i16; /* ARKPWR03 FLAG_ALPHA_I16: int16 alpha[32] + alpha_sh[nt*ng] (1088 B/blk!) */
    int32_t   is_wide256;   /* ARKPWR03 FLAG_WIDE256_OUT / WIDE256_BRICK_OUT: 8 tiles interleaved per row */
    int32_t   is_pack13;    /* ARKPWR03 FLAG_PACK_4IN13 (Stage P2): lossless 4-in-13 Base-9 packing (3.25 b/w!) */
    const uint8_t* alpha_sh;/* `[n_tiles32 * n_groups]` shift in [0..16] (when `alpha_is_i16 == 1`) */
    uint32_t* w_tiles;      /* `[n_tiles32, n_groups, group_len, 4]` (or AoSoA / wide256 / pack13 base) */
    int32_t*  alpha_q20;    /* `[n_tiles32, n_groups, 32]` (NULL when `is_aosoa == 1`) */
} ArkPowerMatQ18;

static ARKM_FORCEINLINE size_t arkm_aosoa_al_off_p(int32_t gl, int32_t is_pack13) {
    return (((size_t)gl * (is_pack13 ? 13u : 16u)) + 63u) & ~((size_t)63u);
}
static ARKM_FORCEINLINE size_t arkm_aosoa_al_off(int32_t gl) {
    return arkm_aosoa_al_off_p(gl, 0);
}
static ARKM_FORCEINLINE size_t arkm_aosoa_blk_stride_vp(int32_t gl, int32_t alpha_i16, int32_t is_pack13) {
    return arkm_aosoa_al_off_p(gl, is_pack13) + (alpha_i16 ? 64u : 128u);
}
static ARKM_FORCEINLINE size_t arkm_aosoa_blk_stride_v(int32_t gl, int32_t alpha_i16) {
    return arkm_aosoa_blk_stride_vp(gl, alpha_i16, 0);
}
static ARKM_FORCEINLINE size_t arkm_aosoa_blk_stride(int32_t gl) {
    return arkm_aosoa_blk_stride_v(gl, 0);
}
static ARKM_FORCEINLINE size_t arkm_wide256_al_off_p(int32_t gl, int32_t is_pack13) {
    return (((size_t)gl * (is_pack13 ? 104u : 128u)) + 127u) & ~((size_t)127u);
}
static ARKM_FORCEINLINE size_t arkm_wide256_al_off(int32_t gl) {
    return arkm_wide256_al_off_p(gl, 0);
}
static ARKM_FORCEINLINE size_t arkm_wide256_blk_stride_vp(int32_t gl, int32_t alpha_i16, int32_t is_pack13) {
    return arkm_wide256_al_off_p(gl, is_pack13) + (alpha_i16 ? 512u : 1024u);
}
static ARKM_FORCEINLINE size_t arkm_wide256_blk_stride_v(int32_t gl, int32_t alpha_i16) {
    return arkm_wide256_blk_stride_vp(gl, alpha_i16, 0);
}
static ARKM_FORCEINLINE int32_t arkm_mat_work_units(const ArkPowerMatQ18* m) {
    return m->is_wide256 ? (m->n_tiles32 >> 2) : m->n_tiles32;
}

static const uint8_t ARKM_CODE9_TO_NIB[9] = { 0x0u, 0x4u, 0x5u, 0x6u, 0x7u, 0xCu, 0xDu, 0xEu, 0xFu };
static const uint8_t ARKM_NIB_TO_CODE9[16] = {
    0u, 0xFFu, 0xFFu, 0xFFu, 1u, 2u, 3u, 4u,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 5u, 6u, 7u, 8u
};

/* `arkond v3.25` (Consilium Stage `P2`): `16 KiB` L1d-resident `4-in-13` (`9^4 = 6,561 <= 8,192 = 2^13`)
 * Dyadic Base-9 LUT (`3.25 b/w` -> exact 4-bit Base-9 nibbles, `0` MUL, `0` FP, `100.000%` `0`-bit lossless!). */
static ARKM_ALIGN64 uint16_t g_arkm_lut_4in13[8192];
static arkm_atomic_i32 g_arkm_lut_4in13_ready = 0;

/* `0-MUL` `13 * u` lookup table (`u in 0..63`, `128 B` = 2 cache lines; `104 * u == off13[u] << 3` -> `0` `mul`/`madd`/`imul`!). */
static const ARKM_ALIGN64 uint16_t ARKM_OFF13_64[64] = {
      0u,  13u,  26u,  39u,  52u,  65u,  78u,  91u, 104u, 117u, 130u, 143u, 156u, 169u, 182u, 195u,
    208u, 221u, 234u, 247u, 260u, 273u, 286u, 299u, 312u, 325u, 338u, 351u, 364u, 377u, 390u, 403u,
    416u, 429u, 442u, 455u, 468u, 481u, 494u, 507u, 520u, 533u, 546u, 559u, 572u, 585u, 598u, 611u,
    624u, 637u, 650u, 663u, 676u, 689u, 702u, 715u, 728u, 741u, 754u, 767u, 780u, 793u, 806u, 819u
};

static void arkm_init_lut_4in13_once(void) {
    if (arkm_atomic_load(&g_arkm_lut_4in13_ready) == 2) return;
#if defined(_WIN32)
    if (InterlockedCompareExchange((LONG*)&g_arkm_lut_4in13_ready, 1, 0) == 0)
#else
    int32_t exp0 = 0;
    if (__atomic_compare_exchange_n(&g_arkm_lut_4in13_ready, &exp0, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
#endif
    {
        memset(g_arkm_lut_4in13, 0, sizeof(g_arkm_lut_4in13));
        for (uint32_t c3 = 0u; c3 < 9u; ++c3) {
            for (uint32_t c2 = 0u; c2 < 9u; ++c2) {
                uint32_t b1 = (uint32_t)ARKM_CODE9_TO_NIB[c2] | ((uint32_t)ARKM_CODE9_TO_NIB[c3] << 4);
                for (uint32_t c1 = 0u; c1 < 9u; ++c1) {
                    for (uint32_t c0 = 0u; c0 < 9u; ++c0) {
                        uint32_t idx = ((c3 * 9u + c2) * 9u + c1) * 9u + c0;
                        uint32_t b0 = (uint32_t)ARKM_CODE9_TO_NIB[c0] | ((uint32_t)ARKM_CODE9_TO_NIB[c1] << 4);
                        g_arkm_lut_4in13[idx] = (uint16_t)(b0 | (b1 << 8));
                    }
                }
            }
        }
        arkm_atomic_store(&g_arkm_lut_4in13_ready, 2);
        return;
    }
    while (arkm_atomic_load(&g_arkm_lut_4in13_ready) != 2) {
        arkm_cpu_relax();
    }
}

/* Overlapping `+0 / +5` 2-load `104`-bit (`13 B`) unpacker (`pk13[0..7]` = bits `0..63`, `pk13[5..12]` = bits `40..103`;
 * touches strictly `[0..13)` = `13` bytes, `0` cross-word stitch ops, `0` MUL, `0` FP!). */
static ARKM_FORCEINLINE void arkm_unpack_4in13_u64x2_inline(
    const uint8_t* pk13,
    const uint16_t* lut8192,
    uint64_t* out_w0,
    uint64_t* out_w1
) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    uint64_t lo64 = 0ULL, hi40 = 0ULL;
    for (int k = 0; k < 8; ++k) lo64 |= ((uint64_t)pk13[k] << (k * 8));
    for (int k = 0; k < 5; ++k) hi40 |= ((uint64_t)pk13[8 + k] << (k * 8));
    uint64_t hi64 = (lo64 >> 40) | (hi40 << 24);
#elif defined(__riscv)
    /* Strict-alignment safe byte assembly (`0` `call memcpy`, `0` M-mode misaligned `ld` SBI traps on `U74`/`C910`!). */
    uint64_t lo64 = ((uint64_t)pk13[0])       | ((uint64_t)pk13[1] <<  8) | ((uint64_t)pk13[2] << 16) | ((uint64_t)pk13[3] << 24)
                  | ((uint64_t)pk13[4] << 32) | ((uint64_t)pk13[5] << 40) | ((uint64_t)pk13[6] << 48) | ((uint64_t)pk13[7] << 56);
    uint64_t hi40 = ((uint64_t)pk13[8])       | ((uint64_t)pk13[9] <<  8) | ((uint64_t)pk13[10] << 16)
                  | ((uint64_t)pk13[11] << 24) | ((uint64_t)pk13[12] << 32);
    uint64_t hi64 = (lo64 >> 40) | (hi40 << 24);
#else
    uint64_t lo64 = 0ULL, hi64 = 0ULL;
    memcpy(&lo64, pk13, 8u);
    memcpy(&hi64, pk13 + 5u, 8u);
#endif
    uint64_t u0 = (uint64_t)lut8192[lo64 & 0x1FFFu];
    uint64_t u1 = (uint64_t)lut8192[(lo64 >> 13) & 0x1FFFu];
    uint64_t u2 = (uint64_t)lut8192[(lo64 >> 26) & 0x1FFFu];
    uint64_t u3 = (uint64_t)lut8192[(lo64 >> 39) & 0x1FFFu];
    uint64_t u4 = (uint64_t)lut8192[(hi64 >> 12) & 0x1FFFu];
    uint64_t u5 = (uint64_t)lut8192[(hi64 >> 25) & 0x1FFFu];
    uint64_t u6 = (uint64_t)lut8192[(hi64 >> 38) & 0x1FFFu];
    uint64_t u7 = (uint64_t)lut8192[hi64 >> 51];
    *out_w0 = u0 | (u1 << 16) | (u2 << 32) | (u3 << 48);
    *out_w1 = u4 | (u5 << 16) | (u6 << 32) | (u7 << 48);
}

static ARKM_FORCEINLINE void arkm_unpack_4in13_row16_inline(
    const uint8_t* pk13,
    const uint16_t* lut8192,
    uint8_t* out16
) {
    uint64_t w0, w1;
    arkm_unpack_4in13_u64x2_inline(pk13, lut8192, &w0, &w1);
#if defined(__riscv)
    out16[ 0] = (uint8_t)(w0);       out16[ 1] = (uint8_t)(w0 >>  8);
    out16[ 2] = (uint8_t)(w0 >> 16); out16[ 3] = (uint8_t)(w0 >> 24);
    out16[ 4] = (uint8_t)(w0 >> 32); out16[ 5] = (uint8_t)(w0 >> 40);
    out16[ 6] = (uint8_t)(w0 >> 48); out16[ 7] = (uint8_t)(w0 >> 56);
    out16[ 8] = (uint8_t)(w1);       out16[ 9] = (uint8_t)(w1 >>  8);
    out16[10] = (uint8_t)(w1 >> 16); out16[11] = (uint8_t)(w1 >> 24);
    out16[12] = (uint8_t)(w1 >> 32); out16[13] = (uint8_t)(w1 >> 40);
    out16[14] = (uint8_t)(w1 >> 48); out16[15] = (uint8_t)(w1 >> 56);
#else
    memcpy(out16, &w0, 8u);
    memcpy(out16 + 8u, &w1, 8u);
#endif
}

/* Exported Default-DENY Positive-Allowlist Audited `0-MUL` `4-in-13` Row Unpacker (`0` MUL, `0` FP!). */
ARKM_API ARKM_NOINLINE
void arkon_q18_unpack_4in13_row16(
    const uint8_t* pk13,
    const uint16_t* lut8192,
    uint8_t* out16
) {
    arkm_unpack_4in13_row16_inline(pk13, lut8192, out16);
}

#if ARKM_HAS_NEON
static ARKM_FORCEINLINE uint8x16_t arkm_unpack_4in13_vec_neon(const uint8_t* pk13, const uint16_t* lut8192) {
    uint64_t w0, w1;
    arkm_unpack_4in13_u64x2_inline(pk13, lut8192, &w0, &w1);
    return vcombine_u8(vreinterpret_u8_u64(vcreate_u64(w0)), vreinterpret_u8_u64(vcreate_u64(w1)));
}

/* Register-Direct Fused `4-in-13 -> NEON TBL` `0-MUL` `32-col` Kernel (`0` `sc->w_unp` stores/reloads, `0` STLF stalls,
 * overlaps GP `ubfx + ldrh + orr` pipes with ASIMD `tbl + uaddw` pipes; `0` MUL, `0` FP, Default-DENY Allowlist audited!). */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_pack13_neon(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_pk13,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        int32x4_t z4 = vdupq_n_s32(0);
        for (int32_t k = 0; k < 32; k += 8) {
            vst1q_s32(out_acc32 + k, z4);
            vst1q_s32(out_acc32 + k + 4, z4);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
    uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
    uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
    const uint8_t* tp = g->t[0];
    if (na == 64) {
        const uint8_t* pk = w_pk13;
        for (int32_t u = 0; u < 64; ++u, pk += 13u, tp += 48u) {
            uint8x16_t wb = arkm_unpack_4in13_vec_neon(pk, lut8192);
            uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
            uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
            uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
            uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
            uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
        }
    } else {
        int32_t i = 0;
        for (; i + 1 < na; i += 2) {
            const uint8_t* tpa = tp;
            const uint8_t* tpb = tp + 48u;
            tp += 96u;
            uint8x16_t wba = arkm_unpack_4in13_vec_neon(w_pk13 + (size_t)off13_64[g->act_u[i]], lut8192);
            uint8x16_t wbb = arkm_unpack_4in13_vec_neon(w_pk13 + (size_t)off13_64[g->act_u[i + 1]], lut8192);
            uint8x16_t ta0 = vld1q_u8(tpa), ta1 = vld1q_u8(tpa + 16), ta2 = vld1q_u8(tpa + 32);
            uint8x16_t tb0 = vld1q_u8(tpb), tb1 = vld1q_u8(tpb + 16), tb2 = vld1q_u8(tpb + 32);
            uint8x16_t nla = vandq_u8(wba, m0f), nha = vshrq_n_u8(wba, 4);
            uint8x16_t nlb = vandq_u8(wbb, m0f), nhb = vshrq_n_u8(wbb, 4);
            uint8x16_t la0 = vqtbl1q_u8(ta0, nla), ha0 = vqtbl1q_u8(ta0, nha);
            uint8x16_t la1 = vqtbl1q_u8(ta1, nla), ha1 = vqtbl1q_u8(ta1, nha);
            uint8x16_t la2 = vqtbl1q_u8(ta2, nla), ha2 = vqtbl1q_u8(ta2, nha);
            lo0a = vaddw_u8(lo0a, vget_low_u8(la0)); lo0b = vaddw_high_u8(lo0b, la0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(la1)); lo1b = vaddw_high_u8(lo1b, la1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(la2)); lo2b = vaddw_high_u8(lo2b, la2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(ha0)); hi0b = vaddw_high_u8(hi0b, ha0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(ha1)); hi1b = vaddw_high_u8(hi1b, ha1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(ha2)); hi2b = vaddw_high_u8(hi2b, ha2);
            uint8x16_t lb0 = vqtbl1q_u8(tb0, nlb), hb0 = vqtbl1q_u8(tb0, nhb);
            uint8x16_t lb1 = vqtbl1q_u8(tb1, nlb), hb1 = vqtbl1q_u8(tb1, nhb);
            uint8x16_t lb2 = vqtbl1q_u8(tb2, nlb), hb2 = vqtbl1q_u8(tb2, nhb);
            lo0a = vaddw_u8(lo0a, vget_low_u8(lb0)); lo0b = vaddw_high_u8(lo0b, lb0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(lb1)); lo1b = vaddw_high_u8(lo1b, lb1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(lb2)); lo2b = vaddw_high_u8(lo2b, lb2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(hb0)); hi0b = vaddw_high_u8(hi0b, hb0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(hb1)); hi1b = vaddw_high_u8(hi1b, hb1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(hb2)); hi2b = vaddw_high_u8(hi2b, hb2);
        }
        if (i < na) {
            uint8x16_t wb = arkm_unpack_4in13_vec_neon(w_pk13 + (size_t)off13_64[g->act_u[i]], lut8192);
            uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
            uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
            uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
            uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
            uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
        }
    }
    int32x4_t vbias = vdupq_n_s32((int32_t)((uint32_t)na << 23));
    int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
    arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
    arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
    arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
    arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
    arkm_transpose_store_s8(l0, l1, l2, l3, out_acc32 + 0);
    arkm_transpose_store_s8(h0, h1, h2, h3, out_acc32 + 4);
}

/* Register-Direct Fused `4-in-13 -> NEON TBL` `0-MUL` `wide256` (`104 B/u`) Split-Half (`128` cols) Kernel! */
ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_pack13_neon(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_blk104,
    int32_t half,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc128
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        int32x4_t z4 = vdupq_n_s32(0);
        for (int32_t k = 0; k < 128; k += 8) {
            vst1q_s32(out_acc128 + k, z4);
            vst1q_s32(out_acc128 + k + 4, z4);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    int32x4_t vbias = vdupq_n_s32((int32_t)((uint32_t)na << 23));
    const uint8_t* base_t = w_blk104 + (half ? 52u : 0u);
    if (na == 64) {
        for (int32_t tk_l = 0; tk_l < 4; ++tk_l, base_t += 13u) {
            uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
            uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
            uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
            const uint8_t* tp = g->t[0];
            const uint8_t* bp = base_t;
            for (int32_t u = 0; u < 64; ++u, tp += 48u, bp += 104u) {
                uint8x16_t wb = arkm_unpack_4in13_vec_neon(bp, lut8192);
                uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
                uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
                uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
                uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
                uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
                lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
                lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
                lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
                hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
                hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
                hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
            }
            int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
            arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
            arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
            arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
            arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
            int32_t* o = out_acc128 + ((size_t)tk_l << 5);
            arkm_transpose_store_s8(l0, l1, l2, l3, o + 0);
            arkm_transpose_store_s8(h0, h1, h2, h3, o + 4);
        }
        return;
    }
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l, base_t += 13u) {
        uint16x8_t lo0a = vdupq_n_u16(0), lo0b = vdupq_n_u16(0), lo1a = vdupq_n_u16(0), lo1b = vdupq_n_u16(0);
        uint16x8_t lo2a = vdupq_n_u16(0), lo2b = vdupq_n_u16(0), hi0a = vdupq_n_u16(0), hi0b = vdupq_n_u16(0);
        uint16x8_t hi1a = vdupq_n_u16(0), hi1b = vdupq_n_u16(0), hi2a = vdupq_n_u16(0), hi2b = vdupq_n_u16(0);
        const uint8_t* tp = g->t[0];
        int32_t i = 0;
        for (; i + 1 < na; i += 2) {
            const uint8_t* tpa = tp;
            const uint8_t* tpb = tp + 48u;
            tp += 96u;
            uint8x16_t wba = arkm_unpack_4in13_vec_neon(base_t + (((size_t)off13_64[g->act_u[i]]) << 3), lut8192);
            uint8x16_t wbb = arkm_unpack_4in13_vec_neon(base_t + (((size_t)off13_64[g->act_u[i + 1]]) << 3), lut8192);
            uint8x16_t ta0 = vld1q_u8(tpa), ta1 = vld1q_u8(tpa + 16), ta2 = vld1q_u8(tpa + 32);
            uint8x16_t tb0 = vld1q_u8(tpb), tb1 = vld1q_u8(tpb + 16), tb2 = vld1q_u8(tpb + 32);
            uint8x16_t nla = vandq_u8(wba, m0f), nha = vshrq_n_u8(wba, 4);
            uint8x16_t nlb = vandq_u8(wbb, m0f), nhb = vshrq_n_u8(wbb, 4);
            uint8x16_t la0 = vqtbl1q_u8(ta0, nla), ha0 = vqtbl1q_u8(ta0, nha);
            uint8x16_t la1 = vqtbl1q_u8(ta1, nla), ha1 = vqtbl1q_u8(ta1, nha);
            uint8x16_t la2 = vqtbl1q_u8(ta2, nla), ha2 = vqtbl1q_u8(ta2, nha);
            lo0a = vaddw_u8(lo0a, vget_low_u8(la0)); lo0b = vaddw_high_u8(lo0b, la0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(la1)); lo1b = vaddw_high_u8(lo1b, la1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(la2)); lo2b = vaddw_high_u8(lo2b, la2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(ha0)); hi0b = vaddw_high_u8(hi0b, ha0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(ha1)); hi1b = vaddw_high_u8(hi1b, ha1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(ha2)); hi2b = vaddw_high_u8(hi2b, ha2);
            uint8x16_t lb0 = vqtbl1q_u8(tb0, nlb), hb0 = vqtbl1q_u8(tb0, nhb);
            uint8x16_t lb1 = vqtbl1q_u8(tb1, nlb), hb1 = vqtbl1q_u8(tb1, nhb);
            uint8x16_t lb2 = vqtbl1q_u8(tb2, nlb), hb2 = vqtbl1q_u8(tb2, nhb);
            lo0a = vaddw_u8(lo0a, vget_low_u8(lb0)); lo0b = vaddw_high_u8(lo0b, lb0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(lb1)); lo1b = vaddw_high_u8(lo1b, lb1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(lb2)); lo2b = vaddw_high_u8(lo2b, lb2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(hb0)); hi0b = vaddw_high_u8(hi0b, hb0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(hb1)); hi1b = vaddw_high_u8(hi1b, hb1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(hb2)); hi2b = vaddw_high_u8(hi2b, hb2);
        }
        if (i < na) {
            uint8x16_t wb = arkm_unpack_4in13_vec_neon(base_t + (((size_t)off13_64[g->act_u[i]]) << 3), lut8192);
            uint8x16_t nl = vandq_u8(wb, m0f), nh = vshrq_n_u8(wb, 4);
            uint8x16_t t0 = vld1q_u8(tp), t1 = vld1q_u8(tp + 16), t2 = vld1q_u8(tp + 32);
            uint8x16_t l0 = vqtbl1q_u8(t0, nl), h0 = vqtbl1q_u8(t0, nh);
            uint8x16_t l1 = vqtbl1q_u8(t1, nl), h1 = vqtbl1q_u8(t1, nh);
            uint8x16_t l2 = vqtbl1q_u8(t2, nl), h2 = vqtbl1q_u8(t2, nh);
            lo0a = vaddw_u8(lo0a, vget_low_u8(l0)); lo0b = vaddw_high_u8(lo0b, l0);
            lo1a = vaddw_u8(lo1a, vget_low_u8(l1)); lo1b = vaddw_high_u8(lo1b, l1);
            lo2a = vaddw_u8(lo2a, vget_low_u8(l2)); lo2b = vaddw_high_u8(lo2b, l2);
            hi0a = vaddw_u8(hi0a, vget_low_u8(h0)); hi0b = vaddw_high_u8(hi0b, h0);
            hi1a = vaddw_u8(hi1a, vget_low_u8(h1)); hi1b = vaddw_high_u8(hi1b, h1);
            hi2a = vaddw_u8(hi2a, vget_low_u8(h2)); hi2b = vaddw_high_u8(hi2b, h2);
        }
        int32x4_t l0, l1, l2, l3, h0, h1, h2, h3;
        arkm_combine_half_bias3_vec(lo0a, lo1a, lo2a, vbias, &l0, &l1);
        arkm_combine_half_bias3_vec(lo0b, lo1b, lo2b, vbias, &l2, &l3);
        arkm_combine_half_bias3_vec(hi0a, hi1a, hi2a, vbias, &h0, &h1);
        arkm_combine_half_bias3_vec(hi0b, hi1b, hi2b, vbias, &h2, &h3);
        int32_t* o = out_acc128 + ((size_t)tk_l << 5);
        arkm_transpose_store_s8(l0, l1, l2, l3, o + 0);
        arkm_transpose_store_s8(h0, h1, h2, h3, o + 4);
    }
}
#endif

#if ARKM_HAS_AVX2
static ARKM_FORCEINLINE __m256i arkm_unpack_4in13_bcast256_avx2(const uint8_t* pk13, const uint16_t* lut8192) {
    uint64_t w0, w1;
    arkm_unpack_4in13_u64x2_inline(pk13, lut8192, &w0, &w1);
    return _mm256_broadcastsi128_si256(_mm_set_epi64x((int64_t)w1, (int64_t)w0));
}

/* Register-Direct Fused `4-in-13 -> AVX2 vpshufb` `0-MUL` `32-col` Twin (`0` MUL, `0` FP, Default-DENY Allowlist audited!). */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_pack13_avx2(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_pk13,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc32
) {
    int32_t na = g->n_act;
    const __m256i z256 = _mm256_setzero_si256();
    if (na <= 0) {
        for (int32_t k = 0; k < 32; k += 8) {
            _mm256_storeu_si256((__m256i*)(out_acc32 + k), z256);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    __m256i e0 = z256, o0 = z256, e1 = z256, o1 = z256, e2 = z256, o2 = z256;
    const uint8_t* tp = g->t[0];
    if (na == 64) {
        const uint8_t* pk = w_pk13;
        for (int32_t i = 0; i < 64; ++i, pk += 13u, tp += 48u) {
            __m256i w2  = arkm_unpack_4in13_bcast256_avx2(pk, lut8192);
            __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
            __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
            __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
            __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
            __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
            __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
            __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
            e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
            o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
            e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
            o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
            e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
            o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
        }
    } else {
        for (int32_t i = 0; i < na; ++i, tp += 48u) {
            __m256i w2  = arkm_unpack_4in13_bcast256_avx2(w_pk13 + (size_t)off13_64[g->act_u[i]], lut8192);
            __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
            __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
            __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
            __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
            __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
            __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
            __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
            e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
            o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
            e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
            o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
            e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
            o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
        }
    }
    __m256i p0_lo = _mm256_unpacklo_epi16(e0, o0), p0_hi = _mm256_unpackhi_epi16(e0, o0);
    __m256i p1_lo = _mm256_unpacklo_epi16(e1, o1), p1_hi = _mm256_unpackhi_epi16(e1, o1);
    __m256i p2_lo = _mm256_unpacklo_epi16(e2, o2), p2_hi = _mm256_unpackhi_epi16(e2, o2);
    __m128i vbias = _mm_set1_epi32((int32_t)((uint32_t)na << 23));
    arkm_avx2_combine_transpose_store_s8(
        _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
        _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
        vbias, out_acc32 + 0);
    arkm_avx2_combine_transpose_store_s8(
        _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
        _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
        vbias, out_acc32 + 4);
}

/* Register-Direct Fused `4-in-13 -> AVX2 vpshufb` `0-MUL` `wide256` (`104 B/u`) Split-Half (`128` cols) Twin! */
ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_pack13_avx2(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_blk104,
    int32_t half,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc128
) {
    int32_t na = g->n_act;
    const __m256i z256 = _mm256_setzero_si256();
    if (na <= 0) {
        for (int32_t k = 0; k < 128; k += 8) {
            _mm256_storeu_si256((__m256i*)(out_acc128 + k), z256);
#if defined(__GNUC__)
            __asm__ __volatile__("" ::: "memory");
#endif
        }
        return;
    }
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m_lo = _mm256_set1_epi16(0x00FF);
    __m128i vbias = _mm_set1_epi32((int32_t)((uint32_t)na << 23));
    const uint8_t* base_t = w_blk104 + (half ? 52u : 0u);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l, base_t += 13u) {
        __m256i e0 = z256, o0 = z256, e1 = z256, o1 = z256, e2 = z256, o2 = z256;
        const uint8_t* tp = g->t[0];
        if (na == 64) {
            const uint8_t* wp = base_t;
            for (int32_t i = 0; i < 64; ++i, wp += 104u, tp += 48u) {
                __m256i w2  = arkm_unpack_4in13_bcast256_avx2(wp, lut8192);
                __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
                __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
                __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
                __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
                __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
                __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
                __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
                e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
                o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
                e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
                o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
                e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
                o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
            }
        } else {
            for (int32_t i = 0; i < na; ++i, tp += 48u) {
                __m256i w2  = arkm_unpack_4in13_bcast256_avx2(base_t + (((size_t)off13_64[g->act_u[i]]) << 3), lut8192);
                __m256i nlh = _mm256_and_si256(_mm256_blend_epi32(w2, _mm256_srli_epi16(w2, 4), 0xF0), m0f);
                __m256i t0  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp +  0)));
                __m256i t1  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 16)));
                __m256i t2  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(tp + 32)));
                __m256i b0 = _mm256_shuffle_epi8(t0, nlh);
                __m256i b1 = _mm256_shuffle_epi8(t1, nlh);
                __m256i b2 = _mm256_shuffle_epi8(t2, nlh);
                e0 = _mm256_add_epi16(e0, _mm256_and_si256(b0, m_lo));
                o0 = _mm256_add_epi16(o0, _mm256_srli_epi16(b0, 8));
                e1 = _mm256_add_epi16(e1, _mm256_and_si256(b1, m_lo));
                o1 = _mm256_add_epi16(o1, _mm256_srli_epi16(b1, 8));
                e2 = _mm256_add_epi16(e2, _mm256_and_si256(b2, m_lo));
                o2 = _mm256_add_epi16(o2, _mm256_srli_epi16(b2, 8));
            }
        }
        __m256i p0_lo = _mm256_unpacklo_epi16(e0, o0), p0_hi = _mm256_unpackhi_epi16(e0, o0);
        __m256i p1_lo = _mm256_unpacklo_epi16(e1, o1), p1_hi = _mm256_unpackhi_epi16(e1, o1);
        __m256i p2_lo = _mm256_unpacklo_epi16(e2, o2), p2_hi = _mm256_unpackhi_epi16(e2, o2);
        int32_t* o = out_acc128 + ((size_t)tk_l << 5);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_castsi256_si128(p0_lo), _mm256_castsi256_si128(p1_lo), _mm256_castsi256_si128(p2_lo),
            _mm256_castsi256_si128(p0_hi), _mm256_castsi256_si128(p1_hi), _mm256_castsi256_si128(p2_hi),
            vbias, o + 0);
        arkm_avx2_combine_transpose_store_s8(
            _mm256_extracti128_si256(p0_lo, 1), _mm256_extracti128_si256(p1_lo, 1), _mm256_extracti128_si256(p2_lo, 1),
            _mm256_extracti128_si256(p0_hi, 1), _mm256_extracti128_si256(p1_hi, 1), _mm256_extracti128_si256(p2_hi, 1),
            vbias, o + 4);
    }
}
#endif

#if ARKM_HAS_RVV10
/* Active-Row-Only Fused `4-in-13 -> RVV 1.0 vrgather.vv` `0-MUL` `32-col` Twin (`0` MUL, `0` FP, Allowlist audited!). */
ARKM_API ARKM_NOINLINE
void arkm_tile32_tbl3_bias_pack13_rvv10(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_pk13,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc32
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        for (int32_t k = 0; k < 32; ++k) {
            out_acc32[k] = 0;
            __asm__ __volatile__("" ::: "memory");
        }
        return;
    }
    ARKM_ALIGN64 uint8_t unp_act[64 * 16];
    uint8_t* du = unp_act;
    if (na == 64) {
        const uint8_t* pk = w_pk13;
        for (int32_t i = 0; i < 64; ++i, pk += 13u, du += 16u) {
            arkm_unpack_4in13_row16_inline(pk, lut8192, du);
        }
    } else {
        for (int32_t i = 0; i < na; ++i, du += 16u) {
            arkm_unpack_4in13_row16_inline(w_pk13 + (size_t)off13_64[g->act_u[i]], lut8192, du);
        }
    }
    arkm_rvv10_tbl3_exec32(na, g->t[0], unp_act, NULL, 16u, out_acc32);
}

/* Active-Row-Only Fused `4-in-13 -> RVV 1.0 vrgather.vv` `0-MUL` `wide256` (`104 B/u`) Split-Half (`128` cols) Twin! */
ARKM_API ARKM_NOINLINE
void arkm_tile256_wide_tbl3_bias_pack13_rvv10(
    const ArkTblGroupBias3_48* g,
    const uint8_t* w_blk104,
    int32_t half,
    const uint16_t* lut8192,
    const uint16_t* off13_64,
    int32_t* out_acc128
) {
    int32_t na = g->n_act;
    if (na <= 0) {
        for (int32_t k = 0; k < 128; ++k) {
            out_acc128[k] = 0;
            __asm__ __volatile__("" ::: "memory");
        }
        return;
    }
    ARKM_ALIGN64 uint8_t unp_act[64 * 16];
    const uint8_t* base_t = w_blk104 + (half ? 52u : 0u);
    for (int32_t tk_l = 0; tk_l < 4; ++tk_l, base_t += 13u) {
        uint8_t* du = unp_act;
        if (na == 64) {
            const uint8_t* wp = base_t;
            for (int32_t i = 0; i < 64; ++i, wp += 104u, du += 16u) {
                arkm_unpack_4in13_row16_inline(wp, lut8192, du);
            }
        } else {
            for (int32_t i = 0; i < na; ++i, du += 16u) {
                arkm_unpack_4in13_row16_inline(base_t + (((size_t)off13_64[g->act_u[i]]) << 3), lut8192, du);
            }
        }
        arkm_rvv10_tbl3_exec32(na, g->t[0], unp_act, NULL, 16u, out_acc128 + ((size_t)tk_l << 5));
    }
}
#endif

static int arkm_pack_4in13_row16(const uint8_t* in16, uint8_t* out13) {
    uint64_t idx[8];
    for (int m = 0; m < 8; ++m) {
        uint8_t b0 = in16[m * 2], b1 = in16[m * 2 + 1];
        uint8_t c0 = ARKM_NIB_TO_CODE9[b0 & 0x0Fu];
        uint8_t c1 = ARKM_NIB_TO_CODE9[b0 >> 4];
        uint8_t c2 = ARKM_NIB_TO_CODE9[b1 & 0x0Fu];
        uint8_t c3 = ARKM_NIB_TO_CODE9[b1 >> 4];
        if ((c0 | c1 | c2 | c3) & 0xF0u) return -1;
        idx[m] = (uint64_t)c0 + 9ULL * (uint64_t)c1 + 81ULL * (uint64_t)c2 + 729ULL * (uint64_t)c3;
    }
    uint64_t lo64 = idx[0] | (idx[1] << 13) | (idx[2] << 26) | (idx[3] << 39) | ((idx[4] & 0xFFFULL) << 52);
    uint64_t hi40 = (idx[4] >> 12) | (idx[5] << 1) | (idx[6] << 14) | (idx[7] << 27);
    uint32_t hi32 = (uint32_t)(hi40 & 0xFFFFFFFFULL);
    memcpy(out13, &lo64, 8u);
    memcpy(out13 + 8u, &hi32, 4u);
    out13[12] = (uint8_t)((hi40 >> 32) & 0xFFu);
    return 0;
}

static void arkm_power_mat_free(ArkPowerMatQ18* m) {
    if (!m) return;
    if (!m->is_mmap_view) {
        arkm_free_aligned(m->w_tiles);
        if (!m->is_aosoa) arkm_free_aligned(m->alpha_q20);
    }
    memset(m, 0, sizeof(*m));
}

/* Pure-integer base-9 unpacker (`alpha_q20_in` or `alpha_f32_bits_in` with `0` FP instructions!).
 * Returns `ARK_MOSAIC_OK` or `ARK_MOSAIC_ERR_OOM` (strict No-OOM fallible allocation!). */
static int arkm_power_mat_pack_base9_q20(
    ArkPowerMatQ18* m,
    int32_t d_in,
    int32_t d_out,
    const uint16_t* u16_base9,
    size_t u16_offset_elems,
    const int32_t* alpha_q20_in,
    const uint32_t* alpha_f32_bits_in
) {
    memset(m, 0, sizeof(*m));
    if (d_in <= 0 || d_out <= 0) return ARK_MOSAIC_ERR_BOUNDS;
    m->d_in = d_in;
    m->d_out = d_out;
    m->d_out_pad32 = (d_out + 31) & ~31;
    m->n_tiles32 = m->d_out_pad32 >> 5;
    m->group_len = (d_in % 64 == 0) ? 64 : ((d_in % 32 == 0) ? 32 : d_in);
    m->n_groups = d_in / m->group_len;
    m->is_mmap_view = 0;

    size_t n_tot = (size_t)d_in * (size_t)d_out;
    uint8_t* codes = (uint8_t*)malloc(n_tot + 8u);
    if (!codes) return ARK_MOSAIC_ERR_OOM;

    size_t start_elem = u16_offset_elems;
    size_t end_elem = u16_offset_elems + n_tot;
    size_t w0 = start_elem / 5u;
    size_t w1 = (end_elem + 4u) / 5u;
    for (size_t wi = w0; wi < w1; ++wi) {
        uint32_t rem = (uint32_t)u16_base9[wi];
        for (size_t k = 0; k < 5u; ++k) {
            uint8_t c = (uint8_t)(rem % 9u);
            rem /= 9u;
            size_t ge = wi * 5u + k;
            if (ge >= start_elem && ge < end_elem) {
                codes[ge - start_elem] = c;
            }
        }
    }

    size_t w_words = (size_t)m->n_tiles32 * (size_t)m->n_groups * (size_t)m->group_len * 4u;
    size_t a_words = (size_t)m->n_tiles32 * (size_t)m->n_groups * 32u;
    m->w_tiles = (uint32_t*)arkm_alloc_aligned(w_words * sizeof(uint32_t), 64u);
    m->alpha_q20 = (int32_t*)arkm_alloc_aligned(a_words * sizeof(int32_t), 64u);
    if (!m->w_tiles || !m->alpha_q20) {
        free(codes);
        arkm_power_mat_free(m);
        return ARK_MOSAIC_ERR_OOM;
    }
    memset(m->w_tiles, 0, w_words * sizeof(uint32_t));
    memset(m->alpha_q20, 0, a_words * sizeof(int32_t));

    for (int32_t ti = 0; ti < m->n_tiles32; ++ti) {
        int32_t j0 = ti << 5;
        for (int32_t b = 0; b < m->n_groups; ++b) {
            int32_t* al_dst = m->alpha_q20 + (((size_t)ti * (size_t)m->n_groups + (size_t)b) << 5);
            for (int32_t c = 0; c < 32; ++c) {
                int32_t j = j0 + c;
                if (j < d_out) {
                    size_t aidx = (size_t)b * (size_t)d_out + (size_t)j;
                    al_dst[c] = alpha_q20_in
                        ? alpha_q20_in[aidx]
                        : arkon_q18_f32bits_to_fixed_rne(alpha_f32_bits_in[aidx], 20);
                }
            }
            uint32_t* wt_dst = m->w_tiles + (((size_t)ti * (size_t)m->n_groups + (size_t)b) * (size_t)m->group_len * 4u);
            int32_t i_base = b * m->group_len;
            for (int32_t u = 0; u < m->group_len; ++u) {
                const uint8_t* row_c = codes + (size_t)(i_base + u) * (size_t)d_out;
                uint32_t* wp = wt_dst + ((size_t)u << 2);
                for (int s = 0; s < 8; ++s) {
                    uint32_t sh = (uint32_t)(s << 2);
                    for (int lane = 0; lane < 4; ++lane) {
                        int32_t j = j0 + (s << 2) + lane;
                        if (j < d_out) {
                            uint8_t cd = row_c[j];
                            uint32_t nib = (cd <= 8u) ? (uint32_t)ARKM_CODE9_TO_NIB[cd] : 0u;
                            wp[lane] |= (nib << sh);
                        }
                    }
                }
            }
        }
    }
    free(codes);
    return ARK_MOSAIC_OK;
}

static ARKM_FORCEINLINE int arkm_mul_sz_ok(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > (~((size_t)0u)) / a) return 0;
    *out = a * b;
    return 1;
}
static ARKM_FORCEINLINE int arkm_add_sz_ok(size_t a, size_t b, size_t* out) {
    if (b > (~((size_t)0u)) - a) return 0;
    *out = a + b;
    return 1;
}

/* Bind an `ArkPowerMatQ18` zero-copy in-place to a 64B-aligned `ARKPWR02/03/04` read-only `mmap` slice (`0` malloc!). */
static int arkm_power_mat_bind_mmap_v5(
    ArkPowerMatQ18* m,
    int32_t d_in,
    int32_t d_out,
    const uint8_t* base_ptr,
    size_t total_len,
    size_t* io_off,
    int32_t is_aosoa,
    int32_t alpha_i16,
    int32_t is_wide256,
    int32_t is_pack13
) {
    memset(m, 0, sizeof(*m));
    if (d_in <= 0 || d_out <= 0 || d_out > 2147483616) return ARK_MOSAIC_ERR_BOUNDS;
    int32_t w256 = (is_aosoa && is_wide256 && ((d_out & 255) == 0)) ? 1 : 0;
    if (is_wide256 && (!is_aosoa || (d_out & 255) != 0)) return ARK_MOSAIC_ERR_BOUNDS;
    if (is_pack13 && !is_aosoa) return ARK_MOSAIC_ERR_BOUNDS;
    m->d_in = d_in;
    m->d_out = d_out;
    m->d_out_pad32 = (d_out + 31) & ~31;
    m->n_tiles32 = m->d_out_pad32 >> 5;
    m->group_len = (d_in % 64 == 0) ? 64 : ((d_in % 32 == 0) ? 32 : d_in);
    if (is_pack13 && m->group_len > 64) return ARK_MOSAIC_ERR_BOUNDS;
    m->n_groups = d_in / m->group_len;
    m->is_mmap_view = 1;
    m->is_aosoa = is_aosoa ? 1 : 0;
    m->alpha_is_i16 = (is_aosoa && alpha_i16) ? 1 : 0;
    m->is_wide256 = w256;
    m->is_pack13 = is_pack13 ? 1 : 0;

    size_t n_blk = 0u, end_off = 0u;
    if (!arkm_mul_sz_ok((size_t)m->n_tiles32, (size_t)m->n_groups, &n_blk)) return ARK_MOSAIC_ERR_BOUNDS;
    if (*io_off > (~((size_t)0u)) - 63u) return ARK_MOSAIC_ERR_BOUNDS;
    size_t off = (*io_off + 63u) & ~((size_t)63u);
    if (is_aosoa) {
        if (m->alpha_is_i16) {
            if (!arkm_add_sz_ok(off, n_blk, &end_off) || end_off > total_len) return ARK_MOSAIC_ERR_BOUNDS;
            const uint8_t* sh_ptr = base_ptr + off;
            for (size_t i = 0u; i < n_blk; ++i) {
                if (sh_ptr[i] > 16u) return ARK_MOSAIC_ERR_BOUNDS;
            }
            m->alpha_sh = sh_ptr;
            if (end_off > (~((size_t)0u)) - 63u) return ARK_MOSAIC_ERR_BOUNDS;
            off = (end_off + 63u) & ~((size_t)63u);
        }
        size_t tot_bytes = 0u;
        if (w256) {
            if (off > (~((size_t)0u)) - 127u) return ARK_MOSAIC_ERR_BOUNDS;
            off = (off + 127u) & ~((size_t)127u);
            size_t n_blk256 = 0u;
            if (!arkm_mul_sz_ok((size_t)(m->n_tiles32 >> 3), (size_t)m->n_groups, &n_blk256) ||
                !arkm_mul_sz_ok(n_blk256, arkm_wide256_blk_stride_vp(m->group_len, m->alpha_is_i16, m->is_pack13), &tot_bytes) ||
                !arkm_add_sz_ok(off, tot_bytes, &end_off) || end_off > total_len) return ARK_MOSAIC_ERR_BOUNDS;
        } else {
            if (!arkm_mul_sz_ok(n_blk, arkm_aosoa_blk_stride_vp(m->group_len, m->alpha_is_i16, m->is_pack13), &tot_bytes) ||
                !arkm_add_sz_ok(off, tot_bytes, &end_off) || end_off > total_len) return ARK_MOSAIC_ERR_BOUNDS;
        }
        m->w_tiles = (uint32_t*)(uintptr_t)(base_ptr + off);
        m->alpha_q20 = NULL;
        if (end_off > (~((size_t)0u)) - 63u) return ARK_MOSAIC_ERR_BOUNDS;
        *io_off = (end_off + 63u) & ~((size_t)63u);
        return ARK_MOSAIC_OK;
    }
    size_t gl_u4 = 0u, w_bytes = 0u, a_bytes = 0u;
    if (!arkm_mul_sz_ok((size_t)m->group_len, 4u * sizeof(uint32_t), &gl_u4) ||
        !arkm_mul_sz_ok(n_blk, gl_u4, &w_bytes) ||
        !arkm_mul_sz_ok(n_blk, 32u * sizeof(int32_t), &a_bytes) ||
        !arkm_add_sz_ok(off, w_bytes, &end_off) || end_off > total_len) return ARK_MOSAIC_ERR_BOUNDS;
    m->w_tiles = (uint32_t*)(uintptr_t)(base_ptr + off);
    if (end_off > (~((size_t)0u)) - 63u) return ARK_MOSAIC_ERR_BOUNDS;
    off = (end_off + 63u) & ~((size_t)63u);
    if (!arkm_add_sz_ok(off, a_bytes, &end_off) || end_off > total_len) return ARK_MOSAIC_ERR_BOUNDS;
    m->alpha_q20 = (int32_t*)(uintptr_t)(base_ptr + off);
    if (end_off > (~((size_t)0u)) - 63u) return ARK_MOSAIC_ERR_BOUNDS;
    *io_off = (end_off + 63u) & ~((size_t)63u);
    return ARK_MOSAIC_OK;
}

static int arkm_power_mat_bind_mmap_v4(
    ArkPowerMatQ18* m,
    int32_t d_in,
    int32_t d_out,
    const uint8_t* base_ptr,
    size_t total_len,
    size_t* io_off,
    int32_t is_aosoa,
    int32_t alpha_i16,
    int32_t is_wide256
) {
    return arkm_power_mat_bind_mmap_v5(m, d_in, d_out, base_ptr, total_len, io_off, is_aosoa, alpha_i16, is_wide256, 0);
}

static int arkm_power_mat_bind_mmap_v3(
    ArkPowerMatQ18* m,
    int32_t d_in,
    int32_t d_out,
    const uint8_t* base_ptr,
    size_t total_len,
    size_t* io_off,
    int32_t is_aosoa,
    int32_t alpha_i16
) {
    return arkm_power_mat_bind_mmap_v4(m, d_in, d_out, base_ptr, total_len, io_off, is_aosoa, alpha_i16, 0);
}

static ARKM_MAYBE_UNUSED int arkm_power_mat_bind_mmap_aosoa(
    ArkPowerMatQ18* m, int32_t d_in, int32_t d_out,
    const uint8_t* base_ptr, size_t total_len, size_t* io_off, int32_t is_aosoa
) {
    return arkm_power_mat_bind_mmap_v3(m, d_in, d_out, base_ptr, total_len, io_off, is_aosoa, 0);
}

static ARKM_MAYBE_UNUSED int arkm_power_mat_bind_mmap(
    ArkPowerMatQ18* m,
    int32_t d_in,
    int32_t d_out,
    const uint8_t* base_ptr,
    size_t total_len,
    size_t* io_off
) {
    return arkm_power_mat_bind_mmap_aosoa(m, d_in, d_out, base_ptr, total_len, io_off, 0);
}

typedef struct {
    const ArkPowerMatQ18* mat;
    const int32_t* x_td;
    const uint64_t* nz_masks; /* optional `[T * n_groups]` precomputed nonzero bitmasks */
    const void* tbl_groups;   /* optional `[T * n_groups]` precomputed `ArkTblGroupBias3_48` (NEON / AVX2) */
    int32_t use_tbl3_sp;
    int32_t T;
    int32_t use_zero_skip;
    int32_t force_scalar;
    int32_t rshift_out;
    const int32_t* row_preshift; /* optional per-token preshift `[T]` */
    int32_t* y_td;
} ArkGemmJobQ18;

static ARKM_FORCEINLINE void arkm_alpha_fold32_i16sh_i64(const int32_t* acc, const int16_t* al16, uint8_t a_sh, int64_t* s0) {
    uint32_t sh_u = (a_sh <= 16u) ? (uint32_t)a_sh : 0u;
#if ARKM_HAS_NEON
    int32x4_t vsh = vdupq_n_s32((int32_t)sh_u);
    for (int k = 0; k < 32; k += 8) {
        int16x8_t a8 = vld1q_s16(al16 + k);
        int32x4_t av0 = vshlq_s32(vmovl_s16(vget_low_s16(a8)), vsh);
        int32x4_t av1 = vshlq_s32(vmovl_high_s16(a8), vsh);
        int32x4_t c0 = vld1q_s32(acc + k);
        int32x4_t c1 = vld1q_s32(acc + k + 4);
        vst1q_s64(s0 + k,     vmlal_s32(vld1q_s64(s0 + k),     vget_low_s32(c0),  vget_low_s32(av0)));
        vst1q_s64(s0 + k + 2, vmlal_high_s32(vld1q_s64(s0 + k + 2), c0, av0));
        vst1q_s64(s0 + k + 4, vmlal_s32(vld1q_s64(s0 + k + 4), vget_low_s32(c1),  vget_low_s32(av1)));
        vst1q_s64(s0 + k + 6, vmlal_high_s32(vld1q_s64(s0 + k + 6), c1, av1));
    }
#elif ARKM_HAS_AVX2
    __m256i vsh = _mm256_set1_epi32((int32_t)sh_u);
    for (int k = 0; k < 32; k += 8) {
        __m256i av = _mm256_sllv_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(al16 + k))), vsh);
        __m256i ac0 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(acc + k)));
        __m256i av0 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(av));
        __m256i ac1 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(acc + k + 4)));
        __m256i av1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(av, 1));
        _mm256_storeu_si256((__m256i*)(s0 + k),     _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(s0 + k)),     _mm256_mul_epi32(ac0, av0)));
        _mm256_storeu_si256((__m256i*)(s0 + k + 4), _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(s0 + k + 4)), _mm256_mul_epi32(ac1, av1)));
    }
#else
    int64_t mul_sh = 1LL << sh_u;
    for (int c = 0; c < 32; ++c) s0[c] += (int64_t)acc[c] * ((int64_t)al16[c] * mul_sh);
#endif
}

/* `arkond v3.13`: Vectorized `alpha_q20` epilogue fold (strictly OUTSIDE `0-MUL` Base-9 kernels!) */
static ARKM_FORCEINLINE void arkm_alpha_fold32_i64(const int32_t* acc, const int32_t* al, int64_t* s0) {
#if ARKM_HAS_NEON
    for (int k = 0; k < 32; k += 4) {
        int32x4_t ac = vld1q_s32(acc + k);
        int32x4_t av = vld1q_s32(al + k);
        vst1q_s64(s0 + k,     vmlal_s32(vld1q_s64(s0 + k),     vget_low_s32(ac), vget_low_s32(av)));
        vst1q_s64(s0 + k + 2, vmlal_high_s32(vld1q_s64(s0 + k + 2), ac, av));
    }
#elif ARKM_HAS_AVX2
    for (int k = 0; k < 32; k += 4) {
        __m256i ac64 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(acc + k)));
        __m256i av64 = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(al + k)));
        __m256i sv   = _mm256_loadu_si256((const __m256i*)(s0 + k));
        _mm256_storeu_si256((__m256i*)(s0 + k), _mm256_add_epi64(sv, _mm256_mul_epi32(ac64, av64)));
    }
#else
    for (int c = 0; c < 32; ++c) s0[c] += (int64_t)acc[c] * (int64_t)al[c];
#endif
}

static void arkm_power_gemm_tile_worker_q18(void* vctx, int32_t tile_idx, ArkWorkerScratchV3* sc) {
    const ArkGemmJobQ18* job = (const ArkGemmJobQ18*)vctx;
    const ArkPowerMatQ18* m = job->mat;
    int32_t j0 = tile_idx << 5;
    int32_t gl = m->group_len;
    int32_t ng = m->n_groups;
    int32_t d_in = m->d_in;
    int32_t d_out = m->d_out;
    int32_t c_lim = (j0 + 32 <= d_out) ? 32 : (d_out - j0);
    int32_t* acc0 = sc->acc32;
    int32_t* acc1 = sc->acc32_b;
    const uint64_t* nz_ptr = job->nz_masks;
    int64_t sum64_blk[8 * 32];

    for (int32_t t_base = 0; t_base < job->T; t_base += 8) {
        int32_t tb = job->T - t_base;
        if (tb > 8) tb = 8;
        memset(sum64_blk, 0, (size_t)tb * 32u * sizeof(int64_t));

        const int32_t is_aosoa = m->is_aosoa;
        const int32_t a_i16 = m->alpha_is_i16;
        const int32_t is_p13 = m->is_pack13;
        const size_t blk_stride = is_aosoa ? arkm_aosoa_blk_stride_vp(gl, a_i16, is_p13) : 0u;
        const size_t al_off_b = is_aosoa ? arkm_aosoa_al_off_p(gl, is_p13) : 0u;
        const uint16_t* lut13 = g_arkm_lut_4in13;
        /* Weight-stationary outer `b` loop (`t_sub = 8` keeps `sum64_blk (2 KiB) + wt + tg` L1d-resident!). */
        for (int32_t b = 0; b < ng; ++b) {
            size_t gb_idx = (size_t)tile_idx * (size_t)ng + (size_t)b;
            const uint32_t* wt;
            const int32_t* al;
            uint8_t a_sh = 0u;
            if (is_aosoa) {
                const uint8_t* blk = (const uint8_t*)m->w_tiles + gb_idx * blk_stride;
                wt = (const uint32_t*)blk;
                al = (const int32_t*)(blk + al_off_b);
                if (a_i16) a_sh = m->alpha_sh[gb_idx];
            } else {
                wt = m->w_tiles + gb_idx * (size_t)gl * 4u;
                al = m->alpha_q20 + (gb_idx << 5);
            }
#if ARKM_HAS_NEON
            if (job->tbl_groups && !job->force_scalar && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)job->tbl_groups;
                if (is_p13) {
                    if (tb == 1) {
                        const ArkTblGroupBias3_48* tg0 = &tg_base[(size_t)t_base * (size_t)ng + (size_t)b];
                        if (tg0->n_act == 0) continue;
                        if (tg0->bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_neon(tg0, (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_base[(size_t)(t_base + tl_c) * (size_t)ng + (size_t)b].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    const ArkTblGroupBias3_48* tg = &tg_base[(size_t)(t_base + tl) * (size_t)ng + (size_t)b];
                    if (tl + 1 < tb && gl == 64 && tg->bias3_ok && tg->n_act == 64) {
                        const ArkTblGroupBias3_48* tg1 = tg + (size_t)ng;
                        if (tg1->bias3_ok && tg1->n_act == 64) {
                            arkm_tile32_tbl3_bias_dense64_t2_neon(tg, tg1, (const uint8_t*)wt, acc0, acc1);
                            if (a_i16) {
                                arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                            } else {
                                arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                            }
                            tl += 2;
                            continue;
                        }
                    }
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        if (tg->n_act == 64 && gl == 64) arkm_tile32_tbl3_bias_dense64_neon(tg, (const uint8_t*)wt, acc0);
                        else if (job->use_tbl3_sp)       arkm_tile32_tbl3_bias_sp_neon(tg, wt, acc0);
                        else                             arkm_tile32_tbl3_bias_u2_neon(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = job->x_td + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_neon(x0, wt, gl, job->use_zero_skip, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#elif ARKM_HAS_AVX2
            if (job->tbl_groups && !job->force_scalar && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)job->tbl_groups;
                if (is_p13) {
                    if (tb == 1) {
                        const ArkTblGroupBias3_48* tg0 = &tg_base[(size_t)t_base * (size_t)ng + (size_t)b];
                        if (tg0->n_act == 0) continue;
                        if (tg0->bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_avx2(tg0, (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_base[(size_t)(t_base + tl_c) * (size_t)ng + (size_t)b].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    const ArkTblGroupBias3_48* tg = &tg_base[(size_t)(t_base + tl) * (size_t)ng + (size_t)b];
                    if (tl + 1 < tb && gl == 64 && tg->bias3_ok && tg->n_act == 64) {
                        const ArkTblGroupBias3_48* tg1 = tg + (size_t)ng;
                        if (tg1->bias3_ok && tg1->n_act == 64) {
                            arkm_tile32_tbl3_bias_dense64_t2_avx2(tg, tg1, (const uint8_t*)wt, acc0, acc1);
                            if (a_i16) {
                                arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                            } else {
                                arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                            }
                            tl += 2;
                            continue;
                        }
                    }
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        arkm_tile32_tbl3_bias_avx2(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = job->x_td + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_avx2(x0, wt, gl, job->use_zero_skip, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#elif ARKM_HAS_RVV10
            if (job->tbl_groups && arkm_runtime_use_tbl3(job->force_scalar) && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)job->tbl_groups;
                if (is_p13) {
                    if (tb == 1) {
                        const ArkTblGroupBias3_48* tg0 = &tg_base[(size_t)t_base * (size_t)ng + (size_t)b];
                        if (tg0->n_act == 0) continue;
                        if (tg0->bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_rvv10(tg0, (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_base[(size_t)(t_base + tl_c) * (size_t)ng + (size_t)b].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    if (tl + 1 < tb && gl == 64) {
                        const ArkTblGroupBias3_48* tg0 = &tg_base[(size_t)(t_base + tl) * (size_t)ng + (size_t)b];
                        const ArkTblGroupBias3_48* tg1 = &tg_base[(size_t)(t_base + tl + 1) * (size_t)ng + (size_t)b];
                        if (tg0->bias3_ok && tg1->bias3_ok && tg0->n_act == 64 && tg1->n_act == 64) {
                            arkm_tile32_tbl3_bias_dense64_t2_rvv10(tg0, tg1, wt, acc0, acc1);
                            if (a_i16) {
                                arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                            } else {
                                arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                                arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                            }
                            tl += 2;
                            continue;
                        }
                    }
                    const ArkTblGroupBias3_48* tg = &tg_base[(size_t)(t_base + tl) * (size_t)ng + (size_t)b];
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        arkm_tile32_tbl3_bias_rvv10(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = job->x_td + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_rvv10(x0, wt, gl, job->use_zero_skip, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#endif
            if (is_p13) {
                const uint8_t* pk = (const uint8_t*)wt;
                uint8_t* unp = sc->w_unp;
                for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                    arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                }
                wt = (const uint32_t*)(const void*)sc->w_unp;
            }
            int32_t tl = 0;
            for (; tl + 1 < tb; tl += 2) {
                const int32_t* x0 = job->x_td + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                const int32_t* x1 = x0 + (size_t)d_in;
                uint64_t m0 = nz_ptr ? nz_ptr[(size_t)(t_base + tl) * (size_t)ng + (size_t)b]
                                     : arkm_group_nz_mask64(x0, gl, job->use_zero_skip);
                uint64_t m1 = nz_ptr ? nz_ptr[(size_t)(t_base + tl + 1) * (size_t)ng + (size_t)b]
                                     : arkm_group_nz_mask64(x1, gl, job->use_zero_skip);
                if (job->force_scalar) {
                    arkon_q18_power_tile32_dot64_t2_scalar(x0, x1, wt, gl, job->use_zero_skip, m0, m1, acc0, acc1);
                } else {
                    arkon_q18_power_tile32_dot64_t2_auto(x0, x1, wt, gl, job->use_zero_skip, m0, m1, acc0, acc1);
                }
                int64_t* s0 = sum64_blk + (size_t)tl * 32u;
                int64_t* s1 = s0 + 32u;
                if (a_i16) {
                    arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, s0);
                    arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, s1);
                } else {
                    arkm_alpha_fold32_i64(acc0, al, s0);
                    arkm_alpha_fold32_i64(acc1, al, s1);
                }
            }
            if (tl < tb) {
                const int32_t* x0 = job->x_td + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                if (job->force_scalar) {
                    arkon_q18_power_tile32_dot64_scalar(x0, wt, gl, job->use_zero_skip, acc0);
                } else {
                    arkon_q18_power_tile32_dot64_auto(x0, wt, gl, job->use_zero_skip, acc0);
                }
                int64_t* s0 = sum64_blk + (size_t)tl * 32u;
                if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, s0);
                else       arkm_alpha_fold32_i64(acc0, al, s0);
            }
        }
        for (int32_t tl = 0; tl < tb; ++tl) {
            int32_t t = t_base + tl;
            int32_t rsh = job->rshift_out - (job->row_preshift ? job->row_preshift[t] : 0);
            int32_t* yt = job->y_td + (size_t)t * (size_t)d_out;
            const int64_t* s0 = sum64_blk + (size_t)tl * 32u;
            for (int32_t c = 0; c < c_lim; ++c) {
                yt[j0 + c] = arkm_scale_shift_clamp_i32(s0[c], rsh);
            }
        }
    }
}

/* Zero-Float Multi-Threaded `0-MUL` Benchmark & Canonical Cross-ISA `SHA-256` Verifier (`us` elapsed).
 * Produces `SHA-256 = 715cfe90398a1f63db7caca0329404a524a1dafdd535f764745891735c5e326e` on canonical fixture! */
ARKM_API uint64_t arkon_q18_bench_power_gemm_mt_us(
    const uint16_t* u16_in, const uint32_t* al_in_f32_bits, int32_t d_in1, int32_t d_mid,
    const uint16_t* u16_out, const uint32_t* al_out_f32_bits, int32_t d_out2,
    const int32_t* hb_q18, const uint64_t* neg_m8, int32_t T,
    int32_t n_threads, int32_t use_zero_skip, int32_t force_scalar, int32_t n_iters,
    int32_t* y_out_q18
) {
    ArkThreadPoolV3* pool = (ArkThreadPoolV3*)arkm_alloc_aligned(sizeof(ArkThreadPoolV3), 128u);
    if (!pool) return 0ULL;
    arkm_pool_init(pool, n_threads);
    arkm_pool_begin_burst(pool);

    ArkPowerMatQ18 m_in, m_out;
    if (arkm_power_mat_pack_base9_q20(&m_in, d_in1, d_mid, u16_in, 0, NULL, al_in_f32_bits) != 0 ||
        arkm_power_mat_pack_base9_q20(&m_out, d_mid, d_out2, u16_out, 0, NULL, al_out_f32_bits) != 0) {
        arkm_power_mat_free(&m_in);
        arkm_power_mat_free(&m_out);
        arkm_pool_destroy(pool);
        arkm_free_aligned(pool);
        return 0ULL;
    }

    int32_t* hbm = (int32_t*)arkm_alloc_aligned((size_t)T * (size_t)d_in1 * sizeof(int32_t), 64u);
    int32_t* pre = (int32_t*)arkm_alloc_aligned((size_t)T * (size_t)d_mid * sizeof(int32_t), 64u);
    int32_t* hid = (int32_t*)arkm_alloc_aligned((size_t)T * (size_t)d_mid * sizeof(int32_t), 64u);
    if (!hbm || !pre || !hid) {
        arkm_pool_end_burst(pool);
        arkm_free_aligned(hbm);
        arkm_free_aligned(pre);
        arkm_free_aligned(hid);
        arkm_power_mat_free(&m_in);
        arkm_power_mat_free(&m_out);
        arkm_pool_destroy(pool);
        arkm_free_aligned(pool);
        return 0ULL;
    }

    uint64_t* nz1 = (uint64_t*)arkm_alloc_aligned((size_t)T * (size_t)m_in.n_groups * sizeof(uint64_t), 64u);
    uint64_t* nz2 = (uint64_t*)arkm_alloc_aligned((size_t)T * (size_t)m_out.n_groups * sizeof(uint64_t), 64u);
#if ARKM_HAS_TBL3
    ArkTblGroupBias3_48* tg1 = (m_in.group_len <= 64 && arkm_runtime_use_tbl3(force_scalar)) ? (ArkTblGroupBias3_48*)arkm_alloc_aligned((size_t)T * (size_t)m_in.n_groups * sizeof(ArkTblGroupBias3_48), 64u) : NULL;
    ArkTblGroupBias3_48* tg2 = (m_out.group_len <= 64 && arkm_runtime_use_tbl3(force_scalar)) ? (ArkTblGroupBias3_48*)arkm_alloc_aligned((size_t)T * (size_t)m_out.n_groups * sizeof(ArkTblGroupBias3_48), 64u) : NULL;
#else
    void* tg1 = NULL;
    void* tg2 = NULL;
#endif
#if ARKM_HAS_NEON
    int32_t use_sp = arkm_autocal_tbl3_sp();
#else
    int32_t use_sp = 0;
#endif

    int32_t g1_opt = (n_threads > 1) ? ((m_in.n_tiles32 + n_threads - 1) / n_threads) : 1;
    int32_t g2_opt = (n_threads > 1) ? ((m_out.n_tiles32 + n_threads - 1) / n_threads) : 1;
    uint64_t t0 = arkm_now_us();
    for (int32_t it = 0; it < n_iters; ++it) {
        if (d_in1 == 512 && neg_m8 != NULL) {
            for (int32_t t = 0; t < T; ++t) {
                arkon_q18_xor_flip512(hb_q18 + (size_t)t * 512u, neg_m8 + (size_t)t * 8u, hbm + (size_t)t * 512u);
            }
        } else {
            memcpy(hbm, hb_q18, (size_t)T * (size_t)d_in1 * sizeof(int32_t));
        }
#if ARKM_HAS_TBL3
        if (tg1 && arkm_runtime_use_tbl3(force_scalar)) {
            for (int32_t t = 0; t < T; ++t) {
                const int32_t* xt = hbm + (size_t)t * (size_t)d_in1;
                for (int32_t b = 0; b < m_in.n_groups; ++b) {
                    arkm_build_tbl_bias3_auto48(xt + (size_t)b * (size_t)m_in.group_len, m_in.group_len, use_zero_skip, &tg1[(size_t)t * (size_t)m_in.n_groups + (size_t)b]);
                }
            }
        } else if (nz1) arkm_build_all_group_nz_masks(hbm, T, d_in1, m_in.group_len, m_in.n_groups, use_zero_skip, nz1);
#else
        if (nz1) arkm_build_all_group_nz_masks(hbm, T, d_in1, m_in.group_len, m_in.n_groups, use_zero_skip, nz1);
#endif
        ArkGemmJobQ18 j1 = { &m_in, hbm, nz1, tg1, use_sp, T, use_zero_skip, force_scalar, 20, NULL, pre };
        arkm_pool_run_static(pool, m_in.n_tiles32, arkm_power_gemm_tile_worker_q18, &j1);
        size_t n_m = (size_t)T * (size_t)d_mid;
        const int64_t cap_q18 = 4096LL * (1LL << 18);
        for (size_t i = 0; i < n_m; ++i) {
            int64_t v = (pre[i] > 0) ? (int64_t)pre[i] : 0LL;
            int64_t sq = arkm_ashr64(v * v, 18);
            if (sq > cap_q18) sq = cap_q18;
            hid[i] = (int32_t)sq;
        }
#if ARKM_HAS_TBL3
        if (tg2 && arkm_runtime_use_tbl3(force_scalar)) {
            for (int32_t t = 0; t < T; ++t) {
                const int32_t* xt = hid + (size_t)t * (size_t)d_mid;
                for (int32_t b = 0; b < m_out.n_groups; ++b) {
                    arkm_build_tbl_bias3_auto48(xt + (size_t)b * (size_t)m_out.group_len, m_out.group_len, use_zero_skip, &tg2[(size_t)t * (size_t)m_out.n_groups + (size_t)b]);
                }
            }
        } else if (nz2) arkm_build_all_group_nz_masks(hid, T, d_mid, m_out.group_len, m_out.n_groups, use_zero_skip, nz2);
#else
        if (nz2) arkm_build_all_group_nz_masks(hid, T, d_mid, m_out.group_len, m_out.n_groups, use_zero_skip, nz2);
#endif
        ArkGemmJobQ18 j2 = { &m_out, hid, nz2, tg2, use_sp, T, use_zero_skip, force_scalar, 20, NULL, y_out_q18 };
        arkm_pool_run_static(pool, m_out.n_tiles32, arkm_power_gemm_tile_worker_q18, &j2);
    }
    (void)g1_opt; (void)g2_opt;
    uint64_t dt_us = arkm_now_us() - t0;

    arkm_pool_end_burst(pool);
    arkm_free_aligned(tg1);
    arkm_free_aligned(tg2);
    arkm_free_aligned(nz1);
    arkm_free_aligned(nz2);
    arkm_free_aligned(hbm);
    arkm_free_aligned(pre);
    arkm_free_aligned(hid);
    arkm_power_mat_free(&m_in);
    arkm_power_mat_free(&m_out);
    arkm_pool_destroy(pool);
    arkm_free_aligned(pool);
    return (n_iters > 0) ? (dt_us / (uint64_t)n_iters) : dt_us;
}

/* Cross-platform Read-Only `mmap` + `64 KiB` Inactive Brick Physical Page Discard (`VROOOM SharedCachePool` P0) */
typedef struct {
    const uint8_t* ptr;
    size_t         len;
#if defined(_WIN32)
    HANDLE         h_file;
    HANDLE         h_map;
#else
    int            fd;
#endif
} ArkmReadOnlyMmap;

static int arkm_ro_mmap_open(ArkmReadOnlyMmap* mp, const char* path) {
    memset(mp, 0, sizeof(*mp));
#if defined(_WIN32)
    /* `arkond v3.23`: Decode UTF-8 paths via `CreateFileW` so Cyrillic/Unicode directories open natively on Windows! */
    HANDLE hf = INVALID_HANDLE_VALUE;
    if (path) {
        int wneed = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
        if (wneed > 0 && wneed <= 4096) {
            WCHAR wbuf[4096];
            if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wbuf, wneed) > 0) {
                hf = CreateFileW(wbuf, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            }
        }
        if (hf == INVALID_HANDLE_VALUE) {
            hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        }
    }
    mp->h_file = hf;
    if (mp->h_file == INVALID_HANDLE_VALUE) { mp->h_file = NULL; return ARK_MOSAIC_ERR_IO; }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(mp->h_file, &fsz) || fsz.QuadPart <= 64) {
        CloseHandle(mp->h_file); mp->h_file = NULL; return ARK_MOSAIC_ERR_IO;
    }
    mp->len = (size_t)fsz.QuadPart;
    mp->h_map = CreateFileMappingW(mp->h_file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mp->h_map) { CloseHandle(mp->h_file); mp->h_file = NULL; return ARK_MOSAIC_ERR_IO; }
    mp->ptr = (const uint8_t*)MapViewOfFile(mp->h_map, FILE_MAP_READ, 0, 0, 0);
    if (!mp->ptr) {
        CloseHandle(mp->h_map); CloseHandle(mp->h_file);
        mp->h_map = NULL; mp->h_file = NULL;
        return ARK_MOSAIC_ERR_IO;
    }
    return ARK_MOSAIC_OK;
#else
    mp->fd = open(path, O_RDONLY);
    if (mp->fd < 0) return ARK_MOSAIC_ERR_IO;
    struct stat st;
    if (fstat(mp->fd, &st) != 0 || st.st_size <= 64) {
        close(mp->fd); mp->fd = -1; return ARK_MOSAIC_ERR_IO;
    }
    mp->len = (size_t)st.st_size;
    void* p = mmap(NULL, mp->len, PROT_READ, MAP_PRIVATE, mp->fd, 0);
    if (p == MAP_FAILED) {
        close(mp->fd); mp->fd = -1; return ARK_MOSAIC_ERR_IO;
    }
    mp->ptr = (const uint8_t*)p;
    return ARK_MOSAIC_OK;
#endif
}

static void arkm_ro_mmap_close(ArkmReadOnlyMmap* mp) {
    if (!mp) return;
#if defined(_WIN32)
    if (mp->ptr) UnmapViewOfFile(mp->ptr);
    if (mp->h_map) CloseHandle(mp->h_map);
    if (mp->h_file) CloseHandle(mp->h_file);
#else
    if (mp->ptr && mp->len > 0) munmap((void*)(uintptr_t)mp->ptr, mp->len);
    if (mp->fd >= 0) close(mp->fd);
#endif
    memset(mp, 0, sizeof(*mp));
}

/* Discards physical RAM pages backing `[ptr, ptr + len)` (`64 KiB` clusters on Win32, OS `sysconf(_SC_PAGESIZE)` on POSIX).
 * STRICTLY FOR READ-ONLY FILE-BACKED MMAP VIEWS (`0 B` pagefile commit, instant page-table drop!). */
ARKM_API int32_t arkon_q18_discard_readonly_pages64k(const void* ptr, size_t len) {
    if (!ptr || len == 0u) return 0;
#if defined(_WIN32)
    if (len < 65536u) return 0;
    uintptr_t start = ((uintptr_t)ptr + 65535u) & ~((uintptr_t)65535u);
    uintptr_t end   = ((uintptr_t)ptr + len) & ~((uintptr_t)65535u);
    if (end <= start) return 0;
    size_t aligned_len = (size_t)(end - start);
    /* `VirtualUnlock` hints the Windows working-set trimmer safely on `PAGE_READONLY` `MapViewOfFile` views
     * (`OfferVirtualMemory`/`DiscardVirtualMemory` are restricted to `MEM_PRIVATE` `PAGE_READWRITE` pages). */
    (void)VirtualUnlock((LPVOID)start, aligned_len);
    return (int32_t)(aligned_len >> 10);
#else
    /* `arkond v3.23`: Align to OS page size (`4 KiB` / `16 KiB` / `64 KiB`) on POSIX so `4 KiB`-aligned Linux `mmap`
     * views discard 100% of inactive brick pages instead of collapsing `64 KiB` bricks to `0 KiB`! */
    long pgsz_l = sysconf(_SC_PAGESIZE);
    size_t pgsz = (pgsz_l > 0 && ((pgsz_l & (pgsz_l - 1)) == 0)) ? (size_t)pgsz_l : 4096u;
    if (len < pgsz) return 0;
    uintptr_t mask  = (uintptr_t)(pgsz - 1u);
    uintptr_t start = ((uintptr_t)ptr + mask) & ~mask;
    uintptr_t end   = ((uintptr_t)ptr + len) & ~mask;
    if (end <= start) return 0;
    size_t aligned_len = (size_t)(end - start);
    if (madvise((void*)start, aligned_len, MADV_DONTNEED) == 0) {
        return (int32_t)(aligned_len >> 10);
    }
    return 0;
#endif
}

ARKM_API uint64_t arkond_mosaic_q18_host_ram_mib(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0ULL) {
        return (uint64_t)(ms.ullTotalPhys >> 20);
    }
    return 4096ULL;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        return ((uint64_t)pages * (uint64_t)psize) >> 20;
    }
    return 4096ULL;
#endif
}

/* ============================================================================
 * SECTION 3B: `64 KiB` VA-Tagged `ArkSharedCachePool64K` (`vrooom-tex` P0)
 *             Win32 `VirtualAlloc` + `DiscardVirtualMemory`/`OfferVirtualMemory`
 *             POSIX `mmap(MAP_ANONYMOUS)` + `madvise(MADV_DONTNEED)` (`0` FP!)
 * ============================================================================ */

#define ARKM_CACHE_CLUSTER_BYTES 65536u
#define ARKM_DISCARD_API_WIN32_DISCARD 1
#define ARKM_DISCARD_API_WIN32_OFFER   2
#define ARKM_DISCARD_API_WIN32_RESET   3
#define ARKM_DISCARD_API_POSIX_MADVISE 4

typedef struct {
    uint64_t tag_id;       /* caller brick/tile key (`0` = empty) */
    uint32_t generation;   /* generational ABA epoch tag (`>= 1`) */
    uint32_t pin_count;    /* `> 0` while actively executing */
    uint32_t is_discarded; /* `1` after OS physical page discard */
    uint32_t is_committed; /* `1` once `MEM_COMMIT` succeeded (Win32 lazy reserve) */
    uint32_t is_offered;   /* `1` if `OfferVirtualMemory` was used (requires `ReclaimVirtualMemory`!) */
    uint32_t lru_clock;    /* monotonic touch counter */
} ArkSharedCacheSlot64K;

#if defined(_WIN32)
typedef DWORD (WINAPI *ArkmPfnDiscardVirtualMemory)(PVOID VirtualAddress, SIZE_T Size);
typedef DWORD (WINAPI *ArkmPfnOfferVirtualMemory)(PVOID VirtualAddress, SIZE_T Size, int Priority);
typedef DWORD (WINAPI *ArkmPfnReclaimVirtualMemory)(PVOID VirtualAddress, SIZE_T Size);
#endif

typedef struct {
    uint8_t*               aligned_base;
    void*                  raw_alloc_base;
    size_t                 raw_alloc_bytes;
    size_t                 max_clusters;
    uint32_t               clock_seq;
    int32_t                last_api_kind;
    ArkSharedCacheSlot64K* slots;
#if defined(_WIN32)
    CRITICAL_SECTION            mu;
    ArkmPfnDiscardVirtualMemory pfn_discard;
    ArkmPfnOfferVirtualMemory   pfn_offer;
    ArkmPfnReclaimVirtualMemory pfn_reclaim;
#else
    pthread_mutex_t             mu;
#endif
} ArkSharedCachePool64K;

static void arkm_cache64k_normalize_clocks(ArkSharedCachePool64K* p) {
    uint32_t min_clk = 0xFFFFFFFFu;
    for (size_t i = 0; i < p->max_clusters; ++i) {
        if (p->slots[i].tag_id != 0ULL && p->slots[i].lru_clock < min_clk) {
            min_clk = p->slots[i].lru_clock;
        }
    }
    uint32_t max_clk = 0u;
    for (size_t i = 0; i < p->max_clusters; ++i) {
        if (p->slots[i].tag_id != 0ULL) {
            p->slots[i].lru_clock = (p->slots[i].lru_clock >= min_clk) ? (p->slots[i].lru_clock - min_clk + 1u) : 1u;
            if (p->slots[i].lru_clock > max_clk) max_clk = p->slots[i].lru_clock;
        } else {
            p->slots[i].lru_clock = 0u;
        }
    }
    p->clock_seq = max_clk;
}

ARKM_API void arkon_q18_shared_cache64k_destroy(void* pool_handle) {
    if (!pool_handle) return;
    ArkSharedCachePool64K* p = (ArkSharedCachePool64K*)pool_handle;
    if (p->raw_alloc_base) {
#if defined(_WIN32)
        (void)VirtualFree(p->raw_alloc_base, 0, MEM_RELEASE);
#else
        if (p->raw_alloc_bytes > 0) {
            (void)munmap(p->raw_alloc_base, p->raw_alloc_bytes);
        }
#endif
    }
#if defined(_WIN32)
    DeleteCriticalSection(&p->mu);
#else
    pthread_mutex_destroy(&p->mu);
#endif
    free(p->slots);
    free(p);
}

ARKM_API void* arkon_q18_shared_cache64k_create(size_t max_clusters64k) {
    if (max_clusters64k == 0u || max_clusters64k > 65536u) return NULL;
    ArkSharedCachePool64K* p = (ArkSharedCachePool64K*)calloc(1, sizeof(ArkSharedCachePool64K));
    if (!p) return NULL;
    p->max_clusters = max_clusters64k;
    p->slots = (ArkSharedCacheSlot64K*)calloc(max_clusters64k, sizeof(ArkSharedCacheSlot64K));
    if (!p->slots) {
        free(p);
        return NULL;
    }
    for (size_t i = 0; i < max_clusters64k; ++i) {
        p->slots[i].generation = 1u;
        p->slots[i].is_discarded = 1u;
    }
    size_t span_bytes = max_clusters64k * ARKM_CACHE_CLUSTER_BYTES;
#if defined(_WIN32)
    /* Lazy `MEM_RESERVE` ONLY (`0 B` upfront commit budget — eliminates `4 GiB` commit bomb on `4 GB` Snapdragon 7c!). */
    void* mem = VirtualAlloc(NULL, span_bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!mem) {
        free(p->slots);
        free(p);
        return NULL;
    }
    p->raw_alloc_base = mem;
    p->raw_alloc_bytes = span_bytes;
    p->aligned_base = (uint8_t*)mem;
    InitializeCriticalSection(&p->mu);
    HMODULE hk32 = GetModuleHandleA("kernel32.dll");
    if (hk32) {
        p->pfn_discard = (ArkmPfnDiscardVirtualMemory)(void*)GetProcAddress(hk32, "DiscardVirtualMemory");
        p->pfn_offer   = (ArkmPfnOfferVirtualMemory)(void*)GetProcAddress(hk32, "OfferVirtualMemory");
        p->pfn_reclaim = (ArkmPfnReclaimVirtualMemory)(void*)GetProcAddress(hk32, "ReclaimVirtualMemory");
    }
#else
    size_t raw_bytes = span_bytes + ARKM_CACHE_CLUSTER_BYTES;
    void* mem = mmap(NULL, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        free(p->slots);
        free(p);
        return NULL;
    }
    p->raw_alloc_base = mem;
    p->raw_alloc_bytes = raw_bytes;
    uintptr_t aligned = ((uintptr_t)mem + (ARKM_CACHE_CLUSTER_BYTES - 1u)) & ~((uintptr_t)(ARKM_CACHE_CLUSTER_BYTES - 1u));
    p->aligned_base = (uint8_t*)aligned;
    pthread_mutex_init(&p->mu, NULL);
    for (size_t i = 0; i < max_clusters64k; ++i) p->slots[i].is_committed = 1u;
#endif
    return p;
}

ARKM_API void* arkon_q18_shared_cache64k_acquire(
    void* pool_handle,
    uint64_t tag_id,
    uint32_t expected_gen,
    int32_t* out_hit,
    uint32_t* out_slot_idx,
    uint32_t* out_gen
) {
    if (out_hit) *out_hit = 0;
    if (!pool_handle || tag_id == 0ULL) return NULL;
    ArkSharedCachePool64K* p = (ArkSharedCachePool64K*)pool_handle;

#if defined(_WIN32)
    EnterCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
    if (p->clock_seq == 0xFFFFFFFFu) {
        arkm_cache64k_normalize_clocks(p);
    }

    /* 1. Fast VA-tag lookup `(tag_id, expected_gen)` (`0` OS syscalls on resident hit!) */
    if (expected_gen != 0u) {
        for (size_t i = 0; i < p->max_clusters; ++i) {
            ArkSharedCacheSlot64K* s = &p->slots[i];
            if (!s->is_discarded && s->is_committed && !s->is_offered &&
                s->tag_id == tag_id && s->generation == expected_gen) {
                s->pin_count += 1u;
                s->lru_clock = ++p->clock_seq;
                uint8_t* ptr_hit = p->aligned_base + i * ARKM_CACHE_CLUSTER_BYTES;
                if (out_hit) *out_hit = 1;
                if (out_slot_idx) *out_slot_idx = (uint32_t)i;
                if (out_gen) *out_gen = s->generation;
#if defined(_WIN32)
                LeaveCriticalSection(&p->mu);
#else
                pthread_mutex_unlock(&p->mu);
#endif
                return ptr_hit;
            }
        }
    }

    /* 2. Miss / reclaimed page: pick unpinned discarded/empty slot first, else oldest unpinned LRU */
    size_t victim = p->max_clusters;
    for (size_t i = 0; i < p->max_clusters; ++i) {
        if (p->slots[i].pin_count == 0u && (p->slots[i].tag_id == 0ULL || p->slots[i].is_discarded)) {
            victim = i;
            break;
        }
    }
    if (victim == p->max_clusters) {
        uint32_t best_clk = 0xFFFFFFFFu;
        for (size_t i = 0; i < p->max_clusters; ++i) {
            if (p->slots[i].pin_count == 0u && p->slots[i].lru_clock <= best_clk) {
                best_clk = p->slots[i].lru_clock;
                victim = i;
            }
        }
    }
    if (victim == p->max_clusters) {
#if defined(_WIN32)
        LeaveCriticalSection(&p->mu);
#else
        pthread_mutex_unlock(&p->mu);
#endif
        return NULL; /* All slots pinned ("No-OOM" fallible return!) */
    }

    ArkSharedCacheSlot64K* vs = &p->slots[victim];
    uint8_t* cluster_ptr = p->aligned_base + victim * ARKM_CACHE_CLUSTER_BYTES;
#if defined(_WIN32)
    if (vs->is_offered) {
        if (!p->pfn_reclaim) {
            LeaveCriticalSection(&p->mu);
            return NULL;
        }
        DWORD rrc = p->pfn_reclaim(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES);
        if (rrc != 0u && rrc != ERROR_BUSY) {
            LeaveCriticalSection(&p->mu);
            return NULL;
        }
        vs->is_offered = 0u;
    }
    if (!vs->is_committed) {
        if (VirtualAlloc(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES, MEM_COMMIT, PAGE_READWRITE) == NULL) {
            LeaveCriticalSection(&p->mu);
            return NULL;
        }
        vs->is_committed = 1u;
    }
#endif
    /* Zero cluster on miss/reclaim so Win32 & POSIX `MADV_DONTNEED` are 100% byte-identical! */
    memset(cluster_ptr, 0, ARKM_CACHE_CLUSTER_BYTES);
    vs->generation = (vs->generation + 1u) ? (vs->generation + 1u) : 1u;
    vs->tag_id = tag_id;
    vs->is_discarded = 0u;
    vs->pin_count = 1u;
    vs->lru_clock = ++p->clock_seq;
    if (out_slot_idx) *out_slot_idx = (uint32_t)victim;
    if (out_gen) *out_gen = vs->generation;
#if defined(_WIN32)
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
    return cluster_ptr;
}

ARKM_API void arkon_q18_shared_cache64k_release_gen(void* pool_handle, uint32_t slot_idx, uint32_t expected_gen) {
    if (!pool_handle) return;
    ArkSharedCachePool64K* p = (ArkSharedCachePool64K*)pool_handle;
#if defined(_WIN32)
    EnterCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
    if ((size_t)slot_idx < p->max_clusters && p->slots[slot_idx].pin_count > 0u &&
        (expected_gen == 0u || p->slots[slot_idx].generation == expected_gen)) {
        p->slots[slot_idx].pin_count -= 1u;
    }
#if defined(_WIN32)
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
}

ARKM_API void arkon_q18_shared_cache64k_release(void* pool_handle, uint32_t slot_idx) {
    arkon_q18_shared_cache64k_release_gen(pool_handle, slot_idx, 0u);
}

/* Discards physical RAM of every unpinned live `64 KiB` cluster not set in `keep_words[0..keep_word_count-1]` (`4 GiB` bitset!). */
ARKM_API int32_t arkon_q18_shared_cache64k_discard_unpinned_bitset(
    void* pool_handle,
    const uint64_t* keep_words,
    size_t keep_word_count,
    int32_t* out_api_kind
) {
    if (!pool_handle) return 0;
    ArkSharedCachePool64K* p = (ArkSharedCachePool64K*)pool_handle;
    int32_t dropped_kib = 0;
#if defined(_WIN32)
    EnterCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
    for (size_t i = 0; i < p->max_clusters; ++i) {
        ArkSharedCacheSlot64K* s = &p->slots[i];
        if (s->pin_count > 0u || s->is_discarded || s->tag_id == 0ULL) continue;
        size_t word = i >> 6;
        unsigned bit = (unsigned)(i & 63u);
        if (keep_words && word < keep_word_count && ((keep_words[word] >> bit) & 1ULL) != 0ULL) continue;

        uint8_t* cluster_ptr = p->aligned_base + i * ARKM_CACHE_CLUSTER_BYTES;
        int ok = 0;
#if defined(_WIN32)
        if (p->pfn_discard && p->pfn_discard(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES) == 0u) {
            p->last_api_kind = ARKM_DISCARD_API_WIN32_DISCARD;
            ok = 1;
        } else if (VirtualFree(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES, MEM_DECOMMIT) != 0) {
            s->is_committed = 0u;
            p->last_api_kind = ARKM_DISCARD_API_WIN32_RESET;
            ok = 1;
        } else if (p->pfn_offer && p->pfn_reclaim && p->pfn_offer(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES, 1 /* VmOfferPriorityVeryLow */) == 0u) {
            s->is_offered = 1u;
            p->last_api_kind = ARKM_DISCARD_API_WIN32_OFFER;
            ok = 1;
        }
#else
        if (madvise(cluster_ptr, ARKM_CACHE_CLUSTER_BYTES, MADV_DONTNEED) == 0) {
            p->last_api_kind = ARKM_DISCARD_API_POSIX_MADVISE;
            ok = 1;
        }
#endif
        if (ok) {
            s->is_discarded = 1u;
            /* `O(1)` generational VA-tag invalidation without unmapping the virtual address range! */
            s->generation = (s->generation + 1u) ? (s->generation + 1u) : 1u;
            dropped_kib += 64;
        }
    }
    if (out_api_kind) *out_api_kind = p->last_api_kind;
#if defined(_WIN32)
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
    return dropped_kib;
}

ARKM_API int32_t arkon_q18_shared_cache64k_discard_unpinned(
    void* pool_handle,
    uint64_t keep_slot_mask64,
    int32_t* out_api_kind
) {
    return arkon_q18_shared_cache64k_discard_unpinned_bitset(pool_handle, &keep_slot_mask64, 1u, out_api_kind);
}

ARKM_API int32_t arkon_q18_shared_cache64k_self_test(int32_t* out_discarded_kib, int32_t* out_api_kind) {
    void* pool = arkon_q18_shared_cache64k_create(8u); /* 512 KiB = 8 x 64 KiB clusters */
    if (!pool) return -1;
    if ((((uintptr_t)((ArkSharedCachePool64K*)pool)->aligned_base) & 65535u) != 0u) {
        arkon_q18_shared_cache64k_destroy(pool);
        return -2;
    }

    uint32_t slots[6] = {0}, gens[6] = {0};
    for (int i = 0; i < 6; ++i) {
        int32_t hit = -1;
        int32_t* p32 = (int32_t*)arkon_q18_shared_cache64k_acquire(
            pool, (uint64_t)(0xB100 + i), 0u, &hit, &slots[i], &gens[i]);
        if (!p32 || hit != 0) {
            arkon_q18_shared_cache64k_destroy(pool);
            return -3;
        }
        p32[0] = 0x12340000 + i;
        p32[(ARKM_CACHE_CLUSTER_BYTES / 4u) - 1u] = 0x56780000 + i;
    }
    /* Verify resident VA-tag hit (`hit == 1`) */
    int32_t hit_chk = 0;
    uint32_t sl_chk = 99u, gen_chk = 0u;
    int32_t* p0 = (int32_t*)arkon_q18_shared_cache64k_acquire(pool, 0xB100ULL, gens[0], &hit_chk, &sl_chk, &gen_chk);
    if (!p0 || hit_chk != 1 || p0[0] != 0x12340000) {
        arkon_q18_shared_cache64k_destroy(pool);
        return -4;
    }
    arkon_q18_shared_cache64k_release(pool, sl_chk);

    /* Unpin clusters `2..5` (4 inactive bricks = `256 KiB`), keep `0..1` pinned */
    for (int i = 2; i < 6; ++i) {
        arkon_q18_shared_cache64k_release(pool, slots[i]);
    }
    int32_t api_k = 0;
    int32_t disc_kib = arkon_q18_shared_cache64k_discard_unpinned(pool, 0x03ULL, &api_k);
    if (out_discarded_kib) *out_discarded_kib = disc_kib;
    if (out_api_kind) *out_api_kind = api_k;
    if (disc_kib != 256 || api_k <= 0) {
        arkon_q18_shared_cache64k_destroy(pool);
        return -5;
    }

    /* Stale `(tag=0xB102, gens[2])` MUST miss (`hit == 0`) with bumped generation (`new_gen > gens[2]`), and VA is immediately reusable! */
    int32_t hit_after = 1;
    uint32_t sl_re = 0u, gen_re = 0u;
    int32_t* pre = (int32_t*)arkon_q18_shared_cache64k_acquire(pool, 0xB102ULL, gens[2], &hit_after, &sl_re, &gen_re);
    if (!pre || hit_after != 0 || gen_re <= gens[2]) {
        arkon_q18_shared_cache64k_destroy(pool);
        return -6;
    }
    pre[0] = 0x77771234;
    if (pre[0] != 0x77771234) {
        arkon_q18_shared_cache64k_destroy(pool);
        return -7;
    }
    arkon_q18_shared_cache64k_release(pool, sl_re);
    arkon_q18_shared_cache64k_release(pool, slots[0]);
    arkon_q18_shared_cache64k_release(pool, slots[1]);
    arkon_q18_shared_cache64k_destroy(pool);
    return 0;
}

/* ============================================================================
 * SECTION 4: Complete Zero-Float `Q14.18` Bilateral `Arkon-Mosaic 2x2` Engine
 *            (Supports both Full `1.49B` `21L x 1280` AND Compact `--synthetic-mini`
 *             with `B1..B10` 5-Brick/Hemi Bank, `ARKPWR02 --mmap`, & `ArkUnit2x2`)
 * ============================================================================ */

#define ARKM_MAX_LAYERS     21
#define ARKM_MAX_BRICKS     5   /* Slots 0..4 per hemi = 10 bricks `B1..B10` (`B9/B10` = Step-Commit!) */
#define ARKM_MAX_EXP        6
#define ARKM_MAX_MODES      4
#define ARKM_T_CHUNK_PREF   32  /* Sprint 1: `T_chunk = 32` (`~10.8 MiB`, `-169 MiB` vs 512!) */

typedef struct {
    int32_t d_model;        /* 1280 (full) or 64..256 (mini) */
    int32_t d_bus;          /* 512 (full)  or 32..128 (mini) */
    int32_t d_ff_sh;        /* 1920 (full) or 96..256 (mini) */
    int32_t d_ff_exp;       /* 1280 (full) or 64..128 (mini) */
    int32_t d_brick;        /* 1024 (full) or 64..128 (mini) */
    int32_t lora_r;         /* 32 (full)   or 8 (mini) */
    int32_t n_layers;       /* 21 (full)   or 2..4 (mini) */
    int32_t n_exp;          /* 6 (full)    or 4 (mini) */
    int32_t n_bricks;       /* 4 or 5 (`B1..B10`) */
    int32_t vocab_size;     /* 65536 (full) or 512..4096 (mini) */
    int32_t callosum_r;     /* 64 (full)   or 16..64 (mini) */
    int32_t n_modes;        /* 4 */
    int32_t n_st_feats;     /* 10 */
} ArkMosaicConfigQ18;

typedef struct {
    int32_t head_dim;
    int32_t n_heads;
    int32_t torus_rows;
    int32_t torus_cols;
    int32_t has_rosa;

    ArkPowerMatQ18 W_r, W_k, W_v, W_o;
    ArkPowerMatQ18 W_ffn_sh_in, W_ffn_sh_out;
    ArkPowerMatQ18 W_exp_in[ARKM_MAX_EXP];
    ArkPowerMatQ18 W_exp_out[ARKM_MAX_EXP];

    int32_t* vec_slab_q18;  /* owns or points into mmap for all layer Q18 vectors */
    int32_t  vec_is_mmap;
    const int32_t *ln1_w, *ln1_b, *ln2_w, *ln2_b, *gn_w, *gn_b;
    const int32_t *x_mix;           /* [6 * d_model] */
    const int32_t *w0, *a0, *dt0, *origin_gate_vec;
    int32_t* origin_gate_sig_owned;
    int32_t* origin_gate_sd_owned;
    const int32_t *k_k, *k_a, *r_k;
    const int32_t *w1, *w2, *a1, *a2, *g1, *g2, *dt1, *dt2;
    /* ARKPWR03 LoRA mode: 0 = int32, 1 = exact `int16 << 6`, 2 = per-col `int16 * sc_col` (<0.005% RMSE, 2x smaller!) */
    int32_t lora_is_i16s6;
    const int16_t *w1_i16, *w2_i16, *a1_i16, *a2_i16, *g1_i16, *g2_i16, *dt1_i16, *dt2_i16;
    const int32_t *w1_sc,  *w2_sc,  *a1_sc,  *a2_sc,  *g1_sc,  *g2_sc,  *dt1_sc,  *dt2_sc;
    const int32_t *torus_Q64;       /* [64] */
    const int32_t *conv_w;          /* [4 * d_model] */
    const int32_t *W_router;        /* [d_model * n_exp] */
    const int32_t *router_bias;     /* [n_exp] */
    const int32_t *rw_dom;          /* [d_model * 3] */
    const int32_t *rbb_dom;         /* [3] */
    const int32_t *W_rosa_down;     /* [d_model * callosum_r] (nullable) */
    const int32_t *W_rosa_up;       /* [callosum_r * d_model] (nullable) */
    const int32_t *W_rosa_gate;     /* [d_model] (nullable) */
    int32_t        b_rosa_gate_q18;

    ArkPowerMatQ18 P_down, P_up;
    ArkPowerMatQ18 br_W_in[ARKM_MAX_BRICKS];
    ArkPowerMatQ18 br_W_out[ARKM_MAX_BRICKS];
    ArkPowerMatQ18 br_tm_A[ARKM_MAX_BRICKS][4];
    ArkPowerMatQ18 br_tm_B[ARKM_MAX_BRICKS][4];
    ArkPowerMatQ18 br_xor_U[ARKM_MAX_BRICKS];
    ArkPowerMatQ18 br_xor_V[ARKM_MAX_BRICKS];
    int32_t*       br_xor_b[ARKM_MAX_BRICKS]; /* [d_bus] */
    int32_t        br_xor_is_mmap[ARKM_MAX_BRICKS];
    int32_t        br_gamma_ffn_q18[ARKM_MAX_BRICKS];
    int32_t        br_gamma_tm_q18[ARKM_MAX_BRICKS][4];
    int32_t        br_loaded[ARKM_MAX_BRICKS];
} ArkLayerQ18;

typedef struct {
    const int8_t*  emb_i8;
    const int32_t* emb_scale_q18;
    /* Optional ARKPWR03 coarse `int4` + block-32 scale + exact per-row `r_l2` for zero-loss LM Head pruning! */
    const int8_t*  emb_c4_pack;   /* [V * (D / 2)] two signed int4 nibbles/byte */
    const uint8_t* emb_c4_qstep;  /* [V * (D / 32)] block-32 step in [1..19] */
    const int32_t* emb_c4_rl2;    /* [V] exact ceil(sqrt(sum r^2)) */
    /* `arkond v3.26` (`Stage P3`): Direct QAT Block-32 `INT4` Tied Embeddings & `LM Head` (`-78.64 MB`, `1.88x` BW)! */
    const int8_t*  emb_i4_pack;   /* [V * (D / 2)] two signed int4 nibbles/byte (`[-8..+7]`) */
    const uint8_t* emb_g32_qstep; /* [V * (D / 32)] block-32 step in `[1..20]` */
    int8_t*        emb_i8_owned;
    int32_t*       emb_scale_owned;

    int32_t*       glob_slab_owned;
    const int32_t *ln0_w, *ln0_b, *ln_out_w, *ln_out_b, *w_rosa_shunt;
    int32_t        b_rosa_shunt_q18;
    int32_t        theta_rosa_q18[5];

    ArkLayerQ18    layers[ARKM_MAX_LAYERS];

    /* `64 KiB`-aligned mmap byte spans per brick slot `[0..4]` for instant `MADV_DONTNEED` / `VirtualUnlock` */
    const uint8_t* brick_mmap_ptr[ARKM_MAX_BRICKS];
    size_t         brick_mmap_len[ARKM_MAX_BRICKS];

    /* Recurrent `O(1)` `Q14.18` State Bank (`s_scar`, `s_pad`, `s_pad_ag`, `s_pad_tier`, `*_i16` LAZILY allocated!) */
    #define ARKM_MAX_PAD_TIERS 5
    size_t         total_wkv_elems;
    size_t         total_wkv_rows;
    size_t         layer_wkv_offset[ARKM_MAX_LAYERS];
    size_t         layer_wkv_row_offset[ARKM_MAX_LAYERS];
    int32_t*       s_work;
    int32_t*       s_core;
    int32_t*       s_spec;    /* lazy: exact speculative draft tx bank (NEVER touches s_core!) */
    int32_t*       s_scar;    /* NULL until first rollback_with_antiscar! */
    int32_t*       s_pad;     /* NULL until first save_warmup_pad_256! */
    int32_t*       s_pad_ag;  /* NULL until first save_warmup_pad_448! */
    /* `arkond v3.20` (`#B`): Compact `int16 + per-row shift [H, N]` state bank (`6.93 MiB` < `12 MiB` L2!) */
    int16_t*       s_work_i16;   uint8_t* s_work_rsh;
    int16_t*       s_core_i16;   uint8_t* s_core_rsh;
    int16_t*       s_spec_i16;   uint8_t* s_spec_rsh;
    int16_t*       s_pad_i16;    uint8_t* s_pad_rsh;
    int16_t*       s_pad_ag_i16; uint8_t* s_pad_ag_rsh;

    int32_t*       prev_ln1_work;   /* [n_layers * d_model] */
    int32_t*       prev_ln1_core;
    int32_t*       prev_ln1_spec;   /* lazy */
    int32_t*       prev_ln1_pad;    /* lazy */
    int32_t*       prev_ln1_pad_ag; /* lazy */
    int32_t*       conv_work;       /* [n_layers * 3 * d_model] */
    int32_t*       conv_core;
    int32_t*       conv_spec;       /* lazy */
    int32_t*       conv_pad;        /* lazy */
    int32_t*       conv_pad_ag;     /* lazy */
    /* `arkond v3.23`: Multi-tier lazy `SFT pad_id=10` prefix ladder (`64/128/160/192` Mode 1/2 + `320` Mode 3)! */
    int32_t*       s_pad_t[ARKM_MAX_PAD_TIERS];
    int16_t*       s_pad_t_i16[ARKM_MAX_PAD_TIERS];
    uint8_t*       s_pad_t_rsh[ARKM_MAX_PAD_TIERS];
    int32_t*       prev_ln1_pad_t[ARKM_MAX_PAD_TIERS];
    int32_t*       conv_pad_t[ARKM_MAX_PAD_TIERS];
} ArkHemiQ18;

/* Fallible `T_chunk` workspace (`T_cap` auto-steps `32 -> 8 -> 1` on tight-RAM hosts!) */
typedef struct {
    int32_t  T_cap;
    size_t   sc_xi_cap_elems;
    int32_t* arena_base;
    size_t   arena_bytes;
    int32_t *sc_xi3, *sc_presh3;
    uint64_t* nz_b6; /* 16 * 1024 flat heap masks (zero Win32 stack pressure!) */
    void*     tbl_pool; /* reusable 64B-aligned rotating `ArkTblGroupBias3_48` ring (ARM64 NEON, fallible) */
    int32_t   tbl_pool_cap;
    int32_t   tbl_ring_cursor;
    int32_t *xL, *xR, *vfL, *vfR, *ln1, *xr, *xw, *xk, *xv, *xa, *xg;
    int32_t *r, *k, *v, *wb, *a_g, *g_g, *dtr, *d_all, *ks, *aa, *bb, *y_wkv, *wo, *tmd, *h_mid, *ln2, *hc, *fo;
    int32_t *sh_pre, *sh_act, *bw;
    int32_t *b_xrb, *b_xkb, *b_xvb, *b_wob, *b_hb, *b_zx, *b_hbf, *b_out, *b_rms, *b_pre, *b_act, *b_lat32, *b_x8;
    int32_t *b_tm_lat3, *b_tm_out3, *b_tm_rms3, *b_tm_up3;
    int32_t *b_ff_x8, *b_ff_zx, *b_ff_hbf, *b_ff_pre, *b_ff_act, *b_ff_out;
    int32_t *b_pdown_in3, *b_pup_in, *b_pup_out;
    int32_t *c_r, *c_rn, *up_tmp, *moe_in, *moe_pre, *moe_act, *moe_out;
    /* `arkond v3.14`: tiny `T==1` secondary scratch bank for `R` hemisphere enabling `L+R` barrier mega-fusion! */
    int32_t *r_ln1, *r_xr, *r_xw, *r_xk, *r_xv, *r_xa, *r_xg;
    int32_t *r_r, *r_k, *r_v, *r_wb, *r_a_g, *r_g_g, *r_dtr, *r_d_all, *r_ks, *r_aa, *r_bb, *r_y_wkv, *r_wo, *r_tmd, *r_h_mid, *r_ln2, *r_hc, *r_fo;
    int32_t *r_sh_pre, *r_sh_act, *r_moe_pre, *r_moe_act, *r_moe_out, *r_b_tm_rms3, *r_b_hb;
} ArkWorkspaceQ18;

#define ARKM_MAX_RPEND 512

typedef struct {
    ArkMosaicConfigQ18    cfg;
    ArkThreadPoolV3*      pool;
    ArkmReadOnlyMmap      ro_mmap;
    ArkHemiQ18            hemi[2];

    /* Corpus Callosum (`4` anchors @ `[0, 3, 6, 9]` or `[0..min(3,L-1)]`) */
    int32_t               anchor_layers[4];
    int32_t               n_anchors;
    ArkPowerMatQ18        U_l2r[4], V_l2r[4], U_r2l[4], V_r2l[4];
    int32_t               gamma_l2r_q18[4], gamma_r2l_q18[4];
    int32_t*              w_fuse_q18; /* [2 * d_model] */
    int32_t               w_fuse_is_mmap;
    int32_t               w_meta_q18[6];
    int32_t               b_fuse_q18;

    /* `0-MUL` 4-Mode Prompt Router */
    ArkPowerMatQ18        rt_W_hid, rt_W_st;
    int32_t               rt_b_mode_q18[ARKM_MAX_MODES];

    /* Continual One-Shot `ArkUnit2x2Cartridge` (`hal_jacobi_unit_v12.c`) */
    ArkmUnit2x2Cartridge* unit_cart;
    int32_t               unit_enabled;

    ArkWorkspaceQ18       ws;
    int32_t*              logits_L_q18;
    int32_t*              logits_R_q18;
    int32_t*              lm_hi_L_q18;
    int32_t*              lm_hi_R_q18;
    int32_t               force_scalar;
    int32_t               use_tbl3_sp;
    int32_t               use_coarse4;
    int32_t               is_arkpwr03;
    uint32_t              container_flags;
    int32_t               active_threads_t1;
    int32_t               active_threads_pf;
    uint64_t              autotune_t1_4_us;
    uint64_t              autotune_t1_max_us;
    uint64_t              autotune_pf_4_us;
    uint64_t              autotune_pf_max_us;
    uint32_t              autotune_probe_kib;
    int32_t               last_discarded_kib;
    /* Opt-in `Mode 1E` deterministic hemisphere early-exit (default 0 = untouched Mode 0..3!) */
    int32_t               early_exit_enabled;
    /* Opt-in `#B` `s_work int16 + per-row shift [H, N]` (`default 0` = untouched `int32` parity!) */
    int32_t               use_swork_i16;
    int32_t               early_exit_thresh_lp_q18;
    int32_t               early_exit_min_rosa_q18;
    int32_t               early_exit_hi_conf_q18;
    int32_t               early_exit_margin_q18;
    uint64_t              early_exit_hits;
    uint64_t              early_exit_total;
    uint64_t              early_exit_rosa_hits;
    uint64_t              early_exit_margin_hits;
    uint64_t              lm_coarse_kept_sum;
    uint64_t              lm_coarse_calls;
    /* `arkond v3.23`: True Deferred Cross-Turn `Lazy R` Catch-Up (`ARKM_MAX_RPEND = 512`, fallible `r_pend_cap`, `0` drift!) */
    int32_t               r_pend_n;
    int32_t               r_pend_cap;
    int32_t               r_flushing;
    int32_t               chunk_l_only;
    int32_t               chunk_rslot_base;
    int32_t               chunk_T;
    int32_t               last_best_tok;
    int32_t               r_pend_tok[ARKM_MAX_RPEND];
    int32_t               r_pend_orig[ARKM_MAX_RPEND];
    int32_t               r_pend_rp[ARKM_MAX_RPEND];
    int32_t               r_pend_rv[ARKM_MAX_RPEND];
    int32_t               r_pend_gv3[ARKM_MAX_RPEND];
    int32_t               r_pend_gag[ARKM_MAX_RPEND];
    int32_t               r_pend_gsc[ARKM_MAX_RPEND];
    int32_t*              r_pend_xL_anc[4]; /* lazy `[r_pend_cap * d_model]` per anchor (`0 B` when `early_exit == 0`!) */
    /* `arkond v3.21` (`#C`): transient Zero-Replay `verify_draft_k` recorder (NULL / 0 when idle -> 0 B permanent RAM!) */
    int32_t               spec_rec_active;
    int32_t               spec_rec_K;
    int32_t*              spec_rec_ks;
    int32_t*              spec_rec_v;
    int32_t*              spec_rec_aa;
    int32_t*              spec_rec_bb;
    int32_t*              spec_rec_d_all;
    int32_t*              spec_rec_ln1;
    int32_t*              spec_rec_ln2;
    uint8_t*              spec_slab;
    size_t                spec_slab_bytes;
    /* `arkond v4.0` `P2`: zero-FP, zero-overhead-when-off per-stage monotonic profiler (`arkm_now_us()`). */
    int32_t               prof_enabled;
    uint64_t              prof_steps;
    uint64_t              prof_emb_us;
    uint64_t              prof_trunk_us;
    uint64_t              prof_tm_brick_us;
    uint64_t              prof_lora_wkv_us;
    uint64_t              prof_moe_us;
    uint64_t              prof_ffn_brick_us;
    uint64_t              prof_callosum_us;
    uint64_t              prof_lm_head_us;
    uint64_t              prof_fuse_us;
    uint64_t              prof_total_us;
} ArkBilateralEngineQ18;

/* ---------------- Pure-Integer `Q14.18` Layer Primitives (`0` FP!) ---------------- */

static void arkm_layernorm_q18(
    const int32_t* x_q18, const int32_t* w_q18, const int32_t* b_q18,
    int32_t d, int64_t eps_q32, int32_t* y_q18
) {
    if (d <= 0) return;
    /* Fused 1-pass sum + min/max (`max_i |x_i - mu| == max(x_max - mu, mu - x_min)`!) */
    int64_t sum = 0LL;
    int32_t xmin = x_q18[0];
    int32_t xmax = x_q18[0];
    for (int32_t i = 0; i < d; ++i) {
        int32_t xi = x_q18[i];
        sum += (int64_t)xi;
        if (xi < xmin) xmin = xi;
        if (xi > xmax) xmax = xi;
    }
    int64_t mu = sum / (int64_t)d;
    int64_t lo_d = mu - (int64_t)xmin;
    int64_t hi_d = (int64_t)xmax - mu;
    int64_t max_d = (lo_d > hi_d) ? lo_d : hi_d;

    int pre_sh = 2; /* maps Q18 -> Q16 so square is Q32 */
    while ((max_d >> pre_sh) >= (1LL << 22)) pre_sh += 2;

    int64_t sq_sum = 0LL;
    for (int32_t i = 0; i < d; ++i) {
        int64_t ds = arkm_ashr64((int64_t)x_q18[i] - mu, pre_sh);
        sq_sum += ds * ds;
    }
    int64_t var_sc = sq_sum / (int64_t)d;
    int extra = pre_sh - 2;
    int64_t eps_sc = (extra > 0) ? ((eps_q32 >> (2 * extra)) > 1LL ? (eps_q32 >> (2 * extra)) : 1LL) : eps_q32;
    if (eps_sc < 1LL && var_sc == 0LL) eps_sc = 1LL;
    int64_t inv_q24 = arkon_inv_sqrt_q32_to_q24(var_sc + eps_sc);

    /* Shift right by 22 maps ds * inv_q24 -> exact Q14.18 identically for every pre_sh! */
    for (int32_t i = 0; i < d; ++i) {
        int64_t ds = arkm_ashr64((int64_t)x_q18[i] - mu, pre_sh);
        int64_t n_q18 = arkm_ashr64(ds * inv_q24 + (1LL << 21), 22);
        int64_t sc = arkm_ashr64(n_q18 * (int64_t)w_q18[i] + (1LL << 17), 18) + (int64_t)b_q18[i];
        y_q18[i] = arkm_clamp_i32(sc);
    }
}

static void arkm_rms_unit_gain_q18(const int32_t* x_q18, int32_t d, int32_t* y_q18) {
    if (d <= 0) return;
    uint32_t max_a_u = 0u;
    for (int32_t i = 0; i < d; ++i) {
        uint32_t a = arkm_abs_u32(x_q18[i]);
        if (a > max_a_u) max_a_u = a;
    }
    int64_t max_a = (int64_t)max_a_u;
    if (max_a == 0LL) {
        memset(y_q18, 0, (size_t)d * sizeof(int32_t));
        return;
    }
    int pre_sh = 2;
    while ((max_a >> pre_sh) >= (1LL << 22)) pre_sh += 2;
    int64_t ss = 0LL;
    for (int32_t i = 0; i < d; ++i) {
        int64_t xs = arkm_ashr64((int64_t)x_q18[i], pre_sh);
        ss += xs * xs;
    }
    int64_t ms = ss / (int64_t)d;
    int extra = pre_sh - 2;
    int64_t eps = (extra > 0) ? 1LL : 4295LL;
    int64_t inv_q24 = arkon_inv_sqrt_q32_to_q24(ms + eps);
    for (int32_t i = 0; i < d; ++i) {
        int64_t xs = arkm_ashr64((int64_t)x_q18[i], pre_sh);
        y_q18[i] = arkm_clamp_i32(arkm_ashr64(xs * inv_q24 + (1LL << 21), 22));
    }
}

/* Smooth `ReLU^2`: inputs `Q18`, outputs `Q14` (`1.0 = 16384`) so `49152.0` (`805,306,368`) never saturates `int32_t`! */
static void arkm_smooth_relu2_q18_to_q14(const int32_t* x_q18, int32_t n_tot, int32_t* y_q14) {
    const int64_t cap_q14 = 49152LL * 16384LL;
    for (int32_t i = 0; i < n_tot; ++i) {
        int32_t v = x_q18[i];
        if (v <= 0) {
            y_q14[i] = 0;
        } else {
            int64_t arg_q16 = ((int64_t)v + 480LL) / 960LL; /* (v / 2^18 / 240) * 2^16 = v / 960 */
            int64_t th_q16 = (int64_t)arkon_tanh_q16(arg_q16);
            int64_t rc_q16 = 240LL * th_q16;
            int64_t sq_q14 = arkm_ashr64(rc_q16 * rc_q16 + (1LL << 17), 18);
            if (sq_q14 > cap_q14) sq_q14 = cap_q14;
            y_q14[i] = (int32_t)sq_q14;
        }
    }
}

static inline int32_t arkm_sigmoid_q18(int32_t x_q18) {
    return ((int32_t)arkon_sigmoid_q16(arkm_ashr64((int64_t)x_q18 + 2LL, 2))) << 2;
}

static inline int32_t arkm_tanh_q18(int32_t x_q18) {
    return ((int32_t)arkon_tanh_q16(arkm_ashr64((int64_t)x_q18 + 2LL, 2))) << 2;
}

/* `arkond v3.4`: Cache-friendly row-major (`i`-outer, `j`-inner) + NEON/AVX2 `int64` `dense_matvec_q18`
 * (`0` FP instructions, `0` differing bits vs scalar column-major!). */
static void arkm_dense_matvec_q18(const int32_t* x_q18, const int32_t* w_q18, int32_t d_in, int32_t d_out, int32_t* y_q18) {
    if (d_in <= 0 || d_out <= 0) return;
    uint32_t max_xu = 0u;
    for (int32_t i = 0; i < d_in; ++i) {
        uint32_t a = arkm_abs_u32(x_q18[i]);
        if (a > max_xu) max_xu = a;
    }
    if (max_xu == 0u) {
        memset(y_q18, 0, (size_t)d_out * sizeof(int32_t));
        return;
    }
    int64_t max_x = (int64_t)max_xu;
    int sh = 0;
    while ((max_x >> sh) >= (1LL << 23)) sh += 2;
    int rsh = 18 - sh;
    int64_t round_b = (rsh > 0) ? (1LL << (rsh - 1)) : 0LL;

#if ARKM_HAS_NEON
    /* `arkond v3.11`: Register-resident 16x `int64x2_t` fast path for `d_out == 32` (all LoRA down projections!) */
    if (d_out == 32) {
        int64x2_t a0=vdupq_n_s64(0),  a1=vdupq_n_s64(0),  a2=vdupq_n_s64(0),  a3=vdupq_n_s64(0);
        int64x2_t a4=vdupq_n_s64(0),  a5=vdupq_n_s64(0),  a6=vdupq_n_s64(0),  a7=vdupq_n_s64(0);
        int64x2_t a8=vdupq_n_s64(0),  a9=vdupq_n_s64(0),  a10=vdupq_n_s64(0), a11=vdupq_n_s64(0);
        int64x2_t a12=vdupq_n_s64(0), a13=vdupq_n_s64(0), a14=vdupq_n_s64(0), a15=vdupq_n_s64(0);
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            int32x2_t vxs = vdup_n_s32(xs);
            const int32_t* w_row = w_q18 + (size_t)i * 32u;
            int32x4_t w0 = vld1q_s32(w_row +  0), w1 = vld1q_s32(w_row +  4);
            int32x4_t w2 = vld1q_s32(w_row +  8), w3 = vld1q_s32(w_row + 12);
            int32x4_t w4 = vld1q_s32(w_row + 16), w5 = vld1q_s32(w_row + 20);
            int32x4_t w6 = vld1q_s32(w_row + 24), w7 = vld1q_s32(w_row + 28);
            a0=vmlal_s32(a0,vxs,vget_low_s32(w0));   a1=vmlal_s32(a1,vxs,vget_high_s32(w0));
            a2=vmlal_s32(a2,vxs,vget_low_s32(w1));   a3=vmlal_s32(a3,vxs,vget_high_s32(w1));
            a4=vmlal_s32(a4,vxs,vget_low_s32(w2));   a5=vmlal_s32(a5,vxs,vget_high_s32(w2));
            a6=vmlal_s32(a6,vxs,vget_low_s32(w3));   a7=vmlal_s32(a7,vxs,vget_high_s32(w3));
            a8=vmlal_s32(a8,vxs,vget_low_s32(w4));   a9=vmlal_s32(a9,vxs,vget_high_s32(w4));
            a10=vmlal_s32(a10,vxs,vget_low_s32(w5)); a11=vmlal_s32(a11,vxs,vget_high_s32(w5));
            a12=vmlal_s32(a12,vxs,vget_low_s32(w6)); a13=vmlal_s32(a13,vxs,vget_high_s32(w6));
            a14=vmlal_s32(a14,vxs,vget_low_s32(w7)); a15=vmlal_s32(a15,vxs,vget_high_s32(w7));
        }
        int64_t acc[32];
        vst1q_s64(acc+0,a0);   vst1q_s64(acc+2,a1);   vst1q_s64(acc+4,a2);   vst1q_s64(acc+6,a3);
        vst1q_s64(acc+8,a4);   vst1q_s64(acc+10,a5);  vst1q_s64(acc+12,a6);  vst1q_s64(acc+14,a7);
        vst1q_s64(acc+16,a8);  vst1q_s64(acc+18,a9);  vst1q_s64(acc+20,a10); vst1q_s64(acc+22,a11);
        vst1q_s64(acc+24,a12); vst1q_s64(acc+26,a13); vst1q_s64(acc+28,a14); vst1q_s64(acc+30,a15);
        for (int32_t j = 0; j < 32; ++j) {
            int64_t v = (rsh >= 0) ? arkm_ashr64(acc[j] + round_b, rsh) : (int64_t)((uint64_t)acc[j] << (-rsh));
            y_q18[j] = arkm_clamp_i32(v);
        }
        return;
    }
    /* `arkond v3.14`: Register-blocked `j0 += 16` (`8x int64x2_t`) for LoRA-up (`d_in <= 64, d_out % 16 == 0`)! */
    if (d_in <= 64 && (d_out & 15) == 0) {
        int32_t xs_buf[64];
        for (int32_t i = 0; i < d_in; ++i) xs_buf[i] = arkm_ashr32(x_q18[i], sh);
        for (int32_t j0 = 0; j0 < d_out; j0 += 16) {
            int64x2_t a0=vdupq_n_s64(0), a1=vdupq_n_s64(0), a2=vdupq_n_s64(0), a3=vdupq_n_s64(0);
            int64x2_t a4=vdupq_n_s64(0), a5=vdupq_n_s64(0), a6=vdupq_n_s64(0), a7=vdupq_n_s64(0);
            const int32_t* wp = w_q18 + (size_t)j0;
            for (int32_t i = 0; i < d_in; ++i, wp += d_out) {
                int32_t xs = xs_buf[i];
                if (xs == 0) continue;
                int32x2_t vxs = vdup_n_s32(xs);
                int32x4_t w0 = vld1q_s32(wp + 0), w1 = vld1q_s32(wp + 4);
                int32x4_t w2 = vld1q_s32(wp + 8), w3 = vld1q_s32(wp + 12);
                a0 = vmlal_s32(a0, vxs, vget_low_s32(w0));  a1 = vmlal_s32(a1, vxs, vget_high_s32(w0));
                a2 = vmlal_s32(a2, vxs, vget_low_s32(w1));  a3 = vmlal_s32(a3, vxs, vget_high_s32(w1));
                a4 = vmlal_s32(a4, vxs, vget_low_s32(w2));  a5 = vmlal_s32(a5, vxs, vget_high_s32(w2));
                a6 = vmlal_s32(a6, vxs, vget_low_s32(w3));  a7 = vmlal_s32(a7, vxs, vget_high_s32(w3));
            }
            int64_t acc[16];
            vst1q_s64(acc+0,a0);  vst1q_s64(acc+2,a1);  vst1q_s64(acc+4,a2);  vst1q_s64(acc+6,a3);
            vst1q_s64(acc+8,a4);  vst1q_s64(acc+10,a5); vst1q_s64(acc+12,a6); vst1q_s64(acc+14,a7);
            for (int32_t c = 0; c < 16; ++c) {
                int64_t v = (rsh >= 0) ? arkm_ashr64(acc[c] + round_b, rsh) : (int64_t)((uint64_t)acc[c] << (-rsh));
                y_q18[j0 + c] = arkm_clamp_i32(v);
            }
        }
        return;
    }
#elif ARKM_HAS_AVX2
    /* `arkond v3.14`: AVX2 register-resident `d_out == 32` (`8x __m256i`) + `j0 += 16` LoRA-up! */
    if (d_out == 32) {
        __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
        __m256i a4=_mm256_setzero_si256(), a5=_mm256_setzero_si256(), a6=_mm256_setzero_si256(), a7=_mm256_setzero_si256();
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            __m256i vxs = _mm256_set1_epi64x((int64_t)xs);
            const int32_t* w_row = w_q18 + (size_t)i * 32u;
            a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row +  0)))));
            a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row +  4)))));
            a2 = _mm256_add_epi64(a2, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row +  8)))));
            a3 = _mm256_add_epi64(a3, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row + 12)))));
            a4 = _mm256_add_epi64(a4, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row + 16)))));
            a5 = _mm256_add_epi64(a5, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row + 20)))));
            a6 = _mm256_add_epi64(a6, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row + 24)))));
            a7 = _mm256_add_epi64(a7, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w_row + 28)))));
        }
        int64_t acc[32];
        _mm256_storeu_si256((__m256i*)(acc+ 0), a0); _mm256_storeu_si256((__m256i*)(acc+ 4), a1);
        _mm256_storeu_si256((__m256i*)(acc+ 8), a2); _mm256_storeu_si256((__m256i*)(acc+12), a3);
        _mm256_storeu_si256((__m256i*)(acc+16), a4); _mm256_storeu_si256((__m256i*)(acc+20), a5);
        _mm256_storeu_si256((__m256i*)(acc+24), a6); _mm256_storeu_si256((__m256i*)(acc+28), a7);
        for (int32_t j = 0; j < 32; ++j) {
            int64_t v = (rsh >= 0) ? arkm_ashr64(acc[j] + round_b, rsh) : (int64_t)((uint64_t)acc[j] << (-rsh));
            y_q18[j] = arkm_clamp_i32(v);
        }
        return;
    }
    if (d_in <= 64 && (d_out & 15) == 0) {
        int32_t xs_buf[64];
        for (int32_t i = 0; i < d_in; ++i) xs_buf[i] = arkm_ashr32(x_q18[i], sh);
        for (int32_t j0 = 0; j0 < d_out; j0 += 16) {
            __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256(), a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
            const int32_t* wp = w_q18 + (size_t)j0;
            for (int32_t i = 0; i < d_in; ++i, wp += d_out) {
                int32_t xs = xs_buf[i];
                if (xs == 0) continue;
                __m256i vxs = _mm256_set1_epi64x((int64_t)xs);
                a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(wp +  0)))));
                a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(wp +  4)))));
                a2 = _mm256_add_epi64(a2, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(wp +  8)))));
                a3 = _mm256_add_epi64(a3, _mm256_mul_epi32(vxs, _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(wp + 12)))));
            }
            int64_t acc[16];
            _mm256_storeu_si256((__m256i*)(acc+ 0), a0); _mm256_storeu_si256((__m256i*)(acc+ 4), a1);
            _mm256_storeu_si256((__m256i*)(acc+ 8), a2); _mm256_storeu_si256((__m256i*)(acc+12), a3);
            for (int32_t c = 0; c < 16; ++c) {
                int64_t v = (rsh >= 0) ? arkm_ashr64(acc[c] + round_b, rsh) : (int64_t)((uint64_t)acc[c] << (-rsh));
                y_q18[j0 + c] = arkm_clamp_i32(v);
            }
        }
        return;
    }
#endif

    if (d_out <= 2048) {
        int64_t acc[2048];
        memset(acc, 0, (size_t)d_out * sizeof(int64_t));
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            const int32_t* w_row = w_q18 + (size_t)i * (size_t)d_out;
            int32_t j = 0;
#if ARKM_HAS_NEON
            int32x2_t vxs = vdup_n_s32(xs);
            for (; j + 4 <= d_out; j += 4) {
                int32x4_t w4 = vld1q_s32(w_row + j);
                int64x2_t a0 = vld1q_s64(acc + j);
                int64x2_t a1 = vld1q_s64(acc + j + 2);
                a0 = vmlal_s32(a0, vxs, vget_low_s32(w4));
                a1 = vmlal_s32(a1, vxs, vget_high_s32(w4));
                vst1q_s64(acc + j, a0);
                vst1q_s64(acc + j + 2, a1);
            }
#elif ARKM_HAS_AVX2
            __m256i vxs_e = _mm256_set1_epi64x((int64_t)xs);
            for (; j + 4 <= d_out; j += 4) {
                __m128i w4 = _mm_loadu_si128((const __m128i*)(w_row + j));
                __m256i w64 = _mm256_cvtepi32_epi64(w4);
                __m256i a4 = _mm256_loadu_si256((const __m256i*)(acc + j));
                a4 = _mm256_add_epi64(a4, _mm256_mul_epi32(vxs_e, w64));
                _mm256_storeu_si256((__m256i*)(acc + j), a4);
            }
#endif
            for (; j < d_out; ++j) {
                acc[j] += (int64_t)xs * (int64_t)w_row[j];
            }
        }
        for (int32_t j = 0; j < d_out; ++j) {
            int64_t v = (rsh >= 0) ? arkm_ashr64(acc[j] + round_b, rsh) : (int64_t)((uint64_t)acc[j] << (-rsh));
            y_q18[j] = arkm_clamp_i32(v);
        }
        return;
    }
    for (int32_t j = 0; j < d_out; ++j) {
        int64_t acc = 0LL;
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            acc += (int64_t)xs * (int64_t)w_q18[(size_t)i * (size_t)d_out + (size_t)j];
        }
        int64_t v = (rsh >= 0) ? arkm_ashr64(acc + round_b, rsh) : (int64_t)((uint64_t)acc << (-rsh));
        y_q18[j] = arkm_clamp_i32(v);
    }
}

/* `arkond v3.14`: Exact Lossless `int16_t << 6` `LoRA` Matvec (`0`-bit diff vs `int32_t`, `2x` less DRAM!)
 * Also includes dual-input `a1/a2` fusion helpers (`cid=1` & `cid=4` share weights -> `-20%` LoRA DRAM!). */
static int32_t arkm_matvec_shift(const int32_t* x_q18, int32_t d_in, int* out_zero) {
    uint32_t max_xu = 0u;
    for (int32_t i = 0; i < d_in; ++i) {
        uint32_t a = arkm_abs_u32(x_q18[i]);
        if (a > max_xu) max_xu = a;
    }
    if (max_xu == 0u) { *out_zero = 1; return 0; }
    *out_zero = 0;
    int64_t max_x = (int64_t)max_xu;
    int sh = 0;
    while ((max_x >> sh) >= (1LL << 23)) sh += 2;
    return sh;
}

static void arkm_dense_matvec_i16s6_q18(const int32_t* x_q18, const int16_t* w16, const int32_t* sc_col, int32_t d_in, int32_t d_out, int32_t* y_q18) {
    if (d_in <= 0 || d_out <= 0) return;
    int is_z = 0;
    int sh = arkm_matvec_shift(x_q18, d_in, &is_z);
    if (is_z) { memset(y_q18, 0, (size_t)d_out * sizeof(int32_t)); return; }
    int rsh = sc_col ? (18 - sh) : ((18 - sh) - 6); /* NULL -> exact w16<<6; non-NULL -> per-col w16*sc_col[j] */
    int64_t round_b = (rsh > 0) ? (1LL << (rsh - 1)) : 0LL;
#if ARKM_HAS_NEON
    if (d_out == 32) {
        int64x2_t a0=vdupq_n_s64(0),a1=vdupq_n_s64(0),a2=vdupq_n_s64(0),a3=vdupq_n_s64(0);
        int64x2_t a4=vdupq_n_s64(0),a5=vdupq_n_s64(0),a6=vdupq_n_s64(0),a7=vdupq_n_s64(0);
        int64x2_t a8=vdupq_n_s64(0),a9=vdupq_n_s64(0),a10=vdupq_n_s64(0),a11=vdupq_n_s64(0);
        int64x2_t a12=vdupq_n_s64(0),a13=vdupq_n_s64(0),a14=vdupq_n_s64(0),a15=vdupq_n_s64(0);
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            int32x2_t vxs = vdup_n_s32(xs);
            const int16_t* wr = w16 + (size_t)i * 32u;
            int32x4_t w0=vmovl_s16(vld1_s16(wr+0)),  w1=vmovl_s16(vld1_s16(wr+4));
            int32x4_t w2=vmovl_s16(vld1_s16(wr+8)),  w3=vmovl_s16(vld1_s16(wr+12));
            int32x4_t w4=vmovl_s16(vld1_s16(wr+16)), w5=vmovl_s16(vld1_s16(wr+20));
            int32x4_t w6=vmovl_s16(vld1_s16(wr+24)), w7=vmovl_s16(vld1_s16(wr+28));
            a0=vmlal_s32(a0,vxs,vget_low_s32(w0));   a1=vmlal_s32(a1,vxs,vget_high_s32(w0));
            a2=vmlal_s32(a2,vxs,vget_low_s32(w1));   a3=vmlal_s32(a3,vxs,vget_high_s32(w1));
            a4=vmlal_s32(a4,vxs,vget_low_s32(w2));   a5=vmlal_s32(a5,vxs,vget_high_s32(w2));
            a6=vmlal_s32(a6,vxs,vget_low_s32(w3));   a7=vmlal_s32(a7,vxs,vget_high_s32(w3));
            a8=vmlal_s32(a8,vxs,vget_low_s32(w4));   a9=vmlal_s32(a9,vxs,vget_high_s32(w4));
            a10=vmlal_s32(a10,vxs,vget_low_s32(w5)); a11=vmlal_s32(a11,vxs,vget_high_s32(w5));
            a12=vmlal_s32(a12,vxs,vget_low_s32(w6)); a13=vmlal_s32(a13,vxs,vget_high_s32(w6));
            a14=vmlal_s32(a14,vxs,vget_low_s32(w7)); a15=vmlal_s32(a15,vxs,vget_high_s32(w7));
        }
        int64_t acc[32];
        vst1q_s64(acc+0,a0);vst1q_s64(acc+2,a1);vst1q_s64(acc+4,a2);vst1q_s64(acc+6,a3);
        vst1q_s64(acc+8,a4);vst1q_s64(acc+10,a5);vst1q_s64(acc+12,a6);vst1q_s64(acc+14,a7);
        vst1q_s64(acc+16,a8);vst1q_s64(acc+18,a9);vst1q_s64(acc+20,a10);vst1q_s64(acc+22,a11);
        vst1q_s64(acc+24,a12);vst1q_s64(acc+26,a13);vst1q_s64(acc+28,a14);vst1q_s64(acc+30,a15);
        for (int32_t j = 0; j < 32; ++j) {
            int64_t sv = sc_col ? (acc[j] * (int64_t)sc_col[j]) : acc[j];
            int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
            y_q18[j] = arkm_clamp_i32(v);
        }
        return;
    }
    if (d_in <= 64 && (d_out & 15) == 0) {
        int32_t xs_buf[64];
        for (int32_t i = 0; i < d_in; ++i) xs_buf[i] = arkm_ashr32(x_q18[i], sh);
        for (int32_t j0 = 0; j0 < d_out; j0 += 16) {
            int64x2_t a0=vdupq_n_s64(0),a1=vdupq_n_s64(0),a2=vdupq_n_s64(0),a3=vdupq_n_s64(0);
            int64x2_t a4=vdupq_n_s64(0),a5=vdupq_n_s64(0),a6=vdupq_n_s64(0),a7=vdupq_n_s64(0);
            const int16_t* wp = w16 + (size_t)j0;
            for (int32_t i = 0; i < d_in; ++i, wp += d_out) {
                int32_t xs = xs_buf[i];
                if (xs == 0) continue;
                int32x2_t vxs = vdup_n_s32(xs);
                int32x4_t w0=vmovl_s16(vld1_s16(wp+0)), w1=vmovl_s16(vld1_s16(wp+4));
                int32x4_t w2=vmovl_s16(vld1_s16(wp+8)), w3=vmovl_s16(vld1_s16(wp+12));
                a0=vmlal_s32(a0,vxs,vget_low_s32(w0)); a1=vmlal_s32(a1,vxs,vget_high_s32(w0));
                a2=vmlal_s32(a2,vxs,vget_low_s32(w1)); a3=vmlal_s32(a3,vxs,vget_high_s32(w1));
                a4=vmlal_s32(a4,vxs,vget_low_s32(w2)); a5=vmlal_s32(a5,vxs,vget_high_s32(w2));
                a6=vmlal_s32(a6,vxs,vget_low_s32(w3)); a7=vmlal_s32(a7,vxs,vget_high_s32(w3));
            }
            int64_t acc[16];
            vst1q_s64(acc+0,a0);vst1q_s64(acc+2,a1);vst1q_s64(acc+4,a2);vst1q_s64(acc+6,a3);
            vst1q_s64(acc+8,a4);vst1q_s64(acc+10,a5);vst1q_s64(acc+12,a6);vst1q_s64(acc+14,a7);
            for (int32_t c = 0; c < 16; ++c) {
                int64_t sv = sc_col ? (acc[c] * (int64_t)sc_col[j0 + c]) : acc[c];
                int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
                y_q18[j0 + c] = arkm_clamp_i32(v);
            }
        }
        return;
    }
#elif ARKM_HAS_AVX2
    if (d_out == 32) {
        __m256i a0=_mm256_setzero_si256(),a1=_mm256_setzero_si256(),a2=_mm256_setzero_si256(),a3=_mm256_setzero_si256();
        __m256i a4=_mm256_setzero_si256(),a5=_mm256_setzero_si256(),a6=_mm256_setzero_si256(),a7=_mm256_setzero_si256();
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            __m256i vxs = _mm256_set1_epi64x((int64_t)xs);
            const int16_t* wr = w16 + (size_t)i * 32u;
            a0=_mm256_add_epi64(a0,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+0)))));
            a1=_mm256_add_epi64(a1,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+4)))));
            a2=_mm256_add_epi64(a2,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+8)))));
            a3=_mm256_add_epi64(a3,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+12)))));
            a4=_mm256_add_epi64(a4,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+16)))));
            a5=_mm256_add_epi64(a5,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+20)))));
            a6=_mm256_add_epi64(a6,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+24)))));
            a7=_mm256_add_epi64(a7,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wr+28)))));
        }
        int64_t acc[32];
        _mm256_storeu_si256((__m256i*)(acc+0),a0); _mm256_storeu_si256((__m256i*)(acc+4),a1);
        _mm256_storeu_si256((__m256i*)(acc+8),a2); _mm256_storeu_si256((__m256i*)(acc+12),a3);
        _mm256_storeu_si256((__m256i*)(acc+16),a4); _mm256_storeu_si256((__m256i*)(acc+20),a5);
        _mm256_storeu_si256((__m256i*)(acc+24),a6); _mm256_storeu_si256((__m256i*)(acc+28),a7);
        for (int32_t j = 0; j < 32; ++j) {
            int64_t sv = sc_col ? (acc[j] * (int64_t)sc_col[j]) : acc[j];
            int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
            y_q18[j] = arkm_clamp_i32(v);
        }
        return;
    }
    if (d_in <= 64 && (d_out & 15) == 0) {
        int32_t xs_buf[64];
        for (int32_t i = 0; i < d_in; ++i) xs_buf[i] = arkm_ashr32(x_q18[i], sh);
        for (int32_t j0 = 0; j0 < d_out; j0 += 16) {
            __m256i a0=_mm256_setzero_si256(),a1=_mm256_setzero_si256(),a2=_mm256_setzero_si256(),a3=_mm256_setzero_si256();
            const int16_t* wp = w16 + (size_t)j0;
            for (int32_t i = 0; i < d_in; ++i, wp += d_out) {
                int32_t xs = xs_buf[i];
                if (xs == 0) continue;
                __m256i vxs = _mm256_set1_epi64x((int64_t)xs);
                a0=_mm256_add_epi64(a0,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wp+0)))));
                a1=_mm256_add_epi64(a1,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wp+4)))));
                a2=_mm256_add_epi64(a2,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wp+8)))));
                a3=_mm256_add_epi64(a3,_mm256_mul_epi32(vxs,_mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(wp+12)))));
            }
            int64_t acc[16];
            _mm256_storeu_si256((__m256i*)(acc+0),a0); _mm256_storeu_si256((__m256i*)(acc+4),a1);
            _mm256_storeu_si256((__m256i*)(acc+8),a2); _mm256_storeu_si256((__m256i*)(acc+12),a3);
            for (int32_t c = 0; c < 16; ++c) {
                int64_t sv = sc_col ? (acc[c] * (int64_t)sc_col[j0 + c]) : acc[c];
                int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
                y_q18[j0 + c] = arkm_clamp_i32(v);
            }
        }
        return;
    }
#endif
    for (int32_t j = 0; j < d_out; ++j) {
        int64_t acc = 0LL;
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = arkm_ashr32(x_q18[i], sh);
            if (xs == 0) continue;
            acc += (int64_t)xs * (int64_t)w16[(size_t)i * (size_t)d_out + (size_t)j];
        }
        int64_t sv = sc_col ? (acc * (int64_t)sc_col[j]) : acc;
        int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
        y_q18[j] = arkm_clamp_i32(v);
    }
}

static void arkm_dense_matvec_dual_q18(
    const int32_t* x0, const int32_t* x1, const int32_t* w32, const int16_t* w16, const int32_t* sc_col, int32_t is_i16,
    int32_t d_in, int32_t d_out, int32_t* y0, int32_t* y1
) {
    int z0 = 0, z1 = 0;
    int sh0 = arkm_matvec_shift(x0, d_in, &z0);
    int sh1 = arkm_matvec_shift(x1, d_in, &z1);
    if (z0) { memset(y0, 0, (size_t)d_out * sizeof(int32_t)); }
    if (z1) { memset(y1, 0, (size_t)d_out * sizeof(int32_t)); }
    if (z0 && z1) return;
    if (z0) { if (is_i16) arkm_dense_matvec_i16s6_q18(x1, w16, sc_col, d_in, d_out, y1); else arkm_dense_matvec_q18(x1, w32, d_in, d_out, y1); return; }
    if (z1) { if (is_i16) arkm_dense_matvec_i16s6_q18(x0, w16, sc_col, d_in, d_out, y0); else arkm_dense_matvec_q18(x0, w32, d_in, d_out, y0); return; }
    int w_sh = (is_i16 && !sc_col) ? 6 : 0;
    int rsh0 = (18 - sh0) - w_sh, rsh1 = (18 - sh1) - w_sh;
    int64_t rb0 = (rsh0 > 0) ? (1LL << (rsh0 - 1)) : 0LL;
    int64_t rb1 = (rsh1 > 0) ? (1LL << (rsh1 - 1)) : 0LL;
    /* Read each weight ONCE across both `(x0, x1)` for `cid=1 & cid=4` `a1/a2` fusion (`-20%` LoRA DRAM)! */
    if (d_out <= 64 && d_in <= 2048) {
#if ARKM_HAS_NEON
        if (d_out == 32) {
            int64x2_t a0[16], a1[16];
            for (int k = 0; k < 16; ++k) { a0[k] = vdupq_n_s64(0); a1[k] = vdupq_n_s64(0); }
            for (int32_t i = 0; i < d_in; ++i) {
                int32_t s0 = arkm_ashr32(x0[i], sh0), s1 = arkm_ashr32(x1[i], sh1);
                if ((s0 | s1) == 0) continue;
                int32x2_t v0 = vdup_n_s32(s0), v1 = vdup_n_s32(s1);
                size_t ro = (size_t)i * 32u;
                for (int g = 0; g < 8; ++g) {
                    int32x4_t wv = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + (size_t)g * 4u))
                                          : vld1q_s32(w32 + ro + (size_t)g * 4u);
                    int32x2_t wl = vget_low_s32(wv), wh = vget_high_s32(wv);
                    a0[g * 2]     = vmlal_s32(a0[g * 2],     v0, wl);
                    a0[g * 2 + 1] = vmlal_s32(a0[g * 2 + 1], v0, wh);
                    a1[g * 2]     = vmlal_s32(a1[g * 2],     v1, wl);
                    a1[g * 2 + 1] = vmlal_s32(a1[g * 2 + 1], v1, wh);
                }
            }
            int64_t b0[32], b1[32];
            for (int k = 0; k < 16; ++k) { vst1q_s64(b0 + k * 2, a0[k]); vst1q_s64(b1 + k * 2, a1[k]); }
            for (int32_t j = 0; j < 32; ++j) {
                int64_t s0v = (is_i16 && sc_col) ? (b0[j] * (int64_t)sc_col[j]) : b0[j];
                int64_t s1v = (is_i16 && sc_col) ? (b1[j] * (int64_t)sc_col[j]) : b1[j];
                int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
                int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
                y0[j] = arkm_clamp_i32(v0);
                y1[j] = arkm_clamp_i32(v1);
            }
            return;
        }
#elif ARKM_HAS_AVX2
        if (d_out == 32) {
            __m256i a0[8], a1[8];
            for (int k = 0; k < 8; ++k) { a0[k] = _mm256_setzero_si256(); a1[k] = _mm256_setzero_si256(); }
            for (int32_t i = 0; i < d_in; ++i) {
                int32_t s0 = arkm_ashr32(x0[i], sh0), s1 = arkm_ashr32(x1[i], sh1);
                if ((s0 | s1) == 0) continue;
                __m256i v0 = _mm256_set1_epi64x((int64_t)s0), v1 = _mm256_set1_epi64x((int64_t)s1);
                size_t ro = (size_t)i * 32u;
                for (int g = 0; g < 8; ++g) {
                    __m256i wv = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + (size_t)g * 4u)))
                                        : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + (size_t)g * 4u)));
                    a0[g] = _mm256_add_epi64(a0[g], _mm256_mul_epi32(v0, wv));
                    a1[g] = _mm256_add_epi64(a1[g], _mm256_mul_epi32(v1, wv));
                }
            }
            int64_t b0[32], b1[32];
            for (int k = 0; k < 8; ++k) {
                _mm256_storeu_si256((__m256i*)(b0 + k * 4), a0[k]);
                _mm256_storeu_si256((__m256i*)(b1 + k * 4), a1[k]);
            }
            for (int32_t j = 0; j < 32; ++j) {
                int64_t s0v = (is_i16 && sc_col) ? (b0[j] * (int64_t)sc_col[j]) : b0[j];
                int64_t s1v = (is_i16 && sc_col) ? (b1[j] * (int64_t)sc_col[j]) : b1[j];
                int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
                int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
                y0[j] = arkm_clamp_i32(v0);
                y1[j] = arkm_clamp_i32(v1);
            }
            return;
        }
#endif
        int64_t a0[64], a1[64];
        memset(a0, 0, (size_t)d_out * sizeof(int64_t));
        memset(a1, 0, (size_t)d_out * sizeof(int64_t));
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t s0 = arkm_ashr32(x0[i], sh0), s1 = arkm_ashr32(x1[i], sh1);
            if ((s0 | s1) == 0) continue;
            size_t ro = (size_t)i * (size_t)d_out;
            if (is_i16) {
                const int16_t* wr = w16 + ro;
                for (int32_t j = 0; j < d_out; ++j) {
                    int64_t wv = (int64_t)wr[j];
                    a0[j] += (int64_t)s0 * wv;
                    a1[j] += (int64_t)s1 * wv;
                }
            } else {
                const int32_t* wr = w32 + ro;
                for (int32_t j = 0; j < d_out; ++j) {
                    int64_t wv = (int64_t)wr[j];
                    a0[j] += (int64_t)s0 * wv;
                    a1[j] += (int64_t)s1 * wv;
                }
            }
        }
        for (int32_t j = 0; j < d_out; ++j) {
            int64_t s0v = (is_i16 && sc_col) ? (a0[j] * (int64_t)sc_col[j]) : a0[j];
            int64_t s1v = (is_i16 && sc_col) ? (a1[j] * (int64_t)sc_col[j]) : a1[j];
            int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
            int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
            y0[j] = arkm_clamp_i32(v0);
            y1[j] = arkm_clamp_i32(v1);
        }
        return;
    }
    if (d_in <= 64 && (d_out & 7) == 0) {
        int32_t s0b[64], s1b[64];
        for (int32_t i = 0; i < d_in; ++i) { s0b[i] = arkm_ashr32(x0[i], sh0); s1b[i] = arkm_ashr32(x1[i], sh1); }
        for (int32_t j0 = 0; j0 < d_out; j0 += 8) {
#if ARKM_HAS_NEON
            int64x2_t p00=vdupq_n_s64(0),p01=vdupq_n_s64(0),p02=vdupq_n_s64(0),p03=vdupq_n_s64(0);
            int64x2_t p10=vdupq_n_s64(0),p11=vdupq_n_s64(0),p12=vdupq_n_s64(0),p13=vdupq_n_s64(0);
            for (int32_t i = 0; i < d_in; ++i) {
                int32_t s0 = s0b[i], s1 = s1b[i];
                if ((s0 | s1) == 0) continue;
                int32x2_t v0 = vdup_n_s32(s0), v1 = vdup_n_s32(s1);
                size_t ro = (size_t)i * (size_t)d_out + (size_t)j0;
                int32x4_t wlo = is_i16 ? vmovl_s16(vld1_s16(w16 + ro))     : vld1q_s32(w32 + ro);
                int32x4_t whi = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 4)) : vld1q_s32(w32 + ro + 4);
                p00=vmlal_s32(p00,v0,vget_low_s32(wlo)); p01=vmlal_s32(p01,v0,vget_high_s32(wlo));
                p02=vmlal_s32(p02,v0,vget_low_s32(whi)); p03=vmlal_s32(p03,v0,vget_high_s32(whi));
                p10=vmlal_s32(p10,v1,vget_low_s32(wlo)); p11=vmlal_s32(p11,v1,vget_high_s32(wlo));
                p12=vmlal_s32(p12,v1,vget_low_s32(whi)); p13=vmlal_s32(p13,v1,vget_high_s32(whi));
            }
            int64_t a0[8], a1[8];
            vst1q_s64(a0+0,p00); vst1q_s64(a0+2,p01); vst1q_s64(a0+4,p02); vst1q_s64(a0+6,p03);
            vst1q_s64(a1+0,p10); vst1q_s64(a1+2,p11); vst1q_s64(a1+4,p12); vst1q_s64(a1+6,p13);
#elif ARKM_HAS_AVX2
            __m256i p00=_mm256_setzero_si256(),p01=_mm256_setzero_si256();
            __m256i p10=_mm256_setzero_si256(),p11=_mm256_setzero_si256();
            for (int32_t i = 0; i < d_in; ++i) {
                int32_t s0 = s0b[i], s1 = s1b[i];
                if ((s0 | s1) == 0) continue;
                __m256i v0 = _mm256_set1_epi64x((int64_t)s0), v1 = _mm256_set1_epi64x((int64_t)s1);
                size_t ro = (size_t)i * (size_t)d_out + (size_t)j0;
                __m256i wlo = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro)))
                                     : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro)));
                __m256i whi = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 4)))
                                     : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 4)));
                p00=_mm256_add_epi64(p00,_mm256_mul_epi32(v0,wlo));
                p01=_mm256_add_epi64(p01,_mm256_mul_epi32(v0,whi));
                p10=_mm256_add_epi64(p10,_mm256_mul_epi32(v1,wlo));
                p11=_mm256_add_epi64(p11,_mm256_mul_epi32(v1,whi));
            }
            int64_t a0[8], a1[8];
            _mm256_storeu_si256((__m256i*)(a0+0),p00); _mm256_storeu_si256((__m256i*)(a0+4),p01);
            _mm256_storeu_si256((__m256i*)(a1+0),p10); _mm256_storeu_si256((__m256i*)(a1+4),p11);
#else
            int64_t a0[8] = {0}, a1[8] = {0};
            for (int32_t i = 0; i < d_in; ++i) {
                int64_t s0 = (int64_t)s0b[i], s1 = (int64_t)s1b[i];
                if ((s0 | s1) == 0) continue;
                size_t ro = (size_t)i * (size_t)d_out + (size_t)j0;
                if (is_i16) {
                    const int16_t* wr = w16 + ro;
                    for (int c = 0; c < 8; ++c) { int64_t wv = (int64_t)wr[c]; a0[c] += s0 * wv; a1[c] += s1 * wv; }
                } else {
                    const int32_t* wr = w32 + ro;
                    for (int c = 0; c < 8; ++c) { int64_t wv = (int64_t)wr[c]; a0[c] += s0 * wv; a1[c] += s1 * wv; }
                }
            }
#endif
            for (int c = 0; c < 8; ++c) {
                int64_t s0v = (is_i16 && sc_col) ? (a0[c] * (int64_t)sc_col[j0 + c]) : a0[c];
                int64_t s1v = (is_i16 && sc_col) ? (a1[c] * (int64_t)sc_col[j0 + c]) : a1[c];
                int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
                int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
                y0[j0 + c] = arkm_clamp_i32(v0);
                y1[j0 + c] = arkm_clamp_i32(v1);
            }
        }
        return;
    }
    if (is_i16) { arkm_dense_matvec_i16s6_q18(x0, w16, sc_col, d_in, d_out, y0); arkm_dense_matvec_i16s6_q18(x1, w16, sc_col, d_in, d_out, y1); }
    else        { arkm_dense_matvec_q18(x0, w32, d_in, d_out, y0); arkm_dense_matvec_q18(x1, w32, d_in, d_out, y1); }
}

/* Overflow-safe dynamic preshift quantizer for `0-MUL` `ArkPowerMatQ18`:
 * Base-9 dyadic weights satisfy `|w| <= 1` (`0, ±1, ±1/2, ±1/4, ±1/8`), so for `group_len <= 64`,
 * worst-case sum `64 * 16,000,000 = 1,024,000,000 < INT32_MAX`; for wider groups we tighten limit by `group_len`. */
static int32_t arkm_preshift_row_i32_gl(const int32_t* src, int32_t d_in, int32_t group_len, int32_t* dst) {
    int32_t max_a = 0;
    for (int32_t i = 0; i < d_in; ++i) {
        int32_t v = src[i];
        int32_t a = (v >= 0) ? v : ((v == (-2147483647 - 1)) ? 2147483647 : -v);
        if (a > max_a) max_a = a;
    }
    int32_t lim = (group_len <= 64) ? 16000000 : ((1024000000 / group_len) > 0 ? (1024000000 / group_len) : 1);
    int32_t psh = 0;
    while ((max_a >> psh) > lim) psh += 2;
    if (psh == 0) {
        memcpy(dst, src, (size_t)d_in * sizeof(int32_t));
    } else {
        for (int32_t i = 0; i < d_in; ++i) dst[i] = arkm_ashr32(src[i], psh);
    }
    return psh;
}

/* `arkond v3.8`: Generalized `ArkProjectionBundleV4` (`1..16` projections per barrier + input deduplication!) */
#define ARKM_BUNDLE_MAX_MATS 16

typedef struct {
    const ArkPowerMatQ18* mats[ARKM_BUNDLE_MAX_MATS];
    const int32_t* x_i32[ARKM_BUNDLE_MAX_MATS];
    const int32_t* presh[ARKM_BUNDLE_MAX_MATS];
    const uint64_t* nz_masks[ARKM_BUNDLE_MAX_MATS];
    const void* tbl_groups[ARKM_BUNDLE_MAX_MATS];
    int32_t* y_q18[ARKM_BUNDLE_MAX_MATS];
    int32_t tile_prefix[ARKM_BUNDLE_MAX_MATS + 1];
    int32_t base_rshift_m[ARKM_BUNDLE_MAX_MATS];
    int32_t use_zero_skip_m[ARKM_BUNDLE_MAX_MATS];
    int32_t n_mats;
    int32_t T;
    int32_t base_rshift;
    int32_t use_zero_skip;
    int32_t force_scalar;
    int32_t use_tbl3_sp;
} ArkMultiGemmQ18Job;

#if ARKM_HAS_TBL3
typedef struct {
    const int32_t* x_i32[ARKM_BUNDLE_MAX_MATS];
    ArkTblGroupBias3_48* dst[ARKM_BUNDLE_MAX_MATS];
    int32_t d_in[ARKM_BUNDLE_MAX_MATS];
    int32_t gl[ARKM_BUNDLE_MAX_MATS];
    int32_t ng[ARKM_BUNDLE_MAX_MATS];
    int32_t zs[ARKM_BUNDLE_MAX_MATS];
    int32_t prefix[ARKM_BUNDLE_MAX_MATS + 1];
    int32_t n_u, T;
} ArkTblBuildJobQ18;

static void arkm_tbl_build_worker_q18(void* vctx, int32_t idx, ArkWorkerScratchV3* sc) {
    (void)sc;
    const ArkTblBuildJobQ18* j = (const ArkTblBuildJobQ18*)vctx;
    int u = 0;
    while (u + 1 < j->n_u && idx >= j->prefix[u + 1]) u++;
    int32_t loc = idx - j->prefix[u];
    int32_t T = j->T, gl = j->gl[u], di = j->d_in[u];
    (void)j->ng[u];
    int32_t b = loc / T;
    int32_t t = loc - b * T;
    const int32_t* xgrp = j->x_i32[u] + (size_t)t * (size_t)di + (size_t)b * (size_t)gl;
    ArkTblGroupBias3_48* out_g = &j->dst[u][(size_t)b * (size_t)T + (size_t)t];
    arkm_build_tbl_bias3_auto48(xgrp, gl, j->zs[u], out_g);
}
#endif

ARKM_NOINLINE
static void arkm_multi_gemm_w256_half_exec(
    const ArkMultiGemmQ18Job* jb, int32_t m_id, int32_t tile_idx,
    const ArkPowerMatQ18* m, const int32_t* x_base, const int32_t* psh, int32_t* y_base,
    int32_t m_rsh, int32_t m_zs, ArkWorkerScratchV3* sc
) {
    int32_t blk_idx = tile_idx >> 1;
    int32_t half    = tile_idx & 1;
    int32_t tk0     = half << 2;
    int32_t j0_h    = tile_idx << 7;
    int32_t gl      = m->group_len;
    int32_t ng      = m->n_groups;
    int32_t d_in    = m->d_in;
    int32_t d_out   = m->d_out;
    int32_t acc128[128];
    int64_t sum64_h[8 * 128];
    const int32_t a_i16 = m->alpha_is_i16;
    const int32_t is_p13 = m->is_pack13;
    const size_t blk_stride = arkm_wide256_blk_stride_vp(gl, a_i16, is_p13);
    const size_t al_off_b = arkm_wide256_al_off_p(gl, is_p13);
    const size_t half_off = is_p13 ? (half ? 52u : 0u) : ((size_t)half << 6);
    const uint16_t* lut13 = g_arkm_lut_4in13;
    for (int32_t t_base = 0; t_base < jb->T; t_base += 8) {
        int32_t tb = jb->T - t_base;
        if (tb > 8) tb = 8;
        memset(sum64_h, 0, (size_t)tb * 128u * sizeof(int64_t));
        for (int32_t b = 0; b < ng; ++b) {
            size_t gb_idx = (size_t)blk_idx * (size_t)ng + (size_t)b;
            const uint8_t* blk_raw = (const uint8_t*)m->w_tiles + gb_idx * blk_stride;
            const uint8_t* blk = blk_raw;
            const uint8_t* blk_h = blk_raw + half_off;
            int32_t half_ker = half;
            const int32_t* al = (const int32_t*)(blk_raw + al_off_b);
#if ARKM_HAS_TBL3
            if (jb->tbl_groups[m_id] && arkm_runtime_use_tbl3(jb->force_scalar) && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)jb->tbl_groups[m_id];
                const ArkTblGroupBias3_48* tg_row = tg_base + (size_t)b * (size_t)jb->T + (size_t)t_base;
                if (is_p13) {
                    if (tb == 1) {
                        if (tg_row[0].n_act == 0) continue;
                        if (tg_row[0].bias3_ok) {
#if ARKM_HAS_NEON
                            arkm_tile256_wide_tbl3_bias_pack13_neon(&tg_row[0], blk_raw, half, lut13, ARKM_OFF13_64, acc128);
#elif ARKM_HAS_AVX2
                            arkm_tile256_wide_tbl3_bias_pack13_avx2(&tg_row[0], blk_raw, half, lut13, ARKM_OFF13_64, acc128);
#else
                            arkm_tile256_wide_tbl3_bias_pack13_rvv10(&tg_row[0], blk_raw, half, lut13, ARKM_OFF13_64, acc128);
#endif
                            if (a_i16) {
                                const int16_t* al16_b = (const int16_t*)(const void*)al;
                                for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                                    int32_t tk = tk0 + tk_l;
                                    arkm_alpha_fold32_i16sh_i64(
                                        acc128 + ((size_t)tk_l << 5), al16_b + ((size_t)tk << 5),
                                        m->alpha_sh[(gb_idx << 3) + (size_t)tk],
                                        sum64_h + ((size_t)tk_l << 5));
                                }
                            } else {
                                for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                                    int32_t tk = tk0 + tk_l;
                                    arkm_alpha_fold32_i64(
                                        acc128 + ((size_t)tk_l << 5), al + ((size_t)tk << 5),
                                        sum64_h + ((size_t)tk_l << 5));
                                }
                            }
                            continue;
                        }
                        const uint8_t* su = blk_raw + half_off;
                        uint8_t* du = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, su += 104u, du += 128u) {
                            arkm_unpack_4in13_row16_inline(su,       lut13, du);
                            arkm_unpack_4in13_row16_inline(su + 13u, lut13, du + 16u);
                            arkm_unpack_4in13_row16_inline(su + 26u, lut13, du + 32u);
                            arkm_unpack_4in13_row16_inline(su + 39u, lut13, du + 48u);
                        }
                        blk = sc->w_unp;
                        blk_h = sc->w_unp;
                        half_ker = 0;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_row[tl_c].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* su = blk_raw + half_off;
                        uint8_t* du = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, su += 104u, du += 128u) {
                            arkm_unpack_4in13_row16_inline(su,       lut13, du);
                            arkm_unpack_4in13_row16_inline(su + 13u, lut13, du + 16u);
                            arkm_unpack_4in13_row16_inline(su + 26u, lut13, du + 32u);
                            arkm_unpack_4in13_row16_inline(su + 39u, lut13, du + 48u);
                        }
                        blk = sc->w_unp;
                        blk_h = sc->w_unp;
                        half_ker = 0;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    if (tl + 1 < tb && gl == 64 &&
                        tg_row[tl].bias3_ok && tg_row[tl + 1].bias3_ok &&
                        tg_row[tl].n_act == 64 && tg_row[tl + 1].n_act == 64) {
                        int32_t acc128_1[128];
#if ARKM_HAS_NEON
                        arkm_tile256_wide_tbl3_bias_dense64_t2_neon(&tg_row[tl], &tg_row[tl + 1], blk, half_ker, acc128, acc128_1);
#elif ARKM_HAS_AVX2
                        arkm_tile256_wide_tbl3_bias_dense64_t2_avx2(&tg_row[tl], &tg_row[tl + 1], blk, half_ker, acc128, acc128_1);
#else
                        arkm_tile256_wide_tbl3_bias_dense64_t2_rvv10(&tg_row[tl], &tg_row[tl + 1], blk, half_ker, acc128, acc128_1);
#endif
                        if (a_i16) {
                            const int16_t* al16_b = (const int16_t*)(const void*)al;
                            for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                                int32_t tk = tk0 + tk_l;
                                uint8_t ash = m->alpha_sh[(gb_idx << 3) + (size_t)tk];
                                arkm_alpha_fold32_i16sh_i64(
                                    acc128 + ((size_t)tk_l << 5), al16_b + ((size_t)tk << 5), ash,
                                    sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                                arkm_alpha_fold32_i16sh_i64(
                                    acc128_1 + ((size_t)tk_l << 5), al16_b + ((size_t)tk << 5), ash,
                                    sum64_h + (size_t)(tl + 1) * 128u + ((size_t)tk_l << 5));
                            }
                        } else {
                            for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                                int32_t tk = tk0 + tk_l;
                                arkm_alpha_fold32_i64(
                                    acc128 + ((size_t)tk_l << 5), al + ((size_t)tk << 5),
                                    sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                                arkm_alpha_fold32_i64(
                                    acc128_1 + ((size_t)tk_l << 5), al + ((size_t)tk << 5),
                                    sum64_h + (size_t)(tl + 1) * 128u + ((size_t)tk_l << 5));
                            }
                        }
                        tl += 2;
                        continue;
                    }
                    const ArkTblGroupBias3_48* tg = &tg_row[tl];
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
#if ARKM_HAS_NEON
                        arkm_tile256_wide_tbl3_bias_neon(tg, blk, half_ker, acc128);
#elif ARKM_HAS_AVX2
                        arkm_tile256_wide_tbl3_bias_avx2(tg, blk, half_ker, acc128);
#else
                        arkm_tile256_wide_tbl3_bias_rvv10(tg, blk, half_ker, acc128);
#endif
                    } else {
                        const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                            arkon_q18_power_tile32_strided_scalar(
                                x0, (const uint32_t*)(blk_h + ((size_t)tk_l << 4)), 32u, gl, m_zs, acc128 + ((size_t)tk_l << 5));
                        }
                    }
                    if (a_i16) {
                        const int16_t* al16_b = (const int16_t*)(const void*)al;
                        for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                            int32_t tk = tk0 + tk_l;
                            arkm_alpha_fold32_i16sh_i64(
                                acc128 + ((size_t)tk_l << 5), al16_b + ((size_t)tk << 5),
                                m->alpha_sh[(gb_idx << 3) + (size_t)tk],
                                sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                        }
                    } else {
                        for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                            int32_t tk = tk0 + tk_l;
                            arkm_alpha_fold32_i64(
                                acc128 + ((size_t)tk_l << 5), al + ((size_t)tk << 5),
                                sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                        }
                    }
                    tl++;
                }
                continue;
            }
#endif
            if (is_p13) {
                const uint8_t* su = blk_raw + half_off;
                uint8_t* du = sc->w_unp;
                for (int32_t u = 0; u < gl; ++u, su += 104u, du += 128u) {
                    arkm_unpack_4in13_row16_inline(su,       lut13, du);
                    arkm_unpack_4in13_row16_inline(su + 13u, lut13, du + 16u);
                    arkm_unpack_4in13_row16_inline(su + 26u, lut13, du + 32u);
                    arkm_unpack_4in13_row16_inline(su + 39u, lut13, du + 48u);
                }
                blk_h = sc->w_unp;
            }
            for (int32_t tl = 0; tl < tb; ++tl) {
                const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                    arkon_q18_power_tile32_strided_scalar(
                        x0, (const uint32_t*)(blk_h + ((size_t)tk_l << 4)), 32u, gl, m_zs, acc128 + ((size_t)tk_l << 5));
                }
                if (a_i16) {
                    const int16_t* al16_b = (const int16_t*)(const void*)al;
                    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                        int32_t tk = tk0 + tk_l;
                        arkm_alpha_fold32_i16sh_i64(
                            acc128 + ((size_t)tk_l << 5), al16_b + ((size_t)tk << 5),
                            m->alpha_sh[(gb_idx << 3) + (size_t)tk],
                            sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                    }
                } else {
                    for (int32_t tk_l = 0; tk_l < 4; ++tk_l) {
                        int32_t tk = tk0 + tk_l;
                        arkm_alpha_fold32_i64(
                            acc128 + ((size_t)tk_l << 5), al + ((size_t)tk << 5),
                            sum64_h + (size_t)tl * 128u + ((size_t)tk_l << 5));
                    }
                }
            }
        }
        for (int32_t tl = 0; tl < tb; ++tl) {
            int32_t t = t_base + tl;
            int32_t rsh = m_rsh - psh[t];
            int32_t* yt = y_base + (size_t)t * (size_t)d_out;
            const int64_t* s0 = sum64_h + (size_t)tl * 128u;
            for (int32_t c = 0; c < 128; ++c) {
                yt[j0_h + c] = arkm_scale_shift_clamp_i32(s0[c], rsh);
            }
        }
    }
}

static void arkm_multi_gemm_q18_worker(void* vctx, int32_t global_tile, ArkWorkerScratchV3* sc) {
    const ArkMultiGemmQ18Job* jb = (const ArkMultiGemmQ18Job*)vctx;
    int m_id = 0;
    while (m_id + 1 < jb->n_mats && global_tile >= jb->tile_prefix[m_id + 1]) m_id++;
    int32_t tile_idx = global_tile - jb->tile_prefix[m_id];
    const ArkPowerMatQ18* m = jb->mats[m_id];
    const int32_t* x_base = jb->x_i32[m_id];
    const int32_t* psh = jb->presh[m_id];
    const uint64_t* nz_ptr = jb->nz_masks[m_id];
    int32_t* y_base = jb->y_q18[m_id];
    int32_t m_rsh = (jb->base_rshift_m[m_id] != (-2147483647 - 1)) ? jb->base_rshift_m[m_id] : jb->base_rshift;
    int32_t m_zs  = (jb->use_zero_skip_m[m_id] >= 0) ? jb->use_zero_skip_m[m_id] : jb->use_zero_skip;

    if (m->is_wide256) {
        arkm_multi_gemm_w256_half_exec(jb, m_id, tile_idx, m, x_base, psh, y_base, m_rsh, m_zs, sc);
        return;
    }

    int32_t j0 = tile_idx << 5;
    int32_t gl = m->group_len;
    int32_t ng = m->n_groups;
    int32_t d_in = m->d_in;
    int32_t d_out = m->d_out;
    int32_t c_lim = (j0 + 32 <= d_out) ? 32 : (d_out - j0);
    int32_t* acc0 = sc->acc32;
    int32_t* acc1 = sc->acc32_b;
    int64_t sum64_blk[8 * 32];

    for (int32_t t_base = 0; t_base < jb->T; t_base += 8) {
        int32_t tb = jb->T - t_base;
        if (tb > 8) tb = 8;
        memset(sum64_blk, 0, (size_t)tb * 32u * sizeof(int64_t));

        const int32_t is_aosoa = m->is_aosoa;
        const int32_t a_i16 = m->alpha_is_i16;
        const int32_t is_p13 = m->is_pack13;
        const size_t blk_stride = is_aosoa ? arkm_aosoa_blk_stride_vp(gl, a_i16, is_p13) : 0u;
        const size_t al_off_b = is_aosoa ? arkm_aosoa_al_off_p(gl, is_p13) : 0u;
        const uint16_t* lut13 = g_arkm_lut_4in13;
        for (int32_t b = 0; b < ng; ++b) {
            size_t gb_idx = (size_t)tile_idx * (size_t)ng + (size_t)b;
            const uint32_t* wt;
            const int32_t* al;
            uint8_t a_sh = 0u;
            if (is_aosoa) {
                const uint8_t* blk = (const uint8_t*)m->w_tiles + gb_idx * blk_stride;
                wt = (const uint32_t*)blk;
                al = (const int32_t*)(blk + al_off_b);
                if (a_i16) a_sh = m->alpha_sh[gb_idx];
            } else {
                wt = m->w_tiles + gb_idx * (size_t)gl * 4u;
                al = m->alpha_q20 + (gb_idx << 5);
            }
#if ARKM_HAS_NEON
            if (jb->tbl_groups[m_id] && !jb->force_scalar && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)jb->tbl_groups[m_id];
                const ArkTblGroupBias3_48* tg_row = tg_base + (size_t)b * (size_t)jb->T + (size_t)t_base;
                if (is_p13) {
                    if (tb == 1) {
                        if (tg_row[0].n_act == 0) continue;
                        if (tg_row[0].bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_neon(&tg_row[0], (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_row[tl_c].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    if (tl + 1 < tb && gl == 64 &&
                        tg_row[tl].bias3_ok && tg_row[tl + 1].bias3_ok &&
                        tg_row[tl].n_act == 64 && tg_row[tl + 1].n_act == 64) {
                        arkm_tile32_tbl3_bias_dense64_t2_neon(&tg_row[tl], &tg_row[tl + 1], (const uint8_t*)wt, acc0, acc1);
                        if (a_i16) {
                            arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                        } else {
                            arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                        }
                        tl += 2;
                        continue;
                    }
                    const ArkTblGroupBias3_48* tg = &tg_row[tl];
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        if (tg->n_act == 64 && gl == 64) arkm_tile32_tbl3_bias_dense64_neon(tg, (const uint8_t*)wt, acc0);
                        else if (jb->use_tbl3_sp)        arkm_tile32_tbl3_bias_sp_neon(tg, wt, acc0);
                        else                             arkm_tile32_tbl3_bias_u2_neon(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_neon(x0, wt, gl, m_zs, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#elif ARKM_HAS_AVX2
            if (jb->tbl_groups[m_id] && !jb->force_scalar && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)jb->tbl_groups[m_id];
                const ArkTblGroupBias3_48* tg_row = tg_base + (size_t)b * (size_t)jb->T + (size_t)t_base;
                if (is_p13) {
                    if (tb == 1) {
                        if (tg_row[0].n_act == 0) continue;
                        if (tg_row[0].bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_avx2(&tg_row[0], (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_row[tl_c].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    if (tl + 1 < tb && gl == 64 &&
                        tg_row[tl].bias3_ok && tg_row[tl + 1].bias3_ok &&
                        tg_row[tl].n_act == 64 && tg_row[tl + 1].n_act == 64) {
                        arkm_tile32_tbl3_bias_dense64_t2_avx2(&tg_row[tl], &tg_row[tl + 1], (const uint8_t*)wt, acc0, acc1);
                        if (a_i16) {
                            arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                        } else {
                            arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                        }
                        tl += 2;
                        continue;
                    }
                    const ArkTblGroupBias3_48* tg = &tg_row[tl];
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        arkm_tile32_tbl3_bias_avx2(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_avx2(x0, wt, gl, m_zs, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#elif ARKM_HAS_RVV10
            if (jb->tbl_groups[m_id] && arkm_runtime_use_tbl3(jb->force_scalar) && gl <= 64) {
                const ArkTblGroupBias3_48* tg_base = (const ArkTblGroupBias3_48*)jb->tbl_groups[m_id];
                const ArkTblGroupBias3_48* tg_row = tg_base + (size_t)b * (size_t)jb->T + (size_t)t_base;
                if (is_p13) {
                    if (tb == 1) {
                        if (tg_row[0].n_act == 0) continue;
                        if (tg_row[0].bias3_ok) {
                            arkm_tile32_tbl3_bias_pack13_rvv10(&tg_row[0], (const uint8_t*)wt, lut13, ARKM_OFF13_64, acc0);
                            if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk);
                            else       arkm_alpha_fold32_i64(acc0, al, sum64_blk);
                            continue;
                        }
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    } else {
                        int32_t any_act = 0;
                        for (int32_t tl_c = 0; tl_c < tb; ++tl_c) {
                            if (tg_row[tl_c].n_act != 0) { any_act = 1; break; }
                        }
                        if (!any_act) continue;
                        const uint8_t* pk = (const uint8_t*)wt;
                        uint8_t* unp = sc->w_unp;
                        for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                            arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                        }
                        wt = (const uint32_t*)(const void*)sc->w_unp;
                    }
                }
                for (int32_t tl = 0; tl < tb; ) {
                    if (tl + 1 < tb && gl == 64 &&
                        tg_row[tl].bias3_ok && tg_row[tl + 1].bias3_ok &&
                        tg_row[tl].n_act == 64 && tg_row[tl + 1].n_act == 64) {
                        arkm_tile32_tbl3_bias_dense64_t2_rvv10(&tg_row[tl], &tg_row[tl + 1], wt, acc0, acc1);
                        if (a_i16) {
                            arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)(tl + 1) * 32u);
                        } else {
                            arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                            arkm_alpha_fold32_i64(acc1, al, sum64_blk + (size_t)(tl + 1) * 32u);
                        }
                        tl += 2;
                        continue;
                    }
                    const ArkTblGroupBias3_48* tg = &tg_row[tl];
                    if (tg->n_act == 0) { tl++; continue; }
                    if (tg->bias3_ok) {
                        arkm_tile32_tbl3_bias_rvv10(tg, wt, acc0);
                    } else {
                        const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                        arkon_q18_power_tile32_dot64_rvv10(x0, wt, gl, m_zs, acc0);
                    }
                    if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, sum64_blk + (size_t)tl * 32u);
                    else       arkm_alpha_fold32_i64(acc0, al, sum64_blk + (size_t)tl * 32u);
                    tl++;
                }
                continue;
            }
#endif
            if (is_p13) {
                const uint8_t* pk = (const uint8_t*)wt;
                uint8_t* unp = sc->w_unp;
                for (int32_t u = 0; u < gl; ++u, pk += 13u, unp += 16u) {
                    arkm_unpack_4in13_row16_inline(pk, lut13, unp);
                }
                wt = (const uint32_t*)(const void*)sc->w_unp;
            }
            int32_t tl = 0;
            for (; tl + 1 < tb; tl += 2) {
                const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                const int32_t* x1 = x0 + (size_t)d_in;
                uint64_t m0 = nz_ptr ? nz_ptr[(size_t)(t_base + tl) * (size_t)ng + (size_t)b]
                                     : arkm_group_nz_mask64(x0, gl, m_zs);
                uint64_t m1 = nz_ptr ? nz_ptr[(size_t)(t_base + tl + 1) * (size_t)ng + (size_t)b]
                                     : arkm_group_nz_mask64(x1, gl, m_zs);
                if (jb->force_scalar) {
                    arkon_q18_power_tile32_dot64_t2_scalar(x0, x1, wt, gl, m_zs, m0, m1, acc0, acc1);
                } else {
                    arkon_q18_power_tile32_dot64_t2_auto(x0, x1, wt, gl, m_zs, m0, m1, acc0, acc1);
                }
                int64_t* s0 = sum64_blk + (size_t)tl * 32u;
                int64_t* s1 = s0 + 32u;
                if (a_i16) {
                    arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, s0);
                    arkm_alpha_fold32_i16sh_i64(acc1, (const int16_t*)(const void*)al, a_sh, s1);
                } else {
                    arkm_alpha_fold32_i64(acc0, al, s0);
                    arkm_alpha_fold32_i64(acc1, al, s1);
                }
            }
            if (tl < tb) {
                const int32_t* x0 = x_base + (size_t)(t_base + tl) * (size_t)d_in + (size_t)b * (size_t)gl;
                if (jb->force_scalar) {
                    arkon_q18_power_tile32_dot64_scalar(x0, wt, gl, m_zs, acc0);
                } else {
                    arkon_q18_power_tile32_dot64_auto(x0, wt, gl, m_zs, acc0);
                }
                int64_t* s0 = sum64_blk + (size_t)tl * 32u;
                if (a_i16) arkm_alpha_fold32_i16sh_i64(acc0, (const int16_t*)(const void*)al, a_sh, s0);
                else       arkm_alpha_fold32_i64(acc0, al, s0);
            }
        }
        for (int32_t tl = 0; tl < tb; ++tl) {
            int32_t t = t_base + tl;
            int32_t rsh = m_rsh - psh[t];
            int32_t* yt = y_base + (size_t)t * (size_t)d_out;
            const int64_t* s0 = sum64_blk + (size_t)tl * 32u;
            for (int32_t c = 0; c < c_lim; ++c) {
                yt[j0 + c] = arkm_scale_shift_clamp_i32(s0[c], rsh);
            }
        }
    }
}

/* Unified `ArkProjectionBundleV4` launcher: fuses heterogeneous `0-MUL` projections into
 * chunked barriers of `<= 16` mats (`0` silent truncation!) with `L2`-hot `tbl_cursor = 0` reset! */
static void arkm_exec_power_bundle_v4_chunk_q18(
    ArkBilateralEngineQ18* eng,
    int32_t n_mats,
    const ArkPowerMatQ18* const* mats,
    const int32_t* const* x_ptrs,
    int32_t T,
    const int32_t* rshifts,
    const int32_t* zskips,
    int32_t* const* y_ptrs
) {
    if (n_mats <= 0 || T <= 0) return;
    ArkMultiGemmQ18Job jb;
    memset(&jb, 0, sizeof(jb));
    for (int32_t mi = 0; mi < ARKM_BUNDLE_MAX_MATS; ++mi) jb.base_rshift_m[mi] = (-2147483647 - 1);
    jb.n_mats = n_mats;
    jb.T = T;
    jb.force_scalar = eng->force_scalar;
    jb.use_tbl3_sp = eng->use_tbl3_sp;

    int32_t* xi_cursor = eng->ws.sc_xi3;
    int32_t* ps_cursor = eng->ws.sc_presh3;
    size_t   xi_used = 0u;
    size_t   ps_used = 0u;
    size_t   ps_cap = (size_t)ARKM_BUNDLE_MAX_MATS * (size_t)eng->ws.T_cap;
    /* `arkond v3.18`: Reset `tbl_cursor = 0` per synchronous bundle! Keeps `T=1` working set in `<= 576 KiB` L2
     * instead of cycling across the full `12.5 MiB` ring (larger than Oryon `12 MiB` L2 cache!). */
    int32_t  tbl_cursor = 0;
    int32_t  total_tiles = 0;
    int32_t  has_wide256 = 0;
    int32_t  dup_of[ARKM_BUNDLE_MAX_MATS];
    size_t   total_tbl_need = 0u;
    int32_t  all_tbl_ok = 1;

    for (int32_t mi = 0; mi < n_mats; ++mi) {
        const ArkPowerMatQ18* m = mats[mi];
        const int32_t* xm = x_ptrs[mi];
        int32_t zs = zskips[mi];
        int32_t dup = -1;
        for (int32_t prev = 0; prev < mi; ++prev) {
            if (x_ptrs[prev] == xm && mats[prev]->d_in == m->d_in &&
                mats[prev]->group_len == m->group_len && zskips[prev] == zs) {
                dup = prev;
                break;
            }
        }
        dup_of[mi] = dup;
        if (dup < 0) {
            if (m->group_len <= 64) {
                total_tbl_need += (size_t)T * (size_t)m->n_groups;
            } else {
                all_tbl_ok = 0;
            }
        }
    }
    int32_t use_bundle_tbl = 0;
#if ARKM_HAS_TBL3
    if (arkm_runtime_use_tbl3(eng->force_scalar) && eng->ws.tbl_pool && all_tbl_ok && total_tbl_need <= (size_t)eng->ws.tbl_pool_cap) {
        use_bundle_tbl = 1;
    }
#else
    (void)all_tbl_ok;
    (void)total_tbl_need;
#endif

#if ARKM_HAS_TBL3
    ArkTblBuildJobQ18 tbj;
    memset(&tbj, 0, sizeof(tbj));
    tbj.T = T;
    int32_t tb_total = 0;
#endif
    for (int32_t mi = 0; mi < n_mats; ++mi) {
        const ArkPowerMatQ18* m = mats[mi];
        const int32_t* xm = x_ptrs[mi];
        int32_t zs = zskips[mi];
        int32_t dup = dup_of[mi];
        jb.mats[mi] = m;
        jb.y_q18[mi] = y_ptrs[mi];
        jb.base_rshift_m[mi] = rshifts[mi];
        jb.use_zero_skip_m[mi] = zs;
        jb.tile_prefix[mi] = total_tiles;
        total_tiles += arkm_mat_work_units(m);
        if (m->is_wide256) has_wide256 = 1;

        if (dup >= 0) {
            jb.x_i32[mi] = jb.x_i32[dup];
            jb.presh[mi] = jb.presh[dup];
            jb.nz_masks[mi] = jb.nz_masks[dup];
            jb.tbl_groups[mi] = jb.tbl_groups[dup];
        } else {
            int32_t di = m->d_in;
            size_t xi_need = (size_t)T * (size_t)di;
            if (xi_used + xi_need > eng->ws.sc_xi_cap_elems || ps_used + (size_t)T > ps_cap) {
                return;
            }
            for (int32_t t = 0; t < T; ++t) {
                ps_cursor[t] = arkm_preshift_row_i32_gl(xm + (size_t)t * (size_t)di, di, m->group_len, xi_cursor + (size_t)t * (size_t)di);
            }
            const void* tg_p = NULL;
            size_t need = (size_t)T * (size_t)m->n_groups;
#if ARKM_HAS_TBL3
            if (use_bundle_tbl && m->group_len <= 64) {
                ArkTblGroupBias3_48* slot = ((ArkTblGroupBias3_48*)eng->ws.tbl_pool) + tbl_cursor;
                int32_t u = tbj.n_u++;
                tbj.x_i32[u] = xi_cursor;
                tbj.dst[u] = slot;
                tbj.d_in[u] = di;
                tbj.gl[u] = m->group_len;
                tbj.ng[u] = m->n_groups;
                tbj.zs[u] = zs;
                tbj.prefix[u] = tb_total;
                tb_total += (int32_t)need;
                tg_p = slot;
                tbl_cursor += (int32_t)need;
            }
#else
            (void)use_bundle_tbl;
#endif
            const uint64_t* nz_p = NULL;
            if (!tg_p && zs && eng->ws.nz_b6 && m->group_len <= 64 && need <= 1024u) {
                uint64_t* slot = eng->ws.nz_b6 + (size_t)mi * 1024u;
                arkm_build_all_group_nz_masks(xi_cursor, T, di, m->group_len, m->n_groups, 1, slot);
                nz_p = slot;
            }
            jb.x_i32[mi] = xi_cursor;
            jb.presh[mi] = ps_cursor;
            jb.nz_masks[mi] = nz_p;
            jb.tbl_groups[mi] = tg_p;
            xi_cursor += xi_need;
            ps_cursor += (size_t)T;
            xi_used += xi_need;
            ps_used += (size_t)T;
        }
    }
#if ARKM_HAS_TBL3
    if (tbj.n_u > 0 && tb_total > 0) {
        tbj.prefix[tbj.n_u] = tb_total;
        int32_t nth = arkm_pool_active_threads(eng->pool);
        if (nth > 1 && tb_total >= 256) {
            arkm_pool_run_static(eng->pool, tb_total, arkm_tbl_build_worker_q18, &tbj);
        } else {
            for (int32_t idx = 0; idx < tb_total; ++idx) arkm_tbl_build_worker_q18(&tbj, idx, NULL);
        }
    }
#endif
    eng->ws.tbl_ring_cursor = 0;
    jb.tile_prefix[n_mats] = total_tiles;
    jb.base_rshift = rshifts[0];
    jb.use_zero_skip = zskips[0];
    {
        int32_t nth = arkm_pool_active_threads(eng->pool);
        if (total_tiles <= 4 || nth <= 1) {
            for (int32_t t = 0; t < total_tiles; ++t) arkm_multi_gemm_q18_worker(&jb, t, &eng->pool->scratch[0]);
        } else {
            /* `arkond v3.19`: measured `dyn4` beats `static` by `-9.0%..-9.4%` on `in8`/`out6_c32`;
             * `wide256` split-half (`60` units on `out6`) uses `grain=1` (`-17.5%` vs `c32 static`!). */
            int32_t grain = (!has_wide256 && total_tiles >= 64) ? 4 : ((!has_wide256 && total_tiles >= 24) ? 2 : 1);
            int32_t max_act = (total_tiles <= 24) ? 4 : 0;
            arkm_pool_run_grain_capped(eng->pool, total_tiles, grain, max_act, arkm_multi_gemm_q18_worker, &jb);
        }
    }
}

static void arkm_exec_power_bundle_v4_q18(
    ArkBilateralEngineQ18* eng,
    int32_t n_mats,
    const ArkPowerMatQ18* const* mats,
    const int32_t* const* x_ptrs,
    int32_t T,
    const int32_t* rshifts,
    const int32_t* zskips,
    int32_t* const* y_ptrs
) {
    if (n_mats <= 0 || T <= 0) return;
    for (int32_t m0 = 0; m0 < n_mats; m0 += ARKM_BUNDLE_MAX_MATS) {
        int32_t ch = n_mats - m0;
        if (ch > ARKM_BUNDLE_MAX_MATS) ch = ARKM_BUNDLE_MAX_MATS;
        arkm_exec_power_bundle_v4_chunk_q18(eng, ch, mats + m0, x_ptrs + m0, T, rshifts + m0, zskips + m0, y_ptrs + m0);
    }
}

static void arkm_exec_power_batch_q18(
    ArkBilateralEngineQ18* eng, const ArkPowerMatQ18* m,
    const int32_t* x_td, int32_t T, int32_t base_rshift, int32_t use_zero_skip, int32_t* y_td
) {
    if (T <= 0) return;
    /* Chunk `T_big` safely within `ws.sc_xi_cap_elems` and `sc_presh3` (`16 * T_cap`) so stacked
     * `P_down(xr,xk,xv)` and `P_up(all active brick sockets)` read weights ONCE with zero overflow! */
    int32_t di = m->d_in;
    int32_t max_t_xi = (di > 0) ? (int32_t)(eng->ws.sc_xi_cap_elems / (size_t)di) : eng->ws.T_cap;
    int32_t max_t_ps = 16 * eng->ws.T_cap;
    int32_t t_step = (max_t_xi < max_t_ps) ? max_t_xi : max_t_ps;
    if (t_step < 1) t_step = 1;
    for (int32_t t0 = 0; t0 < T; t0 += t_step) {
        int32_t tc = T - t0;
        if (tc > t_step) tc = t_step;
        const ArkPowerMatQ18* mats[1] = { m };
        const int32_t* xs[1] = { x_td + (size_t)t0 * (size_t)di };
        const int32_t rs[1] = { base_rshift };
        const int32_t zs[1] = { use_zero_skip };
        int32_t* ys[1] = { y_td + (size_t)t0 * (size_t)m->d_out };
        arkm_exec_power_bundle_v4_q18(eng, 1, mats, xs, tc, rs, zs, ys);
    }
}

/* `arkond v3.19`: Fused Bilateral `L+R` Batched `P_up` (`1` barrier instead of `2`, reads `P_up_L` & `P_up_R` ONCE!) */
typedef struct {
    const ArkPowerMatQ18* mats[2];
    const int32_t* x_i32[2];
    const int32_t* presh[2];
    const void*    tbl_groups[2];
    int32_t*       y_q18[2];
    int32_t        T[2];
    int32_t        tile_prefix[3];
    int32_t        base_rshift;
    int32_t        use_zero_skip;
    int32_t        force_scalar;
    int32_t        use_tbl3_sp;
} ArkPairBatchJobQ18;

static void arkm_pair_batch_worker_q18(void* vctx, int32_t g_tile, ArkWorkerScratchV3* sc) {
    const ArkPairBatchJobQ18* pj = (const ArkPairBatchJobQ18*)vctx;
    int s = (g_tile >= pj->tile_prefix[1]) ? 1 : 0;
    int32_t loc = g_tile - pj->tile_prefix[s];
    ArkMultiGemmQ18Job jb;
    jb.mats[0] = pj->mats[s];
    jb.x_i32[0] = pj->x_i32[s];
    jb.presh[0] = pj->presh[s];
    jb.nz_masks[0] = NULL;
    jb.tbl_groups[0] = pj->tbl_groups[s];
    jb.y_q18[0] = pj->y_q18[s];
    jb.tile_prefix[0] = 0;
    jb.tile_prefix[1] = pj->tile_prefix[s + 1] - pj->tile_prefix[s];
    jb.base_rshift_m[0] = pj->base_rshift;
    jb.use_zero_skip_m[0] = pj->use_zero_skip;
    jb.n_mats = 1;
    jb.T = pj->T[s];
    jb.base_rshift = pj->base_rshift;
    jb.use_zero_skip = pj->use_zero_skip;
    jb.force_scalar = pj->force_scalar;
    jb.use_tbl3_sp = pj->use_tbl3_sp;
    arkm_multi_gemm_q18_worker(&jb, loc, sc);
}

static void arkm_exec_power_pair_batch_q18(
    ArkBilateralEngineQ18* eng,
    const ArkPowerMatQ18* mL, const int32_t* xL, int32_t TL, int32_t* yL,
    const ArkPowerMatQ18* mR, const int32_t* xR, int32_t TR, int32_t* yR,
    int32_t base_rshift, int32_t use_zero_skip
) {
    if (TL <= 0 && TR <= 0) return;
    if (TL <= 0) { arkm_exec_power_batch_q18(eng, mR, xR, TR, base_rshift, use_zero_skip, yR); return; }
    if (TR <= 0) { arkm_exec_power_batch_q18(eng, mL, xL, TL, base_rshift, use_zero_skip, yL); return; }
    if (TL > eng->ws.T_cap || TR > eng->ws.T_cap ||
        (size_t)TL * (size_t)mL->d_in + (size_t)TR * (size_t)mR->d_in > eng->ws.sc_xi_cap_elems ||
        (size_t)(TL + TR) > (size_t)ARKM_BUNDLE_MAX_MATS * (size_t)eng->ws.T_cap) {
        arkm_exec_power_batch_q18(eng, mL, xL, TL, base_rshift, use_zero_skip, yL);
        arkm_exec_power_batch_q18(eng, mR, xR, TR, base_rshift, use_zero_skip, yR);
        return;
    }
    ArkPairBatchJobQ18 pj;
    pj.mats[0] = mL; pj.mats[1] = mR;
    pj.y_q18[0] = yL; pj.y_q18[1] = yR;
    pj.T[0] = TL; pj.T[1] = TR;
    pj.base_rshift = base_rshift;
    pj.use_zero_skip = use_zero_skip;
    pj.force_scalar = eng->force_scalar;
    pj.use_tbl3_sp = eng->use_tbl3_sp;
    pj.tile_prefix[0] = 0;
    pj.tile_prefix[1] = arkm_mat_work_units(mL);
    pj.tile_prefix[2] = pj.tile_prefix[1] + arkm_mat_work_units(mR);
    int32_t total_tiles = pj.tile_prefix[2];

    size_t need_tbl = (size_t)TL * (size_t)mL->n_groups + (size_t)TR * (size_t)mR->n_groups;
    int32_t use_tbl = 0;
#if ARKM_HAS_TBL3
    if (arkm_runtime_use_tbl3(eng->force_scalar) && eng->ws.tbl_pool && mL->group_len <= 64 && mR->group_len <= 64 &&
        need_tbl <= (size_t)eng->ws.tbl_pool_cap) {
        use_tbl = 1;
    }
#else
    (void)need_tbl;
#endif
    int32_t* xi_cur = eng->ws.sc_xi3;
    int32_t* ps_cur = eng->ws.sc_presh3;
    int32_t tbl_cur = 0;
    const int32_t* xs[2] = { xL, xR };
    for (int s = 0; s < 2; ++s) {
        const ArkPowerMatQ18* m = pj.mats[s];
        int32_t Ts = pj.T[s], di = m->d_in, gl = m->group_len, ng = m->n_groups;
        for (int32_t t = 0; t < Ts; ++t) {
            ps_cur[t] = arkm_preshift_row_i32_gl(xs[s] + (size_t)t * (size_t)di, di, gl, xi_cur + (size_t)t * (size_t)di);
        }
        pj.x_i32[s] = xi_cur;
        pj.presh[s] = ps_cur;
        pj.tbl_groups[s] = NULL;
#if ARKM_HAS_TBL3
        if (use_tbl) {
            ArkTblGroupBias3_48* slot = ((ArkTblGroupBias3_48*)eng->ws.tbl_pool) + tbl_cur;
            for (int32_t b = 0; b < ng; ++b) {
                for (int32_t t = 0; t < Ts; ++t) {
                    arkm_build_tbl_bias3_auto48(xi_cur + (size_t)t * (size_t)di + (size_t)b * (size_t)gl, gl, use_zero_skip, &slot[(size_t)b * (size_t)Ts + (size_t)t]);
                }
            }
            pj.tbl_groups[s] = slot;
            tbl_cur += Ts * ng;
        }
#else
        (void)use_tbl; (void)gl; (void)ng; (void)tbl_cur;
#endif
        xi_cur += (size_t)Ts * (size_t)di;
        ps_cur += (size_t)Ts;
    }
    eng->ws.tbl_ring_cursor = 0;
    int32_t nth = arkm_pool_active_threads(eng->pool);
    int32_t has_w256 = (mL->is_wide256 || mR->is_wide256);
    if (total_tiles <= 4 || nth <= 1) {
        for (int32_t t = 0; t < total_tiles; ++t) arkm_pair_batch_worker_q18(&pj, t, &eng->pool->scratch[0]);
    } else {
        int32_t grain = (!has_w256 && total_tiles >= 64) ? 4 : ((!has_w256 && total_tiles >= 24) ? 2 : 1);
        int32_t max_act = (total_tiles <= 24) ? 4 : 0;
        arkm_pool_run_grain_capped(eng->pool, total_tiles, grain, max_act, arkm_pair_batch_worker_q18, &pj);
    }
}

/* `arkond v4.0` `P3`: Stack-local single-mat `T=1` runner enabling L1d-fused `(A -> B -> RMS)` & `(U -> V -> XOR)`
 * brick workers (`-63` full 8-core barriers/tok, `0` heap alloc, `0` FP, `0-MUL`, `0`-bit exact vs bundle path!). */
static int arkm_mat_fits_stk_t1(const ArkPowerMatQ18* m) {
    return m && m->w_tiles && m->d_in > 0 && m->d_in <= 1024 && m->n_groups > 0 && m->n_groups <= 32 && m->group_len > 0 && m->group_len <= 64;
}

static void arkm_exec_mat_t1_stk_q18(
    const ArkPowerMatQ18* m, const int32_t* x_in,
    int32_t base_rshift, int32_t use_zero_skip, int32_t force_scalar, int32_t use_tbl3_sp,
    int32_t* y_out, ArkWorkerScratchV3* sc
) {
    int32_t di = m->d_in, gl = m->group_len, ng = m->n_groups;
    int32_t xi_stk[1024];
    int32_t psh = arkm_preshift_row_i32_gl(x_in, di, gl, xi_stk);
    const void* tg_p = NULL;
#if ARKM_HAS_TBL3
    ArkTblGroupBias3_48 tg_stk[32];
    if (arkm_runtime_use_tbl3(force_scalar) && gl <= 64) {
        for (int32_t b = 0; b < ng; ++b) {
            arkm_build_tbl_bias3_auto48(xi_stk + (size_t)b * (size_t)gl, gl, use_zero_skip, &tg_stk[b]);
        }
        tg_p = tg_stk;
    }
#else
    (void)gl; (void)ng;
#endif
    ArkMultiGemmQ18Job jb;
    memset(&jb, 0, sizeof(jb));
    jb.mats[0] = m;
    jb.x_i32[0] = xi_stk;
    jb.presh[0] = &psh;
    jb.tbl_groups[0] = tg_p;
    jb.y_q18[0] = y_out;
    jb.tile_prefix[0] = 0;
    int32_t nu = arkm_mat_work_units(m);
    jb.tile_prefix[1] = nu;
    jb.base_rshift_m[0] = base_rshift;
    jb.use_zero_skip_m[0] = use_zero_skip;
    jb.n_mats = 1;
    jb.T = 1;
    jb.base_rshift = base_rshift;
    jb.use_zero_skip = use_zero_skip;
    jb.force_scalar = force_scalar;
    jb.use_tbl3_sp = use_tbl3_sp;
    for (int32_t u = 0; u < nu; ++u) arkm_multi_gemm_q18_worker(&jb, u, sc);
}

typedef struct {
    const ArkPowerMatQ18* mA[ARKM_MAX_BRICKS * 6];
    const int32_t*        xA[ARKM_MAX_BRICKS * 6];
    const ArkPowerMatQ18* mB[ARKM_MAX_BRICKS * 6];
    int32_t*              rms_out[ARKM_MAX_BRICKS * 6];
    int32_t               db;
    int32_t               force_scalar;
    int32_t               use_tbl3_sp;
} ArkFusedABJobQ18;

static void arkm_fused_ab_rms_worker_q18(void* vctx, int32_t s, ArkWorkerScratchV3* sc) {
    const ArkFusedABJobQ18* j = (const ArkFusedABJobQ18*)vctx;
    int32_t lat_stk[128];
    int32_t out_stk[1024];
    arkm_exec_mat_t1_stk_q18(j->mA[s], j->xA[s], 20, 1, j->force_scalar, j->use_tbl3_sp, lat_stk, sc);
    arkm_exec_mat_t1_stk_q18(j->mB[s], lat_stk, 20, 1, j->force_scalar, j->use_tbl3_sp, out_stk, sc);
    arkm_rms_unit_gain_q18(out_stk, j->db, j->rms_out[s]);
}

typedef struct {
    const ArkPowerMatQ18* mU[ARKM_MAX_BRICKS * 2];
    const int32_t*        xU[ARKM_MAX_BRICKS * 2];
    const ArkPowerMatQ18* mV[ARKM_MAX_BRICKS * 2];
    const int32_t*        xor_b[ARKM_MAX_BRICKS * 2];
    int32_t*              hbf_out[ARKM_MAX_BRICKS * 2];
    int32_t               db;
    int32_t               force_scalar;
    int32_t               use_tbl3_sp;
} ArkFusedUVXorJobQ18;

static void arkm_fused_uv_xor_worker_q18(void* vctx, int32_t fi, ArkWorkerScratchV3* sc) {
    const ArkFusedUVXorJobQ18* j = (const ArkFusedUVXorJobQ18*)vctx;
    int32_t x8_stk[32];
    int32_t zx_stk[1024];
    arkm_exec_mat_t1_stk_q18(j->mU[fi], j->xU[fi], 20, 0, j->force_scalar, j->use_tbl3_sp, x8_stk, sc);
    arkm_exec_mat_t1_stk_q18(j->mV[fi], x8_stk, 20, 0, j->force_scalar, j->use_tbl3_sp, zx_stk, sc);
    const int32_t* xb = j->xor_b[fi];
    const int32_t* xbd = j->xU[fi];
    int32_t* dst = j->hbf_out[fi];
    int32_t db = j->db;
    for (int32_t i = 0; i < db; ++i) {
        int32_t zb = xb ? xb[i] : 0;
        dst[i] = ((zx_stk[i] + zb) >= 0) ? xbd[i] : -xbd[i];
    }
}

static void arkm_exec_power_rkv3_batch_q18(
    ArkBilateralEngineQ18* eng,
    const ArkPowerMatQ18* mR, const ArkPowerMatQ18* mK, const ArkPowerMatQ18* mV,
    const int32_t* xR, const int32_t* xK, const int32_t* xV,
    int32_t T, int32_t* yR, int32_t* yK, int32_t* yV
) {
    const ArkPowerMatQ18* mats[3] = { mR, mK, mV };
    const int32_t* xs[3] = { xR, xK, xV };
    const int32_t rs[3] = { 20, 20, 20 };
    const int32_t zs[3] = { 1, 1, 1 };
    int32_t* ys[3] = { yR, yK, yV };
    arkm_exec_power_bundle_v4_q18(eng, 3, mats, xs, T, rs, zs, ys);
}

typedef struct {
    const int32_t *r, *ks, *v, *aa, *bb, *d_all;
    int32_t *S_base, *y_out;
    int32_t N, T, d_model;
    /* Optional fused per-head prep (eliminates single-thread LUT loop + caches origin_gate sigmoid!) */
    const ArkLayerQ18* lw;
    const int32_t *k_in, *wb, *a_g, *dtr, *origin_tr_q18;
    int32_t *ks_mut, *aa_mut, *bb_mut, *d_all_mut;
    int32_t core_n;
    /* `arkond v3.20` (`#B`): optional compact `int16 + per-row shift` state pointers (NULL -> `int32`!) */
    int16_t *S16_base;
    uint8_t *Srsh_base;
} ArkWkvHeadJobQ18;

/* `arkond v3.14`: Fused `a1/a2` (`cid=1` & `cid=4`) + `ARKPWR03 int16<<6` + `L+R` `8`-Chain `LoRA` Worker (`0` bits diff!) */
typedef struct {
    const ArkLayerQ18* lw;
    const int32_t *xv, *xw, *xa, *xg, *vf_in;
    int32_t *v_io, *wb, *a_g, *g_g, *dtr, *up_tmp;
    int32_t dm, lr, n_chains, T, has_vf;
} ArkLora5JobQ18;

static void arkm_lora5_exec_one(const ArkLora5JobQ18* lj, int32_t t, int32_t cid, ArkWorkerScratchV3* sc) {
    const ArkLayerQ18* lw = lj->lw;
    int32_t dm = lj->dm, lr = lj->lr;
    int32_t is16 = lw->lora_is_i16s6;
    size_t off = (size_t)t * (size_t)dm;
    int32_t l_stack[64];
    int32_t* l_vec = sc ? sc->lora_down : l_stack;
    if (cid == 0) {
        int32_t* wb = lj->wb + off;
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xw + off, lw->w1_i16, lw->w1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xw + off, lw->w1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_tanh_q18(l_vec[i]);
        if (is16) arkm_dense_matvec_i16s6_q18(l_vec, lw->w2_i16, lw->w2_sc, lr, dm, wb);
        else      arkm_dense_matvec_q18(l_vec, lw->w2, lr, dm, wb);
        for (int32_t i = 0; i < dm; ++i) wb[i] += lw->w0[i];
    } else if (cid == 1) {
        int32_t* a_g = lj->a_g + off;
        if (lj->has_vf) {
            int32_t l_v[64];
            /* Per-worker `sc->lora_up` is always used for `dm <= 2048`; fallback `lj->up_tmp` is touched solely by `cid==1`. */
            int32_t* up_buf = (sc && dm <= 2048) ? sc->lora_up : lj->up_tmp;
            const int32_t* vf_in = lj->vf_in + off;
            int32_t* v_io = lj->v_io + off;
            arkm_dense_matvec_dual_q18(lj->xa + off, lj->xv + off, lw->a1, lw->a1_i16, lw->a1_sc, is16, dm, lr, l_vec, l_v);
            for (int i = 0; i < lr; ++i) l_v[i] = arkm_tanh_q18(l_v[i]);
            arkm_dense_matvec_dual_q18(l_vec, l_v, lw->a2, lw->a2_i16, lw->a2_sc, is16, lr, dm, a_g, up_buf);
            for (int32_t i = 0; i < dm; ++i) {
                a_g[i] = arkm_sigmoid_q18(lw->a0[i] + a_g[i]);
                int32_t vg = arkm_sigmoid_q18(lw->a0[i] + up_buf[i]);
                int32_t dv = arkm_mul_q18(vf_in[i] - v_io[i], arkm_ashr32(vg, 2));
                v_io[i] = arkm_clamp_i32((int64_t)v_io[i] + (int64_t)dv);
            }
        } else {
            if (is16) arkm_dense_matvec_i16s6_q18(lj->xa + off, lw->a1_i16, lw->a1_sc, dm, lr, l_vec);
            else      arkm_dense_matvec_q18(lj->xa + off, lw->a1, dm, lr, l_vec);
            if (is16) arkm_dense_matvec_i16s6_q18(l_vec, lw->a2_i16, lw->a2_sc, lr, dm, a_g);
            else      arkm_dense_matvec_q18(l_vec, lw->a2, lr, dm, a_g);
            for (int32_t i = 0; i < dm; ++i) a_g[i] = arkm_sigmoid_q18(lw->a0[i] + a_g[i]);
        }
    } else if (cid == 2) {
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xg + off, lw->g1_i16, lw->g1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xg + off, lw->g1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_sigmoid_q18(l_vec[i]);
        if (is16) arkm_dense_matvec_i16s6_q18(l_vec, lw->g2_i16, lw->g2_sc, lr, dm, lj->g_g + off);
        else      arkm_dense_matvec_q18(l_vec, lw->g2, lr, dm, lj->g_g + off);
    } else if (cid == 3) {
        int32_t* dtr = lj->dtr + off;
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xw + off, lw->dt1_i16, lw->dt1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xw + off, lw->dt1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_tanh_q18(l_vec[i]);
        if (is16) arkm_dense_matvec_i16s6_q18(l_vec, lw->dt2_i16, lw->dt2_sc, lr, dm, dtr);
        else      arkm_dense_matvec_q18(l_vec, lw->dt2, lr, dm, dtr);
        for (int32_t i = 0; i < dm; ++i) dtr[i] += lw->dt0[i];
    }
}

static void arkm_lora5_worker_q18(void* vctx, int32_t item, ArkWorkerScratchV3* sc) {
    const ArkLora5JobQ18* lj = (const ArkLora5JobQ18*)vctx;
    int32_t nc = lj->n_chains;
    if (nc <= 0 || lj->lr <= 0 || lj->lr > 64) return;
    int32_t t = (lj->T == 1) ? 0 : (item / nc);
    int32_t cid = (lj->T == 1) ? item : (item - t * nc);
    arkm_lora5_exec_one(lj, t, cid, sc);
}

/* `arkond v3.22`: `8`-way single-hemisphere `T == 1` `LoRA-up` column-half split (`[0..dm/2)` & `[dm/2..dm)`).
 * Activates all `8` cores during `Mode 1E` `L`-only steps with `0` differing bits vs `4`-chain `LoRA`! */
static void arkm_lora_up_slice_q18(
    const int32_t* x_q18, const int32_t* w32, const int16_t* w16, const int32_t* sc_col, int32_t is_i16,
    int32_t d_in, int32_t d_out_stride, int32_t j_begin, int32_t j_len, int32_t* y_full_q18
) {
    if (d_in <= 0 || j_len <= 0) return;
    int is_z = 0;
    int sh = arkm_matvec_shift(x_q18, d_in, &is_z);
    if (is_z) {
        memset(y_full_q18 + j_begin, 0, (size_t)j_len * sizeof(int32_t));
        return;
    }
    int w_sh = (is_i16 && !sc_col) ? 6 : 0;
    int rsh = (18 - sh) - w_sh;
    int64_t round_b = (rsh > 0) ? (1LL << (rsh - 1)) : 0LL;
    int32_t xs_buf[64];
    for (int32_t i = 0; i < d_in; ++i) xs_buf[i] = arkm_ashr32(x_q18[i], sh);
    int32_t j_end = j_begin + j_len;
    int32_t j0 = j_begin;
#if ARKM_HAS_NEON
    for (; j0 + 16 <= j_end; j0 += 16) {
        int64x2_t a0=vdupq_n_s64(0),a1=vdupq_n_s64(0),a2=vdupq_n_s64(0),a3=vdupq_n_s64(0);
        int64x2_t a4=vdupq_n_s64(0),a5=vdupq_n_s64(0),a6=vdupq_n_s64(0),a7=vdupq_n_s64(0);
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = xs_buf[i];
            if (xs == 0) continue;
            int32x2_t vxs = vdup_n_s32(xs);
            size_t ro = (size_t)i * (size_t)d_out_stride + (size_t)j0;
            int32x4_t w0 = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 0))  : vld1q_s32(w32 + ro + 0);
            int32x4_t w1 = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 4))  : vld1q_s32(w32 + ro + 4);
            int32x4_t w2 = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 8))  : vld1q_s32(w32 + ro + 8);
            int32x4_t w3 = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 12)) : vld1q_s32(w32 + ro + 12);
            a0=vmlal_s32(a0,vxs,vget_low_s32(w0)); a1=vmlal_s32(a1,vxs,vget_high_s32(w0));
            a2=vmlal_s32(a2,vxs,vget_low_s32(w1)); a3=vmlal_s32(a3,vxs,vget_high_s32(w1));
            a4=vmlal_s32(a4,vxs,vget_low_s32(w2)); a5=vmlal_s32(a5,vxs,vget_high_s32(w2));
            a6=vmlal_s32(a6,vxs,vget_low_s32(w3)); a7=vmlal_s32(a7,vxs,vget_high_s32(w3));
        }
        int64_t acc[16];
        vst1q_s64(acc+0,a0);vst1q_s64(acc+2,a1);vst1q_s64(acc+4,a2);vst1q_s64(acc+6,a3);
        vst1q_s64(acc+8,a4);vst1q_s64(acc+10,a5);vst1q_s64(acc+12,a6);vst1q_s64(acc+14,a7);
        for (int32_t c = 0; c < 16; ++c) {
            int64_t sv = (is_i16 && sc_col) ? (acc[c] * (int64_t)sc_col[j0 + c]) : acc[c];
            int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
            y_full_q18[j0 + c] = arkm_clamp_i32(v);
        }
    }
#elif ARKM_HAS_AVX2
    for (; j0 + 16 <= j_end; j0 += 16) {
        __m256i a0=_mm256_setzero_si256(),a1=_mm256_setzero_si256(),a2=_mm256_setzero_si256(),a3=_mm256_setzero_si256();
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = xs_buf[i];
            if (xs == 0) continue;
            __m256i vxs = _mm256_set1_epi64x((int64_t)xs);
            size_t ro = (size_t)i * (size_t)d_out_stride + (size_t)j0;
            __m256i w0 = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 0)))
                                : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 0)));
            __m256i w1 = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 4)))
                                : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 4)));
            __m256i w2 = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 8)))
                                : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 8)));
            __m256i w3 = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 12)))
                                : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 12)));
            a0=_mm256_add_epi64(a0,_mm256_mul_epi32(vxs,w0));
            a1=_mm256_add_epi64(a1,_mm256_mul_epi32(vxs,w1));
            a2=_mm256_add_epi64(a2,_mm256_mul_epi32(vxs,w2));
            a3=_mm256_add_epi64(a3,_mm256_mul_epi32(vxs,w3));
        }
        int64_t acc[16];
        _mm256_storeu_si256((__m256i*)(acc+0),a0); _mm256_storeu_si256((__m256i*)(acc+4),a1);
        _mm256_storeu_si256((__m256i*)(acc+8),a2); _mm256_storeu_si256((__m256i*)(acc+12),a3);
        for (int32_t c = 0; c < 16; ++c) {
            int64_t sv = (is_i16 && sc_col) ? (acc[c] * (int64_t)sc_col[j0 + c]) : acc[c];
            int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
            y_full_q18[j0 + c] = arkm_clamp_i32(v);
        }
    }
#endif
    for (int32_t j = j0; j < j_end; ++j) {
        int64_t acc = 0LL;
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t xs = xs_buf[i];
            if (xs == 0) continue;
            int64_t wv = is_i16 ? (int64_t)w16[(size_t)i * (size_t)d_out_stride + (size_t)j]
                                : (int64_t)w32[(size_t)i * (size_t)d_out_stride + (size_t)j];
            acc += (int64_t)xs * wv;
        }
        int64_t sv = (is_i16 && sc_col) ? (acc * (int64_t)sc_col[j]) : acc;
        int64_t v = (rsh >= 0) ? arkm_ashr64(sv + round_b, rsh) : (int64_t)((uint64_t)sv << (-rsh));
        y_full_q18[j] = arkm_clamp_i32(v);
    }
}

static void arkm_lora_up_dual_slice_q18(
    const int32_t* x0, const int32_t* x1, const int32_t* w32, const int16_t* w16, const int32_t* sc_col, int32_t is_i16,
    int32_t d_in, int32_t d_out_stride, int32_t j_begin, int32_t j_len, int32_t* y0_full, int32_t* y1_full
) {
    if (d_in <= 0 || j_len <= 0) return;
    int z0 = 0, z1 = 0;
    int sh0 = arkm_matvec_shift(x0, d_in, &z0);
    int sh1 = arkm_matvec_shift(x1, d_in, &z1);
    if (z0) memset(y0_full + j_begin, 0, (size_t)j_len * sizeof(int32_t));
    if (z1) memset(y1_full + j_begin, 0, (size_t)j_len * sizeof(int32_t));
    if (z0 && z1) return;
    if (z0) { arkm_lora_up_slice_q18(x1, w32, w16, sc_col, is_i16, d_in, d_out_stride, j_begin, j_len, y1_full); return; }
    if (z1) { arkm_lora_up_slice_q18(x0, w32, w16, sc_col, is_i16, d_in, d_out_stride, j_begin, j_len, y0_full); return; }
    int w_sh = (is_i16 && !sc_col) ? 6 : 0;
    int rsh0 = (18 - sh0) - w_sh, rsh1 = (18 - sh1) - w_sh;
    int64_t rb0 = (rsh0 > 0) ? (1LL << (rsh0 - 1)) : 0LL;
    int64_t rb1 = (rsh1 > 0) ? (1LL << (rsh1 - 1)) : 0LL;
    int32_t s0b[64], s1b[64];
    for (int32_t i = 0; i < d_in; ++i) { s0b[i] = arkm_ashr32(x0[i], sh0); s1b[i] = arkm_ashr32(x1[i], sh1); }
    int32_t j_end = j_begin + j_len;
    int32_t j0 = j_begin;
    for (; j0 + 8 <= j_end; j0 += 8) {
#if ARKM_HAS_NEON
        int64x2_t p00=vdupq_n_s64(0),p01=vdupq_n_s64(0),p02=vdupq_n_s64(0),p03=vdupq_n_s64(0);
        int64x2_t p10=vdupq_n_s64(0),p11=vdupq_n_s64(0),p12=vdupq_n_s64(0),p13=vdupq_n_s64(0);
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t s0 = s0b[i], s1 = s1b[i];
            if ((s0 | s1) == 0) continue;
            int32x2_t v0 = vdup_n_s32(s0), v1 = vdup_n_s32(s1);
            size_t ro = (size_t)i * (size_t)d_out_stride + (size_t)j0;
            int32x4_t wlo = is_i16 ? vmovl_s16(vld1_s16(w16 + ro))     : vld1q_s32(w32 + ro);
            int32x4_t whi = is_i16 ? vmovl_s16(vld1_s16(w16 + ro + 4)) : vld1q_s32(w32 + ro + 4);
            p00=vmlal_s32(p00,v0,vget_low_s32(wlo)); p01=vmlal_s32(p01,v0,vget_high_s32(wlo));
            p02=vmlal_s32(p02,v0,vget_low_s32(whi)); p03=vmlal_s32(p03,v0,vget_high_s32(whi));
            p10=vmlal_s32(p10,v1,vget_low_s32(wlo)); p11=vmlal_s32(p11,v1,vget_high_s32(wlo));
            p12=vmlal_s32(p12,v1,vget_low_s32(whi)); p13=vmlal_s32(p13,v1,vget_high_s32(whi));
        }
        int64_t a0[8], a1[8];
        vst1q_s64(a0+0,p00); vst1q_s64(a0+2,p01); vst1q_s64(a0+4,p02); vst1q_s64(a0+6,p03);
        vst1q_s64(a1+0,p10); vst1q_s64(a1+2,p11); vst1q_s64(a1+4,p12); vst1q_s64(a1+6,p13);
#elif ARKM_HAS_AVX2
        __m256i p00=_mm256_setzero_si256(),p01=_mm256_setzero_si256();
        __m256i p10=_mm256_setzero_si256(),p11=_mm256_setzero_si256();
        for (int32_t i = 0; i < d_in; ++i) {
            int32_t s0 = s0b[i], s1 = s1b[i];
            if ((s0 | s1) == 0) continue;
            __m256i v0 = _mm256_set1_epi64x((int64_t)s0), v1 = _mm256_set1_epi64x((int64_t)s1);
            size_t ro = (size_t)i * (size_t)d_out_stride + (size_t)j0;
            __m256i wlo = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro)))
                                 : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro)));
            __m256i whi = is_i16 ? _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i*)(w16 + ro + 4)))
                                 : _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(w32 + ro + 4)));
            p00=_mm256_add_epi64(p00,_mm256_mul_epi32(v0,wlo));
            p01=_mm256_add_epi64(p01,_mm256_mul_epi32(v0,whi));
            p10=_mm256_add_epi64(p10,_mm256_mul_epi32(v1,wlo));
            p11=_mm256_add_epi64(p11,_mm256_mul_epi32(v1,whi));
        }
        int64_t a0[8], a1[8];
        _mm256_storeu_si256((__m256i*)(a0+0),p00); _mm256_storeu_si256((__m256i*)(a0+4),p01);
        _mm256_storeu_si256((__m256i*)(a1+0),p10); _mm256_storeu_si256((__m256i*)(a1+4),p11);
#else
        int64_t a0[8] = {0}, a1[8] = {0};
        for (int32_t i = 0; i < d_in; ++i) {
            int64_t s0 = (int64_t)s0b[i], s1 = (int64_t)s1b[i];
            if ((s0 | s1) == 0) continue;
            size_t ro = (size_t)i * (size_t)d_out_stride + (size_t)j0;
            if (is_i16) {
                const int16_t* wr = w16 + ro;
                for (int c = 0; c < 8; ++c) { int64_t wv = (int64_t)wr[c]; a0[c] += s0 * wv; a1[c] += s1 * wv; }
            } else {
                const int32_t* wr = w32 + ro;
                for (int c = 0; c < 8; ++c) { int64_t wv = (int64_t)wr[c]; a0[c] += s0 * wv; a1[c] += s1 * wv; }
            }
        }
#endif
        for (int c = 0; c < 8; ++c) {
            int64_t s0v = (is_i16 && sc_col) ? (a0[c] * (int64_t)sc_col[j0 + c]) : a0[c];
            int64_t s1v = (is_i16 && sc_col) ? (a1[c] * (int64_t)sc_col[j0 + c]) : a1[c];
            int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
            int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
            y0_full[j0 + c] = arkm_clamp_i32(v0);
            y1_full[j0 + c] = arkm_clamp_i32(v1);
        }
    }
    for (int32_t j = j0; j < j_end; ++j) {
        int64_t acc0 = 0LL, acc1 = 0LL;
        for (int32_t i = 0; i < d_in; ++i) {
            int64_t s0 = (int64_t)s0b[i], s1 = (int64_t)s1b[i];
            if ((s0 | s1) == 0) continue;
            int64_t wv = is_i16 ? (int64_t)w16[(size_t)i * (size_t)d_out_stride + (size_t)j]
                                : (int64_t)w32[(size_t)i * (size_t)d_out_stride + (size_t)j];
            acc0 += s0 * wv;
            acc1 += s1 * wv;
        }
        int64_t s0v = (is_i16 && sc_col) ? (acc0 * (int64_t)sc_col[j]) : acc0;
        int64_t s1v = (is_i16 && sc_col) ? (acc1 * (int64_t)sc_col[j]) : acc1;
        int64_t v0 = (rsh0 >= 0) ? arkm_ashr64(s0v + rb0, rsh0) : (int64_t)((uint64_t)s0v << (-rsh0));
        int64_t v1 = (rsh1 >= 0) ? arkm_ashr64(s1v + rb1, rsh1) : (int64_t)((uint64_t)s1v << (-rsh1));
        y0_full[j] = arkm_clamp_i32(v0);
        y1_full[j] = arkm_clamp_i32(v1);
    }
}

static void arkm_lora5_split8_worker_q18(void* vctx, int32_t item, ArkWorkerScratchV3* sc) {
    const ArkLora5JobQ18* lj = (const ArkLora5JobQ18*)vctx;
    int32_t dm = lj->dm, lr = lj->lr;
    if (item < 0 || item >= 8 || lr <= 0 || lr > 64 || dm <= 0 || dm > 2048) return;
    int32_t cid = item >> 1;
    int32_t half = item & 1;
    int32_t hlen = dm >> 1;
    int32_t j_begin = half * hlen;
    int32_t j_end = j_begin + hlen;
    const ArkLayerQ18* lw = lj->lw;
    int32_t is16 = lw->lora_is_i16s6;
    int32_t l_stack[64];
    int32_t* l_vec = sc ? sc->lora_down : l_stack;
    if (cid == 0) {
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xw, lw->w1_i16, lw->w1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xw, lw->w1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_tanh_q18(l_vec[i]);
        arkm_lora_up_slice_q18(l_vec, lw->w2, lw->w2_i16, lw->w2_sc, is16, lr, dm, j_begin, hlen, lj->wb);
        for (int32_t i = j_begin; i < j_end; ++i) lj->wb[i] += lw->w0[i];
    } else if (cid == 1) {
        if (lj->has_vf) {
            int32_t l_v[64], up_stack[2048];
            int32_t* up_buf = sc ? sc->lora_up : up_stack;
            arkm_dense_matvec_dual_q18(lj->xa, lj->xv, lw->a1, lw->a1_i16, lw->a1_sc, is16, dm, lr, l_vec, l_v);
            for (int i = 0; i < lr; ++i) l_v[i] = arkm_tanh_q18(l_v[i]);
            arkm_lora_up_dual_slice_q18(l_vec, l_v, lw->a2, lw->a2_i16, lw->a2_sc, is16, lr, dm, j_begin, hlen, lj->a_g, up_buf);
            for (int32_t i = j_begin; i < j_end; ++i) {
                lj->a_g[i] = arkm_sigmoid_q18(lw->a0[i] + lj->a_g[i]);
                int32_t vg = arkm_sigmoid_q18(lw->a0[i] + up_buf[i]);
                int32_t dv = arkm_mul_q18(lj->vf_in[i] - lj->v_io[i], arkm_ashr32(vg, 2));
                lj->v_io[i] = arkm_clamp_i32((int64_t)lj->v_io[i] + (int64_t)dv);
            }
        } else {
            if (is16) arkm_dense_matvec_i16s6_q18(lj->xa, lw->a1_i16, lw->a1_sc, dm, lr, l_vec);
            else      arkm_dense_matvec_q18(lj->xa, lw->a1, dm, lr, l_vec);
            arkm_lora_up_slice_q18(l_vec, lw->a2, lw->a2_i16, lw->a2_sc, is16, lr, dm, j_begin, hlen, lj->a_g);
            for (int32_t i = j_begin; i < j_end; ++i) lj->a_g[i] = arkm_sigmoid_q18(lw->a0[i] + lj->a_g[i]);
        }
    } else if (cid == 2) {
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xg, lw->g1_i16, lw->g1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xg, lw->g1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_sigmoid_q18(l_vec[i]);
        arkm_lora_up_slice_q18(l_vec, lw->g2, lw->g2_i16, lw->g2_sc, is16, lr, dm, j_begin, hlen, lj->g_g);
    } else if (cid == 3) {
        if (is16) arkm_dense_matvec_i16s6_q18(lj->xw, lw->dt1_i16, lw->dt1_sc, dm, lr, l_vec);
        else      arkm_dense_matvec_q18(lj->xw, lw->dt1, dm, lr, l_vec);
        for (int i = 0; i < lr; ++i) l_vec[i] = arkm_tanh_q18(l_vec[i]);
        arkm_lora_up_slice_q18(l_vec, lw->dt2, lw->dt2_i16, lw->dt2_sc, is16, lr, dm, j_begin, hlen, lj->dtr);
        for (int32_t i = j_begin; i < j_end; ++i) lj->dtr[i] += lw->dt0[i];
    }
}

typedef struct {
    ArkLora5JobQ18 job[2];
} ArkLoraPairJobQ18;

static void arkm_lora_pair_worker_q18(void* vctx, int32_t item, ArkWorkerScratchV3* sc) {
    const ArkLoraPairJobQ18* pj = (const ArkLoraPairJobQ18*)vctx;
    int32_t side = item >> 2;
    int32_t cid = item & 3;
    arkm_lora5_exec_one(&pj->job[side], 0, cid, sc);
}

#if ARKM_HAS_AVX2
static inline __m256i arkm_avx2_ashr64_18(__m256i x) {
    __m256i neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
    __m256i xr  = _mm256_xor_si256(x, neg);
    return _mm256_xor_si256(_mm256_srli_epi64(xr, 18), neg);
}
static inline __m256i arkm_avx2_clamp_q18_8191(__m256i v) {
    const __m256i hi = _mm256_set1_epi64x(8191LL * ARKM_Q18_ONE);
    const __m256i lo = _mm256_set1_epi64x(-8191LL * ARKM_Q18_ONE);
    __m256i m_hi = _mm256_cmpgt_epi64(v, hi);
    v = _mm256_blendv_epi8(v, hi, m_hi);
    __m256i m_lo = _mm256_cmpgt_epi64(lo, v);
    v = _mm256_blendv_epi8(v, lo, m_lo);
    return v;
}
#endif

static ARKM_FORCEINLINE uint8_t arkm_encode_row_i32_to_i16(const int32_t* src, int32_t N, int16_t* dst) {
    uint32_t max_a = 0u;
    for (int32_t j = 0; j < N; ++j) {
        uint32_t a = arkm_abs_u32(src[j]);
        if (a > max_a) max_a = a;
    }
    uint8_t sh = 0u;
    while (sh < 17u && (max_a >> sh) > 32766u) sh++;
    if (sh == 0u) {
        for (int32_t j = 0; j < N; ++j) dst[j] = (int16_t)src[j];
    } else {
        int64_t bias = 1LL << (sh - 1u);
        for (int32_t j = 0; j < N; ++j) {
            int64_t q = arkm_ashr64((int64_t)src[j] + bias, sh);
            if (q > 32767LL) q = 32767LL;
            else if (q < -32767LL) q = -32767LL;
            dst[j] = (int16_t)q;
        }
    }
    return sh;
}

static void arkm_wkv7_head_worker_q18(void* vctx, int32_t h, ArkWorkerScratchV3* sc) {
    const ArkWkvHeadJobQ18* jb = (const ArkWkvHeadJobQ18*)vctx;
    int32_t N = jb->N, T = jb->T, dm = jb->d_model;
    size_t off_h = (size_t)h * (size_t)N;
    int32_t* S = jb->S_base ? (jb->S_base + (size_t)h * (size_t)N * (size_t)N) : NULL;
    int16_t* S16 = jb->S16_base ? (jb->S16_base + (size_t)h * (size_t)N * (size_t)N) : NULL;
    uint8_t* Srsh = jb->Srsh_base ? (jb->Srsh_base + (size_t)h * (size_t)N) : NULL;
    int32_t* r_shifted = (N <= 256) ? sc->tmp_vec : NULL;

    for (int32_t t = 0; t < T; ++t) {
        size_t off_t = (size_t)t * (size_t)dm + off_h;
        if (jb->lw && N <= 256) {
            const ArkLayerQ18* lw = jb->lw;
            int32_t otr = jb->origin_tr_q18[t];
            int32_t core_n = jb->core_n;
            int32_t kk_tmp[256], og_tmp[256];
            int64_t max_kk = 0LL;
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                size_t gix = off_h + (size_t)c_i;
                int32_t sig_dt = arkm_sigmoid_q18(jb->dtr[off_t + c_i]);
                int32_t dt_q18 = 65536 + (int32_t)(((int64_t)sig_dt * 3LL) >> 1);
                int32_t og_s = lw->origin_gate_sig_owned ? lw->origin_gate_sig_owned[gix] : arkm_sigmoid_q18(lw->origin_gate_vec[gix]);
                og_tmp[c_i] = og_s;
                int32_t inner_adm = (c_i < core_n) ? og_s : (int32_t)ARKM_Q18_ONE;
                int32_t og_sd = lw->origin_gate_sd_owned ? lw->origin_gate_sd_owned[gix] : (int32_t)(91750LL + arkm_ashr64(170394LL * (int64_t)og_s + (1LL << 17), 18));
                int32_t inner_admd = (c_i < core_n) ? og_sd : (int32_t)ARKM_Q18_ONE;
                int32_t adm = otr + arkm_mul_q18((int32_t)ARKM_Q18_ONE - otr, inner_adm);
                int32_t adm_d = otr + arkm_mul_q18((int32_t)ARKM_Q18_ONE - otr, inner_admd);

                int64_t nw_q16 = arkm_ashr64(-(int64_t)jb->wb[off_t + c_i] + 2LL, 2);
                int64_t sp_q16 = (int64_t)arkon_softplus_q16(nw_q16);
                int64_t lam_q24 = arkon_exp_neg_q16_to_q24(sp_q16 + 32768LL);
                int64_t dt_adm_q18 = (int64_t)arkm_mul_q18(dt_q18, adm_d);
                int64_t prod_q16 = arkm_ashr64(lam_q24 * dt_adm_q18 + (1LL << 25), 26);
                int64_t dec_q24 = arkon_exp_neg_q16_to_q24(prod_q16);
                jb->d_all_mut[off_t + c_i] = (int32_t)arkm_ashr64(dec_q24 + 32LL, 6);

                int32_t ka_mod = (int32_t)ARKM_Q18_ONE + arkm_mul_q18(jb->a_g[off_t + c_i] - (int32_t)ARKM_Q18_ONE, lw->k_a[gix]);
                jb->ks_mut[off_t + c_i] = arkm_mul_q18(arkm_mul_q18(jb->k_in[off_t + c_i], ka_mod), adm);

                kk_tmp[c_i] = arkm_mul_q18(jb->k_in[off_t + c_i], lw->k_k[gix]);
                int64_t ak = (kk_tmp[c_i] >= 0) ? (int64_t)kk_tmp[c_i] : -(int64_t)kk_tmp[c_i];
                if (ak > max_kk) max_kk = ak;
            }
            int psh = 2;
            while ((max_kk >> psh) >= (1LL << 22)) psh += 2;
            int64_t kk_sq = 1LL;
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                int64_t ks = arkm_ashr64((int64_t)kk_tmp[c_i], psh);
                kk_sq += ks * ks;
            }
            int64_t inv_kk_q24 = arkon_inv_sqrt_q32_to_q24(kk_sq);
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                int32_t inner_adm = (c_i < core_n) ? og_tmp[c_i] : (int32_t)ARKM_Q18_ONE;
                int32_t adm = otr + arkm_mul_q18((int32_t)ARKM_Q18_ONE - otr, inner_adm);
                int64_t ks = arkm_ashr64((int64_t)kk_tmp[c_i], psh);
                int32_t kkn = arkm_clamp_i32(arkm_ashr64(ks * inv_kk_q24 + (1LL << 21), 22));
                jb->aa_mut[off_t + c_i] = -kkn;
                jb->bb_mut[off_t + c_i] = arkm_mul_q18(arkm_mul_q18(kkn, jb->a_g[off_t + c_i]), adm);
            }
        }
        const int32_t *rh = jb->r + off_t, *ksh = jb->ks + off_t, *vh = jb->v + off_t;
        const int32_t *aah = jb->aa + off_t, *bbh = jb->bb + off_t, *dh = jb->d_all + off_t;
        int32_t* yh = jb->y_out + off_t;

        uint32_t max_r_u = 0u;
        for (int32_t j = 0; j < N; ++j) {
            uint32_t ar = arkm_abs_u32(rh[j]);
            if (ar > max_r_u) max_r_u = ar;
        }
        int r_sh = (max_r_u >= (1u << 22)) ? 4 : 0;
        /* Hoist `r_shifted[j]` outside inner `i` loop (`4096 -> 64` shifts per head!) */
        if (r_shifted) {
            for (int32_t j = 0; j < N; ++j) r_shifted[j] = arkm_ashr32(rh[j], r_sh);
        }
        int y_rsh = 18 - r_sh;

        if (S16 && Srsh && N <= 256) {
            int32_t sn_tmp[256];
            for (int32_t i = 0; i < N; ++i) {
                int16_t* S16i = S16 + (size_t)i * (size_t)N;
                uint8_t sh_old = Srsh[i];
                int64_t sa_raw = 0LL;
                int32_t j = 0;
#if ARKM_HAS_NEON
                int64x2_t sa0 = vdupq_n_s64(0), sa1 = vdupq_n_s64(0);
                for (; j + 8 <= N; j += 8) {
                    int16x8_t w16 = vld1q_s16(S16i + j);
                    int32x4_t lo32 = vmovl_s16(vget_low_s16(w16));
                    int32x4_t hi32 = vmovl_high_s16(w16);
                    int32x4_t a0 = vld1q_s32(aah + j);
                    int32x4_t a1 = vld1q_s32(aah + j + 4);
                    sa0 = vmlal_s32(sa0, vget_low_s32(lo32), vget_low_s32(a0));
                    sa1 = vmlal_high_s32(sa1, lo32, a0);
                    sa0 = vmlal_s32(sa0, vget_low_s32(hi32), vget_low_s32(a1));
                    sa1 = vmlal_high_s32(sa1, hi32, a1);
                }
                sa_raw = vgetq_lane_s64(sa0, 0) + vgetq_lane_s64(sa0, 1)
                       + vgetq_lane_s64(sa1, 0) + vgetq_lane_s64(sa1, 1);
#elif ARKM_HAS_AVX2
                __m256i sa_e = _mm256_setzero_si256(), sa_o = _mm256_setzero_si256();
                for (; j + 8 <= N; j += 8) {
                    __m256i s8 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(S16i + j)));
                    __m256i a8 = _mm256_loadu_si256((const __m256i*)(aah + j));
                    sa_e = _mm256_add_epi64(sa_e, _mm256_mul_epi32(s8, a8));
                    sa_o = _mm256_add_epi64(sa_o, _mm256_mul_epi32(_mm256_srli_epi64(s8, 32), _mm256_srli_epi64(a8, 32)));
                }
                int64_t sat[4];
                _mm256_storeu_si256((__m256i*)sat, _mm256_add_epi64(sa_e, sa_o));
                sa_raw = sat[0] + sat[1] + sat[2] + sat[3];
#endif
                for (; j < N; ++j) sa_raw += (int64_t)S16i[j] * (int64_t)aah[j];
                int64_t sa_acc = (sh_old > 0u) ? (int64_t)((uint64_t)sa_raw << sh_old) : sa_raw;
                int64_t sa_i = arkm_ashr64(sa_acc + (1LL << 17), 18);
                int32_t vi32 = vh[i];
                int64_t vi = (int64_t)vi32;
                uint32_t max_a = 0u;
                j = 0;
                if (sh_old <= 16u && sa_i >= -2147483647LL && sa_i <= 2147483647LL) {
                    int32_t sa32 = (int32_t)sa_i;
#if ARKM_HAS_NEON
                    int32x4_t vsh = vdupq_n_s32((int32_t)sh_old);
                    int32x2_t vsa = vdup_n_s32(sa32);
                    int32x2_t vvi = vdup_n_s32(vi32);
                    const int64x2_t vbias = vdupq_n_s64(1LL << 17);
                    const int64x2_t vhi = vdupq_n_s64(8191LL * ARKM_Q18_ONE);
                    const int64x2_t vlo = vdupq_n_s64(-8191LL * ARKM_Q18_ONE);
                    uint32x4_t vmax_u = vdupq_n_u32(0u);
                    for (; j + 8 <= N; j += 8) {
                        int16x8_t w16 = vld1q_s16(S16i + j);
                        int32x4_t s_lo = vshlq_s32(vmovl_s16(vget_low_s16(w16)), vsh);
                        int32x4_t s_hi = vshlq_s32(vmovl_high_s16(w16), vsh);
                        for (int half = 0; half < 2; ++half) {
                            int32_t jj = j + (half << 2);
                            int32x4_t s4 = half ? s_hi : s_lo;
                            int32x4_t d4 = vld1q_s32(dh + jj);
                            int32x4_t b4 = vld1q_s32(bbh + jj);
                            int32x4_t k4 = vld1q_s32(ksh + jj);
                            int64x2_t p0 = vmull_s32(vget_low_s32(s4), vget_low_s32(d4));
                            p0 = vmlal_s32(p0, vsa, vget_low_s32(b4));
                            p0 = vmlal_s32(p0, vvi, vget_low_s32(k4));
                            p0 = vshrq_n_s64(vaddq_s64(p0, vbias), 18);
                            p0 = vbslq_s64(vcgtq_s64(p0, vhi), vhi, p0);
                            p0 = vbslq_s64(vcgtq_s64(vlo, p0), vlo, p0);
                            int64x2_t p1 = vmull_high_s32(s4, d4);
                            p1 = vmlal_s32(p1, vsa, vget_high_s32(b4));
                            p1 = vmlal_s32(p1, vvi, vget_high_s32(k4));
                            p1 = vshrq_n_s64(vaddq_s64(p1, vbias), 18);
                            p1 = vbslq_s64(vcgtq_s64(p1, vhi), vhi, p1);
                            p1 = vbslq_s64(vcgtq_s64(vlo, p1), vlo, p1);
                            int32x4_t sn4 = vcombine_s32(vmovn_s64(p0), vmovn_s64(p1));
                            vst1q_s32(sn_tmp + jj, sn4);
                            vmax_u = vmaxq_u32(vmax_u, vreinterpretq_u32_s32(vabsq_s32(sn4)));
                        }
                    }
                    max_a = vmaxvq_u32(vmax_u);
#elif ARKM_HAS_AVX2
                    __m128i vsh = _mm_cvtsi32_si128((int32_t)sh_old);
                    __m256i vsa = _mm256_set1_epi32(sa32);
                    __m256i vvi = _mm256_set1_epi32(vi32);
                    const __m256i vbias = _mm256_set1_epi64x(1LL << 17);
                    for (; j + 8 <= N; j += 8) {
                        __m256i s8 = _mm256_sll_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(S16i + j))), vsh);
                        __m256i d8 = _mm256_loadu_si256((const __m256i*)(dh + j));
                        __m256i b8 = _mm256_loadu_si256((const __m256i*)(bbh + j));
                        __m256i k8 = _mm256_loadu_si256((const __m256i*)(ksh + j));
                        __m256i pe = _mm256_add_epi64(
                            _mm256_add_epi64(_mm256_mul_epi32(s8, d8), _mm256_mul_epi32(vsa, b8)),
                            _mm256_add_epi64(_mm256_mul_epi32(vvi, k8), vbias));
                        pe = arkm_avx2_clamp_q18_8191(arkm_avx2_ashr64_18(pe));
                        __m256i po = _mm256_add_epi64(
                            _mm256_add_epi64(
                                _mm256_mul_epi32(_mm256_srli_epi64(s8, 32), _mm256_srli_epi64(d8, 32)),
                                _mm256_mul_epi32(vsa, _mm256_srli_epi64(b8, 32))),
                            _mm256_add_epi64(_mm256_mul_epi32(vvi, _mm256_srli_epi64(k8, 32)), vbias));
                        po = arkm_avx2_clamp_q18_8191(arkm_avx2_ashr64_18(po));
                        __m256i sn_eo = _mm256_or_si256(_mm256_and_si256(pe, _mm256_set1_epi64x(0xFFFFFFFFLL)), _mm256_slli_epi64(po, 32));
                        _mm256_storeu_si256((__m256i*)(sn_tmp + j), sn_eo);
                    }
                    for (int32_t jj = 0; jj < j; ++jj) {
                        uint32_t av = arkm_abs_u32(sn_tmp[jj]);
                        if (av > max_a) max_a = av;
                    }
#else
                    (void)sa32;
#endif
                }
                for (; j < N; ++j) {
                    int64_t sij = (sh_old > 0u) ? (int64_t)((uint64_t)(int64_t)S16i[j] << sh_old) : (int64_t)S16i[j];
                    int64_t sn_raw = sij * (int64_t)dh[j] + sa_i * (int64_t)bbh[j] + vi * (int64_t)ksh[j];
                    int32_t sn = arkm_clamp_q18_8191(arkm_ashr64(sn_raw + (1LL << 17), 18));
                    sn_tmp[j] = sn;
                    uint32_t av = arkm_abs_u32(sn);
                    if (av > max_a) max_a = av;
                }
                uint8_t sh_new = 0u;
                while (sh_new < 17u && (max_a >> sh_new) > 32766u) sh_new++;
                int64_t yt_raw = 0LL;
                int32_t jj = 0;
#if ARKM_HAS_NEON
                if (r_shifted) {
                    int64x2_t yt0 = vdupq_n_s64(0), yt1 = vdupq_n_s64(0);
                    int32x4_t vqmax = vdupq_n_s32(32767);
                    int32x4_t vqmin = vdupq_n_s32(-32767);
                    int32x4_t vqb   = vdupq_n_s32((sh_new > 0u) ? (1 << (sh_new - 1u)) : 0);
                    int32x4_t vnsh  = vdupq_n_s32(-(int32_t)sh_new);
                    for (; jj + 8 <= N; jj += 8) {
                        int32x4_t q0 = vld1q_s32(sn_tmp + jj);
                        int32x4_t q1 = vld1q_s32(sn_tmp + jj + 4);
                        if (sh_new > 0u) {
                            q0 = vshlq_s32(vaddq_s32(q0, vqb), vnsh);
                            q1 = vshlq_s32(vaddq_s32(q1, vqb), vnsh);
                            q0 = vmaxq_s32(vminq_s32(q0, vqmax), vqmin);
                            q1 = vmaxq_s32(vminq_s32(q1, vqmax), vqmin);
                        }
                        vst1q_s16(S16i + jj, vcombine_s16(vmovn_s32(q0), vmovn_s32(q1)));
                        int32x4_t r0 = vld1q_s32(r_shifted + jj);
                        int32x4_t r1 = vld1q_s32(r_shifted + jj + 4);
                        yt0 = vmlal_s32(yt0, vget_low_s32(q0), vget_low_s32(r0));
                        yt1 = vmlal_high_s32(yt1, q0, r0);
                        yt0 = vmlal_s32(yt0, vget_low_s32(q1), vget_low_s32(r1));
                        yt1 = vmlal_high_s32(yt1, q1, r1);
                    }
                    yt_raw = vgetq_lane_s64(yt0, 0) + vgetq_lane_s64(yt0, 1)
                           + vgetq_lane_s64(yt1, 0) + vgetq_lane_s64(yt1, 1);
                }
#elif ARKM_HAS_AVX2
                if (r_shifted) {
                    __m256i yt_e = _mm256_setzero_si256(), yt_o = _mm256_setzero_si256();
                    __m256i vqmax = _mm256_set1_epi32(32767);
                    __m256i vqmin = _mm256_set1_epi32(-32767);
                    __m256i vqb   = _mm256_set1_epi32((sh_new > 0u) ? (1 << (sh_new - 1u)) : 0);
                    __m128i vshc  = _mm_cvtsi32_si128((int32_t)sh_new);
                    for (; jj + 8 <= N; jj += 8) {
                        __m256i q8 = _mm256_loadu_si256((const __m256i*)(sn_tmp + jj));
                        if (sh_new > 0u) {
                            q8 = _mm256_sra_epi32(_mm256_add_epi32(q8, vqb), vshc);
                            q8 = _mm256_max_epi32(_mm256_min_epi32(q8, vqmax), vqmin);
                        }
                        __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(q8, q8), 0xD8);
                        _mm_storeu_si128((__m128i*)(S16i + jj), _mm256_castsi256_si128(pk));
                        __m256i r8 = _mm256_loadu_si256((const __m256i*)(r_shifted + jj));
                        yt_e = _mm256_add_epi64(yt_e, _mm256_mul_epi32(q8, r8));
                        yt_o = _mm256_add_epi64(yt_o, _mm256_mul_epi32(_mm256_srli_epi64(q8, 32), _mm256_srli_epi64(r8, 32)));
                    }
                    int64_t ytt[4];
                    _mm256_storeu_si256((__m256i*)ytt, _mm256_add_epi64(yt_e, yt_o));
                    yt_raw = ytt[0] + ytt[1] + ytt[2] + ytt[3];
                }
#endif
                if (sh_new == 0u) {
                    for (; jj < N; ++jj) {
                        int16_t q16 = (int16_t)sn_tmp[jj];
                        S16i[jj] = q16;
                        int32_t rj = r_shifted ? r_shifted[jj] : arkm_ashr32(rh[jj], r_sh);
                        yt_raw += (int64_t)q16 * (int64_t)rj;
                    }
                } else {
                    int64_t qbias = 1LL << (sh_new - 1u);
                    for (; jj < N; ++jj) {
                        int64_t q = arkm_ashr64((int64_t)sn_tmp[jj] + qbias, sh_new);
                        if (q > 32767LL) q = 32767LL;
                        else if (q < -32767LL) q = -32767LL;
                        int16_t q16 = (int16_t)q;
                        S16i[jj] = q16;
                        int32_t rj = r_shifted ? r_shifted[jj] : arkm_ashr32(rh[jj], r_sh);
                        yt_raw += (int64_t)q16 * (int64_t)rj;
                    }
                }
                Srsh[i] = sh_new;
                int64_t yt_acc = (sh_new > 0u) ? (int64_t)((uint64_t)yt_raw << sh_new) : yt_raw;
                yh[i] = arkm_clamp_q18_8191(arkm_ashr64(yt_acc + (1LL << (y_rsh - 1)), y_rsh));
            }
            continue;
        }

        for (int32_t i = 0; i < N; ++i) {
            int32_t* Si = S + (size_t)i * (size_t)N;
            int64_t sa_acc = 0LL;
            int32_t j = 0;
#if ARKM_HAS_NEON
            int64x2_t sa0 = vdupq_n_s64(0), sa1 = vdupq_n_s64(0);
            for (; j + 4 <= N; j += 4) {
                int32x4_t s4 = vld1q_s32(Si + j);
                int32x4_t a4 = vld1q_s32(aah + j);
                sa0 = vmlal_s32(sa0, vget_low_s32(s4), vget_low_s32(a4));
                sa1 = vmlal_high_s32(sa1, s4, a4);
            }
            sa_acc = vgetq_lane_s64(sa0, 0) + vgetq_lane_s64(sa0, 1)
                   + vgetq_lane_s64(sa1, 0) + vgetq_lane_s64(sa1, 1);
#elif ARKM_HAS_AVX2
            __m256i sa_e = _mm256_setzero_si256(), sa_o = _mm256_setzero_si256();
            for (; j + 8 <= N; j += 8) {
                __m256i s8 = _mm256_loadu_si256((const __m256i*)(Si + j));
                __m256i a8 = _mm256_loadu_si256((const __m256i*)(aah + j));
                sa_e = _mm256_add_epi64(sa_e, _mm256_mul_epi32(s8, a8));
                sa_o = _mm256_add_epi64(sa_o, _mm256_mul_epi32(_mm256_srli_epi64(s8, 32), _mm256_srli_epi64(a8, 32)));
            }
            int64_t sat[4];
            _mm256_storeu_si256((__m256i*)sat, _mm256_add_epi64(sa_e, sa_o));
            sa_acc = sat[0] + sat[1] + sat[2] + sat[3];
#endif
            for (; j < N; ++j) {
                sa_acc += (int64_t)Si[j] * (int64_t)aah[j];
            }
            int64_t sa_i = arkm_ashr64(sa_acc + (1LL << 17), 18);
            int32_t vi32 = vh[i];
            int64_t vi = (int64_t)vi32;
            int64_t yt_acc = 0LL;
            j = 0;

            if (sa_i >= -2147483647LL && sa_i <= 2147483647LL && r_shifted) {
                int32_t sa32 = (int32_t)sa_i;
#if ARKM_HAS_NEON
                int32x2_t vsa = vdup_n_s32(sa32);
                int32x2_t vvi = vdup_n_s32(vi32);
                const int64x2_t vbias = vdupq_n_s64(1LL << 17);
                const int64x2_t vhi = vdupq_n_s64(8191LL * ARKM_Q18_ONE);
                const int64x2_t vlo = vdupq_n_s64(-8191LL * ARKM_Q18_ONE);
                int64x2_t yt0 = vdupq_n_s64(0), yt1 = vdupq_n_s64(0);
                for (; j + 4 <= N; j += 4) {
                    int32x4_t s4 = vld1q_s32(Si + j);
                    int32x4_t d4 = vld1q_s32(dh + j);
                    int32x4_t b4 = vld1q_s32(bbh + j);
                    int32x4_t k4 = vld1q_s32(ksh + j);
                    int32x4_t r4 = vld1q_s32(r_shifted + j);

                    int64x2_t p0 = vmull_s32(vget_low_s32(s4), vget_low_s32(d4));
                    p0 = vmlal_s32(p0, vsa, vget_low_s32(b4));
                    p0 = vmlal_s32(p0, vvi, vget_low_s32(k4));
                    p0 = vshrq_n_s64(vaddq_s64(p0, vbias), 18);
                    p0 = vbslq_s64(vcgtq_s64(p0, vhi), vhi, p0);
                    p0 = vbslq_s64(vcgtq_s64(vlo, p0), vlo, p0);

                    int64x2_t p1 = vmull_high_s32(s4, d4);
                    p1 = vmlal_s32(p1, vsa, vget_high_s32(b4));
                    p1 = vmlal_s32(p1, vvi, vget_high_s32(k4));
                    p1 = vshrq_n_s64(vaddq_s64(p1, vbias), 18);
                    p1 = vbslq_s64(vcgtq_s64(p1, vhi), vhi, p1);
                    p1 = vbslq_s64(vcgtq_s64(vlo, p1), vlo, p1);

                    int32x4_t sn4 = vcombine_s32(vmovn_s64(p0), vmovn_s64(p1));
                    vst1q_s32(Si + j, sn4);
                    yt0 = vmlal_s32(yt0, vget_low_s32(sn4), vget_low_s32(r4));
                    yt1 = vmlal_high_s32(yt1, sn4, r4);
                }
                yt_acc = vgetq_lane_s64(yt0, 0) + vgetq_lane_s64(yt0, 1)
                       + vgetq_lane_s64(yt1, 0) + vgetq_lane_s64(yt1, 1);
#elif ARKM_HAS_AVX2
                __m256i vsa = _mm256_set1_epi32(sa32);
                __m256i vvi = _mm256_set1_epi32(vi32);
                const __m256i vbias = _mm256_set1_epi64x(1LL << 17);
                const __m256i shf_mask = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
                __m256i yt_e = _mm256_setzero_si256(), yt_o = _mm256_setzero_si256();
                for (; j + 8 <= N; j += 8) {
                    __m256i s8 = _mm256_loadu_si256((const __m256i*)(Si + j));
                    __m256i d8 = _mm256_loadu_si256((const __m256i*)(dh + j));
                    __m256i b8 = _mm256_loadu_si256((const __m256i*)(bbh + j));
                    __m256i k8 = _mm256_loadu_si256((const __m256i*)(ksh + j));
                    __m256i r8 = _mm256_loadu_si256((const __m256i*)(r_shifted + j));

                    __m256i pe = _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epi32(s8, d8), _mm256_mul_epi32(vsa, b8)),
                        _mm256_add_epi64(_mm256_mul_epi32(vvi, k8), vbias));
                    pe = arkm_avx2_clamp_q18_8191(arkm_avx2_ashr64_18(pe));

                    __m256i po = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epi32(_mm256_srli_epi64(s8, 32), _mm256_srli_epi64(d8, 32)),
                            _mm256_mul_epi32(vsa, _mm256_srli_epi64(b8, 32))),
                        _mm256_add_epi64(_mm256_mul_epi32(vvi, _mm256_srli_epi64(k8, 32)), vbias));
                    po = arkm_avx2_clamp_q18_8191(arkm_avx2_ashr64_18(po));

                    /* Interleave even/odd int32 lanes back to `[0..7]` */
                    __m256i sn_eo = _mm256_or_si256(
                        _mm256_and_si256(pe, _mm256_set1_epi64x(0xFFFFFFFFLL)),
                        _mm256_slli_epi64(po, 32));
                    (void)shf_mask;
                    _mm256_storeu_si256((__m256i*)(Si + j), sn_eo);

                    yt_e = _mm256_add_epi64(yt_e, _mm256_mul_epi32(pe, r8));
                    yt_o = _mm256_add_epi64(yt_o, _mm256_mul_epi32(po, _mm256_srli_epi64(r8, 32)));
                }
                int64_t ytt[4];
                _mm256_storeu_si256((__m256i*)ytt, _mm256_add_epi64(yt_e, yt_o));
                yt_acc = ytt[0] + ytt[1] + ytt[2] + ytt[3];
#else
                (void)sa32;
#endif
            }
            for (; j < N; ++j) {
                int64_t sn_raw = (int64_t)Si[j] * (int64_t)dh[j]
                               + sa_i * (int64_t)bbh[j]
                               + vi * (int64_t)ksh[j];
                int32_t sn = arkm_clamp_q18_8191(arkm_ashr64(sn_raw + (1LL << 17), 18));
                Si[j] = sn;
                int32_t rj = r_shifted ? r_shifted[j] : arkm_ashr32(rh[j], r_sh);
                yt_acc += (int64_t)sn * (int64_t)rj;
            }
            yh[i] = arkm_clamp_q18_8191(arkm_ashr64(yt_acc + (1LL << (y_rsh - 1)), y_rsh));
        }
    }
}

/* `arkond v3.14`: Fused Bilateral `L+R` `WKV-7` Worker (`40` heads @ L0..L4 = exact `5`/core on `8T`, `0` bits diff!) */
typedef struct {
    ArkWkvHeadJobQ18 job[2];
    int32_t H_L;
} ArkWkvPairJobQ18;

static void arkm_wkv7_pair_worker_q18(void* vctx, int32_t gh, ArkWorkerScratchV3* sc) {
    ArkWkvPairJobQ18* pj = (ArkWkvPairJobQ18*)vctx;
    if (gh < pj->H_L) {
        arkm_wkv7_head_worker_q18(&pj->job[0], gh, sc);
    } else {
        arkm_wkv7_head_worker_q18(&pj->job[1], gh - pj->H_L, sc);
    }
}

/* ============================================================================
 * `arkond v3.3` Runtime-Detected Hardware `SDOT split-int16` `LM Head`
 * Exact zero-loss decomposition for `x in [-16384, +16384]`:
 *   x_lo = (int8_t)(x & 0xFF); x_hi = (int8_t)((x - x_lo) >> 8);
 *   dot(e_i8, x_i16) == (dot(e_i8, x_hi_i8) << 8) + dot(e_i8, x_lo_i8)  (0 bits diff!)
 * NOTE: Strictly for `LM Head` ONLY — never enters `0-MUL` power kernels!
 * ============================================================================ */

ARKM_API int32_t arkon_q18_has_sdot_dotprod(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    int has = 0;
#if defined(_WIN32) && defined(_M_ARM64)
  #ifdef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
    has = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) ? 1 : 0;
  #else
    has = IsProcessorFeaturePresent(43) ? 1 : 0; /* PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE */
  #endif
#elif defined(__linux__) && defined(__aarch64__)
    unsigned long hwc = getauxval(16); /* AT_HWCAP */
    has = ((hwc & (1UL << 20)) != 0UL) ? 1 : 0; /* HWCAP_ASIMDDP */
#endif
    cached = has;
    return has;
}

static inline void arkm_split_i16_to_i8_pair(const int16_t* src, int32_t dm, int8_t* out_lo, int8_t* out_hi) {
    for (int32_t i = 0; i < dm; ++i) {
        int32_t xi = (int32_t)src[i];
        if (xi > 16384) xi = 16384;
        else if (xi < -16384) xi = -16384;
        int8_t lo = (int8_t)(xi & 0xFF);
        out_lo[i] = lo;
        out_hi[i] = (int8_t)((xi - (int32_t)lo) >> 8);
    }
}

#if ARKM_HAS_NEON && ((defined(_MSC_VER) && defined(_M_ARM64)) || (defined(__aarch64__) && defined(__GNUC__)))
#define ARKM_CAN_BUILD_SDOT 1
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target("arch=armv8.2-a+dotprod")))
#elif defined(__aarch64__) && defined(__clang__)
__attribute__((target("dotprod")))
#endif
static ARKM_NOINLINE int64_t arkm_dot_i8_split_i16_sdot(
    const int8_t* e, const int8_t* x_lo, const int8_t* x_hi, int32_t dm
) {
    int32x4_t acc_lo = vdupq_n_s32(0);
    int32x4_t acc_hi = vdupq_n_s32(0);
    int32_t i = 0;
    for (; i + 16 <= dm; i += 16) {
        int8x16_t ve = vld1q_s8(e + i);
        int8x16_t vl = vld1q_s8(x_lo + i);
        int8x16_t vh = vld1q_s8(x_hi + i);
        acc_lo = vdotq_s32(acc_lo, ve, vl);
        acc_hi = vdotq_s32(acc_hi, ve, vh);
    }
    int64_t sum = ((int64_t)vaddlvq_s32(acc_hi) * 256LL) + (int64_t)vaddlvq_s32(acc_lo);
    for (; i < dm; ++i) {
        int64_t xi = ((int64_t)x_hi[i] * 256LL) + (int64_t)x_lo[i];
        sum += (int64_t)e[i] * xi;
    }
    return sum;
}
#else
#define ARKM_CAN_BUILD_SDOT 0
#endif

#if ARKM_CAN_BUILD_SDOT
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target("arch=armv8.2-a+dotprod")))
#elif defined(__aarch64__) && defined(__clang__)
__attribute__((target("dotprod")))
#endif
static ARKM_NOINLINE void arkm_dot4_i8_split_i16_sdot(
    const int8_t* e0, const int8_t* e1, const int8_t* e2, const int8_t* e3,
    const int8_t* x_lo, const int8_t* x_hi, int32_t dm, int64_t out4[4]
) {
    int32x4_t al0 = vdupq_n_s32(0), ah0 = vdupq_n_s32(0);
    int32x4_t al1 = vdupq_n_s32(0), ah1 = vdupq_n_s32(0);
    int32x4_t al2 = vdupq_n_s32(0), ah2 = vdupq_n_s32(0);
    int32x4_t al3 = vdupq_n_s32(0), ah3 = vdupq_n_s32(0);
    int32_t i = 0;
    for (; i + 16 <= dm; i += 16) {
        int8x16_t vl = vld1q_s8(x_lo + i);
        int8x16_t vh = vld1q_s8(x_hi + i);
        int8x16_t w0 = vld1q_s8(e0 + i);
        int8x16_t w1 = vld1q_s8(e1 + i);
        int8x16_t w2 = vld1q_s8(e2 + i);
        int8x16_t w3 = vld1q_s8(e3 + i);
        al0 = vdotq_s32(al0, w0, vl); ah0 = vdotq_s32(ah0, w0, vh);
        al1 = vdotq_s32(al1, w1, vl); ah1 = vdotq_s32(ah1, w1, vh);
        al2 = vdotq_s32(al2, w2, vl); ah2 = vdotq_s32(ah2, w2, vh);
        al3 = vdotq_s32(al3, w3, vl); ah3 = vdotq_s32(ah3, w3, vh);
    }
    out4[0] = ((int64_t)vaddlvq_s32(ah0) * 256LL) + (int64_t)vaddlvq_s32(al0);
    out4[1] = ((int64_t)vaddlvq_s32(ah1) * 256LL) + (int64_t)vaddlvq_s32(al1);
    out4[2] = ((int64_t)vaddlvq_s32(ah2) * 256LL) + (int64_t)vaddlvq_s32(al2);
    out4[3] = ((int64_t)vaddlvq_s32(ah3) * 256LL) + (int64_t)vaddlvq_s32(al3);
    for (; i < dm; ++i) {
        int64_t xi = ((int64_t)x_hi[i] * 256LL) + (int64_t)x_lo[i];
        out4[0] += (int64_t)e0[i] * xi;
        out4[1] += (int64_t)e1[i] * xi;
        out4[2] += (int64_t)e2[i] * xi;
        out4[3] += (int64_t)e3[i] * xi;
    }
}

#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target("arch=armv8.2-a+dotprod")))
#elif defined(__aarch64__) && defined(__clang__)
__attribute__((target("dotprod")))
#endif
static ARKM_NOINLINE void arkm_dot_i8_split_i16_batch4_sdot(
    const int8_t* e, const int8_t* x_lo_base, const int8_t* x_hi_base,
    int32_t stride, int32_t kc, int32_t dm, int64_t out4[4]
) {
    int32x4_t al[4], ah[4];
    for (int32_t kk = 0; kk < kc; ++kk) { al[kk] = vdupq_n_s32(0); ah[kk] = vdupq_n_s32(0); }
    int32_t i = 0;
    for (; i + 16 <= dm; i += 16) {
        int8x16_t ve = vld1q_s8(e + i);
        for (int32_t kk = 0; kk < kc; ++kk) {
            size_t ok = (size_t)kk * (size_t)stride + (size_t)i;
            al[kk] = vdotq_s32(al[kk], ve, vld1q_s8(x_lo_base + ok));
            ah[kk] = vdotq_s32(ah[kk], ve, vld1q_s8(x_hi_base + ok));
        }
    }
    for (int32_t kk = 0; kk < kc; ++kk) {
        out4[kk] = ((int64_t)vaddlvq_s32(ah[kk]) * 256LL) + (int64_t)vaddlvq_s32(al[kk]);
    }
    for (; i < dm; ++i) {
        int64_t ev = (int64_t)e[i];
        for (int32_t kk = 0; kk < kc; ++kk) {
            size_t ok = (size_t)kk * (size_t)stride + (size_t)i;
            out4[kk] += ev * (((int64_t)x_hi_base[ok] * 256LL) + (int64_t)x_lo_base[ok]);
        }
    }
}
#endif

static inline int64_t arkm_dot_i8_i16_single(
    const int8_t* e, const int16_t* x16, const int8_t* x_lo, const int8_t* x_hi, int32_t use_sdot, int32_t dm
) {
#if ARKM_CAN_BUILD_SDOT
    if (use_sdot && x_lo && x_hi) return arkm_dot_i8_split_i16_sdot(e, x_lo, x_hi, dm);
#else
    (void)x_lo; (void)x_hi; (void)use_sdot;
#endif
    int64_t s = 0LL;
#if ARKM_HAS_NEON
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int32_t i = 0;
    for (; i + 8 <= dm; i += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(e + i));
        int16x8_t xv  = vld1q_s16(x16 + i);
        a0 = vmlal_s16(a0, vget_low_s16(w16), vget_low_s16(xv));
        a1 = vmlal_high_s16(a1, w16, xv);
    }
    s = vaddlvq_s32(a0) + vaddlvq_s32(a1);
    for (; i < dm; ++i) s += (int64_t)e[i] * (int64_t)x16[i];
#elif ARKM_HAS_AVX2
    __m256i acc = _mm256_setzero_si256();
    int32_t i = 0;
    for (; i + 16 <= dm; i += 16) {
        __m256i w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(e + i)));
        __m256i xv  = _mm256_loadu_si256((const __m256i*)(x16 + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, xv));
    }
    int64_t t[4];
    _mm256_storeu_si256((__m256i*)t, _mm256_add_epi64(
        _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc)),
        _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc, 1))));
    s = t[0] + t[1] + t[2] + t[3];
    for (; i < dm; ++i) s += (int64_t)e[i] * (int64_t)x16[i];
#else
    for (int32_t i = 0; i < dm; ++i) s += (int64_t)e[i] * (int64_t)x16[i];
#endif
    return s;
}

static uint64_t arkm_isqrt_ceil_u64(uint64_t x) {
    uint64_t r = 0ULL, b = 1ULL << 62;
    uint64_t rem = x;
    while (b > rem) b >>= 2;
    while (b != 0ULL) {
        if (rem >= r + b) { rem -= r + b; r = (r >> 1) + b; }
        else r >>= 1;
        b >>= 2;
    }
    return (r * r < x) ? (r + 1ULL) : r;
}

typedef struct {
    const int8_t *emb_L_i8, *emb_R_i8;
    const int32_t *sc_L_q18, *sc_R_q18;
    const int16_t *xL_i16, *xR_i16;
    const int8_t *xL_lo, *xL_hi, *xR_lo, *xR_hi;
    int32_t use_sdot;
    int32_t inv_xL_q18, inv_xR_q18;
    int32_t d_model, vocab_size;
    int32_t *out_L_q18, *out_R_q18;
    const int8_t *i4_L_pack, *i4_R_pack;
    const uint8_t *i4_L_qstep, *i4_R_qstep;
} ArkLmHeadJobQ18;

/* `arkond v3.26` (`Stage P3`): Exact `Q14.18` Token Embedding Lookup supporting both `emb_i8` and Block-32 `INT4` `emb_i4_g32` (`0` FP!) */
static inline void arkm_lookup_emb_q18(const ArkHemiQ18* h, int32_t tid, int32_t dm, int32_t* out_e_q18) {
    int32_t sc = h->emb_scale_q18[tid];
    if (h->emb_i4_pack && h->emb_g32_qstep) {
        int32_t n_blk = dm >> 5;
        const uint8_t* pk = (const uint8_t*)h->emb_i4_pack + (size_t)tid * (size_t)(dm >> 1);
        const uint8_t* qs = h->emb_g32_qstep + (size_t)tid * (size_t)n_blk;
        for (int32_t b = 0; b < n_blk; ++b) {
            int32_t qg_sc = (int32_t)qs[b] * sc;
            const uint8_t* bp = pk + ((size_t)b << 4);
            int32_t* dst = out_e_q18 + ((size_t)b << 5);
            for (int k = 0; k < 16; ++k) {
                uint8_t ub = bp[k];
                int32_t lo = (int32_t)((ub & 0x0Fu) ^ 0x08u) - 8;
                int32_t hi = (int32_t)((ub >> 4) ^ 0x08u) - 8;
                dst[k * 2]     = lo * qg_sc;
                dst[k * 2 + 1] = hi * qg_sc;
            }
        }
        return;
    }
    const int8_t* r = h->emb_i8 + (size_t)tid * (size_t)dm;
    for (int32_t i = 0; i < dm; ++i) out_e_q18[i] = (int32_t)r[i] * sc;
}

#if ARKM_HAS_NEON
static inline int32_t arkm_dot32_i4pack_x16_neon(
    const int8_t* bp,
    int16x8_t x0, int16x4_t x0l,
    int16x8_t x1, int16x4_t x1l,
    int16x8_t x2, int16x4_t x2l,
    int16x8_t x3, int16x4_t x3l
) {
    int8x16_t raw = vld1q_s8(bp);
    int8x16_t lo4 = vshrq_n_s8(vshlq_n_s8(raw, 4), 4);
    int8x16_t hi4 = vshrq_n_s8(raw, 4);
    int8x16x2_t iz = vzipq_s8(lo4, hi4);
    int16x8_t w0 = vmovl_s8(vget_low_s8(iz.val[0])), w1 = vmovl_s8(vget_high_s8(iz.val[0]));
    int16x8_t w2 = vmovl_s8(vget_low_s8(iz.val[1])), w3 = vmovl_s8(vget_high_s8(iz.val[1]));
    int32x4_t acc = vmull_s16(vget_low_s16(w0), x0l);
    acc = vmlal_high_s16(acc, w0, x0);
    acc = vmlal_s16(acc, vget_low_s16(w1), x1l);
    acc = vmlal_high_s16(acc, w1, x1);
    acc = vmlal_s16(acc, vget_low_s16(w2), x2l);
    acc = vmlal_high_s16(acc, w2, x2);
    acc = vmlal_s16(acc, vget_low_s16(w3), x3l);
    acc = vmlal_high_s16(acc, w3, x3);
    return vaddvq_s32(acc);
}
#elif ARKM_HAS_AVX2
static inline int32_t arkm_dot32_i4pack_x16_avx2(const int8_t* bp, __m256i xv0, __m256i xv1) {
    __m128i raw = _mm_loadu_si128((const __m128i*)bp);
    __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i m08 = _mm_set1_epi8(0x08);
    __m128i lo_b = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(raw, m0f), m08), m08);
    __m128i hi_b = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m08), m08);
    __m256i w0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo_b, hi_b));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(lo_b, hi_b));
    __m256i acc = _mm256_add_epi32(_mm256_madd_epi16(w0, xv0), _mm256_madd_epi16(w1, xv1));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    return _mm_cvtsi128_si32(s128);
}
#elif ARKM_HAS_RVV10
/* `VLEN`-agnostic (`VLEN >= 128`) `RVV 1.0` `INT4 g32` LM-head dot product via strided `vlse16.v` (0 interleave!).
 * Note: LM-head helper (like `NEON`/`AVX2` twins), intentionally outside `0-MUL` allowlist. */
static inline int32_t arkm_dot32_i4pack_x16_rvv10(const int8_t* bp, const int16_t* xp) {
    int64_t res = 0;
    const int64_t st4 = 4;
    const int16_t* xo = xp + 1;
    __asm__ __volatile__(
        ".option push\n\t"
        ".option arch, +v\n\t"
        "vsetivli  zero, 16, e8, m1, ta, ma\n\t"
        "vle8.v    v0, (%[bp])\n\t"
        "vsll.vi   v2, v0, 4\n\t"
        "vsra.vi   v2, v2, 4\n\t"
        "vsra.vi   v3, v0, 4\n\t"
        "vsetivli  zero, 16, e16, m2, ta, ma\n\t"
        "vsext.vf2 v4, v2\n\t"
        "vsext.vf2 v6, v3\n\t"
        "vlse16.v  v8, (%[xe]), %[st]\n\t"
        "vlse16.v  v10, (%[xo]), %[st]\n\t"
        "vwmul.vv  v12, v4, v8\n\t"
        "vwmacc.vv v12, v6, v10\n\t"
        "vsetivli  zero, 16, e32, m4, ta, ma\n\t"
        "vmv.v.i   v16, 0\n\t"
        "vredsum.vs v16, v12, v16\n\t"
        "vmv.x.s   %[res], v16\n\t"
        ".option pop\n\t"
        : [res] "=&r"(res)
        : [bp] "r"(bp),
          [xe] "r"(xp),
          [xo] "r"(xo),
          [st] "r"(st4)
        : "memory"
    );
    return (int32_t)res;
}
#endif

static inline int32_t arkm_dot32_i4pack_x16_scalar(const int8_t* bp, const int16_t* xp) {
    int32_t bsum = 0;
    for (int k = 0; k < 16; ++k) {
        uint8_t ub = (uint8_t)bp[k];
        int32_t lo = (int32_t)((ub & 0x0Fu) ^ 0x08u) - 8;
        int32_t hi = (int32_t)((ub >> 4) ^ 0x08u) - 8;
        bsum += lo * (int32_t)xp[k * 2] + hi * (int32_t)xp[k * 2 + 1];
    }
    return bsum;
}

/* `arkond v4.0` (`P0`): Reverted `eo_sdot` (0.85-0.97x regression on Oryon) back to `v1.0.58`
 * `4-row` unrolled `arkm_dot32_i4pack_x16_{neon,avx2,scalar}` + explicit `(dm & 31) == 0` guard. */
static void arkm_lm_head_i4_g32_single_hemi_tile256(
    const int8_t* i4_pack, const uint8_t* g32_qstep, const int32_t* sc_q18,
    const int16_t* x16, int32_t inv_x, int32_t dm, int32_t v0, int32_t v1, int32_t* out_q18,
    int32_t force_scalar
) {
    if (dm <= 0 || (dm & 31) != 0) return;
    int32_t n_blk = dm >> 5;
    size_t row_pk = (size_t)(dm >> 1);
    int32_t v = v0;
    for (; v + 4 <= v1; v += 4) {
        const int8_t* p0 = i4_pack + (size_t)(v + 0) * row_pk;
        const int8_t* p1 = p0 + row_pk;
        const int8_t* p2 = p1 + row_pk;
        const int8_t* p3 = p2 + row_pk;
        const uint8_t* q0 = g32_qstep + (size_t)(v + 0) * (size_t)n_blk;
        const uint8_t* q1 = q0 + (size_t)n_blk;
        const uint8_t* q2 = q1 + (size_t)n_blk;
        const uint8_t* q3 = q2 + (size_t)n_blk;
        int64_t s4[4] = {0LL, 0LL, 0LL, 0LL};
        if (!force_scalar) {
#if ARKM_HAS_NEON
            for (int32_t b = 0; b < n_blk; ++b) {
                const int16_t* xp = x16 + ((size_t)b << 5);
                int16x8_t x0 = vld1q_s16(xp + 0), x1 = vld1q_s16(xp + 8);
                int16x8_t x2 = vld1q_s16(xp + 16), x3 = vld1q_s16(xp + 24);
                int16x4_t x0l = vget_low_s16(x0), x1l = vget_low_s16(x1);
                int16x4_t x2l = vget_low_s16(x2), x3l = vget_low_s16(x3);
                size_t boff = (size_t)b << 4;
                s4[0] += (int64_t)arkm_dot32_i4pack_x16_neon(p0 + boff, x0, x0l, x1, x1l, x2, x2l, x3, x3l) * (int64_t)q0[b];
                s4[1] += (int64_t)arkm_dot32_i4pack_x16_neon(p1 + boff, x0, x0l, x1, x1l, x2, x2l, x3, x3l) * (int64_t)q1[b];
                s4[2] += (int64_t)arkm_dot32_i4pack_x16_neon(p2 + boff, x0, x0l, x1, x1l, x2, x2l, x3, x3l) * (int64_t)q2[b];
                s4[3] += (int64_t)arkm_dot32_i4pack_x16_neon(p3 + boff, x0, x0l, x1, x1l, x2, x2l, x3, x3l) * (int64_t)q3[b];
            }
#elif ARKM_HAS_AVX2
            for (int32_t b = 0; b < n_blk; ++b) {
                const int16_t* xp = x16 + ((size_t)b << 5);
                __m256i xv0 = _mm256_loadu_si256((const __m256i*)(xp + 0));
                __m256i xv1 = _mm256_loadu_si256((const __m256i*)(xp + 16));
                size_t boff = (size_t)b << 4;
                s4[0] += (int64_t)arkm_dot32_i4pack_x16_avx2(p0 + boff, xv0, xv1) * (int64_t)q0[b];
                s4[1] += (int64_t)arkm_dot32_i4pack_x16_avx2(p1 + boff, xv0, xv1) * (int64_t)q1[b];
                s4[2] += (int64_t)arkm_dot32_i4pack_x16_avx2(p2 + boff, xv0, xv1) * (int64_t)q2[b];
                s4[3] += (int64_t)arkm_dot32_i4pack_x16_avx2(p3 + boff, xv0, xv1) * (int64_t)q3[b];
            }
#elif ARKM_HAS_RVV10
            if (arkon_q18_has_rvv10()) {
                for (int32_t b = 0; b < n_blk; ++b) {
                    const int16_t* xp = x16 + ((size_t)b << 5);
                    size_t boff = (size_t)b << 4;
                    s4[0] += (int64_t)arkm_dot32_i4pack_x16_rvv10(p0 + boff, xp) * (int64_t)q0[b];
                    s4[1] += (int64_t)arkm_dot32_i4pack_x16_rvv10(p1 + boff, xp) * (int64_t)q1[b];
                    s4[2] += (int64_t)arkm_dot32_i4pack_x16_rvv10(p2 + boff, xp) * (int64_t)q2[b];
                    s4[3] += (int64_t)arkm_dot32_i4pack_x16_rvv10(p3 + boff, xp) * (int64_t)q3[b];
                }
            } else {
                for (int32_t b = 0; b < n_blk; ++b) {
                    const int16_t* xp = x16 + ((size_t)b << 5);
                    size_t boff = (size_t)b << 4;
                    s4[0] += (int64_t)arkm_dot32_i4pack_x16_scalar(p0 + boff, xp) * (int64_t)q0[b];
                    s4[1] += (int64_t)arkm_dot32_i4pack_x16_scalar(p1 + boff, xp) * (int64_t)q1[b];
                    s4[2] += (int64_t)arkm_dot32_i4pack_x16_scalar(p2 + boff, xp) * (int64_t)q2[b];
                    s4[3] += (int64_t)arkm_dot32_i4pack_x16_scalar(p3 + boff, xp) * (int64_t)q3[b];
                }
            }
#else
            for (int32_t b = 0; b < n_blk; ++b) {
                const int16_t* xp = x16 + ((size_t)b << 5);
                size_t boff = (size_t)b << 4;
                s4[0] += (int64_t)arkm_dot32_i4pack_x16_scalar(p0 + boff, xp) * (int64_t)q0[b];
                s4[1] += (int64_t)arkm_dot32_i4pack_x16_scalar(p1 + boff, xp) * (int64_t)q1[b];
                s4[2] += (int64_t)arkm_dot32_i4pack_x16_scalar(p2 + boff, xp) * (int64_t)q2[b];
                s4[3] += (int64_t)arkm_dot32_i4pack_x16_scalar(p3 + boff, xp) * (int64_t)q3[b];
            }
#endif
        } else {
            for (int32_t b = 0; b < n_blk; ++b) {
                const int16_t* xp = x16 + ((size_t)b << 5);
                size_t boff = (size_t)b << 4;
                s4[0] += (int64_t)arkm_dot32_i4pack_x16_scalar(p0 + boff, xp) * (int64_t)q0[b];
                s4[1] += (int64_t)arkm_dot32_i4pack_x16_scalar(p1 + boff, xp) * (int64_t)q1[b];
                s4[2] += (int64_t)arkm_dot32_i4pack_x16_scalar(p2 + boff, xp) * (int64_t)q2[b];
                s4[3] += (int64_t)arkm_dot32_i4pack_x16_scalar(p3 + boff, xp) * (int64_t)q3[b];
            }
        }
        for (int r = 0; r < 4; ++r) {
            int64_t p = arkm_ashr64(s4[r] * (int64_t)sc_q18[v + r] + (1LL << 13), 14);
            out_q18[v + r] = arkm_clamp_i32(arkm_ashr64(p * (int64_t)inv_x + (1LL << 17), 18));
        }
    }
    for (; v < v1; ++v) {
        const int8_t* pv = i4_pack + (size_t)v * row_pk;
        const uint8_t* qv = g32_qstep + (size_t)v * (size_t)n_blk;
        int64_t s = 0LL;
        for (int32_t b = 0; b < n_blk; ++b) {
            s += (int64_t)arkm_dot32_i4pack_x16_scalar(pv + ((size_t)b << 4), x16 + ((size_t)b << 5)) * (int64_t)qv[b];
        }
        int64_t p = arkm_ashr64(s * (int64_t)sc_q18[v] + (1LL << 13), 14);
        out_q18[v] = arkm_clamp_i32(arkm_ashr64(p * (int64_t)inv_x + (1LL << 17), 18));
    }
}

static void arkm_lm_head_single_hemi_tile256(
    const int8_t* emb_i8, const int32_t* sc_q18,
    const int16_t* x16, const int8_t* x_lo, const int8_t* x_hi,
    int32_t use_sdot, int32_t inv_x, int32_t dm, int32_t v0, int32_t v1, int32_t* out_q18
) {
    int32_t v = v0;
    /* `arkond v3.14`: `4-row` unrolled `LM Head` loads `x_lo/x_hi` (`x16`) ONCE per 4 vocab rows (`0` bits diff!) */
    for (; v + 4 <= v1; v += 4) {
        const int8_t* e0 = emb_i8 + (size_t)(v + 0) * (size_t)dm;
        const int8_t* e1 = e0 + (size_t)dm;
        const int8_t* e2 = e1 + (size_t)dm;
        const int8_t* e3 = e2 + (size_t)dm;
        int64_t s4[4] = {0, 0, 0, 0};
#if ARKM_CAN_BUILD_SDOT
        if (use_sdot && x_lo && x_hi) {
            arkm_dot4_i8_split_i16_sdot(e0, e1, e2, e3, x_lo, x_hi, dm, s4);
        } else
#endif
        {
#if ARKM_HAS_NEON
            int32x4_t a0l=vdupq_n_s32(0), a0h=vdupq_n_s32(0), a1l=vdupq_n_s32(0), a1h=vdupq_n_s32(0);
            int32x4_t a2l=vdupq_n_s32(0), a2h=vdupq_n_s32(0), a3l=vdupq_n_s32(0), a3h=vdupq_n_s32(0);
            int32_t i = 0;
            for (; i + 8 <= dm; i += 8) {
                int16x8_t xv = vld1q_s16(x16 + i);
                int16x4_t xl = vget_low_s16(xv);
                int16x8_t w0 = vmovl_s8(vld1_s8(e0 + i));
                int16x8_t w1 = vmovl_s8(vld1_s8(e1 + i));
                int16x8_t w2 = vmovl_s8(vld1_s8(e2 + i));
                int16x8_t w3 = vmovl_s8(vld1_s8(e3 + i));
                a0l = vmlal_s16(a0l, vget_low_s16(w0), xl); a0h = vmlal_high_s16(a0h, w0, xv);
                a1l = vmlal_s16(a1l, vget_low_s16(w1), xl); a1h = vmlal_high_s16(a1h, w1, xv);
                a2l = vmlal_s16(a2l, vget_low_s16(w2), xl); a2h = vmlal_high_s16(a2h, w2, xv);
                a3l = vmlal_s16(a3l, vget_low_s16(w3), xl); a3h = vmlal_high_s16(a3h, w3, xv);
            }
            s4[0] = vaddlvq_s32(a0l) + vaddlvq_s32(a0h);
            s4[1] = vaddlvq_s32(a1l) + vaddlvq_s32(a1h);
            s4[2] = vaddlvq_s32(a2l) + vaddlvq_s32(a2h);
            s4[3] = vaddlvq_s32(a3l) + vaddlvq_s32(a3h);
            for (; i < dm; ++i) {
                int64_t xi = (int64_t)x16[i];
                s4[0] += (int64_t)e0[i] * xi; s4[1] += (int64_t)e1[i] * xi;
                s4[2] += (int64_t)e2[i] * xi; s4[3] += (int64_t)e3[i] * xi;
            }
#elif ARKM_HAS_AVX2
            __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256();
            __m256i a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
            int32_t i = 0;
            for (; i + 16 <= dm; i += 16) {
                __m256i xv = _mm256_loadu_si256((const __m256i*)(x16 + i));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(e0 + i))), xv));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(e1 + i))), xv));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(e2 + i))), xv));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(e3 + i))), xv));
            }
            __m256i avs[4] = { a0, a1, a2, a3 };
            for (int r = 0; r < 4; ++r) {
                int64_t t[4];
                _mm256_storeu_si256((__m256i*)t, _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(avs[r])),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256(avs[r], 1))));
                s4[r] = t[0] + t[1] + t[2] + t[3];
            }
            for (; i < dm; ++i) {
                int64_t xi = (int64_t)x16[i];
                s4[0] += (int64_t)e0[i] * xi; s4[1] += (int64_t)e1[i] * xi;
                s4[2] += (int64_t)e2[i] * xi; s4[3] += (int64_t)e3[i] * xi;
            }
#else
            for (int32_t i = 0; i < dm; ++i) {
                int64_t xi = (int64_t)x16[i];
                s4[0] += (int64_t)e0[i] * xi; s4[1] += (int64_t)e1[i] * xi;
                s4[2] += (int64_t)e2[i] * xi; s4[3] += (int64_t)e3[i] * xi;
            }
#endif
        }
        for (int r = 0; r < 4; ++r) {
            int64_t p = arkm_ashr64(s4[r] * (int64_t)sc_q18[v + r] + (1LL << 13), 14);
            out_q18[v + r] = arkm_clamp_i32(arkm_ashr64(p * (int64_t)inv_x + (1LL << 17), 18));
        }
    }
    for (; v < v1; ++v) {
        int64_t s = arkm_dot_i8_i16_single(emb_i8 + (size_t)v * (size_t)dm, x16, x_lo, x_hi, use_sdot, dm);
        int64_t p = arkm_ashr64(s * (int64_t)sc_q18[v] + (1LL << 13), 14);
        out_q18[v] = arkm_clamp_i32(arkm_ashr64(p * (int64_t)inv_x + (1LL << 17), 18));
    }
}

static void arkm_lm_head_tile256_worker_q18(void* vctx, int32_t tile_idx, ArkWorkerScratchV3* sc) {
    (void)sc;
    const ArkLmHeadJobQ18* jb = (const ArkLmHeadJobQ18*)vctx;
    int32_t v0 = tile_idx << 8;
    int32_t v1 = v0 + 256;
    if (v1 > jb->vocab_size) v1 = jb->vocab_size;
    int32_t f_scal = (jb->use_sdot < 0) ? 1 : 0;
    int32_t eff_sdot = (jb->use_sdot > 0) ? 1 : 0;
    if (jb->out_L_q18) {
        if (jb->i4_L_pack && jb->i4_L_qstep) {
            arkm_lm_head_i4_g32_single_hemi_tile256(jb->i4_L_pack, jb->i4_L_qstep, jb->sc_L_q18, jb->xL_i16, jb->inv_xL_q18, jb->d_model, v0, v1, jb->out_L_q18, f_scal);
        } else if (jb->emb_L_i8) {
            arkm_lm_head_single_hemi_tile256(jb->emb_L_i8, jb->sc_L_q18, jb->xL_i16, jb->xL_lo, jb->xL_hi, eff_sdot, jb->inv_xL_q18, jb->d_model, v0, v1, jb->out_L_q18);
        }
    }
    if (jb->out_R_q18) {
        if (jb->i4_R_pack && jb->i4_R_qstep) {
            arkm_lm_head_i4_g32_single_hemi_tile256(jb->i4_R_pack, jb->i4_R_qstep, jb->sc_R_q18, jb->xR_i16, jb->inv_xR_q18, jb->d_model, v0, v1, jb->out_R_q18, f_scal);
        } else if (jb->emb_R_i8) {
            arkm_lm_head_single_hemi_tile256(jb->emb_R_i8, jb->sc_R_q18, jb->xR_i16, jb->xR_lo, jb->xR_hi, eff_sdot, jb->inv_xR_q18, jb->d_model, v0, v1, jb->out_R_q18);
        }
    }
}

/* `ARKPWR03` Exact Two-Stage Coarse `int4` + Block-32 Scale LM Head Pruning (`0` token/LSE/JSD loss!) */
typedef struct {
    const int8_t *emb_i8, *c4_pack;
    const uint8_t *c4_qstep;
    const int32_t *c4_rl2, *sc_q18;
    const int16_t *x16;
    const int8_t *x_lo, *x_hi;
    int32_t use_sdot, inv_x, x_l2, dm, V, max_lo_cut, pt_force, tv_force;
    int32_t *out_q18, *hi_q18;
    int32_t max_lo_tile[512];
    int32_t kept_tile[512];
} ArkLmCoarseJobQ18;

static void arkm_lm_coarse4_pass1_worker(void* vctx, int32_t tile_idx, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkLmCoarseJobQ18* j = (ArkLmCoarseJobQ18*)vctx;
    int32_t v0 = tile_idx << 8, v1 = v0 + 256;
    if (v1 > j->V) v1 = j->V;
    int32_t dm = j->dm, n_blk = dm >> 5;
    int32_t m_lo = -2147483647;
    for (int32_t v = v0; v < v1; ++v) {
        const int8_t* pk = j->c4_pack + (size_t)v * (size_t)(dm >> 1);
        const uint8_t* qs = j->c4_qstep + (size_t)v * (size_t)n_blk;
        int64_t s_hat = 0LL;
        for (int32_t b = 0; b < n_blk; ++b) {
            const int8_t* bp = pk + (size_t)b * 16u;
            const int16_t* xp = j->x16 + (size_t)b * 32u;
            int32_t bsum = 0;
#if ARKM_HAS_NEON
            int8x16_t raw = vld1q_s8(bp);
            /* low signed 4-bit nibble: (raw << 4) >> 4 ; high signed 4-bit nibble: raw >> 4 */
            int8x16_t lo4 = vshrq_n_s8(vshlq_n_s8(raw, 4), 4);
            int8x16_t hi4 = vshrq_n_s8(raw, 4);
            int8x16x2_t iz = vzipq_s8(lo4, hi4);
            int16x8_t w0 = vmovl_s8(vget_low_s8(iz.val[0])), w1 = vmovl_s8(vget_high_s8(iz.val[0]));
            int16x8_t w2 = vmovl_s8(vget_low_s8(iz.val[1])), w3 = vmovl_s8(vget_high_s8(iz.val[1]));
            int32x4_t acc = vmull_s16(vget_low_s16(w0), vld1_s16(xp + 0));
            acc = vmlal_s16(acc, vget_high_s16(w0), vld1_s16(xp + 4));
            acc = vmlal_s16(acc, vget_low_s16(w1),  vld1_s16(xp + 8));
            acc = vmlal_s16(acc, vget_high_s16(w1), vld1_s16(xp + 12));
            acc = vmlal_s16(acc, vget_low_s16(w2),  vld1_s16(xp + 16));
            acc = vmlal_s16(acc, vget_high_s16(w2), vld1_s16(xp + 20));
            acc = vmlal_s16(acc, vget_low_s16(w3),  vld1_s16(xp + 24));
            acc = vmlal_s16(acc, vget_high_s16(w3), vld1_s16(xp + 28));
            bsum = vaddvq_s32(acc);
#elif ARKM_HAS_AVX2
            __m128i raw = _mm_loadu_si128((const __m128i*)bp);
            __m128i m0f = _mm_set1_epi8(0x0F);
            __m128i m08 = _mm_set1_epi8(0x08);
            __m128i lo_b = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(raw, m0f), m08), m08);
            __m128i hi_b = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m08), m08);
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo_b, hi_b));
            __m256i w1 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(lo_b, hi_b));
            __m256i acc = _mm256_add_epi32(
                _mm256_madd_epi16(w0, _mm256_loadu_si256((const __m256i*)(xp + 0))),
                _mm256_madd_epi16(w1, _mm256_loadu_si256((const __m256i*)(xp + 16))));
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            bsum = _mm_cvtsi128_si32(s128);
#else
            for (int k = 0; k < 16; ++k) {
                uint8_t ub = (uint8_t)bp[k];
                int32_t lo = (int32_t)((ub & 0x0Fu) ^ 0x08u) - 8;
                int32_t hi = (int32_t)((ub >> 4) ^ 0x08u) - 8;
                bsum += lo * (int32_t)xp[k * 2] + hi * (int32_t)xp[k * 2 + 1];
            }
#endif
            s_hat += (int64_t)bsum * (int64_t)qs[b];
        }
        int64_t eps_s = (int64_t)j->c4_rl2[v] * (int64_t)j->x_l2;
        int64_t sc_v = (int64_t)j->sc_q18[v];
        int64_t s_lo = (sc_v >= 0LL) ? (s_hat - eps_s) : (s_hat + eps_s);
        int64_t s_hi = (sc_v >= 0LL) ? (s_hat + eps_s) : (s_hat - eps_s);
        int64_t p_lo = arkm_ashr64(s_lo * sc_v + (1LL << 13), 14);
        int64_t p_hi = arkm_ashr64(s_hi * sc_v + (1LL << 13), 14);
        int32_t lv = arkm_clamp_i32(arkm_ashr64(p_lo * (int64_t)j->inv_x + (1LL << 17), 18) - 2LL);
        int32_t hv = arkm_clamp_i32(arkm_ashr64(p_hi * (int64_t)j->inv_x + (1LL << 17), 18) + 2LL);
        j->out_q18[v] = lv;
        j->hi_q18[v] = hv;
        if (lv > m_lo) m_lo = lv;
    }
    if (tile_idx < 512) j->max_lo_tile[tile_idx] = m_lo;
}

static void arkm_lm_coarse4_pass2_worker(void* vctx, int32_t tile_idx, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkLmCoarseJobQ18* j = (ArkLmCoarseJobQ18*)vctx;
    int32_t v0 = tile_idx << 8, v1 = v0 + 256;
    if (v1 > j->V) v1 = j->V;
    int32_t cut = j->max_lo_cut, dm = j->dm, kept = 0;
    for (int32_t v = v0; v < v1; ++v) {
        if (j->hi_q18[v] >= cut || v == j->pt_force || v == j->tv_force) {
            int64_t s = arkm_dot_i8_i16_single(j->emb_i8 + (size_t)v * (size_t)dm, j->x16, j->x_lo, j->x_hi, j->use_sdot, dm);
            int64_t p = arkm_ashr64(s * (int64_t)j->sc_q18[v] + (1LL << 13), 14);
            j->out_q18[v] = arkm_clamp_i32(arkm_ashr64(p * (int64_t)j->inv_x + (1LL << 17), 18));
            kept++;
        }
    }
    if (tile_idx < 512) j->kept_tile[tile_idx] = kept;
}

#define ARKM_MAX_DRAFT_K 16

typedef struct {
    const int8_t  *emb_L_i8, *emb_R_i8;
    const int32_t *sc_L_q18, *sc_R_q18;
    const int16_t *xL_i16_batch; /* [K, d_model] */
    const int16_t *xR_i16_batch; /* [K, d_model] */
    const int8_t  *xL_lo_batch, *xL_hi_batch;
    const int8_t  *xR_lo_batch, *xR_hi_batch;
    int32_t        use_sdot;
    int32_t        inv_xL_q18[ARKM_MAX_DRAFT_K];
    int32_t        inv_xR_q18[ARKM_MAX_DRAFT_K];
    int32_t        K, d_model, vocab_size;
    int32_t       *out_L_batch;  /* [K, vocab_size] */
    int32_t       *out_R_batch;  /* [K, vocab_size] */
    const int8_t  *i4_L_pack, *i4_R_pack;
    const uint8_t *i4_L_qstep, *i4_R_qstep;
    int32_t        force_scalar;
} ArkLmHeadBatchJobQ18;

/* Batched `LM Head` (`K <= 16` draft tokens): loads each `int8` or Block-32 `INT4` embedding row ONCE into L1d cache!
 * Exact `int64_t` accumulation and identical two-stage rounding (`>> 14`, `>> 18`) -> 0-bit parity! */
static void arkm_lm_head_tile256_batch_worker_q18(void* vctx, int32_t tile_idx, ArkWorkerScratchV3* sc) {
    (void)sc;
    const ArkLmHeadBatchJobQ18* jb = (const ArkLmHeadBatchJobQ18*)vctx;
    int32_t v0 = tile_idx << 8;
    int32_t v1 = v0 + 256;
    if (v1 > jb->vocab_size) v1 = jb->vocab_size;
    int32_t dm = jb->d_model;
    int32_t V  = jb->vocab_size;
    int32_t K  = jb->K;
    const int32_t do_L_i4 = (jb->i4_L_pack != NULL && jb->i4_L_qstep != NULL);
    const int32_t do_R_i4 = (jb->i4_R_pack != NULL && jb->i4_R_qstep != NULL && jb->out_R_batch != NULL);
    const int32_t do_R = ((jb->emb_R_i8 != NULL || do_R_i4) && jb->out_R_batch != NULL);

    if (do_L_i4) {
        int32_t n_blk = dm >> 5;
        size_t row_pk = (size_t)(dm >> 1);
        for (int32_t v = v0; v < v1; ++v) {
            const int8_t* pL = jb->i4_L_pack + (size_t)v * row_pk;
            const uint8_t* qL = jb->i4_L_qstep + (size_t)v * (size_t)n_blk;
            const int8_t* pR = do_R_i4 ? (jb->i4_R_pack + (size_t)v * row_pk) : NULL;
            const uint8_t* qR = do_R_i4 ? (jb->i4_R_qstep + (size_t)v * (size_t)n_blk) : NULL;
            int64_t scL64 = (int64_t)jb->sc_L_q18[v];
            int64_t scR64 = do_R ? (int64_t)jb->sc_R_q18[v] : 0LL;
            for (int32_t k0 = 0; k0 < K; k0 += 4) {
                int32_t kc = K - k0;
                if (kc > 4) kc = 4;
                int64_t sL[4] = {0LL, 0LL, 0LL, 0LL};
                int64_t sR[4] = {0LL, 0LL, 0LL, 0LL};
                for (int32_t b = 0; b < n_blk; ++b) {
                    size_t boff = (size_t)b << 4;
                    size_t xoff = (size_t)b << 5;
                    int64_t qlb = (int64_t)qL[b];
                    int64_t qrb = do_R_i4 ? (int64_t)qR[b] : 0LL;
                    if (!jb->force_scalar) {
#if ARKM_HAS_NEON
                        for (int32_t kk = 0; kk < kc; ++kk) {
                            const int16_t* xpL = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff;
                            int16x8_t x0 = vld1q_s16(xpL + 0), x1 = vld1q_s16(xpL + 8), x2 = vld1q_s16(xpL + 16), x3 = vld1q_s16(xpL + 24);
                            sL[kk] += (int64_t)arkm_dot32_i4pack_x16_neon(pL + boff, x0, vget_low_s16(x0), x1, vget_low_s16(x1), x2, vget_low_s16(x2), x3, vget_low_s16(x3)) * qlb;
                            if (do_R_i4) {
                                const int16_t* xpR = jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff;
                                int16x8_t y0 = vld1q_s16(xpR + 0), y1 = vld1q_s16(xpR + 8), y2 = vld1q_s16(xpR + 16), y3 = vld1q_s16(xpR + 24);
                                sR[kk] += (int64_t)arkm_dot32_i4pack_x16_neon(pR + boff, y0, vget_low_s16(y0), y1, vget_low_s16(y1), y2, vget_low_s16(y2), y3, vget_low_s16(y3)) * qrb;
                            }
                        }
#elif ARKM_HAS_AVX2
                        for (int32_t kk = 0; kk < kc; ++kk) {
                            const int16_t* xpL = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff;
                            sL[kk] += (int64_t)arkm_dot32_i4pack_x16_avx2(pL + boff, _mm256_loadu_si256((const __m256i*)(xpL + 0)), _mm256_loadu_si256((const __m256i*)(xpL + 16))) * qlb;
                            if (do_R_i4) {
                                const int16_t* xpR = jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff;
                                sR[kk] += (int64_t)arkm_dot32_i4pack_x16_avx2(pR + boff, _mm256_loadu_si256((const __m256i*)(xpR + 0)), _mm256_loadu_si256((const __m256i*)(xpR + 16))) * qrb;
                            }
                        }
#else
                        for (int32_t kk = 0; kk < kc; ++kk) {
                            sL[kk] += (int64_t)arkm_dot32_i4pack_x16_scalar(pL + boff, jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff) * qlb;
                            if (do_R_i4) sR[kk] += (int64_t)arkm_dot32_i4pack_x16_scalar(pR + boff, jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff) * qrb;
                        }
#endif
                    } else {
                        for (int32_t kk = 0; kk < kc; ++kk) {
                            sL[kk] += (int64_t)arkm_dot32_i4pack_x16_scalar(pL + boff, jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff) * qlb;
                            if (do_R_i4) sR[kk] += (int64_t)arkm_dot32_i4pack_x16_scalar(pR + boff, jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + xoff) * qrb;
                        }
                    }
                }
                for (int32_t kk = 0; kk < kc; ++kk) {
                    int32_t k = k0 + kk;
                    int64_t pLv = arkm_ashr64(sL[kk] * scL64 + (1LL << 13), 14);
                    jb->out_L_batch[(size_t)k * (size_t)V + (size_t)v] = arkm_clamp_i32(arkm_ashr64(pLv * (int64_t)jb->inv_xL_q18[k] + (1LL << 17), 18));
                    if (do_R_i4) {
                        int64_t pRv = arkm_ashr64(sR[kk] * scR64 + (1LL << 13), 14);
                        jb->out_R_batch[(size_t)k * (size_t)V + (size_t)v] = arkm_clamp_i32(arkm_ashr64(pRv * (int64_t)jb->inv_xR_q18[k] + (1LL << 17), 18));
                    }
                }
            }
        }
        return;
    }

    for (int32_t v = v0; v < v1; ++v) {
        const int8_t* eL = jb->emb_L_i8 + (size_t)v * (size_t)dm;
        const int8_t* eR = do_R ? (jb->emb_R_i8 + (size_t)v * (size_t)dm) : NULL;
        int64_t scL64 = (int64_t)jb->sc_L_q18[v];
        int64_t scR64 = do_R ? (int64_t)jb->sc_R_q18[v] : 0LL;

        for (int32_t k0 = 0; k0 < K; k0 += 4) {
            int32_t kc = K - k0;
            if (kc > 4) kc = 4;
            int64_t sL[4] = {0LL, 0LL, 0LL, 0LL};
            int64_t sR[4] = {0LL, 0LL, 0LL, 0LL};
#if ARKM_CAN_BUILD_SDOT
            if (jb->use_sdot && jb->xL_lo_batch && jb->xL_hi_batch && (!do_R || (jb->xR_lo_batch && jb->xR_hi_batch))) {
                size_t off0 = (size_t)k0 * (size_t)dm;
                arkm_dot_i8_split_i16_batch4_sdot(eL, jb->xL_lo_batch + off0, jb->xL_hi_batch + off0, dm, kc, dm, sL);
                if (do_R) {
                    arkm_dot_i8_split_i16_batch4_sdot(eR, jb->xR_lo_batch + off0, jb->xR_hi_batch + off0, dm, kc, dm, sR);
                }
            } else
#endif
            {
#if ARKM_HAS_NEON
            int32x4_t aL0[4], aL1[4], aR0[4], aR1[4];
            for (int32_t kk = 0; kk < kc; ++kk) {
                aL0[kk] = vdupq_n_s32(0); aL1[kk] = vdupq_n_s32(0);
                aR0[kk] = vdupq_n_s32(0); aR1[kk] = vdupq_n_s32(0);
            }
            int32_t i = 0;
            if (do_R) {
                for (; i + 8 <= dm; i += 8) {
                    int16x8_t wL16 = vmovl_s8(vld1_s8(eL + i));
                    int16x8_t wR16 = vmovl_s8(vld1_s8(eR + i));
                    int16x4_t wLl = vget_low_s16(wL16), wRl = vget_low_s16(wR16);
                    for (int32_t kk = 0; kk < kc; ++kk) {
                        const int16_t* xLp = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        const int16_t* xRp = jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        int16x8_t xL16 = vld1q_s16(xLp);
                        int16x8_t xR16 = vld1q_s16(xRp);
                        aL0[kk] = vmlal_s16(aL0[kk], wLl, vget_low_s16(xL16));
                        aL1[kk] = vmlal_high_s16(aL1[kk], wL16, xL16);
                        aR0[kk] = vmlal_s16(aR0[kk], wRl, vget_low_s16(xR16));
                        aR1[kk] = vmlal_high_s16(aR1[kk], wR16, xR16);
                    }
                }
            } else {
                for (; i + 8 <= dm; i += 8) {
                    int16x8_t wL16 = vmovl_s8(vld1_s8(eL + i));
                    int16x4_t wLl = vget_low_s16(wL16);
                    for (int32_t kk = 0; kk < kc; ++kk) {
                        const int16_t* xLp = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        int16x8_t xL16 = vld1q_s16(xLp);
                        aL0[kk] = vmlal_s16(aL0[kk], wLl, vget_low_s16(xL16));
                        aL1[kk] = vmlal_high_s16(aL1[kk], wL16, xL16);
                    }
                }
            }
            for (int32_t kk = 0; kk < kc; ++kk) {
                sL[kk] = vaddlvq_s32(aL0[kk]) + vaddlvq_s32(aL1[kk]);
                if (do_R) sR[kk] = vaddlvq_s32(aR0[kk]) + vaddlvq_s32(aR1[kk]);
            }
            for (; i < dm; ++i) {
                int64_t wl = (int64_t)eL[i], wr = do_R ? (int64_t)eR[i] : 0LL;
                for (int32_t kk = 0; kk < kc; ++kk) {
                    sL[kk] += wl * (int64_t)jb->xL_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                    if (do_R) sR[kk] += wr * (int64_t)jb->xR_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                }
            }
#elif ARKM_HAS_AVX2
            __m256i aL[4], aR[4];
            for (int32_t kk = 0; kk < kc; ++kk) {
                aL[kk] = _mm256_setzero_si256();
                aR[kk] = _mm256_setzero_si256();
            }
            int32_t i = 0;
            if (do_R) {
                for (; i + 16 <= dm; i += 16) {
                    __m256i wL16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(eL + i)));
                    __m256i wR16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(eR + i)));
                    for (int32_t kk = 0; kk < kc; ++kk) {
                        const int16_t* xLp = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        const int16_t* xRp = jb->xR_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        __m256i xL16 = _mm256_loadu_si256((const __m256i*)xLp);
                        __m256i xR16 = _mm256_loadu_si256((const __m256i*)xRp);
                        aL[kk] = _mm256_add_epi32(aL[kk], _mm256_madd_epi16(wL16, xL16));
                        aR[kk] = _mm256_add_epi32(aR[kk], _mm256_madd_epi16(wR16, xR16));
                    }
                }
            } else {
                for (; i + 16 <= dm; i += 16) {
                    __m256i wL16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(eL + i)));
                    for (int32_t kk = 0; kk < kc; ++kk) {
                        const int16_t* xLp = jb->xL_i16_batch + (size_t)(k0 + kk) * (size_t)dm + (size_t)i;
                        __m256i xL16 = _mm256_loadu_si256((const __m256i*)xLp);
                        aL[kk] = _mm256_add_epi32(aL[kk], _mm256_madd_epi16(wL16, xL16));
                    }
                }
            }
            for (int32_t kk = 0; kk < kc; ++kk) {
                int64_t tL[4];
                _mm256_storeu_si256((__m256i*)tL, _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(aL[kk])),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256(aL[kk], 1))));
                sL[kk] = tL[0] + tL[1] + tL[2] + tL[3];
                if (do_R) {
                    int64_t tR[4];
                    _mm256_storeu_si256((__m256i*)tR, _mm256_add_epi64(
                        _mm256_cvtepi32_epi64(_mm256_castsi256_si128(aR[kk])),
                        _mm256_cvtepi32_epi64(_mm256_extracti128_si256(aR[kk], 1))));
                    sR[kk] = tR[0] + tR[1] + tR[2] + tR[3];
                }
            }
            for (; i < dm; ++i) {
                int64_t wl = (int64_t)eL[i], wr = do_R ? (int64_t)eR[i] : 0LL;
                for (int32_t kk = 0; kk < kc; ++kk) {
                    sL[kk] += wl * (int64_t)jb->xL_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                    if (do_R) sR[kk] += wr * (int64_t)jb->xR_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                }
            }
#else
            for (int32_t i = 0; i < dm; ++i) {
                int64_t wl = (int64_t)eL[i], wr = do_R ? (int64_t)eR[i] : 0LL;
                for (int32_t kk = 0; kk < kc; ++kk) {
                    sL[kk] += wl * (int64_t)jb->xL_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                    if (do_R) sR[kk] += wr * (int64_t)jb->xR_i16_batch[(size_t)(k0 + kk) * (size_t)dm + (size_t)i];
                }
            }
#endif
            }
            for (int32_t kk = 0; kk < kc; ++kk) {
                int32_t k = k0 + kk;
                int64_t pL = arkm_ashr64(sL[kk] * scL64 + (1LL << 13), 14);
                jb->out_L_batch[(size_t)k * (size_t)V + (size_t)v] = arkm_clamp_i32(arkm_ashr64(pL * (int64_t)jb->inv_xL_q18[k] + (1LL << 17), 18));
                if (do_R) {
                    int64_t pR = arkm_ashr64(sR[kk] * scR64 + (1LL << 13), 14);
                    jb->out_R_batch[(size_t)k * (size_t)V + (size_t)v] = arkm_clamp_i32(arkm_ashr64(pR * (int64_t)jb->inv_xR_q18[k] + (1LL << 17), 18));
                }
            }
        }
    }
}

/* Forward declarations for deterministic bench fixture helpers (defined in Section 5) */
static uint64_t arkm_splitmix64(uint64_t* s);
static uint64_t arkm_fnv64(const void* data, size_t len);

/* Benchmark entrypoint: direct head-to-head `SDOT split-int16` vs `vmlal_s16` (`LM Head`, `V x D`, `0` FP!). */
ARKM_API uint64_t arkon_q18_bench_lm_head_us(
    int32_t V, int32_t dm, int32_t use_sdot, int32_t n_threads, int32_t n_iters, uint64_t* out_fnv64
) {
    if (V <= 0 || dm <= 0 || dm > 2048 || n_iters <= 0) return 0ULL;
    size_t en = (size_t)V * (size_t)dm;
    int8_t*  eL = (int8_t*)arkm_alloc_aligned(en, 64u);
    int8_t*  eR = (int8_t*)arkm_alloc_aligned(en, 64u);
    int32_t* sL = (int32_t*)arkm_alloc_aligned((size_t)V * 4u, 64u);
    int32_t* sR = (int32_t*)arkm_alloc_aligned((size_t)V * 4u, 64u);
    int32_t* oL = (int32_t*)arkm_alloc_aligned((size_t)V * 4u, 64u);
    int32_t* oR = (int32_t*)arkm_alloc_aligned((size_t)V * 4u, 64u);
    ArkThreadPoolV3* pool = (ArkThreadPoolV3*)arkm_alloc_aligned(sizeof(ArkThreadPoolV3), 128u);
    if (!eL || !eR || !sL || !sR || !oL || !oR || !pool) {
        arkm_free_aligned(eL); arkm_free_aligned(eR); arkm_free_aligned(sL); arkm_free_aligned(sR);
        arkm_free_aligned(oL); arkm_free_aligned(oR); arkm_free_aligned(pool);
        return 0ULL;
    }
    uint64_t seed = 0x4C4D484453444F54ULL;
    for (size_t i = 0; i < en; ++i) {
        eL[i] = (int8_t)((int32_t)(arkm_splitmix64(&seed) & 0xFFULL) - 128);
        eR[i] = (int8_t)((int32_t)(arkm_splitmix64(&seed) & 0xFFULL) - 128);
    }
    for (int32_t v = 0; v < V; ++v) {
        sL[v] = 4096 + (int32_t)(arkm_splitmix64(&seed) & 4095ULL);
        sR[v] = 4096 + (int32_t)(arkm_splitmix64(&seed) & 4095ULL);
    }
    int16_t xL[2048], xR[2048];
    int8_t xl_lo[2048], xl_hi[2048], xr_lo[2048], xr_hi[2048];
    for (int32_t i = 0; i < dm; ++i) {
        xL[i] = (int16_t)((int32_t)(arkm_splitmix64(&seed) & 0x7FFFULL) - 16384);
        xR[i] = (int16_t)((int32_t)(arkm_splitmix64(&seed) & 0x7FFFULL) - 16384);
    }
    arkm_split_i16_to_i8_pair(xL, dm, xl_lo, xl_hi);
    arkm_split_i16_to_i8_pair(xR, dm, xr_lo, xr_hi);

    arkm_pool_init(pool, n_threads);
    ArkLmHeadJobQ18 jb = {
        eL, eR, sL, sR, xL, xR,
        use_sdot ? xl_lo : NULL, use_sdot ? xl_hi : NULL,
        use_sdot ? xr_lo : NULL, use_sdot ? xr_hi : NULL,
        (use_sdot && arkon_q18_has_sdot_dotprod()) ? 1 : 0,
        16384, 16384, dm, V, oL, oR,
        NULL, NULL, NULL, NULL
    };
    int32_t nt = (V + 255) >> 8;
    arkm_pool_begin_burst(pool);
    arkm_pool_run_static(pool, nt, arkm_lm_head_tile256_worker_q18, &jb);
    uint64_t t0 = arkm_now_us();
    for (int32_t it = 0; it < n_iters; ++it) {
        arkm_pool_run_static(pool, nt, arkm_lm_head_tile256_worker_q18, &jb);
    }
    uint64_t dt = arkm_now_us() - t0;
    arkm_pool_end_burst(pool);
    if (out_fnv64) {
        *out_fnv64 = arkm_fnv64(oL, (size_t)V * 4u) ^ arkm_fnv64(oR, (size_t)V * 4u);
    }
    arkm_pool_destroy(pool);
    arkm_free_aligned(pool);
    arkm_free_aligned(eL); arkm_free_aligned(eR); arkm_free_aligned(sL); arkm_free_aligned(sR);
    arkm_free_aligned(oL); arkm_free_aligned(oR);
    return dt / (uint64_t)n_iters;
}

/* Two-pass layout helper (`buf == NULL` returns exact element count; `buf != NULL` binds pointers with `0` drift!) */
static size_t arkm_layout_workspace(
    ArkWorkspaceQ18* w,
    const ArkMosaicConfigQ18* c,
    int32_t T,
    int32_t max_in,
    int32_t* buf
) {
    size_t off = 0u;
    #define ARKM_WS_SLICE(FIELD, N) do { \
        size_t cnt_ = (size_t)(N); \
        if (buf && w) { (w)->FIELD = buf + off; } \
        off += cnt_; \
    } while (0)
    ARKM_WS_SLICE(sc_xi3,    ARKM_BUNDLE_MAX_MATS * T * max_in);
    ARKM_WS_SLICE(sc_presh3, 16 * T + 32);
    ARKM_WS_SLICE(xL,    T * c->d_model); ARKM_WS_SLICE(xR,    T * c->d_model);
    ARKM_WS_SLICE(vfL,   T * c->d_model); ARKM_WS_SLICE(vfR,   T * c->d_model);
    ARKM_WS_SLICE(ln1,   T * c->d_model);
    ARKM_WS_SLICE(xr,    T * c->d_model); ARKM_WS_SLICE(xw,    T * c->d_model);
    ARKM_WS_SLICE(xk,    T * c->d_model); ARKM_WS_SLICE(xv,    T * c->d_model);
    ARKM_WS_SLICE(xa,    T * c->d_model); ARKM_WS_SLICE(xg,    T * c->d_model);
    ARKM_WS_SLICE(r,     T * c->d_model); ARKM_WS_SLICE(k,     T * c->d_model);
    ARKM_WS_SLICE(v,     T * c->d_model); ARKM_WS_SLICE(wb,    T * c->d_model);
    ARKM_WS_SLICE(a_g,   T * c->d_model); ARKM_WS_SLICE(g_g,   T * c->d_model);
    ARKM_WS_SLICE(dtr,   T * c->d_model); ARKM_WS_SLICE(d_all, T * c->d_model);
    ARKM_WS_SLICE(ks,    T * c->d_model); ARKM_WS_SLICE(aa,    T * c->d_model);
    ARKM_WS_SLICE(bb,    T * c->d_model); ARKM_WS_SLICE(y_wkv, T * c->d_model);
    ARKM_WS_SLICE(wo,    T * c->d_model); ARKM_WS_SLICE(tmd,   T * c->d_model);
    ARKM_WS_SLICE(h_mid, T * c->d_model); ARKM_WS_SLICE(ln2,   T * c->d_model);
    ARKM_WS_SLICE(hc,    T * c->d_model); ARKM_WS_SLICE(fo,    T * c->d_model);
    ARKM_WS_SLICE(sh_pre,  T * c->d_ff_sh); ARKM_WS_SLICE(sh_act,  T * c->d_ff_sh);
    ARKM_WS_SLICE(bw,      T * ARKM_MAX_BRICKS);
    ARKM_WS_SLICE(b_xrb,   T * c->d_bus); ARKM_WS_SLICE(b_xkb,   T * c->d_bus);
    ARKM_WS_SLICE(b_xvb,   T * c->d_bus); ARKM_WS_SLICE(b_wob,   T * c->d_bus);
    ARKM_WS_SLICE(b_hb,    T * c->d_bus); ARKM_WS_SLICE(b_zx,    T * c->d_bus);
    ARKM_WS_SLICE(b_hbf,   T * c->d_bus); ARKM_WS_SLICE(b_out,   T * c->d_bus);
    ARKM_WS_SLICE(b_rms,   T * c->d_bus);
    ARKM_WS_SLICE(b_pre,   T * c->d_brick); ARKM_WS_SLICE(b_act,   T * c->d_brick);
    ARKM_WS_SLICE(b_lat32, T * 32);         ARKM_WS_SLICE(b_x8,    T * 8);
    ARKM_WS_SLICE(b_tm_lat3, 15 * T * 32);
    ARKM_WS_SLICE(b_tm_out3, 15 * T * c->d_bus);
    ARKM_WS_SLICE(b_tm_rms3, 3 * T * c->d_bus);
    ARKM_WS_SLICE(b_tm_up3,  3 * T * c->d_model);
    ARKM_WS_SLICE(b_ff_x8,   5 * T * 8);
    ARKM_WS_SLICE(b_ff_zx,   5 * T * c->d_bus);
    ARKM_WS_SLICE(b_ff_hbf,  5 * T * c->d_bus);
    ARKM_WS_SLICE(b_ff_pre,  5 * T * c->d_brick);
    ARKM_WS_SLICE(b_ff_act,  5 * T * c->d_brick);
    ARKM_WS_SLICE(b_ff_out,  5 * T * c->d_bus);
    ARKM_WS_SLICE(b_pdown_in3, 3 * T * c->d_model);
    ARKM_WS_SLICE(b_pup_in,    15 * T * c->d_bus);
    ARKM_WS_SLICE(b_pup_out,   15 * T * c->d_model);
    ARKM_WS_SLICE(c_r,     T * c->callosum_r); ARKM_WS_SLICE(c_rn, T * c->callosum_r);
    ARKM_WS_SLICE(up_tmp,  T * c->d_model);
    ARKM_WS_SLICE(moe_in,  T * c->d_model);
    ARKM_WS_SLICE(moe_pre, 2 * T * c->d_ff_exp);
    ARKM_WS_SLICE(moe_act, 2 * T * c->d_ff_exp);
    ARKM_WS_SLICE(moe_out, 2 * T * c->d_model);
    /* Tiny `T==1` R-side scratch slice (~220 KiB total on 1.49B Gen-2!) for `L+R` barrier mega-fusion! */
    ARKM_WS_SLICE(r_ln1,   c->d_model);
    ARKM_WS_SLICE(r_xr,    c->d_model); ARKM_WS_SLICE(r_xw,    c->d_model);
    ARKM_WS_SLICE(r_xk,    c->d_model); ARKM_WS_SLICE(r_xv,    c->d_model);
    ARKM_WS_SLICE(r_xa,    c->d_model); ARKM_WS_SLICE(r_xg,    c->d_model);
    ARKM_WS_SLICE(r_r,     c->d_model); ARKM_WS_SLICE(r_k,     c->d_model);
    ARKM_WS_SLICE(r_v,     c->d_model); ARKM_WS_SLICE(r_wb,    c->d_model);
    ARKM_WS_SLICE(r_a_g,   c->d_model); ARKM_WS_SLICE(r_g_g,   c->d_model);
    ARKM_WS_SLICE(r_dtr,   c->d_model); ARKM_WS_SLICE(r_d_all, c->d_model);
    ARKM_WS_SLICE(r_ks,    c->d_model); ARKM_WS_SLICE(r_aa,    c->d_model);
    ARKM_WS_SLICE(r_bb,    c->d_model); ARKM_WS_SLICE(r_y_wkv, c->d_model);
    ARKM_WS_SLICE(r_wo,    c->d_model); ARKM_WS_SLICE(r_tmd,   c->d_model);
    ARKM_WS_SLICE(r_h_mid, c->d_model); ARKM_WS_SLICE(r_ln2,   c->d_model);
    ARKM_WS_SLICE(r_hc,    c->d_model); ARKM_WS_SLICE(r_fo,    c->d_model);
    ARKM_WS_SLICE(r_sh_pre,  c->d_ff_sh); ARKM_WS_SLICE(r_sh_act,  c->d_ff_sh);
    ARKM_WS_SLICE(r_moe_pre, 2 * c->d_ff_exp);
    ARKM_WS_SLICE(r_moe_act, 2 * c->d_ff_exp);
    ARKM_WS_SLICE(r_moe_out, 2 * c->d_model);
    ARKM_WS_SLICE(r_b_tm_rms3, 3 * c->d_bus);
    ARKM_WS_SLICE(r_b_hb,      c->d_bus);
    #undef ARKM_WS_SLICE
    return off;
}

/* Fallible `"No-OOM"` Workspace Allocator (`T_chunk: 32 -> 8 -> 1` -> `ARK_MOSAIC_ERR_OOM`) */
static int arkm_alloc_workspace_fallible(ArkBilateralEngineQ18* eng, int32_t req_T) {
    const int32_t cands[3] = { (req_T > 0 && req_T <= 64) ? req_T : ARKM_T_CHUNK_PREF, 8, 1 };
    const ArkMosaicConfigQ18* c = &eng->cfg;
    int32_t max_in = (c->d_ff_sh > c->d_model) ? c->d_ff_sh : c->d_model;
    if (c->d_brick > max_in) max_in = c->d_brick;
    if (c->d_ff_exp > max_in) max_in = c->d_ff_exp;

    for (int ci = 0; ci < 3; ++ci) {
        int32_t T = cands[ci];
        size_t elems = arkm_layout_workspace(NULL, c, T, max_in, NULL);
        size_t n_bytes = elems * sizeof(int32_t);
        int32_t* buf = (int32_t*)arkm_alloc_zeroed_pages(n_bytes);
        if (buf) {
            ArkWorkspaceQ18* w = &eng->ws;
            w->T_cap = T;
            w->sc_xi_cap_elems = (size_t)ARKM_BUNDLE_MAX_MATS * (size_t)T * (size_t)max_in;
            w->arena_base = buf;
            w->arena_bytes = n_bytes;
            w->nz_b6 = (uint64_t*)arkm_alloc_aligned((size_t)ARKM_BUNDLE_MAX_MATS * 1024u * sizeof(uint64_t), 64u);
            if (!w->nz_b6) {
                arkm_free_zeroed_pages(buf, n_bytes);
                continue;
            }
            memset(w->nz_b6, 0, (size_t)ARKM_BUNDLE_MAX_MATS * 1024u * sizeof(uint64_t));
#if ARKM_HAS_TBL3
            {
                int32_t cap = (T >= 16) ? 4096 : 1024;
                w->tbl_pool = arkm_alloc_aligned((size_t)cap * sizeof(ArkTblGroupBias3_48), 64u);
                w->tbl_pool_cap = w->tbl_pool ? cap : 0;
                w->tbl_ring_cursor = 0;
            }
#else
            w->tbl_pool = NULL;
            w->tbl_pool_cap = 0;
            w->tbl_ring_cursor = 0;
#endif
            (void)arkm_layout_workspace(w, c, T, max_in, buf);
            return ARK_MOSAIC_OK;
        }
    }
    return ARK_MOSAIC_ERR_OOM;
}

static int arkm_isqrt_small(int n) {
    int r = 1;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

static int arkm_init_hemi_q18(ArkHemiQ18* h, const ArkMosaicConfigQ18* c, const int32_t* head_dims) {
    size_t off = 0, roff = 0;
    for (int32_t li = 0; li < c->n_layers; ++li) {
        int32_t hd = head_dims[li];
        int32_t nh = c->d_model / hd;
        if (nh < 1) { nh = 1; hd = c->d_model; }
        int32_t tr = arkm_isqrt_small(nh);
        while (tr > 1 && (nh % tr != 0)) tr--;
        h->layers[li].head_dim = hd;
        h->layers[li].n_heads = nh;
        h->layers[li].torus_rows = tr;
        h->layers[li].torus_cols = nh / tr;
        h->layer_wkv_offset[li] = off;
        h->layer_wkv_row_offset[li] = roff;
        off += (size_t)nh * (size_t)hd * (size_t)hd;
        roff += (size_t)nh * (size_t)hd;
    }
    h->total_wkv_elems = off;
    h->total_wkv_rows = roff;
    /* OS demand-zero `s_work`/`s_core` (`0 ms` upfront `memset` on 1.49B `61 MiB` state banks!). */
    h->s_work = (int32_t*)arkm_alloc_zeroed_pages(off * sizeof(int32_t));
    h->s_core = (int32_t*)arkm_alloc_zeroed_pages(off * sizeof(int32_t));
    size_t pln_sz = (size_t)c->n_layers * (size_t)c->d_model * sizeof(int32_t);
    size_t cnv_sz = (size_t)c->n_layers * 3u * (size_t)c->d_model * sizeof(int32_t);
    h->prev_ln1_work = (int32_t*)arkm_alloc_zeroed_pages(pln_sz);
    h->prev_ln1_core = (int32_t*)arkm_alloc_zeroed_pages(pln_sz);
    h->conv_work     = (int32_t*)arkm_alloc_zeroed_pages(cnv_sz);
    h->conv_core     = (int32_t*)arkm_alloc_zeroed_pages(cnv_sz);
    if (!h->s_work || !h->s_core || !h->prev_ln1_work || !h->prev_ln1_core || !h->conv_work || !h->conv_core) {
        return ARK_MOSAIC_ERR_OOM;
    }
    return ARK_MOSAIC_OK;
}

ARKM_API void arkond_mosaic_q18_destroy(void* handle) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (eng->pool) {
        arkm_pool_destroy(eng->pool);
        arkm_free_aligned(eng->pool);
    }
    for (int hi = 0; hi < 2; ++hi) {
        ArkHemiQ18* h = &eng->hemi[hi];
        for (int32_t li = 0; li < eng->cfg.n_layers; ++li) {
            ArkLayerQ18* lw = &h->layers[li];
            arkm_power_mat_free(&lw->W_r); arkm_power_mat_free(&lw->W_k);
            arkm_power_mat_free(&lw->W_v); arkm_power_mat_free(&lw->W_o);
            arkm_power_mat_free(&lw->W_ffn_sh_in); arkm_power_mat_free(&lw->W_ffn_sh_out);
            for (int e = 0; e < ARKM_MAX_EXP; ++e) {
                arkm_power_mat_free(&lw->W_exp_in[e]);
                arkm_power_mat_free(&lw->W_exp_out[e]);
            }
            arkm_power_mat_free(&lw->P_down); arkm_power_mat_free(&lw->P_up);
            for (int b = 0; b < ARKM_MAX_BRICKS; ++b) {
                arkm_power_mat_free(&lw->br_W_in[b]); arkm_power_mat_free(&lw->br_W_out[b]);
                for (int c = 0; c < 4; ++c) {
                    arkm_power_mat_free(&lw->br_tm_A[b][c]);
                    arkm_power_mat_free(&lw->br_tm_B[b][c]);
                }
                arkm_power_mat_free(&lw->br_xor_U[b]); arkm_power_mat_free(&lw->br_xor_V[b]);
                if (!lw->br_xor_is_mmap[b]) arkm_free_aligned(lw->br_xor_b[b]);
            }
            if (!lw->vec_is_mmap) arkm_free_aligned(lw->vec_slab_q18);
            arkm_free_aligned(lw->origin_gate_sig_owned);
            arkm_free_aligned(lw->origin_gate_sd_owned);
        }
        arkm_free_aligned(h->emb_i8_owned);
        arkm_free_aligned(h->emb_scale_owned);
        arkm_free_aligned(h->glob_slab_owned);
        size_t wkv_b = h->total_wkv_elems * sizeof(int32_t);
        size_t pln_b = (size_t)eng->cfg.n_layers * (size_t)eng->cfg.d_model * sizeof(int32_t);
        size_t cnv_b = (size_t)eng->cfg.n_layers * 3u * (size_t)eng->cfg.d_model * sizeof(int32_t);
        arkm_free_zeroed_pages(h->s_work, wkv_b);
        arkm_free_zeroed_pages(h->s_core, wkv_b);
        arkm_free_aligned(h->s_spec);
        arkm_free_aligned(h->s_scar);   arkm_free_aligned(h->s_pad);    arkm_free_aligned(h->s_pad_ag);
        arkm_free_aligned(h->s_work_i16); arkm_free_aligned(h->s_work_rsh);
        arkm_free_aligned(h->s_core_i16); arkm_free_aligned(h->s_core_rsh);
        arkm_free_aligned(h->s_spec_i16); arkm_free_aligned(h->s_spec_rsh);
        arkm_free_aligned(h->s_pad_i16);  arkm_free_aligned(h->s_pad_rsh);
        arkm_free_aligned(h->s_pad_ag_i16); arkm_free_aligned(h->s_pad_ag_rsh);
        arkm_free_zeroed_pages(h->prev_ln1_work, pln_b);
        arkm_free_zeroed_pages(h->prev_ln1_core, pln_b);
        arkm_free_aligned(h->prev_ln1_spec);
        arkm_free_aligned(h->prev_ln1_pad);  arkm_free_aligned(h->prev_ln1_pad_ag);
        arkm_free_zeroed_pages(h->conv_work, cnv_b);
        arkm_free_zeroed_pages(h->conv_core, cnv_b);
        arkm_free_aligned(h->conv_spec);
        arkm_free_aligned(h->conv_pad);      arkm_free_aligned(h->conv_pad_ag);
        for (int pt = 0; pt < ARKM_MAX_PAD_TIERS; ++pt) {
            arkm_free_aligned(h->s_pad_t[pt]);
            arkm_free_aligned(h->s_pad_t_i16[pt]);
            arkm_free_aligned(h->s_pad_t_rsh[pt]);
            arkm_free_aligned(h->prev_ln1_pad_t[pt]);
            arkm_free_aligned(h->conv_pad_t[pt]);
        }
    }
    for (int s = 0; s < 4; ++s) {
        arkm_power_mat_free(&eng->U_l2r[s]); arkm_power_mat_free(&eng->V_l2r[s]);
        arkm_power_mat_free(&eng->U_r2l[s]); arkm_power_mat_free(&eng->V_r2l[s]);
    }
    arkm_power_mat_free(&eng->rt_W_hid);
    arkm_power_mat_free(&eng->rt_W_st);
    if (!eng->w_fuse_is_mmap) arkm_free_aligned(eng->w_fuse_q18);
    arkm_free_aligned(eng->unit_cart);
    arkm_free_aligned(eng->ws.tbl_pool);
    arkm_free_aligned(eng->ws.nz_b6);
    arkm_free_zeroed_pages(eng->ws.arena_base, eng->ws.arena_bytes);
    arkm_free_aligned(eng->logits_L_q18);
    arkm_free_aligned(eng->logits_R_q18);
    arkm_free_aligned(eng->lm_hi_L_q18);
    arkm_free_aligned(eng->lm_hi_R_q18);
    for (int s = 0; s < 4; ++s) {
        arkm_free_aligned(eng->r_pend_xL_anc[s]);
        eng->r_pend_xL_anc[s] = NULL;
    }
    arkm_free_aligned(eng->spec_slab);
    eng->spec_slab = NULL;
    eng->spec_slab_bytes = 0u;
    eng->spec_rec_ks = NULL;
    eng->spec_rec_v = NULL;
    eng->spec_rec_aa = NULL;
    eng->spec_rec_bb = NULL;
    eng->spec_rec_d_all = NULL;
    eng->spec_rec_ln1 = NULL;
    eng->spec_rec_ln2 = NULL;
    arkm_ro_mmap_close(&eng->ro_mmap);
    free(eng);
}

static uint64_t g_last_open_timings[5] = { 0ULL, 0ULL, 0ULL, 0ULL, 0ULL };

ARKM_API void arkond_mosaic_q18_get_last_open_timings(uint64_t* out5) {
    if (!out5) return;
    for (int i = 0; i < 5; ++i) out5[i] = g_last_open_timings[i];
}

ARKM_API void* arkond_mosaic_q18_create_custom(const ArkMosaicConfigQ18* cfg_in, int32_t n_threads) {
    arkm_init_lut_4in13_once();
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)calloc(1, sizeof(ArkBilateralEngineQ18));
    if (!eng) return NULL;
    if (cfg_in) {
        eng->cfg = *cfg_in;
    } else {
        eng->cfg.d_model = 1280; eng->cfg.d_bus = 512; eng->cfg.d_ff_sh = 1920; eng->cfg.d_ff_exp = 1280;
        eng->cfg.d_brick = 1024; eng->cfg.lora_r = 32; eng->cfg.n_layers = 21;  eng->cfg.n_exp = 6;
        eng->cfg.n_bricks = 5;   eng->cfg.vocab_size = 65536; eng->cfg.callosum_r = 64;
        eng->cfg.n_modes = 4;    eng->cfg.n_st_feats = 10;
    }
    size_t unit_sz = (size_t)hal_unit2x2_sizeof();
    if (sizeof(ArkmUnit2x2Cartridge) > unit_sz) unit_sz = sizeof(ArkmUnit2x2Cartridge);
    eng->pool = (ArkThreadPoolV3*)arkm_alloc_aligned(sizeof(ArkThreadPoolV3), 128u);
    eng->unit_cart = (ArkmUnit2x2Cartridge*)arkm_alloc_aligned(unit_sz, 64u);
    eng->logits_L_q18 = (int32_t*)arkm_alloc_aligned((size_t)eng->cfg.vocab_size * sizeof(int32_t), 64u);
    eng->logits_R_q18 = (int32_t*)arkm_alloc_aligned((size_t)eng->cfg.vocab_size * sizeof(int32_t), 64u);
    eng->use_coarse4 = 1;
    eng->last_best_tok = -1;
    if (!eng->pool || !eng->unit_cart || !eng->logits_L_q18 || !eng->logits_R_q18) {
        arkond_mosaic_q18_destroy(eng);
        return NULL;
    }
    uint64_t t_pool0 = arkm_now_us();
    arkm_pool_init(eng->pool, n_threads);
    eng->active_threads_t1 = eng->pool->cfg.n_threads;
    eng->active_threads_pf = eng->pool->cfg.n_threads;
#if ARKM_HAS_NEON
    eng->use_tbl3_sp = arkm_autocal_tbl3_sp();
#else
    eng->use_tbl3_sp = 0;
#endif
    g_last_open_timings[1] = arkm_now_us() - t_pool0;
    hal_unit2x2_init(eng->unit_cart);
    eng->unit_enabled = 1;

    int32_t hd_L[ARKM_MAX_LAYERS], hd_R[ARKM_MAX_LAYERS];
    if (eng->cfg.n_layers == 21 && eng->cfg.d_model == 1280) {
        const int32_t def_L[21] = {64,64,64,64,64,64,64, 128,128,128,128,128,128,128, 256,256,256,256,256,256,256};
        const int32_t def_R[21] = {64,64,64,64,64, 128,128,128,128,128,128,128,128, 256,256,256,256,256,256,256,256};
        memcpy(hd_L, def_L, sizeof(def_L));
        memcpy(hd_R, def_R, sizeof(def_R));
        eng->anchor_layers[0] = 0; eng->anchor_layers[1] = 3; eng->anchor_layers[2] = 6; eng->anchor_layers[3] = 9;
        eng->n_anchors = 4;
    } else {
        int32_t base_hd = (eng->cfg.d_model >= 64) ? 32 : 16;
        for (int32_t i = 0; i < eng->cfg.n_layers; ++i) {
            hd_L[i] = base_hd;
            hd_R[i] = (i >= eng->cfg.n_layers / 2 && eng->cfg.d_model >= base_hd * 2) ? (base_hd * 2) : base_hd;
        }
        eng->n_anchors = (eng->cfg.n_layers < 4) ? eng->cfg.n_layers : 4;
        for (int32_t s = 0; s < eng->n_anchors; ++s) eng->anchor_layers[s] = s;
    }

    uint64_t t_sa0 = arkm_now_us();
    int sa_rc = arkm_init_hemi_q18(&eng->hemi[0], &eng->cfg, hd_L)
              | arkm_init_hemi_q18(&eng->hemi[1], &eng->cfg, hd_R)
              | arkm_alloc_workspace_fallible(eng, ARKM_T_CHUNK_PREF);
    g_last_open_timings[2] = arkm_now_us() - t_sa0;
    if (sa_rc != 0) {
        arkond_mosaic_q18_destroy(eng);
        return NULL;
    }
    return eng;
}

ARKM_API int32_t arkond_mosaic_q18_get_tbl3_sp(void* handle) {
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    return eng ? eng->use_tbl3_sp : 0;
}

ARKM_API void* arkond_mosaic_q18_create(int32_t n_threads) {
    return arkond_mosaic_q18_create_custom(NULL, n_threads);
}

ARKM_API void arkond_mosaic_q18_set_force_scalar(void* handle, int32_t force_scalar) {
    if (handle) ((ArkBilateralEngineQ18*)handle)->force_scalar = force_scalar;
}

ARKM_API int32_t arkond_mosaic_q18_workspace_t_cap(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->ws.T_cap : 0;
}

/* Discard physical pages of inactive `ARKPWR02` bricks not in `active_brick_mask` (`bit 0..4`). */
ARKM_API int32_t arkond_mosaic_q18_discard_inactive_bricks(void* handle, uint32_t active_brick_mask) {
    if (!handle) return 0;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t dropped_kib = 0;
    for (int hi = 0; hi < 2; ++hi) {
        for (int b = 0; b < ARKM_MAX_BRICKS; ++b) {
            if (((active_brick_mask >> b) & 1u) == 0u && eng->hemi[hi].brick_mmap_ptr[b] != NULL) {
                dropped_kib += arkon_q18_discard_readonly_pages64k(
                    eng->hemi[hi].brick_mmap_ptr[b], eng->hemi[hi].brick_mmap_len[b]);
            }
        }
    }
    eng->last_discarded_kib = dropped_kib;
    return dropped_kib;
}

/* Lazy-allocating `O(1)` State Operations (`us` elapsed):
 *   0: RESET_ZERO, 1: SAVE_PAD_256, 2: LOAD_PAD_256, 3: SAVEPOINT_CORE,
 *   4: ROLLBACK_WITH_ANTISCAR, 5: COMMIT_WORK_TO_CORE, 6: SAVE_PAD_448,
 *   7: LOAD_PAD_448, 8: FREE_LAZY_AUX_STATES */
typedef struct {
    ArkHemiQ18* hemi;
    int32_t n_layers;
} ArkRollbackJobQ18;

static void arkm_rollback_layer_worker_q18(void* vctx, int32_t job_idx, ArkWorkerScratchV3* sc_w) {
    (void)sc_w;
    const ArkRollbackJobQ18* rj = (const ArkRollbackJobQ18*)vctx;
    ArkHemiQ18* h = rj->hemi + (job_idx / rj->n_layers);
    int32_t li = job_idx % rj->n_layers;
    int32_t hd = h->layers[li].head_dim;
    int32_t nh = h->layers[li].n_heads;
    size_t mat_n = (size_t)hd * (size_t)hd;
    size_t l_off = h->layer_wkv_offset[li];

    for (int32_t hi = 0; hi < nh; ++hi) {
        int32_t* sc = h->s_core + l_off + (size_t)hi * mat_n;
        int32_t* sw = h->s_work + l_off + (size_t)hi * mat_n;
        int32_t* sa = h->s_scar + l_off + (size_t)hi * mat_n;
        int64_t dot_wc = 0LL, norm_c = 1LL;
        for (size_t k = 0; k < mat_n; ++k) {
            int64_t dw_s = arkm_ashr64((int64_t)sw[k] - (int64_t)sc[k], 8);
            int64_t sc_s = arkm_ashr64((int64_t)sc[k], 8);
            dot_wc += dw_s * sc_s;
            norm_c += sc_s * sc_s;
        }
        int32_t pr_q18 = hal_div_q18_i64(dot_wc, norm_c);
        for (size_t k = 0; k < mat_n; ++k) {
            int64_t dw = (int64_t)sw[k] - (int64_t)sc[k];
            int64_t proj = arkm_ashr64((int64_t)pr_q18 * (int64_t)sc[k] + (1LL << 17), 18);
            int64_t dw_orth = dw - proj;
            int64_t nsa = arkm_ashr64(222822LL * (int64_t)sa[k] + 78643LL * dw_orth + (1LL << 17), 18);
            int32_t sa_cl = arkm_clamp_q18_8191(nsa);
            sa[k] = sa_cl;
            sw[k] = arkm_clamp_q18_8191((int64_t)sc[k] - (int64_t)arkm_ashr32(sa_cl, 2));
        }
    }
}

static void arkm_hemi_sync_i32_to_i16(ArkHemiQ18* h, int32_t n_layers) {
    if (!h->s_work || !h->s_work_i16 || !h->s_work_rsh) return;
    for (int32_t li = 0; li < n_layers; ++li) {
        int32_t hd = h->layers[li].head_dim, nh = h->layers[li].n_heads;
        size_t base_e = h->layer_wkv_offset[li], base_r = h->layer_wkv_row_offset[li];
        size_t n_rows = (size_t)nh * (size_t)hd;
        for (size_t r = 0; r < n_rows; ++r) {
            h->s_work_rsh[base_r + r] = arkm_encode_row_i32_to_i16(
                h->s_work + base_e + r * (size_t)hd, hd, h->s_work_i16 + base_e + r * (size_t)hd);
        }
    }
}

static void arkm_hemi_sync_i16_to_i32(ArkHemiQ18* h, int32_t n_layers) {
    if (!h->s_work || !h->s_work_i16 || !h->s_work_rsh) return;
    for (int32_t li = 0; li < n_layers; ++li) {
        int32_t hd = h->layers[li].head_dim, nh = h->layers[li].n_heads;
        size_t base_e = h->layer_wkv_offset[li], base_r = h->layer_wkv_row_offset[li];
        size_t n_rows = (size_t)nh * (size_t)hd;
        for (size_t r = 0; r < n_rows; ++r) {
            uint8_t sh = h->s_work_rsh[base_r + r];
            const int16_t* s16 = h->s_work_i16 + base_e + r * (size_t)hd;
            int32_t* s32 = h->s_work + base_e + r * (size_t)hd;
            for (int32_t j = 0; j < hd; ++j) s32[j] = (sh > 0u) ? (int32_t)((uint32_t)(int32_t)s16[j] << sh) : (int32_t)s16[j];
        }
    }
}

static void arkm_flush_pending_r(ArkBilateralEngineQ18* eng);

ARKM_API int64_t arkond_mosaic_q18_state_op_us(void* handle, int32_t op_code) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (op_code == 0 || op_code == 8) {
        eng->r_pend_n = 0;
    } else if (op_code >= 1 && op_code <= 7) {
        arkm_flush_pending_r(eng);
    }
    uint64_t t0 = arkm_now_us();
    size_t pln_sz = (size_t)eng->cfg.n_layers * (size_t)eng->cfg.d_model * sizeof(int32_t);
    size_t cnv_sz = (size_t)eng->cfg.n_layers * 3u * (size_t)eng->cfg.d_model * sizeof(int32_t);

    if (op_code == 4) {
        for (int hi = 0; hi < 2; ++hi) {
            ArkHemiQ18* h = &eng->hemi[hi];
            if (eng->use_swork_i16) arkm_hemi_sync_i16_to_i32(h, eng->cfg.n_layers);
            if (!h->s_scar) {
                h->s_scar = (int32_t*)arkm_alloc_aligned(h->total_wkv_elems * sizeof(int32_t), 64u);
                if (!h->s_scar) return ARK_MOSAIC_ERR_OOM;
                memset(h->s_scar, 0, h->total_wkv_elems * sizeof(int32_t));
            }
        }
        ArkRollbackJobQ18 rj = { eng->hemi, eng->cfg.n_layers };
        arkm_pool_run(eng->pool, 2 * eng->cfg.n_layers, arkm_rollback_layer_worker_q18, &rj);
        for (int hi = 0; hi < 2; ++hi) {
            if (eng->use_swork_i16) arkm_hemi_sync_i32_to_i16(&eng->hemi[hi], eng->cfg.n_layers);
            memcpy(eng->hemi[hi].prev_ln1_work, eng->hemi[hi].prev_ln1_core, pln_sz);
            memcpy(eng->hemi[hi].conv_work, eng->hemi[hi].conv_core, cnv_sz);
        }
    } else {
        for (int hi = 0; hi < 2; ++hi) {
            ArkHemiQ18* h = &eng->hemi[hi];
            size_t nb = h->total_wkv_elems * sizeof(int32_t);
            size_t nb16 = h->total_wkv_elems * sizeof(int16_t);
            size_t nrs = h->total_wkv_rows;
            if (op_code == 0) {
                if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                    memset(h->s_work_i16, 0, nb16);
                    memset(h->s_work_rsh, 0, nrs);
                } else {
                    memset(h->s_work, 0, nb);
                }
                if (h->s_scar) memset(h->s_scar, 0, nb);
                memset(h->prev_ln1_work, 0, pln_sz);
                memset(h->conv_work, 0, cnv_sz);
            } else if (op_code == 1) {
                if (!h->prev_ln1_pad) h->prev_ln1_pad = (int32_t*)arkm_alloc_aligned(pln_sz, 64u);
                if (!h->conv_pad)     h->conv_pad     = (int32_t*)arkm_alloc_aligned(cnv_sz, 64u);
                if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                    if (!h->s_pad_i16) h->s_pad_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
                    if (!h->s_pad_rsh) h->s_pad_rsh = (uint8_t*)arkm_alloc_aligned(nrs, 64u);
                    if (!h->s_pad_i16 || !h->s_pad_rsh || !h->prev_ln1_pad || !h->conv_pad) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_pad_i16, h->s_work_i16, nb16);
                    memcpy(h->s_pad_rsh, h->s_work_rsh, nrs);
                } else {
                    if (!h->s_pad) h->s_pad = (int32_t*)arkm_alloc_aligned(nb, 64u);
                    if (!h->s_pad || !h->prev_ln1_pad || !h->conv_pad) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_pad, h->s_work, nb);
                }
                memcpy(h->prev_ln1_pad, h->prev_ln1_work, pln_sz);
                memcpy(h->conv_pad, h->conv_work, cnv_sz);
            } else if (op_code == 2) {
                if (eng->use_swork_i16 && h->s_pad_i16 && h->s_pad_rsh && h->s_work_i16 && h->s_work_rsh) {
                    memcpy(h->s_work_i16, h->s_pad_i16, nb16);
                    memcpy(h->s_work_rsh, h->s_pad_rsh, nrs);
                    memcpy(h->prev_ln1_work, h->prev_ln1_pad, pln_sz);
                    memcpy(h->conv_work, h->conv_pad, cnv_sz);
                } else if (h->s_pad) {
                    memcpy(h->s_work, h->s_pad, nb);
                    memcpy(h->prev_ln1_work, h->prev_ln1_pad, pln_sz);
                    memcpy(h->conv_work, h->conv_pad, cnv_sz);
                }
                if (h->s_scar) memset(h->s_scar, 0, nb);
            } else if (op_code == 3) {
                if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                    if (!h->s_core_i16) h->s_core_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
                    if (!h->s_core_rsh) h->s_core_rsh = (uint8_t*)arkm_alloc_aligned(nrs, 64u);
                    if (!h->s_core_i16 || !h->s_core_rsh) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_core_i16, h->s_work_i16, nb16);
                    memcpy(h->s_core_rsh, h->s_work_rsh, nrs);
                } else {
                    memcpy(h->s_core, h->s_work, nb);
                }
                memcpy(h->prev_ln1_core, h->prev_ln1_work, pln_sz);
                memcpy(h->conv_core, h->conv_work, cnv_sz);
            } else if (op_code == 5) {
                if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                    if (!h->s_core_i16) h->s_core_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
                    if (!h->s_core_rsh) h->s_core_rsh = (uint8_t*)arkm_alloc_aligned(nrs, 64u);
                    if (!h->s_core_i16 || !h->s_core_rsh) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_core_i16, h->s_work_i16, nb16);
                    memcpy(h->s_core_rsh, h->s_work_rsh, nrs);
                } else {
                    memcpy(h->s_core, h->s_work, nb);
                }
                if (h->s_scar) memset(h->s_scar, 0, nb);
                memcpy(h->prev_ln1_core, h->prev_ln1_work, pln_sz);
                memcpy(h->conv_core, h->conv_work, cnv_sz);
            } else if (op_code == 6) {
                if (!h->prev_ln1_pad_ag) h->prev_ln1_pad_ag = (int32_t*)arkm_alloc_aligned(pln_sz, 64u);
                if (!h->conv_pad_ag)     h->conv_pad_ag     = (int32_t*)arkm_alloc_aligned(cnv_sz, 64u);
                if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                    if (!h->s_pad_ag_i16) h->s_pad_ag_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
                    if (!h->s_pad_ag_rsh) h->s_pad_ag_rsh = (uint8_t*)arkm_alloc_aligned(nrs, 64u);
                    if (!h->s_pad_ag_i16 || !h->s_pad_ag_rsh || !h->prev_ln1_pad_ag || !h->conv_pad_ag) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_pad_ag_i16, h->s_work_i16, nb16);
                    memcpy(h->s_pad_ag_rsh, h->s_work_rsh, nrs);
                } else {
                    if (!h->s_pad_ag) h->s_pad_ag = (int32_t*)arkm_alloc_aligned(nb, 64u);
                    if (!h->s_pad_ag || !h->prev_ln1_pad_ag || !h->conv_pad_ag) return ARK_MOSAIC_ERR_OOM;
                    memcpy(h->s_pad_ag, h->s_work, nb);
                }
                memcpy(h->prev_ln1_pad_ag, h->prev_ln1_work, pln_sz);
                memcpy(h->conv_pad_ag, h->conv_work, cnv_sz);
            } else if (op_code == 7) {
                if (eng->use_swork_i16 && h->s_pad_ag_i16 && h->s_pad_ag_rsh && h->s_work_i16 && h->s_work_rsh) {
                    memcpy(h->s_work_i16, h->s_pad_ag_i16, nb16);
                    memcpy(h->s_work_rsh, h->s_pad_ag_rsh, nrs);
                    memcpy(h->prev_ln1_work, h->prev_ln1_pad_ag, pln_sz);
                    memcpy(h->conv_work, h->conv_pad_ag, cnv_sz);
                } else if (h->s_pad_ag) {
                    memcpy(h->s_work, h->s_pad_ag, nb);
                    memcpy(h->prev_ln1_work, h->prev_ln1_pad_ag, pln_sz);
                    memcpy(h->conv_work, h->conv_pad_ag, cnv_sz);
                }
                if (h->s_scar) memset(h->s_scar, 0, nb);
            } else if (op_code == 8) {
                arkm_free_aligned(h->s_spec); h->s_spec = NULL;
                arkm_free_aligned(h->s_scar); h->s_scar = NULL;
                arkm_free_aligned(h->s_pad);  h->s_pad  = NULL;
                arkm_free_aligned(h->s_pad_ag); h->s_pad_ag = NULL;
                arkm_free_aligned(h->s_spec_i16); h->s_spec_i16 = NULL; arkm_free_aligned(h->s_spec_rsh); h->s_spec_rsh = NULL;
                arkm_free_aligned(h->s_pad_i16);  h->s_pad_i16  = NULL; arkm_free_aligned(h->s_pad_rsh);  h->s_pad_rsh  = NULL;
                arkm_free_aligned(h->s_pad_ag_i16); h->s_pad_ag_i16 = NULL; arkm_free_aligned(h->s_pad_ag_rsh); h->s_pad_ag_rsh = NULL;
                arkm_free_aligned(h->prev_ln1_spec); h->prev_ln1_spec = NULL;
                arkm_free_aligned(h->prev_ln1_pad); h->prev_ln1_pad = NULL;
                arkm_free_aligned(h->prev_ln1_pad_ag); h->prev_ln1_pad_ag = NULL;
                arkm_free_aligned(h->conv_spec); h->conv_spec = NULL;
                arkm_free_aligned(h->conv_pad); h->conv_pad = NULL;
                arkm_free_aligned(h->conv_pad_ag); h->conv_pad_ag = NULL;
                for (int pt = 0; pt < ARKM_MAX_PAD_TIERS; ++pt) {
                    arkm_free_aligned(h->s_pad_t[pt]); h->s_pad_t[pt] = NULL;
                    arkm_free_aligned(h->s_pad_t_i16[pt]); h->s_pad_t_i16[pt] = NULL;
                    arkm_free_aligned(h->s_pad_t_rsh[pt]); h->s_pad_t_rsh[pt] = NULL;
                    arkm_free_aligned(h->prev_ln1_pad_t[pt]); h->prev_ln1_pad_t[pt] = NULL;
                    arkm_free_aligned(h->conv_pad_t[pt]); h->conv_pad_t[pt] = NULL;
                }
            }
        }
    }
    return (int64_t)(arkm_now_us() - t0);
}

/* `arkond v3.23`: Multi-tier lazy `SFT pad_id=10` slot save/load (`slot_idx in [0..4]`, both `int32` & `s_work_i16`)! */
ARKM_API int64_t arkond_mosaic_q18_pad_slot_op_us(void* handle, int32_t slot_idx, int32_t is_save) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    if (slot_idx < 0 || slot_idx >= ARKM_MAX_PAD_TIERS) return ARK_MOSAIC_ERR_BOUNDS;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    arkm_flush_pending_r(eng);
    uint64_t t0 = arkm_now_us();
    size_t pln_sz = (size_t)eng->cfg.n_layers * (size_t)eng->cfg.d_model * sizeof(int32_t);
    size_t cnv_sz = (size_t)eng->cfg.n_layers * 3u * (size_t)eng->cfg.d_model * sizeof(int32_t);
    for (int hi = 0; hi < 2; ++hi) {
        ArkHemiQ18* h = &eng->hemi[hi];
        size_t nb = h->total_wkv_elems * sizeof(int32_t);
        size_t nb16 = h->total_wkv_elems * sizeof(int16_t);
        size_t nrs = h->total_wkv_rows;
        if (is_save) {
            if (!h->prev_ln1_pad_t[slot_idx]) h->prev_ln1_pad_t[slot_idx] = (int32_t*)arkm_alloc_aligned(pln_sz, 64u);
            if (!h->conv_pad_t[slot_idx])     h->conv_pad_t[slot_idx]     = (int32_t*)arkm_alloc_aligned(cnv_sz, 64u);
            if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
                if (!h->s_pad_t_i16[slot_idx]) h->s_pad_t_i16[slot_idx] = (int16_t*)arkm_alloc_aligned(nb16, 64u);
                if (!h->s_pad_t_rsh[slot_idx]) h->s_pad_t_rsh[slot_idx] = (uint8_t*)arkm_alloc_aligned(nrs, 64u);
                if (!h->s_pad_t_i16[slot_idx] || !h->s_pad_t_rsh[slot_idx] || !h->prev_ln1_pad_t[slot_idx] || !h->conv_pad_t[slot_idx]) {
                    return ARK_MOSAIC_ERR_OOM;
                }
                memcpy(h->s_pad_t_i16[slot_idx], h->s_work_i16, nb16);
                memcpy(h->s_pad_t_rsh[slot_idx], h->s_work_rsh, nrs);
            } else {
                if (!h->s_pad_t[slot_idx]) h->s_pad_t[slot_idx] = (int32_t*)arkm_alloc_aligned(nb, 64u);
                if (!h->s_pad_t[slot_idx] || !h->prev_ln1_pad_t[slot_idx] || !h->conv_pad_t[slot_idx]) {
                    return ARK_MOSAIC_ERR_OOM;
                }
                memcpy(h->s_pad_t[slot_idx], h->s_work, nb);
            }
            memcpy(h->prev_ln1_pad_t[slot_idx], h->prev_ln1_work, pln_sz);
            memcpy(h->conv_pad_t[slot_idx], h->conv_work, cnv_sz);
        } else {
            if (eng->use_swork_i16) {
                if (!h->s_pad_t_i16[slot_idx] || !h->s_pad_t_rsh[slot_idx] || !h->prev_ln1_pad_t[slot_idx] || !h->conv_pad_t[slot_idx] ||
                    !h->s_work_i16 || !h->s_work_rsh) {
                    return ARK_MOSAIC_ERR_BOUNDS;
                }
                memcpy(h->s_work_i16, h->s_pad_t_i16[slot_idx], nb16);
                memcpy(h->s_work_rsh, h->s_pad_t_rsh[slot_idx], nrs);
            } else {
                if (!h->s_pad_t[slot_idx] || !h->prev_ln1_pad_t[slot_idx] || !h->conv_pad_t[slot_idx]) {
                    return ARK_MOSAIC_ERR_BOUNDS;
                }
                memcpy(h->s_work, h->s_pad_t[slot_idx], nb);
            }
            memcpy(h->prev_ln1_work, h->prev_ln1_pad_t[slot_idx], pln_sz);
            memcpy(h->conv_work, h->conv_pad_t[slot_idx], cnv_sz);
            if (h->s_scar) memset(h->s_scar, 0, nb);
        }
    }
    return (int64_t)(arkm_now_us() - t0);
}

/* Batched `T`-Token Single-Hemisphere Layer Step in Pure `Q14.18` (`0` FP!) */
static void arkm_step_hemi_layer_batch_q18(
    ArkBilateralEngineQ18* eng,
    ArkHemiQ18* h,
    int32_t li,
    int32_t T,
    int32_t* x_io,
    int32_t* vf_io,
    const int32_t* origin_tr_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18 /* NEW Sprint 2: `B9/B10` Step-Commit slot 4! */
) {
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkLayerQ18* lw = &h->layers[li];
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model;

    int64_t dom_sc64 = ARKM_Q18_ONE - (int64_t)gate_v3_q18 - (int64_t)gate_agentic_q18 - (int64_t)gate_step_commit_q18;
    int32_t dom_scale_q18 = (dom_sc64 > 0LL) ? (int32_t)dom_sc64 : 0;

    int active_brick[ARKM_MAX_BRICKS] = { 0, 0, 0, 0, 0 };
    for (int32_t t = 0; t < T; ++t) {
        int32_t* bwt = ws->bw + (size_t)t * ARKM_MAX_BRICKS;
        memset(bwt, 0, ARKM_MAX_BRICKS * sizeof(int32_t));
        if (dom_scale_q18 > 4 && lw->rw_dom && lw->rbb_dom) {
            int32_t rl[3];
            arkm_dense_matvec_q18(x_io + (size_t)t * (size_t)dm, lw->rw_dom, dm, 3, rl);
            int32_t m0 = rl[0] + lw->rbb_dom[0], m1 = rl[1] + lw->rbb_dom[1], m2 = rl[2] + lw->rbb_dom[2];
            int32_t mx = (m0 > m1) ? ((m0 > m2) ? m0 : m2) : ((m1 > m2) ? m1 : m2);
            int64_t e0 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m0) >> 2);
            int64_t e1 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m1) >> 2);
            int64_t e2 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m2) >> 2);
            int64_t es = e0 + e1 + e2;
            if (es <= 0LL) es = 1LL;
            bwt[0] = arkm_mul_q18(dom_scale_q18, hal_div_q18_i64(e1, es));
            bwt[1] = arkm_mul_q18(dom_scale_q18, hal_div_q18_i64(e2, es));
        }
        bwt[2] = gate_v3_q18;
        bwt[3] = gate_agentic_q18;
        bwt[4] = gate_step_commit_q18;
        for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
            if (lw->br_loaded[mi] && bwt[mi] > 4) active_brick[mi] = 1;
        }
    }

    int32_t* pln1 = h->prev_ln1_work + (size_t)li * (size_t)dm;
    for (int32_t t = 0; t < T; ++t) {
        size_t off = (size_t)t * (size_t)dm;
        arkm_layernorm_q18(x_io + off, lw->ln1_w, lw->ln1_b, dm, 42950LL, ws->ln1 + off);
        const int32_t* prev_p = (t == 0) ? pln1 : (ws->ln1 + off - (size_t)dm);
        const int32_t* cur_p = ws->ln1 + off;
        for (int32_t i = 0; i < dm; ++i) {
            int32_t xx = prev_p[i] - cur_p[i];
            ws->xr[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[0 * dm + i]);
            ws->xw[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[1 * dm + i]);
            ws->xk[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[2 * dm + i]);
            ws->xv[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[3 * dm + i]);
            ws->xa[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[4 * dm + i]);
            ws->xg[off + i] = cur_p[i] + arkm_mul_q18(xx, lw->x_mix[5 * dm + i]);
        }
    }
    memcpy(pln1, ws->ln1 + (size_t)(T - 1) * (size_t)dm, (size_t)dm * sizeof(int32_t));

    int has_any_tm = 0;
    for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
        if (active_brick[mi]) {
            int64_t gsum = (int64_t)(lw->br_gamma_tm_q18[mi][0] >= 0 ? lw->br_gamma_tm_q18[mi][0] : -lw->br_gamma_tm_q18[mi][0])
                         + (int64_t)(lw->br_gamma_tm_q18[mi][1] >= 0 ? lw->br_gamma_tm_q18[mi][1] : -lw->br_gamma_tm_q18[mi][1])
                         + (int64_t)(lw->br_gamma_tm_q18[mi][2] >= 0 ? lw->br_gamma_tm_q18[mi][2] : -lw->br_gamma_tm_q18[mi][2]);
            if (gsum > 2LL) { has_any_tm = 1; break; }
        }
    }
    /* `arkond v3.13`: For `T==1`, fuse `W_r, W_k, W_v` + `P_down(xr/xk/xv)` into 1 barrier (reuses `tbl_groups` 2x, `-42` barriers/tok!) */
    if (has_any_tm && T == 1 && lw->P_down.w_tiles && lw->P_up.w_tiles) {
        size_t tdb = (size_t)c->d_bus;
        const ArkPowerMatQ18* mats6[6] = { &lw->W_r, &lw->W_k, &lw->W_v, &lw->P_down, &lw->P_down, &lw->P_down };
        const int32_t* xs6[6] = { ws->xr, ws->xk, ws->xv, ws->xr, ws->xk, ws->xv };
        const int32_t rs6[6] = { 20, 20, 20, 20, 20, 20 };
        const int32_t zs6[6] = { 1, 1, 1, 1, 1, 1 };
        int32_t* ys6[6] = { ws->r, ws->k, ws->v, ws->b_tm_rms3, ws->b_tm_rms3 + tdb, ws->b_tm_rms3 + 2u * tdb };
        arkm_exec_power_bundle_v4_q18(eng, 6, mats6, xs6, 1, rs6, zs6, ys6);
    } else {
        arkm_exec_power_rkv3_batch_q18(eng, &lw->W_r, &lw->W_k, &lw->W_v, ws->xr, ws->xk, ws->xv, T, ws->r, ws->k, ws->v);
    }

    if (has_any_tm && lw->P_down.w_tiles && lw->P_up.w_tiles) {
        /* `arkond v3.4`: TRUE single-weight-read `P_down([xr; xk; xv])` (`3x -> 1x` weight reads!) for `T > 1`
         * AND TRUE single-weight-read `P_up(all active brick TimeMix sockets)` (`6x..12x -> 1x` weight reads, `0` bits diff!). */
        size_t tdm = (size_t)T * (size_t)dm;
        size_t tdb = (size_t)T * (size_t)c->d_bus;
        if (T > 1) {
            memcpy(ws->b_pdown_in3,           ws->xr, tdm * sizeof(int32_t));
            memcpy(ws->b_pdown_in3 + tdm,     ws->xk, tdm * sizeof(int32_t));
            memcpy(ws->b_pdown_in3 + 2 * tdm, ws->xv, tdm * sizeof(int32_t));
            arkm_exec_power_batch_q18(eng, &lw->P_down, ws->b_pdown_in3, 3 * T, 20, 1, ws->b_tm_rms3);
        }
        const int32_t* x_in_b[3] = { ws->b_tm_rms3, ws->b_tm_rms3 + tdb, ws->b_tm_rms3 + 2 * tdb };
        int32_t* rkv_out[3] = { ws->r, ws->k, ws->v };

        int32_t sock_mi[ARKM_MAX_BRICKS * 3], sock_ci[ARKM_MAX_BRICKS * 3], n_sock = 0;
        const ArkPowerMatQ18* mA[ARKM_MAX_BRICKS * 3]; const int32_t* xA[ARKM_MAX_BRICKS * 3];
        int32_t rA[ARKM_MAX_BRICKS * 3], zA[ARKM_MAX_BRICKS * 3]; int32_t* yA[ARKM_MAX_BRICKS * 3];
        const ArkPowerMatQ18* mB[ARKM_MAX_BRICKS * 3]; const int32_t* xB[ARKM_MAX_BRICKS * 3];
        int32_t rB[ARKM_MAX_BRICKS * 3], zB[ARKM_MAX_BRICKS * 3]; int32_t* yB[ARKM_MAX_BRICKS * 3];
        for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
            if (!active_brick[mi]) continue;
            for (int ci = 0; ci < 3; ++ci) {
                int32_t gt_c = lw->br_gamma_tm_q18[mi][ci];
                if (gt_c > -2 && gt_c < 2) continue;
                int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_sock * (size_t)T * 32u;
                int32_t* out_k = ws->b_tm_out3 + (size_t)n_sock * tdb;
                mA[n_sock] = &lw->br_tm_A[mi][ci]; xA[n_sock] = x_in_b[ci]; rA[n_sock] = 20; zA[n_sock] = 1; yA[n_sock] = lat_k;
                mB[n_sock] = &lw->br_tm_B[mi][ci]; xB[n_sock] = lat_k;      rB[n_sock] = 20; zB[n_sock] = 1; yB[n_sock] = out_k;
                sock_mi[n_sock] = mi;
                sock_ci[n_sock] = ci;
                n_sock++;
            }
        }
        if (n_sock > 0) {
            /* `arkond v3.8`: FUSE ALL active bricks' TimeMix A & B into just 2 barriers total (0 bits diff!) */
            arkm_exec_power_bundle_v4_q18(eng, n_sock, mA, xA, T, rA, zA, yA);
            arkm_exec_power_bundle_v4_q18(eng, n_sock, mB, xB, T, rB, zB, yB);
            for (int32_t s = 0; s < n_sock; ++s) {
                int32_t* out_k = ws->b_tm_out3 + (size_t)s * tdb;
                int32_t* rms_dst = ws->b_pup_in + (size_t)s * tdb;
                for (int32_t t = 0; t < T; ++t) {
                    arkm_rms_unit_gain_q18(out_k + (size_t)t * (size_t)c->d_bus, c->d_bus, rms_dst + (size_t)t * (size_t)c->d_bus);
                }
            }
            arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_sock * T, 20, 1, ws->b_pup_out);
            for (int32_t s = 0; s < n_sock; ++s) {
                int32_t mi = sock_mi[s], ci = sock_ci[s];
                int32_t gt_c = lw->br_gamma_tm_q18[mi][ci];
                const int32_t* up_k = ws->b_pup_out + (size_t)s * tdm;
                for (int32_t t = 0; t < T; ++t) {
                    int32_t g_eff = arkm_mul_q18(ws->bw[(size_t)t * ARKM_MAX_BRICKS + mi], gt_c);
                    if (g_eff == 0) continue;
                    int32_t* dst = rkv_out[ci] + (size_t)t * (size_t)dm;
                    const int32_t* src = up_k + (size_t)t * (size_t)dm;
                    for (int32_t i = 0; i < dm; ++i) dst[i] = arkm_clamp_i32((int64_t)dst[i] + (int64_t)arkm_mul_q18(g_eff, src[i]));
                }
            }
        }
    }

    int32_t N = lw->head_dim, H = lw->n_heads;
    int32_t core_n = (3 * N) >> 2;
    int32_t lr = c->lora_r;

    {
        int32_t nc = 4;
        int32_t has_vf = (li == 0) ? 0 : 1;
        if (li == 0) {
            memcpy(vf_io, ws->v, (size_t)T * (size_t)dm * sizeof(int32_t));
        }
        if ((dm <= 2048 && lr <= 64) || T == 1) {
            ArkLora5JobQ18 lj = {
                lw, ws->xv, ws->xw, ws->xa, ws->xg, vf_io,
                ws->v, ws->wb, ws->a_g, ws->g_g, ws->dtr, ws->up_tmp,
                dm, lr, nc, T, has_vf
            };
            if (T == 1 && dm <= 2048 && lr <= 64 && (dm & 31) == 0 && !eng->force_scalar && arkm_pool_active_threads(eng->pool) >= 8) {
                arkm_pool_run_static(eng->pool, 8, arkm_lora5_split8_worker_q18, &lj);
            } else {
                int32_t total_l5 = T * nc;
                arkm_pool_run_static(eng->pool, total_l5, arkm_lora5_worker_q18, &lj);
            }
        } else {
            for (int32_t t = 0; t < T; ++t) {
                size_t off = (size_t)t * (size_t)dm;
                ArkLora5JobQ18 lj = {
                    lw, ws->xv + off, ws->xw + off, ws->xa + off, ws->xg + off, vf_io + off,
                    ws->v + off, ws->wb + off, ws->a_g + off, ws->g_g + off, ws->dtr + off, ws->up_tmp,
                    dm, lr, nc, 1, has_vf
                };
                arkm_pool_run_static(eng->pool, nc, arkm_lora5_worker_q18, &lj);
            }
        }
    }

    /* Multi-Head Fused Prep (`softplus`/`exp_neg`/`sigmoid`/`kk_norm` w/ cached `origin_gate`) + `Q14.18` `WKV-7` Scan */
    ArkWkvHeadJobQ18 wjob = {
        ws->r, ws->ks, ws->v, ws->aa, ws->bb, ws->d_all,
        h->s_work + h->layer_wkv_offset[li], ws->y_wkv, N, T, dm,
        lw, ws->k, ws->wb, ws->a_g, ws->dtr, origin_tr_q18,
        ws->ks, ws->aa, ws->bb, ws->d_all, core_n,
        (eng->use_swork_i16 && h->s_work_i16) ? (h->s_work_i16 + h->layer_wkv_offset[li]) : NULL,
        (eng->use_swork_i16 && h->s_work_rsh) ? (h->s_work_rsh + h->layer_wkv_row_offset[li]) : NULL
    };
    arkm_pool_run_static(eng->pool, H, arkm_wkv7_head_worker_q18, &wjob);
    if (eng->spec_rec_active && T == eng->spec_rec_K) {
        int32_t hi_id = (h == &eng->hemi[1]) ? 1 : 0;
        size_t rec_off = ((size_t)hi_id * (size_t)c->n_layers + (size_t)li) * (size_t)T * (size_t)dm;
        size_t rec_bytes = (size_t)T * (size_t)dm * sizeof(int32_t);
        memcpy(eng->spec_rec_ks    + rec_off, ws->ks,    rec_bytes);
        memcpy(eng->spec_rec_v     + rec_off, ws->v,     rec_bytes);
        memcpy(eng->spec_rec_aa    + rec_off, ws->aa,    rec_bytes);
        memcpy(eng->spec_rec_bb    + rec_off, ws->bb,    rec_bytes);
        memcpy(eng->spec_rec_d_all + rec_off, ws->d_all, rec_bytes);
        memcpy(eng->spec_rec_ln1   + rec_off, ws->ln1,   rec_bytes);
    }

    /* Torus Seam Rotation + Per-Head GroupNorm + `r_k` Bonus */
    for (int32_t t = 0; t < T; ++t) {
        size_t off = (size_t)t * (size_t)dm;
        int32_t* yw = ws->y_wkv + off;
        int32_t R = lw->torus_rows, Cg = lw->torus_cols;
        if (N >= 8 && lw->torus_Q64) {
            int32_t seam_new[64][8];
            for (int32_t rr = 0; rr < R; ++rr) {
                int32_t ru = (rr + R - 1) % R, rd = (rr + 1) % R;
                for (int32_t cc = 0; cc < Cg; ++cc) {
                    int32_t cl = (cc + Cg - 1) % Cg, cr = (cc + 1) % Cg;
                    const int32_t* s_u = yw + (ru * Cg + cc) * N;
                    const int32_t* s_d = yw + (rd * Cg + cc) * N;
                    const int32_t* s_l = yw + (rr * Cg + cl) * N;
                    const int32_t* s_r = yw + (rr * Cg + cr) * N;
                    const int32_t* s_c = yw + (rr * Cg + cc) * N;
                    int32_t nb[8];
                    for (int b = 0; b < 8; ++b) {
                        nb[b] = (int32_t)arkm_ashr64((int64_t)s_u[b] + s_d[b] + s_l[b] + s_r[b] + 2LL, 2);
                    }
                    int32_t h_id = rr * Cg + cc;
                    for (int j = 0; j < 8; ++j) {
                        int64_t rot_acc = 0LL;
                        for (int i = 0; i < 8; ++i) rot_acc += (int64_t)nb[i] * (int64_t)lw->torus_Q64[i * 8 + j];
                        int32_t rot_j = arkm_clamp_i32(arkm_ashr64(rot_acc + (1LL << 17), 18));
                        /* `0.9219544457 * 2^18 = 241685`, `0.3872983346 * 2^18 = 101528` */
                        int64_t sm = arkm_ashr64(241685LL * (int64_t)s_c[j] + 101528LL * (int64_t)rot_j + (1LL << 17), 18);
                        seam_new[h_id][j] = arkm_clamp_i32(sm);
                    }
                }
            }
            for (int32_t hd_i = 0; hd_i < H && hd_i < 64; ++hd_i) {
                memcpy(yw + hd_i * N, seam_new[hd_i], 8 * sizeof(int32_t));
            }
        }

        for (int32_t hd_i = 0; hd_i < H; ++hd_i) {
            int32_t base = hd_i * N;
            int32_t ygn_h[256];
            arkm_layernorm_q18(yw + base, lw->gn_w + base, lw->gn_b + base, N, 2748779LL, ygn_h);
            int64_t bon_acc = 0LL;
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                int32_t rk_p = arkm_mul_q18(ws->r[off + base + c_i], ws->ks[off + base + c_i]);
                bon_acc += (int64_t)rk_p * (int64_t)lw->r_k[base + c_i];
            }
            int32_t bon_q18 = arkm_clamp_i32(arkm_ashr64(bon_acc + (1LL << 17), 18));
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                int32_t idx = base + c_i;
                int32_t y_tot = arkm_clamp_i32((int64_t)ygn_h[c_i] + (int64_t)arkm_mul_q18(bon_q18, ws->v[off + idx]));
                ws->wo[off + idx] = arkm_mul_q18(y_tot, ws->g_g[off + idx]);
            }
        }
    }

    int has_wo_tm = 0;
    for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
        if (active_brick[mi] && (lw->br_gamma_tm_q18[mi][3] > 2 || lw->br_gamma_tm_q18[mi][3] < -2)) { has_wo_tm = 1; break; }
    }
    /* `arkond v3.3`: Fuse `W_o(wo)` + `P_down(wo)` into ONE shared-input barrier (`-42` barriers/token, 1 preshift)! */
    if (has_wo_tm && lw->P_down.w_tiles && lw->P_up.w_tiles) {
        const ArkPowerMatQ18* mats2[2] = { &lw->W_o, &lw->P_down };
        const int32_t* xs2[2] = { ws->wo, ws->wo };
        const int32_t rs2[2] = { 20, 20 };
        const int32_t zs2[2] = { 1, 1 };
        int32_t* ys2[2] = { ws->tmd, ws->b_wob };
        arkm_exec_power_bundle_v4_q18(eng, 2, mats2, xs2, T, rs2, zs2, ys2);
    } else {
        arkm_exec_power_batch_q18(eng, &lw->W_o, ws->wo, T, 20, 1, ws->tmd);
    }
    /* `arkond v3.13`: Bundle ALL active bricks' `wo_tm` A, B, and batched `P_up` into 3 calls total (`-84..252` barriers/tok!) */
    if (has_wo_tm && lw->P_down.w_tiles && lw->P_up.w_tiles) {
        size_t tdb = (size_t)T * (size_t)c->d_bus;
        size_t tdm = (size_t)T * (size_t)dm;
        int32_t wo_mi[ARKM_MAX_BRICKS], n_wo = 0;
        const ArkPowerMatQ18* mA3[ARKM_MAX_BRICKS]; const int32_t* xA3[ARKM_MAX_BRICKS]; int32_t rA3[ARKM_MAX_BRICKS], zA3[ARKM_MAX_BRICKS]; int32_t* yA3[ARKM_MAX_BRICKS];
        const ArkPowerMatQ18* mB3[ARKM_MAX_BRICKS]; const int32_t* xB3[ARKM_MAX_BRICKS]; int32_t rB3[ARKM_MAX_BRICKS], zB3[ARKM_MAX_BRICKS]; int32_t* yB3[ARKM_MAX_BRICKS];
        for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
            int32_t gt3 = lw->br_gamma_tm_q18[mi][3];
            if (!active_brick[mi] || (gt3 >= -2 && gt3 <= 2)) continue;
            int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_wo * (size_t)T * 32u;
            int32_t* out_k = ws->b_tm_out3 + (size_t)n_wo * tdb;
            mA3[n_wo] = &lw->br_tm_A[mi][3]; xA3[n_wo] = ws->b_wob; rA3[n_wo] = 20; zA3[n_wo] = 1; yA3[n_wo] = lat_k;
            mB3[n_wo] = &lw->br_tm_B[mi][3]; xB3[n_wo] = lat_k;     rB3[n_wo] = 20; zB3[n_wo] = 1; yB3[n_wo] = out_k;
            wo_mi[n_wo++] = mi;
        }
        if (n_wo > 0) {
            arkm_exec_power_bundle_v4_q18(eng, n_wo, mA3, xA3, T, rA3, zA3, yA3);
            arkm_exec_power_bundle_v4_q18(eng, n_wo, mB3, xB3, T, rB3, zB3, yB3);
            for (int32_t s = 0; s < n_wo; ++s) {
                int32_t* out_k = ws->b_tm_out3 + (size_t)s * tdb;
                int32_t* rms_dst = ws->b_pup_in + (size_t)s * tdb;
                for (int32_t t = 0; t < T; ++t) {
                    arkm_rms_unit_gain_q18(out_k + (size_t)t * (size_t)c->d_bus, c->d_bus, rms_dst + (size_t)t * (size_t)c->d_bus);
                }
            }
            arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_wo * T, 20, 1, ws->b_pup_out);
            for (int32_t s = 0; s < n_wo; ++s) {
                int32_t mi = wo_mi[s];
                int32_t gt3 = lw->br_gamma_tm_q18[mi][3];
                const int32_t* up_k = ws->b_pup_out + (size_t)s * tdm;
                for (int32_t t = 0; t < T; ++t) {
                    int32_t g3 = arkm_mul_q18(ws->bw[(size_t)t * ARKM_MAX_BRICKS + mi], gt3);
                    if (g3 == 0) continue;
                    int32_t* dst = ws->tmd + (size_t)t * (size_t)dm;
                    const int32_t* src = up_k + (size_t)t * (size_t)dm;
                    for (int32_t i = 0; i < dm; ++i) dst[i] = arkm_clamp_i32((int64_t)dst[i] + (int64_t)arkm_mul_q18(g3, src[i]));
                }
            }
        }
    }

    for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) {
        ws->h_mid[i] = arkm_clamp_i32((int64_t)x_io[i] + (int64_t)ws->tmd[i]);
    }

    if (lw->has_rosa && lw->W_rosa_down && lw->W_rosa_up && lw->W_rosa_gate) {
        for (int32_t t = 0; t < T; ++t) {
            if (rosa_valid_q18[t] <= 78643) continue; /* 0.30 * 2^18 */
            size_t off = (size_t)t * (size_t)dm;
            int32_t pt = (rosa_ptr_tok[t] < 0) ? 0 : ((rosa_ptr_tok[t] >= c->vocab_size) ? (c->vocab_size - 1) : rosa_ptr_tok[t]);
            arkm_lookup_emb_q18(h, pt, dm, ws->up_tmp);
            int64_t dg_acc = (int64_t)lw->b_rosa_gate_q18 << 18;
            for (int32_t i = 0; i < dm; ++i) {
                dg_acc += (int64_t)ws->h_mid[off + i] * (int64_t)lw->W_rosa_gate[i];
            }
            int32_t rg = arkm_sigmoid_q18(arkm_clamp_i32(arkm_ashr64(dg_acc + (1LL << 17), 18)));
            int32_t r_lat[64];
            arkm_dense_matvec_q18(ws->up_tmp, lw->W_rosa_down, dm, c->callosum_r, r_lat);
            arkm_dense_matvec_q18(r_lat, lw->W_rosa_up, c->callosum_r, dm, ws->up_tmp);
            for (int32_t i = 0; i < dm; ++i) {
                ws->h_mid[off + i] = arkm_clamp_i32((int64_t)ws->h_mid[off + i] + (int64_t)arkm_mul_q18(rg, ws->up_tmp[i]));
            }
        }
    }

    int32_t* cnv_l = h->conv_work + (size_t)li * 3u * (size_t)dm;
    for (int32_t t = 0; t < T; ++t) {
        size_t off = (size_t)t * (size_t)dm;
        arkm_layernorm_q18(ws->h_mid + off, lw->ln2_w, lw->ln2_b, dm, 42950LL, ws->ln2 + off);
        for (int32_t i = 0; i < dm; ++i) {
            int64_t cv = (int64_t)arkm_mul_q18(cnv_l[0 * dm + i], lw->conv_w[0 * dm + i])
                       + (int64_t)arkm_mul_q18(cnv_l[1 * dm + i], lw->conv_w[1 * dm + i])
                       + (int64_t)arkm_mul_q18(cnv_l[2 * dm + i], lw->conv_w[2 * dm + i])
                       + (int64_t)arkm_mul_q18(ws->ln2[off + i],  lw->conv_w[3 * dm + i]);
            ws->hc[off + i] = arkm_clamp_i32(cv);
            cnv_l[0 * dm + i] = cnv_l[1 * dm + i];
            cnv_l[1 * dm + i] = cnv_l[2 * dm + i];
            cnv_l[2 * dm + i] = ws->ln2[off + i];
        }
    }
    if (eng->spec_rec_active && T == eng->spec_rec_K) {
        int32_t hi_id = (h == &eng->hemi[1]) ? 1 : 0;
        size_t rec_off = ((size_t)hi_id * (size_t)c->n_layers + (size_t)li) * (size_t)T * (size_t)dm;
        size_t rec_bytes = (size_t)T * (size_t)dm * sizeof(int32_t);
        memcpy(eng->spec_rec_ln2 + rec_off, ws->ln2, rec_bytes);
    }

    /* `arkond v3.13`: Mega-fused FFN + Top-2 MoE for `T == 1` (`4` barriers -> `2` barriers/layer, `-84` barriers/tok!
     * `hc` `tbl_groups` built ONCE and reused across `W_ffn_sh_in + W_exp_in[e0] + W_exp_in[e1]`!) */
    int has_any_ff = 0;
    for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
        if (active_brick[mi] && (lw->br_gamma_ffn_q18[mi] > 2 || lw->br_gamma_ffn_q18[mi] < -2)) { has_any_ff = 1; break; }
    }
    if (T == 1) {
        int32_t rs_raw[ARKM_MAX_EXP], rs[ARKM_MAX_EXP], sel[ARKM_MAX_EXP];
        arkm_dense_matvec_q18(ws->hc, lw->W_router, dm, c->n_exp, rs_raw);
        for (int e = 0; e < c->n_exp; ++e) {
            rs[e] = arkm_sigmoid_q18(rs_raw[e]);
            sel[e] = rs[e] + lw->router_bias[e];
        }
        int e0 = 0, e1 = (c->n_exp > 1) ? 1 : 0;
        if (c->n_exp > 1 && sel[1] > sel[0]) { e0 = 1; e1 = 0; }
        for (int e = 2; e < c->n_exp; ++e) {
            if (sel[e] > sel[e0]) { e1 = e0; e0 = e; }
            else if (sel[e] > sel[e1]) { e1 = e; }
        }
        int64_t g_sum = (int64_t)rs[e0] + (int64_t)rs[e1] + 1LL;
        int32_t w0_g = hal_div_q18_i64(rs[e0], g_sum);
        int32_t w1_g = hal_div_q18_i64(rs[e1], g_sum);

        int32_t n_in4 = 3;
        const ArkPowerMatQ18* m_in4[4] = { &lw->W_ffn_sh_in, &lw->W_exp_in[e0], &lw->W_exp_in[e1], &lw->P_down };
        const int32_t* x_in4[4]        = { ws->hc,           ws->hc,            ws->hc,            ws->ln2 };
        const int32_t r_in4[4]         = { 20, 20, 20, 20 };
        const int32_t z_in4[4]         = { 1, 1, 1, 1 };
        int32_t* y_in4[4]              = { ws->sh_pre, ws->moe_pre, ws->moe_pre + c->d_ff_exp, ws->b_hb };
        if (has_any_ff && lw->P_down.w_tiles && lw->P_up.w_tiles) n_in4 = 4;
        arkm_exec_power_bundle_v4_q18(eng, n_in4, m_in4, x_in4, 1, r_in4, z_in4, y_in4);

        arkm_smooth_relu2_q18_to_q14(ws->sh_pre, c->d_ff_sh, ws->sh_act);
        arkm_smooth_relu2_q18_to_q14(ws->moe_pre, 2 * c->d_ff_exp, ws->moe_act);

        const ArkPowerMatQ18* m_out3[3] = { &lw->W_ffn_sh_out, &lw->W_exp_out[e0], &lw->W_exp_out[e1] };
        const int32_t* x_out3[3]        = { ws->sh_act, ws->moe_act, ws->moe_act + c->d_ff_exp };
        const int32_t r_out3[3]         = { 16, 16, 16 };
        const int32_t z_out3[3]         = { 1, 1, 1 };
        int32_t* y_out3[3]              = { ws->fo, ws->moe_out, ws->moe_out + dm };
        arkm_exec_power_bundle_v4_q18(eng, 3, m_out3, x_out3, 1, r_out3, z_out3, y_out3);

        for (int32_t i = 0; i < dm; ++i) {
            int64_t m_add = (int64_t)arkm_mul_q18(w0_g, ws->moe_out[i]) + (int64_t)arkm_mul_q18(w1_g, ws->moe_out[dm + i]);
            ws->fo[i] = arkm_clamp_i32((int64_t)ws->fo[i] + m_add);
        }
    } else {
        if (has_any_ff && lw->P_down.w_tiles && lw->P_up.w_tiles) {
            const ArkPowerMatQ18* mats2[2] = { &lw->W_ffn_sh_in, &lw->P_down };
            const int32_t* xs2[2] = { ws->hc, ws->ln2 };
            const int32_t rs2[2] = { 20, 20 };
            const int32_t zs2[2] = { 1, 1 };
            int32_t* ys2[2] = { ws->sh_pre, ws->b_hb };
            arkm_exec_power_bundle_v4_q18(eng, 2, mats2, xs2, T, rs2, zs2, ys2);
        } else {
            arkm_exec_power_batch_q18(eng, &lw->W_ffn_sh_in, ws->hc, T, 20, 1, ws->sh_pre);
        }
        arkm_smooth_relu2_q18_to_q14(ws->sh_pre, T * c->d_ff_sh, ws->sh_act);
        arkm_exec_power_batch_q18(eng, &lw->W_ffn_sh_out, ws->sh_act, T, 16, 1, ws->fo);

        int32_t t_e0[64], t_e1[64], t_w0[64], t_w1[64];
        for (int32_t t = 0; t < T; ++t) {
            int32_t rs_raw[ARKM_MAX_EXP], rs[ARKM_MAX_EXP], sel[ARKM_MAX_EXP];
            arkm_dense_matvec_q18(ws->hc + (size_t)t * (size_t)dm, lw->W_router, dm, c->n_exp, rs_raw);
            for (int e = 0; e < c->n_exp; ++e) {
                rs[e] = arkm_sigmoid_q18(rs_raw[e]);
                sel[e] = rs[e] + lw->router_bias[e];
            }
            int e0 = 0, e1 = (c->n_exp > 1) ? 1 : 0;
            if (c->n_exp > 1 && sel[1] > sel[0]) { e0 = 1; e1 = 0; }
            for (int e = 2; e < c->n_exp; ++e) {
                if (sel[e] > sel[e0]) { e1 = e0; e0 = e; }
                else if (sel[e] > sel[e1]) { e1 = e; }
            }
            int64_t g_sum = (int64_t)rs[e0] + (int64_t)rs[e1] + 1LL;
            t_e0[t] = e0; t_e1[t] = e1;
            t_w0[t] = hal_div_q18_i64(rs[e0], g_sum);
            t_w1[t] = hal_div_q18_i64(rs[e1], g_sum);
        }
        /* Store slot-0 & slot-1 outputs separately in `ws->b_tm_up3` (`3 * T * dm`) so final add matches
         * `fo + (mul(w0, out0) + mul(w1, out1))` to `0` differing bits even on `int32` saturation! */
        size_t tdm_m = (size_t)T * (size_t)dm;
        int32_t* slot0_out = ws->b_tm_up3;
        int32_t* slot1_out = ws->b_tm_up3 + tdm_m;
        for (int e = 0; e < c->n_exp; ++e) {
            int32_t tok_idx[128], tok_slot[128], cnt = 0;
            for (int32_t t = 0; t < T; ++t) {
                if (t_e0[t] == e) { tok_idx[cnt] = t; tok_slot[cnt] = 0; cnt++; }
                if (t_e1[t] == e) { tok_idx[cnt] = t; tok_slot[cnt] = 1; cnt++; }
            }
            if (cnt == 0) continue;
            for (int32_t c0 = 0; c0 < cnt; c0 += ws->T_cap) {
                int32_t cc = cnt - c0;
                if (cc > ws->T_cap) cc = ws->T_cap;
                for (int32_t k = 0; k < cc; ++k) {
                    memcpy(ws->moe_in + (size_t)k * (size_t)dm,
                           ws->hc + (size_t)tok_idx[c0 + k] * (size_t)dm,
                           (size_t)dm * sizeof(int32_t));
                }
                arkm_exec_power_batch_q18(eng, &lw->W_exp_in[e], ws->moe_in, cc, 20, 1, ws->moe_pre);
                arkm_smooth_relu2_q18_to_q14(ws->moe_pre, cc * c->d_ff_exp, ws->moe_act);
                arkm_exec_power_batch_q18(eng, &lw->W_exp_out[e], ws->moe_act, cc, 16, 1, ws->moe_out);
                for (int32_t k = 0; k < cc; ++k) {
                    int32_t t = tok_idx[c0 + k];
                    int32_t* dst = (tok_slot[c0 + k] == 0 ? slot0_out : slot1_out) + (size_t)t * (size_t)dm;
                    memcpy(dst, ws->moe_out + (size_t)k * (size_t)dm, (size_t)dm * sizeof(int32_t));
                }
            }
        }
        for (int32_t t = 0; t < T; ++t) {
            int32_t* fo_t = ws->fo + (size_t)t * (size_t)dm;
            const int32_t* o0 = slot0_out + (size_t)t * (size_t)dm;
            const int32_t* o1 = slot1_out + (size_t)t * (size_t)dm;
            int32_t w0_g = t_w0[t], w1_g = t_w1[t];
            for (int32_t i = 0; i < dm; ++i) {
                int64_t m_add = (int64_t)arkm_mul_q18(w0_g, o0[i]) + (int64_t)arkm_mul_q18(w1_g, o1[i]);
                fo_t[i] = arkm_clamp_i32((int64_t)fo_t[i] + m_add);
            }
        }
    }

    /* Active `Power-Brick` (`B1..B10`) FFN + `XOR-512` sign switch (`v3.8`: 4× fewer barriers via bundled U/V/W_in/W_out + single `P_up`!) */
    if (has_any_ff && lw->P_down.w_tiles && lw->P_up.w_tiles) {
        size_t tdb = (size_t)T * (size_t)c->d_bus;
        size_t tdm = (size_t)T * (size_t)dm;
        size_t tdbr = (size_t)T * (size_t)c->d_brick;
        int32_t ff_mi[ARKM_MAX_BRICKS], n_ff = 0;
        const ArkPowerMatQ18* mU[ARKM_MAX_BRICKS]; const int32_t* xU[ARKM_MAX_BRICKS]; int32_t rU[ARKM_MAX_BRICKS], zU[ARKM_MAX_BRICKS]; int32_t* yU[ARKM_MAX_BRICKS];
        const ArkPowerMatQ18* mV[ARKM_MAX_BRICKS]; const int32_t* xV[ARKM_MAX_BRICKS]; int32_t rV[ARKM_MAX_BRICKS], zV[ARKM_MAX_BRICKS]; int32_t* yV[ARKM_MAX_BRICKS];
        const ArkPowerMatQ18* mI[ARKM_MAX_BRICKS]; const int32_t* xI[ARKM_MAX_BRICKS]; int32_t rI[ARKM_MAX_BRICKS], zI[ARKM_MAX_BRICKS]; int32_t* yI[ARKM_MAX_BRICKS];
        const ArkPowerMatQ18* mO[ARKM_MAX_BRICKS]; const int32_t* xO[ARKM_MAX_BRICKS]; int32_t rO[ARKM_MAX_BRICKS], zO[ARKM_MAX_BRICKS]; int32_t* yO[ARKM_MAX_BRICKS];
        for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
            int32_t gff_m = lw->br_gamma_ffn_q18[mi];
            if (!active_brick[mi] || (gff_m >= -2 && gff_m <= 2)) continue;
            int32_t* x8_k  = ws->b_ff_x8  + (size_t)n_ff * (size_t)T * 8u;
            int32_t* zx_k  = ws->b_ff_zx  + (size_t)n_ff * tdb;
            int32_t* hbf_k = ws->b_ff_hbf + (size_t)n_ff * tdb;
            int32_t* pre_k = ws->b_ff_pre + (size_t)n_ff * tdbr;
            int32_t* act_k = ws->b_ff_act + (size_t)n_ff * tdbr;
            int32_t* out_k = ws->b_ff_out + (size_t)n_ff * tdb;
            mU[n_ff] = &lw->br_xor_U[mi]; xU[n_ff] = ws->b_hb; rU[n_ff] = 20; zU[n_ff] = 0; yU[n_ff] = x8_k;
            mV[n_ff] = &lw->br_xor_V[mi]; xV[n_ff] = x8_k;     rV[n_ff] = 20; zV[n_ff] = 0; yV[n_ff] = zx_k;
            mI[n_ff] = &lw->br_W_in[mi];  xI[n_ff] = hbf_k;    rI[n_ff] = 20; zI[n_ff] = 1; yI[n_ff] = pre_k;
            mO[n_ff] = &lw->br_W_out[mi]; xO[n_ff] = act_k;    rO[n_ff] = 16; zO[n_ff] = 1; yO[n_ff] = out_k;
            ff_mi[n_ff++] = mi;
        }
        if (n_ff > 0) {
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mU, xU, T, rU, zU, yU);
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mV, xV, T, rV, zV, yV);
            for (int32_t fi = 0; fi < n_ff; ++fi) {
                int32_t mi = ff_mi[fi];
                const int32_t* zx_k = ws->b_ff_zx + (size_t)fi * tdb;
                int32_t* hbf_k = ws->b_ff_hbf + (size_t)fi * tdb;
                for (int32_t t = 0; t < T; ++t) {
                    size_t ob = (size_t)t * (size_t)c->d_bus;
                    for (int32_t i = 0; i < c->d_bus; ++i) {
                        int32_t zb = lw->br_xor_b[mi] ? lw->br_xor_b[mi][i] : 0;
                        hbf_k[ob + i] = ((zx_k[ob + i] + zb) >= 0) ? ws->b_hb[ob + i] : -ws->b_hb[ob + i];
                    }
                }
            }
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mI, xI, T, rI, zI, yI);
            for (int32_t fi = 0; fi < n_ff; ++fi) {
                arkm_smooth_relu2_q18_to_q14(ws->b_ff_pre + (size_t)fi * tdbr, T * c->d_brick, ws->b_ff_act + (size_t)fi * tdbr);
            }
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mO, xO, T, rO, zO, yO);
            for (int32_t fi = 0; fi < n_ff; ++fi) {
                const int32_t* out_k = ws->b_ff_out + (size_t)fi * tdb;
                int32_t* rms_dst = ws->b_pup_in + (size_t)fi * tdb;
                for (int32_t t = 0; t < T; ++t) {
                    arkm_rms_unit_gain_q18(out_k + (size_t)t * (size_t)c->d_bus, c->d_bus, rms_dst + (size_t)t * (size_t)c->d_bus);
                }
            }
            arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_ff * T, 20, 1, ws->b_pup_out);
            for (int32_t fi = 0; fi < n_ff; ++fi) {
                int32_t mi = ff_mi[fi];
                int32_t gff_m = lw->br_gamma_ffn_q18[mi];
                const int32_t* up_k = ws->b_pup_out + (size_t)fi * tdm;
                for (int32_t t = 0; t < T; ++t) {
                    int32_t gff = arkm_mul_q18(ws->bw[(size_t)t * ARKM_MAX_BRICKS + mi], gff_m);
                    if (gff == 0) continue;
                    for (int32_t i = 0; i < dm; ++i) {
                        size_t ix = (size_t)t * (size_t)dm + (size_t)i;
                        ws->fo[ix] = arkm_clamp_i32((int64_t)ws->fo[ix] + (int64_t)arkm_mul_q18(gff, up_k[ix]));
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) {
        x_io[i] = arkm_clamp_i32((int64_t)ws->h_mid[i] + (int64_t)ws->fo[i]);
    }
}

/* Pure-Integer `Q14.18` Bayesian ROSA Log-Sum-Exp Mix & Bilateral Metacognitive Readout (`0` FP, UB-free `int64`!) */
/* Exact exhaustive-scan zero-domain thresholds for `hal_q14_18.c`:
 *   `arkon_exp_neg_q16_to_q24(u) == 0` for ALL `u >= 1159539` (`u = 17.6932`)
 *   `arkon_softplus_q16(-u) == 0`      for ALL `u >= 772452`  (`u = 11.7867`) */
#define ARKM_EXP_NEG_ZERO_Q16      1159539LL
#define ARKM_SOFTPLUS_NEG_ZERO_Q16  772452LL
#define ARKM_V_MAX_CHUNKS 8

static void arkm_compute_rosa_params_q18(
    const ArkHemiQ18* h, int32_t dm, int32_t V, const int32_t* xf_q18,
    int32_t mx_q18, int32_t lse_q18, int32_t rosa_ptr_tok, int32_t rosa_valid_q18,
    int32_t* out_rosa_on, int32_t* out_lam_q18, int32_t* out_l1m_q18, int32_t* out_ll_q18, int32_t* out_pt
) {
    int64_t max_lp_lm64 = (int64_t)mx_q18 - (int64_t)lse_q18;
    int32_t lam_q18 = 0, l1m_q18 = 0, ll_q18 = 0, pt = 0;
    int32_t rosa_on = (rosa_valid_q18 >= 32768 && h->w_rosa_shunt != NULL);
    if (rosa_on) {
        int64_t gr_acc = (int64_t)h->b_rosa_shunt_q18 * ARKM_Q18_ONE;
        for (int32_t i = 0; i < dm; ++i) gr_acc += (int64_t)xf_q18[i] * (int64_t)h->w_rosa_shunt[i];
        int32_t gr_q18 = arkm_clamp_i32(arkm_ashr64(gr_acc + (1LL << 17), 18));
        int32_t ord_b = (rosa_valid_q18 >= 229376) ? h->theta_rosa_q18[3]
                      : ((rosa_valid_q18 >= 163840) ? h->theta_rosa_q18[2]
                      : ((rosa_valid_q18 >= 98304)  ? h->theta_rosa_q18[1] : h->theta_rosa_q18[0]));
        int64_t u_lm64 = -max_lp_lm64;
        if (u_lm64 < 0LL) u_lm64 = 0LL;
        if (u_lm64 > 8LL * ARKM_Q18_ONE) u_lm64 = 8LL * ARKM_Q18_ONE;
        int32_t sp4_q18 = (int32_t)((int64_t)arkon_softplus_q16(arkm_ashr32(h->theta_rosa_q18[4], 2)) * 4LL);
        int64_t lam_lg64 = (int64_t)ord_b + (int64_t)gr_q18 + (int64_t)arkm_mul_q18(sp4_q18, (int32_t)(u_lm64 - 327680LL));
        if (lam_lg64 > 12LL * ARKM_Q18_ONE) lam_lg64 = 12LL * ARKM_Q18_ONE;
        if (lam_lg64 < -12LL * ARKM_Q18_ONE) lam_lg64 = -12LL * ARKM_Q18_ONE;
        int32_t lam_lg = (int32_t)lam_lg64;
        lam_q18 = arkm_sigmoid_q18(lam_lg);
        l1m_q18 = -((int32_t)((int64_t)arkon_softplus_q16(arkm_ashr32(lam_lg, 2)) * 4LL));
        ll_q18  = -((int32_t)((int64_t)arkon_softplus_q16(arkm_ashr32(-lam_lg, 2)) * 4LL));
        pt = (rosa_ptr_tok < 0) ? 0 : ((rosa_ptr_tok >= V) ? (V - 1) : rosa_ptr_tok);
    }
    *out_rosa_on = rosa_on; *out_lam_q18 = lam_q18; *out_l1m_q18 = l1m_q18; *out_ll_q18 = ll_q18; *out_pt = pt;
}

static void arkm_apply_rosa_bayesian_mix_q18(
    const ArkHemiQ18* h, int32_t dm, int32_t V,
    const int32_t* xf_q18, const int32_t* raw_logits_q18,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18,
    int32_t* out_lp_q18, int32_t* out_lam_q18, int32_t* out_ent_q18, int32_t* out_max_lp_q18
) {
    if (V <= 0) return;
    int32_t mx_q18 = raw_logits_q18[0];
    for (int32_t v = 1; v < V; ++v) if (raw_logits_q18[v] > mx_q18) mx_q18 = raw_logits_q18[v];

    int64_t se_q24 = 0LL;
    for (int32_t v = 0; v < V; ++v) {
        int64_t diff_q16 = arkm_ashr64(((int64_t)mx_q18 - (int64_t)raw_logits_q18[v]) + 2LL, 2);
        if (diff_q16 < ARKM_EXP_NEG_ZERO_Q16) se_q24 += arkon_exp_neg_q16_to_q24(diff_q16);
    }
    int64_t ln_se_q18 = arkm_ln_q24_to_q16(se_q24) * 4LL;
    int32_t lse_q18 = arkm_clamp_i32((int64_t)mx_q18 + ln_se_q18);

    int32_t rosa_on = 0, lam_q18 = 0, l1m_q18 = 0, ll_q18 = 0, pt = 0;
    arkm_compute_rosa_params_q18(h, dm, V, xf_q18, mx_q18, lse_q18, rosa_ptr_tok, rosa_valid_q18,
                                 &rosa_on, &lam_q18, &l1m_q18, &ll_q18, &pt);

    int64_t ent_acc_q18 = 0LL;
    int32_t mx_post = -2147483647;
    for (int32_t v = 0; v < V; ++v) {
        int64_t lpv64 = (int64_t)raw_logits_q18[v] - (int64_t)lse_q18;
        if (rosa_on) {
            lpv64 += (int64_t)l1m_q18;
            if (v == pt) {
                int64_t a64 = lpv64, b64 = (int64_t)ll_q18;
                int64_t m2 = (a64 > b64) ? a64 : b64;
                int64_t ad_q16 = arkm_ashr64((a64 >= b64) ? (a64 - b64) : (b64 - a64), 2);
                int64_t l1p = (ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL;
                lpv64 = m2 + l1p;
            }
        }
        int32_t lpv = arkm_clamp_i32(lpv64);
        out_lp_q18[v] = lpv;
        if (v == 0 || lpv > mx_post) mx_post = lpv;
        if (lpv > -16 * (int32_t)ARKM_Q18_ONE) {
            int64_t neg_lpv = (lpv < 0) ? -(int64_t)lpv : 0LL;
            int64_t neg_q16 = arkm_ashr64(neg_lpv, 2);
            if (neg_q16 < ARKM_EXP_NEG_ZERO_Q16) {
                int64_t p_q24 = arkon_exp_neg_q16_to_q24(neg_q16);
                ent_acc_q18 += arkm_ashr64(p_q24 * neg_lpv + (1LL << 23), 24);
            }
        }
    }
    *out_lam_q18 = lam_q18;
    *out_ent_q18 = arkm_clamp_i32(ent_acc_q18);
    *out_max_lp_q18 = mx_post;
}

typedef struct {
    int32_t *lgL, *lgR;
    int32_t *out_lp_mix;
    int32_t V, nc;
    int32_t mxL, mxR, lseL, lseR;
    int32_t rosaL, l1mL, llL, ptL;
    int32_t rosaR, l1mR, llR, ptR;
    int32_t log_sig_a, log_sig_na, tv, want_stats;
    int32_t mxL_ch[ARKM_V_MAX_CHUNKS], mxR_ch[ARKM_V_MAX_CHUNKS];
    int64_t seL_ch[ARKM_V_MAX_CHUNKS], seR_ch[ARKM_V_MAX_CHUNKS];
    int64_t entL_ch[ARKM_V_MAX_CHUNKS], entR_ch[ARKM_V_MAX_CHUNKS];
    int32_t mxpL_ch[ARKM_V_MAX_CHUNKS], mxpR_ch[ARKM_V_MAX_CHUNKS];
    int64_t jsd_ch[ARKM_V_MAX_CHUNKS];
    int32_t tv_lp_ch[ARKM_V_MAX_CHUNKS];
} ArkVFuseJobQ18;

static void arkm_vmax_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVFuseJobQ18* j = (ArkVFuseJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int32_t mL = j->lgL[v0], mR = j->lgR[v0];
    for (int32_t v = v0 + 1; v < v1; ++v) {
        if (j->lgL[v] > mL) mL = j->lgL[v];
        if (j->lgR[v] > mR) mR = j->lgR[v];
    }
    j->mxL_ch[ch] = mL; j->mxR_ch[ch] = mR;
}

static void arkm_vsumexp_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVFuseJobQ18* j = (ArkVFuseJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int64_t sL = 0LL, sR = 0LL, mL = (int64_t)j->mxL, mR = (int64_t)j->mxR;
    for (int32_t v = v0; v < v1; ++v) {
        int64_t dL = arkm_ashr64((mL - (int64_t)j->lgL[v]) + 2LL, 2);
        if (dL < ARKM_EXP_NEG_ZERO_Q16) sL += arkon_exp_neg_q16_to_q24(dL);
        int64_t dR = arkm_ashr64((mR - (int64_t)j->lgR[v]) + 2LL, 2);
        if (dR < ARKM_EXP_NEG_ZERO_Q16) sR += arkon_exp_neg_q16_to_q24(dR);
    }
    j->seL_ch[ch] = sL; j->seR_ch[ch] = sR;
}

static void arkm_vnorment_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVFuseJobQ18* j = (ArkVFuseJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int64_t eL = 0LL, eR = 0LL;
    int32_t mpL = -2147483647, mpR = -2147483647;
    const int32_t thr16 = -16 * (int32_t)ARKM_Q18_ONE;
    for (int32_t v = v0; v < v1; ++v) {
        int64_t lL = (int64_t)j->lgL[v] - (int64_t)j->lseL;
        if (j->rosaL) {
            lL += (int64_t)j->l1mL;
            if (v == j->ptL) {
                int64_t b = (int64_t)j->llL, m2 = (lL > b) ? lL : b;
                int64_t ad_q16 = arkm_ashr64((lL >= b) ? (lL - b) : (b - lL), 2);
                lL = m2 + ((ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL);
            }
        }
        int32_t vL = arkm_clamp_i32(lL);
        j->lgL[v] = vL;
        if (v == v0 || vL > mpL) mpL = vL;
        if (vL > thr16) {
            int64_t nl = (vL < 0) ? -(int64_t)vL : 0LL;
            int64_t nq = arkm_ashr64(nl, 2);
            if (nq < ARKM_EXP_NEG_ZERO_Q16) eL += arkm_ashr64(arkon_exp_neg_q16_to_q24(nq) * nl + (1LL << 23), 24);
        }

        int64_t lR = (int64_t)j->lgR[v] - (int64_t)j->lseR;
        if (j->rosaR) {
            lR += (int64_t)j->l1mR;
            if (v == j->ptR) {
                int64_t b = (int64_t)j->llR, m2 = (lR > b) ? lR : b;
                int64_t ad_q16 = arkm_ashr64((lR >= b) ? (lR - b) : (b - lR), 2);
                lR = m2 + ((ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL);
            }
        }
        int32_t vR = arkm_clamp_i32(lR);
        j->lgR[v] = vR;
        if (v == v0 || vR > mpR) mpR = vR;
        if (vR > thr16) {
            int64_t nr = (vR < 0) ? -(int64_t)vR : 0LL;
            int64_t nq = arkm_ashr64(nr, 2);
            if (nq < ARKM_EXP_NEG_ZERO_Q16) eR += arkm_ashr64(arkon_exp_neg_q16_to_q24(nq) * nr + (1LL << 23), 24);
        }
    }
    j->entL_ch[ch] = eL; j->entR_ch[ch] = eR;
    j->mxpL_ch[ch] = mpL; j->mxpR_ch[ch] = mpR;
}

static void arkm_vfuse_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVFuseJobQ18* j = (ArkVFuseJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int64_t jsd = 0LL;
    int32_t tv_lp = -30 * (int32_t)ARKM_Q18_ONE;
    const int32_t thr16 = -16 * (int32_t)ARKM_Q18_ONE;
    int64_t lsa = (int64_t)j->log_sig_a, lsna = (int64_t)j->log_sig_na;
    for (int32_t v = v0; v < v1; ++v) {
        int32_t lL = j->lgL[v], lR = j->lgR[v];
        int64_t a64 = lsa + (int64_t)lL, b64 = lsna + (int64_t)lR;
        int64_t m2 = (a64 > b64) ? a64 : b64;
        int64_t ad_q16 = arkm_ashr64((a64 >= b64) ? (a64 - b64) : (b64 - a64), 2);
        int64_t sp = (ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL;
        int32_t lmix = arkm_clamp_i32(m2 + sp);
        if (j->out_lp_mix) j->out_lp_mix[v] = lmix;
        if (v == j->tv) tv_lp = lmix;
        if (j->want_stats && (lL > thr16 || lR > thr16)) {
            int64_t nL = (lL < 0) ? -(int64_t)lL : 0LL, nR = (lR < 0) ? -(int64_t)lR : 0LL;
            int64_t pL = (arkm_ashr64(nL, 2) < ARKM_EXP_NEG_ZERO_Q16) ? arkon_exp_neg_q16_to_q24(arkm_ashr64(nL, 2)) : 0LL;
            int64_t pR = (arkm_ashr64(nR, 2) < ARKM_EXP_NEG_ZERO_Q16) ? arkon_exp_neg_q16_to_q24(arkm_ashr64(nR, 2)) : 0LL;
            int64_t pm = (pL + pR) >> 1;
            if (pm > 1LL) {
                int64_t lpm = arkm_ln_q24_to_q16(pm) * 4LL;
                jsd += arkm_ashr64(pL * ((int64_t)lL - lpm) + pR * ((int64_t)lR - lpm), 19);
            }
        }
    }
    j->jsd_ch[ch] = jsd;
    j->tv_lp_ch[ch] = tv_lp;
}

static void arkm_fuse_bilateral_logits_q18(
    const ArkBilateralEngineQ18* eng,
    int32_t dm, int32_t V,
    const int32_t* xfL, const int32_t* xfR,
    int32_t* lgL, int32_t* lgR,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18, int32_t target_tok_for_veto,
    int32_t* out_lp_mix_q18,
    int32_t* out_stats3_q18
) {
    if (dm <= 0 || dm > 2048 || V <= 0) return;
    const ArkHemiQ18 *hL = &eng->hemi[0], *hR = &eng->hemi[1];
    int32_t lamL = 0, lamR = 0, entL = 0, entR = 0, maxL = 0, maxR = 0;
    int32_t use_par = (V >= 4096 && eng->pool && arkm_pool_active_threads(eng->pool) > 1);
    ArkVFuseJobQ18 vj;
    memset(&vj, 0, sizeof(vj));
    if (use_par) {
        int32_t nc = arkm_pool_active_threads(eng->pool);
        if (nc > ARKM_V_MAX_CHUNKS) nc = ARKM_V_MAX_CHUNKS;
        vj.lgL = lgL; vj.lgR = lgR; vj.out_lp_mix = out_lp_mix_q18; vj.V = V; vj.nc = nc;
        arkm_pool_run_static(eng->pool, nc, arkm_vmax_worker_q18, &vj);
        int32_t mxL = vj.mxL_ch[0], mxR = vj.mxR_ch[0];
        for (int32_t ch = 1; ch < nc; ++ch) {
            if (vj.mxL_ch[ch] > mxL) mxL = vj.mxL_ch[ch];
            if (vj.mxR_ch[ch] > mxR) mxR = vj.mxR_ch[ch];
        }
        vj.mxL = mxL; vj.mxR = mxR;
        arkm_pool_run_static(eng->pool, nc, arkm_vsumexp_worker_q18, &vj);
        int64_t seL = 0LL, seR = 0LL;
        for (int32_t ch = 0; ch < nc; ++ch) { seL += vj.seL_ch[ch]; seR += vj.seR_ch[ch]; }
        vj.lseL = arkm_clamp_i32((int64_t)mxL + arkm_ln_q24_to_q16(seL) * 4LL);
        vj.lseR = arkm_clamp_i32((int64_t)mxR + arkm_ln_q24_to_q16(seR) * 4LL);
        arkm_compute_rosa_params_q18(hL, dm, V, xfL, mxL, vj.lseL, rosa_ptr_tok, rosa_valid_q18,
                                     &vj.rosaL, &lamL, &vj.l1mL, &vj.llL, &vj.ptL);
        arkm_compute_rosa_params_q18(hR, dm, V, xfR, mxR, vj.lseR, rosa_ptr_tok, rosa_valid_q18,
                                     &vj.rosaR, &lamR, &vj.l1mR, &vj.llR, &vj.ptR);
        arkm_pool_run_static(eng->pool, nc, arkm_vnorment_worker_q18, &vj);
        int64_t eL = 0LL, eR = 0LL;
        maxL = vj.mxpL_ch[0]; maxR = vj.mxpR_ch[0];
        for (int32_t ch = 0; ch < nc; ++ch) {
            eL += vj.entL_ch[ch]; eR += vj.entR_ch[ch];
            if (vj.mxpL_ch[ch] > maxL) maxL = vj.mxpL_ch[ch];
            if (vj.mxpR_ch[ch] > maxR) maxR = vj.mxpR_ch[ch];
        }
        entL = arkm_clamp_i32(eL); entR = arkm_clamp_i32(eR);
    } else {
        arkm_apply_rosa_bayesian_mix_q18(hL, dm, V, xfL, lgL, rosa_ptr_tok, rosa_valid_q18, lgL, &lamL, &entL, &maxL);
        arkm_apply_rosa_bayesian_mix_q18(hR, dm, V, xfR, lgR, rosa_ptr_tok, rosa_valid_q18, lgR, &lamR, &entR, &maxR);
    }

    int32_t xfLR_norm[4096];
    memcpy(xfLR_norm, xfL, (size_t)dm * sizeof(int32_t));
    memcpy(xfLR_norm + dm, xfR, (size_t)dm * sizeof(int32_t));
    arkm_rms_unit_gain_q18(xfLR_norm, 2 * dm, xfLR_norm);

    int64_t bal_acc = (int64_t)eng->b_fuse_q18 * ARKM_Q18_ONE;
    if (eng->w_fuse_q18) {
        for (int32_t i = 0; i < 2 * dm; ++i) {
            bal_acc += (int64_t)xfLR_norm[i] * (int64_t)eng->w_fuse_q18[i];
        }
    }
    int32_t pt = (rosa_ptr_tok < 0) ? 0 : ((rosa_ptr_tok >= V) ? (V - 1) : rosa_ptr_tok);
    int64_t d_ent64 = (int64_t)entR - (int64_t)entL;
    if (d_ent64 > 6LL * ARKM_Q18_ONE) d_ent64 = 6LL * ARKM_Q18_ONE;
    if (d_ent64 < -6LL * ARKM_Q18_ONE) d_ent64 = -6LL * ARKM_Q18_ONE;
    int64_t d_max64 = (int64_t)maxL - (int64_t)maxR;
    if (d_max64 > 6LL * ARKM_Q18_ONE) d_max64 = 6LL * ARKM_Q18_ONE;
    if (d_max64 < -6LL * ARKM_Q18_ONE) d_max64 = -6LL * ARKM_Q18_ONE;
    int64_t d_ptr64 = (int64_t)lgL[pt] - (int64_t)lgR[pt];
    if (d_ptr64 > 8LL * ARKM_Q18_ONE) d_ptr64 = 8LL * ARKM_Q18_ONE;
    if (d_ptr64 < -8LL * ARKM_Q18_ONE) d_ptr64 = -8LL * ARKM_Q18_ONE;

    int32_t mf[6] = {
        (int32_t)arkm_ashr64(d_ent64, 2),
        (int32_t)(d_max64 / 6LL),
        (int32_t)((int64_t)lamL - (int64_t)lamR),
        (int32_t)arkm_ashr64((int64_t)lamL + (int64_t)lamR, 1),
        (rosa_valid_q18 > 0) ? (int32_t)arkm_ashr64(d_ptr64, 3) : 0,
        (rosa_valid_q18 >= 183501) ? (int32_t)ARKM_Q18_ONE : 0
    };
    for (int k = 0; k < 6; ++k) bal_acc += (int64_t)mf[k] * (int64_t)eng->w_meta_q18[k];
    int32_t al_q18 = arkm_clamp_i32(arkm_ashr64(bal_acc + (1LL << 17), 18));
    if (al_q18 > 16 * (int32_t)ARKM_Q18_ONE) al_q18 = 16 * (int32_t)ARKM_Q18_ONE;
    if (al_q18 < -16 * (int32_t)ARKM_Q18_ONE) al_q18 = -16 * (int32_t)ARKM_Q18_ONE;
    int32_t log_sig_a  = -((int32_t)((int64_t)arkon_softplus_q16(arkm_ashr32(-al_q18, 2)) * 4LL));
    int32_t log_sig_na = -((int32_t)((int64_t)arkon_softplus_q16(arkm_ashr32(al_q18, 2)) * 4LL));

    int64_t jsd_q24 = 0LL;
    int32_t tv = (target_tok_for_veto >= 0 && target_tok_for_veto < V) ? target_tok_for_veto : 0;
    int32_t tv_lp_mix = -30 * (int32_t)ARKM_Q18_ONE;

    if (use_par) {
        vj.log_sig_a = log_sig_a; vj.log_sig_na = log_sig_na; vj.tv = tv; vj.want_stats = (out_stats3_q18 != NULL);
        arkm_pool_run_static(eng->pool, vj.nc, arkm_vfuse_worker_q18, &vj);
        for (int32_t ch = 0; ch < vj.nc; ++ch) {
            jsd_q24 += vj.jsd_ch[ch];
            int32_t v0 = (int32_t)(((int64_t)ch * V) / vj.nc);
            int32_t v1 = (int32_t)(((int64_t)(ch + 1) * V) / vj.nc);
            if (tv >= v0 && tv < v1) tv_lp_mix = vj.tv_lp_ch[ch];
        }
    } else {
        for (int32_t v = 0; v < V; ++v) {
            int32_t lL = lgL[v], lR = lgR[v];
            int64_t a64 = (int64_t)log_sig_a + (int64_t)lL;
            int64_t b64 = (int64_t)log_sig_na + (int64_t)lR;
            int64_t m2 = (a64 > b64) ? a64 : b64;
            int64_t ad_q16 = arkm_ashr64((a64 >= b64) ? (a64 - b64) : (b64 - a64), 2);
            int64_t sp = (ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL;
            int32_t lmix = arkm_clamp_i32(m2 + sp);
            if (out_lp_mix_q18) out_lp_mix_q18[v] = lmix;
            if (v == tv) tv_lp_mix = lmix;
            if (out_stats3_q18 && (lL > -16 * (int32_t)ARKM_Q18_ONE || lR > -16 * (int32_t)ARKM_Q18_ONE)) {
                int64_t nL = (lL < 0) ? -(int64_t)lL : 0LL, nR = (lR < 0) ? -(int64_t)lR : 0LL;
                int64_t pL_q24 = (arkm_ashr64(nL, 2) < ARKM_EXP_NEG_ZERO_Q16) ? arkon_exp_neg_q16_to_q24(arkm_ashr64(nL, 2)) : 0LL;
                int64_t pR_q24 = (arkm_ashr64(nR, 2) < ARKM_EXP_NEG_ZERO_Q16) ? arkon_exp_neg_q16_to_q24(arkm_ashr64(nR, 2)) : 0LL;
                int64_t pm_q24 = (pL_q24 + pR_q24) >> 1;
                if (pm_q24 > 1LL) {
                    int64_t lpm_q18 = arkm_ln_q24_to_q16(pm_q24) * 4LL;
                    jsd_q24 += arkm_ashr64(pL_q24 * ((int64_t)lL - lpm_q18) + pR_q24 * ((int64_t)lR - lpm_q18), 19);
                }
            }
        }
    }
    if (out_stats3_q18) {
        int64_t jsd_norm_q18 = (jsd_q24 > 0LL) ? ((jsd_q24 * ARKM_Q18_ONE) / ARKM_LN2_Q24) : 0LL;
        out_stats3_q18[0] = arkm_clamp_i32(jsd_norm_q18);
        out_stats3_q18[1] = arkm_clamp_i32(-(int64_t)lgR[tv]);
        out_stats3_q18[2] = arkm_clamp_i32(-(int64_t)tv_lp_mix);
    }
}

static void arkm_run_lm_head_one_hemi_q18(
    ArkBilateralEngineQ18* eng, const ArkHemiQ18* h,
    const int16_t* x16, const int8_t* x_lo, const int8_t* x_hi,
    int32_t use_sdot, int32_t inv_x, int32_t dm, int32_t V,
    int32_t pt_force, int32_t tv_force, int32_t* out_q18, int32_t* hi_buf
) {
    int32_t n_v_tiles = (V + 255) >> 8;
    if (eng->use_coarse4 && !eng->force_scalar && h->emb_c4_pack && h->emb_c4_qstep && h->emb_c4_rl2 &&
        hi_buf && dm >= 32 && (dm & 31) == 0 && n_v_tiles <= 512) {
        uint64_t x2_sum = 0ULL;
        for (int32_t i = 0; i < dm; ++i) x2_sum += (uint64_t)((int64_t)x16[i] * (int64_t)x16[i]);
        int32_t x_l2 = (int32_t)arkm_isqrt_ceil_u64(x2_sum);
        int32_t pt_c = (pt_force >= 0 && pt_force < V) ? pt_force : 0;
        int32_t tv_c = (tv_force >= 0 && tv_force < V) ? tv_force : 0;
        ArkLmCoarseJobQ18 cj;
        memset(&cj, 0, sizeof(cj));
        cj.emb_i8 = h->emb_i8; cj.c4_pack = h->emb_c4_pack;
        cj.c4_qstep = h->emb_c4_qstep; cj.c4_rl2 = h->emb_c4_rl2; cj.sc_q18 = h->emb_scale_q18;
        cj.x16 = x16; cj.x_lo = x_lo; cj.x_hi = x_hi;
        cj.use_sdot = use_sdot; cj.inv_x = inv_x; cj.x_l2 = x_l2; cj.dm = dm; cj.V = V;
        cj.pt_force = pt_c; cj.tv_force = tv_c;
        cj.out_q18 = out_q18; cj.hi_q18 = hi_buf;
        arkm_pool_run_static(eng->pool, n_v_tiles, arkm_lm_coarse4_pass1_worker, &cj);
        int32_t max_lo = cj.max_lo_tile[0];
        for (int32_t t = 1; t < n_v_tiles; ++t) if (cj.max_lo_tile[t] > max_lo) max_lo = cj.max_lo_tile[t];
        int64_t cut64 = (int64_t)max_lo - (ARKM_EXP_NEG_ZERO_Q16 * 4LL);
        cj.max_lo_cut = (cut64 < -2147483647LL) ? -2147483647 : (int32_t)cut64;
        arkm_pool_run_grain(eng->pool, n_v_tiles, 4, arkm_lm_coarse4_pass2_worker, &cj);
        uint64_t kept = 0ULL;
        for (int32_t t = 0; t < n_v_tiles; ++t) kept += (uint64_t)cj.kept_tile[t];
        eng->lm_coarse_kept_sum += kept;
        eng->lm_coarse_calls++;
        return;
    }
    int32_t sdot_flag = eng->force_scalar ? -1 : (arkon_q18_has_sdot_dotprod() ? 1 : 0);
    if (h == &eng->hemi[0]) {
        ArkLmHeadJobQ18 lmj = { h->emb_i8, NULL, h->emb_scale_q18, NULL, x16, NULL, x_lo, x_hi, NULL, NULL, sdot_flag, inv_x, 1, dm, V, out_q18, NULL, h->emb_i4_pack, NULL, h->emb_g32_qstep, NULL };
        arkm_pool_run_static(eng->pool, n_v_tiles, arkm_lm_head_tile256_worker_q18, &lmj);
    } else {
        ArkLmHeadJobQ18 lmj = { NULL, h->emb_i8, NULL, h->emb_scale_q18, NULL, x16, NULL, NULL, x_lo, x_hi, sdot_flag, 1, inv_x, dm, V, NULL, out_q18, NULL, h->emb_i4_pack, NULL, h->emb_g32_qstep };
        arkm_pool_run_static(eng->pool, n_v_tiles, arkm_lm_head_tile256_worker_q18, &lmj);
    }
}

static void arkm_compute_bilateral_readout_q18(
    ArkBilateralEngineQ18* eng,
    const int32_t* xL_raw, const int32_t* xR_raw,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18, int32_t target_tok_for_veto,
    int32_t* out_lp_mix_q18,
    int32_t* out_stats3_q18 /* `[jsd_q18, nllR_q18, nll_mix_q18]` if non-NULL */
) {
    const ArkMosaicConfigQ18* c = &eng->cfg;
    int32_t dm = c->d_model, V = c->vocab_size;
    if (dm <= 0 || dm > 2048 || V <= 0) return;
    ArkHemiQ18 *hL = &eng->hemi[0], *hR = &eng->hemi[1];

    int32_t xfL[2048], xfR[2048];
    arkm_layernorm_q18(xL_raw, hL->ln_out_w, hL->ln_out_b, dm, 42950LL, xfL);
    arkm_layernorm_q18(xR_raw, hR->ln_out_w, hR->ln_out_b, dm, 42950LL, xfR);

    /* Optional Continual Memory `ArkUnit2x2Cartridge` (`hal_jacobi_unit_v12.c`) residual modulation on first 64 dims */
    if (eng->unit_enabled && eng->unit_cart && dm >= 64 && eng->unit_cart->step_clock > 0U) {
        int32_t yg[64], doubt_q18 = 0, gate_q18 = 0, fusi_c = 0;
        (void)hal_unit2x2_query_q18(eng->unit_cart, xfL, yg, &doubt_q18, &gate_q18, &fusi_c);
        if (gate_q18 > 4096) {
            for (int i = 0; i < 64; ++i) xfL[i] = arkm_clamp_i32((int64_t)xfL[i] + (int64_t)arkm_ashr32(yg[i], 2));
        }
    }

    int16_t xL_i16[2048], xR_i16[2048];
    uint32_t mxL_u = 1u, mxR_u = 1u;
    for (int32_t i = 0; i < dm; ++i) {
        uint32_t aL = arkm_abs_u32(xfL[i]);
        uint32_t aR = arkm_abs_u32(xfR[i]);
        if (aL > mxL_u) mxL_u = aL;
        if (aR > mxR_u) mxR_u = aR;
    }
    int32_t mxL = (mxL_u > 2147483647u) ? 2147483647 : (int32_t)mxL_u;
    int32_t mxR = (mxR_u > 2147483647u) ? 2147483647 : (int32_t)mxR_u;
    for (int32_t i = 0; i < dm; ++i) {
        xL_i16[i] = (int16_t)(((int64_t)xfL[i] * 16384LL) / (int64_t)mxL_u);
        xR_i16[i] = (int16_t)(((int64_t)xfR[i] * 16384LL) / (int64_t)mxR_u);
    }

    int8_t xL_lo[2048], xL_hi[2048], xR_lo[2048], xR_hi[2048];
    int32_t use_sdot = arkon_q18_has_sdot_dotprod() && !eng->force_scalar && (hL->emb_i4_pack == NULL) && (hR->emb_i4_pack == NULL);
    if (use_sdot) {
        arkm_split_i16_to_i8_pair(xL_i16, dm, xL_lo, xL_hi);
        arkm_split_i16_to_i8_pair(xR_i16, dm, xR_lo, xR_hi);
    }
    int32_t n_v_tiles = (V + 255) >> 8;
    uint64_t _p_t0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (eng->use_coarse4 && !eng->force_scalar && hL->emb_c4_pack && hR->emb_c4_pack &&
        eng->lm_hi_L_q18 && eng->lm_hi_R_q18 && dm >= 32 && (dm & 31) == 0 && n_v_tiles <= 512) {
        arkm_run_lm_head_one_hemi_q18(eng, hL, xL_i16, use_sdot ? xL_lo : NULL, use_sdot ? xL_hi : NULL,
            use_sdot, mxL, dm, V, rosa_ptr_tok, target_tok_for_veto, eng->logits_L_q18, eng->lm_hi_L_q18);
        arkm_run_lm_head_one_hemi_q18(eng, hR, xR_i16, use_sdot ? xR_lo : NULL, use_sdot ? xR_hi : NULL,
            use_sdot, mxR, dm, V, rosa_ptr_tok, target_tok_for_veto, eng->logits_R_q18, eng->lm_hi_R_q18);
    } else {
        int32_t sdot_flag = eng->force_scalar ? -1 : (arkon_q18_has_sdot_dotprod() ? 1 : 0);
        ArkLmHeadJobQ18 lmj = {
            hL->emb_i8, hR->emb_i8, hL->emb_scale_q18, hR->emb_scale_q18,
            xL_i16, xR_i16,
            use_sdot ? xL_lo : NULL, use_sdot ? xL_hi : NULL,
            use_sdot ? xR_lo : NULL, use_sdot ? xR_hi : NULL,
            sdot_flag, mxL, mxR, dm, V, eng->logits_L_q18, eng->logits_R_q18,
            hL->emb_i4_pack, hR->emb_i4_pack, hL->emb_g32_qstep, hR->emb_g32_qstep
        };
        arkm_pool_run_static(eng->pool, n_v_tiles, arkm_lm_head_tile256_worker_q18, &lmj);
    }
    uint64_t _p_t1 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (eng->prof_enabled) eng->prof_lm_head_us += (_p_t1 - _p_t0);

    arkm_fuse_bilateral_logits_q18(
        eng, dm, V, xfL, xfR, eng->logits_L_q18, eng->logits_R_q18,
        rosa_ptr_tok, rosa_valid_q18, target_tok_for_veto, out_lp_mix_q18, out_stats3_q18);
    if (eng->prof_enabled) eng->prof_fuse_us += (arkm_now_us() - _p_t1);
}

/* `arkond v3.18`: Parallel single-hemi Bayesian ROSA mix (`0`-bit identical to `arkm_apply_rosa_bayesian_mix_q18`!)
 * Writes mixed log-probs directly to `out_lp_q18` leaving `raw_logits_q18` untouched for zero-recompute MISS fallback! */
typedef struct {
    const int32_t* raw_lg;
    int32_t* out_lp;
    int32_t V, nc, mx, lse, rosa_on, l1m, ll, pt, skip_ent;
    int32_t mx_ch[ARKM_V_MAX_CHUNKS];
    int64_t se_ch[ARKM_V_MAX_CHUNKS];
    int64_t ent_ch[ARKM_V_MAX_CHUNKS];
    int32_t mxp_ch[ARKM_V_MAX_CHUNKS];
    int32_t best_v_ch[ARKM_V_MAX_CHUNKS];
    int32_t sec_lp_ch[ARKM_V_MAX_CHUNKS];
} ArkVSingleJobQ18;

static void arkm_v1max_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVSingleJobQ18* j = (ArkVSingleJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int32_t m = j->raw_lg[v0];
    for (int32_t v = v0 + 1; v < v1; ++v) if (j->raw_lg[v] > m) m = j->raw_lg[v];
    j->mx_ch[ch] = m;
}

static void arkm_v1sumexp_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVSingleJobQ18* j = (ArkVSingleJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int64_t se = 0LL, mx = (int64_t)j->mx;
    for (int32_t v = v0; v < v1; ++v) {
        int64_t d = arkm_ashr64((mx - (int64_t)j->raw_lg[v]) + 2LL, 2);
        if (d < ARKM_EXP_NEG_ZERO_Q16) se += arkon_exp_neg_q16_to_q24(d);
    }
    j->se_ch[ch] = se;
}

static void arkm_v1norment_worker_q18(void* vctx, int32_t ch, ArkWorkerScratchV3* sc) {
    (void)sc;
    ArkVSingleJobQ18* j = (ArkVSingleJobQ18*)vctx;
    int32_t v0 = (int32_t)(((int64_t)ch * j->V) / j->nc);
    int32_t v1 = (int32_t)(((int64_t)(ch + 1) * j->V) / j->nc);
    int64_t ent = 0LL;
    int32_t mp = (-2147483647 - 1);
    int32_t sp = (-2147483647 - 1);
    int32_t bv = v0;
    const int32_t thr16 = -16 * (int32_t)ARKM_Q18_ONE;
    const int32_t do_ent = !j->skip_ent;
    for (int32_t v = v0; v < v1; ++v) {
        int64_t lpv64 = (int64_t)j->raw_lg[v] - (int64_t)j->lse;
        if (j->rosa_on) {
            lpv64 += (int64_t)j->l1m;
            if (v == j->pt) {
                int64_t b = (int64_t)j->ll, m2 = (lpv64 > b) ? lpv64 : b;
                int64_t ad_q16 = arkm_ashr64((lpv64 >= b) ? (lpv64 - b) : (b - lpv64), 2);
                lpv64 = m2 + ((ad_q16 < ARKM_SOFTPLUS_NEG_ZERO_Q16) ? ((int64_t)arkon_softplus_q16(-ad_q16) * 4LL) : 0LL);
            }
        }
        int32_t lpv = arkm_clamp_i32(lpv64);
        j->out_lp[v] = lpv;
        if (v == v0) {
            mp = lpv;
            bv = v;
        } else if (lpv > mp) {
            sp = mp;
            mp = lpv;
            bv = v;
        } else if (lpv > sp) {
            sp = lpv;
        }
        if (do_ent && lpv > thr16) {
            int64_t neg = (lpv < 0) ? -(int64_t)lpv : 0LL;
            int64_t nq = arkm_ashr64(neg, 2);
            if (nq < ARKM_EXP_NEG_ZERO_Q16) ent += arkm_ashr64(arkon_exp_neg_q16_to_q24(nq) * neg + (1LL << 23), 24);
        }
    }
    j->ent_ch[ch] = ent;
    j->mxp_ch[ch] = mp;
    j->best_v_ch[ch] = bv;
    j->sec_lp_ch[ch] = sp;
}

static void arkm_apply_rosa_bayesian_mix_mode1e_par_q18(
    const ArkBilateralEngineQ18* eng, const ArkHemiQ18* h, int32_t dm, int32_t V,
    const int32_t* xf_q18, const int32_t* raw_logits_q18,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18,
    int32_t* out_lp_q18, int32_t* out_lam_q18,
    int32_t* out_best_tok, int32_t* out_max_lp_q18, int32_t* out_second_lp_q18
) {
    if (V < 4096 || !eng->pool || arkm_pool_active_threads(eng->pool) <= 1) {
        int32_t dummy_ent = 0, mxp = 0;
        arkm_apply_rosa_bayesian_mix_q18(h, dm, V, xf_q18, raw_logits_q18, rosa_ptr_tok, rosa_valid_q18,
                                         out_lp_q18, out_lam_q18, &dummy_ent, &mxp);
        int32_t bv = 0, b1 = out_lp_q18[0], b2 = (-2147483647 - 1);
        for (int32_t v = 1; v < V; ++v) {
            int32_t lv = out_lp_q18[v];
            if (lv > b1) { b2 = b1; b1 = lv; bv = v; }
            else if (lv > b2) { b2 = lv; }
        }
        *out_best_tok = bv;
        *out_max_lp_q18 = b1;
        *out_second_lp_q18 = b2;
        return;
    }
    int32_t nc = arkm_pool_active_threads(eng->pool);
    if (nc > ARKM_V_MAX_CHUNKS) nc = ARKM_V_MAX_CHUNKS;
    ArkVSingleJobQ18 vj;
    memset(&vj, 0, sizeof(vj));
    vj.raw_lg = raw_logits_q18; vj.out_lp = out_lp_q18; vj.V = V; vj.nc = nc; vj.skip_ent = 1;
    arkm_pool_run_static(eng->pool, nc, arkm_v1max_worker_q18, &vj);
    int32_t mx = vj.mx_ch[0];
    for (int32_t ch = 1; ch < nc; ++ch) if (vj.mx_ch[ch] > mx) mx = vj.mx_ch[ch];
    vj.mx = mx;
    arkm_pool_run_static(eng->pool, nc, arkm_v1sumexp_worker_q18, &vj);
    int64_t se = 0LL;
    for (int32_t ch = 0; ch < nc; ++ch) se += vj.se_ch[ch];
    vj.lse = arkm_clamp_i32((int64_t)mx + arkm_ln_q24_to_q16(se) * 4LL);
    arkm_compute_rosa_params_q18(h, dm, V, xf_q18, mx, vj.lse, rosa_ptr_tok, rosa_valid_q18,
                                 &vj.rosa_on, out_lam_q18, &vj.l1m, &vj.ll, &vj.pt);
    arkm_pool_run_static(eng->pool, nc, arkm_v1norment_worker_q18, &vj);
    int32_t best_v = vj.best_v_ch[0];
    int32_t best_lp = vj.mxp_ch[0];
    int32_t sec_lp = vj.sec_lp_ch[0];
    for (int32_t ch = 1; ch < nc; ++ch) {
        int32_t c_lp = vj.mxp_ch[ch];
        int32_t c_sp = vj.sec_lp_ch[ch];
        if (c_lp > best_lp) {
            sec_lp = (best_lp > c_sp) ? best_lp : c_sp;
            best_lp = c_lp;
            best_v = vj.best_v_ch[ch];
        } else if (c_lp > sec_lp) {
            sec_lp = c_lp;
        }
    }
    *out_best_tok = best_v;
    *out_max_lp_q18 = best_lp;
    *out_second_lp_q18 = sec_lp;
}

static ARKM_MAYBE_UNUSED void arkm_apply_rosa_bayesian_mix_par_q18(
    const ArkBilateralEngineQ18* eng, const ArkHemiQ18* h, int32_t dm, int32_t V,
    const int32_t* xf_q18, const int32_t* raw_logits_q18,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18,
    int32_t* out_lp_q18, int32_t* out_lam_q18, int32_t* out_ent_q18, int32_t* out_max_lp_q18
) {
    if (V < 4096 || !eng->pool || arkm_pool_active_threads(eng->pool) <= 1) {
        arkm_apply_rosa_bayesian_mix_q18(h, dm, V, xf_q18, raw_logits_q18, rosa_ptr_tok, rosa_valid_q18,
                                         out_lp_q18, out_lam_q18, out_ent_q18, out_max_lp_q18);
        return;
    }
    int32_t nc = arkm_pool_active_threads(eng->pool);
    if (nc > ARKM_V_MAX_CHUNKS) nc = ARKM_V_MAX_CHUNKS;
    ArkVSingleJobQ18 vj;
    memset(&vj, 0, sizeof(vj));
    vj.raw_lg = raw_logits_q18; vj.out_lp = out_lp_q18; vj.V = V; vj.nc = nc;
    arkm_pool_run_static(eng->pool, nc, arkm_v1max_worker_q18, &vj);
    int32_t mx = vj.mx_ch[0];
    for (int32_t ch = 1; ch < nc; ++ch) if (vj.mx_ch[ch] > mx) mx = vj.mx_ch[ch];
    vj.mx = mx;
    arkm_pool_run_static(eng->pool, nc, arkm_v1sumexp_worker_q18, &vj);
    int64_t se = 0LL;
    for (int32_t ch = 0; ch < nc; ++ch) se += vj.se_ch[ch];
    vj.lse = arkm_clamp_i32((int64_t)mx + arkm_ln_q24_to_q16(se) * 4LL);
    arkm_compute_rosa_params_q18(h, dm, V, xf_q18, mx, vj.lse, rosa_ptr_tok, rosa_valid_q18,
                                 &vj.rosa_on, out_lam_q18, &vj.l1m, &vj.ll, &vj.pt);
    arkm_pool_run_static(eng->pool, nc, arkm_v1norment_worker_q18, &vj);
    int64_t ent = 0LL;
    int32_t mxp = vj.mxp_ch[0];
    for (int32_t ch = 0; ch < nc; ++ch) {
        ent += vj.ent_ch[ch];
        if (vj.mxp_ch[ch] > mxp) mxp = vj.mxp_ch[ch];
    }
    *out_ent_q18 = arkm_clamp_i32(ent);
    *out_max_lp_q18 = mxp;
}

/* `arkond v3.18` / `v3.22`: `Mode 1E` L-only readout keeping raw `eng->logits_L_q18`, returning `out_xfL`
 * AND `top1 - top2` log-prob margin (`out_margin_lp_q18`) for Dual-Criterion `Mode 1E` early-exit! */
static void arkm_compute_left_readout_mode1e_q18(
    ArkBilateralEngineQ18* eng, const int32_t* xL_raw,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18,
    int32_t* out_xfL_q18, int32_t* out_lpL_q18, int32_t* out_best_tok, int32_t* out_max_lp_q18, int32_t* out_margin_lp_q18
) {
    const ArkMosaicConfigQ18* c = &eng->cfg;
    int32_t dm = c->d_model, V = c->vocab_size;
    ArkHemiQ18* hL = &eng->hemi[0];
    arkm_layernorm_q18(xL_raw, hL->ln_out_w, hL->ln_out_b, dm, 42950LL, out_xfL_q18);
    if (eng->unit_enabled && eng->unit_cart && dm >= 64 && eng->unit_cart->step_clock > 0U) {
        int32_t yg[64], doubt_q18 = 0, gate_q18 = 0, fusi_c = 0;
        (void)hal_unit2x2_query_q18(eng->unit_cart, out_xfL_q18, yg, &doubt_q18, &gate_q18, &fusi_c);
        if (gate_q18 > 4096) {
            for (int i = 0; i < 64; ++i) out_xfL_q18[i] = arkm_clamp_i32((int64_t)out_xfL_q18[i] + (int64_t)arkm_ashr32(yg[i], 2));
        }
    }
    int16_t xL_i16[2048];
    uint32_t mxL_u = 1u;
    for (int32_t i = 0; i < dm; ++i) { uint32_t aL = arkm_abs_u32(out_xfL_q18[i]); if (aL > mxL_u) mxL_u = aL; }
    int32_t mxL = (mxL_u > 2147483647u) ? 2147483647 : (int32_t)mxL_u;
    for (int32_t i = 0; i < dm; ++i) xL_i16[i] = (int16_t)(((int64_t)out_xfL_q18[i] * 16384LL) / (int64_t)mxL_u);
    int8_t xL_lo[2048], xL_hi[2048];
    int32_t use_sdot = arkon_q18_has_sdot_dotprod() && !eng->force_scalar && (hL->emb_i4_pack == NULL);
    if (use_sdot) arkm_split_i16_to_i8_pair(xL_i16, dm, xL_lo, xL_hi);
    arkm_run_lm_head_one_hemi_q18(eng, hL, xL_i16, use_sdot ? xL_lo : NULL, use_sdot ? xL_hi : NULL,
        use_sdot, mxL, dm, V, rosa_ptr_tok, 0, eng->logits_L_q18, eng->lm_hi_L_q18);
    int32_t lamL = 0, best_v = 0, best_lp = (-2147483647 - 1), second_lp = (-2147483647 - 1);
    arkm_apply_rosa_bayesian_mix_mode1e_par_q18(
        eng, hL, dm, V, out_xfL_q18, eng->logits_L_q18, rosa_ptr_tok, rosa_valid_q18,
        out_lpL_q18, &lamL, &best_v, &best_lp, &second_lp);
    if (out_best_tok) *out_best_tok = best_v;
    if (out_max_lp_q18) *out_max_lp_q18 = best_lp;
    if (out_margin_lp_q18) {
        int64_t md = (int64_t)best_lp - (int64_t)second_lp;
        if (md < 0LL) md = 0LL;
        if (md > 2147483647LL) md = 2147483647LL;
        *out_margin_lp_q18 = (int32_t)md;
    }
}

static void arkm_compute_bilateral_readout_reuse_L_q18(
    ArkBilateralEngineQ18* eng,
    const int32_t* xfL_ready, const int32_t* xR_raw,
    int32_t rosa_ptr_tok, int32_t rosa_valid_q18, int32_t target_tok_for_veto,
    int32_t* out_lp_mix_q18,
    int32_t* out_stats3_q18
) {
    const ArkMosaicConfigQ18* c = &eng->cfg;
    int32_t dm = c->d_model, V = c->vocab_size;
    if (dm <= 0 || dm > 2048 || V <= 0) return;
    ArkHemiQ18* hR = &eng->hemi[1];
    int32_t xfR[2048];
    arkm_layernorm_q18(xR_raw, hR->ln_out_w, hR->ln_out_b, dm, 42950LL, xfR);
    int16_t xR_i16[2048];
    uint32_t mxR_u = 1u;
    for (int32_t i = 0; i < dm; ++i) { uint32_t aR = arkm_abs_u32(xfR[i]); if (aR > mxR_u) mxR_u = aR; }
    int32_t mxR = (mxR_u > 2147483647u) ? 2147483647 : (int32_t)mxR_u;
    for (int32_t i = 0; i < dm; ++i) xR_i16[i] = (int16_t)(((int64_t)xfR[i] * 16384LL) / (int64_t)mxR_u);
    int8_t xR_lo[2048], xR_hi[2048];
    int32_t use_sdot = arkon_q18_has_sdot_dotprod() && !eng->force_scalar && (hR->emb_i4_pack == NULL);
    if (use_sdot) arkm_split_i16_to_i8_pair(xR_i16, dm, xR_lo, xR_hi);
    arkm_run_lm_head_one_hemi_q18(eng, hR, xR_i16, use_sdot ? xR_lo : NULL, use_sdot ? xR_hi : NULL,
        use_sdot, mxR, dm, V, rosa_ptr_tok, target_tok_for_veto, eng->logits_R_q18, eng->lm_hi_R_q18);
    arkm_fuse_bilateral_logits_q18(
        eng, dm, V, xfL_ready, xfR, eng->logits_L_q18, eng->logits_R_q18,
        rosa_ptr_tok, rosa_valid_q18, target_tok_for_veto, out_lp_mix_q18, out_stats3_q18);
}

/* `arkond v3.18`: Batched `Lazy R` catch-up for `Mode 1E` — replays every buffered `hR` token in homogeneous
 * gate runs with `l2r(xL_anc[s])` at anchors `0, 3, 6, 9` (`0` dropped tokens, `0` stale `hR` drift!). */
static int32_t arkm_flush_pending_r_ex(ArkBilateralEngineQ18* eng, int32_t* out_last_K) {
    if (out_last_K) *out_last_K = 0;
    if (!eng || eng->r_pend_n <= 0 || eng->r_flushing) return 0;
    eng->r_flushing = 1;
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkHemiQ18* hR = &eng->hemi[1];
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model, V = c->vocab_size;
    int32_t prev_act = arkm_pool_active_threads(eng->pool);
    int32_t pos = 0, last_K = 0;
    int32_t n_tot = eng->r_pend_n;
    while (pos < n_tot) {
        int32_t gv3 = eng->r_pend_gv3[pos];
        int32_t gag = eng->r_pend_gag[pos];
        int32_t gsc = eng->r_pend_gsc[pos];
        int32_t K = 1;
        while (pos + K < n_tot && K < ws->T_cap &&
               eng->r_pend_gv3[pos + K] == gv3 &&
               eng->r_pend_gag[pos + K] == gag &&
               eng->r_pend_gsc[pos + K] == gsc) {
            K++;
        }
        arkm_pool_set_active_threads(eng->pool, (K == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
        for (int32_t t = 0; t < K; ++t) {
            int32_t tid = eng->r_pend_tok[pos + t];
            if (tid < 0) tid = 0;
            if (tid >= V) tid = V - 1;
            int32_t eR[2048];
            arkm_lookup_emb_q18(hR, tid, dm, eR);
            arkm_layernorm_q18(eR, hR->ln0_w, hR->ln0_b, dm, 42950LL, ws->xR + (size_t)t * (size_t)dm);
        }
        for (int32_t li = 0; li < c->n_layers; ++li) {
            arkm_step_hemi_layer_batch_q18(eng, hR, li, K, ws->xR, ws->vfR,
                eng->r_pend_orig + pos, eng->r_pend_rp + pos, eng->r_pend_rv + pos, gv3, gag, gsc);
            int anc_slot = -1;
            for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
            if (anc_slot >= 0 && eng->gamma_l2r_q18[anc_slot] != 0 && eng->U_l2r[anc_slot].w_tiles && eng->r_pend_xL_anc[anc_slot]) {
                const int32_t* xL_sl = eng->r_pend_xL_anc[anc_slot] + (size_t)pos * (size_t)dm;
                arkm_exec_power_batch_q18(eng, &eng->U_l2r[anc_slot], xL_sl, K, 20, 1, ws->c_r);
                for (int32_t t = 0; t < K; ++t) {
                    arkm_rms_unit_gain_q18(ws->c_r + (size_t)t * (size_t)c->callosum_r, c->callosum_r, ws->c_rn + (size_t)t * (size_t)c->callosum_r);
                }
                arkm_exec_power_batch_q18(eng, &eng->V_l2r[anc_slot], ws->c_rn, K, 20, 1, ws->up_tmp);
                int32_t gl = eng->gamma_l2r_q18[anc_slot];
                for (size_t i = 0; i < (size_t)K * (size_t)dm; ++i) {
                    ws->xR[i] = arkm_clamp_i32((int64_t)ws->xR[i] + (int64_t)arkm_mul_q18(gl, ws->up_tmp[i]));
                }
            }
        }
        last_K = K;
        pos += K;
    }
    eng->r_pend_n = 0;
    arkm_pool_set_active_threads(eng->pool, prev_act);
    eng->r_flushing = 0;
    if (out_last_K) *out_last_K = last_K;
    return 1;
}

static void arkm_flush_pending_r(ArkBilateralEngineQ18* eng) {
    (void)arkm_flush_pending_r_ex(eng, NULL);
}

/* `arkond v3.14`: Fused Bilateral `L+R` `T==1` Layer Step (`~390 -> ~195` barriers/token, `40`-head WKV-7, `8`-chain LoRA!)
 * Uses tiny `220 KiB` R-side scratch slice (`ws.r_*`) so zero buffers alias; `100%` `0`-bit identical to `v1.0.45`! */
static void arkm_step_bilateral_layer_t1_fused_q18(
    ArkBilateralEngineQ18* eng,
    int32_t li,
    const int32_t* origin_tr_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18
) {
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model, lr = c->lora_r, db = c->d_bus;
    ArkHemiQ18* h_pair[2] = { &eng->hemi[0], &eng->hemi[1] };
    ArkLayerQ18* lw_pair[2] = { &h_pair[0]->layers[li], &h_pair[1]->layers[li] };
    int32_t* x_pair[2]  = { ws->xL,  ws->xR };
    int32_t* vf_pair[2] = { ws->vfL, ws->vfR };

    /* Separate L (`ws.*`) vs R (`ws->r_*`) scratch pointers */
    int32_t* ln1_p[2] = { ws->ln1, ws->r_ln1 };
    int32_t* xr_p[2]  = { ws->xr,  ws->r_xr  }; int32_t* xw_p[2]  = { ws->xw,  ws->r_xw  };
    int32_t* xk_p[2]  = { ws->xk,  ws->r_xk  }; int32_t* xv_p[2]  = { ws->xv,  ws->r_xv  };
    int32_t* xa_p[2]  = { ws->xa,  ws->r_xa  }; int32_t* xg_p[2]  = { ws->xg,  ws->r_xg  };
    int32_t* r_p[2]   = { ws->r,   ws->r_r   }; int32_t* k_p[2]   = { ws->k,   ws->r_k   };
    int32_t* v_p[2]   = { ws->v,   ws->r_v   }; int32_t* wb_p[2]  = { ws->wb,  ws->r_wb  };
    int32_t* ag_p[2]  = { ws->a_g, ws->r_a_g }; int32_t* gg_p[2]  = { ws->g_g, ws->r_g_g };
    int32_t* dtr_p[2] = { ws->dtr, ws->r_dtr }; int32_t* dal_p[2] = { ws->d_all, ws->r_d_all };
    int32_t* ks_p[2]  = { ws->ks,  ws->r_ks  }; int32_t* aa_p[2]  = { ws->aa,  ws->r_aa  };
    int32_t* bb_p[2]  = { ws->bb,  ws->r_bb  }; int32_t* yw_p[2]  = { ws->y_wkv, ws->r_y_wkv };
    int32_t* wo_p[2]  = { ws->wo,  ws->r_wo  }; int32_t* tmd_p[2] = { ws->tmd, ws->r_tmd };
    int32_t* hmd_p[2] = { ws->h_mid, ws->r_h_mid };
    int32_t* ln2_p[2] = { ws->ln2, ws->r_ln2 }; int32_t* hc_p[2]  = { ws->hc,  ws->r_hc  };
    int32_t* fo_p[2]  = { ws->fo,  ws->r_fo  };
    int32_t* shp_p[2] = { ws->sh_pre, ws->r_sh_pre }; int32_t* sha_p[2] = { ws->sh_act, ws->r_sh_act };
    int32_t* mp_p[2]  = { ws->moe_pre, ws->r_moe_pre };
    int32_t* ma_p[2]  = { ws->moe_act, ws->r_moe_act };
    int32_t* mo_p[2]  = { ws->moe_out, ws->r_moe_out };
    int32_t* trms_p[2]= { ws->b_tm_rms3, ws->r_b_tm_rms3 };
    int32_t* hb_p[2]  = { ws->b_hb, ws->r_b_hb };

    int32_t bwt[2][ARKM_MAX_BRICKS];
    int active_brick[2][ARKM_MAX_BRICKS] = {{0}};
    int has_any_tm[2] = {0, 0}, has_wo_tm[2] = {0, 0}, has_any_ff[2] = {0, 0};

    int64_t dom_sc64 = ARKM_Q18_ONE - (int64_t)gate_v3_q18 - (int64_t)gate_agentic_q18 - (int64_t)gate_step_commit_q18;
    int32_t dom_scale_q18 = (dom_sc64 > 0LL) ? (int32_t)dom_sc64 : 0;

    for (int hi = 0; hi < 2; ++hi) {
        ArkHemiQ18* h = h_pair[hi];
        ArkLayerQ18* lw = lw_pair[hi];
        memset(bwt[hi], 0, sizeof(bwt[hi]));
        if (dom_scale_q18 > 4 && lw->rw_dom && lw->rbb_dom) {
            int32_t rl[3];
            arkm_dense_matvec_q18(x_pair[hi], lw->rw_dom, dm, 3, rl);
            int32_t m0 = rl[0] + lw->rbb_dom[0], m1 = rl[1] + lw->rbb_dom[1], m2 = rl[2] + lw->rbb_dom[2];
            int32_t mx = (m0 > m1) ? ((m0 > m2) ? m0 : m2) : ((m1 > m2) ? m1 : m2);
            int64_t e0 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m0) >> 2);
            int64_t e1 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m1) >> 2);
            int64_t e2 = arkon_exp_neg_q16_to_q24((int64_t)(mx - m2) >> 2);
            int64_t es = e0 + e1 + e2; if (es <= 0LL) es = 1LL;
            bwt[hi][0] = arkm_mul_q18(dom_scale_q18, hal_div_q18_i64(e1, es));
            bwt[hi][1] = arkm_mul_q18(dom_scale_q18, hal_div_q18_i64(e2, es));
        }
        bwt[hi][2] = gate_v3_q18; bwt[hi][3] = gate_agentic_q18; bwt[hi][4] = gate_step_commit_q18;
        for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
            if (lw->br_loaded[mi] && bwt[hi][mi] > 4) {
                active_brick[hi][mi] = 1;
                int64_t gsum = (int64_t)(lw->br_gamma_tm_q18[mi][0] >= 0 ? lw->br_gamma_tm_q18[mi][0] : -lw->br_gamma_tm_q18[mi][0])
                             + (int64_t)(lw->br_gamma_tm_q18[mi][1] >= 0 ? lw->br_gamma_tm_q18[mi][1] : -lw->br_gamma_tm_q18[mi][1])
                             + (int64_t)(lw->br_gamma_tm_q18[mi][2] >= 0 ? lw->br_gamma_tm_q18[mi][2] : -lw->br_gamma_tm_q18[mi][2]);
                if (gsum > 2LL) has_any_tm[hi] = 1;
                if (lw->br_gamma_tm_q18[mi][3] > 2 || lw->br_gamma_tm_q18[mi][3] < -2) has_wo_tm[hi] = 1;
                if (lw->br_gamma_ffn_q18[mi] > 2 || lw->br_gamma_ffn_q18[mi] < -2) has_any_ff[hi] = 1;
            }
        }
        int32_t* pln1 = h->prev_ln1_work + (size_t)li * (size_t)dm;
        arkm_layernorm_q18(x_pair[hi], lw->ln1_w, lw->ln1_b, dm, 42950LL, ln1_p[hi]);
        for (int32_t i = 0; i < dm; ++i) {
            int32_t xx = pln1[i] - ln1_p[hi][i];
            xr_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[0 * dm + i]);
            xw_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[1 * dm + i]);
            xk_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[2 * dm + i]);
            xv_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[3 * dm + i]);
            xa_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[4 * dm + i]);
            xg_p[hi][i] = ln1_p[hi][i] + arkm_mul_q18(xx, lw->x_mix[5 * dm + i]);
        }
        memcpy(pln1, ln1_p[hi], (size_t)dm * sizeof(int32_t));
    }

    /* 1. FUSED `L+R` `W_r/K/V (+ 3x P_down)` -> ONE single barrier (`6..12` mats <= 16!) */
    {
        const ArkPowerMatQ18* mats12[12]; const int32_t* xs12[12]; int32_t rs12[12], zs12[12]; int32_t* ys12[12];
        int32_t nm = 0;
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            mats12[nm]=&lw->W_r; xs12[nm]=xr_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=r_p[hi]; nm++;
            mats12[nm]=&lw->W_k; xs12[nm]=xk_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=k_p[hi]; nm++;
            mats12[nm]=&lw->W_v; xs12[nm]=xv_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=v_p[hi]; nm++;
            if (has_any_tm[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
                mats12[nm]=&lw->P_down; xs12[nm]=xr_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=trms_p[hi]; nm++;
                mats12[nm]=&lw->P_down; xs12[nm]=xk_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=trms_p[hi] + db; nm++;
                mats12[nm]=&lw->P_down; xs12[nm]=xv_p[hi]; rs12[nm]=20; zs12[nm]=1; ys12[nm]=trms_p[hi] + 2 * db; nm++;
            }
        }
        arkm_exec_power_bundle_v4_q18(eng, nm, mats12, xs12, 1, rs12, zs12, ys12);
    }

    uint64_t _pf_tb0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (ws->T_cap >= 2) {
        /* `arkond v3.19`: Fused Bilateral `L+R` `tm_rkv` Bricks (`6 -> 2..3` barriers/layer, `0`-bit exact!) */
        int32_t sock_hi[ARKM_MAX_BRICKS * 6], sock_mi[ARKM_MAX_BRICKS * 6], sock_ci[ARKM_MAX_BRICKS * 6];
        int32_t n_sock = 0, n_sock_L = 0;
        const ArkPowerMatQ18* mA[ARKM_MAX_BRICKS * 6]; const int32_t* xA[ARKM_MAX_BRICKS * 6];
        int32_t rA[ARKM_MAX_BRICKS * 6], zA[ARKM_MAX_BRICKS * 6]; int32_t* yA[ARKM_MAX_BRICKS * 6];
        const ArkPowerMatQ18* mB[ARKM_MAX_BRICKS * 6]; const int32_t* xB[ARKM_MAX_BRICKS * 6];
        int32_t rB[ARKM_MAX_BRICKS * 6], zB[ARKM_MAX_BRICKS * 6]; int32_t* yB[ARKM_MAX_BRICKS * 6];
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            if (!has_any_tm[hi] || !lw->P_down.w_tiles || !lw->P_up.w_tiles) continue;
            const int32_t* x_in_b[3] = { trms_p[hi], trms_p[hi] + db, trms_p[hi] + 2 * db };
            for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                if (!active_brick[hi][mi]) continue;
                for (int ci = 0; ci < 3; ++ci) {
                    int32_t gt_c = lw->br_gamma_tm_q18[mi][ci];
                    if (gt_c > -2 && gt_c < 2) continue;
                    int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_sock * 32u;
                    int32_t* out_k = ws->b_tm_out3 + (size_t)n_sock * (size_t)db;
                    mA[n_sock] = &lw->br_tm_A[mi][ci]; xA[n_sock] = x_in_b[ci]; rA[n_sock] = 20; zA[n_sock] = 1; yA[n_sock] = lat_k;
                    mB[n_sock] = &lw->br_tm_B[mi][ci]; xB[n_sock] = lat_k;      rB[n_sock] = 20; zB[n_sock] = 1; yB[n_sock] = out_k;
                    sock_hi[n_sock] = hi; sock_mi[n_sock] = mi; sock_ci[n_sock] = ci; n_sock++;
                }
            }
            if (hi == 0) n_sock_L = n_sock;
        }
        if (n_sock > 0) {
            int32_t n_sock_R = n_sock - n_sock_L;
            int32_t* rkv_out[2][3] = { { r_p[0], k_p[0], v_p[0] }, { r_p[1], k_p[1], v_p[1] } };
            int can_fuse_ab = (db <= 1024);
            if (can_fuse_ab) {
                for (int32_t s = 0; s < n_sock; ++s) {
                    if (!arkm_mat_fits_stk_t1(mA[s]) || !arkm_mat_fits_stk_t1(mB[s]) || mA[s]->d_out > 128) {
                        can_fuse_ab = 0; break;
                    }
                }
            }
            if (can_fuse_ab) {
                ArkFusedABJobQ18 abj;
                abj.db = db; abj.force_scalar = eng->force_scalar; abj.use_tbl3_sp = eng->use_tbl3_sp;
                for (int32_t s = 0; s < n_sock; ++s) {
                    abj.mA[s] = mA[s]; abj.xA[s] = xA[s]; abj.mB[s] = mB[s];
                    abj.rms_out[s] = ws->b_pup_in + (size_t)s * (size_t)db;
                }
                arkm_pool_run_static(eng->pool, n_sock, arkm_fused_ab_rms_worker_q18, &abj);
            } else {
                arkm_exec_power_bundle_v4_q18(eng, n_sock, mA, xA, 1, rA, zA, yA);
                arkm_exec_power_bundle_v4_q18(eng, n_sock, mB, xB, 1, rB, zB, yB);
                for (int32_t s = 0; s < n_sock; ++s) {
                    arkm_rms_unit_gain_q18(ws->b_tm_out3 + (size_t)s * (size_t)db, db, ws->b_pup_in + (size_t)s * (size_t)db);
                }
            }
            arkm_exec_power_pair_batch_q18(
                eng,
                &lw_pair[0]->P_up, ws->b_pup_in, n_sock_L, ws->b_pup_out,
                &lw_pair[1]->P_up, ws->b_pup_in + (size_t)n_sock_L * (size_t)db, n_sock_R, ws->b_pup_out + (size_t)n_sock_L * (size_t)dm,
                20, 1);
            for (int32_t s = 0; s < n_sock; ++s) {
                int hi = sock_hi[s], mi = sock_mi[s], ci = sock_ci[s];
                int32_t g_eff = arkm_mul_q18(bwt[hi][mi], lw_pair[hi]->br_gamma_tm_q18[mi][ci]);
                if (g_eff == 0) continue;
                int32_t* dst = rkv_out[hi][ci];
                const int32_t* src = ws->b_pup_out + (size_t)s * (size_t)dm;
                for (int32_t i = 0; i < dm; ++i) dst[i] = arkm_clamp_i32((int64_t)dst[i] + (int64_t)arkm_mul_q18(g_eff, src[i]));
            }
        }
    } else {
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            if (!has_any_tm[hi] || !lw->P_down.w_tiles || !lw->P_up.w_tiles) continue;
            const int32_t* x_in_b[3] = { trms_p[hi], trms_p[hi] + db, trms_p[hi] + 2 * db };
            int32_t* rkv_out[3] = { r_p[hi], k_p[hi], v_p[hi] };
            int32_t sock_mi[ARKM_MAX_BRICKS * 3], sock_ci[ARKM_MAX_BRICKS * 3], n_sock = 0;
            const ArkPowerMatQ18* mA[ARKM_MAX_BRICKS * 3]; const int32_t* xA[ARKM_MAX_BRICKS * 3];
            int32_t rA[ARKM_MAX_BRICKS * 3], zA[ARKM_MAX_BRICKS * 3]; int32_t* yA[ARKM_MAX_BRICKS * 3];
            const ArkPowerMatQ18* mB[ARKM_MAX_BRICKS * 3]; const int32_t* xB[ARKM_MAX_BRICKS * 3];
            int32_t rB[ARKM_MAX_BRICKS * 3], zB[ARKM_MAX_BRICKS * 3]; int32_t* yB[ARKM_MAX_BRICKS * 3];
            for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                if (!active_brick[hi][mi]) continue;
                for (int ci = 0; ci < 3; ++ci) {
                    int32_t gt_c = lw->br_gamma_tm_q18[mi][ci];
                    if (gt_c > -2 && gt_c < 2) continue;
                    int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_sock * 32u;
                    int32_t* out_k = ws->b_tm_out3 + (size_t)n_sock * (size_t)db;
                    mA[n_sock] = &lw->br_tm_A[mi][ci]; xA[n_sock] = x_in_b[ci]; rA[n_sock] = 20; zA[n_sock] = 1; yA[n_sock] = lat_k;
                    mB[n_sock] = &lw->br_tm_B[mi][ci]; xB[n_sock] = lat_k;      rB[n_sock] = 20; zB[n_sock] = 1; yB[n_sock] = out_k;
                    sock_mi[n_sock] = mi; sock_ci[n_sock] = ci; n_sock++;
                }
            }
            if (n_sock > 0) {
                arkm_exec_power_bundle_v4_q18(eng, n_sock, mA, xA, 1, rA, zA, yA);
                arkm_exec_power_bundle_v4_q18(eng, n_sock, mB, xB, 1, rB, zB, yB);
                for (int32_t s = 0; s < n_sock; ++s) {
                    arkm_rms_unit_gain_q18(ws->b_tm_out3 + (size_t)s * (size_t)db, db, ws->b_pup_in + (size_t)s * (size_t)db);
                }
                arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_sock, 20, 1, ws->b_pup_out);
                for (int32_t s = 0; s < n_sock; ++s) {
                    int32_t mi = sock_mi[s], ci = sock_ci[s];
                    int32_t g_eff = arkm_mul_q18(bwt[hi][mi], lw->br_gamma_tm_q18[mi][ci]);
                    if (g_eff == 0) continue;
                    int32_t* dst = rkv_out[ci];
                    const int32_t* src = ws->b_pup_out + (size_t)s * (size_t)dm;
                    for (int32_t i = 0; i < dm; ++i) dst[i] = arkm_clamp_i32((int64_t)dst[i] + (int64_t)arkm_mul_q18(g_eff, src[i]));
                }
            }
        }
    }

    if (eng->prof_enabled) eng->prof_tm_brick_us += (arkm_now_us() - _pf_tb0);

    /* 2. FUSED `L+R` `LoRA` (`8` balanced chains = 1 chain/core on `8T`, `a1/a2` shared!) */
    uint64_t _pf_lw0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (li == 0) {
        memcpy(vf_pair[0], v_p[0], (size_t)dm * sizeof(int32_t));
        memcpy(vf_pair[1], v_p[1], (size_t)dm * sizeof(int32_t));
    }
    {
        int32_t has_vf = (li == 0) ? 0 : 1;
        ArkLoraPairJobQ18 lpj;
        for (int hi = 0; hi < 2; ++hi) {
            ArkLora5JobQ18 lj = {
                lw_pair[hi], xv_p[hi], xw_p[hi], xa_p[hi], xg_p[hi], vf_pair[hi],
                v_p[hi], wb_p[hi], ag_p[hi], gg_p[hi], dtr_p[hi], ws->up_tmp,
                dm, lr, 4, 1, has_vf
            };
            lpj.job[hi] = lj;
        }
        arkm_pool_run_static(eng->pool, 8, arkm_lora_pair_worker_q18, &lpj);
    }

    /* 3. FUSED `L+R` `WKV-7` (`40` heads @ L0..L4 = exact `5`/core on `8T`!) */
    {
        ArkWkvPairJobQ18 wpj;
        wpj.H_L = lw_pair[0]->n_heads;
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            int32_t N = lw->head_dim, core_n = (3 * N) >> 2;
            ArkWkvHeadJobQ18 wj = {
                r_p[hi], ks_p[hi], v_p[hi], aa_p[hi], bb_p[hi], dal_p[hi],
                h_pair[hi]->s_work + h_pair[hi]->layer_wkv_offset[li], yw_p[hi], N, 1, dm,
                lw, k_p[hi], wb_p[hi], ag_p[hi], dtr_p[hi], origin_tr_q18,
                ks_p[hi], aa_p[hi], bb_p[hi], dal_p[hi], core_n,
                (eng->use_swork_i16 && h_pair[hi]->s_work_i16) ? (h_pair[hi]->s_work_i16 + h_pair[hi]->layer_wkv_offset[li]) : NULL,
                (eng->use_swork_i16 && h_pair[hi]->s_work_rsh) ? (h_pair[hi]->s_work_rsh + h_pair[hi]->layer_wkv_row_offset[li]) : NULL
            };
            wpj.job[hi] = wj;
        }
        int32_t tot_h = lw_pair[0]->n_heads + lw_pair[1]->n_heads;
        arkm_pool_run_static(eng->pool, tot_h, arkm_wkv7_pair_worker_q18, &wpj);
    }

    /* Torus Seam Rotation + GroupNorm + `r_k` Bonus for L & R */
    for (int hi = 0; hi < 2; ++hi) {
        ArkLayerQ18* lw = lw_pair[hi];
        int32_t* yw = yw_p[hi];
        int32_t N = lw->head_dim, H = lw->n_heads, R = lw->torus_rows, Cg = lw->torus_cols;
        if (N >= 8 && lw->torus_Q64) {
            int32_t seam_new[64][8];
            for (int32_t rr = 0; rr < R; ++rr) {
                int32_t ru = (rr + R - 1) % R, rd = (rr + 1) % R;
                for (int32_t cc = 0; cc < Cg; ++cc) {
                    int32_t cl = (cc + Cg - 1) % Cg, cr = (cc + 1) % Cg;
                    const int32_t* s_u = yw + (ru * Cg + cc) * N; const int32_t* s_d = yw + (rd * Cg + cc) * N;
                    const int32_t* s_l = yw + (rr * Cg + cl) * N; const int32_t* s_r = yw + (rr * Cg + cr) * N;
                    const int32_t* s_c = yw + (rr * Cg + cc) * N;
                    int32_t nb[8];
                    for (int b = 0; b < 8; ++b) nb[b] = (int32_t)arkm_ashr64((int64_t)s_u[b] + s_d[b] + s_l[b] + s_r[b] + 2LL, 2);
                    int32_t h_id = rr * Cg + cc;
                    for (int j = 0; j < 8; ++j) {
                        int64_t rot_acc = 0LL;
                        for (int i = 0; i < 8; ++i) rot_acc += (int64_t)nb[i] * (int64_t)lw->torus_Q64[i * 8 + j];
                        int32_t rot_j = arkm_clamp_i32(arkm_ashr64(rot_acc + (1LL << 17), 18));
                        seam_new[h_id][j] = arkm_clamp_i32(arkm_ashr64(241685LL * (int64_t)s_c[j] + 101528LL * (int64_t)rot_j + (1LL << 17), 18));
                    }
                }
            }
            for (int32_t hd_i = 0; hd_i < H && hd_i < 64; ++hd_i) memcpy(yw + hd_i * N, seam_new[hd_i], 8 * sizeof(int32_t));
        }
        for (int32_t hd_i = 0; hd_i < H; ++hd_i) {
            int32_t base = hd_i * N, ygn_h[256];
            arkm_layernorm_q18(yw + base, lw->gn_w + base, lw->gn_b + base, N, 2748779LL, ygn_h);
            int64_t bon_acc = 0LL;
            for (int32_t c_i = 0; c_i < N; ++c_i) bon_acc += (int64_t)arkm_mul_q18(r_p[hi][base + c_i], ks_p[hi][base + c_i]) * (int64_t)lw->r_k[base + c_i];
            int32_t bon_q18 = arkm_clamp_i32(arkm_ashr64(bon_acc + (1LL << 17), 18));
            for (int32_t c_i = 0; c_i < N; ++c_i) {
                int32_t idx = base + c_i;
                int32_t y_tot = arkm_clamp_i32((int64_t)ygn_h[c_i] + (int64_t)arkm_mul_q18(bon_q18, v_p[hi][idx]));
                wo_p[hi][idx] = arkm_mul_q18(y_tot, gg_p[hi][idx]);
            }
        }
    }

    if (eng->prof_enabled) eng->prof_lora_wkv_us += (arkm_now_us() - _pf_lw0);

    /* 4. FUSED `L+R` `W_o (+ P_down)` -> ONE barrier (`2..4` mats) */
    {
        const ArkPowerMatQ18* mo4[4]; const int32_t* xo4[4]; int32_t ro4[4], zo4[4]; int32_t* yo4[4];
        int32_t n_o = 0;
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            mo4[n_o]=&lw->W_o; xo4[n_o]=wo_p[hi]; ro4[n_o]=20; zo4[n_o]=1; yo4[n_o]=tmd_p[hi]; n_o++;
            if (has_wo_tm[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
                mo4[n_o]=&lw->P_down; xo4[n_o]=wo_p[hi]; ro4[n_o]=20; zo4[n_o]=1; yo4[n_o]=(hi==0)?ws->b_wob:ws->b_out; n_o++;
            }
        }
        arkm_exec_power_bundle_v4_q18(eng, n_o, mo4, xo4, 1, ro4, zo4, yo4);
    }

    uint64_t _pf_wob0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (ws->T_cap >= 2) {
        /* `arkond v3.19`: Fused Bilateral `L+R` `wo` Bricks (`6 -> 2` barriers/layer, `0`-bit exact!) */
        int32_t wo_hi[ARKM_MAX_BRICKS * 2], wo_mi[ARKM_MAX_BRICKS * 2], n_wo = 0, n_wo_L = 0;
        const ArkPowerMatQ18* mA3[ARKM_MAX_BRICKS * 2]; const int32_t* xA3[ARKM_MAX_BRICKS * 2]; int32_t rA3[ARKM_MAX_BRICKS * 2], zA3[ARKM_MAX_BRICKS * 2]; int32_t* yA3[ARKM_MAX_BRICKS * 2];
        const ArkPowerMatQ18* mB3[ARKM_MAX_BRICKS * 2]; const int32_t* xB3[ARKM_MAX_BRICKS * 2]; int32_t rB3[ARKM_MAX_BRICKS * 2], zB3[ARKM_MAX_BRICKS * 2]; int32_t* yB3[ARKM_MAX_BRICKS * 2];
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            if (has_wo_tm[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
                int32_t* wob = (hi == 0) ? ws->b_wob : ws->b_out;
                for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                    int32_t gt3 = lw->br_gamma_tm_q18[mi][3];
                    if (!active_brick[hi][mi] || (gt3 >= -2 && gt3 <= 2)) continue;
                    int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_wo * 32u;
                    int32_t* out_k = ws->b_tm_out3 + (size_t)n_wo * (size_t)db;
                    mA3[n_wo]=&lw->br_tm_A[mi][3]; xA3[n_wo]=wob;   rA3[n_wo]=20; zA3[n_wo]=1; yA3[n_wo]=lat_k;
                    mB3[n_wo]=&lw->br_tm_B[mi][3]; xB3[n_wo]=lat_k; rB3[n_wo]=20; zB3[n_wo]=1; yB3[n_wo]=out_k;
                    wo_hi[n_wo] = hi; wo_mi[n_wo++] = mi;
                }
            }
            if (hi == 0) n_wo_L = n_wo;
        }
        if (n_wo > 0) {
            int32_t n_wo_R = n_wo - n_wo_L;
            int can_fuse_wo = (db <= 1024);
            if (can_fuse_wo) {
                for (int32_t s = 0; s < n_wo; ++s) {
                    if (!arkm_mat_fits_stk_t1(mA3[s]) || !arkm_mat_fits_stk_t1(mB3[s]) || mA3[s]->d_out > 128) {
                        can_fuse_wo = 0; break;
                    }
                }
            }
            if (can_fuse_wo) {
                ArkFusedABJobQ18 abj;
                abj.db = db; abj.force_scalar = eng->force_scalar; abj.use_tbl3_sp = eng->use_tbl3_sp;
                for (int32_t s = 0; s < n_wo; ++s) {
                    abj.mA[s] = mA3[s]; abj.xA[s] = xA3[s]; abj.mB[s] = mB3[s];
                    abj.rms_out[s] = ws->b_pup_in + (size_t)s * (size_t)db;
                }
                arkm_pool_run_static(eng->pool, n_wo, arkm_fused_ab_rms_worker_q18, &abj);
            } else {
                arkm_exec_power_bundle_v4_q18(eng, n_wo, mA3, xA3, 1, rA3, zA3, yA3);
                arkm_exec_power_bundle_v4_q18(eng, n_wo, mB3, xB3, 1, rB3, zB3, yB3);
                for (int32_t s = 0; s < n_wo; ++s) arkm_rms_unit_gain_q18(ws->b_tm_out3 + (size_t)s * (size_t)db, db, ws->b_pup_in + (size_t)s * (size_t)db);
            }
            arkm_exec_power_pair_batch_q18(
                eng,
                &lw_pair[0]->P_up, ws->b_pup_in, n_wo_L, ws->b_pup_out,
                &lw_pair[1]->P_up, ws->b_pup_in + (size_t)n_wo_L * (size_t)db, n_wo_R, ws->b_pup_out + (size_t)n_wo_L * (size_t)dm,
                20, 1);
            for (int32_t s = 0; s < n_wo; ++s) {
                int hi = wo_hi[s], mi = wo_mi[s], g3 = arkm_mul_q18(bwt[hi][mi], lw_pair[hi]->br_gamma_tm_q18[mi][3]);
                if (g3 == 0) continue;
                const int32_t* src = ws->b_pup_out + (size_t)s * (size_t)dm;
                for (int32_t i = 0; i < dm; ++i) tmd_p[hi][i] = arkm_clamp_i32((int64_t)tmd_p[hi][i] + (int64_t)arkm_mul_q18(g3, src[i]));
            }
        }
    }
    for (int hi = 0; hi < 2; ++hi) {
        ArkLayerQ18* lw = lw_pair[hi];
        if (ws->T_cap < 2 && has_wo_tm[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
            int32_t* wob = (hi == 0) ? ws->b_wob : ws->b_out;
            int32_t wo_mi[ARKM_MAX_BRICKS], n_wo = 0;
            const ArkPowerMatQ18* mA3[ARKM_MAX_BRICKS]; const int32_t* xA3[ARKM_MAX_BRICKS]; int32_t rA3[ARKM_MAX_BRICKS], zA3[ARKM_MAX_BRICKS]; int32_t* yA3[ARKM_MAX_BRICKS];
            const ArkPowerMatQ18* mB3[ARKM_MAX_BRICKS]; const int32_t* xB3[ARKM_MAX_BRICKS]; int32_t rB3[ARKM_MAX_BRICKS], zB3[ARKM_MAX_BRICKS]; int32_t* yB3[ARKM_MAX_BRICKS];
            for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                int32_t gt3 = lw->br_gamma_tm_q18[mi][3];
                if (!active_brick[hi][mi] || (gt3 >= -2 && gt3 <= 2)) continue;
                int32_t* lat_k = ws->b_tm_lat3 + (size_t)n_wo * 32u;
                int32_t* out_k = ws->b_tm_out3 + (size_t)n_wo * (size_t)db;
                mA3[n_wo]=&lw->br_tm_A[mi][3]; xA3[n_wo]=wob;   rA3[n_wo]=20; zA3[n_wo]=1; yA3[n_wo]=lat_k;
                mB3[n_wo]=&lw->br_tm_B[mi][3]; xB3[n_wo]=lat_k; rB3[n_wo]=20; zB3[n_wo]=1; yB3[n_wo]=out_k;
                wo_mi[n_wo++] = mi;
            }
            if (n_wo > 0) {
                arkm_exec_power_bundle_v4_q18(eng, n_wo, mA3, xA3, 1, rA3, zA3, yA3);
                arkm_exec_power_bundle_v4_q18(eng, n_wo, mB3, xB3, 1, rB3, zB3, yB3);
                for (int32_t s = 0; s < n_wo; ++s) arkm_rms_unit_gain_q18(ws->b_tm_out3 + (size_t)s * (size_t)db, db, ws->b_pup_in + (size_t)s * (size_t)db);
                arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_wo, 20, 1, ws->b_pup_out);
                for (int32_t s = 0; s < n_wo; ++s) {
                    int32_t mi = wo_mi[s], g3 = arkm_mul_q18(bwt[hi][mi], lw->br_gamma_tm_q18[mi][3]);
                    if (g3 == 0) continue;
                    const int32_t* src = ws->b_pup_out + (size_t)s * (size_t)dm;
                    for (int32_t i = 0; i < dm; ++i) tmd_p[hi][i] = arkm_clamp_i32((int64_t)tmd_p[hi][i] + (int64_t)arkm_mul_q18(g3, src[i]));
                }
            }
        }
        for (int32_t i = 0; i < dm; ++i) hmd_p[hi][i] = arkm_clamp_i32((int64_t)x_pair[hi][i] + (int64_t)tmd_p[hi][i]);
        if (lw->has_rosa && lw->W_rosa_down && lw->W_rosa_up && lw->W_rosa_gate && rosa_valid_q18[0] > 78643) {
            ArkHemiQ18* h = h_pair[hi];
            int32_t pt = (rosa_ptr_tok[0] < 0) ? 0 : ((rosa_ptr_tok[0] >= c->vocab_size) ? (c->vocab_size - 1) : rosa_ptr_tok[0]);
            arkm_lookup_emb_q18(h, pt, dm, ws->up_tmp);
            int64_t dg_acc = (int64_t)lw->b_rosa_gate_q18 << 18;
            for (int32_t i = 0; i < dm; ++i) { dg_acc += (int64_t)hmd_p[hi][i] * (int64_t)lw->W_rosa_gate[i]; }
            int32_t rg = arkm_sigmoid_q18(arkm_clamp_i32(arkm_ashr64(dg_acc + (1LL << 17), 18)));
            int32_t r_lat[64];
            arkm_dense_matvec_q18(ws->up_tmp, lw->W_rosa_down, dm, c->callosum_r, r_lat);
            arkm_dense_matvec_q18(r_lat, lw->W_rosa_up, c->callosum_r, dm, ws->up_tmp);
            for (int32_t i = 0; i < dm; ++i) hmd_p[hi][i] = arkm_clamp_i32((int64_t)hmd_p[hi][i] + (int64_t)arkm_mul_q18(rg, ws->up_tmp[i]));
        }
        int32_t* cnv_l = h_pair[hi]->conv_work + (size_t)li * 3u * (size_t)dm;
        arkm_layernorm_q18(hmd_p[hi], lw->ln2_w, lw->ln2_b, dm, 42950LL, ln2_p[hi]);
        for (int32_t i = 0; i < dm; ++i) {
            int64_t cv = (int64_t)arkm_mul_q18(cnv_l[0 * dm + i], lw->conv_w[0 * dm + i])
                       + (int64_t)arkm_mul_q18(cnv_l[1 * dm + i], lw->conv_w[1 * dm + i])
                       + (int64_t)arkm_mul_q18(cnv_l[2 * dm + i], lw->conv_w[2 * dm + i])
                       + (int64_t)arkm_mul_q18(ln2_p[hi][i],      lw->conv_w[3 * dm + i]);
            hc_p[hi][i] = arkm_clamp_i32(cv);
            cnv_l[0 * dm + i] = cnv_l[1 * dm + i]; cnv_l[1 * dm + i] = cnv_l[2 * dm + i]; cnv_l[2 * dm + i] = ln2_p[hi][i];
        }
    }

    if (eng->prof_enabled) eng->prof_tm_brick_us += (arkm_now_us() - _pf_wob0);

    /* 5. FUSED `L+R` Top-2 MoE Route + `FFN_sh_in + W_exp_in[e0,e1] (+ P_down)` (`6..8` mats <= 16!) */
    uint64_t _pf_moe0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    int32_t e0_p[2], e1_p[2], w0_p[2], w1_p[2];
    const ArkPowerMatQ18* min8[8]; const int32_t* xin8[8]; int32_t rin8[8], zin8[8]; int32_t* yin8[8]; int32_t n_in = 0;
    const ArkPowerMatQ18* mout6[6]; const int32_t* xout6[6]; int32_t rout6[6], zout6[6]; int32_t* yout6[6]; int32_t n_out = 0;
    for (int hi = 0; hi < 2; ++hi) {
        ArkLayerQ18* lw = lw_pair[hi];
        int32_t rs_raw[ARKM_MAX_EXP], rs[ARKM_MAX_EXP], sel[ARKM_MAX_EXP];
        arkm_dense_matvec_q18(hc_p[hi], lw->W_router, dm, c->n_exp, rs_raw);
        for (int e = 0; e < c->n_exp; ++e) { rs[e] = arkm_sigmoid_q18(rs_raw[e]); sel[e] = rs[e] + lw->router_bias[e]; }
        int e0 = 0, e1 = (c->n_exp > 1) ? 1 : 0;
        if (c->n_exp > 1 && sel[1] > sel[0]) { e0 = 1; e1 = 0; }
        for (int e = 2; e < c->n_exp; ++e) { if (sel[e] > sel[e0]) { e1 = e0; e0 = e; } else if (sel[e] > sel[e1]) { e1 = e; } }
        int64_t g_sum = (int64_t)rs[e0] + (int64_t)rs[e1] + 1LL;
        e0_p[hi] = e0; e1_p[hi] = e1; w0_p[hi] = hal_div_q18_i64(rs[e0], g_sum); w1_p[hi] = hal_div_q18_i64(rs[e1], g_sum);
        min8[n_in]=&lw->W_ffn_sh_in;  xin8[n_in]=hc_p[hi]; rin8[n_in]=20; zin8[n_in]=1; yin8[n_in]=shp_p[hi]; n_in++;
        min8[n_in]=&lw->W_exp_in[e0]; xin8[n_in]=hc_p[hi]; rin8[n_in]=20; zin8[n_in]=1; yin8[n_in]=mp_p[hi]; n_in++;
        min8[n_in]=&lw->W_exp_in[e1]; xin8[n_in]=hc_p[hi]; rin8[n_in]=20; zin8[n_in]=1; yin8[n_in]=mp_p[hi] + c->d_ff_exp; n_in++;
        if (has_any_ff[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
            min8[n_in]=&lw->P_down; xin8[n_in]=ln2_p[hi]; rin8[n_in]=20; zin8[n_in]=1; yin8[n_in]=hb_p[hi]; n_in++;
        }
    }
    arkm_exec_power_bundle_v4_q18(eng, n_in, min8, xin8, 1, rin8, zin8, yin8);

    for (int hi = 0; hi < 2; ++hi) {
        ArkLayerQ18* lw = lw_pair[hi];
        arkm_smooth_relu2_q18_to_q14(shp_p[hi], c->d_ff_sh, sha_p[hi]);
        arkm_smooth_relu2_q18_to_q14(mp_p[hi], 2 * c->d_ff_exp, ma_p[hi]);
        mout6[n_out]=&lw->W_ffn_sh_out;      xout6[n_out]=sha_p[hi];              rout6[n_out]=16; zout6[n_out]=1; yout6[n_out]=fo_p[hi]; n_out++;
        mout6[n_out]=&lw->W_exp_out[e0_p[hi]]; xout6[n_out]=ma_p[hi];             rout6[n_out]=16; zout6[n_out]=1; yout6[n_out]=mo_p[hi]; n_out++;
        mout6[n_out]=&lw->W_exp_out[e1_p[hi]]; xout6[n_out]=ma_p[hi]+c->d_ff_exp; rout6[n_out]=16; zout6[n_out]=1; yout6[n_out]=mo_p[hi]+dm; n_out++;
    }
    /* 6. FUSED `L+R` `FFN_sh_out + W_exp_out[e0,e1]` (`6` mats <= 16!) */
    arkm_exec_power_bundle_v4_q18(eng, n_out, mout6, xout6, 1, rout6, zout6, yout6);

    for (int hi = 0; hi < 2; ++hi) {
        for (int32_t i = 0; i < dm; ++i) {
            int64_t m_add = (int64_t)arkm_mul_q18(w0_p[hi], mo_p[hi][i]) + (int64_t)arkm_mul_q18(w1_p[hi], mo_p[hi][dm + i]);
            fo_p[hi][i] = arkm_clamp_i32((int64_t)fo_p[hi][i] + m_add);
        }
    }
    if (eng->prof_enabled) eng->prof_moe_us += (arkm_now_us() - _pf_moe0);
    uint64_t _pf_ffb0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
    if (ws->T_cap >= 2) {
        /* `arkond v3.19`: Fused Bilateral `L+R` `ffn` Bricks (`10 -> 4` barriers/layer, `0`-bit exact!) */
        int32_t ff_hi[ARKM_MAX_BRICKS * 2], ff_mi[ARKM_MAX_BRICKS * 2], n_ff = 0, n_ff_L = 0;
        const ArkPowerMatQ18* mU[ARKM_MAX_BRICKS * 2]; const int32_t* xU[ARKM_MAX_BRICKS * 2]; int32_t rU[ARKM_MAX_BRICKS * 2], zU[ARKM_MAX_BRICKS * 2]; int32_t* yU[ARKM_MAX_BRICKS * 2];
        const ArkPowerMatQ18* mV[ARKM_MAX_BRICKS * 2]; const int32_t* xV[ARKM_MAX_BRICKS * 2]; int32_t rV[ARKM_MAX_BRICKS * 2], zV[ARKM_MAX_BRICKS * 2]; int32_t* yV[ARKM_MAX_BRICKS * 2];
        const ArkPowerMatQ18* mI[ARKM_MAX_BRICKS * 2]; const int32_t* xI[ARKM_MAX_BRICKS * 2]; int32_t rI[ARKM_MAX_BRICKS * 2], zI[ARKM_MAX_BRICKS * 2]; int32_t* yI[ARKM_MAX_BRICKS * 2];
        const ArkPowerMatQ18* mO[ARKM_MAX_BRICKS * 2]; const int32_t* xO[ARKM_MAX_BRICKS * 2]; int32_t rO[ARKM_MAX_BRICKS * 2], zO[ARKM_MAX_BRICKS * 2]; int32_t* yO[ARKM_MAX_BRICKS * 2];
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            if (has_any_ff[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
                for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                    int32_t gff_m = lw->br_gamma_ffn_q18[mi];
                    if (!active_brick[hi][mi] || (gff_m >= -2 && gff_m <= 2)) continue;
                    int32_t* x8_k = ws->b_ff_x8 + (size_t)n_ff * 8u;
                    int32_t* zx_k = ws->b_ff_zx + (size_t)n_ff * (size_t)db;
                    int32_t* hbf_k = ws->b_ff_hbf + (size_t)n_ff * (size_t)db;
                    int32_t* pre_k = ws->b_ff_pre + (size_t)n_ff * (size_t)c->d_brick;
                    int32_t* act_k = ws->b_ff_act + (size_t)n_ff * (size_t)c->d_brick;
                    int32_t* out_k = ws->b_ff_out + (size_t)n_ff * (size_t)db;
                    mU[n_ff]=&lw->br_xor_U[mi]; xU[n_ff]=hb_p[hi]; rU[n_ff]=20; zU[n_ff]=0; yU[n_ff]=x8_k;
                    mV[n_ff]=&lw->br_xor_V[mi]; xV[n_ff]=x8_k;     rV[n_ff]=20; zV[n_ff]=0; yV[n_ff]=zx_k;
                    mI[n_ff]=&lw->br_W_in[mi];  xI[n_ff]=hbf_k;    rI[n_ff]=20; zI[n_ff]=1; yI[n_ff]=pre_k;
                    mO[n_ff]=&lw->br_W_out[mi]; xO[n_ff]=act_k;    rO[n_ff]=16; zO[n_ff]=1; yO[n_ff]=out_k;
                    ff_hi[n_ff] = hi; ff_mi[n_ff++] = mi;
                }
            }
            if (hi == 0) n_ff_L = n_ff;
        }
        if (n_ff > 0) {
            int32_t n_ff_R = n_ff - n_ff_L;
            int can_fuse_uv = (db <= 1024);
            if (can_fuse_uv) {
                for (int32_t fi = 0; fi < n_ff; ++fi) {
                    if (!arkm_mat_fits_stk_t1(mU[fi]) || !arkm_mat_fits_stk_t1(mV[fi]) || mU[fi]->d_out > 32) {
                        can_fuse_uv = 0; break;
                    }
                }
            }
            if (can_fuse_uv) {
                ArkFusedUVXorJobQ18 uvj;
                uvj.db = db; uvj.force_scalar = eng->force_scalar; uvj.use_tbl3_sp = eng->use_tbl3_sp;
                for (int32_t fi = 0; fi < n_ff; ++fi) {
                    int hi = ff_hi[fi], mi = ff_mi[fi];
                    uvj.mU[fi] = mU[fi]; uvj.xU[fi] = xU[fi]; uvj.mV[fi] = mV[fi];
                    uvj.xor_b[fi] = lw_pair[hi]->br_xor_b[mi];
                    uvj.hbf_out[fi] = ws->b_ff_hbf + (size_t)fi * (size_t)db;
                }
                arkm_pool_run_static(eng->pool, n_ff, arkm_fused_uv_xor_worker_q18, &uvj);
            } else {
                arkm_exec_power_bundle_v4_q18(eng, n_ff, mU, xU, 1, rU, zU, yU);
                arkm_exec_power_bundle_v4_q18(eng, n_ff, mV, xV, 1, rV, zV, yV);
                for (int32_t fi = 0; fi < n_ff; ++fi) {
                    int hi = ff_hi[fi], mi = ff_mi[fi];
                    const int32_t* zx_k = ws->b_ff_zx + (size_t)fi * (size_t)db;
                    int32_t* hbf_k = ws->b_ff_hbf + (size_t)fi * (size_t)db;
                    const int32_t* xbd = hb_p[hi];
                    for (int32_t i = 0; i < db; ++i) {
                        int32_t zb = lw_pair[hi]->br_xor_b[mi] ? lw_pair[hi]->br_xor_b[mi][i] : 0;
                        hbf_k[i] = ((zx_k[i] + zb) >= 0) ? xbd[i] : -xbd[i];
                    }
                }
            }
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mI, xI, 1, rI, zI, yI);
            for (int32_t fi = 0; fi < n_ff; ++fi) arkm_smooth_relu2_q18_to_q14(ws->b_ff_pre + (size_t)fi * (size_t)c->d_brick, c->d_brick, ws->b_ff_act + (size_t)fi * (size_t)c->d_brick);
            arkm_exec_power_bundle_v4_q18(eng, n_ff, mO, xO, 1, rO, zO, yO);
            for (int32_t fi = 0; fi < n_ff; ++fi) arkm_rms_unit_gain_q18(ws->b_ff_out + (size_t)fi * (size_t)db, db, ws->b_pup_in + (size_t)fi * (size_t)db);
            arkm_exec_power_pair_batch_q18(
                eng,
                &lw_pair[0]->P_up, ws->b_pup_in, n_ff_L, ws->b_pup_out,
                &lw_pair[1]->P_up, ws->b_pup_in + (size_t)n_ff_L * (size_t)db, n_ff_R, ws->b_pup_out + (size_t)n_ff_L * (size_t)dm,
                20, 1);
            for (int32_t fi = 0; fi < n_ff; ++fi) {
                int hi = ff_hi[fi], mi = ff_mi[fi], gff = arkm_mul_q18(bwt[hi][mi], lw_pair[hi]->br_gamma_ffn_q18[mi]);
                if (gff == 0) continue;
                const int32_t* up_k = ws->b_pup_out + (size_t)fi * (size_t)dm;
                for (int32_t i = 0; i < dm; ++i) fo_p[hi][i] = arkm_clamp_i32((int64_t)fo_p[hi][i] + (int64_t)arkm_mul_q18(gff, up_k[i]));
            }
        }
    } else {
        for (int hi = 0; hi < 2; ++hi) {
            ArkLayerQ18* lw = lw_pair[hi];
            if (has_any_ff[hi] && lw->P_down.w_tiles && lw->P_up.w_tiles) {
                int32_t ff_mi[ARKM_MAX_BRICKS], n_ff = 0;
                const ArkPowerMatQ18* mU[ARKM_MAX_BRICKS]; const int32_t* xU[ARKM_MAX_BRICKS]; int32_t rU[ARKM_MAX_BRICKS], zU[ARKM_MAX_BRICKS]; int32_t* yU[ARKM_MAX_BRICKS];
                const ArkPowerMatQ18* mV[ARKM_MAX_BRICKS]; const int32_t* xV[ARKM_MAX_BRICKS]; int32_t rV[ARKM_MAX_BRICKS], zV[ARKM_MAX_BRICKS]; int32_t* yV[ARKM_MAX_BRICKS];
                const ArkPowerMatQ18* mI[ARKM_MAX_BRICKS]; const int32_t* xI[ARKM_MAX_BRICKS]; int32_t rI[ARKM_MAX_BRICKS], zI[ARKM_MAX_BRICKS]; int32_t* yI[ARKM_MAX_BRICKS];
                const ArkPowerMatQ18* mO[ARKM_MAX_BRICKS]; const int32_t* xO[ARKM_MAX_BRICKS]; int32_t rO[ARKM_MAX_BRICKS], zO[ARKM_MAX_BRICKS]; int32_t* yO[ARKM_MAX_BRICKS];
                for (int mi = 0; mi < ARKM_MAX_BRICKS; ++mi) {
                    int32_t gff_m = lw->br_gamma_ffn_q18[mi];
                    if (!active_brick[hi][mi] || (gff_m >= -2 && gff_m <= 2)) continue;
                    int32_t* x8_k = ws->b_ff_x8 + (size_t)n_ff * 8u;
                    int32_t* zx_k = ws->b_ff_zx + (size_t)n_ff * (size_t)db;
                    int32_t* hbf_k = ws->b_ff_hbf + (size_t)n_ff * (size_t)db;
                    int32_t* pre_k = ws->b_ff_pre + (size_t)n_ff * (size_t)c->d_brick;
                    int32_t* act_k = ws->b_ff_act + (size_t)n_ff * (size_t)c->d_brick;
                    int32_t* out_k = ws->b_ff_out + (size_t)n_ff * (size_t)db;
                    mU[n_ff]=&lw->br_xor_U[mi]; xU[n_ff]=hb_p[hi]; rU[n_ff]=20; zU[n_ff]=0; yU[n_ff]=x8_k;
                    mV[n_ff]=&lw->br_xor_V[mi]; xV[n_ff]=x8_k;     rV[n_ff]=20; zV[n_ff]=0; yV[n_ff]=zx_k;
                    mI[n_ff]=&lw->br_W_in[mi];  xI[n_ff]=hbf_k;    rI[n_ff]=20; zI[n_ff]=1; yI[n_ff]=pre_k;
                    mO[n_ff]=&lw->br_W_out[mi]; xO[n_ff]=act_k;    rO[n_ff]=16; zO[n_ff]=1; yO[n_ff]=out_k;
                    ff_mi[n_ff++] = mi;
                }
                if (n_ff > 0) {
                    arkm_exec_power_bundle_v4_q18(eng, n_ff, mU, xU, 1, rU, zU, yU);
                    arkm_exec_power_bundle_v4_q18(eng, n_ff, mV, xV, 1, rV, zV, yV);
                    for (int32_t fi = 0; fi < n_ff; ++fi) {
                        int32_t mi = ff_mi[fi];
                        const int32_t* zx_k = ws->b_ff_zx + (size_t)fi * (size_t)db;
                        int32_t* hbf_k = ws->b_ff_hbf + (size_t)fi * (size_t)db;
                        for (int32_t i = 0; i < db; ++i) {
                            int32_t zb = lw->br_xor_b[mi] ? lw->br_xor_b[mi][i] : 0;
                            hbf_k[i] = ((zx_k[i] + zb) >= 0) ? hb_p[hi][i] : -hb_p[hi][i];
                        }
                    }
                    arkm_exec_power_bundle_v4_q18(eng, n_ff, mI, xI, 1, rI, zI, yI);
                    for (int32_t fi = 0; fi < n_ff; ++fi) arkm_smooth_relu2_q18_to_q14(ws->b_ff_pre + (size_t)fi * (size_t)c->d_brick, c->d_brick, ws->b_ff_act + (size_t)fi * (size_t)c->d_brick);
                    arkm_exec_power_bundle_v4_q18(eng, n_ff, mO, xO, 1, rO, zO, yO);
                    for (int32_t fi = 0; fi < n_ff; ++fi) arkm_rms_unit_gain_q18(ws->b_ff_out + (size_t)fi * (size_t)db, db, ws->b_pup_in + (size_t)fi * (size_t)db);
                    arkm_exec_power_batch_q18(eng, &lw->P_up, ws->b_pup_in, n_ff, 20, 1, ws->b_pup_out);
                    for (int32_t fi = 0; fi < n_ff; ++fi) {
                        int32_t mi = ff_mi[fi], gff = arkm_mul_q18(bwt[hi][mi], lw->br_gamma_ffn_q18[mi]);
                        if (gff == 0) continue;
                        const int32_t* up_k = ws->b_pup_out + (size_t)fi * (size_t)dm;
                        for (int32_t i = 0; i < dm; ++i) fo_p[hi][i] = arkm_clamp_i32((int64_t)fo_p[hi][i] + (int64_t)arkm_mul_q18(gff, up_k[i]));
                    }
                }
            }
        }
    }
    if (eng->prof_enabled) eng->prof_ffn_brick_us += (arkm_now_us() - _pf_ffb0);
    for (int hi = 0; hi < 2; ++hi) {
        for (int32_t i = 0; i < dm; ++i) x_pair[hi][i] = arkm_clamp_i32((int64_t)hmd_p[hi][i] + (int64_t)fo_p[hi][i]);
    }
}

/* Pure `Q14.18` Batched Prefill & Single-Token Step Entrypoints (`0` FP!) */
ARKM_API int32_t arkond_mosaic_q18_is_causal_r2l_zero(void* handle);
ARKM_API int32_t arkond_mosaic_q18_prefill_tokens(
    void* handle,
    const int32_t* token_ids,
    const int32_t* origin_trusted_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t n_tokens,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18,
    int32_t compute_last_logits,
    const int32_t* target_ids,
    int32_t veto_s0,
    int32_t veto_e0,
    int32_t* out_last_lp_mix_q18,
    int32_t* out_veto2_q18,
    int32_t* out_span_preds
) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    if (n_tokens <= 0) return ARK_MOSAIC_OK;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkHemiQ18 *hL = &eng->hemi[0], *hR = &eng->hemi[1];
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model, V = c->vocab_size;
    if (dm <= 0 || dm > 2048 || V <= 0) return ARK_MOSAIC_ERR_BOUNDS;

    arkm_pool_begin_burst(eng->pool);

    int32_t max_nr = 0, max_jn = 0;
    int64_t sum_nll = 0LL;
    int32_t cnt_v = 0;
    int32_t* tmp_lp = NULL;
    if (target_ids && veto_e0 > veto_s0 && out_span_preds) {
        tmp_lp = (int32_t*)arkm_alloc_aligned((size_t)V * sizeof(int32_t), 64u);
        if (!tmp_lp) {
            arkm_pool_end_burst(eng->pool);
            return ARK_MOSAIC_ERR_OOM;
        }
    }

    for (int32_t s0 = 0; s0 < n_tokens; s0 += ws->T_cap) {
        int32_t T = n_tokens - s0;
        if (T > ws->T_cap) T = ws->T_cap;
        int is_final = ((s0 + T) == n_tokens);
        eng->last_best_tok = -1;
        int32_t is_1e_logits = (T == 1 && eng->early_exit_enabled && is_final && compute_last_logits && out_last_lp_mix_q18 && !target_ids && dm <= 2048 && eng->r_pend_cap > 0);
        int32_t is_1e_silent = (T == 1 && eng->early_exit_enabled && !compute_last_logits && !target_ids && dm <= 2048 && eng->r_pend_cap > 0 && arkond_mosaic_q18_is_causal_r2l_zero(eng));
        int32_t is_1e_step = (is_1e_logits || is_1e_silent);
        if (!is_1e_step && eng->r_pend_n > 0) {
            arkm_flush_pending_r(eng);
        }
        arkm_pool_set_active_threads(eng->pool, (T == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
        uint64_t _pf_tot0 = (eng->prof_enabled && T == 1) ? arkm_now_us() : 0ULL;
        if (eng->prof_enabled && T == 1) eng->prof_steps++;

        for (int32_t t = 0; t < T; ++t) {
            int32_t tid = token_ids[s0 + t];
            if (tid < 0) tid = 0;
            if (tid >= V) tid = V - 1;
            int32_t eL[2048];
            arkm_lookup_emb_q18(hL, tid, dm, eL);
            arkm_layernorm_q18(eL, hL->ln0_w, hL->ln0_b, dm, 42950LL, ws->xL + (size_t)t * (size_t)dm);
            if (!is_1e_step) {
                int32_t eR[2048];
                arkm_lookup_emb_q18(hR, tid, dm, eR);
                arkm_layernorm_q18(eR, hR->ln0_w, hR->ln0_b, dm, 42950LL, ws->xR + (size_t)t * (size_t)dm);
            }
        }
        uint64_t _pf_emb1 = (eng->prof_enabled && T == 1) ? arkm_now_us() : 0ULL;
        if (eng->prof_enabled && T == 1) eng->prof_emb_us += (_pf_emb1 - _pf_tot0);

        if (T == 1 && !eng->early_exit_enabled && dm <= 2048 && arkm_pool_active_threads(eng->pool) > 1) {
            for (int32_t li = 0; li < c->n_layers; ++li) {
                arkm_step_bilateral_layer_t1_fused_q18(eng, li, origin_trusted_q18 + s0, rosa_ptr_tok + s0, rosa_valid_q18 + s0, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
                int anc_slot = -1;
                for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
                if (anc_slot >= 0) {
                    uint64_t _pf_cc0 = eng->prof_enabled ? arkm_now_us() : 0ULL;
                    if (eng->gamma_r2l_q18[anc_slot] != 0 && eng->U_r2l[anc_slot].w_tiles) {
                        arkm_exec_power_batch_q18(eng, &eng->U_r2l[anc_slot], ws->xR, 1, 20, 1, ws->c_r);
                        arkm_rms_unit_gain_q18(ws->c_r, c->callosum_r, ws->c_rn);
                        arkm_exec_power_batch_q18(eng, &eng->V_r2l[anc_slot], ws->c_rn, 1, 20, 1, ws->up_tmp);
                        int32_t gr = eng->gamma_r2l_q18[anc_slot];
                        for (int32_t i = 0; i < dm; ++i) ws->xL[i] = arkm_clamp_i32((int64_t)ws->xL[i] + (int64_t)arkm_mul_q18(gr, ws->up_tmp[i]));
                    }
                    if (eng->gamma_l2r_q18[anc_slot] != 0 && eng->U_l2r[anc_slot].w_tiles) {
                        arkm_exec_power_batch_q18(eng, &eng->U_l2r[anc_slot], ws->xL, 1, 20, 1, ws->c_r);
                        arkm_rms_unit_gain_q18(ws->c_r, c->callosum_r, ws->c_rn);
                        arkm_exec_power_batch_q18(eng, &eng->V_l2r[anc_slot], ws->c_rn, 1, 20, 1, ws->up_tmp);
                        int32_t gl = eng->gamma_l2r_q18[anc_slot];
                        for (int32_t i = 0; i < dm; ++i) ws->xR[i] = arkm_clamp_i32((int64_t)ws->xR[i] + (int64_t)arkm_mul_q18(gl, ws->up_tmp[i]));
                    }
                    if (eng->prof_enabled) eng->prof_callosum_us += (arkm_now_us() - _pf_cc0);
                }
            }
            if (eng->prof_enabled) eng->prof_trunk_us += (arkm_now_us() - _pf_emb1);
        } else if (is_1e_step) {
            /* `arkond v3.23` `Mode 1E`: run L (`21L` + raw `L LM Head`), record `xL` at anchors `0,3,6,9`
             * into True Deferred `Lazy R` (`r_pend_cap` up to `512` across turns!), and evaluate Dual-Criterion! */
            int32_t rcap = (eng->r_pend_cap > 0 && eng->r_pend_cap <= ARKM_MAX_RPEND) ? eng->r_pend_cap : 32;
            if (eng->r_pend_n >= rcap) arkm_flush_pending_r(eng);
            int32_t rslot = eng->r_pend_n;
            eng->r_pend_tok[rslot]  = token_ids[s0];
            eng->r_pend_orig[rslot] = origin_trusted_q18[s0];
            eng->r_pend_rp[rslot]   = rosa_ptr_tok[s0];
            eng->r_pend_rv[rslot]   = rosa_valid_q18[s0];
            eng->r_pend_gv3[rslot]  = gate_v3_q18;
            eng->r_pend_gag[rslot]  = gate_agentic_q18;
            eng->r_pend_gsc[rslot]  = gate_step_commit_q18;
            for (int32_t li = 0; li < c->n_layers; ++li) {
                arkm_step_hemi_layer_batch_q18(eng, hL, li, 1, ws->xL, ws->vfL, origin_trusted_q18 + s0, rosa_ptr_tok + s0, rosa_valid_q18 + s0, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
                int anc_slot = -1;
                for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
                if (anc_slot >= 0 && eng->r_pend_xL_anc[anc_slot]) {
                    memcpy(eng->r_pend_xL_anc[anc_slot] + (size_t)rslot * (size_t)dm, ws->xL, (size_t)dm * sizeof(int32_t));
                }
            }
            eng->r_pend_n = rslot + 1;
            if (is_1e_silent) {
                if (eng->r_pend_n >= rcap) arkm_flush_pending_r(eng);
                continue;
            }

            int32_t xfL_saved[2048];
            int32_t bestL = 0, maxL_lp = -2147483647, marginL_lp = 0;
            arkm_compute_left_readout_mode1e_q18(eng, ws->xL, rosa_ptr_tok[s0], rosa_valid_q18[s0], xfL_saved, out_last_lp_mix_q18, &bestL, &maxL_lp, &marginL_lp);
            eng->early_exit_total++;
            int32_t rosa_hit = (rosa_valid_q18[s0] >= eng->early_exit_min_rosa_q18 && maxL_lp >= eng->early_exit_thresh_lp_q18 && bestL == rosa_ptr_tok[s0]);
            int32_t marg_hit = (eng->early_exit_margin_q18 > 0 && maxL_lp >= eng->early_exit_hi_conf_q18 && marginL_lp >= eng->early_exit_margin_q18);
            if (rosa_hit || marg_hit) {
                eng->early_exit_hits++;
                if (rosa_hit) eng->early_exit_rosa_hits++;
                else          eng->early_exit_margin_hits++;
                eng->last_best_tok = bestL;
                if (eng->r_pend_n >= rcap) arkm_flush_pending_r(eng);
                arkm_pool_end_burst(eng->pool);
                return ARK_MOSAIC_OK;
            }
            eng->last_best_tok = -1;
            int32_t last_K = 1;
            (void)arkm_flush_pending_r_ex(eng, &last_K);
            const int32_t* xR_last = ws->xR + (size_t)((last_K > 0) ? (last_K - 1) : 0) * (size_t)dm;
            arkm_compute_bilateral_readout_reuse_L_q18(
                eng, xfL_saved, xR_last, rosa_ptr_tok[s0], rosa_valid_q18[s0], 0, out_last_lp_mix_q18, NULL);
            arkm_pool_end_burst(eng->pool);
            return ARK_MOSAIC_OK;
        } else {
            for (int32_t li = 0; li < c->n_layers; ++li) {
                arkm_step_hemi_layer_batch_q18(eng, hL, li, T, ws->xL, ws->vfL, origin_trusted_q18 + s0, rosa_ptr_tok + s0, rosa_valid_q18 + s0, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
                arkm_step_hemi_layer_batch_q18(eng, hR, li, T, ws->xR, ws->vfR, origin_trusted_q18 + s0, rosa_ptr_tok + s0, rosa_valid_q18 + s0, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);

                int anc_slot = -1;
                for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
                if (anc_slot >= 0) {
                    if (eng->gamma_r2l_q18[anc_slot] != 0 && eng->U_r2l[anc_slot].w_tiles) {
                        arkm_exec_power_batch_q18(eng, &eng->U_r2l[anc_slot], ws->xR, T, 20, 1, ws->c_r);
                        for (int32_t t = 0; t < T; ++t) {
                            arkm_rms_unit_gain_q18(ws->c_r + (size_t)t * (size_t)c->callosum_r, c->callosum_r, ws->c_rn + (size_t)t * (size_t)c->callosum_r);
                        }
                        arkm_exec_power_batch_q18(eng, &eng->V_r2l[anc_slot], ws->c_rn, T, 20, 1, ws->up_tmp);
                        int32_t gr = eng->gamma_r2l_q18[anc_slot];
                        for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) ws->xL[i] = arkm_clamp_i32((int64_t)ws->xL[i] + (int64_t)arkm_mul_q18(gr, ws->up_tmp[i]));
                    }
                    if (eng->gamma_l2r_q18[anc_slot] != 0 && eng->U_l2r[anc_slot].w_tiles) {
                        arkm_exec_power_batch_q18(eng, &eng->U_l2r[anc_slot], ws->xL, T, 20, 1, ws->c_r);
                        for (int32_t t = 0; t < T; ++t) {
                            arkm_rms_unit_gain_q18(ws->c_r + (size_t)t * (size_t)c->callosum_r, c->callosum_r, ws->c_rn + (size_t)t * (size_t)c->callosum_r);
                        }
                        arkm_exec_power_batch_q18(eng, &eng->V_l2r[anc_slot], ws->c_rn, T, 20, 1, ws->up_tmp);
                        int32_t gl = eng->gamma_l2r_q18[anc_slot];
                        for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) ws->xR[i] = arkm_clamp_i32((int64_t)ws->xR[i] + (int64_t)arkm_mul_q18(gl, ws->up_tmp[i]));
                    }
                }
            }
        }

        if (target_ids && veto_e0 > veto_s0) {
            for (int32_t t = 0; t < T; ++t) {
                int32_t gt = s0 + t;
                if (gt < veto_s0 || gt >= veto_e0) continue;
                int32_t st3[3];
                arkm_compute_bilateral_readout_q18(
                    eng, ws->xL + (size_t)t * (size_t)dm, ws->xR + (size_t)t * (size_t)dm,
                    rosa_ptr_tok[gt], rosa_valid_q18[gt], target_ids[gt], tmp_lp, st3);
                if (st3[1] > max_nr) max_nr = st3[1];
                int32_t jn = arkm_mul_q18(st3[0], st3[1]);
                if (jn > max_jn) max_jn = jn;
                sum_nll += (int64_t)st3[2];
                if (out_span_preds && tmp_lp) {
                    int32_t best_v = 0;
                    for (int32_t v = 1; v < V; ++v) if (tmp_lp[v] > tmp_lp[best_v]) best_v = v;
                    out_span_preds[gt - veto_s0] = best_v;
                }
                cnt_v++;
            }
        }

        if (is_final && compute_last_logits && out_last_lp_mix_q18) {
            int32_t tl = T - 1, gl = s0 + tl;
            arkm_compute_bilateral_readout_q18(
                eng, ws->xL + (size_t)tl * (size_t)dm, ws->xR + (size_t)tl * (size_t)dm,
                rosa_ptr_tok[gl], rosa_valid_q18[gl], 0, out_last_lp_mix_q18, NULL);
        }
        if (eng->prof_enabled && T == 1) eng->prof_total_us += (arkm_now_us() - _pf_tot0);
    }

    arkm_free_aligned(tmp_lp);
    if (out_veto2_q18) {
        int32_t v1 = (int32_t)(((int64_t)max_nr * 2LL) / 11LL); /* max_nr / 5.5 */
        out_veto2_q18[0] = (v1 > max_jn) ? v1 : max_jn;
        out_veto2_q18[1] = (cnt_v > 0) ? (int32_t)(sum_nll / (int64_t)cnt_v) : 0;
    }
    arkm_pool_end_burst(eng->pool);
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_step_token(
    void* handle,
    int32_t token_id,
    int32_t origin_trusted_q18,
    int32_t rosa_ptr_tok,
    int32_t rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18,
    int32_t compute_logits,
    int32_t target_tok_for_veto,
    int32_t* out_lp_mix_q18,
    int32_t* out_stats2_q18
) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t rc = arkond_mosaic_q18_prefill_tokens(
        handle, &token_id, &origin_trusted_q18, &rosa_ptr_tok, &rosa_valid_q18,
        1, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18,
        compute_logits && !out_stats2_q18, NULL, 0, 0, out_lp_mix_q18, NULL, NULL);
    if (rc != 0) return rc;
    if (compute_logits && out_stats2_q18) {
        int32_t st3[3];
        arkm_compute_bilateral_readout_q18(
            eng, eng->ws.xL, eng->ws.xR, rosa_ptr_tok, rosa_valid_q18, target_tok_for_veto,
            out_lp_mix_q18, st3);
        out_stats2_q18[0] = st3[0];
        out_stats2_q18[1] = st3[1];
    }
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_route_prompt(
    void* handle, const int32_t* tail_ids, int32_t n_tail, const int32_t* struct_feats_q18,
    int32_t* out_mode, int32_t* out_probs_q18
) {
    if (!handle || n_tail <= 0) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t dm = eng->cfg.d_model, V = eng->cfg.vocab_size, nm = eng->cfg.n_modes;
    ArkHemiQ18* hL = &eng->hemi[0];

    int64_t sum_all[2048], sum_16[2048];
    memset(sum_all, 0, (size_t)dm * sizeof(int64_t));
    memset(sum_16, 0, (size_t)dm * sizeof(int64_t));
    int32_t n16 = (n_tail >= 16) ? 16 : n_tail;
    int32_t s16 = n_tail - n16;
    int32_t tmp_e[2048], tmp_ln[2048];

    for (int32_t t = 0; t < n_tail; ++t) {
        int32_t tid = tail_ids[t];
        if (tid < 0) tid = 0;
        if (tid >= V) tid = V - 1;
        arkm_lookup_emb_q18(hL, tid, dm, tmp_e);
        arkm_layernorm_q18(tmp_e, hL->ln0_w, hL->ln0_b, dm, 42950LL, tmp_ln);
        for (int32_t i = 0; i < dm; ++i) {
            sum_all[i] += (int64_t)tmp_ln[i];
            if (t >= s16) sum_16[i] += (int64_t)tmp_ln[i];
        }
    }
    int32_t vec[2048];
    for (int32_t i = 0; i < dm; ++i) {
        int64_t m_a = sum_all[i] / (int64_t)n_tail;
        int64_t m_16 = sum_16[i] / (int64_t)n16;
        vec[i] = arkm_clamp_i32((m_a + m_16) >> 1);
    }
    arkm_rms_unit_gain_q18(vec, dm, vec);

    int32_t lg_h[ARKM_MAX_MODES] = {0}, lg_s[ARKM_MAX_MODES] = {0};
    if (eng->rt_W_hid.w_tiles) arkm_exec_power_batch_q18(eng, &eng->rt_W_hid, vec, 1, 20, 0, lg_h);
    if (eng->rt_W_st.w_tiles && struct_feats_q18) arkm_exec_power_batch_q18(eng, &eng->rt_W_st, struct_feats_q18, 1, 20, 0, lg_s);

    int32_t lg[ARKM_MAX_MODES], mx = -2000000000;
    for (int m = 0; m < nm; ++m) {
        lg[m] = lg_h[m] + lg_s[m] + eng->rt_b_mode_q18[m];
        if (lg[m] > mx) mx = lg[m];
    }
    int64_t es_q24 = 0LL, p_q24[ARKM_MAX_MODES];
    for (int m = 0; m < nm; ++m) {
        p_q24[m] = arkon_exp_neg_q16_to_q24((int64_t)(mx - lg[m]) >> 2);
        es_q24 += p_q24[m];
    }
    if (es_q24 <= 0LL) es_q24 = 1LL;
    int best_m = 0;
    for (int m = 0; m < nm; ++m) {
        int32_t pr = hal_div_q18_i64(p_q24[m], es_q24);
        if (out_probs_q18) out_probs_q18[m] = pr;
        if (p_q24[m] > p_q24[best_m]) best_m = m;
    }
    if (out_mode) *out_mode = best_m;
    return ARK_MOSAIC_OK;
}

/* Continual Memory (`ArkUnit2x2Cartridge` `/teach`, `/mem`, `/sleep`) Native Entrypoints */
static void arkm_hash_bytes_to_vec64_q18(const uint8_t* s, size_t len, int32_t* out64_q18) {
    uint64_t st = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        st ^= (uint64_t)s[i];
        st *= 1099511628211ULL;
    }
    for (int j = 0; j < 64; ++j) {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        out64_q18[j] = (int32_t)((int64_t)(z & 0x3FFFFULL) - 131072LL);
    }
}

ARKM_API int32_t arkond_mosaic_q18_unit_teach(
    void* handle, const uint8_t* key_utf8, size_t key_len,
    const uint8_t* val_utf8, size_t val_len, uint32_t ctx_hash
) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t k64[64], v64[64];
    arkm_hash_bytes_to_vec64_q18(key_utf8, key_len, k64);
    arkm_hash_bytes_to_vec64_q18(val_utf8, val_len, v64);
    return hal_unit2x2_learn_oneshot_q18(eng->unit_cart, k64, v64, ctx_hash, 262144, 196608, 1, 1);
}

ARKM_API int32_t arkond_mosaic_q18_unit_query(
    void* handle, const uint8_t* key_utf8, size_t key_len,
    int32_t* out_gate_q18, int32_t* out_slot_id, int32_t* out_y_head8_q18
) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t q64[64], yg[64], doubt_q18 = 0, conf_q18 = 0, fusi_c = 0;
    arkm_hash_bytes_to_vec64_q18(key_utf8, key_len, q64);
    (void)hal_unit2x2_query_q18(eng->unit_cart, q64, yg, &doubt_q18, &conf_q18, &fusi_c);
    if (out_gate_q18) *out_gate_q18 = conf_q18;
    if (out_slot_id) *out_slot_id = fusi_c;
    if (out_y_head8_q18) memcpy(out_y_head8_q18, yg, 8 * sizeof(int32_t));
    return doubt_q18;
}

ARKM_API int32_t arkond_mosaic_q18_unit_sleep(void* handle, int32_t* out_sweeps, uint64_t* out_fnv64) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    return hal_unit2x2_sleep_consolidate_q18(eng->unit_cart, 16, 3, 14, out_sweeps, out_fnv64);
}

/* ============================================================================
 * SECTION 4B (`arkond v3.2`): Exact Speculative State Transaction Bank (`s_spec`),
 *             Batched `LM Head` Draft Verifier (`K <= 16`), & LE `ARKUNIT02` Codec
 * ============================================================================ */

static int32_t arkm_spec_save_hemi(ArkBilateralEngineQ18* eng, int hi) {
    size_t pln_sz = (size_t)eng->cfg.n_layers * (size_t)eng->cfg.d_model * sizeof(int32_t);
    size_t cnv_sz = (size_t)eng->cfg.n_layers * 3u * (size_t)eng->cfg.d_model * sizeof(int32_t);
    ArkHemiQ18* h = &eng->hemi[hi];
    size_t nb = h->total_wkv_elems * sizeof(int32_t);
    if (!h->prev_ln1_spec) h->prev_ln1_spec = (int32_t*)arkm_alloc_aligned(pln_sz, 64u);
    if (!h->conv_spec)     h->conv_spec     = (int32_t*)arkm_alloc_aligned(cnv_sz, 64u);
    if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
        size_t nb16 = h->total_wkv_elems * sizeof(int16_t);
        if (!h->s_spec_i16) h->s_spec_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
        if (!h->s_spec_rsh) h->s_spec_rsh = (uint8_t*)arkm_alloc_aligned(h->total_wkv_rows, 64u);
        if (!h->s_spec_i16 || !h->s_spec_rsh || !h->prev_ln1_spec || !h->conv_spec) return ARK_MOSAIC_ERR_OOM;
        memcpy(h->s_spec_i16, h->s_work_i16, nb16);
        memcpy(h->s_spec_rsh, h->s_work_rsh, h->total_wkv_rows);
    } else {
        if (!h->s_spec) h->s_spec = (int32_t*)arkm_alloc_aligned(nb, 64u);
        if (!h->s_spec || !h->prev_ln1_spec || !h->conv_spec) return ARK_MOSAIC_ERR_OOM;
        memcpy(h->s_spec, h->s_work, nb);
    }
    memcpy(h->prev_ln1_spec, h->prev_ln1_work, pln_sz);
    memcpy(h->conv_spec, h->conv_work, cnv_sz);
    return ARK_MOSAIC_OK;
}

static int32_t arkm_spec_abort_hemi(ArkBilateralEngineQ18* eng, int hi) {
    size_t pln_sz = (size_t)eng->cfg.n_layers * (size_t)eng->cfg.d_model * sizeof(int32_t);
    size_t cnv_sz = (size_t)eng->cfg.n_layers * 3u * (size_t)eng->cfg.d_model * sizeof(int32_t);
    ArkHemiQ18* h = &eng->hemi[hi];
    if (!h->prev_ln1_spec || !h->conv_spec) return ARK_MOSAIC_ERR_BOUNDS;
    if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
        if (!h->s_spec_i16 || !h->s_spec_rsh) return ARK_MOSAIC_ERR_BOUNDS;
        memcpy(h->s_work_i16, h->s_spec_i16, h->total_wkv_elems * sizeof(int16_t));
        memcpy(h->s_work_rsh, h->s_spec_rsh, h->total_wkv_rows);
    } else {
        if (!h->s_spec) return ARK_MOSAIC_ERR_BOUNDS;
        memcpy(h->s_work, h->s_spec, h->total_wkv_elems * sizeof(int32_t));
    }
    memcpy(h->prev_ln1_work, h->prev_ln1_spec, pln_sz);
    memcpy(h->conv_work, h->conv_spec, cnv_sz);
    return ARK_MOSAIC_OK;
}

static inline size_t arkm_align64_sz(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static uint8_t* arkm_ensure_spec_slab(ArkBilateralEngineQ18* eng, size_t need_bytes) {
    if (need_bytes == 0u) return NULL;
    if (eng->spec_slab && eng->spec_slab_bytes >= need_bytes) {
        return eng->spec_slab;
    }
    uint8_t* ns = (uint8_t*)arkm_alloc_aligned(need_bytes, 64u);
    if (!ns) return NULL;
    arkm_free_aligned(eng->spec_slab);
    eng->spec_slab = ns;
    eng->spec_slab_bytes = need_bytes;
    return ns;
}

/* Dedicated byte-identical speculative save/abort/commit — NEVER touches user `s_core` or `s_scar`! */
ARKM_API int32_t arkond_mosaic_q18_spec_save_exact(void* handle) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    arkm_flush_pending_r(eng);
    for (int hi = 0; hi < 2; ++hi) {
        int32_t rc = arkm_spec_save_hemi(eng, hi);
        if (rc != 0) return rc;
    }
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_spec_abort_exact(void* handle) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    eng->r_pend_n = 0;
    for (int hi = 0; hi < 2; ++hi) {
        int32_t rc = arkm_spec_abort_hemi(eng, hi);
        if (rc != 0) return rc;
    }
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_spec_commit_exact(void* handle) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    return ARK_MOSAIC_OK;
}

/* Verifies `draft_ids[0..K-1]` (`draft_ids[0]` = confirmed input token, `draft_ids[1..K-1]` = speculative tail)
 * in ONE batched forward + ONE batched `LM Head` (1x DRAM weight read across `K` tokens).
 * `arkond v3.24` (`P1`): Zero-Alloc reusable `spec_slab` + `hL`-Only `Mode 1E` verification on `Gen-3` (`causal_r2l_zero`),
 * guaranteeing `0`-bit equivalence to sequential `step_token` (`*out_accepted >= 1`) in BOTH bilateral & `Mode 1E`! */
ARKM_API int32_t arkond_mosaic_q18_verify_draft_k(
    void* handle,
    const int32_t* draft_ids,
    int32_t K_in,
    const int32_t* origin_trusted_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18,
    int32_t* out_accepted,
    int32_t* out_next_tok,
    int32_t* out_last_lp_mix_q18
) {
    if (!handle || !draft_ids || !out_accepted || !out_next_tok) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t dm = eng->cfg.d_model, V = eng->cfg.vocab_size;
    if (K_in <= 0 || dm <= 0 || dm > 2048 || V <= 0) return ARK_MOSAIC_ERR_BOUNDS;
    int32_t K = K_in;
    if (K > ARKM_MAX_DRAFT_K) K = ARKM_MAX_DRAFT_K;
    if (K > eng->ws.T_cap) K = eng->ws.T_cap;
    if (K < 1) K = 1;

    int32_t tr_buf[ARKM_MAX_DRAFT_K], rp_buf[ARKM_MAX_DRAFT_K], rv_buf[ARKM_MAX_DRAFT_K];
    for (int32_t k = 0; k < K; ++k) {
        tr_buf[k] = origin_trusted_q18 ? origin_trusted_q18[k] : 262144;
        rp_buf[k] = rosa_ptr_tok ? rosa_ptr_tok[k] : 0;
        rv_buf[k] = rosa_valid_q18 ? rosa_valid_q18[k] : 0;
    }

    int32_t rcap = (eng->r_pend_cap > 0 && eng->r_pend_cap <= ARKM_MAX_RPEND) ? eng->r_pend_cap : 0;
    int32_t l_only_spec = (eng->early_exit_enabled && rcap >= K &&
                           (eng->n_anchors == 0 || eng->r_pend_xL_anc[0] != NULL) &&
                           arkond_mosaic_q18_is_causal_r2l_zero(eng)) ? 1 : 0;
    int32_t rbase = 0;
    int32_t rc = 0;
    if (l_only_spec) {
        if (eng->r_pend_n + K > rcap) {
            arkm_flush_pending_r(eng);
        }
        rbase = eng->r_pend_n;
        rc = arkm_spec_save_hemi(eng, 0);
    } else {
        rc = arkond_mosaic_q18_spec_save_exact(handle);
    }
    if (rc != 0) return rc;

    int32_t n_layers = eng->cfg.n_layers;
    int32_t n_hemis = l_only_spec ? 1 : 2;
    int32_t want_rec = (K >= 2 && n_layers > 0) ? 1 : 0;
    int32_t use_sdot_b = arkon_q18_has_sdot_dotprod() && !eng->force_scalar;

    size_t xf_elems  = (size_t)K * (size_t)dm;
    size_t lg_elems  = (size_t)K * (size_t)V;
    size_t sz_rec1   = want_rec ? arkm_align64_sz((size_t)n_hemis * (size_t)n_layers * xf_elems * sizeof(int32_t)) : 0u;
    size_t sz_xf     = arkm_align64_sz(xf_elems * sizeof(int32_t));
    size_t sz_x16    = arkm_align64_sz(xf_elems * sizeof(int16_t));
    size_t sz_x8     = use_sdot_b ? arkm_align64_sz(xf_elems) : 0u;
    size_t sz_lg     = arkm_align64_sz(lg_elems * sizeof(int32_t));
    size_t sz_lp     = arkm_align64_sz((size_t)V * sizeof(int32_t));
    size_t rd_bytes  = (size_t)n_hemis * (sz_xf + sz_x16 + 2u * sz_x8 + sz_lg) + sz_lp;
    size_t tot_bytes = 7u * sz_rec1 + rd_bytes;

    int32_t rec_ok = 0;
    uint8_t* slab = arkm_ensure_spec_slab(eng, tot_bytes);
    if (slab && want_rec) {
        rec_ok = 1;
    } else if (!slab && want_rec) {
        /* Fallible `No OOM` fallback on tight 4 GB devices: allocate readout-only slab (`rec_ok = 0`). */
        sz_rec1 = 0u;
        slab = arkm_ensure_spec_slab(eng, rd_bytes);
    }
    if (!slab) {
        if (l_only_spec) (void)arkm_spec_abort_hemi(eng, 0);
        else             (void)arkond_mosaic_q18_spec_abort_exact(handle);
        return ARK_MOSAIC_ERR_OOM;
    }

    size_t cur_off = 0u;
    if (rec_ok) {
        eng->spec_rec_ks    = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_v     = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_aa    = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_bb    = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_d_all = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_ln1   = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_ln2   = (int32_t*)(void*)(slab + cur_off); cur_off += sz_rec1;
        eng->spec_rec_K = K;
        eng->spec_rec_active = 1;
    } else {
        eng->spec_rec_ks = eng->spec_rec_v = eng->spec_rec_aa = eng->spec_rec_bb = NULL;
        eng->spec_rec_d_all = eng->spec_rec_ln1 = eng->spec_rec_ln2 = NULL;
        eng->spec_rec_K = 0;
        eng->spec_rec_active = 0;
    }

    int32_t* xfL_b  = (int32_t*)(void*)(slab + cur_off); cur_off += sz_xf;
    int32_t* xfR_b  = l_only_spec ? NULL : (int32_t*)(void*)(slab + cur_off); if (!l_only_spec) cur_off += sz_xf;
    int16_t* xL16_b = (int16_t*)(void*)(slab + cur_off); cur_off += sz_x16;
    int16_t* xR16_b = l_only_spec ? NULL : (int16_t*)(void*)(slab + cur_off); if (!l_only_spec) cur_off += sz_x16;
    int8_t*  xLlo_b = NULL; int8_t* xLhi_b = NULL; int8_t* xRlo_b = NULL; int8_t* xRhi_b = NULL;
    if (use_sdot_b) {
        xLlo_b = (int8_t*)(void*)(slab + cur_off); cur_off += sz_x8;
        xLhi_b = (int8_t*)(void*)(slab + cur_off); cur_off += sz_x8;
        if (!l_only_spec) {
            xRlo_b = (int8_t*)(void*)(slab + cur_off); cur_off += sz_x8;
            xRhi_b = (int8_t*)(void*)(slab + cur_off); cur_off += sz_x8;
        }
    }
    int32_t* lgL_b  = (int32_t*)(void*)(slab + cur_off); cur_off += sz_lg;
    int32_t* lgR_b  = l_only_spec ? NULL : (int32_t*)(void*)(slab + cur_off); if (!l_only_spec) cur_off += sz_lg;
    int32_t* lp_tmp = (int32_t*)(void*)(slab + cur_off); cur_off += sz_lp;

    ArkHemiQ18 *hL = &eng->hemi[0], *hR = &eng->hemi[1];

    /* 1. ONE batched `T = K` trunk forward (`hL`-only on `Gen-3 Mode 1E`, or bilateral `hL + hR`). */
    if (l_only_spec) {
        for (int32_t t = 0; t < K; ++t) {
            eng->r_pend_tok[rbase + t]  = draft_ids[t];
            eng->r_pend_orig[rbase + t] = tr_buf[t];
            eng->r_pend_rp[rbase + t]   = rp_buf[t];
            eng->r_pend_rv[rbase + t]   = rv_buf[t];
            eng->r_pend_gv3[rbase + t]  = gate_v3_q18;
            eng->r_pend_gag[rbase + t]  = gate_agentic_q18;
            eng->r_pend_gsc[rbase + t]  = gate_step_commit_q18;
        }
        arkm_pool_begin_burst(eng->pool);
        arkm_pool_set_active_threads(eng->pool, (K == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
        for (int32_t t = 0; t < K; ++t) {
            int32_t tid = draft_ids[t];
            if (tid < 0) tid = 0;
            if (tid >= V) tid = V - 1;
            int32_t eL[2048];
            arkm_lookup_emb_q18(hL, tid, dm, eL);
            arkm_layernorm_q18(eL, hL->ln0_w, hL->ln0_b, dm, 42950LL, eng->ws.xL + (size_t)t * (size_t)dm);
        }
        for (int32_t li = 0; li < n_layers; ++li) {
            arkm_step_hemi_layer_batch_q18(
                eng, hL, li, K, eng->ws.xL, eng->ws.vfL,
                tr_buf, rp_buf, rv_buf, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
            int anc_slot = -1;
            for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
            if (anc_slot >= 0 && eng->r_pend_xL_anc[anc_slot]) {
                memcpy(eng->r_pend_xL_anc[anc_slot] + (size_t)rbase * (size_t)dm,
                       eng->ws.xL, xf_elems * sizeof(int32_t));
            }
        }
        arkm_pool_end_burst(eng->pool);
        rc = ARK_MOSAIC_OK;
    } else {
        rc = arkond_mosaic_q18_prefill_tokens(
            handle, draft_ids, tr_buf, rp_buf, rv_buf, K,
            gate_v3_q18, gate_agentic_q18, gate_step_commit_q18,
            0, NULL, 0, 0, NULL, NULL, NULL);
    }
    eng->spec_rec_active = 0;
    eng->spec_rec_K = 0;
    if (rc != 0) {
        eng->spec_rec_ks = eng->spec_rec_v = eng->spec_rec_aa = eng->spec_rec_bb = NULL;
        eng->spec_rec_d_all = eng->spec_rec_ln1 = eng->spec_rec_ln2 = NULL;
        if (l_only_spec) (void)arkm_spec_abort_hemi(eng, 0);
        else             (void)arkond_mosaic_q18_spec_abort_exact(handle);
        return rc;
    }

    ArkLmHeadBatchJobQ18 lmjb;
    memset(&lmjb, 0, sizeof(lmjb));
    lmjb.emb_L_i8 = hL->emb_i8;
    lmjb.emb_R_i8 = l_only_spec ? NULL : hR->emb_i8;
    lmjb.sc_L_q18 = hL->emb_scale_q18;
    lmjb.sc_R_q18 = l_only_spec ? NULL : hR->emb_scale_q18;
    lmjb.i4_L_pack = hL->emb_i4_pack;
    lmjb.i4_L_qstep = hL->emb_g32_qstep;
    lmjb.i4_R_pack = l_only_spec ? NULL : hR->emb_i4_pack;
    lmjb.i4_R_qstep = l_only_spec ? NULL : hR->emb_g32_qstep;
    lmjb.force_scalar = eng->force_scalar;
    lmjb.xL_i16_batch = xL16_b;
    lmjb.xR_i16_batch = xR16_b;
    lmjb.xL_lo_batch = xLlo_b; lmjb.xL_hi_batch = xLhi_b;
    lmjb.xR_lo_batch = xRlo_b; lmjb.xR_hi_batch = xRhi_b;
    lmjb.use_sdot = (hL->emb_i4_pack != NULL) ? 0 : use_sdot_b;
    lmjb.K = K; lmjb.d_model = dm; lmjb.vocab_size = V;
    lmjb.out_L_batch = lgL_b;
    lmjb.out_R_batch = lgR_b;

    for (int32_t k = 0; k < K; ++k) {
        int32_t* xfL = xfL_b + (size_t)k * (size_t)dm;
        arkm_layernorm_q18(eng->ws.xL + (size_t)k * (size_t)dm, hL->ln_out_w, hL->ln_out_b, dm, 42950LL, xfL);
        if (eng->unit_enabled && eng->unit_cart && dm >= 64 && eng->unit_cart->step_clock > 0U) {
            int32_t yg[64], doubt_q18 = 0, gate_q18 = 0, fusi_c = 0;
            (void)hal_unit2x2_query_q18(eng->unit_cart, xfL, yg, &doubt_q18, &gate_q18, &fusi_c);
            if (gate_q18 > 4096) {
                for (int i = 0; i < 64; ++i) xfL[i] = arkm_clamp_i32((int64_t)xfL[i] + (int64_t)arkm_ashr32(yg[i], 2));
            }
        }
        uint32_t mxL_u = 1u;
        for (int32_t i = 0; i < dm; ++i) {
            uint32_t aL = arkm_abs_u32(xfL[i]);
            if (aL > mxL_u) mxL_u = aL;
        }
        lmjb.inv_xL_q18[k] = (mxL_u > 2147483647u) ? 2147483647 : (int32_t)mxL_u;
        int16_t* oL16 = xL16_b + (size_t)k * (size_t)dm;
        for (int32_t i = 0; i < dm; ++i) {
            oL16[i] = (int16_t)(((int64_t)xfL[i] * 16384LL) / (int64_t)mxL_u);
        }
        if (use_sdot_b) {
            arkm_split_i16_to_i8_pair(oL16, dm, xLlo_b + (size_t)k * (size_t)dm, xLhi_b + (size_t)k * (size_t)dm);
        }
        if (!l_only_spec) {
            int32_t* xfR = xfR_b + (size_t)k * (size_t)dm;
            arkm_layernorm_q18(eng->ws.xR + (size_t)k * (size_t)dm, hR->ln_out_w, hR->ln_out_b, dm, 42950LL, xfR);
            uint32_t mxR_u = 1u;
            for (int32_t i = 0; i < dm; ++i) {
                uint32_t aR = arkm_abs_u32(xfR[i]);
                if (aR > mxR_u) mxR_u = aR;
            }
            lmjb.inv_xR_q18[k] = (mxR_u > 2147483647u) ? 2147483647 : (int32_t)mxR_u;
            int16_t* oR16 = xR16_b + (size_t)k * (size_t)dm;
            for (int32_t i = 0; i < dm; ++i) {
                oR16[i] = (int16_t)(((int64_t)xfR[i] * 16384LL) / (int64_t)mxR_u);
            }
            if (use_sdot_b) {
                arkm_split_i16_to_i8_pair(oR16, dm, xRlo_b + (size_t)k * (size_t)dm, xRhi_b + (size_t)k * (size_t)dm);
            }
        }
    }

    /* 2. ONE batched `LM Head` pass across all `K` tokens (`80 MB` `hL`-only on `Gen-3 Mode 1E`, or `160 MB` bilateral!). */
    arkm_pool_begin_burst(eng->pool);
    arkm_pool_set_active_threads(eng->pool, eng->active_threads_pf);
    arkm_pool_run_static(eng->pool, (V + 255) >> 8, arkm_lm_head_tile256_batch_worker_q18, &lmjb);

    /* 3. Exact greedy verification (`strict >` tie-break matching Rust, plus Dual-Criterion `Mode 1E` + Lazy-R miss fallback!). */
    int32_t accepted = 1;
    int32_t next_tok = 0;
    int32_t did_miss_flush = 0;
    if (l_only_spec) {
        arkm_pool_set_active_threads(eng->pool, eng->active_threads_t1);
        for (int32_t k = 0; k < K; ++k) {
            int32_t lamL = 0, bestL = 0, maxL_lp = (-2147483647 - 1), secL_lp = (-2147483647 - 1);
            arkm_apply_rosa_bayesian_mix_mode1e_par_q18(
                eng, hL, dm, V,
                xfL_b + (size_t)k * (size_t)dm,
                lgL_b + (size_t)k * (size_t)V,
                rp_buf[k], rv_buf[k],
                lp_tmp, &lamL, &bestL, &maxL_lp, &secL_lp);
            int64_t md = (int64_t)maxL_lp - (int64_t)secL_lp;
            if (md < 0LL) md = 0LL;
            if (md > 2147483647LL) md = 2147483647LL;
            int32_t marginL_lp = (int32_t)md;
            eng->early_exit_total++;
            int32_t rosa_hit = (rv_buf[k] >= eng->early_exit_min_rosa_q18 &&
                                maxL_lp >= eng->early_exit_thresh_lp_q18 &&
                                bestL == rp_buf[k]);
            int32_t marg_hit = (eng->early_exit_margin_q18 > 0 &&
                                maxL_lp >= eng->early_exit_hi_conf_q18 &&
                                marginL_lp >= eng->early_exit_margin_q18);
            if (rosa_hit || marg_hit) {
                eng->early_exit_hits++;
                if (rosa_hit) eng->early_exit_rosa_hits++;
                else          eng->early_exit_margin_hits++;
                accepted = k + 1;
                next_tok = bestL;
                if (out_last_lp_mix_q18) {
                    memcpy(out_last_lp_mix_q18, lp_tmp, (size_t)V * sizeof(int32_t));
                }
                if (k + 1 >= K || bestL != draft_ids[k + 1]) {
                    break;
                }
            } else {
                did_miss_flush = 1;
                eng->r_pend_n = rbase + k + 1;
                int32_t last_K = 1;
                (void)arkm_flush_pending_r_ex(eng, &last_K);
                const int32_t* xR_last = eng->ws.xR + (size_t)((last_K > 0) ? (last_K - 1) : 0) * (size_t)dm;
                memcpy(eng->logits_L_q18, lgL_b + (size_t)k * (size_t)V, (size_t)V * sizeof(int32_t));
                arkm_compute_bilateral_readout_reuse_L_q18(
                    eng, xfL_b + (size_t)k * (size_t)dm, xR_last, rp_buf[k], rv_buf[k], 0, lp_tmp, NULL);
                int32_t best_id = 0;
                for (int32_t v = 1; v < V; ++v) {
                    if (lp_tmp[v] > lp_tmp[best_id]) best_id = v;
                }
                accepted = k + 1;
                next_tok = best_id;
                if (out_last_lp_mix_q18) {
                    memcpy(out_last_lp_mix_q18, lp_tmp, (size_t)V * sizeof(int32_t));
                }
                break;
            }
        }
    } else {
        for (int32_t k = 0; k < K; ++k) {
            arkm_fuse_bilateral_logits_q18(
                eng, dm, V,
                xfL_b + (size_t)k * (size_t)dm,
                xfR_b + (size_t)k * (size_t)dm,
                lgL_b + (size_t)k * (size_t)V,
                lgR_b + (size_t)k * (size_t)V,
                rp_buf[k], rv_buf[k], 0, lp_tmp, NULL);
            int32_t best_id = 0;
            for (int32_t v = 1; v < V; ++v) {
                if (lp_tmp[v] > lp_tmp[best_id]) best_id = v;
            }
            accepted = k + 1;
            next_tok = best_id;
            if (out_last_lp_mix_q18) {
                memcpy(out_last_lp_mix_q18, lp_tmp, (size_t)V * sizeof(int32_t));
            }
            if (k + 1 >= K || best_id != draft_ids[k + 1]) {
                break;
            }
        }
    }
    arkm_pool_end_burst(eng->pool);

    if (l_only_spec && !did_miss_flush) {
        eng->r_pend_n = rbase + accepted;
    }

    if (accepted == K) {
        (void)arkond_mosaic_q18_spec_commit_exact(handle);
    } else if (rec_ok) {
        /* `arkond v3.21/v3.24`: Zero-Replay exact rollback (`0` weight reads, ONLY WKV-7 recurrence over `accepted` tokens!). */
        rc = l_only_spec ? arkm_spec_abort_hemi(eng, 0) : arkond_mosaic_q18_spec_abort_exact(handle);
        if (rc == 0) {
            arkm_pool_begin_burst(eng->pool);
            arkm_pool_set_active_threads(eng->pool, eng->active_threads_pf);
            for (int32_t hi = 0; hi < n_hemis; ++hi) {
                ArkHemiQ18* h = &eng->hemi[hi];
                for (int32_t li = 0; li < n_layers; ++li) {
                    ArkLayerQ18* lw = &h->layers[li];
                    int32_t N = lw->head_dim, H = lw->n_heads;
                    size_t rec_off = ((size_t)hi * (size_t)n_layers + (size_t)li) * (size_t)K * (size_t)dm;
                    const int32_t* rec_ks  = eng->spec_rec_ks    + rec_off;
                    const int32_t* rec_v   = eng->spec_rec_v     + rec_off;
                    const int32_t* rec_aa  = eng->spec_rec_aa    + rec_off;
                    const int32_t* rec_bb  = eng->spec_rec_bb    + rec_off;
                    const int32_t* rec_d   = eng->spec_rec_d_all + rec_off;
                    const int32_t* rec_ln1 = eng->spec_rec_ln1   + rec_off;
                    const int32_t* rec_ln2 = eng->spec_rec_ln2   + rec_off;
                    memcpy(h->prev_ln1_work + (size_t)li * (size_t)dm,
                           rec_ln1 + (size_t)(accepted - 1) * (size_t)dm,
                           (size_t)dm * sizeof(int32_t));
                    int32_t* cnv_l = h->conv_work + (size_t)li * 3u * (size_t)dm;
                    for (int32_t t = 0; t < accepted; ++t) {
                        const int32_t* l2t = rec_ln2 + (size_t)t * (size_t)dm;
                        for (int32_t i = 0; i < dm; ++i) {
                            cnv_l[0 * dm + i] = cnv_l[1 * dm + i];
                            cnv_l[1 * dm + i] = cnv_l[2 * dm + i];
                            cnv_l[2 * dm + i] = l2t[i];
                        }
                    }
                    ArkWkvHeadJobQ18 wjob = {
                        rec_ks, rec_ks, rec_v, rec_aa, rec_bb, rec_d,
                        h->s_work + h->layer_wkv_offset[li], eng->ws.y_wkv, N, accepted, dm,
                        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, (3 * N) >> 2,
                        (eng->use_swork_i16 && h->s_work_i16) ? (h->s_work_i16 + h->layer_wkv_offset[li]) : NULL,
                        (eng->use_swork_i16 && h->s_work_rsh) ? (h->s_work_rsh + h->layer_wkv_row_offset[li]) : NULL
                    };
                    arkm_pool_run_static(eng->pool, H, arkm_wkv7_head_worker_q18, &wjob);
                }
            }
            arkm_pool_end_burst(eng->pool);
        }
    } else if (l_only_spec) {
        rc = arkm_spec_abort_hemi(eng, 0);
        if (rc == 0) {
            arkm_pool_begin_burst(eng->pool);
            arkm_pool_set_active_threads(eng->pool, (accepted == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
            for (int32_t t = 0; t < accepted; ++t) {
                int32_t tid = draft_ids[t];
                if (tid < 0) tid = 0;
                if (tid >= V) tid = V - 1;
                int32_t eL[2048];
                arkm_lookup_emb_q18(hL, tid, dm, eL);
                arkm_layernorm_q18(eL, hL->ln0_w, hL->ln0_b, dm, 42950LL, eng->ws.xL + (size_t)t * (size_t)dm);
            }
            for (int32_t li = 0; li < n_layers; ++li) {
                arkm_step_hemi_layer_batch_q18(
                    eng, hL, li, accepted, eng->ws.xL, eng->ws.vfL,
                    tr_buf, rp_buf, rv_buf, gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
            }
            arkm_pool_end_burst(eng->pool);
        }
    } else {
        /* Fallback: byte-identical rollback to `S_0` and exact replay of verified `draft_ids[0..accepted-1]`. */
        rc = arkond_mosaic_q18_spec_abort_exact(handle);
        if (rc == 0) {
            rc = arkond_mosaic_q18_prefill_tokens(
                handle, draft_ids, tr_buf, rp_buf, rv_buf, accepted,
                gate_v3_q18, gate_agentic_q18, gate_step_commit_q18,
                0, NULL, 0, 0, NULL, NULL, NULL);
        }
    }
    eng->spec_rec_ks = eng->spec_rec_v = eng->spec_rec_aa = eng->spec_rec_bb = NULL;
    eng->spec_rec_d_all = eng->spec_rec_ln1 = eng->spec_rec_ln2 = NULL;
    if (rc != 0) return rc;
    eng->last_best_tok = next_tok;
    if (l_only_spec && !did_miss_flush && eng->r_pend_n >= rcap) {
        arkm_flush_pending_r(eng);
    }
    *out_accepted = accepted;
    *out_next_tok = next_tok;
    return ARK_MOSAIC_OK;
}

/* Deterministic Little-Endian Field-by-Field `ARKUNIT02` Codec (no ABI struct dumps!). */
static inline void arkm_put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t arkm_get_u32_le(const uint8_t* src) {
    return (uint32_t)src[0]
         | ((uint32_t)src[1] << 8)
         | ((uint32_t)src[2] << 16)
         | ((uint32_t)src[3] << 24);
}

static size_t arkm_unit_le_size(void) {
    /* S_core(4096*4) + S_work(4096*4) + slot_sig(256*4) + slot_last_step(256*4)
     * + v_key(256*4) + c_fusi(256) + ctx_count(256) + ctx_ring(256*4*4) + prev_err(256*4)
     * + step_clock(4) + sleep_cycles(4) + rosa_buf(128 * (64*4 + 64*4 + 4 + 4 + 1 + 3)) */
    return 108552u;
}

ARKM_API size_t arkond_mosaic_q18_unit_export_le(void* handle, uint8_t* dst, size_t cap) {
    size_t need = arkm_unit_le_size();
    if (!handle || !dst) return need;
    if (cap < need) return 0u;
    const ArkBilateralEngineQ18* eng = (const ArkBilateralEngineQ18*)handle;
    const ArkmUnit2x2Cartridge* c = eng->unit_cart;
    if (!c) return 0u;

    size_t off = 0u;
    for (int i = 0; i < ARKM_UNIT_D * ARKM_UNIT_D; ++i) { arkm_put_u32_le(dst + off, (uint32_t)c->S_core[i]); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_D * ARKM_UNIT_D; ++i) { arkm_put_u32_le(dst + off, (uint32_t)c->S_work[i]); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { arkm_put_u32_le(dst + off, c->slot_sig[i]); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { arkm_put_u32_le(dst + off, c->slot_last_step[i]); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { arkm_put_u32_le(dst + off, (uint32_t)c->v_key_q18[i]); off += 4u; }
    memcpy(dst + off, c->c_fusi, ARKM_UNIT_SLOTS); off += ARKM_UNIT_SLOTS;
    memcpy(dst + off, c->ctx_count, ARKM_UNIT_SLOTS); off += ARKM_UNIT_SLOTS;
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) {
        for (int j = 0; j < ARKM_CTX_RING; ++j) { arkm_put_u32_le(dst + off, c->ctx_ring[i][j]); off += 4u; }
    }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { arkm_put_u32_le(dst + off, (uint32_t)c->prev_err_q18[i]); off += 4u; }
    arkm_put_u32_le(dst + off, c->step_clock); off += 4u;
    arkm_put_u32_le(dst + off, c->sleep_cycles); off += 4u;
    for (int r = 0; r < ARKM_ROSA_CAP; ++r) {
        const ArkmRosaEpisodeRef* ep = &c->rosa_buf[r];
        for (int j = 0; j < ARKM_UNIT_D; ++j) { arkm_put_u32_le(dst + off, (uint32_t)ep->k_q18[j]); off += 4u; }
        for (int j = 0; j < ARKM_UNIT_D; ++j) { arkm_put_u32_le(dst + off, (uint32_t)ep->v_q18[j]); off += 4u; }
        arkm_put_u32_le(dst + off, ep->key_sig); off += 4u;
        arkm_put_u32_le(dst + off, (uint32_t)ep->slot_id); off += 4u;
        dst[off++] = ep->active ? 1u : 0u;
        dst[off++] = 0u; dst[off++] = 0u; dst[off++] = 0u;
    }
    return off;
}

ARKM_API int32_t arkond_mosaic_q18_unit_import_le(void* handle, const uint8_t* src, size_t len) {
    if (!handle || !src) return ARK_MOSAIC_ERR_NULL;
    if (len != arkm_unit_le_size()) return ARK_MOSAIC_ERR_BOUNDS;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    ArkmUnit2x2Cartridge* c = eng->unit_cart;
    if (!c) return ARK_MOSAIC_ERR_NULL;

    size_t off = 0u;
    for (int i = 0; i < ARKM_UNIT_D * ARKM_UNIT_D; ++i) { c->S_core[i] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_D * ARKM_UNIT_D; ++i) { c->S_work[i] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { c->slot_sig[i] = arkm_get_u32_le(src + off); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { c->slot_last_step[i] = arkm_get_u32_le(src + off); off += 4u; }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { c->v_key_q18[i] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
    memcpy(c->c_fusi, src + off, ARKM_UNIT_SLOTS); off += ARKM_UNIT_SLOTS;
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) {
        uint8_t cnt = src[off + (size_t)i];
        c->ctx_count[i] = (cnt <= ARKM_CTX_RING) ? cnt : ARKM_CTX_RING;
    }
    off += ARKM_UNIT_SLOTS;
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) {
        for (int j = 0; j < ARKM_CTX_RING; ++j) { c->ctx_ring[i][j] = arkm_get_u32_le(src + off); off += 4u; }
    }
    for (int i = 0; i < ARKM_UNIT_SLOTS; ++i) { c->prev_err_q18[i] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
    c->step_clock = arkm_get_u32_le(src + off); off += 4u;
    c->sleep_cycles = arkm_get_u32_le(src + off); off += 4u;
    for (int r = 0; r < ARKM_ROSA_CAP; ++r) {
        ArkmRosaEpisodeRef* ep = &c->rosa_buf[r];
        for (int j = 0; j < ARKM_UNIT_D; ++j) { ep->k_q18[j] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
        for (int j = 0; j < ARKM_UNIT_D; ++j) { ep->v_q18[j] = (int32_t)arkm_get_u32_le(src + off); off += 4u; }
        ep->key_sig = arkm_get_u32_le(src + off); off += 4u;
        ep->slot_id = (int32_t)arkm_get_u32_le(src + off); off += 4u;
        ep->active = src[off] ? 1u : 0u;
        ep->pad[0] = ep->pad[1] = ep->pad[2] = 0u;
        off += 4u;
    }
    return ARK_MOSAIC_OK;
}

/* ============================================================================
 * SECTION 5: `ARKPWR02` (`b"ARKPWR02"`) Pre-Tiled 64B/64KiB Read-Only Container
 *            (Zero-Copy `--mmap` Loader + Deterministic Synthetic Serializer!)
 * ============================================================================ */

typedef struct {
    uint8_t  magic[8];      /* "ARKPWR02" */
    uint32_t version;       /* 2 */
    uint32_t flags;         /* bit0: 64KiB-aligned brick regions */
    int32_t  d_model;
    int32_t  d_bus;
    int32_t  d_ff_sh;
    int32_t  d_ff_exp;
    int32_t  d_brick;
    int32_t  lora_r;
    int32_t  n_layers;
    int32_t  n_exp;
    int32_t  n_bricks;
    int32_t  vocab_size;
    int32_t  callosum_r;
    int32_t  n_modes;
    int32_t  n_st_feats;
    uint32_t brick_present_mask[2]; /* bitmask of bricks present in file per hemi */
    uint64_t payload_fnv64;
    uint64_t reserved[5];   /* pads header to exact 128 bytes (64B-aligned) */
} ArkPwr02Header;

static uint64_t arkm_splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t arkm_fnv64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

static int arkm_write_pad(FILE* fp, size_t* off, size_t align) {
    size_t rem = *off & (align - 1u);
    if (rem == 0u) return 0;
    size_t pad = align - rem;
    uint8_t z[256];
    memset(z, 0, sizeof(z));
    while (pad > 0u) {
        size_t chunk = (pad > sizeof(z)) ? sizeof(z) : pad;
        if (fwrite(z, 1, chunk, fp) != chunk) return -1;
        *off += chunk;
        pad -= chunk;
    }
    return 0;
}

static int arkm_write_synth_mat(FILE* fp, size_t* off, uint64_t* seed, int32_t d_in, int32_t d_out, int32_t alpha_val_q20) {
    if (arkm_write_pad(fp, off, 64u) != 0) return -1;
    int32_t d_out_pad32 = (d_out + 31) & ~31;
    int32_t n_tiles32 = d_out_pad32 >> 5;
    int32_t gl = (d_in % 64 == 0) ? 64 : ((d_in % 32 == 0) ? 32 : d_in);
    int32_t ng = d_in / gl;
    size_t w_words = (size_t)n_tiles32 * (size_t)ng * (size_t)gl * 4u;
    size_t a_words = (size_t)n_tiles32 * (size_t)ng * 32u;

    for (size_t i = 0; i < w_words; ++i) {
        uint64_t r = arkm_splitmix64(seed);
        uint32_t packed = 0u;
        for (int s = 0; s < 8; ++s) {
            uint32_t cd = (uint32_t)((r >> (s * 4)) % 9ULL);
            packed |= ((uint32_t)ARKM_CODE9_TO_NIB[cd] << (s * 4));
        }
        if (fwrite(&packed, sizeof(uint32_t), 1, fp) != 1) return -1;
    }
    *off += w_words * sizeof(uint32_t);
    if (arkm_write_pad(fp, off, 64u) != 0) return -1;

    for (size_t i = 0; i < a_words; ++i) {
        int32_t al = alpha_val_q20 + (int32_t)(arkm_splitmix64(seed) % 4096ULL);
        if (fwrite(&al, sizeof(int32_t), 1, fp) != 1) return -1;
    }
    *off += a_words * sizeof(int32_t);
    return arkm_write_pad(fp, off, 64u);
}

static size_t arkm_layer_vec_count(const ArkMosaicConfigQ18* c, int32_t has_rosa) {
    size_t n = 0;
    n += (size_t)(6 * c->d_model);       /* ln1_w/b, ln2_w/b, gn_w/b */
    n += (size_t)(6 * c->d_model);       /* x_mix */
    n += (size_t)(7 * c->d_model);       /* w0, a0, dt0, origin_gate, k_k, k_a, r_k */
    n += (size_t)(8 * c->d_model * c->lora_r); /* w1,w2,a1,a2,g1,g2,dt1,dt2 */
    n += 64u;                            /* torus_Q64 */
    n += (size_t)(4 * c->d_model);       /* conv_w */
    n += (size_t)(c->d_model * c->n_exp) + (size_t)c->n_exp; /* W_router, router_bias */
    n += (size_t)(c->d_model * 3) + 3u;  /* rw_dom, rbb_dom */
    if (has_rosa) {
        n += (size_t)(2 * c->d_model * c->callosum_r + c->d_model + 1);
    }
    return n;
}

static FILE* arkm_fopen_utf8_wb(const char* path) {
    if (!path) return NULL;
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wlen > 0 && wlen <= 32767) {
        wchar_t* wpath = (wchar_t*)malloc((size_t)wlen * sizeof(wchar_t));
        if (wpath) {
            FILE* fp = NULL;
            if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen) > 0) {
                fp = _wfopen(wpath, L"wb");
            }
            free(wpath);
            if (fp) return fp;
        }
    }
#endif
    return fopen(path, "wb");
}

/* Generates a deterministic `ARKPWR02` pre-tiled `64B`/`64KiB`-aligned container for instant `--mmap` verification
 * (`mini=1` -> `~1.8 MiB` compact 2x2 bilateral model with all 10 `B1..B10` 64KiB-aligned bricks!). */
ARKM_API int32_t arkond_mosaic_q18_write_synthetic_arkpwr02(const char* path, int32_t mini, uint64_t seed_in) {
    FILE* fp = arkm_fopen_utf8_wb(path);
    if (!fp) return ARK_MOSAIC_ERR_IO;
    ArkPwr02Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "ARKPWR02", 8);
    hdr.version = 2u;
    hdr.flags = 1u;
    if (mini == 2) {
        hdr.d_model = 256; hdr.d_bus = 256; hdr.d_ff_sh = 256; hdr.d_ff_exp = 256;
        hdr.d_brick = 128; hdr.lora_r = 8;  hdr.n_layers = 2;  hdr.n_exp = 2;
        hdr.n_bricks = 2;  hdr.vocab_size = 256; hdr.callosum_r = 32;
        hdr.n_modes = 4;   hdr.n_st_feats = 10;
    } else if (mini) {
        hdr.d_model = 64; hdr.d_bus = 32; hdr.d_ff_sh = 96; hdr.d_ff_exp = 64;
        hdr.d_brick = 64; hdr.lora_r = 8; hdr.n_layers = 2; hdr.n_exp = 4;
        hdr.n_bricks = 5; hdr.vocab_size = 512; hdr.callosum_r = 32;
        hdr.n_modes = 4;  hdr.n_st_feats = 10;
    } else {
        hdr.d_model = 1280; hdr.d_bus = 512; hdr.d_ff_sh = 1920; hdr.d_ff_exp = 1280;
        hdr.d_brick = 1024; hdr.lora_r = 32; hdr.n_layers = 21;  hdr.n_exp = 6;
        hdr.n_bricks = 5;   hdr.vocab_size = 65536; hdr.callosum_r = 64;
        hdr.n_modes = 4;    hdr.n_st_feats = 10;
    }
    hdr.brick_present_mask[0] = (1u << hdr.n_bricks) - 1u;
    hdr.brick_present_mask[1] = (1u << hdr.n_bricks) - 1u;

    size_t off = sizeof(hdr);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return ARK_MOSAIC_ERR_IO; }

    ArkMosaicConfigQ18 cfg;
    cfg.d_model = hdr.d_model; cfg.d_bus = hdr.d_bus; cfg.d_ff_sh = hdr.d_ff_sh; cfg.d_ff_exp = hdr.d_ff_exp;
    cfg.d_brick = hdr.d_brick; cfg.lora_r = hdr.lora_r; cfg.n_layers = hdr.n_layers; cfg.n_exp = hdr.n_exp;
    cfg.n_bricks = hdr.n_bricks; cfg.vocab_size = hdr.vocab_size; cfg.callosum_r = hdr.callosum_r;
    cfg.n_modes = hdr.n_modes; cfg.n_st_feats = hdr.n_st_feats;

    uint64_t seed = seed_in ? seed_in : 20261228ULL;
    const int32_t al_base = 16384; /* ~0.0156 in Q20 */

    for (int hi = 0; hi < 2; ++hi) {
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        /* 1. emb_i8 `[V, D]` + emb_scale_q18 `[V]` + globals `[5*D + 6]` */
        size_t emb_n = (size_t)cfg.vocab_size * (size_t)cfg.d_model;
        for (size_t i = 0; i < emb_n; ++i) {
            int8_t v = (int8_t)((int)(arkm_splitmix64(&seed) % 63ULL) - 31);
            if (fwrite(&v, 1, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        }
        off += emb_n;
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        for (int32_t v = 0; v < cfg.vocab_size; ++v) {
            int32_t sc = 4096 + (int32_t)(arkm_splitmix64(&seed) % 2048ULL);
            if (fwrite(&sc, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        }
        off += (size_t)cfg.vocab_size * 4u;
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }

        size_t g_cnt = (size_t)(5 * cfg.d_model + 6);
        for (size_t i = 0; i < g_cnt; ++i) {
            int32_t gv = (i < (size_t)cfg.d_model || (i >= (size_t)(2 * cfg.d_model) && i < (size_t)(3 * cfg.d_model)))
                       ? (int32_t)ARKM_Q18_ONE
                       : ((int32_t)(arkm_splitmix64(&seed) % 16384ULL) - 8192);
            if (fwrite(&gv, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        }
        off += g_cnt * 4u;
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }

        /* 2. Trunk layers `[0..L-1]` */
        for (int32_t li = 0; li < cfg.n_layers; ++li) {
            int32_t has_rosa = (li == cfg.n_layers - 1) ? 1 : 0;
            if (fwrite(&has_rosa, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
            off += 4u;
            if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }

            size_t vc = arkm_layer_vec_count(&cfg, has_rosa);
            for (size_t i = 0; i < vc; ++i) {
                int32_t vv = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384);
                if (i < (size_t)cfg.d_model || (i >= (size_t)(2 * cfg.d_model) && i < (size_t)(3 * cfg.d_model)) ||
                    (i >= (size_t)(4 * cfg.d_model) && i < (size_t)(5 * cfg.d_model))) {
                    vv = (int32_t)ARKM_Q18_ONE;
                }
                if (fwrite(&vv, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
            }
            off += vc * 4u;
            if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_ff_sh, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_ff_sh, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_bus, al_base) != 0 ||
                arkm_write_synth_mat(fp, &off, &seed, cfg.d_bus, cfg.d_model, al_base) != 0) {
                fclose(fp); return ARK_MOSAIC_ERR_IO;
            }
            for (int e = 0; e < cfg.n_exp; ++e) {
                if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.d_ff_exp, al_base) != 0 ||
                    arkm_write_synth_mat(fp, &off, &seed, cfg.d_ff_exp, cfg.d_model, al_base) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
            }
        }

        /* 3. `64 KiB`-Aligned Sovereign Brick Bank (`b = 0..4` -> `B1..B10`, `DiscardVirtualMemory`/`MADV_DONTNEED` ready!) */
        for (int b = 0; b < cfg.n_bricks; ++b) {
            if (arkm_write_pad(fp, &off, 65536u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
            size_t b_start = off;
            for (int32_t li = 0; li < cfg.n_layers; ++li) {
                int32_t gam5[5] = { 32768, 16384, 16384, 16384, 16384 }; /* ffn + 4x tm in Q18 */
                if (fwrite(gam5, 4, 5, fp) != 5) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
                off += 20u;
                if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
                for (int32_t i = 0; i < cfg.d_bus; ++i) {
                    int32_t xb = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
                    if (fwrite(&xb, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
                }
                off += (size_t)cfg.d_bus * 4u;
                if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_bus, cfg.d_brick, al_base) != 0 ||
                    arkm_write_synth_mat(fp, &off, &seed, cfg.d_brick, cfg.d_bus, al_base) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
                for (int c_i = 0; c_i < 4; ++c_i) {
                    if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_bus, 32, al_base) != 0 ||
                        arkm_write_synth_mat(fp, &off, &seed, 32, cfg.d_bus, al_base) != 0) {
                        fclose(fp); return ARK_MOSAIC_ERR_IO;
                    }
                }
                if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_bus, 8, al_base) != 0 ||
                    arkm_write_synth_mat(fp, &off, &seed, 8, cfg.d_bus, al_base) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
            }
            /* Ensure every brick spans at least one full `64 KiB` cluster so OS page discard drops >= 64 KiB/brick! */
            if (off - b_start < 65536u) {
                if (arkm_write_pad(fp, &off, 65536u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
            }
        }
    }

    /* 4. Corpus Callosum + 4-Mode Router */
    if (arkm_write_pad(fp, &off, 65536u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    int32_t n_anc = (cfg.n_layers < 4) ? cfg.n_layers : 4;
    for (int s = 0; s < n_anc; ++s) {
        if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base) != 0 ||
            arkm_write_synth_mat(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base) != 0 ||
            arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base) != 0 ||
            arkm_write_synth_mat(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base) != 0) {
            fclose(fp); return ARK_MOSAIC_ERR_IO;
        }
    }
    int32_t cal_meta[15];
    for (int i = 0; i < 8; ++i) cal_meta[i] = 32768; /* gamma_l2r4, gamma_r2l4 */
    for (int i = 8; i < 14; ++i) cal_meta[i] = 16384; /* w_meta6 */
    cal_meta[14] = 0; /* b_fuse */
    if (fwrite(cal_meta, 4, 15, fp) != 15) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    off += 60u;
    if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    for (int32_t i = 0; i < 2 * cfg.d_model; ++i) {
        int32_t wf = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
        if (fwrite(&wf, 4, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    }
    off += (size_t)(2 * cfg.d_model) * 4u;
    if (arkm_write_synth_mat(fp, &off, &seed, cfg.d_model, cfg.n_modes, al_base) != 0 ||
        arkm_write_synth_mat(fp, &off, &seed, cfg.n_st_feats, cfg.n_modes, al_base) != 0) {
        fclose(fp); return ARK_MOSAIC_ERR_IO;
    }
    int32_t rbm[4] = { 8192, -4096, 4096, 12288 };
    if (fwrite(rbm, 4, 4, fp) != 4) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    off += 16u;
    if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }

    fclose(fp);
    return ARK_MOSAIC_OK;
}

/* `ARKPWR03` / `ARKPWR04` flags (`arkond v3.14`..`v3.25`: AoSoA, `ALPHA_I16`, `LORA_I16S6/SC`, `WIDE256_OUT`, `WIDE256_BRICK_OUT`, `PACK_4IN13`) */
#define ARKPWR03_FLAG_BRICK_64K         1u
#define ARKPWR03_FLAG_AOSOA             2u
#define ARKPWR03_FLAG_LORA_I16S6        4u
#define ARKPWR03_FLAG_ALPHA_I16         8u
#define ARKPWR03_FLAG_LM_COARSE4        16u
#define ARKPWR03_FLAG_LORA_I16SC        32u
#define ARKPWR03_FLAG_WIDE256_OUT       64u
#define ARKPWR03_FLAG_WIDE256_BRICK_OUT 128u
#define ARKPWR03_FLAG_PACK_4IN13        256u
#define ARKPWR03_FLAG_UNPADDED_SFT      512u
#define ARKPWR03_FLAG_EMB_I4_G32        1024u

static int arkm_write_synth_mat_aosoa_i16(FILE* fp, size_t* off, uint64_t* seed, int32_t d_in, int32_t d_out, int32_t alpha_val_q20) {
    if (arkm_write_pad(fp, off, 64u) != 0) return -1;
    int32_t d_out_pad32 = (d_out + 31) & ~31;
    int32_t n_tiles32 = d_out_pad32 >> 5;
    int32_t gl = (d_in % 64 == 0) ? 64 : ((d_in % 32 == 0) ? 32 : d_in);
    int32_t ng = d_in / gl;
    size_t sh_n = (size_t)n_tiles32 * (size_t)ng;
    uint8_t* sh_buf = (uint8_t*)malloc(sh_n);
    if (!sh_buf) return -1;
    for (size_t i = 0; i < sh_n; ++i) {
        sh_buf[i] = (uint8_t)(arkm_splitmix64(seed) % 5ULL); /* shifts 0..4 */
    }
    if (fwrite(sh_buf, 1, sh_n, fp) != sh_n) { free(sh_buf); return -1; }
    *off += sh_n;
    if (arkm_write_pad(fp, off, 64u) != 0) { free(sh_buf); return -1; }

    size_t al_off = arkm_aosoa_al_off(gl);
    size_t w_bytes = (size_t)gl * 16u;
    for (int32_t ti = 0; ti < n_tiles32; ++ti) {
        for (int32_t b = 0; b < ng; ++b) {
            uint8_t sh = sh_buf[(size_t)ti * (size_t)ng + (size_t)b];
            for (int32_t w = 0; w < gl * 4; ++w) {
                uint64_t r = arkm_splitmix64(seed);
                uint32_t packed = 0u;
                for (int s = 0; s < 8; ++s) {
                    uint32_t cd = (uint32_t)((r >> (s * 4)) % 9ULL);
                    packed |= ((uint32_t)ARKM_CODE9_TO_NIB[cd] << (s * 4));
                }
                if (fwrite(&packed, 4, 1, fp) != 1) { free(sh_buf); return -1; }
            }
            *off += w_bytes;
            if (al_off > w_bytes) {
                size_t pd = al_off - w_bytes;
                uint8_t z[64] = {0};
                if (fwrite(z, 1, pd, fp) != pd) { free(sh_buf); return -1; }
                *off += pd;
            }
            for (int c = 0; c < 32; ++c) {
                int32_t al32 = alpha_val_q20 + (int32_t)(arkm_splitmix64(seed) % 4096ULL);
                int32_t q = (sh > 0) ? (al32 >> sh) : al32;
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                int16_t al16 = (int16_t)q;
                if (fwrite(&al16, 2, 1, fp) != 1) { free(sh_buf); return -1; }
            }
            *off += 64u;
        }
    }
    free(sh_buf);
    return arkm_write_pad(fp, off, 64u);
}

static int arkm_write_synth_lora_i16sc(FILE* fp, size_t* off, uint64_t* seed, int32_t d_in, int32_t d_out) {
    size_t n = (size_t)d_in * (size_t)d_out;
    size_t q_b = (n * 2u + 3u) & ~((size_t)3u);
    for (size_t i = 0; i < n; ++i) {
        int16_t q = (int16_t)((int32_t)(arkm_splitmix64(seed) % 16384ULL) - 8192);
        if (fwrite(&q, 2, 1, fp) != 1) return -1;
    }
    if (q_b > n * 2u) {
        uint8_t z[4] = {0};
        if (fwrite(z, 1, q_b - n * 2u, fp) != (q_b - n * 2u)) return -1;
    }
    *off += q_b;
    for (int32_t j = 0; j < d_out; ++j) {
        int32_t sc = 1 + (j % 7);
        if (fwrite(&sc, 4, 1, fp) != 1) return -1;
    }
    *off += (size_t)d_out * 4u;
    return 0;
}

/* Generates a deterministic `ARKPWR03 v3.15` (`ALPHA_I16 | LORA_I16SC`, no `coarse4`) mini container! */
ARKM_API int32_t arkond_mosaic_q18_write_synthetic_arkpwr03_v315(const char* path, uint64_t seed_in) {
    FILE* fp = arkm_fopen_utf8_wb(path);
    if (!fp) return ARK_MOSAIC_ERR_IO;
    ArkPwr02Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "ARKPWR03", 8);
    hdr.version = 3u;
    hdr.flags = ARKPWR03_FLAG_BRICK_64K | ARKPWR03_FLAG_AOSOA | ARKPWR03_FLAG_ALPHA_I16 | ARKPWR03_FLAG_LORA_I16SC;
    hdr.d_model = 64; hdr.d_bus = 32; hdr.d_ff_sh = 96; hdr.d_ff_exp = 64;
    hdr.d_brick = 64; hdr.lora_r = 8; hdr.n_layers = 2; hdr.n_exp = 4;
    hdr.n_bricks = 5; hdr.vocab_size = 512; hdr.callosum_r = 32;
    hdr.n_modes = 4;  hdr.n_st_feats = 10;
    hdr.brick_present_mask[0] = (1u << hdr.n_bricks) - 1u;
    hdr.brick_present_mask[1] = (1u << hdr.n_bricks) - 1u;
    size_t off = sizeof(hdr);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    ArkMosaicConfigQ18 cfg = { hdr.d_model, hdr.d_bus, hdr.d_ff_sh, hdr.d_ff_exp, hdr.d_brick, hdr.lora_r,
        hdr.n_layers, hdr.n_exp, hdr.n_bricks, hdr.vocab_size, hdr.callosum_r, hdr.n_modes, hdr.n_st_feats };
    uint64_t seed = seed_in ? seed_in : 20261230ULL;
    const int32_t al_base = 16384;
    for (int hi = 0; hi < 2; ++hi) {
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        size_t emb_n = (size_t)cfg.vocab_size * (size_t)cfg.d_model;
        for (size_t i = 0; i < emb_n; ++i) {
            int8_t ev = (int8_t)((int)(arkm_splitmix64(&seed) % 63ULL) - 31);
            if (fwrite(&ev, 1, 1, fp) != 1) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        }
        off += emb_n; arkm_write_pad(fp, &off, 64u);
        for (int32_t v = 0; v < cfg.vocab_size; ++v) {
            int32_t sc = 4096 + (int32_t)(arkm_splitmix64(&seed) % 2048ULL);
            fwrite(&sc, 4, 1, fp);
        }
        off += (size_t)cfg.vocab_size * 4u; arkm_write_pad(fp, &off, 64u);
        size_t g_cnt = (size_t)(5 * cfg.d_model + 6);
        for (size_t i = 0; i < g_cnt; ++i) {
            int32_t gv = (i < (size_t)cfg.d_model || (i >= (size_t)(2 * cfg.d_model) && i < (size_t)(3 * cfg.d_model)))
                       ? (int32_t)ARKM_Q18_ONE : ((int32_t)(arkm_splitmix64(&seed) % 16384ULL) - 8192);
            fwrite(&gv, 4, 1, fp);
        }
        off += g_cnt * 4u; arkm_write_pad(fp, &off, 64u);
        for (int32_t li = 0; li < cfg.n_layers; ++li) {
            int32_t has_rosa = (li == cfg.n_layers - 1) ? 1 : 0;
            fwrite(&has_rosa, 4, 1, fp); off += 4u; arkm_write_pad(fp, &off, 64u);
            size_t D = (size_t)cfg.d_model;
            for (size_t i = 0; i < 19u * D; ++i) {
                int32_t vv = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384);
                if (i < D || (i >= 2u * D && i < 3u * D) || (i >= 4u * D && i < 5u * D)) vv = (int32_t)ARKM_Q18_ONE;
                fwrite(&vv, 4, 1, fp);
            }
            off += 19u * D * 4u;
            for (int m_i = 0; m_i < 4; ++m_i) {
                if (arkm_write_synth_lora_i16sc(fp, &off, &seed, cfg.d_model, cfg.lora_r) != 0 ||
                    arkm_write_synth_lora_i16sc(fp, &off, &seed, cfg.lora_r, cfg.d_model) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
            }
            size_t post_lora = 64u + 4u * D + D * (size_t)cfg.n_exp + (size_t)cfg.n_exp + 3u * D + 3u
                             + (has_rosa ? (2u * D * (size_t)cfg.callosum_r + D + 1u) : 0u);
            for (size_t i = 0; i < post_lora; ++i) {
                int32_t vv = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384);
                fwrite(&vv, 4, 1, fp);
            }
            off += post_lora * 4u; arkm_write_pad(fp, &off, 64u);
            if (arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_ff_sh, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_ff_sh, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_bus, al_base) != 0 ||
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_bus, cfg.d_model, al_base) != 0) {
                fclose(fp); return ARK_MOSAIC_ERR_IO;
            }
            for (int e = 0; e < cfg.n_exp; ++e) {
                if (arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.d_ff_exp, al_base) != 0 ||
                    arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_ff_exp, cfg.d_model, al_base) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
            }
        }
        for (int b = 0; b < cfg.n_bricks; ++b) {
            arkm_write_pad(fp, &off, 65536u);
            size_t b_start = off;
            for (int32_t li = 0; li < cfg.n_layers; ++li) {
                int32_t gam5[5] = { 32768, 16384, 16384, 16384, 16384 };
                fwrite(gam5, 4, 5, fp); off += 20u; arkm_write_pad(fp, &off, 64u);
                for (int32_t i = 0; i < cfg.d_bus; ++i) {
                    int32_t xb = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
                    fwrite(&xb, 4, 1, fp);
                }
                off += (size_t)cfg.d_bus * 4u;
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_bus, cfg.d_brick, al_base);
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_brick, cfg.d_bus, al_base);
                for (int c_i = 0; c_i < 4; ++c_i) {
                    arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_bus, 32, al_base);
                    arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, 32, cfg.d_bus, al_base);
                }
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_bus, 8, al_base);
                arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, 8, cfg.d_bus, al_base);
            }
            if (off - b_start < 65536u) arkm_write_pad(fp, &off, 65536u);
        }
    }
    arkm_write_pad(fp, &off, 65536u);
    int32_t n_anc = (cfg.n_layers < 4) ? cfg.n_layers : 4;
    for (int s = 0; s < n_anc; ++s) {
        arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base);
        arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base);
        arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base);
        arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base);
    }
    int32_t cal_meta[15];
    for (int i = 0; i < 8; ++i) cal_meta[i] = 32768;
    for (int i = 8; i < 14; ++i) cal_meta[i] = 16384;
    cal_meta[14] = 0;
    fwrite(cal_meta, 4, 15, fp); off += 60u; arkm_write_pad(fp, &off, 64u);
    for (int32_t i = 0; i < 2 * cfg.d_model; ++i) {
        int32_t wf = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
        fwrite(&wf, 4, 1, fp);
    }
    off += (size_t)(2 * cfg.d_model) * 4u;
    arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.d_model, cfg.n_modes, al_base);
    arkm_write_synth_mat_aosoa_i16(fp, &off, &seed, cfg.n_st_feats, cfg.n_modes, al_base);
    int32_t rbm[4] = { 8192, -4096, 4096, 12288 };
    fwrite(rbm, 4, 4, fp); off += 16u; arkm_write_pad(fp, &off, 64u);
    fclose(fp);
    return ARK_MOSAIC_OK;
}

static int arkm_write_synth_mat_aosoa(FILE* fp, size_t* off, uint64_t* seed, int32_t d_in, int32_t d_out, int32_t alpha_val_q20) {
    if (arkm_write_pad(fp, off, 64u) != 0) return -1;
    int32_t d_out_pad32 = (d_out + 31) & ~31;
    int32_t n_tiles32 = d_out_pad32 >> 5;
    int32_t gl = (d_in % 64 == 0) ? 64 : ((d_in % 32 == 0) ? 32 : d_in);
    int32_t ng = d_in / gl;
    size_t al_off = arkm_aosoa_al_off(gl);
    size_t w_bytes = (size_t)gl * 16u;
    for (int32_t ti = 0; ti < n_tiles32; ++ti) {
        for (int32_t b = 0; b < ng; ++b) {
            for (int32_t w = 0; w < gl * 4; ++w) {
                uint64_t r = arkm_splitmix64(seed);
                uint32_t packed = 0u;
                for (int s = 0; s < 8; ++s) {
                    uint32_t cd = (uint32_t)((r >> (s * 4)) % 9ULL);
                    packed |= ((uint32_t)ARKM_CODE9_TO_NIB[cd] << (s * 4));
                }
                if (fwrite(&packed, 4, 1, fp) != 1) return -1;
            }
            *off += w_bytes;
            if (al_off > w_bytes) {
                size_t pd = al_off - w_bytes;
                uint8_t z[64] = {0};
                if (fwrite(z, 1, pd, fp) != pd) return -1;
                *off += pd;
            }
            for (int c = 0; c < 32; ++c) {
                int32_t al = alpha_val_q20 + (int32_t)(arkm_splitmix64(seed) % 4096ULL);
                if (fwrite(&al, 4, 1, fp) != 1) return -1;
            }
            *off += 128u;
        }
    }
    return arkm_write_pad(fp, off, 64u);
}

static size_t arkm_layer_vec_count_v3(const ArkMosaicConfigQ18* c, int32_t has_rosa, int32_t lora_i16) {
    if (!lora_i16) return arkm_layer_vec_count(c, has_rosa);
    size_t n = (size_t)(6 * c->d_model + 6 * c->d_model + 7 * c->d_model);
    /* `8 * D * R` `int16_t` == `4 * D * R` `int32_t` words! */
    n += (size_t)(4 * c->d_model * c->lora_r);
    n += 64u + (size_t)(4 * c->d_model) + (size_t)(c->d_model * c->n_exp) + (size_t)c->n_exp + (size_t)(c->d_model * 3) + 3u;
    if (has_rosa) n += (size_t)(2 * c->d_model * c->callosum_r + c->d_model + 1);
    return n;
}

static size_t arkm_layer_vec_bytes_v3(const ArkMosaicConfigQ18* c, int32_t has_rosa, int32_t lora_mode) {
    if (lora_mode == 0) return arkm_layer_vec_count(c, has_rosa) * 4u;
    if (lora_mode == 1) return arkm_layer_vec_count_v3(c, has_rosa, 1) * 4u;
    size_t D = (size_t)c->d_model, R = (size_t)c->lora_r;
    size_t pre_b = 19u * D * 4u;
    size_t q_b = (D * R * 2u + 3u) & ~((size_t)3u);
    size_t lora_b = 4u * (q_b + R * 4u) + 4u * (q_b + D * 4u);
    size_t post_w = 64u + 4u * D + D * (size_t)c->n_exp + (size_t)c->n_exp + 3u * D + 3u
                  + (has_rosa ? (2u * D * (size_t)c->callosum_r + D + 1u) : 0u);
    return pre_b + lora_b + post_w * 4u;
}

/* Generates a deterministic `ARKPWR03` AoSoA + exact `int16<<6` LoRA + coarse `int4` LM Head container! */
ARKM_API int32_t arkond_mosaic_q18_write_synthetic_arkpwr03(const char* path, int32_t mini, uint64_t seed_in) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return ARK_MOSAIC_ERR_IO;
    ArkPwr02Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "ARKPWR03", 8);
    hdr.version = 3u;
    hdr.flags = ARKPWR03_FLAG_BRICK_64K | ARKPWR03_FLAG_AOSOA | ARKPWR03_FLAG_LORA_I16S6 | ARKPWR03_FLAG_LM_COARSE4;
    if (mini == 2) {
        hdr.d_model = 256; hdr.d_bus = 256; hdr.d_ff_sh = 256; hdr.d_ff_exp = 256;
        hdr.d_brick = 128; hdr.lora_r = 8;  hdr.n_layers = 2;  hdr.n_exp = 2;
        hdr.n_bricks = 2;  hdr.vocab_size = 256; hdr.callosum_r = 32;
        hdr.n_modes = 4;   hdr.n_st_feats = 10;
    } else if (mini) {
        hdr.d_model = 64; hdr.d_bus = 32; hdr.d_ff_sh = 96; hdr.d_ff_exp = 64;
        hdr.d_brick = 64; hdr.lora_r = 8; hdr.n_layers = 2; hdr.n_exp = 4;
        hdr.n_bricks = 5; hdr.vocab_size = 512; hdr.callosum_r = 32;
        hdr.n_modes = 4;  hdr.n_st_feats = 10;
    } else {
        hdr.d_model = 1280; hdr.d_bus = 512; hdr.d_ff_sh = 1920; hdr.d_ff_exp = 1280;
        hdr.d_brick = 1024; hdr.lora_r = 32; hdr.n_layers = 21;  hdr.n_exp = 6;
        hdr.n_bricks = 5;   hdr.vocab_size = 65536; hdr.callosum_r = 64;
        hdr.n_modes = 4;    hdr.n_st_feats = 10;
    }
    hdr.brick_present_mask[0] = (1u << hdr.n_bricks) - 1u;
    hdr.brick_present_mask[1] = (1u << hdr.n_bricks) - 1u;
    size_t off = sizeof(hdr);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
    ArkMosaicConfigQ18 cfg = { hdr.d_model, hdr.d_bus, hdr.d_ff_sh, hdr.d_ff_exp, hdr.d_brick, hdr.lora_r,
        hdr.n_layers, hdr.n_exp, hdr.n_bricks, hdr.vocab_size, hdr.callosum_r, hdr.n_modes, hdr.n_st_feats };
    uint64_t seed = seed_in ? seed_in : 20261228ULL;
    const int32_t al_base = 16384;
    for (int hi = 0; hi < 2; ++hi) {
        if (arkm_write_pad(fp, &off, 64u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
        size_t emb_n = (size_t)cfg.vocab_size * (size_t)cfg.d_model;
        int8_t* emb_tmp = (int8_t*)malloc(emb_n);
        if (!emb_tmp) { fclose(fp); return ARK_MOSAIC_ERR_OOM; }
        for (size_t i = 0; i < emb_n; ++i) emb_tmp[i] = (int8_t)((int)(arkm_splitmix64(&seed) % 63ULL) - 31);
        if (fwrite(emb_tmp, 1, emb_n, fp) != emb_n) { free(emb_tmp); fclose(fp); return ARK_MOSAIC_ERR_IO; }
        off += emb_n;
        if (arkm_write_pad(fp, &off, 64u) != 0) { free(emb_tmp); fclose(fp); return ARK_MOSAIC_ERR_IO; }
        for (int32_t v = 0; v < cfg.vocab_size; ++v) {
            int32_t sc = 4096 + (int32_t)(arkm_splitmix64(&seed) % 2048ULL);
            if (fwrite(&sc, 4, 1, fp) != 1) { free(emb_tmp); fclose(fp); return ARK_MOSAIC_ERR_IO; }
        }
        off += (size_t)cfg.vocab_size * 4u;
        if (arkm_write_pad(fp, &off, 64u) != 0) { free(emb_tmp); fclose(fp); return ARK_MOSAIC_ERR_IO; }
        /* Coarse int4 block-32 + exact ceil(r_l2) */
        int32_t n_blk = cfg.d_model >> 5;
        int8_t* pk = (int8_t*)malloc((size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 1));
        uint8_t* qs = (uint8_t*)malloc((size_t)cfg.vocab_size * (size_t)n_blk);
        int32_t* rl2 = (int32_t*)malloc((size_t)cfg.vocab_size * 4u);
        if (!pk || !qs || !rl2) { free(emb_tmp); free(pk); free(qs); free(rl2); fclose(fp); return ARK_MOSAIC_ERR_OOM; }
        for (int32_t v = 0; v < cfg.vocab_size; ++v) {
            const int8_t* row = emb_tmp + (size_t)v * (size_t)cfg.d_model;
            int8_t* pr = pk + (size_t)v * (size_t)(cfg.d_model >> 1);
            uint64_t r2 = 0ULL;
            for (int32_t b = 0; b < n_blk; ++b) {
                int mx = 0;
                for (int k = 0; k < 32; ++k) { int a = row[b * 32 + k]; if (a < 0) a = -a; if (a > mx) mx = a; }
                int qg = (mx + 6) / 7; if (qg < 1) qg = 1;
                qs[(size_t)v * (size_t)n_blk + (size_t)b] = (uint8_t)qg;
                for (int k = 0; k < 16; ++k) {
                    int x0 = row[b * 32 + k * 2], x1 = row[b * 32 + k * 2 + 1];
                    int c0 = (x0 >= 0) ? ((x0 + qg/2) / qg) : -((-x0 + qg/2) / qg);
                    int c1 = (x1 >= 0) ? ((x1 + qg/2) / qg) : -((-x1 + qg/2) / qg);
                    if (c0 > 7) c0 = 7;
                    if (c0 < -8) c0 = -8;
                    if (c1 > 7) c1 = 7;
                    if (c1 < -8) c1 = -8;
                    int r0 = x0 - c0 * qg, r1 = x1 - c1 * qg;
                    r2 += (uint64_t)(r0 * r0 + r1 * r1);
                    pr[b * 16 + k] = (int8_t)((uint8_t)(c0 & 0x0F) | (uint8_t)((c1 & 0x0F) << 4));
                }
            }
            rl2[v] = (int32_t)arkm_isqrt_ceil_u64(r2);
        }
        free(emb_tmp);
        size_t pk_sz = (size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 1);
        size_t qs_sz = (size_t)cfg.vocab_size * (size_t)n_blk;
        size_t rl_sz = (size_t)cfg.vocab_size * 4u;
        fwrite(pk, 1, pk_sz, fp); off += pk_sz; arkm_write_pad(fp, &off, 64u);
        fwrite(qs, 1, qs_sz, fp); off += qs_sz; arkm_write_pad(fp, &off, 64u);
        fwrite(rl2, 1, rl_sz, fp); off += rl_sz; arkm_write_pad(fp, &off, 64u);
        free(pk); free(qs); free(rl2);

        size_t g_cnt = (size_t)(5 * cfg.d_model + 6);
        for (size_t i = 0; i < g_cnt; ++i) {
            int32_t gv = (i < (size_t)cfg.d_model || (i >= (size_t)(2 * cfg.d_model) && i < (size_t)(3 * cfg.d_model)))
                       ? (int32_t)ARKM_Q18_ONE : ((int32_t)(arkm_splitmix64(&seed) % 16384ULL) - 8192);
            fwrite(&gv, 4, 1, fp);
        }
        off += g_cnt * 4u; arkm_write_pad(fp, &off, 64u);

        for (int32_t li = 0; li < cfg.n_layers; ++li) {
            int32_t has_rosa = (li == cfg.n_layers - 1) ? 1 : 0;
            fwrite(&has_rosa, 4, 1, fp); off += 4u; arkm_write_pad(fp, &off, 64u);
            size_t D = (size_t)cfg.d_model, R = (size_t)cfg.lora_r;
            size_t pre_lora = 19u * D;
            for (size_t i = 0; i < pre_lora; ++i) {
                int32_t vv = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384);
                if (i < D || (i >= 2u * D && i < 3u * D) || (i >= 4u * D && i < 5u * D)) vv = (int32_t)ARKM_Q18_ONE;
                fwrite(&vv, 4, 1, fp);
            }
            off += pre_lora * 4u;
            /* Exact `int16 << 6` multiples matching `seed_in` LoRA values in `write_synthetic_arkpwr02`! */
            for (size_t i = 0; i < 8u * D * R; ++i) {
                int32_t raw_v = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384) & ~63;
                int16_t q16 = (int16_t)(raw_v >> 6);
                fwrite(&q16, 2, 1, fp);
            }
            off += 8u * D * R * 2u;
            size_t post_lora = 64u + 4u * D + D * (size_t)cfg.n_exp + (size_t)cfg.n_exp + 3u * D + 3u
                             + (has_rosa ? (2u * D * (size_t)cfg.callosum_r + D + 1u) : 0u);
            for (size_t i = 0; i < post_lora; ++i) {
                int32_t vv = ((int32_t)(arkm_splitmix64(&seed) % 32768ULL) - 16384);
                fwrite(&vv, 4, 1, fp);
            }
            off += post_lora * 4u;
            if (arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_ff_sh, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_ff_sh, cfg.d_model, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_bus, al_base) != 0 ||
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_bus, cfg.d_model, al_base) != 0) {
                fclose(fp); return ARK_MOSAIC_ERR_IO;
            }
            for (int e = 0; e < cfg.n_exp; ++e) {
                if (arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.d_ff_exp, al_base) != 0 ||
                    arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_ff_exp, cfg.d_model, al_base) != 0) {
                    fclose(fp); return ARK_MOSAIC_ERR_IO;
                }
            }
        }
        for (int b = 0; b < cfg.n_bricks; ++b) {
            if (arkm_write_pad(fp, &off, 65536u) != 0) { fclose(fp); return ARK_MOSAIC_ERR_IO; }
            size_t b_start = off;
            for (int32_t li = 0; li < cfg.n_layers; ++li) {
                int32_t gam5[5] = { 32768, 16384, 16384, 16384, 16384 };
                fwrite(gam5, 4, 5, fp); off += 20u; arkm_write_pad(fp, &off, 64u);
                for (int32_t i = 0; i < cfg.d_bus; ++i) {
                    int32_t xb = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
                    fwrite(&xb, 4, 1, fp);
                }
                off += (size_t)cfg.d_bus * 4u;
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_bus, cfg.d_brick, al_base);
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_brick, cfg.d_bus, al_base);
                for (int c_i = 0; c_i < 4; ++c_i) {
                    arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_bus, 32, al_base);
                    arkm_write_synth_mat_aosoa(fp, &off, &seed, 32, cfg.d_bus, al_base);
                }
                arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_bus, 8, al_base);
                arkm_write_synth_mat_aosoa(fp, &off, &seed, 8, cfg.d_bus, al_base);
            }
            if (off - b_start < 65536u) arkm_write_pad(fp, &off, 65536u);
        }
    }
    arkm_write_pad(fp, &off, 65536u);
    int32_t n_anc = (cfg.n_layers < 4) ? cfg.n_layers : 4;
    for (int s = 0; s < n_anc; ++s) {
        arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base);
        arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base);
        arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.callosum_r, al_base);
        arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.callosum_r, cfg.d_model, al_base);
    }
    int32_t cal_meta[15];
    for (int i = 0; i < 8; ++i) cal_meta[i] = 32768;
    for (int i = 8; i < 14; ++i) cal_meta[i] = 16384;
    cal_meta[14] = 0;
    fwrite(cal_meta, 4, 15, fp); off += 60u; arkm_write_pad(fp, &off, 64u);
    for (int32_t i = 0; i < 2 * cfg.d_model; ++i) {
        int32_t wf = (int32_t)(arkm_splitmix64(&seed) % 8192ULL) - 4096;
        fwrite(&wf, 4, 1, fp);
    }
    off += (size_t)(2 * cfg.d_model) * 4u;
    arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.d_model, cfg.n_modes, al_base);
    arkm_write_synth_mat_aosoa(fp, &off, &seed, cfg.n_st_feats, cfg.n_modes, al_base);
    int32_t rbm[4] = { 8192, -4096, 4096, 12288 };
    fwrite(rbm, 4, 4, fp); off += 16u; arkm_write_pad(fp, &off, 64u);
    fclose(fp);
    return ARK_MOSAIC_OK;
}

/* Opens an `ARKPWR02` OR `ARKPWR03` file via read-only `mmap` (`< 25 ms` cold boot, `0 B` weight heap allocation!) */
ARKM_API int32_t arkond_mosaic_q18_autotune_threads(void* handle);
ARKM_API void arkond_mosaic_q18_set_profiler(void* handle, int32_t enabled);
ARKM_API void arkond_mosaic_q18_get_profiler(void* handle, uint64_t* out11);
ARKM_API void* arkond_mosaic_q18_open_arkpwr02_mmap(const char* path, int32_t n_threads, int32_t* out_err) {
    if (out_err) *out_err = ARK_MOSAIC_OK;
    uint64_t t_tot0 = arkm_now_us();
    memset(g_last_open_timings, 0, sizeof(g_last_open_timings));
    ArkmReadOnlyMmap mp;
    uint64_t t_mp0 = arkm_now_us();
    int rc = arkm_ro_mmap_open(&mp, path);
    g_last_open_timings[0] = arkm_now_us() - t_mp0;
    if (rc != 0) { if (out_err) *out_err = rc; return NULL; }
    int32_t is_v3 = 0;
    if (mp.len < sizeof(ArkPwr02Header) ||
        (memcmp(mp.ptr, "ARKPWR02", 8) != 0 &&
         !(is_v3 = (memcmp(mp.ptr, "ARKPWR03", 8) == 0 || memcmp(mp.ptr, "ARKPWR04", 8) == 0)))) {
        arkm_ro_mmap_close(&mp);
        if (out_err) *out_err = ARK_MOSAIC_ERR_BAD_MAGIC;
        return NULL;
    }
    ArkPwr02Header hdr;
    memcpy(&hdr, mp.ptr, sizeof(hdr));
    int32_t f_aosoa   = is_v3 && ((hdr.flags & ARKPWR03_FLAG_AOSOA) != 0u);
    int32_t f_alpha16 = is_v3 && ((hdr.flags & ARKPWR03_FLAG_ALPHA_I16) != 0u);
    int32_t f_coarse4 = is_v3 && ((hdr.flags & ARKPWR03_FLAG_LM_COARSE4) != 0u);
    int32_t f_wide256 = is_v3 && ((hdr.flags & ARKPWR03_FLAG_WIDE256_OUT) != 0u);
    int32_t f_w256_br = is_v3 && ((hdr.flags & ARKPWR03_FLAG_WIDE256_BRICK_OUT) != 0u);
    int32_t f_pack13  = is_v3 && ((hdr.flags & ARKPWR03_FLAG_PACK_4IN13) != 0u);
    int32_t f_emb_i4  = is_v3 && ((hdr.flags & ARKPWR03_FLAG_EMB_I4_G32) != 0u);
    int32_t lora_mode = is_v3
        ? (((hdr.flags & ARKPWR03_FLAG_LORA_I16SC) != 0u) ? 2 : (((hdr.flags & ARKPWR03_FLAG_LORA_I16S6) != 0u) ? 1 : 0))
        : 0;
    if (((f_alpha16 || f_wide256 || f_w256_br || f_pack13 || f_emb_i4) && !f_aosoa) || (f_emb_i4 && f_coarse4)) {
        arkm_ro_mmap_close(&mp);
        if (out_err) *out_err = ARK_MOSAIC_ERR_BOUNDS;
        return NULL;
    }

    ArkMosaicConfigQ18 cfg;
    cfg.d_model = hdr.d_model; cfg.d_bus = hdr.d_bus; cfg.d_ff_sh = hdr.d_ff_sh; cfg.d_ff_exp = hdr.d_ff_exp;
    cfg.d_brick = hdr.d_brick; cfg.lora_r = hdr.lora_r; cfg.n_layers = hdr.n_layers; cfg.n_exp = hdr.n_exp;
    cfg.n_bricks = hdr.n_bricks; cfg.vocab_size = hdr.vocab_size; cfg.callosum_r = hdr.callosum_r;
    cfg.n_modes = hdr.n_modes; cfg.n_st_feats = hdr.n_st_feats;
    if (cfg.d_model <= 0 || cfg.d_model > 2048 || cfg.d_bus <= 0 || cfg.d_ff_sh <= 0 || cfg.d_ff_exp <= 0 ||
        cfg.d_brick <= 0 || cfg.lora_r <= 0 || cfg.lora_r > 64 || cfg.n_layers <= 0 || cfg.n_layers > ARKM_MAX_LAYERS ||
        cfg.n_exp <= 0 || cfg.n_exp > ARKM_MAX_EXP || cfg.n_bricks < 0 || cfg.n_bricks > ARKM_MAX_BRICKS ||
        cfg.vocab_size <= 0 || cfg.vocab_size > 262144 || cfg.callosum_r <= 0 || cfg.callosum_r > 64 ||
        cfg.n_modes <= 0 || cfg.n_modes > ARKM_MAX_MODES || cfg.n_st_feats <= 0 ||
        (f_wide256 && ((cfg.d_model & 255) != 0)) ||
        (f_w256_br && ((cfg.d_bus & 255) != 0)) ||
        (f_emb_i4 && (cfg.d_model < 32 || (cfg.d_model & 31) != 0))) {
        arkm_ro_mmap_close(&mp);
        if (out_err) *out_err = ARK_MOSAIC_ERR_BOUNDS;
        return NULL;
    }

    int32_t want_auto = (n_threads <= 0) ? 1 : 0;
    int32_t pool_nth = want_auto ? arkm_detect_hw_threads() : n_threads;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)arkond_mosaic_q18_create_custom(&cfg, pool_nth);
    if (!eng) {
        arkm_ro_mmap_close(&mp);
        if (out_err) *out_err = ARK_MOSAIC_ERR_OOM;
        return NULL;
    }
    eng->is_arkpwr03 = is_v3;
    eng->container_flags = is_v3 ? hdr.flags : 0u;
    if (f_coarse4) {
        eng->lm_hi_L_q18 = (int32_t*)arkm_alloc_aligned((size_t)cfg.vocab_size * sizeof(int32_t), 64u);
        eng->lm_hi_R_q18 = (int32_t*)arkm_alloc_aligned((size_t)cfg.vocab_size * sizeof(int32_t), 64u);
        if (!eng->lm_hi_L_q18 || !eng->lm_hi_R_q18) {
            arkond_mosaic_q18_destroy(eng);
            if (out_err) *out_err = ARK_MOSAIC_ERR_OOM;
            return NULL;
        }
    }
    uint64_t t_bm0 = arkm_now_us();
    eng->ro_mmap = mp;
    const uint8_t* base = mp.ptr;
    size_t len = mp.len;
    size_t off = sizeof(ArkPwr02Header);

    for (int hi = 0; hi < 2; ++hi) {
        ArkHemiQ18* h = &eng->hemi[hi];
        off = (off + 63u) & ~((size_t)63u);
        if (f_emb_i4) {
            size_t pk_bytes = (size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 1);
            size_t qs_bytes = (size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 5);
            if (off + pk_bytes > len) goto fail_bounds;
            h->emb_i4_pack = (const int8_t*)(base + off);
            off = (off + pk_bytes + 63u) & ~((size_t)63u);
            if (off + qs_bytes > len) goto fail_bounds;
            h->emb_g32_qstep = base + off;
            off = (off + qs_bytes + 63u) & ~((size_t)63u);
            h->emb_i8 = NULL;
        } else {
            size_t emb_n = (size_t)cfg.vocab_size * (size_t)cfg.d_model;
            if (off + emb_n > len) goto fail_bounds;
            h->emb_i8 = (const int8_t*)(base + off);
            off = (off + emb_n + 63u) & ~((size_t)63u);
        }

        size_t sc_bytes = (size_t)cfg.vocab_size * 4u;
        if (off + sc_bytes > len) goto fail_bounds;
        h->emb_scale_q18 = (const int32_t*)(const void*)(base + off);
        off = (off + sc_bytes + 63u) & ~((size_t)63u);

        if (f_coarse4) {
            size_t pk_bytes = (size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 1);
            size_t qs_bytes = (size_t)cfg.vocab_size * (size_t)(cfg.d_model >> 5);
            size_t rl_bytes = (size_t)cfg.vocab_size * 4u;
            if (off + pk_bytes > len) goto fail_bounds;
            h->emb_c4_pack = (const int8_t*)(base + off);
            off = (off + pk_bytes + 63u) & ~((size_t)63u);
            if (off + qs_bytes > len) goto fail_bounds;
            h->emb_c4_qstep = base + off;
            off = (off + qs_bytes + 63u) & ~((size_t)63u);
            if (off + rl_bytes > len) goto fail_bounds;
            h->emb_c4_rl2 = (const int32_t*)(const void*)(base + off);
            off = (off + rl_bytes + 63u) & ~((size_t)63u);
        }

        size_t g_cnt = (size_t)(5 * cfg.d_model + 6);
        if (off + g_cnt * 4u > len) goto fail_bounds;
        const int32_t* gp = (const int32_t*)(const void*)(base + off);
        h->ln0_w = gp;
        h->ln0_b = gp + cfg.d_model;
        h->ln_out_w = gp + 2 * cfg.d_model;
        h->ln_out_b = gp + 3 * cfg.d_model;
        h->w_rosa_shunt = gp + 4 * cfg.d_model;
        h->b_rosa_shunt_q18 = gp[5 * cfg.d_model];
        memcpy(h->theta_rosa_q18, gp + 5 * cfg.d_model + 1, 5 * sizeof(int32_t));
        off = (off + g_cnt * 4u + 63u) & ~((size_t)63u);

        for (int32_t li = 0; li < cfg.n_layers; ++li) {
            ArkLayerQ18* lw = &h->layers[li];
            if (off + 4u > len) goto fail_bounds;
            memcpy(&lw->has_rosa, base + off, 4u);
            off = (off + 4u + 63u) & ~((size_t)63u);

            size_t vb = arkm_layer_vec_bytes_v3(&cfg, lw->has_rosa, lora_mode);
            if (off + vb > len) goto fail_bounds;
            const int32_t* vp = (const int32_t*)(const void*)(base + off);
            lw->vec_slab_q18 = (int32_t*)(uintptr_t)vp;
            lw->vec_is_mmap = 1;
            int32_t D = cfg.d_model, R = cfg.lora_r;
            lw->ln1_w = vp; vp += D; lw->ln1_b = vp; vp += D;
            lw->ln2_w = vp; vp += D; lw->ln2_b = vp; vp += D;
            lw->gn_w  = vp; vp += D; lw->gn_b  = vp; vp += D;
            lw->x_mix = vp; vp += 6 * D;
            lw->w0 = vp; vp += D; lw->a0 = vp; vp += D; lw->dt0 = vp; vp += D; lw->origin_gate_vec = vp; vp += D;
            lw->origin_gate_sig_owned = (int32_t*)arkm_alloc_aligned((size_t)D * sizeof(int32_t), 64u);
            lw->origin_gate_sd_owned  = (int32_t*)arkm_alloc_aligned((size_t)D * sizeof(int32_t), 64u);
            if (lw->origin_gate_sig_owned && lw->origin_gate_sd_owned) {
                for (int32_t gi = 0; gi < D; ++gi) {
                    int32_t ogs = arkm_sigmoid_q18(lw->origin_gate_vec[gi]);
                    lw->origin_gate_sig_owned[gi] = ogs;
                    lw->origin_gate_sd_owned[gi]  = (int32_t)(91750LL + arkm_ashr64(170394LL * (int64_t)ogs + (1LL << 17), 18));
                }
            }
            lw->k_k = vp; vp += D; lw->k_a = vp; vp += D; lw->r_k = vp; vp += D;
            lw->lora_is_i16s6 = lora_mode;
            if (lora_mode == 2) {
                const uint8_t* bp = (const uint8_t*)(const void*)vp;
                size_t qb = ((size_t)D * (size_t)R * 2u + 3u) & ~((size_t)3u);
                lw->w1_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->w1_sc = (const int32_t*)(const void*)bp; bp += (size_t)R * 4u;
                lw->w2_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->w2_sc = (const int32_t*)(const void*)bp; bp += (size_t)D * 4u;
                lw->a1_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->a1_sc = (const int32_t*)(const void*)bp; bp += (size_t)R * 4u;
                lw->a2_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->a2_sc = (const int32_t*)(const void*)bp; bp += (size_t)D * 4u;
                lw->g1_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->g1_sc = (const int32_t*)(const void*)bp; bp += (size_t)R * 4u;
                lw->g2_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->g2_sc = (const int32_t*)(const void*)bp; bp += (size_t)D * 4u;
                lw->dt1_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->dt1_sc = (const int32_t*)(const void*)bp; bp += (size_t)R * 4u;
                lw->dt2_i16 = (const int16_t*)(const void*)bp; bp += qb; lw->dt2_sc = (const int32_t*)(const void*)bp; bp += (size_t)D * 4u;
                {
                    const int32_t* sc_r[4] = { lw->w1_sc, lw->a1_sc, lw->g1_sc, lw->dt1_sc };
                    const int32_t* sc_d[4] = { lw->w2_sc, lw->a2_sc, lw->g2_sc, lw->dt2_sc };
                    for (int m_i = 0; m_i < 4; ++m_i) {
                        for (int32_t j = 0; j < R; ++j) if (sc_r[m_i][j] <= 0 || sc_r[m_i][j] > 4096) goto fail_bounds;
                        for (int32_t j = 0; j < D; ++j) if (sc_d[m_i][j] <= 0 || sc_d[m_i][j] > 4096) goto fail_bounds;
                    }
                }
                vp = (const int32_t*)(const void*)bp;
            } else if (lora_mode == 1) {
                const int16_t* lp16 = (const int16_t*)(const void*)vp;
                lw->w1_i16 = lp16; lp16 += D * R; lw->w2_i16 = lp16; lp16 += R * D;
                lw->a1_i16 = lp16; lp16 += D * R; lw->a2_i16 = lp16; lp16 += R * D;
                lw->g1_i16 = lp16; lp16 += D * R; lw->g2_i16 = lp16; lp16 += R * D;
                lw->dt1_i16 = lp16; lp16 += D * R; lw->dt2_i16 = lp16; lp16 += R * D;
                vp = (const int32_t*)(const void*)lp16;
            } else {
                lw->w1 = vp; vp += D * R; lw->w2 = vp; vp += R * D;
                lw->a1 = vp; vp += D * R; lw->a2 = vp; vp += R * D;
                lw->g1 = vp; vp += D * R; lw->g2 = vp; vp += R * D;
                lw->dt1 = vp; vp += D * R; lw->dt2 = vp; vp += R * D;
            }
            lw->torus_Q64 = vp; vp += 64;
            lw->conv_w = vp; vp += 4 * D;
            lw->W_router = vp; vp += D * cfg.n_exp;
            lw->router_bias = vp; vp += cfg.n_exp;
            lw->rw_dom = vp; vp += D * 3;
            lw->rbb_dom = vp; vp += 3;
            if (lw->has_rosa) {
                lw->W_rosa_down = vp; vp += D * cfg.callosum_r;
                lw->W_rosa_up   = vp; vp += cfg.callosum_r * D;
                lw->W_rosa_gate = vp; vp += D;
                lw->b_rosa_gate_q18 = *vp;
            }
            off = (off + vb + 63u) & ~((size_t)63u);

            if (arkm_power_mat_bind_mmap_v5(&lw->W_r, D, D, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->W_k, D, D, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->W_v, D, D, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->W_o, D, D, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->W_ffn_sh_in, D, cfg.d_ff_sh, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->W_ffn_sh_out, cfg.d_ff_sh, D, base, len, &off, f_aosoa, f_alpha16, f_wide256, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->P_down, D, cfg.d_bus, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                arkm_power_mat_bind_mmap_v5(&lw->P_up, cfg.d_bus, D, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0) goto fail_bounds;
            for (int e = 0; e < cfg.n_exp; ++e) {
                if (arkm_power_mat_bind_mmap_v5(&lw->W_exp_in[e], D, cfg.d_ff_exp, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                    arkm_power_mat_bind_mmap_v5(&lw->W_exp_out[e], cfg.d_ff_exp, D, base, len, &off, f_aosoa, f_alpha16, f_wide256, f_pack13) != 0) goto fail_bounds;
            }
        }

        for (int b = 0; b < cfg.n_bricks; ++b) {
            if (((hdr.brick_present_mask[hi] >> b) & 1u) == 0u) continue;
            off = (off + 65535u) & ~((size_t)65535u);
            size_t b_start = off;
            for (int32_t li = 0; li < cfg.n_layers; ++li) {
                ArkLayerQ18* lw = &h->layers[li];
                if (off + 20u > len) goto fail_bounds;
                int32_t gam5[5];
                memcpy(gam5, base + off, 20u);
                lw->br_gamma_ffn_q18[b] = gam5[0];
                memcpy(lw->br_gamma_tm_q18[b], gam5 + 1, 16u);
                off = (off + 20u + 63u) & ~((size_t)63u);

                if (off + (size_t)cfg.d_bus * 4u > len) goto fail_bounds;
                lw->br_xor_b[b] = (int32_t*)(uintptr_t)(base + off);
                lw->br_xor_is_mmap[b] = 1;
                off = (off + (size_t)cfg.d_bus * 4u + 63u) & ~((size_t)63u);

                if (arkm_power_mat_bind_mmap_v5(&lw->br_W_in[b], cfg.d_bus, cfg.d_brick, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                    arkm_power_mat_bind_mmap_v5(&lw->br_W_out[b], cfg.d_brick, cfg.d_bus, base, len, &off, f_aosoa, f_alpha16, f_w256_br, f_pack13) != 0) goto fail_bounds;
                for (int c_i = 0; c_i < 4; ++c_i) {
                    if (arkm_power_mat_bind_mmap_v5(&lw->br_tm_A[b][c_i], cfg.d_bus, 32, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                        arkm_power_mat_bind_mmap_v5(&lw->br_tm_B[b][c_i], 32, cfg.d_bus, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0) goto fail_bounds;
                }
                if (arkm_power_mat_bind_mmap_v5(&lw->br_xor_U[b], cfg.d_bus, 8, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
                    arkm_power_mat_bind_mmap_v5(&lw->br_xor_V[b], 8, cfg.d_bus, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0) goto fail_bounds;
                lw->br_loaded[b] = 1;
            }
            if (off - b_start < 65536u) off = (off + 65535u) & ~((size_t)65535u);
            h->brick_mmap_ptr[b] = base + b_start;
            h->brick_mmap_len[b] = off - b_start;
        }
    }

    off = (off + 65535u) & ~((size_t)65535u);
    for (int s = 0; s < eng->n_anchors; ++s) {
        if (arkm_power_mat_bind_mmap_v5(&eng->U_l2r[s], cfg.d_model, cfg.callosum_r, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
            arkm_power_mat_bind_mmap_v5(&eng->V_l2r[s], cfg.callosum_r, cfg.d_model, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
            arkm_power_mat_bind_mmap_v5(&eng->U_r2l[s], cfg.d_model, cfg.callosum_r, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
            arkm_power_mat_bind_mmap_v5(&eng->V_r2l[s], cfg.callosum_r, cfg.d_model, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0) goto fail_bounds;
    }
    if (off + 60u > len) goto fail_bounds;
    int32_t cal_meta[15];
    memcpy(cal_meta, base + off, 60u);
    memcpy(eng->gamma_l2r_q18, cal_meta, 16u);
    memcpy(eng->gamma_r2l_q18, cal_meta + 4, 16u);
    memcpy(eng->w_meta_q18, cal_meta + 8, 24u);
    eng->b_fuse_q18 = cal_meta[14];
    off = (off + 60u + 63u) & ~((size_t)63u);

    if (off + (size_t)(2 * cfg.d_model) * 4u > len) goto fail_bounds;
    eng->w_fuse_q18 = (int32_t*)(uintptr_t)(base + off);
    eng->w_fuse_is_mmap = 1;
    off = (off + (size_t)(2 * cfg.d_model) * 4u + 63u) & ~((size_t)63u);

    if (arkm_power_mat_bind_mmap_v5(&eng->rt_W_hid, cfg.d_model, cfg.n_modes, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0 ||
        arkm_power_mat_bind_mmap_v5(&eng->rt_W_st, cfg.n_st_feats, cfg.n_modes, base, len, &off, f_aosoa, f_alpha16, 0, f_pack13) != 0) goto fail_bounds;
    if (off + 16u > len) goto fail_bounds;
    memcpy(eng->rt_b_mode_q18, base + off, 16u);
    uint64_t t_end = arkm_now_us();
    g_last_open_timings[3] = t_end - t_bm0;
    g_last_open_timings[4] = t_end - t_tot0;
    if (want_auto) {
        (void)arkond_mosaic_q18_autotune_threads(eng);
    }
    return eng;

fail_bounds:
    arkond_mosaic_q18_destroy(eng);
    if (out_err) *out_err = ARK_MOSAIC_ERR_BOUNDS;
    return NULL;
}

ARKM_API void arkond_mosaic_q18_set_use_coarse4(void* handle, int32_t enabled) {
    if (handle) ((ArkBilateralEngineQ18*)handle)->use_coarse4 = enabled ? 1 : 0;
}
ARKM_API int32_t arkond_mosaic_q18_is_arkpwr03(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->is_arkpwr03 : 0;
}
ARKM_API uint32_t arkond_mosaic_q18_get_container_flags(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->container_flags : 0u;
}
ARKM_API void arkond_mosaic_q18_set_active_threads(void* handle, int32_t act_t1, int32_t act_pf) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t mx = eng->pool->cfg.n_threads;
    if (mx < 1) mx = 1;
    if (act_t1 < 1) act_t1 = 1;
    if (act_t1 > mx) act_t1 = mx;
    if (act_pf < 1) act_pf = 1;
    if (act_pf > mx) act_pf = mx;
    eng->active_threads_t1 = act_t1;
    eng->active_threads_pf = act_pf;
    arkm_pool_set_active_threads(eng->pool, act_t1);
}
ARKM_API void arkond_mosaic_q18_get_active_threads(void* handle, int32_t* out_t1, int32_t* out_pf, int32_t* out_max) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (out_t1) *out_t1 = eng->active_threads_t1;
    if (out_pf) *out_pf = eng->active_threads_pf;
    if (out_max) *out_max = eng->pool->cfg.n_threads;
}
ARKM_API void arkond_mosaic_q18_get_autotune_stats(void* handle, uint64_t* out4_us, uint32_t* out_probe_kib) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (out4_us) {
        out4_us[0] = eng->autotune_t1_4_us;
        out4_us[1] = eng->autotune_t1_max_us;
        out4_us[2] = eng->autotune_pf_4_us;
        out4_us[3] = eng->autotune_pf_max_us;
    }
    if (out_probe_kib) *out_probe_kib = eng->autotune_probe_kib;
}
static size_t arkm_mat_approx_bytes(const ArkPowerMatQ18* m) {
    if (!m || !m->w_tiles) return 0u;
    if (m->is_wide256) {
        size_t blk = arkm_wide256_blk_stride_vp(m->group_len, m->alpha_is_i16, m->is_pack13);
        return (size_t)(m->n_tiles32 >> 3) * (size_t)m->n_groups * blk;
    }
    size_t blk = m->is_aosoa
        ? arkm_aosoa_blk_stride_vp(m->group_len, m->alpha_is_i16, m->is_pack13)
        : ((size_t)m->group_len * 16u + (m->alpha_is_i16 ? 64u : 128u));
    return (size_t)m->n_tiles32 * (size_t)m->n_groups * blk;
}
ARKM_API int32_t arkond_mosaic_q18_autotune_threads(void* handle) {
    if (!handle) return 1;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t mx = eng->pool->cfg.n_threads;
    eng->autotune_t1_4_us = 0ULL;
    eng->autotune_t1_max_us = 0ULL;
    eng->autotune_pf_4_us = 0ULL;
    eng->autotune_pf_max_us = 0ULL;
    eng->autotune_probe_kib = 0u;
    if (mx <= 4 || eng->cfg.n_layers < 2 || eng->cfg.d_model > 2048 || !eng->hemi[0].layers[0].W_r.w_tiles) {
        arkond_mosaic_q18_set_active_threads(eng, mx, mx);
        return mx;
    }
    /* `arkond v3.17`: DRAM-streaming multi-layer probe (`L0..L7` across BOTH hemispheres, ~102 MB on 1.49B Gen-2,
     * >8x larger than 12 MB L2 cache!) using `A-B-B-A` order (`4T, max, max, 4T`) to cancel boost/cache bias! */
    int32_t dm = eng->cfg.d_model;
    int32_t dsh = eng->cfg.d_ff_sh;
    int32_t max_d = (dsh > dm) ? dsh : dm;
    int32_t n_t1 = (eng->cfg.n_layers < 8) ? eng->cfg.n_layers : 8;
    int32_t n_pf = (eng->cfg.n_layers < 4) ? eng->cfg.n_layers : 4;
    int32_t pf_T = (eng->ws.T_cap >= 16) ? 16 : eng->ws.T_cap;
    if (max_d > 0) {
        int32_t cap_t = (int32_t)(eng->ws.sc_xi_cap_elems / (size_t)max_d);
        if (cap_t < 1) cap_t = 1;
        if (pf_T > cap_t) pf_T = cap_t;
    }
    size_t probe_bytes = 0u;
    for (int32_t li = 0; li < n_t1; ++li) {
        for (int hi = 0; hi < 2; ++hi) {
            const ArkLayerQ18* lw = &eng->hemi[hi].layers[li];
            probe_bytes += arkm_mat_approx_bytes(&lw->W_r) + arkm_mat_approx_bytes(&lw->W_k)
                         + arkm_mat_approx_bytes(&lw->W_v) + arkm_mat_approx_bytes(&lw->W_o)
                         + arkm_mat_approx_bytes(&lw->W_ffn_sh_in) + arkm_mat_approx_bytes(&lw->W_ffn_sh_out);
        }
    }
    eng->autotune_probe_kib = (uint32_t)(probe_bytes >> 10);

    size_t x_sz = (size_t)pf_T * (size_t)max_d;
    int32_t* x_tmp = (int32_t*)arkm_alloc_aligned(x_sz * sizeof(int32_t), 64u);
    int32_t* y_tmp = (int32_t*)arkm_alloc_aligned(x_sz * 5u * sizeof(int32_t), 64u);
    if (!x_tmp || !y_tmp) {
        arkm_free_aligned(x_tmp);
        arkm_free_aligned(y_tmp);
        arkond_mosaic_q18_set_active_threads(eng, mx, mx);
        return mx;
    }
    uint64_t seed = 0xA1B2C3D4ULL;
    for (size_t i = 0; i < x_sz; ++i) x_tmp[i] = (int32_t)((int32_t)(arkm_splitmix64(&seed) & 0x7FFFu) - 16384);
    const int32_t* xs5[5] = { x_tmp, x_tmp, x_tmp, x_tmp, x_tmp };
    const int32_t* xf2[2] = { y_tmp + x_sz * 4u, y_tmp + x_sz * 4u };
    int32_t* y1_5[5] = { y_tmp, y_tmp + (size_t)dm, y_tmp + (size_t)dm * 2u, y_tmp + (size_t)dm * 3u, y_tmp + x_sz * 4u };
    int32_t* yp_5[5] = { y_tmp, y_tmp + x_sz, y_tmp + x_sz * 2u, y_tmp + x_sz * 3u, y_tmp + x_sz * 4u };
    int32_t* yf_2[2] = { y_tmp, y_tmp + x_sz };
    int32_t rsh5[5] = { 20, 20, 20, 20, 20 };
    int32_t zsk5[5] = { 1, 1, 1, 1, 1 };

    const int32_t order[4] = { 4, mx, mx, 4 };
    uint64_t sum_t1_4 = 0ULL, sum_t1_mx = 0ULL;
    uint64_t sum_pf_4 = 0ULL, sum_pf_mx = 0ULL;

    arkm_pool_begin_burst(eng->pool);
    /* `arkond v3.19`: Uniformly prefault ALL probed layers (`L0..L7`, both hemispheres) before `A-B-B-A`,
     * and bundle `L+R` `W_ffn_sh_out` (`10` `wide256` tiles vs `5`) to reflect real bilateral decode occupancy! */
    {
        arkm_pool_set_active_threads(eng->pool, mx);
        for (int32_t li = 0; li < n_t1; ++li) {
            for (int hi = 0; hi < 2; ++hi) {
                const ArkLayerQ18* lw = &eng->hemi[hi].layers[li];
                const ArkPowerMatQ18* m5[5] = { &lw->W_r, &lw->W_k, &lw->W_v, &lw->W_o, &lw->W_ffn_sh_in };
                arkm_exec_power_bundle_v4_q18(eng, 5, m5, xs5, 1, rsh5, zsk5, y1_5);
            }
            const ArkPowerMatQ18* mf2[2] = { &eng->hemi[0].layers[li].W_ffn_sh_out, &eng->hemi[1].layers[li].W_ffn_sh_out };
            if (mf2[0]->w_tiles && mf2[1]->w_tiles) arkm_exec_power_bundle_v4_q18(eng, 2, mf2, xf2, 1, rsh5, zsk5, yf_2);
        }
    }
    arkm_pool_end_burst(eng->pool);
    int32_t prev_ee = eng->early_exit_enabled;
    int32_t prev_t1_cfg = eng->active_threads_t1;
    int32_t prev_pf_cfg = eng->active_threads_pf;
    int32_t* probe_lp = (int32_t*)arkm_alloc_aligned((size_t)eng->cfg.vocab_size * sizeof(int32_t), 64u);
    if (probe_lp && eng->cfg.n_layers >= 4 && eng->logits_L_q18 && eng->logits_R_q18) {
        /* `arkond v4.0` `P2`: Real full-token `A-B-B-A` `T=1` probe (`4, mx, mx, 4`, 2 toks/pass)
         * captures actual `MoE + LoRA/WKV + bricks + callosum + LM Head + Dekker` latency so
         * `--threads auto` never over-picks `8T` on cluster-NUMA CPUs like Snapdragon X Oryon! */
        const int32_t ptok[4] = { 10, 42, 77, 13 };
        const int32_t porig[4] = { 262144, 262144, 262144, 262144 };
        const int32_t prp[4] = { 0, 0, 0, 0 };
        const int32_t prv[4] = { 0, 0, 0, 0 };
        eng->early_exit_enabled = 0;
        /* Full steady-state warmup: `T=16` prefill + 8 decode toks BEFORE timing (exits transient 8T boost
         * window & faults exact MoE/brick pages so `A-B-B-A` matches real multi-token chat decode!). */
        const int32_t wp16[16] = { 10, 42, 77, 13, 19, 88, 25, 61, 10, 42, 77, 13, 19, 88, 25, 61 };
        const int32_t wo16[16] = { 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144 };
        const int32_t wz16[16] = { 0 };
        arkond_mosaic_q18_set_active_threads(eng, mx, mx);
        (void)arkond_mosaic_q18_state_op_us(eng, 0);
        arkond_mosaic_q18_prefill_tokens(eng, wp16, wo16, wz16, wz16, 16, 262144, 0, 0, 0, NULL, 0, 0, NULL, NULL, NULL);
        for (int r = 0; r < 8; ++r) {
            int ri = r & 3;
            arkond_mosaic_q18_prefill_tokens(eng, &ptok[ri], &porig[ri], &prp[ri], &prv[ri], 1, 262144, 0, 0, 1, NULL, 0, 0, probe_lp, NULL, NULL);
        }
        /* Re-run identical reset state + `T=16` prefill across `A-B-B-A` (`4, mx, mx, 4`) + 2 settle toks! */
        for (int p = 0; p < 4; ++p) {
            int32_t ct = order[p];
            arkond_mosaic_q18_set_active_threads(eng, ct, mx);
            (void)arkond_mosaic_q18_state_op_us(eng, 0);
            arkond_mosaic_q18_prefill_tokens(eng, wp16, wo16, wz16, wz16, 16, 262144, 0, 0, 0, NULL, 0, 0, NULL, NULL, NULL);
            arkond_mosaic_q18_prefill_tokens(eng, &ptok[0], &porig[0], &prp[0], &prv[0], 1, 262144, 0, 0, 1, NULL, 0, 0, probe_lp, NULL, NULL);
            arkond_mosaic_q18_prefill_tokens(eng, &ptok[1], &porig[1], &prp[1], &prv[1], 1, 262144, 0, 0, 1, NULL, 0, 0, probe_lp, NULL, NULL);
            uint64_t t0 = arkm_now_us();
            for (int r = 0; r < 8; ++r) {
                int ri = r & 3;
                arkond_mosaic_q18_prefill_tokens(eng, &ptok[ri], &porig[ri], &prp[ri], &prv[ri], 1, 262144, 0, 0, 1, NULL, 0, 0, probe_lp, NULL, NULL);
            }
            uint64_t dt = arkm_now_us() - t0;
            if (ct == 4) sum_t1_4 += dt; else sum_t1_mx += dt;
        }
        eng->early_exit_enabled = prev_ee;
        (void)arkond_mosaic_q18_state_op_us(eng, 0);
        arkond_mosaic_q18_set_active_threads(eng, prev_t1_cfg, prev_pf_cfg);
    } else {
        arkm_pool_begin_burst(eng->pool);
        for (int p = 0; p < 4; ++p) {
            int32_t ct = order[p];
            arkm_pool_set_active_threads(eng->pool, ct);
            uint64_t t0 = arkm_now_us();
            for (int32_t li = 0; li < n_t1; ++li) {
                for (int hi = 0; hi < 2; ++hi) {
                    const ArkLayerQ18* lw = &eng->hemi[hi].layers[li];
                    const ArkPowerMatQ18* m5[5] = { &lw->W_r, &lw->W_k, &lw->W_v, &lw->W_o, &lw->W_ffn_sh_in };
                    arkm_exec_power_bundle_v4_q18(eng, 5, m5, xs5, 1, rsh5, zsk5, y1_5);
                }
                const ArkPowerMatQ18* mf2[2] = { &eng->hemi[0].layers[li].W_ffn_sh_out, &eng->hemi[1].layers[li].W_ffn_sh_out };
                if (mf2[0]->w_tiles && mf2[1]->w_tiles) arkm_exec_power_bundle_v4_q18(eng, 2, mf2, xf2, 1, rsh5, zsk5, yf_2);
            }
            uint64_t dt = arkm_now_us() - t0;
            if (ct == 4) sum_t1_4 += dt; else sum_t1_mx += dt;
        }
        arkm_pool_end_burst(eng->pool);
    }
    arkm_free_aligned(probe_lp);
    arkm_pool_begin_burst(eng->pool);
    if (pf_T >= 4) {
        for (int p = 0; p < 4; ++p) {
            int32_t ct = order[p];
            arkm_pool_set_active_threads(eng->pool, ct);
            uint64_t t0 = arkm_now_us();
            for (int32_t li = 0; li < n_pf; ++li) {
                for (int hi = 0; hi < 2; ++hi) {
                    const ArkLayerQ18* lw = &eng->hemi[hi].layers[li];
                    const ArkPowerMatQ18* m5[5] = { &lw->W_r, &lw->W_k, &lw->W_v, &lw->W_o, &lw->W_ffn_sh_in };
                    arkm_exec_power_bundle_v4_q18(eng, 5, m5, xs5, pf_T, rsh5, zsk5, yp_5);
                }
                const ArkPowerMatQ18* mf2[2] = { &eng->hemi[0].layers[li].W_ffn_sh_out, &eng->hemi[1].layers[li].W_ffn_sh_out };
                if (mf2[0]->w_tiles && mf2[1]->w_tiles) arkm_exec_power_bundle_v4_q18(eng, 2, mf2, xf2, pf_T, rsh5, zsk5, yf_2);
            }
            uint64_t dt = arkm_now_us() - t0;
            if (ct == 4) sum_pf_4 += dt; else sum_pf_mx += dt;
        }
    }
    arkm_pool_end_burst(eng->pool);
    arkm_free_aligned(x_tmp);
    arkm_free_aligned(y_tmp);

    int32_t best_t1 = (sum_t1_4 < sum_t1_mx) ? 4 : mx;
    int32_t best_pf = (pf_T >= 4 && sum_pf_4 < sum_pf_mx) ? 4 : mx;
    eng->autotune_t1_4_us = sum_t1_4;
    eng->autotune_t1_max_us = sum_t1_mx;
    eng->autotune_pf_4_us = sum_pf_4;
    eng->autotune_pf_max_us = sum_pf_mx;
    arkond_mosaic_q18_set_active_threads(eng, best_t1, best_pf);
    return best_t1;
}
ARKM_API void arkond_mosaic_q18_set_early_exit(void* handle, int32_t enabled, int32_t thresh_lp_q18, int32_t min_rosa_q18) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (!enabled) {
        /* `arkond v3.23`: True Deferred `Lazy R` — do NOT eagerly flush `r_pend` on turn-end `set_early_exit(0)`!
         * Subsequent bilateral ops (`chunk_begin` bilateral, `state_op_us(1..7)`, `state_fnv64(1)`) flush on demand,
         * while `state_op_us(0)` (`reset_state=true`) discards `r_pend_n = 0` in `0.000 ms` (`0` wasted `hR` compute!). */
        eng->early_exit_enabled = 0;
        eng->chunk_l_only = 0;
        eng->early_exit_thresh_lp_q18 = thresh_lp_q18;
        eng->early_exit_min_rosa_q18 = min_rosa_q18;
        eng->early_exit_hits = 0ULL;
        eng->early_exit_total = 0ULL;
        eng->early_exit_rosa_hits = 0ULL;
        eng->early_exit_margin_hits = 0ULL;
        return;
    }
    /* Fallible `"No-OOM"` lazy allocation of `r_pend_xL_anc` (`512 -> 128 -> 32` tokens, `0 B` when `Mode 1E` off!). */
    int32_t ok = (eng->cfg.d_model > 0 && eng->cfg.d_model <= 2048);
    if (ok && (eng->r_pend_cap <= 0 || (eng->n_anchors > 0 && !eng->r_pend_xL_anc[0]))) {
        const int32_t caps[3] = { ARKM_MAX_RPEND, 128, 32 };
        ok = 0;
        for (int ci = 0; ci < 3; ++ci) {
            int32_t c_try = caps[ci];
            if (c_try > ARKM_MAX_RPEND) c_try = ARKM_MAX_RPEND;
            size_t abytes = (size_t)c_try * (size_t)eng->cfg.d_model * sizeof(int32_t);
            int all_ok = 1;
            for (int s = 0; s < eng->n_anchors; ++s) {
                eng->r_pend_xL_anc[s] = (int32_t*)arkm_alloc_aligned(abytes, 64u);
                if (!eng->r_pend_xL_anc[s]) { all_ok = 0; break; }
            }
            if (all_ok) {
                eng->r_pend_cap = c_try;
                ok = 1;
                break;
            }
            for (int s = 0; s < eng->n_anchors; ++s) {
                arkm_free_aligned(eng->r_pend_xL_anc[s]);
                eng->r_pend_xL_anc[s] = NULL;
            }
        }
    }
    eng->early_exit_enabled = ok ? 1 : 0;
    eng->early_exit_thresh_lp_q18 = thresh_lp_q18;
    eng->early_exit_min_rosa_q18 = min_rosa_q18;
    eng->early_exit_hits = 0ULL;
    eng->early_exit_total = 0ULL;
    eng->early_exit_rosa_hits = 0ULL;
    eng->early_exit_margin_hits = 0ULL;
}
ARKM_API void arkond_mosaic_q18_set_early_exit_margin(void* handle, int32_t hi_conf_lp_q18, int32_t min_margin_lp_q18) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    eng->early_exit_hi_conf_q18 = hi_conf_lp_q18;
    eng->early_exit_margin_q18 = min_margin_lp_q18;
}
ARKM_API int32_t arkond_mosaic_q18_is_causal_r2l_zero(void* handle) {
    if (!handle) return 0;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (eng->n_anchors <= 0) return 0;
    for (int32_t s = 0; s < eng->n_anchors; ++s) {
        if (eng->gamma_r2l_q18[s] != 0) return 0;
    }
    return 1;
}
ARKM_API void arkond_mosaic_q18_get_early_exit_stats(void* handle, uint64_t* out_hits, uint64_t* out_total) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (out_hits) *out_hits = eng->early_exit_hits;
    if (out_total) *out_total = eng->early_exit_total;
}
ARKM_API uint64_t arkond_mosaic_q18_get_coarse4_avg_kept(void* handle) {
    if (!handle) return 0ULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    return eng->lm_coarse_calls ? (eng->lm_coarse_kept_sum / eng->lm_coarse_calls) : 0ULL;
}
ARKM_API void arkond_mosaic_q18_set_profiler(void* handle, int32_t enabled) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    eng->prof_enabled = enabled ? 1 : 0;
    if (eng->prof_enabled) {
        eng->prof_steps = 0ULL;
        eng->prof_emb_us = 0ULL;
        eng->prof_trunk_us = 0ULL;
        eng->prof_tm_brick_us = 0ULL;
        eng->prof_lora_wkv_us = 0ULL;
        eng->prof_moe_us = 0ULL;
        eng->prof_ffn_brick_us = 0ULL;
        eng->prof_callosum_us = 0ULL;
        eng->prof_lm_head_us = 0ULL;
        eng->prof_fuse_us = 0ULL;
        eng->prof_total_us = 0ULL;
    }
}
ARKM_API void arkond_mosaic_q18_get_profiler(void* handle, uint64_t* out11) {
    if (!handle || !out11) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    out11[0]  = eng->prof_steps;
    out11[1]  = eng->prof_emb_us;
    out11[2]  = eng->prof_trunk_us;
    out11[3]  = eng->prof_tm_brick_us;
    out11[4]  = eng->prof_lora_wkv_us;
    out11[5]  = eng->prof_moe_us;
    out11[6]  = eng->prof_ffn_brick_us;
    out11[7]  = eng->prof_callosum_us;
    out11[8]  = eng->prof_lm_head_us;
    out11[9]  = eng->prof_fuse_us;
    out11[10] = eng->prof_total_us;
}

/* `arkond v3.20` (`#B`): Toggle compact `int16 + per-row shift [H, N]` WKV-7 state bank (`0`-bit parity across ISAs!) */
ARKM_API int32_t arkond_mosaic_q18_set_swork_i16(void* handle, int32_t enabled) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    int32_t want = enabled ? 1 : 0;
    if (want == eng->use_swork_i16) return ARK_MOSAIC_OK;
    arkm_flush_pending_r(eng);
    if (want) {
        for (int hi = 0; hi < 2; ++hi) {
            ArkHemiQ18* h = &eng->hemi[hi];
            size_t nb16 = h->total_wkv_elems * sizeof(int16_t);
            if (!h->s_work_i16) h->s_work_i16 = (int16_t*)arkm_alloc_aligned(nb16, 64u);
            if (!h->s_work_rsh) h->s_work_rsh = (uint8_t*)arkm_alloc_aligned(h->total_wkv_rows, 64u);
            if (!h->s_work_i16 || !h->s_work_rsh) return ARK_MOSAIC_ERR_OOM;
            arkm_hemi_sync_i32_to_i16(h, eng->cfg.n_layers);
        }
        eng->use_swork_i16 = 1;
    } else {
        for (int hi = 0; hi < 2; ++hi) {
            arkm_hemi_sync_i16_to_i32(&eng->hemi[hi], eng->cfg.n_layers);
        }
        eng->use_swork_i16 = 0;
    }
    return ARK_MOSAIC_OK;
}
ARKM_API int32_t arkond_mosaic_q18_get_swork_i16(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->use_swork_i16 : 0;
}

/* Exports `SHA-256`-ready FNV-1a64 digest and raw byte pointer/len of `s_work` for cross-ISA parity verification */
ARKM_API uint64_t arkond_mosaic_q18_state_fnv64_noflush(void* handle, int32_t hemi_id) {
    if (!handle || hemi_id < 0 || hemi_id > 1) return 0ULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    ArkHemiQ18* h = &eng->hemi[hemi_id];
    if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
        uint64_t h1 = arkm_fnv64(h->s_work_i16, h->total_wkv_elems * sizeof(int16_t));
        uint64_t h2 = arkm_fnv64(h->s_work_rsh, h->total_wkv_rows);
        return h1 ^ (h2 * 1099511628211ULL);
    }
    return arkm_fnv64(h->s_work, h->total_wkv_elems * sizeof(int32_t));
}

ARKM_API uint64_t arkond_mosaic_q18_state_fnv64(void* handle, int32_t hemi_id) {
    if (!handle || hemi_id < 0 || hemi_id > 1) return 0ULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (hemi_id == 1) arkm_flush_pending_r(eng);
    return arkond_mosaic_q18_state_fnv64_noflush(handle, hemi_id);
}

ARKM_API int32_t arkond_mosaic_q18_get_pending_r_count(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->r_pend_n : 0;
}

ARKM_API void arkond_mosaic_q18_flush_pending_r(void* handle) {
    if (handle) arkm_flush_pending_r((ArkBilateralEngineQ18*)handle);
}

ARKM_API int32_t arkond_mosaic_q18_get_last_best_tok(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->last_best_tok : -1;
}

ARKM_API size_t arkond_mosaic_q18_export_state_i32(void* handle, int32_t hemi_id, int32_t* dst, size_t max_elems) {
    if (!handle || hemi_id < 0 || hemi_id > 1) return 0u;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (hemi_id == 1) arkm_flush_pending_r(eng);
    ArkHemiQ18* h = &eng->hemi[hemi_id];
    size_t n = h->total_wkv_elems;
    if (dst && max_elems >= n) {
        if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
            arkm_hemi_sync_i16_to_i32(h, eng->cfg.n_layers);
        }
        memcpy(dst, h->s_work, n * sizeof(int32_t));
    }
    return n;
}

ARKM_API int32_t arkond_mosaic_q18_vocab_size(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->cfg.vocab_size : 0;
}

ARKM_API int32_t arkond_mosaic_q18_n_layers(void* handle) {
    return handle ? ((ArkBilateralEngineQ18*)handle)->cfg.n_layers : 0;
}

ARKM_API int32_t arkond_mosaic_q18_anchor_slot_for_layer(void* handle, int32_t li) {
    if (!handle) return -1;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    for (int32_t s = 0; s < eng->n_anchors; ++s) {
        if (eng->anchor_layers[s] == li) return s;
    }
    return -1;
}

/* Granular C11 Direct-Threaded Primitives Driven Directly by Rust `TokenChunk` (`MAX_CP_TAIL_CHAIN = 16`, `0` FP!) */
ARKM_API int32_t arkond_mosaic_q18_chunk_begin_ex(
    void* handle,
    const int32_t* token_ids,
    const int32_t* origin_trusted_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18,
    int32_t T,
    int32_t allow_l_only
) {
    if (!handle || !token_ids) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (T <= 0 || T > eng->ws.T_cap) return ARK_MOSAIC_ERR_BOUNDS;
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkHemiQ18 *hL = &eng->hemi[0], *hR = &eng->hemi[1];
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model, V = c->vocab_size;
    if (dm <= 0 || dm > 2048 || V <= 0) return ARK_MOSAIC_ERR_BOUNDS;

    eng->last_best_tok = -1;
    int32_t rcap = (eng->r_pend_cap > 0 && eng->r_pend_cap <= ARKM_MAX_RPEND) ? eng->r_pend_cap : 0;
    int32_t use_l_only = (allow_l_only && eng->early_exit_enabled && rcap >= T &&
                          origin_trusted_q18 && rosa_ptr_tok && rosa_valid_q18 &&
                          (eng->n_anchors == 0 || eng->r_pend_xL_anc[0] != NULL) &&
                          arkond_mosaic_q18_is_causal_r2l_zero(eng)) ? 1 : 0;

    if (use_l_only) {
        if (eng->r_pend_n + T > rcap) {
            arkm_flush_pending_r(eng);
        }
        int32_t rbase = eng->r_pend_n;
        for (int32_t t = 0; t < T; ++t) {
            eng->r_pend_tok[rbase + t]  = token_ids[t];
            eng->r_pend_orig[rbase + t] = origin_trusted_q18[t];
            eng->r_pend_rp[rbase + t]   = rosa_ptr_tok[t];
            eng->r_pend_rv[rbase + t]   = rosa_valid_q18[t];
            eng->r_pend_gv3[rbase + t]  = gate_v3_q18;
            eng->r_pend_gag[rbase + t]  = gate_agentic_q18;
            eng->r_pend_gsc[rbase + t]  = gate_step_commit_q18;
        }
        eng->chunk_l_only = 1;
        eng->chunk_rslot_base = rbase;
        eng->chunk_T = T;
        arkm_pool_begin_burst(eng->pool);
        arkm_pool_set_active_threads(eng->pool, (T == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
        for (int32_t t = 0; t < T; ++t) {
            int32_t tid = token_ids[t];
            if (tid < 0) tid = 0;
            if (tid >= V) tid = V - 1;
            int32_t eL[2048];
            arkm_lookup_emb_q18(hL, tid, dm, eL);
            arkm_layernorm_q18(eL, hL->ln0_w, hL->ln0_b, dm, 42950LL, ws->xL + (size_t)t * (size_t)dm);
        }
        return ARK_MOSAIC_OK;
    }

    eng->chunk_l_only = 0;
    eng->chunk_rslot_base = 0;
    eng->chunk_T = T;
    arkm_flush_pending_r(eng);
    arkm_pool_begin_burst(eng->pool);
    arkm_pool_set_active_threads(eng->pool, (T == 1) ? eng->active_threads_t1 : eng->active_threads_pf);
    for (int32_t t = 0; t < T; ++t) {
        int32_t tid = token_ids[t];
        if (tid < 0) tid = 0;
        if (tid >= V) tid = V - 1;
        int32_t eL[2048], eR[2048];
        arkm_lookup_emb_q18(hL, tid, dm, eL);
        arkm_lookup_emb_q18(hR, tid, dm, eR);
        arkm_layernorm_q18(eL, hL->ln0_w, hL->ln0_b, dm, 42950LL, ws->xL + (size_t)t * (size_t)dm);
        arkm_layernorm_q18(eR, hR->ln0_w, hR->ln0_b, dm, 42950LL, ws->xR + (size_t)t * (size_t)dm);
    }
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_chunk_begin(void* handle, const int32_t* token_ids, int32_t T) {
    return arkond_mosaic_q18_chunk_begin_ex(handle, token_ids, NULL, NULL, NULL, 0, 0, 0, T, 0);
}

ARKM_API int32_t arkond_mosaic_q18_chunk_exec_bilateral_layer(
    void* handle,
    int32_t li,
    int32_t T,
    const int32_t* origin_trusted_q18,
    const int32_t* rosa_ptr_tok,
    const int32_t* rosa_valid_q18,
    int32_t gate_v3_q18,
    int32_t gate_agentic_q18,
    int32_t gate_step_commit_q18
) {
    if (!handle || !origin_trusted_q18 || !rosa_ptr_tok || !rosa_valid_q18) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (li < 0 || li >= eng->cfg.n_layers || T <= 0 || T > eng->ws.T_cap) return ARK_MOSAIC_ERR_BOUNDS;
    if (eng->chunk_l_only) {
        int32_t dm = eng->cfg.d_model;
        arkm_step_hemi_layer_batch_q18(
            eng, &eng->hemi[0], li, T, eng->ws.xL, eng->ws.vfL,
            origin_trusted_q18, rosa_ptr_tok, rosa_valid_q18,
            gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
        int anc_slot = -1;
        for (int s = 0; s < eng->n_anchors; ++s) if (eng->anchor_layers[s] == li) { anc_slot = s; break; }
        if (anc_slot >= 0 && eng->r_pend_xL_anc[anc_slot]) {
            memcpy(eng->r_pend_xL_anc[anc_slot] + (size_t)eng->chunk_rslot_base * (size_t)dm,
                   eng->ws.xL, (size_t)T * (size_t)dm * sizeof(int32_t));
        }
        return ARK_MOSAIC_OK;
    }
    if (T == 1 && eng->cfg.d_model <= 2048 && arkm_pool_active_threads(eng->pool) > 1 && !eng->early_exit_enabled) {
        arkm_step_bilateral_layer_t1_fused_q18(
            eng, li, origin_trusted_q18, rosa_ptr_tok, rosa_valid_q18,
            gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
        return ARK_MOSAIC_OK;
    }
    arkm_step_hemi_layer_batch_q18(
        eng, &eng->hemi[0], li, T, eng->ws.xL, eng->ws.vfL,
        origin_trusted_q18, rosa_ptr_tok, rosa_valid_q18,
        gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
    arkm_step_hemi_layer_batch_q18(
        eng, &eng->hemi[1], li, T, eng->ws.xR, eng->ws.vfR,
        origin_trusted_q18, rosa_ptr_tok, rosa_valid_q18,
        gate_v3_q18, gate_agentic_q18, gate_step_commit_q18);
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_chunk_exec_callosum(void* handle, int32_t anc_slot, int32_t T) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    const ArkMosaicConfigQ18* c = &eng->cfg;
    ArkWorkspaceQ18* ws = &eng->ws;
    int32_t dm = c->d_model;
    if (anc_slot < 0 || anc_slot >= eng->n_anchors || T <= 0 || T > ws->T_cap) return ARK_MOSAIC_ERR_BOUNDS;
    if (eng->chunk_l_only) {
        return ARK_MOSAIC_OK;
    }
    if (eng->gamma_r2l_q18[anc_slot] != 0 && eng->U_r2l[anc_slot].w_tiles) {
        arkm_exec_power_batch_q18(eng, &eng->U_r2l[anc_slot], ws->xR, T, 20, 1, ws->c_r);
        for (int32_t t = 0; t < T; ++t) {
            arkm_rms_unit_gain_q18(ws->c_r + (size_t)t * (size_t)c->callosum_r, c->callosum_r, ws->c_rn + (size_t)t * (size_t)c->callosum_r);
        }
        arkm_exec_power_batch_q18(eng, &eng->V_r2l[anc_slot], ws->c_rn, T, 20, 1, ws->up_tmp);
        int32_t gr = eng->gamma_r2l_q18[anc_slot];
        for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) ws->xL[i] = arkm_clamp_i32((int64_t)ws->xL[i] + (int64_t)arkm_mul_q18(gr, ws->up_tmp[i]));
    }
    if (eng->gamma_l2r_q18[anc_slot] != 0 && eng->U_l2r[anc_slot].w_tiles) {
        arkm_exec_power_batch_q18(eng, &eng->U_l2r[anc_slot], ws->xL, T, 20, 1, ws->c_r);
        for (int32_t t = 0; t < T; ++t) {
            arkm_rms_unit_gain_q18(ws->c_r + (size_t)t * (size_t)c->callosum_r, c->callosum_r, ws->c_rn + (size_t)t * (size_t)c->callosum_r);
        }
        arkm_exec_power_batch_q18(eng, &eng->V_l2r[anc_slot], ws->c_rn, T, 20, 1, ws->up_tmp);
        int32_t gl = eng->gamma_l2r_q18[anc_slot];
        for (size_t i = 0; i < (size_t)T * (size_t)dm; ++i) ws->xR[i] = arkm_clamp_i32((int64_t)ws->xR[i] + (int64_t)arkm_mul_q18(gl, ws->up_tmp[i]));
    }
    return ARK_MOSAIC_OK;
}

ARKM_API int32_t arkond_mosaic_q18_chunk_readout_last(
    void* handle,
    int32_t T,
    int32_t rosa_ptr_tok,
    int32_t rosa_valid_q18,
    int32_t target_tok_for_veto,
    int32_t* out_lp_mix_q18,
    int32_t* out_stats3_q18
) {
    if (!handle) return ARK_MOSAIC_ERR_NULL;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (T <= 0 || T > eng->ws.T_cap) return ARK_MOSAIC_ERR_BOUNDS;
    int32_t tl = T - 1, dm = eng->cfg.d_model;
    if (eng->chunk_l_only) {
        eng->r_pend_n = eng->chunk_rslot_base + T;
        eng->chunk_l_only = 0;
        if (!out_stats3_q18 && out_lp_mix_q18 && dm <= 2048) {
            int32_t xfL_saved[2048];
            int32_t bestL = 0, maxL_lp = -2147483647, marginL_lp = 0;
            arkm_compute_left_readout_mode1e_q18(
                eng, eng->ws.xL + (size_t)tl * (size_t)dm, rosa_ptr_tok, rosa_valid_q18,
                xfL_saved, out_lp_mix_q18, &bestL, &maxL_lp, &marginL_lp);
            eng->early_exit_total++;
            int32_t rosa_hit = (rosa_valid_q18 >= eng->early_exit_min_rosa_q18 && maxL_lp >= eng->early_exit_thresh_lp_q18 && bestL == rosa_ptr_tok);
            int32_t marg_hit = (eng->early_exit_margin_q18 > 0 && maxL_lp >= eng->early_exit_hi_conf_q18 && marginL_lp >= eng->early_exit_margin_q18);
            if (rosa_hit || marg_hit) {
                eng->early_exit_hits++;
                if (rosa_hit) eng->early_exit_rosa_hits++;
                else          eng->early_exit_margin_hits++;
                eng->last_best_tok = bestL;
                int32_t rcap = (eng->r_pend_cap > 0 && eng->r_pend_cap <= ARKM_MAX_RPEND) ? eng->r_pend_cap : 32;
                if (eng->r_pend_n >= rcap) arkm_flush_pending_r(eng);
                return ARK_MOSAIC_OK;
            }
            eng->last_best_tok = -1;
            int32_t last_K = 1;
            (void)arkm_flush_pending_r_ex(eng, &last_K);
            const int32_t* xR_last = eng->ws.xR + (size_t)((last_K > 0) ? (last_K - 1) : 0) * (size_t)dm;
            arkm_compute_bilateral_readout_reuse_L_q18(
                eng, xfL_saved, xR_last, rosa_ptr_tok, rosa_valid_q18, target_tok_for_veto, out_lp_mix_q18, NULL);
            return ARK_MOSAIC_OK;
        }
        int32_t xL_last_copy[2048];
        if (dm <= 2048) memcpy(xL_last_copy, eng->ws.xL + (size_t)tl * (size_t)dm, (size_t)dm * sizeof(int32_t));
        int32_t last_K = 1;
        (void)arkm_flush_pending_r_ex(eng, &last_K);
        const int32_t* xR_last = eng->ws.xR + (size_t)((last_K > 0) ? (last_K - 1) : 0) * (size_t)dm;
        arkm_compute_bilateral_readout_q18(
            eng,
            (dm <= 2048) ? xL_last_copy : (eng->ws.xL + (size_t)tl * (size_t)dm),
            xR_last,
            rosa_ptr_tok,
            rosa_valid_q18,
            target_tok_for_veto,
            out_lp_mix_q18,
            out_stats3_q18);
        return ARK_MOSAIC_OK;
    }
    eng->last_best_tok = -1;
    arkm_compute_bilateral_readout_q18(
        eng,
        eng->ws.xL + (size_t)tl * (size_t)dm,
        eng->ws.xR + (size_t)tl * (size_t)dm,
        rosa_ptr_tok,
        rosa_valid_q18,
        target_tok_for_veto,
        out_lp_mix_q18,
        out_stats3_q18);
    return ARK_MOSAIC_OK;
}

ARKM_API void arkond_mosaic_q18_chunk_end(void* handle) {
    if (!handle) return;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (eng->chunk_l_only) {
        eng->r_pend_n = eng->chunk_rslot_base + eng->chunk_T;
        eng->chunk_l_only = 0;
        int32_t rcap = (eng->r_pend_cap > 0 && eng->r_pend_cap <= ARKM_MAX_RPEND) ? eng->r_pend_cap : 32;
        if (eng->r_pend_n >= rcap) arkm_flush_pending_r(eng);
    }
    arkm_pool_end_burst(eng->pool);
}

/* Exports a `[64, 64]` (`4096` `int32_t`) principal WKV-7 head slice in `Q14.18` for live `OP_ARKQL_TOMOGRAPHY_PROBE`! */
ARKM_API int32_t arkond_mosaic_q18_export_layer_head64_q18(
    void* handle,
    int32_t hemi_id,
    int32_t li,
    int32_t head_idx,
    int32_t* out_4096_q18
) {
    if (!handle || !out_4096_q18) return ARK_MOSAIC_ERR_NULL;
    if (hemi_id < 0 || hemi_id > 1) return ARK_MOSAIC_ERR_BOUNDS;
    ArkBilateralEngineQ18* eng = (ArkBilateralEngineQ18*)handle;
    if (hemi_id == 1) arkm_flush_pending_r(eng);
    if (li < 0 || li >= eng->cfg.n_layers) return ARK_MOSAIC_ERR_BOUNDS;
    ArkHemiQ18* h = &eng->hemi[hemi_id];
    int32_t hd = h->layers[li].head_dim;
    int32_t nh = h->layers[li].n_heads;
    if (head_idx < 0 || head_idx >= nh || hd <= 0) return ARK_MOSAIC_ERR_BOUNDS;

    memset(out_4096_q18, 0, 4096u * sizeof(int32_t));
    if (eng->use_swork_i16 && h->s_work_i16 && h->s_work_rsh) {
        size_t base_e = h->layer_wkv_offset[li] + (size_t)head_idx * (size_t)hd * (size_t)hd;
        size_t base_r = h->layer_wkv_row_offset[li] + (size_t)head_idx * (size_t)hd;
        int32_t copy_n = (hd < 64) ? hd : 64;
        for (int32_t r = 0; r < copy_n; ++r) {
            uint8_t sh = h->s_work_rsh[base_r + (size_t)r];
            const int16_t* s16 = h->s_work_i16 + base_e + (size_t)r * (size_t)hd;
            for (int32_t c_i = 0; c_i < copy_n; ++c_i) {
                out_4096_q18[(size_t)r * 64u + (size_t)c_i] = (sh > 0u) ? (int32_t)((uint32_t)(int32_t)s16[c_i] << sh) : (int32_t)s16[c_i];
            }
        }
        return ARK_MOSAIC_OK;
    }
    const int32_t* src = h->s_work + h->layer_wkv_offset[li] + (size_t)head_idx * (size_t)hd * (size_t)hd;
    int32_t copy_n = (hd < 64) ? hd : 64;
    for (int32_t r = 0; r < copy_n; ++r) {
        memcpy(out_4096_q18 + (size_t)r * 64u, src + (size_t)r * (size_t)hd, (size_t)copy_n * sizeof(int32_t));
    }
    return ARK_MOSAIC_OK;
}

/* Coupled Differential Self-Test (`Fast-Path SIMD + 4-Thread PoolV3 == 1-Thread Scalar C11` + `ARKPWR02 mmap` + `64KiB Discard` + `B9/B10` + `ArkUnit2x2`) */
ARKM_API int32_t arkond_mosaic_q18_self_test(
    const char* tmp_arkpwr2_path,
    uint64_t* out_simd_state_fnv64,
    uint64_t* out_scalar_state_fnv64,
    uint64_t* out_logits_fnv64,
    int32_t* out_discarded_kib,
    uint64_t* out_unit_sleep_fnv64
) {
    /* `arkond v3.1` LM Head `D=1280` `int32_t` Overflow + `v3.3 SDOT split-int16` `0`-Bit Parity Regression Test! */
    {
        int8_t e_ov[1280];
        int16_t x_ov[1280];
        int8_t xl_lo[1280], xl_hi[1280];
        int32_t sc_ov = 1 << 14;
        int32_t outL_ov = 0, outR_ov = 0;
        memset(e_ov, 127, sizeof(e_ov));
        for (int i = 0; i < 1280; ++i) x_ov[i] = 16384;
        arkm_split_i16_to_i8_pair(x_ov, 1280, xl_lo, xl_hi);
        ArkLmHeadJobQ18 ovj = { e_ov, e_ov, &sc_ov, &sc_ov, x_ov, x_ov, xl_lo, xl_hi, xl_lo, xl_hi, 0, 16384, 16384, 1280, 1, &outL_ov, &outR_ov, NULL, NULL, NULL, NULL };
        ArkWorkerScratchV3 dummy_sc;
        memset(&dummy_sc, 0, sizeof(dummy_sc));
        arkm_lm_head_tile256_worker_q18(&ovj, 0, &dummy_sc);
        if (outL_ov != 166461440 || outR_ov != 166461440) {
            return -16;
        }
        /* Verify hardware `SDOT split-int16` matches `vmlal_s16`/scalar to `0` differing bits on extreme & mixed values! */
        if (arkon_q18_has_sdot_dotprod()) {
            int32_t outL_sd = 0, outR_sd = 0;
            ovj.use_sdot = 1; ovj.out_L_q18 = &outL_sd; ovj.out_R_q18 = &outR_sd;
            arkm_lm_head_tile256_worker_q18(&ovj, 0, &dummy_sc);
            if (outL_sd != 166461440 || outR_sd != 166461440) return -22;
            uint64_t sd_seed = 0xD079D0D1ULL;
            int8_t e_m[1280]; int16_t x_m[1280]; int8_t lo_m[1280], hi_m[1280];
            for (int i = 0; i < 1280; ++i) {
                e_m[i] = (int8_t)((int32_t)(arkm_splitmix64(&sd_seed) & 0xFFULL) - 128);
                x_m[i] = (int16_t)((int32_t)(arkm_splitmix64(&sd_seed) & 0x7FFFULL) - 16384);
            }
            arkm_split_i16_to_i8_pair(x_m, 1280, lo_m, hi_m);
            int32_t rL0 = 0, rR0 = 0, rL1 = 0, rR1 = 0;
            ArkLmHeadJobQ18 j0 = { e_m, e_m, &sc_ov, &sc_ov, x_m, x_m, NULL, NULL, NULL, NULL, 0, 16384, 16384, 1280, 1, &rL0, &rR0, NULL, NULL, NULL, NULL };
            ArkLmHeadJobQ18 j1 = { e_m, e_m, &sc_ov, &sc_ov, x_m, x_m, lo_m, hi_m, lo_m, hi_m, 1, 16384, 16384, 1280, 1, &rL1, &rR1, NULL, NULL, NULL, NULL };
            arkm_lm_head_tile256_worker_q18(&j0, 0, &dummy_sc);
            arkm_lm_head_tile256_worker_q18(&j1, 0, &dummy_sc);
            if (rL0 != rL1 || rR0 != rR1) return -22;
        }
    }

    /* `arkond v3.1` `T2` Micro-Batch `0-MUL` Bit-Exact Parity Test (`auto == scalar` with `nz_mask`!) */
    {
        int32_t x0_t[64], x1_t[64], a0_f[32], a1_f[32], a0_s[32], a1_s[32], a0_1[32], a1_1[32];
        uint32_t wt_t[64 * 4];
        for (int i = 0; i < 64; ++i) {
            x0_t[i] = (i % 3 == 0) ? 0 : ((i * 7919) - 200000);
            x1_t[i] = (i % 5 == 0) ? 0 : ((i * 3571) - 100000);
            for (int l = 0; l < 4; ++l) wt_t[i * 4 + l] = 0xD57C4F10u ^ (uint32_t)(i * 2654435761u + l * 40503u);
        }
        uint64_t m0 = arkm_group_nz_mask64(x0_t, 64, 1);
        uint64_t m1 = arkm_group_nz_mask64(x1_t, 64, 1);
        arkon_q18_power_tile32_dot64_scalar(x0_t, wt_t, 64, 1, a0_1);
        arkon_q18_power_tile32_dot64_scalar(x1_t, wt_t, 64, 1, a1_1);
        arkon_q18_power_tile32_dot64_t2_scalar(x0_t, x1_t, wt_t, 64, 1, m0, m1, a0_s, a1_s);
        arkon_q18_power_tile32_dot64_t2_auto(x0_t, x1_t, wt_t, 64, 1, m0, m1, a0_f, a1_f);
        if (memcmp(a0_1, a0_s, sizeof(a0_1)) != 0 || memcmp(a1_1, a1_s, sizeof(a1_1)) != 0 ||
            memcmp(a0_s, a0_f, sizeof(a0_s)) != 0 || memcmp(a1_s, a1_f, sizeof(a1_s)) != 0) {
            return -17;
        }
#if ARKM_HAS_NEON
        /* `arkond v3.9` Biased 3-Plane & Full 4-Plane `NEON TBL` Edge-Case Differential Test */
        {
            static const int32_t edges[16] = {
                (-2147483647 - 1), 2147483647, -8388608, -8388607, -8, -7, -1, 0,
                1, 7, 8, 8388607, 8388608, -1234567, 1234567, -262144
            };
            int32_t xe[64], xb3[64], r_sc[32], r_n4[32], r_tb[32];
            for (int i = 0; i < 64; ++i) {
                xe[i] = edges[i & 15];
                xb3[i] = (i < 10) ? ((i == 0) ? -8388607 : (i == 1) ? 8388607 : (i == 2) ? -1 : (i == 3) ? 1 : (i == 4) ? 0 : (i == 5) ? -7 : (i == 6) ? 7 : (i == 7) ? -8 : 8) : ((i * 12345) - 400000);
            }
            ArkTblGroupBias3_48 ge, gb;
            for (int zs = 0; zs <= 1; ++zs) {
                arkm_build_tbl_bias3_neon48(xe, 64, zs, &ge);
                if (ge.bias3_ok != 0) return -23;
                arkon_q18_power_tile32_dot64_scalar(xe, wt_t, 64, zs, r_sc);
                arkon_q18_power_tile32_dot64_neon(xe, wt_t, 64, zs, r_n4);
                if (memcmp(r_sc, r_n4, 128) != 0) return -23;

                arkm_build_tbl_bias3_neon48(xb3, 64, zs, &gb);
                if (gb.bias3_ok != 1) return -23;
                arkon_q18_power_tile32_dot64_scalar(xb3, wt_t, 64, zs, r_sc);
                arkon_q18_power_tile32_dot64_neon(xb3, wt_t, 64, zs, r_n4);
                arkm_tile32_tbl3_bias_u2_neon(&gb, wt_t, r_tb);
                if (memcmp(r_sc, r_n4, 128) != 0 || memcmp(r_sc, r_tb, 128) != 0) return -23;
                arkm_tile32_tbl3_bias_sp_neon(&gb, wt_t, r_tb);
                if (memcmp(r_sc, r_tb, 128) != 0) return -23;
            }
        }
#elif ARKM_HAS_AVX2
        /* `arkond v3.11` Biased 3-Plane `x86_64 AVX2` `vpshufb` Edge-Case Differential Test */
        {
            static const int32_t edges[16] = {
                (-2147483647 - 1), 2147483647, -8388608, -8388607, -8, -7, -1, 0,
                1, 7, 8, 8388607, 8388608, -1234567, 1234567, -262144
            };
            int32_t xe[64], xb3[64], r_sc[32], r_av[32], r_tb[32];
            for (int i = 0; i < 64; ++i) {
                xe[i] = edges[i & 15];
                xb3[i] = (i < 10) ? ((i == 0) ? -8388607 : (i == 1) ? 8388607 : (i == 2) ? -1 : (i == 3) ? 1 : (i == 4) ? 0 : (i == 5) ? -7 : (i == 6) ? 7 : (i == 7) ? -8 : 8) : ((i * 12345) - 400000);
            }
            ArkTblGroupBias3_48 ge, gb;
            for (int zs = 0; zs <= 1; ++zs) {
                arkm_build_tbl_bias3_avx2_48(xe, 64, zs, &ge);
                if (ge.bias3_ok != 0) return -23;
                arkon_q18_power_tile32_dot64_scalar(xe, wt_t, 64, zs, r_sc);
                arkon_q18_power_tile32_dot64_avx2(xe, wt_t, 64, zs, r_av);
                if (memcmp(r_sc, r_av, 128) != 0) return -23;

                arkm_build_tbl_bias3_avx2_48(xb3, 64, zs, &gb);
                if (gb.bias3_ok != 1) return -23;
                arkon_q18_power_tile32_dot64_scalar(xb3, wt_t, 64, zs, r_sc);
                arkm_tile32_tbl3_bias_avx2(&gb, wt_t, r_tb);
                if (memcmp(r_sc, r_tb, 128) != 0) return -23;
            }
        }
#elif ARKM_HAS_RVV10
        /* `arkond v1.0.32`: Ratified `RVV 1.0` `T2`, Dense-64 `T2` (`tile32` + `wide256`), and `INT4 g32` differential test! */
        if (arkon_q18_has_rvv10()) {
            static const int32_t edges[16] = {
                (-2147483647 - 1), 2147483647, -8388608, -8388607, -8, -7, -1, 0,
                1, 7, 8, 8388607, 8388608, -1234567, 1234567, -262144
            };
            int32_t xe0[64], xe1[64], xb0[64], xb1[64], r0_s[32], r1_s[32], r0_v[32], r1_v[32];
            for (int i = 0; i < 64; ++i) {
                xe0[i] = edges[i & 15];
                xe1[i] = edges[(i + 5) & 15];
                xb0[i] = ((i * 12345) - 400000) | 1;
                xb1[i] = ((i * 9871) - 310000) | 1;
            }
            ArkTblGroupBias3_48 g0, g1;
            for (int zs = 0; zs <= 1; ++zs) {
                arkon_q18_power_tile32_dot64_t2_scalar(xe0, xe1, wt_t, 64, zs, arkm_group_nz_mask64(xe0, 64, zs), arkm_group_nz_mask64(xe1, 64, zs), r0_s, r1_s);
                arkon_q18_power_tile32_dot64_t2_rvv10(xe0, xe1, wt_t, 64, zs, arkm_group_nz_mask64(xe0, 64, zs), arkm_group_nz_mask64(xe1, 64, zs), r0_v, r1_v);
                if (memcmp(r0_s, r0_v, 128) != 0 || memcmp(r1_s, r1_v, 128) != 0) return -24;
            }
            arkm_build_tbl_bias3_rv64_48(xb0, 64, 1, &g0);
            arkm_build_tbl_bias3_rv64_48(xb1, 64, 1, &g1);
            if (g0.bias3_ok != 1 || g1.bias3_ok != 1 || g0.n_act != 64 || g1.n_act != 64) return -25;
            arkon_q18_power_tile32_dot64_scalar(xb0, wt_t, 64, 1, r0_s);
            arkon_q18_power_tile32_dot64_scalar(xb1, wt_t, 64, 1, r1_s);
            arkm_tile32_tbl3_bias_dense64_t2_rvv10(&g0, &g1, wt_t, r0_v, r1_v);
            if (memcmp(r0_s, r0_v, 128) != 0 || memcmp(r1_s, r1_v, 128) != 0) return -26;

            uint8_t wb128[64 * 128];
            int32_t w0_ref[128], w1_ref[128], w0_v[128], w1_v[128];
            for (int u = 0; u < 64; ++u) {
                for (int b = 0; b < 128; ++b) {
                    wb128[u * 128 + b] = (uint8_t)((u * 37 + b * 17 + 0x5A) & 0xFF);
                }
            }
            arkm_tile256_wide_tbl3_bias_rvv10(&g0, wb128, 1, w0_ref);
            arkm_tile256_wide_tbl3_bias_rvv10(&g1, wb128, 1, w1_ref);
            arkm_tile256_wide_tbl3_bias_dense64_t2_rvv10(&g0, &g1, wb128, 1, w0_v, w1_v);
            if (memcmp(w0_ref, w0_v, sizeof(w0_ref)) != 0 || memcmp(w1_ref, w1_v, sizeof(w1_ref)) != 0) return -27;

            int8_t i4b[16];
            int16_t xi4[32];
            for (int i = 0; i < 16; ++i) i4b[i] = (int8_t)((i * 29 - 113) & 0xFF);
            for (int i = 0; i < 32; ++i) xi4[i] = (int16_t)(i * 733 - 11000);
            if (arkm_dot32_i4pack_x16_rvv10(i4b, xi4) != arkm_dot32_i4pack_x16_scalar(i4b, xi4)) return -28;
        }
#endif
    }

    /* Verify `64 KiB` VA-Tagged `ArkSharedCachePool64K` (`DiscardVirtualMemory` / `MADV_DONTNEED`) as part of self-test! */
    int32_t pool_disc_kib = 0, pool_api = 0;
    if (arkon_q18_shared_cache64k_self_test(&pool_disc_kib, &pool_api) != 0 || pool_disc_kib != 256) {
        return -9;
    }
    if (arkond_mosaic_q18_write_synthetic_arkpwr02(tmp_arkpwr2_path, 1, 20261228ULL) != 0) return -10;

    int32_t err1 = 0, err2 = 0;
    void* eng_simd = arkond_mosaic_q18_open_arkpwr02_mmap(tmp_arkpwr2_path, 4, &err1);
    void* eng_scal = arkond_mosaic_q18_open_arkpwr02_mmap(tmp_arkpwr2_path, 1, &err2);
    if (!eng_simd || !eng_scal) {
        arkond_mosaic_q18_destroy(eng_simd);
        arkond_mosaic_q18_destroy(eng_scal);
        return -11;
    }
    arkond_mosaic_q18_set_force_scalar(eng_scal, 1);

    /* Route prompt & discard inactive bricks (`Mode 3` + `B9/B10` -> active mask `0x18`, drops slots `0,1,2` >= `384 KiB`!) */
    const int32_t toks[6] = { 17, 42, 108, 255, 17, 42 };
    const int32_t tr_q18[6] = { 262144, 262144, 262144, 262144, 262144, 262144 };
    const int32_t rp_tok[6] = { 0, 0, 0, 0, 108, 255 };
    const int32_t rv_q18[6] = { 0, 0, 0, 0, 196608, 262144 };
    const int32_t st_f[10] = { 65536, 0, 131072, 0, 65536, 0, 0, 196608, 0, 65536 };

    int32_t mode_s = -1, mode_c = -2, probs_s[4], probs_c[4];
    arkond_mosaic_q18_route_prompt(eng_simd, toks, 6, st_f, &mode_s, probs_s);
    arkond_mosaic_q18_route_prompt(eng_scal, toks, 6, st_f, &mode_c, probs_c);
    if (mode_s != mode_c || memcmp(probs_s, probs_c, sizeof(probs_s)) != 0) {
        arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal);
        return -12;
    }

    int32_t dropped = arkond_mosaic_q18_discard_inactive_bricks(eng_simd, 0x18u);
    if (out_discarded_kib) *out_discarded_kib = dropped;

    int32_t lp_simd[512], lp_scal[512], lp_seq[512];
    /* Run batched `T=6` prefill on 4-thread SIMD vs 1-thread Scalar AND sequential `6 x step_token`! */
    arkond_mosaic_q18_prefill_tokens(eng_simd, toks, tr_q18, rp_tok, rv_q18, 6, 65536, 65536, 65536, 1, NULL, 0, 0, lp_simd, NULL, NULL);
    arkond_mosaic_q18_prefill_tokens(eng_scal, toks, tr_q18, rp_tok, rv_q18, 6, 65536, 65536, 65536, 1, NULL, 0, 0, lp_scal, NULL, NULL);

    uint64_t fnv_sL = arkond_mosaic_q18_state_fnv64(eng_simd, 0) ^ arkond_mosaic_q18_state_fnv64(eng_simd, 1);
    uint64_t fnv_cL = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
    if (out_simd_state_fnv64) *out_simd_state_fnv64 = fnv_sL;
    if (out_scalar_state_fnv64) *out_scalar_state_fnv64 = fnv_cL;
    if (out_logits_fnv64) *out_logits_fnv64 = arkm_fnv64(lp_simd, sizeof(lp_simd));

    if (fnv_sL != fnv_cL || memcmp(lp_simd, lp_scal, sizeof(lp_simd)) != 0) {
        arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal);
        return -13;
    }

    /* Verify Batched `T=6` == `6` Sequential `step_token` calls + Savepoint/Rollback + `ArkUnit2x2` `/teach` & `/sleep` */
    arkond_mosaic_q18_state_op_us(eng_scal, 0);
    for (int t = 0; t < 6; ++t) {
        arkond_mosaic_q18_step_token(eng_scal, toks[t], tr_q18[t], rp_tok[t], rv_q18[t], 65536, 65536, 65536, (t == 5), 0, lp_seq, NULL);
    }
    uint64_t fnv_seq = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
    if (fnv_seq != fnv_sL || memcmp(lp_seq, lp_simd, sizeof(lp_simd)) != 0) {
        arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal);
        return -14;
    }

    /* `arkond v3.2` Exact Speculative State Transaction (`s_spec`), Batched `LM Head`, `verify_draft_k`, & LE `ARKUNIT02` Codec Tests! */
    {
        /* 1. `spec_save_exact -> mutate -> spec_abort_exact` restores state & next-step logits to 0 differing bits! */
        uint64_t pre_fnv = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
        int32_t lp_ref_next[512], lp_after_abort[512];
        if (arkond_mosaic_q18_spec_save_exact(eng_scal) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -18;
        }
        arkond_mosaic_q18_step_token(eng_scal, 55, 262144, 0, 0, 65536, 65536, 65536, 1, 0, lp_ref_next, NULL);
        uint64_t ref_after_fnv = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
        if (arkond_mosaic_q18_spec_abort_exact(eng_scal) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -18;
        }
        uint64_t restored_fnv = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
        if (restored_fnv != pre_fnv) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -18;
        }
        arkond_mosaic_q18_step_token(eng_scal, 77, 262144, 0, 0, 65536, 65536, 65536, 0, 0, NULL, NULL);
        (void)arkond_mosaic_q18_spec_abort_exact(eng_scal);
        arkond_mosaic_q18_step_token(eng_scal, 55, 262144, 0, 0, 65536, 65536, 65536, 1, 0, lp_after_abort, NULL);
        uint64_t after_abort_fnv = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
        if (after_abort_fnv != ref_after_fnv || memcmp(lp_ref_next, lp_after_abort, sizeof(lp_ref_next)) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -18;
        }
        /* Restore back to `S_0` (`pre_fnv`) for `verify_draft_k` parity tests */
        (void)arkond_mosaic_q18_spec_abort_exact(eng_scal);

        /* 2. Batched `LM Head` (`K=4`) == `4 x single-row LM Head` (`0` differing bits!) */
        int8_t eL_b[64 * 64], eR_b[64 * 64];
        int32_t sL_b[64], sR_b[64];
        int16_t xL_b[4 * 64], xR_b[4 * 64];
        int32_t oL_b[4 * 64], oR_b[4 * 64], oL_1[64], oR_1[64];
        uint64_t lseed = 0x51525354ULL;
        for (int i = 0; i < 64 * 64; ++i) {
            int32_t rvL = (int32_t)(arkm_splitmix64(&lseed) & 0xFFULL);
            int32_t rvR = (int32_t)(arkm_splitmix64(&lseed) & 0xFFULL);
            if (rvL > 250) rvL -= 251;
            if (rvR > 250) rvR -= 251;
            eL_b[i] = (int8_t)(rvL - 125);
            eR_b[i] = (int8_t)(rvR - 125);
        }
        for (int v = 0; v < 64; ++v) {
            sL_b[v] = 4096 + (int32_t)(arkm_splitmix64(&lseed) & 8191ULL);
            sR_b[v] = 4096 + (int32_t)(arkm_splitmix64(&lseed) & 8191ULL);
        }
        for (int i = 0; i < 4 * 64; ++i) {
            xL_b[i] = (int16_t)((int32_t)(arkm_splitmix64(&lseed) & 32767ULL) - 16383);
            xR_b[i] = (int16_t)((int32_t)(arkm_splitmix64(&lseed) & 32767ULL) - 16383);
        }
        ArkLmHeadBatchJobQ18 bjob;
        memset(&bjob, 0, sizeof(bjob));
        bjob.emb_L_i8 = eL_b; bjob.emb_R_i8 = eR_b; bjob.sc_L_q18 = sL_b; bjob.sc_R_q18 = sR_b;
        bjob.xL_i16_batch = xL_b; bjob.xR_i16_batch = xR_b;
        for (int k = 0; k < 4; ++k) { bjob.inv_xL_q18[k] = 16384 + k * 777; bjob.inv_xR_q18[k] = 18000 + k * 555; }
        bjob.K = 4; bjob.d_model = 64; bjob.vocab_size = 64;
        bjob.out_L_batch = oL_b; bjob.out_R_batch = oR_b;
        ArkWorkerScratchV3 dsc; memset(&dsc, 0, sizeof(dsc));
        arkm_lm_head_tile256_batch_worker_q18(&bjob, 0, &dsc);
        for (int k = 0; k < 4; ++k) {
            ArkLmHeadJobQ18 sjob = {
                eL_b, eR_b, sL_b, sR_b, xL_b + k * 64, xR_b + k * 64,
                NULL, NULL, NULL, NULL, 0,
                bjob.inv_xL_q18[k], bjob.inv_xR_q18[k], 64, 64, oL_1, oR_1,
                NULL, NULL, NULL, NULL
            };
            arkm_lm_head_tile256_worker_q18(&sjob, 0, &dsc);
            if (memcmp(oL_b + k * 64, oL_1, 64 * sizeof(int32_t)) != 0 ||
                memcmp(oR_b + k * 64, oR_1, 64 * sizeof(int32_t)) != 0) {
                arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -19;
            }
        }

        /* 3. `verify_draft_k` (`a=4/4`, `a=2/4`, `a=1/4`) matches sequential `step_token` to 0 differing bits! */
        int32_t true_seq[4] = { 55, 0, 0, 0 };
        int32_t true_lp_after[4][512];
        uint64_t true_fnv_after[4];
        int32_t cur_tok = 55;
        for (int k = 0; k < 4; ++k) {
            true_seq[k] = cur_tok;
            arkond_mosaic_q18_step_token(eng_scal, cur_tok, 262144, 0, 0, 65536, 65536, 65536, 1, 0, true_lp_after[k], NULL);
            true_fnv_after[k] = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
            int32_t best = 0;
            for (int v = 1; v < 512; ++v) if (true_lp_after[k][v] > true_lp_after[k][best]) best = v;
            cur_tok = best;
        }
        int32_t next_after_all = cur_tok;

        int32_t cases[3][4] = {
            { true_seq[0], true_seq[1], true_seq[2], true_seq[3] },
            { true_seq[0], true_seq[1], (true_seq[2] + 1) % 512, true_seq[3] },
            { true_seq[0], (true_seq[1] + 1) % 512, true_seq[2], true_seq[3] },
        };
        int32_t exp_acc[3] = { 4, 2, 1 };
        int32_t exp_nxt[3] = { next_after_all, true_seq[2], true_seq[1] };
        for (int ci = 0; ci < 3; ++ci) {
            (void)arkond_mosaic_q18_spec_abort_exact(eng_scal);
            int32_t got_acc = 0, got_nxt = -1, got_lp[512];
            int32_t vrc = arkond_mosaic_q18_verify_draft_k(
                eng_scal, cases[ci], 4, NULL, NULL, NULL, 65536, 65536, 65536, &got_acc, &got_nxt, got_lp);
            uint64_t got_fnv = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
            int32_t ei = exp_acc[ci] - 1;
            if (vrc != 0 || got_acc != exp_acc[ci] || got_nxt != exp_nxt[ci] ||
                got_fnv != true_fnv_after[ei] || memcmp(got_lp, true_lp_after[ei], sizeof(got_lp)) != 0) {
                arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -20;
            }
        }

        /* 4. LE `ARKUNIT02` export -> reset -> import roundtrip (`0`-bit sleep digest parity!) */
        size_t u_len = arkond_mosaic_q18_unit_export_le(eng_scal, NULL, 0);
        uint8_t* u_buf = (uint8_t*)malloc(u_len);
        if (!u_buf) { arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -21; }
        arkond_mosaic_q18_unit_teach(eng_scal, (const uint8_t*)"le_codec_k", 10, (const uint8_t*)"le_codec_v", 10, 0xCAFEBABEu);
        if (arkond_mosaic_q18_unit_export_le(eng_scal, u_buf, u_len) != u_len) {
            free(u_buf); arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -21;
        }
        int32_t qg1 = 0, qs1 = -1, qy1[8], qg2 = 0, qs2 = -1, qy2[8];
        int32_t qd1 = arkond_mosaic_q18_unit_query(eng_scal, (const uint8_t*)"le_codec_k", 10, &qg1, &qs1, qy1);
        hal_unit2x2_init(((ArkBilateralEngineQ18*)eng_scal)->unit_cart);
        int32_t irc = arkond_mosaic_q18_unit_import_le(eng_scal, u_buf, u_len);
        free(u_buf);
        int32_t qd2 = arkond_mosaic_q18_unit_query(eng_scal, (const uint8_t*)"le_codec_k", 10, &qg2, &qs2, qy2);
        if (irc != 0 || qd1 != qd2 || qg1 != qg2 || qs1 != qs2 || memcmp(qy1, qy2, sizeof(qy1)) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -21;
        }
    }

    /* Savepoint -> Speculative Step -> Orthogonal Anti-Scar Rollback */
    arkond_mosaic_q18_state_op_us(eng_simd, 3);
    arkond_mosaic_q18_step_token(eng_simd, 99, 0, 0, 0, 0, 131072, 131072, 0, 0, NULL, NULL);
    arkond_mosaic_q18_state_op_us(eng_simd, 4);

    /* Continual Memory `/teach` -> `/mem` -> `/sleep` */
    arkond_mosaic_q18_unit_teach(eng_simd, (const uint8_t*)"arkon_v3", 8, (const uint8_t*)"zero_float_q18", 14, 0x12345678u);
    int32_t gate_q18 = 0, slot_id = -1, yh8[8];
    arkond_mosaic_q18_unit_query(eng_simd, (const uint8_t*)"arkon_v3", 8, &gate_q18, &slot_id, yh8);
    int32_t sweeps = 0;
    uint64_t u_fnv = 0ULL;
    arkond_mosaic_q18_unit_sleep(eng_simd, &sweeps, &u_fnv);
    if (out_unit_sleep_fnv64) *out_unit_sleep_fnv64 = u_fnv;

    /* `arkond v3.14`: Verify `ARKPWR03` (AoSoA + `int16<<6` LoRA + coarse `int4` exact pruning) AND `Mode 1E` parity! */
    {
        char p3_path[512];
        snprintf(p3_path, sizeof(p3_path), "%s.v3p", tmp_arkpwr2_path);
        if (arkond_mosaic_q18_write_synthetic_arkpwr03(p3_path, 1, 20261229ULL) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -24;
        }
        int32_t e3a = 0, e3b = 0;
        void* e3_c4 = arkond_mosaic_q18_open_arkpwr02_mmap(p3_path, 4, &e3a);
        void* e3_sc = arkond_mosaic_q18_open_arkpwr02_mmap(p3_path, 1, &e3b);
        if (!e3_c4 || !e3_sc || !arkond_mosaic_q18_is_arkpwr03(e3_c4)) {
            arkond_mosaic_q18_destroy(e3_c4); arkond_mosaic_q18_destroy(e3_sc);
            remove(p3_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -24;
        }
        arkond_mosaic_q18_set_use_coarse4(e3_sc, 0);
        arkond_mosaic_q18_set_force_scalar(e3_sc, 1);
        int32_t lp3_c4[512], lp3_sc[512], lp3_1e[512];
        arkond_mosaic_q18_step_token(e3_c4, 17, 262144, 42, 262144, 262144, 0, 0, 1, 0, lp3_c4, NULL);
        arkond_mosaic_q18_step_token(e3_sc, 17, 262144, 42, 262144, 262144, 0, 0, 1, 0, lp3_sc, NULL);
        uint64_t f3_c4 = arkond_mosaic_q18_state_fnv64(e3_c4, 0) ^ arkond_mosaic_q18_state_fnv64(e3_c4, 1);
        uint64_t f3_sc = arkond_mosaic_q18_state_fnv64(e3_sc, 0) ^ arkond_mosaic_q18_state_fnv64(e3_sc, 1);
        if (f3_c4 != f3_sc) {
            arkond_mosaic_q18_destroy(e3_c4); arkond_mosaic_q18_destroy(e3_sc);
            remove(p3_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -25;
        }
        /* Pruned rows have guaranteed `hi_v < max_lo - 4638156`, so `argmax` MUST match exact `0` bits! */
        int32_t b3a = 0, b3b = 0;
        for (int v = 1; v < 512; ++v) { if (lp3_c4[v] > lp3_c4[b3a]) b3a = v; if (lp3_sc[v] > lp3_sc[b3b]) b3b = v; }
        if (b3a != b3b) {
            arkond_mosaic_q18_destroy(e3_c4); arkond_mosaic_q18_destroy(e3_sc);
            remove(p3_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -25;
        }
        /* Test `Mode 1E` `Lazy R Batch Catch-Up` + dynamic `cv_park` team switch (`4->2->4`):
         * `4T SIMD == 1T Scalar`, BOTH `L` and flushed `R` match `0` bits and `hR` actually updated! */
        arkond_mosaic_q18_set_use_coarse4(e3_c4, 0);
        arkond_mosaic_q18_state_op_us(e3_c4, 0);
        arkond_mosaic_q18_state_op_us(e3_sc, 0);
        uint64_t f3_r_zero = arkond_mosaic_q18_state_fnv64(e3_c4, 1);
        arkond_mosaic_q18_set_active_threads(e3_c4, 2, 2);
        arkond_mosaic_q18_set_early_exit(e3_c4, 1, -131072, 196608);
        arkond_mosaic_q18_set_early_exit(e3_sc, 1, -131072, 196608);
        arkond_mosaic_q18_step_token(e3_c4, 17, 262144, 42, 262144, 262144, 0, 0, 1, 0, lp3_1e, NULL);
        arkond_mosaic_q18_step_token(e3_sc, 17, 262144, 42, 262144, 262144, 0, 0, 1, 0, lp3_sc, NULL);
        arkond_mosaic_q18_set_active_threads(e3_c4, 4, 4);
        arkond_mosaic_q18_step_token(e3_c4, 23, 262144, 0, 0, 262144, 0, 0, 1, 0, lp3_1e, NULL);
        arkond_mosaic_q18_step_token(e3_sc, 23, 262144, 0, 0, 262144, 0, 0, 1, 0, lp3_sc, NULL);
        arkond_mosaic_q18_set_early_exit(e3_c4, 0, 0, 0);
        arkond_mosaic_q18_set_early_exit(e3_sc, 0, 0, 0);
        uint64_t f3_r_c4 = arkond_mosaic_q18_state_fnv64(e3_c4, 1);
        uint64_t f3_r_sc = arkond_mosaic_q18_state_fnv64(e3_sc, 1);
        if (memcmp(lp3_1e, lp3_sc, sizeof(lp3_1e)) != 0 ||
            arkond_mosaic_q18_state_fnv64(e3_c4, 0) != arkond_mosaic_q18_state_fnv64(e3_sc, 0) ||
            f3_r_c4 != f3_r_sc || f3_r_c4 == f3_r_zero) {
            arkond_mosaic_q18_destroy(e3_c4); arkond_mosaic_q18_destroy(e3_sc);
            remove(p3_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -26;
        }
        arkond_mosaic_q18_destroy(e3_c4);
        arkond_mosaic_q18_destroy(e3_sc);
        remove(p3_path);
    }

    /* `arkond v3.15`: Verify `ARKPWR03` (`ALPHA_I16 | LORA_I16SC`, flags=43) `4T SIMD == 1T Scalar` `0`-bit parity! */
    {
        char p35_path[512];
        snprintf(p35_path, sizeof(p35_path), "%s.v315", tmp_arkpwr2_path);
        if (arkond_mosaic_q18_write_synthetic_arkpwr03_v315(p35_path, 20261230ULL) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -27;
        }
        int32_t e5a = 0, e5b = 0;
        void* e5_si = arkond_mosaic_q18_open_arkpwr02_mmap(p35_path, 4, &e5a);
        void* e5_sc = arkond_mosaic_q18_open_arkpwr02_mmap(p35_path, 1, &e5b);
        if (!e5_si || !e5_sc || !arkond_mosaic_q18_is_arkpwr03(e5_si)) {
            arkond_mosaic_q18_destroy(e5_si); arkond_mosaic_q18_destroy(e5_sc);
            remove(p35_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -27;
        }
        arkond_mosaic_q18_set_force_scalar(e5_sc, 1);
        arkond_mosaic_q18_set_active_threads(e5_si, 2, 3);
        int32_t lp5_si[512], lp5_sc[512];
        arkond_mosaic_q18_step_token(e5_si, 19, 262144, 42, 196608, 262144, 0, 0, 1, 0, lp5_si, NULL);
        arkond_mosaic_q18_step_token(e5_sc, 19, 262144, 42, 196608, 262144, 0, 0, 1, 0, lp5_sc, NULL);
        arkond_mosaic_q18_step_token(e5_si, 23, 262144, 0, 0, 65536, 131072, 131072, 1, 0, lp5_si, NULL);
        arkond_mosaic_q18_step_token(e5_sc, 23, 262144, 0, 0, 65536, 131072, 131072, 1, 0, lp5_sc, NULL);
        uint64_t f5_si = arkond_mosaic_q18_state_fnv64(e5_si, 0) ^ arkond_mosaic_q18_state_fnv64(e5_si, 1);
        uint64_t f5_sc = arkond_mosaic_q18_state_fnv64(e5_sc, 0) ^ arkond_mosaic_q18_state_fnv64(e5_sc, 1);
        if (f5_si != f5_sc || memcmp(lp5_si, lp5_sc, sizeof(lp5_si)) != 0) {
            arkond_mosaic_q18_destroy(e5_si); arkond_mosaic_q18_destroy(e5_sc);
            remove(p35_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -27;
        }
        arkond_mosaic_q18_destroy(e5_si);
        arkond_mosaic_q18_destroy(e5_sc);
        remove(p35_path);
    }

    /* `arkond v3.19`: Verify `wide256` (`128 B/u`, `0-MUL`) + `arkm_pool_run_static` `0`-bit parity vs `c32` scalar! */
    {
        enum { W_DI = 128, W_DO = 512, W_GL = 64, W_NG = 2, W_NT32 = 16, W_NT256 = 2, W_T = 6 };
        size_t w32_sz = (size_t)W_NT32 * W_NG * W_GL * 16u;
        size_t a16_sz = (size_t)W_NT32 * W_NG * 32u * sizeof(int16_t);
        size_t sh_sz  = (size_t)W_NT32 * W_NG;
        size_t w_blk_stride = arkm_wide256_blk_stride_v(W_GL, 1);
        uint8_t* w32_raw = (uint8_t*)arkm_alloc_aligned(w32_sz, 64u);
        int16_t* a16_raw = (int16_t*)arkm_alloc_aligned(a16_sz, 64u);
        uint8_t* sh_c32  = (uint8_t*)arkm_alloc_aligned(sh_sz, 64u);
        uint8_t* c32_buf = (uint8_t*)arkm_alloc_aligned((size_t)W_NT32 * W_NG * arkm_aosoa_blk_stride_v(W_GL, 1), 64u);
        uint8_t* w256_buf = (uint8_t*)arkm_alloc_aligned((size_t)W_NT256 * W_NG * w_blk_stride, 128u);
        uint8_t* sh_w256 = (uint8_t*)arkm_alloc_aligned(sh_sz, 64u);
        if (!w32_raw || !a16_raw || !sh_c32 || !c32_buf || !w256_buf || !sh_w256) {
            arkm_free_aligned(w32_raw); arkm_free_aligned(a16_raw); arkm_free_aligned(sh_c32);
            arkm_free_aligned(c32_buf); arkm_free_aligned(w256_buf); arkm_free_aligned(sh_w256);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -28;
        }
        uint64_t ws_seed = 0x2560C18ULL;
        for (size_t ti = 0; ti < W_NT32; ++ti) {
            for (size_t b = 0; b < W_NG; ++b) {
                size_t gb = ti * W_NG + b;
                sh_c32[gb] = (uint8_t)(arkm_splitmix64(&ws_seed) % 5ULL);
                uint32_t* wp = (uint32_t*)(void*)(w32_raw + gb * W_GL * 16u);
                for (size_t k = 0; k < W_GL * 4u; ++k) {
                    uint64_t r = arkm_splitmix64(&ws_seed);
                    uint32_t pk = 0u;
                    for (int s = 0; s < 8; ++s) pk |= ((uint32_t)ARKM_CODE9_TO_NIB[(r >> (s * 4)) % 9ULL] << (s * 4));
                    wp[k] = pk;
                }
                for (size_t c = 0; c < 32u; ++c) {
                    a16_raw[gb * 32u + c] = (int16_t)((int32_t)(arkm_splitmix64(&ws_seed) % 24000ULL) - 12000);
                }
                uint8_t* cblk = c32_buf + gb * arkm_aosoa_blk_stride_v(W_GL, 1);
                memcpy(cblk, w32_raw + gb * W_GL * 16u, W_GL * 16u);
                memcpy(cblk + arkm_aosoa_al_off(W_GL), a16_raw + gb * 32u, 64u);
            }
        }
        for (size_t t256 = 0; t256 < W_NT256; ++t256) {
            for (size_t b = 0; b < W_NG; ++b) {
                uint8_t* wblk = w256_buf + (t256 * W_NG + b) * w_blk_stride;
                memset(wblk, 0, w_blk_stride);
                for (size_t tk = 0; tk < 8; ++tk) {
                    size_t gb = (t256 * 8u + tk) * W_NG + b;
                    sh_w256[(t256 * W_NG + b) * 8u + tk] = sh_c32[gb];
                    for (size_t u = 0; u < W_GL; ++u) {
                        memcpy(wblk + u * 128u + tk * 16u, w32_raw + gb * W_GL * 16u + u * 16u, 16u);
                    }
                    memcpy(wblk + arkm_wide256_al_off(W_GL) + tk * 64u, a16_raw + gb * 32u, 64u);
                }
            }
        }
        ArkPowerMatQ18 m_c32, m_w256;
        memset(&m_c32, 0, sizeof(m_c32));
        memset(&m_w256, 0, sizeof(m_w256));
        m_c32.d_in = W_DI; m_c32.d_out = W_DO; m_c32.d_out_pad32 = W_DO; m_c32.n_tiles32 = W_NT32;
        m_c32.group_len = W_GL; m_c32.n_groups = W_NG; m_c32.is_mmap_view = 1; m_c32.is_aosoa = 1;
        m_c32.alpha_is_i16 = 1; m_c32.is_wide256 = 0; m_c32.alpha_sh = sh_c32; m_c32.w_tiles = (uint32_t*)(void*)c32_buf;
        m_w256 = m_c32; m_w256.is_wide256 = 1; m_w256.alpha_sh = sh_w256; m_w256.w_tiles = (uint32_t*)(void*)w256_buf;

        int32_t x_w[W_T * W_DI], y_ref[W_T * W_DO], y_got[W_T * W_DO], psh_w[W_T] = {0};
        for (int t = 0; t < W_T; ++t) {
            for (int i = 0; i < W_DI; ++i) {
                if (t == 0) x_w[t * W_DI + i] = ((i & 7) == 0) ? 0 : ((i * 5381) - 300000);         /* sparse */
                else if (t == 1) x_w[t * W_DI + i] = (i % 10 == 3) ? (i * 9001 - 200000) : 0;      /* ~90% zero */
                else if (t == 2) x_w[t * W_DI + i] = (i == 17) ? 123456 : 0;                       /* na=1 odd */
                else if (t == 3) x_w[t * W_DI + i] = 0;                                            /* na=0 */
                else if (t == 4) x_w[t * W_DI + i] = (i & 1) ? (100000 + i * 77) : (-100000 - i);  /* na=64 dense */
                else x_w[t * W_DI + i] = (i == 0) ? (-2147483647 - 1) : ((i == 1) ? 8388608 : 7);  /* !bias3_ok extreme */
            }
        }
#if ARKM_HAS_NEON || ARKM_HAS_AVX2
        ArkTblGroupBias3_48 tg_w[W_NG * W_T];
        for (int b = 0; b < W_NG; ++b) {
            for (int t = 0; t < W_T; ++t) {
#if ARKM_HAS_NEON
                arkm_build_tbl_bias3_neon48(x_w + t * W_DI + b * W_GL, W_GL, 1, &tg_w[b * W_T + t]);
#else
                arkm_build_tbl_bias3_avx2_48(x_w + t * W_DI + b * W_GL, W_GL, 1, &tg_w[b * W_T + t]);
#endif
            }
        }
        const void* tg_ptr_w = tg_w;
#else
        const void* tg_ptr_w = NULL;
#endif
        ArkMultiGemmQ18Job jb_r, jb_g;
        memset(&jb_r, 0, sizeof(jb_r)); memset(&jb_g, 0, sizeof(jb_g));
        for (int mi = 0; mi < ARKM_BUNDLE_MAX_MATS; ++mi) {
            jb_r.base_rshift_m[mi] = (-2147483647 - 1); jb_g.base_rshift_m[mi] = (-2147483647 - 1);
            jb_r.use_zero_skip_m[mi] = -1; jb_g.use_zero_skip_m[mi] = -1;
        }
        jb_r.mats[0] = &m_c32; jb_r.x_i32[0] = x_w; jb_r.presh[0] = psh_w; jb_r.y_q18[0] = y_ref;
        jb_r.tile_prefix[0] = 0; jb_r.tile_prefix[1] = W_NT32; jb_r.n_mats = 1; jb_r.T = W_T;
        jb_r.base_rshift = 16; jb_r.use_zero_skip = 1; jb_r.force_scalar = 1;
        jb_g.mats[0] = &m_w256; jb_g.x_i32[0] = x_w; jb_g.presh[0] = psh_w; jb_g.tbl_groups[0] = tg_ptr_w; jb_g.y_q18[0] = y_got;
        jb_g.tile_prefix[0] = 0; jb_g.tile_prefix[1] = W_NT256 * 2; jb_g.n_mats = 1; jb_g.T = W_T;
        jb_g.base_rshift = 16; jb_g.use_zero_skip = 1; jb_g.force_scalar = 0;
        memset(y_ref, 0, sizeof(y_ref)); memset(y_got, 0, sizeof(y_got));
        arkm_pool_run_static(((ArkBilateralEngineQ18*)eng_scal)->pool, W_NT32, arkm_multi_gemm_q18_worker, &jb_r);
        arkm_pool_run_grain(((ArkBilateralEngineQ18*)eng_simd)->pool, W_NT256 * 2, 1, arkm_multi_gemm_q18_worker, &jb_g);
        int w256_bad = (memcmp(y_ref, y_got, sizeof(y_ref)) != 0);
        if (!w256_bad) {
            jb_r.T = 1; jb_g.T = 1;
            jb_r.x_i32[0] = x_w + 4 * W_DI; jb_g.x_i32[0] = x_w + 4 * W_DI;
#if ARKM_HAS_NEON || ARKM_HAS_AVX2
            ArkTblGroupBias3_48 tg1[W_NG];
            for (int b = 0; b < W_NG; ++b) {
#if ARKM_HAS_NEON
                arkm_build_tbl_bias3_neon48(x_w + 4 * W_DI + b * W_GL, W_GL, 1, &tg1[b]);
#else
                arkm_build_tbl_bias3_avx2_48(x_w + 4 * W_DI + b * W_GL, W_GL, 1, &tg1[b]);
#endif
            }
            jb_g.tbl_groups[0] = tg1;
#endif
            memset(y_ref, 0, (size_t)W_DO * 4u); memset(y_got, 0, (size_t)W_DO * 4u);
            arkm_pool_run_static(((ArkBilateralEngineQ18*)eng_scal)->pool, W_NT32, arkm_multi_gemm_q18_worker, &jb_r);
            arkm_pool_run_grain(((ArkBilateralEngineQ18*)eng_simd)->pool, W_NT256 * 2, 1, arkm_multi_gemm_q18_worker, &jb_g);
            w256_bad = (memcmp(y_ref, y_got, (size_t)W_DO * 4u) != 0);
        }
        arkm_free_aligned(w32_raw); arkm_free_aligned(a16_raw); arkm_free_aligned(sh_c32);
        arkm_free_aligned(c32_buf); arkm_free_aligned(w256_buf); arkm_free_aligned(sh_w256);
        if (w256_bad) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -28;
        }
    }

    /* `arkond v3.20` (`#B`): Verify `s_work int16 + per-row shift` `4T SIMD == 1T Scalar` `0`-bit parity + `spec_save/abort`! */
    {
        arkond_mosaic_q18_state_op_us(eng_simd, 0);
        arkond_mosaic_q18_state_op_us(eng_scal, 0);
        if (arkond_mosaic_q18_set_swork_i16(eng_simd, 1) != 0 || arkond_mosaic_q18_set_swork_i16(eng_scal, 1) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -29;
        }
        int32_t toks_b[4] = { 17, 29, 43, 61 }, orig_b[4] = { 262144, 196608, 262144, 131072 }, rp_b[4] = {0}, rv_b[4] = {0};
        int32_t lp_bs[512], lp_bc[512], lp_ba[512];
        arkond_mosaic_q18_prefill_tokens(eng_simd, toks_b, orig_b, rp_b, rv_b, 3, 262144, 0, 0, 0, NULL, 0, 0, NULL, NULL, NULL);
        arkond_mosaic_q18_prefill_tokens(eng_scal, toks_b, orig_b, rp_b, rv_b, 3, 262144, 0, 0, 0, NULL, 0, 0, NULL, NULL, NULL);
        arkond_mosaic_q18_step_token(eng_simd, toks_b[3], orig_b[3], 0, 0, 262144, 0, 0, 1, 0, lp_bs, NULL);
        arkond_mosaic_q18_step_token(eng_scal, toks_b[3], orig_b[3], 0, 0, 262144, 0, 0, 1, 0, lp_bc, NULL);
        uint64_t fb_s = arkond_mosaic_q18_state_fnv64(eng_simd, 0) ^ arkond_mosaic_q18_state_fnv64(eng_simd, 1);
        uint64_t fb_c = arkond_mosaic_q18_state_fnv64(eng_scal, 0) ^ arkond_mosaic_q18_state_fnv64(eng_scal, 1);
        arkond_mosaic_q18_spec_save_exact(eng_simd);
        arkond_mosaic_q18_step_token(eng_simd, 55, 262144, 0, 0, 262144, 0, 0, 1, 0, lp_ba, NULL);
        arkond_mosaic_q18_spec_abort_exact(eng_simd);
        uint64_t fb_ab = arkond_mosaic_q18_state_fnv64(eng_simd, 0) ^ arkond_mosaic_q18_state_fnv64(eng_simd, 1);
        arkond_mosaic_q18_set_swork_i16(eng_simd, 0);
        arkond_mosaic_q18_set_swork_i16(eng_scal, 0);
        if (fb_s != fb_c || fb_ab != fb_s || memcmp(lp_bs, lp_bc, sizeof(lp_bs)) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -29;
        }
    }

    /* `arkond v3.21` (`#C`): Verify `dense64_t2_neon` + `Zero-Replay verify_draft_k` (`4T SIMD`, BOTH `int32` & `s_work_i16`)! */
    {
#if ARKM_HAS_NEON || ARKM_HAS_AVX2
        int32_t x0_d[64], x1_d[64], o0_t1[32], o1_t1[32], o0_t2[32], o1_t2[32], o0_sc[32], o1_sc[32];
        uint32_t w_d[64 * 4];
        uint8_t w_wide[64 * 128];
        uint64_t ds = 0xD6472026ULL;
        for (int i = 0; i < 64; ++i) {
            x0_d[i] = (int32_t)(arkm_splitmix64(&ds) % 4000000ULL) - 2000000;
            if (x0_d[i] == 0) x0_d[i] = 17;
            x1_d[i] = (int32_t)(arkm_splitmix64(&ds) % 4000000ULL) - 2000000;
            if (x1_d[i] == 0) x1_d[i] = -23;
            for (int l = 0; l < 4; ++l) {
                uint64_t r = arkm_splitmix64(&ds);
                uint32_t pk = 0u;
                for (int s = 0; s < 8; ++s) pk |= ((uint32_t)ARKM_CODE9_TO_NIB[(r >> (s * 4)) % 9ULL] << (s * 4));
                w_d[i * 4 + l] = pk;
            }
            for (int tk = 0; tk < 8; ++tk) {
                for (int l = 0; l < 4; ++l) {
                    uint64_t r = arkm_splitmix64(&ds);
                    uint32_t pk = 0u;
                    for (int s = 0; s < 8; ++s) pk |= ((uint32_t)ARKM_CODE9_TO_NIB[(r >> (s * 4)) % 9ULL] << (s * 4));
                    memcpy(w_wide + (size_t)i * 128u + (size_t)tk * 16u + (size_t)l * 4u, &pk, 4u);
                }
            }
        }
        ArkTblGroupBias3_48 g0_d, g1_d;
        int32_t w0_t1[128], w1_t1[128], w0_t2[128], w1_t2[128];
#if ARKM_HAS_NEON
        arkm_build_tbl_bias3_neon48(x0_d, 64, 1, &g0_d);
        arkm_build_tbl_bias3_neon48(x1_d, 64, 1, &g1_d);
        arkm_tile32_tbl3_bias_dense64_neon(&g0_d, (const uint8_t*)w_d, o0_t1);
        arkm_tile32_tbl3_bias_dense64_neon(&g1_d, (const uint8_t*)w_d, o1_t1);
        arkm_tile32_tbl3_bias_dense64_t2_neon(&g0_d, &g1_d, (const uint8_t*)w_d, o0_t2, o1_t2);
        arkm_tile256_wide_tbl3_bias_neon(&g0_d, w_wide, 1, w0_t1);
        arkm_tile256_wide_tbl3_bias_neon(&g1_d, w_wide, 1, w1_t1);
        arkm_tile256_wide_tbl3_bias_dense64_t2_neon(&g0_d, &g1_d, w_wide, 1, w0_t2, w1_t2);
#else
        arkm_build_tbl_bias3_avx2_48(x0_d, 64, 1, &g0_d);
        arkm_build_tbl_bias3_avx2_48(x1_d, 64, 1, &g1_d);
        arkm_tile32_tbl3_bias_avx2(&g0_d, w_d, o0_t1);
        arkm_tile32_tbl3_bias_avx2(&g1_d, w_d, o1_t1);
        arkm_tile32_tbl3_bias_dense64_t2_avx2(&g0_d, &g1_d, (const uint8_t*)w_d, o0_t2, o1_t2);
        arkm_tile256_wide_tbl3_bias_avx2(&g0_d, w_wide, 1, w0_t1);
        arkm_tile256_wide_tbl3_bias_avx2(&g1_d, w_wide, 1, w1_t1);
        arkm_tile256_wide_tbl3_bias_dense64_t2_avx2(&g0_d, &g1_d, w_wide, 1, w0_t2, w1_t2);
#endif
        arkon_q18_power_tile32_dot64_scalar(x0_d, w_d, 64, 1, o0_sc);
        arkon_q18_power_tile32_dot64_scalar(x1_d, w_d, 64, 1, o1_sc);
        if (!g0_d.bias3_ok || !g1_d.bias3_ok || g0_d.n_act != 64 || g1_d.n_act != 64 ||
            memcmp(o0_t2, o0_t1, sizeof(o0_t1)) != 0 || memcmp(o1_t2, o1_t1, sizeof(o1_t1)) != 0 ||
            memcmp(o0_t2, o0_sc, sizeof(o0_sc)) != 0 || memcmp(o1_t2, o1_sc, sizeof(o1_sc)) != 0 ||
            memcmp(w0_t2, w0_t1, sizeof(w0_t1)) != 0 || memcmp(w1_t2, w1_t1, sizeof(w1_t1)) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -30;
        }
#endif
        for (int sw_mode = 0; sw_mode <= 1; ++sw_mode) {
            arkond_mosaic_q18_state_op_us(eng_simd, 0);
            arkond_mosaic_q18_set_swork_i16(eng_simd, sw_mode);
            arkond_mosaic_q18_step_token(eng_simd, 13, 262144, 0, 0, 65536, 65536, 65536, 0, 0, NULL, NULL);
            arkond_mosaic_q18_spec_save_exact(eng_simd);
            int32_t seq_c[4] = { 31, 0, 0, 0 }, lp_c[4][512];
            uint64_t fnv_c[4];
            int32_t cur = 31;
            for (int k = 0; k < 4; ++k) {
                seq_c[k] = cur;
                arkond_mosaic_q18_step_token(eng_simd, cur, 262144, 0, 0, 65536, 65536, 65536, 1, 0, lp_c[k], NULL);
                fnv_c[k] = arkond_mosaic_q18_state_fnv64(eng_simd, 0) ^ arkond_mosaic_q18_state_fnv64(eng_simd, 1);
                int32_t best = 0;
                for (int v = 1; v < 512; ++v) if (lp_c[k][v] > lp_c[k][best]) best = v;
                cur = best;
            }
            int32_t nxt_all = cur;
            int32_t drf[3][4] = {
                { seq_c[0], seq_c[1], seq_c[2], seq_c[3] },
                { seq_c[0], seq_c[1], (seq_c[2] + 1) % 512, seq_c[3] },
                { seq_c[0], (seq_c[1] + 1) % 512, seq_c[2], seq_c[3] },
            };
            int32_t ea[3] = { 4, 2, 1 };
            int32_t en[3] = { nxt_all, seq_c[2], seq_c[1] };
            for (int ci = 0; ci < 3; ++ci) {
                arkond_mosaic_q18_spec_abort_exact(eng_simd);
                int32_t ga = 0, gn = -1, glp[512];
                int32_t vrc = arkond_mosaic_q18_verify_draft_k(
                    eng_simd, drf[ci], 4, NULL, NULL, NULL, 65536, 65536, 65536, &ga, &gn, glp);
                uint64_t gf = arkond_mosaic_q18_state_fnv64(eng_simd, 0) ^ arkond_mosaic_q18_state_fnv64(eng_simd, 1);
                int ei = ea[ci] - 1;
                if (vrc != 0 || ga != ea[ci] || gn != en[ci] || gf != fnv_c[ei] || memcmp(glp, lp_c[ei], sizeof(glp)) != 0) {
                    arkond_mosaic_q18_set_swork_i16(eng_simd, 0);
                    arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -30;
                }
            }
            arkond_mosaic_q18_set_swork_i16(eng_simd, 0);
        }
    }

    /* `arkond v3.22` (`Gen-3` Directed-Causal): Verify `gamma_r2l == 0` zero-cost Callosum skip +
     * `8`-way single-hemi `T==1` `LoRA` split (`8T SIMD == 1T Scalar`) + `ARKM_MAX_RPEND = 32` (`> 16` hits) +
     * Dual-Criterion `Mode 1E == Mode 1` EXACT `0`-bit `s_work` (`hL` AND `hR`) & bilateral readout parity (`i32` & `i16`)! */
    {
        char p322_path[512];
        snprintf(p322_path, sizeof(p322_path), "%s.v322", tmp_arkpwr2_path);
        if (arkond_mosaic_q18_write_synthetic_arkpwr03_v315(p322_path, 20261231ULL) != 0) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -31;
        }
        int32_t e8a = 0, e8b = 0, e8c = 0;
        void* e8_1e = arkond_mosaic_q18_open_arkpwr02_mmap(p322_path, 8, &e8a);
        void* e8_m1 = arkond_mosaic_q18_open_arkpwr02_mmap(p322_path, 8, &e8b);
        void* e8_sc = arkond_mosaic_q18_open_arkpwr02_mmap(p322_path, 1, &e8c);
        if (!e8_1e || !e8_m1 || !e8_sc) {
            arkond_mosaic_q18_destroy(e8_1e); arkond_mosaic_q18_destroy(e8_m1); arkond_mosaic_q18_destroy(e8_sc);
            remove(p322_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -31;
        }
        arkond_mosaic_q18_set_force_scalar(e8_sc, 1);
        arkond_mosaic_q18_set_active_threads(e8_1e, 8, 8);
        arkond_mosaic_q18_set_active_threads(e8_m1, 8, 8);
        for (int s = 0; s < 4; ++s) {
            ((ArkBilateralEngineQ18*)e8_1e)->gamma_r2l_q18[s] = 0;
            ((ArkBilateralEngineQ18*)e8_m1)->gamma_r2l_q18[s] = 0;
            ((ArkBilateralEngineQ18*)e8_sc)->gamma_r2l_q18[s] = 0;
        }
        if (!arkond_mosaic_q18_is_causal_r2l_zero(e8_1e) || arkond_mosaic_q18_is_causal_r2l_zero(eng_simd)) {
            arkond_mosaic_q18_destroy(e8_1e); arkond_mosaic_q18_destroy(e8_m1); arkond_mosaic_q18_destroy(e8_sc);
            remove(p322_path);
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -31;
        }
        int bad31 = 0;
        for (int sw_m = 0; sw_m <= 1 && !bad31; ++sw_m) {
            arkond_mosaic_q18_state_op_us(e8_1e, 0);
            arkond_mosaic_q18_state_op_us(e8_m1, 0);
            arkond_mosaic_q18_state_op_us(e8_sc, 0);
            arkond_mosaic_q18_set_swork_i16(e8_1e, sw_m);
            arkond_mosaic_q18_set_swork_i16(e8_m1, sw_m);
            arkond_mosaic_q18_set_swork_i16(e8_sc, sw_m);
            arkond_mosaic_q18_set_early_exit(e8_1e, 1, -2097152, 196608);
            arkond_mosaic_q18_set_early_exit(e8_sc, 1, -2097152, 196608);
            /* Steps 0..17 (`18 > 16` consecutive margin hits -> exercises `ARKM_MAX_RPEND = 32`!), step 18 miss -> bilateral readout, step 19 hit -> final flush */
            arkond_mosaic_q18_set_early_exit_margin(e8_1e, -5242880, 1);
            arkond_mosaic_q18_set_early_exit_margin(e8_sc, -5242880, 1);
            int32_t lp_1e[512], lp_m1[512], lp_sc[512];
            for (int t = 0; t < 20; ++t) {
                int32_t tid = 11 + t * 7;
                int32_t orig = (t < 8) ? 262144 : 0;
                if (t == 18) {
                    /* Force miss on step 18 to verify 19-token Lazy-R catch-up + bilateral readout `lp[0..512]` 0-bit parity! */
                    arkond_mosaic_q18_set_early_exit_margin(e8_1e, 0, 0);
                    arkond_mosaic_q18_set_early_exit_margin(e8_sc, 0, 0);
                } else if (t == 19) {
                    arkond_mosaic_q18_set_early_exit_margin(e8_1e, -5242880, 1);
                    arkond_mosaic_q18_set_early_exit_margin(e8_sc, -5242880, 1);
                }
                arkond_mosaic_q18_step_token(e8_1e, tid, orig, 0, 0, 262144, 0, 0, 1, 0, lp_1e, NULL);
                arkond_mosaic_q18_step_token(e8_m1, tid, orig, 0, 0, 262144, 0, 0, 1, 0, lp_m1, NULL);
                arkond_mosaic_q18_step_token(e8_sc, tid, orig, 0, 0, 262144, 0, 0, 1, 0, lp_sc, NULL);
                if (t == 18 && (memcmp(lp_1e, lp_m1, sizeof(lp_m1)) != 0 || memcmp(lp_1e, lp_sc, sizeof(lp_sc)) != 0)) {
                    bad31 = 1;
                    break;
                }
                if (memcmp(lp_1e, lp_sc, sizeof(lp_sc)) != 0) {
                    bad31 = 1;
                    break;
                }
            }
            uint64_t ee_h = 0, ee_t = 0;
            arkond_mosaic_q18_get_early_exit_stats(e8_1e, &ee_h, &ee_t);
            arkond_mosaic_q18_set_early_exit(e8_1e, 0, 0, 0);
            arkond_mosaic_q18_set_early_exit(e8_sc, 0, 0, 0);
            if (ee_t != 20ULL || ee_h < 18ULL) bad31 = 1;
            /* Verify True Deferred `Lazy R`: `set_early_exit(0)` leaves trailing hit (`t == 19`) buffered in `r_pend`
             * (`r_pend_n == 1`), `state_fnv64_noflush(1)` does NOT trigger flush, and `state_fnv64(1)` catches up to `0` bits! */
            if (arkond_mosaic_q18_get_pending_r_count(e8_1e) != 1) bad31 = 1;
            (void)arkond_mosaic_q18_state_fnv64_noflush(e8_1e, 1);
            if (arkond_mosaic_q18_get_pending_r_count(e8_1e) != 1) bad31 = 1;
            if (arkond_mosaic_q18_state_fnv64(e8_1e, 0) != arkond_mosaic_q18_state_fnv64(e8_m1, 0) ||
                arkond_mosaic_q18_state_fnv64(e8_1e, 1) != arkond_mosaic_q18_state_fnv64(e8_m1, 1) ||
                arkond_mosaic_q18_state_fnv64(e8_1e, 0) != arkond_mosaic_q18_state_fnv64(e8_sc, 0) ||
                arkond_mosaic_q18_state_fnv64(e8_1e, 1) != arkond_mosaic_q18_state_fnv64(e8_sc, 1) ||
                arkond_mosaic_q18_get_pending_r_count(e8_1e) != 0) {
                bad31 = 1;
            }
            /* `arkond v3.23` (`-32` check): Verify `hL`-only batched `chunk_begin_ex(..., allow_l_only=1)` + `pad_slot_op_us`
             * across `40 > 32` tokens (`ARKM_MAX_RPEND = 512`) matches bilateral `Mode 1` & `1T Scalar` to `0` differing bits! */
            arkond_mosaic_q18_state_op_us(e8_1e, 0);
            arkond_mosaic_q18_state_op_us(e8_m1, 0);
            int32_t pf6[6] = { 10, 10, 10, 10, 21, 37 };
            int32_t tr6[6] = { 262144, 262144, 262144, 262144, 0, 0 };
            int32_t rp6[6] = { 0, 0, 0, 0, 0, 0 };
            int32_t rv6[6] = { 0, 0, 0, 0, 0, 0 };
            /* Prefix 4 pad tokens bilateral -> save into multi-tier slot 2 */
            arkond_mosaic_q18_prefill_tokens(e8_1e, pf6, tr6, rp6, rv6, 4, 262144, 0, 0, 0, NULL, 0, 0, NULL, NULL, NULL);
            if (arkond_mosaic_q18_pad_slot_op_us(e8_1e, 2, 1) < 0) { bad31 = 1; break; }
            arkond_mosaic_q18_state_op_us(e8_1e, 0);
            if (arkond_mosaic_q18_pad_slot_op_us(e8_1e, 2, 0) < 0) { bad31 = 1; break; }
            /* Enable `Mode 1E` BEFORE tail chunk `pf6[4..6]` -> exercises `chunk_begin_ex(..., allow_l_only=1)`! */
            arkond_mosaic_q18_set_early_exit(e8_1e, 1, -2097152, 196608);
            arkond_mosaic_q18_set_early_exit_margin(e8_1e, -5242880, 1);
            if (arkond_mosaic_q18_chunk_begin_ex(e8_1e, pf6 + 4, tr6 + 4, rp6 + 4, rv6 + 4, 262144, 0, 0, 2, 1) != 0) { bad31 = 1; break; }
            for (int li = 0; li < 2; ++li) {
                arkond_mosaic_q18_chunk_exec_bilateral_layer(e8_1e, li, 2, tr6 + 4, rp6 + 4, rv6 + 4, 262144, 0, 0);
                int as = arkond_mosaic_q18_anchor_slot_for_layer(e8_1e, li);
                if (as >= 0) arkond_mosaic_q18_chunk_exec_callosum(e8_1e, as, 2);
            }
            arkond_mosaic_q18_chunk_readout_last(e8_1e, 2, 0, 0, 0, lp_1e, NULL);
            arkond_mosaic_q18_chunk_end(e8_1e);
            arkond_mosaic_q18_prefill_tokens(e8_m1, pf6, tr6, rp6, rv6, 6, 262144, 0, 0, 1, NULL, 0, 0, lp_m1, NULL, NULL);
            /* Step 36 more tokens (`2 + 36 = 38 > 32`, zero mid-stream flushes!) */
            for (int t = 0; t < 36; ++t) {
                int32_t tid2 = 15 + t * 5;
                arkond_mosaic_q18_step_token(e8_1e, tid2, 0, 0, 0, 262144, 0, 0, 1, 0, lp_1e, NULL);
                arkond_mosaic_q18_step_token(e8_m1, tid2, 0, 0, 0, 262144, 0, 0, 1, 0, lp_m1, NULL);
            }
            arkond_mosaic_q18_set_early_exit(e8_1e, 0, 0, 0);
            if (arkond_mosaic_q18_get_pending_r_count(e8_1e) != 38) bad31 = 1;
            arkond_mosaic_q18_flush_pending_r(e8_1e);
            if (arkond_mosaic_q18_get_pending_r_count(e8_1e) != 0 ||
                arkond_mosaic_q18_state_fnv64_noflush(e8_1e, 0) != arkond_mosaic_q18_state_fnv64(e8_m1, 0) ||
                arkond_mosaic_q18_state_fnv64_noflush(e8_1e, 1) != arkond_mosaic_q18_state_fnv64(e8_m1, 1)) {
                bad31 = 1;
            }

            /* `arkond v3.24` (`-33` check): Verify Zero-Alloc `spec_slab` + `hL`-only `verify_draft_k` on `Gen-3 Mode 1E`
             * (`a = 4, 2, 1`, pre-existing `r_pend_n == 3 > 0`, AND forced Dual-Criterion miss fallback) matches
             * sequential `Mode 1E` `step_token` & bilateral `Mode 1` to `0` differing bits in BOTH `int32` & `s_work_i16`! */
            for (int miss_case = 0; miss_case <= 1 && !bad31; ++miss_case) {
                for (int ci = 0; ci < 3 && !bad31; ++ci) {
                    arkond_mosaic_q18_state_op_us(e8_1e, 0);
                    arkond_mosaic_q18_state_op_us(e8_m1, 0);
                    arkond_mosaic_q18_set_early_exit(e8_1e, 1, -2097152, 196608);
                    arkond_mosaic_q18_set_early_exit_margin(e8_1e, miss_case ? 0 : -5242880, miss_case ? 0 : 1);
                    /* Seed 3 prior `Mode 1E` steps so `r_pend_n == 3` on hit-mode before `verify_draft_k`! */
                    for (int p_i = 0; p_i < 3; ++p_i) {
                        int32_t ptid = 19 + p_i * 11;
                        arkond_mosaic_q18_step_token(e8_1e, ptid, 262144, 0, 0, 262144, 0, 0, 1, 0, lp_1e, NULL);
                        arkond_mosaic_q18_step_token(e8_m1, ptid, 262144, 0, 0, 262144, 0, 0, 1, 0, lp_m1, NULL);
                    }
                    if (!miss_case && arkond_mosaic_q18_get_pending_r_count(e8_1e) != 3) { bad31 = 1; break; }
                    /* Reference sequential greedy `Mode 1E` tokens on `e8_m1` (`gamma_r2l == 0` -> exact greedy oracle) */
                    int32_t seq4[4] = { 41, 0, 0, 0 };
                    int32_t nxt4[4] = { 0, 0, 0, 0 };
                    /* Snapshot `e8_m1` before the 4 steps so we can compare exact `accepted` step state too */
                    arkond_mosaic_q18_spec_save_exact(e8_m1);
                    int32_t cur_t = 41;
                    for (int k = 0; k < 4; ++k) {
                        seq4[k] = cur_t;
                        arkond_mosaic_q18_step_token(e8_m1, cur_t, 0, 0, 0, 262144, 0, 0, 1, 0, lp_m1, NULL);
                        int32_t b_id = 0;
                        for (int v = 1; v < 512; ++v) if (lp_m1[v] > lp_m1[b_id]) b_id = v;
                        nxt4[k] = b_id;
                        cur_t = b_id;
                    }
                    int32_t draft4[4] = { seq4[0], seq4[1], seq4[2], seq4[3] };
                    int32_t exp_acc = 4;
                    if (miss_case) {
                        /* On Dual-Criterion miss at `k = 0`, `verify_draft_k` flushes `Lazy-R` and accepts `1` token! */
                        exp_acc = 1;
                    } else if (ci == 1) {
                        draft4[2] = (seq4[2] + 1) % 512;
                        exp_acc = 2;
                    } else if (ci == 2) {
                        draft4[1] = (seq4[1] + 1) % 512;
                        exp_acc = 1;
                    }
                    int32_t ga = 0, gn = -1, glp[512];
                    int32_t vrc = arkond_mosaic_q18_verify_draft_k(
                        e8_1e, draft4, 4, NULL, NULL, NULL, 262144, 0, 0, &ga, &gn, glp);
                    /* Roll back `e8_m1` and step `exp_acc` tokens sequentially for exact `0`-bit `hL` & `hR` comparison */
                    arkond_mosaic_q18_spec_abort_exact(e8_m1);
                    for (int k = 0; k < exp_acc; ++k) {
                        arkond_mosaic_q18_step_token(e8_m1, draft4[k], (0 < 1) ? 262144 : 0, 0, 0, 262144, 0, 0, 1, 0, lp_m1, NULL);
                    }
                    int32_t pend_after = arkond_mosaic_q18_get_pending_r_count(e8_1e);
                    int32_t exp_pend = miss_case ? 0 : (3 + exp_acc);
                    if (vrc != 0 || ga != exp_acc || gn != nxt4[exp_acc - 1] || pend_after != exp_pend) {
                        bad31 = 1;
                        break;
                    }
                    if (miss_case && memcmp(glp, lp_m1, sizeof(glp)) != 0) {
                        bad31 = 1;
                        break;
                    }
                    if (arkond_mosaic_q18_state_fnv64(e8_1e, 0) != arkond_mosaic_q18_state_fnv64(e8_m1, 0) ||
                        arkond_mosaic_q18_state_fnv64(e8_1e, 1) != arkond_mosaic_q18_state_fnv64(e8_m1, 1)) {
                        bad31 = 1;
                        break;
                    }
                    arkond_mosaic_q18_set_early_exit(e8_1e, 0, 0, 0);
                }
            }
            if (((ArkBilateralEngineQ18*)e8_1e)->spec_slab == NULL) bad31 = 1;
        }
        arkond_mosaic_q18_destroy(e8_1e);
        arkond_mosaic_q18_destroy(e8_m1);
        arkond_mosaic_q18_destroy(e8_sc);
        remove(p322_path);
        if (bad31) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -31;
        }
    }

    /* `arkond v3.25` (Stage `P2` `-34` check):
     *   1) Exhaustive `9^4 = 6,561` bijection test on `arkm_pack_4in13_row16 <-> arkon_q18_unpack_4in13_row16`
     *      + strict rejection of invalid non-Base-9 nibbles (`0x1, 0x2, 0x3, 0x8..0xB`).
     *   2) `is_pack13 = 1` vs `is_pack13 = 0` exact `0`-bit parity across `32-col AoSoA` (`gl=64, 32, 8`)
     *      AND `wide256` (`d_in=128 -> d_out=512`, `br_W_out` geometry, `nt256=2`, `4` split-half units),
     *      testing `T=6` (`T=2` dense64, `na=0` zero-skip, sparse `0<na<64`, `!bias3_ok`) & `T=1` (`4T SIMD == 1T Scalar == unpacked`)! */
    {
        arkm_init_lut_4in13_once();
        uint8_t row16[16], pk13[13], dec16[16];
        for (uint32_t base_idx = 0u; base_idx < 6561u; base_idx += 8u) {
            for (uint32_t m = 0u; m < 8u; ++m) {
                uint32_t v = (base_idx + m < 6561u) ? (base_idx + m) : 6560u;
                uint32_t c0 = v % 9u; v /= 9u;
                uint32_t c1 = v % 9u; v /= 9u;
                uint32_t c2 = v % 9u; v /= 9u;
                uint32_t c3 = v % 9u;
                row16[m * 2u]     = (uint8_t)(ARKM_CODE9_TO_NIB[c0] | (ARKM_CODE9_TO_NIB[c1] << 4));
                row16[m * 2u + 1u] = (uint8_t)(ARKM_CODE9_TO_NIB[c2] | (ARKM_CODE9_TO_NIB[c3] << 4));
            }
            if (arkm_pack_4in13_row16(row16, pk13) != 0) {
                arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -34;
            }
            memset(dec16, 0xA5, sizeof(dec16));
            arkon_q18_unpack_4in13_row16(pk13, g_arkm_lut_4in13, dec16);
            if (memcmp(row16, dec16, 16u) != 0) {
                arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -34;
            }
        }
        static const uint8_t bad_nibs[7] = { 0x1u, 0x2u, 0x3u, 0x8u, 0x9u, 0xAu, 0xBu };
        for (int bi = 0; bi < 7; ++bi) {
            memset(row16, 0, sizeof(row16));
            row16[bi * 2] = bad_nibs[bi];
            if (arkm_pack_4in13_row16(row16, pk13) == 0) {
                arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -34;
            }
        }

        const int32_t di_w = 128, do_w = 512, gl_w = 64, ng_w = 2, nt32_w = 16, nt256_w = 2, T_w = 6;
        size_t c32_u_stride  = arkm_aosoa_blk_stride_vp(gl_w, 1, 0);
        size_t c32_p_stride  = arkm_aosoa_blk_stride_vp(gl_w, 1, 1);
        size_t w256_u_stride = arkm_wide256_blk_stride_vp(gl_w, 1, 0);
        size_t w256_p_stride = arkm_wide256_blk_stride_vp(gl_w, 1, 1);
        uint8_t* w32_raw = (uint8_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w * (size_t)gl_w * 16u, 64u);
        int16_t* a16_raw = (int16_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w * 32u * sizeof(int16_t), 64u);
        uint8_t* sh_c32  = (uint8_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w, 64u);
        uint8_t* sh_w256 = (uint8_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w, 64u);
        uint8_t* c32_u_buf  = (uint8_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w * c32_u_stride, 64u);
        uint8_t* c32_p_buf  = (uint8_t*)arkm_alloc_aligned((size_t)nt32_w * (size_t)ng_w * c32_p_stride, 64u);
        uint8_t* w256_u_buf = (uint8_t*)arkm_alloc_aligned((size_t)nt256_w * (size_t)ng_w * w256_u_stride, 128u);
        uint8_t* w256_p_buf = (uint8_t*)arkm_alloc_aligned((size_t)nt256_w * (size_t)ng_w * w256_p_stride, 128u);
        int bad34 = (!w32_raw || !a16_raw || !sh_c32 || !sh_w256 || !c32_u_buf || !c32_p_buf || !w256_u_buf || !w256_p_buf);
        if (!bad34) {
            memset(c32_u_buf, 0, (size_t)nt32_w * (size_t)ng_w * c32_u_stride);
            memset(c32_p_buf, 0, (size_t)nt32_w * (size_t)ng_w * c32_p_stride);
            memset(w256_u_buf, 0, (size_t)nt256_w * (size_t)ng_w * w256_u_stride);
            memset(w256_p_buf, 0, (size_t)nt256_w * (size_t)ng_w * w256_p_stride);
            uint64_t sd = 0x413132026325ULL;
            for (int ti = 0; ti < nt32_w; ++ti) {
                for (int b = 0; b < ng_w; ++b) {
                    int gb = ti * ng_w + b;
                    sh_c32[gb] = (uint8_t)(arkm_splitmix64(&sd) % 5ULL);
                    for (int u = 0; u < gl_w; ++u) {
                        uint8_t* dst16 = w32_raw + ((size_t)gb * (size_t)gl_w + (size_t)u) * 16u;
                        for (int l = 0; l < 4; ++l) {
                            uint64_t r = arkm_splitmix64(&sd);
                            uint32_t pk = 0u;
                            for (int s = 0; s < 8; ++s) pk |= ((uint32_t)ARKM_CODE9_TO_NIB[(r >> (s * 4)) % 9ULL] << (s * 4));
                            memcpy(dst16 + (size_t)l * 4u, &pk, 4u);
                        }
                    }
                    for (int c = 0; c < 32; ++c) {
                        a16_raw[gb * 32 + c] = (int16_t)(8192 + (int32_t)(arkm_splitmix64(&sd) % 8192ULL));
                    }
                    uint8_t* du_c = c32_u_buf + (size_t)gb * c32_u_stride;
                    uint8_t* dp_c = c32_p_buf + (size_t)gb * c32_p_stride;
                    memcpy(du_c, w32_raw + (size_t)gb * (size_t)gl_w * 16u, (size_t)gl_w * 16u);
                    memcpy(du_c + arkm_aosoa_al_off_p(gl_w, 0), a16_raw + (size_t)gb * 32u, 64u);
                    for (int u = 0; u < gl_w; ++u) {
                        if (arkm_pack_4in13_row16(du_c + (size_t)u * 16u, dp_c + (size_t)u * 13u) != 0) bad34 = 1;
                    }
                    memcpy(dp_c + arkm_aosoa_al_off_p(gl_w, 1), a16_raw + (size_t)gb * 32u, 64u);
                }
            }
            for (int t256 = 0; t256 < nt256_w; ++t256) {
                for (int b = 0; b < ng_w; ++b) {
                    size_t gb2 = (size_t)t256 * (size_t)ng_w + (size_t)b;
                    uint8_t* du_w = w256_u_buf + gb2 * w256_u_stride;
                    uint8_t* dp_w = w256_p_buf + gb2 * w256_p_stride;
                    for (int tk = 0; tk < 8; ++tk) {
                        int ti = t256 * 8 + tk;
                        int gb = ti * ng_w + b;
                        sh_w256[gb2 * 8u + (size_t)tk] = sh_c32[gb];
                        for (int u = 0; u < gl_w; ++u) {
                            const uint8_t* s16 = w32_raw + ((size_t)gb * (size_t)gl_w + (size_t)u) * 16u;
                            memcpy(du_w + (size_t)u * 128u + (size_t)tk * 16u, s16, 16u);
                            if (arkm_pack_4in13_row16(s16, dp_w + (size_t)u * 104u + (size_t)tk * 13u) != 0) bad34 = 1;
                        }
                        memcpy(du_w + arkm_wide256_al_off_p(gl_w, 0) + (size_t)tk * 64u, a16_raw + (size_t)gb * 32u, 64u);
                        memcpy(dp_w + arkm_wide256_al_off_p(gl_w, 1) + (size_t)tk * 64u, a16_raw + (size_t)gb * 32u, 64u);
                    }
                }
            }
            ArkPowerMatQ18 m_c32_u = { di_w, do_w, do_w, nt32_w, gl_w, ng_w, 1, 1, 1, 0, 0, sh_c32,  (uint32_t*)(void*)c32_u_buf,  NULL };
            ArkPowerMatQ18 m_c32_p = { di_w, do_w, do_w, nt32_w, gl_w, ng_w, 1, 1, 1, 0, 1, sh_c32,  (uint32_t*)(void*)c32_p_buf,  NULL };
            ArkPowerMatQ18 m_w_u   = { di_w, do_w, do_w, nt32_w, gl_w, ng_w, 1, 1, 1, 1, 0, sh_w256, (uint32_t*)(void*)w256_u_buf, NULL };
            ArkPowerMatQ18 m_w_p   = { di_w, do_w, do_w, nt32_w, gl_w, ng_w, 1, 1, 1, 1, 1, sh_w256, (uint32_t*)(void*)w256_p_buf, NULL };

            int32_t x_w[6 * 128];
            int32_t y_ref[6 * 512], y_c32p_s[6 * 512], y_c32p_c[6 * 512], y_wp_s[6 * 512], y_wp_c[6 * 512], y_wu_s[6 * 512];
            memset(x_w, 0, sizeof(x_w));
            /* t=0 & t=1: dense64 pair (`T=2` dense64 path!), t=2: sparse (`~75%` zeros), t=3: all-zero group 0, t=4: odd sparse, t=5: `!bias3_ok` */
            for (int i = 0; i < di_w; ++i) {
                int32_t v0 = (int32_t)(arkm_splitmix64(&sd) % 524288ULL) - 262144;
                int32_t v1 = (int32_t)(arkm_splitmix64(&sd) % 524288ULL) - 262144;
                x_w[0 * di_w + i] = (v0 == 0) ? 19 : v0;
                x_w[1 * di_w + i] = (v1 == 0) ? -23 : v1;
                if ((i % 4) == 1) x_w[2 * di_w + i] = (int32_t)(arkm_splitmix64(&sd) % 262144ULL) - 131072;
                if (i >= gl_w && (i % 5) == 0) x_w[3 * di_w + i] = (int32_t)(arkm_splitmix64(&sd) % 262144ULL) + 1024;
                if ((i % 7) == 2) x_w[4 * di_w + i] = -(int32_t)(arkm_splitmix64(&sd) % 131072ULL) - 512;
                x_w[5 * di_w + i] = (i == 0) ? (1 << 29) : ((i == 65) ? -(1 << 29) : (i * 33));
            }
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_c32_u, x_w, T_w, 16, 1, y_ref);
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_w_u,   x_w, T_w, 16, 1, y_wu_s);
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_c32_p, x_w, T_w, 16, 1, y_c32p_s);
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_scal, &m_c32_p, x_w, T_w, 16, 1, y_c32p_c);
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_w_p,   x_w, T_w, 16, 1, y_wp_s);
            arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_scal, &m_w_p,   x_w, T_w, 16, 1, y_wp_c);
            if (memcmp(y_ref, y_wu_s, sizeof(y_ref)) != 0 ||
                memcmp(y_ref, y_c32p_s, sizeof(y_ref)) != 0 ||
                memcmp(y_ref, y_c32p_c, sizeof(y_ref)) != 0 ||
                memcmp(y_ref, y_wp_s, sizeof(y_ref)) != 0 ||
                memcmp(y_ref, y_wp_c, sizeof(y_ref)) != 0) {
                bad34 = 1;
            }
            /* Also verify `T == 1` (`tb == 1` active-row-only sparse unpack!) for every single row `t = 0..5`! */
            for (int t = 0; t < T_w && !bad34; ++t) {
                int32_t y1_c[512], y1_w[512], y1_ws[512];
                arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_c32_p, x_w + t * di_w, 1, 16, 1, y1_c);
                arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_simd, &m_w_p,   x_w + t * di_w, 1, 16, 1, y1_w);
                arkm_exec_power_batch_q18((ArkBilateralEngineQ18*)eng_scal, &m_w_p,   x_w + t * di_w, 1, 16, 1, y1_ws);
                if (memcmp(y_ref + t * do_w, y1_c, sizeof(y1_c)) != 0 ||
                    memcmp(y_ref + t * do_w, y1_w, sizeof(y1_w)) != 0 ||
                    memcmp(y_ref + t * do_w, y1_ws, sizeof(y1_ws)) != 0) {
                    bad34 = 1;
                }
            }
        }
        arkm_free_aligned(w32_raw); arkm_free_aligned(a16_raw); arkm_free_aligned(sh_c32); arkm_free_aligned(sh_w256);
        arkm_free_aligned(c32_u_buf); arkm_free_aligned(c32_p_buf); arkm_free_aligned(w256_u_buf); arkm_free_aligned(w256_p_buf);
        if (bad34) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -34;
        }
    }

    /* `arkond v3.26` (`Stage P3`): `emb_i4_g32` (`ARKPWR03_FLAG_EMB_I4_G32`) Token Lookup + `4-row` Single & `K=4` Batched `LM Head` `SIMD == Scalar == Exact Ref` (`0`-bit) Self-Test (`-35`)! */
    {
        enum { V35 = 9, DM35 = 64, NB35 = 2, K35 = 4 };
        int8_t pkL[V35 * (DM35 / 2)], pkR[V35 * (DM35 / 2)];
        uint8_t qsL[V35 * NB35], qsR[V35 * NB35];
        int8_t ref_eL_eff[V35 * DM35]; /* not clamped; checked via int16 below */
        int16_t eL_eff16[V35 * DM35], eR_eff16[V35 * DM35];
        int32_t scL35[V35], scR35[V35];
        int16_t xL35[K35 * DM35], xR35[K35 * DM35];
        (void)ref_eL_eff;
        uint64_t sd35 = 0xE4B14A3520261229ULL;
        for (int v = 0; v < V35; ++v) {
            scL35[v] = (v == 0) ? 16384 : (2048 + (int32_t)(arkm_splitmix64(&sd35) % 12000ULL));
            scR35[v] = (v == 0) ? -16384 : ((int32_t)(arkm_splitmix64(&sd35) % 24000ULL) - 12000);
            for (int b = 0; b < NB35; ++b) {
                uint8_t qgL = (v == 0) ? 20u : (uint8_t)(1u + (arkm_splitmix64(&sd35) % 20ULL));
                uint8_t qgR = (v == 0) ? 20u : (uint8_t)(1u + (arkm_splitmix64(&sd35) % 20ULL));
                qsL[v * NB35 + b] = qgL;
                qsR[v * NB35 + b] = qgR;
                for (int k = 0; k < 16; ++k) {
                    int c0L = (v == 0 && (k & 1) == 0) ? -8 : ((v == 0) ? 7 : ((int)(arkm_splitmix64(&sd35) & 15ULL) - 8));
                    int c1L = (v == 0 && (k & 1) == 0) ? 7  : ((v == 0) ? -8 : ((int)(arkm_splitmix64(&sd35) & 15ULL) - 8));
                    int c0R = (int)(arkm_splitmix64(&sd35) & 15ULL) - 8;
                    int c1R = (int)(arkm_splitmix64(&sd35) & 15ULL) - 8;
                    pkL[v * (DM35 / 2) + b * 16 + k] = (int8_t)((uint8_t)(c0L & 0x0F) | (uint8_t)((c1L & 0x0F) << 4));
                    pkR[v * (DM35 / 2) + b * 16 + k] = (int8_t)((uint8_t)(c0R & 0x0F) | (uint8_t)((c1R & 0x0F) << 4));
                    eL_eff16[v * DM35 + b * 32 + k * 2]     = (int16_t)(c0L * (int)qgL);
                    eL_eff16[v * DM35 + b * 32 + k * 2 + 1] = (int16_t)(c1L * (int)qgL);
                    eR_eff16[v * DM35 + b * 32 + k * 2]     = (int16_t)(c0R * (int)qgR);
                    eR_eff16[v * DM35 + b * 32 + k * 2 + 1] = (int16_t)(c1R * (int)qgR);
                }
            }
        }
        for (int k = 0; k < K35; ++k) {
            for (int i = 0; i < DM35; ++i) {
                xL35[k * DM35 + i] = (k == 0) ? ((i & 1) ? -16384 : 16384) : (int16_t)((int32_t)(arkm_splitmix64(&sd35) % 32769ULL) - 16384);
                xR35[k * DM35 + i] = (int16_t)((int32_t)(arkm_splitmix64(&sd35) % 32769ULL) - 16384);
            }
        }
        ArkHemiQ18 h35;
        memset(&h35, 0, sizeof(h35));
        h35.emb_scale_q18 = scL35;
        h35.emb_i4_pack = pkL;
        h35.emb_g32_qstep = qsL;
        int32_t bad35 = 0;
        for (int v = 0; v < V35; ++v) {
            int32_t el_out[DM35];
            arkm_lookup_emb_q18(&h35, v, DM35, el_out);
            for (int i = 0; i < DM35; ++i) {
                if (el_out[i] != (int32_t)eL_eff16[v * DM35 + i] * scL35[v]) bad35 = 1;
            }
        }
        int32_t oL_bs[K35 * V35], oR_bs[K35 * V35], oL_bc[K35 * V35], oR_bc[K35 * V35];
        ArkLmHeadBatchJobQ18 bj35;
        memset(&bj35, 0, sizeof(bj35));
        bj35.sc_L_q18 = scL35; bj35.sc_R_q18 = scR35;
        bj35.xL_i16_batch = xL35; bj35.xR_i16_batch = xR35;
        bj35.i4_L_pack = pkL; bj35.i4_L_qstep = qsL;
        bj35.i4_R_pack = pkR; bj35.i4_R_qstep = qsR;
        for (int k = 0; k < K35; ++k) { bj35.inv_xL_q18[k] = 16384 + k * 911; bj35.inv_xR_q18[k] = 15000 + k * 613; }
        bj35.K = K35; bj35.d_model = DM35; bj35.vocab_size = V35;
        ArkWorkerScratchV3 dsc35; memset(&dsc35, 0, sizeof(dsc35));
        bj35.force_scalar = 0; bj35.out_L_batch = oL_bs; bj35.out_R_batch = oR_bs;
        arkm_lm_head_tile256_batch_worker_q18(&bj35, 0, &dsc35);
        bj35.force_scalar = 1; bj35.out_L_batch = oL_bc; bj35.out_R_batch = oR_bc;
        arkm_lm_head_tile256_batch_worker_q18(&bj35, 0, &dsc35);
        if (memcmp(oL_bs, oL_bc, sizeof(oL_bs)) != 0 || memcmp(oR_bs, oR_bc, sizeof(oR_bs)) != 0) bad35 = 1;
        for (int k = 0; k < K35 && !bad35; ++k) {
            int32_t sL_s[V35], sR_s[V35], sL_c[V35], sR_c[V35], sL_d[V35], sR_d[V35];
            int32_t dflag = arkon_q18_has_sdot_dotprod() ? 1 : 0;
            ArkLmHeadJobQ18 sj_d = { NULL, NULL, scL35, scR35, xL35 + k * DM35, xR35 + k * DM35, NULL, NULL, NULL, NULL, dflag, bj35.inv_xL_q18[k], bj35.inv_xR_q18[k], DM35, V35, sL_d, sR_d, pkL, pkR, qsL, qsR };
            ArkLmHeadJobQ18 sj_s = { NULL, NULL, scL35, scR35, xL35 + k * DM35, xR35 + k * DM35, NULL, NULL, NULL, NULL, 0, bj35.inv_xL_q18[k], bj35.inv_xR_q18[k], DM35, V35, sL_s, sR_s, pkL, pkR, qsL, qsR };
            ArkLmHeadJobQ18 sj_c = { NULL, NULL, scL35, scR35, xL35 + k * DM35, xR35 + k * DM35, NULL, NULL, NULL, NULL, -1, bj35.inv_xL_q18[k], bj35.inv_xR_q18[k], DM35, V35, sL_c, sR_c, pkL, pkR, qsL, qsR };
            arkm_lm_head_tile256_worker_q18(&sj_d, 0, &dsc35);
            arkm_lm_head_tile256_worker_q18(&sj_s, 0, &dsc35);
            arkm_lm_head_tile256_worker_q18(&sj_c, 0, &dsc35);
            for (int v = 0; v < V35; ++v) {
                int64_t accL = 0LL, accR = 0LL;
                for (int i = 0; i < DM35; ++i) {
                    accL += (int64_t)eL_eff16[v * DM35 + i] * (int64_t)xL35[k * DM35 + i];
                    accR += (int64_t)eR_eff16[v * DM35 + i] * (int64_t)xR35[k * DM35 + i];
                }
                int64_t pL = arkm_ashr64(accL * (int64_t)scL35[v] + (1LL << 13), 14);
                int64_t pR = arkm_ashr64(accR * (int64_t)scR35[v] + (1LL << 13), 14);
                int32_t refL = arkm_clamp_i32(arkm_ashr64(pL * (int64_t)bj35.inv_xL_q18[k] + (1LL << 17), 18));
                int32_t refR = arkm_clamp_i32(arkm_ashr64(pR * (int64_t)bj35.inv_xR_q18[k] + (1LL << 17), 18));
                if (sL_d[v] != refL || sL_s[v] != refL || sL_c[v] != refL || oL_bs[k * V35 + v] != refL ||
                    sR_d[v] != refR || sR_s[v] != refR || sR_c[v] != refR || oR_bs[k * V35 + v] != refR) {
                    bad35 = 1;
                }
            }
        }
        if (bad35) {
            arkond_mosaic_q18_destroy(eng_simd); arkond_mosaic_q18_destroy(eng_scal); return -35;
        }
    }

    arkond_mosaic_q18_destroy(eng_simd);
    arkond_mosaic_q18_destroy(eng_scal);
    return (gate_q18 > 0 && sweeps > 0) ? 0 : -15;
}
