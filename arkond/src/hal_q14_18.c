/*
 * Upstream Mathematical Attribution:
 *   Implements integer Q14.18 fixed-point WKV-7 DPLR recurrence based on the RWKV-7 ('Goose')
 *   architecture by Bo Peng (BlinkDL) & the RWKV Project (arXiv:2503.14456, Apache-2.0,
 *   https://github.com/BlinkDL/RWKV-LM). Zero float/double types, zero <math.h>.
 *   v1.0.7: Persistent POSIX/Win32 worker pool, UB-free i128 accumulators, D in {64, 128}, native readout, zero-float dual-ISA compilation & bit-exact parity across x86_64 and ARM64 (aarch64).
 */
/*
 * Wave 11 — Stand 11.5: Portable ISO C11 Deterministic `Arkon-HAL` (`Q14.18` / `INT64` Engine)
 * File: `arkond/src/hal_q14_18.c`
 *
 * Strict Hardware Determinism Invariants:
 *   1. ZERO floating-point types (`float`/`double`), ZERO floating-point literals, and ZERO `<math.h>`
 *      calls anywhere in this translation unit (`0` SSE/AVX/NEON FP instructions in `objdump -d`).
 *   2. Exact 50-digit `Decimal(ROUND_HALF_EVEN)` `Q24` lookup tables (`EXP_NEG_INT_Q24`,
 *      `EXP_NEG_FRAC256_Q24`, `INV_ONE_PLUS_256_Q24`, `LN_ONE_PLUS_256_Q24`, `ISQRT_INIT48_Q24`)
 *      matching `ArkonDeterministicFixedPointHAL` (`Wave 10 — Stand 10.3`) bit-for-bit.
 *   3. Exports the 4-function `extern "C"` ABI:
 *        - `arkon_hal_load_base`
 *        - `arkon_hal_bind_adapter_mmap`
 *        - `arkon_hal_step_q14_18`
 *        - `arkon_hal_state_op` (Reset, Export, Import, Snapshot/Rollback, Sherman-Morrison Q14.18 Un-Read, Free)
 *      plus multi-token sequence & standalone `ChannelMix ReLU^2 Exact Zero-Skip` runners.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
  #define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
  #define ARKON_API __declspec(dllexport)
  #if defined(_MSC_VER) && !defined(__clang__) && !defined(__restrict__)
    #define __restrict__ __restrict
  #endif
#else
  #include <pthread.h>
  #include <unistd.h>
  #define ARKON_API __attribute__((visibility("default")))
#endif

#define ARKON_Q16_SHIFT 16
#define ARKON_Q18_SHIFT 18
#define ARKON_Q24_SHIFT 24
#define ARKON_Q32_SHIFT 32

#define ARKON_Q16_ONE (1LL << ARKON_Q16_SHIFT)   /* 65,536 */
#define ARKON_Q18_ONE (1LL << ARKON_Q18_SHIFT)   /* 262,144 */
#define ARKON_Q24_ONE (1LL << ARKON_Q24_SHIFT)   /* 16,777,216 */
#define ARKON_Q32_ONE (1LL << ARKON_Q32_SHIFT)   /* 4,294,967,296 */

/* Exact `round(eps * 2^32)` integer constants matching Python `round(1e-5 * 2^32)` and `round(64e-5 * 2^32)` */
#define ARKON_LN_EPS_1E5_Q32   42950LL
#define ARKON_GN_EPS_64E5_Q32  2748779LL

#define ARKON_MAX_LAYER_SLOTS  128

#define ARKON_SKIP_DENSE       0
#define ARKON_SKIP_RELU2_EXACT 1
#define ARKON_TILE_TOKENS_MAX  16
#define ARKON_SEQ_WINDOW_MAX   64
#define ARKON_MAX_THREADS      16

#define ARKON_STATE_OP_RESET                     0
#define ARKON_STATE_OP_EXPORT_Q18                1
#define ARKON_STATE_OP_IMPORT_Q18                2
#define ARKON_STATE_OP_SNAPSHOT_SAVE             3
#define ARKON_STATE_OP_SNAPSHOT_ROLLBACK         4
#define ARKON_STATE_OP_SHERMAN_MORRISON_UNREAD   5
#define ARKON_STATE_OP_FREE                      6
#define ARKON_STATE_OP_EXPORT_PREV_Q16           7
#define ARKON_STATE_OP_IMPORT_PREV_Q16           8

/* ============================================================================
 * 0. OS-Invariant 50-Digit Decimal Rounded Integer Lookup Tables (`Q24`)
 * ============================================================================ */

static const int64_t EXP_NEG_INT_Q24[21] = {
    16777216LL, 6171993LL, 2270549LL, 835288LL, 307285LL, 113044LL, 41587LL, 15299LL,
    5628LL, 2070LL, 762LL, 280LL, 103LL, 38LL, 14LL, 5LL,
    2LL, 1LL, 0LL, 0LL, 0LL,
};

static const int64_t EXP_NEG_FRAC256_Q24[257] = {
    16777216LL, 16711808LL, 16646655LL, 16581756LL, 16517109LL, 16452715LL, 16388572LL, 16324679LL,
    16261035LL, 16197640LL, 16134491LL, 16071589LL, 16008931LL, 15946518LL, 15884349LL, 15822422LL,
    15760736LL, 15699291LL, 15638085LL, 15577118LL, 15516388LL, 15455896LL, 15395639LL, 15335617LL,
    15275829LL, 15216274LL, 15156952LL, 15097860LL, 15038999LL, 14980368LL, 14921965LL, 14863790LL,
    14805841LL, 14748119LL, 14690621LL, 14633348LL, 14576298LL, 14519470LL, 14462864LL, 14406479LL,
    14350313LL, 14294367LL, 14238638LL, 14183127LL, 14127832LL, 14072753LL, 14017889LL, 13963238LL,
    13908801LL, 13854575LL, 13800561LL, 13746758LL, 13693165LL, 13639780LL, 13586604LL, 13533634LL,
    13480872LL, 13428315LL, 13375963LL, 13323815LL, 13271870LL, 13220128LL, 13168588LL, 13117248LL,
    13066109LL, 13015169LL, 12964428LL, 12913884LL, 12863538LL, 12813388LL, 12763433LL, 12713673LL,
    12664107LL, 12614734LL, 12565554LL, 12516566LL, 12467768LL, 12419161LL, 12370743LL, 12322514LL,
    12274473LL, 12226620LL, 12178953LL, 12131471LL, 12084175LL, 12037064LL, 11990136LL, 11943390LL,
    11896828LL, 11850446LL, 11804246LL, 11758225LL, 11712384LL, 11666722LL, 11621238LL, 11575931LL,
    11530801LL, 11485846LL, 11441067LL, 11396463LL, 11352032LL, 11307775LL, 11263690LL, 11219777LL,
    11176035LL, 11132464LL, 11089063LL, 11045830LL, 11002767LL, 10959871LL, 10917143LL, 10874581LL,
    10832185LL, 10789954LL, 10747888LL, 10705986LL, 10664247LL, 10622671LL, 10581257LL, 10540005LL,
    10498913LL, 10457982LL, 10417210LL, 10376597LL, 10336143LL, 10295846LL, 10255706LL, 10215723LL,
    10175896LL, 10136224LL, 10096706LL, 10057343LL, 10018133LL, 9979076LL, 9940172LL, 9901418LL,
    9862816LL, 9824365LL, 9786063LL, 9747911LL, 9709908LL, 9672052LL, 9634345LL, 9596784LL,
    9559370LL, 9522101LL, 9484978LL, 9447999LL, 9411165LL, 9374475LL, 9337927LL, 9301522LL,
    9265259LL, 9229137LL, 9193156LL, 9157315LL, 9121614LL, 9086052LL, 9050629LL, 9015344LL,
    8980197LL, 8945186LL, 8910312LL, 8875574LL, 8840972LL, 8806504LL, 8772171LL, 8737971LL,
    8703905LL, 8669972LL, 8636171LL, 8602501LL, 8568963LL, 8535556LL, 8502279LL, 8469132LL,
    8436114LL, 8403225LL, 8370464LL, 8337830LL, 8305324LL, 8272945LL, 8240692LL, 8208564LL,
    8176562LL, 8144685LL, 8112932LL, 8081302LL, 8049796LL, 8018413LL, 7987152LL, 7956013LL,
    7924996LL, 7894099LL, 7863323LL, 7832667LL, 7802130LL, 7771712LL, 7741413LL, 7711232LL,
    7681169LL, 7651223LL, 7621394LL, 7591681LL, 7562084LL, 7532602LL, 7503235LL, 7473983LL,
    7444844LL, 7415820LL, 7386908LL, 7358109LL, 7329423LL, 7300848LL, 7272385LL, 7244032LL,
    7215791LL, 7187659LL, 7159637LL, 7131724LL, 7103920LL, 7076225LL, 7048637LL, 7021157LL,
    6993784LL, 6966518LL, 6939358LL, 6912304LL, 6885356LL, 6858512LL, 6831773LL, 6805139LL,
    6778608LL, 6752181LL, 6725856LL, 6699635LL, 6673515LL, 6647498LL, 6621582LL, 6595767LL,
    6570052LL, 6544438LL, 6518924LL, 6493509LL, 6468193LL, 6442976LL, 6417857LL, 6392836LL,
    6367913LL, 6343087LL, 6318357LL, 6293724LL, 6269188LL, 6244746LL, 6220400LL, 6196149LL,
    6171993LL,
};

static const int64_t INV_ONE_PLUS_256_Q24[257] = {
    16777216LL, 16711935LL, 16647160LL, 16582885LL, 16519105LL, 16455813LL, 16393005LL, 16330674LL,
    16268816LL, 16207424LL, 16146494LL, 16086020LL, 16025997LL, 15966421LL, 15907286LL, 15848588LL,
    15790321LL, 15732481LL, 15675063LL, 15618063LL, 15561476LL, 15505297LL, 15449523LL, 15394148LL,
    15339169LL, 15284581LL, 15230380LL, 15176563LL, 15123124LL, 15070061LL, 15017368LL, 14965043LL,
    14913081LL, 14861479LL, 14810232LL, 14759338LL, 14708792LL, 14658591LL, 14608732LL, 14559211LL,
    14510025LL, 14461169LL, 14412642LL, 14364439LL, 14316558LL, 14268994LL, 14221746LL, 14174810LL,
    14128182LL, 14081860LL, 14035841LL, 13990121LL, 13944699LL, 13899571LL, 13854733LL, 13810184LL,
    13765921LL, 13721940LL, 13678240LL, 13634817LL, 13591669LL, 13548793LL, 13506186LL, 13463847LL,
    13421773LL, 13379960LL, 13338408LL, 13297112LL, 13256072LL, 13215284LL, 13174746LL, 13134457LL,
    13094412LL, 13054612LL, 13015052LL, 12975732LL, 12936648LL, 12897800LL, 12859184LL, 12820798LL,
    12782641LL, 12744710LL, 12707004LL, 12669520LL, 12632257LL, 12595212LL, 12558384LL, 12521771LL,
    12485370LL, 12449181LL, 12413200LL, 12377427LL, 12341860LL, 12306497LL, 12271335LL, 12236374LL,
    12201612LL, 12167046LL, 12132676LL, 12098499LL, 12064515LL, 12030721LL, 11997115LL, 11963697LL,
    11930465LL, 11897416LL, 11864551LL, 11831866LL, 11799361LL, 11767034LL, 11734883LL, 11702908LL,
    11671107LL, 11639478LL, 11608020LL, 11576731LL, 11545611LL, 11514658LL, 11483870LL, 11453246LL,
    11422785LL, 11392486LL, 11362347LL, 11332368LL, 11302546LL, 11272880LL, 11243370LL, 11214014LL,
    11184811LL, 11155759LL, 11126858LL, 11098107LL, 11069503LL, 11041047LL, 11012737LL, 10984571LL,
    10956549LL, 10928670LL, 10900932LL, 10873335LL, 10845877LL, 10818557LL, 10791375LL, 10764329LL,
    10737418LL, 10710642LL, 10683998LL, 10657487LL, 10631107LL, 10604858LL, 10578737LL, 10552745LL,
    10526881LL, 10501143LL, 10475530LL, 10450042LL, 10424678LL, 10399437LL, 10374317LL, 10349319LL,
    10324441LL, 10299682LL, 10275041LL, 10250519LL, 10226113LL, 10201823LL, 10177648LL, 10153587LL,
    10129640LL, 10105805LL, 10082083LL, 10058471LL, 10034970LL, 10011579LL, 9988296LL, 9965121LL,
    9942054LL, 9919093LL, 9896238LL, 9873488LL, 9850842LL, 9828300LL, 9805861LL, 9783525LL,
    9761289LL, 9739155LL, 9717121LL, 9695186LL, 9673350LL, 9651612LL, 9629972LL, 9608428LL,
    9586981LL, 9565629LL, 9544372LL, 9523209LL, 9502140LL, 9481164LL, 9460280LL, 9439489LL,
    9418788LL, 9398178LL, 9377658LL, 9357227LL, 9336885LL, 9316632LL, 9296466LL, 9276387LL,
    9256395LL, 9236489LL, 9216668LL, 9196932LL, 9177281LL, 9157713LL, 9138228LL, 9118827LL,
    9099507LL, 9080269LL, 9061112LL, 9042036LL, 9023041LL, 9004124LL, 8985287LL, 8966529LL,
    8947849LL, 8929246LL, 8910721LL, 8892272LL, 8873899LL, 8855603LL, 8837381LL, 8819235LL,
    8801162LL, 8783164LL, 8765239LL, 8747388LL, 8729608LL, 8711901LL, 8694266LL, 8676702LL,
    8659208LL, 8641785LL, 8624432LL, 8607149LL, 8589935LL, 8572789LL, 8555712LL, 8538702LL,
    8521761LL, 8504886LL, 8488078LL, 8471336LL, 8454660LL, 8438050LL, 8421505LL, 8405024LL,
    8388608LL,
};

static const int64_t LN_ONE_PLUS_256_Q24[257] = {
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
    11629080LL,
};

static const int64_t ISQRT_INIT48_Q24[48] = {
    33042121LL, 32084174LL, 31204988LL, 30394330LL, 29643737LL, 28946140LL, 28295582LL, 27687003LL,
    27116076LL, 26579071LL, 26072756LL, 25594316LL, 25141284LL, 24711487LL, 24303004LL, 23914131LL,
    23543347LL, 23189291LL, 22850744LL, 22526603LL, 22215876LL, 21917663LL, 21631145LL, 21355578LL,
    21090281LL, 20834632LL, 20588060LL, 20350039LL, 20120088LL, 19897760LL, 19682643LL, 19474355LL,
    19272543LL, 19076877LL, 18887053LL, 18702784LL, 18523806LL, 18349870LL, 18180743LL, 18016208LL,
    17856061LL, 17700110LL, 17548175LL, 17400086LL, 17255685LL, 17114820LL, 16977349LL, 16843139LL,
};
_Static_assert(sizeof(EXP_NEG_INT_Q24) / sizeof(EXP_NEG_INT_Q24[0]) == 21, "EXP_NEG_INT_Q24 size == 21");
_Static_assert(sizeof(EXP_NEG_FRAC256_Q24) / sizeof(EXP_NEG_FRAC256_Q24[0]) == 257, "EXP_NEG_FRAC256_Q24 size == 257 (0..256)");
_Static_assert(sizeof(INV_ONE_PLUS_256_Q24) / sizeof(INV_ONE_PLUS_256_Q24[0]) == 257, "INV_ONE_PLUS_256_Q24 size == 257 (0..256)");
_Static_assert(sizeof(LN_ONE_PLUS_256_Q24) / sizeof(LN_ONE_PLUS_256_Q24[0]) == 257, "LN_ONE_PLUS_256_Q24 size == 257 (0..256)");
_Static_assert(sizeof(ISQRT_INIT48_Q24) / sizeof(ISQRT_INIT48_Q24[0]) == 48, "ISQRT_INIT48_Q24 size == 48");


/* ============================================================================
 * 1. Strict UB-Free 64-Bit Arithmetic Shifts, 64B Allocation & Integer Math
 * ============================================================================ */

static inline int64_t ashr64(int64_t x, int s) {
    /* Note: for x < 0, ~x >= 0 in two's-complement int64_t (ISO C11 7.20.1.1), so (~x) >> s
     * shifts a non-negative signed integer (strictly defined by ISO C11 6.5.7p5, zero impl-defined shift). */
    _Static_assert(((~((~(-5LL)) >> 1)) == -3LL), "ISO C11 int64_t two's-complement arithmetic shift invariant");
    if (s <= 0) return x;
    if (s >= 63) return (x >= 0) ? 0LL : -1LL;
    return (x >= 0) ? (x >> s) : ~((~x) >> s);
}

static inline int64_t shl64(int64_t x, int s) {
    if (s <= 0) return x;
    return (int64_t)((uint64_t)x << s);
}

static inline int64_t round_rshift_var(int64_t val, int64_t sh) {
    if (sh >= 62) return 0LL;
    int sh_safe = (sh <= 0) ? 0 : (int)sh;
    int64_t bias = (sh_safe > 0) ? shl64(1LL, sh_safe - 1) : 0LL;
    return ashr64(val + bias, sh_safe);
}

static inline int64_t iabs64(int64_t x) {
    return (x >= 0) ? x : -x;
}

/* --- v1.0.7: UB-Free 128-Bit Integer Accumulator Helpers (`0` floats, `0` signed-overflow UB) --- */
#if defined(__SIZEOF_INT128__)
  __extension__ typedef __int128 arkon_i128;
  __extension__ typedef unsigned __int128 arkon_u128;

  static inline int64_t sat_i128_to_i64(arkon_i128 v) {
      const arkon_i128 hi = (arkon_i128)9223372036854775807LL;
      const arkon_i128 lo = (arkon_i128)(-9223372036854775807LL);
      if (v > hi) return 9223372036854775807LL;
      if (v < lo) return -9223372036854775807LL;
      return (int64_t)v;
  }

  static inline arkon_i128 ashr128(arkon_i128 x, int s) {
      if (s <= 0) return x;
      if (s >= 126) return (x >= 0) ? (arkon_i128)0 : (arkon_i128)(-1);
      return (x >= 0) ? (x >> s) : ~((~x) >> s);
  }

  static inline int64_t round_rshift_i128(arkon_i128 val, int64_t sh) {
      if (sh >= 120) return 0LL;
      if (sh <= 0) return sat_i128_to_i64(val);
      int sh_s = (int)sh;
      arkon_i128 bias = ((arkon_i128)1) << (sh_s - 1);
      return sat_i128_to_i64(ashr128(val + bias, sh_s));
  }
#else
  /* Portable 64-bit MSVC fallback using unsigned two's-complement arithmetic */
  typedef int64_t arkon_i128;
  typedef uint64_t arkon_u128;
  static inline int64_t sat_i128_to_i64(int64_t v) { return v; }
  static inline int64_t ashr128(int64_t x, int s) { return ashr64(x, s); }
  static inline int64_t round_rshift_i128(int64_t val, int64_t sh) { return round_rshift_var(val, sh); }
#endif


static void* alloc_aligned64(size_t nbytes) {
    size_t sz = (nbytes + 63u) & ~((size_t)63u);
    if (sz == 0u) sz = 64u;
#if defined(_WIN32)
    return _aligned_malloc(sz, 64u);
#else
    void* p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
#endif
}

static void free_aligned64(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* Pure-integer IEEE-754 FP16 (uint16_t bits) -> Q16 (int32_t) converter (0 float instructions!). */
static inline int32_t fp16_bits_to_q16_i32(uint16_t h) {
    uint32_t sign = (uint32_t)((h >> 15) & 1u);
    int32_t exp   = (int32_t)((h >> 10) & 0x1Fu);
    int32_t mant  = (int32_t)(h & 0x03FFu);
    int64_t mag   = 0LL;
    if (exp == 0) {
        mag = (int64_t)((mant + 128) >> 8);
    } else if (exp == 31) {
        mag = 0LL;
    } else {
        int64_t sig11 = 1024LL + (int64_t)mant;
        int sh = exp - 9; /* value * 2^16 = sig11 * 2^(exp - 15 - 10 + 16) = sig11 * 2^(exp - 9) */
        if (sh >= 0) {
            mag = (sh > 21) ? 2147483647LL : shl64(sig11, sh);
        } else {
            int r = -sh;
            mag = (r >= 24) ? 0LL : ashr64(sig11 + shl64(1LL, r - 1), r);
        }
    }
    if (mag > 2147483647LL) mag = 2147483647LL;
    return (int32_t)(sign ? -mag : mag);
}

/* Pure-integer IEEE-754 BF16 (uint16_t bits) -> Q16 (int32_t) matching ArkonDeterministicFixedPointHAL.quantize_embeddings_q16 */
ARKON_API void arkon_hal_bf16_u16_to_q16(const uint16_t* in_bf16, int32_t* out_q16, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u32 = ((uint32_t)in_bf16[i]) << 16;
        int64_t sign = (int64_t)((u32 >> 31) & 1u);
        int64_t eb   = (int64_t)((u32 >> 23) & 0xFFu);
        int64_t mant = (int64_t)(u32 & 0x7FFFFFu);
        int64_t mag  = 0LL;
        if (eb != 0LL && eb != 255LL) {
            int64_t sig24 = (1LL << 23) | mant;
            int64_t sh = 134LL - eb;
            if (sh > 0LL) {
                mag = (sh >= 40LL) ? 0LL : round_rshift_var(sig24, sh);
            } else {
                int lsh = (-sh > 14LL) ? 14 : (int)(-sh);
                mag = shl64(sig24, lsh);
            }
        }
        int64_t sv = sign ? -mag : mag;
        if (sv > 2147483647LL) sv = 2147483647LL;
        if (sv < -2147483647LL) sv = -2147483647LL;
        out_q16[i] = (int32_t)sv;
    }
}

/* ============================================================================
 * 2. Bit-Exact Fixed-Point Transcendentals (`0` Floats, `0` Divisions in Core)
 * ============================================================================ */

ARKON_API int64_t arkon_inv_sqrt_q32_to_q24(int64_t v_in) {
    int64_t v = (v_in >= 1LL) ? v_in : 1LL;
#if defined(__GNUC__) || defined(__clang__)
    int64_t msb = (int64_t)(63 - __builtin_clzll((uint64_t)v));
    if (msb > 59LL) msb = 59LL;
#else
    int64_t msb = 0LL;
    for (int bit = 1; bit < 60; ++bit) {
        if (v >= shl64(1LL, bit)) msb = (int64_t)bit;
    }
#endif
    int64_t k = ashr64(msb - 28LL, 1);
    int64_t v_norm;
    if (k >= 0LL) {
        v_norm = ashr64(v, (int)(2LL * k));
    } else {
        v_norm = shl64(v, (int)(-2LL * k));
    }
    int64_t idx = ashr64(v_norm, 24) - 16LL;
    if (idx < 0LL) idx = 0LL;
    if (idx > 47LL) idx = 47LL;

    int64_t y = ISQRT_INIT48_Q24[idx];
    const int64_t three_q24 = 3LL * ARKON_Q24_ONE;
    for (int it = 0; it < 6; ++it) {
        int64_t y_sq = ashr64(y * y + (1LL << 23), 24);
        int64_t p    = ashr64(v_norm * y_sq + (1LL << 29), 30);
        y            = ashr64(y * (three_q24 - p) + (1LL << 24), 25);
    }
    if (k <= 1LL) {
        return shl64(y, (int)(1LL - k));
    }
    return round_rshift_var(y, k - 1LL);
}

ARKON_API int64_t arkon_exp_neg_q16_to_q24(int64_t u_in) {
    int64_t u = u_in;
    if (u < 0LL) u = 0LL;
    if (u > 20LL * ARKON_Q16_ONE) u = 20LL * ARKON_Q16_ONE;
    int64_t m = ashr64(u, 16);
    int64_t h = ashr64(u, 8) & 0xFFLL;
    int64_t r = u & 0xFFLL;
    int64_t e_int  = EXP_NEG_INT_Q24[m];
    int64_t e0     = EXP_NEG_FRAC256_Q24[h];
    int64_t e1     = EXP_NEG_FRAC256_Q24[h + 1];
    int64_t e_frac = ashr64((256LL - r) * e0 + r * e1 + 128LL, 8);
    return ashr64(e_int * e_frac + (1LL << 23), 24);
}

ARKON_API int32_t arkon_sigmoid_q16(int64_t x) {
    int64_t ax    = iabs64(x);
    int64_t u_q16 = ashr64(arkon_exp_neg_q16_to_q24(ax) + 128LL, 8);
    int64_t h     = ashr64(u_q16, 8);
    if (h > 255LL) h = 255LL;
    int64_t r     = u_q16 - shl64(h, 8);
    int64_t v0    = INV_ONE_PLUS_256_Q24[h];
    int64_t v1    = INV_ONE_PLUS_256_Q24[h + 1];
    int64_t p_q24 = ashr64((256LL - r) * v0 + r * v1 + 128LL, 8);
    int64_t p_q16 = ashr64(p_q24 + 128LL, 8);
    int64_t sig   = (x >= 0LL) ? p_q16 : (ARKON_Q16_ONE - p_q16);
    return (int32_t)sig;
}

ARKON_API int32_t arkon_tanh_q16(int64_t x) {
    int64_t x2 = x * 2LL;
    if (x2 < -20LL * ARKON_Q16_ONE) x2 = -20LL * ARKON_Q16_ONE;
    if (x2 >  20LL * ARKON_Q16_ONE) x2 =  20LL * ARKON_Q16_ONE;
    return (int32_t)(2LL * (int64_t)arkon_sigmoid_q16(x2) - ARKON_Q16_ONE);
}

ARKON_API int32_t arkon_softplus_q16(int64_t z) {
    int64_t az     = iabs64(z);
    int64_t u_q16  = ashr64(arkon_exp_neg_q16_to_q24(az) + 128LL, 8);
    int64_t h      = ashr64(u_q16, 8);
    if (h > 255LL) h = 255LL;
    int64_t r      = u_q16 - shl64(h, 8);
    int64_t l0     = LN_ONE_PLUS_256_Q24[h];
    int64_t l1     = LN_ONE_PLUS_256_Q24[h + 1];
    int64_t ln_q24 = ashr64((256LL - r) * l0 + r * l1 + 128LL, 8);
    int64_t ln_q16 = ashr64(ln_q24 + 128LL, 8);
    int64_t z_pos  = (z > 0LL) ? z : 0LL;
    return (int32_t)(z_pos + ln_q16);
}

ARKON_API int64_t arkon_wkv7_decay_from_w_q24(int32_t w_q16) {
    int64_t w_clamp = ((int64_t)w_q16 < -26214LL) ? (int64_t)w_q16 : -26214LL;
    int64_t lam_q24 = arkon_exp_neg_q16_to_q24(-w_clamp);
    if (lam_q24 < 262144LL) {
        int64_t lam2_q24 = ashr64(lam_q24 * lam_q24 + (1LL << 23), 24);
        return ARKON_Q24_ONE - lam_q24 + ashr64(lam2_q24 + 1LL, 1);
    }
    return arkon_exp_neg_q16_to_q24(ashr64(lam_q24 + 128LL, 8));
}

static inline int64_t relu2_q16_cap250(int64_t x_q16) {
    if (x_q16 <= 0LL) return 0LL;
    int64_t r = (x_q16 > 250LL * ARKON_Q16_ONE) ? (250LL * ARKON_Q16_ONE) : x_q16;
    return ashr64(r * r + (1LL << 15), 16);
}

/* ============================================================================
 * 3. Integer LayerNorm, L2-Norm & Dual-Slice INT8xINT8->INT32 Projections
 * ============================================================================ */

static int ilog2_pow2(int d) {
    int p = 0;
    while ((1 << p) < d) ++p;
    return p;
}

static void int_layernorm_q16(
    const int64_t* __restrict__ x_q16,
    int d,
    const int32_t* __restrict__ w_q16,
    const int32_t* __restrict__ b_q16,
    int64_t eps_q32,
    int64_t* __restrict__ d_sc_scratch,
    int64_t* __restrict__ out_q16
) {
    int64_t sum_x = 0LL;
    for (int i = 0; i < d; ++i) sum_x += x_q16[i];

    int is_pow2 = ((d & (d - 1)) == 0);
    int p = is_pow2 ? ilog2_pow2(d) : 0;
    int64_t inv_d_q32 = is_pow2 ? 0LL : (int64_t)(((1ULL << 33) / (uint64_t)d + 1ULL) >> 1);

    int64_t mean_x;
    if (is_pow2) {
        mean_x = (p > 0) ? ashr64(sum_x + shl64(1LL, p - 1), p) : sum_x;
    } else {
        int64_t sum_hi = ashr64(sum_x, 32);
        int64_t sum_lo = sum_x & 0xFFFFFFFFLL;
        mean_x = sum_hi * inv_d_q32 + ashr64(sum_lo * inv_d_q32 + (1LL << 31), 32);
    }

    int64_t max_d = 0LL;
    for (int i = 0; i < d; ++i) {
        int64_t ad = iabs64(x_q16[i] - mean_x);
        if (ad > max_d) max_d = ad;
    }
    int64_t pre_sh = (max_d >= (1LL << 22)) ? 8LL : 0LL;

    arkon_i128 sq_sum128 = (arkon_i128)0;
    for (int i = 0; i < d; ++i) {
        int64_t ds = round_rshift_var(x_q16[i] - mean_x, pre_sh);
        d_sc_scratch[i] = ds;
        sq_sum128 += (arkon_i128)ds * (arkon_i128)ds;
    }
    int64_t sq_sum = sat_i128_to_i64(sq_sum128);

    int64_t var_sc;
    if (is_pow2) {
        int64_t bias_v = shl64(1LL, (p > 0) ? (p - 1) : 0);
        var_sc = ashr64(sq_sum + bias_v, p);
    } else {
        int64_t sq_hi = ashr64(sq_sum, 32);
        int64_t sq_lo = sq_sum & 0xFFFFFFFFLL;
        var_sc = sq_hi * inv_d_q32 + ashr64(sq_lo * inv_d_q32 + (1LL << 31), 32);
    }

    int64_t eps_sc = eps_q32;
    if (pre_sh > 0LL) {
        int64_t e_sh = ashr64(eps_q32, 16);
        eps_sc = (e_sh > 1LL) ? e_sh : 1LL;
    }
    int64_t inv_std_q24 = arkon_inv_sqrt_q32_to_q24(var_sc + eps_sc);

    for (int i = 0; i < d; ++i) {
        int64_t norm_q16 = ashr64(d_sc_scratch[i] * inv_std_q24 + (1LL << 23), 24);
        int64_t scaled   = ashr64(norm_q16 * (int64_t)w_q16[i] + (1LL << 15), 16);
        out_q16[i]       = scaled + (int64_t)b_q16[i];
    }
}

static void int_l2_normalize_hd(const int32_t* __restrict__ x_in, int hd, int64_t* __restrict__ out_hd) {
    int64_t max_x = 0LL;
    for (int j = 0; j < hd; ++j) {
        int64_t ax = iabs64((int64_t)x_in[j]);
        if (ax > max_x) max_x = ax;
    }
    int64_t pre_sh = (max_x >= (1LL << 22)) ? 8LL : 0LL;
    int64_t x_sc[128];
    int64_t n2_q32 = 0LL;
    for (int j = 0; j < hd; ++j) {
        int64_t xs = round_rshift_var((int64_t)x_in[j], pre_sh);
        x_sc[j] = xs;
        n2_q32 += xs * xs;
    }
    if (n2_q32 == 0LL) {
        for (int j = 0; j < hd; ++j) out_hd[j] = 0LL;
        return;
    }
    int64_t inv_n_q24 = arkon_inv_sqrt_q32_to_q24(n2_q32);
    for (int j = 0; j < hd; ++j) {
        int32_t v32 = (int32_t)ashr64(x_sc[j] * inv_n_q24 + (1LL << 23), 24);
        out_hd[j] = (int64_t)v32;
    }
}

static int64_t quantize_act_dual_int8(
    const int64_t* __restrict__ x_q16,
    int d_in,
    int8_t* __restrict__ x_hi,
    int8_t* __restrict__ x_lo
) {
    int64_t m = 0LL;
    for (int i = 0; i < d_in; ++i) {
        int64_t ax = iabs64(x_q16[i]);
        if (ax > m) m = ax;
    }
    int64_t b = 1LL;
    for (int bit = 1; bit < 14; ++bit) {
        int64_t thresh = 16319LL >> (14 - bit);
        if (m > thresh) b = (int64_t)(bit + 1);
    }
    for (int bit = 14; bit < 38; ++bit) {
        int64_t thresh = shl64(16319LL, bit - 14);
        if (m > thresh) b = (int64_t)(bit + 1);
    }
    if (b < 14LL) {
        int lsh = (int)(14LL - b);
        for (int i = 0; i < d_in; ++i) {
            int64_t xn = shl64(x_q16[i], lsh);
            int64_t xh = ashr64(xn + 64LL, 7);
            if (xh > 127LL) xh = 127LL;
            if (xh < -127LL) xh = -127LL;
            int64_t xl = xn - shl64(xh, 7);
            if (xl > 127LL) xl = 127LL;
            if (xl < -127LL) xl = -127LL;
            x_hi[i] = (int8_t)xh;
            x_lo[i] = (int8_t)xl;
        }
    } else {
        int64_t rsh = b - 14LL;
        for (int i = 0; i < d_in; ++i) {
            int64_t xn = round_rshift_var(x_q16[i], rsh);
            int64_t xh = ashr64(xn + 64LL, 7);
            if (xh > 127LL) xh = 127LL;
            if (xh < -127LL) xh = -127LL;
            int64_t xl = xn - shl64(xh, 7);
            if (xl > 127LL) xl = 127LL;
            if (xl < -127LL) xl = -127LL;
            x_hi[i] = (int8_t)xh;
            x_lo[i] = (int8_t)xl;
        }
    }
    return b;
}


static int resolve_arkon_threads(int d_out) {
    if (d_out < 512) return 1;
    const char* env_t = getenv("ARKON_THREADS");
    if (env_t && env_t[0] != '\0') {
        long v = strtol(env_t, NULL, 10);
        if (v <= 1L) return 1;
        if (v > (long)ARKON_MAX_THREADS) return ARKON_MAX_THREADS;
        return (int)v;
    }
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long ncpu = (long)si.dwNumberOfProcessors;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (ncpu <= 1L) return 1;
    if (ncpu > 8L) ncpu = 8L;
    return (int)ncpu;
}

typedef struct {
    int B;
    int d_in;
    int d_out;
    int j0;
    int j1;
    int skip_zero;
    const int8_t* x_hi_mat;      /* [B * d_in] */
    const int8_t* x_lo_mat;      /* [B * d_in] */
    const int64_t* b_scales;     /* [B] */
    const int8_t* w_i8;          /* [d_in * d_out] */
    const int64_t* w_mult_q24;   /* [d_out] */
    const int64_t* w_rshift;     /* [d_out] */
    int32_t* acc_hi_mat;         /* [B * d_out] */
    int32_t* acc_lo_mat;         /* [B * d_out] */
    int64_t* out_mat_q16;        /* [B * d_out] */
} ArkonGemmTileWorkerArgs;

static void gemm_dual_int8_tile_exec(const ArkonGemmTileWorkerArgs* a) {
    const int B     = a->B;
    const int d_in  = a->d_in;
    const int d_out = a->d_out;
    const int j0    = a->j0;
    const int j1    = a->j1;
    const int len_j = j1 - j0;
    if (len_j <= 0) return;

    for (int b = 0; b < B; ++b) {
        memset(a->acc_hi_mat + (size_t)b * (size_t)d_out + (size_t)j0, 0, (size_t)len_j * sizeof(int32_t));
        memset(a->acc_lo_mat + (size_t)b * (size_t)d_out + (size_t)j0, 0, (size_t)len_j * sizeof(int32_t));
    }

    int act_idx[ARKON_TILE_TOKENS_MAX];
    int32_t act_xh[ARKON_TILE_TOKENS_MAX];
    int32_t act_xl[ARKON_TILE_TOKENS_MAX];

    if (a->skip_zero) {
        for (int k = 0; k < d_in; ++k) {
            int n_act = 0;
            for (int b = 0; b < B; ++b) {
                int32_t xh = (int32_t)a->x_hi_mat[(size_t)b * (size_t)d_in + (size_t)k];
                int32_t xl = (int32_t)a->x_lo_mat[(size_t)b * (size_t)d_in + (size_t)k];
                if ((xh | xl) != 0) {
                    act_idx[n_act] = b;
                    act_xh[n_act]  = xh;
                    act_xl[n_act]  = xl;
                    n_act += 1;
                }
            }
            if (n_act == 0) continue;
            const int8_t* __restrict__ w_row = a->w_i8 + (size_t)k * (size_t)d_out + (size_t)j0;
            for (int m = 0; m < n_act; ++m) {
                const int b = act_idx[m];
                const int32_t xh = act_xh[m];
                const int32_t xl = act_xl[m];
                int32_t* __restrict__ ah = a->acc_hi_mat + (size_t)b * (size_t)d_out + (size_t)j0;
                int32_t* __restrict__ al = a->acc_lo_mat + (size_t)b * (size_t)d_out + (size_t)j0;
                int jj = 0;
                for (; jj + 4 <= len_j; jj += 4) {
                    int32_t w0 = (int32_t)w_row[jj + 0];
                    int32_t w1 = (int32_t)w_row[jj + 1];
                    int32_t w2 = (int32_t)w_row[jj + 2];
                    int32_t w3 = (int32_t)w_row[jj + 3];
                    ah[jj + 0] += xh * w0; al[jj + 0] += xl * w0;
                    ah[jj + 1] += xh * w1; al[jj + 1] += xl * w1;
                    ah[jj + 2] += xh * w2; al[jj + 2] += xl * w2;
                    ah[jj + 3] += xh * w3; al[jj + 3] += xl * w3;
                }
                for (; jj < len_j; ++jj) {
                    int32_t wv = (int32_t)w_row[jj];
                    ah[jj] += xh * wv;
                    al[jj] += xl * wv;
                }
            }
        }
    } else {
        for (int k = 0; k < d_in; ++k) {
            const int8_t* __restrict__ w_row = a->w_i8 + (size_t)k * (size_t)d_out + (size_t)j0;
            for (int b = 0; b < B; ++b) {
                const int32_t xh = (int32_t)a->x_hi_mat[(size_t)b * (size_t)d_in + (size_t)k];
                const int32_t xl = (int32_t)a->x_lo_mat[(size_t)b * (size_t)d_in + (size_t)k];
                int32_t* __restrict__ ah = a->acc_hi_mat + (size_t)b * (size_t)d_out + (size_t)j0;
                int32_t* __restrict__ al = a->acc_lo_mat + (size_t)b * (size_t)d_out + (size_t)j0;
                int jj = 0;
                for (; jj + 4 <= len_j; jj += 4) {
                    int32_t w0 = (int32_t)w_row[jj + 0];
                    int32_t w1 = (int32_t)w_row[jj + 1];
                    int32_t w2 = (int32_t)w_row[jj + 2];
                    int32_t w3 = (int32_t)w_row[jj + 3];
                    ah[jj + 0] += xh * w0; al[jj + 0] += xl * w0;
                    ah[jj + 1] += xh * w1; al[jj + 1] += xl * w1;
                    ah[jj + 2] += xh * w2; al[jj + 2] += xl * w2;
                    ah[jj + 3] += xh * w3; al[jj + 3] += xl * w3;
                }
                for (; jj < len_j; ++jj) {
                    int32_t wv = (int32_t)w_row[jj];
                    ah[jj] += xh * wv;
                    al[jj] += xl * wv;
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        const int64_t base_sh = 38LL - a->b_scales[b];
        const int32_t* __restrict__ ah = a->acc_hi_mat + (size_t)b * (size_t)d_out;
        const int32_t* __restrict__ al = a->acc_lo_mat + (size_t)b * (size_t)d_out;
        int64_t* __restrict__ out_row  = a->out_mat_q16 + (size_t)b * (size_t)d_out;
        for (int j = j0; j < j1; ++j) {
            int64_t acc_14b = shl64((int64_t)ah[j], 7) + (int64_t)al[j];
            arkon_i128 prod = (arkon_i128)acc_14b * (arkon_i128)a->w_mult_q24[j];
            out_row[j]      = round_rshift_i128(prod, base_sh + a->w_rshift[j]);
        }
    }
}

/* --- v1.0.7 Persistent Cross-Platform Zero-Float Worker Pool (`POSIX` + `Win32`) --- */
typedef struct {
    int worker_slot;    /* 1 .. ARKON_MAX_THREADS - 1 */
    uint64_t spawn_gen; /* generation captured while holding g_pool.mtx before job G+1 */
} ArkonWorkerId;

#if defined(_WIN32)
typedef struct {
    INIT_ONCE init_once;
    CRITICAL_SECTION mtx;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE threads[ARKON_MAX_THREADS];
    ArkonWorkerId ids[ARKON_MAX_THREADS];
    int spawned_workers; /* number of live background threads (slots 1..spawned_workers) */
    uint64_t generation;
    int active_tasks;
    int remaining;
    ArkonGemmTileWorkerArgs tasks[ARKON_MAX_THREADS];
} ArkonThreadPool;

static ArkonThreadPool g_pool = { INIT_ONCE_STATIC_INIT };

static BOOL CALLBACK arkon_pool_init_win32(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_pool.mtx);
    InitializeConditionVariable(&g_pool.cv_start);
    InitializeConditionVariable(&g_pool.cv_done);
    g_pool.spawned_workers = 0;
    g_pool.generation = 0ULL;
    g_pool.active_tasks = 0;
    g_pool.remaining = 0;
    return TRUE;
}

static DWORD WINAPI arkon_pool_worker_win32(LPVOID arg) {
    const ArkonWorkerId* wid = (const ArkonWorkerId*)arg;
    const int slot = wid->worker_slot;
    uint64_t seen_gen = wid->spawn_gen;
    EnterCriticalSection(&g_pool.mtx);
    for (;;) {
        while (g_pool.generation == seen_gen) {
            SleepConditionVariableCS(&g_pool.cv_start, &g_pool.mtx, INFINITE);
        }
        seen_gen = g_pool.generation;
        int has_task = (slot < g_pool.active_tasks);
        ArkonGemmTileWorkerArgs local_task;
        if (has_task) local_task = g_pool.tasks[slot];
        LeaveCriticalSection(&g_pool.mtx);

        if (has_task) {
            gemm_dual_int8_tile_exec(&local_task);
            EnterCriticalSection(&g_pool.mtx);
            g_pool.remaining -= 1;
            if (g_pool.remaining == 0) {
                WakeAllConditionVariable(&g_pool.cv_done);
            }
        } else {
            EnterCriticalSection(&g_pool.mtx);
        }
    }
    return 0;
}

static void arkon_dispatch_gemm_pool(const ArkonGemmTileWorkerArgs* wargs, int spawned) {
    InitOnceExecuteOnce(&g_pool.init_once, arkon_pool_init_win32, NULL, NULL);
    EnterCriticalSection(&g_pool.mtx);
    while (g_pool.spawned_workers < spawned - 1) {
        int next_slot = g_pool.spawned_workers + 1;
        g_pool.ids[next_slot].worker_slot = next_slot;
        g_pool.ids[next_slot].spawn_gen = g_pool.generation;
        HANDLE h = CreateThread(NULL, 0, arkon_pool_worker_win32, &g_pool.ids[next_slot], 0, NULL);
        if (!h) break;
        g_pool.threads[next_slot] = h;
        g_pool.spawned_workers = next_slot;
    }
    int eff_spawned = (g_pool.spawned_workers + 1 < spawned) ? (g_pool.spawned_workers + 1) : spawned;
    for (int t = 1; t < eff_spawned; ++t) {
        g_pool.tasks[t] = wargs[t];
    }
    g_pool.active_tasks = eff_spawned;
    g_pool.remaining = eff_spawned - 1;
    if (eff_spawned > 1) {
        g_pool.generation += 1ULL;
        WakeAllConditionVariable(&g_pool.cv_start);
    }
    LeaveCriticalSection(&g_pool.mtx);

    gemm_dual_int8_tile_exec(&wargs[0]);
    for (int t = eff_spawned; t < spawned; ++t) {
        gemm_dual_int8_tile_exec(&wargs[t]);
    }

    if (eff_spawned > 1) {
        EnterCriticalSection(&g_pool.mtx);
        while (g_pool.remaining > 0) {
            SleepConditionVariableCS(&g_pool.cv_done, &g_pool.mtx, INFINITE);
        }
        LeaveCriticalSection(&g_pool.mtx);
    }
}
#else
typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t threads[ARKON_MAX_THREADS];
    ArkonWorkerId ids[ARKON_MAX_THREADS];
    int spawned_workers;
    uint64_t generation;
    int active_tasks;
    int remaining;
    ArkonGemmTileWorkerArgs tasks[ARKON_MAX_THREADS];
} ArkonThreadPool;

static ArkonThreadPool g_pool = {
    PTHREAD_MUTEX_INITIALIZER,
    PTHREAD_COND_INITIALIZER,
    PTHREAD_COND_INITIALIZER,
    {0}, {{0, 0ULL}}, 0, 0ULL, 0, 0, {{0}}
};

static void* arkon_pool_worker_posix(void* arg) {
    const ArkonWorkerId* wid = (const ArkonWorkerId*)arg;
    const int slot = wid->worker_slot;
    uint64_t seen_gen = wid->spawn_gen;
    pthread_mutex_lock(&g_pool.mtx);
    for (;;) {
        while (g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mtx);
        }
        seen_gen = g_pool.generation;
        int has_task = (slot < g_pool.active_tasks);
        ArkonGemmTileWorkerArgs local_task;
        if (has_task) local_task = g_pool.tasks[slot];
        pthread_mutex_unlock(&g_pool.mtx);

        if (has_task) {
            gemm_dual_int8_tile_exec(&local_task);
            pthread_mutex_lock(&g_pool.mtx);
            g_pool.remaining -= 1;
            if (g_pool.remaining == 0) {
                pthread_cond_signal(&g_pool.cv_done);
            }
        } else {
            pthread_mutex_lock(&g_pool.mtx);
        }
    }
    return NULL;
}

static void arkon_dispatch_gemm_pool(const ArkonGemmTileWorkerArgs* wargs, int spawned) {
    pthread_mutex_lock(&g_pool.mtx);
    while (g_pool.spawned_workers < spawned - 1) {
        int next_slot = g_pool.spawned_workers + 1;
        g_pool.ids[next_slot].worker_slot = next_slot;
        g_pool.ids[next_slot].spawn_gen = g_pool.generation;
        if (pthread_create(&g_pool.threads[next_slot], NULL, arkon_pool_worker_posix, &g_pool.ids[next_slot]) != 0) {
            break;
        }
        g_pool.spawned_workers = next_slot;
    }
    int eff_spawned = (g_pool.spawned_workers + 1 < spawned) ? (g_pool.spawned_workers + 1) : spawned;
    for (int t = 1; t < eff_spawned; ++t) {
        g_pool.tasks[t] = wargs[t];
    }
    g_pool.active_tasks = eff_spawned;
    g_pool.remaining = eff_spawned - 1;
    if (eff_spawned > 1) {
        g_pool.generation += 1ULL;
        pthread_cond_broadcast(&g_pool.cv_start);
    }
    pthread_mutex_unlock(&g_pool.mtx);

    gemm_dual_int8_tile_exec(&wargs[0]);
    for (int t = eff_spawned; t < spawned; ++t) {
        gemm_dual_int8_tile_exec(&wargs[t]);
    }

    if (eff_spawned > 1) {
        pthread_mutex_lock(&g_pool.mtx);
        while (g_pool.remaining > 0) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mtx);
        }
        pthread_mutex_unlock(&g_pool.mtx);
    }
}
#endif

static int64_t gemm_dual_int8_tiled_to_q16(
    const int64_t* __restrict__ x_batch_q16,
    int B,
    int d_in,
    const int8_t* __restrict__ w_i8,
    const int64_t* __restrict__ w_mult_q24,
    const int64_t* __restrict__ w_rshift,
    int d_out,
    int skip_zero,
    int8_t* __restrict__ x_hi_mat,
    int8_t* __restrict__ x_lo_mat,
    int32_t* __restrict__ acc_hi_mat,
    int32_t* __restrict__ acc_lo_mat,
    int64_t* __restrict__ out_batch_q16
) {
    int64_t b_scales[ARKON_TILE_TOKENS_MAX];
    int64_t active_rows_sum = 0LL;
    for (int b = 0; b < B; ++b) {
        int8_t* xh_b = x_hi_mat + (size_t)b * (size_t)d_in;
        int8_t* xl_b = x_lo_mat + (size_t)b * (size_t)d_in;
        b_scales[b] = quantize_act_dual_int8(x_batch_q16 + (size_t)b * (size_t)d_in, d_in, xh_b, xl_b);
        if (skip_zero) {
            int32_t act_b = 0;
            for (int k = 0; k < d_in; ++k) {
                if (((int32_t)xh_b[k] | (int32_t)xl_b[k]) != 0) act_b += 1;
            }
            active_rows_sum += (int64_t)act_b;
        } else {
            active_rows_sum += (int64_t)d_in;
        }
    }
    int n_threads = resolve_arkon_threads(d_out);
    if ((size_t)B * (size_t)d_in * (size_t)d_out < (size_t)(1u << 19)) {
        n_threads = 1;
    }
    if (n_threads > 1) {
        int chunk_j = ((d_out / n_threads + 15) / 16) * 16;
        if (chunk_j < 64) chunk_j = 64;
        ArkonGemmTileWorkerArgs wargs[ARKON_MAX_THREADS];
        int spawned = 0;
        int cur_j = 0;
        for (int t = 0; t < n_threads && cur_j < d_out; ++t) {
            int nxt_j = (t == n_threads - 1) ? d_out : (cur_j + chunk_j);
            if (nxt_j > d_out) nxt_j = d_out;
            wargs[spawned].B           = B;
            wargs[spawned].d_in        = d_in;
            wargs[spawned].d_out       = d_out;
            wargs[spawned].j0          = cur_j;
            wargs[spawned].j1          = nxt_j;
            wargs[spawned].skip_zero   = skip_zero;
            wargs[spawned].x_hi_mat    = x_hi_mat;
            wargs[spawned].x_lo_mat    = x_lo_mat;
            wargs[spawned].b_scales    = b_scales;
            wargs[spawned].w_i8        = w_i8;
            wargs[spawned].w_mult_q24  = w_mult_q24;
            wargs[spawned].w_rshift    = w_rshift;
            wargs[spawned].acc_hi_mat  = acc_hi_mat;
            wargs[spawned].acc_lo_mat  = acc_lo_mat;
            wargs[spawned].out_mat_q16 = out_batch_q16;
            cur_j = nxt_j;
            spawned += 1;
        }
        if (spawned > 1) {
            arkon_dispatch_gemm_pool(wargs, spawned);
            return active_rows_sum;
        }
    }
    ArkonGemmTileWorkerArgs single_arg;
    single_arg.B           = B;
    single_arg.d_in        = d_in;
    single_arg.d_out       = d_out;
    single_arg.j0          = 0;
    single_arg.j1          = d_out;
    single_arg.skip_zero   = skip_zero;
    single_arg.x_hi_mat    = x_hi_mat;
    single_arg.x_lo_mat    = x_lo_mat;
    single_arg.b_scales    = b_scales;
    single_arg.w_i8        = w_i8;
    single_arg.w_mult_q24  = w_mult_q24;
    single_arg.w_rshift    = w_rshift;
    single_arg.acc_hi_mat  = acc_hi_mat;
    single_arg.acc_lo_mat  = acc_lo_mat;
    single_arg.out_mat_q16 = out_batch_q16;
    gemm_dual_int8_tile_exec(&single_arg);
    return active_rows_sum;
}

static int32_t gemv_dual_int8_to_q16(
    const int64_t* __restrict__ x_q16,
    int d_in,
    const int8_t* __restrict__ w_i8,
    const int64_t* __restrict__ w_mult_q24,
    const int64_t* __restrict__ w_rshift,
    int d_out,
    int skip_zero,
    int8_t* __restrict__ x_hi_buf,
    int8_t* __restrict__ x_lo_buf,
    int32_t* __restrict__ acc_hi,
    int32_t* __restrict__ acc_lo,
    int64_t* __restrict__ out_q16
) {
    return (int32_t)gemm_dual_int8_tiled_to_q16(
        x_q16, 1, d_in, w_i8, w_mult_q24, w_rshift, d_out, skip_zero,
        x_hi_buf, x_lo_buf, acc_hi, acc_lo, out_q16
    );
}

static void gemv_dual_act_dual_weight_to_q16(
    const int64_t* __restrict__ x_q16,
    int d_in,
    const int8_t* __restrict__ w_hi_i8,
    const int8_t* __restrict__ w_lo_i8,
    const int64_t* __restrict__ w_mult_q24,
    const int64_t* __restrict__ w_rshift,
    int d_out,
    int8_t* __restrict__ x_hi_buf,
    int8_t* __restrict__ x_lo_buf,
    int32_t* __restrict__ acc4_buf, /* [4 * d_out] */
    int64_t* __restrict__ out_q16
) {
    int64_t b = quantize_act_dual_int8(x_q16, d_in, x_hi_buf, x_lo_buf);
    int32_t* __restrict__ hh = acc4_buf;
    int32_t* __restrict__ hl = acc4_buf + d_out;
    int32_t* __restrict__ lh = acc4_buf + 2 * d_out;
    int32_t* __restrict__ ll = acc4_buf + 3 * d_out;
    memset(acc4_buf, 0, (size_t)(4 * d_out) * sizeof(int32_t));

    for (int k = 0; k < d_in; ++k) {
        int32_t xh = (int32_t)x_hi_buf[k];
        int32_t xl = (int32_t)x_lo_buf[k];
        if ((xh | xl) == 0) continue;
        const int8_t* __restrict__ wh_row = w_hi_i8 + (size_t)k * (size_t)d_out;
        const int8_t* __restrict__ wl_row = w_lo_i8 + (size_t)k * (size_t)d_out;
        for (int j = 0; j < d_out; ++j) {
            int32_t wh = (int32_t)wh_row[j];
            int32_t wl = (int32_t)wl_row[j];
            hh[j] += xh * wh;
            hl[j] += xh * wl;
            lh[j] += xl * wh;
            ll[j] += xl * wl;
        }
    }

    int64_t base_sh = 38LL - b;
    for (int j = 0; j < d_out; ++j) {
        int64_t acc_21b = shl64((int64_t)hh[j], 14)
                        + shl64((int64_t)hl[j] + (int64_t)lh[j], 7)
                        + (int64_t)ll[j];
        arkon_i128 prod = (arkon_i128)acc_21b * (arkon_i128)w_mult_q24[j];
        out_q16[j]      = round_rshift_i128(prod, base_sh + w_rshift[j]);
    }
}

/* ============================================================================
 * 4. Public C-ABI Structs & Layer Context State
 * ============================================================================ */

typedef struct {
    int32_t layer_idx;
    int32_t is_l0;
    int32_t d_model;
    int32_t c_att;
    int32_t n_head;
    int32_t ffn_dim;
    int32_t lora_rank_w;
    int32_t lora_rank_a;
    int32_t lora_rank_g;
    int32_t lora_rank_v;
    int32_t has_miss;
    int32_t miss_rank;

    const int32_t* ln1_w_q16;
    const int32_t* ln1_b_q16;
    const int32_t* ln2_w_q16;
    const int32_t* ln2_b_q16;

    const int32_t* x_r_q16;
    const int32_t* x_w_q16;
    const int32_t* x_k_q16;
    const int32_t* x_v_q16;
    const int32_t* x_a_q16;
    const int32_t* x_g_q16;
    const int32_t* ffn_x_k_q16;

    const int32_t* w0_eff_q16;
    const int32_t* a0_eff_q16;
    const int32_t* slow_k_mult_q16;
    const int32_t* k_k_q16;
    const int32_t* k_a_q16;
    const int32_t* r_k_q16;
    const int32_t* ln_x_w_q16;
    const int32_t* ln_x_b_q16;
    const int32_t* v0_q16;

    const int8_t*  w_r_i8;   const int64_t* w_r_mult_q24;   const int64_t* w_r_rshift;
    const int8_t*  w_k_i8;   const int64_t* w_k_mult_q24;   const int64_t* w_k_rshift;
    const int8_t*  w_v_i8;   const int64_t* w_v_mult_q24;   const int64_t* w_v_rshift;
    const int8_t*  w_o_i8;   const int64_t* w_o_mult_q24;   const int64_t* w_o_rshift;
    const int8_t*  w_fk_i8;  const int64_t* w_fk_mult_q24;  const int64_t* w_fk_rshift;
    const int8_t*  w_fv_i8;  const int64_t* w_fv_mult_q24;  const int64_t* w_fv_rshift;

    const int8_t*  mb_r_hi_i8;  const int8_t* mb_r_lo_i8;  const int64_t* mb_r_mult_q24;  const int64_t* mb_r_rshift;
    const int8_t*  mb_k_hi_i8;  const int8_t* mb_k_lo_i8;  const int64_t* mb_k_mult_q24;  const int64_t* mb_k_rshift;
    const int8_t*  mb_v_hi_i8;  const int8_t* mb_v_lo_i8;  const int64_t* mb_v_mult_q24;  const int64_t* mb_v_rshift;
    const int8_t*  mb_o_hi_i8;  const int8_t* mb_o_lo_i8;  const int64_t* mb_o_mult_q24;  const int64_t* mb_o_rshift;
    const int8_t*  mb_fk_hi_i8; const int8_t* mb_fk_lo_i8; const int64_t* mb_fk_mult_q24; const int64_t* mb_fk_rshift;
    const int8_t*  mb_fv_hi_i8; const int8_t* mb_fv_lo_i8; const int64_t* mb_fv_mult_q24; const int64_t* mb_fv_rshift;

    const int8_t*  w1_hi_i8; const int8_t* w1_lo_i8; const int64_t* w1_mult_q24; const int64_t* w1_rshift;
    const int8_t*  w2_hi_i8; const int8_t* w2_lo_i8; const int64_t* w2_mult_q24; const int64_t* w2_rshift;
    const int8_t*  a1_hi_i8; const int8_t* a1_lo_i8; const int64_t* a1_mult_q24; const int64_t* a1_rshift;
    const int8_t*  a2_hi_i8; const int8_t* a2_lo_i8; const int64_t* a2_mult_q24; const int64_t* a2_rshift;
    const int8_t*  g1_hi_i8; const int8_t* g1_lo_i8; const int64_t* g1_mult_q24; const int64_t* g1_rshift;
    const int8_t*  g2_hi_i8; const int8_t* g2_lo_i8; const int64_t* g2_mult_q24; const int64_t* g2_rshift;
    const int8_t*  v1_hi_i8; const int8_t* v1_lo_i8; const int64_t* v1_mult_q24; const int64_t* v1_rshift;
    const int8_t*  v2_hi_i8; const int8_t* v2_lo_i8; const int64_t* v2_mult_q24; const int64_t* v2_rshift;
} ArkonQ1418LayerParams;

typedef struct {
    int32_t active_ffn_rows;
    int32_t total_ffn_rows;
    int32_t skipped_ffn_rows;
    int32_t bound_plug_rank;
    int64_t bytes_read_wval;
    int64_t step_count;
} ArkonHalQ1418Stats;

typedef struct {
    const int32_t* w_q16; /* [c_att] */
    const int64_t* k_q16; /* [c_att] */
    const int64_t* v_q16; /* [c_att] */
    const int32_t* a_q16; /* [c_att] */
} ArkonShermanMorrisonTokenQ16;

typedef struct {
    int initialized;
    ArkonQ1418LayerParams p;

    int32_t* wkv_q18;          /* 64B-aligned [n_head * 64 * 64] */
    int32_t* wkv_snap_q18;     /* 64B-aligned [n_head * 64 * 64] */
    int64_t* att_prev_q16;     /* 64B-aligned [d_model] */
    int64_t* ffn_prev_q16;     /* 64B-aligned [d_model] */
    int64_t* att_snap_q16;     /* 64B-aligned [d_model] */
    int64_t* ffn_snap_q16;     /* 64B-aligned [d_model] */

    /* Bound zero-copy 64B-aligned ARKHAL01 .arkplug FP16 slice [plug_rank, d_model] */
    int32_t         plug_rank;
    int32_t         plug_gate_q16;
    const uint16_t* plug_pfv_fp16;

    /* Last token factors retained for O(1) Sherman-Morrison 1-step un-reading */
    int32_t* last_w_q16;       /* [c_att] */
    int64_t* last_k_q16;       /* [c_att] */
    int64_t* last_v_q16;       /* [c_att] */
    int32_t* last_a_q16;       /* [c_att] */
    int      has_last_factors;

    /* Pre-allocated 64B-aligned scratch slab (0 mallocs inside arkon_hal_step_q14_18!) */
    int64_t* scratch_i64;
    int32_t* scratch_i32;
    int8_t*  scratch_i8;
    int64_t  step_count;
    int64_t  step_snap_count;
} ArkonQ1418Slot;

static ArkonQ1418Slot g_slots[ARKON_MAX_LAYER_SLOTS];

static void free_slot(ArkonQ1418Slot* s) {
    if (!s->initialized) return;
    free_aligned64(s->wkv_q18);
    free_aligned64(s->wkv_snap_q18);
    free_aligned64(s->att_prev_q16);
    free_aligned64(s->ffn_prev_q16);
    free_aligned64(s->att_snap_q16);
    free_aligned64(s->ffn_snap_q16);
    free_aligned64(s->last_w_q16);
    free_aligned64(s->last_k_q16);
    free_aligned64(s->last_v_q16);
    free_aligned64(s->last_a_q16);
    free_aligned64(s->scratch_i64);
    free_aligned64(s->scratch_i32);
    free_aligned64(s->scratch_i8);
    memset(s, 0, sizeof(*s));
}

/* ============================================================================
 * ABI Function #1: `arkon_hal_load_base`
 * ============================================================================ */
ARKON_API int32_t arkon_hal_load_base(int32_t layer_slot, const ArkonQ1418LayerParams* params) {
    if (layer_slot < 0 || layer_slot >= ARKON_MAX_LAYER_SLOTS || !params) return -1;
    if (params->d_model <= 0 || params->d_model > 32768 || params->c_att <= 0 || params->c_att > 32768) return -2;
    if (params->n_head <= 0 || params->n_head > 512 || params->ffn_dim <= 0 || params->ffn_dim > 131072) return -2;
    if (params->lora_rank_w < 0 || params->lora_rank_w > 2048 || params->lora_rank_a < 0 || params->lora_rank_a > 2048 ||
        params->lora_rank_g < 0 || params->lora_rank_g > 2048 || params->lora_rank_v < 0 || params->lora_rank_v > 2048) return -2;
    int32_t hd_chk = params->c_att / params->n_head;
    if ((hd_chk != 64 && hd_chk != 128) || (params->n_head * hd_chk != params->c_att)) return -3;
    /* Verify strict 64-byte alignment on primary INT8 weight banks */
    if (((uintptr_t)params->w_r_i8 % 64u) != 0u || ((uintptr_t)params->w_fv_i8 % 64u) != 0u) return -4;

    ArkonQ1418Slot* s = &g_slots[layer_slot];
    if (s->initialized) free_slot(s);

    s->p = *params;
    size_t hd_sz = (size_t)hd_chk;
    size_t st_elems = (size_t)params->n_head * hd_sz * hd_sz;
    size_t dm = (size_t)params->d_model;
    size_t ca = (size_t)params->c_att;
    size_t ff = (size_t)params->ffn_dim;
    size_t max_dim = dm;
    if (ca > max_dim) max_dim = ca;
    if (ff > max_dim) max_dim = ff;
    if (512u > max_dim) max_dim = 512u;

    s->wkv_q18      = (int32_t*)alloc_aligned64(st_elems * sizeof(int32_t));
    s->wkv_snap_q18 = (int32_t*)alloc_aligned64(st_elems * sizeof(int32_t));
    s->att_prev_q16 = (int64_t*)alloc_aligned64(dm * sizeof(int64_t));
    s->ffn_prev_q16 = (int64_t*)alloc_aligned64(dm * sizeof(int64_t));
    s->att_snap_q16 = (int64_t*)alloc_aligned64(dm * sizeof(int64_t));
    s->ffn_snap_q16 = (int64_t*)alloc_aligned64(dm * sizeof(int64_t));
    s->last_w_q16   = (int32_t*)alloc_aligned64(ca * sizeof(int32_t));
    s->last_k_q16   = (int64_t*)alloc_aligned64(ca * sizeof(int64_t));
    s->last_v_q16   = (int64_t*)alloc_aligned64(ca * sizeof(int64_t));
    s->last_a_q16   = (int32_t*)alloc_aligned64(ca * sizeof(int32_t));

    /* Scratch capacity: 24 vectors of `max_dim` int64_t + 6 vectors of `max_dim` int32_t + 4 vectors of `max_dim` int8_t */
    s->scratch_i64  = (int64_t*)alloc_aligned64(24u * max_dim * sizeof(int64_t));
    s->scratch_i32  = (int32_t*)alloc_aligned64(6u * max_dim * sizeof(int32_t));
    s->scratch_i8   = (int8_t*)alloc_aligned64(4u * max_dim * sizeof(int8_t));

    if (!s->wkv_q18 || !s->wkv_snap_q18 || !s->att_prev_q16 || !s->ffn_prev_q16 ||
        !s->att_snap_q16 || !s->ffn_snap_q16 || !s->last_w_q16 || !s->last_k_q16 ||
        !s->last_v_q16 || !s->last_a_q16 || !s->scratch_i64 || !s->scratch_i32 || !s->scratch_i8) {
        s->initialized = 1;
        free_slot(s);
        return -5;
    }

    memset(s->wkv_q18, 0, st_elems * sizeof(int32_t));
    memset(s->wkv_snap_q18, 0, st_elems * sizeof(int32_t));
    memset(s->att_prev_q16, 0, dm * sizeof(int64_t));
    memset(s->ffn_prev_q16, 0, dm * sizeof(int64_t));
    memset(s->att_snap_q16, 0, dm * sizeof(int64_t));
    memset(s->ffn_snap_q16, 0, dm * sizeof(int64_t));
    s->plug_rank = 0;
    s->plug_gate_q16 = 0;
    s->plug_pfv_fp16 = NULL;
    s->has_last_factors = 0;
    s->step_count = 0LL;
    s->initialized = 1;
    return 0;
}

/* ============================================================================
 * ABI Function #2: `arkon_hal_bind_adapter_mmap`
 * ============================================================================ */
ARKON_API int32_t arkon_hal_bind_adapter_mmap(
    int32_t layer_slot,
    int32_t plug_rank,
    const uint16_t* plug_pfv_fp16_aligned64,
    int32_t plug_gate_q16
) {
    if (layer_slot < 0 || layer_slot >= ARKON_MAX_LAYER_SLOTS) return -1;
    if (plug_pfv_fp16_aligned64 != NULL && (((uintptr_t)plug_pfv_fp16_aligned64 % 64u) != 0u)) return -3;
    ArkonQ1418Slot* s = &g_slots[layer_slot];
    if (!s->initialized) {
        /* Allow pre-binding pointer audit on cold slot for mmap stress benchmarks */
        s->plug_rank = (plug_pfv_fp16_aligned64 && plug_rank > 0) ? plug_rank : 0;
        s->plug_pfv_fp16 = plug_pfv_fp16_aligned64;
        s->plug_gate_q16 = plug_gate_q16;
        return 0;
    }
    s->plug_rank     = (plug_pfv_fp16_aligned64 && plug_rank > 0) ? plug_rank : 0;
    s->plug_pfv_fp16 = plug_pfv_fp16_aligned64;
    s->plug_gate_q16 = plug_gate_q16;
    return 0;
}

static void miss_proj_step(
    const int64_t* __restrict__ x_q16,
    int d_in,
    const int8_t* __restrict__ w_i8,
    const int64_t* __restrict__ w_mult,
    const int64_t* __restrict__ w_rsh,
    int d_out,
    int has_miss,
    const int8_t* __restrict__ mb_hi,
    const int8_t* __restrict__ mb_lo,
    const int64_t* __restrict__ mb_mult,
    const int64_t* __restrict__ mb_rsh,
    int skip_zero,
    int8_t* __restrict__ x_hi_buf,
    int8_t* __restrict__ x_lo_buf,
    int32_t* __restrict__ acc4_buf,
    int64_t* __restrict__ ym_scratch,
    int64_t* __restrict__ out_q16,
    int32_t* active_rows_out
) {
    int32_t act_r = gemv_dual_int8_to_q16(
        x_q16, d_in, w_i8, w_mult, w_rsh, d_out, skip_zero,
        x_hi_buf, x_lo_buf, acc4_buf, acc4_buf + d_out, out_q16
    );
    if (active_rows_out) *active_rows_out = act_r;
    if (!has_miss || (d_in % 64) != 0) return;

    int64_t xs64[64];
    memset(xs64, 0, sizeof(xs64));
    int groups = d_in / 64;
    for (int g = 0; g < groups; ++g) {
        const int64_t* xg = x_q16 + (size_t)g * 64u;
        for (int r = 0; r < 64; ++r) xs64[r] += xg[r];
    }
    gemv_dual_act_dual_weight_to_q16(
        xs64, 64, mb_hi, mb_lo, mb_mult, mb_rsh, d_out,
        x_hi_buf, x_lo_buf, acc4_buf, ym_scratch
    );
    for (int j = 0; j < d_out; ++j) out_q16[j] += ym_scratch[j];
}

/* ============================================================================
 * ABI Function #3: `arkon_hal_step_q14_18` (`0` Floating-Point Instructions!)
 * ============================================================================ */
ARKON_API int32_t arkon_hal_step_q14_18(
    int32_t layer_slot,
    const int64_t* x_in_q16,
    const int64_t* v_first_in_q16,
    int64_t* x_out_q16,
    int64_t* v_first_out_q16,
    int32_t skip_mode,
    ArkonHalQ1418Stats* stats_out
) {
    if (layer_slot < 0 || layer_slot >= ARKON_MAX_LAYER_SLOTS) return -1;
    ArkonQ1418Slot* s = &g_slots[layer_slot];
    if (!s->initialized || !x_in_q16 || !x_out_q16 || !v_first_out_q16) return -2;

    const ArkonQ1418LayerParams* p = &s->p;
    const int D  = p->d_model;
    const int C  = p->c_att;
    const int H  = p->n_head;
    const int F  = p->ffn_dim;
    const int Rw = p->lora_rank_w;
    const int Ra = p->lora_rank_a;
    const int Rg = p->lora_rank_g;
    const int Rv = p->lora_rank_v;

    size_t max_dim = (size_t)D;
    if ((size_t)C > max_dim) max_dim = (size_t)C;
    if ((size_t)F > max_dim) max_dim = (size_t)F;
    if (512u > max_dim) max_dim = 512u;

    int64_t* ln_x    = s->scratch_i64 + 0u * max_dim;
    int64_t* d_sc    = s->scratch_i64 + 1u * max_dim;
    int64_t* xr      = s->scratch_i64 + 2u * max_dim;
    int64_t* xw      = s->scratch_i64 + 3u * max_dim;
    int64_t* xk      = s->scratch_i64 + 4u * max_dim;
    int64_t* xv      = s->scratch_i64 + 5u * max_dim;
    int64_t* xa      = s->scratch_i64 + 6u * max_dim;
    int64_t* xg      = s->scratch_i64 + 7u * max_dim;
    int64_t* r_vec   = s->scratch_i64 + 8u * max_dim;
    int64_t* k_vec   = s->scratch_i64 + 9u * max_dim;
    int64_t* vr_vec  = s->scratch_i64 + 10u * max_dim;
    int64_t* v_vec   = s->scratch_i64 + 11u * max_dim;
    int64_t* d_q24   = s->scratch_i64 + 12u * max_dim;
    int64_t* a_vec   = s->scratch_i64 + 13u * max_dim;
    int64_t* g_vec   = s->scratch_i64 + 14u * max_dim;
    int64_t* att_out = s->scratch_i64 + 15u * max_dim;
    int64_t* xo      = s->scratch_i64 + 16u * max_dim;
    int64_t* kf      = s->scratch_i64 + 17u * max_dim;
    int64_t* fk      = s->scratch_i64 + 18u * max_dim;
    int64_t* act_f   = s->scratch_i64 + 19u * max_dim;
    int64_t* fv_out  = s->scratch_i64 + 20u * max_dim;
    int64_t* tmp_a   = s->scratch_i64 + 21u * max_dim;
    int64_t* tmp_b   = s->scratch_i64 + 22u * max_dim;
    int64_t* ym_tmp  = s->scratch_i64 + 23u * max_dim;

    int32_t* acc4    = s->scratch_i32;
    int8_t*  x_hi    = s->scratch_i8;
    int8_t*  x_lo    = s->scratch_i8 + max_dim;

    /* 1. LayerNorm 1 + Time-Shift Token Lerp */
    int_layernorm_q16(x_in_q16, D, p->ln1_w_q16, p->ln1_b_q16, ARKON_LN_EPS_1E5_Q32, d_sc, ln_x);
    for (int i = 0; i < D; ++i) {
        int64_t lni = ln_x[i];
        int64_t xxi = s->att_prev_q16[i] - lni;
        s->att_prev_q16[i] = lni;
        xr[i] = lni + ashr64(xxi * (int64_t)p->x_r_q16[i] + (1LL << 15), 16);
        xw[i] = lni + ashr64(xxi * (int64_t)p->x_w_q16[i] + (1LL << 15), 16);
        xk[i] = lni + ashr64(xxi * (int64_t)p->x_k_q16[i] + (1LL << 15), 16);
        xv[i] = lni + ashr64(xxi * (int64_t)p->x_v_q16[i] + (1LL << 15), 16);
        xa[i] = lni + ashr64(xxi * (int64_t)p->x_a_q16[i] + (1LL << 15), 16);
        xg[i] = lni + ashr64(xxi * (int64_t)p->x_g_q16[i] + (1LL << 15), 16);
    }

    /* 2. Receptance, Key (with 48:64 slow_k_mult), Value + v_first gate */
    miss_proj_step(xr, D, p->w_r_i8, p->w_r_mult_q24, p->w_r_rshift, C, p->has_miss,
                   p->mb_r_hi_i8, p->mb_r_lo_i8, p->mb_r_mult_q24, p->mb_r_rshift,
                   0, x_hi, x_lo, acc4, ym_tmp, r_vec, NULL);
    miss_proj_step(xk, D, p->w_k_i8, p->w_k_mult_q24, p->w_k_rshift, C, p->has_miss,
                   p->mb_k_hi_i8, p->mb_k_lo_i8, p->mb_k_mult_q24, p->mb_k_rshift,
                   0, x_hi, x_lo, acc4, ym_tmp, tmp_a, NULL);
    for (int j = 0; j < C; ++j) {
        k_vec[j] = ashr64(tmp_a[j] * (int64_t)p->slow_k_mult_q16[j] + (1LL << 15), 16);
    }
    miss_proj_step(xv, D, p->w_v_i8, p->w_v_mult_q24, p->w_v_rshift, C, p->has_miss,
                   p->mb_v_hi_i8, p->mb_v_lo_i8, p->mb_v_mult_q24, p->mb_v_rshift,
                   0, x_hi, x_lo, acc4, ym_tmp, vr_vec, NULL);

    if (p->is_l0 || v_first_in_q16 == NULL) {
        for (int j = 0; j < C; ++j) {
            v_first_out_q16[j] = vr_vec[j];
            v_vec[j] = vr_vec[j];
        }
    } else {
        /* Copy v_first_in -> v_first_out safe for aliased pointers */
        if (v_first_out_q16 != v_first_in_q16) {
            memcpy(v_first_out_q16, v_first_in_q16, (size_t)C * sizeof(int64_t));
        }
        gemv_dual_act_dual_weight_to_q16(xv, D, p->v1_hi_i8, p->v1_lo_i8, p->v1_mult_q24, p->v1_rshift, Rv, x_hi, x_lo, acc4, tmp_a);
        gemv_dual_act_dual_weight_to_q16(tmp_a, Rv, p->v2_hi_i8, p->v2_lo_i8, p->v2_mult_q24, p->v2_rshift, C, x_hi, x_lo, acc4, tmp_b);
        for (int j = 0; j < C; ++j) {
            int64_t vg = (int64_t)arkon_sigmoid_q16((int64_t)p->v0_q16[j] + tmp_b[j]);
            v_vec[j] = vr_vec[j] + ashr64((v_first_out_q16[j] - vr_vec[j]) * vg + (1LL << 15), 16);
        }
    }

    /* 3. Decay w -> d_q24, In-Context Learning Rate a, Output Gate g */
    gemv_dual_act_dual_weight_to_q16(xw, D, p->w1_hi_i8, p->w1_lo_i8, p->w1_mult_q24, p->w1_rshift, Rw, x_hi, x_lo, acc4, tmp_a);
    for (int r = 0; r < Rw; ++r) tmp_a[r] = (int64_t)arkon_tanh_q16(tmp_a[r]);
    gemv_dual_act_dual_weight_to_q16(tmp_a, Rw, p->w2_hi_i8, p->w2_lo_i8, p->w2_mult_q24, p->w2_rshift, C, x_hi, x_lo, acc4, tmp_b);
    for (int j = 0; j < C; ++j) {
        int64_t wp = (int64_t)p->w0_eff_q16[j] + tmp_b[j];
        int32_t w_q16 = (int32_t)(-(int64_t)arkon_softplus_q16(-wp) - 32768LL);
        s->last_w_q16[j] = w_q16;
        d_q24[j] = arkon_wkv7_decay_from_w_q24(w_q16);
    }

    gemv_dual_act_dual_weight_to_q16(xa, D, p->a1_hi_i8, p->a1_lo_i8, p->a1_mult_q24, p->a1_rshift, Ra, x_hi, x_lo, acc4, tmp_a);
    gemv_dual_act_dual_weight_to_q16(tmp_a, Ra, p->a2_hi_i8, p->a2_lo_i8, p->a2_mult_q24, p->a2_rshift, C, x_hi, x_lo, acc4, tmp_b);
    for (int j = 0; j < C; ++j) {
        int32_t aq = arkon_sigmoid_q16((int64_t)p->a0_eff_q16[j] + tmp_b[j]);
        s->last_a_q16[j] = aq;
        a_vec[j] = (int64_t)aq;
        s->last_k_q16[j] = k_vec[j];
        s->last_v_q16[j] = v_vec[j];
    }
    s->has_last_factors = 1;

    gemv_dual_act_dual_weight_to_q16(xg, D, p->g1_hi_i8, p->g1_lo_i8, p->g1_mult_q24, p->g1_rshift, Rg, x_hi, x_lo, acc4, tmp_a);
    for (int r = 0; r < Rg; ++r) tmp_a[r] = (int64_t)arkon_sigmoid_q16(tmp_a[r]);
    gemv_dual_act_dual_weight_to_q16(tmp_a, Rg, p->g2_hi_i8, p->g2_lo_i8, p->g2_mult_q24, p->g2_rshift, C, x_hi, x_lo, acc4, g_vec);

    /* 4. Bit-Exact Q14.18 / INT64 WKV-7 DPLR Update across H x [64_val, 64_key] Heads */
    const int HD = C / H;
    int32_t kk_raw[128] = {0};
    int64_t kk[128] = {0}, ks[128] = {0}, bb[128] = {0}, y_h[128] = {0}, y_gn[128] = {0}, gn_sc[128] = {0};

    for (int h = 0; h < H; ++h) {
        int off = h * HD;
        for (int j = 0; j < HD; ++j) {
            kk_raw[j] = (int32_t)ashr64(k_vec[off + j] * (int64_t)p->k_k_q16[off + j] + (1LL << 15), 16);
        }
        int_l2_normalize_hd(kk_raw, HD, kk);

        for (int j = 0; j < HD; ++j) {
            int64_t ah_j = a_vec[off + j];
            int64_t scale_ks = ARKON_Q16_ONE + ashr64((ah_j - ARKON_Q16_ONE) * (int64_t)p->k_a_q16[off + j] + (1LL << 15), 16);
            ks[j] = ashr64(k_vec[off + j] * scale_ks + (1LL << 15), 16);
            bb[j] = ashr64(kk[j] * ah_j + (1LL << 15), 16);
        }

        int32_t* __restrict__ s_head = s->wkv_q18 + (size_t)h * (size_t)HD * (size_t)HD;
        for (int i = 0; i < HD; ++i) {
            int32_t* __restrict__ s_row = s_head + (size_t)i * (size_t)HD;
            arkon_i128 dot_kk = (arkon_i128)0;
            for (int j = 0; j < HD; ++j) {
                dot_kk += (arkon_i128)s_row[j] * (arkon_i128)kk[j];
            }
            int64_t sa_i = sat_i128_to_i64(ashr128(-dot_kk + (arkon_i128)(1LL << 15), 16));
            int64_t v_i  = v_vec[off + i];
            arkon_i128 y_raw = (arkon_i128)0;

            for (int j = 0; j < HD; ++j) {
                arkon_i128 t1 = (arkon_i128)s_row[j] * (arkon_i128)d_q24[off + j];
                arkon_i128 t2 = ((arkon_i128)sa_i * (arkon_i128)bb[j]) * (arkon_i128)256;
                arkon_i128 t3 = ((arkon_i128)v_i  * (arkon_i128)ks[j]) * (arkon_i128)1024;
                arkon_i128 s_nxt128 = ashr128(t1 + t2 + t3 + (arkon_i128)(1LL << 23), 24);
                int64_t s_nxt = (s_nxt128 > (arkon_i128)2147483647LL) ? 2147483647LL
                              : ((s_nxt128 < (arkon_i128)(-2147483647LL)) ? -2147483647LL : (int64_t)s_nxt128);
                s_row[j] = (int32_t)s_nxt;
                y_raw += (arkon_i128)s_nxt * (arkon_i128)r_vec[off + j];
            }
            y_h[i] = sat_i128_to_i64(ashr128(y_raw + (arkon_i128)(1LL << 17), 18));
        }

        int_layernorm_q16(y_h, HD, p->ln_x_w_q16 + off, p->ln_x_b_q16 + off, ARKON_GN_EPS_64E5_Q32, gn_sc, y_gn);

        int64_t rk_dot = 0LL;
        for (int j = 0; j < HD; ++j) {
            int64_t rp = ashr64(r_vec[off + j] * ks[j] + (1LL << 15), 16);
            rk_dot += ashr64(rp * (int64_t)p->r_k_q16[off + j] + (1LL << 15), 16);
        }
        for (int j = 0; j < HD; ++j) {
            int64_t bonus = ashr64(rk_dot * v_vec[off + j] + (1LL << 15), 16);
            att_out[off + j] = ashr64((y_gn[j] + bonus) * g_vec[off + j] + (1LL << 15), 16);
        }
    }

    /* 5. Output Projection + LayerNorm 2 + ChannelMix ReLU^2 Exact Zero-Skip */
    miss_proj_step(att_out, C, p->w_o_i8, p->w_o_mult_q24, p->w_o_rshift, D, p->has_miss,
                   p->mb_o_hi_i8, p->mb_o_lo_i8, p->mb_o_mult_q24, p->mb_o_rshift,
                   0, x_hi, x_lo, acc4, ym_tmp, tmp_a, NULL);
    for (int i = 0; i < D; ++i) xo[i] = x_in_q16[i] + tmp_a[i];

    int_layernorm_q16(xo, D, p->ln2_w_q16, p->ln2_b_q16, ARKON_LN_EPS_1E5_Q32, d_sc, ln_x);
    for (int i = 0; i < D; ++i) {
        int64_t lni = ln_x[i];
        int64_t diff_f = s->ffn_prev_q16[i] - lni;
        s->ffn_prev_q16[i] = lni;
        kf[i] = lni + ashr64(diff_f * (int64_t)p->ffn_x_k_q16[i] + (1LL << 15), 16);
    }

    miss_proj_step(kf, D, p->w_fk_i8, p->w_fk_mult_q24, p->w_fk_rshift, F, p->has_miss,
                   p->mb_fk_hi_i8, p->mb_fk_lo_i8, p->mb_fk_mult_q24, p->mb_fk_rshift,
                   0, x_hi, x_lo, acc4, ym_tmp, fk, NULL);
    for (int i = 0; i < F; ++i) act_f[i] = relu2_q16_cap250(fk[i]);

    int32_t active_rows = F;
    int do_skip = (skip_mode == ARKON_SKIP_RELU2_EXACT) ? 1 : 0;
    miss_proj_step(act_f, F, p->w_fv_i8, p->w_fv_mult_q24, p->w_fv_rshift, D, p->has_miss,
                   p->mb_fv_hi_i8, p->mb_fv_lo_i8, p->mb_fv_mult_q24, p->mb_fv_rshift,
                   do_skip, x_hi, x_lo, acc4, ym_tmp, fv_out, &active_rows);

    for (int i = 0; i < D; ++i) x_out_q16[i] = xo[i] + fv_out[i];

    /* Optional zero-copy mmap-ed ARKHAL01 .arkplug FP16 low-rank contribution (0 float instructions!) */
    if (s->plug_rank > 0 && s->plug_pfv_fp16 != NULL && s->plug_gate_q16 != 0 && (F % s->plug_rank) == 0 && s->plug_rank <= 64) {
        const int PR = s->plug_rank;
        const int PG = F / PR;
        int64_t ps[64];
        memset(ps, 0, sizeof(ps));
        for (int g = 0; g < PG; ++g) {
            const int64_t* zg = act_f + (size_t)g * (size_t)PR;
            for (int r = 0; r < PR; ++r) ps[r] += zg[r];
        }
        int64_t inv_sqrt_pg_q24 = arkon_inv_sqrt_q32_to_q24(shl64((int64_t)PG, 32));
        for (int r = 0; r < PR; ++r) {
            int64_t c_q16 = ashr64(ps[r] * inv_sqrt_pg_q24 + (1LL << 23), 24);
            c_q16 = ashr64(c_q16 * (int64_t)s->plug_gate_q16 + (1LL << 15), 16);
            if (c_q16 != 0LL) {
                const uint16_t* prow = s->plug_pfv_fp16 + (size_t)r * (size_t)D;
                for (int j = 0; j < D; ++j) {
                    int32_t pw_q16 = fp16_bits_to_q16_i32(prow[j]);
                    x_out_q16[j] += ashr64(c_q16 * (int64_t)pw_q16 + (1LL << 15), 16);
                }
            }
        }
    }

    s->step_count += 1LL;
    if (stats_out) {
        stats_out->active_ffn_rows  = active_rows;
        stats_out->total_ffn_rows   = F;
        stats_out->skipped_ffn_rows = F - active_rows;
        stats_out->bound_plug_rank  = s->plug_rank;
        stats_out->bytes_read_wval  = (int64_t)active_rows * (int64_t)D;
        stats_out->step_count       = s->step_count;
    }
    return 0;
}

/* ============================================================================
 * ABI Function #4: `arkon_hal_state_op` (Reset / Export / Import / Snapshot /
 *                  Rollback / Pure-Integer Q14.18 Sherman-Morrison Un-Read)
 * ============================================================================ */
static int32_t sherman_morrison_unread_slot_q18(
    ArkonQ1418Slot* s,
    const int32_t* w_q16_in,
    const int64_t* k_q16_in,
    const int64_t* v_q16_in,
    const int32_t* a_q16_in
) {
    const ArkonQ1418LayerParams* p = &s->p;
    const int H = p->n_head;
    if (H <= 0) return -1;
    const int HD = p->c_att / H;
    if (HD <= 0 || HD > 128) return -1;
    int32_t kk_raw[128] = {0};
    int64_t kk[128], ks[128], bb[128], d_q24[128], inv_d_q24[128], u_tilde_q16[128], z_tilde_q16[128];

    for (int h = 0; h < H; ++h) {
        int off = h * HD;
        for (int j = 0; j < HD; ++j) {
            kk_raw[j] = (int32_t)ashr64(k_q16_in[off + j] * (int64_t)p->k_k_q16[off + j] + (1LL << 15), 16);
        }
        int_l2_normalize_hd(kk_raw, HD, kk);

        int64_t dot_bu_q24 = 0LL;
        for (int j = 0; j < HD; ++j) {
            int64_t ah_j = (int64_t)a_q16_in[off + j];
            int64_t scale_ks = ARKON_Q16_ONE + ashr64((ah_j - ARKON_Q16_ONE) * (int64_t)p->k_a_q16[off + j] + (1LL << 15), 16);
            ks[j] = ashr64(k_q16_in[off + j] * scale_ks + (1LL << 15), 16);
            bb[j] = ashr64(kk[j] * ah_j + (1LL << 15), 16);
            d_q24[j] = arkon_wkv7_decay_from_w_q24(w_q16_in[off + j]);
            /* d_q24[j] >= 8,582,254 (> 0.5115 * 2^24): exact Q24 reciprocal via 48-bit integer division */
            inv_d_q24[j] = ((1LL << 48) + (d_q24[j] >> 1)) / d_q24[j];
            u_tilde_q16[j] = ashr64(kk[j] * inv_d_q24[j] + (1LL << 23), 24);
            z_tilde_q16[j] = ashr64(bb[j] * inv_d_q24[j] + (1LL << 23), 24);
            dot_bu_q24 += ashr64(bb[j] * u_tilde_q16[j] + 128LL, 8);
        }

        int64_t denom_q24 = ARKON_Q24_ONE - dot_bu_q24;
        /* Sign-preserving Tikhonov guard if |denom_q24| < 168 (eps_sm ~ 1e-5 in Q24) */
        if (denom_q24 >= 0LL && denom_q24 < 168LL) denom_q24 = 168LL;
        if (denom_q24 < 0LL && denom_q24 > -168LL) denom_q24 = -168LL;

        int32_t* __restrict__ s_head = s->wkv_q18 + (size_t)h * (size_t)HD * (size_t)HD;
        for (int i = 0; i < HD; ++i) {
            int32_t* __restrict__ s_row = s_head + (size_t)i * (size_t)HD;
            int64_t v_i = v_q16_in[off + i];
            int64_t s_mid[128];
            int64_t su_q34 = 0LL;
            for (int j = 0; j < HD; ++j) {
                /* Forward added `((v_i * ks[j]) << 10) >> 24 == (v_i * ks[j]) >> 14` in Q18 */
                int64_t write_q18 = ashr64(v_i * ks[j] + (1LL << 13), 14);
                s_mid[j] = (int64_t)s_row[j] - write_q18;
                su_q34 += s_mid[j] * u_tilde_q16[j];
            }
            int64_t su_q18 = ashr64(su_q34 + (1LL << 15), 16);
            int64_t coeff_q18 = shl64(su_q18, 24) / denom_q24;

            for (int j = 0; j < HD; ++j) {
                int64_t diag_inv = ashr64(s_mid[j] * inv_d_q24[j] + (1LL << 23), 24);
                int64_t rank1_inv = ashr64(coeff_q18 * z_tilde_q16[j] + (1LL << 15), 16);
                int64_t prev_s = diag_inv + rank1_inv;
                if (prev_s >  2147483647LL) prev_s =  2147483647LL;
                if (prev_s < -2147483647LL) prev_s = -2147483647LL;
                s_row[j] = (int32_t)prev_s;
            }
        }
    }
    return 0;
}

ARKON_API int32_t arkon_hal_state_op(
    int32_t op_code,
    int32_t layer_slot,
    void* buf_aligned64,
    size_t buf_nbytes
) {
    if (op_code == ARKON_STATE_OP_FREE) {
        if (layer_slot < 0) {
            for (int l = 0; l < ARKON_MAX_LAYER_SLOTS; ++l) free_slot(&g_slots[l]);
            return 0;
        }
        if (layer_slot >= ARKON_MAX_LAYER_SLOTS) return -1;
        free_slot(&g_slots[layer_slot]);
        return 0;
    }

    if (layer_slot < 0 || layer_slot >= ARKON_MAX_LAYER_SLOTS) return -1;
    ArkonQ1418Slot* s = &g_slots[layer_slot];
    if (!s->initialized) return -2;

    size_t hd_st = (size_t)(s->p.c_att / s->p.n_head);
    size_t st_bytes = (size_t)s->p.n_head * hd_st * hd_st * sizeof(int32_t);
    size_t dm_bytes = (size_t)s->p.d_model * sizeof(int64_t);

    switch (op_code) {
        case ARKON_STATE_OP_RESET:
            memset(s->wkv_q18, 0, st_bytes);
            memset(s->att_prev_q16, 0, dm_bytes);
            memset(s->ffn_prev_q16, 0, dm_bytes);
            s->has_last_factors = 0;
            s->step_count = 0LL;
            return 0;

        case ARKON_STATE_OP_EXPORT_Q18:
            if (!buf_aligned64 || buf_nbytes < st_bytes) return -3;
            memcpy(buf_aligned64, s->wkv_q18, st_bytes);
            return 0;

        case ARKON_STATE_OP_IMPORT_Q18:
            if (!buf_aligned64 || buf_nbytes < st_bytes) return -3;
            memcpy(s->wkv_q18, buf_aligned64, st_bytes);
            return 0;

        case ARKON_STATE_OP_SNAPSHOT_SAVE:
            memcpy(s->wkv_snap_q18, s->wkv_q18, st_bytes);
            memcpy(s->att_snap_q16, s->att_prev_q16, dm_bytes);
            memcpy(s->ffn_snap_q16, s->ffn_prev_q16, dm_bytes);
            s->step_snap_count = s->step_count;
            return 0;

        case ARKON_STATE_OP_SNAPSHOT_ROLLBACK:
            memcpy(s->wkv_q18, s->wkv_snap_q18, st_bytes);
            memcpy(s->att_prev_q16, s->att_snap_q16, dm_bytes);
            memcpy(s->ffn_prev_q16, s->ffn_snap_q16, dm_bytes);
            s->step_count = s->step_snap_count;
            return 0;

        case ARKON_STATE_OP_SHERMAN_MORRISON_UNREAD:
            if (buf_aligned64 != NULL && buf_nbytes >= sizeof(ArkonShermanMorrisonTokenQ16)) {
                const ArkonShermanMorrisonTokenQ16* tk = (const ArkonShermanMorrisonTokenQ16*)buf_aligned64;
                return sherman_morrison_unread_slot_q18(s, tk->w_q16, tk->k_q16, tk->v_q16, tk->a_q16);
            }
            if (!s->has_last_factors) return -4;
            return sherman_morrison_unread_slot_q18(s, s->last_w_q16, s->last_k_q16, s->last_v_q16, s->last_a_q16);

        case ARKON_STATE_OP_EXPORT_PREV_Q16:
            if (!buf_aligned64 || buf_nbytes < 2u * dm_bytes) return -3;
            memcpy(buf_aligned64, s->att_prev_q16, dm_bytes);
            memcpy((uint8_t*)buf_aligned64 + dm_bytes, s->ffn_prev_q16, dm_bytes);
            return 0;

        case ARKON_STATE_OP_IMPORT_PREV_Q16:
            if (!buf_aligned64 || buf_nbytes < 2u * dm_bytes) return -3;
            memcpy(s->att_prev_q16, buf_aligned64, dm_bytes);
            memcpy(s->ffn_prev_q16, (const uint8_t*)buf_aligned64 + dm_bytes, dm_bytes);
            return 0;

        default:
            return -9;
    }
}

/* ============================================================================
 * 5. Layer-Major Tiled Multi-Layer Sequence Runner (`0`-Bit Diff vs Single-Step)
 *    & Standalone ChannelMix ReLU^2 Zero-Skip Kernel
 * ============================================================================ */

static void miss_proj_tiled_q16(
    const int64_t* __restrict__ x_batch_q16,
    int B,
    int d_in,
    const int8_t* __restrict__ w_i8,
    const int64_t* __restrict__ w_mult,
    const int64_t* __restrict__ w_rsh,
    int d_out,
    int has_miss,
    const int8_t* __restrict__ mb_hi,
    const int8_t* __restrict__ mb_lo,
    const int64_t* __restrict__ mb_mult,
    const int64_t* __restrict__ mb_rsh,
    int skip_zero,
    int8_t* __restrict__ x_hi_mat,
    int8_t* __restrict__ x_lo_mat,
    int32_t* __restrict__ acc_hi_mat,
    int32_t* __restrict__ acc_lo_mat,
    int32_t* __restrict__ acc4_single,
    int64_t* __restrict__ ym_scratch,
    int64_t* __restrict__ out_batch_q16,
    int64_t* active_rows_sum_out
) {
    int64_t act_sum = gemm_dual_int8_tiled_to_q16(
        x_batch_q16, B, d_in, w_i8, w_mult, w_rsh, d_out, skip_zero,
        x_hi_mat, x_lo_mat, acc_hi_mat, acc_lo_mat, out_batch_q16
    );
    if (active_rows_sum_out) *active_rows_sum_out = act_sum;
    if (!has_miss || (d_in % 64) != 0) return;

    int groups = d_in / 64;
    for (int b = 0; b < B; ++b) {
        const int64_t* xb = x_batch_q16 + (size_t)b * (size_t)d_in;
        int64_t* out_b    = out_batch_q16 + (size_t)b * (size_t)d_out;
        int64_t xs64[64];
        memset(xs64, 0, sizeof(xs64));
        for (int g = 0; g < groups; ++g) {
            const int64_t* xg = xb + (size_t)g * 64u;
            for (int r = 0; r < 64; ++r) xs64[r] += xg[r];
        }
        gemv_dual_act_dual_weight_to_q16(
            xs64, 64, mb_hi, mb_lo, mb_mult, mb_rsh, d_out,
            x_hi_mat, x_lo_mat, acc4_single, ym_scratch
        );
        for (int j = 0; j < d_out; ++j) out_b[j] += ym_scratch[j];
    }
}

typedef struct {
    int64_t* xr_seq;      /* [W * D] */
    int64_t* xw_seq;      /* [W * D] */
    int64_t* xk_seq;      /* [W * D] */
    int64_t* xv_seq;      /* [W * D] */
    int64_t* xa_seq;      /* [W * D] */
    int64_t* xg_seq;      /* [W * D] */
    int64_t* r_seq;       /* [W * C] */
    int64_t* k_seq;       /* [W * C] */
    int64_t* vr_seq;      /* [W * C] */
    int64_t* att_out_seq; /* [W * C] */
    int64_t* o_seq;       /* [W * D] */
    int64_t* xo_seq;      /* [W * D] */
    int64_t* kf_seq;      /* [W * D] */
    int64_t* fk_tile;     /* [16 * max_dim] */
    int64_t* act_tile;    /* [16 * max_dim] */
    int64_t* fv_tile;     /* [16 * D] */
    int32_t* acc_hi_tile; /* [16 * max_dim] */
    int32_t* acc_lo_tile; /* [16 * max_dim] */
    int8_t*  x_hi_tile;   /* [16 * max_dim] */
    int8_t*  x_lo_tile;   /* [16 * max_dim] */
} ArkonSeqWindowScratch;

static void free_seq_window_scratch(ArkonSeqWindowScratch* ws) {
    free_aligned64(ws->xr_seq);
    free_aligned64(ws->xw_seq);
    free_aligned64(ws->xk_seq);
    free_aligned64(ws->xv_seq);
    free_aligned64(ws->xa_seq);
    free_aligned64(ws->xg_seq);
    free_aligned64(ws->r_seq);
    free_aligned64(ws->k_seq);
    free_aligned64(ws->vr_seq);
    free_aligned64(ws->att_out_seq);
    free_aligned64(ws->o_seq);
    free_aligned64(ws->xo_seq);
    free_aligned64(ws->kf_seq);
    free_aligned64(ws->fk_tile);
    free_aligned64(ws->act_tile);
    free_aligned64(ws->fv_tile);
    free_aligned64(ws->acc_hi_tile);
    free_aligned64(ws->acc_lo_tile);
    free_aligned64(ws->x_hi_tile);
    free_aligned64(ws->x_lo_tile);
    memset(ws, 0, sizeof(*ws));
}

static int alloc_seq_window_scratch(ArkonSeqWindowScratch* ws, size_t w_cap, size_t dm, size_t ca, size_t max_dim) {
    memset(ws, 0, sizeof(*ws));
    ws->xr_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xw_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xk_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xv_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xa_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xg_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->r_seq       = (int64_t*)alloc_aligned64(w_cap * ca * sizeof(int64_t));
    ws->k_seq       = (int64_t*)alloc_aligned64(w_cap * ca * sizeof(int64_t));
    ws->vr_seq      = (int64_t*)alloc_aligned64(w_cap * ca * sizeof(int64_t));
    ws->att_out_seq = (int64_t*)alloc_aligned64(w_cap * ca * sizeof(int64_t));
    ws->o_seq       = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->xo_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->kf_seq      = (int64_t*)alloc_aligned64(w_cap * dm * sizeof(int64_t));
    ws->fk_tile     = (int64_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int64_t));
    ws->act_tile    = (int64_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int64_t));
    ws->fv_tile     = (int64_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * dm * sizeof(int64_t));
    ws->acc_hi_tile = (int32_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int32_t));
    ws->acc_lo_tile = (int32_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int32_t));
    ws->x_hi_tile   = (int8_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int8_t));
    ws->x_lo_tile   = (int8_t*)alloc_aligned64((size_t)ARKON_TILE_TOKENS_MAX * max_dim * sizeof(int8_t));

    if (!ws->xr_seq || !ws->xw_seq || !ws->xk_seq || !ws->xv_seq || !ws->xa_seq || !ws->xg_seq ||
        !ws->r_seq || !ws->k_seq || !ws->vr_seq || !ws->att_out_seq || !ws->o_seq || !ws->xo_seq ||
        !ws->kf_seq || !ws->fk_tile || !ws->act_tile || !ws->fv_tile || !ws->acc_hi_tile ||
        !ws->acc_lo_tile || !ws->x_hi_tile || !ws->x_lo_tile) {
        free_seq_window_scratch(ws);
        return -1;
    }
    return 0;
}

static int32_t run_layer_window_tiled_q14_18(
    int32_t layer_slot,
    int32_t W,
    const int64_t* x_in_seq,
    int64_t* vf_seq,
    int32_t is_first_seq_layer,
    int64_t* x_out_seq,
    int32_t skip_mode,
    ArkonSeqWindowScratch* ws,
    int64_t* active_ffn_add,
    int64_t* total_ffn_add
) {
    if (layer_slot < 0 || layer_slot >= ARKON_MAX_LAYER_SLOTS) return -1;
    ArkonQ1418Slot* s = &g_slots[layer_slot];
    if (!s->initialized) return -2;

    const ArkonQ1418LayerParams* p = &s->p;
    const int D  = p->d_model;
    const int C  = p->c_att;
    const int H  = p->n_head;
    const int F  = p->ffn_dim;
    const int Rw = p->lora_rank_w;
    const int Ra = p->lora_rank_a;
    const int Rg = p->lora_rank_g;
    const int Rv = p->lora_rank_v;

    size_t max_dim = (size_t)D;
    if ((size_t)C > max_dim) max_dim = (size_t)C;
    if ((size_t)F > max_dim) max_dim = (size_t)F;
    if (512u > max_dim) max_dim = 512u;

    int64_t* ln_x   = s->scratch_i64 + 0u * max_dim;
    int64_t* d_sc   = s->scratch_i64 + 1u * max_dim;
    int64_t* v_vec  = s->scratch_i64 + 11u * max_dim;
    int64_t* d_q24  = s->scratch_i64 + 12u * max_dim;
    int64_t* a_vec  = s->scratch_i64 + 13u * max_dim;
    int64_t* g_vec  = s->scratch_i64 + 14u * max_dim;
    int64_t* tmp_a  = s->scratch_i64 + 21u * max_dim;
    int64_t* tmp_b  = s->scratch_i64 + 22u * max_dim;
    int64_t* ym_tmp = s->scratch_i64 + 23u * max_dim;
    int32_t* acc4   = s->scratch_i32;
    int8_t*  x_hi   = s->scratch_i8;
    int8_t*  x_lo   = s->scratch_i8 + max_dim;

    /* 1. LayerNorm 1 + Time-Shift Token Lerp across t = 0..W-1 */
    for (int32_t t = 0; t < W; ++t) {
        const int64_t* x_t = x_in_seq + (size_t)t * (size_t)D;
        int_layernorm_q16(x_t, D, p->ln1_w_q16, p->ln1_b_q16, ARKON_LN_EPS_1E5_Q32, d_sc, ln_x);
        int64_t* xr_t = ws->xr_seq + (size_t)t * (size_t)D;
        int64_t* xw_t = ws->xw_seq + (size_t)t * (size_t)D;
        int64_t* xk_t = ws->xk_seq + (size_t)t * (size_t)D;
        int64_t* xv_t = ws->xv_seq + (size_t)t * (size_t)D;
        int64_t* xa_t = ws->xa_seq + (size_t)t * (size_t)D;
        int64_t* xg_t = ws->xg_seq + (size_t)t * (size_t)D;
        for (int i = 0; i < D; ++i) {
            int64_t lni = ln_x[i];
            int64_t xxi = s->att_prev_q16[i] - lni;
            s->att_prev_q16[i] = lni;
            xr_t[i] = lni + ashr64(xxi * (int64_t)p->x_r_q16[i] + (1LL << 15), 16);
            xw_t[i] = lni + ashr64(xxi * (int64_t)p->x_w_q16[i] + (1LL << 15), 16);
            xk_t[i] = lni + ashr64(xxi * (int64_t)p->x_k_q16[i] + (1LL << 15), 16);
            xv_t[i] = lni + ashr64(xxi * (int64_t)p->x_v_q16[i] + (1LL << 15), 16);
            xa_t[i] = lni + ashr64(xxi * (int64_t)p->x_a_q16[i] + (1LL << 15), 16);
            xg_t[i] = lni + ashr64(xxi * (int64_t)p->x_g_q16[i] + (1LL << 15), 16);
        }
    }

    /* 2. Tiled Receptance, Key (+ slow_k_mult), Value across sub-tiles of <= 16 tokens */
    for (int32_t t0 = 0; t0 < W; t0 += ARKON_TILE_TOKENS_MAX) {
        int B = (W - t0 < ARKON_TILE_TOKENS_MAX) ? (int)(W - t0) : ARKON_TILE_TOKENS_MAX;
        miss_proj_tiled_q16(
            ws->xr_seq + (size_t)t0 * (size_t)D, B, D,
            p->w_r_i8, p->w_r_mult_q24, p->w_r_rshift, C, p->has_miss,
            p->mb_r_hi_i8, p->mb_r_lo_i8, p->mb_r_mult_q24, p->mb_r_rshift,
            0, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->r_seq + (size_t)t0 * (size_t)C, NULL
        );
        miss_proj_tiled_q16(
            ws->xk_seq + (size_t)t0 * (size_t)D, B, D,
            p->w_k_i8, p->w_k_mult_q24, p->w_k_rshift, C, p->has_miss,
            p->mb_k_hi_i8, p->mb_k_lo_i8, p->mb_k_mult_q24, p->mb_k_rshift,
            0, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->k_seq + (size_t)t0 * (size_t)C, NULL
        );
        miss_proj_tiled_q16(
            ws->xv_seq + (size_t)t0 * (size_t)D, B, D,
            p->w_v_i8, p->w_v_mult_q24, p->w_v_rshift, C, p->has_miss,
            p->mb_v_hi_i8, p->mb_v_lo_i8, p->mb_v_mult_q24, p->mb_v_rshift,
            0, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->vr_seq + (size_t)t0 * (size_t)C, NULL
        );
    }
    for (int32_t t = 0; t < W; ++t) {
        int64_t* kt = ws->k_seq + (size_t)t * (size_t)C;
        for (int j = 0; j < C; ++j) {
            kt[j] = ashr64(kt[j] * (int64_t)p->slow_k_mult_q16[j] + (1LL << 15), 16);
        }
    }

    /* 3 & 4. Per-token low-rank gates + Bit-Exact Q14.18 WKV-7 DPLR recurrence */
    const int HD = C / H;
    int32_t kk_raw[128] = {0};
    int64_t kk[128] = {0}, ks[128] = {0}, bb[128] = {0}, y_h[128] = {0}, y_gn[128] = {0}, gn_sc[128] = {0};

    for (int32_t t = 0; t < W; ++t) {
        const int64_t* xw_t = ws->xw_seq + (size_t)t * (size_t)D;
        const int64_t* xv_t = ws->xv_seq + (size_t)t * (size_t)D;
        const int64_t* xa_t = ws->xa_seq + (size_t)t * (size_t)D;
        const int64_t* xg_t = ws->xg_seq + (size_t)t * (size_t)D;
        const int64_t* r_t  = ws->r_seq  + (size_t)t * (size_t)C;
        const int64_t* k_t  = ws->k_seq  + (size_t)t * (size_t)C;
        const int64_t* vr_t = ws->vr_seq + (size_t)t * (size_t)C;
        int64_t* vf_t       = vf_seq     + (size_t)t * (size_t)C;
        int64_t* att_out_t  = ws->att_out_seq + (size_t)t * (size_t)C;

        if (p->is_l0 || is_first_seq_layer) {
            for (int j = 0; j < C; ++j) {
                vf_t[j]  = vr_t[j];
                v_vec[j] = vr_t[j];
            }
        } else {
            gemv_dual_act_dual_weight_to_q16(xv_t, D, p->v1_hi_i8, p->v1_lo_i8, p->v1_mult_q24, p->v1_rshift, Rv, x_hi, x_lo, acc4, tmp_a);
            gemv_dual_act_dual_weight_to_q16(tmp_a, Rv, p->v2_hi_i8, p->v2_lo_i8, p->v2_mult_q24, p->v2_rshift, C, x_hi, x_lo, acc4, tmp_b);
            for (int j = 0; j < C; ++j) {
                int64_t vg = (int64_t)arkon_sigmoid_q16((int64_t)p->v0_q16[j] + tmp_b[j]);
                v_vec[j] = vr_t[j] + ashr64((vf_t[j] - vr_t[j]) * vg + (1LL << 15), 16);
            }
        }

        gemv_dual_act_dual_weight_to_q16(xw_t, D, p->w1_hi_i8, p->w1_lo_i8, p->w1_mult_q24, p->w1_rshift, Rw, x_hi, x_lo, acc4, tmp_a);
        for (int r = 0; r < Rw; ++r) tmp_a[r] = (int64_t)arkon_tanh_q16(tmp_a[r]);
        gemv_dual_act_dual_weight_to_q16(tmp_a, Rw, p->w2_hi_i8, p->w2_lo_i8, p->w2_mult_q24, p->w2_rshift, C, x_hi, x_lo, acc4, tmp_b);
        for (int j = 0; j < C; ++j) {
            int64_t wp = (int64_t)p->w0_eff_q16[j] + tmp_b[j];
            int32_t w_q16 = (int32_t)(-(int64_t)arkon_softplus_q16(-wp) - 32768LL);
            s->last_w_q16[j] = w_q16;
            d_q24[j] = arkon_wkv7_decay_from_w_q24(w_q16);
        }

        gemv_dual_act_dual_weight_to_q16(xa_t, D, p->a1_hi_i8, p->a1_lo_i8, p->a1_mult_q24, p->a1_rshift, Ra, x_hi, x_lo, acc4, tmp_a);
        gemv_dual_act_dual_weight_to_q16(tmp_a, Ra, p->a2_hi_i8, p->a2_lo_i8, p->a2_mult_q24, p->a2_rshift, C, x_hi, x_lo, acc4, tmp_b);
        for (int j = 0; j < C; ++j) {
            int32_t aq = arkon_sigmoid_q16((int64_t)p->a0_eff_q16[j] + tmp_b[j]);
            s->last_a_q16[j] = aq;
            a_vec[j] = (int64_t)aq;
            s->last_k_q16[j] = k_t[j];
            s->last_v_q16[j] = v_vec[j];
        }
        s->has_last_factors = 1;

        gemv_dual_act_dual_weight_to_q16(xg_t, D, p->g1_hi_i8, p->g1_lo_i8, p->g1_mult_q24, p->g1_rshift, Rg, x_hi, x_lo, acc4, tmp_a);
        for (int r = 0; r < Rg; ++r) tmp_a[r] = (int64_t)arkon_sigmoid_q16(tmp_a[r]);
        gemv_dual_act_dual_weight_to_q16(tmp_a, Rg, p->g2_hi_i8, p->g2_lo_i8, p->g2_mult_q24, p->g2_rshift, C, x_hi, x_lo, acc4, g_vec);

        for (int h = 0; h < H; ++h) {
            int off = h * HD;
            for (int j = 0; j < HD; ++j) {
                kk_raw[j] = (int32_t)ashr64(k_t[off + j] * (int64_t)p->k_k_q16[off + j] + (1LL << 15), 16);
            }
            int_l2_normalize_hd(kk_raw, HD, kk);

            for (int j = 0; j < HD; ++j) {
                int64_t ah_j = a_vec[off + j];
                int64_t scale_ks = ARKON_Q16_ONE + ashr64((ah_j - ARKON_Q16_ONE) * (int64_t)p->k_a_q16[off + j] + (1LL << 15), 16);
                ks[j] = ashr64(k_t[off + j] * scale_ks + (1LL << 15), 16);
                bb[j] = ashr64(kk[j] * ah_j + (1LL << 15), 16);
            }

            int32_t* __restrict__ s_head = s->wkv_q18 + (size_t)h * (size_t)HD * (size_t)HD;
            for (int i = 0; i < HD; ++i) {
                int32_t* __restrict__ s_row = s_head + (size_t)i * (size_t)HD;
                arkon_i128 dot_kk = (arkon_i128)0;
                for (int j = 0; j < HD; ++j) {
                    dot_kk += (arkon_i128)s_row[j] * (arkon_i128)kk[j];
                }
                int64_t sa_i = sat_i128_to_i64(ashr128(-dot_kk + (arkon_i128)(1LL << 15), 16));
                int64_t v_i  = v_vec[off + i];
                arkon_i128 y_raw = (arkon_i128)0;

                for (int j = 0; j < HD; ++j) {
                    arkon_i128 t1 = (arkon_i128)s_row[j] * (arkon_i128)d_q24[off + j];
                    arkon_i128 t2 = ((arkon_i128)sa_i * (arkon_i128)bb[j]) * (arkon_i128)256;
                    arkon_i128 t3 = ((arkon_i128)v_i  * (arkon_i128)ks[j]) * (arkon_i128)1024;
                    arkon_i128 s_nxt128 = ashr128(t1 + t2 + t3 + (arkon_i128)(1LL << 23), 24);
                    int64_t s_nxt = (s_nxt128 > (arkon_i128)2147483647LL) ? 2147483647LL
                                  : ((s_nxt128 < (arkon_i128)(-2147483647LL)) ? -2147483647LL : (int64_t)s_nxt128);
                    s_row[j] = (int32_t)s_nxt;
                    y_raw += (arkon_i128)s_nxt * (arkon_i128)r_t[off + j];
                }
                y_h[i] = sat_i128_to_i64(ashr128(y_raw + (arkon_i128)(1LL << 17), 18));
            }

            int_layernorm_q16(y_h, HD, p->ln_x_w_q16 + off, p->ln_x_b_q16 + off, ARKON_GN_EPS_64E5_Q32, gn_sc, y_gn);

            int64_t rk_dot = 0LL;
            for (int j = 0; j < HD; ++j) {
                int64_t rp = ashr64(r_t[off + j] * ks[j] + (1LL << 15), 16);
                rk_dot += ashr64(rp * (int64_t)p->r_k_q16[off + j] + (1LL << 15), 16);
            }
            for (int j = 0; j < HD; ++j) {
                int64_t bonus = ashr64(rk_dot * v_vec[off + j] + (1LL << 15), 16);
                att_out_t[off + j] = ashr64((y_gn[j] + bonus) * g_vec[off + j] + (1LL << 15), 16);
            }
        }
    }

    /* 5. Tiled Output Projection + Residual + LayerNorm 2 + Token-Shift */
    for (int32_t t0 = 0; t0 < W; t0 += ARKON_TILE_TOKENS_MAX) {
        int B = (W - t0 < ARKON_TILE_TOKENS_MAX) ? (int)(W - t0) : ARKON_TILE_TOKENS_MAX;
        miss_proj_tiled_q16(
            ws->att_out_seq + (size_t)t0 * (size_t)C, B, C,
            p->w_o_i8, p->w_o_mult_q24, p->w_o_rshift, D, p->has_miss,
            p->mb_o_hi_i8, p->mb_o_lo_i8, p->mb_o_mult_q24, p->mb_o_rshift,
            0, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->o_seq + (size_t)t0 * (size_t)D, NULL
        );
    }
    for (size_t idx = 0; idx < (size_t)W * (size_t)D; ++idx) {
        ws->xo_seq[idx] = x_in_seq[idx] + ws->o_seq[idx];
    }
    for (int32_t t = 0; t < W; ++t) {
        const int64_t* xo_t = ws->xo_seq + (size_t)t * (size_t)D;
        int64_t* kf_t       = ws->kf_seq + (size_t)t * (size_t)D;
        int_layernorm_q16(xo_t, D, p->ln2_w_q16, p->ln2_b_q16, ARKON_LN_EPS_1E5_Q32, d_sc, ln_x);
        for (int i = 0; i < D; ++i) {
            int64_t lni = ln_x[i];
            int64_t diff_f = s->ffn_prev_q16[i] - lni;
            s->ffn_prev_q16[i] = lni;
            kf_t[i] = lni + ashr64(diff_f * (int64_t)p->ffn_x_k_q16[i] + (1LL << 15), 16);
        }
    }

    /* 6. Tiled ChannelMix `W_fk -> ReLU^2 -> W_fv` Exact Zero-Skip + Optional .arkplug */
    int do_skip = (skip_mode == ARKON_SKIP_RELU2_EXACT) ? 1 : 0;
    int64_t win_active = 0LL;
    for (int32_t t0 = 0; t0 < W; t0 += ARKON_TILE_TOKENS_MAX) {
        int B = (W - t0 < ARKON_TILE_TOKENS_MAX) ? (int)(W - t0) : ARKON_TILE_TOKENS_MAX;
        miss_proj_tiled_q16(
            ws->kf_seq + (size_t)t0 * (size_t)D, B, D,
            p->w_fk_i8, p->w_fk_mult_q24, p->w_fk_rshift, F, p->has_miss,
            p->mb_fk_hi_i8, p->mb_fk_lo_i8, p->mb_fk_mult_q24, p->mb_fk_rshift,
            0, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->fk_tile, NULL
        );
        size_t bf = (size_t)B * (size_t)F;
        for (size_t idx = 0; idx < bf; ++idx) {
            ws->act_tile[idx] = relu2_q16_cap250(ws->fk_tile[idx]);
        }
        int64_t tile_act = 0LL;
        miss_proj_tiled_q16(
            ws->act_tile, B, F,
            p->w_fv_i8, p->w_fv_mult_q24, p->w_fv_rshift, D, p->has_miss,
            p->mb_fv_hi_i8, p->mb_fv_lo_i8, p->mb_fv_mult_q24, p->mb_fv_rshift,
            do_skip, ws->x_hi_tile, ws->x_lo_tile, ws->acc_hi_tile, ws->acc_lo_tile,
            acc4, ym_tmp, ws->fv_tile, &tile_act
        );
        win_active += tile_act;

        for (int b = 0; b < B; ++b) {
            const int64_t* xo_b  = ws->xo_seq  + (size_t)(t0 + b) * (size_t)D;
            const int64_t* fv_b  = ws->fv_tile + (size_t)b * (size_t)D;
            int64_t* x_out_b     = x_out_seq   + (size_t)(t0 + b) * (size_t)D;
            for (int i = 0; i < D; ++i) x_out_b[i] = xo_b[i] + fv_b[i];

            if (s->plug_rank > 0 && s->plug_pfv_fp16 != NULL && s->plug_gate_q16 != 0 && (F % s->plug_rank) == 0 && s->plug_rank <= 64) {
                const int PR = s->plug_rank;
                const int PG = F / PR;
                const int64_t* act_b = ws->act_tile + (size_t)b * (size_t)F;
                int64_t ps[64];
                memset(ps, 0, sizeof(ps));
                for (int g = 0; g < PG; ++g) {
                    const int64_t* zg = act_b + (size_t)g * (size_t)PR;
                    for (int r = 0; r < PR; ++r) ps[r] += zg[r];
                }
                int64_t inv_sqrt_pg_q24 = arkon_inv_sqrt_q32_to_q24(shl64((int64_t)PG, 32));
                for (int r = 0; r < PR; ++r) {
                    int64_t c_q16 = ashr64(ps[r] * inv_sqrt_pg_q24 + (1LL << 23), 24);
                    c_q16 = ashr64(c_q16 * (int64_t)s->plug_gate_q16 + (1LL << 15), 16);
                    if (c_q16 != 0LL) {
                        const uint16_t* prow = s->plug_pfv_fp16 + (size_t)r * (size_t)D;
                        for (int j = 0; j < D; ++j) {
                            int32_t pw_q16 = fp16_bits_to_q16_i32(prow[j]);
                            x_out_b[j] += ashr64(c_q16 * (int64_t)pw_q16 + (1LL << 15), 16);
                        }
                    }
                }
            }
        }
    }

    s->step_count += (int64_t)W;
    *active_ffn_add += win_active;
    *total_ffn_add  += (int64_t)W * (int64_t)F;
    return 0;
}

ARKON_API int32_t arkon_hal_run_sequence_q14_18(
    const int32_t* layer_slots,
    int32_t n_layers,
    const int32_t* x0_q16_seq, /* [t_steps * d_model] int32_t */
    int32_t t_steps,
    int32_t d_model,
    int32_t c_att,
    int32_t skip_mode,
    int64_t* x_final_out_q16,  /* [t_steps * d_model] int64_t */
    int64_t* total_active_ffn_out,
    int64_t* total_ffn_out
) {
    if (!layer_slots || n_layers <= 0 || !x0_q16_seq || t_steps <= 0 || !x_final_out_q16) return -1;

    size_t max_dim = (size_t)d_model;
    if ((size_t)c_att > max_dim) max_dim = (size_t)c_att;
    for (int32_t l = 0; l < n_layers; ++l) {
        int32_t sl = layer_slots[l];
        if (sl < 0 || sl >= ARKON_MAX_LAYER_SLOTS || !g_slots[sl].initialized) return -2;
        if ((size_t)g_slots[sl].p.ffn_dim > max_dim) max_dim = (size_t)g_slots[sl].p.ffn_dim;
    }
    if (512u > max_dim) max_dim = 512u;

    size_t w_cap = (t_steps < ARKON_SEQ_WINDOW_MAX) ? (size_t)t_steps : (size_t)ARKON_SEQ_WINDOW_MAX;
    int64_t* x_ping = (int64_t*)alloc_aligned64(w_cap * (size_t)d_model * sizeof(int64_t));
    int64_t* x_pong = (int64_t*)alloc_aligned64(w_cap * (size_t)d_model * sizeof(int64_t));
    int64_t* vf_seq = (int64_t*)alloc_aligned64(w_cap * (size_t)c_att * sizeof(int64_t));
    ArkonSeqWindowScratch ws;
    if (!x_ping || !x_pong || !vf_seq || alloc_seq_window_scratch(&ws, w_cap, (size_t)d_model, (size_t)c_att, max_dim) != 0) {
        free_aligned64(x_ping);
        free_aligned64(x_pong);
        free_aligned64(vf_seq);
        return -2;
    }

    int64_t sum_active = 0LL;
    int64_t sum_total  = 0LL;

    for (int32_t t0 = 0; t0 < t_steps; t0 += ARKON_SEQ_WINDOW_MAX) {
        int32_t W = (t_steps - t0 < ARKON_SEQ_WINDOW_MAX) ? (t_steps - t0) : ARKON_SEQ_WINDOW_MAX;
        const int32_t* x0_win = x0_q16_seq + (size_t)t0 * (size_t)d_model;
        size_t wd = (size_t)W * (size_t)d_model;
        for (size_t idx = 0; idx < wd; ++idx) {
            x_ping[idx] = (int64_t)x0_win[idx];
        }

        int64_t* x_cur = x_ping;
        int64_t* x_nxt = x_pong;
        for (int32_t l = 0; l < n_layers; ++l) {
            int32_t rc = run_layer_window_tiled_q14_18(
                layer_slots[l], W, x_cur, vf_seq, (l == 0) ? 1 : 0,
                x_nxt, skip_mode, &ws, &sum_active, &sum_total
            );
            if (rc != 0) {
                free_seq_window_scratch(&ws);
                free_aligned64(x_ping);
                free_aligned64(x_pong);
                free_aligned64(vf_seq);
                return rc;
            }
            int64_t* tmp_x = x_cur;
            x_cur = x_nxt;
            x_nxt = tmp_x;
        }
        memcpy(
            x_final_out_q16 + (size_t)t0 * (size_t)d_model,
            x_cur,
            wd * sizeof(int64_t)
        );
    }

    if (total_active_ffn_out) *total_active_ffn_out = sum_active;
    if (total_ffn_out)        *total_ffn_out        = sum_total;

    free_seq_window_scratch(&ws);
    free_aligned64(x_ping);
    free_aligned64(x_pong);
    free_aligned64(vf_seq);
    return 0;
}

/* Standalone ChannelMix `ReLU^2(fk) @ W_fv` INT8xINT8->INT32 benchmark kernel (Slice C on D=4096, D_ffn=16384) */
ARKON_API int32_t arkon_hal_channelmix_relu2_q14_18(
    const int64_t* fk_q16,        /* [ffn_dim] pre-ReLU^2 activation in Q16 */
    int32_t ffn_dim,
    int32_t d_model,
    const int8_t* w_fv_i8,        /* 64B-aligned [ffn_dim, d_model] INT8 */
    const int64_t* w_fv_mult_q24, /* [d_model] */
    const int64_t* w_fv_rshift,   /* [d_model] */
    int32_t skip_mode,            /* 0 = Dense, 1 = ReLU^2 Exact Zero-Skip */
    int64_t* act_scratch,         /* [ffn_dim] */
    int8_t* x_hi_scratch,         /* [ffn_dim] */
    int8_t* x_lo_scratch,         /* [ffn_dim] */
    int32_t* acc_hi_scratch,      /* [d_model] */
    int32_t* acc_lo_scratch,      /* [d_model] */
    int64_t* y_out_q16,           /* [d_model] */
    int32_t* active_rows_out
) {
    if (!fk_q16 || !w_fv_i8 || !w_fv_mult_q24 || !w_fv_rshift || !y_out_q16) return -1;
    if (((uintptr_t)w_fv_i8 % 64u) != 0u) return -2;
    for (int32_t i = 0; i < ffn_dim; ++i) {
        act_scratch[i] = relu2_q16_cap250(fk_q16[i]);
    }
    int32_t act = gemv_dual_int8_to_q16(
        act_scratch, ffn_dim, w_fv_i8, w_fv_mult_q24, w_fv_rshift, d_model,
        (skip_mode == ARKON_SKIP_RELU2_EXACT) ? 1 : 0,
        x_hi_scratch, x_lo_scratch, acc_hi_scratch, acc_lo_scratch, y_out_q16
    );
    if (active_rows_out) *active_rows_out = act;
    return 0;
}

/* ============================================================================
 * 6. v1.0.7 Additions:
 *    - `arkon_hal_wkv7_recurrence_q14_18`: Isolated Pure-Integer `Q14.18` WKV-7
 *      DPLR Kernel for Cross-Engine `D in {64, 128}` Shootouts (`0` floats!).
 *    - `arkon_hal_readout_logits_q14_18`: Pure-Integer `ln_out + 65,536-Vocab`
 *      Persistent-Pool LM Head Projection (`0` floats, `0` Python!).
 * ============================================================================ */
ARKON_API int32_t arkon_hal_wkv7_recurrence_q14_18(
    int32_t b_heads,
    int32_t t_steps,
    int32_t head_dim,
    const int32_t* r_q16,   /* [b_heads * t_steps * head_dim] */
    const int32_t* w_q16,   /* [b_heads * t_steps * head_dim] */
    const int32_t* k_q16,   /* [b_heads * t_steps * head_dim] */
    const int32_t* v_q16,   /* [b_heads * t_steps * head_dim] */
    const int32_t* aa_q16,  /* [b_heads * t_steps * head_dim] (-kk in Q16) */
    const int32_t* bb_q16,  /* [b_heads * t_steps * head_dim] (kk * a in Q16) */
    int32_t* state_q18,     /* [b_heads * head_dim * head_dim] in/out */
    int64_t* y_out_q16      /* [b_heads * t_steps * head_dim] out */
) {
    if (b_heads <= 0 || t_steps <= 0 || (head_dim != 64 && head_dim != 128)) return -1;
    if (!r_q16 || !w_q16 || !k_q16 || !v_q16 || !aa_q16 || !bb_q16 || !state_q18 || !y_out_q16) return -2;

    const size_t hd = (size_t)head_dim;
    const size_t hd2 = hd * hd;

    for (int32_t bh = 0; bh < b_heads; ++bh) {
        int32_t* __restrict__ s_mat = state_q18 + (size_t)bh * hd2;
        for (int32_t t = 0; t < t_steps; ++t) {
            const size_t v_off = ((size_t)bh * (size_t)t_steps + (size_t)t) * hd;
            const int32_t* __restrict__ rt  = r_q16  + v_off;
            const int32_t* __restrict__ wt  = w_q16  + v_off;
            const int32_t* __restrict__ kt  = k_q16  + v_off;
            const int32_t* __restrict__ vt  = v_q16  + v_off;
            const int32_t* __restrict__ aat = aa_q16 + v_off;
            const int32_t* __restrict__ bbt = bb_q16 + v_off;
            int64_t* __restrict__ yt        = y_out_q16 + v_off;

            int64_t d_loc[128];
            for (size_t j = 0; j < hd; ++j) {
                d_loc[j] = arkon_wkv7_decay_from_w_q24(wt[j]);
            }

            for (size_t i = 0; i < hd; ++i) {
                int32_t* __restrict__ s_row = s_mat + i * hd;
                arkon_i128 dot_aa = (arkon_i128)0;
                for (size_t j = 0; j < hd; ++j) {
                    dot_aa += (arkon_i128)s_row[j] * (arkon_i128)aat[j];
                }
                int64_t sa_i = sat_i128_to_i64(ashr128(dot_aa + (arkon_i128)(1LL << 15), 16));
                int64_t v_i  = (int64_t)vt[i];
                arkon_i128 y_raw = (arkon_i128)0;

                for (size_t j = 0; j < hd; ++j) {
                    arkon_i128 t1 = (arkon_i128)s_row[j] * (arkon_i128)d_loc[j];
                    arkon_i128 t2 = ((arkon_i128)sa_i * (arkon_i128)bbt[j]) * (arkon_i128)256;
                    arkon_i128 t3 = ((arkon_i128)v_i  * (arkon_i128)kt[j])  * (arkon_i128)1024;
                    arkon_i128 s_nxt128 = ashr128(t1 + t2 + t3 + (arkon_i128)(1LL << 23), 24);
                    int64_t s_nxt = (s_nxt128 > (arkon_i128)2147483647LL) ? 2147483647LL
                                  : ((s_nxt128 < (arkon_i128)(-2147483647LL)) ? -2147483647LL : (int64_t)s_nxt128);
                    s_row[j] = (int32_t)s_nxt;
                    y_raw += (arkon_i128)s_nxt * (arkon_i128)rt[j];
                }
                yt[i] = sat_i128_to_i64(ashr128(y_raw + (arkon_i128)(1LL << 17), 18));
            }
        }
    }
    return 0;
}

ARKON_API int32_t arkon_hal_readout_logits_q14_18(
    const int64_t* x_last_q16,     /* [d_model] */
    int32_t d_model,
    int32_t vocab_size,
    const int32_t* ln_out_w_q16,   /* [d_model] */
    const int32_t* ln_out_b_q16,   /* [d_model] */
    const int8_t* head_i8,         /* 64B-aligned [d_model * vocab_size] */
    const int64_t* head_mult_q24,  /* [vocab_size] */
    const int64_t* head_rshift,    /* [vocab_size] */
    int64_t* ln_scratch_q16,       /* [2 * d_model] */
    int8_t* x_hi_lo_scratch,       /* [2 * d_model] */
    int32_t* acc_hi_lo_scratch,    /* [2 * vocab_size] */
    int64_t* logits_out_q16        /* [vocab_size] */
) {
    if (!x_last_q16 || !ln_out_w_q16 || !ln_out_b_q16 || !head_i8 || !head_mult_q24 || !head_rshift || !logits_out_q16) return -1;
    if (d_model <= 0 || d_model > 32768 || vocab_size <= 0 || vocab_size > 524288) return -2;
    if (((uintptr_t)head_i8 % 64u) != 0u) return -3;

    int64_t* d_sc = ln_scratch_q16;
    int64_t* x_ln = ln_scratch_q16 + (size_t)d_model;
    int_layernorm_q16(x_last_q16, (int)d_model, ln_out_w_q16, ln_out_b_q16, ARKON_LN_EPS_1E5_Q32, d_sc, x_ln);

    (void)gemv_dual_int8_to_q16(
        x_ln, (int)d_model, head_i8, head_mult_q24, head_rshift, (int)vocab_size, 0,
        x_hi_lo_scratch, x_hi_lo_scratch + (size_t)d_model,
        acc_hi_lo_scratch, acc_hi_lo_scratch + (size_t)vocab_size,
        logits_out_q16
    );
    return 0;
}

ARKON_API int32_t arkon_hal_layernorm_only_q16(
    const int64_t* x_in_q16,
    int32_t d_model,
    const int32_t* ln_w_q16,
    const int32_t* ln_b_q16,
    int64_t* scratch_q16,
    int64_t* x_ln_out_q16
) {
    if (!x_in_q16 || !ln_w_q16 || !ln_b_q16 || !scratch_q16 || !x_ln_out_q16) return -1;
    if (d_model <= 0 || d_model > 32768) return -2;
    int_layernorm_q16(x_in_q16, (int)d_model, ln_w_q16, ln_b_q16, ARKON_LN_EPS_1E5_Q32, scratch_q16, x_ln_out_q16);
    return 0;
}
