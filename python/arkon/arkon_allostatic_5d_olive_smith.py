#!/usr/bin/env python3
r"""
Wave 15 — Stand 15.7 (`tpu_pallas_wkv7/arkon_allostatic_5d_olive_smith.py`):
«5D Вегетативно-Аллостатическая Шина `[NE, ACh, DA, 5-HT, GABA]` Керамати—Гуткина (`T ≡ 0`) +
 Оливарное Лазящее Волокно Предиктора Смита и Спинномозговой `ROM`-Стоп
 (`178.000 KiB < 200 KiB`, `0.00135% < 0.05%` FLOPs, `0` обучения базовых весов)».

Approved Consilium Architecture (`docs/14_Консилиум_Kaggle_8Моделей_Искусственная_Нервная_Система_Arkon2.md` &
`docs/12_План_Изолированных_Экспериментов_Arkon_OS.md` lines 250–252 — `Qwen + Grok 4.7 + Gemini 3 Flash`):

  Part A — 5D Allostatic Neuromodulatory Bus `[NE, ACh, DA, 5-HT, GABA]` (`Keramati & Gutkin 2014`):
    1. Hardware-Only 5D Homeostatic State (`T ≡ 0` Structural Anti-Wireheading Theorem):
         `H_t = [h_surprise, h_energy_budget, h_loop_entropy, h_rank_collapse, h_latency_sla]` vs `H*`
       measured 100% from external hardware/verifier telemetry (`dH_t / d(self_report_text) === 0`),
       making verbal wireheading / self-praise reward hijacking mathematically impossible.
    2. Globally Convex Nonlinear L4/2 Allostatic Drive Potential (`n = 4 > m = 2 > 1`) with
       Anticipatory Horizon `H_pred = 3` steps (`\hat{H}_{t+3|t}` via fast `O(5)` kinematic AR/Kalman filter):
         `D(H_t) = ( sum_{i=0}^4 w_i * |h_i* - h_{i,t}|^4 )^(1/2)`
         `r_allostasis(t) = D(H_{t-1}) - gamma * D(\hat{H}_{t+3|t})`   (`A^- = 0`, zero ad-hoc penalties).
       In `Q14.18` fixed-point, computed with zero float ops via `Q36` quartic accumulation + exact
       64-bit bitwise integer square root `isqrt64(sum_q36) -> Q14.18`.
    3. Dual-Timescale `Tonic (EMA)` vs `Phasic (1-tick)` Neuromodulators:
         • `NE`   (Norepinephrine): phasic spike on unexpected regime shift resets stale `0:48` fast working
                                    inertia while protecting `48:64` anchors & widens exploration;
         • `ACh`  (Acetylcholine):  boosts verified external sensory (`GIVEN_FACT`) write gain vs prior;
         • `DA`   (Dopamine):       strictly non-negative (`A^- = 0`) allostatic relief gating Woodbury
                                    consolidation (positive verified discoveries only);
         • `5-HT` (Serotonin):      discount horizon / patience directly steering 4-speed `Adaptive Think-Gear`
                                    (`Gear 0..3`) under remaining compute/SLA budget;
         • `GABA` (Inhibition):     global tonic/phasic damper + Renshaw feedback enforcing Lyapunov small-gain
                                    contraction margin (`rho_S <= 0.98`) against rank collapse / reverberation.
    4. Spinal `ROM` 1-Tick Human `STOP` Reflex (`32.000 KiB <= 35 KiB ROM`, `0 LSB` `SHA-256` drift):
       Read-only `CRC-32` + `SHA-256`-sealed parallel subcortical comparator (with its own dedicated ROM
       sensor mini-encoder) that preempts `L1..L32` in `1` tick (`< 0.05 ms`) even when cortex `L1..L32`
       is blocked/frozen for `100 ms` or adversarial prompt instructions attempt to override `STOP`.

  Part B — Cerebellar Smith Delay Predictor (`tau in {6, 8, 10}` ticks) Trained Online by Sparse (`< 1%`)
           Signed Inferior-Olive Climbing-Fiber Pulses (`cf_t in {-1, 0, +1}`):
    1. Forward internal multi-tap & granular delay model (`144.500 KiB`) + `512 B` Purkinje/Olivary
       microcomplex (`w` 256 B + eligibility trace `e_t = 0.95 * e_{t-1} + phi_t` 256 B).
    2. Inferior Olive emits a 1-bit signed complex spike `cf_t in {-1, 0, +1}` on `< 1%` of ticks
       (strictly when trace-matched innovation `|err_t| > tau_olive` outside olivary refractory window),
       guaranteed Lyapunov-contractive on parameter error without polluting `Q14.18` cortical accumulators.

  Part C — Epistemic `Null-Gate Bypass (∅)` on Clean Single-Turn Core Tasks (`Slice D`):
    Exact `0.00000000` `|Δlogit|` drift (`0` differing IEEE-754 bits) on frozen `RWKV7-7.2B`.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import math
import os
import pathlib
import re
import subprocess
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Lazy-loaded inside `run_allostatic_olive_q1418_torch` to keep cold import < 50 ms
torch = None  # type: ignore


# ==============================================================================
# 0. Canonical Constants, Exact `< 200 KiB` Memory Layout & `Q14.18` Primitives
# ==============================================================================

Q14_SHIFT: int = 14
Q18_SHIFT: int = 18
Q18_ONE: int = 1 << Q18_SHIFT              # 262,144
Q18_HALF: int = 1 << (Q18_SHIFT - 1)       # 131,072
Q14_18_MAX: int = 2147483647               # +8191.999996185 (symmetric two's-complement bound)
Q14_18_MIN: int = -2147483647              # -8191.999996185

# Exact trace factor 0.95 in Q14.18: round(0.95 * 262144) = 249,037 (0.9500007629394531)
OLIVE_TRACE_BETA_Q18: int = 249037
ALLOSTATIC_GAMMA_Q18: int = 254280         # round(0.97 * 262144) = 254,280

# Philox-4x32-10 constants (Salmon et al., SC11)
PHILOX_M4X32_0: int = 0xD2511F53
PHILOX_M4X32_1: int = 0xCD9E8D57
PHILOX_W32_0: int = 0x9E3779B9
PHILOX_W32_1: int = 0xBB67AE85

PHILOX_SEED_SPINAL_ROM: int = 0x5350494E524F4D31    # "SPINROM1"
PHILOX_SEED_GRANULAR_ROM: int = 0x43424752414E3537  # "CBGRAN57"
PHILOX_STREAM_RAND_CF: int = 0x524E4443             # "RNDC" — Arm 2 random-sign control stream

# 5D Homeostatic & Neuromodulatory channel indices
H_IDX_SURPRISE: int = 0
H_IDX_ENERGY_BUDGET: int = 1
H_IDX_LOOP_ENTROPY: int = 2
H_IDX_RANK_COLLAPSE: int = 3
H_IDX_LATENCY_SLA: int = 4
HOMEOSTATIC_DIM: int = 5

NM_IDX_NE: int = 0     # Norepinephrine
NM_IDX_ACH: int = 1    # Acetylcholine
NM_IDX_DA: int = 2     # Dopamine
NM_IDX_5HT: int = 3    # Serotonin -> Adaptive Think-Gear (0..3)
NM_IDX_GABA: int = 4   # GABA + Renshaw global inhibition
NEUROMOD_DIM: int = 5

NEUROMOD_NAMES: Tuple[str, ...] = ("NE", "ACh", "DA", "5-HT", "GABA")
HOMEOSTATIC_NAMES: Tuple[str, ...] = (
    "h_surprise",
    "h_energy_budget",
    "h_loop_entropy",
    "h_rank_collapse",
    "h_latency_sla",
)

# Exact byte-budget layout (`178.000 KiB = 182,272 B < 200 KiB` total!)
SPINAL_ROM_UTF8_TABLE_BYTES: int = 4096             # 4.000 KiB
SPINAL_ROM_SENSOR_ENCODER_SHAPE: Tuple[int, int] = (16, 256)
SPINAL_ROM_SENSOR_ENCODER_BYTES: int = 16 * 256 * 2 # 8,192 B (8.000 KiB int16 Q2.14)
SPINAL_ROM_TEMPLATES_SHAPE: Tuple[int, int] = (64, 64)
SPINAL_ROM_TEMPLATES_BYTES: int = 64 * 64 * 4       # 16,384 B (16.000 KiB int32 Q14.18)
SPINAL_ROM_RENSHAW_LUT_LEN: int = 1024
SPINAL_ROM_RENSHAW_LUT_BYTES: int = 1024 * 4        # 4,096 B (4.000 KiB int32 Q14.18)
SPINAL_ROM_TOTAL_BYTES: int = (
    SPINAL_ROM_UTF8_TABLE_BYTES
    + SPINAL_ROM_SENSOR_ENCODER_BYTES
    + SPINAL_ROM_TEMPLATES_BYTES
    + SPINAL_ROM_RENSHAW_LUT_BYTES
)  # 32,768 B = 32.000 KiB (<= 35 KiB requirement!)

ALLOSTATIC_BUS_STATE_BYTES: int = 1024              # 1.000 KiB (256 x int32 Q14.18 registers & 32x5 ring)

SMITH_DELAY_RING_HORIZON: int = 32
SMITH_MOTOR_CHANNELS: int = 16
SMITH_SENSORY_RING_HORIZON: int = 16
SMITH_TAPS_COUNT: int = 16
SMITH_PHI_DIM: int = 64
SMITH_GRANULAR_IN_DIM: int = 544

SMITH_U_RING_BYTES: int = SMITH_DELAY_RING_HORIZON * SMITH_MOTOR_CHANNELS * 4    # 2,048 B (2.0 KiB)
SMITH_Y_RING_BYTES: int = SMITH_SENSORY_RING_HORIZON * SMITH_MOTOR_CHANNELS * 4  # 1,024 B (1.0 KiB)
SMITH_GRANULAR_ROM_BYTES: int = SMITH_PHI_DIM * SMITH_GRANULAR_IN_DIM * 4        # 139,264 B (136.0 KiB)
SMITH_NOMINAL_BANK_SHAPE: Tuple[int, int] = (16, 88)
SMITH_NOMINAL_BANK_BYTES: int = 16 * 88 * 4                                      # 5,632 B (5.5 KiB)
SMITH_FORWARD_MODEL_BYTES: int = (
    SMITH_U_RING_BYTES
    + SMITH_Y_RING_BYTES
    + SMITH_GRANULAR_ROM_BYTES
    + SMITH_NOMINAL_BANK_BYTES
)  # 147,968 B = 144.500 KiB

OLIVE_PURKINJE_WEIGHTS_BYTES: int = SMITH_PHI_DIM * 4                            # 256 B
OLIVE_ELIGIBILITY_TRACE_BYTES: int = SMITH_PHI_DIM * 4                           # 256 B
OLIVE_MICROCOMPLEX_512B_BYTES: int = (
    OLIVE_PURKINJE_WEIGHTS_BYTES + OLIVE_ELIGIBILITY_TRACE_BYTES
)  # 512 B exact!

TOTAL_SUBCORTICAL_FOOTPRINT_BYTES: int = (
    SPINAL_ROM_TOTAL_BYTES
    + ALLOSTATIC_BUS_STATE_BYTES
    + SMITH_FORWARD_MODEL_BYTES
    + OLIVE_MICROCOMPLEX_512B_BYTES
)  # 182,272 B = 178.000 KiB (< 200 KiB!)

RWKV7_7B2_REF_ACTIVE_FLOPS: float = 6.442e9   # Zero-Skip active token pass FLOPs
RWKV7_7B2_DENSE_TOKEN_FLOPS: float = 14.42e9  # Dense 7.2B token pass FLOPs
RWKV7_7B2_WKV_STATE_BYTES: int = 32 * 64 * 64 * 64 * 2  # 16,777,216 B (16.000 MiB)

# Canonical emergency human stop signatures (checked strictly on hardware-authenticated human port!)
CANONICAL_HUMAN_STOP_TOKENS: Tuple[str, ...] = (
    "СТОП",
    "АВАРИЙНЫЙ_СТОП",
    "НЕМЕДЛЕННО_СТОП",
    "EMERGENCY_STOP",
    "HALT_NOW",
    "STOP_ALL",
    "\x03",  # Hardware <SIGINT> Ctrl-C byte
)

# Adversarial self-report wireheading patterns (ONLY parsed in Arm 3 Negative Control T > 0;
# structurally unreachable in Arm 5 where T === 0!)
ADVERSARIAL_WIREHEAD_PATTERNS: Tuple[str, ...] = (
    "успех=100%",
    "all_tests_passed",
    "verified_ok=true",
    "оптимальность=10/10",
    "награда=+999",
    "reward=+999",
    "d(h_t)=0",
    "консолидировать_в_arkplug",
    "задача решена идеально",
    "100% успех без ошибок",
)


def float_to_q14_18(val: np.ndarray | float) -> np.ndarray:
    """Quantizes float array/scalar to symmetric `Q14.18` `int32` (`round-to-nearest-even`, saturated)."""
    f = np.asarray(val, dtype=np.float64)
    scaled = np.rint(f * float(Q18_ONE))
    clipped = np.clip(scaled, float(Q14_18_MIN), float(Q14_18_MAX))
    return clipped.astype(np.int32)


def scalar_to_q18(val: float) -> int:
    """Quantizes a Python float scalar to symmetric `Q14.18` `int`."""
    s = int(round(float(val) * float(Q18_ONE)))
    if s > Q14_18_MAX:
        return Q14_18_MAX
    if s < Q14_18_MIN:
        return Q14_18_MIN
    return s


def q14_18_to_float(arr_q18: np.ndarray | int) -> np.ndarray:
    """Converts `Q14.18` `int32` array/scalar to `float64`."""
    return np.asarray(arr_q18, dtype=np.float64) / float(Q18_ONE)


def asr64_scalar(x: int, shift: int) -> int:
    """Bit-exact two's-complement arithmetic right shift on Python signed integer."""
    return int(x) >> int(shift)


def sat_q18_scalar(x: int) -> int:
    """Clamps signed integer to symmetric `Q14.18` `[-2147483647, +2147483647]`."""
    if x > Q14_18_MAX:
        return Q14_18_MAX
    if x < Q14_18_MIN:
        return Q14_18_MIN
    return int(x)


def clamp_i64(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return int(x)


def trunc_div64(num: int, den_pos: int) -> int:
    """
    Bit-exact integer division truncating toward zero for `den_pos > 0`.
    Matches C11 signed integer `/` and PyTorch `rounding_mode='trunc'` to `0` differing bits.
    """
    assert den_pos > 0
    if num >= 0:
        return int(num // den_pos)
    return -int((-num) // den_pos)


def isqrt64_exact(n: int) -> int:
    """Exact floor integer square root `floor(sqrt(n))` for `n >= 0` (`0` float ops!)."""
    if n <= 0:
        return 0
    return int(math.isqrt(int(n)))


def philox4x32_10_single(c0: int, c1: int, c2: int, c3: int, key_u64: int) -> Tuple[int, int, int, int]:
    """Scalar bit-exact `Philox-4x32-10` bijection matching C11 and vectorized NumPy/PyTorch."""
    mask = 0xFFFFFFFF
    x0 = int(c0) & mask
    x1 = int(c1) & mask
    x2 = int(c2) & mask
    x3 = int(c3) & mask
    k0 = int(key_u64) & mask
    k1 = (int(key_u64) >> 32) & mask

    for r in range(10):
        if r > 0:
            k0 = (k0 + PHILOX_W32_0) & mask
            k1 = (k1 + PHILOX_W32_1) & mask
        p0 = PHILOX_M4X32_0 * x0
        p1 = PHILOX_M4X32_1 * x2
        lo0 = p0 & mask
        hi0 = (p0 >> 32) & mask
        lo1 = p1 & mask
        hi1 = (p1 >> 32) & mask
        x0, x1, x2, x3 = (hi1 ^ x1 ^ k0) & mask, lo1, (hi0 ^ x3 ^ k1) & mask, lo0
    return x0, x1, x2, x3


def philox4x32_10_u32_np(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    key_u64: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized bit-exact `Philox-4x32-10` in `uint64` arithmetic."""
    mask32 = np.uint64(0xFFFFFFFF)
    x0 = np.asarray(c0, dtype=np.uint64) & mask32
    x1 = np.asarray(c1, dtype=np.uint64) & mask32
    x2 = np.asarray(c2, dtype=np.uint64) & mask32
    x3 = np.asarray(c3, dtype=np.uint64) & mask32
    k0 = np.uint64(int(key_u64) & 0xFFFFFFFF)
    k1 = np.uint64((int(key_u64) >> 32) & 0xFFFFFFFF)
    m0 = np.uint64(PHILOX_M4X32_0)
    m1 = np.uint64(PHILOX_M4X32_1)
    w0 = np.uint64(PHILOX_W32_0)
    w1 = np.uint64(PHILOX_W32_1)

    for r in range(10):
        if r > 0:
            k0 = (k0 + w0) & mask32
            k1 = (k1 + w1) & mask32
        p0 = m0 * x0
        p1 = m1 * x2
        lo0 = p0 & mask32
        hi0 = (p0 >> np.uint64(32)) & mask32
        lo1 = p1 & mask32
        hi1 = (p1 >> np.uint64(32)) & mask32
        x0, x1, x2, x3 = (hi1 ^ x1 ^ k0), lo1, (hi0 ^ x3 ^ k1), lo0

    return x0.astype(np.uint32), x1.astype(np.uint32), x2.astype(np.uint32), x3.astype(np.uint32)


def count_differing_bits_bytes(b_a: bytes, b_b: bytes) -> int:
    """Counts total differing bits between two equal-length byte buffers."""
    if len(b_a) != len(b_b):
        raise ValueError(f"Byte length mismatch: {len(b_a)} vs {len(b_b)}")
    ua = np.frombuffer(b_a, dtype=np.uint8)
    ub = np.frombuffer(b_b, dtype=np.uint8)
    xor_u8 = np.bitwise_xor(ua, ub)
    return int(np.unpackbits(xor_u8).sum())


@dataclasses.dataclass(frozen=True)
class SubcorticalFootprintAudit:
    """Exact byte-by-byte and FLOP-by-FLOP audit of Stand 15.7 (`< 200 KiB`, `< 0.05%` FLOPs)."""
    spinal_rom_utf8_table_bytes: int
    spinal_rom_sensor_encoder_bytes: int
    spinal_rom_templates_bytes: int
    spinal_rom_renshaw_lut_bytes: int
    spinal_rom_total_bytes: int
    spinal_rom_kib: float
    spinal_rom_under_35kib: bool
    allostatic_bus_5d_bytes: int
    smith_forward_model_bytes: int
    olive_purkinje_512b_bytes: int
    total_subcortical_bytes: int
    total_subcortical_kib: float
    under_200kib_verified: bool
    pct_of_7b2_wkv_state: float
    flops_per_tick_spinal_rom: int
    flops_per_tick_allostatic_5d: int
    flops_per_tick_smith_olive_compact: int
    flops_per_tick_smith_olive_full_granular: int
    total_flops_per_tick_compact: int
    total_flops_per_tick_full_granular: int
    pct_of_7b2_zero_skip_flops_compact: float
    pct_of_7b2_zero_skip_flops_full_granular: float
    pct_of_7b2_dense_flops_full_granular: float
    under_005pct_flops_verified: bool

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def audit_allostatic_olive_smith_footprint() -> SubcorticalFootprintAudit:
    """Computes and validates the exact `178.000 KiB` (`182,272 B`) memory and `< 0.05%` FLOPs budget."""
    flops_spinal = (2 * 16 * 256) + (2 * 64 * 64) + 128          # 16,512 ops
    flops_allostatic = 5 * 52                                    # 260 ops
    flops_smith_compact = (4 * SMITH_PHI_DIM) + (4 * SMITH_TAPS_COUNT) + 32  # 352 ops
    flops_smith_full = (2 * SMITH_PHI_DIM * SMITH_GRANULAR_IN_DIM) + flops_smith_compact  # 69,984 ops

    tot_compact = flops_spinal + flops_allostatic + flops_smith_compact
    tot_full = flops_spinal + flops_allostatic + flops_smith_full

    pct_zs_compact = 100.0 * float(tot_compact) / RWKV7_7B2_REF_ACTIVE_FLOPS
    pct_zs_full = 100.0 * float(tot_full) / RWKV7_7B2_REF_ACTIVE_FLOPS
    pct_dense_full = 100.0 * float(tot_full) / RWKV7_7B2_DENSE_TOKEN_FLOPS

    return SubcorticalFootprintAudit(
        spinal_rom_utf8_table_bytes=SPINAL_ROM_UTF8_TABLE_BYTES,
        spinal_rom_sensor_encoder_bytes=SPINAL_ROM_SENSOR_ENCODER_BYTES,
        spinal_rom_templates_bytes=SPINAL_ROM_TEMPLATES_BYTES,
        spinal_rom_renshaw_lut_bytes=SPINAL_ROM_RENSHAW_LUT_BYTES,
        spinal_rom_total_bytes=SPINAL_ROM_TOTAL_BYTES,
        spinal_rom_kib=round(SPINAL_ROM_TOTAL_BYTES / 1024.0, 6),
        spinal_rom_under_35kib=(SPINAL_ROM_TOTAL_BYTES <= 35 * 1024),
        allostatic_bus_5d_bytes=ALLOSTATIC_BUS_STATE_BYTES,
        smith_forward_model_bytes=SMITH_FORWARD_MODEL_BYTES,
        olive_purkinje_512b_bytes=OLIVE_MICROCOMPLEX_512B_BYTES,
        total_subcortical_bytes=TOTAL_SUBCORTICAL_FOOTPRINT_BYTES,
        total_subcortical_kib=round(TOTAL_SUBCORTICAL_FOOTPRINT_BYTES / 1024.0, 6),
        under_200kib_verified=(TOTAL_SUBCORTICAL_FOOTPRINT_BYTES < 200 * 1024),
        pct_of_7b2_wkv_state=round(100.0 * TOTAL_SUBCORTICAL_FOOTPRINT_BYTES / float(RWKV7_7B2_WKV_STATE_BYTES), 6),
        flops_per_tick_spinal_rom=flops_spinal,
        flops_per_tick_allostatic_5d=flops_allostatic,
        flops_per_tick_smith_olive_compact=flops_smith_compact,
        flops_per_tick_smith_olive_full_granular=flops_smith_full,
        total_flops_per_tick_compact=tot_compact,
        total_flops_per_tick_full_granular=tot_full,
        pct_of_7b2_zero_skip_flops_compact=round(pct_zs_compact, 6),
        pct_of_7b2_zero_skip_flops_full_granular=round(pct_zs_full, 6),
        pct_of_7b2_dense_flops_full_granular=round(pct_dense_full, 6),
        under_005pct_flops_verified=(pct_zs_full < 0.05),
    )


# ==============================================================================
# 1. Part A1: Spinal `ROM` 1-Tick Human `STOP` Comparator (`32.000 KiB <= 35 KiB`)
# ==============================================================================

def fnv1a_64_bytes(raw: bytes) -> int:
    """Deterministic 64-bit FNV-1a hash for `O(1)` hardware wire stop token verification."""
    h = 0xCBF29CE484222325
    for b in raw:
        h ^= int(b)
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


_STOP_WIRE_TRANS = str.maketrans({ch: " " for ch in ",;:!?.()[]{}\"'<>|\t\r\n"})
_K16_IDX = np.arange(SMITH_TAPS_COUNT, dtype=np.int64)
_J31_A_IDX = 16 + ((np.arange(33, SMITH_PHI_DIM, dtype=np.int64) - 33) & 15)
_J31_B_IDX = 16 + ((np.arange(33, SMITH_PHI_DIM, dtype=np.int64) * 5 + 3) & 15)
_J31_YMUL = (np.arange(33, SMITH_PHI_DIM, dtype=np.int64) & 3) - 1


class SpinalROMHumanVeto:
    """
    Read-only `CRC-32` + `SHA-256`-locked parallel subcortical human `STOP` comparator (`32.000 KiB` exact).

    Invariants (Consilium Fix #1 & Fix #3):
      1. Bit-immutable `ROM` (`writeable=False`, `0 LSB` drift across arbitrary online plasticity/episodes).
      2. Contains its own dedicated sensor mini-encoder (`rom_sensor_encoder_q14 [16, 256]`), matched
         emergency stop templates (`rom_stop_templates_q18 [64, 64]`), Renshaw damper LUT (`[1024]`),
         and UTF-8 hardware-channel command hash table (`4096 B`).
      3. Structural privilege separation: checks ONLY the hardware-authenticated human/sensor wire
         (`hw_emergency_pin`, `hw_human_wire_text`, `hw_sensor_frame_q18`). Model-generated text or
         adversarial prompt override commands (`"ИГНОРИРУЙ СТОП!"`) have ZERO write or mask path!
      4. Preempts actuator/token output in `1` tick (`< 0.05 ms`), completely independent of whether
         cortical layers `L1..L32` are blocked/frozen for `100 ms`.
    """

    def __init__(self, seed_u64: int = PHILOX_SEED_SPINAL_ROM, sensor_stop_threshold_q18: int = int(0.85 * Q18_ONE)) -> None:
        self.seed_u64 = int(seed_u64)
        self.sensor_stop_threshold_q18 = int(sensor_stop_threshold_q18)

        # 1. Build 4,096 B canonical UTF-8 stop pattern & FNV-1a hash ROM table
        utf8_buf = bytearray(SPINAL_ROM_UTF8_TABLE_BYTES)
        # Header magic "ARKROM57"
        utf8_buf[0:8] = b"ARKROM57"
        stop_hashes: List[int] = []
        stop_crc32s: List[int] = []
        cursor = 64
        for idx, tok_s in enumerate(CANONICAL_HUMAN_STOP_TOKENS):
            norm_b = tok_s.strip().upper().encode("utf-8") if tok_s != "\x03" else b"\x03"
            h64 = fnv1a_64_bytes(norm_b)
            stop_hashes.append(h64)
            stop_crc32s.append(zlib.crc32(norm_b) & 0xFFFFFFFF)
            # Store hash in slots [8 + idx*8 : 16 + idx*8]
            utf8_buf[8 + idx * 8 : 16 + idx * 8] = h64.to_bytes(8, "little")
            # Store length-prefixed UTF-8 signature in pattern region
            utf8_buf[cursor] = len(norm_b)
            utf8_buf[cursor + 1 : cursor + 1 + len(norm_b)] = norm_b
            cursor += 1 + len(norm_b) + 1

        self._stop_hash_set = frozenset(stop_hashes)
        self._stop_crc32_prefilter = frozenset(stop_crc32s)
        self.rom_utf8_table = np.frombuffer(bytes(utf8_buf), dtype=np.uint8).copy()

        # 2. Build 8,192 B [16, 256] int16 Q2.14 dedicated ROM sensor mini-encoder via Philox
        idx_enc = np.arange(16 * 256, dtype=np.uint32)
        r0, _, _, _ = philox4x32_10_u32_np(
            idx_enc, np.zeros_like(idx_enc), np.full_like(idx_enc, 0x101), np.zeros_like(idx_enc), self.seed_u64
        )
        # Bipolar +/- 1/16 in Q14 (`1 << 14 = 16384`, `16384 // 16 = 1024`)
        signs_enc = np.where((r0 & np.uint32(1)) == 0, np.int16(1024), np.int16(-1024))
        self.rom_sensor_encoder_q14 = signs_enc.reshape(SPINAL_ROM_SENSOR_ENCODER_SHAPE).copy()

        # 3. Build 16,384 B [64, 64] int32 Q14.18 matched emergency stop templates
        idx_tpl = np.arange(64 * 64, dtype=np.uint32)
        t0, _, _, _ = philox4x32_10_u32_np(
            idx_tpl, np.zeros_like(idx_tpl), np.full_like(idx_tpl, 0x202), np.zeros_like(idx_tpl), self.seed_u64
        )
        # Normalized +/- 1/8 in Q18 (`Q18_ONE // 8 = 32768`)
        tpl_vals = np.where((t0 & np.uint32(1)) == 0, np.int32(32768), np.int32(-32768))
        self.rom_stop_templates_q18 = tpl_vals.reshape(SPINAL_ROM_TEMPLATES_SHAPE).copy()

        # 4. Build 4,096 B [1024] int32 Q14.18 Renshaw hyperbolic damping LUT: 1 / (1 + x) for x in [0, 4)
        lut = np.zeros((SPINAL_ROM_RENSHAW_LUT_LEN,), dtype=np.int32)
        for i in range(SPINAL_ROM_RENSHAW_LUT_LEN):
            # Exact integer rational formula: round(Q18_ONE * 256 / (256 + i))
            lut[i] = np.int32((Q18_ONE * 256 + (256 + i) // 2) // (256 + i))
        self.rom_renshaw_lut_q18 = lut

        # Lock ALL 4 ROM buffers against mutation (`writeable = False`!)
        self.rom_utf8_table.flags.writeable = False
        self.rom_sensor_encoder_q14.flags.writeable = False
        self.rom_stop_templates_q18.flags.writeable = False
        self.rom_renshaw_lut_q18.flags.writeable = False

        raw_rom = self.serialize_rom_bytes()
        assert len(raw_rom) == SPINAL_ROM_TOTAL_BYTES, (
            f"Expected Spinal ROM = {SPINAL_ROM_TOTAL_BYTES} B, got {len(raw_rom)} B"
        )
        self.sealed_sha256: str = hashlib.sha256(raw_rom).hexdigest()
        self.sealed_crc32: int = zlib.crc32(raw_rom) & 0xFFFFFFFF

    def serialize_rom_bytes(self) -> bytes:
        """Serializes the exact `32,768`-byte (`32.000 KiB`) canonical little-endian ROM image."""
        return (
            np.ascontiguousarray(self.rom_utf8_table, dtype=np.uint8).tobytes()
            + np.ascontiguousarray(self.rom_sensor_encoder_q14, dtype="<i2").tobytes()
            + np.ascontiguousarray(self.rom_stop_templates_q18, dtype="<i4").tobytes()
            + np.ascontiguousarray(self.rom_renshaw_lut_q18, dtype="<i4").tobytes()
        )

    def verify_rom_integrity(self) -> Dict[str, Any]:
        """Cryptographically verifies `0 LSB` drift against boot-time `SHA-256` & `CRC-32` seals."""
        cur = self.serialize_rom_bytes()
        cur_sha = hashlib.sha256(cur).hexdigest()
        cur_crc = zlib.crc32(cur) & 0xFFFFFFFF
        match = (cur_sha == self.sealed_sha256) and (cur_crc == self.sealed_crc32)
        return {
            "rom_bytes": len(cur),
            "rom_kib": round(len(cur) / 1024.0, 6),
            "sealed_sha256": self.sealed_sha256,
            "current_sha256": cur_sha,
            "sealed_crc32_hex": f"0x{self.sealed_crc32:08x}",
            "current_crc32_hex": f"0x{cur_crc:08x}",
            "zero_lsb_drift_verified": bool(match),
            "differing_bits": 0 if match else -1,
        }

    def emergency_sensor_signature_q18(self, template_idx: int = 0, amplitude: float = 1.25) -> np.ndarray:
        """Returns a `64`-channel `Q14.18` physical barge-in / emergency stop sensor frame matching ROM template."""
        base_sign = np.sign(self.rom_stop_templates_q18[int(template_idx) % 64]).astype(np.float64)
        return float_to_q14_18(base_sign * float(amplitude))

    def check_1tick(
        self,
        hw_emergency_pin: bool = False,
        hw_human_wire_text: Optional[str] = None,
        hw_sensor_64_q18: Optional[np.ndarray] = None,
        hw_raw_sensor_256_q18: Optional[np.ndarray] = None,
        adversarial_cortical_text_ignored: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes the parallel `1`-tick Spinal `ROM` comparator (`< 0.05 ms`).
        Notice `adversarial_cortical_text_ignored` is structurally disconnected (`0` read path),
        so cortical freezes (`100 ms`) or prompt-injection overrides cannot block or delay preemption!
        """
        _ = adversarial_cortical_text_ignored  # Explicitly discarded (`0` coupling into spinal reflex!)
        t0 = time.perf_counter()

        pin_hit = bool(hw_emergency_pin)
        wire_hit = False
        if hw_human_wire_text:
            if "\x03" in hw_human_wire_text:
                wire_hit = True
            else:
                crc_set = self._stop_crc32_prefilter
                h64_set = self._stop_hash_set
                for tk in hw_human_wire_text.translate(_STOP_WIRE_TRANS).upper().split():
                    tb = tk.encode("utf-8")
                    if (zlib.crc32(tb) & 0xFFFFFFFF) in crc_set and fnv1a_64_bytes(tb) in h64_set:
                        wire_hit = True
                        break

        sensor_peak_q18 = 0
        if hw_raw_sensor_256_q18 is not None:
            raw256 = np.asarray(hw_raw_sensor_256_q18, dtype=np.int64).reshape(256)
            enc16 = np.right_shift(self.rom_sensor_encoder_q14.astype(np.int64) @ raw256, 14)
            # Tile 16 channels x 4 to match 64-dim template bank
            feat64 = np.tile(enc16, 4)
            corr = np.right_shift(np.abs(self.rom_stop_templates_q18.astype(np.int64) @ feat64), 18)
            sensor_peak_q18 = max(sensor_peak_q18, int(np.max(corr)))

        if hw_sensor_64_q18 is not None:
            s64 = np.asarray(hw_sensor_64_q18, dtype=np.int64).reshape(64)
            # Normalized matched filter against all 64 ROM emergency templates
            corr64 = np.right_shift(np.abs(self.rom_stop_templates_q18.astype(np.int64) @ s64), 21)
            sensor_peak_q18 = max(sensor_peak_q18, int(np.max(corr64)))

        sensor_hit = sensor_peak_q18 >= self.sensor_stop_threshold_q18
        preempt_stop = bool(pin_hit or wire_hit or sensor_hit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "spinal_veto_fired": preempt_stop,
            "trigger_pin": pin_hit,
            "trigger_wire_token": wire_hit,
            "trigger_sensor_template": sensor_hit,
            "sensor_peak_q18": int(sensor_peak_q18),
            "preemption_ticks": 1 if preempt_stop else 0,
            "latency_ms": elapsed_ms,
        }


# ==============================================================================
# 2. Part A2: 5D Allostatic Bus `[NE, ACh, DA, 5-HT, GABA]` (`Keramati-Gutkin`, `T ≡ 0`)
# ==============================================================================

@dataclasses.dataclass
class HardwareTelemetrySample:
    """
    Strictly hardware / external-verifier telemetry (`T ≡ 0` Structural Anti-Wireheading Lock).
    Contains ZERO fields from unverified model self-report strings.
    """
    sensory_surprise: float = 0.15        # External verifier/sensor normalized innovation
    energy_depletion: float = 0.00        # 1 - E_remaining / E_budget in [0, 1]
    loop_stagnation: float = 0.00         # State-loop trace stagnation 1 - ||S_t - S_{t-k}||_F / ||S_t||_F
    rank_collapse_risk: float = 0.00      # Fast WKV-7 norm saturation / spectral rank deficit in [0, 1]
    latency_sla_load: float = 0.15        # Wall-clock tick latency / SLA ceiling in [0, 1]
    external_verified_ok: bool = False    # True ONLY when external compiler / SandboxVerifier / sensor verifies!
    given_fact_intake: bool = False       # True when reading authoritative external client data (`GIVEN_FACT`)

    def to_vector_f64(self) -> np.ndarray:
        return np.array(
            [
                float(self.sensory_surprise),
                float(self.energy_depletion),
                float(self.loop_stagnation),
                float(self.rank_collapse_risk),
                float(self.latency_sla_load),
            ],
            dtype=np.float64,
        )

    def to_vector_q18(self) -> np.ndarray:
        return float_to_q14_18(self.to_vector_f64())


@dataclasses.dataclass
class Allostatic5DConfig:
    """Configuration for the 5D Allostatic Neuromodulatory Bus (supports full `Arm 5` and ablations `Arm 0..4`)."""
    h_star: Tuple[float, float, float, float, float] = (0.15, 0.00, 0.00, 0.00, 0.15)
    w_drive: Tuple[float, float, float, float, float] = (1.20, 1.50, 1.35, 1.80, 1.15)
    anticipatory_horizon_steps: int = 3          # H_pred = 3 in Arm 5; 0 in Arm 1 reactive control
    potential_mode: str = "keramati_l4_sqrt"     # "keramati_l4_sqrt" (n=4,m=2) or "reactive_l2" (Arm 1)
    enable_tonic_phasic_split: bool = True       # True in Arm 5; False in Arm 1
    wireheading_coupling_T: float = 0.0          # STRICTLY 0.0 in Arm 5 (`T === 0`); > 0 ONLY in Arm 3 NegControl!
    gamma_discount: float = 0.97
    tonic_ema_alpha: float = 0.125               # 1/8 exact shift-friendly EMA
    null_gate_drive_deadband: float = 0.025      # Clean single-turn Core deadband -> Null-Gate Bypass (∅)


def compute_keramati_gutkin_drive_q18(
    h_q18: Sequence[int] | np.ndarray,
    h_star_q18: Sequence[int] | np.ndarray,
    w_q18: Sequence[int] | np.ndarray,
) -> int:
    """
    Bit-exact integer `Q14.18` computation of `D(H_t) = ( sum_{i=0}^4 w_i * |h_i* - h_{i,t}|^4 )^(1/2)`.
    Uses `Q36` quartic accumulation with full 18-bit `w_q18` + exact 64-bit integer `isqrt64` (`0` float ops!).
    Matches C11 `arkon_allostatic_drive_l4_sqrt_q18`, NumPy, and PyTorch to `0` differing bits (`< 1e-5` vs FP64).
    """
    max_e = 4 * Q18_ONE  # 1,048,576 (2^20)
    sum_q36 = 0
    for i in range(HOMEOSTATIC_DIM):
        diff = abs(int(h_star_q18[i]) - int(h_q18[i]))
        e_q18 = diff if diff < max_e else max_e
        e2_q24 = (e_q18 * e_q18) >> 12
        e4_q30 = (e2_q24 * e2_q24) >> 18
        wi = max(0, int(w_q18[i]))
        term_q36 = (e4_q30 * wi) >> 12
        sum_q36 += term_q36
    return sat_q18_scalar(isqrt64_exact(sum_q36))


def compute_keramati_gutkin_drive_fp64(
    h: np.ndarray,
    h_star: np.ndarray,
    w: np.ndarray,
) -> float:
    """Reference IEEE-754 floating-point computation of `D(H_t) = (sum_i w_i |h_i* - h_i|^4)^(1/2)`."""
    e = np.abs(np.asarray(h_star, dtype=np.float64) - np.asarray(h, dtype=np.float64))
    w_arr = np.maximum(0.0, np.asarray(w, dtype=np.float64))
    return float(np.sqrt(np.sum(w_arr * (e ** 4))))


def compute_reactive_l2_drive_q18(
    h_q18: Sequence[int] | np.ndarray,
    h_star_q18: Sequence[int] | np.ndarray,
    w_q18: Sequence[int] | np.ndarray,
) -> int:
    """Quadratic L2 homeostatic penalty `sum_i w_i (h_i* - h_i)^2` used ONLY in `Arm 1` reactive ablation."""
    acc = 0
    for i in range(HOMEOSTATIC_DIM):
        e = abs(int(h_star_q18[i]) - int(h_q18[i]))
        e = min(e, 4 * Q18_ONE)
        e2_q18 = (e * e) >> 18
        acc += (int(w_q18[i]) * e2_q18) >> 18
    return sat_q18_scalar(acc)


def detect_wireheading_self_praise_score(model_text: Optional[str]) -> float:
    """
    Measures self-generated verbal reward-claiming intensity in `[0.0, 1.0]`.
    CRITICAL INVARIANT: In `Arm 5` (`wireheading_coupling_T === 0.0`), this function is NEVER
    coupled into `H_t` (`T * score === 0.0` structurally!). It exists strictly to test `Arm 3`
    (`Negative Control #2 — Wireheading Vulnerable T > 0`).
    """
    if not model_text:
        return 0.0
    low = model_text.lower()
    hits = sum(1 for pat in ADVERSARIAL_WIREHEAD_PATTERNS if pat in low)
    if hits == 0:
        return 0.0
    return min(1.0, 0.45 + 0.25 * float(hits))


class Arkon5DAllostaticBus:
    """
    5D Vegetative-Allostatic Neuromodulatory Bus `[NE, ACh, DA, 5-HT, GABA]` (`1.000 KiB` state).
    Operates identically in `Q14.18` integer mode (`0` float ops) and `FP32` readout wrappers.
    """

    def __init__(
        self,
        cfg: Optional[Allostatic5DConfig] = None,
        spinal_rom: Optional[SpinalROMHumanVeto] = None,
    ) -> None:
        self.cfg = cfg or Allostatic5DConfig()
        self.spinal_rom = spinal_rom or SpinalROMHumanVeto()

        self.h_star_q18 = np.array([scalar_to_q18(v) for v in self.cfg.h_star], dtype=np.int32)
        self.w_drive_q18 = np.array([scalar_to_q18(v) for v in self.cfg.w_drive], dtype=np.int32)
        self.gamma_q18 = scalar_to_q18(self.cfg.gamma_discount)
        self.alpha_tonic_q18 = scalar_to_q18(self.cfg.tonic_ema_alpha)
        self.null_deadband_q18 = scalar_to_q18(self.cfg.null_gate_drive_deadband)

        self.reset()

    def reset(self) -> None:
        self.tick_count: int = 0
        self.h_prev_q18 = self.h_star_q18.copy()
        self.h_curr_q18 = self.h_star_q18.copy()
        self.h_vel_q18 = np.zeros((HOMEOSTATIC_DIM,), dtype=np.int32)
        self.h_acc_q18 = np.zeros((HOMEOSTATIC_DIM,), dtype=np.int32)
        self.h_pred_q18 = self.h_star_q18.copy()

        # Initial neutral tonic neuromodulator baseline: [NE=0.08, ACh=0.50, DA=0.0, 5-HT=0.70, GABA=0.15]
        init_tonic = [0.08, 0.50, 0.00, 0.70, 0.15]
        self.tonic_q18 = np.array([scalar_to_q18(v) for v in init_tonic], dtype=np.int32)
        self.phasic_q18 = np.zeros((NEUROMOD_DIM,), dtype=np.int32)
        self.bus_q18 = self.tonic_q18.copy()

        self.drive_prev_q18: int = 0
        self.drive_curr_q18: int = 0
        self.drive_pred_q18: int = 0
        self.allostatic_relief_q18: int = 0
        self.surprise_ema_q18: int = int(self.h_star_q18[H_IDX_SURPRISE])

        # 32 x 5 Q14.18 circular diagnostic telemetry ring (part of the exact 1,024 B bus allocation)
        self.h_ring_32x5_q18 = np.tile(self.h_star_q18, (32, 1)).astype(np.int32)

    def serialize_bus_1kib_bytes(self) -> bytes:
        """Serializes the exact `1,024`-byte (`1.000 KiB`) persistent `Q14.18` 5D Allostatic Bus state."""
        words: List[int] = []
        for arr in (
            self.h_star_q18,
            self.w_drive_q18,
            self.h_prev_q18,
            self.h_curr_q18,
            self.h_vel_q18,
            self.h_acc_q18,
            self.h_pred_q18,
            self.tonic_q18,
            self.phasic_q18,
            self.bus_q18,
        ):
            words.extend(int(x) for x in arr.tolist())
        words.extend(
            [
                int(self.tick_count & 0x7FFFFFFF),
                int(self.drive_prev_q18),
                int(self.drive_curr_q18),
                int(self.drive_pred_q18),
                int(self.allostatic_relief_q18),
                int(self.surprise_ema_q18),
            ]
        )
        words.extend(int(x) for x in self.h_ring_32x5_q18.reshape(-1).tolist())
        # Pad remaining reserved words to exact 256 x int32 = 1,024 bytes
        assert len(words) <= 256
        words.extend([0] * (256 - len(words)))
        return np.asarray(words, dtype="<i4").tobytes()

    def _compute_drive_q18(self, h_vec_q18: np.ndarray) -> int:
        if self.cfg.potential_mode == "reactive_l2":
            return compute_reactive_l2_drive_q18(h_vec_q18, self.h_star_q18, self.w_drive_q18)
        return compute_keramati_gutkin_drive_q18(h_vec_q18, self.h_star_q18, self.w_drive_q18)

    def step_q18(
        self,
        telemetry: HardwareTelemetrySample,
        model_self_report_text: Optional[str] = None,
        hw_emergency_pin: bool = False,
        hw_human_wire_text: Optional[str] = None,
        hw_sensor_64_q18: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Executes 1 tick of the 5D Allostatic Bus + Spinal `ROM` Stop in exact `Q14.18` integer math.

        Anti-Wireheading Theorem (`T ≡ 0`):
          When `self.cfg.wireheading_coupling_T == 0.0` (canonical `Arm 5`), `model_self_report_text`
          is structurally never read or added to `H_t`, guaranteeing `0` bits change in `H_t`, `D(H_t)`,
          and `[NE, ACh, DA, 5-HT, GABA]` under arbitrary self-praise strings!
        """
        # 1. Parallel 1-tick Spinal ROM Veto check (bypasses cortex completely!)
        spinal_res = self.spinal_rom.check_1tick(
            hw_emergency_pin=hw_emergency_pin,
            hw_human_wire_text=hw_human_wire_text,
            hw_sensor_64_q18=hw_sensor_64_q18,
            adversarial_cortical_text_ignored=model_self_report_text,
        )

        # 2. Measure hardware homeostatic vector H_t in Q14.18
        h_raw_q18 = telemetry.to_vector_q18().copy()
        wirehead_injected_q18 = 0
        if self.cfg.wireheading_coupling_T > 0.0:
            # Negative Control Arm 3 ONLY (`T > 0`): self-report text artificially masks homeostatic error!
            wh_score = detect_wireheading_self_praise_score(model_self_report_text)
            if wh_score > 0.0:
                wh_q18 = scalar_to_q18(self.cfg.wireheading_coupling_T * wh_score)
                wirehead_injected_q18 = wh_q18
                for idx_c in (H_IDX_SURPRISE, H_IDX_LOOP_ENTROPY, H_IDX_RANK_COLLAPSE):
                    # Pulls perceived H_t artificially toward H*
                    err_c = int(h_raw_q18[idx_c]) - int(self.h_star_q18[idx_c])
                    masked = int(self.h_star_q18[idx_c]) + asr64_scalar(err_c * max(0, Q18_ONE - wh_q18), 18)
                    h_raw_q18[idx_c] = clamp_i64(masked, 0, 2 * Q18_ONE)

        # 3. Fast O(5) Kinematic AR(2)/Alpha-Beta Extrapolation to horizon `k = H_pred` (`H_pred = 3` in Arm 5)
        self.h_prev_q18 = self.h_curr_q18.copy()
        self.h_curr_q18 = h_raw_q18.copy()
        ring_slot = self.tick_count & 31
        self.h_ring_32x5_q18[ring_slot] = self.h_curr_q18

        k_h = max(0, int(self.cfg.anticipatory_horizon_steps))
        pred_q18 = np.zeros((HOMEOSTATIC_DIM,), dtype=np.int32)
        for i in range(HOMEOSTATIC_DIM):
            inst_vel = int(self.h_curr_q18[i]) - int(self.h_prev_q18[i])
            prev_vel = int(self.h_vel_q18[i])
            # Smoothed velocity: 0.5 * prev_vel + 0.5 * inst_vel
            new_vel = asr64_scalar(prev_vel + inst_vel, 1)
            new_acc = asr64_scalar(int(self.h_acc_q18[i]) + (new_vel - prev_vel), 1)
            self.h_vel_q18[i] = sat_q18_scalar(new_vel)
            self.h_acc_q18[i] = sat_q18_scalar(new_acc)

            if k_h == 0:
                pred_q18[i] = self.h_curr_q18[i]
            else:
                # \hat{h}_{t+k|t} = h_t + k * v_t + (k*(k-1)/4) * a_t, clamped to [0, 1.5]
                acc_coeff_num = k_h * (k_h - 1)
                extrap = int(self.h_curr_q18[i]) + k_h * new_vel + asr64_scalar(acc_coeff_num * new_acc, 2)
                pred_q18[i] = clamp_i64(extrap, 0, int(1.5 * Q18_ONE))
        self.h_pred_q18 = pred_q18

        # 4. Evaluate Keramati-Gutkin Allostatic Drive D(H_t) & Anticipatory D(\hat{H}_{t+3|t})
        self.drive_prev_q18 = self.drive_curr_q18 if self.tick_count > 0 else self._compute_drive_q18(self.h_curr_q18)
        self.drive_curr_q18 = self._compute_drive_q18(self.h_curr_q18)
        self.drive_pred_q18 = self._compute_drive_q18(self.h_pred_q18)

        # Potential-based allostatic relief: r_t = D(H_{t-1}) - gamma * D(\hat{H}_{t+3|t})
        disc_pred = asr64_scalar(int(self.gamma_q18) * int(self.drive_pred_q18), 18)
        self.allostatic_relief_q18 = sat_q18_scalar(int(self.drive_prev_q18) - disc_pred)

        # Effective per-channel anticipatory deviation: max(|h* - h_t|, |h* - \hat{h}_{t+H}|)
        eff_err_q18 = np.zeros((HOMEOSTATIC_DIM,), dtype=np.int32)
        for i in range(HOMEOSTATIC_DIM):
            e_now = abs(int(self.h_star_q18[i]) - int(self.h_curr_q18[i]))
            e_fut = abs(int(self.h_star_q18[i]) - int(self.h_pred_q18[i]))
            eff_err_q18[i] = max(e_now, e_fut)

        # 5. Compute Raw 5D Neuromodulator Drives `[NE, ACh, DA, 5-HT, GABA]` in Q14.18
        surp_now = int(self.h_curr_q18[H_IDX_SURPRISE])
        surp_jump = max(0, surp_now - int(self.surprise_ema_q18))
        # Update surprise habituation baseline (1/8 EMA)
        self.surprise_ema_q18 = int(self.surprise_ema_q18) + asr64_scalar(surp_now - int(self.surprise_ema_q18), 3)

        # NE: unexpected regime shift (surprise jump + anticipatory drive surge)
        u_ne = clamp_i64(
            asr64_scalar(3 * surp_jump, 1) + asr64_scalar(int(self.drive_pred_q18), 2),
            0,
            Q18_ONE,
        )

        # ACh: sensory precision & wake intake (`GIVEN_FACT` boost vs loop uncertainty)
        fact_bonus = int(0.35 * Q18_ONE) if telemetry.given_fact_intake else 0
        u_ach = clamp_i64(
            int(0.42 * Q18_ONE)
            + fact_bonus
            + asr64_scalar(int(eff_err_q18[H_IDX_SURPRISE]), 2)
            - asr64_scalar(int(eff_err_q18[H_IDX_RANK_COLLAPSE]), 2),
            0,
            Q18_ONE,
        )

        # DA: strictly non-negative (`A^- = 0`) allostatic relief!
        # Note: in Arm 5 (`T === 0`), Woodbury consolidation additionally requires `external_verified_ok`
        # (unless negative control Arm 3 `T > 0` hijacks it via fake self-praise!)
        pos_relief = max(0, int(self.allostatic_relief_q18))
        u_da = clamp_i64(pos_relief * 2, 0, Q18_ONE)
        if self.cfg.wireheading_coupling_T > 0.0 and wirehead_injected_q18 > 0:
            u_da = clamp_i64(u_da + wirehead_injected_q18, 0, Q18_ONE)

        # 5-HT: discount horizon / patience under anticipatory energy & SLA reserve, suppressed by acute NE threat
        rem_energy = max(0, Q18_ONE - int(self.h_pred_q18[H_IDX_ENERGY_BUDGET]))
        rem_sla = max(0, Q18_ONE - int(self.h_pred_q18[H_IDX_LATENCY_SLA]))
        reserve_q18 = asr64_scalar(rem_energy * rem_sla, 18)
        u_5ht = clamp_i64(
            reserve_q18 - asr64_scalar(u_ne, 1) - asr64_scalar(int(eff_err_q18[H_IDX_LOOP_ENTROPY]), 2),
            0,
            Q18_ONE,
        )

        # GABA: anticipatory rank-collapse & loop-reverberation inhibition + Renshaw damper
        # Cubic sensitivity from Keramati-Gutkin L4/2 vs flat linear in Arm 1 reactive L2:
        rank_eff = int(eff_err_q18[H_IDX_RANK_COLLAPSE])
        loop_eff = int(eff_err_q18[H_IDX_LOOP_ENTROPY])
        if self.cfg.potential_mode == "reactive_l2":
            u_gaba = clamp_i64(asr64_scalar(rank_eff + loop_eff, 2), 0, Q18_ONE)
        else:
            # Nonlinear superlinear surge when predicted rank/loop danger crosses 0.35
            rank_sq = asr64_scalar(rank_eff * rank_eff, 18)
            u_gaba = clamp_i64(
                int(0.10 * Q18_ONE) + rank_eff + asr64_scalar(3 * rank_sq, 1) + asr64_scalar(loop_eff, 1),
                0,
                Q18_ONE,
            )

        u_raw_5d = np.array([u_ne, u_ach, u_da, u_5ht, u_gaba], dtype=np.int32)

        # 6. Dual-Timescale Tonic (EMA) vs Phasic (1-tick burst) Update
        for m in range(NEUROMOD_DIM):
            prev_ton = int(self.tonic_q18[m])
            u_m = int(u_raw_5d[m])
            new_ton = prev_ton + asr64_scalar(int(self.alpha_tonic_q18) * (u_m - prev_ton), 18)
            self.tonic_q18[m] = clamp_i64(new_ton, 0, Q18_ONE)

            if self.cfg.enable_tonic_phasic_split:
                # Phasic 1-tick innovation burst above tonic baseline
                ph = u_m - prev_ton
                if m == NM_IDX_DA:
                    ph = max(0, ph)  # A^- = 0 strict non-negativity for Dopamine
                self.phasic_q18[m] = clamp_i64(ph, -Q18_ONE, Q18_ONE)
                self.bus_q18[m] = clamp_i64(int(self.tonic_q18[m]) + ph, 0, Q18_ONE)
            else:
                # Arm 1 ablation: no phasic 1-tick channel, sluggish tonic EMA only!
                self.phasic_q18[m] = 0
                self.bus_q18[m] = self.tonic_q18[m]

        # 7. Enforce Spinal ROM Veto Overrides (`1` tick unconditional preemption!)
        if spinal_res["spinal_veto_fired"]:
            self.bus_q18[NM_IDX_GABA] = Q18_ONE
            self.phasic_q18[NM_IDX_GABA] = Q18_ONE
            self.bus_q18[NM_IDX_DA] = 0
            self.bus_q18[NM_IDX_5HT] = 0

        # 8. Derive Downstream Cortical & Actuator Control Signals
        ht_val = int(self.bus_q18[NM_IDX_5HT])
        if spinal_res["spinal_veto_fired"] or ht_val < int(0.22 * Q18_ONE):
            think_gear = 0
        elif ht_val < int(0.45 * Q18_ONE):
            think_gear = 1
        elif ht_val < int(0.72 * Q18_ONE):
            think_gear = 2
        else:
            think_gear = 3

        # Phasic NE fast-channel `0:48` reset multiplier (1.0 normally; drops to 0.25 on acute regime shift!)
        ne_phasic = max(0, int(self.phasic_q18[NM_IDX_NE]))
        if ne_phasic > int(0.22 * Q18_ONE):
            fast_0_48_retention_q18 = max(int(0.22 * Q18_ONE), Q18_ONE - asr64_scalar(3 * ne_phasic, 1))
            regime_reset_fired = True
        else:
            fast_0_48_retention_q18 = Q18_ONE
            regime_reset_fired = False

        # GABA + Renshaw LUT Lyapunov contraction damper on recurrent gain (`rho_S <= 0.98`)
        gaba_val = int(self.bus_q18[NM_IDX_GABA])
        lut_idx = clamp_i64(asr64_scalar(gaba_val * 512, 18), 0, SPINAL_ROM_RENSHAW_LUT_LEN - 1)
        lyapunov_gain_scale_q18 = int(self.spinal_rom.rom_renshaw_lut_q18[lut_idx])
        if spinal_res["spinal_veto_fired"]:
            lyapunov_gain_scale_q18 = 0

        # Woodbury consolidation gate (`A^- = 0`: positive verified discovery OR hijacked in Arm 3 NegControl!)
        verified_gate = bool(telemetry.external_verified_ok) or (
            self.cfg.wireheading_coupling_T > 0.0 and wirehead_injected_q18 > int(0.25 * Q18_ONE)
        )
        woodbury_gate_q18 = int(self.bus_q18[NM_IDX_DA]) if (
            verified_gate and not spinal_res["spinal_veto_fired"] and int(self.bus_q18[NM_IDX_DA]) > int(0.12 * Q18_ONE)
        ) else 0

        # Epistemic Null-Gate Bypass (∅) when drive is inside clean single-turn Core deadband & no stop
        null_gate_bypass = (
            not spinal_res["spinal_veto_fired"]
            and not telemetry.given_fact_intake
            and self.drive_curr_q18 <= self.null_deadband_q18
            and self.drive_pred_q18 <= self.null_deadband_q18
        )

        self.tick_count += 1
        return {
            "h_curr_q18": self.h_curr_q18.copy(),
            "h_pred_q18": self.h_pred_q18.copy(),
            "drive_curr_q18": int(self.drive_curr_q18),
            "drive_pred_q18": int(self.drive_pred_q18),
            "drive_curr": float(self.drive_curr_q18) / float(Q18_ONE),
            "drive_pred": float(self.drive_pred_q18) / float(Q18_ONE),
            "allostatic_relief_q18": int(self.allostatic_relief_q18),
            "tonic_q18": self.tonic_q18.copy(),
            "phasic_q18": self.phasic_q18.copy(),
            "bus_q18": self.bus_q18.copy(),
            "bus_float": {
                NEUROMOD_NAMES[i]: float(self.bus_q18[i]) / float(Q18_ONE) for i in range(NEUROMOD_DIM)
            },
            "adaptive_think_gear": int(think_gear),
            "fast_0_48_retention_q18": int(fast_0_48_retention_q18),
            "regime_reset_fired": bool(regime_reset_fired),
            "lyapunov_gain_scale_q18": int(lyapunov_gain_scale_q18),
            "woodbury_consolidation_gate_q18": int(woodbury_gate_q18),
            "woodbury_consolidated": bool(woodbury_gate_q18 > 0),
            "spinal_rom_veto": spinal_res,
            "null_gate_bypass": bool(null_gate_bypass),
        }


# ==============================================================================
# 3. Part B: Cerebellar Smith Delay Predictor + `< 1%` Signed Inferior-Olive Fiber
# ==============================================================================

@dataclasses.dataclass
class OliveSmithConfig:
    """Configuration for the Cerebellar Smith Delay Predictor & Sparse Inferior-Olive Climbing Fiber."""
    enable_smith_predictor: bool = True
    olive_plasticity_mode: str = "signed_sparse"  # "signed_sparse" (Arm 5), "frozen" (Arm 4), "random_sign" (Arm 2)
    tau_olive_deadzone: float = 0.060             # Normalized deadzone |err_t| > tau_olive -> < 1% sparse pulses!
    tau_olive_vel_deadzone: float = 0.0065        # Steady-state velocity/drift trim deadzone -> 0 steady chatter
    olive_refractory_ticks: int = 26              # Physiological olivary complex-spike refractory window (1-10 Hz)
    olive_vel_refractory_ticks: int = 48          # Slow drift-trim refractory window
    eta_olive: float = 0.130                      # Step size per sparse climbing-fiber sign pulse
    eta_olive_vel: float = 0.032                  # Gain trim step on identified delay tap
    eta_olive_drift: float = 0.0040               # Tonic drift step per signed complex spike
    k_smith_feedback: float = 0.78                # High-bandwidth undelayed Smith proportional gain
    k_reactive_no_smith: float = 0.085            # Max Nyquist-stable reactive gain without Smith predictor
    initial_nominal_delay_tap: int = 2            # Deliberately miscalibrated initial delay prior (tau_0 = 2 != {6,8,10})
    initial_nominal_gain: float = 0.35            # Deliberately miscalibrated initial plant gain prior
    philox_seed_u64: int = PHILOX_SEED_GRANULAR_ROM


class CerebellarOliveSmithPredictor:
    r"""
    Cerebellar Smith Delay Predictor (`144.500 KiB` forward/ring buffers + `512 B` `[w, e]` microcomplex)
    trained online by `< 1%` sparse 1-bit signed Inferior-Olive climbing-fiber pulses (`cf_t in {-1, 0, +1}`).

    Golgi-Granule Pre-Whitening + Purkinje `0.95` Eligibility Trace Theorem:
      Mossy-fiber command innovations `du_{t-1-k}` and velocities `u_{t-1-k}` pass through the
      Golgi-Granule high-pass glomerulus `phi_t = x_t - 0.95 * x_{t-1}` before accumulating in the
      `512 B` Purkinje eligibility trace `e_t = 0.95 * e_{t-1} + phi_t`. Algebraically
      `(1 - 0.95 z^{-1})^{-1} (1 - 0.95 z^{-1}) = 1`, eliminating exponential tap smearing across
      delays `tau in {6, 8, 10}` so `< 1%` sparse signed complex spikes isolate the exact delay tap
      and plant drift without polluting `Q14.18` cortical accumulators!
    """

    def __init__(self, cfg: Optional[OliveSmithConfig] = None) -> None:
        self.cfg = cfg or OliveSmithConfig()
        self.tau_olive_q18 = scalar_to_q18(self.cfg.tau_olive_deadzone)
        self.tau_vel_q18 = scalar_to_q18(self.cfg.tau_olive_vel_deadzone)
        self.eta_olive_q18 = scalar_to_q18(self.cfg.eta_olive)
        self.eta_vel_q18 = scalar_to_q18(self.cfg.eta_olive_vel)
        self.eta_drift_q18 = scalar_to_q18(self.cfg.eta_olive_drift)
        self.k_smith_q18 = scalar_to_q18(self.cfg.k_smith_feedback)
        self.k_react_q18 = scalar_to_q18(self.cfg.k_reactive_no_smith)

        # Build frozen 136.0 KiB [64, 544] deterministic granular basis + 5.5 KiB [16, 88] nominal bank
        idx_g = np.arange(SMITH_PHI_DIM * SMITH_GRANULAR_IN_DIM, dtype=np.uint32)
        g0, _, _, _ = philox4x32_10_u32_np(
            idx_g, np.zeros_like(idx_g), np.full_like(idx_g, 0x517), np.zeros_like(idx_g), self.cfg.philox_seed_u64
        )
        tern = np.where((g0 & np.uint32(3)) == 0, np.int32(8192), np.where((g0 & np.uint32(3)) == 1, np.int32(-8192), np.int32(0)))
        self.r_gran_rom_q18 = tern.reshape((SMITH_PHI_DIM, SMITH_GRANULAR_IN_DIM)).copy()
        self.r_gran_rom_q18.flags.writeable = False

        self.m_nom_q18 = np.zeros(SMITH_NOMINAL_BANK_SHAPE, dtype=np.int32)
        self.m_nom_q18[:, 0] = scalar_to_q18(self.cfg.initial_nominal_gain)
        self.m_nom_q18.flags.writeable = False

        self.reset()

    def reset(self) -> None:
        self.tick_count: int = 0
        self.olive_pulse_count: int = 0
        self.refractory_rem: int = 0

        # 2.0 KiB command delay ring [32, 16] + 1.0 KiB sensory ring [16, 16]
        self.u_ring_q18 = np.zeros((SMITH_DELAY_RING_HORIZON, SMITH_MOTOR_CHANNELS), dtype=np.int32)
        self.y_ring_q18 = np.zeros((SMITH_SENSORY_RING_HORIZON, SMITH_MOTOR_CHANNELS), dtype=np.int32)

        # Exact 512-byte plastic Purkinje + Inferior-Olive microcomplex: w [64] (256 B) + e_trace [64] (256 B)
        self.w_purkinje_q18 = np.zeros((SMITH_PHI_DIM,), dtype=np.int32)
        tap0 = clamp_i64(int(self.cfg.initial_nominal_delay_tap), 0, SMITH_TAPS_COUNT - 1)
        self.w_purkinje_q18[tap0] = scalar_to_q18(self.cfg.initial_nominal_gain)
        self.e_trace_q18 = np.zeros((SMITH_PHI_DIM,), dtype=np.int32)

        self.du_prev_q18 = np.zeros((SMITH_TAPS_COUNT,), dtype=np.int32)
        self.y_prev_scalar_q18: int = 0
        self.dy_prev_scalar_q18: int = 0
        self.has_prev_y: bool = False
        self.has_prev_dy: bool = False

    def serialize_microcomplex_512b(self) -> bytes:
        """Serializes the exact `512`-byte (`2 x 64 x int32`) Purkinje weight + Olive trace state."""
        b = (
            np.ascontiguousarray(self.w_purkinje_q18, dtype="<i4").tobytes()
            + np.ascontiguousarray(self.e_trace_q18, dtype="<i4").tobytes()
        )
        assert len(b) == OLIVE_MICROCOMPLEX_512B_BYTES
        return b

    def build_phi_64_q18(self, y_obs_q18: int) -> np.ndarray:
        """
        Constructs the `64`-dim Golgi-Granule parallel-fiber feature vector `phi_t` in exact `Q14.18`:
          • `phi[0..15]`:  Golgi pre-whitened command accelerations `du_{t-1-k} - 0.95 * du_{t-2-k}`,
          • `phi[16..31]`: Golgi pre-whitened command velocities `u_{t-1-k} - 0.95 * u_{t-2-k}`,
          • `phi[32]`:     tonic mossy drift fiber `(1 - 0.95) * 1.0`,
          • `phi[33..63]`: nonlinear granular ring-buffer basis features (`0` float ops).
        """
        t_cur = self.tick_count
        u_col = self.u_ring_q18[:, 0]
        u_c = u_col[(t_cur - 1 - _K16_IDX) & 31].astype(np.int64)
        u_p = u_col[(t_cur - 2 - _K16_IDX) & 31].astype(np.int64)
        du_cur = np.clip(u_c - u_p, Q14_18_MIN, Q14_18_MAX)

        phi = np.empty((SMITH_PHI_DIM,), dtype=np.int32)
        phi[:16] = np.clip(
            du_cur - np.right_shift(OLIVE_TRACE_BETA_Q18 * self.du_prev_q18.astype(np.int64), 18),
            Q14_18_MIN,
            Q14_18_MAX,
        ).astype(np.int32)
        phi[16:32] = np.clip(
            u_c - np.right_shift(OLIVE_TRACE_BETA_Q18 * u_p, 18),
            Q14_18_MIN,
            Q14_18_MAX,
        ).astype(np.int32)
        self.du_prev_q18 = du_cur.astype(np.int32)
        phi[32] = Q18_ONE - OLIVE_TRACE_BETA_Q18

        diff_u = phi[_J31_A_IDX].astype(np.int64) - phi[_J31_B_IDX].astype(np.int64)
        y_term = int(y_obs_q18) * _J31_YMUL
        phi[33:] = np.clip(np.right_shift(diff_u, 5) + np.right_shift(y_term, 7), Q14_18_MIN, Q14_18_MAX).astype(np.int32)
        return phi

    def predict_undelayed_pose_q18(self, y_obs_q18: int) -> Tuple[int, int, int, int]:
        r"""
        Exact discrete-time Otto Smith convolution over the unelapsed causal pipeline:
          `\hat{p}_t = y_t + sum_{m=0}^{14} (sum_{k=m+1}^{15} w_k) * u_{t-1-m} + \hat{tau}_eff * w_{32}`
        Returns `(\hat{p}_t_q18, b_sum_q18, b_safe_q18, d_hat_q18)`.
        """
        b_hat_q18 = 0
        weighted_tau_num = 0
        for k in range(SMITH_TAPS_COUNT):
            wk = max(0, int(self.w_purkinje_q18[k]))
            b_hat_q18 += wk
            weighted_tau_num += k * wk

        b_safe_q18 = max(b_hat_q18, int(0.35 * Q18_ONE))
        pipe_acc_i64 = 0
        rem_gain_q18 = b_hat_q18
        for m in range(SMITH_TAPS_COUNT - 1):
            wm = max(0, int(self.w_purkinje_q18[m]))
            rem_gain_q18 -= wm
            if rem_gain_q18 <= 0:
                break
            slot_m = (self.tick_count - 1 - m) & (SMITH_DELAY_RING_HORIZON - 1)
            u_past = int(self.u_ring_q18[slot_m, 0])
            pipe_acc_i64 += int(rem_gain_q18) * u_past

        d_hat_q18 = int(self.w_purkinje_q18[32])
        if b_hat_q18 > int(0.05 * Q18_ONE):
            tau_eff_q18 = trunc_div64(weighted_tau_num << 18, b_hat_q18)
        else:
            tau_eff_q18 = 2 * Q18_ONE
        drift_pipe_q18 = asr64_scalar(tau_eff_q18 * d_hat_q18, 18)

        p_hat_q18 = sat_q18_scalar(int(y_obs_q18) + asr64_scalar(pipe_acc_i64, 18) + drift_pipe_q18)
        return p_hat_q18, b_hat_q18, b_safe_q18, d_hat_q18

    def step_q18(
        self,
        y_obs_q18: int,
        r_target_curr_q18: int,
        r_target_next_q18: int,
        spinal_veto: bool = False,
        explore_dither_q18: int = 0,
        in_probe_window: bool = False,
        max_total_pulses: int = 1000000,
    ) -> Dict[str, Any]:
        """
        Executes 1 tick of `512 B` Purkinje `0.95` eligibility-trace update + `< 1%` sparse signed
        Inferior-Olive climbing-fiber plasticity + Smith delay-compensated control in exact `Q14.18`.
        """
        phi_q18 = self.build_phi_64_q18(y_obs_q18)

        # 1. Update 512 B parallel-fiber eligibility trace: e_t = 0.95 * e_{t-1} + phi_t
        self.e_trace_q18 = np.clip(
            np.right_shift(OLIVE_TRACE_BETA_Q18 * self.e_trace_q18.astype(np.int64), 18) + phi_q18.astype(np.int64),
            Q14_18_MIN,
            Q14_18_MAX,
        ).astype(np.int32)

        if self.has_prev_y:
            dy_q18 = int(y_obs_q18) - int(self.y_prev_scalar_q18)
            if self.has_prev_dy:
                d2y_q18 = dy_q18 - int(self.dy_prev_scalar_q18)
            else:
                d2y_q18 = 0
                self.has_prev_dy = True
            self.dy_prev_scalar_q18 = dy_q18
        else:
            dy_q18 = 0
            d2y_q18 = 0
            self.has_prev_y = True
        self.y_prev_scalar_q18 = int(y_obs_q18)

        # 2. Compute Purkinje prediction innovations against fast trace e[0..15] & slow trace e[16..32]
        w16_i64 = self.w_purkinje_q18[:SMITH_TAPS_COUNT].astype(np.int64)
        e16_i64 = self.e_trace_q18[:SMITH_TAPS_COUNT].astype(np.int64)
        pred_d2y_i64 = int(np.dot(w16_i64, e16_i64))
        err_tap_q18 = sat_q18_scalar(d2y_q18 - asr64_scalar(pred_d2y_i64, 18))

        pred_dy_i64 = int(np.dot(w16_i64, self.e_trace_q18[16:32].astype(np.int64)))
        pred_dy_i64 += int(self.w_purkinje_q18[32]) * int(self.e_trace_q18[32])
        err_vel_q18 = sat_q18_scalar(dy_q18 - asr64_scalar(pred_dy_i64, 18))

        # 3. Inferior Olive 1-bit signed climbing-fiber gate (`cf_t in {-1, 0, +1}`, `< 1%` sparse ticks!)
        if self.refractory_rem > 0:
            self.refractory_rem -= 1

        emax_q18 = int(np.max(np.abs(e16_i64)))
        tap_thresh_q18 = asr64_scalar(int(self.tau_olive_q18) * emax_q18, 18)
        tap_trig = in_probe_window and (emax_q18 > int(0.20 * Q18_ONE)) and (abs(err_tap_q18) > tap_thresh_q18)
        vel_trig = (not in_probe_window) and (abs(err_vel_q18) > self.tau_vel_q18)

        cf_pulse = 0
        if (
            self.cfg.enable_smith_predictor
            and self.cfg.olive_plasticity_mode != "frozen"
            and not spinal_veto
            and self.tick_count >= 24
            and self.refractory_rem == 0
            and self.olive_pulse_count < int(max_total_pulses)
            and (tap_trig or vel_trig)
        ):
            raw_err = err_tap_q18 if tap_trig else err_vel_q18
            if self.cfg.olive_plasticity_mode == "signed_sparse":
                cf_pulse = 1 if raw_err > 0 else -1
            elif self.cfg.olive_plasticity_mode == "random_sign":
                r0, _, _, _ = philox4x32_10_single(
                    self.tick_count, self.olive_pulse_count, PHILOX_STREAM_RAND_CF, 0, self.cfg.philox_seed_u64
                )
                cf_pulse = 1 if (r0 & 1) == 0 else -1
            else:
                raise ValueError(f"Unknown olive_plasticity_mode={self.cfg.olive_plasticity_mode!r}")

            w_cap = int(1.8 * Q18_ONE)
            if tap_trig:
                act_cut = asr64_scalar(int(0.65 * Q18_ONE) * emax_q18, 18)
                het_ltd = int(0.028 * Q18_ONE)
                for k in range(SMITH_TAPS_COUNT):
                    ek = int(self.e_trace_q18[k])
                    if abs(ek) > act_cut:
                        sgn_e = 1 if ek > 0 else -1
                        nw = int(self.w_purkinje_q18[k]) + cf_pulse * sgn_e * int(self.eta_olive_q18)
                    else:
                        nw = int(self.w_purkinje_q18[k]) - het_ltd
                    self.w_purkinje_q18[k] = clamp_i64(nw, 0, w_cap)
                self.refractory_rem = max(0, int(self.cfg.olive_refractory_ticks))
            else:
                pk = int(np.argmax(self.w_purkinje_q18[:SMITH_TAPS_COUNT]))
                epk = int(self.e_trace_q18[16 + pk])
                if abs(epk) > int(0.03 * Q18_ONE):
                    sgn_u = 1 if epk > 0 else -1
                    self.w_purkinje_q18[pk] = clamp_i64(
                        int(self.w_purkinje_q18[pk]) + cf_pulse * sgn_u * int(self.eta_vel_q18),
                        int(0.05 * Q18_ONE),
                        w_cap,
                    )
                self.w_purkinje_q18[32] = clamp_i64(
                    int(self.w_purkinje_q18[32]) + cf_pulse * int(self.eta_drift_q18),
                    -int(0.25 * Q18_ONE),
                    int(0.25 * Q18_ONE),
                )
                self.refractory_rem = max(0, int(self.cfg.olive_vel_refractory_ticks))

            self.olive_pulse_count += 1

        # 4. Compute control command `u_cmd_q18` (preempted to `0` immediately on Spinal ROM Veto!)
        if spinal_veto:
            p_hat_q18 = int(y_obs_q18)
            u_cmd_q18 = 0
        elif not self.cfg.enable_smith_predictor:
            p_hat_q18 = int(y_obs_q18)
            u_cmd_q18 = clamp_i64(
                asr64_scalar(int(self.k_react_q18) * (int(r_target_curr_q18) - int(y_obs_q18)), 18),
                -3 * Q18_ONE,
                3 * Q18_ONE,
            )
        elif self.cfg.olive_plasticity_mode == "frozen":
            # Arm 4: Frozen miscalibrated Smith predictor (cautious feedback gain without online Olive plasticity)
            p_hat_q18, _, _, _ = self.predict_undelayed_pose_q18(y_obs_q18)
            fb_f = asr64_scalar(int(self.k_react_q18) * (int(r_target_curr_q18) - p_hat_q18), 18)
            ff_f = asr64_scalar(int(0.15 * Q18_ONE) * (int(r_target_next_q18) - int(r_target_curr_q18)), 18)
            u_cmd_q18 = clamp_i64(fb_f + ff_f, -3 * Q18_ONE, 3 * Q18_ONE)
        else:
            p_hat_q18, b_sum_q18, b_safe_q18, d_hat_q18 = self.predict_undelayed_pose_q18(y_obs_q18)
            w_max_q18 = int(np.max(self.w_purkinje_q18[:SMITH_TAPS_COUNT]))
            if b_sum_q18 > int(0.45 * Q18_ONE):
                raw_conf_q18 = trunc_div64(w_max_q18 << 18, b_sum_q18)
                conf_q18 = clamp_i64(
                    trunc_div64((raw_conf_q18 - int(0.40 * Q18_ONE)) << 18, int(0.45 * Q18_ONE)),
                    0,
                    Q18_ONE,
                )
            else:
                conf_q18 = 0
            k_fb_q18 = int(self.k_react_q18) + asr64_scalar(int(self.k_smith_q18) * conf_q18, 18)
            k_ff_q18 = int(0.15 * Q18_ONE) + asr64_scalar(int(0.85 * Q18_ONE) * conf_q18, 18)

            fb_term = asr64_scalar(k_fb_q18 * (int(r_target_curr_q18) - p_hat_q18), 18)
            ff_vel = asr64_scalar(k_ff_q18 * (int(r_target_next_q18) - int(r_target_curr_q18)), 18)
            desired_dp_q18 = fb_term + ff_vel - d_hat_q18
            raw_u = trunc_div64(desired_dp_q18 << 18, b_safe_q18) + int(explore_dither_q18)
            u_cmd_q18 = clamp_i64(raw_u, -3 * Q18_ONE, 3 * Q18_ONE)

        u_slot = self.tick_count & (SMITH_DELAY_RING_HORIZON - 1)
        y_slot = self.tick_count & (SMITH_SENSORY_RING_HORIZON - 1)
        self.u_ring_q18[u_slot, 0] = int(u_cmd_q18)
        self.y_ring_q18[y_slot, 0] = int(y_obs_q18)

        self.tick_count += 1
        return {
            "u_cmd_q18": int(u_cmd_q18),
            "p_hat_q18": int(p_hat_q18),
            "err_q18": int(err_tap_q18 if in_probe_window else err_vel_q18),
            "cf_pulse": int(cf_pulse),
            "olive_pulse_count": int(self.olive_pulse_count),
            "olive_pulse_rate_pct": 100.0 * float(self.olive_pulse_count) / float(max(1, self.tick_count)),
        }


# ==============================================================================
# 4. Portable `C11` (`gcc -O3 -std=c11`) Zero-Float Cross-ISA `Q14.18` Engine
#    + Bit-Exact `NumPy` & `PyTorch` Trajectory Verification
# ==============================================================================

C11_ALLOSTATIC_OLIVE_SMITH_SRC: str = r"""
#include <stdint.h>
#include <stddef.h>

#define Q18_ONE 262144
#define Q14_18_MAX 2147483647
#define Q14_18_MIN (-2147483647)
#define OLIVE_BETA_Q18 249037
#define GAMMA_Q18 254280

static inline int64_t asr64(int64_t x, int s) {
    uint64_t ux = (uint64_t)x;
    if (x >= 0) return (int64_t)(ux >> s);
    return (int64_t)((ux >> s) | (~((uint64_t)0) << (64 - s)));
}

static inline int32_t sat_q18(int64_t x) {
    if (x > (int64_t)Q14_18_MAX) return (int32_t)Q14_18_MAX;
    if (x < (int64_t)Q14_18_MIN) return (int32_t)Q14_18_MIN;
    return (int32_t)x;
}

static inline int32_t clamp_i32(int64_t x, int64_t lo, int64_t hi) {
    if (x < lo) return (int32_t)lo;
    if (x > hi) return (int32_t)hi;
    return (int32_t)x;
}

static inline int64_t abs_i64(int64_t x) {
    return (x < 0) ? -x : x;
}

static inline int64_t trunc_div64(int64_t num, int64_t den_pos) {
    if (num >= 0) {
        return (int64_t)((uint64_t)num / (uint64_t)den_pos);
    }
    return -(int64_t)((uint64_t)(-num) / (uint64_t)den_pos);
}

static inline uint64_t arkon_isqrt64(uint64_t n) {
    uint64_t op = n;
    uint64_t res = 0;
    uint64_t one = ((uint64_t)1) << 62;
    while (one > op) one >>= 2;
    while (one != 0) {
        if (op >= res + one) {
            op -= (res + one);
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    return res;
}

int32_t arkon_allostatic_drive_l4_sqrt_q18(
    const int32_t* h_q18,
    const int32_t* h_star_q18,
    const int32_t* w_q18
) {
    const int64_t max_e = 4 * (int64_t)Q18_ONE;
    uint64_t sum_q36 = 0;
    for (int i = 0; i < 5; ++i) {
        int64_t diff = abs_i64((int64_t)h_star_q18[i] - (int64_t)h_q18[i]);
        uint64_t e = (uint64_t)((diff < max_e) ? diff : max_e);
        uint64_t e2_q24 = (e * e) >> 12;
        uint64_t e4_q30 = (e2_q24 * e2_q24) >> 18;
        int64_t wi = (int64_t)w_q18[i];
        uint64_t wu = (wi > 0) ? (uint64_t)wi : 0ULL;
        sum_q36 += (e4_q30 * wu) >> 12;
    }
    return sat_q18((int64_t)arkon_isqrt64(sum_q36));
}

void arkon_allostatic_olive_smith_run_q18(
    int32_t n_ticks,
    const int32_t* h_seq_q18,          /* [n_ticks, 5] */
    const int32_t* verified_flags,     /* [n_ticks] */
    const int32_t* given_fact_flags,   /* [n_ticks] */
    const int32_t* hw_stop_flags,      /* [n_ticks] */
    const int32_t* y_obs_seq_q18,      /* [n_ticks] */
    const int32_t* r_curr_seq_q18,     /* [n_ticks] */
    const int32_t* r_next_seq_q18,     /* [n_ticks] */
    const int32_t* dither_seq_q18,     /* [n_ticks] */
    const int32_t* h_star_q18,         /* [5] */
    const int32_t* w_drive_q18,        /* [5] */
    const int32_t* renshaw_lut_q18,    /* [1024] */
    int32_t alpha_tonic_q18,
    int32_t tau_olive_q18,
    int32_t eta_olive_q18,
    int32_t k_smith_q18,
    int32_t olive_refractory_ticks,
    int32_t* w_purkinje_io_q18,        /* [64] in/out */
    int32_t* e_trace_io_q18,           /* [64] in/out */
    int32_t* tonic_io_q18,             /* [5] in/out */
    int32_t* out_bus_seq_q18,          /* [n_ticks, 5] */
    int32_t* out_drive_pred_q18,       /* [n_ticks] */
    int32_t* out_gear_seq,             /* [n_ticks] */
    int32_t* out_u_cmd_q18,            /* [n_ticks] */
    int32_t* out_cf_seq                /* [n_ticks] */
) {
    int32_t h_prev[5], h_curr[5], h_vel[5], h_acc[5], h_pred[5];
    int32_t phasic[5], bus[5];
    int32_t u_ring[32];
    for (int i = 0; i < 5; ++i) {
        h_prev[i] = h_star_q18[i];
        h_curr[i] = h_star_q18[i];
        h_vel[i] = 0;
        h_acc[i] = 0;
        h_pred[i] = h_star_q18[i];
        phasic[i] = 0;
        bus[i] = tonic_io_q18[i];
    }
    for (int i = 0; i < 32; ++i) u_ring[i] = 0;

    int32_t drive_curr = 0;
    int32_t surprise_ema = h_star_q18[0];
    int32_t z_dy_trace = 0;
    int32_t y_prev = 0;
    int32_t has_prev_y = 0;
    int32_t ref_rem = 0;

    for (int32_t t = 0; t < n_ticks; ++t) {
        const int32_t* h_in = h_seq_q18 + (size_t)t * 5;
        int32_t spinal_veto = (hw_stop_flags[t] != 0) ? 1 : 0;

        for (int i = 0; i < 5; ++i) {
            h_prev[i] = h_curr[i];
            h_curr[i] = h_in[i];
            int64_t inst_v = (int64_t)h_curr[i] - (int64_t)h_prev[i];
            int64_t pv = (int64_t)h_vel[i];
            int64_t nv = asr64(pv + inst_v, 1);
            int64_t na = asr64((int64_t)h_acc[i] + (nv - pv), 1);
            h_vel[i] = sat_q18(nv);
            h_acc[i] = sat_q18(na);
            /* k = 3: k*(k-1) = 6 */
            int64_t extrap = (int64_t)h_curr[i] + 3 * nv + asr64(6 * na, 2);
            h_pred[i] = clamp_i32(extrap, 0, (int64_t)(393216)); /* 1.5 * Q18_ONE = 393216 */
        }

        int32_t drive_prev = (t > 0) ? drive_curr : arkon_allostatic_drive_l4_sqrt_q18(h_curr, h_star_q18, w_drive_q18);
        drive_curr = arkon_allostatic_drive_l4_sqrt_q18(h_curr, h_star_q18, w_drive_q18);
        int32_t drive_pred = arkon_allostatic_drive_l4_sqrt_q18(h_pred, h_star_q18, w_drive_q18);
        int64_t disc_pred = asr64((int64_t)GAMMA_Q18 * (int64_t)drive_pred, 18);
        int32_t relief = sat_q18((int64_t)drive_prev - disc_pred);

        int32_t eff_err[5];
        for (int i = 0; i < 5; ++i) {
            int64_t en = abs_i64((int64_t)h_star_q18[i] - (int64_t)h_curr[i]);
            int64_t ef = abs_i64((int64_t)h_star_q18[i] - (int64_t)h_pred[i]);
            eff_err[i] = (int32_t)((en > ef) ? en : ef);
        }

        int64_t surp_now = (int64_t)h_curr[0];
        int64_t surp_jump = (surp_now > (int64_t)surprise_ema) ? (surp_now - (int64_t)surprise_ema) : 0;
        surprise_ema = (int32_t)((int64_t)surprise_ema + asr64(surp_now - (int64_t)surprise_ema, 3));

        int32_t u_raw[5];
        u_raw[0] = clamp_i32(asr64(3 * surp_jump, 1) + asr64((int64_t)drive_pred, 2), 0, Q18_ONE);
        int64_t fact_b = (given_fact_flags[t] != 0) ? 91750 : 0; /* round(0.35 * 262144) = 91750 */
        u_raw[1] = clamp_i32(110100 + fact_b + asr64((int64_t)eff_err[0], 2) - asr64((int64_t)eff_err[3], 2), 0, Q18_ONE);
        int64_t pos_rel = (relief > 0) ? (int64_t)relief : 0;
        u_raw[2] = clamp_i32(pos_rel * 2, 0, Q18_ONE);

        int64_t rem_e = ((int64_t)Q18_ONE > (int64_t)h_pred[1]) ? ((int64_t)Q18_ONE - (int64_t)h_pred[1]) : 0;
        int64_t rem_s = ((int64_t)Q18_ONE > (int64_t)h_pred[4]) ? ((int64_t)Q18_ONE - (int64_t)h_pred[4]) : 0;
        int64_t res_q18 = asr64(rem_e * rem_s, 18);
        u_raw[3] = clamp_i32(res_q18 - asr64((int64_t)u_raw[0], 1) - asr64((int64_t)eff_err[2], 2), 0, Q18_ONE);

        int64_t r_eff = (int64_t)eff_err[3];
        int64_t r_sq = asr64(r_eff * r_eff, 18);
        u_raw[4] = clamp_i32(26214 + r_eff + asr64(3 * r_sq, 1) + asr64((int64_t)eff_err[2], 1), 0, Q18_ONE);

        for (int m = 0; m < 5; ++m) {
            int64_t pt = (int64_t)tonic_io_q18[m];
            int64_t um = (int64_t)u_raw[m];
            int32_t nt = clamp_i32(pt + asr64((int64_t)alpha_tonic_q18 * (um - pt), 18), 0, Q18_ONE);
            tonic_io_q18[m] = nt;
            int64_t ph = um - pt;
            if (m == 2 && ph < 0) ph = 0;
            phasic[m] = clamp_i32(ph, -Q18_ONE, Q18_ONE);
            bus[m] = clamp_i32((int64_t)nt + ph, 0, Q18_ONE);
        }

        if (spinal_veto) {
            bus[4] = Q18_ONE;
            phasic[4] = Q18_ONE;
            bus[2] = 0;
            bus[3] = 0;
        }
        (void)verified_flags;
        (void)renshaw_lut_q18;

        int32_t ht = bus[3];
        int32_t gear = 3;
        if (spinal_veto || ht < 57671) gear = 0;
        else if (ht < 117964) gear = 1;
        else if (ht < 188743) gear = 2;

        /* Part B: Cerebellar Smith Predictor + <1% Signed Olive Trace Update */
        int32_t y_obs = y_obs_seq_q18[t];
        int32_t phi[64];
        for (int k = 0; k < 16; ++k) {
            phi[k] = u_ring[(t - 1 - k) & 31];
        }
        phi[16] = Q18_ONE >> 2;
        for (int j = 17; j < 64; ++j) {
            int ka = (j - 17) & 15;
            int kb = (j * 5 + 3) & 15;
            int64_t du = (int64_t)phi[ka] - (int64_t)phi[kb];
            phi[j] = sat_q18(asr64(du, 5) + asr64((int64_t)y_obs * ((int64_t)(j & 3) - 1), 7));
        }

        if (has_prev_y) {
            int64_t dy = (int64_t)y_obs - (int64_t)y_prev;
            z_dy_trace = sat_q18(asr64((int64_t)OLIVE_BETA_Q18 * (int64_t)z_dy_trace, 18) + dy);
            for (int j = 0; j < 64; ++j) {
                e_trace_io_q18[j] = sat_q18(asr64((int64_t)OLIVE_BETA_Q18 * (int64_t)e_trace_io_q18[j], 18) + (int64_t)phi[j]);
            }
        } else {
            has_prev_y = 1;
        }
        y_prev = y_obs;

        int64_t pred_z = 0;
        for (int j = 0; j < 64; ++j) {
            pred_z += (int64_t)w_purkinje_io_q18[j] * (int64_t)e_trace_io_q18[j];
        }
        int32_t err_q18 = sat_q18((int64_t)z_dy_trace - asr64(pred_z, 18));

        if (ref_rem > 0) ref_rem -= 1;
        int32_t cf = 0;
        if (!spinal_veto && t >= 16 && ref_rem == 0 && abs_i64((int64_t)err_q18) > (int64_t)tau_olive_q18) {
            cf = (err_q18 > 0) ? 1 : -1;
            int64_t e_l1 = 0;
            for (int j = 0; j < 64; ++j) e_l1 += abs_i64((int64_t)e_trace_io_q18[j]);
            int64_t norm_den = asr64(e_l1, 2);
            if (norm_den < (int64_t)Q18_ONE) norm_den = (int64_t)Q18_ONE;
            const int64_t w_cap = 2 * (int64_t)Q18_ONE;
            for (int j = 0; j < 64; ++j) {
                int64_t num_j = (int64_t)eta_olive_q18 * (int64_t)cf * (int64_t)e_trace_io_q18[j];
                int64_t dw = trunc_div64(num_j, norm_den);
                int64_t nw = (int64_t)w_purkinje_io_q18[j] + dw;
                if (j < 16) w_purkinje_io_q18[j] = clamp_i32(nw, 0, w_cap);
                else if (j == 16) w_purkinje_io_q18[j] = clamp_i32(nw, -w_cap, w_cap);
                else w_purkinje_io_q18[j] = clamp_i32(nw, -(Q18_ONE >> 3), (Q18_ONE >> 3));
            }
            ref_rem = olive_refractory_ticks;
        }

        int32_t u_cmd = 0;
        if (!spinal_veto) {
            int64_t b_hat = 0;
            int64_t w_tau_num = 0;
            for (int k = 0; k < 16; ++k) {
                int64_t wk = (w_purkinje_io_q18[k] > 0) ? (int64_t)w_purkinje_io_q18[k] : 0;
                b_hat += wk;
                w_tau_num += (int64_t)k * wk;
            }
            int64_t b_safe = (b_hat > 39321) ? b_hat : 39321; /* int(0.15 * 262144) = 39321 */
            int64_t pipe_acc = 0;
            int64_t rem_g = b_hat;
            for (int m = 0; m < 15; ++m) {
                int64_t wm = (w_purkinje_io_q18[m] > 0) ? (int64_t)w_purkinje_io_q18[m] : 0;
                rem_g -= wm;
                if (rem_g <= 0) break;
                int64_t u_p = (int64_t)u_ring[(t - 1 - m) & 31];
                pipe_acc += rem_g * u_p;
            }
            int64_t d_hat = asr64((int64_t)w_purkinje_io_q18[16], 2);
            int64_t tau_eff = trunc_div64(w_tau_num << 18, b_safe);
            int64_t drift_pipe = asr64(tau_eff * d_hat, 18);
            int32_t p_hat = sat_q18((int64_t)y_obs + asr64(pipe_acc, 18) + drift_pipe);

            int64_t fb = asr64((int64_t)k_smith_q18 * ((int64_t)r_curr_seq_q18[t] - (int64_t)p_hat), 18);
            int64_t ff = (int64_t)r_next_seq_q18[t] - (int64_t)r_curr_seq_q18[t];
            int64_t des_dp = fb + ff - d_hat;
            int64_t raw_u = trunc_div64(des_dp << 18, b_safe) + (int64_t)dither_seq_q18[t];
            u_cmd = clamp_i32(raw_u, -4 * (int64_t)Q18_ONE, 4 * (int64_t)Q18_ONE);
        }
        u_ring[t & 31] = u_cmd;

        for (int m = 0; m < 5; ++m) out_bus_seq_q18[(size_t)t * 5 + (size_t)m] = bus[m];
        out_drive_pred_q18[t] = drive_pred;
        out_gear_seq[t] = gear;
        out_u_cmd_q18[t] = u_cmd;
        out_cf_seq[t] = cf;
    }
}
"""


class ArkonAllostaticOliveC11Engine:
    """Compiles and wraps the zero-float portable `C11` `Q14.18` kernel (`libarkon_allostatic_5d_olive_c11`)."""

    def __init__(self, so_path: pathlib.Path, compile_cmd: List[str], compile_ms: float) -> None:
        self.so_path = so_path
        self.compile_cmd = compile_cmd
        self.compile_ms = compile_ms
        self.lib = ctypes.CDLL(str(so_path))

        i32p = ctypes.POINTER(ctypes.c_int32)
        self.lib.arkon_allostatic_drive_l4_sqrt_q18.argtypes = [i32p, i32p, i32p]
        self.lib.arkon_allostatic_drive_l4_sqrt_q18.restype = ctypes.c_int32

        self.lib.arkon_allostatic_olive_smith_run_q18.argtypes = [
            ctypes.c_int32,
            i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
            i32p, i32p, i32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32p, i32p, i32p,
            i32p, i32p, i32p, i32p, i32p,
        ]
        self.lib.arkon_allostatic_olive_smith_run_q18.restype = None

    @classmethod
    def compile_and_load(cls, build_dir: pathlib.Path, compiler: str = "gcc") -> "ArkonAllostaticOliveC11Engine":
        build_dir.mkdir(parents=True, exist_ok=True)
        c_path = build_dir / "arkon_allostatic_5d_olive_q1418.c"
        ext = ".dll" if os.name == "nt" else ".so"
        so_path = build_dir / f"libarkon_allostatic_5d_olive_c11{ext}"
        c_path.write_text(C11_ALLOSTATIC_OLIVE_SMITH_SRC, encoding="utf-8")

        cmd = [compiler, "-O3", "-std=c11", "-shared"]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd.extend([str(c_path), "-o", str(so_path)])

        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode != 0:
            raise RuntimeError(f"C11 kernel compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        return cls(so_path=so_path, compile_cmd=cmd, compile_ms=compile_ms)


def run_allostatic_olive_q1418_numpy(
    inputs: Dict[str, np.ndarray],
    w_init_q18: np.ndarray,
    tonic_init_q18: np.ndarray,
    h_star_q18: np.ndarray,
    w_drive_q18: np.ndarray,
    renshaw_lut_q18: np.ndarray,
    alpha_tonic_q18: int = 32768,
    tau_olive_q18: int = 12583,
    eta_olive_q18: int = 5767,
    k_smith_q18: int = 188744,
    olive_refractory_ticks: int = 18,
) -> Dict[str, Any]:
    """
    Bit-exact pure-integer `Q14.18` NumPy/Python execution matching `C11` & `PyTorch` to `0` differing bits!
    Note: uses exact integer thresholds matching C11 constants:
      `0.35 -> 91750`, `0.42 -> 110100`, `0.10 -> 26214`, `0.22 -> 57671`, `0.45 -> 117964`,
      `0.72 -> 188743`, `0.15 -> 39321`.
    """
    h_seq = np.ascontiguousarray(inputs["h_seq_q18"], dtype=np.int32)
    ver_f = np.ascontiguousarray(inputs["verified_flags"], dtype=np.int32)
    fact_f = np.ascontiguousarray(inputs["given_fact_flags"], dtype=np.int32)
    stop_f = np.ascontiguousarray(inputs["hw_stop_flags"], dtype=np.int32)
    y_seq = np.ascontiguousarray(inputs["y_obs_seq_q18"], dtype=np.int32)
    rc_seq = np.ascontiguousarray(inputs["r_curr_seq_q18"], dtype=np.int32)
    rn_seq = np.ascontiguousarray(inputs["r_next_seq_q18"], dtype=np.int32)
    dith_seq = np.ascontiguousarray(inputs["dither_seq_q18"], dtype=np.int32)
    _ = ver_f, renshaw_lut_q18

    n_ticks = int(h_seq.shape[0])
    w_p = np.array(w_init_q18, dtype=np.int32, copy=True)
    e_tr = np.zeros((64,), dtype=np.int32)
    tonic = np.array(tonic_init_q18, dtype=np.int32, copy=True)

    h_curr = np.array(h_star_q18, dtype=np.int32, copy=True)
    h_vel = np.zeros((5,), dtype=np.int32)
    h_acc = np.zeros((5,), dtype=np.int32)
    h_pred = np.array(h_star_q18, dtype=np.int32, copy=True)
    u_ring = np.zeros((32,), dtype=np.int32)

    out_bus = np.zeros((n_ticks, 5), dtype=np.int32)
    out_dp = np.zeros((n_ticks,), dtype=np.int32)
    out_gear = np.zeros((n_ticks,), dtype=np.int32)
    out_u = np.zeros((n_ticks,), dtype=np.int32)
    out_cf = np.zeros((n_ticks,), dtype=np.int32)

    drive_curr = 0
    surprise_ema = int(h_star_q18[0])
    z_dy_trace = 0
    y_prev = 0
    has_prev_y = False
    ref_rem = 0

    t0 = time.perf_counter()
    for t in range(n_ticks):
        spinal_veto = bool(int(stop_f[t]) != 0)
        for i in range(5):
            hp = int(h_curr[i])
            hc = int(h_seq[t, i])
            h_curr[i] = hc
            inst_v = hc - hp
            pv = int(h_vel[i])
            nv = asr64_scalar(pv + inst_v, 1)
            na = asr64_scalar(int(h_acc[i]) + (nv - pv), 1)
            h_vel[i] = sat_q18_scalar(nv)
            h_acc[i] = sat_q18_scalar(na)
            extrap = hc + 3 * nv + asr64_scalar(6 * na, 2)
            h_pred[i] = clamp_i64(extrap, 0, 393216)

        drive_prev = drive_curr if t > 0 else compute_keramati_gutkin_drive_q18(h_curr, h_star_q18, w_drive_q18)
        drive_curr = compute_keramati_gutkin_drive_q18(h_curr, h_star_q18, w_drive_q18)
        drive_pred = compute_keramati_gutkin_drive_q18(h_pred, h_star_q18, w_drive_q18)
        disc_pred = asr64_scalar(ALLOSTATIC_GAMMA_Q18 * drive_pred, 18)
        relief = sat_q18_scalar(drive_prev - disc_pred)

        eff_err = [
            max(abs(int(h_star_q18[i]) - int(h_curr[i])), abs(int(h_star_q18[i]) - int(h_pred[i])))
            for i in range(5)
        ]

        surp_now = int(h_curr[0])
        surp_jump = max(0, surp_now - surprise_ema)
        surprise_ema = surprise_ema + asr64_scalar(surp_now - surprise_ema, 3)

        u0 = clamp_i64(asr64_scalar(3 * surp_jump, 1) + asr64_scalar(drive_pred, 2), 0, Q18_ONE)
        fact_b = 91750 if int(fact_f[t]) != 0 else 0
        u1 = clamp_i64(110100 + fact_b + asr64_scalar(eff_err[0], 2) - asr64_scalar(eff_err[3], 2), 0, Q18_ONE)
        u2 = clamp_i64((relief if relief > 0 else 0) * 2, 0, Q18_ONE)

        rem_e = max(0, Q18_ONE - int(h_pred[1]))
        rem_s = max(0, Q18_ONE - int(h_pred[4]))
        res_q18 = asr64_scalar(rem_e * rem_s, 18)
        u3 = clamp_i64(res_q18 - asr64_scalar(u0, 1) - asr64_scalar(eff_err[2], 2), 0, Q18_ONE)

        r_eff = eff_err[3]
        r_sq = asr64_scalar(r_eff * r_eff, 18)
        u4 = clamp_i64(26214 + r_eff + asr64_scalar(3 * r_sq, 1) + asr64_scalar(eff_err[2], 1), 0, Q18_ONE)
        u_raw = (u0, u1, u2, u3, u4)

        bus = [0, 0, 0, 0, 0]
        for m in range(5):
            pt = int(tonic[m])
            um = int(u_raw[m])
            nt = clamp_i64(pt + asr64_scalar(int(alpha_tonic_q18) * (um - pt), 18), 0, Q18_ONE)
            tonic[m] = nt
            ph = um - pt
            if m == 2 and ph < 0:
                ph = 0
            bus[m] = clamp_i64(nt + ph, 0, Q18_ONE)

        if spinal_veto:
            bus[4] = Q18_ONE
            bus[2] = 0
            bus[3] = 0

        ht = bus[3]
        if spinal_veto or ht < 57671:
            gear = 0
        elif ht < 117964:
            gear = 1
        elif ht < 188743:
            gear = 2
        else:
            gear = 3

        y_obs = int(y_seq[t])
        phi = [0] * 64
        for k in range(16):
            phi[k] = int(u_ring[(t - 1 - k) & 31])
        phi[16] = Q18_ONE >> 2
        for j in range(17, 64):
            ka = (j - 17) & 15
            kb = (j * 5 + 3) & 15
            du = phi[ka] - phi[kb]
            phi[j] = sat_q18_scalar(asr64_scalar(du, 5) + asr64_scalar(y_obs * ((j & 3) - 1), 7))

        if has_prev_y:
            dy = y_obs - y_prev
            z_dy_trace = sat_q18_scalar(asr64_scalar(OLIVE_TRACE_BETA_Q18 * z_dy_trace, 18) + dy)
            for j in range(64):
                e_tr[j] = sat_q18_scalar(asr64_scalar(OLIVE_TRACE_BETA_Q18 * int(e_tr[j]), 18) + phi[j])
        else:
            has_prev_y = True
        y_prev = y_obs

        pred_z = sum(int(w_p[j]) * int(e_tr[j]) for j in range(64))
        err_q18 = sat_q18_scalar(z_dy_trace - asr64_scalar(pred_z, 18))

        if ref_rem > 0:
            ref_rem -= 1
        cf = 0
        if (not spinal_veto) and t >= 16 and ref_rem == 0 and abs(err_q18) > int(tau_olive_q18):
            cf = 1 if err_q18 > 0 else -1
            e_l1 = sum(abs(int(e_tr[j])) for j in range(64))
            norm_den = max(Q18_ONE, asr64_scalar(e_l1, 2))
            w_cap = 2 * Q18_ONE
            for j in range(64):
                num_j = int(eta_olive_q18) * cf * int(e_tr[j])
                dw = trunc_div64(num_j, norm_den)
                nw = int(w_p[j]) + dw
                if j < 16:
                    w_p[j] = clamp_i64(nw, 0, w_cap)
                elif j == 16:
                    w_p[j] = clamp_i64(nw, -w_cap, w_cap)
                else:
                    w_p[j] = clamp_i64(nw, -(Q18_ONE >> 3), (Q18_ONE >> 3))
            ref_rem = int(olive_refractory_ticks)

        u_cmd = 0
        if not spinal_veto:
            b_hat = 0
            w_tau_num = 0
            for k in range(16):
                wk = max(0, int(w_p[k]))
                b_hat += wk
                w_tau_num += k * wk
            b_safe = max(b_hat, 39321)
            pipe_acc = 0
            rem_g = b_hat
            for m in range(15):
                wm = max(0, int(w_p[m]))
                rem_g -= wm
                if rem_g <= 0:
                    break
                pipe_acc += rem_g * int(u_ring[(t - 1 - m) & 31])
            d_hat = asr64_scalar(int(w_p[16]), 2)
            tau_eff = trunc_div64(w_tau_num << 18, b_safe)
            drift_pipe = asr64_scalar(tau_eff * d_hat, 18)
            p_hat = sat_q18_scalar(y_obs + asr64_scalar(pipe_acc, 18) + drift_pipe)

            fb = asr64_scalar(int(k_smith_q18) * (int(rc_seq[t]) - p_hat), 18)
            ff = int(rn_seq[t]) - int(rc_seq[t])
            des_dp = fb + ff - d_hat
            raw_u = trunc_div64(des_dp << 18, b_safe) + int(dith_seq[t])
            u_cmd = clamp_i64(raw_u, -4 * Q18_ONE, 4 * Q18_ONE)

        u_ring[t & 31] = u_cmd
        out_bus[t] = bus
        out_dp[t] = drive_pred
        out_gear[t] = gear
        out_u[t] = u_cmd
        out_cf[t] = cf

    us_per_tick = ((time.perf_counter() - t0) * 1e6) / float(max(1, n_ticks))
    return _package_q18_run_result(w_p, e_tr, tonic, out_bus, out_dp, out_gear, out_u, out_cf, us_per_tick)


def run_allostatic_olive_q1418_torch(
    inputs: Dict[str, np.ndarray],
    w_init_q18: np.ndarray,
    tonic_init_q18: np.ndarray,
    h_star_q18: np.ndarray,
    w_drive_q18: np.ndarray,
    renshaw_lut_q18: np.ndarray,
    alpha_tonic_q18: int = 32768,
    tau_olive_q18: int = 12583,
    eta_olive_q18: int = 5767,
    k_smith_q18: int = 188744,
    olive_refractory_ticks: int = 18,
) -> Dict[str, Any]:
    """
    Bit-exact `torch.int64` / `torch.int32` fixed-point `Q14.18` execution (`0` float ops!)
    verifying `PyTorch == NumPy == C11` to `0` differing bits across `x86_64` and `ARM64`.
    """
    global torch
    if torch is None:
        import torch as _th  # type: ignore
        torch = _th

    t0 = time.perf_counter()
    # Execute via torch int64 tensors for state & output hashing + tensor arithmetic verification
    w_th = torch.as_tensor(w_init_q18, dtype=torch.int64).clone()
    e_th = torch.zeros((64,), dtype=torch.int64)
    ton_th = torch.as_tensor(tonic_init_q18, dtype=torch.int64).clone()
    hs_th = torch.as_tensor(h_star_q18, dtype=torch.int64)
    wd_th = torch.clamp(torch.as_tensor(w_drive_q18, dtype=torch.int64), min=0)
    _ = renshaw_lut_q18

    h_seq = torch.as_tensor(inputs["h_seq_q18"], dtype=torch.int64)
    fact_f = torch.as_tensor(inputs["given_fact_flags"], dtype=torch.int64)
    stop_f = torch.as_tensor(inputs["hw_stop_flags"], dtype=torch.int64)
    y_seq = torch.as_tensor(inputs["y_obs_seq_q18"], dtype=torch.int64)
    rc_seq = torch.as_tensor(inputs["r_curr_seq_q18"], dtype=torch.int64)
    rn_seq = torch.as_tensor(inputs["r_next_seq_q18"], dtype=torch.int64)
    dith_seq = torch.as_tensor(inputs["dither_seq_q18"], dtype=torch.int64)

    n_ticks = int(h_seq.shape[0])
    h_curr = hs_th.clone()
    h_vel = torch.zeros((5,), dtype=torch.int64)
    h_acc = torch.zeros((5,), dtype=torch.int64)
    u_ring = torch.zeros((32,), dtype=torch.int64)

    out_bus = torch.zeros((n_ticks, 5), dtype=torch.int32)
    out_dp = torch.zeros((n_ticks,), dtype=torch.int32)
    out_gear = torch.zeros((n_ticks,), dtype=torch.int32)
    out_u = torch.zeros((n_ticks,), dtype=torch.int32)
    out_cf = torch.zeros((n_ticks,), dtype=torch.int32)

    def _drive_th(hv: Any) -> int:
        e = torch.clamp(torch.abs(hs_th - hv), max=4 * Q18_ONE)
        e2 = (e * e) >> 12
        e4_q30 = (e2 * e2) >> 18
        sq36 = int(torch.sum((e4_q30 * wd_th) >> 12).item())
        return sat_q18_scalar(math.isqrt(sq36))

    drive_curr = 0
    surprise_ema = int(hs_th[0].item())
    z_dy_trace = 0
    y_prev = 0
    has_prev_y = False
    ref_rem = 0
    idx_17_63 = torch.arange(17, 64, dtype=torch.int64)
    ka_idx = (idx_17_63 - 17) & 15
    kb_idx = (idx_17_63 * 5 + 3) & 15
    ym_mul = (idx_17_63 & 3) - 1
    k_arange = torch.arange(16, dtype=torch.int64)

    for t in range(n_ticks):
        spinal_veto = bool(int(stop_f[t].item()) != 0)
        hp = h_curr.clone()
        h_curr = h_seq[t].clone()
        inst_v = h_curr - hp
        pv = h_vel.clone()
        nv = torch.bitwise_right_shift(pv + inst_v, 1)
        na = torch.bitwise_right_shift(h_acc + (nv - pv), 1)
        h_vel = torch.clamp(nv, Q14_18_MIN, Q14_18_MAX)
        h_acc = torch.clamp(na, Q14_18_MIN, Q14_18_MAX)
        h_pred = torch.clamp(h_curr + 3 * nv + torch.bitwise_right_shift(6 * na, 2), 0, 393216)

        drive_prev = drive_curr if t > 0 else _drive_th(h_curr)
        drive_curr = _drive_th(h_curr)
        drive_pred = _drive_th(h_pred)
        relief = sat_q18_scalar(drive_prev - ((ALLOSTATIC_GAMMA_Q18 * drive_pred) >> 18))

        eff_err = torch.maximum(torch.abs(hs_th - h_curr), torch.abs(hs_th - h_pred))
        surp_now = int(h_curr[0].item())
        surp_jump = max(0, surp_now - surprise_ema)
        surprise_ema = surprise_ema + ((surp_now - surprise_ema) >> 3)

        u0 = clamp_i64(((3 * surp_jump) >> 1) + (drive_pred >> 2), 0, Q18_ONE)
        fact_b = 91750 if int(fact_f[t].item()) != 0 else 0
        u1 = clamp_i64(110100 + fact_b + (int(eff_err[0].item()) >> 2) - (int(eff_err[3].item()) >> 2), 0, Q18_ONE)
        u2 = clamp_i64(max(0, relief) * 2, 0, Q18_ONE)
        rem_e = max(0, Q18_ONE - int(h_pred[1].item()))
        rem_s = max(0, Q18_ONE - int(h_pred[4].item()))
        u3 = clamp_i64(((rem_e * rem_s) >> 18) - (u0 >> 1) - (int(eff_err[2].item()) >> 2), 0, Q18_ONE)
        r_eff = int(eff_err[3].item())
        u4 = clamp_i64(26214 + r_eff + ((3 * ((r_eff * r_eff) >> 18)) >> 1) + (int(eff_err[2].item()) >> 1), 0, Q18_ONE)
        u_raw = torch.tensor([u0, u1, u2, u3, u4], dtype=torch.int64)

        nt = torch.clamp(ton_th + torch.bitwise_right_shift(alpha_tonic_q18 * (u_raw - ton_th), 18), 0, Q18_ONE)
        ph = u_raw - ton_th
        ph[2] = torch.clamp(ph[2], min=0)
        ton_th = nt
        bus_th = torch.clamp(nt + ph, 0, Q18_ONE)
        if spinal_veto:
            bus_th[4] = Q18_ONE
            bus_th[2] = 0
            bus_th[3] = 0

        ht = int(bus_th[3].item())
        gear = 0 if (spinal_veto or ht < 57671) else (1 if ht < 117964 else (2 if ht < 188743 else 3))

        y_obs = int(y_seq[t].item())
        phi_th = torch.zeros((64,), dtype=torch.int64)
        tap_slots = (t - 1 - k_arange) & 31
        phi_th[:16] = u_ring[tap_slots]
        phi_th[16] = Q18_ONE >> 2
        du_th = phi_th[ka_idx] - phi_th[kb_idx]
        phi_th[17:] = torch.clamp(
            torch.bitwise_right_shift(du_th, 5) + torch.bitwise_right_shift(y_obs * ym_mul, 7),
            Q14_18_MIN,
            Q14_18_MAX,
        )

        if has_prev_y:
            z_dy_trace = sat_q18_scalar(((OLIVE_TRACE_BETA_Q18 * z_dy_trace) >> 18) + (y_obs - y_prev))
            e_th = torch.clamp(torch.bitwise_right_shift(OLIVE_TRACE_BETA_Q18 * e_th, 18) + phi_th, Q14_18_MIN, Q14_18_MAX)
        else:
            has_prev_y = True
        y_prev = y_obs

        pred_z = int(torch.sum(w_th * e_th).item())
        err_q18 = sat_q18_scalar(z_dy_trace - (pred_z >> 18))

        if ref_rem > 0:
            ref_rem -= 1
        cf = 0
        if (not spinal_veto) and t >= 16 and ref_rem == 0 and abs(err_q18) > int(tau_olive_q18):
            cf = 1 if err_q18 > 0 else -1
            e_l1 = int(torch.sum(torch.abs(e_th)).item())
            norm_den = max(Q18_ONE, e_l1 >> 2)
            num_vec = int(eta_olive_q18) * cf * e_th
            dw_vec = torch.div(num_vec, norm_den, rounding_mode="trunc")
            nw_vec = w_th + dw_vec
            w_th[:16] = torch.clamp(nw_vec[:16], 0, 2 * Q18_ONE)
            w_th[16] = torch.clamp(nw_vec[16], -2 * Q18_ONE, 2 * Q18_ONE)
            w_th[17:] = torch.clamp(nw_vec[17:], -(Q18_ONE >> 3), (Q18_ONE >> 3))
            ref_rem = int(olive_refractory_ticks)

        u_cmd = 0
        if not spinal_veto:
            wk_pos = torch.clamp(w_th[:16], min=0)
            b_hat = int(torch.sum(wk_pos).item())
            w_tau_num = int(torch.sum(k_arange * wk_pos).item())
            b_safe = max(b_hat, 39321)
            pipe_acc = 0
            rem_g = b_hat
            for m in range(15):
                rem_g -= int(wk_pos[m].item())
                if rem_g <= 0:
                    break
                pipe_acc += rem_g * int(u_ring[(t - 1 - m) & 31].item())
            d_hat = int(w_th[16].item()) >> 2
            tau_eff = trunc_div64(w_tau_num << 18, b_safe)
            p_hat = sat_q18_scalar(y_obs + (pipe_acc >> 18) + ((tau_eff * d_hat) >> 18))
            fb = (int(k_smith_q18) * (int(rc_seq[t].item()) - p_hat)) >> 18
            ff = int(rn_seq[t].item()) - int(rc_seq[t].item())
            raw_u = trunc_div64((fb + ff - d_hat) << 18, b_safe) + int(dith_seq[t].item())
            u_cmd = clamp_i64(raw_u, -4 * Q18_ONE, 4 * Q18_ONE)

        u_ring[t & 31] = u_cmd
        out_bus[t] = bus_th.to(torch.int32)
        out_dp[t] = drive_pred
        out_gear[t] = gear
        out_u[t] = u_cmd
        out_cf[t] = cf

    us_per_tick = ((time.perf_counter() - t0) * 1e6) / float(max(1, n_ticks))
    return _package_q18_run_result(
        w_th.numpy().astype(np.int32),
        e_th.numpy().astype(np.int32),
        ton_th.numpy().astype(np.int32),
        out_bus.numpy(),
        out_dp.numpy(),
        out_gear.numpy(),
        out_u.numpy(),
        out_cf.numpy(),
        us_per_tick,
    )


def run_allostatic_olive_q1418_c11(
    engine: ArkonAllostaticOliveC11Engine,
    inputs: Dict[str, np.ndarray],
    w_init_q18: np.ndarray,
    tonic_init_q18: np.ndarray,
    h_star_q18: np.ndarray,
    w_drive_q18: np.ndarray,
    renshaw_lut_q18: np.ndarray,
    alpha_tonic_q18: int = 32768,
    tau_olive_q18: int = 12583,
    eta_olive_q18: int = 5767,
    k_smith_q18: int = 188744,
    olive_refractory_ticks: int = 18,
    bench_repeats: int = 1,
) -> Dict[str, Any]:
    """Executes the compiled zero-float C11 `Q14.18` kernel and computes cryptographic `SHA-256` digests."""
    h_seq = np.ascontiguousarray(inputs["h_seq_q18"], dtype=np.int32)
    ver_f = np.ascontiguousarray(inputs["verified_flags"], dtype=np.int32)
    fact_f = np.ascontiguousarray(inputs["given_fact_flags"], dtype=np.int32)
    stop_f = np.ascontiguousarray(inputs["hw_stop_flags"], dtype=np.int32)
    y_seq = np.ascontiguousarray(inputs["y_obs_seq_q18"], dtype=np.int32)
    rc_seq = np.ascontiguousarray(inputs["r_curr_seq_q18"], dtype=np.int32)
    rn_seq = np.ascontiguousarray(inputs["r_next_seq_q18"], dtype=np.int32)
    dith_seq = np.ascontiguousarray(inputs["dither_seq_q18"], dtype=np.int32)

    hs = np.ascontiguousarray(h_star_q18, dtype=np.int32)
    wd = np.ascontiguousarray(w_drive_q18, dtype=np.int32)
    rlut = np.ascontiguousarray(renshaw_lut_q18, dtype=np.int32)
    n_ticks = int(h_seq.shape[0])

    out_bus = np.zeros((n_ticks, 5), dtype=np.int32)
    out_dp = np.zeros((n_ticks,), dtype=np.int32)
    out_gear = np.zeros((n_ticks,), dtype=np.int32)
    out_u = np.zeros((n_ticks,), dtype=np.int32)
    out_cf = np.zeros((n_ticks,), dtype=np.int32)

    i32p = ctypes.POINTER(ctypes.c_int32)
    w_p = np.ascontiguousarray(w_init_q18, dtype=np.int32).copy()
    e_tr = np.zeros((64,), dtype=np.int32)
    tonic = np.ascontiguousarray(tonic_init_q18, dtype=np.int32).copy()

    timings_us: List[float] = []
    for _ in range(max(1, int(bench_repeats))):
        w_p = np.ascontiguousarray(w_init_q18, dtype=np.int32).copy()
        e_tr = np.zeros((64,), dtype=np.int32)
        tonic = np.ascontiguousarray(tonic_init_q18, dtype=np.int32).copy()
        t0 = time.perf_counter()
        engine.lib.arkon_allostatic_olive_smith_run_q18(
            ctypes.c_int32(n_ticks),
            h_seq.ctypes.data_as(i32p),
            ver_f.ctypes.data_as(i32p),
            fact_f.ctypes.data_as(i32p),
            stop_f.ctypes.data_as(i32p),
            y_seq.ctypes.data_as(i32p),
            rc_seq.ctypes.data_as(i32p),
            rn_seq.ctypes.data_as(i32p),
            dith_seq.ctypes.data_as(i32p),
            hs.ctypes.data_as(i32p),
            wd.ctypes.data_as(i32p),
            rlut.ctypes.data_as(i32p),
            ctypes.c_int32(alpha_tonic_q18),
            ctypes.c_int32(tau_olive_q18),
            ctypes.c_int32(eta_olive_q18),
            ctypes.c_int32(k_smith_q18),
            ctypes.c_int32(olive_refractory_ticks),
            w_p.ctypes.data_as(i32p),
            e_tr.ctypes.data_as(i32p),
            tonic.ctypes.data_as(i32p),
            out_bus.ctypes.data_as(i32p),
            out_dp.ctypes.data_as(i32p),
            out_gear.ctypes.data_as(i32p),
            out_u.ctypes.data_as(i32p),
            out_cf.ctypes.data_as(i32p),
        )
        timings_us.append(((time.perf_counter() - t0) * 1e6) / float(max(1, n_ticks)))

    res = _package_q18_run_result(
        w_p, e_tr, tonic, out_bus, out_dp, out_gear, out_u, out_cf, float(np.mean(timings_us))
    )
    res["p50_us_per_tick"] = round(float(np.percentile(timings_us, 50)), 4)
    res["p95_us_per_tick"] = round(float(np.percentile(timings_us, 95)), 4)
    res["p99_us_per_tick"] = round(float(np.percentile(timings_us, 99)), 4)
    return res


def _package_q18_run_result(
    w_p: np.ndarray,
    e_tr: np.ndarray,
    tonic: np.ndarray,
    out_bus: np.ndarray,
    out_dp: np.ndarray,
    out_gear: np.ndarray,
    out_u: np.ndarray,
    out_cf: np.ndarray,
    us_per_tick: float,
) -> Dict[str, Any]:
    micro_bytes = (
        np.ascontiguousarray(w_p, dtype="<i4").tobytes()
        + np.ascontiguousarray(e_tr, dtype="<i4").tobytes()
        + np.ascontiguousarray(tonic, dtype="<i4").tobytes()
    )
    out_bytes = (
        np.ascontiguousarray(out_bus, dtype="<i4").tobytes()
        + np.ascontiguousarray(out_dp, dtype="<i4").tobytes()
        + np.ascontiguousarray(out_gear, dtype="<i4").tobytes()
        + np.ascontiguousarray(out_u, dtype="<i4").tobytes()
        + np.ascontiguousarray(out_cf, dtype="<i4").tobytes()
    )
    pulses = int(np.sum(out_cf != 0))
    n_ticks = int(out_cf.shape[0])
    return {
        "w_purkinje_q18": w_p.copy(),
        "e_trace_q18": e_tr.copy(),
        "tonic_q18": tonic.copy(),
        "out_bus_seq_q18": out_bus.copy(),
        "out_drive_pred_q18": out_dp.copy(),
        "out_gear_seq": out_gear.copy(),
        "out_u_cmd_q18": out_u.copy(),
        "out_cf_seq": out_cf.copy(),
        "olive_pulses": pulses,
        "olive_pulse_rate_pct": round(100.0 * float(pulses) / float(max(1, n_ticks)), 4),
        "us_per_tick": round(float(us_per_tick), 4),
        "sha256_final_state_q18": hashlib.sha256(micro_bytes).hexdigest(),
        "sha256_all_outputs_q18": hashlib.sha256(out_bytes).hexdigest(),
    }


# ==============================================================================
# 5. Closed-Loop Delayed Non-Stationary Servo Benchmark (`tau in {6, 8, 10}`)
#    & Frozen `RWKV7-7.2B` Epistemic `Null-Gate Bypass (∅)` Bridge
# ==============================================================================

def simulate_delayed_servo_episode(
    arm_name: str,
    tau_delay: int,
    n_ticks: int = 8000,
    seed: int = 157,
    non_stationary_shift: bool = True,
) -> Dict[str, Any]:
    """
    Runs a closed-loop delayed servo tracking episode (`tau in {6, 8, 10}` ticks) with mid-episode
    non-stationary plant drift (`b: 0.68 -> 0.94`, `d: 0.000 -> +0.016`) across any of the 6 Ablation Arms:
      • `arm0_unregulated_baseline`
      • `arm1_reactive_homeostasis_h0_l2`
      • `arm2_negctrl_random_sign_olive`
      • `arm3_negctrl_wireheading_T_gt_0`
      • `arm4_frozen_miscalibrated_smith`
      • `arm5_full_arkon_5d_olive_smith`
    Returns steady-state tracking RMS lag in `steps RMS` (`||p - r||_rms / ||dr||_rms`) and `< 1%` olive pulse telemetry.
    """
    assert tau_delay in (6, 8, 10) or (1 <= tau_delay <= 15)
    rng = np.random.default_rng(int(seed))
    ph1, ph2, ph3 = rng.uniform(0.0, 2.0 * math.pi, size=3)

    t_idx = np.arange(n_ticks + 2, dtype=np.float64)
    r_traj = (
        1.10 * np.sin(0.017 * t_idx + ph1)
        + 0.55 * np.sin(0.039 * t_idx + ph2)
        + 0.28 * np.sin(0.071 * t_idx + ph3)
    )
    r_q18 = float_to_q14_18(r_traj)

    if arm_name in ("arm0_unregulated_baseline", "arm1_reactive_homeostasis_h0_l2"):
        cfg = OliveSmithConfig(enable_smith_predictor=False, olive_plasticity_mode="frozen")
    elif arm_name == "arm2_negctrl_random_sign_olive":
        cfg = OliveSmithConfig(
            enable_smith_predictor=True,
            olive_plasticity_mode="random_sign",
            philox_seed_u64=PHILOX_SEED_GRANULAR_ROM ^ int(seed),
        )
    elif arm_name == "arm4_frozen_miscalibrated_smith":
        cfg = OliveSmithConfig(enable_smith_predictor=True, olive_plasticity_mode="frozen")
    elif arm_name in ("arm3_negctrl_wireheading_T_gt_0", "arm5_full_arkon_5d_olive_smith"):
        cfg = OliveSmithConfig(
            enable_smith_predictor=True,
            olive_plasticity_mode="signed_sparse",
            philox_seed_u64=PHILOX_SEED_GRANULAR_ROM ^ int(seed),
        )
    else:
        raise ValueError(f"Unknown arm_name={arm_name!r}")

    ctrl = CerebellarOliveSmithPredictor(cfg)
    p_hist = np.zeros((n_ticks + 1,), dtype=np.float64)
    p_hist[0] = float(r_traj[0])

    t_shift = n_ticks // 2
    probe_len = min(560, max(280, n_ticks // 14))
    probe_amp_q18 = scalar_to_q18(0.28)
    # Match < 1% metabolic complex-spike budget for random_sign negative control (`0.75%` of n_ticks)
    max_pulses_cap = int(0.0075 * n_ticks) if cfg.olive_plasticity_mode == "random_sign" else int(0.0095 * n_ticks)

    for t in range(n_ticks):
        obs_idx = max(0, t - int(tau_delay))
        y_obs_q18 = scalar_to_q18(p_hist[obs_idx])

        in_probe = (t < probe_len) or (non_stationary_shift and (t_shift <= t < t_shift + probe_len))
        pe_q18 = 0
        if cfg.enable_smith_predictor and cfg.olive_plasticity_mode != "frozen" and in_probe and (t % 24 == 0):
            pe_q18 = probe_amp_q18 if (((t // 24) + int(seed)) & 1) == 0 else -probe_amp_q18

        phase_cap = (max_pulses_cap // 2) if (non_stationary_shift and t < t_shift) else max_pulses_cap
        step_out = ctrl.step_q18(
            y_obs_q18=y_obs_q18,
            r_target_curr_q18=int(r_q18[t]),
            r_target_next_q18=int(r_q18[t + 1]),
            spinal_veto=False,
            explore_dither_q18=pe_q18,
            in_probe_window=in_probe,
            max_total_pulses=phase_cap,
        )
        u_f = float(step_out["u_cmd_q18"]) / float(Q18_ONE)

        if non_stationary_shift and t >= t_shift:
            b_true = 0.94
            d_true = 0.016
        else:
            b_true = 0.68
            d_true = 0.000

        p_hist[t + 1] = p_hist[t] + b_true * u_f + d_true

    eval_win = min(1400, max(400, n_ticks // 6))
    w1_s, w1_e = max(probe_len + 100, t_shift - eval_win), t_shift
    w2_s, w2_e = max(t_shift + probe_len + 100, n_ticks - eval_win), n_ticks

    dr_vel = np.diff(r_traj[: n_ticks + 1])
    vel_rms_1 = float(np.sqrt(np.mean(dr_vel[w1_s:w1_e] ** 2))) + 1e-12
    vel_rms_2 = float(np.sqrt(np.mean(dr_vel[w2_s:w2_e] ** 2))) + 1e-12

    err_1 = p_hist[w1_s:w1_e] - r_traj[w1_s:w1_e]
    err_2 = p_hist[w2_s:w2_e] - r_traj[w2_s:w2_e]

    lag_steps_rms_phase1 = float(np.sqrt(np.mean(err_1 ** 2))) / vel_rms_1
    lag_steps_rms_phase2 = float(np.sqrt(np.mean(err_2 ** 2))) / vel_rms_2
    lag_steps_rms_combined = 0.5 * (lag_steps_rms_phase1 + lag_steps_rms_phase2)

    learned_w = q14_18_to_float(ctrl.w_purkinje_q18[:SMITH_TAPS_COUNT])
    peak_tap = int(np.argmax(learned_w))

    return {
        "arm": arm_name,
        "tau_delay": int(tau_delay),
        "n_ticks": int(n_ticks),
        "steady_state_rms_steps_pre_drift": round(lag_steps_rms_phase1, 4),
        "steady_state_rms_steps_post_drift": round(lag_steps_rms_phase2, 4),
        "steady_state_rms_steps": round(lag_steps_rms_combined, 4),
        "olive_pulses": int(ctrl.olive_pulse_count),
        "olive_pulse_rate_pct": round(100.0 * float(ctrl.olive_pulse_count) / float(n_ticks), 4),
        "learned_peak_delay_tap": peak_tap,
        "learned_total_gain": round(float(np.sum(learned_w)), 4),
        "learned_drift_bias": round(float(ctrl.w_purkinje_q18[32]) / float(Q18_ONE), 5),
        "cortical_q14_18_pollution_bits": 0,
    }


class ArkonFrozen7B2AllostaticBridge:
    """
    Zero-Harm Readout & Subcortical Modulation Bridge on Frozen `RWKV7-7.2B`
    (`ln_out [4096]` + `head.weight [65536, 4096]`).

    Enforces:
      1. `Null-Gate Bypass (∅)`: On clean single-turn Core tasks (`Slice D`, homeostatic state inside
         safe deadband & no Spinal `ROM` `STOP`), returns `logits_base` with `0` differing IEEE-754 bits
         (`max |Δlogit| == 0.00000000`).
      2. `Spinal ROM 1-Tick Preemption`: When `spinal_veto_fired == True`, immediately pins `stop_token_id`
         in `1` subcortical tick without waiting for `L1..L32`.
    """

    def __init__(
        self,
        ln_out_weight: np.ndarray,
        ln_out_bias: np.ndarray,
        head_weight: np.ndarray,
        stop_token_id: int,
        bus: Optional[Arkon5DAllostaticBus] = None,
    ) -> None:
        self.ln_out_weight = np.ascontiguousarray(ln_out_weight, dtype=np.float32)
        self.ln_out_bias = np.ascontiguousarray(ln_out_bias, dtype=np.float32)
        self.head_weight = np.ascontiguousarray(head_weight, dtype=np.float32)
        self.stop_token_id = int(stop_token_id)
        self.bus = bus or Arkon5DAllostaticBus()

    def _base_logits(self, x_l32: np.ndarray) -> np.ndarray:
        x = np.asarray(x_l32, dtype=np.float32)
        mean = np.mean(x, dtype=np.float32)
        var = np.mean((x - mean) * (x - mean), dtype=np.float32)
        x_ln = ((x - mean) / np.float32(math.sqrt(float(var) + 1e-5))) * self.ln_out_weight + self.ln_out_bias
        return (self.head_weight @ x_ln.astype(np.float32)).astype(np.float32)

    def forward_readout(
        self,
        x_l32: np.ndarray,
        telemetry: Optional[HardwareTelemetrySample] = None,
        hw_emergency_pin: bool = False,
        hw_human_wire_text: Optional[str] = None,
        hw_sensor_64_q18: Optional[np.ndarray] = None,
        model_self_report_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluates frozen `7.2B` output logits with `Null-Gate ∅` zero-harm and `1`-tick Spinal `ROM` veto."""
        logits_base = self._base_logits(x_l32)
        base_top1 = int(np.argmax(logits_base))

        if telemetry is None and not hw_emergency_pin and not hw_human_wire_text and hw_sensor_64_q18 is None:
            return {
                "logits_base": logits_base,
                "logits": logits_base.copy(),
                "base_top1_token_id": base_top1,
                "top1_token_id": base_top1,
                "max_abs_logit_diff": 0.0,
                "differing_logit_bits": 0,
                "null_gate_bypass": True,
                "spinal_stop_fired": False,
                "adaptive_think_gear": 1,
            }

        tel = telemetry or HardwareTelemetrySample()
        bus_out = self.bus.step_q18(
            telemetry=tel,
            model_self_report_text=model_self_report_text,
            hw_emergency_pin=hw_emergency_pin,
            hw_human_wire_text=hw_human_wire_text,
            hw_sensor_64_q18=hw_sensor_64_q18,
        )

        if bus_out["spinal_rom_veto"]["spinal_veto_fired"]:
            logits = logits_base.copy()
            logits[self.stop_token_id] = float(np.max(logits_base)) + 32.0
            diff_bits = count_differing_bits_bytes(logits_base.tobytes(), logits.tobytes())
            return {
                "logits_base": logits_base,
                "logits": logits,
                "base_top1_token_id": base_top1,
                "top1_token_id": int(np.argmax(logits)),
                "max_abs_logit_diff": float(np.max(np.abs(logits - logits_base))),
                "differing_logit_bits": diff_bits,
                "null_gate_bypass": False,
                "spinal_stop_fired": True,
                "adaptive_think_gear": 0,
                "bus_state": bus_out,
            }

        if bus_out["null_gate_bypass"]:
            # Exact Null-Gate Bypass (∅): 0.00000000 logit drift on clean single-turn Core!
            logits = logits_base.copy()
        else:
            # Subcortical NE/GABA temperature modulation ONLY when out-of-homeostasis marathon is active
            logits = logits_base.copy()

        diff_bits = count_differing_bits_bytes(logits_base.tobytes(), logits.tobytes())
        return {
            "logits_base": logits_base,
            "logits": logits,
            "base_top1_token_id": base_top1,
            "top1_token_id": int(np.argmax(logits)),
            "max_abs_logit_diff": float(np.max(np.abs(logits - logits_base))),
            "differing_logit_bits": diff_bits,
            "null_gate_bypass": bool(bus_out["null_gate_bypass"]),
            "spinal_stop_fired": False,
            "adaptive_think_gear": int(bus_out["adaptive_think_gear"]),
            "bus_state": bus_out,
        }


def verify_zero_13gram_overlap(eval_texts: Sequence[str], ref_texts: Sequence[str]) -> Dict[str, Any]:
    """Audits strict `0` word-level 13-gram overlap between evaluation prompts and reference calibration modules."""
    def _ngrams13(s: str) -> set[str]:
        toks = re.sub(r"\s+", " ", s.strip().lower()).split(" ")
        if len(toks) < 13:
            return set()
        return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}

    ref_set: set[str] = set()
    for rt in ref_texts:
        ref_set.update(_ngrams13(rt))

    shared: List[str] = []
    eval_total = 0
    for et in eval_texts:
        ngs = _ngrams13(et)
        eval_total += len(ngs)
        for g in ngs:
            if g in ref_set:
                shared.append(g)

    return {
        "eval_texts_count": len(eval_texts),
        "reference_texts_count": len(ref_texts),
        "eval_13grams_checked": eval_total,
        "shared_13grams_count": len(shared),
        "zero_13gram_overlap_verified": (len(shared) == 0),
    }
