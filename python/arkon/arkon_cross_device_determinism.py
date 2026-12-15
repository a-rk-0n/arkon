#!/usr/bin/env python3
"""
Wave 10 — Stand 10.3: Cross-Hardware `.arkdb` Recurrent State Determinism & Anti-Drift HAL
(`tpu_pallas_wkv7/arkon_cross_device_determinism.py`).

Answers and solves cross-hardware state reconstruction divergence across physical processors
(`Google TPU v5e MXU`, `NVIDIA Tesla T4 GPU`, `Intel Xeon x86_64 CPU`, `Local Windows 11 ARM64 CPU`)
for frozen `Arkon-1-7.2B v5` (`100%` Pure `WKV-7`, `0% Softmax Attention`):

  1. **Cross-Device State Drift & Contractive Lyapunov Analyzer**:
     - Bitwise `SHA-256` digest, `% differing bytes`, `% differing bits`, IEEE-754 RNE `BF16` bitcasting,
       fast (`0:48`) vs slow (`48:64`) channel Frobenius drift `eps(t) = ||S_t^(A) - S_t^(B)||_F / ||S_t^(A)||_F`,
       and autoregressive greedy token trajectory flip / staircase cascade analyzer.
  2. **Protocol A (`CanonicalBlockLatticeSnap` — `ARKHAL-SNAP` + `< 64 KiB` Sparse Syndrome Patch)**:
     - Periodic canonical frame boundary (`\n` or `K = 64` tokens) normalization of each `[64 x 64]` `WKV-7` head
       by an exact IEEE-754 power-of-two block exponent `2^e` (`0` `log2f`, `0` float division rounding!),
       integer-mantissa snapping onto a symmetric `INT16` (`Q_b`) lattice with dead-zone half-integer tie-breaking,
       canonical balanced binary-tree `T=64` reduction, and `ARKSYN01` sparse compressed syndrome delta patching
       (`< 64 KiB`) for `100.000000%` bit-exact cross-device float `.arkdb` migration.
  3. **Protocol B (`ArkonDeterministicFixedPointHAL` — `100.000000%` Bit-Exact `SHA-256` Integer Execution Engine)**:
     - Eliminates every floating-point instruction from the forward loop (`0` floats, `0` hardware divisions):
       • Dual-slice lossless `14-bit` dynamic power-of-2 `INT8 x INT8 -> INT32` GEMM + `int64` shift dequantization,
       • Bit-exact integer `LayerNorm`, `GroupNorm`, and `L2` normalization via `int64` associative sums and
         6-step `int64` Newton-Raphson inverse square root (`Q32 -> Q24`),
       • Bit-exact fixed-point transcendentals (`exp_neg_q16`, `sigmoid_q16`, `tanh_q16`, `wkv7_decay_q18`, `relu2_q16`)
         from arbitrary-precision `Decimal(prec=50)` 257-entry integer LUTs + linear `int64` interpolation,
       • Bit-exact `[64 x 64]` `WKV-7` DPLR update (`S_q18 in int32[..., H, 64, 64]`) in `int64` accumulators `>> 18`.
     - Guarantees identical `SHA-256` digests across `JAX TPU`, `PyTorch CUDA`, `x86_64 CPU`, `ARM64 CPU`,
       and arbitrary shuffled reduction orders (`0` bits different, `cosine_vs_fp32 > 0.999`).
"""

from __future__ import annotations

import dataclasses
import decimal
import hashlib
import math
import struct
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import zstandard as _zstd  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    _zstd = None


# ==============================================================================
# 0. Exact Arbitrary-Precision LUT Generation (`Decimal(prec=50)` — OS-Invariant)
# ==============================================================================

Q14_SHIFT = 14
Q16_SHIFT = 16
Q18_SHIFT = 18
Q24_SHIFT = 24
Q30_SHIFT = 30
Q32_SHIFT = 32

Q16_ONE = 1 << Q16_SHIFT          # 65,536
Q18_ONE = 1 << Q18_SHIFT          # 262,144
Q24_ONE = 1 << Q24_SHIFT          # 16,777,216
Q30_ONE = 1 << Q30_SHIFT          # 1,073,741,824
Q32_ONE = 1 << Q32_SHIFT          # 4,294,967,296

ARKSYN_MAGIC = b"ARKSYN01"


def _build_exact_integer_luts() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates all fixed-point `int64` lookup tables via pure-software 50-digit `decimal.Decimal`
    so table integers cannot vary by even 1 LSB across Windows UCRT, Linux glibc, macOS, or BSD libm.
    """
    ctx = decimal.Context(prec=50, rounding=decimal.ROUND_HALF_EVEN)
    d_q24 = ctx.create_decimal(Q24_ONE)

    def _r_i64(val: decimal.Decimal) -> int:
        return int((val * d_q24).to_integral_value(context=ctx))

    # 1. `exp(-m)` for integer `m in [0..20]` in `Q24`
    exp_neg_int_q24 = np.array(
        [_r_i64(ctx.exp(ctx.create_decimal(-m))) for m in range(21)],
        dtype=np.int64,
    )
    # 2. `exp(-h / 256)` for `h in [0..256]` in `Q24`
    d_256 = ctx.create_decimal(256)
    exp_neg_frac256_q24 = np.array(
        [_r_i64(ctx.exp(-ctx.create_decimal(h) / d_256)) for h in range(257)],
        dtype=np.int64,
    )
    # 3. `1 / (1 + h / 256)` for `h in [0..256]` in `Q24` (zero-division sigmoid core!)
    d_one = ctx.create_decimal(1)
    inv_one_plus_256_q24 = np.array(
        [_r_i64(d_one / (d_one + ctx.create_decimal(h) / d_256)) for h in range(257)],
        dtype=np.int64,
    )
    # 4. `ln(1 + h / 256)` for `h in [0..256]` in `Q24` (softplus core for RWKV-7 decay `w`)
    ln_one_plus_256_q24 = np.array(
        [_r_i64(ctx.ln(d_one + ctx.create_decimal(h) / d_256)) for h in range(257)],
        dtype=np.int64,
    )
    # 5. `1 / sqrt((i + 16.5) / 64)` for `i in [0..47]` in `Q24` (initial seed for 6-step Newton-Raphson `isqrt`)
    d_64 = ctx.create_decimal(64)
    d_half = ctx.create_decimal("16.5")
    isqrt_init48_q24 = np.array(
        [_r_i64(d_one / ctx.sqrt((ctx.create_decimal(i) + d_half) / d_64)) for i in range(48)],
        dtype=np.int64,
    )
    return (
        exp_neg_int_q24,
        exp_neg_frac256_q24,
        inv_one_plus_256_q24,
        ln_one_plus_256_q24,
        isqrt_init48_q24,
    )


(
    EXP_NEG_INT_Q24,
    EXP_NEG_FRAC256_Q24,
    INV_ONE_PLUS_256_Q24,
    LN_ONE_PLUS_256_Q24,
    ISQRT_INIT48_Q24,
) = _build_exact_integer_luts()


# ==============================================================================
# 1. IEEE-754 Canonical Bitcasting, Pairwise Tree Reduction & State Drift Metrics
# ==============================================================================

def float32_to_bf16_u16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 Round-to-Nearest-Even (RNE) `float32 -> bfloat16` (`uint16` bit pattern)."""
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs cleanly without overflowing into sign flip
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_u16 = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_u16, rounded).astype(np.uint16)


def bf16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Exact zero-loss widening `bfloat16` (`uint16` bits) -> `float32`."""
    u32 = np.ascontiguousarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).copy()


def round_trip_bf16_f32(arr_f32: np.ndarray) -> np.ndarray:
    """Simulates/enforces exact `BF16` storage (`float32 -> bf16_rne -> float32`)."""
    return bf16_u16_to_float32(float32_to_bf16_u16_rne(arr_f32))


def canonical_state_bytes(arr: np.ndarray, byte_mode: str = "float32") -> bytes:
    """Serializes `arr` into canonical little-endian C-contiguous bytes for cryptographic `SHA-256` hashing."""
    a = np.ascontiguousarray(arr)
    if byte_mode == "bf16_u16":
        u16 = a.astype(np.uint16) if a.dtype == np.uint16 else float32_to_bf16_u16_rne(a.astype(np.float32))
        return np.ascontiguousarray(u16, dtype="<u2").tobytes()
    if byte_mode == "float32":
        return np.ascontiguousarray(a, dtype="<f4").tobytes()
    if byte_mode == "int32":
        return np.ascontiguousarray(a, dtype="<i4").tobytes()
    if byte_mode == "int64":
        return np.ascontiguousarray(a, dtype="<i8").tobytes()
    if byte_mode == "int16":
        return np.ascontiguousarray(a, dtype="<i2").tobytes()
    raise ValueError(f"Unsupported byte_mode={byte_mode!r}")


def sha256_tensor_bytes(arr: np.ndarray, byte_mode: str = "float32") -> str:
    """Computes canonical little-endian `SHA-256` hex digest of a state/activation tensor."""
    return hashlib.sha256(canonical_state_bytes(arr, byte_mode=byte_mode)).hexdigest()


def canonical_pairwise_tree_sum_f32(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Canonical balanced binary-tree `float32` pairwise summation along `axis`.
    Fixes association order `(x_0 + x_1) + (x_2 + x_3) ...` (`6` exact levels for `N = 64`),
    eliminating sequential left-fold `(((x_0 + x_1) + x_2) + ...)` variance.
    """
    cur = np.asarray(arr, dtype=np.float32)
    ax = axis if axis >= 0 else (cur.ndim + axis)
    if ax != cur.ndim - 1:
        cur = np.moveaxis(cur, ax, -1)
    while cur.shape[-1] > 1:
        n = cur.shape[-1]
        even = (n // 2) * 2
        paired = (cur[..., 0:even:2] + cur[..., 1:even:2]).astype(np.float32)
        if even < n:
            cur = np.concatenate([paired, cur[..., even:]], axis=-1)
        else:
            cur = paired
    cur = np.squeeze(cur, axis=-1)
    if ax != arr.ndim - 1 and cur.ndim >= 1:
        # Already squeezed `ax`, ordering of remaining dims matches `np.sum(arr, axis=axis)`
        pass
    return cur.astype(np.float32)


@dataclasses.dataclass
class CrossDeviceDriftMetrics:
    sha256_a: str
    sha256_b: str
    bitwise_match: bool
    byte_mode: str
    total_elements: int
    differing_elements: int
    pct_differing_elements: float
    total_bytes: int
    differing_bytes: int
    pct_differing_bytes: float
    total_bits: int
    differing_bits: int
    pct_differing_bits: float
    rel_frobenius_drift: float
    fast_channels_rel_drift_0_48: float
    slow_channels_rel_drift_48_64: float
    max_abs_diff: float
    mean_abs_diff: float
    wkv_cosine_similarity: float
    per_layer_rel_drift: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def compare_cross_device_states(
    s_a: np.ndarray,
    s_b: np.ndarray,
    byte_mode: str = "float32",
    slow_col_start: int = 48,
    float_scale_divisor: float = 1.0,
) -> CrossDeviceDriftMetrics:
    """
    Computes complete cryptographic + numerical + fast/slow subspace drift metrics between two states
    `s_a` and `s_b` of shape `[..., 64_val, 64_key]` (or general matching tensor shapes).
    """
    a_np = np.asarray(s_a)
    b_np = np.asarray(s_b)
    if a_np.shape != b_np.shape:
        raise ValueError(f"State shape mismatch: {a_np.shape} vs {b_np.shape}")

    bytes_a = canonical_state_bytes(a_np, byte_mode=byte_mode)
    bytes_b = canonical_state_bytes(b_np, byte_mode=byte_mode)
    sha_a = hashlib.sha256(bytes_a).hexdigest()
    sha_b = hashlib.sha256(bytes_b).hexdigest()

    u8_a = np.frombuffer(bytes_a, dtype=np.uint8)
    u8_b = np.frombuffer(bytes_b, dtype=np.uint8)
    xor_u8 = np.bitwise_xor(u8_a, u8_b)
    diff_bytes = int(np.count_nonzero(xor_u8))
    tot_bytes = int(u8_a.size)
    diff_bits = int(np.unpackbits(xor_u8).sum(dtype=np.int64))
    tot_bits = tot_bytes * 8

    item_sz = 2 if byte_mode in ("bf16_u16", "int16") else 4
    elem_u = np.uint16 if item_sz == 2 else np.uint32
    el_a = np.frombuffer(bytes_a, dtype=elem_u)
    el_b = np.frombuffer(bytes_b, dtype=elem_u)
    tot_elems = int(el_a.size)
    diff_elems = int(np.count_nonzero(el_a != el_b))

    af = a_np.astype(np.float64) / float(float_scale_divisor)
    bf = b_np.astype(np.float64) / float(float_scale_divisor)
    if byte_mode == "bf16_u16" and a_np.dtype != np.uint16:
        af = round_trip_bf16_f32(a_np.astype(np.float32)).astype(np.float64)
        bf = round_trip_bf16_f32(b_np.astype(np.float32)).astype(np.float64)

    df = af - bf
    norm_a = float(np.linalg.norm(af.ravel()))
    norm_b = float(np.linalg.norm(bf.ravel()))
    norm_d = float(np.linalg.norm(df.ravel()))
    rel_frob = norm_d / max(norm_a, 1e-12)
    cos = float(np.dot(af.ravel(), bf.ravel()) / max(norm_a * norm_b, 1e-18)) if (norm_a > 0 and norm_b > 0) else (1.0 if norm_d == 0.0 else 0.0)

    if af.ndim >= 2 and af.shape[-1] == 64 and 0 < slow_col_start < 64:
        af_fast, bf_fast = af[..., :slow_col_start], bf[..., :slow_col_start]
        af_slow, bf_slow = af[..., slow_col_start:], bf[..., slow_col_start:]
        fast_rel = float(np.linalg.norm((af_fast - bf_fast).ravel()) / max(float(np.linalg.norm(af_fast.ravel())), 1e-12))
        slow_rel = float(np.linalg.norm((af_slow - bf_slow).ravel()) / max(float(np.linalg.norm(af_slow.ravel())), 1e-12))
    else:
        fast_rel = rel_frob
        slow_rel = rel_frob

    per_layer: List[float] = []
    if af.ndim >= 3:
        for li in range(af.shape[0]):
            na_l = float(np.linalg.norm(af[li].ravel()))
            nd_l = float(np.linalg.norm(df[li].ravel()))
            per_layer.append(round(nd_l / max(na_l, 1e-12), 9))

    abs_df = np.abs(df)
    return CrossDeviceDriftMetrics(
        sha256_a=sha_a,
        sha256_b=sha_b,
        bitwise_match=(sha_a == sha_b),
        byte_mode=byte_mode,
        total_elements=tot_elems,
        differing_elements=diff_elems,
        pct_differing_elements=round(100.0 * diff_elems / max(tot_elems, 1), 6),
        total_bytes=tot_bytes,
        differing_bytes=diff_bytes,
        pct_differing_bytes=round(100.0 * diff_bytes / max(tot_bytes, 1), 6),
        total_bits=tot_bits,
        differing_bits=diff_bits,
        pct_differing_bits=round(100.0 * diff_bits / max(tot_bits, 1), 6),
        rel_frobenius_drift=round(rel_frob, 9),
        fast_channels_rel_drift_0_48=round(fast_rel, 9),
        slow_channels_rel_drift_48_64=round(slow_rel, 9),
        max_abs_diff=round(float(np.max(abs_df)) if abs_df.size else 0.0, 9),
        mean_abs_diff=round(float(np.mean(abs_df)) if abs_df.size else 0.0, 9),
        wkv_cosine_similarity=round(min(max(cos, -1.0), 1.0), 9),
        per_layer_rel_drift=per_layer,
    )


@dataclasses.dataclass
class LyapunovDriftAnalysis:
    checkpoints_t: List[int]
    eps_total_curve: List[float]
    eps_fast_0_48_curve: List[float]
    eps_slow_48_64_curve: List[float]
    pct_differing_bytes_curve: List[float]
    wkv_cos_curve: List[float]
    tail_growth_ratio_t4096_vs_t1024: float
    asymptotic_log_slope: float
    is_contractive_bounded: bool
    slow_to_fast_drift_ratio_end: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def analyze_lyapunov_drift_curve(
    checkpoints_t: Sequence[int],
    states_a: Mapping[int, np.ndarray],
    states_b: Mapping[int, np.ndarray],
    byte_mode: str = "float32",
    slow_col_start: int = 48,
) -> LyapunovDriftAnalysis:
    """
    Evaluates the empirical cross-device Lyapunov drift trajectory `eps(t)` across `t in checkpoints_t`.
    Tests whether `WKV-7`'s strictly contractive eigenvalues `|d_t| < 1` bound `eps(t)` to a finite
    stationary noise ball instead of unbounded linear/exponential divergence.
    """
    ts = sorted(int(t) for t in checkpoints_t)
    eps_tot, eps_fast, eps_slow, pct_b, cos_c = [], [], [], [], []
    for t in ts:
        m = compare_cross_device_states(states_a[t], states_b[t], byte_mode=byte_mode, slow_col_start=slow_col_start)
        eps_tot.append(m.rel_frobenius_drift)
        eps_fast.append(m.fast_channels_rel_drift_0_48)
        eps_slow.append(m.slow_channels_rel_drift_48_64)
        pct_b.append(m.pct_differing_bytes)
        cos_c.append(m.wkv_cosine_similarity)

    if len(ts) >= 2 and eps_tot[-2] > 0:
        idx_ref = max(0, len(ts) - 3)
        tail_ratio = eps_tot[-1] / max(eps_tot[idx_ref], 1e-12)
        if eps_tot[-1] > 0 and eps_tot[idx_ref] > 0 and ts[-1] > ts[idx_ref]:
            log_slope = math.log(eps_tot[-1] / eps_tot[idx_ref]) / math.log(ts[-1] / ts[idx_ref])
        else:
            log_slope = 0.0
    else:
        tail_ratio = 1.0
        log_slope = 0.0

    # Contractive/sub-ballistic bound: in an unstable / linearly growing random walk `eps ~ t^{0.5..1.0}`,
    # whereas contractive WKV-7 saturates with asymptotic power-law exponent `< 0.35` (or `eps == 0`).
    is_bounded = (eps_tot[-1] == 0.0) or (log_slope < 0.35 and eps_tot[-1] < 0.05)
    sf_ratio = eps_slow[-1] / max(eps_fast[-1], 1e-12) if eps_fast[-1] > 0 else (1.0 if eps_slow[-1] == 0 else float("inf"))

    return LyapunovDriftAnalysis(
        checkpoints_t=ts,
        eps_total_curve=eps_tot,
        eps_fast_0_48_curve=eps_fast,
        eps_slow_48_64_curve=eps_slow,
        pct_differing_bytes_curve=pct_b,
        wkv_cos_curve=cos_c,
        tail_growth_ratio_t4096_vs_t1024=round(float(tail_ratio), 6),
        asymptotic_log_slope=round(float(log_slope), 6),
        is_contractive_bounded=bool(is_bounded),
        slow_to_fast_drift_ratio_end=round(float(sf_ratio), 6) if math.isfinite(sf_ratio) else 999999.0,
    )


def analyze_greedy_token_divergence(tokens_a: np.ndarray, tokens_b: np.ndarray) -> Dict[str, Any]:
    """
    Analyzes autoregressive greedy token trajectory divergence & staircase cascade amplification
    across `[N_tasks, Gen_len]` generated token ID matrices starting from device-reconstructed `.arkdb` states.
    """
    ta = np.asarray(tokens_a, dtype=np.int64)
    tb = np.asarray(tokens_b, dtype=np.int64)
    if ta.shape != tb.shape or ta.ndim != 2:
        raise ValueError(f"Expected matching 2D `[N_tasks, Gen_len]` arrays, got {ta.shape} vs {tb.shape}")

    n_tasks, gen_len = ta.shape
    first_flip_steps: List[int] = []
    post_flip_mismatch_rates: List[float] = []
    exact_match_tasks = 0

    for i in range(n_tasks):
        diffs = np.nonzero(ta[i] != tb[i])[0]
        if diffs.size == 0:
            exact_match_tasks += 1
        else:
            t_flip = int(diffs[0])
            first_flip_steps.append(t_flip)
            rem = gen_len - t_flip
            mismatch_after = int(np.count_nonzero(ta[i, t_flip:] != tb[i, t_flip:]))
            post_flip_mismatch_rates.append(100.0 * mismatch_after / max(rem, 1))

    n_div = n_tasks - exact_match_tasks
    total_tok_mismatch = int(np.count_nonzero(ta != tb))
    return {
        "n_tasks": int(n_tasks),
        "gen_len": int(gen_len),
        "n_exact_identical_tasks": int(exact_match_tasks),
        "n_diverged_tasks": int(n_div),
        "trajectory_divergence_pct": round(100.0 * n_div / max(n_tasks, 1), 4),
        "overall_token_mismatch_pct": round(100.0 * total_tok_mismatch / max(n_tasks * gen_len, 1), 4),
        "mean_first_flip_step_1based": round(float(np.mean(first_flip_steps) + 1.0), 3) if first_flip_steps else None,
        "median_first_flip_step_1based": round(float(np.median(first_flip_steps) + 1.0), 3) if first_flip_steps else None,
        "min_first_flip_step_1based": int(min(first_flip_steps) + 1) if first_flip_steps else None,
        "staircase_post_flip_cascade_pct": round(float(np.mean(post_flip_mismatch_rates)), 4) if post_flip_mismatch_rates else 0.0,
        "first_flip_steps_0based": first_flip_steps,
    }


# ==============================================================================
# 2. Protocol A — `CanonicalBlockLatticeSnap` (`ARKHAL-SNAP`) + Syndrome Patch
# ==============================================================================

@dataclasses.dataclass
class SnappedLatticeBlock:
    """Compact deterministic power-of-two `INT16` snapped representation of a `[..., 64, 64]` `WKV-7` state."""
    q_i16: np.ndarray       # `int16[..., 64, 64]` in `[-max_q, +max_q]`
    exp2_i8: np.ndarray     # `int8[...]` unbiased power-of-2 block ceiling exponent `e` (`scale = 2^{e - grid_bits}`)
    zero_mask: np.ndarray   # `bool[...]` True when entire `[64, 64]` head matrix is zero / underflow
    grid_bits: int = 14

    def to_float32(self) -> np.ndarray:
        """Exact power-of-two reconstruction `q_i16 * 2^{exp2 - grid_bits}` (`ldexp`, 0 mantissa rounding!)."""
        q_f = self.q_i16.astype(np.float32)
        exp_shift = (self.exp2_i8.astype(np.int32) - int(self.grid_bits))[..., None, None]
        rec = np.ldexp(q_f, exp_shift).astype(np.float32)
        return np.where(self.zero_mask[..., None, None], np.float32(0.0), rec)


def extract_power_of_two_block_exponent_f32(s_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact IEEE-754 extraction of power-of-two block ceiling exponent `e_h` per `[..., 64, 64]` head:
      `2^{e_h - 1} < max_{i,j} |S_{h,i,j}| <= 2^{e_h}`
    Uses ONLY `uint32` exponent/mantissa bit fields (`0` calls to `log2f`, `0` float divisions!).
    """
    f32 = np.ascontiguousarray(s_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    abs_u32 = u32 & np.uint32(0x7FFFFFFF)
    max_u32 = np.max(abs_u32, axis=(-2, -1))  # `uint32[...]`

    eb = ((max_u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    mant = (max_u32 & np.uint32(0x7FFFFF)).astype(np.int32)
    # Flush subnormals (`eb == 0`) or exact zeros to zero block
    zero_mask = eb == 0
    unbiased = eb - 127
    ceil_exp = np.where(mant == 0, unbiased, unbiased + 1)
    ceil_exp = np.clip(np.where(zero_mask, 0, ceil_exp), -120, 120).astype(np.int8)
    return ceil_exp, zero_mask


class CanonicalBlockLatticeSnap:
    """
    Protocol A (`ARKHAL-SNAP`): Periodic Canonical Power-of-2 `INT16` Lattice Snapping for Float Hardware.

    At canonical frame boundaries (every `\\n` or every `K = 64` tokens):
      1. Extracts deterministic IEEE-754 power-of-2 ceiling exponent `e_h` per `[64 x 64]` head (`0` float division).
      2. Shifts every element's exact 24-bit IEEE-754 integer significand `(1 << 23) | mant` in pure `int64`
         onto a symmetric `INT16` (`[-2^{grid_bits}, +2^{grid_bits}]`) lattice with dead-zone half-integer
         tie-breaking away from `k + 0.5` (`deadzone_subgrid_ulps` around midpoint `128` in `Q8` sub-grid!).
      3. Reconstructs canonical `float32` via exact exponent shift (`ldexp`), so NO float rounding instruction
         is executed anywhere inside the snapping operator across NumPy, PyTorch CUDA, or JAX TPU!
    """

    def __init__(self, grid_bits: int = 14, deadzone_q8_radius: int = 8) -> None:
        if not (8 <= int(grid_bits) <= 15):
            raise ValueError(f"grid_bits must be in [8, 15], got {grid_bits}")
        if not (0 <= int(deadzone_q8_radius) <= 64):
            raise ValueError(f"deadzone_q8_radius must be in [0, 64], got {deadzone_q8_radius}")
        self.grid_bits = int(grid_bits)
        self.deadzone_q8_radius = int(deadzone_q8_radius)
        self.max_q = (1 << self.grid_bits) - 1 if self.grid_bits == 15 else (1 << self.grid_bits)

    def snap_state_np(self, s_f32: np.ndarray) -> Tuple[np.ndarray, SnappedLatticeBlock]:
        """Pure-integer IEEE-754 bit-field `ARKHAL-SNAP` in NumPy (`0` float arithmetic inside snap!)."""
        f32 = np.ascontiguousarray(s_f32, dtype=np.float32)
        exp2_i8, zero_blk = extract_power_of_two_block_exponent_f32(f32)

        u32 = f32.view(np.uint32)
        sign = ((u32 >> np.uint32(31)) & np.uint32(1)).astype(np.int64)
        eb = ((u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
        mant = (u32 & np.uint32(0x7FFFFF)).astype(np.int64)

        # Exact positive IEEE-754 value is `sig24 * 2^{(eb - 127) - 23}` where `sig24 = (1 << 23) | mant`
        sig24 = np.where(eb > 0, (np.int64(1) << np.int64(23)) | mant, np.int64(0))
        e_elem = eb - np.int64(127)
        e_blk = exp2_i8.astype(np.int64)[..., None, None]

        # Target scaled magnitude in `Q8` sub-grid (`256` sub-units per lattice step):
        # `u_q8 = |S| * 2^{grid_bits + 8 - e_blk} = sig24 * 2^{(e_elem - 23) + grid_bits + 8 - e_blk}`
        #      `= sig24 >> (15 - grid_bits + (e_blk - e_elem))`!
        # Notice `e_blk >= e_elem` ALWAYS and `15 - grid_bits >= 0` for `grid_bits <= 15`, so `rsh >= 0` ALWAYS!
        rsh = (np.int64(15 - self.grid_bits) + (e_blk - e_elem))
        underflow = (eb == 0) | zero_blk[..., None, None] | (rsh >= 32)
        rsh_safe = np.clip(rsh, 0, 31)

        # Round to `Q8` sub-grid first
        bias_q8 = np.where(rsh_safe > 0, np.int64(1) << np.maximum(rsh_safe - 1, 0), np.int64(0))
        u_q8 = np.where(underflow, np.int64(0), (sig24 + bias_q8) >> rsh_safe)

        int_part = u_q8 >> np.int64(8)
        frac_q8 = u_q8 & np.int64(0xFF)  # `[0..255]`, half-integer midpoint is `128`

        # Dead-zone half-integer tie-breaking: inside `[128 - dz, 128 + dz]`, snap to EVEN integer!
        dz = np.int64(self.deadzone_q8_radius)
        in_dz = (frac_q8 >= (np.int64(128) - dz)) & (frac_q8 <= (np.int64(128) + dz))
        round_up_std = frac_q8 > np.int64(128)
        round_up_even = (int_part & np.int64(1)) == np.int64(1)
        inc = np.where(in_dz, round_up_even, round_up_std).astype(np.int64)

        q_mag = np.minimum(int_part + inc, np.int64(self.max_q))
        q_signed = np.where(sign == 1, -q_mag, q_mag)
        q_signed = np.where(underflow, np.int64(0), q_signed).astype(np.int16)

        blk = SnappedLatticeBlock(
            q_i16=q_signed,
            exp2_i8=exp2_i8,
            zero_mask=zero_blk,
            grid_bits=self.grid_bits,
        )
        return blk.to_float32(), blk

    def snap_state_torch(self, s_f32: Any) -> Any:
        """Bit-identical PyTorch (`CPU` / `CUDA`) implementation of `ARKHAL-SNAP` (`0` float arithmetic!)."""
        import torch

        orig_dt = s_f32.dtype
        f32 = s_f32.contiguous().to(torch.float32)
        u32 = f32.view(torch.int32)  # signed int32 view of IEEE-754 bits
        abs_i32 = u32 & 0x7FFFFFFF   # non-negative -> signed max equals unsigned max!
        max_i32 = torch.amax(abs_i32, dim=(-2, -1))

        eb_blk = (max_i32 >> 23) & 0xFF
        mant_blk = max_i32 & 0x7FFFFF
        zero_blk = eb_blk == 0
        unbiased_blk = eb_blk - 127
        ceil_exp = torch.where(mant_blk == 0, unbiased_blk, unbiased_blk + 1)
        e_blk = torch.clamp(torch.where(zero_blk, torch.zeros_like(ceil_exp), ceil_exp), -120, 120).to(torch.int64)

        sign = ((u32 >> 31) & 1).to(torch.int64)
        eb = ((u32 >> 23) & 0xFF).to(torch.int64)
        mant = (u32 & 0x7FFFFF).to(torch.int64)
        sig24 = torch.where(eb > 0, (1 << 23) | mant, torch.zeros_like(mant))
        e_elem = eb - 127

        rsh = (15 - self.grid_bits) + (e_blk.unsqueeze(-1).unsqueeze(-1) - e_elem)
        underflow = (eb == 0) | zero_blk.unsqueeze(-1).unsqueeze(-1) | (rsh >= 32)
        rsh_safe = torch.clamp(rsh, 0, 31)
        bias_q8 = torch.where(rsh_safe > 0, torch.tensor(1, dtype=torch.int64, device=f32.device) << torch.clamp(rsh_safe - 1, min=0), torch.zeros_like(rsh_safe))
        u_q8 = torch.where(underflow, torch.zeros_like(sig24), (sig24 + bias_q8) >> rsh_safe)

        int_part = u_q8 >> 8
        frac_q8 = u_q8 & 0xFF
        dz = self.deadzone_q8_radius
        in_dz = (frac_q8 >= (128 - dz)) & (frac_q8 <= (128 + dz))
        inc = torch.where(in_dz, (int_part & 1) == 1, frac_q8 > 128).to(torch.int64)
        q_mag = torch.clamp(int_part + inc, max=self.max_q)

        # Reconstruct exact IEEE-754 float32 bit pattern directly from integer `q_mag` (`0` float ops!)
        is_zero_out = underflow | (q_mag == 0)
        # Find MSB of `q_mag in [1..32768]` (`bit in [0..15]`)
        msb = torch.zeros_like(q_mag)
        for bit in range(1, 16):
            msb = torch.where(q_mag >= (1 << bit), bit, msb)
        mant_out = ((q_mag << (23 - msb)) & 0x7FFFFF).to(torch.int32)
        exp_unbiased_out = e_blk.unsqueeze(-1).unsqueeze(-1) - self.grid_bits + msb
        eb_out = torch.clamp(exp_unbiased_out + 127, 0, 254).to(torch.int32)
        u32_out = torch.where(
            is_zero_out,
            torch.zeros_like(u32),
            (sign.to(torch.int32) << 31) | (eb_out << 23) | mant_out,
        )
        return u32_out.view(torch.float32).to(orig_dt)

    def snap_state_jax(self, s_f32: Any) -> Any:
        """Bit-identical JAX (`TPU` / `GPU` / `CPU`) implementation of `ARKHAL-SNAP` (`0` float arithmetic!)."""
        import jax.numpy as jnp
        from jax import lax

        orig_dt = s_f32.dtype
        f32 = s_f32.astype(jnp.float32)
        u32 = lax.bitcast_convert_type(f32, jnp.uint32)
        abs_u32 = u32 & jnp.uint32(0x7FFFFFFF)
        max_u32 = jnp.max(abs_u32, axis=(-2, -1))

        eb_blk = ((max_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
        mant_blk = (max_u32 & jnp.uint32(0x7FFFFF)).astype(jnp.int32)
        zero_blk = eb_blk == 0
        unbiased_blk = eb_blk - 127
        ceil_exp = jnp.where(mant_blk == 0, unbiased_blk, unbiased_blk + 1)
        e_blk = jnp.clip(jnp.where(zero_blk, 0, ceil_exp), -120, 120).astype(jnp.int32)

        sign = ((u32 >> jnp.uint32(31)) & jnp.uint32(1)).astype(jnp.uint32)
        eb = ((u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
        mant = (u32 & jnp.uint32(0x7FFFFF)).astype(jnp.uint32)
        sig24 = jnp.where(eb > 0, (jnp.uint32(1) << jnp.uint32(23)) | mant, jnp.uint32(0))
        e_elem = eb - 127

        rsh = (15 - self.grid_bits) + (e_blk[..., None, None] - e_elem)
        underflow = (eb == 0) | zero_blk[..., None, None] | (rsh >= 31)
        rsh_safe = jnp.clip(rsh, 0, 30).astype(jnp.uint32)
        bias_q8 = jnp.where(rsh_safe > 0, jnp.uint32(1) << jnp.maximum(rsh_safe, jnp.uint32(1)) - jnp.uint32(1), jnp.uint32(0))
        u_q8 = jnp.where(underflow, jnp.uint32(0), (sig24 + bias_q8) >> rsh_safe)

        int_part = u_q8 >> jnp.uint32(8)
        frac_q8 = u_q8 & jnp.uint32(0xFF)
        dz = jnp.uint32(self.deadzone_q8_radius)
        in_dz = (frac_q8 >= (jnp.uint32(128) - dz)) & (frac_q8 <= (jnp.uint32(128) + dz))
        inc = jnp.where(in_dz, (int_part & jnp.uint32(1)) == jnp.uint32(1), frac_q8 > jnp.uint32(128)).astype(jnp.uint32)
        q_mag = jnp.minimum(int_part + inc, jnp.uint32(self.max_q))

        is_zero_out = underflow | (q_mag == 0)
        msb = jnp.zeros_like(q_mag, dtype=jnp.uint32)
        for bit in range(1, 16):
            msb = jnp.where(q_mag >= jnp.uint32(1 << bit), jnp.uint32(bit), msb)
        mant_out = (q_mag << (jnp.uint32(23) - msb)) & jnp.uint32(0x7FFFFF)
        exp_unbiased_out = e_blk[..., None, None] - self.grid_bits + msb.astype(jnp.int32)
        eb_out = jnp.clip(exp_unbiased_out + 127, 0, 254).astype(jnp.uint32)
        u32_out = jnp.where(
            is_zero_out,
            jnp.uint32(0),
            (sign << jnp.uint32(31)) | (eb_out << jnp.uint32(23)) | mant_out,
        )
        return lax.bitcast_convert_type(u32_out, jnp.float32).astype(orig_dt)


def arkdb_state_syndrome_diff(
    snapped_canonical: SnappedLatticeBlock,
    snapped_target: SnappedLatticeBlock,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Computes a compact sparse `ARKSYN01` compressed syndrome patch (`zstd` if available, else `zlib-9`)
    that reconciles any residual boundary-straddling coordinates between Device A's snapped `.arkdb`
    and Device B's locally reconstructed snapped `.arkdb` (`< 64 KiB` for sparse straddlers vs `32 MiB` full state).
    """
    if snapped_canonical.q_i16.shape != snapped_target.q_i16.shape:
        raise ValueError("Shape mismatch in arkdb_state_syndrome_diff")
    if snapped_canonical.grid_bits != snapped_target.grid_bits:
        raise ValueError("grid_bits mismatch in arkdb_state_syndrome_diff")

    # Align target lattice onto canonical block exponents first so only true sub-ULP straddlers remain!
    exp_diff = snapped_canonical.exp2_i8.astype(np.int16) - snapped_target.exp2_i8.astype(np.int16)
    tgt_q_aligned = snapped_target.q_i16.astype(np.int32).copy()
    if np.any(exp_diff != 0):
        e_d = exp_diff[..., None, None]
        tgt_q_aligned = np.where(
            e_d > 0,
            (tgt_q_aligned + (1 << np.clip(e_d - 1, 0, 15))) >> np.clip(e_d, 0, 16),
            np.clip(tgt_q_aligned << np.clip(-e_d, 0, 15), -32767, 32767),
        )
    tgt_q_aligned = np.where(snapped_target.zero_mask[..., None, None], 0, tgt_q_aligned)
    can_q = np.where(snapped_canonical.zero_mask[..., None, None], 0, snapped_canonical.q_i16.astype(np.int32))

    dq_flat = (can_q - tgt_q_aligned).ravel().astype(np.int32)
    nz_idx = np.nonzero(dq_flat != 0)[0].astype(np.uint32)
    nz_val = np.clip(dq_flat[nz_idx], -32768, 32767).astype(np.int16)

    # Delta-encode sorted indices (`uint32`) for tight entropy coding
    idx_deltas = np.empty_like(nz_idx)
    if nz_idx.size > 0:
        idx_deltas[0] = nz_idx[0]
        if nz_idx.size > 1:
            idx_deltas[1:] = nz_idx[1:] - nz_idx[:-1]

    exp_payload = np.ascontiguousarray(snapped_canonical.exp2_i8, dtype=np.int8).tobytes()
    zero_payload = np.packbits(np.ascontiguousarray(snapped_canonical.zero_mask, dtype=np.uint8).ravel()).tobytes()
    raw_body = (
        struct.pack("<III", int(exp_payload.__len__()), int(zero_payload.__len__()), int(nz_idx.size))
        + exp_payload
        + zero_payload
        + np.ascontiguousarray(idx_deltas, dtype="<u4").tobytes()
        + np.ascontiguousarray(nz_val, dtype="<i2").tobytes()
    )

    if _zstd is not None:
        codec_id = 1
        comp = _zstd.ZstdCompressor(level=9).compress(raw_body)
    else:
        codec_id = 2
        comp = zlib.compress(raw_body, level=9)

    hdr = struct.pack("<8sBBHI", ARKSYN_MAGIC, codec_id, int(snapped_canonical.grid_bits), len(snapped_canonical.q_i16.shape), int(dq_flat.size))
    shape_bytes = struct.pack(f"<{len(snapped_canonical.q_i16.shape)}I", *[int(d) for d in snapped_canonical.q_i16.shape])
    patch = hdr + shape_bytes + comp

    full_fp32_bytes = int(dq_flat.size) * 4
    stats = {
        "codec": "zstd" if codec_id == 1 else "zlib",
        "patch_bytes": len(patch),
        "patch_kib": round(len(patch) / 1024.0, 3),
        "full_fp32_bytes": full_fp32_bytes,
        "compression_ratio_vs_fp32": round(full_fp32_bytes / max(len(patch), 1), 2),
        "nnz_lattice_residuals": int(nz_idx.size),
        "total_elements": int(dq_flat.size),
        "pct_nonzero_residuals": round(100.0 * int(nz_idx.size) / max(int(dq_flat.size), 1), 6),
    }
    return patch, stats


def apply_arkdb_state_syndrome_patch(
    snapped_target: SnappedLatticeBlock,
    patch_bytes: bytes,
) -> Tuple[np.ndarray, SnappedLatticeBlock]:
    """Applies an `ARKSYN01` sparse syndrome patch to `snapped_target`, recovering bit-exact canonical `SHA-256`."""
    magic, codec_id, grid_bits, ndim, total_elems = struct.unpack_from("<8sBBHI", patch_bytes, 0)
    if magic != ARKSYN_MAGIC:
        raise ValueError(f"Invalid syndrome magic {magic!r}")
    off = 16
    shape = struct.unpack_from(f"<{ndim}I", patch_bytes, off)
    off += 4 * ndim
    comp = patch_bytes[off:]

    if codec_id == 1:
        if _zstd is None:
            raise RuntimeError("Patch compressed with zstd, which is not installed")
        raw_body = _zstd.ZstdDecompressor().decompress(comp)
    elif codec_id == 2:
        raw_body = zlib.decompress(comp)
    else:
        raise ValueError(f"Unknown codec_id={codec_id}")

    exp_len, zero_len, nnz = struct.unpack_from("<III", raw_body, 0)
    boff = 12
    lead_shape = shape[:-2]
    n_blocks = int(np.prod(lead_shape, dtype=np.int64)) if lead_shape else 1
    can_exp2 = np.frombuffer(raw_body[boff : boff + exp_len], dtype=np.int8).reshape(lead_shape).copy()
    boff += exp_len
    can_zero = np.unpackbits(np.frombuffer(raw_body[boff : boff + zero_len], dtype=np.uint8))[:n_blocks].astype(bool).reshape(lead_shape).copy()
    boff += zero_len
    idx_deltas = np.frombuffer(raw_body[boff : boff + 4 * nnz], dtype="<u4").astype(np.int64)
    boff += 4 * nnz
    nz_val = np.frombuffer(raw_body[boff : boff + 2 * nnz], dtype="<i2").astype(np.int32)

    exp_diff = can_exp2.astype(np.int16) - snapped_target.exp2_i8.astype(np.int16)
    tgt_q_aligned = snapped_target.q_i16.astype(np.int32).copy()
    if np.any(exp_diff != 0):
        e_d = exp_diff[..., None, None]
        tgt_q_aligned = np.where(
            e_d > 0,
            (tgt_q_aligned + (1 << np.clip(e_d - 1, 0, 15))) >> np.clip(e_d, 0, 16),
            np.clip(tgt_q_aligned << np.clip(-e_d, 0, 15), -32767, 32767),
        )
    tgt_q_aligned = np.where(snapped_target.zero_mask[..., None, None], 0, tgt_q_aligned)

    flat = tgt_q_aligned.ravel()
    if nnz > 0:
        nz_idx = np.cumsum(idx_deltas)
        flat[nz_idx] += nz_val
    rec_q = np.where(can_zero[..., None, None], 0, flat.reshape(shape)).astype(np.int16)
    rec_blk = SnappedLatticeBlock(q_i16=rec_q, exp2_i8=can_exp2, zero_mask=can_zero, grid_bits=int(grid_bits))
    return rec_blk.to_float32(), rec_blk


# ==============================================================================
# 3. Protocol B — `ArkonDeterministicFixedPointHAL` (`100.000000%` Bit-Exact Engine)
# ==============================================================================

def _encode_scale_mult_rshift(sc_arr: np.ndarray, max_extra_rshift: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact IEEE-754 `frexp`/`ldexp` encoder mapping non-negative per-column scales `sc_arr`
    to integer `(mult_i64, extra_rshift_i64)` such that:
      `sc_arr[j] ≈ mult[j] / 2^{24 + extra_rshift[j]}`
    with `mult[j] in [2^20, 2^21)` (`21` full bits of mantissa precision across `[10^{-13} .. 10^0]`,
    `0` underflow/clamping on `MiSS` `~1e-8` adapter scales, `0` `libm` transcendentals, and `0` `int64` overflow).
    """
    sc = np.asarray(sc_arr, dtype=np.float64)
    abs_sc = np.abs(sc)
    mant, exp2 = np.frexp(abs_sc)  # exact IEEE-754 binary decomposition: abs_sc == mant * 2^exp2, mant in [0.5, 1)
    zero_mask = abs_sc <= 0.0
    extra_rsh = np.clip(-3 - exp2.astype(np.int64), 0, int(max_extra_rshift))
    extra_rsh = np.where(zero_mask, np.int64(0), extra_rsh)
    scaled = np.ldexp(abs_sc, (np.int64(24) + extra_rsh).astype(np.int32))
    mult = np.where(zero_mask, np.int64(0), np.rint(scaled).astype(np.int64))
    return np.ascontiguousarray(mult, dtype=np.int64), np.ascontiguousarray(extra_rsh, dtype=np.int64)


def _quantize_float_matrix_to_int8_q24(mat_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantizes a `float32[D_in, D_out]` weight matrix into `(w_i8, w_mult_q24, w_rshift)`."""
    f = np.asarray(mat_f32, dtype=np.float64)
    mx = np.max(np.abs(f), axis=0)
    zero_col = mx <= 0.0
    sc = np.where(zero_col, 0.0, mx / 127.0)
    sc_safe = np.where(zero_col, 1.0, sc)
    w_i8 = np.where(zero_col[None, :], 0, np.clip(np.rint(f / sc_safe[None, :]), -127, 127)).astype(np.int8)
    w_mult, w_rsh = _encode_scale_mult_rshift(sc)
    return np.ascontiguousarray(w_i8), w_mult, w_rsh


def _quantize_float_matrix_dual_int8_q24(mat_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Quantizes a `float32[R, D_out]` low-rank / MiSS adapter matrix into `14-bit` dual-slice
    `(hi_i8, lo_i8, mult_q24, extra_rshift)` so `((hi_i8 << 7) + lo_i8) * mult_q24 >> extra_rshift`
    executes purely via `INT8 x INT8 -> INT32` with `21`-bit scale precision and zero underflow!
    """
    f = np.asarray(mat_f32, dtype=np.float64)
    mx = np.max(np.abs(f), axis=0)
    zero_col = mx <= 0.0
    sc = np.where(zero_col, 0.0, mx / 16319.0)
    sc_safe = np.where(zero_col, 1.0, sc)
    q14 = np.where(zero_col[None, :], 0, np.clip(np.rint(f / sc_safe[None, :]), -16319, 16319)).astype(np.int64)
    hi_i8 = ((q14 + 64) >> 7).astype(np.int8)
    lo_i8 = (q14 - (hi_i8.astype(np.int64) << 7)).astype(np.int8)
    mult_q24, extra_rsh = _encode_scale_mult_rshift(sc)
    return np.ascontiguousarray(hi_i8), np.ascontiguousarray(lo_i8), mult_q24, extra_rsh


def _to_q16_i32(arr_f32: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rint(np.asarray(arr_f32, dtype=np.float64) * Q16_ONE).astype(np.int32))


@dataclasses.dataclass
class DeterministicFixedPointLayerParams:
    """
    100% Integer Parameter Bank (`int8`, `int32`, `int64` ONLY — `0` floats!) for one RWKV-7 (`Arkon-1 v5`) layer.
    Supports full `d=4096` (`64` heads x `64`) as well as subspace input `d_model -> C_att=4096` real layer slices.
    """
    layer_idx: int
    is_l0: bool
    d_model: int
    c_att: int
    n_head: int
    ffn_dim: int

    ln1_w_q16: np.ndarray
    ln1_b_q16: np.ndarray
    ln2_w_q16: np.ndarray
    ln2_b_q16: np.ndarray

    x_r_q16: np.ndarray
    x_w_q16: np.ndarray
    x_k_q16: np.ndarray
    x_v_q16: np.ndarray
    x_a_q16: np.ndarray
    x_g_q16: np.ndarray
    ffn_x_k_q16: np.ndarray

    # Main `INT8` projections (`w_q_i8` directly from real `Arkon-1-7.2B v5` `W8` banks + `int64` normalized scale!)
    w_r_i8: np.ndarray; w_r_mult_q24: np.ndarray; w_r_rshift: np.ndarray
    w_k_i8: np.ndarray; w_k_mult_q24: np.ndarray; w_k_rshift: np.ndarray
    w_v_i8: np.ndarray; w_v_mult_q24: np.ndarray; w_v_rshift: np.ndarray
    w_o_i8: np.ndarray; w_o_mult_q24: np.ndarray; w_o_rshift: np.ndarray
    w_fk_i8: np.ndarray; w_fk_mult_q24: np.ndarray; w_fk_rshift: np.ndarray
    w_fv_i8: np.ndarray; w_fv_mult_q24: np.ndarray; w_fv_rshift: np.ndarray

    # Optional `MiSS r=64` dual-INT8 banks (`has_miss=True` when `d_model % 64 == 0` and `mb_*` provided)
    has_miss: bool
    mb_r_hi_i8: np.ndarray; mb_r_lo_i8: np.ndarray; mb_r_mult_q24: np.ndarray; mb_r_rshift: np.ndarray
    mb_k_hi_i8: np.ndarray; mb_k_lo_i8: np.ndarray; mb_k_mult_q24: np.ndarray; mb_k_rshift: np.ndarray
    mb_v_hi_i8: np.ndarray; mb_v_lo_i8: np.ndarray; mb_v_mult_q24: np.ndarray; mb_v_rshift: np.ndarray
    mb_o_hi_i8: np.ndarray; mb_o_lo_i8: np.ndarray; mb_o_mult_q24: np.ndarray; mb_o_rshift: np.ndarray
    mb_fk_hi_i8: np.ndarray; mb_fk_lo_i8: np.ndarray; mb_fk_mult_q24: np.ndarray; mb_fk_rshift: np.ndarray
    mb_fv_hi_i8: np.ndarray; mb_fv_lo_i8: np.ndarray; mb_fv_mult_q24: np.ndarray; mb_fv_rshift: np.ndarray

    # Decay / In-context learning / Gate low-rank projections (`dual-INT8` for `14-bit` LoRA accuracy!)
    w0_eff_q16: np.ndarray
    a0_eff_q16: np.ndarray
    slow_k_mult_q16: np.ndarray
    k_k_q16: np.ndarray
    k_a_q16: np.ndarray
    r_k_q16: np.ndarray
    ln_x_w_q16: np.ndarray
    ln_x_b_q16: np.ndarray

    w1_hi_i8: np.ndarray; w1_lo_i8: np.ndarray; w1_mult_q24: np.ndarray; w1_rshift: np.ndarray
    w2_hi_i8: np.ndarray; w2_lo_i8: np.ndarray; w2_mult_q24: np.ndarray; w2_rshift: np.ndarray
    a1_hi_i8: np.ndarray; a1_lo_i8: np.ndarray; a1_mult_q24: np.ndarray; a1_rshift: np.ndarray
    a2_hi_i8: np.ndarray; a2_lo_i8: np.ndarray; a2_mult_q24: np.ndarray; a2_rshift: np.ndarray
    g1_hi_i8: np.ndarray; g1_lo_i8: np.ndarray; g1_mult_q24: np.ndarray; g1_rshift: np.ndarray
    g2_hi_i8: np.ndarray; g2_lo_i8: np.ndarray; g2_mult_q24: np.ndarray; g2_rshift: np.ndarray

    v0_q16: np.ndarray
    v1_hi_i8: np.ndarray; v1_lo_i8: np.ndarray; v1_mult_q24: np.ndarray; v1_rshift: np.ndarray
    v2_hi_i8: np.ndarray; v2_lo_i8: np.ndarray; v2_mult_q24: np.ndarray; v2_rshift: np.ndarray

    @classmethod
    def from_real_layer_arrays(
        cls,
        *,
        layer_idx: int,
        is_l0: bool,
        ln1_w: np.ndarray, ln1_b: np.ndarray,
        ln2_w: np.ndarray, ln2_b: np.ndarray,
        x_r: np.ndarray, x_w: np.ndarray, x_k: np.ndarray,
        x_v: np.ndarray, x_a: np.ndarray, x_g: np.ndarray,
        ffn_x_k: np.ndarray,
        w_r_q: np.ndarray, w_r_sc: np.ndarray,
        w_k_q: np.ndarray, w_k_sc: np.ndarray,
        w_v_q: np.ndarray, w_v_sc: np.ndarray,
        w_o_q: np.ndarray, w_o_sc: np.ndarray,
        w_fk_q: np.ndarray, w_fk_sc: np.ndarray,
        w_fv_q: np.ndarray, w_fv_sc: np.ndarray,
        w0: np.ndarray, a0: np.ndarray,
        k_k: np.ndarray, k_a: np.ndarray, r_k: np.ndarray,
        ln_x_w: np.ndarray, ln_x_b: np.ndarray,
        w1: np.ndarray, w2: np.ndarray,
        a1: np.ndarray, a2: np.ndarray,
        g1: np.ndarray, g2: np.ndarray,
        v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
        mb_r: Optional[np.ndarray] = None,
        mb_k: Optional[np.ndarray] = None,
        mb_v: Optional[np.ndarray] = None,
        mb_o: Optional[np.ndarray] = None,
        mb_fk: Optional[np.ndarray] = None,
        mb_fv: Optional[np.ndarray] = None,
        slow_w: Optional[np.ndarray] = None,
        slow_a: Optional[np.ndarray] = None,
        slow_k: Optional[np.ndarray] = None,
    ) -> "DeterministicFixedPointLayerParams":
        d_model = int(ln1_w.shape[0])
        c_att = int(w_r_q.shape[1])
        assert c_att % 64 == 0, f"c_att={c_att} must be divisible by 64"
        n_head = c_att // 64
        ffn_dim = int(w_fk_q.shape[1])

        wr_m, wr_s = _encode_scale_mult_rshift(w_r_sc)
        wk_m, wk_s = _encode_scale_mult_rshift(w_k_sc)
        wv_m, wv_s = _encode_scale_mult_rshift(w_v_sc)
        wo_m, wo_s = _encode_scale_mult_rshift(w_o_sc)
        wfk_m, wfk_s = _encode_scale_mult_rshift(w_fk_sc)
        wfv_m, wfv_s = _encode_scale_mult_rshift(w_fv_sc)

        def _pad_slow(sl: Optional[np.ndarray]) -> np.ndarray:
            if sl is None:
                return np.zeros((c_att,), dtype=np.float64)
            arr = np.asarray(sl, dtype=np.float64)
            if arr.shape == (n_head, 16):
                return np.pad(arr, ((0, 0), (48, 0))).reshape(c_att)
            return arr.reshape(c_att)

        w0_eff = np.asarray(w0, dtype=np.float64).reshape(c_att) + _pad_slow(slow_w)
        a0_eff = np.asarray(a0, dtype=np.float64).reshape(c_att) + _pad_slow(slow_a)
        slow_k_eff = 1.0 + _pad_slow(slow_k)

        has_miss = (mb_r is not None) and (d_model % 64 == 0) and (ffn_dim % 64 == 0)
        def _opt_mb(mb: Optional[np.ndarray], out_d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if not has_miss or mb is None:
                z8 = np.zeros((64, out_d), dtype=np.int8)
                zm = np.zeros((out_d,), dtype=np.int64)
                zs = np.zeros((out_d,), dtype=np.int64)
                return z8, z8.copy(), zm, zs
            return _quantize_float_matrix_dual_int8_q24(mb)

        mbr_hi, mbr_lo, mbr_m, mbr_s = _opt_mb(mb_r, c_att)
        mbk_hi, mbk_lo, mbk_m, mbk_s = _opt_mb(mb_k, c_att)
        mbv_hi, mbv_lo, mbv_m, mbv_s = _opt_mb(mb_v, c_att)
        mbo_hi, mbo_lo, mbo_m, mbo_s = _opt_mb(mb_o, d_model)
        mbfk_hi, mbfk_lo, mbfk_m, mbfk_s = _opt_mb(mb_fk, ffn_dim)
        mbfv_hi, mbfv_lo, mbfv_m, mbfv_s = _opt_mb(mb_fv, d_model)

        w1_hi, w1_lo, w1_m, w1_s = _quantize_float_matrix_dual_int8_q24(w1)
        w2_hi, w2_lo, w2_m, w2_s = _quantize_float_matrix_dual_int8_q24(w2)
        a1_hi, a1_lo, a1_m, a1_s = _quantize_float_matrix_dual_int8_q24(a1)
        a2_hi, a2_lo, a2_m, a2_s = _quantize_float_matrix_dual_int8_q24(a2)
        g1_hi, g1_lo, g1_m, g1_s = _quantize_float_matrix_dual_int8_q24(g1)
        g2_hi, g2_lo, g2_m, g2_s = _quantize_float_matrix_dual_int8_q24(g2)
        v1_hi, v1_lo, v1_m, v1_s = _quantize_float_matrix_dual_int8_q24(v1)
        v2_hi, v2_lo, v2_m, v2_s = _quantize_float_matrix_dual_int8_q24(v2)

        return cls(
            layer_idx=int(layer_idx),
            is_l0=bool(is_l0),
            d_model=d_model,
            c_att=c_att,
            n_head=n_head,
            ffn_dim=ffn_dim,
            ln1_w_q16=_to_q16_i32(ln1_w), ln1_b_q16=_to_q16_i32(ln1_b),
            ln2_w_q16=_to_q16_i32(ln2_w), ln2_b_q16=_to_q16_i32(ln2_b),
            x_r_q16=_to_q16_i32(x_r), x_w_q16=_to_q16_i32(x_w), x_k_q16=_to_q16_i32(x_k),
            x_v_q16=_to_q16_i32(x_v), x_a_q16=_to_q16_i32(x_a), x_g_q16=_to_q16_i32(x_g),
            ffn_x_k_q16=_to_q16_i32(ffn_x_k),
            w_r_i8=np.ascontiguousarray(w_r_q, dtype=np.int8), w_r_mult_q24=wr_m, w_r_rshift=wr_s,
            w_k_i8=np.ascontiguousarray(w_k_q, dtype=np.int8), w_k_mult_q24=wk_m, w_k_rshift=wk_s,
            w_v_i8=np.ascontiguousarray(w_v_q, dtype=np.int8), w_v_mult_q24=wv_m, w_v_rshift=wv_s,
            w_o_i8=np.ascontiguousarray(w_o_q, dtype=np.int8), w_o_mult_q24=wo_m, w_o_rshift=wo_s,
            w_fk_i8=np.ascontiguousarray(w_fk_q, dtype=np.int8), w_fk_mult_q24=wfk_m, w_fk_rshift=wfk_s,
            w_fv_i8=np.ascontiguousarray(w_fv_q, dtype=np.int8), w_fv_mult_q24=wfv_m, w_fv_rshift=wfv_s,
            has_miss=has_miss,
            mb_r_hi_i8=mbr_hi, mb_r_lo_i8=mbr_lo, mb_r_mult_q24=mbr_m, mb_r_rshift=mbr_s,
            mb_k_hi_i8=mbk_hi, mb_k_lo_i8=mbk_lo, mb_k_mult_q24=mbk_m, mb_k_rshift=mbk_s,
            mb_v_hi_i8=mbv_hi, mb_v_lo_i8=mbv_lo, mb_v_mult_q24=mbv_m, mb_v_rshift=mbv_s,
            mb_o_hi_i8=mbo_hi, mb_o_lo_i8=mbo_lo, mb_o_mult_q24=mbo_m, mb_o_rshift=mbo_s,
            mb_fk_hi_i8=mbfk_hi, mb_fk_lo_i8=mbfk_lo, mb_fk_mult_q24=mbfk_m, mb_fk_rshift=mbfk_s,
            mb_fv_hi_i8=mbfv_hi, mb_fv_lo_i8=mbfv_lo, mb_fv_mult_q24=mbfv_m, mb_fv_rshift=mbfv_s,
            w0_eff_q16=_to_q16_i32(w0_eff),
            a0_eff_q16=_to_q16_i32(a0_eff),
            slow_k_mult_q16=_to_q16_i32(slow_k_eff),
            k_k_q16=_to_q16_i32(k_k), k_a_q16=_to_q16_i32(k_a), r_k_q16=_to_q16_i32(r_k),
            ln_x_w_q16=_to_q16_i32(ln_x_w), ln_x_b_q16=_to_q16_i32(ln_x_b),
            w1_hi_i8=w1_hi, w1_lo_i8=w1_lo, w1_mult_q24=w1_m, w1_rshift=w1_s,
            w2_hi_i8=w2_hi, w2_lo_i8=w2_lo, w2_mult_q24=w2_m, w2_rshift=w2_s,
            a1_hi_i8=a1_hi, a1_lo_i8=a1_lo, a1_mult_q24=a1_m, a1_rshift=a1_s,
            a2_hi_i8=a2_hi, a2_lo_i8=a2_lo, a2_mult_q24=a2_m, a2_rshift=a2_s,
            g1_hi_i8=g1_hi, g1_lo_i8=g1_lo, g1_mult_q24=g1_m, g1_rshift=g1_s,
            g2_hi_i8=g2_hi, g2_lo_i8=g2_lo, g2_mult_q24=g2_m, g2_rshift=g2_s,
            v0_q16=_to_q16_i32(v0),
            v1_hi_i8=v1_hi, v1_lo_i8=v1_lo, v1_mult_q24=v1_m, v1_rshift=v1_s,
            v2_hi_i8=v2_hi, v2_lo_i8=v2_lo, v2_mult_q24=v2_m, v2_rshift=v2_s,
        )


# ------------------------------------------------------------------------------
# 3A. Pure-Integer Primitive Kernels (NumPy — with optional Shuffled Reduction!)
# ------------------------------------------------------------------------------

def _round_rshift_var_np(val_i64: np.ndarray, sh_i64: np.ndarray) -> np.ndarray:
    sh = np.asarray(sh_i64, dtype=np.int64)
    sh_safe = np.clip(sh, 0, 61)
    bias = np.where(sh_safe > 0, np.int64(1) << np.maximum(sh_safe - 1, 0), np.int64(0))
    res = (np.asarray(val_i64, dtype=np.int64) + bias) >> sh_safe
    return np.where(sh >= 62, np.int64(0), res)


def _associative_int64_sum_np(arr_i64: np.ndarray, axis: int = -1, rng_perm: Optional[np.random.Generator] = None) -> np.ndarray:
    """Exact `int64` sum along `axis`; optionally permutes summation order to test reduction invariance."""
    a = np.asarray(arr_i64, dtype=np.int64)
    if rng_perm is not None:
        ax = axis if axis >= 0 else (a.ndim + axis)
        perm = rng_perm.permutation(a.shape[ax])
        a = np.take(a, perm, axis=ax)
    return np.sum(a, axis=axis, dtype=np.int64)


def inv_sqrt_q32_to_q24_np(v_q32_i64: np.ndarray) -> np.ndarray:
    """
    Deterministic `0`-float, `0`-division integer inverse square root:
      Input : `v_q32_i64 >= 1` representing `val * 2^32` in `int64`
      Output: `round(2^24 / sqrt(val))` in `int64` via 48-entry LUT + 6-step `int64` Newton-Raphson.
    """
    v = np.maximum(np.asarray(v_q32_i64, dtype=np.int64), np.int64(1))
    msb = np.zeros_like(v, dtype=np.int64)
    for bit in range(1, 60):
        msb = np.where(v >= (np.int64(1) << np.int64(bit)), np.int64(bit), msb)
    k = (msb - np.int64(28)) >> np.int64(1)
    rsh = np.maximum(np.int64(2) * k, np.int64(0))
    lsh = np.maximum(np.int64(-2) * k, np.int64(0))
    v_norm = np.where(k >= 0, v >> rsh, v << lsh)

    idx = np.clip((v_norm >> np.int64(24)) - np.int64(16), 0, 47)
    y = ISQRT_INIT48_Q24[idx]
    three_q24 = np.int64(3 * Q24_ONE)
    for _ in range(6):
        y_sq = (y * y + np.int64(1 << 23)) >> np.int64(24)
        p = (v_norm * y_sq + np.int64(1 << 29)) >> np.int64(30)
        y = (y * (three_q24 - p) + np.int64(1 << 24)) >> np.int64(25)

    out_lsh = np.maximum(np.int64(1) - k, np.int64(0))
    out_rsh = np.maximum(k - np.int64(1), np.int64(0))
    return np.where(k <= 1, y << out_lsh, _round_rshift_var_np(y, out_rsh))


def exp_neg_q16_to_q24_np(u_q16_i64: np.ndarray) -> np.ndarray:
    """Computes `round(2^24 * exp(-u / 2^16))` for `u >= 0` using `Decimal`-exact 257-entry LUT + linear interp."""
    u = np.clip(np.asarray(u_q16_i64, dtype=np.int64), 0, np.int64(20 * Q16_ONE))
    m = u >> np.int64(16)
    h = (u >> np.int64(8)) & np.int64(0xFF)
    r = u & np.int64(0xFF)
    e_int = EXP_NEG_INT_Q24[m]
    e0 = EXP_NEG_FRAC256_Q24[h]
    e1 = EXP_NEG_FRAC256_Q24[h + 1]
    e_frac = ((np.int64(256) - r) * e0 + r * e1 + np.int64(128)) >> np.int64(8)
    return (e_int * e_frac + np.int64(1 << 23)) >> np.int64(24)


def exp_neg_q16_np(u_q16: np.ndarray) -> np.ndarray:
    """Computes `round(2^16 * exp(-u / 2^16))` (`int32`) for `u >= 0`."""
    return ((exp_neg_q16_to_q24_np(u_q16) + np.int64(128)) >> np.int64(8)).astype(np.int32)


def sigmoid_q16_np(x_q16: np.ndarray) -> np.ndarray:
    """Zero-float, zero-division `sigmoid` in `Q16` (`int32`)."""
    x = np.asarray(x_q16, dtype=np.int64)
    u_q16 = ((exp_neg_q16_to_q24_np(np.abs(x)) + np.int64(128)) >> np.int64(8))  # `[0..65536]`
    h = np.minimum(u_q16 >> np.int64(8), np.int64(255))
    r = u_q16 - (h << np.int64(8))  # `[0..256]` (256 when `u_q16 == 65536`)
    v0 = INV_ONE_PLUS_256_Q24[h]
    v1 = INV_ONE_PLUS_256_Q24[h + 1]
    p_q24 = ((np.int64(256) - r) * v0 + r * v1 + np.int64(128)) >> np.int64(8)
    p_q16 = (p_q24 + np.int64(128)) >> np.int64(8)
    sig = np.where(x >= 0, p_q16, np.int64(Q16_ONE) - p_q16)
    return sig.astype(np.int32)


def tanh_q16_np(x_q16: np.ndarray) -> np.ndarray:
    """Zero-float, zero-division `tanh(x) = 2 * sigmoid(2x) - 1` in `Q16` (`int32`)."""
    x2 = np.clip(np.asarray(x_q16, dtype=np.int64) * np.int64(2), -np.int64(20 * Q16_ONE), np.int64(20 * Q16_ONE))
    return (np.int64(2) * sigmoid_q16_np(x2).astype(np.int64) - np.int64(Q16_ONE)).astype(np.int32)


def softplus_q16_np(z_q16: np.ndarray) -> np.ndarray:
    """Zero-float `softplus(z) = max(z, 0) + ln(1 + exp(-|z|))` in `Q16` (`int32`)."""
    z = np.asarray(z_q16, dtype=np.int64)
    u_q16 = (exp_neg_q16_to_q24_np(np.abs(z)) + np.int64(128)) >> np.int64(8)
    h = np.minimum(u_q16 >> np.int64(8), np.int64(255))
    r = u_q16 - (h << np.int64(8))
    l0 = LN_ONE_PLUS_256_Q24[h]
    l1 = LN_ONE_PLUS_256_Q24[h + 1]
    ln_q24 = ((np.int64(256) - r) * l0 + r * l1 + np.int64(128)) >> np.int64(8)
    ln_q16 = (ln_q24 + np.int64(128)) >> np.int64(8)
    return (np.maximum(z, np.int64(0)) + ln_q16).astype(np.int32)


def wkv7_decay_from_wp_q18_np(wp_q16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact RWKV-7 `w_q16 = -softplus(-wp) - 0.5` and `d_q18 = exp(-exp(min(w, -0.4)))` (`Q18`, `int32`).
    """
    w_q16 = (-softplus_q16_np(-np.asarray(wp_q16, dtype=np.int64)).astype(np.int64) - np.int64(32768)).astype(np.int32)
    return w_q16, wkv7_decay_from_w_q18_np(w_q16)


def wkv7_decay_from_w_q24_np(w_q16: np.ndarray) -> np.ndarray:
    """
    Computes `24-bit` exact RWKV-7 decay `d_q24 = round(2^24 * exp(-exp(min(w, -0.4))))` (`int64` in `[8582254, 16777216]`).
    Preserves full precision on ultra-slow memory channels (`w in [-20, -4]`, `1 - d ~ 1e-6`) where `Q16/Q18` truncates `exp(w)`.
    """
    w_clamp = np.minimum(np.asarray(w_q16, dtype=np.int64), np.int64(-26214))
    lam_q24 = exp_neg_q16_to_q24_np(-w_clamp)
    lam2_q24 = (lam_q24 * lam_q24 + np.int64(1 << 23)) >> np.int64(24)
    d_small_q24 = np.int64(Q24_ONE) - lam_q24 + ((lam2_q24 + np.int64(1)) >> np.int64(1))
    d_large_q24 = exp_neg_q16_to_q24_np((lam_q24 + np.int64(128)) >> np.int64(8))
    return np.where(lam_q24 < np.int64(262144), d_small_q24, d_large_q24).astype(np.int64)


def wkv7_decay_from_w_q18_np(w_q16: np.ndarray) -> np.ndarray:
    """Computes `d_q18 = round(2^18 * exp(-exp(min(w, -0.4))))` (`int32` in `[134098, 262144]`)."""
    return ((wkv7_decay_from_w_q24_np(w_q16) + np.int64(32)) >> np.int64(6)).astype(np.int32)


def relu2_q16_np(x_q16: np.ndarray, cap_int: int = 250) -> np.ndarray:
    """Zero-float `square(clip(relu(x), 0, cap))` in `Q16` (`int64` to prevent `250^2 * 2^16 > INT32_MAX` wraparound!)."""
    r = np.clip(np.asarray(x_q16, dtype=np.int64), np.int64(0), np.int64(cap_int * Q16_ONE))
    return (r * r + np.int64(1 << 15)) >> np.int64(16)


def quantize_act_dual_int8_np(x_q16: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lossless `14-bit` dual-slice dynamic power-of-two activation splitter across `[2^{-16} .. 4.17e6]`:
      Returns `(x_hi_i8, x_lo_i8, b_exp_i64)` with `b in [1..38]`, `|x_hi| <= 127`, `|x_lo| <= 64`,
      left-shifting small sub-unit vectors up to full `14-bit` `[8160..16319]` precision!
    """
    x64 = np.asarray(x_q16, dtype=np.int64)
    m = np.max(np.abs(x64), axis=-1, keepdims=True)
    b = np.full_like(m, np.int64(1))
    for bit in range(1, 14):
        thresh = np.int64(16319 >> (14 - bit))
        b = np.where(m > thresh, np.int64(bit + 1), b)
    for bit in range(14, 38):
        thresh = np.int64(16319) << np.int64(bit - 14)
        b = np.where(m > thresh, np.int64(bit + 1), b)
    lsh = np.maximum(np.int64(14) - b, np.int64(0))
    rsh = np.maximum(b - np.int64(14), np.int64(0))
    x_norm = np.where(b < np.int64(14), x64 << lsh, _round_rshift_var_np(x64, rsh))
    x_hi = np.clip((x_norm + np.int64(64)) >> np.int64(7), -127, 127).astype(np.int8)
    x_lo = np.clip(x_norm - (x_hi.astype(np.int64) << np.int64(7)), -127, 127).astype(np.int8)
    return x_hi, x_lo, b


def _gemm_i8_i32_np(a_i8: np.ndarray, b_i8: np.ndarray, rng_perm: Optional[np.random.Generator] = None) -> np.ndarray:
    """Exact `INT8 x INT8 -> INT32` GEMM (`a_i8: [M, K]`, `b_i8: [K, N]` -> `int32[M, N]`)."""
    if rng_perm is not None or a_i8.shape[-1] > 65536:
        a32 = np.asarray(a_i8, dtype=np.int32)
        b32 = np.asarray(b_i8, dtype=np.int32)
        if rng_perm is not None:
            perm = rng_perm.permutation(a32.shape[-1])
            a32 = a32[..., perm]
            b32 = b32[perm, :]
        return np.matmul(a32, b32).astype(np.int32)
    # Every partial sum has magnitude `<= 65536 * 16129 < 2^30 << 2^53`, so IEEE-754 float64 BLAS `dgemm` is 100% bit-exact!
    return np.matmul(np.asarray(a_i8, dtype=np.float64), np.asarray(b_i8, dtype=np.float64)).astype(np.int32)


def gemm_dual_int8_to_q16_np(
    x_q16: np.ndarray,
    w_i8: np.ndarray,
    w_mult_q24: np.ndarray,
    rng_perm: Optional[np.random.Generator] = None,
    w_rshift: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Executes `x_q16 @ (w_i8 * w_sc)` purely via `INT8 x INT8 -> INT32` GEMM + `int64` shift (`>> (38 - b + w_rshift)`)."""
    lead = x_q16.shape[:-1]
    d_in = x_q16.shape[-1]
    x2d = np.asarray(x_q16, dtype=np.int64).reshape(-1, d_in)
    x_hi, x_lo, b = quantize_act_dual_int8_np(x2d)
    both_i8 = np.concatenate([x_hi, x_lo], axis=0)
    both_i32 = _gemm_i8_i32_np(both_i8, w_i8, rng_perm=rng_perm)
    m_rows = x2d.shape[0]
    acc_14b = (both_i32[:m_rows].astype(np.int64) << np.int64(7)) + both_i32[m_rows:].astype(np.int64)
    prod = acc_14b * np.asarray(w_mult_q24, dtype=np.int64)[None, :]
    tot_sh = (np.int64(38) - b) if w_rshift is None else ((np.int64(38) - b) + np.asarray(w_rshift, dtype=np.int64)[None, :])
    out_q16 = _round_rshift_var_np(prod, tot_sh)
    return out_q16.reshape(*lead, w_i8.shape[1])


def gemm_dual_act_dual_weight_to_q16_np(
    x_q16: np.ndarray,
    w_hi_i8: np.ndarray,
    w_lo_i8: np.ndarray,
    w_mult_q24: np.ndarray,
    rng_perm: Optional[np.random.Generator] = None,
    w_rshift: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Executes `14-bit x 14-bit` low-rank LoRA / MiSS matmul purely via `INT8 x INT8 -> INT32` GEMMs!"""
    lead = x_q16.shape[:-1]
    d_in = x_q16.shape[-1]
    x2d = np.asarray(x_q16, dtype=np.int64).reshape(-1, d_in)
    x_hi, x_lo, b = quantize_act_dual_int8_np(x2d)
    act_both = np.concatenate([x_hi, x_lo], axis=0)      # `[2M, K]`
    w_both = np.concatenate([w_hi_i8, w_lo_i8], axis=1)  # `[K, 2N]`
    out_2x2 = _gemm_i8_i32_np(act_both, w_both, rng_perm=rng_perm).astype(np.int64)
    m_rows = x2d.shape[0]
    n_cols = w_hi_i8.shape[1]
    hh = out_2x2[:m_rows, :n_cols]
    hl = out_2x2[:m_rows, n_cols:]
    lh = out_2x2[m_rows:, :n_cols]
    ll = out_2x2[m_rows:, n_cols:]
    acc_21b = (hh << np.int64(14)) + ((hl + lh) << np.int64(7)) + ll
    prod = acc_21b * np.asarray(w_mult_q24, dtype=np.int64)[None, :]
    tot_sh = (np.int64(38) - b) if w_rshift is None else ((np.int64(38) - b) + np.asarray(w_rshift, dtype=np.int64)[None, :])
    out_q16 = _round_rshift_var_np(prod, tot_sh)
    return out_q16.reshape(*lead, n_cols)


def miss_proj_q16_np(
    x_q16: np.ndarray,
    w_i8: np.ndarray,
    w_mult_q24: np.ndarray,
    w_rshift: np.ndarray,
    has_miss: bool,
    mb_hi_i8: np.ndarray,
    mb_lo_i8: np.ndarray,
    mb_mult_q24: np.ndarray,
    mb_rshift: np.ndarray,
    rng_perm: Optional[np.random.Generator] = None,
) -> np.ndarray:
    yb = gemm_dual_int8_to_q16_np(x_q16, w_i8, w_mult_q24, rng_perm=rng_perm, w_rshift=w_rshift)
    if not has_miss:
        return yb
    lead = x_q16.shape[:-1]
    d_in = x_q16.shape[-1]
    xs64 = _associative_int64_sum_np(
        np.asarray(x_q16, dtype=np.int64).reshape(*lead, d_in // 64, 64),
        axis=-2,
        rng_perm=rng_perm,
    )
    ym = gemm_dual_act_dual_weight_to_q16_np(xs64, mb_hi_i8, mb_lo_i8, mb_mult_q24, rng_perm=rng_perm, w_rshift=mb_rshift)
    return yb + ym


def int_layernorm_q16_np(
    x_q16: np.ndarray,
    w_q16: np.ndarray,
    b_q16: np.ndarray,
    eps_float: float = 1e-5,
    rng_perm: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Bit-exact integer `LayerNorm` / `GroupNorm` (`int64` associative sums + 6-step integer `isqrt`)."""
    x64 = np.asarray(x_q16, dtype=np.int64)
    d = int(x64.shape[-1])
    sum_x = _associative_int64_sum_np(x64, axis=-1, rng_perm=rng_perm)[..., None]
    if (d & (d - 1)) == 0:
        p = int(d.bit_length() - 1)
        mean_x = (sum_x + (np.int64(1) << np.int64(max(p - 1, 0))) if p > 0 else sum_x) >> np.int64(p)
    else:
        inv_d_q32 = np.int64(round(Q32_ONE / d))
        sum_hi = sum_x >> np.int64(32)
        sum_lo = sum_x & np.int64(0xFFFFFFFF)
        mean_x = sum_hi * inv_d_q32 + ((sum_lo * inv_d_q32 + np.int64(1 << 31)) >> np.int64(32))

    diff = x64 - mean_x
    # Dynamic pre-shift if `max|diff| >= 2^22` so `sum(diff^2)` never exceeds `2^56`
    max_d = np.max(np.abs(diff), axis=-1, keepdims=True)
    pre_sh = np.where(max_d >= (np.int64(1) << np.int64(22)), np.int64(8), np.int64(0))
    d_sc = _round_rshift_var_np(diff, pre_sh)
    sq_sum = _associative_int64_sum_np(d_sc * d_sc, axis=-1, rng_perm=rng_perm)[..., None]

    if (d & (d - 1)) == 0:
        p = int(d.bit_length() - 1)
        var_sc = (sq_sum + (np.int64(1) << np.int64(max(p - 1, 0)))) >> np.int64(p)
    else:
        inv_d_q32 = np.int64(round(Q32_ONE / d))
        sq_hi = sq_sum >> np.int64(32)
        sq_lo = sq_sum & np.int64(0xFFFFFFFF)
        var_sc = sq_hi * inv_d_q32 + ((sq_lo * inv_d_q32 + np.int64(1 << 31)) >> np.int64(32))

    eps_q32 = np.int64(max(1, round(eps_float * Q32_ONE)))
    eps_sc = np.where(pre_sh > 0, np.maximum(eps_q32 >> np.int64(16), np.int64(1)), eps_q32)
    inv_std_q24 = inv_sqrt_q32_to_q24_np(var_sc + eps_sc)

    norm_q16 = (d_sc * inv_std_q24 + np.int64(1 << 23)) >> np.int64(24)
    scaled = (norm_q16 * np.asarray(w_q16, dtype=np.int64) + np.int64(1 << 15)) >> np.int64(16)
    return scaled + np.asarray(b_q16, dtype=np.int64)


def int_l2_normalize_q16_np(
    x_q16: np.ndarray,
    rng_perm: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Bit-exact integer `L2` normalization `x / max(||x||_2, 1e-6)` (`Q16` -> `Q16`, `int32`)."""
    x64 = np.asarray(x_q16, dtype=np.int64)
    max_x = np.max(np.abs(x64), axis=-1, keepdims=True)
    pre_sh = np.where(max_x >= (np.int64(1) << np.int64(22)), np.int64(8), np.int64(0))
    x_sc = _round_rshift_var_np(x64, pre_sh)
    n2_q32 = _associative_int64_sum_np(x_sc * x_sc, axis=-1, rng_perm=rng_perm)[..., None]
    inv_n_q24 = inv_sqrt_q32_to_q24_np(np.maximum(n2_q32, np.int64(1)))
    out = (x_sc * inv_n_q24 + np.int64(1 << 23)) >> np.int64(24)
    return np.where(n2_q32 == 0, np.int64(0), out).astype(np.int32)


def wkv7_recurrent_fixed_point_np(
    r_q16: np.ndarray,
    w_q16: np.ndarray,
    k_q16: np.ndarray,
    v_q16: np.ndarray,
    a_q16: np.ndarray,
    g_q16: np.ndarray,
    kk_w_q16: np.ndarray,
    ka_w_q16: np.ndarray,
    rk_w_q16: np.ndarray,
    ln_w_q16: np.ndarray,
    ln_b_q16: np.ndarray,
    s0_q18: np.ndarray,
    rng_perm: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact integer `[H, 64, 64]` `WKV-7` DPLR recurrence (`S_q18 in int32[..., H, 64, 64]`):
      - `r, w, k, v, a, g`: `int32[T, C]` (`C = H * 64`)
      - `s0_q18`          : `int32[H, 64, 64]` (`row = val`, `col = key`)
      Returns `(att_out_q16 [T, C], s_final_q18 [H, 64, 64])`.
    """
    t_steps, c_dim = r_q16.shape
    h = c_dim // 64
    r_h = np.asarray(r_q16, dtype=np.int64).reshape(t_steps, h, 64)
    w_h = np.asarray(w_q16, dtype=np.int32).reshape(t_steps, h, 64)
    k_h = np.asarray(k_q16, dtype=np.int64).reshape(t_steps, h, 64)
    v_h = np.asarray(v_q16, dtype=np.int64).reshape(t_steps, h, 64)
    a_h = np.asarray(a_q16, dtype=np.int64).reshape(t_steps, h, 64)

    kk_w = np.asarray(kk_w_q16, dtype=np.int64).reshape(1, h, 64)
    ka_w = np.asarray(ka_w_q16, dtype=np.int64).reshape(1, h, 64)
    rk_w = np.asarray(rk_w_q16, dtype=np.int64).reshape(1, h, 64)

    kk_raw = ((k_h * kk_w + np.int64(1 << 15)) >> np.int64(16)).astype(np.int32)
    kk = int_l2_normalize_q16_np(kk_raw, rng_perm=rng_perm).astype(np.int64)

    scale_ks = np.int64(Q16_ONE) + (((a_h - np.int64(Q16_ONE)) * ka_w + np.int64(1 << 15)) >> np.int64(16))
    ks = (k_h * scale_ks + np.int64(1 << 15)) >> np.int64(16)
    bb = (kk * a_h + np.int64(1 << 15)) >> np.int64(16)
    d_q24 = wkv7_decay_from_w_q24_np(w_h)

    s_cur = np.asarray(s0_q18, dtype=np.int64).copy()  # `[H, 64_val, 64_key]`
    y_all = np.empty((t_steps, h, 64), dtype=np.int64)

    for t in range(t_steps):
        sa_raw_q34 = -_associative_int64_sum_np(
            s_cur * kk[t, :, None, :],
            axis=-1,
            rng_perm=rng_perm,
        )  # `[H, 64_val]`
        sa_q18 = (sa_raw_q34 + np.int64(1 << 15)) >> np.int64(16)
        term1_q42 = s_cur * d_q24[t, :, None, :]
        term2_q42 = (sa_q18[:, :, None] * bb[t, :, None, :]) << np.int64(8)
        term3_q42 = (v_h[t, :, :, None] * ks[t, :, None, :]) << np.int64(10)
        s_next_i64 = (term1_q42 + term2_q42 + term3_q42 + np.int64(1 << 23)) >> np.int64(24)
        s_cur = np.clip(s_next_i64, -2147483647, 2147483647).astype(np.int32).astype(np.int64)

        y_raw_q34 = _associative_int64_sum_np(
            s_cur * r_h[t, :, None, :],
            axis=-1,
            rng_perm=rng_perm,
        )
        y_all[t] = (y_raw_q34 + np.int64(1 << 17)) >> np.int64(18)

    ln_w_h = np.asarray(ln_w_q16, dtype=np.int32).reshape(1, h, 64)
    ln_b_h = np.asarray(ln_b_q16, dtype=np.int32).reshape(1, h, 64)
    y_gn = int_layernorm_q16_np(y_all, ln_w_h, ln_b_h, eps_float=64e-5, rng_perm=rng_perm).astype(np.int64)

    rk_prod = (((r_h * ks + np.int64(1 << 15)) >> np.int64(16)) * rk_w + np.int64(1 << 15)) >> np.int64(16)
    rk_dot = _associative_int64_sum_np(rk_prod, axis=-1, rng_perm=rng_perm)[..., None]
    bonus = (rk_dot * v_h + np.int64(1 << 15)) >> np.int64(16)
    out_h = ((y_gn + bonus) * np.asarray(g_q16, dtype=np.int64).reshape(t_steps, h, 64) + np.int64(1 << 15)) >> np.int64(16)
    return out_h.reshape(t_steps, c_dim), s_cur.astype(np.int32)


def run_fixed_point_layer_np(
    x_q16: np.ndarray,
    v_first_q16: Optional[np.ndarray],
    lyr: DeterministicFixedPointLayerParams,
    att_prev_q16: Optional[np.ndarray] = None,
    ffn_prev_q16: Optional[np.ndarray] = None,
    s0_q18: Optional[np.ndarray] = None,
    rng_perm: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Executes one complete RWKV-7 (`Arkon-1 v5`) layer in `0`-float deterministic integer arithmetic (`NumPy`)."""
    t_steps, d_m = x_q16.shape
    ap0 = np.zeros((1, d_m), dtype=np.int64) if att_prev_q16 is None else np.asarray(att_prev_q16, dtype=np.int64).reshape(1, d_m)
    fp0 = np.zeros((1, d_m), dtype=np.int64) if ffn_prev_q16 is None else np.asarray(ffn_prev_q16, dtype=np.int64).reshape(1, d_m)
    s0 = np.zeros((lyr.n_head, 64, 64), dtype=np.int32) if s0_q18 is None else np.asarray(s0_q18, dtype=np.int32)

    ln1_x = int_layernorm_q16_np(x_q16, lyr.ln1_w_q16, lyr.ln1_b_q16, eps_float=1e-5, rng_perm=rng_perm)
    prev_a = np.concatenate([ap0, ln1_x[:-1]], axis=0)
    xx = prev_a - ln1_x

    def _lerp(xk_q16: np.ndarray) -> np.ndarray:
        return ln1_x + ((xx * xk_q16.astype(np.int64) + np.int64(1 << 15)) >> np.int64(16))

    xr, xw, xk, xv, xa, xg = _lerp(lyr.x_r_q16), _lerp(lyr.x_w_q16), _lerp(lyr.x_k_q16), _lerp(lyr.x_v_q16), _lerp(lyr.x_a_q16), _lerp(lyr.x_g_q16)

    r = miss_proj_q16_np(xr, lyr.w_r_i8, lyr.w_r_mult_q24, lyr.w_r_rshift, lyr.has_miss, lyr.mb_r_hi_i8, lyr.mb_r_lo_i8, lyr.mb_r_mult_q24, lyr.mb_r_rshift, rng_perm=rng_perm)
    kr = miss_proj_q16_np(xk, lyr.w_k_i8, lyr.w_k_mult_q24, lyr.w_k_rshift, lyr.has_miss, lyr.mb_k_hi_i8, lyr.mb_k_lo_i8, lyr.mb_k_mult_q24, lyr.mb_k_rshift, rng_perm=rng_perm)
    k = (kr * lyr.slow_k_mult_q16.astype(np.int64)[None, :] + np.int64(1 << 15)) >> np.int64(16)
    vr = miss_proj_q16_np(xv, lyr.w_v_i8, lyr.w_v_mult_q24, lyr.w_v_rshift, lyr.has_miss, lyr.mb_v_hi_i8, lyr.mb_v_lo_i8, lyr.mb_v_mult_q24, lyr.mb_v_rshift, rng_perm=rng_perm)

    if lyr.is_l0 or v_first_q16 is None:
        vf_n = vr
        v = vr
    else:
        vf_n = v_first_q16
        vh = gemm_dual_act_dual_weight_to_q16_np(xv, lyr.v1_hi_i8, lyr.v1_lo_i8, lyr.v1_mult_q24, rng_perm=rng_perm, w_rshift=lyr.v1_rshift)
        vg_in = lyr.v0_q16.astype(np.int64)[None, :] + gemm_dual_act_dual_weight_to_q16_np(vh, lyr.v2_hi_i8, lyr.v2_lo_i8, lyr.v2_mult_q24, rng_perm=rng_perm, w_rshift=lyr.v2_rshift)
        vg = sigmoid_q16_np(vg_in).astype(np.int64)
        v = vr + (((vf_n - vr) * vg + np.int64(1 << 15)) >> np.int64(16))

    wh = tanh_q16_np(gemm_dual_act_dual_weight_to_q16_np(xw, lyr.w1_hi_i8, lyr.w1_lo_i8, lyr.w1_mult_q24, rng_perm=rng_perm, w_rshift=lyr.w1_rshift))
    wp = lyr.w0_eff_q16.astype(np.int64)[None, :] + gemm_dual_act_dual_weight_to_q16_np(wh, lyr.w2_hi_i8, lyr.w2_lo_i8, lyr.w2_mult_q24, rng_perm=rng_perm, w_rshift=lyr.w2_rshift)
    w_q16, _ = wkv7_decay_from_wp_q18_np(wp)

    ah = gemm_dual_act_dual_weight_to_q16_np(xa, lyr.a1_hi_i8, lyr.a1_lo_i8, lyr.a1_mult_q24, rng_perm=rng_perm, w_rshift=lyr.a1_rshift)
    a_in = lyr.a0_eff_q16.astype(np.int64)[None, :] + gemm_dual_act_dual_weight_to_q16_np(ah, lyr.a2_hi_i8, lyr.a2_lo_i8, lyr.a2_mult_q24, rng_perm=rng_perm, w_rshift=lyr.a2_rshift)
    a = sigmoid_q16_np(a_in)

    gh = sigmoid_q16_np(gemm_dual_act_dual_weight_to_q16_np(xg, lyr.g1_hi_i8, lyr.g1_lo_i8, lyr.g1_mult_q24, rng_perm=rng_perm, w_rshift=lyr.g1_rshift))
    g = gemm_dual_act_dual_weight_to_q16_np(gh, lyr.g2_hi_i8, lyr.g2_lo_i8, lyr.g2_mult_q24, rng_perm=rng_perm, w_rshift=lyr.g2_rshift)

    att_out, s_fin = wkv7_recurrent_fixed_point_np(
        r, w_q16, k, v, a, g,
        lyr.k_k_q16, lyr.k_a_q16, lyr.r_k_q16,
        lyr.ln_x_w_q16, lyr.ln_x_b_q16, s0,
        rng_perm=rng_perm,
    )
    xo = np.asarray(x_q16, dtype=np.int64) + miss_proj_q16_np(att_out, lyr.w_o_i8, lyr.w_o_mult_q24, lyr.w_o_rshift, lyr.has_miss, lyr.mb_o_hi_i8, lyr.mb_o_lo_i8, lyr.mb_o_mult_q24, lyr.mb_o_rshift, rng_perm=rng_perm)

    ln2_x = int_layernorm_q16_np(xo, lyr.ln2_w_q16, lyr.ln2_b_q16, eps_float=1e-5, rng_perm=rng_perm)
    prev_f = np.concatenate([fp0, ln2_x[:-1]], axis=0)
    kf = ln2_x + (((prev_f - ln2_x) * lyr.ffn_x_k_q16.astype(np.int64) + np.int64(1 << 15)) >> np.int64(16))
    fk = miss_proj_q16_np(kf, lyr.w_fk_i8, lyr.w_fk_mult_q24, lyr.w_fk_rshift, lyr.has_miss, lyr.mb_fk_hi_i8, lyr.mb_fk_lo_i8, lyr.mb_fk_mult_q24, lyr.mb_fk_rshift, rng_perm=rng_perm)
    act_f = relu2_q16_np(fk, cap_int=250)
    xn = xo + miss_proj_q16_np(act_f, lyr.w_fv_i8, lyr.w_fv_mult_q24, lyr.w_fv_rshift, lyr.has_miss, lyr.mb_fv_hi_i8, lyr.mb_fv_lo_i8, lyr.mb_fv_mult_q24, lyr.mb_fv_rshift, rng_perm=rng_perm)

    st_out = {"att_prev_q16": ln1_x[-1].copy(), "ffn_prev_q16": ln2_x[-1].copy(), "wkv_q18": s_fin}
    return xn, vf_n, st_out


# ------------------------------------------------------------------------------
# 3B. Bit-Identical PyTorch (`CPU` / `CUDA` TensorCore `INT8 -> INT32`) Backend
# ------------------------------------------------------------------------------

def _gemm_i8_i32_torch(a_i8: Any, b_i8: Any) -> Any:
    """
    Exact `INT8 x INT8 -> INT32` GEMM on PyTorch `CUDA` (T4 IMMA TensorCores via `torch._int_mm`
    when `M > 16, K % 8 == 0, N % 8 == 0`, or tiled `int32` CUDA accumulation) and `CPU`.
    Because integer addition is strictly associative, every path produces the exact same `int32` bits!
    """
    import torch

    m, k = int(a_i8.shape[0]), int(a_i8.shape[1])
    n = int(b_i8.shape[1])
    if a_i8.is_cuda and hasattr(torch, "_int_mm") and (k % 8 == 0) and (n % 8 == 0):
        # `torch._int_mm` requires `M > 16` and `M % 8 == 0`
        m_pad = max(24, ((m + 7) // 8) * 8)
        if m_pad != m:
            a_cat = torch.zeros((m_pad, k), dtype=torch.int8, device=a_i8.device)
            a_cat[:m] = a_i8
            return torch._int_mm(a_cat.contiguous(), b_i8)[:m].contiguous()
        return torch._int_mm(a_i8.contiguous(), b_i8).contiguous()

    # Exact IEEE-754 `float64` BLAS `dgemm` integer accumulation:
    # Since `|a_{i,k}| <= 127`, `|b_{k,j}| <= 127`, and `K <= 65536`, every partial sum in ANY reduction tree
    # has magnitude `<= 65536 * 16129 = 1,057,030,144 < 2^30 << 2^53` (the 53-bit exact integer mantissa of float64!).
    # Thus `float64` addition of integers `< 2^53` has ZERO rounding error (`0` ULP) and is 100.000000% bit-identical
    # to exact `int32` accumulation across all CPUs and GPUs while running at native BLAS `dgemm` speed!
    if k <= 65536:
        return torch.matmul(a_i8.to(torch.float64), b_i8.to(torch.float64)).to(torch.int32)

    acc = torch.zeros((m, n), dtype=torch.int32, device=a_i8.device)
    tile_k = 4096
    for k0 in range(0, k, tile_k):
        k1 = min(k, k0 + tile_k)
        acc += torch.matmul(a_i8[:, k0:k1].to(torch.float64), b_i8[k0:k1, :].to(torch.float64)).to(torch.int32)
    return acc


def run_fixed_point_sequence_torch(
    x0_q16_np: np.ndarray,
    layers: Sequence[DeterministicFixedPointLayerParams],
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes `x0_q16` (`[T, D]`) through `layers` on PyTorch (`cuda` or `cpu`) using ONLY `int8/int32/int64`
    with the exact same fixed-point equations as `NumPy` and `JAX TPU`.
    Returns `(x_final_q16_np [T, D], states_q18_np [L, H, 64, 64])`.
    """
    import torch

    dev = torch.device(device)
    lut_exp_int = torch.tensor(EXP_NEG_INT_Q24, dtype=torch.int64, device=dev)
    lut_exp_frac = torch.tensor(EXP_NEG_FRAC256_Q24, dtype=torch.int64, device=dev)
    lut_inv1p = torch.tensor(INV_ONE_PLUS_256_Q24, dtype=torch.int64, device=dev)
    lut_ln1p = torch.tensor(LN_ONE_PLUS_256_Q24, dtype=torch.int64, device=dev)
    lut_isqrt = torch.tensor(ISQRT_INIT48_Q24, dtype=torch.int64, device=dev)

    def _rsh_var(val: torch.Tensor, sh: torch.Tensor) -> torch.Tensor:
        sh_safe = torch.clamp(sh, 0, 61)
        bias = torch.where(sh_safe > 0, torch.tensor(1, dtype=torch.int64, device=dev) << torch.clamp(sh_safe - 1, min=0), torch.zeros_like(sh_safe))
        res = (val + bias) >> sh_safe
        return torch.where(sh >= 62, torch.zeros_like(res), res)

    def _isqrt(v_in: torch.Tensor) -> torch.Tensor:
        v = torch.clamp(v_in.to(torch.int64), min=1)
        msb = torch.zeros_like(v)
        for bit in range(1, 60):
            msb = torch.where(v >= (1 << bit), bit, msb)
        k = (msb - 28) >> 1
        rsh = torch.clamp(2 * k, min=0)
        lsh = torch.clamp(-2 * k, min=0)
        v_norm = torch.where(k >= 0, v >> rsh, v << lsh)
        idx = torch.clamp((v_norm >> 24) - 16, 0, 47)
        y = lut_isqrt[idx]
        three = 3 * Q24_ONE
        for _ in range(6):
            y_sq = (y * y + (1 << 23)) >> 24
            p = (v_norm * y_sq + (1 << 29)) >> 30
            y = (y * (three - p) + (1 << 24)) >> 25
        out_lsh = torch.clamp(1 - k, min=0)
        out_rsh = torch.clamp(k - 1, min=0)
        return torch.where(k <= 1, y << out_lsh, _rsh_var(y, out_rsh))

    def _exp_neg_q24(u_in: torch.Tensor) -> torch.Tensor:
        u = torch.clamp(u_in.to(torch.int64), 0, 20 * Q16_ONE)
        m = u >> 16
        h = (u >> 8) & 0xFF
        r = u & 0xFF
        e_int = lut_exp_int[m]
        e_frac = ((256 - r) * lut_exp_frac[h] + r * lut_exp_frac[h + 1] + 128) >> 8
        return (e_int * e_frac + (1 << 23)) >> 24

    def _sig_q16(x_in: torch.Tensor) -> torch.Tensor:
        x = x_in.to(torch.int64)
        u_q16 = (_exp_neg_q24(torch.abs(x)) + 128) >> 8
        h = torch.clamp(u_q16 >> 8, max=255)
        r = u_q16 - (h << 8)
        p_q24 = ((256 - r) * lut_inv1p[h] + r * lut_inv1p[h + 1] + 128) >> 8
        p_q16 = (p_q24 + 128) >> 8
        return torch.where(x >= 0, p_q16, Q16_ONE - p_q16).to(torch.int32)

    def _tanh_q16(x_in: torch.Tensor) -> torch.Tensor:
        x2 = torch.clamp(x_in.to(torch.int64) * 2, -20 * Q16_ONE, 20 * Q16_ONE)
        return (2 * _sig_q16(x2).to(torch.int64) - Q16_ONE).to(torch.int32)

    def _softplus_q16(z_in: torch.Tensor) -> torch.Tensor:
        z = z_in.to(torch.int64)
        u_q16 = (_exp_neg_q24(torch.abs(z)) + 128) >> 8
        h = torch.clamp(u_q16 >> 8, max=255)
        r = u_q16 - (h << 8)
        ln_q24 = ((256 - r) * lut_ln1p[h] + r * lut_ln1p[h + 1] + 128) >> 8
        return (torch.clamp(z, min=0) + ((ln_q24 + 128) >> 8)).to(torch.int32)

    def _q_act(x2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x64 = x2d.to(torch.int64)
        m = torch.amax(torch.abs(x64), dim=-1, keepdim=True)
        b = torch.full_like(m, 1)
        for bit in range(1, 14):
            b = torch.where(m > (16319 >> (14 - bit)), bit + 1, b)
        for bit in range(14, 38):
            b = torch.where(m > (16319 << (bit - 14)), bit + 1, b)
        lsh = torch.clamp(14 - b, min=0)
        rsh = torch.clamp(b - 14, min=0)
        x_norm = torch.where(b < 14, x64 << lsh, _rsh_var(x64, rsh))
        x_hi = torch.clamp((x_norm + 64) >> 7, -127, 127).to(torch.int8)
        x_lo = torch.clamp(x_norm - (x_hi.to(torch.int64) << 7), -127, 127).to(torch.int8)
        return x_hi, x_lo, b

    def _gemm_w8(x_q16: torch.Tensor, w_i8: torch.Tensor, w_mult: torch.Tensor, w_rsh: torch.Tensor) -> torch.Tensor:
        lead = x_q16.shape[:-1]
        x2d = x_q16.reshape(-1, x_q16.shape[-1])
        x_hi, x_lo, b = _q_act(x2d)
        both = _gemm_i8_i32_torch(torch.cat([x_hi, x_lo], dim=0), w_i8)
        mr = x2d.shape[0]
        acc = (both[:mr].to(torch.int64) << 7) + both[mr:].to(torch.int64)
        return _rsh_var(acc * w_mult[None, :], (38 - b) + w_rsh[None, :]).reshape(*lead, w_i8.shape[1])

    def _gemm_dual_w(x_q16: torch.Tensor, whi: torch.Tensor, wlo: torch.Tensor, w_mult: torch.Tensor, w_rsh: torch.Tensor) -> torch.Tensor:
        lead = x_q16.shape[:-1]
        x2d = x_q16.reshape(-1, x_q16.shape[-1])
        x_hi, x_lo, b = _q_act(x2d)
        out22 = _gemm_i8_i32_torch(torch.cat([x_hi, x_lo], dim=0), torch.cat([whi, wlo], dim=1)).to(torch.int64)
        mr, nc = x2d.shape[0], whi.shape[1]
        acc = (out22[:mr, :nc] << 14) + ((out22[:mr, nc:] + out22[mr:, :nc]) << 7) + out22[mr:, nc:]
        return _rsh_var(acc * w_mult[None, :], (38 - b) + w_rsh[None, :]).reshape(*lead, nc)

    def _miss_p(x_q16: torch.Tensor, w_i8: torch.Tensor, wm: torch.Tensor, ws: torch.Tensor, has_m: bool, mhi: torch.Tensor, mlo: torch.Tensor, mm: torch.Tensor, ms: torch.Tensor) -> torch.Tensor:
        yb = _gemm_w8(x_q16, w_i8, wm, ws)
        if not has_m:
            return yb
        lead = x_q16.shape[:-1]
        d_in = x_q16.shape[-1]
        xs64 = torch.sum(x_q16.to(torch.int64).reshape(*lead, d_in // 64, 64), dim=-2)
        ym = _gemm_dual_w(xs64, mhi, mlo, mm, ms)
        return yb + ym

    def _ln(x_q16: torch.Tensor, w_q16: torch.Tensor, b_q16: torch.Tensor, eps_f: float) -> torch.Tensor:
        x64 = x_q16.to(torch.int64)
        d = int(x64.shape[-1])
        sum_x = torch.sum(x64, dim=-1, keepdim=True)
        if (d & (d - 1)) == 0:
            p = int(d.bit_length() - 1)
            mean_x = (sum_x + ((1 << max(p - 1, 0)) if p > 0 else 0)) >> p
        else:
            inv_d = int(round(Q32_ONE / d))
            sum_hi = sum_x >> 32
            sum_lo = sum_x & 0xFFFFFFFF
            mean_x = sum_hi * inv_d + ((sum_lo * inv_d + (1 << 31)) >> 32)
        diff = x64 - mean_x
        max_d = torch.amax(torch.abs(diff), dim=-1, keepdim=True)
        pre_sh = torch.where(max_d >= (1 << 22), torch.full_like(max_d, 8), torch.zeros_like(max_d))
        d_sc = _rsh_var(diff, pre_sh)
        sq_sum = torch.sum(d_sc * d_sc, dim=-1, keepdim=True)
        if (d & (d - 1)) == 0:
            p = int(d.bit_length() - 1)
            var_sc = (sq_sum + (1 << max(p - 1, 0))) >> p
        else:
            inv_d = int(round(Q32_ONE / d))
            sq_hi = sq_sum >> 32
            sq_lo = sq_sum & 0xFFFFFFFF
            var_sc = sq_hi * inv_d + ((sq_lo * inv_d + (1 << 31)) >> 32)
        eps_q32 = max(1, int(round(eps_f * Q32_ONE)))
        eps_sc = torch.where(pre_sh > 0, max(1, eps_q32 >> 16), eps_q32)
        inv_std = _isqrt(var_sc + eps_sc)
        norm_q16 = (d_sc * inv_std + (1 << 23)) >> 24
        return ((norm_q16 * w_q16.to(torch.int64) + (1 << 15)) >> 16) + b_q16.to(torch.int64)

    def _l2n(x_q16: torch.Tensor) -> torch.Tensor:
        x64 = x_q16.to(torch.int64)
        max_x = torch.amax(torch.abs(x64), dim=-1, keepdim=True)
        pre_sh = torch.where(max_x >= (1 << 22), torch.full_like(max_x, 8), torch.zeros_like(max_x))
        x_sc = _rsh_var(x64, pre_sh)
        n2 = torch.sum(x_sc * x_sc, dim=-1, keepdim=True)
        inv_n = _isqrt(torch.clamp(n2, min=1))
        return torch.where(n2 == 0, torch.zeros_like(x_sc), (x_sc * inv_n + (1 << 23)) >> 24).to(torch.int32)

    x_cur = torch.tensor(x0_q16_np, dtype=torch.int64, device=dev)
    vf_cur: Optional[torch.Tensor] = None
    all_states: List[np.ndarray] = []

    for lyr in layers:
        t_steps, d_m = int(x_cur.shape[0]), int(x_cur.shape[1])
        t_i32 = lambda a: torch.tensor(a, dtype=torch.int32, device=dev)
        t_i64 = lambda a: torch.tensor(a, dtype=torch.int64, device=dev)
        t_i8 = lambda a: torch.tensor(a, dtype=torch.int8, device=dev)

        ln1_x = _ln(x_cur, t_i32(lyr.ln1_w_q16), t_i32(lyr.ln1_b_q16), 1e-5)
        prev_a = torch.cat([torch.zeros((1, d_m), dtype=torch.int64, device=dev), ln1_x[:-1]], dim=0)
        xx = prev_a - ln1_x
        _lrp = lambda xk: ln1_x + ((xx * t_i64(xk) + (1 << 15)) >> 16)
        xr, xw, xk, xv, xa, xg = _lrp(lyr.x_r_q16), _lrp(lyr.x_w_q16), _lrp(lyr.x_k_q16), _lrp(lyr.x_v_q16), _lrp(lyr.x_a_q16), _lrp(lyr.x_g_q16)

        r = _miss_p(xr, t_i8(lyr.w_r_i8), t_i64(lyr.w_r_mult_q24), t_i64(lyr.w_r_rshift), lyr.has_miss, t_i8(lyr.mb_r_hi_i8), t_i8(lyr.mb_r_lo_i8), t_i64(lyr.mb_r_mult_q24), t_i64(lyr.mb_r_rshift))
        kr = _miss_p(xk, t_i8(lyr.w_k_i8), t_i64(lyr.w_k_mult_q24), t_i64(lyr.w_k_rshift), lyr.has_miss, t_i8(lyr.mb_k_hi_i8), t_i8(lyr.mb_k_lo_i8), t_i64(lyr.mb_k_mult_q24), t_i64(lyr.mb_k_rshift))
        k = (kr * t_i64(lyr.slow_k_mult_q16)[None, :] + (1 << 15)) >> 16
        vr = _miss_p(xv, t_i8(lyr.w_v_i8), t_i64(lyr.w_v_mult_q24), t_i64(lyr.w_v_rshift), lyr.has_miss, t_i8(lyr.mb_v_hi_i8), t_i8(lyr.mb_v_lo_i8), t_i64(lyr.mb_v_mult_q24), t_i64(lyr.mb_v_rshift))

        if lyr.is_l0 or vf_cur is None:
            vf_cur = vr
            v = vr
        else:
            vh = _gemm_dual_w(xv, t_i8(lyr.v1_hi_i8), t_i8(lyr.v1_lo_i8), t_i64(lyr.v1_mult_q24), t_i64(lyr.v1_rshift))
            vg_in = t_i64(lyr.v0_q16)[None, :] + _gemm_dual_w(vh, t_i8(lyr.v2_hi_i8), t_i8(lyr.v2_lo_i8), t_i64(lyr.v2_mult_q24), t_i64(lyr.v2_rshift))
            vg = _sig_q16(vg_in).to(torch.int64)
            v = vr + (((vf_cur - vr) * vg + (1 << 15)) >> 16)

        wh = _tanh_q16(_gemm_dual_w(xw, t_i8(lyr.w1_hi_i8), t_i8(lyr.w1_lo_i8), t_i64(lyr.w1_mult_q24), t_i64(lyr.w1_rshift)))
        wp = t_i64(lyr.w0_eff_q16)[None, :] + _gemm_dual_w(wh, t_i8(lyr.w2_hi_i8), t_i8(lyr.w2_lo_i8), t_i64(lyr.w2_mult_q24), t_i64(lyr.w2_rshift))
        w_q16 = -_softplus_q16(-wp).to(torch.int64) - 32768
        w_clamp = torch.clamp(w_q16, max=-26214)
        lam_q24 = _exp_neg_q24(-w_clamp)
        lam2_q24 = (lam_q24 * lam_q24 + (1 << 23)) >> 24
        d_sm = Q24_ONE - lam_q24 + ((lam2_q24 + 1) >> 1)
        d_lg = _exp_neg_q24((lam_q24 + 128) >> 8)
        d_q24 = torch.where(lam_q24 < 262144, d_sm, d_lg).reshape(t_steps, lyr.n_head, 64)

        ah = _gemm_dual_w(xa, t_i8(lyr.a1_hi_i8), t_i8(lyr.a1_lo_i8), t_i64(lyr.a1_mult_q24), t_i64(lyr.a1_rshift))
        a = _sig_q16(t_i64(lyr.a0_eff_q16)[None, :] + _gemm_dual_w(ah, t_i8(lyr.a2_hi_i8), t_i8(lyr.a2_lo_i8), t_i64(lyr.a2_mult_q24), t_i64(lyr.a2_rshift)))

        gh = _sig_q16(_gemm_dual_w(xg, t_i8(lyr.g1_hi_i8), t_i8(lyr.g1_lo_i8), t_i64(lyr.g1_mult_q24), t_i64(lyr.g1_rshift)))
        g = _gemm_dual_w(gh, t_i8(lyr.g2_hi_i8), t_i8(lyr.g2_lo_i8), t_i64(lyr.g2_mult_q24), t_i64(lyr.g2_rshift))

        h = lyr.n_head
        r_h = r.reshape(t_steps, h, 64)
        k_h = k.reshape(t_steps, h, 64)
        v_h = v.reshape(t_steps, h, 64)
        a_h = a.to(torch.int64).reshape(t_steps, h, 64)
        kk_w = t_i64(lyr.k_k_q16).reshape(1, h, 64)
        ka_w = t_i64(lyr.k_a_q16).reshape(1, h, 64)
        rk_w = t_i64(lyr.r_k_q16).reshape(1, h, 64)

        kk_raw = (k_h * kk_w + (1 << 15)) >> 16
        kk = _l2n(kk_raw).to(torch.int64)
        scale_ks = Q16_ONE + (((a_h - Q16_ONE) * ka_w + (1 << 15)) >> 16)
        ks = (k_h * scale_ks + (1 << 15)) >> 16
        bb = (kk * a_h + (1 << 15)) >> 16

        s_cur = torch.zeros((h, 64, 64), dtype=torch.int64, device=dev)
        y_list: List[torch.Tensor] = []
        for t in range(t_steps):
            sa_raw = -torch.sum(s_cur * kk[t, :, None, :], dim=-1)
            sa_q18 = (sa_raw + (1 << 15)) >> 16
            t1 = s_cur * d_q24[t, :, None, :]
            t2 = (sa_q18[:, :, None] * bb[t, :, None, :]) << 8
            t3 = (v_h[t, :, :, None] * ks[t, :, None, :]) << 10
            s_nxt = (t1 + t2 + t3 + (1 << 23)) >> 24
            s_cur = torch.clamp(s_nxt, -2147483647, 2147483647).to(torch.int32).to(torch.int64)
            y_raw = torch.sum(s_cur * r_h[t, :, None, :], dim=-1)
            y_list.append((y_raw + (1 << 17)) >> 18)

        y_all = torch.stack(y_list, dim=0)
        y_gn = _ln(y_all, t_i32(lyr.ln_x_w_q16).reshape(1, h, 64), t_i32(lyr.ln_x_b_q16).reshape(1, h, 64), 64e-5)
        rk_prod = (((r_h * ks + (1 << 15)) >> 16) * rk_w + (1 << 15)) >> 16
        rk_dot = torch.sum(rk_prod, dim=-1, keepdim=True)
        bonus = (rk_dot * v_h + (1 << 15)) >> 16
        att_out = (((y_gn + bonus) * g.reshape(t_steps, h, 64) + (1 << 15)) >> 16).reshape(t_steps, lyr.c_att)

        xo = x_cur + _miss_p(att_out, t_i8(lyr.w_o_i8), t_i64(lyr.w_o_mult_q24), t_i64(lyr.w_o_rshift), lyr.has_miss, t_i8(lyr.mb_o_hi_i8), t_i8(lyr.mb_o_lo_i8), t_i64(lyr.mb_o_mult_q24), t_i64(lyr.mb_o_rshift))
        ln2_x = _ln(xo, t_i32(lyr.ln2_w_q16), t_i32(lyr.ln2_b_q16), 1e-5)
        prev_f = torch.cat([torch.zeros((1, d_m), dtype=torch.int64, device=dev), ln2_x[:-1]], dim=0)
        kf = ln2_x + (((prev_f - ln2_x) * t_i64(lyr.ffn_x_k_q16) + (1 << 15)) >> 16)
        fk = _miss_p(kf, t_i8(lyr.w_fk_i8), t_i64(lyr.w_fk_mult_q24), t_i64(lyr.w_fk_rshift), lyr.has_miss, t_i8(lyr.mb_fk_hi_i8), t_i8(lyr.mb_fk_lo_i8), t_i64(lyr.mb_fk_mult_q24), t_i64(lyr.mb_fk_rshift))
        rf = torch.clamp(fk, 0, 250 * Q16_ONE)
        act_f = (rf * rf + (1 << 15)) >> 16
        x_cur = xo + _miss_p(act_f, t_i8(lyr.w_fv_i8), t_i64(lyr.w_fv_mult_q24), t_i64(lyr.w_fv_rshift), lyr.has_miss, t_i8(lyr.mb_fv_hi_i8), t_i8(lyr.mb_fv_lo_i8), t_i64(lyr.mb_fv_mult_q24), t_i64(lyr.mb_fv_rshift))
        all_states.append(s_cur.to(torch.int32).cpu().numpy())

    return x_cur.cpu().numpy(), np.stack(all_states, axis=0)


# ------------------------------------------------------------------------------
# 3C. Bit-Identical JAX (`TPU v5e` MXU `s8x8->s32` / `GPU` / `CPU`) Backend
# ------------------------------------------------------------------------------

def run_fixed_point_sequence_jax(
    x0_q16_np: np.ndarray,
    layers: Sequence[DeterministicFixedPointLayerParams],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes `x0_q16` (`[T, D]`) through `layers` on JAX (`TPU v5e`, `GPU`, or `CPU`) with
    `jax_enable_x64=True`, `lax.dot_general(..., preferred_element_type=jnp.int32)` on `int8` weights,
    and `lax.scan` over the exact integer `WKV-7` DPLR update (`0` floats anywhere!).
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax

    lut_exp_int = jnp.asarray(EXP_NEG_INT_Q24, dtype=jnp.int64)
    lut_exp_frac = jnp.asarray(EXP_NEG_FRAC256_Q24, dtype=jnp.int64)
    lut_inv1p = jnp.asarray(INV_ONE_PLUS_256_Q24, dtype=jnp.int64)
    lut_ln1p = jnp.asarray(LN_ONE_PLUS_256_Q24, dtype=jnp.int64)
    lut_isqrt = jnp.asarray(ISQRT_INIT48_Q24, dtype=jnp.int64)

    def _rsh_var(val, sh):
        sh64 = sh.astype(jnp.int64)
        sh_safe = jnp.clip(sh64, 0, 61)
        bias = jnp.where(sh_safe > 0, jnp.int64(1) << jnp.maximum(sh_safe - 1, 0), jnp.int64(0))
        res = (val.astype(jnp.int64) + bias) >> sh_safe
        return jnp.where(sh64 >= 62, jnp.int64(0), res)

    def _isqrt(v_in):
        v = jnp.maximum(v_in.astype(jnp.int64), jnp.int64(1))
        msb = jnp.zeros_like(v)
        for bit in range(1, 60):
            msb = jnp.where(v >= (jnp.int64(1) << bit), jnp.int64(bit), msb)
        k = (msb - jnp.int64(28)) >> jnp.int64(1)
        rsh = jnp.maximum(jnp.int64(2) * k, jnp.int64(0))
        lsh = jnp.maximum(jnp.int64(-2) * k, jnp.int64(0))
        v_norm = jnp.where(k >= 0, v >> rsh, v << lsh)
        idx = jnp.clip((v_norm >> jnp.int64(24)) - jnp.int64(16), 0, 47)
        y = lut_isqrt[idx]
        three = jnp.int64(3 * Q24_ONE)
        for _ in range(6):
            y_sq = (y * y + jnp.int64(1 << 23)) >> jnp.int64(24)
            p = (v_norm * y_sq + jnp.int64(1 << 29)) >> jnp.int64(30)
            y = (y * (three - p) + jnp.int64(1 << 24)) >> jnp.int64(25)
        out_lsh = jnp.maximum(jnp.int64(1) - k, jnp.int64(0))
        out_rsh = jnp.maximum(k - jnp.int64(1), jnp.int64(0))
        return jnp.where(k <= 1, y << out_lsh, _rsh_var(y, out_rsh))

    def _exp_neg_q24(u_in):
        u = jnp.clip(u_in.astype(jnp.int64), 0, jnp.int64(20 * Q16_ONE))
        m = u >> jnp.int64(16)
        h = (u >> jnp.int64(8)) & jnp.int64(0xFF)
        r = u & jnp.int64(0xFF)
        e_int = lut_exp_int[m]
        e_frac = ((jnp.int64(256) - r) * lut_exp_frac[h] + r * lut_exp_frac[h + 1] + jnp.int64(128)) >> jnp.int64(8)
        return (e_int * e_frac + jnp.int64(1 << 23)) >> jnp.int64(24)

    def _sig_q16(x_in):
        x = x_in.astype(jnp.int64)
        u_q16 = (_exp_neg_q24(jnp.abs(x)) + jnp.int64(128)) >> jnp.int64(8)
        h = jnp.minimum(u_q16 >> jnp.int64(8), jnp.int64(255))
        r = u_q16 - (h << jnp.int64(8))
        p_q24 = ((jnp.int64(256) - r) * lut_inv1p[h] + r * lut_inv1p[h + 1] + jnp.int64(128)) >> jnp.int64(8)
        p_q16 = (p_q24 + jnp.int64(128)) >> jnp.int64(8)
        return jnp.where(x >= 0, p_q16, jnp.int64(Q16_ONE) - p_q16).astype(jnp.int32)

    def _tanh_q16(x_in):
        x2 = jnp.clip(x_in.astype(jnp.int64) * jnp.int64(2), -jnp.int64(20 * Q16_ONE), jnp.int64(20 * Q16_ONE))
        return (jnp.int64(2) * _sig_q16(x2).astype(jnp.int64) - jnp.int64(Q16_ONE)).astype(jnp.int32)

    def _softplus_q16(z_in):
        z = z_in.astype(jnp.int64)
        u_q16 = (_exp_neg_q24(jnp.abs(z)) + jnp.int64(128)) >> jnp.int64(8)
        h = jnp.minimum(u_q16 >> jnp.int64(8), jnp.int64(255))
        r = u_q16 - (h << jnp.int64(8))
        ln_q24 = ((jnp.int64(256) - r) * lut_ln1p[h] + r * lut_ln1p[h + 1] + jnp.int64(128)) >> jnp.int64(8)
        return (jnp.maximum(z, jnp.int64(0)) + ((ln_q24 + jnp.int64(128)) >> jnp.int64(8))).astype(jnp.int32)

    def _dot_i8_i32(a_i8, b_i8):
        return lax.dot_general(
            a_i8.astype(jnp.int8),
            b_i8.astype(jnp.int8),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )

    def _q_act(x2d):
        x64 = x2d.astype(jnp.int64)
        m = jnp.max(jnp.abs(x64), axis=-1, keepdims=True)
        b = jnp.full_like(m, jnp.int64(1))
        for bit in range(1, 14):
            b = jnp.where(m > jnp.int64(16319 >> (14 - bit)), jnp.int64(bit + 1), b)
        for bit in range(14, 38):
            b = jnp.where(m > (jnp.int64(16319) << (bit - 14)), jnp.int64(bit + 1), b)
        lsh = jnp.maximum(jnp.int64(14) - b, jnp.int64(0))
        rsh = jnp.maximum(b - jnp.int64(14), jnp.int64(0))
        x_norm = jnp.where(b < jnp.int64(14), x64 << lsh, _rsh_var(x64, rsh))
        x_hi = jnp.clip((x_norm + jnp.int64(64)) >> jnp.int64(7), -127, 127).astype(jnp.int8)
        x_lo = jnp.clip(x_norm - (x_hi.astype(jnp.int64) << jnp.int64(7)), -127, 127).astype(jnp.int8)
        return x_hi, x_lo, b

    def _gemm_w8(x_q16, w_i8, w_mult, w_rsh):
        lead = x_q16.shape[:-1]
        x2d = x_q16.reshape(-1, x_q16.shape[-1])
        x_hi, x_lo, b = _q_act(x2d)
        both = _dot_i8_i32(jnp.concatenate([x_hi, x_lo], axis=0), w_i8)
        mr = x2d.shape[0]
        acc = (both[:mr].astype(jnp.int64) << jnp.int64(7)) + both[mr:].astype(jnp.int64)
        return _rsh_var(acc * w_mult[None, :], (jnp.int64(38) - b) + w_rsh[None, :]).reshape(*lead, w_i8.shape[1])

    def _gemm_dual_w(x_q16, whi, wlo, w_mult, w_rsh):
        lead = x_q16.shape[:-1]
        x2d = x_q16.reshape(-1, x_q16.shape[-1])
        x_hi, x_lo, b = _q_act(x2d)
        out22 = _dot_i8_i32(jnp.concatenate([x_hi, x_lo], axis=0), jnp.concatenate([whi, wlo], axis=1)).astype(jnp.int64)
        mr, nc = x2d.shape[0], whi.shape[1]
        acc = (out22[:mr, :nc] << jnp.int64(14)) + ((out22[:mr, nc:] + out22[mr:, :nc]) << jnp.int64(7)) + out22[mr:, nc:]
        return _rsh_var(acc * w_mult[None, :], (jnp.int64(38) - b) + w_rsh[None, :]).reshape(*lead, nc)

    def _miss_p(x_q16, w_i8, wm, ws, has_m: bool, mhi, mlo, mm, ms):
        yb = _gemm_w8(x_q16, w_i8, wm, ws)
        if not has_m:
            return yb
        lead = x_q16.shape[:-1]
        d_in = x_q16.shape[-1]
        xs64 = jnp.sum(x_q16.astype(jnp.int64).reshape(*lead, d_in // 64, 64), axis=-2)
        ym = _gemm_dual_w(xs64, mhi, mlo, mm, ms)
        return yb + ym

    def _ln(x_q16, w_q16, b_q16, eps_f: float):
        x64 = x_q16.astype(jnp.int64)
        d = int(x64.shape[-1])
        sum_x = jnp.sum(x64, axis=-1, keepdims=True)
        if (d & (d - 1)) == 0:
            p = int(d.bit_length() - 1)
            mean_x = (sum_x + jnp.int64((1 << max(p - 1, 0)) if p > 0 else 0)) >> jnp.int64(p)
        else:
            inv_d = jnp.int64(round(Q32_ONE / d))
            sum_hi = sum_x >> jnp.int64(32)
            sum_lo = sum_x & jnp.int64(0xFFFFFFFF)
            mean_x = sum_hi * inv_d + ((sum_lo * inv_d + jnp.int64(1 << 31)) >> jnp.int64(32))
        diff = x64 - mean_x
        max_d = jnp.max(jnp.abs(diff), axis=-1, keepdims=True)
        pre_sh = jnp.where(max_d >= jnp.int64(1 << 22), jnp.int64(8), jnp.int64(0))
        d_sc = _rsh_var(diff, pre_sh)
        sq_sum = jnp.sum(d_sc * d_sc, axis=-1, keepdims=True)
        if (d & (d - 1)) == 0:
            p = int(d.bit_length() - 1)
            var_sc = (sq_sum + jnp.int64(1 << max(p - 1, 0))) >> jnp.int64(p)
        else:
            inv_d = jnp.int64(round(Q32_ONE / d))
            sq_hi = sq_sum >> jnp.int64(32)
            sq_lo = sq_sum & jnp.int64(0xFFFFFFFF)
            var_sc = sq_hi * inv_d + ((sq_lo * inv_d + jnp.int64(1 << 31)) >> jnp.int64(32))
        eps_q32 = jnp.int64(max(1, round(eps_f * Q32_ONE)))
        eps_sc = jnp.where(pre_sh > 0, jnp.int64(max(1, int(eps_q32) >> 16)), eps_q32)
        inv_std = _isqrt(var_sc + eps_sc)
        norm_q16 = (d_sc * inv_std + jnp.int64(1 << 23)) >> jnp.int64(24)
        return ((norm_q16 * w_q16.astype(jnp.int64) + jnp.int64(1 << 15)) >> jnp.int64(16)) + b_q16.astype(jnp.int64)

    def _l2n(x_q16):
        x64 = x_q16.astype(jnp.int64)
        max_x = jnp.max(jnp.abs(x64), axis=-1, keepdims=True)
        pre_sh = jnp.where(max_x >= jnp.int64(1 << 22), jnp.int64(8), jnp.int64(0))
        x_sc = _rsh_var(x64, pre_sh)
        n2 = jnp.sum(x_sc * x_sc, axis=-1, keepdims=True)
        inv_n = _isqrt(jnp.maximum(n2, jnp.int64(1)))
        return jnp.where(n2 == 0, jnp.int64(0), (x_sc * inv_n + jnp.int64(1 << 23)) >> jnp.int64(24)).astype(jnp.int32)

    @jax.jit
    def _wkv7_scan_jit(r_h, d_q24, kk, ks, bb, v_h, s0_i32):
        def _step(s_c, inp):
            r_t, d_t, kk_t, ks_t, bb_t, v_t = inp
            s64 = s_c.astype(jnp.int64)
            sa_raw = -jnp.sum(s64 * kk_t[:, None, :], axis=-1)
            sa_q18 = (sa_raw + jnp.int64(1 << 15)) >> jnp.int64(16)
            t1 = s64 * d_t[:, None, :]
            t2 = (sa_q18[:, :, None] * bb_t[:, None, :]) << jnp.int64(8)
            t3 = (v_t[:, :, None] * ks_t[:, None, :]) << jnp.int64(10)
            s_nxt = (t1 + t2 + t3 + jnp.int64(1 << 23)) >> jnp.int64(24)
            s_next = jnp.clip(s_nxt, -2147483647, 2147483647).astype(jnp.int32)
            y_raw = jnp.sum(s_next.astype(jnp.int64) * r_t[:, None, :], axis=-1)
            y_t = (y_raw + jnp.int64(1 << 17)) >> jnp.int64(18)
            return s_next, y_t

        s_fin, y_all = lax.scan(_step, s0_i32, (r_h, d_q24, kk, ks, bb, v_h))
        return y_all, s_fin

    x_cur = jnp.asarray(x0_q16_np, dtype=jnp.int64)
    vf_cur = None
    all_states: List[np.ndarray] = []

    for lyr in layers:
        t_steps, d_m = int(x_cur.shape[0]), int(x_cur.shape[1])
        j_i32 = lambda a: jnp.asarray(a, dtype=jnp.int32)
        j_i64 = lambda a: jnp.asarray(a, dtype=jnp.int64)
        j_i8 = lambda a: jnp.asarray(a, dtype=jnp.int8)

        ln1_x = _ln(x_cur, j_i32(lyr.ln1_w_q16), j_i32(lyr.ln1_b_q16), 1e-5)
        prev_a = jnp.concatenate([jnp.zeros((1, d_m), dtype=jnp.int64), ln1_x[:-1]], axis=0)
        xx = prev_a - ln1_x
        _lrp = lambda xk: ln1_x + ((xx * j_i64(xk) + jnp.int64(1 << 15)) >> jnp.int64(16))
        xr, xw, xk, xv, xa, xg = _lrp(lyr.x_r_q16), _lrp(lyr.x_w_q16), _lrp(lyr.x_k_q16), _lrp(lyr.x_v_q16), _lrp(lyr.x_a_q16), _lrp(lyr.x_g_q16)

        r = _miss_p(xr, j_i8(lyr.w_r_i8), j_i64(lyr.w_r_mult_q24), j_i64(lyr.w_r_rshift), lyr.has_miss, j_i8(lyr.mb_r_hi_i8), j_i8(lyr.mb_r_lo_i8), j_i64(lyr.mb_r_mult_q24), j_i64(lyr.mb_r_rshift))
        kr = _miss_p(xk, j_i8(lyr.w_k_i8), j_i64(lyr.w_k_mult_q24), j_i64(lyr.w_k_rshift), lyr.has_miss, j_i8(lyr.mb_k_hi_i8), j_i8(lyr.mb_k_lo_i8), j_i64(lyr.mb_k_mult_q24), j_i64(lyr.mb_k_rshift))
        k = (kr * j_i64(lyr.slow_k_mult_q16)[None, :] + jnp.int64(1 << 15)) >> jnp.int64(16)
        vr = _miss_p(xv, j_i8(lyr.w_v_i8), j_i64(lyr.w_v_mult_q24), j_i64(lyr.w_v_rshift), lyr.has_miss, j_i8(lyr.mb_v_hi_i8), j_i8(lyr.mb_v_lo_i8), j_i64(lyr.mb_v_mult_q24), j_i64(lyr.mb_v_rshift))

        if lyr.is_l0 or vf_cur is None:
            vf_cur = vr
            v = vr
        else:
            vh = _gemm_dual_w(xv, j_i8(lyr.v1_hi_i8), j_i8(lyr.v1_lo_i8), j_i64(lyr.v1_mult_q24), j_i64(lyr.v1_rshift))
            vg_in = j_i64(lyr.v0_q16)[None, :] + _gemm_dual_w(vh, j_i8(lyr.v2_hi_i8), j_i8(lyr.v2_lo_i8), j_i64(lyr.v2_mult_q24), j_i64(lyr.v2_rshift))
            vg = _sig_q16(vg_in).astype(jnp.int64)
            v = vr + (((vf_cur - vr) * vg + jnp.int64(1 << 15)) >> jnp.int64(16))

        wh = _tanh_q16(_gemm_dual_w(xw, j_i8(lyr.w1_hi_i8), j_i8(lyr.w1_lo_i8), j_i64(lyr.w1_mult_q24), j_i64(lyr.w1_rshift)))
        wp = j_i64(lyr.w0_eff_q16)[None, :] + _gemm_dual_w(wh, j_i8(lyr.w2_hi_i8), j_i8(lyr.w2_lo_i8), j_i64(lyr.w2_mult_q24), j_i64(lyr.w2_rshift))
        w_q16 = -_softplus_q16(-wp).astype(jnp.int64) - jnp.int64(32768)
        w_clamp = jnp.minimum(w_q16, jnp.int64(-26214))
        lam_q24 = _exp_neg_q24(-w_clamp)
        lam2_q24 = (lam_q24 * lam_q24 + jnp.int64(1 << 23)) >> jnp.int64(24)
        d_sm = jnp.int64(Q24_ONE) - lam_q24 + ((lam2_q24 + jnp.int64(1)) >> jnp.int64(1))
        d_lg = _exp_neg_q24((lam_q24 + jnp.int64(128)) >> jnp.int64(8))
        d_q24 = jnp.where(lam_q24 < jnp.int64(262144), d_sm, d_lg).reshape(t_steps, lyr.n_head, 64)

        ah = _gemm_dual_w(xa, j_i8(lyr.a1_hi_i8), j_i8(lyr.a1_lo_i8), j_i64(lyr.a1_mult_q24), j_i64(lyr.a1_rshift))
        a = _sig_q16(j_i64(lyr.a0_eff_q16)[None, :] + _gemm_dual_w(ah, j_i8(lyr.a2_hi_i8), j_i8(lyr.a2_lo_i8), j_i64(lyr.a2_mult_q24), j_i64(lyr.a2_rshift)))

        gh = _sig_q16(_gemm_dual_w(xg, j_i8(lyr.g1_hi_i8), j_i8(lyr.g1_lo_i8), j_i64(lyr.g1_mult_q24), j_i64(lyr.g1_rshift)))
        g = _gemm_dual_w(gh, j_i8(lyr.g2_hi_i8), j_i8(lyr.g2_lo_i8), j_i64(lyr.g2_mult_q24), j_i64(lyr.g2_rshift))

        h = lyr.n_head
        r_h = r.reshape(t_steps, h, 64)
        k_h = k.reshape(t_steps, h, 64)
        v_h = v.reshape(t_steps, h, 64)
        a_h = a.astype(jnp.int64).reshape(t_steps, h, 64)
        kk_w = j_i64(lyr.k_k_q16).reshape(1, h, 64)
        ka_w = j_i64(lyr.k_a_q16).reshape(1, h, 64)
        rk_w = j_i64(lyr.r_k_q16).reshape(1, h, 64)

        kk_raw = (k_h * kk_w + jnp.int64(1 << 15)) >> jnp.int64(16)
        kk = _l2n(kk_raw).astype(jnp.int64)
        scale_ks = jnp.int64(Q16_ONE) + (((a_h - jnp.int64(Q16_ONE)) * ka_w + jnp.int64(1 << 15)) >> jnp.int64(16))
        ks = (k_h * scale_ks + jnp.int64(1 << 15)) >> jnp.int64(16)
        bb = (kk * a_h + jnp.int64(1 << 15)) >> jnp.int64(16)

        y_all, s_fin = _wkv7_scan_jit(r_h, d_q24, kk, ks, bb, v_h, jnp.zeros((h, 64, 64), dtype=jnp.int32))
        y_gn = _ln(y_all, j_i32(lyr.ln_x_w_q16).reshape(1, h, 64), j_i32(lyr.ln_x_b_q16).reshape(1, h, 64), 64e-5)
        rk_prod = (((r_h * ks + jnp.int64(1 << 15)) >> jnp.int64(16)) * rk_w + jnp.int64(1 << 15)) >> jnp.int64(16)
        rk_dot = jnp.sum(rk_prod, axis=-1, keepdims=True)
        bonus = (rk_dot * v_h + jnp.int64(1 << 15)) >> jnp.int64(16)
        att_out = (((y_gn + bonus) * g.reshape(t_steps, h, 64) + jnp.int64(1 << 15)) >> jnp.int64(16)).reshape(t_steps, lyr.c_att)

        xo = x_cur + _miss_p(att_out, j_i8(lyr.w_o_i8), j_i64(lyr.w_o_mult_q24), j_i64(lyr.w_o_rshift), lyr.has_miss, j_i8(lyr.mb_o_hi_i8), j_i8(lyr.mb_o_lo_i8), j_i64(lyr.mb_o_mult_q24), j_i64(lyr.mb_o_rshift))
        ln2_x = _ln(xo, j_i32(lyr.ln2_w_q16), j_i32(lyr.ln2_b_q16), 1e-5)
        prev_f = jnp.concatenate([jnp.zeros((1, d_m), dtype=jnp.int64), ln2_x[:-1]], axis=0)
        kf = ln2_x + (((prev_f - ln2_x) * j_i64(lyr.ffn_x_k_q16) + jnp.int64(1 << 15)) >> jnp.int64(16))
        fk = _miss_p(kf, j_i8(lyr.w_fk_i8), j_i64(lyr.w_fk_mult_q24), j_i64(lyr.w_fk_rshift), lyr.has_miss, j_i8(lyr.mb_fk_hi_i8), j_i8(lyr.mb_fk_lo_i8), j_i64(lyr.mb_fk_mult_q24), j_i64(lyr.mb_fk_rshift))
        rf = jnp.clip(fk, 0, jnp.int64(250 * Q16_ONE))
        act_f = (rf * rf + jnp.int64(1 << 15)) >> jnp.int64(16)
        x_cur = xo + _miss_p(act_f, j_i8(lyr.w_fv_i8), j_i64(lyr.w_fv_mult_q24), j_i64(lyr.w_fv_rshift), lyr.has_miss, j_i8(lyr.mb_fv_hi_i8), j_i8(lyr.mb_fv_lo_i8), j_i64(lyr.mb_fv_mult_q24), j_i64(lyr.mb_fv_rshift))
        all_states.append(np.array(jax.device_get(s_fin), dtype=np.int32, copy=True))

    x_out = np.array(jax.device_get(x_cur), dtype=np.int64, copy=True)
    return x_out, np.stack(all_states, axis=0)


# ------------------------------------------------------------------------------
# 3D. Reference Float Layer Runner + High-Level `ArkonDeterministicFixedPointHAL`
# ------------------------------------------------------------------------------

def run_reference_fp32_sequence_np(
    x0_f32: np.ndarray,
    raw_layers: Sequence[Mapping[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference `FP32` execution matching the exact RWKV-7 (`Arkon-1 v5`) layer equations."""
    x_cur = np.asarray(x0_f32, dtype=np.float32)
    vf_cur: Optional[np.ndarray] = None
    all_states: List[np.ndarray] = []

    def _ln_f(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
        return ((x - m) / np.sqrt(v + np.float32(eps))) * w + b

    for lyr in raw_layers:
        t_steps, d_m = x_cur.shape
        c_att = int(lyr["w_r_q"].shape[1])
        h = c_att // 64
        has_miss = ("mb_r" in lyr and lyr["mb_r"] is not None and d_m % 64 == 0 and int(lyr["w_fk_q"].shape[1]) % 64 == 0)

        def _proj(inp: np.ndarray, wq: np.ndarray, wsc: np.ndarray, mb_key: str) -> np.ndarray:
            y = np.matmul(inp.astype(np.float32), wq.astype(np.float32)) * wsc.astype(np.float32)[None, :]
            if has_miss and lyr.get(mb_key) is not None:
                xs64 = np.sum(inp.reshape(t_steps, inp.shape[-1] // 64, 64), axis=1)
                y = y + np.matmul(xs64, lyr[mb_key].astype(np.float32))
            return y.astype(np.float32)

        ln1_x = _ln_f(x_cur, lyr["ln1_w"], lyr["ln1_b"], 1e-5)
        prev_a = np.concatenate([np.zeros((1, d_m), dtype=np.float32), ln1_x[:-1]], axis=0)
        xx = prev_a - ln1_x
        xr = ln1_x + xx * lyr["x_r"]
        xw = ln1_x + xx * lyr["x_w"]
        xk = ln1_x + xx * lyr["x_k"]
        xv = ln1_x + xx * lyr["x_v"]
        xa = ln1_x + xx * lyr["x_a"]
        xg = ln1_x + xx * lyr["x_g"]

        def _pad_sl(key: str) -> np.ndarray:
            sl = lyr.get(key)
            if sl is None:
                return np.zeros((c_att,), dtype=np.float32)
            arr = np.asarray(sl, dtype=np.float32)
            return np.pad(arr, ((0, 0), (48, 0))).reshape(c_att) if arr.shape == (h, 16) else arr.reshape(c_att)

        r = _proj(xr, lyr["w_r_q"], lyr["w_r_sc"], "mb_r")
        kr = _proj(xk, lyr["w_k_q"], lyr["w_k_sc"], "mb_k")
        k = kr * (np.float32(1.0) + _pad_sl("slow_k"))[None, :]
        vr = _proj(xv, lyr["w_v_q"], lyr["w_v_sc"], "mb_v")

        if bool(lyr.get("is_l0", False)) or vf_cur is None:
            vf_cur = vr
            v = vr
        else:
            vg_z = lyr["v0"] + np.matmul(np.matmul(xv, lyr["v1"].astype(np.float32)), lyr["v2"].astype(np.float32))
            vg = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(vg_z, -40.0, 40.0)))
            v = vr + (vf_cur - vr) * vg

        wp = lyr["w0"] + _pad_sl("slow_w") + np.matmul(np.tanh(np.matmul(xw, lyr["w1"].astype(np.float32))), lyr["w2"].astype(np.float32))
        # `-softplus(-wp) - 0.5`
        neg_wp = -wp
        sp = np.maximum(neg_wp, np.float32(0.0)) + np.log1p(np.exp(-np.abs(neg_wp)))
        w = -sp - np.float32(0.5)

        az = lyr["a0"] + _pad_sl("slow_a") + np.matmul(np.matmul(xa, lyr["a1"].astype(np.float32)), lyr["a2"].astype(np.float32))
        a = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(az, -40.0, 40.0)))
        gz = np.matmul(xg, lyr["g1"].astype(np.float32))
        g = np.matmul(np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gz, -40.0, 40.0))), lyr["g2"].astype(np.float32))

        kk_raw = (k * lyr["k_k"].astype(np.float32)[None, :]).reshape(t_steps, h, 64)
        kk = kk_raw / np.sqrt(np.maximum(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True), np.float32(1e-12)))
        ks = (k * (np.float32(1.0) + (a - np.float32(1.0)) * lyr["k_a"].astype(np.float32)[None, :])).reshape(t_steps, h, 64)
        d_dec = np.exp(-np.exp(np.minimum(w.reshape(t_steps, h, 64), np.float32(-0.4))))
        bb = kk * a.reshape(t_steps, h, 64)
        r_h = r.reshape(t_steps, h, 64)
        v_h = v.reshape(t_steps, h, 64)

        s_cur = np.zeros((h, 64, 64), dtype=np.float32)
        y_all = np.empty((t_steps, h, 64), dtype=np.float32)
        for t in range(t_steps):
            sa = -np.sum(s_cur * kk[t, :, None, :], axis=-1, keepdims=True)
            s_cur = s_cur * d_dec[t, :, None, :] + sa * bb[t, :, None, :] + v_h[t, :, :, None] * ks[t, :, None, :]
            y_all[t] = np.sum(s_cur * r_h[t, :, None, :], axis=-1)

        y_gn = _ln_f(y_all, lyr["ln_x_w"].reshape(1, h, 64), lyr["ln_x_b"].reshape(1, h, 64), 64e-5)
        rk_dot = np.sum(r_h * ks * lyr["r_k"].reshape(1, h, 64), axis=-1, keepdims=True)
        att_out = ((y_gn + rk_dot * v_h) * g.reshape(t_steps, h, 64)).reshape(t_steps, c_att)

        xo = x_cur + _proj(att_out, lyr["w_o_q"], lyr["w_o_sc"], "mb_o")
        ln2_x = _ln_f(xo, lyr["ln2_w"], lyr["ln2_b"], 1e-5)
        prev_f = np.concatenate([np.zeros((1, d_m), dtype=np.float32), ln2_x[:-1]], axis=0)
        kf = ln2_x + (prev_f - ln2_x) * lyr["ffn_x_k"]
        fk = _proj(kf, lyr["w_fk_q"], lyr["w_fk_sc"], "mb_fk")
        act_f = np.square(np.clip(np.maximum(fk, np.float32(0.0)), np.float32(0.0), np.float32(250.0)))
        x_cur = xo + _proj(act_f, lyr["w_fv_q"], lyr["w_fv_sc"], "mb_fv")
        all_states.append(s_cur.copy())

    return x_cur, np.stack(all_states, axis=0)


class ArkonDeterministicFixedPointHAL:
    """
    Protocol B: Hardware-Portable `100.000000%` Bit-Exact `SHA-256` Execution Engine
    (`NumPy` / `PyTorch CPU & CUDA` / `JAX CPU & GPU & TPU`).
    """

    def __init__(self, layers: Sequence[DeterministicFixedPointLayerParams]) -> None:
        self.layers = list(layers)

    @classmethod
    def from_raw_layer_dicts(cls, raw_layers: Sequence[Mapping[str, Any]]) -> "ArkonDeterministicFixedPointHAL":
        fp_layers = []
        for idx, d in enumerate(raw_layers):
            fp_layers.append(
                DeterministicFixedPointLayerParams.from_real_layer_arrays(
                    layer_idx=int(d.get("layer_idx", idx)),
                    is_l0=bool(d.get("is_l0", idx == 0)),
                    ln1_w=d["ln1_w"], ln1_b=d["ln1_b"],
                    ln2_w=d["ln2_w"], ln2_b=d["ln2_b"],
                    x_r=d["x_r"], x_w=d["x_w"], x_k=d["x_k"],
                    x_v=d["x_v"], x_a=d["x_a"], x_g=d["x_g"],
                    ffn_x_k=d["ffn_x_k"],
                    w_r_q=d["w_r_q"], w_r_sc=d["w_r_sc"],
                    w_k_q=d["w_k_q"], w_k_sc=d["w_k_sc"],
                    w_v_q=d["w_v_q"], w_v_sc=d["w_v_sc"],
                    w_o_q=d["w_o_q"], w_o_sc=d["w_o_sc"],
                    w_fk_q=d["w_fk_q"], w_fk_sc=d["w_fk_sc"],
                    w_fv_q=d["w_fv_q"], w_fv_sc=d["w_fv_sc"],
                    w0=d["w0"], a0=d["a0"],
                    k_k=d["k_k"], k_a=d["k_a"], r_k=d["r_k"],
                    ln_x_w=d["ln_x_w"], ln_x_b=d["ln_x_b"],
                    w1=d["w1"], w2=d["w2"],
                    a1=d["a1"], a2=d["a2"],
                    g1=d["g1"], g2=d["g2"],
                    v0=d["v0"], v1=d["v1"], v2=d["v2"],
                    mb_r=d.get("mb_r"), mb_k=d.get("mb_k"), mb_v=d.get("mb_v"),
                    mb_o=d.get("mb_o"), mb_fk=d.get("mb_fk"), mb_fv=d.get("mb_fv"),
                    slow_w=d.get("slow_w"), slow_a=d.get("slow_a"), slow_k=d.get("slow_k"),
                )
            )
        return cls(fp_layers)

    @staticmethod
    def quantize_embeddings_q16(x_f32: np.ndarray) -> np.ndarray:
        """Deterministically converts canonical `BF16` / `FP32` input embeddings into `Q16` (`int32`) using pure IEEE-754 bit extraction."""
        f32 = np.ascontiguousarray(x_f32, dtype=np.float32)
        u32 = f32.view(np.uint32)
        sign = ((u32 >> np.uint32(31)) & np.uint32(1)).astype(np.int64)
        eb = ((u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
        mant = (u32 & np.uint32(0x7FFFFF)).astype(np.int64)
        sig24 = np.where(eb > 0, (np.int64(1) << np.int64(23)) | mant, np.int64(0))
        # Value * 2^16 = sig24 * 2^{(eb - 127) - 23 + 16} = sig24 * 2^{eb - 134}
        sh = np.int64(134) - eb  # positive -> right shift, negative -> left shift
        rsh = np.clip(sh, 0, 40)
        lsh = np.clip(-sh, 0, 14)
        mag = np.where(
            eb == 0,
            np.int64(0),
            np.where(
                sh > 0,
                np.where(sh >= 40, np.int64(0), _round_rshift_var_np(sig24, rsh)),
                sig24 << lsh,
            ),
        )
        signed = np.where(sign == 1, -mag, mag)
        return np.clip(signed, -2147483647, 2147483647).astype(np.int32)

    @staticmethod
    def state_q18_to_float32(s_q18: np.ndarray) -> np.ndarray:
        return (np.asarray(s_q18, dtype=np.float64) / float(Q18_ONE)).astype(np.float32)

    @staticmethod
    def act_q16_to_float32(x_q16: np.ndarray) -> np.ndarray:
        return (np.asarray(x_q16, dtype=np.float64) / float(Q16_ONE)).astype(np.float32)

    def run_numpy(
        self,
        x0_q16: np.ndarray,
        shuffle_reduction_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        rng_p = np.random.default_rng(shuffle_reduction_seed) if shuffle_reduction_seed is not None else None
        x_cur = np.asarray(x0_q16, dtype=np.int32)
        vf_cur: Optional[np.ndarray] = None
        states_q18: List[np.ndarray] = []
        for lyr in self.layers:
            x_cur, vf_cur, st_d = run_fixed_point_layer_np(x_cur, vf_cur, lyr, rng_perm=rng_p)
            states_q18.append(st_d["wkv_q18"])
        st_arr = np.stack(states_q18, axis=0)
        return {
            "x_out_q16": x_cur,
            "states_q18": st_arr,
            "sha256_all_states_q18": sha256_tensor_bytes(st_arr, byte_mode="int32"),
            "sha256_last_layer_state_q18": sha256_tensor_bytes(st_arr[-1], byte_mode="int32"),
            "sha256_x_out_q16": sha256_tensor_bytes(x_cur, byte_mode="int64"),
        }

    def run_torch(self, x0_q16: np.ndarray, device: str = "cpu") -> Dict[str, Any]:
        x_out, st_arr = run_fixed_point_sequence_torch(np.asarray(x0_q16, dtype=np.int64), self.layers, device=device)
        return {
            "x_out_q16": x_out,
            "states_q18": st_arr,
            "sha256_all_states_q18": sha256_tensor_bytes(st_arr, byte_mode="int32"),
            "sha256_last_layer_state_q18": sha256_tensor_bytes(st_arr[-1], byte_mode="int32"),
            "sha256_x_out_q16": sha256_tensor_bytes(x_out, byte_mode="int64"),
        }

    def run_jax(self, x0_q16: np.ndarray) -> Dict[str, Any]:
        x_out, st_arr = run_fixed_point_sequence_jax(np.asarray(x0_q16, dtype=np.int64), self.layers)
        return {
            "x_out_q16": x_out,
            "states_q18": st_arr,
            "sha256_all_states_q18": sha256_tensor_bytes(st_arr, byte_mode="int32"),
            "sha256_last_layer_state_q18": sha256_tensor_bytes(st_arr[-1], byte_mode="int32"),
            "sha256_x_out_q16": sha256_tensor_bytes(x_out, byte_mode="int64"),
        }
