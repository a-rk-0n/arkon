#!/usr/bin/env python3
r"""
`arkon_ternary_158bit_woodbury.py` — Wave 13, Stand 13.3 (`13.3a` Post-Training Zero-Base-Training Verification):
  **«Тернарный ствол `1.58-bit BitNet {-1, 0, +1}` + целочисленный `Q14.18` без умножений
    (`0` операций `MUL` в базовом GEMM — только `+x / -x` + двойной `Zero-Skip`:
     нули `ReLU²` × нули тернарных весов, сжатие `7.2B` с `14.4 ГБ` до `~1.45 ГБ`)
    + аналитическое дотягивание точности замкнутым Вудбери `.arkplug` БЕЗ градиентного переобучения базы»**.

Mathematical & Hardware Architecture:
  1. **Exact Global-Optimum Minimum-MSE Blockwise `1.58-Bit` Ternarizer (`G in {64, 128}`, `ARKTRN01`)**:
     - Partitions $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ into input dot-product blocks $w \in \mathbb{R}^G$.
     - Solves $\tau^* = \arg\min_{\tau \ge 0} \|w - \alpha^*(\tau)\operatorname{round}_\tau(w)\|_2^2$ **analytically in closed form**
       via sorted prefix cumulative sums $k^* = \arg\max_{1 \le k \le G} (\sum_{m=1}^k |w|_{(m)})^2 / k$ (`0` iterative grid search,
       guaranteed global MSE optimum over $\tau \in [0, \infty)$!).
     - Encodes block scales $\alpha_g \ge 0$ into integer fixed-point `(mult_q24, rshift)` ($\alpha_g \approx \text{mult\_q24}_g \cdot 2^{-\text{rshift}_g}$,
       relative error $< 6 \times 10^{-8}$) and packs trits $t \in \{-1, 0, +1\}$ losslessly at **`5` trits per byte (`1.600 bits/weight`,
       $3^5 = 243 \le 255$)** inside `64-byte` aligned `ARKTRN01` containers (`~1.39 GiB` / `1.49 GB` for all `6.44B` trunk weights of `7.2B`).
  2. **Multiplier-Free Integer `Q14.18` Add-Only GEMV + Dual `ReLU² × Ternary-0` Zero-Skip (`Portable ISO C11`)**:
     - Inner dot product over `G = 64` weights uses **ZERO integer multiplications (`0` `MUL`)** — purely conditional
       `INT32` `acc += x_q[u]` / `acc -= x_q[u]` over the 64-bit hardware intersection `eff_pos = pos_mask & act_mask` and
       `eff_neg = neg_mask & act_mask` (`__builtin_ctzll` + `blsr`).
     - Combines `ReLU²` activation sparsity (`~91%` zeros) with Ternary-`0` weight sparsity (`~45%` zeros) to skip **`~95%`** of
       all `D_in × D_out` operations with **`0` bit difference (`SHA-256` bit-identity)** vs dense ternary scan.
     - Verified via `objdump -d` on Linux `x86_64` (`gcc -O3 -std=c11`) to contain **`0` floating-point instructions** and
       **`0` inner-loop `imul` instructions**.
  3. **Closed-Form Layer-Streaming Sherman-Morrison-Woodbury Quantization-Error Restorer (`.arkplug`, `r in {16, 64}`)**:
     - `0` `AdamW`, `0` `backprop`: extracts top-$r$ Ledoit-Wolf activation-weighted error subspace $A_r \in \mathbb{R}^{D_{\text{in}} \times r}$
       ($A_r^\top A_r = I_r$) and solves closed-form ridge Woodbury Cholesky
       $B_r = ((1-\gamma)\frac{1}{N} Z^\top Z + \gamma A_r^\top D_x A_r + \lambda I_r)^{-1} ((1-\gamma)\frac{1}{N} Z^\top (Y_{\text{bf16}} - Y_{\text{tern}}) + \gamma A_r^\top D_x \Delta W)$.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ARKTRN_MAGIC = b"ARKTRN01"
ARKTRN_VERSION = 1
ARKTRN_ALIGNMENT = 64
ARKTRN_HEADER_BYTES = 64
# <8s (magic) H (ver) H (scale_mode: 1=u16_q11_s5, 2=u32_q24_u8) I (group_size) I (d_in) I (d_out)
#  Q (n_trits) Q (trit_off) Q (scale_off) Q (checksum64) 8s (tag)
ARKTRN_HEADER_STRUCT = struct.Struct("<8sHHIIIQQQQ8s")
assert ARKTRN_HEADER_STRUCT.size == ARKTRN_HEADER_BYTES

ARKTRN_SCALE_U16_COMPACT = 1
ARKTRN_SCALE_U32_Q24 = 2

ARKWDB_MAGIC = b"ARKWDB01"
Q14_18_FRAC_BITS = 18
Q14_18_SCALE = 1 << Q14_18_FRAC_BITS  # 262,144
# Guarantees `64 * MAX_BLOCK64_ABS_XQ = 2,147,483,584 <= 2,147,483,647 = INT32_MAX` (0 INT32 overflow ever!)
MAX_BLOCK64_ABS_XQ = (1 << 25) - 1  # 33,554,431 (~128.0 in Q14.18 before lossless dynamic preshift `s_in`)


def align64(offset: int) -> int:
    """Rounds `offset` up to the next `64-byte` cache-line / SIMD boundary."""
    return (int(offset) + (ARKTRN_ALIGNMENT - 1)) & ~(ARKTRN_ALIGNMENT - 1)


def _build_trit_unpack_lut_243x5() -> np.ndarray:
    """Precomputes the `256 x 5` `int8` lookup table decoding `b = sum_{k=0}^4 (t_k + 1) * 3^k` into `t_k in {-1, 0, +1}`."""
    lut = np.zeros((256, 5), dtype=np.int8)
    vals = np.arange(243, dtype=np.int32)
    rem = vals.copy()
    for k in range(5):
        lut[:243, k] = ((rem % 3) - 1).astype(np.int8)
        rem //= 3
    return lut


_TRIT_UNPACK_LUT_243X5 = _build_trit_unpack_lut_243x5()


def _checksum64(chunks: Sequence[bytes | memoryview]) -> int:
    crc = 0
    tot = 0
    for ch in chunks:
        crc = zlib.crc32(ch, crc) & 0xFFFFFFFF
        tot += len(ch)
    return ((tot & 0xFFFFFFFF) << 32) | crc


# ==============================================================================
# 1. `5-Trit-per-Byte` (`1.600 bits/weight`) & Dual `64-Bit` Bitmask Containers
# ==============================================================================


def pack_trits_5per_byte_np(trits: np.ndarray) -> np.ndarray:
    """
    Packs an arbitrary-shaped ternary array `trits in {-1, 0, +1}` losslessly at **`5` trits per `uint8` byte**
    (`3^5 = 243 <= 255`, exact `1.6000 bits/trit`). Tail `< 5` elements are padded with `0`-trits (`digit = 1`).
    """
    t = np.asarray(trits, dtype=np.int8)
    if t.size > 0 and (int(np.min(t)) < -1 or int(np.max(t)) > 1):
        raise ValueError(f"`trits` must lie strictly in {{-1, 0, +1}}, got range [{int(np.min(t))}, {int(np.max(t))}]")
    flat = t.reshape(-1)
    n = int(flat.size)
    rem = n % 5
    if rem != 0:
        flat = np.pad(flat, (0, 5 - rem), mode="constant", constant_values=0)
    u = (flat.reshape(-1, 5) + 1).astype(np.uint8)
    packed = (u[:, 0] + np.uint8(3) * u[:, 1] + np.uint8(9) * u[:, 2] + np.uint8(27) * u[:, 3] + np.uint8(81) * u[:, 4]).astype(np.uint8)
    return np.ascontiguousarray(packed)


def unpack_trits_5per_byte_np(packed_u8: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Unpacks a `5-trit-per-byte` `uint8` buffer back to `int8` `{-1, 0, +1}` of `shape` via `O(1)` L1 LUT."""
    p = np.asarray(packed_u8, dtype=np.uint8).reshape(-1)
    n_target = int(np.prod(shape, dtype=np.int64)) if len(shape) > 0 else 1
    need_bytes = (n_target + 4) // 5
    if p.size < need_bytes:
        raise ValueError(f"Packed buffer too short: got {p.size} B, need >= {need_bytes} B for shape={tuple(shape)}")
    if p.size > 0 and int(np.max(p[:need_bytes])) >= 243:
        raise ValueError(f"Invalid base-3 byte >= 243 encountered: max={int(np.max(p[:need_bytes]))}")
    out_flat = _TRIT_UNPACK_LUT_243X5[p[:need_bytes]].reshape(-1)[:n_target]
    return np.ascontiguousarray(out_flat.reshape(tuple(int(d) for d in shape)), dtype=np.int8)


def pack_trits_dual_bitmask64_np(trits_in_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Packs `[D_in, D_out]` (`D_in % 64 == 0`) ternary matrix into output-major 64-bit sign bitmasks:
      - `pos_masks`: `uint64 [D_out, D_in // 64]` (bit `u` == 1 iff `trits[b*64 + u, j] == +1`)
      - `neg_masks`: `uint64 [D_out, D_in // 64]` (bit `u` == 1 iff `trits[b*64 + u, j] == -1`)
    Total footprint = `2.00 bits/weight` in fast L2/DRAM execution format; `(pos_masks & neg_masks) == 0` identically.
    """
    t = np.asarray(trits_in_out, dtype=np.int8)
    if t.ndim != 2 or (t.shape[0] % 64) != 0:
        raise ValueError(f"Expected 2D `[D_in, D_out]` with `D_in % 64 == 0`, got {t.shape}")
    d_in, d_out = t.shape
    nb = d_in // 64
    # Transpose to `[D_out, NB, 8, 8]` so `np.packbits(..., bitorder='little')` packs `u = 0..63` into little-endian uint64!
    t_jbu = np.ascontiguousarray(t.T.reshape(d_out, nb, 64))
    pos_u8 = np.packbits((t_jbu == 1).astype(np.uint8), axis=-1, bitorder="little")
    neg_u8 = np.packbits((t_jbu == -1).astype(np.uint8), axis=-1, bitorder="little")
    pos_u64 = np.ascontiguousarray(pos_u8).view(np.uint64).reshape(d_out, nb)
    neg_u64 = np.ascontiguousarray(neg_u8).view(np.uint64).reshape(d_out, nb)
    return pos_u64, neg_u64


def unpack_trits_dual_bitmask64_np(pos_masks: np.ndarray, neg_masks: np.ndarray) -> np.ndarray:
    """Reconstructs `[D_in, D_out]` `int8` `{-1, 0, +1}` from `(pos_masks, neg_masks)` of shape `[D_out, D_in // 64]`."""
    pm = np.ascontiguousarray(pos_masks, dtype=np.uint64)
    nm = np.ascontiguousarray(neg_masks, dtype=np.uint64)
    if pm.shape != nm.shape or pm.ndim != 2:
        raise ValueError(f"Mismatched bitmask shapes: {pm.shape} vs {nm.shape}")
    if np.any((pm & nm) != np.uint64(0)):
        raise ValueError("Bitmask invariant violated: `(pos_masks & neg_masks) != 0`")
    d_out, nb = pm.shape
    pos_bits = np.unpackbits(pm.view(np.uint8), axis=-1, bitorder="little").reshape(d_out, nb * 64).astype(np.int8)
    neg_bits = np.unpackbits(nm.view(np.uint8), axis=-1, bitorder="little").reshape(d_out, nb * 64).astype(np.int8)
    return np.ascontiguousarray((pos_bits - neg_bits).T, dtype=np.int8)


# ==============================================================================
# 2. Fixed-Point `(mult_q24, rshift)` Block Scale Encoding (`0` Float in Runtime)
# ==============================================================================


def encode_scales_fixed_q24_np(scales_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encodes non-negative block scales `alpha >= 0` into integer `(mult_q24 [uint32], rshift [uint8])` such that:
        alpha_hat = mult_q24 * 2^(-rshift),   mult_q24 in {0} U [2^23, 2^24 - 1],   rshift in [1, 62].
    Achieves 24-bit mantissa accuracy (relative error `< 5.96e-8`).
    """
    sc = np.maximum(np.asarray(scales_f32, dtype=np.float64), 0.0)
    orig_shape = sc.shape
    flat = sc.reshape(-1)
    mant, exp2 = np.frexp(flat)  # flat == mant * 2^exp2, mant in [0.5, 1.0) for flat > 0
    mult = np.rint(mant * float(1 << 24)).astype(np.int64)
    rsh = (24 - exp2).astype(np.int64)

    # Handle rounding boundary `mult == 2^24`
    ovf = mult >= (1 << 24)
    if np.any(ovf):
        mult = np.where(ovf, mult >> 1, mult)
        rsh = np.where(ovf, rsh - 1, rsh)

    # Clamp extreme tiny/huge exponents safely into `[1, 62]`
    zero_m = (flat <= 0.0) | (rsh > 62)
    too_large = (~zero_m) & (rsh < 1)
    if np.any(too_large):
        shift_left = 1 - rsh
        mult = np.where(too_large, np.minimum(mult << np.clip(shift_left, 0, 7), (1 << 31) - 1), mult)
        rsh = np.where(too_large, 1, rsh)

    mult = np.where(zero_m, 0, mult)
    rsh = np.where(zero_m, 24, rsh)
    return (
        np.ascontiguousarray(mult.astype(np.uint32).reshape(orig_shape)),
        np.ascontiguousarray(rsh.astype(np.uint8).reshape(orig_shape)),
    )


def decode_scales_fixed_q24_np(mult_q24: np.ndarray, rshift: np.ndarray) -> np.ndarray:
    """Reconstructs `float32` block scales `mult_q24 * 2^(-rshift)`."""
    m = np.asarray(mult_q24, dtype=np.float64)
    r = np.asarray(rshift, dtype=np.int32)
    return np.ldexp(m, -r).astype(np.float32)


def pack_compact_scales_u16_np(mult_q24: np.ndarray, rshift: np.ndarray) -> np.ndarray:
    """
    Packs `(mult_q24, rshift)` into `16-bit` (`2 B/group` = `0.25 bits/weight` at `G=64`, `0.125 bits/weight` at `G=128`):
      - Top 10 bits (`bits 6..15`): rounded 10-bit mantissa `m10 in [512..1023]` (`mult_q24 >> 14`, `< 1e-3` rel error),
      - Bottom 6 bits (`bits 0..5`): exact `rshift in [1..62]` (covers `[2^-38 .. 2^+23]` weight scales without bias!).
    """
    m = np.asarray(mult_q24, dtype=np.uint32)
    r = np.asarray(rshift, dtype=np.int32)
    zero_m = (m == 0) | (r > 62)
    m10 = ((m + np.uint32(1 << 13)) >> np.uint32(14)).astype(np.int32)
    r_adj = r.copy()
    ov = m10 >= 1024
    m10 = np.where(ov, m10 >> 1, m10)
    r_adj = np.where(ov, r_adj - 1, r_adj)
    r_clamped = np.clip(r_adj, 1, 62)
    m10_clamped = np.clip(m10, 0, 1023)
    u16 = np.where(zero_m | (m10_clamped == 0), 0, (m10_clamped << 6) | r_clamped).astype(np.uint16)
    return np.ascontiguousarray(u16)


def unpack_compact_scales_u16_np(packed_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unpacks `uint16` compact fixed-point block scales directly back to `(mult_q24 [uint32], rshift [uint8])`."""
    u = np.asarray(packed_u16, dtype=np.uint32)
    m10 = (u >> np.uint32(6)) & np.uint32(0x3FF)
    code_r = (u & np.uint32(0x3F)).astype(np.int32)
    zero_m = (u == 0) | (m10 == 0)
    mult_q24 = np.where(zero_m, np.uint32(0), m10 << np.uint32(14)).astype(np.uint32)
    rshift = np.where(zero_m, 24, np.clip(code_r, 1, 62)).astype(np.uint8)
    return np.ascontiguousarray(mult_q24), np.ascontiguousarray(rshift)


# ==============================================================================
# 3. Ternary Quantizers: Global AbsMean, Block Naive `0.7*|W|`, & Exact Optimal MSE
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class TernaryBlockMatrix:
    """
    Blockwise `1.58-Bit` Ternary Linear Operator (`W_tern in {-1, 0, +1}^{D_in x D_out}`, `G in {64, 128}`):
      - `trits`: `int8 [D_in, D_out]` in `{-1, 0, +1}`,
      - `mult_q24`: `uint32 [D_out, D_in // G]` (output-major fixed-point mantissas),
      - `rshift`: `uint8 [D_out, D_in // G]` (output-major fixed-point right-shifts),
      - `thresholds_f32`: `float32 [D_in // G, D_out]` optimal cutoffs $\tau^*$,
      - `group_size`: `int` (`64` or `128`).
    """

    trits: np.ndarray
    mult_q24: np.ndarray
    rshift: np.ndarray
    thresholds_f32: np.ndarray
    group_size: int

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.trits.shape[0]), int(self.trits.shape[1])

    @property
    def n_weights(self) -> int:
        return int(self.trits.size)

    @property
    def n_groups(self) -> int:
        return int(self.mult_q24.size)

    @property
    def zero_sparsity_pct(self) -> float:
        if self.trits.size == 0:
            return 0.0
        return 100.0 * float(np.sum(self.trits == 0)) / float(self.trits.size)

    def scales_in_out_f32(self) -> np.ndarray:
        """Returns `[D_in // G, D_out]` `float32` decoded fixed-point scales."""
        return np.ascontiguousarray(decode_scales_fixed_q24_np(self.mult_q24, self.rshift).T)

    def dequantize_np(self) -> np.ndarray:
        """Reconstructs `[D_in, D_out]` `float32` matrix matching exact `(mult_q24, rshift)` block scales."""
        d_in, d_out = self.shape
        g_cnt = d_in // self.group_size
        sc = self.scales_in_out_f32()  # `[g_cnt, D_out]`
        tg = self.trits.reshape(g_cnt, self.group_size, d_out).astype(np.float32)
        return (tg * sc[:, None, :]).reshape(d_in, d_out)

    def physical_arktrn01_bytes(self, compact_u16_scales: bool = True) -> int:
        """Exact `64B`-aligned `ARKTRN01` file size on disk (`5` trits/byte + block scales)."""
        trit_b = (self.n_weights + 4) // 5
        off_sc = align64(ARKTRN_HEADER_BYTES + trit_b)
        sc_b = self.n_groups * (2 if compact_u16_scales else 5)
        return align64(off_sc + sc_b)

    def bits_per_weight(self, compact_u16_scales: bool = True) -> float:
        return 8.0 * float(self.physical_arktrn01_bytes(compact_u16_scales=compact_u16_scales)) / max(1.0, float(self.n_weights))


def quantize_ternary_naive_global_np(
    w_in_out: np.ndarray,
    group_size: int = 64,
) -> TernaryBlockMatrix:
    r"""
    Negative Control (`Arm 2`): Standard BitNet-style Naive Global-Scale PTQ `1.58-Bit`
    ($\gamma = \operatorname{mean}(|W|)$, $T = \operatorname{clip}(\operatorname{round}(W / \gamma), -1, +1)$, i.e. $\tau = 0.5\gamma$,
    with ONE single global scale across the entire matrix and `0` block scale adaptation).
    """
    f = np.asarray(w_in_out, dtype=np.float32)
    if f.ndim != 2 or (f.shape[0] % group_size) != 0:
        raise ValueError(f"Expected 2D `[D_in, D_out]` divisible by `group_size={group_size}`, got {f.shape}")
    d_in, d_out = f.shape
    g_cnt = d_in // group_size
    gamma = float(max(np.mean(np.abs(f, dtype=np.float64)), 1e-8))
    trits = np.clip(np.rint(f / gamma), -1.0, 1.0).astype(np.int8)
    # Least-squares optimal single scalar alpha given `trits` (or `gamma` if all zero)
    nz = int(np.sum(trits != 0))
    alpha_glob = float(np.sum(f * trits, dtype=np.float64) / nz) if nz > 0 else 0.0
    sc_grid = np.full((d_out, g_cnt), max(alpha_glob, 0.0), dtype=np.float32)
    m_q24, rsh = encode_scales_fixed_q24_np(sc_grid)
    taus = np.full((g_cnt, d_out), 0.5 * gamma, dtype=np.float32)
    return TernaryBlockMatrix(
        trits=np.ascontiguousarray(trits),
        mult_q24=m_q24,
        rshift=rsh,
        thresholds_f32=taus,
        group_size=int(group_size),
    )


def quantize_ternary_block_naive07_np(
    w_in_out: np.ndarray,
    group_size: int = 64,
    threshold_factor: float = 0.7,
) -> TernaryBlockMatrix:
    r"""
    Heuristic Blockwise Ternarizer (`tau_g = 0.7 * mean(|W_g|)`, Li et al. TWN heuristic) with optimal LS scale
    $\alpha_g = \operatorname{mean}_{|w_u| > \tau_g}(|w_u|)$ for direct unit-test comparison against exact optimal $\tau^*$.
    """
    f = np.asarray(w_in_out, dtype=np.float32)
    if f.ndim != 2 or (f.shape[0] % group_size) != 0:
        raise ValueError(f"Expected 2D `[D_in, D_out]` divisible by `group_size={group_size}`, got {f.shape}")
    d_in, d_out = f.shape
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    ab = np.abs(fg)
    tau = (float(threshold_factor) * np.mean(ab, axis=1)).astype(np.float32)  # `[g_cnt, D_out]`
    mask = ab > tau[:, None, :]
    trits_g = np.where(mask, np.where(fg >= 0.0, 1, -1), 0).astype(np.int8)
    nnz = np.sum(mask, axis=1).astype(np.float32)
    alpha = np.where(nnz > 0.0, np.sum(ab * mask, axis=1) / np.maximum(nnz, 1.0), 0.0).astype(np.float32)
    m_q24, rsh = encode_scales_fixed_q24_np(np.ascontiguousarray(alpha.T))
    return TernaryBlockMatrix(
        trits=np.ascontiguousarray(trits_g.reshape(d_in, d_out)),
        mult_q24=m_q24,
        rshift=rsh,
        thresholds_f32=tau,
        group_size=int(group_size),
    )


def quantize_ternary_optimal_mse_np(
    w_in_out: np.ndarray,
    group_size: int = 64,
    channel_power_1d: Optional[np.ndarray] = None,
) -> TernaryBlockMatrix:
    r"""
    Exact Closed-Form Global-Optimum Blockwise `1.58-Bit` Ternarizer (`G in {64, 128}`):
      Solves for every block $g$:
          $$\tau_g^* = \arg\min_{\tau \ge 0} \sum_{u=0}^{G-1} d_u \left(w_{g, u} - \alpha_g^*(\tau)\,\operatorname{round}_\tau(w_{g, u})\right)^2$$
      in exact $O(G \log G)$ vectorized form by sorting $|w_{g, u}|$ descending and maximizing
      $E_k = \left(\sum_{m=1}^k d_{(m)} |w|_{(m)}\right)^2 / \left(\sum_{m=1}^k d_{(m)}\right)$ over all tie-free prefix cutoffs!
    """
    f = np.asarray(w_in_out, dtype=np.float32)
    if f.ndim != 2 or (f.shape[0] % group_size) != 0:
        raise ValueError(f"Expected 2D `[D_in, D_out]` divisible by `group_size={group_size}`, got {f.shape}")
    if group_size not in (64, 128):
        raise ValueError(f"`group_size` must be in {{64, 128}}, got {group_size}")

    d_in, d_out = f.shape
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    ab = np.abs(fg)

    order = np.argsort(-ab, axis=1)  # `[g_cnt, G, D_out]` descending
    ab_s = np.take_along_axis(ab, order, axis=1)
    nxt_s = np.concatenate([ab_s[:, 1:, :], np.full((g_cnt, 1, d_out), -1.0, dtype=np.float32)], axis=1)
    # Tie-free mask: cutoff after index `k` is realizable by `|w| > tau` iff `ab_s[k] > max(nxt_s[k], 0)`
    valid_cut = (ab_s > 0.0) & (ab_s > nxt_s)

    if channel_power_1d is None:
        cs_num = np.cumsum(ab_s, axis=1, dtype=np.float64)
        cs_den = np.arange(1, group_size + 1, dtype=np.float64)[None, :, None]
    else:
        dx = np.maximum(np.asarray(channel_power_1d, dtype=np.float32).reshape(g_cnt, group_size, 1), 1e-8)
        dx_b = np.broadcast_to(dx, ab.shape)
        dx_s = np.take_along_axis(dx_b, order, axis=1).astype(np.float64)
        cs_num = np.cumsum(dx_s * ab_s.astype(np.float64), axis=1)
        cs_den = np.maximum(np.cumsum(dx_s, axis=1), 1e-18)

    explained = np.where(valid_cut, (cs_num * cs_num) / cs_den, -1.0)
    best_idx = np.argmax(explained, axis=1, keepdims=True)  # `[g_cnt, 1, D_out]`
    best_exp = np.take_along_axis(explained, best_idx, axis=1)[:, 0, :]

    hi_v = np.take_along_axis(ab_s, best_idx, axis=1)[:, 0, :]
    lo_v = np.maximum(np.take_along_axis(nxt_s, best_idx, axis=1)[:, 0, :], 0.0)
    # Midpoint threshold strictly separates top-(k*) magnitudes from remaining magnitudes
    tau = np.where(best_exp > 0.0, np.where(lo_v > 0.0, 0.5 * (hi_v + lo_v), 0.0), 1.0).astype(np.float32)

    if channel_power_1d is None:
        alpha = np.where(
            best_exp > 0.0,
            np.take_along_axis(cs_num, best_idx, axis=1)[:, 0, :] / (best_idx[:, 0, :].astype(np.float64) + 1.0),
            0.0,
        ).astype(np.float32)
    else:
        alpha = np.where(
            best_exp > 0.0,
            np.take_along_axis(cs_num, best_idx, axis=1)[:, 0, :] / np.take_along_axis(cs_den, best_idx, axis=1)[:, 0, :],
            0.0,
        ).astype(np.float32)

    active = (ab > tau[:, None, :]) & (best_exp[:, None, :] > 0.0)
    trits_g = np.where(active, np.where(fg >= 0.0, 1, -1), 0).astype(np.int8)
    m_q24, rsh = encode_scales_fixed_q24_np(np.ascontiguousarray(alpha.T))
    return TernaryBlockMatrix(
        trits=np.ascontiguousarray(trits_g.reshape(d_in, d_out)),
        mult_q24=m_q24,
        rshift=rsh,
        thresholds_f32=tau,
        group_size=int(group_size),
    )


# ==============================================================================
# 4. `ARKTRN01` `64-Byte` Aligned Binary Container Serialization
# ==============================================================================


def write_arktrn01_file(
    path: str | pathlib.Path,
    tmat: TernaryBlockMatrix,
    *,
    compact_u16_scales: bool = True,
    tag: str = "tern158b",
) -> int:
    """
    Writes a zero-`pickle`, `64-byte` aligned `ARKTRN01` physical container (`5-trit-per-byte = 1.60 bits/weight`
    + fixed-point block scales). Returns total bytes written.
    """
    d_in, d_out = tmat.shape
    packed_trits = pack_trits_5per_byte_np(tmat.trits)
    trit_off = ARKTRN_HEADER_BYTES
    scale_off = align64(trit_off + int(packed_trits.nbytes))
    pad1 = b"\x00" * (scale_off - (trit_off + int(packed_trits.nbytes)))

    if compact_u16_scales:
        scale_mode = ARKTRN_SCALE_U16_COMPACT
        sc_u16 = pack_compact_scales_u16_np(tmat.mult_q24, tmat.rshift)
        sc_bytes = sc_u16.tobytes()
    else:
        scale_mode = ARKTRN_SCALE_U32_Q24
        sc_bytes = np.ascontiguousarray(tmat.mult_q24, dtype="<u4").tobytes() + np.ascontiguousarray(tmat.rshift, dtype=np.uint8).tobytes()

    end_off = align64(scale_off + len(sc_bytes))
    pad2 = b"\x00" * (end_off - (scale_off + len(sc_bytes)))
    mv_trits = memoryview(packed_trits).cast("B")
    csum = _checksum64([mv_trits, pad1, sc_bytes, pad2])
    tag_b = tag.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
    hdr = ARKTRN_HEADER_STRUCT.pack(
        ARKTRN_MAGIC,
        ARKTRN_VERSION,
        int(scale_mode),
        int(tmat.group_size),
        int(d_in),
        int(d_out),
        int(tmat.n_weights),
        int(trit_off),
        int(scale_off),
        int(csum),
        tag_b,
    )
    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(hdr)
        f.write(mv_trits)
        if pad1:
            f.write(pad1)
        f.write(sc_bytes)
        if pad2:
            f.write(pad2)
    return int(end_off)


def read_arktrn01_file(path: str | pathlib.Path, *, verify_checksum: bool = True) -> TernaryBlockMatrix:
    """Reads and validates a `64-byte` aligned `ARKTRN01` container back into a `TernaryBlockMatrix`."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < ARKTRN_HEADER_BYTES:
        raise ValueError(f"Truncated ARKTRN01 header ({len(raw)} B)")
    magic, ver, sc_mode, grp_sz, d_in, d_out, n_trits, trit_off, sc_off, csum, _ = ARKTRN_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ARKTRN_MAGIC or ver != ARKTRN_VERSION:
        raise ValueError(f"Invalid ARKTRN01 magic={magic!r} ver={ver}")
    if (trit_off % ARKTRN_ALIGNMENT) != 0 or (sc_off % ARKTRN_ALIGNMENT) != 0:
        raise ValueError(f"Unaligned ARKTRN01 section offsets: trit={trit_off}, scale={sc_off}")
    if verify_checksum:
        got = _checksum64([memoryview(raw)[ARKTRN_HEADER_BYTES:]])
        if got != int(csum):
            raise ValueError(f"ARKTRN01 checksum mismatch: expected {csum:#x}, got {got:#x}")

    need_trit_b = (int(n_trits) + 4) // 5
    packed_u8 = np.frombuffer(raw, dtype=np.uint8, count=need_trit_b, offset=int(trit_off))
    trits = unpack_trits_5per_byte_np(packed_u8, (int(d_in), int(d_out)))
    nb = int(d_in) // int(grp_sz)
    n_grp = int(d_out) * nb

    if sc_mode == ARKTRN_SCALE_U16_COMPACT:
        u16 = np.frombuffer(raw, dtype="<u2", count=n_grp, offset=int(sc_off)).reshape(int(d_out), nb)
        m_q24, rsh = unpack_compact_scales_u16_np(u16)
    elif sc_mode == ARKTRN_SCALE_U32_Q24:
        m_q24 = np.frombuffer(raw, dtype="<u4", count=n_grp, offset=int(sc_off)).reshape(int(d_out), nb).copy()
        rsh = np.frombuffer(raw, dtype=np.uint8, count=n_grp, offset=int(sc_off) + 4 * n_grp).reshape(int(d_out), nb).copy()
    else:
        raise ValueError(f"Unsupported ARKTRN01 scale_mode={sc_mode}")

    return TernaryBlockMatrix(
        trits=trits,
        mult_q24=m_q24,
        rshift=rsh,
        thresholds_f32=np.zeros((nb, int(d_out)), dtype=np.float32),
        group_size=int(grp_sz),
    )


def estimate_rwkv7_7b2_arktrn01_footprint(
    *,
    group_size: int = 64,
    compact_u16_scales: bool = True,
    hybrid_timemix_int8: bool = False,
    woodbury_arkplug_bytes: int = 0,
) -> Dict[str, Any]:
    """
    Computes exact physical byte and `GiB` / `GB` sizes for `RWKV7-G1m-7.2B` (`C=4096, F=16384, L=32, V=65536`)
    across Full-Trunk `1.58-bit` (`Arm 3 / Arm 4`) and Hybrid `ChannelMix-FFN 1.58-bit + TimeMix INT8` (`Arm 5`).
    """
    c_dim, f_dim, n_lyr, vocab = 4096, 16384, 32, 65536
    p_tm = n_lyr * 4 * c_dim * c_dim         # 2,147,483,648
    p_ffn = n_lyr * 2 * c_dim * f_dim        # 4,294,967,296 (66.67% of trunk!)
    p_trunk = p_tm + p_ffn                   # 6,442,450,944
    p_gates = n_lyr * (2 * c_dim * 96 + 2 * c_dim * 96 + 2 * c_dim * 512) + (n_lyr - 1) * (2 * c_dim * 64)
    p_emb_head = 2 * vocab * c_dim
    p_vecs = n_lyr * (18 * c_dim) + 4 * c_dim
    p_total = p_trunk + p_gates + p_emb_head + p_vecs  # 7,182,499,840

    sc_b = 2 if compact_u16_scales else 5
    ffn_tern_bytes = (p_ffn // 5) + (p_ffn // group_size) * sc_b
    if hybrid_timemix_int8:
        tm_bytes = p_tm * 1 + n_lyr * 4 * c_dim * 4
    else:
        tm_bytes = (p_tm // 5) + (p_tm // group_size) * sc_b

    trunk_plus_plug_bytes = tm_bytes + ffn_tern_bytes + int(woodbury_arkplug_bytes)
    # Non-trunk peripheral weights: Q4_0 group-128 for emb/head + ternary/INT8 for small LoRA gates + FP16 vectors
    emb_head_q4_bytes = (p_emb_head // 2) + (p_emb_head // 128) * 2
    gates_bytes = (p_gates * 1) if hybrid_timemix_int8 else ((p_gates // 5) + (p_gates // group_size) * sc_b)
    full_pkg_bytes = trunk_plus_plug_bytes + emb_head_q4_bytes + gates_bytes + p_vecs * 2

    bf16_total_bytes = p_total * 2
    return {
        "total_model_params": int(p_total),
        "trunk_linear_params": int(p_trunk),
        "ffn_linear_params": int(p_ffn),
        "ffn_share_of_trunk_pct": round(100.0 * p_ffn / p_trunk, 2),
        "bf16_full_bytes": int(bf16_total_bytes),
        "bf16_full_gib": round(bf16_total_bytes / float(1024**3), 4),
        "bf16_full_gb": round(bf16_total_bytes / 1e9, 4),
        "trunk_plus_plug_bytes": int(trunk_plus_plug_bytes),
        "trunk_plus_plug_gib": round(trunk_plus_plug_bytes / float(1024**3), 4),
        "trunk_plus_plug_gb": round(trunk_plus_plug_bytes / 1e9, 4),
        "trunk_bits_per_weight": round(8.0 * (tm_bytes + ffn_tern_bytes) / float(p_trunk), 4),
        "full_package_bytes": int(full_pkg_bytes),
        "full_package_gib": round(full_pkg_bytes / float(1024**3), 4),
        "full_package_gb": round(full_pkg_bytes / 1e9, 4),
        "full_package_bits_per_param": round(8.0 * full_pkg_bytes / float(p_total), 4),
        "compression_ratio_vs_bf16_trunk": round((p_trunk * 2) / float(max(trunk_plus_plug_bytes, 1)), 2),
        "compression_ratio_vs_bf16_full": round(bf16_total_bytes / float(max(full_pkg_bytes, 1)), 2),
    }


# ==============================================================================
# 5. Multiplier-Free Integer `Q14.18` Add-Only GEMV & Portable ISO `C11` Kernel
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class TernaryGemvStats:
    d_in: int
    d_out: int
    total_mac_slots: int
    act_zero_count: int
    weight_zero_count: int
    executed_add_sub_ops: int
    active_scaled_blocks: int
    backend: str = "numpy_q14_18"

    @property
    def act_zero_sparsity_pct(self) -> float:
        return 100.0 * float(self.act_zero_count) / max(1.0, float(self.d_in))

    @property
    def weight_zero_sparsity_pct(self) -> float:
        return 100.0 * float(self.weight_zero_count) / max(1.0, float(self.total_mac_slots))

    @property
    def effective_skip_pct(self) -> float:
        return 100.0 * float(self.total_mac_slots - self.executed_add_sub_ops) / max(1.0, float(self.total_mac_slots))


def quantize_activation_q14_18_np(x_1d: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Quantizes `float32` activation vector `x_1d` (`[D_in]`) to integer `Q14.18` (`scale = 2^18 = 262,144`)
    with automatic power-of-two overflow headroom preshift `s_in >= 0`:
      - Whenever `max(|x_1d|) <= 127.9999`, `s_in == 0` (exact `Q14.18` `INT32`).
      - Whenever `max(|x_1d|) > 127.9999` (e.g. high-amplitude `ReLU²` spikes up to `57,600`), selects minimal
        `s_in >= 1` so `max(|x_q|) <= 33,554,431`, guaranteeing `64 * max(|x_q|) < INT32_MAX` (**`0` `INT32` overflow**!).
      - Exact zero preservation: `x_1d == 0.0 -> x_q == 0`.
    """
    xf = np.asarray(x_1d, dtype=np.float64).reshape(-1)
    mx = float(np.max(np.abs(xf))) if xf.size > 0 else 0.0
    max_q_float = mx * float(Q14_18_SCALE)
    if max_q_float <= float(MAX_BLOCK64_ABS_XQ):
        s_in = 0
        scale = float(Q14_18_SCALE)
    else:
        s_in = int(math.ceil(math.log2(max_q_float / float(MAX_BLOCK64_ABS_XQ))))
        s_in = max(1, min(s_in, 18))
        scale = float(1 << (Q14_18_FRAC_BITS - s_in))
    xq = np.clip(np.rint(xf * scale), -float(MAX_BLOCK64_ABS_XQ), float(MAX_BLOCK64_ABS_XQ)).astype(np.int32)
    xq = np.where(xf == 0.0, np.int32(0), xq)
    return np.ascontiguousarray(xq, dtype=np.int32), int(s_in)


def dequantize_output_q14_18_np(y_q18_i32: np.ndarray) -> np.ndarray:
    """Converts `Q14.18` `int32`/`int64` output accumulator back to `float32`."""
    return (np.asarray(y_q18_i32, dtype=np.float64) * (1.0 / float(Q14_18_SCALE))).astype(np.float32)


def _apply_fixed_q24_shift_scalar(acc: int, mult_q24: int, rshift: int, s_in: int) -> int:
    """Exact bit-identical C11 integer group rescale `((int64_t)acc * mult_q24 + bias) >> eff_rshift`."""
    if acc == 0 or mult_q24 == 0:
        return 0
    prod = int(acc) * int(mult_q24)
    eff_r = int(rshift) - int(s_in)
    if eff_r > 0:
        bias = 1 << (eff_r - 1)
        return int((prod + bias) >> eff_r)
    if eff_r == 0:
        return int(prod)
    return int(prod << (-eff_r))


def _apply_fixed_q24_shift_vec_np(acc_i64: np.ndarray, mult_q24: np.ndarray, rshift: np.ndarray, s_in: int) -> np.ndarray:
    """Vectorized NumPy implementation bit-identical to C11 `((int64_t)acc * (int64_t)mult + (1LL << (eff_r - 1))) >> eff_r`."""
    acc = np.asarray(acc_i64, dtype=np.int64)
    m = np.asarray(mult_q24, dtype=np.int64)
    eff_r = np.asarray(rshift, dtype=np.int64) - int(s_in)
    prod = acc * m
    pos_r = np.maximum(eff_r, 1)
    bias = np.where(eff_r > 0, np.int64(1) << (pos_r - 1), np.int64(0))
    shifted_r = (prod + bias) >> np.where(eff_r > 0, eff_r, np.int64(0))
    neg_l = np.clip(-eff_r, 0, 24)
    out = np.where((acc == 0) | (m == 0), np.int64(0), np.where(eff_r >= 0, shifted_r, prod << neg_l))
    return out


def build_activation_bitmask64_np(x_q_1d: np.ndarray) -> np.ndarray:
    """Builds `uint64 [D_in // 64]` bitmask where bit `u` of block `b` is `1` iff `x_q_1d[b*64 + u] != 0`."""
    xq = np.asarray(x_q_1d, dtype=np.int32).reshape(-1)
    if (xq.size % 64) != 0:
        raise ValueError(f"Expected `D_in % 64 == 0`, got {xq.size}")
    nb = xq.size // 64
    nz_u8 = np.packbits((xq.reshape(nb, 64) != 0).astype(np.uint8), axis=-1, bitorder="little")
    return np.ascontiguousarray(nz_u8).view(np.uint64).reshape(nb)


def ternary_addonly_gemv_explicit_python_loop(
    x_q_1d: np.ndarray,
    s_in: int,
    tmat: TernaryBlockMatrix,
    *,
    dual_zero_skip: bool = True,
) -> Tuple[np.ndarray, TernaryGemvStats]:
    """
    Pure-Python reference `Q14.18` add-only ternary accumulator (`0` multiplications inside the `G`-weight inner loop:
    strictly `acc += x_val` when `trit == +1` and `acc -= x_val` when `trit == -1`).
    Used in unit tests to prove bit-exact (`0` LSB difference) identity against vectorized NumPy & compiled C11!
    """
    xq = np.asarray(x_q_1d, dtype=np.int32).reshape(-1)
    d_in, d_out = tmat.shape
    g_sz = tmat.group_size
    nb = d_in // g_sz
    tr = tmat.trits
    m_q24 = tmat.mult_q24
    rsh = tmat.rshift

    y_out = np.zeros((d_out,), dtype=np.int64)
    exec_ops = 0
    active_blks = 0
    for j in range(d_out):
        y_acc = 0
        for b in range(nb):
            base = b * g_sz
            acc = 0
            blk_ops = 0
            for u in range(g_sz):
                xv = int(xq[base + u])
                tv = int(tr[base + u, j])
                if dual_zero_skip and (xv == 0 or tv == 0):
                    continue
                if tv == 1:
                    acc += xv
                    blk_ops += 1
                elif tv == -1:
                    acc -= xv
                    blk_ops += 1
                elif not dual_zero_skip:
                    blk_ops += 1
            exec_ops += blk_ops if dual_zero_skip else g_sz
            if acc != 0:
                active_blks += 1
                y_acc += _apply_fixed_q24_shift_scalar(acc, int(m_q24[j, b]), int(rsh[j, b]), int(s_in))
        y_out[j] = np.int64(y_acc)

    return y_out, _make_gemv_stats(d_in, d_out, int(np.sum(xq == 0)), int(np.sum(tr == 0)), int(exec_ops), int(active_blks))


def _make_gemv_stats(
    d_in: int,
    d_out: int,
    act_z: int,
    w_z: int,
    exec_ops: int,
    act_blks: int,
    backend: str = "python_ref_q14_18",
) -> TernaryGemvStats:
    return TernaryGemvStats(
        d_in=int(d_in),
        d_out=int(d_out),
        total_mac_slots=int(d_in) * int(d_out),
        act_zero_count=int(act_z),
        weight_zero_count=int(w_z),
        executed_add_sub_ops=int(exec_ops),
        active_scaled_blocks=int(act_blks),
        backend=backend,
    )


def ternary_addonly_gemv_reference_np(
    x_f32_or_q18: np.ndarray,
    tmat: TernaryBlockMatrix,
    *,
    input_is_q18: bool = False,
    s_in: int = 0,
    dual_zero_skip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, TernaryGemvStats]:
    """
    Fast vectorized NumPy `Q14.18` multiplier-free ternary GEMV (`100%` bit-identical to C11 `arkon_ternary_addonly_gemv_c11`
    and `ternary_addonly_gemv_explicit_python_loop`!):
      - Returns `(y_q18_i32 [D_out], y_f32 [D_out], TernaryGemvStats)`.
    """
    if input_is_q18:
        xq = np.ascontiguousarray(x_f32_or_q18, dtype=np.int32).reshape(-1)
        s_use = int(s_in)
    else:
        xq, s_use = quantize_activation_q14_18_np(x_f32_or_q18)

    d_in, d_out = tmat.shape
    g_sz = tmat.group_size
    nb = d_in // g_sz
    xq_g = xq.reshape(nb, g_sz)
    tr_g = tmat.trits.reshape(nb, g_sz, d_out)

    if dual_zero_skip:
        act_nz = xq_g != 0  # `[nb, g_sz]`
        active_blk_idx = np.where(np.any(act_nz, axis=1))[0]
        acc_jb = np.zeros((d_out, nb), dtype=np.int64)
        exec_ops = 0
        for b in active_blk_idx:
            nz_u = np.where(act_nz[b])[0]
            xv_sub = xq_g[b, nz_u].astype(np.int64)       # `[k_nz]`
            tr_sub = tr_g[b, nz_u, :]                     # `[k_nz, d_out]`
            pos_m = (tr_sub == 1)
            neg_m = (tr_sub == -1)
            exec_ops += int(np.sum(pos_m) + np.sum(neg_m))
            # Pure integer sum of `+x` minus sum of `-x`
            acc_jb[:, b] = (xv_sub @ pos_m.astype(np.int64)) - (xv_sub @ neg_m.astype(np.int64))
    else:
        pos_all = (tr_g == 1).astype(np.int64)
        neg_all = (tr_g == -1).astype(np.int64)
        xg64 = xq_g.astype(np.int64)
        acc_bj = np.einsum("bu,buj->bj", xg64, pos_all) - np.einsum("bu,buj->bj", xg64, neg_all)
        acc_jb = acc_bj.T
        exec_ops = d_in * d_out

    scaled_jb = _apply_fixed_q24_shift_vec_np(acc_jb, tmat.mult_q24, tmat.rshift, s_use)
    y_i64 = np.ascontiguousarray(np.sum(scaled_jb, axis=1, dtype=np.int64), dtype=np.int64)
    stats = _make_gemv_stats(
        d_in=d_in,
        d_out=d_out,
        act_z=int(np.sum(xq == 0)),
        w_z=int(np.sum(tmat.trits == 0)),
        exec_ops=exec_ops,
        act_blks=int(np.sum(acc_jb != 0)),
        backend="numpy_q14_18_dual_skip" if dual_zero_skip else "numpy_q14_18_dense",
    )
    return y_i64, dequantize_output_q14_18_np(y_i64), stats


# ==============================================================================
# 6. Portable ISO `C11` Multiplier-Free Kernel (`0` Float, `0` Inner-Loop `imul`)
# ==============================================================================
# NOTE: Pure integer ISO C11 translation unit — literally ZERO `float` or `double` keywords anywhere!
ARKON_TERNARY_C11_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #define ARKON_API __declspec(dllexport)
#else
  #define ARKON_API __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define ARKON_NOINLINE __attribute__((noinline))
  static inline int arkon_ctz64(uint64_t x) { return __builtin_ctzll(x); }
  static inline int arkon_popcnt64(uint64_t x) { return __builtin_popcountll(x); }
#else
  #define ARKON_NOINLINE
  static inline int arkon_ctz64(uint64_t x) {
      int n = 0;
      while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
      return n;
  }
  static inline int arkon_popcnt64(uint64_t x) {
      int c = 0;
      while (x) { x &= (x - 1ULL); ++c; }
      return c;
  }
#endif

typedef struct {
    int64_t total_mac_slots;
    int64_t act_zero_count;
    int64_t weight_zero_count;
    int64_t executed_add_sub_ops;
    int64_t active_scaled_blocks;
} ArkonTernaryC11Stats;

/*
 * `arkon_ternary_dot64_addonly_c11`:
 * Inner `G = 64` multiplier-free ternary dot product over intersected `64-bit` masks
 * `eff_pos = pos_mask & act_mask` and `eff_neg = neg_mask & act_mask`.
 * Uses ZERO floating-point ops and ZERO integer multiplications (`0` `imul` — strictly `tzcnt` + `addl`/`subl` + `blsr`).
 */
ARKON_API ARKON_NOINLINE int32_t arkon_ternary_dot64_addonly_c11(
    const int32_t* __restrict__ x_blk64,
    uint64_t eff_pos,
    uint64_t eff_neg
) {
    int32_t acc = 0;
    while (eff_pos) {
        int u = arkon_ctz64(eff_pos);
        acc += x_blk64[u];
        eff_pos &= (eff_pos - 1ULL);
    }
    while (eff_neg) {
        int u = arkon_ctz64(eff_neg);
        acc -= x_blk64[u];
        eff_neg &= (eff_neg - 1ULL);
    }
    return acc;
}

static inline int64_t arkon_rescale_block_q24(int32_t acc, uint32_t mult_q24, uint8_t rshift, int32_t s_in) {
    if (acc == 0 || mult_q24 == 0u) return 0;
    int64_t prod = (int64_t)acc * (int64_t)mult_q24;
    int32_t eff_r = (int32_t)rshift - s_in;
    if (eff_r > 0) {
        int64_t bias = 1LL << (eff_r - 1);
        return (prod + bias) >> eff_r;
    }
    if (eff_r == 0) return prod;
    return prod << (-eff_r);
}

/*
 * `arkon_ternary_addonly_gemv_c11`:
 * Full Dual Zero-Skip (`ReLU^2` Activation Zeros x Ternary `0`-Weight Zeros) `Q14.18` Multiplier-Free GEMV.
 *   - Pre-filters active 64-channel input blocks (`act_masks[b] != 0`) once in O(D_in),
 *     skipping 100% of dead `ReLU^2` blocks before touching weight memory!
 *   - Intersects `pos_mask & act_m` and `neg_mask & act_m` in 2 bitwise ANDs, jumping directly
 *     to surviving `(+1, -1)` indices with `0` inner-loop `imul` and `0` floating-point instructions!
 */
ARKON_API int arkon_ternary_addonly_gemv_c11(
    const int32_t* __restrict__ x_q,
    int32_t s_in,
    const uint64_t* __restrict__ pos_masks,
    const uint64_t* __restrict__ neg_masks,
    const uint32_t* __restrict__ mult_q24,
    const uint8_t* __restrict__ rshift,
    int32_t d_in,
    int32_t d_out,
    int64_t* __restrict__ y_q18_out,
    ArkonTernaryC11Stats* stats_out
) {
    if (!x_q || !pos_masks || !neg_masks || !mult_q24 || !rshift || !y_q18_out) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0) return -2;

    const int32_t nb = d_in >> 6;
    if (nb > 2048) return -3; /* covers up to D_in = 131,072 */

    uint64_t act_masks[2048];
    int32_t act_blk_ids[2048];
    int32_t n_act_blks = 0;
    int64_t act_zeros = 0;

    for (int32_t b = 0; b < nb; ++b) {
        const int32_t* xb = x_q + ((size_t)b << 6);
        uint64_t am = 0ULL;
        for (int32_t u = 0; u < 64; ++u) {
            if (xb[u] != 0) {
                am |= (1ULL << u);
            } else {
                act_zeros += 1;
            }
        }
        act_masks[b] = am;
        if (am != 0ULL) {
            act_blk_ids[n_act_blks++] = b;
        }
    }

    int64_t exec_ops = 0;
    int64_t active_scaled = 0;
    int64_t w_nonzero = 0;
    const int do_stats = (stats_out != NULL);

    const uint64_t* pm_row = pos_masks;
    const uint64_t* nm_row = neg_masks;
    const uint32_t* mq_row = mult_q24;
    const uint8_t*  rs_row = rshift;

    for (int32_t j = 0; j < d_out; ++j) {
        if (do_stats) {
            for (int32_t b = 0; b < nb; ++b) {
                w_nonzero += (int64_t)arkon_popcnt64(pm_row[b] | nm_row[b]);
            }
        }
        int64_t y_acc = 0;
        for (int32_t k = 0; k < n_act_blks; ++k) {
            const int32_t b = act_blk_ids[k];
            const uint64_t am = act_masks[b];
            uint64_t ep = pm_row[b] & am;
            uint64_t en = nm_row[b] & am;
            if ((ep | en) == 0ULL) continue;

            if (do_stats) {
                exec_ops += (int64_t)(arkon_popcnt64(ep) + arkon_popcnt64(en));
            }
            const int32_t* xb = x_q + ((size_t)b << 6);
            int32_t acc = 0;
            while (ep) {
                int u = arkon_ctz64(ep);
                acc += xb[u];
                ep &= (ep - 1ULL);
            }
            while (en) {
                int u = arkon_ctz64(en);
                acc -= xb[u];
                en &= (en - 1ULL);
            }
            if (acc != 0) {
                active_scaled += 1;
                y_acc += arkon_rescale_block_q24(acc, mq_row[b], rs_row[b], s_in);
            }
        }
        y_q18_out[j] = y_acc;

        pm_row += nb;
        nm_row += nb;
        mq_row += nb;
        rs_row += nb;
    }

    if (stats_out) {
        int64_t tot = (int64_t)d_in * (int64_t)d_out;
        stats_out->total_mac_slots = tot;
        stats_out->act_zero_count = act_zeros;
        stats_out->weight_zero_count = tot - w_nonzero;
        stats_out->executed_add_sub_ops = exec_ops;
        stats_out->active_scaled_blocks = active_scaled;
    }
    return 0;
}

/*
 * `arkon_ternary_dense_gemv_c11`:
 * Unskipped dense ternary scan visiting all `b = 0..nb-1` and `u = 0..63` without `act_mask` filtering,
 * used on hardware to measure exact Dual Zero-Skip speedup and verify `0`-bit `SHA-256` output parity!
 */
ARKON_API int arkon_ternary_dense_gemv_c11(
    const int32_t* __restrict__ x_q,
    int32_t s_in,
    const int8_t* __restrict__ trits_out_major,
    const uint32_t* __restrict__ mult_q24,
    const uint8_t* __restrict__ rshift,
    int32_t d_in,
    int32_t d_out,
    int64_t* __restrict__ y_q18_out
) {
    if (!x_q || !trits_out_major || !mult_q24 || !rshift || !y_q18_out) return -1;
    if (d_in <= 0 || d_out <= 0 || (d_in & 63) != 0) return -2;

    const int32_t nb = d_in >> 6;
    const int8_t* tr_row = trits_out_major;
    const uint32_t* mq_row = mult_q24;
    const uint8_t* rs_row = rshift;

    for (int32_t j = 0; j < d_out; ++j) {
        int64_t y_acc = 0;
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t* xb = x_q + ((size_t)b << 6);
            const int8_t* tb = tr_row + ((size_t)b << 6);
            int32_t acc = 0;
            for (int32_t u = 0; u < 64; ++u) {
                int8_t t = tb[u];
                if (t == 1) acc += xb[u];
                else if (t == -1) acc -= xb[u];
            }
            if (acc != 0) {
                y_acc += arkon_rescale_block_q24(acc, mq_row[b], rs_row[b], s_in);
            }
        }
        y_q18_out[j] = y_acc;

        tr_row += d_in;
        mq_row += nb;
        rs_row += nb;
    }
    return 0;
}
"""


class _CTernaryStats(ctypes.Structure):
    _fields_ = [
        ("total_mac_slots", ctypes.c_int64),
        ("act_zero_count", ctypes.c_int64),
        ("weight_zero_count", ctypes.c_int64),
        ("executed_add_sub_ops", ctypes.c_int64),
        ("active_scaled_blocks", ctypes.c_int64),
    ]


@dataclasses.dataclass
class CompiledTernaryC11Kernel:
    lib: ctypes.CDLL
    so_path: pathlib.Path
    compile_cmd: str

    def run_dual_skip_gemv(
        self,
        x_q_1d: np.ndarray,
        s_in: int,
        pos_masks: np.ndarray,
        neg_masks: np.ndarray,
        mult_q24: np.ndarray,
        rshift: np.ndarray,
        *,
        collect_stats: bool = True,
    ) -> Tuple[np.ndarray, Optional[TernaryGemvStats]]:
        xq = np.ascontiguousarray(x_q_1d, dtype=np.int32).reshape(-1)
        pm = np.ascontiguousarray(pos_masks, dtype=np.uint64)
        nm = np.ascontiguousarray(neg_masks, dtype=np.uint64)
        mq = np.ascontiguousarray(mult_q24, dtype=np.uint32)
        rs = np.ascontiguousarray(rshift, dtype=np.uint8)
        d_out, nb = pm.shape
        d_in = nb * 64
        if xq.size != d_in:
            raise ValueError(f"Dimension mismatch: x_q={xq.size} vs d_in={d_in}")

        y_out = np.zeros((d_out,), dtype=np.int64)
        st_c = _CTernaryStats() if collect_stats else None
        rc = self.lib.arkon_ternary_addonly_gemv_c11(
            xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(int(s_in)),
            pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            nm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            mq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(d_in),
            ctypes.c_int32(d_out),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(st_c) if st_c is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"arkon_ternary_addonly_gemv_c11 failed with rc={rc}")
        if st_c is None:
            return y_out, None
        return y_out, TernaryGemvStats(
            d_in=d_in,
            d_out=d_out,
            total_mac_slots=int(st_c.total_mac_slots),
            act_zero_count=int(st_c.act_zero_count),
            weight_zero_count=int(st_c.weight_zero_count),
            executed_add_sub_ops=int(st_c.executed_add_sub_ops),
            active_scaled_blocks=int(st_c.active_scaled_blocks),
            backend="c11_dual_zero_skip",
        )

    def run_dense_gemv(
        self,
        x_q_1d: np.ndarray,
        s_in: int,
        trits_out_major: np.ndarray,
        mult_q24: np.ndarray,
        rshift: np.ndarray,
    ) -> np.ndarray:
        xq = np.ascontiguousarray(x_q_1d, dtype=np.int32).reshape(-1)
        tr_om = np.ascontiguousarray(trits_out_major, dtype=np.int8)
        mq = np.ascontiguousarray(mult_q24, dtype=np.uint32)
        rs = np.ascontiguousarray(rshift, dtype=np.uint8)
        d_out, d_in = tr_om.shape
        y_out = np.zeros((d_out,), dtype=np.int64)
        rc = self.lib.arkon_ternary_dense_gemv_c11(
            xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(int(s_in)),
            tr_om.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            mq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(d_in),
            ctypes.c_int32(d_out),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        if rc != 0:
            raise RuntimeError(f"arkon_ternary_dense_gemv_c11 failed with rc={rc}")
        return y_out


def compile_arkon_ternary_c11_lib(
    build_dir: Optional[str | pathlib.Path] = None,
    force_recompile: bool = False,
) -> Optional[CompiledTernaryC11Kernel]:
    """
    Compiles `ARKON_TERNARY_C11_SOURCE` via `gcc -O3 -std=c11 -shared` (or `clang` fallback).
    Returns `None` if no native C compiler is installed on the host (e.g., Windows without MinGW/Clang).
    """
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    ext = ".dll" if os.name == "nt" else ".so"
    src_hash = hashlib.sha256(ARKON_TERNARY_C11_SOURCE.encode("utf-8")).hexdigest()[:12]
    bdir = pathlib.Path(build_dir) if build_dir is not None else (pathlib.Path(tempfile.gettempdir()) / f"arkon_ternary_c11_{src_hash}")
    bdir.mkdir(parents=True, exist_ok=True)
    src_p = bdir / "arkon_ternary_c11.c"
    lib_p = bdir / f"libarkon_ternary_c11{ext}"

    cmd = [cc, "-O3", "-std=c11", "-shared"]
    if os.name != "nt":
        cmd.extend(["-fPIC", "-march=native"])
    cmd.extend([str(src_p), "-o", str(lib_p)])

    if force_recompile or not lib_p.exists():
        src_p.write_text(ARKON_TERNARY_C11_SOURCE, encoding="utf-8")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            cmd_fb = [x for x in cmd if x != "-march=native"]
            proc = subprocess.run(cmd_fb, capture_output=True, text=True)
            if proc.returncode != 0:
                return None
            cmd = cmd_fb

    lib = ctypes.CDLL(str(lib_p))
    lib.arkon_ternary_dot64_addonly_c11.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.arkon_ternary_dot64_addonly_c11.restype = ctypes.c_int32

    lib.arkon_ternary_addonly_gemv_c11.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(_CTernaryStats),
    ]
    lib.arkon_ternary_addonly_gemv_c11.restype = ctypes.c_int

    lib.arkon_ternary_dense_gemv_c11.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.arkon_ternary_dense_gemv_c11.restype = ctypes.c_int
    return CompiledTernaryC11Kernel(lib=lib, so_path=lib_p, compile_cmd=" ".join(cmd))


def audit_ternary_c11_objdump(so_path: str | pathlib.Path) -> Dict[str, Any]:
    """
    Disassembles compiled `libarkon_ternary_c11.so` via `objdump -d` and mechanically verifies:
      1. **`0` floating-point instructions** across all `arkon_ternary_*` functions,
      2. **`0` `imul`/`mul` instructions** inside `<arkon_ternary_dot64_addonly_c11>`,
      3. **`0` inner-loop `imul`/`mul` instructions** inside `<arkon_ternary_addonly_gemv_c11>` tight inner bitmask loops!
    """
    objdump_bin = shutil.which("objdump") or shutil.which("llvm-objdump")
    if not objdump_bin:
        raise RuntimeError("`objdump` not found on PATH for machine-code verification")
    txt = subprocess.check_output([objdump_bin, "-d", str(so_path)], text=True)

    fp_re = re.compile(
        r"^(?:v?(?:add|sub|mul|div|sqrt|min|max|rcp|rsqrt|cmp|ucomi|comi)(?:ss|sd|ps|pd)|"
        r"v?fmadd\w+|v?fmsub\w+|v?fnmadd\w+|"
        r"v?cvt(?:s?i2s[sd]|s[sd]2s?i|ps2pd|pd2ps|ss2sd|sd2ss)|"
        r"fld\w*|fst\w*|fadd\w*|fsub\w*|fmul\w*|fdiv\w*)$"
    )
    mul_re = re.compile(r"^(?:imul\w*|mul\w*|v?pmull\w*|v?pmuldq\w*|v?pmuludq\w*)$")
    fn_hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:$")
    insn_re = re.compile(r"^\s*([0-9a-fA-F]+):\s*(?:[0-9a-fA-F]{2}\s+)+\s*([a-zA-Z0-9_]+)(?:\s+(.*))?$")

    fn_insns: Dict[str, List[Tuple[int, str, str]]] = {}
    cur_fn = ""
    for ln in txt.splitlines():
        m_hdr = fn_hdr_re.match(ln.strip())
        if m_hdr:
            cur_fn = m_hdr.group(1)
            if cur_fn.startswith("arkon_ternary_"):
                fn_insns.setdefault(cur_fn, [])
            continue
        if not cur_fn.startswith("arkon_ternary_"):
            continue
        m_in = insn_re.match(ln)
        if m_in:
            addr = int(m_in.group(1), 16)
            mnem = m_in.group(2).lower()
            rest = (m_in.group(3) or "").strip()
            fn_insns[cur_fn].append((addr, mnem, rest))

    if "arkon_ternary_dot64_addonly_c11" not in fn_insns or "arkon_ternary_addonly_gemv_c11" not in fn_insns:
        raise RuntimeError(f"Expected `arkon_ternary_*` symbols in objdump, found {list(fn_insns.keys())}")

    fp_violations: List[str] = []
    for fn_nm, ins_list in fn_insns.items():
        for addr, mnem, rest in ins_list:
            if fp_re.match(mnem):
                fp_violations.append(f"{fn_nm}@0x{addr:x}: {mnem} {rest}")

    dot64_muls = [
        f"0x{addr:x}: {mnem} {rest}"
        for addr, mnem, rest in fn_insns["arkon_ternary_dot64_addonly_c11"]
        if mul_re.match(mnem)
    ]

    # Identify innermost backward-branch loops (`target_addr <= branch_addr`, span <= 64 bytes) inside `arkon_ternary_addonly_gemv_c11`
    gemv_ins = fn_insns["arkon_ternary_addonly_gemv_c11"]
    inner_loops: List[Tuple[int, int]] = []
    jcc_re = re.compile(r"^j(?:ne|nz|e|z|l|le|g|ge|b|be|a|ae|mp)\w*$")
    for addr, mnem, rest in gemv_ins:
        if jcc_re.match(mnem) and rest:
            tok0 = rest.split()[0]
            if re.match(r"^[0-9a-fA-F]+$", tok0):
                tgt = int(tok0, 16)
                if tgt <= addr and (addr - tgt) <= 64:
                    inner_loops.append((tgt, addr))

    inner_loop_muls: List[str] = []
    tzcnt_or_bsf_sites = 0
    add_sub_sites = 0
    for addr, mnem, rest in gemv_ins:
        if mnem in ("tzcnt", "tzcntq", "bsf", "bsfq", "rbit", "clz"):
            tzcnt_or_bsf_sites += 1
        if mnem.startswith("add") or mnem.startswith("sub"):
            add_sub_sites += 1
        if mul_re.match(mnem):
            for lo, hi in inner_loops:
                if lo <= addr <= hi:
                    inner_loop_muls.append(f"0x{addr:x}: {mnem} {rest} (loop 0x{lo:x}..0x{hi:x})")

    return {
        "shared_lib_bytes": pathlib.Path(so_path).stat().st_size,
        "audited_functions": sorted(fn_insns.keys()),
        "floating_point_instructions_total": len(fp_violations),
        "floating_point_violations": fp_violations[:5],
        "imul_in_dot64_addonly_kernel": len(dot64_muls),
        "imul_in_gemv_inner_bitmask_loops": len(inner_loop_muls),
        "inner_bitmask_loops_detected": len(inner_loops),
        "hardware_tzcnt_bsf_sites_in_gemv": tzcnt_or_bsf_sites,
        "integer_add_sub_sites_in_gemv": add_sub_sites,
        "zero_float_verified": len(fp_violations) == 0,
        "zero_inner_loop_imul_verified": (len(dot64_muls) == 0 and len(inner_loop_muls) == 0),
    }


# ==============================================================================
# 7. Closed-Form Layer-Streaming Sherman-Morrison-Woodbury Restorer (`.arkplug`)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class WoodburyProjectionRestorer:
    r"""
    Compact rank-$r$ (`r in {16, 32, 64}`) Sherman-Morrison-Woodbury Quantization-Error Restorer for one matrix:
        $$\Delta Y(x) = (x A_r) B_r, \qquad A_r \in \mathbb{R}^{D_{\text{in}} \times r},\quad B_r \in \mathbb{R}^{r \times D_{\text{out}}}.$$
    Stored in `.arkplug` either in `INT8` (`1 B/elem` + per-rank `FP32` scale -> `36.0 MiB` at `r=16` across all 192 matrices
    of `7.2B`, `20.0 MiB` across all 64 FFN matrices!) or `FP16` (`2 B/elem`).
    """

    a_q_or_f16: np.ndarray       # `int8 [D_in, r]` or `float16 [D_in, r]`
    a_scale: Optional[np.ndarray]  # `float32 [r]` if INT8 else None
    b_q_or_f16: np.ndarray       # `int8 [r, D_out]` or `float16 [r, D_out]`
    b_scale: Optional[np.ndarray]  # `float32 [r]` if INT8 else None
    rank: int
    store_int8: bool = True

    def unpack_ab_f32(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.store_int8:
            assert self.a_scale is not None and self.b_scale is not None
            a_f = self.a_q_or_f16.astype(np.float32) * self.a_scale[None, :].astype(np.float32)
            b_f = self.b_q_or_f16.astype(np.float32) * self.b_scale[:, None].astype(np.float32)
            return a_f, b_f
        return self.a_q_or_f16.astype(np.float32), self.b_q_or_f16.astype(np.float32)

    def apply_np(self, x_2d: np.ndarray) -> np.ndarray:
        a_f, b_f = self.unpack_ab_f32()
        return (np.asarray(x_2d, dtype=np.float32) @ a_f) @ b_f

    def serialized_bytes(self) -> int:
        nb = int(self.a_q_or_f16.nbytes + self.b_q_or_f16.nbytes)
        if self.store_int8 and self.a_scale is not None and self.b_scale is not None:
            nb += int(self.a_scale.nbytes + self.b_scale.nbytes)
        return nb

    @classmethod
    def from_float_ab(cls, a_f32: np.ndarray, b_f32: np.ndarray, *, store_int8: bool = True) -> "WoodburyProjectionRestorer":
        af = np.asarray(a_f32, dtype=np.float32)
        bf = np.asarray(b_f32, dtype=np.float32)
        r = int(af.shape[1])
        if not store_int8:
            return cls(
                a_q_or_f16=np.ascontiguousarray(af.astype(np.float16)),
                a_scale=None,
                b_q_or_f16=np.ascontiguousarray(bf.astype(np.float16)),
                b_scale=None,
                rank=r,
                store_int8=False,
            )
        amx = np.maximum(np.max(np.abs(af), axis=0), 1e-8).astype(np.float32)
        asc = (amx / 127.0).astype(np.float32)
        aq = np.clip(np.rint(af / asc[None, :]), -127.0, 127.0).astype(np.int8)

        bmx = np.maximum(np.max(np.abs(bf), axis=1), 1e-8).astype(np.float32)
        bsc = (bmx / 127.0).astype(np.float32)
        bq = np.clip(np.rint(bf / bsc[:, None]), -127.0, 127.0).astype(np.int8)
        # Handle exact-zero delta cleanly
        if float(np.max(np.abs(af))) == 0.0 or float(np.max(np.abs(bf))) == 0.0:
            aq[:] = 0
            bq[:] = 0
            asc[:] = 0.0
            bsc[:] = 0.0
        return cls(
            a_q_or_f16=np.ascontiguousarray(aq),
            a_scale=np.ascontiguousarray(asc),
            b_q_or_f16=np.ascontiguousarray(bq),
            b_scale=np.ascontiguousarray(bsc),
            rank=r,
            store_int8=True,
        )


def solve_closed_form_woodbury_restorer_np(
    x_cal_2d: np.ndarray,
    delta_w_in_out: np.ndarray,
    y_residual_2d: Optional[np.ndarray] = None,
    *,
    rank: int = 16,
    shrinkage_gamma: float = 0.15,
    ridge_alpha: float = 0.02,
    power_iters: int = 2,
    store_int8: bool = True,
    seed: int = 2026133,
) -> Tuple[WoodburyProjectionRestorer, Dict[str, float]]:
    r"""
    Closed-Form Layer-Streaming Sherman-Morrison-Woodbury Quantization-Error Restorer (`0` AdamW, `0` backprop!):
      1. Extracts top-$r$ orthonormal input subspace $A_r \in \mathbb{R}^{D_{\text{in}} \times r}$ ($A_r^\top A_r = I_r$)
         of the Ledoit-Wolf activation-weighted output residual operator
         $\mathcal{M}_{\text{out}} = (1 - \gamma)\frac{1}{N} E^\top E + \gamma \Delta W^\top D_x \Delta W$ via `power_iters`
         subspace QR steps (never forming $D_{\text{out}} \times D_{\text{out}}$!).
      2. Projects $Z = X_{\text{cal}} A_r \in \mathbb{R}^{N \times r}$ and solves the exact $r \times r$ Cholesky system:
         $$B_r^* = \left((1-\gamma)\frac{1}{N} Z^\top Z + \gamma A_r^\top D_x A_r + \lambda I_r\right)^{-1}
                   \left((1-\gamma)\frac{1}{N} Z^\top E + \gamma (A_r^\top D_x) \Delta W\right).$$
      3. Applies 1D monotonic safeguard on quantized `(A_r, B_r)` so calibration MSE is guaranteed non-increasing.
    """
    x = np.asarray(x_cal_2d, dtype=np.float32)
    dw = np.asarray(delta_w_in_out, dtype=np.float32)
    if x.ndim != 2 or dw.ndim != 2 or x.shape[1] != dw.shape[0]:
        raise ValueError(f"Dimension mismatch: x={x.shape}, delta_w={dw.shape}")
    n_tok, d_in = x.shape
    d_out = dw.shape[1]
    r = int(min(rank, d_in, d_out))

    e_tgt = np.asarray(y_residual_2d, dtype=np.float32) if y_residual_2d is not None else (x @ dw)
    mse_before = float(np.mean(np.square(e_tgt, dtype=np.float64)))
    if n_tok == 0 or mse_before <= 1e-16 or float(np.max(np.abs(dw))) <= 1e-12:
        zero_rest = WoodburyProjectionRestorer.from_float_ab(
            np.zeros((d_in, r), dtype=np.float32),
            np.zeros((r, d_out), dtype=np.float32),
            store_int8=store_int8,
        )
        return zero_rest, {"mse_before": 0.0, "mse_after": 0.0, "mse_reduction_pct": 0.0, "cond_number": 1.0}

    gam = float(np.clip(shrinkage_gamma, 0.0, 0.95))
    inv_n = 1.0 / float(n_tok)
    dx_1d = np.maximum(np.mean(np.square(x, dtype=np.float64), axis=0).astype(np.float32), 1e-8)

    k_sub = min(r + 8, d_in, d_out)
    rng = np.random.default_rng(int(seed))
    omega = rng.standard_normal((d_out, k_sub)).astype(np.float32)
    omega, _ = np.linalg.qr(omega, mode="reduced")

    for _ in range(max(1, int(power_iters))):
        eo = e_tgt @ omega                      # `[N, k_sub]`
        term_emp = (e_tgt.T @ eo) * inv_n       # `[D_out, k_sub]`
        dwo = dw @ omega                        # `[D_in, k_sub]`
        term_diag = dw.T @ (dx_1d[:, None] * dwo)
        p_mat = (1.0 - gam) * term_emp + gam * term_diag
        omega, _ = np.linalg.qr(p_mat, mode="reduced")

    # Rayleigh-Ritz `k_sub x k_sub` eigen-selection for exact top-`r` right error directions
    eo = e_tgt @ omega
    dwo = dw @ omega
    rr_mat = (1.0 - gam) * ((eo.T.astype(np.float64) @ eo.astype(np.float64)) * inv_n) + gam * (
        dwo.T.astype(np.float64) @ (dx_1d[:, None].astype(np.float64) * dwo.astype(np.float64))
    )
    rr_mat = 0.5 * (rr_mat + rr_mat.T)
    _, evecs = np.linalg.eigh(rr_mat)
    v_r = (omega.astype(np.float64) @ evecs[:, -r:]).astype(np.float32)  # `[D_out, r]`

    a_raw = dw @ v_r  # `[D_in, r]`
    a_r, _ = np.linalg.qr(a_raw, mode="reduced")
    a_r = np.ascontiguousarray(a_r[:, :r].astype(np.float32))

    z_cal = x @ a_r  # `[N, r]`
    gram_emp = (z_cal.T.astype(np.float64) @ z_cal.astype(np.float64)) * inv_n
    gram_diag = (a_r.T.astype(np.float64) * dx_1d[None, :].astype(np.float64)) @ a_r.astype(np.float64)
    gram = (1.0 - gam) * gram_emp + gam * gram_diag
    lam = max(float(ridge_alpha) * max(float(np.trace(gram)) / float(r), 1e-8), 1e-7)
    gram[np.arange(r), np.arange(r)] += lam

    rhs_emp = (z_cal.T.astype(np.float64) @ e_tgt.astype(np.float64)) * inv_n
    rhs_diag = (a_r.T.astype(np.float64) * dx_1d[None, :].astype(np.float64)) @ dw.astype(np.float64)
    rhs = (1.0 - gam) * rhs_emp + gam * rhs_diag

    l_chol = np.linalg.cholesky(gram)
    b_r = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, rhs)).astype(np.float32)

    restorer = WoodburyProjectionRestorer.from_float_ab(a_r, b_r, store_int8=store_int8)
    pred = restorer.apply_np(x)
    mse_after = float(np.mean(np.square(e_tgt - pred, dtype=np.float64)))
    if mse_after > mse_before:
        pred_ms = float(np.mean(np.square(pred, dtype=np.float64)))
        eta = max(0.0, float(np.mean(e_tgt * pred, dtype=np.float64)) / max(pred_ms, 1e-12))
        restorer = WoodburyProjectionRestorer.from_float_ab(a_r, b_r * np.float32(eta), store_int8=store_int8)
        pred = restorer.apply_np(x)
        mse_after = float(np.mean(np.square(e_tgt - pred, dtype=np.float64)))

    red_pct = 100.0 * (mse_before - mse_after) / max(mse_before, 1e-12)
    evals = np.linalg.eigvalsh(gram)
    cond_num = float(max(evals[-1], 1e-12) / max(evals[0], 1e-12))
    return restorer, {
        "mse_before": round(mse_before, 8),
        "mse_after": round(mse_after, 8),
        "mse_reduction_pct": round(red_pct, 3),
        "cond_number": round(cond_num, 2),
    }


@dataclasses.dataclass(frozen=True)
class WoodburyModelArkplug:
    """
    Multi-layer `.arkplug` Woodbury Quantization-Error Restorer mapping `"L{li}.{proj}" -> WoodburyProjectionRestorer`.
    """

    entries: Dict[str, WoodburyProjectionRestorer]
    calibration_tokens: int = 0
    solver_wall_sec: float = 0.0

    def total_payload_bytes(self) -> int:
        return sum(v.serialized_bytes() for v in self.entries.values())

    def total_payload_mib(self) -> float:
        return float(self.total_payload_bytes()) / float(1024 * 1024)

    def save_npz(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "_meta": np.asarray([float(self.calibration_tokens), float(self.solver_wall_sec)], dtype=np.float64)
        }
        for key, rest in sorted(self.entries.items()):
            arrays[f"{key}__a"] = rest.a_q_or_f16
            arrays[f"{key}__b"] = rest.b_q_or_f16
            arrays[f"{key}__cfg"] = np.asarray([int(rest.rank), 1 if rest.store_int8 else 0], dtype=np.int32)
            if rest.store_int8 and rest.a_scale is not None and rest.b_scale is not None:
                arrays[f"{key}__asc"] = rest.a_scale
                arrays[f"{key}__bsc"] = rest.b_scale
        np.savez_compressed(str(p), **arrays)
        return int(p.stat().st_size)

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "WoodburyModelArkplug":
        entries: Dict[str, WoodburyProjectionRestorer] = {}
        with np.load(str(path)) as z:
            meta = z["_meta"] if "_meta" in z else np.asarray([0.0, 0.0])
            keys = sorted(k[:-5] for k in z.files if k.endswith("__cfg"))
            for key in keys:
                cfg = z[f"{key}__cfg"]
                rank = int(cfg[0])
                is_i8 = bool(int(cfg[1]) == 1)
                entries[key] = WoodburyProjectionRestorer(
                    a_q_or_f16=np.array(z[f"{key}__a"], copy=True),
                    a_scale=np.array(z[f"{key}__asc"], copy=True) if is_i8 else None,
                    b_q_or_f16=np.array(z[f"{key}__b"], copy=True),
                    b_scale=np.array(z[f"{key}__bsc"], copy=True) if is_i8 else None,
                    rank=rank,
                    store_int8=is_i8,
                )
        return cls(entries=entries, calibration_tokens=int(meta[0]), solver_wall_sec=float(meta[1]))


# ==============================================================================
# 8. `13-Gram` Decontamination & `Slice D` Zero-Harm Gate Audit Helpers
# ==============================================================================


def _extract_word_13grams(texts: Sequence[str], n: int = 13) -> set[Tuple[str, ...]]:
    grams: set[Tuple[str, ...]] = set()
    tok_re = re.compile(r"\w+", flags=re.UNICODE)
    for txt in texts:
        words = [w.lower() for w in tok_re.findall(str(txt))]
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                grams.add(tuple(words[i : i + n]))
    return grams


def audit_13gram_decontamination(
    calibration_texts: Sequence[str],
    eval_slices: Mapping[str, Sequence[str]],
    n: int = 13,
) -> Dict[str, Any]:
    """Verifies strict `0` word-`13`-gram overlap between calibration passages and all evaluation slices."""
    cal_grams = _extract_word_13grams(calibration_texts, n=n)
    per_slice: Dict[str, Dict[str, Any]] = {}
    total_overlaps = 0
    for sl_name, sl_texts in eval_slices.items():
        ev_grams = _extract_word_13grams(sl_texts, n=n)
        inter = cal_grams.intersection(ev_grams)
        cnt = len(inter)
        total_overlaps += cnt
        per_slice[sl_name] = {
            "eval_13grams": len(ev_grams),
            "overlap_count": cnt,
            "sample_overlap": [" ".join(g) for g in list(inter)[:2]],
        }
    return {
        "n_gram_size": int(n),
        "calibration_13grams": len(cal_grams),
        "total_overlap_count": int(total_overlaps),
        "zero_overlap_verified": total_overlaps == 0,
        "per_slice": per_slice,
    }


def compute_kl_bf16_vs_arm_np(logits_bf16_2d: np.ndarray, logits_arm_2d: np.ndarray) -> float:
    """Computes mean forward KL divergence `KL(P_bf16 || P_arm)` in nats across `[N_tokens, Vocab]`."""
    lr = np.asarray(logits_bf16_2d, dtype=np.float64)
    lq = np.asarray(logits_arm_2d, dtype=np.float64)
    mx_r = np.max(lr, axis=-1, keepdims=True)
    logp_r = (lr - mx_r) - np.log(np.sum(np.exp(np.clip(lr - mx_r, -80.0, 0.0)), axis=-1, keepdims=True))
    p_r = np.exp(logp_r)

    mx_q = np.max(lq, axis=-1, keepdims=True)
    logp_q = (lq - mx_q) - np.log(np.sum(np.exp(np.clip(lq - mx_q, -80.0, 0.0)), axis=-1, keepdims=True))
    kl_tok = np.sum(p_r * (logp_r - logp_q), axis=-1)
    return float(np.mean(np.maximum(kl_tok, 0.0)))


def evaluate_slice_d_zero_harm_audit(
    bf16_metrics: Mapping[str, float],
    arm_metrics: Mapping[str, float],
    *,
    max_token_acc_drop_pct: float = 0.50,
    max_nll_increase: float = 0.05,
) -> Dict[str, Any]:
    """
    Honest `Slice D` Zero-Harm Gate evaluator comparing a quantized PTQ arm (`Arm 4` or `Arm 5`) against
    the unquantized `BF16` baseline (`Arm 0`): reports exact signed `TokenAcc` delta, `NLL` delta, `KL`,
    and whether the arm passes the strict post-training zero-harm threshold without QAT!
    """
    bf16_acc = float(bf16_metrics["full_acc_pct"])
    bf16_nll = float(bf16_metrics["full_nll"])
    arm_acc = float(arm_metrics["full_acc_pct"])
    arm_nll = float(arm_metrics["full_nll"])
    delta_acc = round(arm_acc - bf16_acc, 4)
    delta_nll = round(arm_nll - bf16_nll, 5)
    kl_val = round(float(arm_metrics.get("kl_vs_bf16", 0.0)), 5)
    near_zero_harm = (delta_acc >= -float(max_token_acc_drop_pct)) and (delta_nll <= float(max_nll_increase))
    strict_exact_zero_harm = (delta_acc >= 0.0) and (delta_nll <= 0.005)
    return {
        "bf16_token_acc_pct": round(bf16_acc, 2),
        "arm_token_acc_pct": round(arm_acc, 2),
        "token_acc_delta_pct": delta_acc,
        "bf16_nll": round(bf16_nll, 4),
        "arm_nll": round(arm_nll, 4),
        "nll_delta": delta_nll,
        "kl_vs_bf16": kl_val,
        "near_zero_harm_without_qat_passed": bool(near_zero_harm),
        "strict_zero_harm_gate_passed": bool(strict_exact_zero_harm),
    }
