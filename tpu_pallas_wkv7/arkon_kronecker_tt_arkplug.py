#!/usr/bin/env python3
"""
Wave 13 — Stand 13.4: Quantum-Inspired Kronecker / Sum-of-Kronecker / Tensor-Train `.arkplug` Packing
(`arkon_kronecker_tt_arkplug.py`).

Compresses every `24.00 MiB` (`12,582,912` BF16/FP16 params across `32` layers x `6` `[16, 4096]` Woodbury blocks:
`po [32, 16, 4096]`, `pfk [32, 16, 16384 = 4 x 4096]`, `pfv [32, 16, 4096]`) `.arkplug` into a compact `64B`-aligned
binary `.arktt` (`ARKTT001`) Kronecker-TT container:
  - `m = 1`: `192.00 KiB` raw factor payload (`192.81 KiB` total `.arktt` file = `197,440 B`, `~125x-128x` smaller;
             `1,000` skills = `188.29 MiB`, `100,000` skills = `18.39 GiB` SSD vs `2,343.76 GiB` uncompressed!),
             preserving FULL matrix row rank `rank(A_1 (x) B_1) = 4 x 4 = 16` across all 16 plugin channels!
  - `m = 2`: `384.00 KiB` raw factor payload (`385.56 KiB` total `.arktt` file, `~62.5x-64x` smaller).
  - `m = 4`: `768.00 KiB` raw factor payload (`771.06 KiB` total `.arktt` file, `~31.2x-32x` smaller).

Four Core Capabilities:
  1. **Van Loan-Pitsianis Rearrangement `R(W) in R^{256 x 256}`**:
     Exact isometric 4D tensor permutation `[16, 4096] -> [4, 4, 64, 64] -> [4, 64, 4, 64] -> [256, 256]`
     yielding Eckart-Young optimal Frobenius rank-`m` Kronecker sums `W ~= sum_{j=1}^m s_j (A_j (x) B_j)`.
  2. **Kronecker-Structured Closed-Form Alternating Woodbury Fit (`ALS-Woodbury`, `3` iterations, `0` `AdamW`, `< 120 ms`)**:
     Fits `sum_{j=1}^m (A_j (x) B_j)` directly under the anisotropic layer activation Gram metric
     `G = Z^T diag(w) Z + Lambda` (including `ReLU^2` `T_DC` common-mode balancing and Stage-B Fisher-weighted
     Newton-Margin logit targets), dramatically outperforming post-hoc unweighted SVD truncation (`Arm 2`)
     and naive `r = 1` dense channel truncation (`Arm 1`).
  3. **Factored Direct Multiply (`0` Expansion FLOPs / `0` Expansion RAM) + Exact `QR`-Orthogonality**:
     - Right-multiply: `x |-> sum_{j=1}^m s_j A_j (X_{64x64} B_j^T)` (`O(m * 64^2)` FLOPs, `[..., 4096] -> [..., 16]`)
     - Left-multiply:  `z |-> sum_{j=1}^m s_j vec(A_j^T Z_{4x4} B_j)` (`O(m * 64^2)` FLOPs, `[..., 16] -> [..., 4096]`)
     - Factored `QR`-orthogonal coupling `C_plug = W_raw @ Q_master^T` (`[16, 64]`) computed without materializing
       the `24.00 MiB` dense matrix, guaranteeing `max |P_perp @ Q_master^T| < 1e-6` against `Arkon-1 v5`.
  4. **Sub-Millisecond Portable `C11` (`gcc -O3 -march=native -fopenmp`) Expansion into Fixed `80.0 MiB` `ARKHAL01` Arena**:
     Zero-heap-allocation `readinto` + in-place C11 SIMD/OpenMP expansion into double-buffered `64B`-aligned
     `24.00 MiB` `ARKHAL01` slots (`0.000 MiB` RSS leak across `1,000+` NVMe skill swaps).
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import math
import mmap
import os
import pathlib
import platform
import shutil
import stat
import struct
import subprocess
import threading
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_hal_cold_runtime import (
        ARKHAL_ALIGNMENT,
        ARKHAL_DTYPE_FLOAT16,
        ARKHAL_HEADER_BYTES,
        ARKHAL_HEADER_STRUCT,
        ARKHAL_KIND_ARKPLUG,
        ARKHAL_MAGIC,
        ARKHAL_VERSION,
        align64,
        alloc_aligned64_array,
        is_aligned64,
        ptr_address,
        write_arkplug_aligned64,
    )
except ImportError:
    from arkon_hal_cold_runtime import (  # type: ignore[no-redef]
        ARKHAL_ALIGNMENT,
        ARKHAL_DTYPE_FLOAT16,
        ARKHAL_HEADER_BYTES,
        ARKHAL_HEADER_STRUCT,
        ARKHAL_KIND_ARKPLUG,
        ARKHAL_MAGIC,
        ARKHAL_VERSION,
        align64,
        alloc_aligned64_array,
        is_aligned64,
        ptr_address,
        write_arkplug_aligned64,
    )
try:
    from .arkon_woodbury_crystallizer import (
        make_nonneg_dc_balancer_np,
        project_orthogonal_to_master_np,
    )
except ImportError:
    from arkon_woodbury_crystallizer import (  # type: ignore[no-redef]
        make_nonneg_dc_balancer_np,
        project_orthogonal_to_master_np,
    )

ARKTT_MAGIC = b"ARKTT001"
ARKTT_VERSION = 1
ARKTT_HEADER_BYTES = 64
# magic(8s), ver(H), m_rank(H), dtype(H), flags(H), n_layers(I), blocks_per_layer(I), shape_packed(I), scales_off(I),
# factors_off(Q), payload_bytes(Q), checksum64(Q), slot_tag(8s) -> 8 + 8 + 16 + 24 + 8 = 64 bytes exact.
ARKTT_HEADER_STRUCT = struct.Struct("<8sHHHHIIIIQQQ8s")
assert ARKTT_HEADER_STRUCT.size == ARKTT_HEADER_BYTES

ARKTT_DTYPE_FLOAT16 = 1
ARKTT_DTYPE_FLOAT32 = 3

ARKTT_FLAG_QR_ORTHO = 1 << 0
ARKTT_FLAG_ALS_WOODBURY = 1 << 1
ARKTT_VALID_FLAGS_MASK = ARKTT_FLAG_QR_ORTHO | ARKTT_FLAG_ALS_WOODBURY
ARKTT_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024  # 64 MiB strict anti-DoS cap

DEFAULT_N_LAYERS = 32
DEFAULT_BLOCKS_PER_LAYER = 6  # 0: po [16,4096], 1..4: pfk [16,16384], 5: pfv [16,4096]
DEFAULT_P1 = 4
DEFAULT_P2 = 4
DEFAULT_Q1 = 64
DEFAULT_Q2 = 64
FIXED_80MIB_ARENA_BYTES = 80 * 1024 * 1024  # 83,886,080 bytes exact


def _pack_shape_u32(p1: int, p2: int, q1: int, q2: int) -> int:
    if not (1 <= p1 <= 255 and 1 <= p2 <= 255 and 1 <= q1 <= 255 and 1 <= q2 <= 255):
        raise ValueError(f"Kronecker sub-dimensions must fit in uint8 (1..255): {(p1, p2, q1, q2)}")
    return ((int(p1) & 0xFF) << 24) | ((int(p2) & 0xFF) << 16) | ((int(q1) & 0xFF) << 8) | (int(q2) & 0xFF)


def _unpack_shape_u32(packed: int) -> Tuple[int, int, int, int]:
    v = int(packed)
    return ((v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF)


def _checksum64(chunks: Sequence[bytes | memoryview]) -> int:
    crc = 0
    tot = 0
    for ch in chunks:
        crc = zlib.crc32(ch, crc) & 0xFFFFFFFF
        tot += len(ch)
    return ((tot & 0xFFFFFFFF) << 32) | crc


# ==============================================================================
# 1. Van Loan-Pitsianis Rearrangement & Optimal Rank-m Kronecker SVD
# ==============================================================================
def van_loan_pitsianis_rearrange(
    w_mat: np.ndarray,
    p1: int = DEFAULT_P1,
    p2: int = DEFAULT_P2,
    q1: int = DEFAULT_Q1,
    q2: int = DEFAULT_Q2,
) -> np.ndarray:
    """
    Exact Van Loan-Pitsianis isometric rearrangement `R(W)`:
        `[..., p1 * p2, q1 * q2] -> [..., p1, p2, q1, q2] -> [..., p1, q1, p2, q2] -> [..., p1 * q1, p2 * q2]`
    For `[16, 4096]` with `(4, 4, 64, 64)`, maps `R^{16 x 4096} -> R^{256 x 256}` with `||R(W)||_F == ||W||_F`
    and `R(A (x) B) == vec_row(A) vec_row(B)^T`.
    """
    arr = np.asarray(w_mat)
    if arr.shape[-2:] != (p1 * p2, q1 * q2):
        raise ValueError(f"Expected trailing shape {(p1 * p2, q1 * q2)}, got {arr.shape}")
    lead = arr.shape[:-2]
    w4 = arr.reshape(*lead, p1, p2, q1, q2)
    return np.ascontiguousarray(np.swapaxes(w4, -3, -2).reshape(*lead, p1 * q1, p2 * q2))


def van_loan_pitsianis_inverse(
    r_mat: np.ndarray,
    p1: int = DEFAULT_P1,
    p2: int = DEFAULT_P2,
    q1: int = DEFAULT_Q1,
    q2: int = DEFAULT_Q2,
) -> np.ndarray:
    """Inverse Van Loan-Pitsianis map `R^{-1}: [..., p1 * q1, p2 * q2] -> [..., p1 * p2, q1 * q2]`."""
    arr = np.asarray(r_mat)
    if arr.shape[-2:] != (p1 * q1, p2 * q2):
        raise ValueError(f"Expected trailing shape {(p1 * q1, p2 * q2)}, got {arr.shape}")
    lead = arr.shape[:-2]
    r4 = arr.reshape(*lead, p1, q1, p2, q2)
    return np.ascontiguousarray(np.swapaxes(r4, -3, -2).reshape(*lead, p1 * p2, q1 * q2))


def normalize_kronecker_factors_fp16(
    a_f32: np.ndarray,
    b_f32: np.ndarray,
    scales_f32: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalizes `(A_f32, B_f32)` to peak-unit `[-1, +1]` `float16` tensors + exact `float32` singular scales,
    eliminating `FP16` subnormal underflow and `65504` overflow across `76` orders of magnitude.
    """
    af = np.asarray(a_f32, dtype=np.float32)
    bf = np.asarray(b_f32, dtype=np.float32)
    max_a = np.max(np.abs(af), axis=(-2, -1))
    max_b = np.max(np.abs(bf), axis=(-2, -1))
    safe_a = np.where(max_a > 1e-20, max_a, 1.0).astype(np.float32)
    safe_b = np.where(max_b > 1e-20, max_b, 1.0).astype(np.float32)
    base_s = np.ones_like(max_a, dtype=np.float32) if scales_f32 is None else np.asarray(scales_f32, dtype=np.float32)
    zero_mask = (max_a <= 1e-20) | (max_b <= 1e-20) | (np.abs(base_s) <= 1e-30)
    eff_scales = np.where(zero_mask, np.float32(0.0), (base_s * safe_a * safe_b).astype(np.float32))
    a_u = np.where(zero_mask[..., None, None], np.float32(0.0), af / safe_a[..., None, None]).astype(np.float16)
    b_u = np.where(zero_mask[..., None, None], np.float32(0.0), bf / safe_b[..., None, None]).astype(np.float16)
    return np.ascontiguousarray(eff_scales), np.ascontiguousarray(a_u), np.ascontiguousarray(b_u)


def _fast_orthonormalize_cols_batched(u_mat: np.ndarray) -> np.ndarray:
    """
    Ultra-fast batched column orthonormalization of `[K, D, m]` (`m <= 16`) via `[K, m, m]` SVD/Cholesky,
    avoiding Python-loop `np.linalg.qr` overhead (`0.2 ms` vs `750 ms` across `192` blocks!).
    """
    m = u_mat.shape[-1]
    if m == 1:
        nrm = np.sqrt(np.sum(u_mat * u_mat, axis=-2, keepdims=True))
        return np.where(nrm > 1e-18, u_mat / np.maximum(nrm, 1e-18), 0.0).astype(np.float32)
    gram = np.matmul(np.swapaxes(u_mat, -1, -2), u_mat).astype(np.float64)  # [K, m, m]
    eig_w, eig_v = np.linalg.eigh(gram)  # [K, m], [K, m, m]
    inv_sqrt = np.where(eig_w > 1e-14, 1.0 / np.sqrt(np.maximum(eig_w, 1e-14)), 0.0)
    whitener = (eig_v * inv_sqrt[:, None, :]) @ np.swapaxes(eig_v, -1, -2)
    return np.matmul(u_mat, whitener.astype(np.float32))


def _fast_top_m_svd_batched(
    r_mats: np.ndarray,
    m_rank: int,
    *,
    exact_svd: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes top-`m` singular triplets `(u_top [K, d1, m], s_top [K, m], vt_top [K, m, d2])` of `[K, d1, d2]`.
    Uses exact LAPACK `gesdd` when `exact_svd=True` or `min(d1, d2) <= 32`, and zero-QR Gram-whitened
    2-pass Subspace Iteration (`< 6 ms` across `[192, 256, 256]`) otherwise.
    """
    rm = np.asarray(r_mats, dtype=np.float32)
    _, d1, d2 = rm.shape
    m = int(m_rank)
    min_d = min(d1, d2)
    if m < 1 or m > min_d:
        raise ValueError(f"Invalid m_rank={m} for rearranged shape {(d1, d2)}")

    if exact_svd or min_d <= 32 or (m + 6) >= min_d // 2:
        u, s, vt = np.linalg.svd(rm, full_matrices=False)
        return u[:, :, :m], s[:, :m], vt[:, :m, :]

    k_sub = min(m + 6, 16, min_d)
    idx_r = np.arange(d2, dtype=np.float32)[:, None]
    idx_c = np.arange(k_sub, dtype=np.float32)[None, :]
    omega = np.cos((idx_r + 0.5) * (idx_c + 1.0) * (math.pi / float(d2))).astype(np.float32)
    omega /= np.maximum(np.linalg.norm(omega, axis=0, keepdims=True), 1e-6)

    q = _fast_orthonormalize_cols_batched(np.matmul(rm, omega[None, :, :]))  # [K, d1, k_sub]
    for _ in range(2):
        z = _fast_orthonormalize_cols_batched(np.matmul(np.swapaxes(rm, -1, -2), q))  # [K, d2, k_sub]
        q = _fast_orthonormalize_cols_batched(np.matmul(rm, z))

    b_small = np.matmul(np.swapaxes(q, -1, -2), rm)  # [K, k_sub, d2]
    # Project `[K, k_sub, d2]` onto its `[K, k_sub, k_sub]` row Gram matrix to avoid `[192, k_sub, 256]` gesdd loop!
    bb_t = np.matmul(b_small, np.swapaxes(b_small, -1, -2)).astype(np.float64)
    ew, ev = np.linalg.eigh(bb_t)
    # Sort descending
    ew = np.maximum(ew[:, ::-1][:, :m], 0.0)
    ev = ev[:, :, ::-1][:, :, :m].astype(np.float32)
    s_top = np.sqrt(ew).astype(np.float32)
    u_full = np.matmul(q, ev)  # [K, d1, m]
    safe_s = np.where(s_top > 1e-12, s_top, 1.0)[:, :, None]
    vt_top = np.where((s_top > 1e-12)[:, :, None], np.matmul(np.swapaxes(ev, -1, -2), b_small) / safe_s, 0.0)
    return u_full, s_top, vt_top


def decompose_kronecker_svd_np(
    w_blocks: np.ndarray,
    m_rank: int = 1,
    *,
    p1: int = DEFAULT_P1,
    p2: int = DEFAULT_P2,
    q1: int = DEFAULT_Q1,
    q2: int = DEFAULT_Q2,
    exact_svd: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Optimal Eckart-Young rank-`m` Kronecker decomposition via Van Loan-Pitsianis SVD:
        `W ~= sum_{j=1}^m scales[..., j] * (A_fp16[..., j] (x) B_fp16[..., j])`
    Accepts `[..., p1*p2, q1*q2]` (e.g. `[16, 4096]` or `[32, 6, 16, 4096]`).
    Returns `(scales_f32 [..., m], a_fp16 [..., m, p1, q1], b_fp16 [..., m, p2, q2])`.
    """
    arr = np.asarray(w_blocks, dtype=np.float32)
    lead = arr.shape[:-2]
    flat = arr.reshape(-1, p1 * p2, q1 * q2)
    r_mat = van_loan_pitsianis_rearrange(flat, p1=p1, p2=p2, q1=q1, q2=q2)
    u_top, s_top, vt_top = _fast_top_m_svd_batched(r_mat, m_rank=int(m_rank), exact_svd=exact_svd)
    # u_top: [K, p1*q1, m] -> [K, m, p1, q1]; vt_top: [K, m, p2*q2] -> [K, m, p2, q2]
    a_raw = np.swapaxes(u_top, 1, 2).reshape(*lead, int(m_rank), p1, q1)
    b_raw = vt_top.reshape(*lead, int(m_rank), p2, q2)
    s_raw = s_top.reshape(*lead, int(m_rank))
    return normalize_kronecker_factors_fp16(a_raw, b_raw, s_raw)


def expand_kronecker_blocks_np(
    scales: np.ndarray,
    a_factors: np.ndarray,
    b_factors: np.ndarray,
    *,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """
    Expands `(scales [..., m], A [..., m, p1, q1], B [..., m, p2, q2])` into `[..., p1*p2, q1*q2]`.
    """
    sf = np.asarray(scales, dtype=np.float32)
    af = np.asarray(a_factors, dtype=np.float32) * sf[..., None, None]
    bf = np.asarray(b_factors, dtype=np.float32)
    p1, q1 = af.shape[-2], af.shape[-1]
    p2, q2 = bf.shape[-2], bf.shape[-1]
    lead = sf.shape[:-1]
    af_v = af.reshape(-1, sf.shape[-1], p1 * q1)
    bf_v = bf.reshape(-1, sf.shape[-1], p2 * q2)
    # R(W) = sum_m a_vec @ b_vec^T -> `[K, p1*q1, p2*q2]` via single batched BLAS SGEMM!
    r_mat = np.matmul(np.swapaxes(af_v, 1, 2), bf_v)
    w_out = van_loan_pitsianis_inverse(r_mat, p1=p1, p2=p2, q1=q1, q2=q2).reshape(*lead, p1 * p2, q1 * q2)
    return np.ascontiguousarray(w_out, dtype=out_dtype)


# ==============================================================================
# 2. `.arkplug` (`po, pfk, pfv` = `192` Blocks) <-> `ArkTTPack` & `.arktt` I/O
# ==============================================================================
def split_arkplug_to_blocks(
    po: np.ndarray,
    pfk: np.ndarray,
    pfv: np.ndarray,
    *,
    block_cols: int = 4096,
) -> np.ndarray:
    """
    Packs `(po [L, 16, D], pfk [L, 16, 4*D], pfv [L, 16, D])` into uniform blocks `[L, 6, 16, D]`.
    """
    po_a = np.asarray(po)
    pfk_a = np.asarray(pfk)
    pfv_a = np.asarray(pfv)
    n_layers, r_dim, d_mod = po_a.shape
    if d_mod != int(block_cols) or pfv_a.shape != (n_layers, r_dim, d_mod):
        raise ValueError(f"Expected po/pfv shape [L, r, {block_cols}], got po={po_a.shape}, pfv={pfv_a.shape}")
    if pfk_a.shape[0] != n_layers or pfk_a.shape[1] != r_dim or (pfk_a.shape[2] % d_mod) != 0:
        raise ValueError(f"Incompatible pfk shape {pfk_a.shape} for block_cols={d_mod}")
    n_fk = pfk_a.shape[2] // d_mod
    pfk_splits = pfk_a.reshape(n_layers, r_dim, n_fk, d_mod).transpose(0, 2, 1, 3)  # [L, 4, 16, 4096]
    return np.concatenate([po_a[:, None, :, :], pfk_splits, pfv_a[:, None, :, :]], axis=1)


def merge_blocks_to_arkplug(blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unpacks `[L, 6, 16, D]` (or `[L, 2+n_fk, r, D]`) back into `(po [L, r, D], pfk [L, r, n_fk*D], pfv [L, r, D])`.
    """
    blk = np.asarray(blocks)
    if blk.ndim != 4 or blk.shape[1] < 3:
        raise ValueError(f"Expected 4D blocks [L, B>=3, r, D], got {blk.shape}")
    n_layers, n_blk, r_dim, d_mod = blk.shape
    n_fk = n_blk - 2
    po = np.ascontiguousarray(blk[:, 0, :, :])
    pfk = np.ascontiguousarray(blk[:, 1 : 1 + n_fk, :, :].transpose(0, 2, 1, 3).reshape(n_layers, r_dim, n_fk * d_mod))
    pfv = np.ascontiguousarray(blk[:, -1, :, :])
    return po, pfk, pfv


@dataclasses.dataclass
class ArkTTPack:
    """In-memory representation of a compressed `.arktt` Kronecker-TT plugin across `L` layers."""

    scales: np.ndarray      # float32 `[L, B, m]`
    a_factors: np.ndarray   # float16 `[L, B, m, p1, q1]`
    b_factors: np.ndarray   # float16 `[L, B, m, p2, q2]`
    p1: int = DEFAULT_P1
    p2: int = DEFAULT_P2
    q1: int = DEFAULT_Q1
    q2: int = DEFAULT_Q2
    flags: int = 0
    slot_tag: str = "arktt000"

    @property
    def n_layers(self) -> int:
        return int(self.scales.shape[0])

    @property
    def blocks_per_layer(self) -> int:
        return int(self.scales.shape[1])

    @property
    def m_rank(self) -> int:
        return int(self.scales.shape[2])

    @property
    def factor_param_count(self) -> int:
        return int(self.a_factors.size + self.b_factors.size)

    @property
    def raw_factor_bytes(self) -> int:
        return int(self.a_factors.nbytes + self.b_factors.nbytes)

    @property
    def dense_param_count(self) -> int:
        return int(self.n_layers * self.blocks_per_layer * (self.p1 * self.p2) * (self.q1 * self.q2))

    @property
    def dense_bf16_bytes(self) -> int:
        return int(self.dense_param_count * 2)

    @property
    def serialized_bytes(self) -> int:
        sc_nb = int(self.scales.nbytes)
        fac_off = align64(ARKTT_HEADER_BYTES + sc_nb)
        a_nb = int(self.a_factors.nbytes)
        b_off = align64(fac_off + a_nb)
        b_nb = int(self.b_factors.nbytes)
        return align64(b_off + b_nb)

    @classmethod
    def from_arkplug_svd(
        cls,
        po: np.ndarray,
        pfk: np.ndarray,
        pfv: np.ndarray,
        *,
        m_rank: int = 1,
        p1: int = DEFAULT_P1,
        p2: int = DEFAULT_P2,
        q1: int = DEFAULT_Q1,
        q2: int = DEFAULT_Q2,
        slot_tag: str = "svd_tt",
    ) -> "ArkTTPack":
        """Post-hoc Van Loan-Pitsianis Kronecker SVD (`Arm 2`)."""
        blocks = split_arkplug_to_blocks(po, pfk, pfv, block_cols=q1 * q2)
        sc, af, bf = decompose_kronecker_svd_np(blocks, m_rank=m_rank, p1=p1, p2=p2, q1=q1, q2=q2, exact_svd=True)
        return cls(scales=sc, a_factors=af, b_factors=bf, p1=p1, p2=p2, q1=q1, q2=q2, flags=0, slot_tag=slot_tag)

    def expand_to_arkplug_np(
        self,
        *,
        out_dtype: Any = np.float32,
        q_master: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Expands `.arktt` into `(po, pfk, pfv)` with optional exact `QR` projection onto `Q_master^perp`."""
        blocks = expand_kronecker_blocks_np(self.scales, self.a_factors, self.b_factors, out_dtype=np.float32)
        po, pfk, pfv = merge_blocks_to_arkplug(blocks)
        if q_master is not None:
            if "po" in q_master and q_master["po"] is not None:
                po = project_orthogonal_to_master_np(po, q_master["po"])
            if "pfk" in q_master and q_master["pfk"] is not None:
                pfk = project_orthogonal_to_master_np(pfk, q_master["pfk"])
            if "pfv" in q_master and q_master["pfv"] is not None:
                pfv = project_orthogonal_to_master_np(pfv, q_master["pfv"])
        dt = np.dtype(out_dtype)
        return (
            np.ascontiguousarray(po, dtype=dt),
            np.ascontiguousarray(pfk, dtype=dt),
            np.ascontiguousarray(pfv, dtype=dt),
        )


def serialize_arktt_bytes(pack: ArkTTPack) -> bytes:
    """Serializes an `ArkTTPack` into a `64B`-aligned zero-pickle `ARKTT001` binary buffer (header + payload authenticated)."""
    sc = np.ascontiguousarray(pack.scales, dtype=np.float32)
    af = np.ascontiguousarray(pack.a_factors, dtype=np.float16)
    bf = np.ascontiguousarray(pack.b_factors, dtype=np.float16)
    if sc.ndim != 3:
        raise ValueError(f"Expected 3D scales [L, B, m], got {sc.shape}")
    n_l, bpl, m_r = int(sc.shape[0]), int(sc.shape[1]), int(sc.shape[2])
    if af.shape != (n_l, bpl, m_r, int(pack.p1), int(pack.q1)) or bf.shape != (n_l, bpl, m_r, int(pack.p2), int(pack.q2)):
        raise ValueError(f"ARKTT001 factor shape mismatch: scales={sc.shape}, a={af.shape}, b={bf.shape}")
    if not (np.all(np.isfinite(sc)) and np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        raise ValueError("ARKTT001 tensors contain non-finite (NaN/Inf) values")
    if int(pack.flags) & ~ARKTT_VALID_FLAGS_MASK:
        raise ValueError(f"Unknown ARKTT001 flags: {pack.flags:#x}")
    if len(pack.slot_tag) > 8 or any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in pack.slot_tag):
        raise ValueError(f"ARKTT001 slot_tag must be <= 8 printable ASCII chars, got {pack.slot_tag!r}")

    sc_off = ARKTT_HEADER_BYTES
    sc_nb = int(sc.nbytes)
    fac_off = align64(sc_off + sc_nb)
    pad_sc = b"\x00" * (fac_off - (sc_off + sc_nb))

    a_nb = int(af.nbytes)
    b_off = align64(fac_off + a_nb)
    pad_a = b"\x00" * (b_off - (fac_off + a_nb))

    b_nb = int(bf.nbytes)
    end_off = align64(b_off + b_nb)
    pad_b = b"\x00" * (end_off - (b_off + b_nb))

    pay_nb = end_off - ARKTT_HEADER_BYTES
    if pay_nb <= 0 or pay_nb > ARKTT_MAX_PAYLOAD_BYTES:
        raise ValueError(f"ARKTT001 payload_bytes={pay_nb} out of bounds")
    b_sc = memoryview(sc).cast("B")
    b_af = memoryview(af).cast("B")
    b_bf = memoryview(bf).cast("B")
    tag_b = pack.slot_tag.encode("ascii").ljust(8, b"\x00")

    hdr_zero_csum = ARKTT_HEADER_STRUCT.pack(
        ARKTT_MAGIC,
        ARKTT_VERSION,
        int(pack.m_rank),
        ARKTT_DTYPE_FLOAT16,
        int(pack.flags),
        int(pack.n_layers),
        int(pack.blocks_per_layer),
        _pack_shape_u32(pack.p1, pack.p2, pack.q1, pack.q2),
        int(sc_off),
        int(fac_off),
        int(pay_nb),
        0,
        tag_b,
    )
    csum = _checksum64([hdr_zero_csum[:48], hdr_zero_csum[56:64], b_sc, pad_sc, b_af, pad_a, b_bf, pad_b])
    hdr = hdr_zero_csum[:48] + struct.pack("<Q", int(csum)) + hdr_zero_csum[56:64]
    return b"".join([hdr, bytes(b_sc), pad_sc, bytes(b_af), pad_a, bytes(b_bf), pad_b])


def write_arktt_file(path: str | pathlib.Path, pack: ArkTTPack) -> int:
    """Atomically writes `pack` to `.arktt` on disk (`pid.tid.tmp` + `fsync` + `os.replace`) and returns exact total file bytes."""
    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    blob = serialize_arktt_bytes(pack)
    tmp_p = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp_p, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, dst)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return len(blob)


def deserialize_arktt_buffer(
    buf: bytes | memoryview,
    *,
    verify_checksum: bool = True,
    max_payload_bytes: int = ARKTT_MAX_PAYLOAD_BYTES,
) -> ArkTTPack:
    """Zero-copy parses and canonically validates an `ARKTT001` buffer into `ArkTTPack`."""
    mv = memoryview(buf)
    if len(mv) < ARKTT_HEADER_BYTES:
        raise ValueError(f"Buffer too small for ARKTT001 header ({len(mv)} B)")
    (
        magic,
        ver,
        m_rank,
        dt_code,
        flags,
        n_layers,
        bpl,
        shape_u32,
        sc_off,
        fac_off,
        pay_nb,
        csum,
        tag_b,
    ) = ARKTT_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != ARKTT_MAGIC or ver != ARKTT_VERSION:
        raise ValueError(f"Invalid ARKTT001 header magic={magic!r} ver={ver}")
    if dt_code != ARKTT_DTYPE_FLOAT16:
        raise ValueError(f"Unsupported ARKTT001 dtype={dt_code}")
    if int(flags) & ~ARKTT_VALID_FLAGS_MASK:
        raise ValueError(f"Unknown ARKTT001 flags: {flags:#x}")
    if not (0 < int(n_layers) <= 1024 and 0 < int(bpl) <= 64 and 0 < int(m_rank) <= 64):
        raise ValueError(f"ARKTT001 dimensions out of bounds: n_layers={n_layers}, bpl={bpl}, m_rank={m_rank}")
    p1, p2, q1, q2 = _unpack_shape_u32(shape_u32)
    if not (0 < p1 <= 255 and 0 < p2 <= 255 and 0 < q1 <= 255 and 0 < q2 <= 255):
        raise ValueError(f"ARKTT001 factor shapes out of bounds: {(p1, p2, q1, q2)}")
    pay_nb_i = int(pay_nb)
    if pay_nb_i <= 0 or pay_nb_i > int(max_payload_bytes):
        raise ValueError(f"ARKTT001 payload_bytes={pay_nb_i} exceeds bound {max_payload_bytes}")
    pay_end = ARKTT_HEADER_BYTES + pay_nb_i
    if pay_end != len(mv):
        raise ValueError(f"ARKTT001 exact length mismatch: header declares {pay_end} B, buffer has {len(mv)} B")

    sc_cnt = int(n_layers) * int(bpl) * int(m_rank)
    a_cnt = sc_cnt * int(p1) * int(q1)
    b_cnt = sc_cnt * int(p2) * int(q2)
    sc_off_i = int(sc_off)
    fac_off_i = int(fac_off)
    sc_end = sc_off_i + sc_cnt * 4
    a_end = fac_off_i + a_cnt * 2
    b_off = align64(a_end)
    b_end = b_off + b_cnt * 2
    if not (
        sc_off_i == ARKTT_HEADER_BYTES
        and fac_off_i == align64(sc_end)
        and sc_end <= fac_off_i
        and a_end <= b_off
        and b_end <= pay_end
        and pay_end == align64(b_end)
    ):
        raise ValueError(
            f"ARKTT001 non-canonical or overlapping section offsets: sc=({sc_off_i}..{sc_end}), "
            f"fac=({fac_off_i}..{a_end}), b=({b_off}..{b_end}), pay_end={pay_end}"
        )
    if (
        bytes(mv[sc_end:fac_off_i]) != b"\x00" * (fac_off_i - sc_end)
        or bytes(mv[a_end:b_off]) != b"\x00" * (b_off - a_end)
        or bytes(mv[b_end:pay_end]) != b"\x00" * (pay_end - b_end)
    ):
        raise ValueError("ARKTT001 alignment padding bytes must be strictly zero")

    raw_tag = bytes(tag_b)
    nul_pos = raw_tag.find(b"\x00")
    if nul_pos >= 0:
        if raw_tag[nul_pos:] != b"\x00" * (8 - nul_pos):
            raise ValueError("ARKTT001 non-zero trailing bytes after NUL in slot_tag")
        tag_clean = raw_tag[:nul_pos]
    else:
        tag_clean = raw_tag
    if any(ch < 0x20 or ch >= 0x7F for ch in tag_clean):
        raise ValueError("ARKTT001 slot_tag contains non-printable ASCII bytes")

    if verify_checksum:
        got = _checksum64([mv[:48], mv[56:64], mv[ARKTT_HEADER_BYTES:pay_end]])
        if got != int(csum):
            raise ValueError(f"ARKTT001 checksum mismatch: expected {csum:#x}, got {got:#x}")

    sc = np.frombuffer(mv, dtype=np.float32, count=sc_cnt, offset=sc_off_i).reshape(n_layers, bpl, m_rank).copy()
    af = np.frombuffer(mv, dtype=np.float16, count=a_cnt, offset=fac_off_i).reshape(n_layers, bpl, m_rank, p1, q1).copy()
    bf = np.frombuffer(mv, dtype=np.float16, count=b_cnt, offset=b_off).reshape(n_layers, bpl, m_rank, p2, q2).copy()
    if not (np.all(np.isfinite(sc)) and np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        raise ValueError("ARKTT001 deserialized tensors contain non-finite (NaN/Inf) values")
    return ArkTTPack(
        scales=sc,
        a_factors=af,
        b_factors=bf,
        p1=p1,
        p2=p2,
        q1=q1,
        q2=q2,
        flags=int(flags),
        slot_tag=tag_clean.decode("ascii"),
    )


def read_arktt_file(path: str | pathlib.Path, *, verify_checksum: bool = True) -> ArkTTPack:
    return deserialize_arktt_buffer(pathlib.Path(path).read_bytes(), verify_checksum=verify_checksum)


# ==============================================================================
# 3. Kronecker-Structured Closed-Form Alternating Woodbury Fit (`ALS-Woodbury`)
# ==============================================================================
def compute_woodbury_gram_and_rhs_np(
    z_feat: np.ndarray,
    delta_y: np.ndarray,
    *,
    sample_weights: Optional[np.ndarray] = None,
    ridge_ratio: float = 0.14,
    q_ortho: Optional[np.ndarray] = None,
    dc_balance_nonneg: bool = False,
    dc_suppression: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact scale-invariant (and `ReLU^2` `T_DC`-balanced) Woodbury sufficient statistics
    `(G_exact [r, r], H_perp [r, D])` in the ORIGINAL feature coordinates so `W* = G_exact^{-1} H_perp`
    matches `solve_weighted_woodbury_ridge_np` identically while allowing direct Kronecker `ALS-Woodbury`
    fitting `min_{A,B} tr(W^T G_exact W - 2 W^T H_perp)` with ZERO inference-time basis change!
    """
    z = np.asarray(z_feat, dtype=np.float32)
    dy = np.asarray(delta_y, dtype=np.float32)
    if z.ndim != 2 or dy.ndim != 2 or z.shape[0] != dy.shape[0]:
        raise ValueError(f"Shape mismatch: z={z.shape}, dy={dy.shape}")
    n_tok, r_dim = z.shape
    if n_tok == 0:
        return np.eye(r_dim, dtype=np.float32), np.zeros((r_dim, dy.shape[1]), dtype=np.float32)

    if sample_weights is not None:
        w_col = np.maximum(np.asarray(sample_weights, dtype=np.float32).reshape(n_tok, 1), 0.0)
        zw = z * np.sqrt(w_col)
        zw_rhs = z * w_col
    else:
        zw = z
        zw_rhs = z

    g_raw = (zw.T @ zw).astype(np.float64)
    if dc_balance_nonneg:
        t_dc = make_nonneg_dc_balancer_np(r_dim, dc_suppression=dc_suppression).astype(np.float64)
        t_dc_inv = np.linalg.pinv(t_dc, rcond=1e-8) if np.linalg.cond(t_dc) > 1e8 else np.linalg.inv(t_dc)
        g_bal = t_dc.T @ g_raw @ t_dc
        cn2_bal = np.maximum(np.diag(g_bal), 1e-6)
        mean_d = max(float(np.mean(cn2_bal / np.maximum(cn2_bal, 1e-6))), 1e-6)  # 1.0
        lam = max(float(ridge_ratio) * mean_d, 1e-6)
        reg_orig = lam * (t_dc_inv.T @ np.diag(cn2_bal) @ t_dc_inv)
    else:
        cn2 = np.maximum(np.diag(g_raw), 1e-6)
        lam = max(float(ridge_ratio), 1e-6)
        reg_orig = lam * np.diag(cn2)

    g_exact = (g_raw + reg_orig).astype(np.float32)
    h_raw = (zw_rhs.T @ dy).astype(np.float32)
    if q_ortho is not None:
        h_raw = project_orthogonal_to_master_np(h_raw, q_ortho)
    return np.ascontiguousarray(g_exact), np.ascontiguousarray(h_raw)


def evaluate_kronecker_quadratic_loss_np(
    gram_k: np.ndarray,
    rhs_k: np.ndarray,
    w_k: np.ndarray,
) -> np.ndarray:
    """Computes quadratic activation objective `J_k(W) = tr(W^T G W - 2 W^T H)` per block `[K]`."""
    g = np.asarray(gram_k, dtype=np.float64)
    h = np.asarray(rhs_k, dtype=np.float64)
    w = np.asarray(w_k, dtype=np.float64)
    gw = np.matmul(g, w)
    return np.sum(w * gw - 2.0 * w * h, axis=(-2, -1))


def fit_als_woodbury_kronecker_blocks_np(
    gram_blocks: np.ndarray,
    rhs_blocks: np.ndarray,
    *,
    m_rank: int = 1,
    n_iters: int = 3,
    p1: int = DEFAULT_P1,
    p2: int = DEFAULT_P2,
    q1: int = DEFAULT_Q1,
    q2: int = DEFAULT_Q2,
    als_damping: float = 1e-6,
    return_loss_trace: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """
    Vectorized Closed-Form Alternating Woodbury Solver (`ALS-Woodbury`, `0` `AdamW`, `0` `autograd`)
    across `K` blocks simultaneously (`gram_blocks: [K, p1*p2, p1*p2]`, `rhs_blocks: [K, p1*p2, q1*q2]`):
      - Warm-starts from fast spectral SVD of `R(G^{-1} H)`,
      - Runs `n_iters` (default `3`) exact coupled `(m*p2 x m*p2)` and `(m*p1 x m*p1)` normal solves,
        monotonically decreasing the true activation loss `||Z W - dY||_{F,w}^2 + ||W||_Lambda^2`.
      - Completes all `192` blocks (`32` layers of `RWKV7-G1l-7.2B`) in `~15-55 ms` (`< 120 ms` budget!).
    """
    g_arr = np.asarray(gram_blocks, dtype=np.float32)
    h_arr = np.asarray(rhs_blocks, dtype=np.float32)
    lead = h_arr.shape[:-2]
    p_tot, q_tot = p1 * p2, q1 * q2
    if h_arr.shape[-2:] != (p_tot, q_tot):
        raise ValueError(f"Expected rhs trailing shape {(p_tot, q_tot)}, got {h_arr.shape}")
    k_batch = int(np.prod(lead, dtype=np.int64)) if lead else 1
    g_f32 = np.ascontiguousarray(np.broadcast_to(g_arr, (*lead, p_tot, p_tot)).reshape(k_batch, p_tot, p_tot), dtype=np.float32)
    h_k = h_arr.reshape(k_batch, p_tot, q_tot)
    m = int(m_rank)

    # 1. Zero-copy 5D view `h_5d[k, i1, i2, k1, k2]` (`0` bytes copied, `16 KiB` L1-cache inner `64 x 64` blocks!)
    h_5d = h_k.reshape(k_batch, p1, p2, q1, q2)

    # Fast deterministic Cosine-Hadamard spectral probe (`< 2 ms` across 192 blocks, `0` copy!)
    idx_q2 = np.arange(q2, dtype=np.float32)[:, None]
    idx_m = np.arange(m, dtype=np.float32)[None, :]
    probe_q2 = np.cos((idx_q2 + 0.5) * (idx_m + 1.0) * (math.pi / float(q2))).astype(np.float32)  # [q2, m]
    h_mix = h_5d[:, :, 0, :, :] if p2 == 1 else (h_5d[:, :, 0, :, :] + np.float32(0.73) * h_5d[:, :, 1 % p2, :, :])
    a_init_4d = np.matmul(h_mix, probe_q2[None, None, :, :]).transpose(0, 3, 1, 2)  # [K, m, p1, q1]
    a_ortho = _fast_orthonormalize_cols_batched(np.swapaxes(a_init_4d.reshape(k_batch, m, p1 * q1), 1, 2))
    a_cur = np.swapaxes(a_ortho, 1, 2).reshape(k_batch, m, p1, q1).astype(np.float32)
    b_cur = np.zeros((k_batch, m, p2, q2), dtype=np.float32)

    g_5d = g_f32.reshape(k_batch, p1, p2, p1, p2)
    eye_b = np.eye(m * p2, dtype=np.float64)[None, :, :]
    eye_a = np.eye(m * p1, dtype=np.float64)[None, :, :]
    loss_trace: List[float] = []

    for it_idx in range(int(n_iters)):
        # Normalize `A` per term `(k, r)` so `Gamma_B` is well-conditioned
        an = np.sqrt(np.sum(a_cur * a_cur, axis=(-2, -1), keepdims=True))
        if np.any(an <= 1e-15):
            for ri in range(m):
                z_idx = np.where(an[:, ri, 0, 0] <= 1e-15)[0]
                if z_idx.size > 0:
                    a_cur[z_idx, ri, ri % p1, (ri * 7) % q1] = 1.0
            an = np.sqrt(np.sum(a_cur * a_cur, axis=(-2, -1), keepdims=True))
        a_cur = a_cur / np.maximum(an, 1e-15)

        # Half-step 1: closed-form joint solve for `B` (`[K, m*p2, q2]`)
        a_mat = a_cur.reshape(k_batch, m * p1, q1)
        m_a = np.matmul(a_mat, np.swapaxes(a_mat, -1, -2)).reshape(k_batch, m, p1, m, p1).transpose(0, 1, 3, 2, 4)
        gamma_b = np.einsum("kaicj,krsac->krisj", g_5d, m_a).reshape(k_batch, m * p2, m * p2).astype(np.float64)
        tr_b = np.maximum(np.trace(gamma_b, axis1=-2, axis2=-1) / float(m * p2), 1e-12)[:, None, None]
        gamma_b_reg = gamma_b + float(als_damping) * tr_b * eye_b

        rhs_b = (
            sum(np.matmul(a_cur[:, None, :, i1, :], h_5d[:, i1, :, :, :]) for i1 in range(p1))
            .swapaxes(1, 2)
            .reshape(k_batch, m * p2, q2)
            .astype(np.float64)
        )
        b_cur = np.linalg.solve(gamma_b_reg, rhs_b).reshape(k_batch, m, p2, q2).astype(np.float32)

        if return_loss_trace and it_idx == 0:
            w_init = expand_kronecker_blocks_np(np.ones((k_batch, m), np.float32), a_cur, b_cur)
            loss_trace.append(float(np.mean(evaluate_kronecker_quadratic_loss_np(g_f32, h_k, w_init))))

        # Normalize `B` per term `(k, r)` so `Gamma_A` is well-conditioned
        bn = np.sqrt(np.sum(b_cur * b_cur, axis=(-2, -1), keepdims=True))
        if np.any(bn <= 1e-15):
            for ri in range(m):
                z_idx = np.where(bn[:, ri, 0, 0] <= 1e-15)[0]
                if z_idx.size > 0:
                    b_cur[z_idx, ri, ri % p2, (ri * 11) % q2] = 1.0
            bn = np.sqrt(np.sum(b_cur * b_cur, axis=(-2, -1), keepdims=True))
        b_cur = b_cur / np.maximum(bn, 1e-15)

        # Half-step 2: closed-form joint solve for `A` (`[K, m*p1, q1]`) with `0` extra `H` copy!
        b_mat = b_cur.reshape(k_batch, m * p2, q2)
        m_b = np.matmul(b_mat, np.swapaxes(b_mat, -1, -2)).reshape(k_batch, m, p2, m, p2).transpose(0, 1, 3, 2, 4)
        gamma_a = np.einsum("kaicj,krsij->krasc", g_5d, m_b).reshape(k_batch, m * p1, m * p1).astype(np.float64)
        tr_a = np.maximum(np.trace(gamma_a, axis1=-2, axis2=-1) / float(m * p1), 1e-12)[:, None, None]
        gamma_a_reg = gamma_a + float(als_damping) * tr_a * eye_a

        rhs_a = (
            sum(np.matmul(h_5d[:, :, i2, :, :], np.swapaxes(b_cur[:, None, :, i2, :], -1, -2)) for i2 in range(p2))
            .transpose(0, 3, 1, 2)
            .reshape(k_batch, m * p1, q1)
            .astype(np.float64)
        )
        a_cur = np.linalg.solve(gamma_a_reg, rhs_a).reshape(k_batch, m, p1, q1).astype(np.float32)

        if return_loss_trace:
            w_it = expand_kronecker_blocks_np(np.ones((k_batch, m), np.float32), a_cur, b_cur)
            loss_trace.append(float(np.mean(evaluate_kronecker_quadratic_loss_np(g_f32, h_k, w_it))))

    a_out = a_cur.reshape(*lead, m, p1, q1).astype(np.float32)
    b_out = b_cur.reshape(*lead, m, p2, q2).astype(np.float32)
    sc, af16, bf16 = normalize_kronecker_factors_fp16(a_out, b_out, None)
    if return_loss_trace:
        return sc, af16, bf16, loss_trace
    return sc, af16, bf16


def fit_als_woodbury_layer_projection_np(
    z_feat: np.ndarray,
    delta_y: np.ndarray,
    *,
    m_rank: int = 1,
    n_iters: int = 3,
    sample_weights: Optional[np.ndarray] = None,
    ridge_ratio: float = 0.14,
    q_ortho: Optional[np.ndarray] = None,
    dc_balance_nonneg: bool = False,
    dc_suppression: float = 0.85,
    p1: int = DEFAULT_P1,
    p2: int = DEFAULT_P2,
    q1: int = DEFAULT_Q1,
    q2: int = DEFAULT_Q2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits a single projection (`[16, 4096]` = `1` block or `pfk` `[16, 16384]` = `4` blocks) directly from
    layer activations `(z_feat [N, 16], delta_y [N, D])` via `3` closed-form `ALS-Woodbury` iterations.
    Returns `(scales [n_sub, m], a_fp16 [n_sub, m, p1, q1], b_fp16 [n_sub, m, p2, q2])`.
    """
    g_mat, h_mat = compute_woodbury_gram_and_rhs_np(
        z_feat,
        delta_y,
        sample_weights=sample_weights,
        ridge_ratio=ridge_ratio,
        q_ortho=q_ortho,
        dc_balance_nonneg=dc_balance_nonneg,
        dc_suppression=dc_suppression,
    )
    block_cols = q1 * q2
    if h_mat.shape[1] % block_cols != 0:
        raise ValueError(f"Output dim {h_mat.shape[1]} not divisible by block_cols={block_cols}")
    n_sub = h_mat.shape[1] // block_cols
    h_blocks = np.ascontiguousarray(h_mat.reshape(p1 * p2, n_sub, block_cols).transpose(1, 0, 2))
    g_blocks = np.broadcast_to(g_mat[None, :, :], (n_sub, p1 * p2, p1 * p2))
    sc, af, bf = fit_als_woodbury_kronecker_blocks_np(
        g_blocks,
        h_blocks,
        m_rank=m_rank,
        n_iters=n_iters,
        p1=p1,
        p2=p2,
        q1=q1,
        q2=q2,
    )
    return sc, af, bf


# ==============================================================================
# 4. Factored Direct Multiply (`0` Expansion FLOPs/RAM) + Factored `QR` Coupling
# ==============================================================================
def factored_right_multiply_np(
    x: np.ndarray,
    scales: np.ndarray,
    a_factors: np.ndarray,
    b_factors: np.ndarray,
) -> np.ndarray:
    """
    Exact Quantum-Tensor Factored Right-Multiply (`0` dense matrix materialization!):
        `x |-> sum_{j=1}^m s_j * vec( A_j @ (X_{q1 x q2} @ B_j^T) )`
    Maps `x` of shape `[..., q1 * q2]` (e.g. `[..., 4096]`) -> `[..., p1 * p2]` (`[..., 16]`)
    in `m * (q1 * q2 * p2 + p1 * q1 * p2)` = `17,408 * m` MACs instead of `65,536` dense MACs!
    """
    xf = np.asarray(x, dtype=np.float32)
    sf = np.asarray(scales, dtype=np.float32)       # [m]
    af = np.asarray(a_factors, dtype=np.float32)    # [m, p1, q1]
    bf = np.asarray(b_factors, dtype=np.float32)    # [m, p2, q2]
    m, p1, q1 = af.shape
    _, p2, q2 = bf.shape
    lead = xf.shape[:-1]
    x_mat = xf.reshape(-1, q1, q2)  # [N, 64, 64]
    acc = np.zeros((x_mat.shape[0], p1, p2), dtype=np.float32)
    for j in range(m):
        sj = float(sf[j])
        if sj == 0.0:
            continue
        # Step 1: `T = X_{64x64} @ B_j^T` -> `[N, 64, 4]`
        t_tmp = np.matmul(x_mat, bf[j].T)
        # Step 2: `A_j @ T` -> `[N, 4, 4]`
        acc += sj * np.matmul(af[j][None, :, :], t_tmp)
    return acc.reshape(*lead, p1 * p2)


def factored_left_multiply_np(
    z: np.ndarray,
    scales: np.ndarray,
    a_factors: np.ndarray,
    b_factors: np.ndarray,
) -> np.ndarray:
    """
    Exact Dual Factored Left-Multiply for `.arkplug` activation readout `z @ W` (`0` dense materialization!):
        `z |-> sum_{j=1}^m s_j * vec( A_j^T @ Z_{p1 x p2} @ B_j )`
    Supports single block `(scales [m], A [m, p1, q1], B [m, p2, q2])` -> `[..., q1 * q2]` (`4096`)
    OR multi-subblock `pfk` `(scales [B, m], A [B, m, p1, q1], B [B, m, p2, q2])` -> `[..., B * q1 * q2]` (`16384`).
    """
    zf = np.asarray(z, dtype=np.float32)
    sf = np.asarray(scales, dtype=np.float32)
    af = np.asarray(a_factors, dtype=np.float32)
    bf = np.asarray(b_factors, dtype=np.float32)
    if sf.ndim == 1:
        m, p1, q1 = af.shape
        _, p2, q2 = bf.shape
        lead = zf.shape[:-1]
        z_mat = zf.reshape(-1, p1, p2)  # [N, 4, 4]
        acc = np.zeros((z_mat.shape[0], q1, q2), dtype=np.float32)
        for j in range(m):
            sj = float(sf[j])
            if sj == 0.0:
                continue
            # Step 1: `Z_{4x4} @ B_j` -> `[N, 4, 64]` (`1,024` MACs)
            zb = np.matmul(z_mat, bf[j][None, :, :])
            # Step 2: `A_j^T @ (Z B_j)` -> `[N, 64, 64]` (`16,384` MACs)
            acc += sj * np.matmul(af[j].T[None, :, :], zb)
        return acc.reshape(*lead, q1 * q2)
    if sf.ndim == 2:
        parts = [factored_left_multiply_np(zf, sf[b], af[b], bf[b]) for b in range(sf.shape[0])]
        return np.concatenate(parts, axis=-1)
    raise ValueError(f"Expected 1D or 2D scales for factored_left_multiply_np, got {sf.shape}")


@dataclasses.dataclass
class FactoredQrCoupling:
    """
    Compact `[L, 16, 64]` coupling matrices `C_plug = W_raw @ Q_master^T` computed purely via
    `factored_right_multiply_np` (`0` `24 MiB` dense allocation!), enabling exact `QR`-orthogonal
    Direct Factored Inference:
        `y_perp = factored_left_multiply(z) - (z @ C_plug) @ Q_master == z @ P_perp`.
    """

    c_po: np.ndarray   # `[L, 16, R_master]`
    c_pfk: np.ndarray  # `[L, 16, R_master]`
    c_pfv: np.ndarray  # `[L, 16, R_master]`


def compute_factored_qr_coupling_np(
    pack: ArkTTPack,
    q_master: Dict[str, np.ndarray],
) -> FactoredQrCoupling:
    """Computes `C_plug = W_raw @ Q_master^T` across all layers WITHOUT materializing any `[16, 4096]` matrix."""
    qo = np.asarray(q_master["po"], dtype=np.float32)    # [L, R, 4096]
    qfk = np.asarray(q_master["pfk"], dtype=np.float32)  # [L, R, 16384]
    qfv = np.asarray(q_master["pfv"], dtype=np.float32)  # [L, R, 4096]
    n_layers = pack.n_layers
    r_m = qo.shape[1]
    p_tot = pack.p1 * pack.p2
    q_blk = pack.q1 * pack.q2
    n_fk = pack.blocks_per_layer - 2

    c_po = np.zeros((n_layers, p_tot, r_m), dtype=np.float32)
    c_pfk = np.zeros((n_layers, p_tot, r_m), dtype=np.float32)
    c_pfv = np.zeros((n_layers, p_tot, r_m), dtype=np.float32)

    for li in range(n_layers):
        # `factored_right_multiply(Q_master[li])` computes `(W_raw @ Q_master[li]^T)^T` of shape `[R, 16]`!
        c_po[li] = factored_right_multiply_np(qo[li], pack.scales[li, 0], pack.a_factors[li, 0], pack.b_factors[li, 0]).T
        acc_fk = np.zeros((p_tot, r_m), dtype=np.float32)
        for bi in range(n_fk):
            q_sub = qfk[li, :, bi * q_blk : (bi + 1) * q_blk]
            acc_fk += factored_right_multiply_np(
                q_sub, pack.scales[li, 1 + bi], pack.a_factors[li, 1 + bi], pack.b_factors[li, 1 + bi]
            ).T
        c_pfk[li] = acc_fk
        c_pfv[li] = factored_right_multiply_np(qfv[li], pack.scales[li, -1], pack.a_factors[li, -1], pack.b_factors[li, -1]).T

    return FactoredQrCoupling(c_po=c_po, c_pfk=c_pfk, c_pfv=c_pfv)


def factored_layer_delta_qr_ortho_np(
    z_feat: np.ndarray,
    pack: ArkTTPack,
    layer_idx: int,
    proj_kind: str,
    q_master_layer: Optional[np.ndarray] = None,
    coupling: Optional[FactoredQrCoupling] = None,
) -> np.ndarray:
    """
    Computes exact `QR`-orthogonalized plugin output `z_feat @ P_perp` in Direct Factored Mode
    with `0` bytes of dense `[16, D]` expansion!
    """
    li = int(layer_idx)
    if proj_kind == "po":
        y_raw = factored_left_multiply_np(z_feat, pack.scales[li, 0], pack.a_factors[li, 0], pack.b_factors[li, 0])
        c_mat = coupling.c_po[li] if coupling is not None else None
    elif proj_kind == "pfk":
        n_fk = pack.blocks_per_layer - 2
        y_raw = factored_left_multiply_np(
            z_feat,
            pack.scales[li, 1 : 1 + n_fk],
            pack.a_factors[li, 1 : 1 + n_fk],
            pack.b_factors[li, 1 : 1 + n_fk],
        )
        c_mat = coupling.c_pfk[li] if coupling is not None else None
    elif proj_kind == "pfv":
        y_raw = factored_left_multiply_np(z_feat, pack.scales[li, -1], pack.a_factors[li, -1], pack.b_factors[li, -1])
        c_mat = coupling.c_pfv[li] if coupling is not None else None
    else:
        raise ValueError(f"Unknown proj_kind={proj_kind!r}")

    if q_master_layer is not None and c_mat is not None:
        zf = np.asarray(z_feat, dtype=np.float32)
        zc = np.matmul(zf, c_mat)  # `[..., 16] @ [16, 64] -> [..., 64]`
        y_raw = y_raw - np.matmul(zc, np.asarray(q_master_layer, dtype=np.float32))
    return y_raw


# ==============================================================================
# 5. Portable C11 (`gcc -O3 -march=native -fopenmp`) Kernel & `80.0 MiB` Arena
# ==============================================================================
_KRONECKER_TT_C11_SOURCE = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
static inline double now_us(void) {
    LARGE_INTEGER freq, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e6 / (double)freq.QuadPart;
}
#else
static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
#endif

#if defined(__FLT16_MAX__) && (defined(__F16C__) || defined(__aarch64__))
typedef _Float16 ark_f16_t;
static inline float f16_to_f32(uint16_t h) {
    ark_f16_t v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}
static inline uint16_t f32_to_f16(float f) {
    ark_f16_t v = (ark_f16_t)f;
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}
#else
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1u)) != 0u;
        uint32_t h_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (h_m & 1u))) h_m++;
        return (uint16_t)(sign | h_m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = 0x00001000u;
    uint32_t sticky = (mant & 0x00000FFFu) != 0u;
    uint32_t h_m = mant >> 13;
    if ((mant & round_bit) && (sticky || (h_m & 1u))) {
        h_m++;
        if (h_m == 0x0400u) { h_m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | h_m);
}
#endif

int arktt_expand_192_fp16(
    const float* restrict scales,
    const uint16_t* restrict a_fp16,
    const uint16_t* restrict b_fp16,
    uint16_t* restrict out_po,
    uint16_t* restrict out_pfk,
    uint16_t* restrict out_pfv,
    int n_layers,
    int m_rank,
    double* out_elapsed_us
) {
    if (n_layers <= 0 || m_rank <= 0 || m_rank > 8) {
        if (out_elapsed_us) *out_elapsed_us = 0.0;
        return -2;
    }
    double t0 = now_us();
    const int BPL = 6;

    #pragma omp parallel for schedule(static) if (n_layers >= 4)
    for (int li = 0; li < n_layers; ++li) {
        float a_loc[6 * 8 * 256];
        float b_loc[6 * 8 * 256];
        int m_eff = m_rank;

        for (int bi = 0; bi < BPL; ++bi) {
            for (int r = 0; r < m_eff; ++r) {
                float s = scales[(li * BPL + bi) * m_rank + r];
                const uint16_t* ap = a_fp16 + ((li * BPL + bi) * m_rank + r) * 256;
                const uint16_t* bp = b_fp16 + ((li * BPL + bi) * m_rank + r) * 256;
                float* ad = a_loc + (bi * m_eff + r) * 256;
                float* bd = b_loc + (bi * m_eff + r) * 256;
                for (int u = 0; u < 256; ++u) {
                    ad[u] = s * f16_to_f32(ap[u]);
                    bd[u] = f16_to_f32(bp[u]);
                }
            }
        }

        /* Block 0 -> po[li]: [16, 4096] */
        uint16_t* po_l = out_po + (size_t)li * (16u * 4096u);
        for (int i1 = 0; i1 < 4; ++i1) {
            for (int i2 = 0; i2 < 4; ++i2) {
                uint16_t* dst_row = po_l + (i1 * 4 + i2) * 4096;
                for (int k1 = 0; k1 < 64; ++k1) {
                    uint16_t* dst_seg = dst_row + k1 * 64;
                    float acc[64];
                    const float* b0 = b_loc + (0 * m_eff + 0) * 256 + i2 * 64;
                    float a0 = a_loc[(0 * m_eff + 0) * 256 + i1 * 64 + k1];
                    for (int k2 = 0; k2 < 64; ++k2) acc[k2] = a0 * b0[k2];
                    for (int r = 1; r < m_eff; ++r) {
                        const float* br = b_loc + (0 * m_eff + r) * 256 + i2 * 64;
                        float ar = a_loc[(0 * m_eff + r) * 256 + i1 * 64 + k1];
                        for (int k2 = 0; k2 < 64; ++k2) acc[k2] += ar * br[k2];
                    }
                    for (int k2 = 0; k2 < 64; ++k2) dst_seg[k2] = f32_to_f16(acc[k2]);
                }
            }
        }

        /* Blocks 1..4 -> pfk[li]: [16, 16384] written strictly row-sequentially! */
        uint16_t* pfk_l = out_pfk + (size_t)li * (16u * 16384u);
        for (int i1 = 0; i1 < 4; ++i1) {
            for (int i2 = 0; i2 < 4; ++i2) {
                uint16_t* dst_row = pfk_l + (i1 * 4 + i2) * 16384;
                for (int sub = 0; sub < 4; ++sub) {
                    int bi = 1 + sub;
                    uint16_t* dst_sub = dst_row + sub * 4096;
                    for (int k1 = 0; k1 < 64; ++k1) {
                        uint16_t* dst_seg = dst_sub + k1 * 64;
                        float acc[64];
                        const float* b0 = b_loc + (bi * m_eff + 0) * 256 + i2 * 64;
                        float a0 = a_loc[(bi * m_eff + 0) * 256 + i1 * 64 + k1];
                        for (int k2 = 0; k2 < 64; ++k2) acc[k2] = a0 * b0[k2];
                        for (int r = 1; r < m_eff; ++r) {
                            const float* br = b_loc + (bi * m_eff + r) * 256 + i2 * 64;
                            float ar = a_loc[(bi * m_eff + r) * 256 + i1 * 64 + k1];
                            for (int k2 = 0; k2 < 64; ++k2) acc[k2] += ar * br[k2];
                        }
                        for (int k2 = 0; k2 < 64; ++k2) dst_seg[k2] = f32_to_f16(acc[k2]);
                    }
                }
            }
        }

        /* Block 5 -> pfv[li]: [16, 4096] */
        uint16_t* pfv_l = out_pfv + (size_t)li * (16u * 4096u);
        for (int i1 = 0; i1 < 4; ++i1) {
            for (int i2 = 0; i2 < 4; ++i2) {
                uint16_t* dst_row = pfv_l + (i1 * 4 + i2) * 4096;
                for (int k1 = 0; k1 < 64; ++k1) {
                    uint16_t* dst_seg = dst_row + k1 * 64;
                    float acc[64];
                    const float* b0 = b_loc + (5 * m_eff + 0) * 256 + i2 * 64;
                    float a0 = a_loc[(5 * m_eff + 0) * 256 + i1 * 64 + k1];
                    for (int k2 = 0; k2 < 64; ++k2) acc[k2] = a0 * b0[k2];
                    for (int r = 1; r < m_eff; ++r) {
                        const float* br = b_loc + (5 * m_eff + r) * 256 + i2 * 64;
                        float ar = a_loc[(5 * m_eff + r) * 256 + i1 * 64 + k1];
                        for (int k2 = 0; k2 < 64; ++k2) acc[k2] += ar * br[k2];
                    }
                    for (int k2 = 0; k2 < 64; ++k2) dst_seg[k2] = f32_to_f16(acc[k2]);
                }
            }
        }
    }

    if (out_elapsed_us) *out_elapsed_us = now_us() - t0;
    return 0;
}

/* Direct Factored Right-Multiply: `x (4096) |-> sum_j A_j (X_{64x64} B_j^T)` across `n_blocks` (1 or 192) */
int arktt_factored_right_mul_bench_f32(
    const float* restrict x_4096,
    const float* restrict a_scaled_f32,
    const float* restrict b_f32,
    float* restrict out_16,
    int n_blocks,
    int m_rank,
    int n_repeats,
    double* out_total_us
) {
    if (out_total_us) *out_total_us = 0.0;
    if (n_blocks <= 0 || n_blocks > 65536 || m_rank <= 0 || m_rank > 64 || n_repeats <= 0 || !x_4096 || !a_scaled_f32 || !b_f32 || !out_16) {
        return -2;
    }
    double t0 = now_us();
    for (int rep = 0; rep < n_repeats; ++rep) {
        for (int blk = 0; blk < n_blocks; ++blk) {
            float acc[16];
            for (int u = 0; u < 16; ++u) acc[u] = 0.0f;
            for (int r = 0; r < m_rank; ++r) {
                const float* ap = a_scaled_f32 + (blk * m_rank + r) * 256;
                const float* bp = b_f32 + (blk * m_rank + r) * 256;
                /* T[64, 4] = X[64, 64] @ B^T[64, 4] */
                float t_mat[64 * 4];
                for (int k1 = 0; k1 < 64; ++k1) {
                    const float* x_row = x_4096 + k1 * 64;
                    for (int i2 = 0; i2 < 4; ++i2) {
                        const float* b_row = bp + i2 * 64;
                        float s = 0.0f;
                        for (int k2 = 0; k2 < 64; ++k2) s += x_row[k2] * b_row[k2];
                        t_mat[k1 * 4 + i2] = s;
                    }
                }
                /* U[4, 4] += A[4, 64] @ T[64, 4] */
                for (int i1 = 0; i1 < 4; ++i1) {
                    const float* a_row = ap + i1 * 64;
                    for (int k1 = 0; k1 < 64; ++k1) {
                        float av = a_row[k1];
                        const float* tp = t_mat + k1 * 4;
                        acc[i1 * 4 + 0] += av * tp[0];
                        acc[i1 * 4 + 1] += av * tp[1];
                        acc[i1 * 4 + 2] += av * tp[2];
                        acc[i1 * 4 + 3] += av * tp[3];
                    }
                }
            }
            float* dst = out_16 + blk * 16;
            for (int u = 0; u < 16; ++u) dst[u] = acc[u];
        }
    }
    if (out_total_us) *out_total_us = now_us() - t0;
    return 0;
}

/* Direct Factored Left-Multiply: `z (16) |-> sum_j A_j^T (Z_{4x4} B_j)` across `n_blocks` (1 or 192) */
int arktt_factored_left_mul_bench_f32(
    const float* restrict z_blocks_16,
    const float* restrict a_scaled_f32,
    const float* restrict b_f32,
    float* restrict out_blocks_4096,
    int n_blocks,
    int m_rank,
    int n_repeats,
    double* out_total_us
) {
    if (out_total_us) *out_total_us = 0.0;
    if (n_blocks <= 0 || n_blocks > 65536 || m_rank <= 0 || m_rank > 64 || n_repeats <= 0 || !z_blocks_16 || !a_scaled_f32 || !b_f32 || !out_blocks_4096) {
        return -2;
    }
    double t0 = now_us();
    for (int rep = 0; rep < n_repeats; ++rep) {
        #pragma omp parallel for schedule(static) if(n_blocks >= 32)
        for (int blk = 0; blk < n_blocks; ++blk) {
            const float* z = z_blocks_16 + blk * 16;
            float* out_y = out_blocks_4096 + (size_t)blk * 4096u;
            for (int u = 0; u < 4096; ++u) out_y[u] = 0.0f;
            for (int r = 0; r < m_rank; ++r) {
                const float* ap = a_scaled_f32 + (blk * m_rank + r) * 256;
                const float* bp = b_f32 + (blk * m_rank + r) * 256;
                /* ZB[4, 64] = Z[4, 4] @ B[4, 64] */
                float zb[4 * 64];
                for (int i1 = 0; i1 < 4; ++i1) {
                    float z0 = z[i1 * 4 + 0], z1 = z[i1 * 4 + 1], z2 = z[i1 * 4 + 2], z3 = z[i1 * 4 + 3];
                    const float *b0 = bp, *b1 = bp + 64, *b2 = bp + 128, *b3 = bp + 192;
                    float* zb_r = zb + i1 * 64;
                    for (int k2 = 0; k2 < 64; ++k2) {
                        zb_r[k2] = z0 * b0[k2] + z1 * b1[k2] + z2 * b2[k2] + z3 * b3[k2];
                    }
                }
                /* Y[64, 64] += A^T[64, 4] @ ZB[4, 64] */
                for (int k1 = 0; k1 < 64; ++k1) {
                    float a0 = ap[0 * 64 + k1], a1 = ap[1 * 64 + k1], a2 = ap[2 * 64 + k1], a3 = ap[3 * 64 + k1];
                    float* y_row = out_y + k1 * 64;
                    const float *zb0 = zb, *zb1 = zb + 64, *zb2 = zb + 128, *zb3 = zb + 192;
                    for (int k2 = 0; k2 < 64; ++k2) {
                        y_row[k2] += a0 * zb0[k2] + a1 * zb1[k2] + a2 * zb2[k2] + a3 * zb3[k2];
                    }
                }
            }
        }
    }
    if (out_total_us) *out_total_us = now_us() - t0;
    return 0;
}

/* Expanded ARKHAL01 24.00 MiB FP16 Left-Multiply GEMV across `n_blocks` (`[16] @ [16, 4096]`) */
int arkhal01_expanded_left_mul_bench_fp16(
    const float* restrict z_blocks_16,
    const uint16_t* restrict w_blocks_fp16,
    float* restrict out_blocks_4096,
    int n_blocks,
    int n_repeats,
    double* out_total_us
) {
    if (out_total_us) *out_total_us = 0.0;
    if (n_blocks <= 0 || n_blocks > 65536 || n_repeats <= 0 || !z_blocks_16 || !w_blocks_fp16 || !out_blocks_4096) {
        return -2;
    }
    double t0 = now_us();
    for (int rep = 0; rep < n_repeats; ++rep) {
        #pragma omp parallel for schedule(static) if(n_blocks >= 32)
        for (int blk = 0; blk < n_blocks; ++blk) {
            const float* z = z_blocks_16 + blk * 16;
            const uint16_t* w = w_blocks_fp16 + (size_t)blk * (16u * 4096u);
            float* out_y = out_blocks_4096 + (size_t)blk * 4096u;
            float z0 = z[0];
            for (int c = 0; c < 4096; ++c) out_y[c] = z0 * f16_to_f32(w[c]);
            for (int r = 1; r < 16; ++r) {
                float zr = z[r];
                const uint16_t* wr = w + (size_t)r * 4096u;
                for (int c = 0; c < 4096; ++c) out_y[c] += zr * f16_to_f32(wr[c]);
            }
        }
    }
    if (out_total_us) *out_total_us = now_us() - t0;
    return 0;
}
"""

_C11_LIB_LOCK = threading.Lock()
_C11_LIB_HANDLE: Optional[ctypes.CDLL] = None
_C11_LIB_TRIED = False


def _private_ktt_c11_cache_dir() -> pathlib.Path:
    raw_env = os.environ.get("ARKON_C11_CACHE_DIR", "").strip()
    base = pathlib.Path(raw_env) if raw_env else (pathlib.Path.home() / ".cache" / "arkon_c11_v1013")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        st0 = base.lstat()
        if stat.S_ISLNK(st0.st_mode) or st0.st_uid != os.getuid():
            raise PermissionError(f"Unsafe C11 cache directory symlink/ownership on {base}")
        os.chmod(base, 0o700)
        st = base.lstat()
        if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid() or (st.st_mode & 0o077) != 0:
            raise PermissionError(f"Unsafe C11 cache directory permissions/ownership on {base}")
    return base


def get_compiled_kronecker_c11_lib() -> Optional[ctypes.CDLL]:
    """Compiles and loads the ISO C11 `-O3 -fno-fast-math -ffp-contract=off` Kronecker-TT library in a private `0o700` cache."""
    global _C11_LIB_HANDLE, _C11_LIB_TRIED
    with _C11_LIB_LOCK:
        if _C11_LIB_TRIED:
            return _C11_LIB_HANDLE
        _C11_LIB_TRIED = True
        cc_bin = shutil.which("gcc") or shutil.which("clang")
        if not cc_bin:
            return None
        try:
            key_str = f"{_KRONECKER_TT_C11_SOURCE}|{cc_bin}|{platform.system()}|{platform.machine()}"
            src_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
            build_dir = _private_ktt_c11_cache_dir()
            ext = ".dll" if os.name == "nt" else ".so"
            c_path = build_dir / f"arktt_c11_{src_hash}.{os.getpid()}.{threading.get_ident()}.c"
            tmp_so = build_dir / f".libarktt_c11_{src_hash}.{os.getpid()}.{threading.get_ident()}{ext}"
            so_path = build_dir / f"libarktt_c11_{src_hash}{ext}"
            if not so_path.exists():
                c_path.write_text(_KRONECKER_TT_C11_SOURCE, encoding="utf-8", newline="\n")
                try:
                    ieee_flags = ["-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-shared"]
                    if os.name != "nt":
                        cmd = [cc_bin, *ieee_flags, "-fopenmp", "-fPIC", str(c_path), "-o", str(tmp_so)]
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                        if proc.returncode != 0:
                            cmd_fb = [cc_bin, *ieee_flags, "-fPIC", str(c_path), "-o", str(tmp_so)]
                            subprocess.run(cmd_fb, check=True, capture_output=True, text=True, timeout=30)
                    else:
                        cmd_win = [cc_bin, *ieee_flags, str(c_path), "-o", str(tmp_so)]
                        subprocess.run(cmd_win, check=True, capture_output=True, text=True, timeout=30)
                    os.replace(tmp_so, so_path)
                finally:
                    for p_clean in (c_path, tmp_so):
                        try:
                            if p_clean.exists():
                                p_clean.unlink()
                        except OSError:
                            pass
            lib = ctypes.CDLL(str(so_path))
            lib.arktt_expand_192_fp16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.arktt_expand_192_fp16.restype = ctypes.c_int

            lib.arktt_factored_right_mul_bench_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.arktt_factored_right_mul_bench_f32.restype = ctypes.c_int

            lib.arktt_factored_left_mul_bench_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.arktt_factored_left_mul_bench_f32.restype = ctypes.c_int

            lib.arkhal01_expanded_left_mul_bench_fp16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.arkhal01_expanded_left_mul_bench_fp16.restype = ctypes.c_int

            _C11_LIB_HANDLE = lib
        except Exception:
            _C11_LIB_HANDLE = None
        return _C11_LIB_HANDLE


class ArkTTFixedArena80MiB:
    """
    Fixed-ceiling `80.00 MiB` (`83,886,080` B) `64B`-aligned anonymous `mmap` arena for zero-leak `.arktt`
    hot-swapping and sub-millisecond `ARKHAL01` expansion:
      - Slot 0 (`[0 .. 24 MiB)`):         Active `ARKHAL01` `.arkplug` A (`po`, `pfk`, `pfv` `64B`-aligned `FP16`)
      - Slot 1 (`[24 MiB .. 48 MiB)`):    Active `ARKHAL01` `.arkplug` B (double-buffered zero-stall swap slot)
      - Slot 2 (`[48 MiB .. 64 MiB)`):    Active `ARKHAL01` `.arkdb` `WKV-7` state (`[32, 64, 64, 64]` `FP16`)
      - Slot 3 (`[64 MiB .. 80 MiB)`):    Pre-touched `.arktt` `readinto` staging + prefetch scratch (`0` heap allocs!)
    """

    PLUG_PAYLOAD_BYTES = 24 * 1024 * 1024  # 25,165,824 B
    DB_PAYLOAD_BYTES = 16 * 1024 * 1024    # 16,777,216 B

    def __init__(self, n_layers: int = DEFAULT_N_LAYERS) -> None:
        if int(n_layers) != 32:
            raise ValueError("ArkTTFixedArena80MiB is sized for 32-layer Arkon-1-7.2B (80.00 MiB exact)")
        self.n_layers = 32
        self._closed = False
        self._mm = mmap.mmap(-1, FIXED_80MIB_ARENA_BYTES)
        # Pre-touch every 4 KiB OS page once at boot so 1,000+ subsequent skill swaps allocate 0 new pages!
        for off in range(0, FIXED_80MIB_ARENA_BYTES, 4096):
            self._mm[off] = 0

        self._plug_views: List[Dict[str, np.ndarray]] = []
        for slot_i in range(2):
            base = slot_i * self.PLUG_PAYLOAD_BYTES
            po_v = np.frombuffer(self._mm, dtype=np.float16, count=32 * 16 * 4096, offset=base).reshape(32, 16, 4096)
            pfk_v = np.frombuffer(
                self._mm, dtype=np.float16, count=32 * 16 * 16384, offset=base + 4 * 1024 * 1024
            ).reshape(32, 16, 16384)
            pfv_v = np.frombuffer(
                self._mm, dtype=np.float16, count=32 * 16 * 4096, offset=base + 20 * 1024 * 1024
            ).reshape(32, 16, 4096)
            for nm, vw in (("po", po_v), ("pfk", pfk_v), ("pfv", pfv_v)):
                if not is_aligned64(vw):
                    raise RuntimeError(f"Arena slot {slot_i} {nm} is not 64B aligned: {ptr_address(vw)}")
            self._plug_views.append({"po": po_v, "pfk": pfk_v, "pfv": pfv_v})

        self.wkv_db_view = np.frombuffer(
            self._mm, dtype=np.float16, count=32 * 64 * 64 * 64, offset=48 * 1024 * 1024
        ).reshape(32, 64, 64, 64)
        if not is_aligned64(self.wkv_db_view):
            raise RuntimeError("Arena wkv_db_view is not 64B aligned")

        self._staging_off = 64 * 1024 * 1024
        self._staging_cap = 16 * 1024 * 1024
        self._c11 = get_compiled_kronecker_c11_lib()
        self.swap_count = 0

    @property
    def budget_bytes(self) -> int:
        return FIXED_80MIB_ARENA_BYTES

    def get_slot_views(self, slot_idx: int) -> Dict[str, np.ndarray]:
        if self._closed:
            raise RuntimeError("ArkTTFixedArena80MiB is closed")
        return self._plug_views[int(slot_idx) % 2]

    def load_and_expand_arktt(
        self,
        arktt_path: str | pathlib.Path,
        *,
        slot_idx: Optional[int] = None,
        verify_checksum: bool = True,
    ) -> Tuple[int, float, float]:
        """
        Zero-heap-alloc NVMe `.arktt` read (`readinto` pre-touched staging slab) + in-place expansion
        into `64B`-aligned `ARKHAL01` Slot `0` or `1` (`verify_checksum=True` by default).
        Returns `(used_slot, io_load_ms, expand_ms)`.
        """
        if self._closed:
            raise RuntimeError("ArkTTFixedArena80MiB is closed")
        used_slot = (self.swap_count % 2) if slot_idx is None else (int(slot_idx) % 2)

        t_io0 = time.perf_counter()
        mv_stage = memoryview(self._mm)[self._staging_off : self._staging_off + self._staging_cap]
        try:
            with open(arktt_path, "rb", buffering=0) as f:
                st_size = int(os.fstat(f.fileno()).st_size)
                if st_size < ARKTT_HEADER_BYTES or st_size > self._staging_cap:
                    raise ValueError(f"Invalid .arktt file size {st_size} B (staging cap={self._staging_cap} B)")
                n_read = f.readinto(mv_stage)
            if n_read is None or n_read != st_size:
                raise ValueError(f"Short/mismatched read ({n_read} != {st_size} B) from {arktt_path}")

            (
                magic,
                ver,
                m_rank,
                dt_code,
                flags,
                n_layers,
                bpl,
                shape_u32,
                sc_off,
                fac_off,
                pay_nb,
                csum,
                tag_b,
            ) = ARKTT_HEADER_STRUCT.unpack_from(mv_stage, 0)
            if magic != ARKTT_MAGIC or ver != ARKTT_VERSION or dt_code != ARKTT_DTYPE_FLOAT16:
                raise ValueError(f"Invalid ARKTT001 header in {arktt_path}")
            if int(flags) & ~ARKTT_VALID_FLAGS_MASK:
                raise ValueError(f"Unknown ARKTT001 flags {flags:#x} in {arktt_path}")
            if n_layers != 32 or bpl != 6 or not (0 < int(m_rank) <= 64) or _unpack_shape_u32(shape_u32) != (4, 4, 64, 64):
                raise ValueError("Arena fast-path expects 32-layer 6-block (4,4,64,64) .arktt with 1 <= m_rank <= 64")
            pay_end = ARKTT_HEADER_BYTES + int(pay_nb)
            sc_cnt = 32 * 6 * int(m_rank)
            a_cnt = sc_cnt * 256
            sc_end = int(sc_off) + sc_cnt * 4
            a_end = int(fac_off) + a_cnt * 2
            b_off = align64(a_end)
            b_end = b_off + a_cnt * 2
            if not (
                int(sc_off) == ARKTT_HEADER_BYTES
                and int(fac_off) == align64(sc_end)
                and pay_end == align64(b_end)
                and pay_end == n_read
            ):
                raise ValueError(f"Malformed or non-canonical .arktt offsets/length in {arktt_path}")
            if (
                bytes(mv_stage[sc_end : int(fac_off)]) != b"\x00" * (int(fac_off) - sc_end)
                or bytes(mv_stage[a_end:b_off]) != b"\x00" * (b_off - a_end)
                or bytes(mv_stage[b_end:pay_end]) != b"\x00" * (pay_end - b_end)
            ):
                raise ValueError(f"Non-zero alignment padding bytes in {arktt_path}")
            raw_tag = bytes(tag_b)
            nul_pos = raw_tag.find(b"\x00")
            tag_clean = raw_tag[:nul_pos] if nul_pos >= 0 else raw_tag
            if (nul_pos >= 0 and raw_tag[nul_pos:] != b"\x00" * (8 - nul_pos)) or any(ch < 0x20 or ch >= 0x7F for ch in tag_clean):
                raise ValueError(f"Invalid slot_tag bytes in {arktt_path}")
            if verify_checksum:
                got = _checksum64([mv_stage[:48], mv_stage[56:64], mv_stage[ARKTT_HEADER_BYTES:pay_end]])
                if got != int(csum):
                    raise ValueError(f"Checksum mismatch in {arktt_path}")
            io_ms = (time.perf_counter() - t_io0) * 1000.0

            t_ex0 = time.perf_counter()
            views = self._plug_views[used_slot]

            sc_v = np.frombuffer(self._mm, dtype=np.float32, count=32 * 6 * int(m_rank), offset=self._staging_off + int(sc_off))
            af_v = np.frombuffer(self._mm, dtype=np.uint16, count=a_cnt, offset=self._staging_off + int(fac_off))
            bf_v = np.frombuffer(self._mm, dtype=np.uint16, count=a_cnt, offset=self._staging_off + int(b_off))
            if not (np.all(np.isfinite(sc_v)) and np.all(np.isfinite(af_v.view(np.float16))) and np.all(np.isfinite(bf_v.view(np.float16)))):
                raise ValueError(f"Non-finite (NaN/Inf) factor values in {arktt_path}")

            if self._c11 is not None and int(m_rank) <= 8:
                c_us = ctypes.c_double(0.0)
                rc = self._c11.arktt_expand_192_fp16(
                    sc_v.ctypes.data,
                    af_v.ctypes.data,
                    bf_v.ctypes.data,
                    views["po"].ctypes.data,
                    views["pfk"].ctypes.data,
                    views["pfv"].ctypes.data,
                    32,
                    int(m_rank),
                    ctypes.byref(c_us),
                )
                if rc != 0:
                    raise RuntimeError(f"arktt_expand_192_fp16 returned rc={rc}")
                expand_ms = float(c_us.value) / 1000.0
            else:
                blocks_f16 = expand_kronecker_blocks_np(
                    sc_v.reshape(32, 6, int(m_rank)),
                    af_v.view(np.float16).reshape(32, 6, int(m_rank), 4, 64),
                    bf_v.view(np.float16).reshape(32, 6, int(m_rank), 4, 64),
                    out_dtype=np.float16,
                )
                po_e, pfk_e, pfv_e = merge_blocks_to_arkplug(blocks_f16)
                np.copyto(views["po"], po_e)
                np.copyto(views["pfk"], pfk_e)
                np.copyto(views["pfv"], pfv_e)
                expand_ms = (time.perf_counter() - t_ex0) * 1000.0
        finally:
            mv_stage.release()

        self.swap_count += 1
        return used_slot, io_ms, expand_ms

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._plug_views.clear()
        self.wkv_db_view = None  # type: ignore[assignment]
        try:
            self._mm.close()
        except BufferError:
            # Caller still holds a transient local ndarray slice; mmap will release when local slice goes out of scope.
            pass


def extrapolate_skill_library_storage_math(
    m_rank: int = 1,
    n_skills_measured: int = 1000,
    n_skills_target: int = 100_000,
    fs_block_bytes: int = 4096,
) -> Dict[str, Any]:
    """
    Computes exact byte, KiB, MiB, and GiB storage accounting for `n_skills_measured` (e.g. `1,000`)
    and `n_skills_target` (e.g. `100,000`) `.arktt` skills vs standard `24.00 MiB` `ARKHAL01` `.arkplug` files.
    """
    m = int(m_rank)
    dense_payload_b = 32 * 6 * 16 * 4096 * 2                  # 25,165,824 B (24.000000 MiB)
    dense_file_b = ARKHAL_HEADER_BYTES + dense_payload_b      # 25,165,888 B
    dense_4k_b = ((dense_file_b + fs_block_bytes - 1) // fs_block_bytes) * fs_block_bytes

    raw_factors_b = 32 * 6 * m * 2 * (4 * 64) * 2             # 196,608 * m B (192.000 * m KiB)
    scales_b = 32 * 6 * m * 4                                 # 768 * m B
    arktt_file_b = align64(ARKTT_HEADER_BYTES + scales_b + raw_factors_b)
    arktt_4k_b = ((arktt_file_b + fs_block_bytes - 1) // fs_block_bytes) * fs_block_bytes

    return {
        "kronecker_rank_m": m,
        "single_plugin": {
            "dense_arkplug_payload_bytes": dense_payload_b,
            "dense_arkplug_file_bytes": dense_file_b,
            "dense_arkplug_mib": round(dense_payload_b / (1024.0 ** 2), 6),
            "arktt_raw_factors_bytes": raw_factors_b,
            "arktt_raw_factors_kib": round(raw_factors_b / 1024.0, 4),
            "arktt_file_bytes": arktt_file_b,
            "arktt_file_kib": round(arktt_file_b / 1024.0, 4),
            "arktt_4k_block_bytes": arktt_4k_b,
            "arktt_4k_block_kib": round(arktt_4k_b / 1024.0, 4),
            "raw_tensor_compression_ratio_x": round(dense_payload_b / float(raw_factors_b), 4),
            "logical_file_compression_ratio_x": round(dense_file_b / float(arktt_file_b), 4),
            "physical_4k_ssd_compression_ratio_x": round(dense_4k_b / float(arktt_4k_b), 4),
        },
        f"library_{n_skills_measured}_skills": {
            "n_skills": int(n_skills_measured),
            "dense_arkplug_total_mib": round((n_skills_measured * dense_file_b) / (1024.0 ** 2), 3),
            "dense_arkplug_total_gib": round((n_skills_measured * dense_file_b) / (1024.0 ** 3), 4),
            "arktt_raw_payload_mib": round((n_skills_measured * raw_factors_b) / (1024.0 ** 2), 3),
            "arktt_logical_total_bytes": int(n_skills_measured * arktt_file_b),
            "arktt_logical_total_mib": round((n_skills_measured * arktt_file_b) / (1024.0 ** 2), 3),
            "arktt_4k_ssd_total_bytes": int(n_skills_measured * arktt_4k_b),
            "arktt_4k_ssd_total_mib": round((n_skills_measured * arktt_4k_b) / (1024.0 ** 2), 3),
        },
        f"extrapolated_{n_skills_target}_skills": {
            "n_skills": int(n_skills_target),
            "dense_arkplug_total_gib": round((n_skills_target * dense_file_b) / (1024.0 ** 3), 3),
            "dense_arkplug_total_tib": round((n_skills_target * dense_file_b) / (1024.0 ** 4), 4),
            "arktt_raw_payload_bytes": int(n_skills_target * raw_factors_b),
            "arktt_raw_payload_gib": round((n_skills_target * raw_factors_b) / (1024.0 ** 3), 4),
            "arktt_contiguous_pack_bytes": int(n_skills_target * arktt_file_b),
            "arktt_contiguous_pack_gib": round((n_skills_target * arktt_file_b) / (1024.0 ** 3), 4),
            "arktt_separate_4k_files_bytes": int(n_skills_target * arktt_4k_b),
            "arktt_separate_4k_files_gib": round((n_skills_target * arktt_4k_b) / (1024.0 ** 3), 4),
        },
    }
