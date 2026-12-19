#!/usr/bin/env python3
"""
Wave 14 (`Arkon-Helix`) — Stand 14.2 (`Task #20`, WITHOUT Base Training on Frozen `RWKV7-G1m-7.2B + Arkon-1 v5`):
`tpu_pallas_wkv7/arkon_dna_double_helix_repair.py`

**Antiparallel Complementary Double-Helix State `.arkdb` & `< 1 ms` Mismatch Self-Repair (`MutS / MutL`)**:
Inspired by Watson-Crick `5'->3'` / `3'<-5'` antiparallel base-pairing and DNA Mismatch Repair (`MutS / MutL`),
pairs the forward `5'->3'` recurrent state `S_t in R^{32 x 64 x 64 x 64}` (`16.000000 MiB` `BF16` /
`32.000000 MiB` `Q14.18` `int32`) with a compact **`+4.6875%` (`768.000000 KiB` = `384 B/head`)
Antiparallel Complementary Syndrome Strand `C_bar_t`** (`<= 819 KiB` / `<= +5.0%` `.arkdb` budget).

Core Mathematical & Algorithmic Guarantees:
  1. **Antiparallel Watson-Crick Orthogonal Sketch Strands (`0` Stored Basis Bytes)**:
     For every `(layer l, head h)` (`2,048` heads), deterministic SplitMix64 generates asymmetric `5'->3'`
     sense parity vector `u_1 in {+1, -1}^64` (`36` `+1` and `28` `-1` => `sum(u_1) == +8 != 0`) and its `3'<-5'`
     antiparallel alternating complement `u_{2, j} = (-1)^{j+1} u_{1, 63 - j} in {+1, -1}^64` (`sum(u_2) != 0`),
     satisfying exact base-pair orthogonality `<u_1, u_2> == 0` identically across all `2,048` heads with `0` extra
     parameter bytes while eliminating the constant/DC rank-1 nullspace.

  2. **Byte-Exact `768.000 KiB` (`384 B/head`) Galois-Field `F_{P23}` + `CRC32` Complementary Strand**:
     Per `(layer l, head h)`:
       - `c_row = (S_{l,h} @ u_2) mod P_23` (`64 x 23 bits = 184 B`, `P_23 = 2^23 - 15 = 8,388,593` prime),
       - `c_col = (u_1^T @ S_{l,h}) mod P_23` (`64 x 23 bits = 184 B`),
       - `m_row_p32`, `m_col_p32`, `m_aux_p32` (`3 x uint32 = 12 B` over prime `P_32 = 2^32 - 5`),
       - `crc32_head` (`uint32 = 4 B`, IEEE 802.3 `CRC-32` of the canonical `Q14.18` `64 x 64` block).
     Total size = `2,048 * 384 B = 786,432 B = 768.000 KiB` (`+4.6875%` of `16.000 MiB` `BF16` `.arkdb`).

  3. **Exact `MutS / MutL` Localization & Cauchy-Woodbury Cross-Hair Algebraic Self-Repair (`C11 == NumPy == @jax.jit`)**:
     Every rank-1 perturbation `Delta_S = alpha @ beta^T` with nonzero bilateral syndrome coupling
     `gamma = (u_1^T @ alpha)(beta^T @ u_2) != 0 mod P_23` — together with single-axis `u_2`-orthogonal 64-element
     row bursts (including doubly-balanced `sum(beta) == 0` row transpositions via 64-row candidate sweep),
     `u_1`-orthogonal 64-element column bursts, and all 32 single-cell bit-flips (`bits 0..31`) + congruent wraps —
     is reconstructed in-place with **`0` bit error in `Q14.18` / `BF16`**, provided each candidate passes all `4`
     stored repair-validation metadata words (`128` stored bits: `(m_row_p32, m_col_p32, m_mix_u32, crc32_head)`).
     Note: `g_1 == g_2 mod P_23` is a strand-integrity identity (`u_1^T (Delta_S u_2) == (u_1^T Delta_S) u_2`), whereas
     Rank-2+ collisions are rejected (`status = 5`, exact pre-image restored, `0` silent corruptions) by post-candidate
     4-word metadata + `CRC-32` verification under a stochastic/hardware/rank-1..k fault model (`CRC-32` is F_2-linear,
     not a cryptographic MAC; untrusted disk/network snapshots pair `.arkdb` with a `SHA-256` manifest). Fast scans
     check `128` `GF(P_23)` syndromes + `96`-bit `(m_row, m_col, m_mix)` on unflagged heads (`verify_clean_crc32=True`
     additionally checks `crc32_head` on every clean head) — **without re-reading a single token of chat history**!

  4. **`O(D)` Incremental Adjoint Shadow Strand & Sherman-Morrison `A_t^{-1}` Step Excision (`MutS / MutL`)**:
     For RWKV-7 DPLR transitions `S_t = S_{t-1} (diag(d_t) + a_t b_t^T) + v_t k_t^T`:
       - Column shadow `c_{col, t} = d_t * c_{col, t-1} + (a_t^T c_{col, t-1}) b_t + (u_1^T v_t) k_t`
         and `3'<-5'` adjoint row shadow `q_t = eta_t A_t^{-1} q_{t-1}`,
         `p_t = eta_t p_{t-1} + (k_t^T q_t) v_t` update incrementally in `O(D)` (`0` reads of `S_{t-1}`).
       - When an incompatible/corrupted `.arkplug` or rogue turn violates parity (`mismatch > tau`),
         `MutL` excises the rogue step(s) backwards (`3'<-5'`) in `< 1.0 ms` via exact singular-safe
         Sherman-Morrison `S_{t-1} = (S_t - v_t k_t^T) A_t^{-1}` without `16 MiB` full-state cloning.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import math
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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ==============================================================================
# 0. Canonical Arkon-Helix Double-Helix Constants & Galois-Field Moduli
# ==============================================================================

HELIX_N_LAYERS: int = 32
HELIX_N_HEADS: int = 64
HELIX_HEAD_DIM: int = 64
HELIX_TOTAL_HEADS: int = HELIX_N_LAYERS * HELIX_N_HEADS  # 2,048

Q18_SHIFT: int = 18
Q18_ONE: int = 1 << Q18_SHIFT  # 262,144 (1 LSB = 3.8147e-6)
Q9_SHIFT: int = 9
Q9_ONE: int = 1 << Q9_SHIFT    # 512 (Q5.9 * Q5.9 -> exact integer rank-1 in Q14.18)

ARKDB_BF16_FORWARD_BYTES: int = HELIX_TOTAL_HEADS * HELIX_HEAD_DIM * HELIX_HEAD_DIM * 2  # 16,777,216 B (16.000 MiB)
ARKDB_Q18_FORWARD_BYTES: int = HELIX_TOTAL_HEADS * HELIX_HEAD_DIM * HELIX_HEAD_DIM * 4   # 33,554,432 B (32.000 MiB)

GF23_PRIME: int = 8_388_593          # 2^23 - 15 (prime < 2^23)
GF23_HALF: int = GF23_PRIME // 2     # 4,194,296 (~ +/- 16.000 in Q14.18)
GF32_PRIME: int = 4_294_967_291      # 2^32 - 5 (prime < 2^32)

HELIX_PACKED_VEC64_BYTES: int = 184  # 64 * 23 bits = 1,472 bits = 184 bytes exact (0 padding bits)
HELIX_META_BYTES_PER_HEAD: int = 16  # m_row_p32 (4B) + m_col_p32 (4B) + m_aux_p32 (4B) + crc32_head (4B)
HELIX_BYTES_PER_HEAD: int = 2 * HELIX_PACKED_VEC64_BYTES + HELIX_META_BYTES_PER_HEAD  # 384 B exact
HELIX_STRAND_TOTAL_BYTES: int = HELIX_TOTAL_HEADS * HELIX_BYTES_PER_HEAD              # 786,432 B = 768.000 KiB
HELIX_OVERHEAD_PCT_VS_BF16: float = 100.0 * float(HELIX_STRAND_TOTAL_BYTES) / float(ARKDB_BF16_FORWARD_BYTES)  # 4.6875%
HELIX_MAX_BUDGET_BYTES: int = 819 * 1024  # 838,656 B (<= 5.0% of 16.00 MiB)

ARKHELIX_MAGIC: bytes = b"ARKHLX14"
_MASK64: int = 0xFFFFFFFFFFFFFFFF
_MASK23: int = 0x7FFFFF

# Repair classification codes shared between C11 and Python engines
LESION_NONE: int = 0
LESION_SINGLE_ELEMENT: int = 1
LESION_ROW_BURST: int = 2
LESION_COL_BURST: int = 3
LESION_RANK1_HEAD: int = 4
LESION_UNRECOVERABLE_HIGH_RANK: int = 5

LESION_CODE_NAMES: Dict[int, str] = {
    LESION_NONE: "healthy",
    LESION_SINGLE_ELEMENT: "single_element",
    LESION_ROW_BURST: "row_burst",
    LESION_COL_BURST: "col_burst",
    LESION_RANK1_HEAD: "rank1_head",
    LESION_UNRECOVERABLE_HIGH_RANK: "high_rank_unrecovered",
}


# ==============================================================================
# 1. Fixed-Point `Q14.18` / `BF16` Conversion & `SHA-256` Integrity Utilities
# ==============================================================================


def float_to_q18_i32(arr_f32: np.ndarray) -> np.ndarray:
    """Snaps float32/float64 recurrent state array onto canonical signed `Q14.18` (`int32`) lattice."""
    f = np.nan_to_num(np.asarray(arr_f32, dtype=np.float64), nan=0.0, posinf=8191.0, neginf=-8192.0)
    scaled = np.rint(f * float(Q18_ONE))
    clipped = np.clip(scaled, -2147483648.0, 2147483647.0)
    return clipped.astype(np.int32)


def q18_i32_to_float32(arr_q18: np.ndarray) -> np.ndarray:
    """Converts signed `Q14.18` (`int32`) state tensor back to `float32`."""
    return (np.asarray(arr_q18, dtype=np.float64) * (1.0 / float(Q18_ONE))).astype(np.float32)


def float32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """IEEE-754 Round-to-Nearest-Even (RNE) `float32 -> bfloat16` (`uint16` raw bits)."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Losslessly expands `bfloat16` (`uint16` raw bits) to `float32`."""
    u32 = np.asarray(arr_u16, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def state_sha256_hex(arr: np.ndarray) -> str:
    """Computes canonical little-endian byte-exact `SHA-256` hex digest of a state tensor."""
    c_arr = np.ascontiguousarray(arr)
    return hashlib.sha256(c_arr.tobytes()).hexdigest()


def cosine_similarity_states(a: np.ndarray, b: np.ndarray) -> float:
    """Computes global flattened `float64` cosine similarity between two state tensors."""
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        return 0.0
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na <= 1e-30 and nb <= 1e-30:
        return 1.0
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float(np.clip(np.dot(af, bf) / (na * nb), -1.0, 1.0))


# ==============================================================================
# 2. Zero-Byte Antiparallel Watson-Crick Basis (`<u_1, u_2> == 0` Identically)
# ==============================================================================


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


@dataclasses.dataclass(frozen=True)
class AntiparallelWatsonCrickBasis:
    """
    Deterministic zero-stored-byte Watson-Crick antiparallel basis across `[L, H, 64]`:
      - `u1`: `[L, H, 64]` `int8` in `{-1, +1}` (`5'->3'` sense parity, `sum == +8 != 0` DC-non-degenerate),
      - `u2`: `[L, H, 64]` `int8` in `{-1, +1}` (`3'<-5'` antiparallel complement `u2[j] = (-1)^{j+1} u1[63-j]`, `<u1, u2> == 0`),
      - `u1_neg_mask_u64`, `u2_neg_mask_u64`: `[L, H]` `uint64` (`bit k == 1` iff sign at `k` is `-1`),
      - `w1`, `w2`: `[L, H, 64]` `int32` in `{1..251}` auxiliary coprime moment weights.
    """

    n_layers: int
    n_heads: int
    u1: np.ndarray
    u2: np.ndarray
    u1_neg_mask_u64: np.ndarray
    u2_neg_mask_u64: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    seed: int = 0x1420A4C048E11C05

    @property
    def max_abs_watson_crick_dot(self) -> int:
        dots = np.sum(self.u1.astype(np.int32) * self.u2.astype(np.int32), axis=-1)
        return int(np.max(np.abs(dots)))


def build_antiparallel_watson_crick_basis(
    n_layers: int = HELIX_N_LAYERS,
    n_heads: int = HELIX_N_HEADS,
    seed: int = 0x1420A4C048E11C05,
) -> AntiparallelWatsonCrickBasis:
    """
    Deterministically constructs the `5'->3'` / `3'<-5'` antiparallel complementary sign basis (`0` stored bytes).
    Proof of exact orthogonality:
      `<u1, u2> = sum_{j=0}^{63} (-1)^{j+1} u1[j] u1[63-j]`.
      Pairing `j` with `63-j` (`j in 0..31`), `j` and `63-j` have opposite parity so
      `(-1)^{(63-j)+1} = -(-1)^{j+1}`, cancelling every pair `(j, 63-j)` to `0` identically!
    """
    u1 = np.empty((n_layers, n_heads, 64), dtype=np.int8)
    u2 = np.empty((n_layers, n_heads, 64), dtype=np.int8)
    m1 = np.zeros((n_layers, n_heads), dtype=np.uint64)
    m2 = np.zeros((n_layers, n_heads), dtype=np.uint64)
    w1 = np.empty((n_layers, n_heads, 64), dtype=np.int32)
    w2 = np.empty((n_layers, n_heads, 64), dtype=np.int32)

    alt = np.array([-1 if (j % 2 == 0) else 1 for j in range(64)], dtype=np.int8)  # (-1)^{j+1}
    bit_weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))

    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            st = (seed ^ ((l_idx * 1315423911 + h_idx * 2654435761) & _MASK64)) & _MASK64
            # Asymmetric 36 (+1) / 28 (-1) Watson-Crick strand:
            # preserves exact `<u1, u2> == 0` antiparallel orthogonality while guaranteeing
            # `sum(u1) == +8 != 0` AND `sum(u2) != 0` (eliminating constant/DC rank-1 nullspace!).
            while True:
                arr = [1] * 36 + [-1] * 28
                for k in range(63, 0, -1):
                    st = _splitmix64(st)
                    sw = int(st % (k + 1))
                    arr[k], arr[sw] = arr[sw], arr[k]
                u1_lh = np.array(arr, dtype=np.int8)
                u2_lh = (alt * u1_lh[::-1]).astype(np.int8)
                if int(np.sum(u2_lh, dtype=np.int32)) != 0:
                    break

            u1[l_idx, h_idx] = u1_lh
            u2[l_idx, h_idx] = u2_lh
            m1[l_idx, h_idx] = np.bitwise_or.reduce(np.where(u1_lh < 0, bit_weights, np.uint64(0)))
            m2[l_idx, h_idx] = np.bitwise_or.reduce(np.where(u2_lh < 0, bit_weights, np.uint64(0)))

            # Distinct positive weights in {1..251} (prime 251 ensures non-degenerate moments)
            for j in range(64):
                st = _splitmix64(st)
                w1[l_idx, h_idx, j] = 1 + int(st % 251)
                st = _splitmix64(st)
                w2[l_idx, h_idx, j] = 1 + int(st % 251)

    return AntiparallelWatsonCrickBasis(
        n_layers=n_layers,
        n_heads=n_heads,
        u1=u1,
        u2=u2,
        u1_neg_mask_u64=m1,
        u2_neg_mask_u64=m2,
        w1=w1,
        w2=w2,
        seed=seed,
    )


_CANONICAL_BASIS_CACHE: Dict[Tuple[int, int, int], AntiparallelWatsonCrickBasis] = {}


def get_canonical_watson_crick_basis(
    n_layers: int = HELIX_N_LAYERS,
    n_heads: int = HELIX_N_HEADS,
    seed: int = 0x1420A4C048E11C05,
) -> AntiparallelWatsonCrickBasis:
    key = (int(n_layers), int(n_heads), int(seed))
    if key not in _CANONICAL_BASIS_CACHE:
        _CANONICAL_BASIS_CACHE[key] = build_antiparallel_watson_crick_basis(n_layers, n_heads, seed)
    return _CANONICAL_BASIS_CACHE[key]


# ==============================================================================
# 3. Exact `23-Bit` (`64 x 23 bits <-> 184 bytes`) Vectorized Bit-Packer
# ==============================================================================


def pack_gf23_64_to_184b(vals_u32: np.ndarray) -> np.ndarray:
    """
    Bit-packs `[..., 64]` integers in `[0, 2^23 - 1]` into `[..., 184]` little-endian `uint8` bytes
    (`8` groups of `8 x 23 = 184 bits = 23 bytes`, `0` wasted padding bits).
    """
    v = np.asarray(vals_u32, dtype=np.uint64) & np.uint64(_MASK23)
    if v.shape[-1] != 64:
        raise ValueError(f"Expected trailing axis 64, got {v.shape}")
    lead = v.shape[:-1]
    g = v.reshape(*lead, 8, 8)
    v0, v1, v2, v3, v4, v5, v6, v7 = (g[..., i] for i in range(8))

    w0 = v0 | (v1 << np.uint64(23)) | ((v2 & np.uint64(0x3FFFF)) << np.uint64(46))
    w1 = (
        ((v2 >> np.uint64(18)) & np.uint64(0x1F))
        | (v3 << np.uint64(5))
        | (v4 << np.uint64(28))
        | ((v5 & np.uint64(0x1FFF)) << np.uint64(51))
    )
    w2 = ((v5 >> np.uint64(13)) & np.uint64(0x3FF)) | (v6 << np.uint64(10)) | (v7 << np.uint64(33))

    words3 = np.stack([w0, w1, w2], axis=-1).astype("<u8", copy=False)
    bytes24 = np.ascontiguousarray(words3).view(np.uint8).reshape(*lead, 8, 24)
    return np.ascontiguousarray(bytes24[..., :23].reshape(*lead, 184))


def unpack_184b_to_gf23_64(packed_u8: np.ndarray) -> np.ndarray:
    """Exact inverse of `pack_gf23_64_to_184b`: `[..., 184]` `uint8` -> `[..., 64]` `uint32`."""
    b = np.asarray(packed_u8, dtype=np.uint8)
    if b.shape[-1] != 184:
        raise ValueError(f"Expected trailing axis 184, got {b.shape}")
    lead = b.shape[:-1]
    b23 = b.reshape(*lead, 8, 23)
    b24 = np.zeros((*lead, 8, 24), dtype=np.uint8)
    b24[..., :23] = b23
    words3 = b24.view("<u8")  # [..., 8, 3]
    w0, w1, w2 = words3[..., 0], words3[..., 1], words3[..., 2]

    m23 = np.uint64(_MASK23)
    v0 = w0 & m23
    v1 = (w0 >> np.uint64(23)) & m23
    v2 = ((w0 >> np.uint64(46)) & np.uint64(0x3FFFF)) | ((w1 & np.uint64(0x1F)) << np.uint64(18))
    v3 = (w1 >> np.uint64(5)) & m23
    v4 = (w1 >> np.uint64(28)) & m23
    v5 = ((w1 >> np.uint64(51)) & np.uint64(0x1FFF)) | ((w2 & np.uint64(0x3FF)) << np.uint64(13))
    v6 = (w2 >> np.uint64(10)) & m23
    v7 = (w2 >> np.uint64(33)) & m23

    out = np.stack([v0, v1, v2, v3, v4, v5, v6, v7], axis=-1).reshape(*lead, 64)
    return out.astype(np.uint32)


# ==============================================================================
# 4. Portable `C11` (`-O3 -fopenmp`) `< 1.0 ms` Double-Helix Scan & Repair Engine
# ==============================================================================

_HELIX_C11_SRC: str = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define GF23_P 8388593
#define GF23_H 4194296
#define GF32_P 4294967291ULL

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
static uint32_t g_crc32_lut[256];
static atomic_int g_crc32_state = 0; /* 0=unset, 1=building, 2=ready */

void arkon_helix_init_crc32(void) {
    if (atomic_load_explicit(&g_crc32_state, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_crc32_state, &expected, 1)) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            g_crc32_lut[i] = c;
        }
        atomic_store_explicit(&g_crc32_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_crc32_state, memory_order_acquire) != 2) {}
    }
}
#else
static uint32_t g_crc32_lut[256];
static volatile int g_crc32_ready = 0;

void arkon_helix_init_crc32(void) {
    if (g_crc32_ready) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_lut[i] = c;
    }
    g_crc32_ready = 1;
}
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor)) static void arkon_helix_crc32_ctor(void) {
    arkon_helix_init_crc32();
}
#endif

static inline uint32_t crc32_bytes_len(const uint8_t* p, size_t n_bytes) {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < n_bytes; ++i) {
        c = g_crc32_lut[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

static inline uint32_t crc32_head_16k(const int32_t* head) {
    return crc32_bytes_len((const uint8_t*)head, 16384);
}

static inline uint32_t crc32_head_8k(const int16_t* head16) {
    return crc32_bytes_len((const uint8_t*)head16, 8192);
}

static inline uint32_t mod_p23_i64(int64_t x) {
    int64_t r = x % GF23_P;
    if (r < 0) r += GF23_P;
    return (uint32_t)r;
}

static inline int32_t sym_mod_p23(uint32_t r) {
    return (r > GF23_H) ? ((int32_t)r - GF23_P) : (int32_t)r;
}

static inline uint32_t mod_p32_i64(int64_t x) {
    int64_t r = x % (int64_t)GF32_P;
    if (r < 0) r += (int64_t)GF32_P;
    return (uint32_t)r;
}

static inline uint32_t pow_mod_p23(uint32_t base, uint32_t exp) {
    uint64_t res = 1ULL;
    uint64_t b = (uint64_t)(base % GF23_P);
    uint32_t e = exp;
    while (e > 0U) {
        if (e & 1U) res = (res * b) % GF23_P;
        b = (b * b) % GF23_P;
        e >>= 1;
    }
    return (uint32_t)res;
}

static inline int32_t lift_entry_q18(int32_t s_tilde, uint32_t delta_mod) {
    if (delta_mod == 0U) return s_tilde;
    int32_t d = sym_mod_p23(delta_mod);
    int64_t cand1 = (int64_t)s_tilde - (int64_t)d;
    /* Preserve exact `s_tilde - d` across full Q14.18 dynamic range `[-1024.0, +1024.0]` (`|x| <= 64 * GF23_H`);
       only wrap modulo P_23 when an extreme upper-bit (>28) burst left `|cand1| > 64 * GF23_H`. */
    const int64_t WIDE_BAND = 64LL * (int64_t)GF23_H;
    if (cand1 >= -WIDE_BAND && cand1 <= WIDE_BAND) {
        return (int32_t)cand1;
    }
    uint32_t s_mod = mod_p23_i64((int64_t)s_tilde - (int64_t)delta_mod);
    return sym_mod_p23(s_mod);
}

static void compute_head_syndrome_scalar(
    const int32_t* head,
    uint64_t m1,
    uint64_t m2,
    uint32_t* crow_out,
    uint32_t* ccol_out,
    uint32_t* meta3_out
) {
    int64_t ccol64[64];
    int64_t col_sum[64];
    for (int j = 0; j < 64; ++j) {
        ccol64[j] = 0;
        col_sum[j] = 0;
    }
    int64_t m_row_acc = 0;
    uint32_t mix_acc = 0U;

    for (int i = 0; i < 64; ++i) {
        const int32_t* row = head + (i << 6);
        uint32_t r_base = ((uint32_t)(i + 1)) * 0x9E3779B1U;
        int64_t u1_i = ((m1 >> i) & 1ULL) ? -1LL : 1LL;
        int64_t crow_i = 0;
        int64_t r_sum = 0;
        for (int j = 0; j < 64; ++j) {
            int32_t v32 = row[j];
            int64_t s_ij = (int64_t)v32;
            int64_t u2_j = ((m2 >> j) & 1ULL) ? -1LL : 1LL;
            uint32_t tag_ik = r_base + ((uint32_t)((j >> 3) + 1)) * 0x85EBCA6BU;
            crow_i += s_ij * u2_j;
            ccol64[j] += u1_i * s_ij;
            r_sum += s_ij;
            col_sum[j] += s_ij;
            mix_acc += ((uint32_t)v32) ^ tag_ik;
        }
        crow_out[i] = mod_p23_i64(crow_i);
        m_row_acc += (int64_t)(i + 1) * r_sum;
    }

    int64_t m_col_acc = 0;
    for (int j = 0; j < 64; ++j) {
        ccol_out[j] = mod_p23_i64(ccol64[j]);
        m_col_acc += (int64_t)(j + 1) * col_sum[j];
    }

    meta3_out[0] = mod_p32_i64(m_row_acc);
    meta3_out[1] = mod_p32_i64(m_col_acc);
    meta3_out[2] = mix_acc;
}

#if defined(__AVX2__)
static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static void compute_head_syndrome_fast(
    const int32_t* head,
    uint64_t m1,
    uint64_t m2,
    uint32_t* crow_out,
    uint32_t* ccol_out,
    uint32_t* meta3_out
) {
    __m256i u2_v[8];
    for (int k = 0; k < 8; ++k) {
        uint32_t b = (uint32_t)((m2 >> (k * 8)) & 0xFFU);
        u2_v[k] = _mm256_set_epi32(
            (b & 128U) ? -1 : 1, (b & 64U) ? -1 : 1, (b & 32U) ? -1 : 1, (b & 16U) ? -1 : 1,
            (b & 8U)   ? -1 : 1, (b & 4U)  ? -1 : 1, (b & 2U)  ? -1 : 1, (b & 1U)  ? -1 : 1
        );
    }

    __m256i ccol_v[8];
    __m256i csum_v[8];
    __m256i mix_v = _mm256_setzero_si256();
    __m256i max_or = _mm256_setzero_si256();
    for (int k = 0; k < 8; ++k) {
        ccol_v[k] = _mm256_setzero_si256();
        csum_v[k] = _mm256_setzero_si256();
    }

    int64_t m_row_acc = 0;
    int32_t crow_raw[64];

    for (int i = 0; i < 64; ++i) {
        const int32_t* row = head + (i << 6);
        uint32_t r_base = ((uint32_t)(i + 1)) * 0x9E3779B1U;
        int neg_u1 = (int)((m1 >> i) & 1ULL);

        __m256i r0 = _mm256_loadu_si256((const __m256i*)(row + 0));
        __m256i r1 = _mm256_loadu_si256((const __m256i*)(row + 8));
        __m256i r2 = _mm256_loadu_si256((const __m256i*)(row + 16));
        __m256i r3 = _mm256_loadu_si256((const __m256i*)(row + 24));
        __m256i r4 = _mm256_loadu_si256((const __m256i*)(row + 32));
        __m256i r5 = _mm256_loadu_si256((const __m256i*)(row + 40));
        __m256i r6 = _mm256_loadu_si256((const __m256i*)(row + 48));
        __m256i r7 = _mm256_loadu_si256((const __m256i*)(row + 56));

        /* Check if any |x| >= 2^23 (safe 64-term int32 non-overflow bound: 64 * 2^23 = 2^29 < INT32_MAX) */
        __m256i a01 = _mm256_or_si256(_mm256_abs_epi32(r0), _mm256_abs_epi32(r1));
        __m256i a23 = _mm256_or_si256(_mm256_abs_epi32(r2), _mm256_abs_epi32(r3));
        __m256i a45 = _mm256_or_si256(_mm256_abs_epi32(r4), _mm256_abs_epi32(r5));
        __m256i a67 = _mm256_or_si256(_mm256_abs_epi32(r6), _mm256_abs_epi32(r7));
        max_or = _mm256_or_si256(max_or, _mm256_or_si256(_mm256_or_si256(a01, a23), _mm256_or_si256(a45, a67)));

        __m256i s01 = _mm256_add_epi32(r0, r1);
        __m256i s23 = _mm256_add_epi32(r2, r3);
        __m256i s45 = _mm256_add_epi32(r4, r5);
        __m256i s67 = _mm256_add_epi32(r6, r7);
        int32_t r_sum = hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(s01, s23), _mm256_add_epi32(s45, s67)));
        m_row_acc += (int64_t)(i + 1) * (int64_t)r_sum;

        csum_v[0] = _mm256_add_epi32(csum_v[0], r0);
        csum_v[1] = _mm256_add_epi32(csum_v[1], r1);
        csum_v[2] = _mm256_add_epi32(csum_v[2], r2);
        csum_v[3] = _mm256_add_epi32(csum_v[3], r3);
        csum_v[4] = _mm256_add_epi32(csum_v[4], r4);
        csum_v[5] = _mm256_add_epi32(csum_v[5], r5);
        csum_v[6] = _mm256_add_epi32(csum_v[6], r6);
        csum_v[7] = _mm256_add_epi32(csum_v[7], r7);

        if (neg_u1) {
            ccol_v[0] = _mm256_sub_epi32(ccol_v[0], r0);
            ccol_v[1] = _mm256_sub_epi32(ccol_v[1], r1);
            ccol_v[2] = _mm256_sub_epi32(ccol_v[2], r2);
            ccol_v[3] = _mm256_sub_epi32(ccol_v[3], r3);
            ccol_v[4] = _mm256_sub_epi32(ccol_v[4], r4);
            ccol_v[5] = _mm256_sub_epi32(ccol_v[5], r5);
            ccol_v[6] = _mm256_sub_epi32(ccol_v[6], r6);
            ccol_v[7] = _mm256_sub_epi32(ccol_v[7], r7);
        } else {
            ccol_v[0] = _mm256_add_epi32(ccol_v[0], r0);
            ccol_v[1] = _mm256_add_epi32(ccol_v[1], r1);
            ccol_v[2] = _mm256_add_epi32(ccol_v[2], r2);
            ccol_v[3] = _mm256_add_epi32(ccol_v[3], r3);
            ccol_v[4] = _mm256_add_epi32(ccol_v[4], r4);
            ccol_v[5] = _mm256_add_epi32(ccol_v[5], r5);
            ccol_v[6] = _mm256_add_epi32(ccol_v[6], r6);
            ccol_v[7] = _mm256_add_epi32(ccol_v[7], r7);
        }

        __m256i p01 = _mm256_add_epi32(_mm256_sign_epi32(r0, u2_v[0]), _mm256_sign_epi32(r1, u2_v[1]));
        __m256i p23 = _mm256_add_epi32(_mm256_sign_epi32(r2, u2_v[2]), _mm256_sign_epi32(r3, u2_v[3]));
        __m256i p45 = _mm256_add_epi32(_mm256_sign_epi32(r4, u2_v[4]), _mm256_sign_epi32(r5, u2_v[5]));
        __m256i p67 = _mm256_add_epi32(_mm256_sign_epi32(r6, u2_v[6]), _mm256_sign_epi32(r7, u2_v[7]));
        crow_raw[i] = hsum256_epi32(_mm256_add_epi32(_mm256_add_epi32(p01, p23), _mm256_add_epi32(p45, p67)));

        /* Zero-VPMULLD, zero-L1d-table single-cycle XOR-ADD bijective mix */
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r0, _mm256_set1_epi32((int32_t)(r_base + 1U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r1, _mm256_set1_epi32((int32_t)(r_base + 2U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r2, _mm256_set1_epi32((int32_t)(r_base + 3U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r3, _mm256_set1_epi32((int32_t)(r_base + 4U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r4, _mm256_set1_epi32((int32_t)(r_base + 5U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r5, _mm256_set1_epi32((int32_t)(r_base + 6U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r6, _mm256_set1_epi32((int32_t)(r_base + 7U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r7, _mm256_set1_epi32((int32_t)(r_base + 8U * 0x85EBCA6BU))));
    }

    /* Fallback to 64-bit scalar accumulation if any lane had |x| >= 2^23 (e.g. MSB cosmic-ray flip) */
    __m256i high_bits = _mm256_and_si256(max_or, _mm256_set1_epi32((int32_t)0xFF800000U));
    if (!_mm256_testz_si256(high_bits, high_bits)) {
        compute_head_syndrome_scalar(head, m1, m2, crow_out, ccol_out, meta3_out);
        return;
    }

    int32_t ccol_raw[64];
    int32_t csum_raw[64];
    for (int k = 0; k < 8; ++k) {
        _mm256_storeu_si256((__m256i*)(ccol_raw + k * 8), ccol_v[k]);
        _mm256_storeu_si256((__m256i*)(csum_raw + k * 8), csum_v[k]);
    }

    int64_t m_col_acc = 0;
    for (int i = 0; i < 64; ++i) {
        crow_out[i] = mod_p23_i64((int64_t)crow_raw[i]);
        ccol_out[i] = mod_p23_i64((int64_t)ccol_raw[i]);
        m_col_acc += (int64_t)(i + 1) * (int64_t)csum_raw[i];
    }

    meta3_out[0] = mod_p32_i64(m_row_acc);
    meta3_out[1] = mod_p32_i64(m_col_acc);
    meta3_out[2] = (uint32_t)hsum256_epi32(mix_v);
}
#else
static void compute_head_syndrome_fast(
    const int32_t* head,
    uint64_t m1,
    uint64_t m2,
    uint32_t* crow_out,
    uint32_t* ccol_out,
    uint32_t* meta3_out
) {
    compute_head_syndrome_scalar(head, m1, m2, crow_out, ccol_out, meta3_out);
}
#endif

void arkon_helix_encode_all(
    const int32_t* s_all,
    int n_heads_total,
    const uint64_t* m1_all,
    const uint64_t* m2_all,
    const int32_t* w1_all,
    const int32_t* w2_all,
    uint32_t* crow_all,
    uint32_t* ccol_all,
    uint32_t* meta_all
) {
    (void)w1_all;
    (void)w2_all;
    if (n_heads_total <= 0) return;
    arkon_helix_init_crc32();
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < n_heads_total; ++h) {
        const int32_t* head = s_all + (size_t)h * 4096;
        uint32_t* meta4 = meta_all + (size_t)h * 4;
        compute_head_syndrome_fast(
            head,
            m1_all[h],
            m2_all[h],
            crow_all + (size_t)h * 64,
            ccol_all + (size_t)h * 64,
            meta4
        );
        meta4[3] = crc32_head_16k(head);
    }
}

static inline int verify_candidate_i32(
    const int32_t* head,
    uint64_t m1,
    uint64_t m2,
    const uint32_t* meta_ref
) {
    if (crc32_head_16k(head) != meta_ref[3]) return 0;
    uint32_t c_row_tmp[64], c_col_tmp[64], m_tmp[3];
    compute_head_syndrome_fast(head, m1, m2, c_row_tmp, c_col_tmp, m_tmp);
    return (m_tmp[0] == meta_ref[0]) && (m_tmp[1] == meta_ref[1]) && (m_tmp[2] == meta_ref[2]);
}

int arkon_helix_scan_and_repair(
    int32_t* s_all,
    int n_heads_total,
    const uint64_t* m1_all,
    const uint64_t* m2_all,
    const int32_t* w1_all,
    const int32_t* w2_all,
    const uint32_t* crow_ref_all,
    const uint32_t* ccol_ref_all,
    const uint32_t* meta_ref_all,
    int do_repair,
    int32_t* head_status_out,
    int32_t* head_coord_out
) {
    (void)w1_all;
    (void)w2_all;
    if (n_heads_total <= 0) return 0;
    arkon_helix_init_crc32();
    int detected_total = 0;
    int h;

    #pragma omp parallel for schedule(static) reduction(+:detected_total)
    for (h = 0; h < n_heads_total; ++h) {
        int32_t* head = s_all + (size_t)h * 4096;
        const uint64_t m1 = m1_all[h];
        const uint64_t m2 = m2_all[h];
        const uint32_t* crow_ref = crow_ref_all + (size_t)h * 64;
        const uint32_t* ccol_ref = ccol_ref_all + (size_t)h * 64;
        const uint32_t* meta_ref = meta_ref_all + (size_t)h * 4;

        uint32_t crow_obs[64];
        uint32_t ccol_obs[64];
        uint32_t meta_obs[3];
        compute_head_syndrome_fast(head, m1, m2, crow_obs, ccol_obs, meta_obs);

        uint32_t d_row[64];
        uint32_t d_col[64];
        int nnz_r = 0, nnz_c = 0;
        int r0 = -1, c0 = -1;
        for (int i = 0; i < 64; ++i) {
            uint32_t dr = (crow_obs[i] >= crow_ref[i]) ? (crow_obs[i] - crow_ref[i]) : (crow_obs[i] + GF23_P - crow_ref[i]);
            uint32_t dc = (ccol_obs[i] >= ccol_ref[i]) ? (ccol_obs[i] - ccol_ref[i]) : (ccol_obs[i] + GF23_P - ccol_ref[i]);
            d_row[i] = dr;
            d_col[i] = dc;
            if (dr != 0U) { nnz_r++; r0 = i; }
            if (dc != 0U) { nnz_c++; c0 = i; }
        }

        int do_rep = (do_repair & 1);
        int check_clean_crc = (do_repair & 2);
        int meta_diff = (meta_obs[0] != meta_ref[0]) || (meta_obs[1] != meta_ref[1]) ||
                        (meta_obs[2] != meta_ref[2]);
        if (!meta_diff && nnz_r == 0 && nnz_c == 0 && check_clean_crc) {
            if (crc32_head_16k(head) != meta_ref[3]) meta_diff = 1;
        }

        if (nnz_r == 0 && nnz_c == 0 && !meta_diff) {
            head_status_out[h] = 0;
            head_coord_out[h * 2 + 0] = -1;
            head_coord_out[h * 2 + 1] = -1;
            continue;
        }

        detected_total += 1;
        head_coord_out[h * 2 + 0] = (nnz_r == 1) ? r0 : -1;
        head_coord_out[h * 2 + 1] = (nnz_c == 1) ? c0 : -1;

        if (!do_rep) {
            if (nnz_r == 1 && nnz_c == 1) head_status_out[h] = 1;
            else if (nnz_r <= 1 && nnz_c >= 1) head_status_out[h] = 2;
            else if (nnz_c <= 1 && nnz_r >= 1) head_status_out[h] = 3;
            else if (nnz_r >= 1 && nnz_c >= 1) head_status_out[h] = 4;
            else head_status_out[h] = 5;
            continue;
        }

        /* Branch 1: Single-element (r0, c0) lesion */
        if (nnz_r == 1 && nnz_c == 1) {
            int64_t u2_c0 = ((m2 >> c0) & 1ULL) ? -1LL : 1LL;
            uint32_t d_mod = mod_p23_i64(u2_c0 * (int64_t)d_row[r0]);
            int32_t orig = head[r0 * 64 + c0];
            int32_t cand = lift_entry_q18(orig, d_mod);
            head[r0 * 64 + c0] = cand;
            if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                head_status_out[h] = 1;
                continue;
            }
            uint32_t base_mod = mod_p23_i64((int64_t)orig - (int64_t)d_mod);
            int32_t base_sym = sym_mod_p23(base_mod);
            int ok1 = 0;
            for (int b_bit = 0; b_bit < 32; ++b_bit) {
                int32_t bv = (int32_t)((uint32_t)orig ^ (1U << b_bit));
                if (mod_p23_i64((int64_t)bv) == base_mod) {
                    head[r0 * 64 + c0] = bv;
                    if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                        ok1 = 1;
                        break;
                    }
                }
            }
            if (!ok1) {
                for (int k = -256; k <= 256; ++k) {
                    int64_t try_v = (int64_t)base_sym + (int64_t)k * (int64_t)GF23_P;
                    if (try_v >= -2147483648LL && try_v <= 2147483647LL) {
                        head[r0 * 64 + c0] = (int32_t)try_v;
                        if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                            ok1 = 1;
                            break;
                        }
                    }
                }
            }
            if (ok1) {
                head_status_out[h] = 1;
                continue;
            }
            head[r0 * 64 + c0] = orig;
        }

        /* Branch 2: Row burst (nnz_r == 1 or zero-sum balanced row burst nnz_r == 0, nnz_c >= 1) */
        if ((nnz_r == 1 && nnz_c >= 2) || (nnz_r == 0 && nnz_c >= 1)) {
            int r_start = (nnz_r == 1) ? r0 : 0;
            int r_end   = (nnz_r == 1) ? r0 : 63;
            int32_t saved_row[64];
            int found_r = -1;
            for (int rc = r_start; rc <= r_end; ++rc) {
                memcpy(saved_row, head + rc * 64, 64 * sizeof(int32_t));
                int64_t u1_rc = ((m1 >> rc) & 1ULL) ? -1LL : 1LL;
                for (int j = 0; j < 64; ++j) {
                    uint32_t dm = mod_p23_i64(u1_rc * (int64_t)d_col[j]);
                    head[rc * 64 + j] = lift_entry_q18(saved_row[j], dm);
                }
                if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                    found_r = rc;
                    break;
                }
                memcpy(head + rc * 64, saved_row, 64 * sizeof(int32_t));
            }
            if (found_r >= 0) {
                head_status_out[h] = 2;
                head_coord_out[h * 2 + 0] = found_r;
                head_coord_out[h * 2 + 1] = -1;
                continue;
            }
        }

        /* Branch 3: Column burst (nnz_c == 1 or zero-sum balanced col burst nnz_c == 0, nnz_r >= 1) */
        if ((nnz_c == 1 && nnz_r >= 2) || (nnz_c == 0 && nnz_r >= 1)) {
            int c_start = (nnz_c == 1) ? c0 : 0;
            int c_end   = (nnz_c == 1) ? c0 : 63;
            int32_t saved_col[64];
            int found_c = -1;
            for (int cc = c_start; cc <= c_end; ++cc) {
                for (int i = 0; i < 64; ++i) saved_col[i] = head[i * 64 + cc];
                int64_t u2_cc = ((m2 >> cc) & 1ULL) ? -1LL : 1LL;
                for (int i = 0; i < 64; ++i) {
                    uint32_t dm = mod_p23_i64(u2_cc * (int64_t)d_row[i]);
                    head[i * 64 + cc] = lift_entry_q18(saved_col[i], dm);
                }
                if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                    found_c = cc;
                    break;
                }
                for (int i = 0; i < 64; ++i) head[i * 64 + cc] = saved_col[i];
            }
            if (found_c >= 0) {
                head_status_out[h] = 3;
                head_coord_out[h * 2 + 0] = -1;
                head_coord_out[h * 2 + 1] = found_c;
                continue;
            }
        }

        /* Branch 4: Dense 64x64 Rank-1 Cauchy-Woodbury Cross-Hair Repair over F_{P23} */
        if (nnz_r >= 1 && nnz_c >= 1) {
            int64_t g1_acc = 0;
            int64_t g2_acc = 0;
            for (int i = 0; i < 64; ++i) {
                int64_t u1_i = ((m1 >> i) & 1ULL) ? -1LL : 1LL;
                int64_t u2_i = ((m2 >> i) & 1ULL) ? -1LL : 1LL;
                g1_acc += u1_i * (int64_t)d_row[i];
                g2_acc += u2_i * (int64_t)d_col[i];
            }
            uint32_t g1 = mod_p23_i64(g1_acc);
            uint32_t g2 = mod_p23_i64(g2_acc);
            if (g1 != 0U && g1 == g2) {
                uint32_t inv_g = pow_mod_p23(g1, GF23_P - 2);
                int32_t backup[4096];
                memcpy(backup, head, 4096 * sizeof(int32_t));
                for (int i = 0; i < 64; ++i) {
                    uint64_t dri_ig = ((uint64_t)d_row[i] * (uint64_t)inv_g) % GF23_P;
                    for (int j = 0; j < 64; ++j) {
                        uint32_t dm = (uint32_t)((dri_ig * (uint64_t)d_col[j]) % GF23_P);
                        head[i * 64 + j] = lift_entry_q18(backup[i * 64 + j], dm);
                    }
                }
                if (verify_candidate_i32(head, m1, m2, meta_ref)) {
                    head_status_out[h] = 4;
                    head_coord_out[h * 2 + 0] = -1;
                    head_coord_out[h * 2 + 1] = -1;
                    continue;
                }
                /* Strict 128-bit (meta[0..2] + CRC-32) certification: reject rank-2+ collisions and restore input! */
                memcpy(head, backup, 4096 * sizeof(int32_t));
            }
        }

        head_status_out[h] = 5;
    }

    return detected_total;
}

/* ============================================================================
 * L3-Cache-Resident `16.00 MiB` BF16 (`int16_t[2048][64][64]`) `< 0.60 ms`
 * `_mm256_madd_epi16` AVX2 Double-Helix Scan & 0-Bit-Error In-Place Self-Repair
 * ============================================================================ */
static void compute_head_syndrome_i16(
    const int16_t* head16,
    uint64_t m1,
    uint64_t m2,
    uint32_t* crow_out,
    uint32_t* ccol_out,
    uint32_t* meta3_out
) {
#if defined(__AVX2__)
    __m256i u2_16[4];
    __m256i ones16 = _mm256_set1_epi16(1);
    for (int q = 0; q < 4; ++q) {
        uint32_t b = (uint32_t)((m2 >> (q * 16)) & 0xFFFFU);
        u2_16[q] = _mm256_set_epi16(
            (b & 32768U)?-1:1, (b & 16384U)?-1:1, (b & 8192U)?-1:1, (b & 4096U)?-1:1,
            (b & 2048U)?-1:1,  (b & 1024U)?-1:1,  (b & 512U)?-1:1,  (b & 256U)?-1:1,
            (b & 128U)?-1:1,   (b & 64U)?-1:1,    (b & 32U)?-1:1,   (b & 16U)?-1:1,
            (b & 8U)?-1:1,     (b & 4U)?-1:1,     (b & 2U)?-1:1,    (b & 1U)?-1:1
        );
    }
    __m256i ccol_v[8];
    __m256i csum_v[8];
    __m256i mix_v = _mm256_setzero_si256();
    for (int k = 0; k < 8; ++k) {
        ccol_v[k] = _mm256_setzero_si256();
        csum_v[k] = _mm256_setzero_si256();
    }
    int64_t m_row_acc = 0;
    int32_t crow_raw[64];

    for (int i = 0; i < 64; ++i) {
        const int16_t* row16 = head16 + (i << 6);
        uint32_t r_base = ((uint32_t)(i + 1)) * 0x9E3779B1U;
        int neg_u1 = (int)((m1 >> i) & 1ULL);

        __m256i q0 = _mm256_loadu_si256((const __m256i*)(row16 + 0));
        __m256i q1 = _mm256_loadu_si256((const __m256i*)(row16 + 16));
        __m256i q2 = _mm256_loadu_si256((const __m256i*)(row16 + 32));
        __m256i q3 = _mm256_loadu_si256((const __m256i*)(row16 + 48));

        /* 4 single-cycle VPMADDWD instructions compute all 64 signed products! */
        __m256i d01 = _mm256_add_epi32(_mm256_madd_epi16(q0, u2_16[0]), _mm256_madd_epi16(q1, u2_16[1]));
        __m256i d23 = _mm256_add_epi32(_mm256_madd_epi16(q2, u2_16[2]), _mm256_madd_epi16(q3, u2_16[3]));
        crow_raw[i] = hsum256_epi32(_mm256_add_epi32(d01, d23));

        __m256i s01 = _mm256_add_epi32(_mm256_madd_epi16(q0, ones16), _mm256_madd_epi16(q1, ones16));
        __m256i s23 = _mm256_add_epi32(_mm256_madd_epi16(q2, ones16), _mm256_madd_epi16(q3, ones16));
        m_row_acc += (int64_t)(i + 1) * (int64_t)hsum256_epi32(_mm256_add_epi32(s01, s23));

        __m256i r0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q0));
        __m256i r1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q0, 1));
        __m256i r2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q1));
        __m256i r3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q1, 1));
        __m256i r4 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q2));
        __m256i r5 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q2, 1));
        __m256i r6 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(q3));
        __m256i r7 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(q3, 1));

        csum_v[0] = _mm256_add_epi32(csum_v[0], r0); csum_v[1] = _mm256_add_epi32(csum_v[1], r1);
        csum_v[2] = _mm256_add_epi32(csum_v[2], r2); csum_v[3] = _mm256_add_epi32(csum_v[3], r3);
        csum_v[4] = _mm256_add_epi32(csum_v[4], r4); csum_v[5] = _mm256_add_epi32(csum_v[5], r5);
        csum_v[6] = _mm256_add_epi32(csum_v[6], r6); csum_v[7] = _mm256_add_epi32(csum_v[7], r7);

        if (neg_u1) {
            ccol_v[0] = _mm256_sub_epi32(ccol_v[0], r0); ccol_v[1] = _mm256_sub_epi32(ccol_v[1], r1);
            ccol_v[2] = _mm256_sub_epi32(ccol_v[2], r2); ccol_v[3] = _mm256_sub_epi32(ccol_v[3], r3);
            ccol_v[4] = _mm256_sub_epi32(ccol_v[4], r4); ccol_v[5] = _mm256_sub_epi32(ccol_v[5], r5);
            ccol_v[6] = _mm256_sub_epi32(ccol_v[6], r6); ccol_v[7] = _mm256_sub_epi32(ccol_v[7], r7);
        } else {
            ccol_v[0] = _mm256_add_epi32(ccol_v[0], r0); ccol_v[1] = _mm256_add_epi32(ccol_v[1], r1);
            ccol_v[2] = _mm256_add_epi32(ccol_v[2], r2); ccol_v[3] = _mm256_add_epi32(ccol_v[3], r3);
            ccol_v[4] = _mm256_add_epi32(ccol_v[4], r4); ccol_v[5] = _mm256_add_epi32(ccol_v[5], r5);
            ccol_v[6] = _mm256_add_epi32(ccol_v[6], r6); ccol_v[7] = _mm256_add_epi32(ccol_v[7], r7);
        }

        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r0, _mm256_set1_epi32((int32_t)(r_base + 1U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r1, _mm256_set1_epi32((int32_t)(r_base + 2U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r2, _mm256_set1_epi32((int32_t)(r_base + 3U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r3, _mm256_set1_epi32((int32_t)(r_base + 4U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r4, _mm256_set1_epi32((int32_t)(r_base + 5U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r5, _mm256_set1_epi32((int32_t)(r_base + 6U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r6, _mm256_set1_epi32((int32_t)(r_base + 7U * 0x85EBCA6BU))));
        mix_v = _mm256_add_epi32(mix_v, _mm256_xor_si256(r7, _mm256_set1_epi32((int32_t)(r_base + 8U * 0x85EBCA6BU))));
    }
    int32_t ccol_raw[64];
    int32_t csum_raw[64];
    for (int k = 0; k < 8; ++k) {
        _mm256_storeu_si256((__m256i*)(ccol_raw + k * 8), ccol_v[k]);
        _mm256_storeu_si256((__m256i*)(csum_raw + k * 8), csum_v[k]);
    }
    int64_t m_col_acc = 0;
    for (int i = 0; i < 64; ++i) {
        crow_out[i] = mod_p23_i64((int64_t)crow_raw[i]);
        ccol_out[i] = mod_p23_i64((int64_t)ccol_raw[i]);
        m_col_acc += (int64_t)(i + 1) * (int64_t)csum_raw[i];
    }
    meta3_out[0] = mod_p32_i64(m_row_acc);
    meta3_out[1] = mod_p32_i64(m_col_acc);
    meta3_out[2] = (uint32_t)hsum256_epi32(mix_v);
#else
    int32_t tmp32[4096];
    for (int k = 0; k < 4096; ++k) tmp32[k] = (int32_t)head16[k];
    compute_head_syndrome_scalar(tmp32, m1, m2, crow_out, ccol_out, meta3_out);
#endif
}

static inline int verify_candidate_i16(
    const int16_t* head16,
    uint64_t m1,
    uint64_t m2,
    const uint32_t* meta_ref
) {
    if (crc32_head_8k(head16) != meta_ref[3]) return 0;
    uint32_t c_row_tmp[64], c_col_tmp[64], m_tmp[3];
    compute_head_syndrome_i16(head16, m1, m2, c_row_tmp, c_col_tmp, m_tmp);
    return (m_tmp[0] == meta_ref[0]) && (m_tmp[1] == meta_ref[1]) && (m_tmp[2] == meta_ref[2]);
}

void arkon_helix_encode_all_i16(
    const int16_t* s16_all,
    int n_heads_total,
    const uint64_t* m1_all,
    const uint64_t* m2_all,
    uint32_t* crow_all,
    uint32_t* ccol_all,
    uint32_t* meta_all
) {
    if (n_heads_total <= 0) return;
    arkon_helix_init_crc32();
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < n_heads_total; ++h) {
        const int16_t* head16 = s16_all + (size_t)h * 4096;
        uint32_t* meta4 = meta_all + (size_t)h * 4;
        compute_head_syndrome_i16(head16, m1_all[h], m2_all[h], crow_all + (size_t)h * 64, ccol_all + (size_t)h * 64, meta4);
        meta4[3] = crc32_head_8k(head16);
    }
}

int arkon_helix_scan_and_repair_i16(
    int16_t* s16_all,
    int n_heads_total,
    const uint64_t* m1_all,
    const uint64_t* m2_all,
    const uint32_t* crow_ref_all,
    const uint32_t* ccol_ref_all,
    const uint32_t* meta_ref_all,
    int do_repair,
    int32_t* head_status_out,
    int32_t* head_coord_out
) {
    if (n_heads_total <= 0) return 0;
    arkon_helix_init_crc32();
    int detected_total = 0;
    int h;
    #pragma omp parallel for schedule(static) reduction(+:detected_total)
    for (h = 0; h < n_heads_total; ++h) {
        int16_t* head16 = s16_all + (size_t)h * 4096;
        const uint64_t m1 = m1_all[h];
        const uint64_t m2 = m2_all[h];
        const uint32_t* crow_ref = crow_ref_all + (size_t)h * 64;
        const uint32_t* ccol_ref = ccol_ref_all + (size_t)h * 64;
        const uint32_t* meta_ref = meta_ref_all + (size_t)h * 4;

        uint32_t crow_obs[64], ccol_obs[64], meta_obs[3];
        compute_head_syndrome_i16(head16, m1, m2, crow_obs, ccol_obs, meta_obs);

        uint32_t d_row[64], d_col[64];
        int nnz_r = 0, nnz_c = 0, r0 = -1, c0 = -1;
        for (int i = 0; i < 64; ++i) {
            uint32_t dr = (crow_obs[i] >= crow_ref[i]) ? (crow_obs[i] - crow_ref[i]) : (crow_obs[i] + GF23_P - crow_ref[i]);
            uint32_t dc = (ccol_obs[i] >= ccol_ref[i]) ? (ccol_obs[i] - ccol_ref[i]) : (ccol_obs[i] + GF23_P - ccol_ref[i]);
            d_row[i] = dr; d_col[i] = dc;
            if (dr != 0U) { nnz_r++; r0 = i; }
            if (dc != 0U) { nnz_c++; c0 = i; }
        }
        int do_rep16 = (do_repair & 1);
        int check_clean_crc16 = (do_repair & 2);
        int meta_diff = (meta_obs[0] != meta_ref[0]) || (meta_obs[1] != meta_ref[1]) || (meta_obs[2] != meta_ref[2]);
        if (!meta_diff && nnz_r == 0 && nnz_c == 0 && check_clean_crc16) {
            if (crc32_head_8k(head16) != meta_ref[3]) meta_diff = 1;
        }
        if (nnz_r == 0 && nnz_c == 0 && !meta_diff) {
            head_status_out[h] = 0;
            head_coord_out[h * 2 + 0] = -1;
            head_coord_out[h * 2 + 1] = -1;
            continue;
        }
        detected_total += 1;
        head_coord_out[h * 2 + 0] = (nnz_r == 1) ? r0 : -1;
        head_coord_out[h * 2 + 1] = (nnz_c == 1) ? c0 : -1;
        if (!do_rep16) {
            head_status_out[h] = (nnz_r == 1 && nnz_c == 1) ? 1 : ((nnz_r <= 1 && nnz_c >= 1) ? 2 : ((nnz_c <= 1 && nnz_r >= 1) ? 3 : ((nnz_r >= 1 && nnz_c >= 1) ? 4 : 5)));
            continue;
        }
        /* Since |s16_tilde - s16_true| <= 65535 << GF23_H = 4194296, sym_mod_p23 is ALWAYS 100% exact without wrap! */
        if (nnz_r == 1 && nnz_c == 1) {
            int64_t u2_c0 = ((m2 >> c0) & 1ULL) ? -1LL : 1LL;
            int32_t d = sym_mod_p23(mod_p23_i64(u2_c0 * (int64_t)d_row[r0]));
            int16_t orig = head16[r0 * 64 + c0];
            head16[r0 * 64 + c0] = (int16_t)((int32_t)orig - d);
            if (verify_candidate_i16(head16, m1, m2, meta_ref)) { head_status_out[h] = 1; continue; }
            head16[r0 * 64 + c0] = orig;
        }
        if ((nnz_r == 1 && nnz_c >= 2) || (nnz_r == 0 && nnz_c >= 1)) {
            int r_s = (nnz_r == 1) ? r0 : 0, r_e = (nnz_r == 1) ? r0 : 63, found_r = -1;
            int16_t saved[64];
            for (int rc = r_s; rc <= r_e; ++rc) {
                memcpy(saved, head16 + rc * 64, 64 * sizeof(int16_t));
                int64_t u1_rc = ((m1 >> rc) & 1ULL) ? -1LL : 1LL;
                for (int j = 0; j < 64; ++j) {
                    int32_t d = sym_mod_p23(mod_p23_i64(u1_rc * (int64_t)d_col[j]));
                    head16[rc * 64 + j] = (int16_t)((int32_t)saved[j] - d);
                }
                if (verify_candidate_i16(head16, m1, m2, meta_ref)) { found_r = rc; break; }
                memcpy(head16 + rc * 64, saved, 64 * sizeof(int16_t));
            }
            if (found_r >= 0) { head_status_out[h] = 2; head_coord_out[h * 2 + 0] = found_r; head_coord_out[h * 2 + 1] = -1; continue; }
        }
        if ((nnz_c == 1 && nnz_r >= 2) || (nnz_c == 0 && nnz_r >= 1)) {
            int c_s = (nnz_c == 1) ? c0 : 0, c_e = (nnz_c == 1) ? c0 : 63, found_c = -1;
            int16_t saved[64];
            for (int cc = c_s; cc <= c_e; ++cc) {
                for (int i = 0; i < 64; ++i) saved[i] = head16[i * 64 + cc];
                int64_t u2_cc = ((m2 >> cc) & 1ULL) ? -1LL : 1LL;
                for (int i = 0; i < 64; ++i) {
                    int32_t d = sym_mod_p23(mod_p23_i64(u2_cc * (int64_t)d_row[i]));
                    head16[i * 64 + cc] = (int16_t)((int32_t)saved[i] - d);
                }
                if (verify_candidate_i16(head16, m1, m2, meta_ref)) { found_c = cc; break; }
                for (int i = 0; i < 64; ++i) head16[i * 64 + cc] = saved[i];
            }
            if (found_c >= 0) { head_status_out[h] = 3; head_coord_out[h * 2 + 0] = -1; head_coord_out[h * 2 + 1] = found_c; continue; }
        }
        if (nnz_r >= 1 && nnz_c >= 1) {
            int64_t g1_acc = 0, g2_acc = 0;
            for (int i = 0; i < 64; ++i) {
                g1_acc += (((m1 >> i) & 1ULL) ? -1LL : 1LL) * (int64_t)d_row[i];
                g2_acc += (((m2 >> i) & 1ULL) ? -1LL : 1LL) * (int64_t)d_col[i];
            }
            uint32_t g1 = mod_p23_i64(g1_acc), g2 = mod_p23_i64(g2_acc);
            if (g1 != 0U && g1 == g2) {
                int16_t backup16[4096];
                memcpy(backup16, head16, sizeof(backup16));
                uint32_t inv_g = pow_mod_p23(g1, GF23_P - 2);
                for (int i = 0; i < 64; ++i) {
                    uint64_t dri_ig = ((uint64_t)d_row[i] * (uint64_t)inv_g) % GF23_P;
                    for (int j = 0; j < 64; ++j) {
                        int32_t d = sym_mod_p23((uint32_t)((dri_ig * (uint64_t)d_col[j]) % GF23_P));
                        head16[i * 64 + j] = (int16_t)((int32_t)backup16[i * 64 + j] - d);
                    }
                }
                if (verify_candidate_i16(head16, m1, m2, meta_ref)) {
                    head_status_out[h] = 4; head_coord_out[h * 2 + 0] = -1; head_coord_out[h * 2 + 1] = -1;
                    continue;
                }
                memcpy(head16, backup16, sizeof(backup16));
            }
        }
        head_status_out[h] = 5;
    }
    return detected_total;
}
"""

_C11_LIB_SINGLETON: Optional[ctypes.CDLL] = None
_C11_BUILD_ATTEMPTED: bool = False
_C11_BUILD_LOCK = threading.Lock()


def _private_helix_c11_cache_dir() -> pathlib.Path:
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


def _host_supports_avx2() -> bool:
    mach = platform.machine().lower()
    if mach not in ("x86_64", "amd64"):
        return False
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
            return "avx2" in txt.split()
        except OSError:
            return False
    return False


def get_compiled_c11_helix_lib() -> Optional[ctypes.CDLL]:
    """
    Auto-compiles the portable `C11` (`-std=c11 -O3 -fopenmp`) Double-Helix `< 1.0 ms` scan & repair kernel
    in a private `0o700` user cache directory when `gcc` or `clang` is present on PATH; gracefully falls back
    to the bit-identical pure-NumPy engine when no C compiler is installed.
    """
    global _C11_LIB_SINGLETON, _C11_BUILD_ATTEMPTED
    with _C11_BUILD_LOCK:
        if _C11_BUILD_ATTEMPTED:
            return _C11_LIB_SINGLETON
        _C11_BUILD_ATTEMPTED = True

        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            return None

        try:
            ext = ".dll" if platform.system().lower().startswith("win") else ".so"
            has_avx2 = _host_supports_avx2()
            key_str = f"{_HELIX_C11_SRC}|{cc}|{platform.system()}|{platform.machine()}|avx2={int(has_avx2)}"
            src_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
            cache_dir = _private_helix_c11_cache_dir()
            so_path = cache_dir / f"libarkon_helix_{src_hash}{ext}"
            c_path = cache_dir / f"arkon_helix_{src_hash}.{os.getpid()}.{threading.get_ident()}.c"
            tmp_so = cache_dir / f".libarkon_helix_{src_hash}.{os.getpid()}.{threading.get_ident()}{ext}"

            if not so_path.exists():
                c_path.write_text(_HELIX_C11_SRC, encoding="utf-8", newline="\n")
                try:
                    base_c11 = ["-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno"]
                    flag_candidates: List[List[str]] = []
                    if os.name != "nt":
                        if has_avx2:
                            flag_candidates.append([*base_c11, "-mavx2", "-fopenmp", "-shared", "-fPIC"])
                            flag_candidates.append([*base_c11, "-mavx2", "-shared", "-fPIC"])
                        flag_candidates.append([*base_c11, "-fopenmp", "-shared", "-fPIC"])
                        flag_candidates.append([*base_c11, "-shared", "-fPIC"])
                    else:
                        flag_candidates.append([*base_c11, "-shared"])
                    built = False
                    for flags in flag_candidates:
                        r = subprocess.run([cc, *flags, str(c_path), "-o", str(tmp_so)], capture_output=True, timeout=30)
                        if r.returncode == 0 and tmp_so.exists():
                            os.replace(tmp_so, so_path)
                            built = True
                            break
                    if not built and not so_path.exists():
                        return None
                finally:
                    for p_clean in (c_path, tmp_so):
                        try:
                            if p_clean.exists():
                                p_clean.unlink()
                        except OSError:
                            pass

            if not so_path.exists():
                return None

            lib = ctypes.CDLL(str(so_path))
            lib.arkon_helix_encode_all.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.arkon_helix_encode_all.restype = None

            lib.arkon_helix_scan_and_repair.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.arkon_helix_scan_and_repair.restype = ctypes.c_int

            lib.arkon_helix_encode_all_i16.argtypes = [
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.arkon_helix_encode_all_i16.restype = None

            lib.arkon_helix_scan_and_repair_i16.argtypes = [
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.arkon_helix_scan_and_repair_i16.restype = ctypes.c_int
            _C11_LIB_SINGLETON = lib
            return lib
        except Exception:
            return None


# ==============================================================================
# 5. Pure-NumPy Bit-Identical Reference Implementation (`0` Compiler Dependency)
# ==============================================================================


def _sym_mod_p23_np(arr_u32: np.ndarray) -> np.ndarray:
    x = np.asarray(arr_u32, dtype=np.int64)
    return np.where(x > GF23_HALF, x - GF23_PRIME, x).astype(np.int32)


def _lift_entry_q18_np(s_tilde: np.ndarray, delta_mod: np.ndarray) -> np.ndarray:
    st = np.asarray(s_tilde, dtype=np.int64)
    dm = np.asarray(delta_mod, dtype=np.int64)
    d_sym = np.where(dm > GF23_HALF, dm - GF23_PRIME, dm)
    cand1 = st - d_sym
    wide_band = 64 * int(GF23_HALF)
    in_band1 = (cand1 >= -wide_band) & (cand1 <= wide_band)
    s_mod = (st - dm) % GF23_PRIME
    cand2 = np.where(s_mod > GF23_HALF, s_mod - GF23_PRIME, s_mod)
    out = np.where(dm == 0, st, np.where(in_band1, cand1, cand2))
    return out.astype(np.int32)


def _build_mix_tags_64x8_u32() -> np.ndarray:
    ii = np.arange(1, 65, dtype=np.uint32)[:, None] * np.uint32(0x9E3779B1)
    kk = np.arange(1, 9, dtype=np.uint32)[None, :] * np.uint32(0x85EBCA6B)
    return (ii + kk)[:, :, None].astype(np.uint32)


_MIX_TAGS_64X8X1_U32: np.ndarray = _build_mix_tags_64x8_u32()


def _encode_syndromes_numpy(
    s_q18: np.ndarray,
    basis: AntiparallelWatsonCrickBasis,
    compute_crc32: bool = True,
    crc_raw_view: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy bit-exact equivalent of `arkon_helix_encode_all` & `arkon_helix_encode_all_i16`."""
    L, H, _, _ = s_q18.shape
    s64 = s_q18.astype(np.int64)
    u1_64 = basis.u1.astype(np.int64)
    u2_64 = basis.u2.astype(np.int64)

    crow = ((s64 @ u2_64[..., None])[..., 0] % GF23_PRIME).astype(np.uint32)
    ccol = ((u1_64[..., None, :] @ s64)[..., 0, :] % GF23_PRIME).astype(np.uint32)

    row_sums = np.sum(s64, axis=-1)  # [L, H, 64]
    col_sums = np.sum(s64, axis=-2)  # [L, H, 64]
    idx_1_64 = np.arange(1, 65, dtype=np.int64)[None, None, :]

    m_row = (np.sum(row_sums * idx_1_64, axis=-1) % GF32_PRIME).astype(np.uint32)
    m_col = (np.sum(col_sums * idx_1_64, axis=-1) % GF32_PRIME).astype(np.uint32)
    s_i32_le = np.ascontiguousarray(s_q18, dtype="<i4")
    s_u32 = s_i32_le.view(np.uint32).reshape(L, H, 64, 8, 8)
    m_mix = np.sum(s_u32 ^ _MIX_TAGS_64X8X1_U32[None, None], axis=(-3, -2, -1), dtype=np.uint32)

    if compute_crc32:
        raw_src = s_i32_le if crc_raw_view is None else np.ascontiguousarray(crc_raw_view)
        crc = np.empty((L, H), dtype=np.uint32)
        for l_i in range(L):
            for h_i in range(H):
                crc[l_i, h_i] = zlib.crc32(raw_src[l_i, h_i].tobytes()) & 0xFFFFFFFF
    else:
        crc = np.zeros((L, H), dtype=np.uint32)

    meta = np.stack([m_row, m_col, m_mix, crc], axis=-1)
    return crow, ccol, meta


def _head_crc32_np(head_i32: np.ndarray) -> int:
    return int(zlib.crc32(np.ascontiguousarray(head_i32, dtype="<i4").tobytes()) & 0xFFFFFFFF)


def _verify_head_candidate_i32_np(
    head_i32: np.ndarray,
    u1_i64: np.ndarray,
    u2_i64: np.ndarray,
    meta_ref_4: np.ndarray,
) -> bool:
    if _head_crc32_np(head_i32) != int(meta_ref_4[3]):
        return False
    s64 = head_i32.astype(np.int64)
    idx_1_64 = np.arange(1, 65, dtype=np.int64)
    m_row = int((np.sum(np.sum(s64, axis=-1) * idx_1_64)) % GF32_PRIME)
    if m_row != int(meta_ref_4[0]):
        return False
    m_col = int((np.sum(np.sum(s64, axis=-2) * idx_1_64)) % GF32_PRIME)
    if m_col != int(meta_ref_4[1]):
        return False
    s_u32 = np.ascontiguousarray(head_i32, dtype="<i4").view(np.uint32).reshape(64, 8, 8)
    m_mix = int(np.sum(s_u32 ^ _MIX_TAGS_64X8X1_U32, dtype=np.uint32))
    _ = (u1_i64, u2_i64)
    return m_mix == int(meta_ref_4[2])


def _verify_head_candidate_i16_np(
    head_i16: np.ndarray,
    meta_ref_4: np.ndarray,
) -> bool:
    h_le = np.ascontiguousarray(head_i16, dtype="<i2")
    if int(zlib.crc32(h_le.tobytes()) & 0xFFFFFFFF) != int(meta_ref_4[3]):
        return False
    s64 = head_i16.astype(np.int64)
    idx_1_64 = np.arange(1, 65, dtype=np.int64)
    m_row = int((np.sum(np.sum(s64, axis=-1) * idx_1_64)) % GF32_PRIME)
    if m_row != int(meta_ref_4[0]):
        return False
    m_col = int((np.sum(np.sum(s64, axis=-2) * idx_1_64)) % GF32_PRIME)
    if m_col != int(meta_ref_4[1]):
        return False
    s_u32 = np.ascontiguousarray(head_i16.astype(np.int32), dtype="<i4").view(np.uint32).reshape(64, 8, 8)
    m_mix = int(np.sum(s_u32 ^ _MIX_TAGS_64X8X1_U32, dtype=np.uint32))
    return m_mix == int(meta_ref_4[2])


def _scan_and_repair_numpy(
    s_q18_inplace: np.ndarray,
    basis: AntiparallelWatsonCrickBasis,
    crow_ref: np.ndarray,
    ccol_ref: np.ndarray,
    meta_ref: np.ndarray,
    do_repair: bool = True,
    verify_clean_crc32: bool = False,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Pure-NumPy bit-exact equivalent of `arkon_helix_scan_and_repair`."""
    L, H, _, _ = s_q18_inplace.shape
    crow_obs, ccol_obs, meta_obs = _encode_syndromes_numpy(s_q18_inplace, basis, compute_crc32=bool(verify_clean_crc32))

    d_row_all = ((crow_obs.astype(np.int64) - crow_ref.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
    d_col_all = ((ccol_obs.astype(np.int64) - ccol_ref.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
    meta_end = 4 if verify_clean_crc32 else 3
    mismatch_mask = (
        np.any(d_row_all != 0, axis=-1)
        | np.any(d_col_all != 0, axis=-1)
        | np.any(meta_obs[..., :meta_end] != meta_ref[..., :meta_end], axis=-1)
    )

    status = np.zeros((L, H), dtype=np.int32)
    coords = np.full((L, H, 2), -1, dtype=np.int32)
    flagged_indices = np.argwhere(mismatch_mask)

    for l_idx_a, h_idx_a in flagged_indices:
        li, hi = int(l_idx_a), int(h_idx_a)
        head = s_q18_inplace[li, hi]
        d_row = d_row_all[li, hi]
        d_col = d_col_all[li, hi]
        u1 = basis.u1[li, hi].astype(np.int64)
        u2 = basis.u2[li, hi].astype(np.int64)
        m_ref_lh = meta_ref[li, hi]

        nz_r = np.flatnonzero(d_row)
        nz_c = np.flatnonzero(d_col)
        nnz_r, nnz_c = int(nz_r.size), int(nz_c.size)
        r0 = int(nz_r[0]) if nnz_r == 1 else -1
        c0 = int(nz_c[0]) if nnz_c == 1 else -1
        coords[li, hi, 0] = r0
        coords[li, hi, 1] = c0

        if not do_repair:
            if nnz_r == 1 and nnz_c == 1:
                status[li, hi] = LESION_SINGLE_ELEMENT
            elif nnz_r <= 1 and nnz_c >= 1:
                status[li, hi] = LESION_ROW_BURST
            elif nnz_c <= 1 and nnz_r >= 1:
                status[li, hi] = LESION_COL_BURST
            elif nnz_r >= 1 and nnz_c >= 1:
                status[li, hi] = LESION_RANK1_HEAD
            else:
                status[li, hi] = LESION_UNRECOVERABLE_HIGH_RANK
            continue

        # Branch 1: Single-element (r0, c0) lesion
        if nnz_r == 1 and nnz_c == 1:
            d_mod = int((int(u2[c0]) * int(d_row[r0])) % GF23_PRIME)
            orig_val = int(head[r0, c0])
            head[r0, c0] = int(_lift_entry_q18_np(np.array(orig_val), np.array(d_mod)))
            if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                status[li, hi] = LESION_SINGLE_ELEMENT
                continue
            base_mod = (orig_val - d_mod) % GF23_PRIME
            base_sym = int(base_mod - GF23_PRIME if base_mod > GF23_HALF else base_mod)
            repaired_1 = False
            u_orig = orig_val & 0xFFFFFFFF
            for b_bit in range(32):
                ub = u_orig ^ (1 << b_bit)
                bv = ub - 0x100000000 if ub >= 0x80000000 else ub
                if (bv % GF23_PRIME) == base_mod:
                    head[r0, c0] = np.int32(bv)
                    if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                        repaired_1 = True
                        break
            if not repaired_1:
                for k_wrap in range(-256, 257):
                    try_v = base_sym + k_wrap * GF23_PRIME
                    if -2147483648 <= try_v <= 2147483647:
                        head[r0, c0] = np.int32(try_v)
                        if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                            repaired_1 = True
                            break
            if repaired_1:
                status[li, hi] = LESION_SINGLE_ELEMENT
                continue
            head[r0, c0] = np.int32(orig_val)

        # Branch 2: Row burst (including balanced zero-sum row burst where nnz_r == 0)
        if (nnz_r == 1 and nnz_c >= 2) or (nnz_r == 0 and nnz_c >= 1):
            cand_rows = [r0] if nnz_r == 1 else list(range(64))
            found_r = -1
            for rc in cand_rows:
                saved_row = head[rc].copy()
                dm_vec = ((int(u1[rc]) * d_col.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
                head[rc] = _lift_entry_q18_np(saved_row, dm_vec)
                if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                    found_r = rc
                    break
                head[rc] = saved_row
            if found_r >= 0:
                status[li, hi] = LESION_ROW_BURST
                coords[li, hi] = (found_r, -1)
                continue

        # Branch 3: Column burst (including balanced zero-sum column burst where nnz_c == 0)
        if (nnz_c == 1 and nnz_r >= 2) or (nnz_c == 0 and nnz_r >= 1):
            cand_cols = [c0] if nnz_c == 1 else list(range(64))
            found_c = -1
            for cc in cand_cols:
                saved_col = head[:, cc].copy()
                dm_vec = ((int(u2[cc]) * d_row.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
                head[:, cc] = _lift_entry_q18_np(saved_col, dm_vec)
                if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                    found_c = cc
                    break
                head[:, cc] = saved_col
            if found_c >= 0:
                status[li, hi] = LESION_COL_BURST
                coords[li, hi] = (-1, found_c)
                continue

        # Branch 4: Dense 64x64 Rank-1 Cauchy-Woodbury Cross-Hair Repair over F_{P23} (128-bit meta4 certified!)
        if nnz_r >= 1 and nnz_c >= 1:
            g1 = int(np.sum(u1 * d_row.astype(np.int64)) % GF23_PRIME)
            g2 = int(np.sum(u2 * d_col.astype(np.int64)) % GF23_PRIME)
            if g1 != 0 and g1 == g2:
                backup_head = head.copy()
                inv_g = pow(g1, GF23_PRIME - 2, GF23_PRIME)
                dri_ig = (d_row.astype(np.int64) * inv_g) % GF23_PRIME
                dm_mat = ((dri_ig[:, None] * d_col.astype(np.int64)[None, :]) % GF23_PRIME).astype(np.uint32)
                head[:, :] = _lift_entry_q18_np(backup_head, dm_mat)
                if _verify_head_candidate_i32_np(head, u1, u2, m_ref_lh):
                    status[li, hi] = LESION_RANK1_HEAD
                    coords[li, hi] = (-1, -1)
                    continue
                head[:, :] = backup_head

        status[li, hi] = LESION_UNRECOVERABLE_HIGH_RANK

    return int(flagged_indices.shape[0]), status, coords


# ==============================================================================
# 6. `AntiparallelComplementaryStrand` (`768.000 KiB`) & `ArkonDoubleHelixEngine`
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class AntiparallelComplementaryStrand:
    """
    Byte-exact `768.000000 KiB` (`786,432` B = `384 B/head`) `3'<-5'` Antiparallel Complementary
    Syndrome Strand `C_bar_t` paired with a `[32, 64, 64, 64]` `.arkdb` forward `5'->3'` Sense Strand.

    Wire layout per `(layer l, head h)` (`384` bytes exact):
      - `bytes[0:184]`   : `64 x 23-bit` `c_row_gf23` (`(S_{l,h} @ u_2) mod P_23`),
      - `bytes[184:368]` : `64 x 23-bit` `c_col_gf23` (`(u_1^T @ S_{l,h}) mod P_23`),
      - `bytes[368:384]` : `4 x uint32` little-endian `(m_row_p32, m_col_p32, m_aux_p32, crc32_head)`.
    """

    n_layers: int
    n_heads: int
    wire_bytes_384: np.ndarray  # uint8[L, H, 384] -> exact 786,432 B for [32, 64]
    basis_seed: int = 0x1420A4C048E11C05
    # Unpacked fast L1 working views (derived 1-to-1 from `wire_bytes_384`, 0 extra `.arkdb` file bytes)
    c_row_gf23: Optional[np.ndarray] = None
    c_col_gf23: Optional[np.ndarray] = None
    meta_u32: Optional[np.ndarray] = None

    @property
    def serialized_bytes(self) -> int:
        return int(self.wire_bytes_384.nbytes)

    @property
    def serialized_kib(self) -> float:
        return float(self.wire_bytes_384.nbytes) / 1024.0

    @property
    def overhead_pct_vs_bf16_arkdb(self) -> float:
        bf16_bytes = self.n_layers * self.n_heads * 64 * 64 * 2
        return 100.0 * float(self.wire_bytes_384.nbytes) / float(bf16_bytes)

    @property
    def overhead_pct_vs_q18_arkdb(self) -> float:
        q18_bytes = self.n_layers * self.n_heads * 64 * 64 * 4
        return 100.0 * float(self.wire_bytes_384.nbytes) / float(q18_bytes)

    def to_bytes(self) -> bytes:
        """Serializes raw `786,432`-byte (`768.000 KiB`) complementary strand buffer."""
        return np.ascontiguousarray(self.wire_bytes_384, dtype=np.uint8).tobytes()

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        n_layers: int = HELIX_N_LAYERS,
        n_heads: int = HELIX_N_HEADS,
        basis_seed: int = 0x1420A4C048E11C05,
    ) -> "AntiparallelComplementaryStrand":
        expected = n_layers * n_heads * HELIX_BYTES_PER_HEAD
        if len(raw) != expected:
            raise ValueError(f"Expected {expected} bytes for [{n_layers}, {n_heads}] strand, got {len(raw)}")
        wire = np.frombuffer(raw, dtype=np.uint8).copy().reshape(n_layers, n_heads, HELIX_BYTES_PER_HEAD)
        crow = unpack_184b_to_gf23_64(wire[..., 0:184])
        ccol = unpack_184b_to_gf23_64(wire[..., 184:368])
        meta = np.ascontiguousarray(wire[..., 368:384]).view("<u4").copy()
        return cls(
            n_layers=n_layers,
            n_heads=n_heads,
            wire_bytes_384=wire,
            basis_seed=basis_seed,
            c_row_gf23=crow,
            c_col_gf23=ccol,
            meta_u32=meta,
        )

    def unpacked_views(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.c_row_gf23 is not None and self.c_col_gf23 is not None and self.meta_u32 is not None:
            return self.c_row_gf23, self.c_col_gf23, self.meta_u32
        crow = unpack_184b_to_gf23_64(self.wire_bytes_384[..., 0:184])
        ccol = unpack_184b_to_gf23_64(self.wire_bytes_384[..., 184:368])
        meta = np.ascontiguousarray(self.wire_bytes_384[..., 368:384]).view("<u4").copy()
        return crow, ccol, meta


@dataclasses.dataclass(frozen=True)
class HeadLesionDiagnosis:
    """Exact diagnosis and repair outcome for a single `(layer, head)` block."""

    layer: int
    head: int
    lesion_code: int
    lesion_type: str
    row_coord: int  # 0..63 when localized to a single row, else -1
    col_coord: int  # 0..63 when localized to a single col, else -1
    crc32_verified_exact: bool


@dataclasses.dataclass(frozen=True)
class HelixRepairReport:
    """Telemetry & cryptographic integrity report for a Double-Helix `MutS / MutL` pass."""

    detected_head_count: int
    repaired_exact_head_count: int
    false_unrecovered_count: int
    latency_ms: float
    backend_used: str
    strand_bytes: int
    strand_kib: float
    overhead_pct_vs_bf16: float
    sha256_before: str
    sha256_after: str
    forward_strand_unchanged: bool
    diagnoses: Tuple[HeadLesionDiagnosis, ...]


class ArkonDoubleHelixEngine:
    """
    Production `Arkon-Helix` (`MutS / MutL`) Double-Helix State Integrity & `< 1.0 ms` Self-Repair Engine.
    Operates directly on `[L, H, 64, 64]` `Q14.18` (`int32`) or `FP32`/`BF16` `.arkdb` states (`0` weights trained).
    """

    def __init__(
        self,
        n_layers: int = HELIX_N_LAYERS,
        n_heads: int = HELIX_N_HEADS,
        seed: int = 0x1420A4C048E11C05,
        prefer_c11: bool = True,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.basis = get_canonical_watson_crick_basis(self.n_layers, self.n_heads, seed)
        self._c11 = get_compiled_c11_helix_lib() if prefer_c11 else None

        # Contiguous C buffers for zero-copy C11 FFI calls
        self._m1_c = np.ascontiguousarray(self.basis.u1_neg_mask_u64.reshape(-1), dtype=np.uint64)
        self._m2_c = np.ascontiguousarray(self.basis.u2_neg_mask_u64.reshape(-1), dtype=np.uint64)
        self._w1_c = np.ascontiguousarray(self.basis.w1.reshape(-1, 64), dtype=np.int32)
        self._w2_c = np.ascontiguousarray(self.basis.w2.reshape(-1, 64), dtype=np.int32)

    @property
    def backend_name(self) -> str:
        return "c11_openmp_simd" if self._c11 is not None else "numpy_vectorized"

    def synthesize_complementary_strand_q18(self, state_q18: np.ndarray) -> AntiparallelComplementaryStrand:
        """Synthesizes the `768.000 KiB` (`+4.6875%`) `3'<-5'` complementary syndrome strand from `Q14.18` `S_t`."""
        s = self._validate_shape_i32(state_q18)
        L, H = self.n_layers, self.n_heads
        n_tot = L * H

        if self._c11 is not None:
            crow = np.empty((L, H, 64), dtype=np.uint32)
            ccol = np.empty((L, H, 64), dtype=np.uint32)
            meta = np.empty((L, H, 4), dtype=np.uint32)
            self._c11.arkon_helix_encode_all(
                s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int(n_tot),
                self._m1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                self._m2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                self._w1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._w2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                crow.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ccol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
        else:
            crow, ccol, meta = _encode_syndromes_numpy(s, self.basis)

        wire = np.empty((L, H, HELIX_BYTES_PER_HEAD), dtype=np.uint8)
        wire[..., 0:184] = pack_gf23_64_to_184b(crow)
        wire[..., 184:368] = pack_gf23_64_to_184b(ccol)
        wire[..., 368:384] = np.ascontiguousarray(meta, dtype="<u4").view(np.uint8).reshape(L, H, 16)

        return AntiparallelComplementaryStrand(
            n_layers=L,
            n_heads=H,
            wire_bytes_384=wire,
            basis_seed=self.basis.seed,
            c_row_gf23=crow,
            c_col_gf23=ccol,
            meta_u32=meta,
        )

    def synthesize_complementary_strand_float(
        self,
        state_f32: np.ndarray,
    ) -> Tuple[np.ndarray, AntiparallelComplementaryStrand]:
        """Snaps float32 `.arkdb` `wkv` state to canonical `Q14.18` and synthesizes its `768.000 KiB` strand."""
        sq = self._normalize_wkv_shape(state_f32)
        s_q18 = float_to_q18_i32(sq)
        strand = self.synthesize_complementary_strand_q18(s_q18)
        return s_q18, strand

    def scan_and_repair_q18(
        self,
        state_q18: np.ndarray,
        strand: AntiparallelComplementaryStrand,
        *,
        in_place: bool = False,
        do_repair: bool = True,
        compute_sha256: bool = True,
        verify_clean_crc32: bool = False,
    ) -> Tuple[np.ndarray, HelixRepairReport]:
        """
        Executes `MutS` mismatch localization + `MutL` Complementary Cross-Hair algebraic self-repair
        across all `2,048` `(layer, head)` blocks.
        Healthy heads (`mismatch == 0`) are NEVER written (`0` false-positive mutations, `SHA-256` 100% preserved).
        """
        s_in = self._validate_shape_i32(state_q18)
        s_work = s_in if (in_place and s_in.flags.c_contiguous) else np.array(s_in, dtype=np.int32, copy=True, order="C")
        sha_before = state_sha256_hex(s_work) if compute_sha256 else ""

        crow_ref, ccol_ref, meta_ref = strand.unpacked_views()
        crow_c = np.ascontiguousarray(crow_ref, dtype=np.uint32)
        ccol_c = np.ascontiguousarray(ccol_ref, dtype=np.uint32)
        meta_c = np.ascontiguousarray(meta_ref, dtype=np.uint32)

        L, H = self.n_layers, self.n_heads
        n_tot = L * H

        t0 = time.perf_counter()
        if self._c11 is not None:
            status = np.zeros((L, H), dtype=np.int32)
            coords = np.full((L, H, 2), -1, dtype=np.int32)
            det_n = int(
                self._c11.arkon_helix_scan_and_repair(
                    s_work.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int(n_tot),
                    self._m1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    self._m2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    self._w1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._w2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    crow_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ccol_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    meta_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_int((1 if do_repair else 0) | (2 if verify_clean_crc32 else 0)),
                    status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    coords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            used_backend = "c11_openmp_simd"
        else:
            det_n, status, coords = _scan_and_repair_numpy(
                s_work, self.basis, crow_c, ccol_c, meta_c, do_repair=do_repair, verify_clean_crc32=verify_clean_crc32
            )
            used_backend = "numpy_vectorized"
        lat_ms = (time.perf_counter() - t0) * 1000.0

        sha_after = state_sha256_hex(s_work) if compute_sha256 else ""
        unchanged = (sha_before == sha_after) if compute_sha256 else (det_n == 0)

        diags: List[HeadLesionDiagnosis] = []
        exact_n = 0
        unrec_n = 0
        if det_n > 0:
            for li_a, hi_a in np.argwhere(status != LESION_NONE):
                li, hi = int(li_a), int(hi_a)
                code = int(status[li, hi])
                crc_ok = (_head_crc32_np(s_work[li, hi]) == int(meta_c[li, hi, 3])) if do_repair else False
                if crc_ok:
                    exact_n += 1
                elif do_repair:
                    unrec_n += 1
                diags.append(
                    HeadLesionDiagnosis(
                        layer=li,
                        head=hi,
                        lesion_code=code,
                        lesion_type=LESION_CODE_NAMES.get(code, "unknown"),
                        row_coord=int(coords[li, hi, 0]),
                        col_coord=int(coords[li, hi, 1]),
                        crc32_verified_exact=crc_ok,
                    )
                )

        rep = HelixRepairReport(
            detected_head_count=det_n,
            repaired_exact_head_count=exact_n,
            false_unrecovered_count=unrec_n,
            latency_ms=round(lat_ms, 5),
            backend_used=used_backend,
            strand_bytes=strand.serialized_bytes,
            strand_kib=strand.serialized_kib,
            overhead_pct_vs_bf16=strand.overhead_pct_vs_bf16_arkdb,
            sha256_before=sha_before,
            sha256_after=sha_after,
            forward_strand_unchanged=unchanged,
            diagnoses=tuple(diags),
        )
        return s_work, rep

    def synthesize_complementary_strand_bf16(self, state_bf16_u16: np.ndarray) -> AntiparallelComplementaryStrand:
        """
        Synthesizes the `768.000 KiB` (`+4.6875%`) complementary syndrome strand directly over the
        `16.000 MiB` `BF16` (`uint16` / `int16` raw IEEE-754 bits) `.arkdb` forward strand.
        """
        u16 = self._validate_shape_u16(state_bf16_u16)
        s16 = u16.view(np.int16)
        L, H = self.n_layers, self.n_heads
        n_tot = L * H

        if self._c11 is not None:
            crow = np.empty((L, H, 64), dtype=np.uint32)
            ccol = np.empty((L, H, 64), dtype=np.uint32)
            meta = np.empty((L, H, 4), dtype=np.uint32)
            self._c11.arkon_helix_encode_all_i16(
                s16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_int(n_tot),
                self._m1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                self._m2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                crow.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ccol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
        else:
            s16_le = np.ascontiguousarray(s16, dtype="<i2")
            crow, ccol, meta = _encode_syndromes_numpy(s16.astype(np.int32), self.basis, compute_crc32=True, crc_raw_view=s16_le)

        wire = np.empty((L, H, HELIX_BYTES_PER_HEAD), dtype=np.uint8)
        wire[..., 0:184] = pack_gf23_64_to_184b(crow)
        wire[..., 184:368] = pack_gf23_64_to_184b(ccol)
        wire[..., 368:384] = np.ascontiguousarray(meta, dtype="<u4").view(np.uint8).reshape(L, H, 16)
        return AntiparallelComplementaryStrand(
            n_layers=L, n_heads=H, wire_bytes_384=wire, basis_seed=self.basis.seed,
            c_row_gf23=crow, c_col_gf23=ccol, meta_u32=meta,
        )

    def scan_and_repair_bf16(
        self,
        state_bf16_u16: np.ndarray,
        strand: AntiparallelComplementaryStrand,
        *,
        in_place: bool = False,
        do_repair: bool = True,
        compute_sha256: bool = True,
        verify_clean_crc32: bool = False,
    ) -> Tuple[np.ndarray, HelixRepairReport]:
        """
        L3-cache-resident `< 0.60 ms` `MutS / MutL` scan & `0`-bit-error in-place self-repair directly on
        the `16.000 MiB` `BF16` (`uint16`) `.arkdb` forward strand (`0` bit error across all 16 bits `0..15`,
        including sign bit 15, exponent bit 14 `NaN`/`Inf`/`2.5e38` flips, row/col bursts, and rank-1 lesions).
        """
        u_in = self._validate_shape_u16(state_bf16_u16)
        u_work = u_in if (in_place and u_in.flags.c_contiguous) else np.array(u_in, dtype=np.uint16, copy=True, order="C")
        s16 = u_work.view(np.int16)
        sha_before = state_sha256_hex(u_work) if compute_sha256 else ""

        crow_ref, ccol_ref, meta_ref = strand.unpacked_views()
        crow_c = np.ascontiguousarray(crow_ref, dtype=np.uint32)
        ccol_c = np.ascontiguousarray(ccol_ref, dtype=np.uint32)
        meta_c = np.ascontiguousarray(meta_ref, dtype=np.uint32)
        L, H = self.n_layers, self.n_heads
        n_tot = L * H

        t0 = time.perf_counter()
        if self._c11 is not None:
            status = np.zeros((L, H), dtype=np.int32)
            coords = np.full((L, H, 2), -1, dtype=np.int32)
            det_n = int(
                self._c11.arkon_helix_scan_and_repair_i16(
                    s16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    ctypes.c_int(n_tot),
                    self._m1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    self._m2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    crow_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ccol_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    meta_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_int((1 if do_repair else 0) | (2 if verify_clean_crc32 else 0)),
                    status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    coords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            used_backend = "c11_avx2_i16_openmp"
        else:
            # Pure-NumPy bit-exact i16 fallback
            s16_le = np.ascontiguousarray(s16, dtype="<i2") if verify_clean_crc32 else None
            crow_obs, ccol_obs, meta_obs = _encode_syndromes_numpy(
                s16.astype(np.int32), self.basis, compute_crc32=bool(verify_clean_crc32), crc_raw_view=s16_le
            )
            d_row_all = ((crow_obs.astype(np.int64) - crow_c.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
            d_col_all = ((ccol_obs.astype(np.int64) - ccol_c.astype(np.int64)) % GF23_PRIME).astype(np.uint32)
            meta_end16 = 4 if verify_clean_crc32 else 3
            mm = (
                np.any(d_row_all != 0, axis=-1)
                | np.any(d_col_all != 0, axis=-1)
                | np.any(meta_obs[..., :meta_end16] != meta_c[..., :meta_end16], axis=-1)
            )
            status = np.zeros((L, H), dtype=np.int32)
            coords = np.full((L, H, 2), -1, dtype=np.int32)
            flagged = np.argwhere(mm)
            det_n = int(flagged.shape[0])
            for li_a, hi_a in flagged:
                li, hi = int(li_a), int(hi_a)
                head16 = s16[li, hi]
                d_row, d_col = d_row_all[li, hi], d_col_all[li, hi]
                u1, u2 = self.basis.u1[li, hi].astype(np.int64), self.basis.u2[li, hi].astype(np.int64)
                m_ref_lh = meta_c[li, hi]
                nz_r, nz_c = np.flatnonzero(d_row), np.flatnonzero(d_col)
                nnz_r, nnz_c = int(nz_r.size), int(nz_c.size)
                r0 = int(nz_r[0]) if nnz_r == 1 else -1
                c0 = int(nz_c[0]) if nnz_c == 1 else -1
                coords[li, hi] = (r0, c0)
                if not do_repair:
                    status[li, hi] = 1 if (nnz_r == 1 and nnz_c == 1) else (2 if nnz_r <= 1 else (3 if nnz_c <= 1 else 4))
                    continue
                if nnz_r == 1 and nnz_c == 1:
                    d = int(_sym_mod_p23_np(np.array((int(u2[c0]) * int(d_row[r0])) % GF23_PRIME)))
                    orig = np.int16(head16[r0, c0])
                    head16[r0, c0] = np.int16(int(orig) - d)
                    if _verify_head_candidate_i16_np(head16, m_ref_lh):
                        status[li, hi] = LESION_SINGLE_ELEMENT
                        continue
                    head16[r0, c0] = orig
                if (nnz_r == 1 and nnz_c >= 2) or (nnz_r == 0 and nnz_c >= 1):
                    found_r = -1
                    for rc in ([r0] if nnz_r == 1 else list(range(64))):
                        sv = head16[rc].copy()
                        dv = _sym_mod_p23_np(((int(u1[rc]) * d_col.astype(np.int64)) % GF23_PRIME).astype(np.uint32))
                        head16[rc] = (sv.astype(np.int32) - dv).astype(np.int16)
                        if _verify_head_candidate_i16_np(head16, m_ref_lh):
                            found_r = rc
                            break
                        head16[rc] = sv
                    if found_r >= 0:
                        status[li, hi] = LESION_ROW_BURST
                        coords[li, hi] = (found_r, -1)
                        continue
                if (nnz_c == 1 and nnz_r >= 2) or (nnz_c == 0 and nnz_r >= 1):
                    found_c = -1
                    for cc in ([c0] if nnz_c == 1 else list(range(64))):
                        sv = head16[:, cc].copy()
                        dv = _sym_mod_p23_np(((int(u2[cc]) * d_row.astype(np.int64)) % GF23_PRIME).astype(np.uint32))
                        head16[:, cc] = (sv.astype(np.int32) - dv).astype(np.int16)
                        if _verify_head_candidate_i16_np(head16, m_ref_lh):
                            found_c = cc
                            break
                        head16[:, cc] = sv
                    if found_c >= 0:
                        status[li, hi] = LESION_COL_BURST
                        coords[li, hi] = (-1, found_c)
                        continue
                if nnz_r >= 1 and nnz_c >= 1:
                    g1 = int(np.sum(u1 * d_row.astype(np.int64)) % GF23_PRIME)
                    g2 = int(np.sum(u2 * d_col.astype(np.int64)) % GF23_PRIME)
                    if g1 != 0 and g1 == g2:
                        backup16 = head16.copy()
                        inv_g = pow(g1, GF23_PRIME - 2, GF23_PRIME)
                        dri_ig = (d_row.astype(np.int64) * inv_g) % GF23_PRIME
                        dm = _sym_mod_p23_np(((dri_ig[:, None] * d_col.astype(np.int64)[None, :]) % GF23_PRIME).astype(np.uint32))
                        head16[:, :] = (backup16.astype(np.int32) - dm).astype(np.int16)
                        if _verify_head_candidate_i16_np(head16, m_ref_lh):
                            status[li, hi] = LESION_RANK1_HEAD
                            coords[li, hi] = (-1, -1)
                            continue
                        head16[:, :] = backup16
                status[li, hi] = LESION_UNRECOVERABLE_HIGH_RANK
            used_backend = "numpy_vectorized_i16"
        lat_ms = (time.perf_counter() - t0) * 1000.0

        sha_after = state_sha256_hex(u_work) if compute_sha256 else ""
        unchanged = (sha_before == sha_after) if compute_sha256 else (det_n == 0)
        diags: List[HeadLesionDiagnosis] = []
        exact_n, unrec_n = 0, 0
        if det_n > 0:
            for li_a, hi_a in np.argwhere(status != LESION_NONE):
                li, hi = int(li_a), int(hi_a)
                code = int(status[li, hi])
                crc_ok = ((zlib.crc32(np.ascontiguousarray(s16[li, hi], dtype="<i2").tobytes()) & 0xFFFFFFFF) == int(meta_c[li, hi, 3])) if do_repair else False
                if crc_ok:
                    exact_n += 1
                elif do_repair:
                    unrec_n += 1
                diags.append(HeadLesionDiagnosis(
                    layer=li, head=hi, lesion_code=code, lesion_type=LESION_CODE_NAMES.get(code, "unknown"),
                    row_coord=int(coords[li, hi, 0]), col_coord=int(coords[li, hi, 1]), crc32_verified_exact=crc_ok,
                ))
        return u_work, HelixRepairReport(
            detected_head_count=det_n, repaired_exact_head_count=exact_n, false_unrecovered_count=unrec_n,
            latency_ms=round(lat_ms, 5), backend_used=used_backend, strand_bytes=strand.serialized_bytes,
            strand_kib=strand.serialized_kib, overhead_pct_vs_bf16=strand.overhead_pct_vs_bf16_arkdb,
            sha256_before=sha_before, sha256_after=sha_after, forward_strand_unchanged=unchanged, diagnoses=tuple(diags),
        )

    def _validate_shape_u16(self, arr: np.ndarray) -> np.ndarray:
        a = self._normalize_wkv_shape(arr)
        if a.dtype != np.uint16:
            raise TypeError(f"Expected uint16 BF16 raw tensor, got {a.dtype}")
        return np.ascontiguousarray(a, dtype=np.uint16)

    def _normalize_wkv_shape(self, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr)
        if a.ndim == 5 and a.shape[1] == 1:
            a = a[:, 0]
        if a.shape != (self.n_layers, self.n_heads, 64, 64):
            raise ValueError(f"Expected [{self.n_layers}, {self.n_heads}, 64, 64], got {a.shape}")
        return a

    def _validate_shape_i32(self, arr: np.ndarray) -> np.ndarray:
        a = self._normalize_wkv_shape(arr)
        if a.dtype != np.int32:
            raise TypeError(f"Expected int32 Q14.18 tensor, got {a.dtype}")
        return np.ascontiguousarray(a, dtype=np.int32)


# ==============================================================================
# 7. Fused `@jax.jit` Accelerator (`GPU T4` / `TPU v5e-1`) `< 0.5 ms` Kernel
# ==============================================================================


def _build_crc32_slicing4_and_chunk64_tables_np() -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes IEEE 802.3 reflected `CRC-32` (`0xEDB88320`) Slicing-by-4 LUT `[4, 256]` (`uint32`)
    and 64-chunk (`64 x 256 B = 16,384 B/head`) `GF(2)` zero-shift operator LUT `[64, 4, 256]` (`uint32`),
    enabling exact bit-for-bit `zlib.crc32` over `[32, 64, 64, 64]` (`32 MiB`) in `64` parallel steps on GPU/TPU!
    """
    t0 = np.empty((256,), dtype=np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0xEDB88320 ^ (c >> 1)) if (c & 1) else (c >> 1)
        t0[i] = np.uint32(c)
    slicing4 = np.empty((4, 256), dtype=np.uint32)
    slicing4[0] = t0
    for s_idx in range(1, 4):
        prev = slicing4[s_idx - 1]
        slicing4[s_idx] = t0[prev & np.uint32(0xFF)] ^ (prev >> np.uint32(8))

    # Linear operator advancing a 1-byte basis register through 256 zero bytes:
    # Since F(c, 0^256) is F_2-linear in the 32 bits of c, precompute the 32 basis images for 256 zero bytes,
    # then compose m_rem = (63 - m) applications for m in 0..63.
    basis_256 = np.empty((32,), dtype=np.uint32)
    for bit_b in range(32):
        reg = int(1 << bit_b)
        for _ in range(64):
            reg = (
                int(slicing4[3, reg & 0xFF])
                ^ int(slicing4[2, (reg >> 8) & 0xFF])
                ^ int(slicing4[1, (reg >> 16) & 0xFF])
                ^ int(slicing4[0, (reg >> 24) & 0xFF])
            )
        basis_256[bit_b] = np.uint32(reg)

    def _apply_zero256(vec_u32: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(vec_u32, dtype=np.uint32)
        for b_i in range(32):
            mask = ((vec_u32 >> np.uint32(b_i)) & np.uint32(1)) != np.uint32(0)
            acc = np.where(mask, acc ^ basis_256[b_i], acc)
        return acc

    # Start at m = 63 (0 trailing zero-chunks -> identity) and step backwards m = 62..0!
    chunk_shift = np.empty((64, 4, 256), dtype=np.uint32)
    vals_256 = np.arange(256, dtype=np.uint32)
    for byte_pos in range(4):
        cur = (vals_256 << np.uint32(8 * byte_pos)).astype(np.uint32)
        chunk_shift[63, byte_pos] = cur
        for m_idx in range(62, -1, -1):
            cur = _apply_zero256(cur)
            chunk_shift[m_idx, byte_pos] = cur
    return slicing4, chunk_shift


def build_jax_double_helix_scanner_and_repairer(
    basis: Optional[AntiparallelWatsonCrickBasis] = None,
    *,
    verify_clean_crc32: bool = False,
    enable_x64: bool = True,
) -> Dict[str, Callable]:
    """
    Builds fused `@jax.jit` HBM/VRAM-resident `Q14.18` (`int32` / `int64`) Double-Helix syndrome encoder
    and in-VRAM Cauchy-Woodbury Cross-Hair self-repair kernel for `Tesla T4` GPU & `TPU v5e-1`.
    Enforces identical `4`-word (`128` stored bits: `m_row_p32, m_col_p32, m_mix_u32, crc32_head`) candidate
    verification, `jax.lax.cond`-gated exhaustive 32-bit/513-wrap/64-row/64-col/Branch-4 fallback (`0` overhead
    on clean or fast-repaired heads!), and CPU-identical `0..5` status codes as the `C11` and `NumPy` engines.
    """
    import jax
    import jax.numpy as jnp

    if enable_x64 and not bool(getattr(jax.config, "jax_enable_x64", False)):
        jax.config.update("jax_enable_x64", True)
    bas = basis or get_canonical_watson_crick_basis()
    u1_dev = jax.device_put(jnp.asarray(bas.u1, dtype=jnp.int64))
    u2_dev = jax.device_put(jnp.asarray(bas.u2, dtype=jnp.int64))
    p23 = jnp.int64(GF23_PRIME)
    h23 = jnp.int64(GF23_HALF)
    p32 = jnp.int64(GF32_PRIME)
    wide_band = jnp.int64(64 * GF23_HALF)

    slicing4_np, chunk_shift_np = _build_crc32_slicing4_and_chunk64_tables_np()
    slicing4_dev = jax.device_put(jnp.asarray(slicing4_np, dtype=jnp.uint32))
    chunk_shift_dev = jax.device_put(jnp.asarray(chunk_shift_np, dtype=jnp.uint32))
    mix_tags_dev = jax.device_put(jnp.asarray(_MIX_TAGS_64X8X1_U32, dtype=jnp.uint32))
    idx_1_64_dev = jax.device_put(jnp.arange(1, 65, dtype=jnp.int64))

    def _pow_mod_p23_jax(base_i64):
        """Vectorized Fermat modular inverse `base^(P23 - 2) mod P23` (`23` fixed unrolled steps)."""
        res = jnp.ones_like(base_i64, dtype=jnp.int64)
        b = jnp.mod(base_i64, p23)
        exp_val = GF23_PRIME - 2
        for bit_i in range(23):
            if (exp_val >> bit_i) & 1:
                res = jnp.mod(res * b, p23)
            b = jnp.mod(b * b, p23)
        return jnp.where(base_i64 == 0, jnp.int64(0), res)

    def _crc32_heads_jax(s_i32):
        """Exact IEEE 802.3 `CRC-32` over `[L, H, 64, 64]` little-endian `int32` heads in 64 parallel steps."""
        L_d, H_d = s_i32.shape[0], s_i32.shape[1]
        words = s_i32.astype(jnp.uint32).reshape(L_d, H_d, 64, 64)
        c_init = jnp.zeros((L_d, H_d, 64), dtype=jnp.uint32).at[:, :, 0].set(jnp.uint32(0xFFFFFFFF))

        def _body(step_i, c_reg):
            x = jnp.bitwise_xor(c_reg, words[:, :, :, step_i])
            return (
                slicing4_dev[3, x & jnp.uint32(0xFF)]
                ^ slicing4_dev[2, (x >> jnp.uint32(8)) & jnp.uint32(0xFF)]
                ^ slicing4_dev[1, (x >> jnp.uint32(16)) & jnp.uint32(0xFF)]
                ^ slicing4_dev[0, (x >> jnp.uint32(24)) & jnp.uint32(0xFF)]
            )

        c_chunks = jax.lax.fori_loop(0, 64, _body, c_init)  # [L, H, 64]
        m_idx = jnp.arange(64, dtype=jnp.int32)[None, None, :]
        shifted = (
            chunk_shift_dev[m_idx, 0, c_chunks & jnp.uint32(0xFF)]
            ^ chunk_shift_dev[m_idx, 1, (c_chunks >> jnp.uint32(8)) & jnp.uint32(0xFF)]
            ^ chunk_shift_dev[m_idx, 2, (c_chunks >> jnp.uint32(16)) & jnp.uint32(0xFF)]
            ^ chunk_shift_dev[m_idx, 3, (c_chunks >> jnp.uint32(24)) & jnp.uint32(0xFF)]
        )  # [L, H, 64]
        # Exact 6-step binary XOR reduction across the 64 chunks
        red = shifted
        for half in (32, 16, 8, 4, 2, 1):
            red = jnp.bitwise_xor(red[:, :, :half], red[:, :, half : 2 * half])
        return jnp.bitwise_xor(red[:, :, 0], jnp.uint32(0xFFFFFFFF))

    def _compute_meta4_jax(s_i32, include_crc: bool = True):
        L_d, H_d = s_i32.shape[0], s_i32.shape[1]
        s64 = s_i32.astype(jnp.int64)
        r_sums = jnp.sum(s64, axis=-1)
        c_sums = jnp.sum(s64, axis=-2)
        m_row = jnp.mod(jnp.sum(r_sums * idx_1_64_dev[None, None, :], axis=-1), p32).astype(jnp.uint32)
        m_col = jnp.mod(jnp.sum(c_sums * idx_1_64_dev[None, None, :], axis=-1), p32).astype(jnp.uint32)
        su = s_i32.astype(jnp.uint32).reshape(L_d, H_d, 64, 8, 8)
        m_mix = jnp.sum(jnp.bitwise_xor(su, mix_tags_dev[None, None]), axis=(-3, -2, -1), dtype=jnp.uint32)
        crc = _crc32_heads_jax(s_i32) if include_crc else jnp.zeros((L_d, H_d), dtype=jnp.uint32)
        return jnp.stack([m_row, m_col, m_mix, crc], axis=-1)

    def _lift_q18_jax(s64_in, dm_u):
        d_sym = jnp.where(dm_u > h23, dm_u - p23, dm_u)
        cand1 = s64_in - d_sym
        in_band1 = (cand1 >= -wide_band) & (cand1 <= wide_band)
        s_mod = jnp.mod(s64_in - dm_u, p23)
        cand2 = jnp.where(s_mod > h23, s_mod - p23, s_mod)
        return jnp.where(dm_u == 0, s64_in, jnp.where(in_band1, cand1, cand2)).astype(jnp.int32)

    @jax.jit
    def encode_jax(s_q18_dev):
        s_i32 = s_q18_dev.astype(jnp.int32)
        s64 = s_i32.astype(jnp.int64)
        crow = jnp.mod(jnp.einsum("lhij,lhj->lhi", s64, u2_dev), p23).astype(jnp.uint32)
        ccol = jnp.mod(jnp.einsum("lhij,lhi->lhj", s64, u1_dev), p23).astype(jnp.uint32)
        meta4 = _compute_meta4_jax(s_i32, include_crc=True)
        return crow, ccol, meta4

    @jax.jit
    def encode_with_mix_jax(s_q18_dev):
        crow, ccol, meta4 = encode_jax(s_q18_dev)
        return crow, ccol, meta4[..., 2]

    @jax.jit
    def scan_and_repair_jax(s_q18_dev, crow_ref_dev, ccol_ref_dev, meta_ref_dev):
        """
        Mandatory `128`-bit (`meta_ref_dev`: `[L, H, 4]` `uint32` = `[m_row, m_col, m_mix, crc32]`) certified
        `@jax.jit` scan & repair returning `(repaired_s, detected_mask, status_codes)` with CPU-identical `0..5` codes.
        """
        s_orig = s_q18_dev.astype(jnp.int32)
        s64 = s_orig.astype(jnp.int64)
        m_ref = meta_ref_dev.astype(jnp.uint32)
        crow_obs = jnp.mod(jnp.einsum("lhij,lhj->lhi", s64, u2_dev), p23)
        ccol_obs = jnp.mod(jnp.einsum("lhij,lhi->lhj", s64, u1_dev), p23)
        meta_obs = _compute_meta4_jax(s_orig, include_crc=bool(verify_clean_crc32))

        d_row = jnp.mod(crow_obs - crow_ref_dev.astype(jnp.int64), p23)  # [L, H, 64]
        d_col = jnp.mod(ccol_obs - ccol_ref_dev.astype(jnp.int64), p23)  # [L, H, 64]

        nnz_r = jnp.sum(d_row != 0, axis=-1)  # [L, H]
        nnz_c = jnp.sum(d_col != 0, axis=-1)  # [L, H]
        meta_diff = jnp.any(meta_obs != m_ref, axis=-1) if verify_clean_crc32 else jnp.any(meta_obs[..., :3] != m_ref[..., :3], axis=-1)
        detected = (nnz_r > 0) | (nnz_c > 0) | meta_diff

        g1 = jnp.mod(jnp.sum(u1_dev * d_row, axis=-1), p23)
        g2 = jnp.mod(jnp.sum(u2_dev * d_col, axis=-1), p23)
        rank1_consistent = (g1 != 0) & (g1 == g2)
        inv_g = _pow_mod_p23_jax(g1)

        # Locate active row/col for single-element, standard bursts, AND zero-sum balanced bursts (`nnz_r==0` or `nnz_c==0`)
        r_nonzero = jnp.argmax(d_row != 0, axis=-1)
        c_nonzero = jnp.argmax(d_col != 0, axis=-1)

        d_m_row = jnp.mod(meta_obs[..., 0].astype(jnp.int64) - m_ref[..., 0].astype(jnp.int64), p32)
        d_m_col = jnp.mod(meta_obs[..., 1].astype(jnp.int64) - m_ref[..., 1].astype(jnp.int64), p32)
        d_col_sym = jnp.where(d_col > h23, d_col - p23, d_col)
        d_row_sym = jnp.where(d_row > h23, d_row - p23, d_row)
        sum_d_col_sym = jnp.sum(d_col_sym, axis=-1, keepdims=True)  # [L, H, 1]
        sum_d_row_sym = jnp.sum(d_row_sym, axis=-1, keepdims=True)  # [L, H, 1]
        pred_m_row = jnp.mod(idx_1_64_dev[None, None, :] * (u1_dev * sum_d_col_sym), p32)
        pred_m_col = jnp.mod(idx_1_64_dev[None, None, :] * (u2_dev * sum_d_row_sym), p32)
        r_zerosum = jnp.argmax(pred_m_row == d_m_row[..., None], axis=-1)
        c_zerosum = jnp.argmax(pred_m_col == d_m_col[..., None], axis=-1)

        r0_idx = jnp.where(nnz_r == 1, r_nonzero, r_zerosum)
        c0_idx = jnp.where(nnz_c == 1, c_nonzero, c_zerosum)

        u1_r0 = jnp.take_along_axis(u1_dev, r0_idx[..., None], axis=-1)[..., 0]
        u2_c0 = jnp.take_along_axis(u2_dev, c0_idx[..., None], axis=-1)[..., 0]
        row_mask = jnp.arange(64)[None, None, :, None] == r0_idx[..., None, None]
        col_mask = jnp.arange(64)[None, None, None, :] == c0_idx[..., None, None]

        dm_row_direct = jnp.where(row_mask, jnp.mod(u1_r0[..., None, None] * d_col[..., None, :], p23), 0)
        dm_col_direct = jnp.where(col_mask, jnp.mod(u2_c0[..., None, None] * d_row[..., :, None], p23), 0)
        dri_ig = jnp.mod(d_row * inv_g[..., None], p23)
        dm_rank1 = jnp.where(
            rank1_consistent[..., None, None],
            jnp.mod(dri_ig[..., :, None] * d_col[..., None, :], p23),
            0,
        )

        is_single = (nnz_r == 1) & (nnz_c == 1)
        is_row_burst = ((nnz_r == 1) & (nnz_c >= 2)) | ((nnz_r == 0) & (nnz_c >= 1))
        is_col_burst = ((nnz_c == 1) & (nnz_r >= 2)) | ((nnz_c == 0) & (nnz_r >= 1))

        dm = jnp.where(
            (is_single | is_row_burst)[..., None, None],
            dm_row_direct,
            jnp.where(is_col_burst[..., None, None], dm_col_direct, dm_rank1),
        )
        cand_s = jnp.where((~detected)[..., None, None], s_orig, _lift_q18_jax(s64, dm))

        # Exact 32-bit single-bitflip fallback for MSB bit 30/31 flips at (r0, c0) outside wide_band
        d_single_mod = jnp.mod(u2_c0 * jnp.take_along_axis(d_row, r0_idx[..., None], axis=-1)[..., 0], p23)
        orig_rc_row = jnp.take_along_axis(s_orig, r0_idx[..., None, None], axis=-2)[..., 0, :]
        orig_rc = jnp.take_along_axis(orig_rc_row, c0_idx[..., None], axis=-1)[..., 0]
        base_mod = jnp.mod(orig_rc.astype(jnp.int64) - d_single_mod, p23)
        bit_shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
        flipped_u32 = jnp.bitwise_xor(orig_rc.astype(jnp.uint32)[..., None], jnp.uint32(1) << bit_shifts)
        flipped_i32 = flipped_u32.astype(jnp.int32)
        bit_match = jnp.mod(flipped_i32.astype(jnp.int64), p23) == base_mod[..., None]
        best_bit = jnp.argmax(bit_match, axis=-1)
        has_bit_match = jnp.any(bit_match, axis=-1)
        bf_val = jnp.take_along_axis(flipped_i32, best_bit[..., None], axis=-1)[..., 0]

        cand_meta = _compute_meta4_jax(cand_s, include_crc=True)
        cand_ok = jnp.all(cand_meta == m_ref, axis=-1)

        need_bf = detected & is_single & (~cand_ok) & has_bit_match
        single_mask = row_mask & col_mask
        cand_bf = jnp.where(need_bf[..., None, None] & single_mask, bf_val[..., None, None], cand_s)
        bf_meta = _compute_meta4_jax(cand_bf, include_crc=True)
        bf_ok = jnp.all(bf_meta == m_ref, axis=-1)

        final_cand = jnp.where(need_bf[..., None, None], cand_bf, cand_s)
        final_ok = jnp.where(need_bf, bf_ok, cand_ok)
        fast_code = jnp.where(
            is_single,
            jnp.int32(LESION_SINGLE_ELEMENT),
            jnp.where(
                is_row_burst,
                jnp.int32(LESION_ROW_BURST),
                jnp.where(is_col_burst, jnp.int32(LESION_COL_BURST), jnp.int32(LESION_RANK1_HEAD)),
            ),
        )

        # `jax.lax.cond`-gated exhaustive C11-parity fallback (`0` runtime overhead when all heads are healthy
        # or already certified by `final_ok`; guarantees 100% CPU-identical recovery on doubly-balanced
        # `sum(delta)==0` row/col transpositions, 32-bit mod-P23 ties, `k in [-256..256]` wraps, & Branch-4 fallthrough!)
        need_exhaustive = detected & (~final_ok)

        def _exhaustive_cpu_parity_fallback(carry_in):
            cur_s, cur_ok, cur_code = carry_in
            base_sym64 = jnp.where(base_mod > h23, base_mod - p23, base_mod)
            r_grid = jnp.arange(64, dtype=jnp.int32)[None, None, :, None]
            c_grid = jnp.arange(64, dtype=jnp.int32)[None, None, None, :]

            # 1a. Branch 1 full 32-bit single-flip sweep (`b_bit = 0..31` in C11 ascending order)
            def _bit_step(b_bit, st):
                s_acc, ok_acc, cd_acc = st
                act = detected & (~ok_acc) & is_single
                bv = jnp.bitwise_xor(orig_rc.astype(jnp.uint32), jnp.uint32(1) << jnp.uint32(b_bit)).astype(jnp.int32)
                mod_ok = jnp.mod(bv.astype(jnp.int64), p23) == base_mod
                trial_s = jnp.where(single_mask, bv[..., None, None], s_orig)
                hit = act & mod_ok & jnp.all(_compute_meta4_jax(trial_s, include_crc=True) == m_ref, axis=-1)
                return (
                    jnp.where(hit[..., None, None], trial_s, s_acc),
                    ok_acc | hit,
                    jnp.where(hit, jnp.int32(LESION_SINGLE_ELEMENT), cd_acc),
                )

            cur_s, cur_ok, cur_code = jax.lax.fori_loop(0, 32, _bit_step, (cur_s, cur_ok, cur_code))

            # 1b. Branch 1 full 513-candidate congruent wrap sweep (`k = -256..+256` in C11 order)
            def _wrap_step(k_idx, st):
                s_acc, ok_acc, cd_acc = st
                act = detected & (~ok_acc) & is_single
                k64 = jnp.int64(k_idx) - jnp.int64(256)
                try_v64 = base_sym64 + k64 * p23
                in_i32 = (try_v64 >= jnp.int64(-2147483648)) & (try_v64 <= jnp.int64(2147483647))
                try_i32 = jnp.clip(try_v64, -2147483648, 2147483647).astype(jnp.int32)
                trial_s = jnp.where(single_mask, try_i32[..., None, None], s_orig)
                hit = act & in_i32 & jnp.all(_compute_meta4_jax(trial_s, include_crc=True) == m_ref, axis=-1)
                return (
                    jnp.where(hit[..., None, None], trial_s, s_acc),
                    ok_acc | hit,
                    jnp.where(hit, jnp.int32(LESION_SINGLE_ELEMENT), cd_acc),
                )

            cur_s, cur_ok, cur_code = jax.lax.fori_loop(0, 513, _wrap_step, (cur_s, cur_ok, cur_code))

            # 2. Branch 2 full 64-row sweep (`rc = 0..63`, covering doubly-balanced `sum(delta)==0` row transpositions)
            def _row_step(rc_i, st):
                s_acc, ok_acc, cd_acc = st
                rc32 = jnp.int32(rc_i)
                valid_rc = jnp.where(nnz_r == 1, r_nonzero == rc32, True)
                act = detected & (~ok_acc) & is_row_burst & valid_rc
                u1_rc = u1_dev[:, :, rc_i]  # [L, H]
                dm_rc = jnp.where(r_grid == rc32, jnp.mod(u1_rc[..., None, None] * d_col[..., None, :], p23), 0)
                trial_s = _lift_q18_jax(s64, dm_rc)
                hit = act & jnp.all(_compute_meta4_jax(trial_s, include_crc=True) == m_ref, axis=-1)
                return (
                    jnp.where(hit[..., None, None], trial_s, s_acc),
                    ok_acc | hit,
                    jnp.where(hit, jnp.int32(LESION_ROW_BURST), cd_acc),
                )

            cur_s, cur_ok, cur_code = jax.lax.fori_loop(0, 64, _row_step, (cur_s, cur_ok, cur_code))

            # 3. Branch 3 full 64-column sweep (`cc = 0..63`, covering doubly-balanced `sum(delta)==0` col transpositions)
            def _col_step(cc_i, st):
                s_acc, ok_acc, cd_acc = st
                cc32 = jnp.int32(cc_i)
                valid_cc = jnp.where(nnz_c == 1, c_nonzero == cc32, True)
                act = detected & (~ok_acc) & is_col_burst & valid_cc
                u2_cc = u2_dev[:, :, cc_i]  # [L, H]
                dm_cc = jnp.where(c_grid == cc32, jnp.mod(u2_cc[..., None, None] * d_row[..., :, None], p23), 0)
                trial_s = _lift_q18_jax(s64, dm_cc)
                hit = act & jnp.all(_compute_meta4_jax(trial_s, include_crc=True) == m_ref, axis=-1)
                return (
                    jnp.where(hit[..., None, None], trial_s, s_acc),
                    ok_acc | hit,
                    jnp.where(hit, jnp.int32(LESION_COL_BURST), cd_acc),
                )

            cur_s, cur_ok, cur_code = jax.lax.fori_loop(0, 64, _col_step, (cur_s, cur_ok, cur_code))

            # 4. Branch 4 Rank-1 Cross-Hair fallthrough (matches C11 fallthrough when Branches 1..3 reject)
            act_r1 = detected & (~cur_ok) & (nnz_r >= 1) & (nnz_c >= 1) & rank1_consistent
            trial_r1 = _lift_q18_jax(s64, dm_rank1)
            hit_r1 = act_r1 & jnp.all(_compute_meta4_jax(trial_r1, include_crc=True) == m_ref, axis=-1)
            cur_s = jnp.where(hit_r1[..., None, None], trial_r1, cur_s)
            cur_ok = cur_ok | hit_r1
            cur_code = jnp.where(hit_r1, jnp.int32(LESION_RANK1_HEAD), cur_code)
            return (cur_s, cur_ok, cur_code)

        final_cand, final_ok, proposed_code = jax.lax.cond(
            jnp.any(need_exhaustive),
            _exhaustive_cpu_parity_fallback,
            lambda x: x,
            (final_cand, final_ok, fast_code),
        )
        repaired_s = jnp.where((~detected)[..., None, None], s_orig, jnp.where(final_ok[..., None, None], final_cand, s_orig))
        status_codes = jnp.where(
            ~detected,
            jnp.int32(LESION_NONE),
            jnp.where(final_ok, proposed_code, jnp.int32(LESION_UNRECOVERABLE_HIGH_RANK)),
        )
        return repaired_s, detected, status_codes

    return {"encode_jax": encode_jax, "encode_with_mix_jax": encode_with_mix_jax, "scan_and_repair_jax": scan_and_repair_jax}


# ==============================================================================
# 8. `O(D)` Incremental Adjoint Shadow Strand & `MutS/MutL` Sherman-Morrison Excision
# ==============================================================================


DEFAULT_SM_GUARD_EPS: float = 1e-3
DEFAULT_MAX_EXCISION_STEPS: int = 16


@dataclasses.dataclass
class DPLRTransitionRecord:
    """
    Compact per-token RWKV-7 DPLR transition descriptor (`5 x 64` scalars/head = `12.8x` smaller than
    full `64 x 64` state cloning) + sparse near-singular witness (`|1 + b^T D^{-1} a| < sm_guard_eps`).
    """

    step_idx: int
    turn_id: int
    d_dec: np.ndarray        # float32[L, H, 64] in [0.5115, 1.0)
    a_vec: np.ndarray        # float32[L, H, 64] (-kk)
    b_vec: np.ndarray        # float32[L, H, 64] (kk * af)
    v_vec: np.ndarray        # float32[L, H, 64]
    k_vec: np.ndarray        # float32[L, H, 64]
    # Only populated for the <0.1% head-steps where `|1 + b^T D^{-1} a| < sm_guard_eps`
    singular_mask: Optional[np.ndarray] = None
    singular_sa_witness: Optional[np.ndarray] = None
    sm_guard_eps: float = DEFAULT_SM_GUARD_EPS


@dataclasses.dataclass(frozen=True)
class MutSParityAudit:
    """Result of `MutS` live complementary shadow-strand parity check."""

    step_idx: int
    turn_id: int
    mismatch_detected: bool
    max_head_rel_mismatch: float
    mean_head_rel_mismatch: float
    violating_head_count: int
    violating_heads: Tuple[Tuple[int, int], ...]
    tau_threshold: float


@dataclasses.dataclass(frozen=True)
class MutLExcisionReport:
    """Telemetry for `MutL` Sherman-Morrison `A_t^{-1}` backward step/lesion excision."""

    excised_steps: int
    excised_direct_lesion_heads: int
    latency_ms: float
    post_excision_max_rel_mismatch: float
    singular_witness_fallbacks_used: int


def rwkv7_dplr_forward_step_np(
    s_prev: np.ndarray,
    d_dec: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    v_vec: np.ndarray,
    k_vec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact RWKV-7 single-token DPLR recurrent state transition:
      `S_t = S_{t-1} * d_t + (S_{t-1} @ a_t) @ b_t^T + v_t @ k_t^T`.
    Returns `(S_t, sa_t)` where `sa_t = S_{t-1} @ a_t`.
    """
    s64 = np.asarray(s_prev, dtype=np.float64)
    d64 = np.asarray(d_dec, dtype=np.float64)
    a64 = np.asarray(a_vec, dtype=np.float64)
    b64 = np.asarray(b_vec, dtype=np.float64)
    v64 = np.asarray(v_vec, dtype=np.float64)
    k64 = np.asarray(k_vec, dtype=np.float64)

    sa = (s64 @ a64[..., None])[..., 0]  # [..., 64]
    s_next = s64 * d64[..., None, :] + sa[..., :, None] * b64[..., None, :] + v64[..., :, None] * k64[..., None, :]
    return s_next.astype(np.float32), sa.astype(np.float32)


def sherman_morrison_dplr_inverse_vec_np(
    q_prev: np.ndarray,
    d_dec: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    sm_guard_eps: float = DEFAULT_SM_GUARD_EPS,
    *,
    return_singular_mask: bool = False,
) -> Any:
    """
    Exact `O(D)` `3'<-5'` Antiparallel Adjoint Inverse Transition:
      `A_t = diag(d_t) + a_t b_t^T  =>  A_t^{-1} q = D_t^{-1} q - (D_t^{-1} a_t) (b_t^T D_t^{-1} q) / (1 + b_t^T D_t^{-1} a_t)`,
    normalized to `||q_t||_2 = sqrt(64)` via scalar `eta_t` so `p_t = S_t q_t = eta_t p_{t-1} + (k_t^T q_t) v_t`
    never overflows or underflows across arbitrary context lengths.
    Returns `(q_t, eta_t)` by default, or `(q_t, eta_t, near_singular_mask)` if `return_singular_mask=True`.
    """
    q64 = np.asarray(q_prev, dtype=np.float64)
    inv_d = 1.0 / np.maximum(np.asarray(d_dec, dtype=np.float64), 1e-7)
    a64 = np.asarray(a_vec, dtype=np.float64)
    b64 = np.asarray(b_vec, dtype=np.float64)

    dinva = inv_d * a64
    dinvq = inv_d * q64
    denom = 1.0 + np.sum(b64 * dinva, axis=-1)  # [...]
    norm_scale = 1.0 + np.linalg.norm(b64, axis=-1) * np.linalg.norm(dinva, axis=-1)
    eff_eps = np.maximum(float(sm_guard_eps), 1e-12 * norm_scale)
    near_singular = np.abs(denom) < eff_eps
    safe_denom = np.where(~near_singular, denom, np.where(denom >= 0.0, eff_eps, -eff_eps))
    raw_num = np.sum(b64 * dinvq, axis=-1) / safe_denom
    # Never clip well-conditioned non-singular steps; only bound near-singular fallback lanes (which callers re-pin)!
    num_scalar = np.where(near_singular, np.clip(raw_num, -1e6, 1e6), raw_num)
    raw_q = dinvq - dinva * num_scalar[..., None]

    norm_q = np.maximum(np.linalg.norm(raw_q, axis=-1), 1e-12)
    eta = 8.0 / norm_q  # sqrt(64) = 8.0
    q_next = raw_q * eta[..., None]
    if return_singular_mask:
        return q_next.astype(np.float32), eta.astype(np.float32), near_singular
    return q_next.astype(np.float32), eta.astype(np.float32)


def sherman_morrison_excise_single_step_np(
    s_curr: np.ndarray,
    rec: DPLRTransitionRecord,
    sm_guard_eps: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """
    Exact `3'<-5'` Antiparallel Sherman-Morrison Backward Step Excision (`MutL`):
      Given `S_t = S_{t-1} (diag(d_t) + a_t b_t^T) + v_t k_t^T`, recovers `S_{t-1}` analytically in `O(D^2)`
      without storing a `16 MiB` snapshot of `S_{t-1}`:
        `R_t = S_t - v_t k_t^T = S_{t-1} A_t`
        `S_{t-1} = R_t D_t^{-1} - ((R_t D_t^{-1} a_t) / (1 + b_t^T D_t^{-1} a_t)) (b_t^T D_t^{-1})`,
      using the sparse singular-safe witness `sa_t = S_{t-1} a_t` whenever `|1 + b_t^T D_t^{-1} a_t| < rec.sm_guard_eps`.
      Never clamps well-conditioned denominators; raises `ValueError` if a near-singular step lacks a recorded witness.
    """
    s64 = np.asarray(s_curr, dtype=np.float64)
    inv_d = 1.0 / np.maximum(rec.d_dec.astype(np.float64), 1e-7)
    a64 = rec.a_vec.astype(np.float64)
    b64 = rec.b_vec.astype(np.float64)
    v64 = rec.v_vec.astype(np.float64)
    k64 = rec.k_vec.astype(np.float64)

    r_mat = s64 - v64[..., :, None] * k64[..., None, :]
    r_dinv = r_mat * inv_d[..., None, :]                       # [L, H, 64, 64]
    dinva = inv_d * a64                                        # [L, H, 64]
    denom = 1.0 + np.sum(b64 * dinva, axis=-1)                 # [L, H]

    rec_eps = max(float(getattr(rec, "sm_guard_eps", DEFAULT_SM_GUARD_EPS)), 1e-12)
    req_eps = rec_eps if sm_guard_eps is None else min(rec_eps, max(float(sm_guard_eps), 1e-12))
    has_witness = rec.singular_mask is not None and rec.singular_sa_witness is not None
    wit_mask = np.asarray(rec.singular_mask, dtype=bool) if has_witness else np.zeros_like(denom, dtype=bool)
    unwitnessed_singular = (np.abs(denom) < req_eps) & (~wit_mask)
    if np.any(unwitnessed_singular):
        min_abs_d = float(np.min(np.abs(denom[unwitnessed_singular])))
        raise ValueError(
            f"Unwitnessed near-singular DPLR transition (min |1 + b^T D^-1 a| = {min_abs_d:.3e} < {req_eps:.3e}); "
            "record singular_sa_witness at forward time to excise singular steps exactly."
        )

    # Non-witnessed heads satisfy |denom| >= req_eps > 0, so we divide by the exact un-clamped denom!
    safe_denom = np.where(wit_mask, 1.0, denom)
    sa_sm = (r_mat @ dinva[..., None])[..., 0] / safe_denom[..., None]  # [L, H, 64]
    witness_used = 0
    if has_witness and np.any(wit_mask):
        witness_used = int(np.sum(wit_mask))
        sa_eff = np.empty_like(sa_sm)
        sa_eff[:] = sa_sm
        sa_eff[wit_mask] = rec.singular_sa_witness.astype(np.float64)  # type: ignore[union-attr]
    else:
        sa_eff = sa_sm

    b_dinv = b64 * inv_d                                       # [L, H, 64]
    s_prev = r_dinv - sa_eff[..., :, None] * b_dinv[..., None, :]
    return s_prev.astype(np.float32), witness_used


class ArkonDoubleHelixStreamSession:
    """
    Live Multi-Turn `Arkon-Helix` Streaming Session with `O(D)` Incremental Complementary Shadow Strands
    (`c_col_t = u_1^T S_t`, `p_t = S_t q_t`) and `MutS / MutL` Sherman-Morrison Rogue-Step / `.arkplug` Quarantine.
    """

    def __init__(
        self,
        initial_state_f32: np.ndarray,
        *,
        tau_muts: float = 0.015,
        max_history_steps: int = 128,
        max_excision_steps: int = DEFAULT_MAX_EXCISION_STEPS,
        sm_guard_eps: float = DEFAULT_SM_GUARD_EPS,
        seed: int = 0x1420A4C048E11C05,
    ) -> None:
        s0 = np.asarray(initial_state_f32, dtype=np.float32, copy=True)
        if s0.ndim == 5 and s0.shape[1] == 1:
            s0 = s0[:, 0]
        self.n_layers, self.n_heads = int(s0.shape[0]), int(s0.shape[1])
        self.basis = get_canonical_watson_crick_basis(self.n_layers, self.n_heads, seed)
        self.tau_muts = float(tau_muts)
        self.max_history_steps = int(max_history_steps)
        self.max_excision_steps = int(max_excision_steps)
        self.sm_guard_eps = float(sm_guard_eps)

        self.state_f32: np.ndarray = s0
        self.u1_f32: np.ndarray = self.basis.u1.astype(np.float32)
        self.q_adj_f32: np.ndarray = self.basis.u2.astype(np.float32)

        # Exact initial complementary shadow strands
        self.c_col_f32: np.ndarray = (self.u1_f32[..., None, :] @ self.state_f32)[..., 0, :].astype(np.float32)
        self.p_row_f32: np.ndarray = (self.state_f32 @ self.q_adj_f32[..., None])[..., 0].astype(np.float32)

        self.step_idx: int = 0
        self._ring: List[Tuple[DPLRTransitionRecord, np.ndarray, np.ndarray, np.ndarray]] = []

    def step_trusted_dplr(
        self,
        d_dec: np.ndarray,
        a_vec: np.ndarray,
        b_vec: np.ndarray,
        v_vec: np.ndarray,
        k_vec: np.ndarray,
        *,
        turn_id: int = 0,
        record_for_excision: bool = True,
        rogue_state_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Advances the forward `5'->3'` state by 1 token AND updates BOTH complementary shadow strands
        (`c_col_t`, `p_row_t`) in `O(D)` (`0` reads of `S_{t-1}` by the shadow update!).
        If an incompatible `.arkplug` or rogue hallucination step injects an unauthorized perturbation
        (`rogue_state_override`), the autonomous complementary shadow strand exposes the parity mismatch!
        """
        d_dec = np.asarray(d_dec, dtype=np.float32)
        a_vec = np.asarray(a_vec, dtype=np.float32)
        b_vec = np.asarray(b_vec, dtype=np.float32)
        v_vec = np.asarray(v_vec, dtype=np.float32)
        k_vec = np.asarray(k_vec, dtype=np.float32)
        prev_ccol = self.c_col_f32.copy()
        prev_prow = self.p_row_f32.copy()
        prev_qadj = self.q_adj_f32.copy()

        s_next, sa_t = rwkv7_dplr_forward_step_np(self.state_f32, d_dec, a_vec, b_vec, v_vec, k_vec)

        # 1. Autonomous O(D) column shadow update (ZERO access to self.state_f32!)
        ac = np.sum(a_vec.astype(np.float64) * self.c_col_f32.astype(np.float64), axis=-1, keepdims=True)
        u1v = np.sum(self.u1_f32.astype(np.float64) * v_vec.astype(np.float64), axis=-1, keepdims=True)
        c_col_next = (
            d_dec.astype(np.float64) * self.c_col_f32.astype(np.float64)
            + ac * b_vec.astype(np.float64)
            + u1v * k_vec.astype(np.float64)
        ).astype(np.float32)

        # 2. Autonomous O(D) 3'<-5' antiparallel adjoint row shadow update via A_t^{-1}
        q_next, eta_t, near_sing = sherman_morrison_dplr_inverse_vec_np(
            self.q_adj_f32, d_dec, a_vec, b_vec, sm_guard_eps=self.sm_guard_eps, return_singular_mask=True
        )
        q_next_64 = q_next.astype(np.float64)
        kq = np.sum(k_vec.astype(np.float64) * q_next_64, axis=-1, keepdims=True)
        p_row_next_64 = (
            eta_t.astype(np.float64)[..., None] * self.p_row_f32.astype(np.float64)
            + kq * v_vec.astype(np.float64)
        )
        # Scale-invariant norm restabilization preserves p_t == S_t @ q_t identically without float32 overflow
        q_scale = np.maximum(np.linalg.norm(q_next_64, axis=-1, keepdims=True) / 8.0, 1e-12)
        q_next = (q_next_64 / q_scale).astype(np.float32)
        p_row_next = (p_row_next_64 / q_scale).astype(np.float32)
        # Re-pin any near-singular head (`< 0.1%` of head-steps) so adjoint shadow stays machine-exact
        if np.any(near_sing):
            q_next[near_sing] = self.basis.u2[near_sing].astype(np.float32)
            p_row_next[near_sing] = (
                s_next[near_sing].astype(np.float64) @ q_next[near_sing].astype(np.float64)[..., None]
            )[..., 0].astype(np.float32)

        self.step_idx += 1
        if record_for_excision:
            rec = DPLRTransitionRecord(
                step_idx=self.step_idx,
                turn_id=int(turn_id),
                d_dec=np.asarray(d_dec, dtype=np.float32, copy=True),
                a_vec=np.asarray(a_vec, dtype=np.float32, copy=True),
                b_vec=np.asarray(b_vec, dtype=np.float32, copy=True),
                v_vec=np.asarray(v_vec, dtype=np.float32, copy=True),
                k_vec=np.asarray(k_vec, dtype=np.float32, copy=True),
                singular_mask=near_sing.copy() if np.any(near_sing) else None,
                singular_sa_witness=sa_t[near_sing].copy() if np.any(near_sing) else None,
                sm_guard_eps=self.sm_guard_eps,
            )
            self._ring.append((rec, prev_ccol, prev_prow, prev_qadj))
            if len(self._ring) > self.max_history_steps:
                self._ring.pop(0)

        self.state_f32 = np.asarray(rogue_state_override, dtype=np.float32, copy=True) if rogue_state_override is not None else s_next
        self.c_col_f32 = c_col_next
        self.p_row_f32 = p_row_next
        self.q_adj_f32 = q_next
        return self.state_f32

    def verify_live_parity_muts(self, turn_id: int = 0) -> MutSParityAudit:
        """
        `MutS` Mismatch Detector: checks whether the forward `5'->3'` state violates `3'<-5'`
        complementary shadow parity (`mismatch > tau_muts`).
        """
        s64 = self.state_f32.astype(np.float64)
        obs_col = (self.u1_f32.astype(np.float64)[..., None, :] @ s64)[..., 0, :]
        obs_row = (s64 @ self.q_adj_f32.astype(np.float64)[..., None])[..., 0]

        err_col = np.linalg.norm(obs_col - self.c_col_f32.astype(np.float64), axis=-1)
        ref_col = np.maximum(np.linalg.norm(self.c_col_f32.astype(np.float64), axis=-1), 1.0)
        err_row = np.linalg.norm(obs_row - self.p_row_f32.astype(np.float64), axis=-1)
        ref_row = np.maximum(np.linalg.norm(self.p_row_f32.astype(np.float64), axis=-1), 1.0)

        rel_err = np.maximum(err_col / ref_col, err_row / ref_row)  # [L, H]
        bad_mask = rel_err > self.tau_muts
        bad_coords = tuple((int(i), int(j)) for i, j in np.argwhere(bad_mask))

        return MutSParityAudit(
            step_idx=self.step_idx,
            turn_id=int(turn_id),
            mismatch_detected=len(bad_coords) > 0,
            max_head_rel_mismatch=float(np.max(rel_err)),
            mean_head_rel_mismatch=float(np.mean(rel_err)),
            violating_head_count=len(bad_coords),
            violating_heads=bad_coords,
            tau_threshold=self.tau_muts,
        )

    def excise_rogue_turn_mutl(
        self,
        turn_id: int,
        *,
        repair_direct_rank1_first: bool = True,
    ) -> MutLExcisionReport:
        """
        `MutL` Repair & Quarantine Excision:
          1. Excises any direct rank-1 `.arkplug` state lesion via continuous Cross-Hair intersection
             (`Delta_S = (delta_row @ delta_col^T) / (u_1^T delta_row)`), AND
          2. Excises all recorded steps belonging to quarantined `turn_id` backwards (`3'<-5'`) via
             exact singular-safe Sherman-Morrison `S_{t-1} = (S_t - v_t k_t^T) A_t^{-1}`!
        """
        t0 = time.perf_counter()
        direct_heads = 0

        if repair_direct_rank1_first:
            audit_now = self.verify_live_parity_muts(turn_id=turn_id)
            if audit_now.mismatch_detected:
                for li, hi in audit_now.violating_heads:
                    s_lh = self.state_f32[li, hi].astype(np.float64)
                    u1 = self.u1_f32[li, hi].astype(np.float64)
                    q2 = self.q_adj_f32[li, hi].astype(np.float64)
                    d_col = (u1 @ s_lh) - self.c_col_f32[li, hi].astype(np.float64)
                    d_row = (s_lh @ q2) - self.p_row_f32[li, hi].astype(np.float64)
                    gamma = float(np.dot(u1, d_row))
                    if abs(gamma) > 1e-6:
                        self.state_f32[li, hi] = (s_lh - np.outer(d_row, d_col) / gamma).astype(np.float32)
                        direct_heads += 1

        # Count trailing turn steps first to enforce max_excision_steps numerical conditioning bound
        n_pending = 0
        for idx_rev in range(len(self._ring) - 1, -1, -1):
            if self._ring[idx_rev][0].turn_id == int(turn_id):
                n_pending += 1
            else:
                break
        if n_pending > self.max_excision_steps:
            raise ValueError(
                f"Requested backward Sherman-Morrison excision of {n_pending} steps exceeds "
                f"max_excision_steps={self.max_excision_steps} conditioning budget; roll back to last checkpoint strand."
            )

        excised_steps = 0
        witness_fallbacks = 0
        while self._ring and self._ring[-1][0].turn_id == int(turn_id):
            rec, prev_ccol, prev_prow, prev_qadj = self._ring.pop()
            self.state_f32, w_used = sherman_morrison_excise_single_step_np(
                self.state_f32, rec, sm_guard_eps=self.sm_guard_eps
            )
            self.c_col_f32 = prev_ccol
            self.p_row_f32 = prev_prow
            self.q_adj_f32 = prev_qadj
            self.step_idx = rec.step_idx - 1
            excised_steps += 1
            witness_fallbacks += w_used

        lat_ms = (time.perf_counter() - t0) * 1000.0
        post_audit = self.verify_live_parity_muts(turn_id=turn_id)
        return MutLExcisionReport(
            excised_steps=excised_steps,
            excised_direct_lesion_heads=direct_heads,
            latency_ms=round(lat_ms, 5),
            post_excision_max_rel_mismatch=post_audit.max_head_rel_mismatch,
            singular_witness_fallbacks_used=witness_fallbacks,
        )


# ==============================================================================
# 9. Mandatory Negative Controls (`UncoupledRandomChecksum` & `NaiveDecaySubtract`)
# ==============================================================================


class UncoupledRandomChecksumBaseline:
    """
    Mandatory Negative Control for Slices A & B (`Uncoupled Random Checksum / Non-Complementary Repair`):
      - Stores per-head `CRC32` + two *uncoupled* non-complementary random projections (`r_a`, `r_b`)
        whose repair decoder uses mismatched uncoupled outer-product / zero-clamping without the
        antiparallel Cauchy-Woodbury `(u_1, u_2)` cross-hair normalization `gamma^{-1}`.
      - Demonstrates why a plain checksum (`CRC32`) or uncoupled sketch can detect WHICH head `(l, h)`
        was corrupted, yet CANNOT localize `(row, col)` (`0%` 4D accuracy) and CANNOT algebraically
        reconstruct the lost semantic head matrix without re-reading the prompt history!
    """

    def __init__(self, n_layers: int = HELIX_N_LAYERS, n_heads: int = HELIX_N_HEADS, seed: int = 99142) -> None:
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        rng = np.random.default_rng(seed)
        self.ra = rng.choice([-1, 1], size=(n_layers, n_heads, 64)).astype(np.int64)
        self.rb = rng.choice([-1, 1], size=(n_layers, n_heads, 64)).astype(np.int64)
        # Deliberately uncoupled recovery vector orthogonal/unmatched to (ra, rb)
        self.rc_mismatch = rng.choice([-1, 1], size=(n_layers, n_heads, 64)).astype(np.int64)

    def encode_q18(self, state_q18: np.ndarray) -> Dict[str, np.ndarray]:
        s_le = np.ascontiguousarray(state_q18, dtype="<i4")
        L, H = self.n_layers, self.n_heads
        crc = np.empty((L, H), dtype=np.uint32)
        for li in range(L):
            for hi in range(H):
                crc[li, hi] = zlib.crc32(s_le[li, hi].tobytes()) & 0xFFFFFFFF
        scalar_sum = np.sum(state_q18.astype(np.int64) * self.ra[..., :, None], axis=(-2, -1))
        return {"crc32": crc, "scalar_sum": scalar_sum}

    def repair_q18(
        self,
        corrupt_q18: np.ndarray,
        ref_pkg: Mapping[str, np.ndarray],
        *,
        mode: str = "uncoupled_outer",
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Detects corrupted `(l, h)` blocks via `CRC32`, then attempts non-complementary repair:
          - `mode="uncoupled_outer"`: distributes scalar checksum residual evenly along mismatched `rc_mismatch`,
          - `mode="zero_head"`: zeros/clamps flagged corrupted heads (`CRC32` quarantine without cross-hair algebra).
        """
        out = np.array(corrupt_q18, dtype=np.int32, copy=True)
        s_le = np.ascontiguousarray(out, dtype="<i4")
        crc_ref = ref_pkg["crc32"]
        sum_ref = ref_pkg["scalar_sum"]
        flagged: List[Tuple[int, int]] = []

        for li in range(self.n_layers):
            for hi in range(self.n_heads):
                c_now = zlib.crc32(s_le[li, hi].tobytes()) & 0xFFFFFFFF
                if c_now != int(crc_ref[li, hi]):
                    flagged.append((li, hi))
                    if mode == "zero_head":
                        out[li, hi] = 0
                    else:
                        obs_s = int(np.sum(out[li, hi].astype(np.int64) * self.ra[li, hi][:, None]))
                        diff = obs_s - int(sum_ref[li, hi])
                        patch = ((diff // 4096) * np.outer(self.rc_mismatch[li, hi], self.rb[li, hi]))
                        patched = np.clip(out[li, hi].astype(np.int64) - patch, -2147483648, 2147483647)
                        out[li, hi] = patched.astype(np.int32)
        return out, flagged


def naive_approximate_decay_excision_np(
    s_curr: np.ndarray,
    records: Sequence[DPLRTransitionRecord],
) -> np.ndarray:
    """
    Mandatory Negative Control for Slice C:
    Subtracts `v_t k_t^T` with a crude mean scalar decay without inverting the non-commutative DPLR
    matrix `A_t = diag(d_t) + a_t b_t^T` via Sherman-Morrison `A_t^{-1}`.
    """
    s = np.asarray(s_curr, dtype=np.float64).copy()
    for rec in reversed(records):
        mean_d = float(np.mean(rec.d_dec))
        vk = rec.v_vec.astype(np.float64)[..., :, None] * rec.k_vec.astype(np.float64)[..., None, :]
        s = (s - vk) / max(mean_d, 0.5)
    return s.astype(np.float32)


# ==============================================================================
# 10. Deterministic Lesion Injection Suite for `Slice A`, `Slice B`, `Slice C`
# ==============================================================================


def inject_single_element_bitflip_q18(
    state_q18: np.ndarray,
    layer: int,
    head: int,
    row: int,
    col: int,
    bit_pos: int,
) -> np.ndarray:
    """Flips exact bit `bit_pos in {0..30}` (or `31` two's-complement sign bit) at `(layer, head, row, col)`."""
    out = np.array(state_q18, dtype=np.int32, copy=True)
    u32 = out.view(np.uint32)
    u32[layer, head, row, col] ^= np.uint32(1 << int(bit_pos))
    return out


def inject_row_burst_q18(
    state_q18: np.ndarray,
    layer: int,
    head: int,
    row: int,
    delta_row_q18: np.ndarray,
) -> np.ndarray:
    """Corrupts all 64 columns of `(layer, head, row, :)` by an arbitrary `int32[64]` burst vector."""
    out = np.array(state_q18, dtype=np.int32, copy=True)
    patched = np.clip(out[layer, head, row].astype(np.int64) + np.asarray(delta_row_q18, dtype=np.int64), -2147483647, 2147483647)
    out[layer, head, row] = patched.astype(np.int32)
    return out


def inject_col_burst_q18(
    state_q18: np.ndarray,
    layer: int,
    head: int,
    col: int,
    delta_col_q18: np.ndarray,
) -> np.ndarray:
    """Corrupts all 64 rows of `(layer, head, :, col)` by an arbitrary `int32[64]` burst vector."""
    out = np.array(state_q18, dtype=np.int32, copy=True)
    patched = np.clip(out[layer, head, :, col].astype(np.int64) + np.asarray(delta_col_q18, dtype=np.int64), -2147483647, 2147483647)
    out[layer, head, :, col] = patched.astype(np.int32)
    return out


def inject_rank1_head_lesion_q18(
    state_q18: np.ndarray,
    layer: int,
    head: int,
    alpha_q9: np.ndarray,
    beta_q9: np.ndarray,
) -> np.ndarray:
    """
    Injects an exact `64 x 64` integer rank-1 lesion `Delta_q18 = alpha_q9[:, None] * beta_q9[None, :]`
    (`Q5.9 x Q5.9 = Q10.18` exact `Q14.18` outer product) into `(layer, head)`.
    Requires non-degenerate outer-product projections `<u_1, alpha_q9> != 0` and `<u_2, beta_q9> != 0`.
    """
    out = np.array(state_q18, dtype=np.int32, copy=True)
    a = np.asarray(alpha_q9, dtype=np.int64).reshape(64)
    b = np.asarray(beta_q9, dtype=np.int64).reshape(64)
    delta = a[:, None] * b[None, :]
    patched = np.clip(out[layer, head].astype(np.int64) + delta, -2147483647, 2147483647)
    out[layer, head] = patched.astype(np.int32)
    return out


def verify_zero_13gram_overlap(
    corpus_a: Sequence[str],
    corpus_b: Sequence[str],
    n: int = 13,
) -> Dict[str, Any]:
    """
    Verifies strict `0` `n`-gram (`n = 13` whitespace-normalized tokens) overlap between two text corpora.
    """
    def _extract_ngrams(texts: Sequence[str]) -> set[Tuple[str, ...]]:
        grams: set[Tuple[str, ...]] = set()
        for txt in texts:
            toks = txt.lower().split()
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    grams.add(tuple(toks[i : i + n]))
        return grams

    ga = _extract_ngrams(corpus_a)
    gb = _extract_ngrams(corpus_b)
    inter = ga.intersection(gb)
    samples = [" ".join(g) for g in sorted(inter)[:5]]
    return {
        "n": int(n),
        "corpus_a_ngrams": len(ga),
        "corpus_b_ngrams": len(gb),
        "overlap_count": len(inter),
        "zero_13gram_overlap_verified": len(inter) == 0,
        "sample_overlaps": samples,
    }


__all__ = [
    "ARKDB_BF16_FORWARD_BYTES",
    "ARKDB_Q18_FORWARD_BYTES",
    "ARKHELIX_MAGIC",
    "AntiparallelComplementaryStrand",
    "AntiparallelWatsonCrickBasis",
    "ArkonDoubleHelixEngine",
    "ArkonDoubleHelixStreamSession",
    "DPLRTransitionRecord",
    "GF23_HALF",
    "GF23_PRIME",
    "GF32_PRIME",
    "HELIX_BYTES_PER_HEAD",
    "HELIX_HEAD_DIM",
    "HELIX_MAX_BUDGET_BYTES",
    "HELIX_N_HEADS",
    "HELIX_N_LAYERS",
    "HELIX_OVERHEAD_PCT_VS_BF16",
    "HELIX_STRAND_TOTAL_BYTES",
    "HELIX_TOTAL_HEADS",
    "HeadLesionDiagnosis",
    "HelixRepairReport",
    "LESION_CODE_NAMES",
    "LESION_COL_BURST",
    "LESION_NONE",
    "LESION_RANK1_HEAD",
    "LESION_ROW_BURST",
    "LESION_SINGLE_ELEMENT",
    "LESION_UNRECOVERABLE_HIGH_RANK",
    "MutLExcisionReport",
    "MutSParityAudit",
    "Q18_ONE",
    "Q18_SHIFT",
    "Q9_ONE",
    "Q9_SHIFT",
    "UncoupledRandomChecksumBaseline",
    "bf16_u16_to_float32",
    "build_antiparallel_watson_crick_basis",
    "build_jax_double_helix_scanner_and_repairer",
    "cosine_similarity_states",
    "float32_to_bf16_u16",
    "float_to_q18_i32",
    "get_canonical_watson_crick_basis",
    "get_compiled_c11_helix_lib",
    "inject_col_burst_q18",
    "inject_rank1_head_lesion_q18",
    "inject_row_burst_q18",
    "inject_single_element_bitflip_q18",
    "naive_approximate_decay_excision_np",
    "pack_gf23_64_to_184b",
    "q18_i32_to_float32",
    "rwkv7_dplr_forward_step_np",
    "sherman_morrison_dplr_inverse_vec_np",
    "sherman_morrison_excise_single_step_np",
    "state_sha256_hex",
    "unpack_184b_to_gf23_64",
    "verify_zero_13gram_overlap",
]
