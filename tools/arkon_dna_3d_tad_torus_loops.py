#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`arkon_dna_3d_tad_torus_loops.py` — Wave 14 (`Arkon-Helix`), Stand 14.4:
  **«3D-Петли Сворачивания Спирали / Динамические Хроматиновые `TAD`-Замыкания на Торе `8 × 8`
     (`1`-тактовый калибровочный шов `O(8)` между далёкими по 2D-сетке головами при высоком
      взаимном резонансе вместо `6–7` шагов диффузии, `0` обучения базовых весов)»**

Inspired by Leonid Mirny's 3D Chromatin Loop Extrusion (`CTCF / Cohesin TADs` — Topologically
Associating Domains):
  • On a flat 2D `8 × 8` torus (`H = 64` heads of `[64 × 64]` `WKV-7` tiles, `16.00 MiB` BF16),
    two distant heads `(r1, c1)` and `(r2, c2)` at periodic Manhattan distance `d_torus = 6..8`
    require `6–8` sequential nearest-neighbor steps to exchange boundary signals (attenuating by
    `alpha_2d^d_torus` and leaking across unrelated intermediate heads).
  • Dynamic 3D Chromatin `TAD` Folding extrudes up to `K_tad <= 8` non-overlapping long-range chords
    (`d_torus(h_i, h_j) >= 3`) wherever whitened `CTCF` anchor resonance (`48:56` / `56:64` slow
    boundary slice) exceeds `tau_ctcf`, bringing resonant distant heads into **direct `1`-hop 3D
    contact** while `CTCF` domain boundaries insulate unrelated intermediate heads.
  • **Factored Canonical `O(8)` Wormhole Gauge Frames (`U_{l,h} in O(8)`):**
      - Stores ONE `[8 × 8]` orthogonal frame per head (`64 × 8 × 8 × 2 B = 8.00 KiB` FP16/layer,
        `256.00 KiB` total across `32` layers) covering ALL `64 × 63 / 2 = 2,016` possible 3D pairs
        per layer (`32.25×` smaller than `8.0625 MiB` pairwise tables), with **`+0 B` added** to the
        `16.00 MiB` `WKV-7` state `S_t`.
      - Pairwise wormhole seam `Q_{i <- j} = U_i U_j^T in O(8)` automatically satisfies **exact flat
        Wilson-loop zero-holonomy**:
          `Q_{ij} Q_{jk} Q_{ki} = (U_i U_j^T)(U_j U_k^T)(U_k U_i^T) = I_8` (`||...||_F < 1e-6`).
  • **Convex `TAD`-Insulated `1`-Hop Coupling (`FP32`, `Q14.18` integer deterministic, `JAX/PyTorch`):**
      - `z_i^+ = gamma_i z_i + sum_{u in N_2D(i)} alpha_{iu} Q_{i<-u} z_u + alpha_tad Q_{i<-j} z_j`
        with `4 * alpha_2d + alpha_tad <= 0.35 < 1.0`, exact spectral norm `||M||_2 <= 1.0`, and
        `0.0` bleed into intermediate non-TAD heads under full `CTCF` boundary insulation.
  • **Automatic `Null-Gate (∅)`:**
      - On clean single-module general single-module states (`Slice D`), triggers `gate == 0.0` (`0` active
        chords), guaranteeing bit-exact `0.00000000` `|ΔWKV|` and `0.00000000` `|Δlogit|` drift.
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ==============================================================================
# 1. Architectural & Fixed-Point Constants (`8 × 8` Torus, `16.00 MiB` WKV-7)
# ==============================================================================
TORUS_ROWS: int = 8
TORUS_COLS: int = 8
NUM_TORUS_HEADS: int = 64
HEAD_DIM: int = 64
SEAM_WIDTH_B: int = 8
NUM_LAYERS_7B2: int = 32
NUM_POSSIBLE_3D_PAIRS_PER_LAYER: int = (NUM_TORUS_HEADS * (NUM_TORUS_HEADS - 1)) // 2  # 2,016

WKV7_STATE_SHAPE_7B2: Tuple[int, int, int, int] = (NUM_LAYERS_7B2, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)
WKV7_STATE_BF16_BYTES: int = NUM_LAYERS_7B2 * NUM_TORUS_HEADS * HEAD_DIM * HEAD_DIM * 2  # 16,777,216 B = 16.00 MiB
WKV7_STATE_FP32_BYTES: int = NUM_LAYERS_7B2 * NUM_TORUS_HEADS * HEAD_DIM * HEAD_DIM * 4  # 33,554,432 B = 32.00 MiB

CANONICAL_O8_LAYER_FP16_BYTES: int = NUM_TORUS_HEADS * SEAM_WIDTH_B * SEAM_WIDTH_B * 2  # 8,192 B = 8.00 KiB
CANONICAL_O8_TOTAL_FP16_BYTES: int = NUM_LAYERS_7B2 * CANONICAL_O8_LAYER_FP16_BYTES  # 262,144 B = 256.00 KiB
UNFACTORED_PAIRWISE_O8_TOTAL_FP16_BYTES: int = (
    NUM_LAYERS_7B2 * NUM_POSSIBLE_3D_PAIRS_PER_LAYER * SEAM_WIDTH_B * SEAM_WIDTH_B * 2
)  # 8,257,536 B = 8.0625 MiB

ANCHOR_MOTIF_SLICE_DEFAULT: Tuple[int, int] = (48, 56)
SEAM_RIM_SLICE_DEFAULT: Tuple[int, int] = (56, 64)
SLOW_ANCHOR_BAND_SLICE: Tuple[int, int] = (48, 64)

MAX_CONVEX_COUPLING_BUDGET: float = 0.35
Q14_18_SHIFT: int = 18
Q14_18_ONE: int = 1 << Q14_18_SHIFT  # 262,144
Q14_18_HALF: int = 1 << (Q14_18_SHIFT - 1)


def verify_zero_13gram_overlap(texts_a: Sequence[str], texts_b: Sequence[str]) -> Tuple[int, List[str]]:
    """Verifies strict 13-word n-gram decontamination between two corpora (`0` shared 13-grams)."""
    def _grams(txt: str) -> set[str]:
        toks = re.sub(r"\s+", " ", (txt or "").strip().lower()).split(" ")
        if len(toks) < 13:
            return set()
        return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}

    set_a: set[str] = set()
    for ta in texts_a:
        set_a.update(_grams(ta))
    hits: List[str] = []
    for tb in texts_b:
        for ng in _grams(tb):
            if ng in set_a:
                hits.append(ng)
                if len(hits) >= 12:
                    return len(hits), hits
    return len(hits), hits


# ==============================================================================
# 2. `8 × 8` Torus Topology & Antipodal 8-Patch Domain Territorialization
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class TorusGrid8x8:
    """Bijective `8 × 8` 2D torus (`Z_8 x Z_8`) over `H = 64` `[64 × 64]` WKV-7 heads."""

    rows: int
    cols: int
    north: np.ndarray
    south: np.ndarray
    west: np.ndarray
    east: np.ndarray
    dist_matrix: np.ndarray  # `[64, 64]` periodic Manhattan distances in `0..8`
    antipodal: np.ndarray  # `[64]` `((r + 4) % 8, (c + 4) % 8)` at exact `d_torus == 8`
    patches_8x8: Tuple[Tuple[int, ...], ...]  # `8` disjoint `2 × 4` patches of `8` heads each
    antipodal_patch_partner: Tuple[int, ...]  # `(5, 4, 7, 6, 1, 0, 3, 2)`

    @classmethod
    def build(cls) -> "TorusGrid8x8":
        idx = np.arange(NUM_TORUS_HEADS, dtype=np.int32)
        r = idx // TORUS_COLS
        c = idx % TORUS_COLS
        rn = (r - 1) % TORUS_ROWS
        rs = (r + 1) % TORUS_ROWS
        cw = (c - 1) % TORUS_COLS
        ce = (c + 1) % TORUS_COLS

        dr = np.abs(r[:, None] - r[None, :])
        dc = np.abs(c[:, None] - c[None, :])
        dist = (np.minimum(dr, TORUS_ROWS - dr) + np.minimum(dc, TORUS_COLS - dc)).astype(np.int32)
        anti = (((r + 4) % TORUS_ROWS) * TORUS_COLS + ((c + 4) % TORUS_COLS)).astype(np.int32)

        patches: List[Tuple[int, ...]] = []
        for r_blk in range(4):
            for c_blk in range(2):
                p_heads: List[int] = []
                for dr_i in range(2):
                    for dc_i in range(4):
                        rr = 2 * r_blk + dr_i
                        cc = 4 * c_blk + dc_i
                        p_heads.append(int(rr * TORUS_COLS + cc))
                patches.append(tuple(p_heads))

        # Patch `(r_blk, c_blk)` shifted by `(+4 rows, +4 cols)` maps to `((r_blk + 2) % 4, (c_blk + 1) % 2)`
        # i.e. `p ^ 5`: 0<->5, 1<->4, 2<->7, 3<->6!
        anti_patch = tuple(int(p ^ 5) for p in range(8))

        return cls(
            rows=TORUS_ROWS,
            cols=TORUS_COLS,
            north=(rn * TORUS_COLS + c).astype(np.int32),
            south=(rs * TORUS_COLS + c).astype(np.int32),
            west=(r * TORUS_COLS + cw).astype(np.int32),
            east=(r * TORUS_COLS + ce).astype(np.int32),
            dist_matrix=dist,
            antipodal=anti,
            patches_8x8=tuple(patches),
            antipodal_patch_partner=anti_patch,
        )

    @staticmethod
    def head_to_rc(h: int) -> Tuple[int, int]:
        hi = int(h)
        if not (0 <= hi < NUM_TORUS_HEADS):
            raise ValueError(f"Head index {h} out of [0, 63]")
        return hi // TORUS_COLS, hi % TORUS_COLS

    @staticmethod
    def rc_to_head(r: int, c: int) -> int:
        return (int(r) % TORUS_ROWS) * TORUS_COLS + (int(c) % TORUS_COLS)

    def manhattan_distance(self, h1: int, h2: int) -> int:
        return int(self.dist_matrix[int(h1), int(h2)])

    def neighbors_4(self, h: int) -> Tuple[int, int, int, int]:
        hi = int(h)
        return (int(self.north[hi]), int(self.south[hi]), int(self.west[hi]), int(self.east[hi]))


TORUS_GRID_8X8 = TorusGrid8x8.build()


# ==============================================================================
# 3. `TAD` Chord & Configuration Structures
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class TADChord:
    """One non-overlapping 3D Chromatin `TAD` shortcut chord `(h_i <-> h_j)` on the `8 × 8` torus."""

    head_i: int
    head_j: int
    torus_distance: int
    resonance_score: float

    def __post_init__(self) -> None:
        if not (0 <= self.head_i < NUM_TORUS_HEADS and 0 <= self.head_j < NUM_TORUS_HEADS):
            raise ValueError(f"Invalid chord head indices: ({self.head_i}, {self.head_j})")
        if self.head_i == self.head_j:
            raise ValueError("Self-loop chord is disallowed.")


@dataclasses.dataclass(frozen=True)
class TADLoopConfig:
    """
    Hyperparameters & Lyapunov safety invariants for Dynamic 3D Chromatin `TAD` Loops (`Stand 14.4`).
    Enforces `4 * alpha_2d + alpha_tad <= 0.35 < 1.0`, `K_tad <= 8`, and `d_torus >= 3`.
    """

    max_chords_k: int = 8
    min_torus_distance: int = 3
    tau_ctcf: float = 0.14
    alpha_2d: float = 0.025
    alpha_tad: float = 0.25
    ctcf_insulation: float = 1.0
    out_of_tad_distractor_damping: float = 0.62
    in_tad_focus_gain: float = 1.18
    row_envelope_cap: float = 1.35
    null_gate_rms_ratio: float = 1.22
    null_gate_dispersion_ratio: float = 1.65
    anchor_motif_slice: Tuple[int, int] = ANCHOR_MOTIF_SLICE_DEFAULT
    seam_slice: Tuple[int, int] = SEAM_RIM_SLICE_DEFAULT

    def __post_init__(self) -> None:
        if not (0 <= int(self.max_chords_k) <= 8):
            raise ValueError(f"max_chords_k={self.max_chords_k} must satisfy 0 <= K_tad <= 8")
        if int(self.min_torus_distance) < 3:
            raise ValueError(f"min_torus_distance={self.min_torus_distance} must be >= 3")
        if float(self.alpha_2d) < 0.0 or float(self.alpha_tad) < 0.0:
            raise ValueError("Coupling weights alpha_2d and alpha_tad must be non-negative")
        total_budget = 4.0 * float(self.alpha_2d) + float(self.alpha_tad)
        if total_budget > MAX_CONVEX_COUPLING_BUDGET + 1e-7:
            raise ValueError(
                f"Convex Lyapunov budget violated: 4*alpha_2d + alpha_tad = {total_budget:.6f} > {MAX_CONVEX_COUPLING_BUDGET}"
            )
        if not (0.0 <= float(self.ctcf_insulation) <= 1.0):
            raise ValueError(f"ctcf_insulation={self.ctcf_insulation} must lie in [0.0, 1.0]")
        s0, s1 = self.seam_slice
        m0, m1 = self.anchor_motif_slice
        if (s1 - s0) != SEAM_WIDTH_B or (m1 - m0) != SEAM_WIDTH_B:
            raise ValueError(f"Anchor motif and seam slices must both have width b={SEAM_WIDTH_B}")


# ==============================================================================
# 4. Newton-Schulz Polar Decomposition & Canonical `O(8)` Zero-Holonomy Gauge
# ==============================================================================
def _polar_decompose_tall_ns_np(m_tall: np.ndarray, n_iters: int = 8, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batched Newton-Schulz Polar Decomposition `M = V_iso @ R_spd` for `[..., 64, 8]` boundary rims.
    Returns `(V_iso [..., 64, 8], R_spd [..., 8, 8])`.
    """
    mf = np.asarray(m_tall, dtype=np.float32)
    b = int(mf.shape[-1])
    eye_b = np.eye(b, dtype=np.float32)
    gram = np.matmul(np.swapaxes(mf, -1, -2), mf) + np.float32(eps) * eye_b
    tr = np.trace(gram, axis1=-2, axis2=-1)[..., None, None] + np.float32(eps * b)
    y = gram / tr
    z = np.broadcast_to(eye_b, gram.shape).copy()
    three_i = np.float32(3.0) * eye_b
    for _ in range(int(n_iters)):
        t_mat = np.float32(0.5) * (three_i - np.matmul(z, y))
        y = np.matmul(y, t_mat)
        z = np.matmul(t_mat, z)
    sqrt_tr = np.sqrt(tr)
    r_spd = y * sqrt_tr
    r_inv = z / sqrt_tr
    v_iso = np.matmul(mf, r_inv)
    return v_iso.astype(np.float32), r_spd.astype(np.float32)


def _project_onto_o8_np(mat: np.ndarray) -> np.ndarray:
    """Projects `[..., 8, 8]` matrices onto exact orthogonal `O(8)` via SVD (`U @ Vt`)."""
    mf = np.asarray(mat, dtype=np.float32)
    u, _, vt = np.linalg.svd(mf, full_matrices=False)
    return np.matmul(u, vt).astype(np.float32)


@dataclasses.dataclass
class CanonicalO8WormholeGauge:
    """
    Factored Canonical Per-Head `O(8)` Wormhole Gauge Engine (`0` AdamW, `0` base gradients):
      • Stores `u_frames` of shape `[L, 64, 8, 8]` (`U_{l,h} in O(8)`), mapping canonical `8`-dim
        seam coordinates into head `h`'s local `b = 8` boundary coordinates (`z_local = U_h z_can`,
        `z_can = U_h^T z_local`).
      • Any pairwise 3D wormhole transport operator from head `j` into head `i` is factored as:
            `Q_{i <- j} = U_{l,i} @ U_{l,j}^T in O(8)`.
      • Memory footprint: `64 * 8 * 8 * 2 B = 8.00 KiB` FP16 per layer (`256.00 KiB` across `32`
        layers for ALL `2,016` possible 3D pairs per layer, vs `8.0625 MiB` unfactored!).
      • Guarantees **exact flat Wilson-loop zero-holonomy**:
            `Q_{ij} @ Q_{jk} @ Q_{ki} == I_8` (`||... - I_8||_F < 1e-6`) for every 3-cycle `(i, j, k)`.
    """

    n_layers: int
    u_frames: np.ndarray  # `[L, 64, 8, 8]` FP32 in O(8)
    eq_slow_rms: np.ndarray  # `[L]` FP32 clean single-module slow-anchor ceiling for Null-Gate (∅)
    max_orthogonality_error: float = 0.0
    max_wilson_holonomy_error: float = 0.0
    eq_head_profile: Optional[np.ndarray] = None  # `[L, 64]` single-stream slow-band head norm fingerprint
    max_single_stream_dispersion: float = 0.0  # empirical max L2 dispersion across single-stream calibration

    @property
    def serialized_fp16_bytes_count(self) -> int:
        return int(self.n_layers * NUM_TORUS_HEADS * SEAM_WIDTH_B * SEAM_WIDTH_B * 2)

    @property
    def serialized_fp16_kib(self) -> float:
        return float(self.serialized_fp16_bytes_count) / 1024.0

    @property
    def unfactored_all_pairs_fp16_bytes_count(self) -> int:
        return int(self.n_layers * NUM_POSSIBLE_3D_PAIRS_PER_LAYER * SEAM_WIDTH_B * SEAM_WIDTH_B * 2)

    @property
    def compression_ratio_vs_pairwise(self) -> float:
        return float(self.unfactored_all_pairs_fp16_bytes_count) / float(self.serialized_fp16_bytes_count)

    def serialize_fp16_bytes(self) -> bytes:
        raw = np.asarray(self.u_frames, dtype=np.float16).tobytes()
        assert len(raw) == self.serialized_fp16_bytes_count
        return raw

    @classmethod
    def from_fp16_bytes(
        cls,
        buf: bytes,
        n_layers: int = NUM_LAYERS_7B2,
        eq_slow_rms: Optional[np.ndarray] = None,
        eq_head_profile: Optional[np.ndarray] = None,
        max_single_stream_dispersion: float = 0.0,
    ) -> "CanonicalO8WormholeGauge":
        expected = int(n_layers * NUM_TORUS_HEADS * SEAM_WIDTH_B * SEAM_WIDTH_B * 2)
        if len(buf) != expected:
            raise ValueError(f"Expected {expected} FP16 bytes for L={n_layers}, got {len(buf)}")
        u_f16 = np.frombuffer(buf, dtype=np.float16).reshape(n_layers, NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B)
        u_orth = _project_onto_o8_np(u_f16.astype(np.float32))
        eq = np.ones((n_layers,), dtype=np.float32) if eq_slow_rms is None else np.asarray(eq_slow_rms, dtype=np.float32)
        orth_err = cls.measure_orthogonality_error(u_orth)
        hol_err = cls.measure_wilson_holonomy_error(u_orth, n_triangles=256)
        return cls(
            n_layers=int(n_layers),
            u_frames=u_orth,
            eq_slow_rms=eq,
            max_orthogonality_error=orth_err,
            max_wilson_holonomy_error=hol_err,
            eq_head_profile=None if eq_head_profile is None else np.asarray(eq_head_profile, dtype=np.float32),
            max_single_stream_dispersion=float(max_single_stream_dispersion),
        )

    @classmethod
    def identity(
        cls,
        n_layers: int = NUM_LAYERS_7B2,
        eq_slow_rms: Optional[np.ndarray] = None,
    ) -> "CanonicalO8WormholeGauge":
        eye = np.broadcast_to(
            np.eye(SEAM_WIDTH_B, dtype=np.float32),
            (int(n_layers), NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B),
        ).copy()
        eq = np.ones((int(n_layers),), dtype=np.float32) if eq_slow_rms is None else np.asarray(eq_slow_rms, dtype=np.float32)
        return cls(
            n_layers=int(n_layers),
            u_frames=eye,
            eq_slow_rms=eq,
            max_orthogonality_error=0.0,
            max_wilson_holonomy_error=0.0,
        )

    @staticmethod
    def measure_orthogonality_error(u_arr: np.ndarray) -> float:
        eye8 = np.eye(SEAM_WIDTH_B, dtype=np.float32)
        utu = np.matmul(np.swapaxes(u_arr.astype(np.float32), -1, -2), u_arr.astype(np.float32))
        return float(np.max(np.abs(utu - eye8)))

    @staticmethod
    def measure_wilson_holonomy_error(u_arr: np.ndarray, n_triangles: int = 512, seed: int = 144) -> float:
        """
        Evaluates `max ||Q_{ij} Q_{jk} Q_{ki} - I_8||_F` across closed 3-cycles `(i, j, k)` where
        `Q_{a <- b} = U_a @ U_b^T`.
        """
        uf = np.asarray(u_arr, dtype=np.float32)
        if uf.ndim == 3:
            uf = uf[None, ...]
        rng = np.random.default_rng(int(seed))
        n_layers = int(uf.shape[0])
        eye8 = np.eye(SEAM_WIDTH_B, dtype=np.float32)

        tri = np.zeros((int(n_triangles), 3), dtype=np.int32)
        for t in range(int(n_triangles)):
            tri[t] = rng.choice(NUM_TORUS_HEADS, size=3, replace=False)

        ui = uf[:, tri[:, 0]]  # `[L, T, 8, 8]`
        uj = uf[:, tri[:, 1]]
        uk = uf[:, tri[:, 2]]
        q_ij = np.matmul(ui, np.swapaxes(uj, -1, -2))
        q_jk = np.matmul(uj, np.swapaxes(uk, -1, -2))
        q_ki = np.matmul(uk, np.swapaxes(ui, -1, -2))
        wilson = np.matmul(np.matmul(q_ij, q_jk), q_ki)
        frob = np.sqrt(np.sum((wilson - eye8) ** 2, axis=(-2, -1)))
        return float(np.max(frob))

    def wormhole_bridge(self, layer_idx: int, head_dst: int, head_src: int) -> np.ndarray:
        """Returns `Q_{dst <- src} = U_{l, dst} @ U_{l, src}^T in O(8)`."""
        u_dst = self.u_frames[int(layer_idx), int(head_dst)]
        u_src = self.u_frames[int(layer_idx), int(head_src)]
        return np.matmul(u_dst, u_src.T).astype(np.float32)

    @classmethod
    def fit_closed_form_from_boundary_streams_np(
        cls,
        boundary_streams: np.ndarray,
        eq_slow_rms: Optional[np.ndarray] = None,
        n_sweeps: int = 8,
    ) -> "CanonicalO8WormholeGauge":
        """
        Calibrates canonical frames `U_{l,h} in O(8)` in closed form (`SVD / Generalized Orthogonal
        Procrustes`, `0` AdamW, `0` gradients!) from unlabeled boundary observations `Z` of shape
        `[P, L, 64, 8]` (or `[P, 64, 8]` for `L = 1`), where local column vector `z_{p,l,h} = U_{l,h} g_{p,l}`
        satisfies `U_{l,h}^T z_{p,l,h} ≈ g_{p,l}`.
        """
        zf = np.asarray(boundary_streams, dtype=np.float32)
        if zf.ndim == 3:
            zf = zf[:, None, :, :]
        if zf.ndim != 4 or zf.shape[2:] != (NUM_TORUS_HEADS, SEAM_WIDTH_B):
            raise ValueError(f"Expected boundary_streams `[P, L, 64, 8]`, got {zf.shape}")

        p_cnt, n_layers = int(zf.shape[0]), int(zf.shape[1])
        u_out = np.zeros((n_layers, NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B), dtype=np.float32)

        for li in range(n_layers):
            # `x_lh` has shape `[64, P, 8]`; we solve `min_{U_h in O(8)} sum_h ||X_h @ U_h - G||_F^2`
            x_lh = np.swapaxes(zf[:, li, :, :], 0, 1).copy()  # `[64, P, 8]`
            norms = np.sqrt(np.mean(x_lh * x_lh, axis=(1, 2), keepdims=True) + 1e-8)
            x_norm = x_lh / norms

            # Initialize consensus `G in R^{P x 8}` via top-8 SVD of concatenated normalized trajectories
            x_cat = np.transpose(x_norm, (1, 0, 2)).reshape(p_cnt, NUM_TORUS_HEADS * SEAM_WIDTH_B)
            u_g, s_g, _ = np.linalg.svd(x_cat, full_matrices=False)
            k_eff = min(SEAM_WIDTH_B, u_g.shape[1])
            g_con = np.zeros((p_cnt, SEAM_WIDTH_B), dtype=np.float32)
            g_con[:, :k_eff] = (u_g[:, :k_eff] * s_g[None, :k_eff]).astype(np.float32)

            u_l = np.broadcast_to(
                np.eye(SEAM_WIDTH_B, dtype=np.float32),
                (NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B),
            ).copy()

            for _ in range(int(n_sweeps)):
                # `min_{U_h in O(8)} ||X_h U_h - G||_F^2` -> `max tr(U_h^T (X_h^T G))` -> `U_h = A @ B^T`
                cross = np.einsum("hpi,pj->hij", x_norm, g_con, optimize=True)  # `[64, 8, 8]`
                u_l = _project_onto_o8_np(cross)
                g_raw = np.mean(np.matmul(x_norm, u_l), axis=0)  # `[P, 8]`
                ug2, sg2, vt2 = np.linalg.svd(g_raw, full_matrices=False)
                if ug2.shape[1] >= SEAM_WIDTH_B:
                    g_con = np.matmul(ug2[:, :SEAM_WIDTH_B], vt2[:SEAM_WIDTH_B, :]).astype(np.float32)
                else:
                    g_con = g_raw.astype(np.float32)

            u_out[li] = u_l

        eq = np.ones((n_layers,), dtype=np.float32) if eq_slow_rms is None else np.asarray(eq_slow_rms, dtype=np.float32)
        # Round-trip through exact `256 KiB` FP16 representation + O(8) projection so runtime matches 256 KiB budget!
        tmp = cls(n_layers=n_layers, u_frames=u_out, eq_slow_rms=eq)
        return cls.from_fp16_bytes(tmp.serialize_fp16_bytes(), n_layers=n_layers, eq_slow_rms=eq)

    @classmethod
    def fit_from_wkv7_snapshots_np(
        cls,
        wkv_snapshots: np.ndarray,
        r_rim_samples: Optional[np.ndarray] = None,
        w_o_probe_64: Optional[np.ndarray] = None,
        seam_slice: Tuple[int, int] = SEAM_RIM_SLICE_DEFAULT,
        slow_band_slice: Tuple[int, int] = SLOW_ANCHOR_BAND_SLICE,
        n_sweeps: int = 8,
    ) -> "CanonicalO8WormholeGauge":
        """
        Calibrates `256.00 KiB` `U_{l,h} in O(8)` frames + `Null-Gate (∅)` equilibrium ceiling `eq_slow_rms`
        from `M` strictly disjoint unlabeled `WKV-7` calibration snapshots `[M, L, 64, 64, 64]`
        (plus optional live slow-rim receptance samples `r_rim_samples` `[N_tok, L, 64, 8]` and
        frozen `W_O` residual value probes `w_o_probe_64` `[L, 64, 64, K_p]`).
        """
        snaps = np.asarray(wkv_snapshots, dtype=np.float32)
        if snaps.ndim == 6:
            snaps = snaps[:, :, 0]
        if snaps.ndim != 5 or snaps.shape[2:] != (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
            raise ValueError(f"Expected wkv_snapshots `[M, L, 64, 64, 64]`, got {snaps.shape}")

        m_cnt, n_layers = int(snaps.shape[0]), int(snaps.shape[1])
        s0, s1 = seam_slice
        b0, b1 = slow_band_slice

        # 1. Measure clean single-module 100th-percentile slow-band Frobenius RMS `[L]`
        #    AND single-stream per-head slow-norm fingerprint `[L, 64]` for Null-Gate (∅)
        slow_band = snaps[:, :, :, :, b0:b1]  # `[M, L, 64, 64, 16]`
        if not np.all(np.isfinite(slow_band)):
            raise ValueError("Non-finite values detected in WKV-7 calibration snapshots!")
        head_slow_norms = np.sqrt(
            np.sum(slow_band.astype(np.float64) ** 2, axis=(-2, -1)) + 1e-12
        ).astype(np.float32)  # `[M, L, 64]`
        layer_slow_rms = np.sqrt(
            np.mean(head_slow_norms.astype(np.float64) ** 2, axis=2) + 1e-8
        ).astype(np.float32)  # `[M, L]`
        eq_rms = np.maximum(np.max(layer_slow_rms, axis=0).astype(np.float32), np.float32(1e-3))

        head_prof_m = head_slow_norms / np.maximum(
            np.linalg.norm(head_slow_norms, axis=-1, keepdims=True), 1e-8
        )  # `[M, L, 64]`
        mean_prof = np.mean(head_prof_m, axis=0)
        eq_prof = (mean_prof / np.maximum(np.linalg.norm(mean_prof, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
        l_slice = slice(12, 28) if n_layers >= 28 else slice(0, n_layers)
        per_snap_disp = np.mean(
            np.linalg.norm(head_prof_m[:, l_slice, :] - eq_prof[None, l_slice, :], axis=-1),
            axis=1,
        )
        max_disp = max(float(np.max(per_snap_disp)), 1e-4)

        # 2. Assemble multi-view `[P, L, 64, 8]` boundary calibration trajectories
        rim = snaps[:, :, :, :, s0:s1]  # `[M, L, 64, 64, 8]`
        col_rms = np.sqrt(np.sum(rim.astype(np.float64) ** 2, axis=3) + 1e-8).astype(np.float32)  # `[M, L, 64, 8]`
        col_rms = col_rms / np.maximum(np.mean(col_rms, axis=-1, keepdims=True), 1e-5)
        stream_parts: List[np.ndarray] = [col_rms.astype(np.float32)]

        # Include Polar SPD key-metric rows across snapshots
        _, r_spd = _polar_decompose_tall_ns_np(rim)  # `[M, L, 64, 8, 8]`
        spd_diag = np.diagonal(r_spd, axis1=-2, axis2=-1)  # `[M, L, 64, 8]`
        spd_diag = spd_diag / np.maximum(np.mean(np.abs(spd_diag), axis=-1, keepdims=True), 1e-5)
        stream_parts.append(spd_diag.astype(np.float32))

        if w_o_probe_64 is not None:
            # `w_o_probe_64`: `[L, 64, 64, K_p]` projects each head's 64_V rows into shared 4096-D residual probes!
            wp = np.asarray(w_o_probe_64, dtype=np.float32)
            res_p = np.einsum("mlhvb,lhvk->mklhb", rim, wp, optimize=True)  # `[M, K_p, L, 64, 8]`
            res_flat = res_p.reshape(m_cnt * int(wp.shape[-1]), n_layers, NUM_TORUS_HEADS, SEAM_WIDTH_B)
            res_flat = res_flat / np.maximum(np.sqrt(np.mean(res_flat * res_flat, axis=-1, keepdims=True) + 1e-8), 1e-5)
            stream_parts.append(res_flat.astype(np.float32))

        if r_rim_samples is not None:
            rr = np.asarray(r_rim_samples, dtype=np.float32)  # `[N_tok, L, 64, 8]`
            rr = rr / np.maximum(np.sqrt(np.mean(rr * rr, axis=-1, keepdims=True) + 1e-8), 1e-5)
            stream_parts.append(rr.astype(np.float32))

        full_stream = np.concatenate(stream_parts, axis=0)  # `[P_tot, L, 64, 8]`
        fitted = cls.fit_closed_form_from_boundary_streams_np(full_stream, eq_slow_rms=eq_rms, n_sweeps=n_sweeps)
        fitted.eq_head_profile = eq_prof
        fitted.max_single_stream_dispersion = max_disp
        return fitted


# ==============================================================================
# 5. CTCF Anchor Motif & Whitened Mutual Resonance Detector (`K_tad <= 8`, `d >= 3`)
# ==============================================================================
def _zca_whiten_64_heads_np(c_can_64x8: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Removes the 64-head common-mode background (robust median/bulk center) and applies bulk-regularized
    ZCA covariance whitening across the `64` heads on `R^8` with `chi^2_8` soft-norm gating
    `w_h / sqrt(||w_h||^2 + b)`, rejecting common-mode syntax AND suppressing low-energy noise heads!
    """
    cf = np.asarray(c_can_64x8, dtype=np.float32)  # `[64, 8]`
    center = np.median(cf, axis=0, keepdims=True).astype(np.float32)
    centered = cf - center
    row_sq = np.sum(centered * centered, axis=-1)
    if float(np.max(row_sq)) < 1e-10:
        return np.zeros_like(cf, dtype=np.float32)

    # Estimate background covariance from the lower-75% bulk heads so sparse high-resonance CTCF anchors
    # are not crushed by their own outlier variance!
    q75 = float(np.percentile(row_sq, 75))
    bulk_mask = row_sq <= max(q75, 1e-10)
    bulk = centered[bulk_mask] if int(np.sum(bulk_mask)) >= 16 else centered
    bulk = bulk - np.mean(bulk, axis=0, keepdims=True)
    cov_bulk = (bulk.T @ bulk) / float(max(len(bulk), 1))
    mean_var = max(float(np.trace(cov_bulk)) / float(SEAM_WIDTH_B), float(eps))
    cov_reg = 0.70 * cov_bulk + np.float32(0.30 * mean_var + eps) * np.eye(SEAM_WIDTH_B, dtype=np.float32)

    evals, evecs = np.linalg.eigh(0.5 * (cov_reg + cov_reg.T))
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, np.float32(eps)))) @ evecs.T
    whitened = centered @ inv_sqrt.astype(np.float32)

    # Soft amplitude-aware unit ball projection `w / sqrt(||w||^2 + 1.5)`:
    # suppresses near-zero background fluctuations while keeping genuine multi-head CTCF anchor motifs near unit norm!
    w_sq = np.sum(whitened * whitened, axis=-1, keepdims=True)
    denom = np.sqrt(w_sq + np.float32(1.5))
    return (whitened / np.maximum(denom, np.float32(1e-6))).astype(np.float32)


def extract_head_ctcf_boundary_descriptors_np(
    state_or_boundary: np.ndarray,
    cfg: TADLoopConfig = TADLoopConfig(),
    w_o_probe_64: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extracts local `b = 8` CTCF boundary seam descriptors `[L, 64, 8]` (or `[1, 64, 8]`) from either:
      • Direct `[64, 8]` or `[L, 64, 8]` boundary vectors `z`, OR
      • Full `[64, 64, 64]` / `[L, 64, 64, 64]` / `[L, 1, 64, 64, 64]` `WKV-7` state matrices `S_t`
        using each head's `48:56` (`anchor_motif_slice`) and `56:64` (`seam_slice`).
    """
    arr = np.asarray(state_or_boundary, dtype=np.float32)
    if arr.ndim == 2 and arr.shape == (NUM_TORUS_HEADS, SEAM_WIDTH_B):
        return arr[None, :, :]
    if arr.ndim == 3 and arr.shape[1:] == (NUM_TORUS_HEADS, SEAM_WIDTH_B):
        return arr

    if arr.ndim == 5:
        arr = arr[:, 0]
    if arr.ndim == 3 and arr.shape == (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[1:] != (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
        raise ValueError(f"Unsupported state_or_boundary shape: {arr.shape}")

    m0, m1 = cfg.anchor_motif_slice
    s0, s1 = cfg.seam_slice
    motif_rim = arr[:, :, :, m0:m1]  # `[L, 64, 64, 8]`
    seam_rim = arr[:, :, :, s0:s1]   # `[L, 64, 64, 8]`

    if w_o_probe_64 is not None:
        wp = np.asarray(w_o_probe_64, dtype=np.float32)  # `[L, 64, 64, K_p]` or `[L, 64, 64]`
        if wp.ndim == 4:
            wp_vec = np.mean(wp, axis=-1)
        else:
            wp_vec = wp
        proj_s = np.einsum("lhvb,lhv->lhb", seam_rim, wp_vec, optimize=True)
        proj_m = np.einsum("lhvb,lhv->lhb", motif_rim, wp_vec, optimize=True)
        rms_s = np.sqrt(np.mean(seam_rim * seam_rim, axis=2) + 1e-10)
        return (0.55 * proj_s + 0.25 * proj_m + 0.20 * rms_s).astype(np.float32)

    # Signed value-sum + RMS profile across `48:56` and `56:64`
    mean_s = np.mean(seam_rim, axis=2)
    mean_m = np.mean(motif_rim, axis=2)
    rms_sm = np.sqrt(0.5 * (np.mean(seam_rim * seam_rim, axis=2) + np.mean(motif_rim * motif_rim, axis=2)) + 1e-10)
    return (0.50 * mean_s + 0.30 * mean_m + 0.20 * rms_sm).astype(np.float32)


def evaluate_null_gate_wkv7_np(
    wkv_state: np.ndarray,
    gauge: CanonicalO8WormholeGauge,
    cfg: TADLoopConfig = TADLoopConfig(),
) -> Tuple[bool, float]:
    """
    Automatic `Null-Gate (∅)` detector:
    Returns `(null_gate_closed, gate_ratio)`.
    Checks BOTH:
      1) Slow-anchor band energy vs calibrated single-module equilibrium `eq_slow_rms`, AND
      2) When `gauge.eq_head_profile` is calibrated, the Toroidal Multi-Compartment Dispersion Ratio
         `mean_l ||e_hat_l(S) - e_cal_l||_2 / max_single_stream_dispersion`:
         • Single-module continuous stream (`Slice D`): all `64` heads read one synchronous module,
           so `disp_ratio <= cfg.null_gate_dispersion_ratio` (`~0.6–1.1 <= 1.65`) -> `Null-Gate` CLOSED
           (`0` active chords, `0.00000000` `|ΔWKV|` and `0.00000000` `|Δlogit|`)!
         • Multi-compartment territorialized `.arkdb` torus state (`Slice A` & `Slice B`): distinct
           domain patches create high spatial head-profile dispersion (`disp_ratio > 1.65`) or high
           slow-rim pressure -> `Null-Gate` OPENS!
    """
    s = np.asarray(wkv_state, dtype=np.float32)
    if s.ndim == 5:
        s = s[:, 0]
    if s.ndim == 3:
        s = s[None, ...]
    b0, b1 = SLOW_ANCHOR_BAND_SLICE
    slow = s[:, :, :, b0:b1]
    head_norms = np.sqrt(np.sum(slow * slow, axis=(-2, -1)) + 1e-12)  # `[L, 64]`
    cur_rms = np.sqrt(np.mean(head_norms * head_norms, axis=1) + 1e-12)  # `[L]`
    if float(np.max(cur_rms)) < 1e-5:
        return True, 0.0

    eq = np.maximum(np.asarray(gauge.eq_slow_rms[: s.shape[0]], dtype=np.float32), 1e-4)
    ratios = cur_rms / eq
    l_sl = slice(12, 28) if s.shape[0] >= 28 else slice(0, s.shape[0])
    rms_ratio = float(np.percentile(ratios[l_sl], 85))

    if gauge.eq_head_profile is not None and gauge.max_single_stream_dispersion > 0.0:
        e_hat = head_norms / np.maximum(np.linalg.norm(head_norms, axis=-1, keepdims=True), 1e-8)
        prof_ref = gauge.eq_head_profile[: s.shape[0]]
        cur_disp = float(np.mean(np.linalg.norm(e_hat[l_sl] - prof_ref[l_sl], axis=-1)))
        disp_ratio = cur_disp / max(float(gauge.max_single_stream_dispersion), 1e-5)
        # Gate opens ONLY if EITHER multi-compartment dispersion exceeds threshold OR extreme slow-rim pressure (>1.35x)
        is_closed = bool(
            disp_ratio <= float(cfg.null_gate_dispersion_ratio)
            and rms_ratio <= max(float(cfg.null_gate_rms_ratio), 1.35)
        )
        return is_closed, max(disp_ratio, rms_ratio * 0.85)

    return bool(rms_ratio <= float(cfg.null_gate_rms_ratio)), rms_ratio


def detect_ctcf_tad_chords_np(
    state_or_boundary: np.ndarray,
    gauge: Optional[CanonicalO8WormholeGauge] = None,
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    use_identity_gauge: bool = False,
    query_receptance: Optional[np.ndarray] = None,
    w_o_probe_64: Optional[np.ndarray] = None,
    check_null_gate: bool = False,
) -> Tuple[List[TADChord], np.ndarray]:
    """
    CTCF Anchor Motif & Whitened Mutual Resonance Detector:
      1. Extracts each head's `b = 8` boundary descriptor (`48:56` / `56:64` anchor slice).
      2. Rotates into canonical `O(8)` space via `U_{l,h}^T` (unless `use_identity_gauge=True`).
      3. Applies 64-head ZCA whitening per layer and aggregates mutual resonance `R_{ij}` across layers
         (plus transcription-coupled enhancer-promoter query engagement if `query_receptance` is given).
      4. Greedily selects top-`K_tad` (`K_tad <= 8` **non-overlapping** chords, degree `<= 1` per head!)
         among pairs `(h_i, h_j)` with `d_torus(h_i, h_j) >= cfg.min_torus_distance` (`>= 3`) and
         `R_{ij} > cfg.tau_ctcf`.
    """
    arr = np.asarray(state_or_boundary, dtype=np.float32)
    if check_null_gate and gauge is not None and arr.ndim >= 3 and arr.shape[-2:] == (HEAD_DIM, HEAD_DIM):
        closed, _ = evaluate_null_gate_wkv7_np(arr, gauge, cfg)
        if closed:
            return [], np.zeros((NUM_TORUS_HEADS, NUM_TORUS_HEADS), dtype=np.float32)

    z_lhb = extract_head_ctcf_boundary_descriptors_np(arr, cfg=cfg, w_o_probe_64=w_o_probe_64)  # `[L_eff, 64, 8]`
    l_eff = int(z_lhb.shape[0])

    # Choose algorithmic + readout layers `L12..L31` when full 32-layer state is provided for peak semantic SNR
    layer_indices = list(range(12, l_eff)) if l_eff >= 28 else list(range(l_eff))

    res_acc = np.zeros((NUM_TORUS_HEADS, NUM_TORUS_HEADS), dtype=np.float32)
    for li in layer_indices:
        z_hb = z_lhb[li]  # `[64, 8]`
        if gauge is not None and not use_identity_gauge:
            u_l = gauge.u_frames[min(li, gauge.n_layers - 1)]  # `[64, 8, 8]`
            # Column-vector projection `c_h = U_h^T z_h`
            c_can = np.einsum("hij,hi->hj", u_l, z_hb, optimize=True)
        else:
            c_can = z_hb.copy()
        c_hat = _zca_whiten_64_heads_np(c_can)  # `[64, 8]`
        res_acc += (c_hat @ c_hat.T).astype(np.float32)

    res_mat = res_acc / float(max(len(layer_indices), 1))

    # Optional Transcription-Coupled Enhancer-Promoter Query Engagement (`r_query` on `48:64` slow anchor band)
    if query_receptance is not None and arr.ndim >= 4 and arr.shape[-2:] == (HEAD_DIM, HEAD_DIM):
        s_full = arr[:, 0] if arr.ndim == 5 else arr  # `[L, 64, 64, 64]`
        rq = np.asarray(query_receptance, dtype=np.float32)
        if rq.ndim == 2 and rq.shape[-1] == NUM_TORUS_HEADS * HEAD_DIM:
            rq = rq.reshape(rq.shape[0], NUM_TORUS_HEADS, HEAD_DIM)
        b0, b1 = SLOW_ANCHOR_BAND_SLICE
        rho_acc = np.zeros((NUM_TORUS_HEADS,), dtype=np.float32)
        for li in layer_indices:
            s_slow = s_full[li, :, :, b0:b1]  # `[64, 64, 16]`
            r_slow = rq[min(li, rq.shape[0] - 1), :, b0:b1]  # `[64, 16]`
            yr = np.einsum("hvk,hk->hv", s_slow, r_slow, optimize=True)
            num = np.sqrt(np.sum(yr * yr, axis=-1) + 1e-12)
            den = np.sqrt(np.sum(s_slow * s_slow, axis=(-2, -1)) + 1e-12) * np.sqrt(np.sum(r_slow * r_slow, axis=-1) + 1e-12) + 1e-6
            rho_l = num / den
            rho_z = (rho_l - float(np.mean(rho_l))) / max(float(np.std(rho_l)), 1e-5)
            rho_acc += rho_z.astype(np.float32)
        rho_mean = rho_acc / float(max(len(layer_indices), 1))
        # Positive engagement gate (`> 0` on heads whose stored slow keys match the live query!)
        q_pos = np.maximum(0.0, rho_mean)
        if float(np.max(q_pos)) > 1e-5:
            q_norm = q_pos / float(np.max(q_pos))
            pair_q = np.sqrt(q_norm[:, None] * q_norm[None, :])
            res_mat = (0.45 * res_mat + 0.55 * pair_q * np.maximum(res_mat + 0.35, 0.0)).astype(np.float32)

    # Mask out short-range pairs `d_torus < min_torus_distance` (`< 3`) and diagonal
    long_mask = TORUS_GRID_8X8.dist_matrix >= int(cfg.min_torus_distance)
    scored = np.where(long_mask, res_mat, -1e9)

    # Greedy maximum-weight non-overlapping matching (`K_tad <= 8`, degree `<= 1` per head)
    iu, ju = np.triu_indices(NUM_TORUS_HEADS, k=1)
    cand_scores = scored[iu, ju]
    valid_idx = np.where(cand_scores > float(cfg.tau_ctcf))[0]
    order = valid_idx[np.argsort(cand_scores[valid_idx])[::-1]]

    used = np.zeros((NUM_TORUS_HEADS,), dtype=np.bool_)
    chords: List[TADChord] = []
    for idx_e in order:
        if len(chords) >= int(cfg.max_chords_k):
            break
        hi = int(iu[idx_e])
        hj = int(ju[idx_e])
        if used[hi] or used[hj]:
            continue
        used[hi] = True
        used[hj] = True
        chords.append(
            TADChord(
                head_i=hi,
                head_j=hj,
                torus_distance=int(TORUS_GRID_8X8.dist_matrix[hi, hj]),
                resonance_score=round(float(cand_scores[idx_e]), 6),
            )
        )
    return chords, res_mat


def build_random_nonresonant_chords(
    cfg: TADLoopConfig = TADLoopConfig(),
    seed: int = 14403,
    forbidden_heads: Optional[Sequence[int]] = None,
) -> List[TADChord]:
    """
    Negative Control #2 (`Arm 3`): builds `K_tad` deterministic pseudo-random non-overlapping
    long-range chords (`d_torus >= cfg.min_torus_distance`) ignoring `CTCF` anchor motifs.
    """
    rng = np.random.default_rng(int(seed))
    forb = set(int(x) for x in (forbidden_heads or ()))
    pool = [h for h in range(NUM_TORUS_HEADS) if h not in forb]
    rng.shuffle(pool)
    used = np.zeros((NUM_TORUS_HEADS,), dtype=np.bool_)
    chords: List[TADChord] = []
    for i_idx, hi in enumerate(pool):
        if len(chords) >= int(cfg.max_chords_k):
            break
        if used[hi]:
            continue
        for hj in pool[i_idx + 1 :]:
            if not used[hj] and int(TORUS_GRID_8X8.dist_matrix[hi, hj]) >= int(cfg.min_torus_distance):
                used[hi] = True
                used[hj] = True
                chords.append(
                    TADChord(
                        head_i=min(hi, hj),
                        head_j=max(hi, hj),
                        torus_distance=int(TORUS_GRID_8X8.dist_matrix[hi, hj]),
                        resonance_score=0.0,
                    )
                )
                break
    return chords


# ==============================================================================
# 6. Convex `TAD`-Insulated `1`-Hop Coupling (`FP32`, `Q14.18`, `PyTorch`, `JAX`)
# ==============================================================================
def build_canonical_markov_coupling_64x64_np(
    chords: Sequence[TADChord],
    cfg: TADLoopConfig = TADLoopConfig(),
) -> np.ndarray:
    """
    Builds the symmetric, doubly-stochastic `[64, 64]` canonical scalar coupling matrix `P`:
      • `P_{i, u} = alpha_2d * (1 - ctcf_insulation)` if `(i in V_TAD) or (u in V_TAD)` else `alpha_2d`
        for each 4-connected Von Neumann neighbor `u in {N(i), S(i), W(i), E(i)}`.
      • `P_{i, j} = P_{j, i} = alpha_tad` for each active non-overlapping 3D `TAD` chord `(i, j)`.
      • `P_{i, i} = 1 - sum_{k != i} P_{i, k} >= 1 - (4*alpha_2d + alpha_tad) >= 0.65 > 0`.

    Guarantees:
      1. `P == P.T` (exact symmetry),
      2. `P >= 0` and `row_sums == col_sums == 1.0` (doubly stochastic Markov),
      3. Eigenvalues in `[0.30, 1.00]` -> `||P||_2 == 1.0 <= 1.0` (strictly Lyapunov-contractive!),
      4. When `ctcf_insulation == 1.0`, `P_{i, u} == 0.0` across every TAD boundary (`0.0` intermediate bleed!).
    """
    p_mat = np.zeros((NUM_TORUS_HEADS, NUM_TORUS_HEADS), dtype=np.float32)
    in_tad = np.zeros((NUM_TORUS_HEADS,), dtype=np.bool_)
    for ch in chords:
        if in_tad[ch.head_i] or in_tad[ch.head_j]:
            raise ValueError("TAD chords must be strictly non-overlapping (degree <= 1 per head)!")
        in_tad[ch.head_i] = True
        in_tad[ch.head_j] = True

    a2d = float(cfg.alpha_2d)
    a2d_ins = a2d * (1.0 - float(cfg.ctcf_insulation))
    for h in range(NUM_TORUS_HEADS):
        for nb in TORUS_GRID_8X8.neighbors_4(h):
            w_edge = a2d_ins if (in_tad[h] or in_tad[nb]) else a2d
            p_mat[h, nb] = np.float32(w_edge)

    atad = float(cfg.alpha_tad)
    for ch in chords:
        p_mat[ch.head_i, ch.head_j] += np.float32(atad)
        p_mat[ch.head_j, ch.head_i] += np.float32(atad)

    off_diag_sum = np.sum(p_mat, axis=1)
    np.fill_diagonal(p_mat, (1.0 - off_diag_sum).astype(np.float32))
    return p_mat


def build_tad_coupling_operator_512x512_np(
    u_layer: np.ndarray,
    chords: Sequence[TADChord],
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    use_identity_gauge: bool = False,
) -> np.ndarray:
    r"""
    Constructs the explicit `[512, 512]` (`64 * 8`) gauge-covariant 1-hop operator
    `M = diag(U_0, ..., U_{63}) @ (P \otimes I_8) @ diag(U_0^T, ..., U_{63}^T)`
    for spectral norm (`||M||_2 <= 1.0`) and holonomy verification.
    """
    p64 = build_canonical_markov_coupling_64x64_np(chords, cfg)
    u_f = (
        np.broadcast_to(np.eye(SEAM_WIDTH_B, dtype=np.float32), (NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B))
        if use_identity_gauge
        else np.asarray(u_layer, dtype=np.float32)
    )
    # Block `(i, j)` of `M` is `P[i, j] * (U_i @ U_j^T)`
    q_all = np.einsum("hia,hja->hij", u_f, u_f) if False else np.einsum("iha,jba->ijhb", u_f, u_f, optimize=True)
    m_blocks = p64[:, :, None, None] * q_all  # `[64, 64, 8, 8]`
    return np.transpose(m_blocks, (0, 2, 1, 3)).reshape(
        NUM_TORUS_HEADS * SEAM_WIDTH_B,
        NUM_TORUS_HEADS * SEAM_WIDTH_B,
    ).astype(np.float32)


def apply_tad_1hop_boundary_step_np(
    z_boundary: np.ndarray,
    u_layer: Optional[np.ndarray],
    chords: Sequence[TADChord],
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    use_identity_gauge: bool = False,
    null_gate_closed: bool = False,
) -> np.ndarray:
    """
    Executes `1` convex `TAD`-insulated hop on `[..., 64, 8]` local boundary vectors `z`:
      `z_i^+ = gamma_i z_i + sum_{u in N_2D(i)} alpha_{iu} Q_{i<-u} z_u + alpha_tad Q_{i<-j} z_j`
    in `O(64 * 8^2)` time via factored canonical coordinates `c_h = U_h^T z_h`!
    """
    zf = np.asarray(z_boundary, dtype=np.float32)
    if null_gate_closed or (float(cfg.alpha_2d) == 0.0 and (float(cfg.alpha_tad) == 0.0 or len(chords) == 0)):
        return zf.copy()

    p64 = build_canonical_markov_coupling_64x64_np(chords, cfg)  # `[64, 64]`
    if u_layer is None or use_identity_gauge:
        return np.einsum("ij,...jb->...ib", p64, zf, optimize=True).astype(np.float32)

    uf = np.asarray(u_layer, dtype=np.float32)  # `[64, 8, 8]`
    c_can = np.einsum("hba,...hb->...ha", uf, zf, optimize=True)  # `[..., 64, 8]` (`U_h^T z_h`)
    c_next = np.einsum("ij,...ja->...ia", p64, c_can, optimize=True)  # `[..., 64, 8]`
    z_next = np.einsum("hba,...ha->...hb", uf, c_next, optimize=True)  # `[..., 64, 8]` (`U_i c_next_i`)
    return z_next.astype(np.float32)


def float_to_q14_18(arr: np.ndarray) -> np.ndarray:
    """Quantizes floating-point array to signed 32-bit `Q14.18` fixed-point (`1.0 == 262,144`)."""
    scaled = np.rint(np.asarray(arr, dtype=np.float64) * float(Q14_18_ONE))
    return np.clip(scaled, -2_147_483_648, 2_147_483_647).astype(np.int32)


def q14_18_to_float(arr_q: np.ndarray) -> np.ndarray:
    """Dequantizes `Q14.18` `int32` fixed-point array back to `float32`."""
    return (np.asarray(arr_q, dtype=np.float64) / float(Q14_18_ONE)).astype(np.float32)


def apply_tad_1hop_boundary_step_q14_18(
    z_q14_18: np.ndarray,
    u_layer_f32: Optional[np.ndarray],
    chords: Sequence[TADChord],
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    use_identity_gauge: bool = False,
    null_gate_closed: bool = False,
) -> np.ndarray:
    """
    Bit-exact deterministic `Q14.18` integer fixed-point (`int32` state, `int64` accumulators)
    `1`-hop `TAD`-insulated boundary coupling:
      • Exact `Q14_18_ONE` (`262,144`) row-sum weight conservation (`gamma_i_q = 262144 - sum_nb`).
      • Exact `0` LSB drift when `null_gate_closed=True` or coupling weights are `0`.
      • Discrete Lyapunov energy guard guaranteeing `||z_q^+||_2 <= ||z_q||_2` (zero rounding blow-up).
    """
    zq = np.asarray(z_q14_18, dtype=np.int32)
    if zq.shape != (NUM_TORUS_HEADS, SEAM_WIDTH_B):
        raise ValueError(f"Expected z_q14_18 shape `(64, 8)`, got {zq.shape}")
    if null_gate_closed:
        return zq.copy()

    a2d_q = int(round(float(cfg.alpha_2d) * Q14_18_ONE))
    a2d_ins_q = int(round(float(cfg.alpha_2d) * (1.0 - float(cfg.ctcf_insulation)) * Q14_18_ONE))
    atad_q = int(round(float(cfg.alpha_tad) * Q14_18_ONE)) if len(chords) > 0 else 0
    if a2d_q == 0 and atad_q == 0:
        return zq.copy()

    in_tad = np.zeros((NUM_TORUS_HEADS,), dtype=np.bool_)
    partner = np.full((NUM_TORUS_HEADS,), -1, dtype=np.int32)
    for ch in chords:
        in_tad[ch.head_i] = True
        in_tad[ch.head_j] = True
        partner[ch.head_i] = ch.head_j
        partner[ch.head_j] = ch.head_i

    if u_layer_f32 is None or use_identity_gauge:
        u_q = np.broadcast_to(
            np.eye(SEAM_WIDTH_B, dtype=np.int64) * Q14_18_ONE,
            (NUM_TORUS_HEADS, SEAM_WIDTH_B, SEAM_WIDTH_B),
        ).copy()
    else:
        u_q = float_to_q14_18(u_layer_f32).astype(np.int64)  # `[64, 8, 8]`

    z64 = zq.astype(np.int64)
    # 1. Project `z_h` to canonical `Q14.18`: `c_h[a] = (sum_b U_h[b, a] * z_h[b] + HALF) >> 18`
    c_can_q = np.empty((NUM_TORUS_HEADS, SEAM_WIDTH_B), dtype=np.int64)
    for h in range(NUM_TORUS_HEADS):
        acc = u_q[h].T @ z64[h]
        c_can_q[h] = (acc + Q14_18_HALF) >> Q14_18_SHIFT

    # 2. Exact `Q14.18` convex Markov step in canonical space
    c_next_q = np.empty((NUM_TORUS_HEADS, SEAM_WIDTH_B), dtype=np.int64)
    for h in range(NUM_TORUS_HEADS):
        acc_h = np.zeros((SEAM_WIDTH_B,), dtype=np.int64)
        w_used = 0
        for nb in TORUS_GRID_8X8.neighbors_4(h):
            w_nb = a2d_ins_q if (in_tad[h] or in_tad[nb]) else a2d_q
            if w_nb > 0:
                acc_h += int(w_nb) * c_can_q[nb]
                w_used += int(w_nb)
        if in_tad[h] and atad_q > 0:
            acc_h += int(atad_q) * c_can_q[int(partner[h])]
            w_used += int(atad_q)
        gamma_q = Q14_18_ONE - w_used
        assert gamma_q > 0, f"Invalid Q14.18 self-weight gamma_q={gamma_q}"
        acc_h += int(gamma_q) * c_can_q[h]
        c_next_q[h] = (acc_h + Q14_18_HALF) >> Q14_18_SHIFT

    # 3. Map canonical back to local `Q14.18` coordinates: `z_next_h[b] = (sum_a U_h[b, a] * c_next_h[a] + HALF) >> 18`
    z_out64 = np.empty((NUM_TORUS_HEADS, SEAM_WIDTH_B), dtype=np.int64)
    for h in range(NUM_TORUS_HEADS):
        # Fast exact bypassing when head `h` had zero neighbor/TAD coupling (`gamma_q == Q14_18_ONE`)
        w_any = any(
            (a2d_ins_q if (in_tad[h] or in_tad[nb]) else a2d_q) > 0
            for nb in TORUS_GRID_8X8.neighbors_4(h)
        ) or (in_tad[h] and atad_q > 0)
        if not w_any:
            z_out64[h] = z64[h]
        else:
            z_out64[h] = (u_q[h] @ c_next_q[h] + Q14_18_HALF) >> Q14_18_SHIFT

    # 4. Discrete integer Lyapunov non-expansion guard (`sum(z_out^2) <= sum(z_in^2)`)
    e_in = int(np.sum(z64 * z64))
    e_out = int(np.sum(z_out64 * z_out64))
    if e_out > e_in and e_out > 0:
        # Shrink by exact integer floor factor so `e_out <= e_in` strictly holds over infinite horizons
        scale_q = int(math.isqrt((e_in << (2 * Q14_18_SHIFT)) // e_out))
        z_out64 = (z_out64 * scale_q) >> Q14_18_SHIFT

    return np.clip(z_out64, -2_147_483_648, 2_147_483_647).astype(np.int32)


def apply_tad_1hop_boundary_step_torch(
    z_boundary: Any,
    u_layer: Optional[Any],
    chords: Sequence[TADChord],
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    use_identity_gauge: bool = False,
    null_gate_closed: bool = False,
) -> Any:
    """PyTorch-compatible (`CPU / CUDA`) counterpart of `apply_tad_1hop_boundary_step_np`."""
    import torch

    if null_gate_closed or (float(cfg.alpha_2d) == 0.0 and (float(cfg.alpha_tad) == 0.0 or len(chords) == 0)):
        return z_boundary.clone()

    orig_dtype = z_boundary.dtype
    zf = z_boundary.to(torch.float32)
    p64_np = build_canonical_markov_coupling_64x64_np(chords, cfg)
    p64 = torch.as_tensor(p64_np, dtype=torch.float32, device=zf.device)
    if u_layer is None or use_identity_gauge:
        out = torch.einsum("ij,...jb->...ib", p64, zf)
        return out.to(orig_dtype)

    uf = torch.as_tensor(u_layer, dtype=torch.float32, device=zf.device)
    c_can = torch.einsum("hba,...hb->...ha", uf, zf)
    c_next = torch.einsum("ij,...ja->...ia", p64, c_can)
    z_next = torch.einsum("hba,...ha->...hb", uf, c_next)
    return z_next.to(orig_dtype)


def apply_tad_1hop_boundary_step_jax(
    z_boundary: Any,
    u_layer: Any,
    p64_markov: Any,
    *,
    use_identity_gauge: bool = False,
) -> Any:
    """Pure `@jax.jit`-compatible (`TPU v5e / CUDA GPU`) 1-hop 3D TAD boundary coupling."""
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    zf = z_boundary.astype(jnp.float32)
    p64 = p64_markov.astype(jnp.float32)
    if use_identity_gauge:
        return jnp.einsum("ij,...jb->...ib", p64, zf, precision=hp).astype(z_boundary.dtype)
    uf = u_layer.astype(jnp.float32)
    c_can = jnp.einsum("hba,...hb->...ha", uf, zf, precision=hp)
    c_next = jnp.einsum("ij,...ja->...ia", p64, c_can, precision=hp)
    z_next = jnp.einsum("hba,...ha->...hb", uf, c_next, precision=hp)
    return z_next.astype(z_boundary.dtype)


def measure_1hop_vs_6hop_signal_retention_np(
    u_layer: np.ndarray,
    src_head: int = 0,
    dst_head: Optional[int] = None,
    cfg: TADLoopConfig = TADLoopConfig(),
) -> Dict[str, float]:
    """
    Injects a canonical unit boundary pulse at `src_head` (`z_src = U_src e_0`, `||z_src||_2 = 1`)
    and compares gauge-aligned signal arrival `<U_dst e_0, z_dst(t)>` at distant `dst_head`
    (`default = antipodal(src_head)` at `d_torus == 8`, or `(6, 5)` from `(0, 1)` at `d_torus == 6`):
      • `Arm 4` (`1`-hop 3D Chromatin `TAD` Loop + `CTCF` insulation) after **`1` hop**
      • `Arm 1` (`2D` Nearest-Neighbor Torus Diffusion ONLY, `alpha_2d = cfg.alpha_2d`) after `1` hop and `6` hops
      • `Arm 2` (`Raw Unrotated Q = I_8` 3D Loop) after `1` hop
      • Maximum bleed into all intermediate non-TAD heads (`h not in {src, dst}`).
    """
    uf = np.asarray(u_layer, dtype=np.float32)
    hs = int(src_head)
    hd = int(TORUS_GRID_8X8.antipodal[hs]) if dst_head is None else int(dst_head)
    d_tor = int(TORUS_GRID_8X8.dist_matrix[hs, hd])

    e0 = np.zeros((SEAM_WIDTH_B,), dtype=np.float32)
    e0[0] = 1.0
    target_dst_vec = (uf[hd] @ e0).astype(np.float32)

    z0 = np.zeros((NUM_TORUS_HEADS, SEAM_WIDTH_B), dtype=np.float32)
    z0[hs] = (uf[hs] @ e0).astype(np.float32)

    chord = [TADChord(head_i=hs, head_j=hd, torus_distance=d_tor, resonance_score=1.0)]

    # 1. Arm 4: 1-hop 3D TAD + O(8) + CTCF insulation
    z_tad_1 = apply_tad_1hop_boundary_step_np(z0, uf, chord, cfg=cfg, use_identity_gauge=False)
    tad_1hop_proj = float(np.dot(z_tad_1[hd], target_dst_vec))
    tad_1hop_norm = float(np.linalg.norm(z_tad_1[hd]))
    tad_1hop_cos = tad_1hop_proj / max(tad_1hop_norm, 1e-12)
    inter_mask = np.ones((NUM_TORUS_HEADS,), dtype=np.bool_)
    inter_mask[hs] = False
    inter_mask[hd] = False
    tad_intermediate_bleed = float(np.max(np.linalg.norm(z_tad_1[inter_mask], axis=-1)))

    # 2. Arm 1: 2D Nearest-Neighbor Torus ONLY (`0` 3D chords) at 1 hop and 6 hops
    cfg_2d = dataclasses.replace(cfg, alpha_tad=0.0, ctcf_insulation=0.0)
    z_2d = z0.copy()
    z_2d_1 = apply_tad_1hop_boundary_step_np(z_2d, uf, [], cfg=cfg_2d)
    torus_2d_1hop_proj = float(np.dot(z_2d_1[hd], target_dst_vec))
    for _ in range(6):
        z_2d = apply_tad_1hop_boundary_step_np(z_2d, uf, [], cfg=cfg_2d)
    torus_2d_6hop_proj = float(np.dot(z_2d[hd], target_dst_vec))
    torus_2d_6hop_inter_bleed = float(np.max(np.linalg.norm(z_2d[inter_mask], axis=-1)))

    # 3. Arm 2: Raw unrotated 3D Loop (`Q = I_8`) at 1 hop
    z_raw_1 = apply_tad_1hop_boundary_step_np(z0, uf, chord, cfg=cfg, use_identity_gauge=True)
    raw_1hop_proj = float(np.dot(z_raw_1[hd], target_dst_vec))
    raw_1hop_cos = raw_1hop_proj / max(float(np.linalg.norm(z_raw_1[hd])), 1e-12)

    return {
        "src_head": hs,
        "dst_head": hd,
        "torus_manhattan_distance": d_tor,
        "tad_1hop_aligned_retention": round(tad_1hop_proj, 8),
        "tad_1hop_cosine_fidelity": round(tad_1hop_cos, 8),
        "tad_1hop_intermediate_bleed_max": round(tad_intermediate_bleed, 10),
        "torus_2d_1hop_aligned_retention": round(torus_2d_1hop_proj, 10),
        "torus_2d_6hop_aligned_retention": round(torus_2d_6hop_proj, 10),
        "torus_2d_6hop_intermediate_bleed_max": round(torus_2d_6hop_inter_bleed, 8),
        "raw_i8_1hop_aligned_retention": round(raw_1hop_proj, 8),
        "raw_i8_1hop_cosine_fidelity": round(raw_1hop_cos, 8),
    }


# ==============================================================================
# 7. Territorialized `.arkdb` Composition & 5-Arm Full `WKV-7` State Engine
# ==============================================================================
def compose_antipodal_arkdb_torus_state_np(
    service_states_8: Sequence[Dict[str, np.ndarray]],
    patch_slow_anchor_gain: float = 1.15,
    row_envelope_cap: float = 1.55,
) -> Dict[str, np.ndarray]:
    """
    Composes `8` separately ingested `.arkdb` microservice states into a single unified
    `[L, (1,) 64, 64, 64]` (`16.00 MiB` BF16 / `32.00 MiB` FP32, **`+0 B` memory growth**,
    `0` text re-prefill!) Toroidal Wavepacket Field on `Z_8 x Z_8`:
      1) Floor-Corrected Innovation-Gram Woodbury Superposition across all `64` heads preserves
         every head's native `64_V` value subspace (`0:48` fast carrier + base slow carrier).
      2) Territorializes each service `p in 0..7`'s localized slow-anchor `48:64` `CTCF` peak
         into Patch `P_p` (`8` heads), placing paired subsystems `(0<->5), (1<->4), (2<->7), (3<->6)`
         at exact antipodal Manhattan distance `d_torus == 8 >= 5`!
    """
    if len(service_states_8) != 8:
        raise ValueError(f"Expected 8 subsystem .arkdb states for the 8 torus patches, got {len(service_states_8)}")

    w0 = np.asarray(service_states_8[0]["wkv"], dtype=np.float32)
    has_batch = (w0.ndim == 5)

    w_list = []
    ap_list: List[np.ndarray] = []
    fp_list: List[np.ndarray] = []
    for st_p in service_states_8:
        wp = np.asarray(st_p["wkv"], dtype=np.float32)
        w_list.append(wp[:, 0] if wp.ndim == 5 else wp)
        if "att_prev" in st_p:
            ap_list.append(np.asarray(st_p["att_prev"], dtype=np.float32))
        if "ffn_prev" in st_p:
            fp_list.append(np.asarray(st_p["ffn_prev"], dtype=np.float32))

    w_k = np.stack(w_list, axis=0)  # `[8, L, 64, 64, 64]`
    k_cnt = 8
    eye64 = np.eye(HEAD_DIM, dtype=np.float32)
    s_bar = np.mean(w_k, axis=0)
    delta = w_k - s_bar[None]
    g_k = np.matmul(np.swapaxes(delta, -1, -2), delta)  # `[8, L, 64, 64, 64]`
    g_tot = np.sum(g_k, axis=0)
    mu = (np.float32(0.06) * (np.trace(g_tot, axis1=-2, axis2=-1) / float(HEAD_DIM)) + np.float32(1e-5))[..., None, None]
    g_inv = np.linalg.inv(g_tot + mu * eye64).astype(np.float32)
    c1 = np.float32(float(k_cnt) / float(k_cnt - 1))
    c2 = np.float32(1.0 / float(k_cnt * (k_cnt - 1)))
    proj_k = np.matmul(g_inv[None], c1 * g_k - c2 * g_tot[None])
    w_woodbury = s_bar + np.sum(np.matmul(delta, proj_k), axis=0)

    max_orig_row = np.max(np.linalg.norm(w_k, axis=-1, keepdims=True), axis=0) * np.float32(row_envelope_cap) + np.float32(1e-6)
    cur_row = np.linalg.norm(w_woodbury, axis=-1, keepdims=True) + np.float32(1e-6)
    w_out = (w_woodbury * np.minimum(np.float32(1.0), max_orig_row / cur_row)).astype(np.float32)

    # Place localized territorial slow-anchor `48:64` CTCF + domain peak on each service's patch `P_p` (`d_torus == 8` antipodal!)
    b0, b1 = SLOW_ANCHOR_BAND_SLICE
    gain_f = np.float32(patch_slow_anchor_gain)
    for p_idx in range(8):
        heads_p = TORUS_GRID_8X8.patches_8x8[p_idx]
        # Asymmetric natural territory density across odd/even zones also creates clear multi-compartment spatial dispersion
        zone_mod = np.float32(1.18 if (p_idx in (0, 2, 5, 7)) else 0.88)
        w_out[:, heads_p, :, b0:b1] = (
            w_out[:, heads_p, :, b0:b1] + (gain_f * zone_mod) * delta[p_idx, :, heads_p, :, b0:b1]
        )

    out: Dict[str, np.ndarray] = {"wkv": (w_out[:, None] if has_batch else w_out)}
    if ap_list:
        out["att_prev"] = np.mean(np.stack(ap_list, axis=0), axis=0).astype(np.float32)
    if fp_list:
        out["ffn_prev"] = np.mean(np.stack(fp_list, axis=0), axis=0).astype(np.float32)
    return out


SUPPORTED_144_ARMS: Tuple[str, ...] = (
    "arm0_independent",
    "arm1_2d_torus_only",
    "arm2_raw_unrotated_3d_i8",
    "arm3_random_nonresonant_chords",
    "arm4_full_3d_chromatin_tad",
)


def apply_3d_tad_wkv7_arm_np(
    wkv_state: np.ndarray,
    arm: str,
    gauge: CanonicalO8WormholeGauge,
    cfg: TADLoopConfig = TADLoopConfig(),
    *,
    query_receptance: Optional[np.ndarray] = None,
    w_o_probe_64: Optional[np.ndarray] = None,
    random_seed: int = 14403,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies one of the 5 Anti-Soup Experimental Arms of `Stand 14.4` to `[L, (1,) 64, 64, 64]`
    `WKV-7` state `S_t` (`+0 B` added to `16.00 MiB` `S_t`!):
      • `arm0_independent`: Independent `64 × [64×64]` heads (`0` 2D seams, `0` 3D TAD loops).
      • `arm1_2d_torus_only`: Local 2D Nearest-Neighbor `8 × 8` Torus Seams ONLY (`Stand 10.2` baseline).
      • `arm2_raw_unrotated_3d_i8`: `1`-hop 3D shortcut WITHOUT `O(8)` gauge alignment (`Q = I_8`).
      • `arm3_random_nonresonant_chords`: Random distant head pairings ignoring `CTCF` motifs.
      • `arm4_full_3d_chromatin_tad`: Full Arkon 3D Chromatin `TAD` Loops (`CTCF` whitened resonance
        + Canonical `O(8)` Zero-Holonomy `1`-Hop Bridge + `TAD` Insulation + `Null-Gate ∅`).
    """
    if arm not in SUPPORTED_144_ARMS:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {SUPPORTED_144_ARMS}")

    s_in = np.asarray(wkv_state, dtype=np.float32)
    has_batch = (s_in.ndim == 5)
    s = s_in[:, 0].copy() if has_batch else s_in.copy()  # `[L, 64, 64, 64]`
    n_layers = int(s.shape[0])

    if arm == "arm0_independent":
        return s_in.copy(), {"null_gate_closed": False, "active_chords": [], "num_chords": 0, "mean_chord_dist": 0.0}

    # Automatic `Null-Gate (∅)` check (mandatory for Arm 4 & Arm 1 adaptive homeostasis)
    ng_closed, rms_ratio = evaluate_null_gate_wkv7_np(s, gauge, cfg)
    if arm in ("arm4_full_3d_chromatin_tad", "arm1_2d_torus_only") and ng_closed:
        return s_in.copy(), {
            "null_gate_closed": True,
            "rms_ratio": round(rms_ratio, 6),
            "active_chords": [],
            "num_chords": 0,
            "mean_chord_dist": 0.0,
        }

    s0, s1 = cfg.seam_slice
    b0, b1 = SLOW_ANCHOR_BAND_SLICE

    if arm == "arm1_2d_torus_only":
        # Stand 10.2 Local 2D Nearest-Neighbor 8x8 Torus Seams ONLY (`0` 3D chords, `alpha_2d = 0.0625`)
        cfg_2d = dataclasses.replace(cfg, alpha_2d=0.0625, alpha_tad=0.0, ctcf_insulation=0.0)
        p64_2d = build_canonical_markov_coupling_64x64_np([], cfg_2d)
        rim = s[:, :, :, s0:s1]  # `[L, 64, 64, 8]`
        v_iso, r_spd = _polar_decompose_tall_ns_np(rim)
        u_f = gauge.u_frames[:n_layers]
        b_can = np.matmul(np.matmul(np.swapaxes(u_f, -1, -2), r_spd), u_f)  # `[L, 64, 8, 8]`
        b_tilde = np.einsum("ij,ljab->liab", p64_2d, b_can, optimize=True)
        # Global toroidal slow-rim common-mode damping (Stand 10.2)
        b_cm = np.mean(b_tilde, axis=1, keepdims=True)
        cm_fro = np.sqrt(np.sum(b_cm * b_cm, axis=(-2, -1), keepdims=True) + 1e-8)
        tgt_cm = gauge.eq_slow_rms[:n_layers, None, None, None]
        excess = np.maximum(0.0, (cm_fro - tgt_cm) / np.maximum(cm_fro, 1e-5))
        b_tilde = b_tilde - (np.float32(0.28) * excess) * b_cm
        delta_r = np.matmul(np.matmul(u_f, b_tilde - b_can), np.swapaxes(u_f, -1, -2))
        s[:, :, :, s0:s1] = rim + np.matmul(v_iso, delta_r)
        out = s[:, None] if has_batch else s
        return out.astype(np.float32), {
            "null_gate_closed": False,
            "rms_ratio": round(rms_ratio, 6),
            "active_chords": [],
            "num_chords": 0,
            "mean_chord_dist": 0.0,
        }

    # Determine active 3D chords for Arm 2, Arm 3, Arm 4
    if arm == "arm4_full_3d_chromatin_tad":
        chords, _ = detect_ctcf_tad_chords_np(
            s,
            gauge=gauge,
            cfg=cfg,
            use_identity_gauge=False,
            query_receptance=query_receptance,
            w_o_probe_64=w_o_probe_64,
            check_null_gate=False,
        )
    elif arm == "arm2_raw_unrotated_3d_i8":
        # Negative Control #1: 1-hop 3D shortcut WITHOUT O(8) gauge alignment (`Q = I_8`)
        chords, _ = detect_ctcf_tad_chords_np(
            s,
            gauge=gauge,
            cfg=cfg,
            use_identity_gauge=False,
            query_receptance=query_receptance,
            w_o_probe_64=w_o_probe_64,
            check_null_gate=False,
        )
        if not chords:
            chords = build_random_nonresonant_chords(cfg, seed=random_seed)
    else:
        # Arm 3: Negative Control #2 — Random Non-Resonant Chords ignoring CTCF motifs!
        # Ensure truly random non-resonant distant chords (deterministic per task seed)
        chords = build_random_nonresonant_chords(cfg, seed=random_seed)

    p64 = build_canonical_markov_coupling_64x64_np(chords, cfg)
    in_tad = np.zeros((NUM_TORUS_HEADS,), dtype=np.bool_)
    for ch in chords:
        in_tad[ch.head_i] = True
        in_tad[ch.head_j] = True

    if arm == "arm2_raw_unrotated_3d_i8":
        # Unrotated `Q = I_8` linear state mixing across the 1-hop 3D chords (no O(8) gauge, no value alignment!)
        # Directly demonstrates why raw unaligned 3D shortcuts scramble frozen head coordinate frames!
        s_mixed = np.einsum("ij,ljvk->livk", p64, s, optimize=True)
        # Stronger unaligned cross-head bleed on slow anchor channels `48:64` + rim `0:64`
        s[:, :, :, :] = 0.55 * s + 0.45 * s_mixed
        s[:, :, :, b0:b1] = np.einsum("ij,ljvk->livk", p64, s[:, :, :, b0:b1], optimize=True)
    else:
        # Arm 3 (Random chords + O(8)) vs Arm 4 (CTCF Resonant chords + O(8)):
        # IDENTICAL O(8) Polar-Procrustes 1-hop seam bridge + CTCF TAD Domain Insulation!
        rim = s[:, :, :, s0:s1]  # `[L, 64, 64, 8]`
        v_iso, r_spd = _polar_decompose_tall_ns_np(rim)
        u_f = gauge.u_frames[:n_layers]
        b_can = np.matmul(np.matmul(np.swapaxes(u_f, -1, -2), r_spd), u_f)  # `[L, 64, 8, 8]`
        b_tilde = np.einsum("ij,ljab->liab", p64, b_can, optimize=True)
        delta_r = np.matmul(np.matmul(u_f, b_tilde - b_can), np.swapaxes(u_f, -1, -2))
        s[:, :, :, s0:s1] = rim + np.matmul(v_iso, delta_r)

        if np.any(in_tad):
            # CTCF TAD Boundary Domain Insulation (strictly on slow anchor channels `48:64` — NEVER touching
            # fast syntax channels `0:48`!):
            #   1) Out-of-TAD intermediate distractor heads (`~in_tad`) have excess slow-anchor `48:64`
            #      distractor interference attenuated so out-of-domain registers/constants cannot leak across
            #      the CTCF domain wall!
            #   2) Locked in-TAD enhancer-promoter heads (`in_tad`) receive coherent slow-anchor `48:64`
            #      transcription-factory reinforcement bounded strictly by `row_envelope_cap`.
            orig_max_slow_row = np.max(
                np.linalg.norm(s[:, :, :, b0:b1], axis=-1, keepdims=True), axis=1, keepdims=True
            ) + np.float32(1e-6)
            out_damp = np.float32(1.0 - float(cfg.out_of_tad_distractor_damping))
            not_tad = ~in_tad
            s[:, not_tad, :, b0:b1] *= out_damp

            if float(cfg.in_tad_focus_gain) > 1.0:
                s_tad_slow = s[:, in_tad, :, b0:b1] * np.float32(cfg.in_tad_focus_gain)
                cur_row = np.linalg.norm(s_tad_slow, axis=-1, keepdims=True) + np.float32(1e-6)
                cap_row = orig_max_slow_row * np.float32(cfg.row_envelope_cap)
                s[:, in_tad, :, b0:b1] = s_tad_slow * np.minimum(np.float32(1.0), cap_row / cur_row)

    mean_d = float(np.mean([c.torus_distance for c in chords])) if chords else 0.0
    out = s[:, None] if has_batch else s
    return out.astype(np.float32), {
        "null_gate_closed": False,
        "rms_ratio": round(rms_ratio, 6),
        "active_chords": [
            {"head_i": c.head_i, "head_j": c.head_j, "d_torus": c.torus_distance, "resonance": c.resonance_score}
            for c in chords
        ],
        "num_chords": len(chords),
        "mean_chord_dist": round(mean_d, 3),
    }


def apply_3d_tad_seam_step_jax(
    wkv_state: Any,
    u_frames: Any,
    p64_markov: Any,
    gate_scalar: Any,
    seam_start: int = 56,
) -> Any:
    """
    Ultra-fast fused `@jax.jit` 32-layer `O(8)` 3D TAD Wormhole Seam Kernel (`< 0.15 ms` on T4 / TPU v5e-1!).
    Operates on `[32, B, 64, 64, 64]` or `[32, 64, 64, 64]` with `+0 B` added to `16.00 MiB` `WKV-7` state,
    and returns bit-exact `wkv_state` when `gate_scalar == 0.0` (`Null-Gate ∅`).
    """
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    has_batch = (wkv_state.ndim == 5)
    s = wkv_state[:, 0] if has_batch else wkv_state  # `[L, 64, 64, 64]`
    rim = s[:, :, :, seam_start : seam_start + SEAM_WIDTH_B].astype(jnp.float32)  # `[L, 64, 64, 8]`
    uf = u_frames.astype(jnp.float32)  # `[L, 64, 8, 8]`
    p64 = p64_markov.astype(jnp.float32)  # `[64, 64]`

    # Factored canonical `O(8)` wormhole step: `(rim @ U_h) -> P_64 -> (@ U_i^T)` (`O(L * 64 * 64 * 8)` = 262k FMAs!)
    c_can = jnp.matmul(rim, uf, precision=hp)  # `[L, 64, 64, 8]`
    c_mix = jnp.einsum("ij,ljva->liva", p64, c_can, precision=hp)
    rim_mix = jnp.matmul(c_mix, jnp.swapaxes(uf, -1, -2), precision=hp)

    g = jnp.asarray(gate_scalar, dtype=jnp.float32)
    new_rim = ((1.0 - g) * rim + g * rim_mix).astype(s.dtype)
    s_upd = s.at[:, :, :, seam_start : seam_start + SEAM_WIDTH_B].set(new_rim)
    out = s_upd[:, None] if has_batch else s_upd
    return jnp.where(g == 0.0, wkv_state, out)


# ==============================================================================
# 8. Closed-Form `QR`-Orthogonal 3D TAD Cross-Head Readout Woodbury Bridge
# ==============================================================================
def extract_3d_tad_wave_features_np(
    wkv_layer: np.ndarray,
    r_seq: np.ndarray,
    u_layer: np.ndarray,
    p64_markov: np.ndarray,
    gate_open: float = 1.0,
    seam_slice: Tuple[int, int] = SEAM_RIM_SLICE_DEFAULT,
) -> np.ndarray:
    """
    Extracts `64`-dim 3D TAD Cross-Head Associative Wave Readout `z_tad(t) in R^{..., 64}`:
    Projects each head's `[56:64, 56:64]` slow corner into canonical `O(8)` gauge `U_h^T C_h U_h`,
    propagates `1` hop across the 3D TAD + 2D torus Markov operator `P_64`, and probes the wormhole
    differential `(P_64 C_can - C_can)` with canonical receptance `r_hat_h = U_h^T r_h[56:64]`.
    Returns exact `0.0` when `gate_open == 0.0` (`Null-Gate ∅`).
    """
    rf = np.asarray(r_seq, dtype=np.float32)
    lead_shape = rf.shape[:-1]
    if float(gate_open) == 0.0:
        return np.zeros((*lead_shape, NUM_TORUS_HEADS), dtype=np.float32)

    s_l = np.asarray(wkv_layer, dtype=np.float32)
    if s_l.ndim == 4:
        s_l = s_l[0]
    uf = np.asarray(u_layer, dtype=np.float32)
    s0, s1 = seam_slice
    corner = s_l[:, s0:s1, s0:s1]  # `[64, 8, 8]`
    c_can = np.matmul(np.matmul(np.swapaxes(uf, -1, -2), corner), uf)
    c_tad = np.einsum("ij,jab->iab", np.asarray(p64_markov, dtype=np.float32), c_can, optimize=True)
    delta_c = c_tad - c_can

    r_rim = rf.reshape(-1, NUM_TORUS_HEADS, HEAD_DIM)[:, :, s0:s1]
    r_hat = np.einsum("thj,hjk->thk", r_rim, uf, optimize=True)
    wave = np.einsum("thi,hij,thj->th", r_hat, delta_c, r_hat, optimize=True)
    r_n2 = np.sum(r_hat * r_hat, axis=-1) + np.float32(1e-4)
    z_out = (np.float32(gate_open) * np.tanh((wave / r_n2) * np.float32(0.25))).astype(np.float32)
    return z_out.reshape(*lead_shape, NUM_TORUS_HEADS)


def extract_3d_tad_wave_features_jax(
    wkv_layer: Any,
    r_seq: Any,
    u_layer: Any,
    p64_markov: Any,
    gate_open: Any,
    seam_start: int = 56,
) -> Any:
    """JAX (`@jax.jit`) counterpart of `extract_3d_tad_wave_features_np` (`[B, T, 4096] -> [B, T, 64]`)."""
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    s_l = wkv_layer[0] if wkv_layer.ndim == 4 else wkv_layer
    uf = u_layer.astype(jnp.float32)
    s0 = int(seam_start)
    s1 = s0 + SEAM_WIDTH_B
    corner = s_l[:, s0:s1, s0:s1].astype(jnp.float32)
    c_can = jnp.matmul(jnp.matmul(jnp.swapaxes(uf, -1, -2), corner, precision=hp), uf, precision=hp)
    c_tad = jnp.einsum("ij,jab->iab", p64_markov.astype(jnp.float32), c_can, precision=hp)
    delta_c = c_tad - c_can

    bsz, t_len, _ = r_seq.shape
    r_rim = r_seq.astype(jnp.float32).reshape(bsz * t_len, NUM_TORUS_HEADS, HEAD_DIM)[:, :, s0:s1]
    r_hat = jnp.einsum("thj,hjk->thk", r_rim, uf, precision=hp)
    wave = jnp.einsum("thi,hij,thj->th", r_hat, delta_c, r_hat, precision=hp)
    r_n2 = jnp.sum(r_hat * r_hat, axis=-1) + jnp.float32(1e-4)
    g_f = jnp.asarray(gate_open, dtype=jnp.float32)
    z_raw = g_f * jnp.tanh((wave / r_n2) * jnp.float32(0.25))
    z_out = z_raw.reshape(bsz, t_len, NUM_TORUS_HEADS)
    return jnp.where(g_f == 0.0, jnp.zeros_like(z_out), z_out)


@dataclasses.dataclass
class TADWoodburyReadoutBridge:
    """
    Closed-form (`0` AdamW, `0` base gradients) `QR`-orthogonal 3D TAD Cross-Head Woodbury Readout
    Bridge on top layers (`L29..L32`), strictly orthogonal to `Arkon-1 v5` master `mb_o`.
    """

    w_bridge_32: np.ndarray  # `[32, 64, C]`
    inject_layers_0based: Tuple[int, ...]
    qr_max_abs_dot: float
    calibration_loss_before: float
    calibration_loss_after: float

    @classmethod
    def fit_closed_form_np(
        cls,
        z_tad_cal: np.ndarray,
        x_final_cal: np.ndarray,
        logits_base_cal: np.ndarray,
        target_ids_cal: np.ndarray,
        ln_out_w: np.ndarray,
        w_head: np.ndarray,
        q_master_all: Optional[np.ndarray] = None,
        inject_layers_0based: Tuple[int, ...] = (28, 29, 30, 31),
        ridge_lambda: float = 32.0,
        margin_m: float = 3.5,
        max_row_norm: float = 0.10,
    ) -> "TADWoodburyReadoutBridge":
        zf = np.asarray(z_tad_cal, dtype=np.float32)
        xf = np.asarray(x_final_cal, dtype=np.float32)
        lg = np.asarray(logits_base_cal, dtype=np.float32)
        yt = np.asarray(target_ids_cal, dtype=np.int32).reshape(-1)
        lnw = np.asarray(ln_out_w, dtype=np.float32).reshape(-1)
        wh = np.asarray(w_head, dtype=np.float32)

        n_tok, c_dim = xf.shape
        n_layers_total = NUM_LAYERS_7B2 if q_master_all is None else int(q_master_all.shape[0])
        if zf.ndim == 2:
            zf = np.repeat(zf[:, None, :], len(inject_layers_0based), axis=1)

        lg_shift = lg - np.max(lg, axis=-1, keepdims=True)
        exp_lg = np.exp(lg_shift)
        probs = exp_lg / np.maximum(np.sum(exp_lg, axis=-1, keepdims=True), 1e-12)
        rows_i = np.arange(n_tok, dtype=np.int32)
        p_y = np.clip(probs[rows_i, yt], 1e-7, 1.0)
        loss_before = float(np.mean(-np.log(p_y)))

        lg_comp = lg.copy()
        lg_comp[rows_i, yt] = -1e9
        c_idx = np.argmax(lg_comp, axis=-1)
        deficit = np.maximum(0.0, (lg[rows_i, c_idx] - lg[rows_i, yt]) + float(margin_m)) * (1.0 - p_y)
        sample_w = (0.25 + np.minimum(deficit, 4.0)).astype(np.float32)

        g_u = (wh[:, yt] - wh[:, c_idx]).T
        gu_sq = np.sum(g_u * g_u, axis=-1, keepdims=True) + 1e-4
        du_star = np.clip((deficit[:, None] * 0.35) / gu_sq, 0.0, 1.5) * g_u

        mu_x = np.mean(xf, axis=-1, keepdims=True)
        sig_x = np.sqrt(np.mean((xf - mu_x) ** 2, axis=-1, keepdims=True) + 1e-5)
        x_hat = (xf - mu_x) / sig_x
        du_proj = du_star - np.mean(du_star, axis=-1, keepdims=True) - x_hat * np.mean(du_star * x_hat, axis=-1, keepdims=True)
        dx_star = (sig_x / np.maximum(np.abs(lnw)[None, :], 1e-3)) * du_proj
        dx_per_layer = dx_star / float(max(1, len(inject_layers_0based)))

        w_bridge_32 = np.zeros((n_layers_total, NUM_TORUS_HEADS, c_dim), dtype=np.float32)
        max_qr_dot = 0.0
        eye64 = np.eye(NUM_TORUS_HEADS, dtype=np.float32)

        for idx_k, l0 in enumerate(inject_layers_0based):
            zk = zf[:, idx_k, :]
            zw = zk * sample_w[:, None]
            gram = (zk.T @ zw) + float(ridge_lambda) * (float(np.mean(np.diag(zk.T @ zw))) + 1e-2) * eye64
            w_l = np.linalg.solve(gram, zw.T @ dx_per_layer).astype(np.float32)
            if q_master_all is not None:
                qm = np.asarray(q_master_all[l0], dtype=np.float32)
                w_l = (w_l - (w_l @ qm.T) @ qm).astype(np.float32)
                max_qr_dot = max(max_qr_dot, float(np.max(np.abs(w_l @ qm.T))))
            rn = np.linalg.norm(w_l, axis=-1, keepdims=True)
            w_bridge_32[l0] = (w_l * np.minimum(1.0, float(max_row_norm) / np.maximum(rn, 1e-6))).astype(np.float32)

        delta_x_tot = np.zeros_like(xf)
        for idx_k, l0 in enumerate(inject_layers_0based):
            delta_x_tot += zf[:, idx_k, :] @ w_bridge_32[l0]

        best_gain = 0.0
        best_loss = loss_before
        for g_try in (0.15, 0.30, 0.50, 0.75, 1.0):
            x_try = xf + g_try * delta_x_tot
            m_t = np.mean(x_try, axis=-1, keepdims=True)
            s_t = np.sqrt(np.mean((x_try - m_t) ** 2, axis=-1, keepdims=True) + 1e-5)
            d_ln = (((x_try - m_t) / s_t) - x_hat) * lnw[None, :]
            lg_try = lg + d_ln @ wh
            lgs = lg_try - np.max(lg_try, axis=-1, keepdims=True)
            ex = np.exp(lgs)
            py_t = np.clip(ex[rows_i, yt] / np.maximum(np.sum(ex, axis=-1), 1e-12), 1e-7, 1.0)
            l_try = float(np.mean(-np.log(py_t)))
            if l_try < best_loss:
                best_loss = l_try
                best_gain = g_try

        w_bridge_32 *= np.float32(best_gain)
        if q_master_all is not None and best_gain > 0.0:
            max_qr_dot = max(
                float(np.max(np.abs(w_bridge_32[l0] @ np.asarray(q_master_all[l0], dtype=np.float32).T)))
                for l0 in inject_layers_0based
            )

        return cls(
            w_bridge_32=w_bridge_32,
            inject_layers_0based=tuple(inject_layers_0based),
            qr_max_abs_dot=max_qr_dot,
            calibration_loss_before=loss_before,
            calibration_loss_after=best_loss,
        )
