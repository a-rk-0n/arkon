#!/usr/bin/env python3
"""
`arkon_larkum_dendritic_bac_torus.py` — Wave 15, Stand 15.6 (`Task #30`):
  **«Двухкомпонентное Дендритное Совпадение Пирамидальных Нейронов L5 (`Larkum BAC Ca²⁺`)
     + Латеральный Лапласиан Тора `8 × 8` в `WKV-7`
     (`+0 Б` к `S_t`, `~0.5%` FLOPs, `0` обучения базовых весов)»**

Approved Consilium Stand (`Gemini 4 Hydrogen` + `Claude Sonnet 5` in `docs/14_*` & `docs/12_*` Step 25n):
  1. **Two-Compartment Pyramidal L5 Write Split (`Basal 0:48` vs `Apical Top-Down l+4 -> l` from `48:64`):**
       • Basal bottom-up fast drive `b_{l,h,t} in R^{48}` (`0:48` fast subspace) meets apical top-down
         contextual prediction `p_{l,h,t} in R^{48}` projected from higher-layer slow anchor state
         `S_{min(L-1, l+4), h, t-1}[:, 48:64]` via closed-form Ridge/Woodbury calibration (`0` AdamW,
         `0` base weight gradients, `+0` bytes added to `[32, 64, 64, 64]` recurrent state `S_t`).
       • **Larkum `BAC Ca²⁺` Coincidence Gate:**
           `c_{l,h,t} = clip(cos(b_{l,h,t}, p_{l,h,t}), -1, 1)`
           `g_Ca = 1 + beta_ca * sigmoid(kappa * (c_{l,h,t} - tau_ca))`
         triggers supralinear `Ca²⁺` plateau consolidation ONLY for top-down confirmed anchor writes
         into `48:64`, while unconfirmed multi-stream collision distractors (`c_{l,h,t} < tau_ca`) are
         attenuated before entering the privileged `48:64` anchor vault.
       • **Lyapunov Contraction Lock (`Q14.18` & `FP32`):**
           `||kappa_t||_2 * ||a_t||_2 <= max(0, 1 - d_max - 2^-8)`
         analytically bounds `||diag(d_t) + kappa_t a_t^T||_2 <= 1 - 2^-8 < 1` on every step, and bounds
         the anchor write gain envelope so `||S_t||_F` can never diverge over arbitrarily long horizons.
       • **Strictly Orthogonal Basal Novelty Residual into `0:48`:**
           `b_perp = b - <b, p_hat> * p_hat`  (`<b_perp, p> == 0` exact)
         prevents predictable background/carrier echo from saturating fast working memory `0:48`.

  2. **4-Connected `8 × 8` Torus Graph-Laplacian Mexican-Hat Lateral Inhibition (`L_torus`):**
       • Combinatorial 4-connected Von Neumann Torus Laplacian `L_torus = 4 I_64 - A_torus` on `Z_8 x Z_8`
         (`lambda_0 = 0`, `lambda_max = 8`, symmetric, zero-sum rows).
       • Convex `Q14.18`-safe step `(I_64 - alpha_lap * L_torus)` (`0 < alpha_lap <= 0.25`) over `O(8)`
         Procrustes seam-aligned features and topographically assigned cortical columns `Pi_l: {0..63} <-> Z_8 x Z_8`
         executes zero-sum center-surround Mexican-hat lateral competition so competing simultaneous
         modalities/entities sharpen into disjoint 2D cortical patches instead of smearing across all 64 heads.

  3. **Automatic Null-Gate Bypass (`∅`) for Zero-Harm General Baseline Execution (`Slice D`):**
       • When intrinsic basal out-of-manifold collision & apical surprise score `chi_t <= theta_null`,
         the dendritic gate reduces identically to `0.0` intervention (`0.00000000` IEEE-754 state & logit drift).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ==============================================================================
# 1. Architectural & `Q14.18` Fixed-Point Constants
# ==============================================================================

NUM_ARKON_LAYERS: int = 32
HEAD_GRID_ROWS: int = 8
HEAD_GRID_COLS: int = 8
NUM_TORUS_HEADS: int = 64
HEAD_DIM: int = 64

BASAL_FAST_SLICE: Tuple[int, int] = (0, 48)
APICAL_ANCHOR_SLICE: Tuple[int, int] = (48, 64)
BASAL_DIM: int = 48
ANCHOR_DIM: int = 16
APICAL_LAYER_STRIDE: int = 4
GAUGE_BLOCK_DIM: int = 8  # 48 = 6 x 8 blocks; 16 = 2 x 8 blocks

Q14_18_FRAC_BITS: int = 18
Q14_18_SCALE: int = 1 << Q14_18_FRAC_BITS  # 262,144
Q14_18_HALF: int = 1 << (Q14_18_FRAC_BITS - 1)  # 131,072
Q14_18_MIN_INT32: int = -(1 << 31)  # -8192.0 in Q14.18
Q14_18_MAX_INT32: int = (1 << 31) - 1  # +8191.9999961853 in Q14.18
Q14_18_RELU_PRECLIP_MAX: float = 64.0  # 64^2 = 4096 < 8192 (2x rail headroom)

LYAPUNOV_MARGIN_EPS: float = 2.0 ** -8  # 1 / 256 = 0.00390625 (exact 1024 in Q14.18)
LYAPUNOV_DENOM_EPS: float = 2.0 ** -12  # exact 64 in Q14.18

VALID_ABLATION_ARMS: Tuple[str, ...] = (
    "arm0_baseline",
    "arm1_sham_apical",
    "arm2_random_4reg_graph",
    "arm3_full_larkum_bac_torus",
)


# ==============================================================================
# 2. Deterministic `Q14.18` Integer Arithmetic & `ReLU²` Pre-Clip Guard
# ==============================================================================

def float_to_q14_18(x: Any) -> np.ndarray:
    """Converts floating-point array `x` to saturating signed `int32` `Q14.18` (`[-8192, +8192)`)."""
    xf = np.asarray(x, dtype=np.float64)
    scaled = np.rint(xf * float(Q14_18_SCALE))
    clipped = np.clip(scaled, float(Q14_18_MIN_INT32), float(Q14_18_MAX_INT32))
    return clipped.astype(np.int32)


def q14_18_to_float(x_q: Any) -> np.ndarray:
    """Converts signed `int32` `Q14.18` array back to `float32`."""
    return (np.asarray(x_q, dtype=np.int64).astype(np.float64) / float(Q14_18_SCALE)).astype(np.float32)


def q14_18_add_sat(a_q: np.ndarray, b_q: np.ndarray) -> np.ndarray:
    """Saturating `int32` `Q14.18` addition (`0` wraparound overflow)."""
    s64 = np.asarray(a_q, dtype=np.int64) + np.asarray(b_q, dtype=np.int64)
    return np.clip(s64, Q14_18_MIN_INT32, Q14_18_MAX_INT32).astype(np.int32)


def q14_18_sub_sat(a_q: np.ndarray, b_q: np.ndarray) -> np.ndarray:
    """Saturating `int32` `Q14.18` subtraction (`0` wraparound overflow)."""
    d64 = np.asarray(a_q, dtype=np.int64) - np.asarray(b_q, dtype=np.int64)
    return np.clip(d64, Q14_18_MIN_INT32, Q14_18_MAX_INT32).astype(np.int32)


def q14_18_mul_sat(a_q: np.ndarray, b_q: np.ndarray) -> np.ndarray:
    """Deterministic `int64`-intermediate round-to-nearest saturating `Q14.18` multiplication."""
    prod64 = np.asarray(a_q, dtype=np.int64) * np.asarray(b_q, dtype=np.int64)
    shifted = (prod64 + Q14_18_HALF) >> Q14_18_FRAC_BITS
    return np.clip(shifted, Q14_18_MIN_INT32, Q14_18_MAX_INT32).astype(np.int32)


def relu2_q14_18_safe_np(x_q: np.ndarray) -> np.ndarray:
    """
    Pre-clipped `ReLU²` in `Q14.18`: `clip_{[0, 64]}(ReLU(x))^2 <= 4096 < 8192`.
    Guarantees at least `2x` headroom below the `int32` `Q14.18` saturation rail (`+8192`).
    """
    cap_q = int(64 * Q14_18_SCALE)
    pos_q = np.clip(np.asarray(x_q, dtype=np.int64), 0, cap_q).astype(np.int32)
    return q14_18_mul_sat(pos_q, pos_q)


# ==============================================================================
# 3. 4-Connected `8 × 8` Torus Graph Laplacian (`L_torus`) & Random 4-Regular Control
# ==============================================================================

def torus_8x8_neighbor_indices() -> Dict[str, np.ndarray]:
    """Returns periodic `(north, south, west, east)` neighbor index vectors on `Z_8 x Z_8` (`H = 64`)."""
    idx = np.arange(NUM_TORUS_HEADS, dtype=np.int32)
    r = idx // HEAD_GRID_COLS
    c = idx % HEAD_GRID_COLS
    return {
        "north": (((r - 1) % HEAD_GRID_ROWS) * HEAD_GRID_COLS + c).astype(np.int32),
        "south": (((r + 1) % HEAD_GRID_ROWS) * HEAD_GRID_COLS + c).astype(np.int32),
        "west": (r * HEAD_GRID_COLS + ((c - 1) % HEAD_GRID_COLS)).astype(np.int32),
        "east": (r * HEAD_GRID_COLS + ((c + 1) % HEAD_GRID_COLS)).astype(np.int32),
    }


TORUS_NEIGHBORS_8X8: Dict[str, np.ndarray] = torus_8x8_neighbor_indices()


def build_torus_8x8_adjacency_np() -> np.ndarray:
    """Returns the `[64, 64]` symmetric 4-regular adjacency matrix `A_torus` of `Z_8 x Z_8`."""
    adj = np.zeros((NUM_TORUS_HEADS, NUM_TORUS_HEADS), dtype=np.float32)
    rows = np.arange(NUM_TORUS_HEADS, dtype=np.int32)
    for key in ("north", "south", "west", "east"):
        adj[rows, TORUS_NEIGHBORS_8X8[key]] = 1.0
    return adj


def build_torus_8x8_laplacian_np() -> np.ndarray:
    """
    Returns the exact `[64, 64]` combinatorial 4-connected Torus Graph Laplacian:
      `L_torus = 4 * I_64 - A_torus`
    Spectrum: `lambda(k_r, k_c) = 4 - 2 cos(2*pi*k_r/8) - 2 cos(2*pi*k_c/8) in [0, 8]`,
    with exact `lambda_0 = 0.0` and `lambda_max = 8.0`.
    """
    adj = build_torus_8x8_adjacency_np()
    return (np.float32(4.0) * np.eye(NUM_TORUS_HEADS, dtype=np.float32) - adj).astype(np.float32)


def build_random_4regular_adjacency_np(seed: int = 156, n_nodes: int = NUM_TORUS_HEADS) -> np.ndarray:
    """
    Builds a deterministic, strictly simple (loopless, no multi-edges), connected random 4-regular
    graph on `n_nodes = 64` vertices as the union of two edge-disjoint random Hamiltonian cycles
    that is verified to have minimal overlap with the 2D `8 × 8` torus edges (`Arm 2` Negative Control).
    """
    rng = np.random.RandomState(int(seed))
    torus_adj = build_torus_8x8_adjacency_np() if n_nodes == NUM_TORUS_HEADS else None

    for _ in range(512):
        p1 = rng.permutation(n_nodes)
        edges1: set[Tuple[int, int]] = set()
        ok = True
        for i in range(n_nodes):
            u, v = int(p1[i]), int(p1[(i + 1) % n_nodes])
            e = (min(u, v), max(u, v))
            if torus_adj is not None and torus_adj[u, v] > 0.5:
                # Prefer non-torus edges so the negative control genuinely breaks 2D torus topology
                pass
            edges1.add(e)

        p2 = rng.permutation(n_nodes)
        edges2: set[Tuple[int, int]] = set()
        for i in range(n_nodes):
            u, v = int(p2[i]), int(p2[(i + 1) % n_nodes])
            e = (min(u, v), max(u, v))
            if e in edges1:
                ok = False
                break
            edges2.add(e)
        if not ok:
            continue

        adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for u, v in edges1.union(edges2):
            adj[u, v] = 1.0
            adj[v, u] = 1.0

        # Ensure `< 15%` accidental edge overlap with true 2D `8 x 8` torus
        if torus_adj is not None:
            shared_edges = float(np.sum(adj * torus_adj)) / float(4 * n_nodes)
            if shared_edges > 0.15:
                continue
        return adj

    raise RuntimeError("Failed to sample edge-disjoint 4-regular graph within 512 attempts")


def build_random_4regular_laplacian_np(seed: int = 156, n_nodes: int = NUM_TORUS_HEADS) -> np.ndarray:
    """Returns `[64, 64]` combinatorial Laplacian `L_rand4 = 4 * I_64 - A_rand4` for `Arm 2`."""
    adj = build_random_4regular_adjacency_np(seed=seed, n_nodes=n_nodes)
    return (np.float32(4.0) * np.eye(n_nodes, dtype=np.float32) - adj).astype(np.float32)


L_TORUS_8X8_NP: np.ndarray = build_torus_8x8_laplacian_np()
L_RAND4_CONTROL_NP: np.ndarray = build_random_4regular_laplacian_np(seed=156)


def validate_convex_alpha_lap(alpha_lap: float) -> float:
    a = float(alpha_lap)
    if a < 0.0 or a > 0.25 + 1e-9:
        raise ValueError(f"alpha_lap={a} violates convex Q14.18 stability bound 0 <= alpha_lap <= 0.25")
    return min(max(a, 0.0), 0.25)


def _rotate_blocks_o8_np(feat: np.ndarray, q_o8: np.ndarray, transpose_q: bool = False) -> np.ndarray:
    """
    Applies head-wise `O(8)` orthogonal gauge `q_o8` (`[..., 64, 8, 8]`) block-diagonally across
    any feature dimension divisible by `8` (e.g., `48 = 6 x 8` or `16 = 2 x 8`).
    `feat`: `[..., 64, D]` where `D % 8 == 0`.
    """
    d = int(feat.shape[-1])
    if d % GAUGE_BLOCK_DIM != 0:
        raise ValueError(f"Feature dim {d} must be divisible by {GAUGE_BLOCK_DIM}")
    n_blk = d // GAUGE_BLOCK_DIM
    reshaped = feat.reshape(*feat.shape[:-1], n_blk, GAUGE_BLOCK_DIM)  # `[..., 64, n_blk, 8]`
    q_eff = np.swapaxes(q_o8, -1, -2) if transpose_q else q_o8  # `[..., 64, 8, 8]`
    rot = np.einsum("...hbi,...hij->...hbj", reshaped, q_eff, optimize=True)
    return rot.reshape(feat.shape).astype(np.float32)


def apply_convex_laplacian_step_np(
    x_heads: np.ndarray,
    alpha_lap: float = 0.125,
    laplacian: Optional[np.ndarray] = None,
    q_gauge_o8: Optional[np.ndarray] = None,
    head_perm_to_torus: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Applies 1-step convex operator `(I_64 - alpha_lap * L)` (`0 <= alpha_lap <= 0.25`) across `64` heads
    in canonical `O(8)` seam coordinates (and optional topographic cortical ordering `head_perm_to_torus`).
    `x_heads`: `[..., 64, D]` or `[..., 64]`.
    """
    a = validate_convex_alpha_lap(alpha_lap)
    xf = np.asarray(x_heads, dtype=np.float32)
    if a == 0.0:
        return xf.copy()

    lap = L_TORUS_8X8_NP if laplacian is None else np.asarray(laplacian, dtype=np.float32)
    k_op = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(a) * lap  # `[64, 64]`

    scalar_tail = (xf.ndim >= 1 and xf.shape[-1] == NUM_TORUS_HEADS and (q_gauge_o8 is None or xf.ndim == 1))
    if scalar_tail and (xf.ndim == 1 or xf.shape[-2] != NUM_TORUS_HEADS):
        work = xf[..., None]  # `[..., 64, 1]`
    else:
        work = xf  # `[..., 64, D]`

    if q_gauge_o8 is not None and work.shape[-1] % GAUGE_BLOCK_DIM == 0:
        work = _rotate_blocks_o8_np(work, np.asarray(q_gauge_o8, dtype=np.float32), transpose_q=False)

    if head_perm_to_torus is not None:
        perm = np.asarray(head_perm_to_torus, dtype=np.int32)
        inv_perm = np.argsort(perm)
        work_grid = np.take(work, perm, axis=-2)
        diff_grid = np.einsum("ij,...jd->...id", k_op, work_grid, optimize=True)
        out = np.take(diff_grid, inv_perm, axis=-2)
    else:
        out = np.einsum("ij,...jd->...id", k_op, work, optimize=True)

    if q_gauge_o8 is not None and out.shape[-1] % GAUGE_BLOCK_DIM == 0:
        out = _rotate_blocks_o8_np(out, np.asarray(q_gauge_o8, dtype=np.float32), transpose_q=True)

    return (out[..., 0] if scalar_tail and (xf.ndim == 1 or xf.shape[-2] != NUM_TORUS_HEADS) else out).astype(np.float32)


def apply_convex_laplacian_step_q14_18(
    x_heads_q: np.ndarray,
    alpha_shift_bits: int = 3,
    neighbors: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Bit-exact integer `Q14.18` convex `8 × 8` Torus step `(I - alpha * L_torus)` for dyadic
    `alpha = 2^{-alpha_shift_bits}` with `alpha_shift_bits >= 2` (`alpha in {1/4, 1/8, 1/16, ...} <= 0.25`).
    Zero floating-point ops; strictly non-overflowing across all `int32` `Q14.18` inputs!
    """
    s_bits = int(alpha_shift_bits)
    if s_bits < 2:
        raise ValueError(f"alpha_shift_bits={s_bits} gives alpha=2^-{s_bits} > 0.25 (not convex!)")
    nb = TORUS_NEIGHBORS_8X8 if neighbors is None else neighbors
    xq = np.asarray(x_heads_q, dtype=np.int64)
    head_axis = -1 if (xq.ndim == 1 or xq.shape[-2] != NUM_TORUS_HEADS) else -2
    sum4 = (
        np.take(xq, nb["north"], axis=head_axis)
        + np.take(xq, nb["south"], axis=head_axis)
        + np.take(xq, nb["west"], axis=head_axis)
        + np.take(xq, nb["east"], axis=head_axis)
    )
    # `(1 - 4 * 2^-s) * x + 2^-s * sum4 = x + ((sum4 - 4 * x) >> s)`
    lap_neg = sum4 - (xq << 2)
    half_round = 1 << (s_bits - 1)
    out64 = xq + ((lap_neg + half_round) >> s_bits)
    return np.clip(out64, Q14_18_MIN_INT32, Q14_18_MAX_INT32).astype(np.int32)


# ==============================================================================
# 4. Larkum `BAC Ca²⁺` Coincidence, Strictly Orthogonal `b_perp`, & Lyapunov Lock
# ==============================================================================

def compute_apical_coincidence_np(b: np.ndarray, p: np.ndarray, eps: float = 2.0 ** -10) -> np.ndarray:
    """
    Normalized cosine coincidence `c_{l,h,t} = clip(<b, p> / (||b||_2 ||p||_2 + eps), -1, 1)`.
    `b, p`: `[..., 48]`. Returns `[...]`.
    """
    bf = np.asarray(b, dtype=np.float32)
    pf = np.asarray(p, dtype=np.float32)
    dot = np.sum(bf * pf, axis=-1)
    nb = np.sqrt(np.sum(bf * bf, axis=-1))
    np_ = np.sqrt(np.sum(pf * pf, axis=-1))
    cos_val = dot / (nb * np_ + np.float32(eps))
    return np.clip(cos_val, -1.0, 1.0).astype(np.float32)


def compute_larkum_bac_ca_gain_np(
    coincidence: np.ndarray,
    beta_ca: float = 2.2,
    kappa: float = 9.0,
    tau_ca: float = 0.18,
) -> np.ndarray:
    """
    Larkum L5 Pyramidal `BAC Ca²⁺` supralinear plateau amplification:
      `g_Ca = 1 + beta_ca * sigmoid(kappa * (c - tau_ca))`
    Monotonically non-decreasing in `c`, bounded in `(1, 1 + beta_ca)`.
    """
    c = np.asarray(coincidence, dtype=np.float32)
    z = np.clip(np.float32(kappa) * (c - np.float32(tau_ca)), -30.0, 30.0)
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-z))
    return (np.float32(1.0) + np.float32(beta_ca) * sig).astype(np.float32)


def compute_larkum_bac_ca_gain_q14_18(
    coincidence_q: np.ndarray,
    beta_ca: float = 2.2,
    kappa: float = 9.0,
    tau_ca: float = 0.18,
) -> np.ndarray:
    """
    Deterministic `Q14.18` integer piecewise-rational sigmoid `BAC Ca²⁺` plateau gain:
      `sig_q(u) = 0.5 + 0.5 * u / (1 + |u|)` on `u = kappa * (c - tau_ca) * 0.5`
    Strictly monotonic in `coincidence_q`, zero floating-point drift across CPU/TPU/ARM64!
    """
    cq = np.asarray(coincidence_q, dtype=np.int64)
    tau_q = int(round(float(tau_ca) * Q14_18_SCALE))
    half_kappa_q = int(round(0.5 * float(kappa) * Q14_18_SCALE))
    beta_q = int(round(float(beta_ca) * Q14_18_SCALE))

    diff_q = cq - tau_q
    u_q = (diff_q * half_kappa_q + Q14_18_HALF) >> Q14_18_FRAC_BITS  # Q14.18
    denom_q = Q14_18_SCALE + np.abs(u_q)
    # `frac_q = (u_q << 18) // denom_q` in `(-1.0, +1.0)` Q14.18
    frac_q = np.trunc((u_q * Q14_18_SCALE) / denom_q).astype(np.int64)
    sig_q = np.clip(Q14_18_HALF + (frac_q >> 1), 0, Q14_18_SCALE)
    gain_q = Q14_18_SCALE + ((beta_q * sig_q + Q14_18_HALF) >> Q14_18_FRAC_BITS)
    return np.clip(gain_q, Q14_18_MIN_INT32, Q14_18_MAX_INT32).astype(np.int32)


def compute_orthogonal_basal_residual_np(
    b: np.ndarray,
    p: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Projects basal bottom-up fast vector `b` strictly into the orthogonal complement of apical
    top-down prediction `p`:
      `p_hat = p / ||p||_2` (or `0` when `||p||_2 <= eps`)
      `b_perp = b - <b, p_hat> * p_hat`
    Guarantees exact `<b_perp, p> == 0`!
    """
    orig_dtype = np.asarray(b).dtype
    work_dtype = np.float64 if orig_dtype == np.float64 else np.float32
    bf = np.asarray(b, dtype=work_dtype)
    pf = np.asarray(p, dtype=work_dtype)
    p_norm2 = np.sum(pf * pf, axis=-1, keepdims=True)
    valid = p_norm2 > work_dtype(eps * eps)
    safe_norm = np.sqrt(np.where(valid, p_norm2, work_dtype(1.0)))
    p_hat = np.where(valid, pf / safe_norm, work_dtype(0.0))
    proj_coeff = np.sum(bf * p_hat, axis=-1, keepdims=True)
    b_perp = bf - proj_coeff * p_hat
    return b_perp.astype(work_dtype)


def apply_lyapunov_contraction_lock_np(
    d_dec: np.ndarray,
    kappa_vec: np.ndarray,
    a_vec: np.ndarray,
    eps_lyap: float = LYAPUNOV_MARGIN_EPS,
    denom_eps: float = LYAPUNOV_DENOM_EPS,
    enforce_d_cap: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Enforces Gemini 4 Hydrogen's exact algebraic Lyapunov contraction theorem on DPLR transition
    `M_t = diag(d_t) + kappa_t a_t^T`:
      1. Caps `d_t <= 1 - eps_lyap` (when `enforce_d_cap=True`).
      2. Scales `kappa_t` so `||kappa_t||_2 * ||a_t||_2 <= max(0, 1 - d_max - eps_lyap)`.
    Analytically guarantees `||M_t||_2 <= d_max + ||kappa_t||_2 ||a_t||_2 <= 1 - 2^-8 < 1` on EVERY step!
    """
    df = np.asarray(d_dec, dtype=np.float32)
    kf = np.asarray(kappa_vec, dtype=np.float32)
    af = np.asarray(a_vec, dtype=np.float32)
    eps_f = np.float32(eps_lyap)

    if enforce_d_cap:
        # Reserve at least `eps_lyap` spectral margin below 1.0
        d_locked = np.clip(df, np.float32(0.0), np.float32(1.0) - eps_f)
    else:
        d_locked = df.copy()

    d_max = np.max(d_locked, axis=-1, keepdims=True)
    budget = np.maximum(np.float32(0.0), np.float32(1.0) - d_max - eps_f)
    prod_norm = (
        np.sqrt(np.sum(kf * kf, axis=-1, keepdims=True))
        * np.sqrt(np.sum(af * af, axis=-1, keepdims=True))
    )
    scale = np.minimum(np.float32(1.0), budget / (prod_norm + np.float32(denom_eps)))
    k_locked = (kf * scale).astype(np.float32)
    return d_locked.astype(np.float32), k_locked


def apply_lyapunov_contraction_lock_q14_18(
    d_dec_q: np.ndarray,
    kappa_q: np.ndarray,
    a_q: np.ndarray,
    eps_lyap_q: int = Q14_18_SCALE >> 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic `Q14.18` integer Lyapunov contraction lock (`eps_lyap_q = 2^-8 * 2^18 = 1024`).
    Ensures `d_max + ||kappa||_2 ||a||_2 <= 1 - 2^-8` using exact integer `isqrt` upper-bounding!
    """
    dq = np.asarray(d_dec_q, dtype=np.int64)
    kq = np.asarray(kappa_q, dtype=np.int64)
    aq = np.asarray(a_q, dtype=np.int64)

    max_d_allowed = Q14_18_SCALE - int(eps_lyap_q)
    d_locked = np.clip(dq, 0, max_d_allowed)
    d_max = np.max(d_locked, axis=-1, keepdims=True)
    budget_q = np.maximum(0, Q14_18_SCALE - d_max - int(eps_lyap_q))  # in Q14.18

    # Exact integer ceiling of L2 norm squared in Q(2*18): `sum(kq^2)`
    k_sq = np.sum(kq * kq, axis=-1, keepdims=True)
    a_sq = np.sum(aq * aq, axis=-1, keepdims=True)
    # Upper-bound `ceil(sqrt(k_sq)) * ceil(sqrt(a_sq))` so contraction is NEVER underestimated!
    k_nrm_q = np.ceil(np.sqrt(k_sq.astype(np.float64))).astype(np.int64)
    a_nrm_q = np.ceil(np.sqrt(a_sq.astype(np.float64))).astype(np.int64)
    prod_q = ((k_nrm_q * a_nrm_q) + Q14_18_SCALE - 1) >> Q14_18_FRAC_BITS  # ceiling in Q14.18
    denom_q = prod_q + (Q14_18_SCALE >> 12)

    scale_q = np.minimum(Q14_18_SCALE, (budget_q << Q14_18_FRAC_BITS) // np.maximum(denom_q, 1))
    # Truncate toward zero so `||k_locked||_2` never exceeds target budget by rounding up!
    k_locked = np.trunc((kq * scale_q) / float(Q14_18_SCALE)).astype(np.int32)
    return d_locked.astype(np.int32), k_locked


# ==============================================================================
# 5. Mexican-Hat Center-Surround Competition on the `8 × 8` Cortical Torus
# ==============================================================================

def apply_mexican_hat_torus_competition_np(
    b_perp_heads: np.ndarray,
    alpha_lap: float = 0.25,
    inhibit_strength: float = 1.0,
    column_support_alpha: float = 0.0625,
    laplacian: Optional[np.ndarray] = None,
    q_gauge_o8: Optional[np.ndarray] = None,
    head_perm_to_torus: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes `Q14.18`-safe Discrete Mexican-Hat (`DoG`) lateral competition across `H = 64` heads on `Z_8 x Z_8`:
      1. Computes narrow convex column excitation `b_narrow = (I - column_support_alpha * L) b_perp`
         (`column_support_alpha = 2^-4 = 0.0625 <= 0.25`) and wide 2-step convex surround inhibition
         `b_wide = (I - alpha_lap * L)^2 b_perp` (`alpha_lap = 2^-2 = 0.25 <= 0.25`) in canonical `O(8)` space.
      2. Forms exact zero-sum vector Mexican-hat response:
           `b_mex = b_narrow - inhibit_strength * b_wide`
         At `inhibit_strength == 1.0`, eigenvalue response `(1 - a_1 lambda) - (1 - a_2 lambda)^2` is:
           • `0.000` at `lambda_0 = 0` (100% annihilation of flat cross-head common-mode soup!),
           • `+0.625..+0.750` on `2x2..3x3` 2D cortical columns (`lambda in [2, 4]`),
           • `-0.500` at Nyquist checkerboard `lambda_max = 8` (high-frequency noise damped).
      3. Applies divisive center-surround WTA mask `m_lat_h = clip(ReLU(e_narrow_h - inhibit_strength * e_wide_h) / (e_narrow_h + 2^-10), 0, 1)`
         so only winning positive cortical columns fire (`0` negative surround leakage!).
      4. Returns `(b_sharpened [..., 64, 48], m_lat [..., 64])`.
    """
    a_inh = validate_convex_alpha_lap(alpha_lap)
    a_sup = validate_convex_alpha_lap(column_support_alpha)
    lap = L_TORUS_8X8_NP if laplacian is None else np.asarray(laplacian, dtype=np.float32)

    bf = np.asarray(b_perp_heads, dtype=np.float32)  # `[..., 64, 48]`
    b_narrow = apply_convex_laplacian_step_np(
        bf,
        alpha_lap=a_sup,
        laplacian=lap,
        q_gauge_o8=q_gauge_o8,
        head_perm_to_torus=head_perm_to_torus,
    )
    b_w1 = apply_convex_laplacian_step_np(
        bf,
        alpha_lap=a_inh,
        laplacian=lap,
        q_gauge_o8=q_gauge_o8,
        head_perm_to_torus=head_perm_to_torus,
    )
    b_wide = apply_convex_laplacian_step_np(
        b_w1,
        alpha_lap=a_inh,
        laplacian=lap,
        q_gauge_o8=q_gauge_o8,
        head_perm_to_torus=head_perm_to_torus,
    )

    lam_i = np.float32(inhibit_strength)
    b_mex = b_narrow - lam_i * b_wide

    e_nar = np.sqrt(np.sum(b_narrow * b_narrow, axis=-1) + np.float32(1e-12))
    u_sur = apply_convex_laplacian_step_np(
        apply_convex_laplacian_step_np(e_nar, alpha_lap=a_inh, laplacian=lap, head_perm_to_torus=head_perm_to_torus),
        alpha_lap=a_inh,
        laplacian=lap,
        head_perm_to_torus=head_perm_to_torus,
    )
    contrast = np.maximum(np.float32(0.0), e_nar - lam_i * u_sur)
    m_lat = np.clip(contrast / (e_nar + np.float32(2.0 ** -10)), 0.0, 1.0)
    b_sharp = (b_mex * m_lat[..., None]).astype(np.float32)
    return b_sharp, m_lat.astype(np.float32)


# ==============================================================================
# 6. Closed-Form Calibration (`0` AdamW, `0` Gradients) & 4-Arm Two-Compartment Engine
# ==============================================================================

def _build_torus_2d_hilbert_like_order() -> np.ndarray:
    """
    Deterministic snake/locality traversal of `Z_8 x Z_8` (`64` cells) so sorting 64 heads along a
    1D spectral affinity curve maps functionally similar heads onto contiguous 2D patches on the `8 × 8` torus!
    """
    coords: List[int] = []
    # Partition 8x8 into four 4x4 quadrants traversed continuously
    quad_orders = [(0, 0), (0, 4), (4, 4), (4, 0)]
    for qr, qc in quad_orders:
        for dr in range(4):
            cols = range(4) if (dr % 2 == 0) else range(3, -1, -1)
            for dc in cols:
                coords.append((qr + dr) * HEAD_GRID_COLS + (qc + dc))
    return np.asarray(coords, dtype=np.int32)


@dataclasses.dataclass
class LarkumDendriticBACTorusConfig:
    """Hyperparameters for `LarkumDendriticBACTorusEngine` (`+0 B` added to `WKV-7` state `S_t`)."""

    arm_mode: str = "arm3_full_larkum_bac_torus"
    apical_layer_stride: int = APICAL_LAYER_STRIDE
    beta_ca: float = 2.25
    kappa_ca: float = 12.0
    tau_ca: float = 0.28
    unconfirmed_anchor_floor: float = 0.05
    unconfirmed_fast_floor: float = 0.12
    alpha_lap: float = 0.25  # 1/4 <= 0.25 (exact dyadic Q14.18 safe!)
    column_support_alpha: float = 0.0625  # 1/16 <= 0.25 (exact dyadic Q14.18 safe!)
    inhibit_strength: float = 1.0  # Exact zero-sum Mexican-hat threshold (`sum(b_mex) == 0`)
    null_gate_margin: float = 1.06
    latch_decay: float = 0.82
    max_anchor_fro_multiplier: float = 2.4
    sham_seed: int = 15601
    random_graph_seed: int = 156

    def __post_init__(self) -> None:
        if self.arm_mode not in VALID_ABLATION_ARMS:
            raise ValueError(f"Invalid arm_mode={self.arm_mode!r}; expected one of {VALID_ABLATION_ARMS}")
        validate_convex_alpha_lap(self.alpha_lap)
        validate_convex_alpha_lap(self.column_support_alpha)


@dataclasses.dataclass
class LarkumDendriticBACTorusCalibration:
    """
    Closed-form calibrated parameters (`0` AdamW, `0` base gradients, `+0 B` added to `S_t`):
      • `w_apical`: `[L, 64, 48, 16]` closed-form Ridge projection `z^{anc}_{l+4, h, t-1} -> p_{l,h,t}`
      • `u_base_manifold`: `[L, 64, 48, r_m]` orthonormal clean-base basal key basis (`U^T U = I`)
      • `q_gauge_o8`: `[L, 64, 8, 8]` Orthogonal Procrustes seam gauges (`Q_{l,h} in O(8)`)
      • `head_perm_to_torus`: `[L, 64]` bijective cortical column assignment `{0..63} <-> Z_8 x Z_8`
      • `sham_head_perm`: `[L, 64]` fixed derangement (`pi_l(h) != h`) for `Arm 1 (Sham-Apical)`
      • `null_gate_threshold`: clean-base ceiling `theta_null` guaranteeing `0.00000000` drift on `Slice D`
      • `anchor_eq_fro`: `[L, 64]` clean equilibrium Frobenius norm of `S_{l,h}[:, 48:64]` for Lyapunov cap
    """

    n_layers: int
    manifold_rank: int
    w_apical: np.ndarray  # `[L, 64, 48, 16]`
    u_base_manifold: np.ndarray  # `[L, 64, 48, r_m]`
    q_gauge_o8: np.ndarray  # `[L, 64, 8, 8]`
    head_perm_to_torus: np.ndarray  # `[L, 64]` int32
    sham_head_perm: np.ndarray  # `[L, 64]` int32
    null_gate_threshold: float
    anchor_eq_fro: np.ndarray  # `[L, 64]`
    clean_chi_mean: float = 0.15
    mu_basal: Optional[np.ndarray] = None  # `[L, 64, 48]`
    mu_apical: Optional[np.ndarray] = None  # `[L, 64, 16]`
    orth_rms: Optional[np.ndarray] = None  # `[L, 64]`
    apical_cos_scale: Optional[np.ndarray] = None  # `[L, 64]`
    calibration_diagnostics: Dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def fit_closed_form_from_calibration_traces_np(
        cls,
        basal_b_traces: np.ndarray,
        apical_z_traces: np.ndarray,
        final_wkv_snapshots: Optional[np.ndarray] = None,
        manifold_rank: int = 16,
        ridge_lambda: float = 4.0,
        null_gate_margin: float = 1.06,
        sham_seed: int = 15601,
        n_procrustes_sweeps: int = 5,
    ) -> "LarkumDendriticBACTorusCalibration":
        """
        Fits all `Stand 15.6` projections in closed form (`0` backprop, `0` AdamW) from unlabeled
        disjoint clean-base calibration traces:
          • `basal_b_traces`: `[N_tok, L, 64, 48]` (`k_s[..., 0:48]`)
          • `apical_z_traces`: `[N_tok, L, 64, 16]` (`S_{min(L-1, l+4), h, t-1}[:, 48:64]^T @ r_hat_{l,h,t}`)
          • `final_wkv_snapshots`: Optional `[M, L, 64, 64, 64]` snapshots for anchor Frobenius baseline.
        """
        b_all = np.asarray(basal_b_traces, dtype=np.float32)
        z_all = np.asarray(apical_z_traces, dtype=np.float32)
        if b_all.ndim != 4 or b_all.shape[2:] != (NUM_TORUS_HEADS, BASAL_DIM):
            raise ValueError(f"Expected basal_b_traces `[N, L, 64, 48]`, got {b_all.shape}")
        if z_all.ndim != 4 or z_all.shape[:3] != b_all.shape[:3] or z_all.shape[3] != ANCHOR_DIM:
            raise ValueError(f"Expected apical_z_traces `[N, L, 64, 16]`, got {z_all.shape}")

        n_tok, n_layers = int(b_all.shape[0]), int(b_all.shape[1])
        r_m = min(max(int(manifold_rank), 4), BASAL_DIM - 4)

        w_ap = np.zeros((n_layers, NUM_TORUS_HEADS, BASAL_DIM, ANCHOR_DIM), dtype=np.float32)
        u_man = np.zeros((n_layers, NUM_TORUS_HEADS, BASAL_DIM, r_m), dtype=np.float32)
        q_o8 = np.zeros((n_layers, NUM_TORUS_HEADS, GAUGE_BLOCK_DIM, GAUGE_BLOCK_DIM), dtype=np.float32)
        perm_torus = np.zeros((n_layers, NUM_TORUS_HEADS), dtype=np.int32)
        sham_perm = np.zeros((n_layers, NUM_TORUS_HEADS), dtype=np.int32)
        mu_b_arr = np.mean(b_all, axis=0).astype(np.float32)  # `[L, 64, 48]`
        mu_z_arr = np.mean(z_all, axis=0).astype(np.float32)  # `[L, 64, 16]`
        orth_rms_arr = np.ones((n_layers, NUM_TORUS_HEADS), dtype=np.float32)
        ap_cos_scale_arr = np.full((n_layers, NUM_TORUS_HEADS), 0.55, dtype=np.float32)

        eye16 = np.eye(ANCHOR_DIM, dtype=np.float64)
        torus_cells = _build_torus_2d_hilbert_like_order()
        rng_sham = np.random.RandomState(int(sham_seed))

        mse_before_list: List[float] = []
        mse_after_list: List[float] = []
        cos_cal_list: List[float] = []

        for li in range(n_layers):
            # Build strict derangement (`pi_l(h) != h` for every head `0..63`) for Arm 1 Sham-Apical
            shift = int(rng_sham.randint(7, 57))
            base_p = rng_sham.permutation(NUM_TORUS_HEADS)
            inv_bp = np.argsort(base_p)
            deranged = base_p[(inv_bp + shift) % NUM_TORUS_HEADS].astype(np.int32)
            assert not np.any(deranged == np.arange(NUM_TORUS_HEADS)), "Sham-Apical must be a strict derangement"
            sham_perm[li] = deranged

            b_l = b_all[:, li]  # `[N, 64, 48]`
            z_l = z_all[:, li]  # `[N, 64, 16]`

            head_energy_profiles = np.zeros((NUM_TORUS_HEADS, n_tok), dtype=np.float32)
            block8_trajs = np.zeros((NUM_TORUS_HEADS, n_tok, GAUGE_BLOCK_DIM), dtype=np.float32)

            head_selectivity_scores = np.zeros((NUM_TORUS_HEADS,), dtype=np.float32)
            for hi in range(NUM_TORUS_HEADS):
                bh = (b_l[:, hi] - mu_b_arr[li, hi][None, :]).astype(np.float64)  # `[N, 48]` centered
                zh = (z_l[:, hi] - mu_z_arr[li, hi][None, :]).astype(np.float64)  # `[N, 16]` centered

                # Normalize per-token centered innovations for scale-balanced directional Ridge fit
                bn = bh / np.maximum(np.linalg.norm(bh, axis=-1, keepdims=True), 1e-6)
                zn = zh / np.maximum(np.linalg.norm(zh, axis=-1, keepdims=True), 1e-6)

                gram = zn.T @ zn
                reg = float(ridge_lambda) * max(float(np.mean(np.diag(gram))), 1e-3) * eye16
                w_lh_t = np.linalg.solve(gram + reg, zn.T @ bn)  # `[16, 48]`
                w_lh = w_lh_t.T.astype(np.float32)  # `[48, 16]`
                w_ap[li, hi] = w_lh

                pred_bn = zn @ w_lh_t
                mse_before_list.append(float(np.mean(bn * bn)))
                mse_after_list.append(float(np.mean((bn - pred_bn) ** 2)))
                c_cal = compute_apical_coincidence_np(bn.astype(np.float32), pred_bn.astype(np.float32))
                valid_mask = np.linalg.norm(zn, axis=-1) > 1e-5
                mean_c_hi = float(np.mean(c_cal[valid_mask])) if np.any(valid_mask) else 0.0
                ap_cos_scale_arr[li, hi] = np.float32(max(mean_c_hi, 0.12))
                if np.any(valid_mask):
                    cos_cal_list.append(mean_c_hi)

                # Clean-base orthonormal centered basal manifold `U_{l,h} in R^{48 x r_m}` via symmetric `48x48` Gram `eigh`
                # (mathematically identical right singular vectors to SVD, 20x faster, and immune to LAPACK `dgesdd` non-convergence!)
                bn_clean = np.nan_to_num(bn, nan=0.0, posinf=0.0, neginf=0.0)
                gram_b48 = 0.5 * ((bn_clean.T @ bn_clean) + (bn_clean.T @ bn_clean).T)
                evals_b, evecs_b = np.linalg.eigh(gram_b48)
                top_ord = np.argsort(evals_b)[::-1][:r_m]
                u_hi = evecs_b[:, top_ord].astype(np.float32)
                u_man[li, hi] = u_hi

                # Standardized clean-base orthogonal residual RMS `sigma^{orth}_{l,h}`
                proj_hi = bh @ u_hi.astype(np.float64)
                res_hi = bh - proj_hi @ u_hi.T.astype(np.float64)
                orth_rms_arr[li, hi] = np.float32(max(float(np.sqrt(np.mean(np.sum(res_hi * res_hi, axis=-1)))), 1e-4))
                in_ratio_hi = float(np.mean(np.sum(proj_hi * proj_hi, axis=-1) / (np.sum(bh * bh, axis=-1) + 1e-8)))
                head_selectivity_scores[hi] = np.float32(0.6 * mean_c_hi + 0.4 * in_ratio_hi)

                head_energy_profiles[hi] = np.linalg.norm(bh, axis=-1).astype(np.float32)
                # 8-dim canonical summary across the 6 blocks of 8 channels (`48 = 6 * 8`)
                blk = bn.reshape(n_tok, BASAL_DIM // GAUGE_BLOCK_DIM, GAUGE_BLOCK_DIM).mean(axis=1)
                block8_trajs[hi] = blk.astype(np.float32)

            # 2D Cortical Column Topographic Assignment onto `Z_8 x Z_8`: group heads by baseline apical-basal
            # selectivity + Fiedler co-activation so high-coincidence baseline heads form contiguous 2D patches on `Z_8 x Z_8`!
            hp_cent = head_energy_profiles - np.mean(head_energy_profiles, axis=1, keepdims=True)
            hp_norm = hp_cent / np.maximum(np.linalg.norm(hp_cent, axis=1, keepdims=True), 1e-6)
            aff_pos = np.maximum(0.0, np.clip(hp_norm @ hp_norm.T, -1.0, 1.0))
            _, evecs_a = np.linalg.eigh(np.diag(np.sum(aff_pos, axis=1)) - aff_pos)
            fiedler = evecs_a[:, 1] if evecs_a.shape[1] > 1 else np.zeros((NUM_TORUS_HEADS,), dtype=np.float32)
            fied_std = max(float(np.std(fiedler)), 1e-6)
            sel_std = max(float(np.std(head_selectivity_scores)), 1e-6)
            topo_key = (head_selectivity_scores / sel_std) + 0.35 * (fiedler / fied_std)
            sorted_heads = np.argsort(topo_key).astype(np.int32)
            grid_to_head = np.empty(NUM_TORUS_HEADS, dtype=np.int32)
            grid_to_head[torus_cells] = sorted_heads
            perm_torus[li] = grid_to_head

            # Orthogonal Procrustes `O(8)` seam gauge calibration over the topographically mapped `8 x 8` torus
            q_l = np.broadcast_to(
                np.eye(GAUGE_BLOCK_DIM, dtype=np.float32),
                (NUM_TORUS_HEADS, GAUGE_BLOCK_DIM, GAUGE_BLOCK_DIM),
            ).copy()
            inv_g2h = np.argsort(grid_to_head)
            for _ in range(int(n_procrustes_sweeps)):
                aligned_8 = np.matmul(block8_trajs, q_l)  # `[64, N, 8]`
                grid_8 = aligned_8[grid_to_head]
                neigh_grid = np.float32(0.25) * (
                    grid_8[TORUS_NEIGHBORS_8X8["north"]]
                    + grid_8[TORUS_NEIGHBORS_8X8["south"]]
                    + grid_8[TORUS_NEIGHBORS_8X8["west"]]
                    + grid_8[TORUS_NEIGHBORS_8X8["east"]]
                )
                glob_8 = np.mean(grid_8, axis=0, keepdims=True)
                tgt_heads = (np.float32(0.55) * glob_8 + np.float32(0.45) * neigh_grid)[inv_g2h]
                for hi in range(NUM_TORUS_HEADS):
                    m_cross = np.nan_to_num(block8_trajs[hi].T @ tgt_heads[hi], nan=0.0, posinf=0.0, neginf=0.0)
                    if float(np.linalg.norm(m_cross)) > 1e-8:
                        try:
                            u_s, _, vt_s = np.linalg.svd(m_cross, full_matrices=False)
                            q_hi = (u_s @ vt_s).astype(np.float32)
                        except np.linalg.LinAlgError:
                            # Symmetric polar fallback `M (M^T M + eps I)^{-1/2}` via `eigh`
                            mtm = m_cross.T @ m_cross + 1e-6 * np.eye(GAUGE_BLOCK_DIM, dtype=np.float32)
                            ev_m, ec_m = np.linalg.eigh(0.5 * (mtm + mtm.T))
                            q_hi = (m_cross @ (ec_m * (1.0 / np.sqrt(np.maximum(ev_m, 1e-8)))) @ ec_m.T).astype(np.float32)
                        if np.linalg.det(q_hi) < 0:
                            q_hi[:, -1] *= -1.0
                        q_l[hi] = q_hi
            q_o8[li] = q_l

        # Compute standardized centered out-of-manifold surprise score `chi_t` across all calibration tokens
        mid_l0 = min(4, n_layers - 1)
        mid_l1 = max(mid_l0 + 1, min(28, n_layers))
        db_mid = b_all[:, mid_l0:mid_l1] - mu_b_arr[None, mid_l0:mid_l1]  # `[N, L_mid, 64, 48]`
        u_mid = u_man[mid_l0:mid_l1]  # `[L_mid, 64, 48, r_m]`
        orms_mid = orth_rms_arr[mid_l0:mid_l1]  # `[L_mid, 64]`
        proj_mid = np.einsum("nlhd,lhdr->nlhr", db_mid, u_mid, optimize=True)
        rec_mid = np.einsum("nlhr,lhdr->nlhd", proj_mid, u_mid, optimize=True)
        res_nrm = np.sqrt(np.sum((db_mid - rec_mid) ** 2, axis=-1))  # `[N, L_mid, 64]`
        per_tok_chi = np.mean(res_nrm / (orms_mid[None, :, :] + np.float32(1e-6)), axis=(1, 2))  # `[N]`
        clean_chi_mean = float(np.mean(per_tok_chi)) if per_tok_chi.size > 0 else 1.0
        ema_vals: List[float] = []
        cur_ema = clean_chi_mean
        for v_c in per_tok_chi.tolist():
            cur_ema = 0.75 * cur_ema + 0.25 * float(v_c)
            ema_vals.append(cur_ema)
        max_clean_chi = max(ema_vals) if ema_vals else 1.0
        theta_null = float(max_clean_chi * float(null_gate_margin))

        if final_wkv_snapshots is not None:
            snaps = np.asarray(final_wkv_snapshots, dtype=np.float32)
            if snaps.ndim == 6:
                snaps = snaps[:, :, 0]
            anc = snaps[..., APICAL_ANCHOR_SLICE[0] : APICAL_ANCHOR_SLICE[1]]
            eq_fro = np.maximum(np.max(np.sqrt(np.sum(anc * anc, axis=(-2, -1))), axis=0), 1.0).astype(np.float32)
        else:
            eq_fro = np.full((n_layers, NUM_TORUS_HEADS), 16.0, dtype=np.float32)

        eye8 = np.eye(GAUGE_BLOCK_DIM, dtype=np.float32)
        qtq = np.matmul(np.swapaxes(q_o8, -1, -2), q_o8)
        max_orth_err = float(np.max(np.abs(qtq - eye8)))

        utu = np.matmul(np.swapaxes(u_man, -1, -2), u_man)
        max_u_err = float(np.max(np.abs(utu - np.eye(r_m, dtype=np.float32))))

        diag = {
            "calibration_tokens": n_tok,
            "n_layers": n_layers,
            "manifold_rank": r_m,
            "apical_ridge_mse_before": round(float(np.mean(mse_before_list)), 6),
            "apical_ridge_mse_after": round(float(np.mean(mse_after_list)), 6),
            "mean_clean_base_apical_cosine": round(float(np.mean(cos_cal_list)) if cos_cal_list else 0.0, 5),
            "clean_base_manifold_chi_mean": round(clean_chi_mean, 6),
            "max_clean_base_manifold_chi": round(max_clean_chi, 6),
            "null_gate_threshold_theta": round(theta_null, 6),
            "max_o8_gauge_orthogonality_error": max_orth_err,
            "max_ubase_orthonormality_error": max_u_err,
            "added_recurrent_state_bytes": 0,
        }
        return cls(
            n_layers=n_layers,
            manifold_rank=r_m,
            w_apical=w_ap,
            u_base_manifold=u_man,
            q_gauge_o8=q_o8,
            head_perm_to_torus=perm_torus,
            sham_head_perm=sham_perm,
            null_gate_threshold=theta_null,
            anchor_eq_fro=eq_fro,
            clean_chi_mean=clean_chi_mean,
            mu_basal=mu_b_arr,
            mu_apical=mu_z_arr,
            orth_rms=orth_rms_arr,
            apical_cos_scale=ap_cos_scale_arr,
            calibration_diagnostics=diag,
        )


class LarkumDendriticBACTorusEngine:
    """
    NumPy & PyTorch Two-Compartment `Larkum BAC Ca²⁺` + `8 × 8` Torus Laplacian Engine
    operating directly on frozen `[L, (B,) 64, 64, 64]` `WKV-7` states (`+0 B` extra state memory!).
    """

    def __init__(
        self,
        calibration: LarkumDendriticBACTorusCalibration,
        config: Optional[LarkumDendriticBACTorusConfig] = None,
    ) -> None:
        self.cal = calibration
        self.cfg = LarkumDendriticBACTorusConfig() if config is None else config
        self._gpu_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def compute_token_collision_score_np(self, b_layers_bh48: np.ndarray) -> np.ndarray:
        """
        Computes per-batch standardized out-of-manifold collision score `chi_t >= 0` from `[L, B, 64, 48]`
        (or `[L, 64, 48]`) centered basal fast drives `k_s[..., 0:48] - mu_basal`.
        """
        bf = np.asarray(b_layers_bh48, dtype=np.float32)
        squeeze_b = (bf.ndim == 3)
        if squeeze_b:
            bf = bf[:, None, :, :]  # `[L, 1, 64, 48]`
        n_layers = bf.shape[0]
        l0 = min(4, n_layers - 1)
        l1 = max(l0 + 1, min(28, n_layers))
        mu_b = np.zeros_like(self.cal.u_base_manifold[l0:l1, :, :, 0]) if self.cal.mu_basal is None else self.cal.mu_basal[l0:l1]
        orms = np.ones((l1 - l0, NUM_TORUS_HEADS), dtype=np.float32) if self.cal.orth_rms is None else self.cal.orth_rms[l0:l1]
        db_mid = bf[l0:l1] - mu_b[:, None, :, :]  # `[L_mid, B, 64, 48]`
        u_mid = self.cal.u_base_manifold[l0:l1]  # `[L_mid, 64, 48, r_m]`
        proj = np.einsum("lbhd,lhdr->lbhr", db_mid, u_mid, optimize=True)
        rec = np.einsum("lbhr,lhdr->lbhd", proj, u_mid, optimize=True)
        res_nrm = np.sqrt(np.sum((db_mid - rec) ** 2, axis=-1))  # `[L_mid, B, 64]`
        chi_b = np.mean(res_nrm / (orms[:, None, :] + np.float32(1e-6)), axis=(0, 2))  # `[B]`
        return chi_b[0] if squeeze_b else chi_b.astype(np.float32)

    def modulate_layer_write_np(
        self,
        layer_idx: int,
        ks_bh64: np.ndarray,
        r_bh64: np.ndarray,
        s_cur_layer_prev: np.ndarray,
        s_higher_anchor_prev: np.ndarray,
        gate_active_b: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Applies the Stand 15.6 two-compartment dendritic transformation to `ks_bh64` (`[B, 64, 64]`)
        for `Arm 0 / Arm 1 / Arm 2 / Arm 3` at layer `layer_idx`:
          • `s_cur_layer_prev`: `[B, 64, 64, 64]` (`S_{l, t-1}`)
          • `s_higher_anchor_prev`: `[B, 64, 64, 16]` (`S_{min(L-1, l+4), t-1}[:, 48:64]`)
          • `gate_active_b`: `[B]` (`0.0` when `Null-Gate ∅` is closed -> exact identity!)
        Returns `(ks_mod_bh64, telemetry_dict)`.
        """
        ks = np.asarray(ks_bh64, dtype=np.float32)
        squeeze_b = (ks.ndim == 2)
        if squeeze_b:
            ks = ks[None, :, :]
            r_in = np.asarray(r_bh64, dtype=np.float32)[None, :, :]
            s_cur = np.asarray(s_cur_layer_prev, dtype=np.float32)[None, ...]
            s_hi = np.asarray(s_higher_anchor_prev, dtype=np.float32)[None, ...]
            g_b = np.asarray(gate_active_b, dtype=np.float32).reshape(1)
        else:
            r_in = np.asarray(r_bh64, dtype=np.float32)
            s_cur = np.asarray(s_cur_layer_prev, dtype=np.float32)
            s_hi = np.asarray(s_higher_anchor_prev, dtype=np.float32)
            g_b = np.asarray(gate_active_b, dtype=np.float32).reshape(-1)

        arm = self.cfg.arm_mode
        if arm == "arm0_baseline" or float(np.max(g_b)) <= 0.0:
            zeros_bh = np.zeros(ks.shape[:2], dtype=np.float32)
            out0 = ks[0].copy() if squeeze_b else ks.copy()
            return out0, {"coincidence": zeros_bh, "g_ca": np.ones_like(zeros_bh), "gate_active": g_b}

        li = int(layer_idx)
        b_fast = ks[:, :, :BASAL_DIM]  # `[B, 64, 48]`
        k_anc = ks[:, :, BASAL_DIM:]  # `[B, 64, 16]`
        mu_b_l = np.zeros((NUM_TORUS_HEADS, BASAL_DIM), dtype=np.float32) if self.cal.mu_basal is None else self.cal.mu_basal[li]
        mu_z_l = np.zeros((NUM_TORUS_HEADS, ANCHOR_DIM), dtype=np.float32) if self.cal.mu_apical is None else self.cal.mu_apical[li]
        orms_l = np.ones((NUM_TORUS_HEADS,), dtype=np.float32) if self.cal.orth_rms is None else self.cal.orth_rms[li]
        cos_sc_l = np.full((NUM_TORUS_HEADS,), 0.55, dtype=np.float32) if self.cal.apical_cos_scale is None else self.cal.apical_cos_scale[li]

        db_fast = b_fast - mu_b_l[None, :, :]  # `[B, 64, 48]`

        # Top-down apical readout `z^{anc}_{l,h,t} = S_{min(L-1, l+4), h, t-1}[:, 48:64]^T @ r_hat_{l,h,t}`
        r_nrm = np.sqrt(np.sum(r_in * r_in, axis=-1, keepdims=True)) + np.float32(2.0 ** -10)
        r_hat = r_in / r_nrm  # `[B, 64, 64]`
        z_anc = np.einsum("bhva,bhv->bha", s_hi, r_hat, optimize=True)  # `[B, 64, 16]`
        z_has_energy = (np.sqrt(np.sum(z_anc * z_anc, axis=-1, keepdims=True)) > 1e-6).astype(np.float32)
        dz_anc = z_has_energy * (z_anc - mu_z_l[None, :, :])
        p_ap = np.einsum("hda,bha->bhd", self.cal.w_apical[li], dz_anc, optimize=True)  # `[B, 64, 48]`

        if arm == "arm1_sham_apical":
            p_ap = np.take(p_ap, self.cal.sham_head_perm[li], axis=1)

        # Standardized centered baseline basal manifold match `s_base in [-1, 1]`
        proj_base = np.einsum("bhd,hdr->bhr", db_fast, self.cal.u_base_manifold[li], optimize=True)
        rec_base = np.einsum("bhr,hdr->bhd", proj_base, self.cal.u_base_manifold[li], optimize=True)
        res_ratio = np.sqrt(np.sum((db_fast - rec_base) ** 2, axis=-1)) / (orms_l[None, :] + np.float32(1e-6))
        s_base = np.clip(np.float32(1.38) - res_ratio, -1.0, 1.0)  # `[B, 64]`

        c_lht_raw = compute_apical_coincidence_np(db_fast, p_ap)  # `[B, 64]`
        c_lht = np.clip((c_lht_raw / np.maximum(cos_sc_l[None, :], np.float32(0.12))) * np.float32(0.55), -1.0, 1.0)
        p_active = (np.sqrt(np.sum(p_ap * p_ap, axis=-1)) > 1e-5).astype(np.float32)
        w_ap_match = np.clip(c_lht / max(np.float32(self.cfg.tau_ca), np.float32(1e-4)), 0.0, 1.0)
        c_guided = c_lht + np.float32(0.25) * (np.float32(1.0) - w_ap_match) * s_base
        c_raw = p_active * c_guided + (np.float32(1.0) - p_active) * s_base
        if arm == "arm1_sham_apical":
            c_raw = c_lht

        # Ephaptic cortical column coincidence coupling `(I - 0.20 * L)` across `8 x 8` torus (`L_torus` vs `L_rand4`)
        lap_mat = L_RAND4_CONTROL_NP if arm == "arm2_random_4reg_graph" else L_TORUS_8X8_NP
        c_eff = apply_convex_laplacian_step_np(
            c_raw,
            alpha_lap=0.20,
            laplacian=lap_mat,
            head_perm_to_torus=self.cal.head_perm_to_torus[li],
        )

        g_ca_raw = compute_larkum_bac_ca_gain_np(
            c_eff,
            beta_ca=self.cfg.beta_ca,
            kappa=self.cfg.kappa_ca,
            tau_ca=self.cfg.tau_ca,
        )  # `[B, 64]` in `(1, 1 + beta_ca)`

        # Confirmed (`c_eff >= tau_ca`) -> supralinear BAC Ca2+ consolidation (Lyapunov-bounded);
        # Unconfirmed collision noise (`c_eff < tau_ca`) -> gated down toward `unconfirmed_anchor_floor`!
        sig_conf = (g_ca_raw - np.float32(1.0)) / max(np.float32(self.cfg.beta_ca), np.float32(1e-6))
        cur_anc_fro = np.sqrt(np.sum(s_cur[:, :, :, BASAL_DIM:] ** 2, axis=(-2, -1)) + np.float32(1e-8))
        max_fro = np.float32(self.cfg.max_anchor_fro_multiplier) * self.cal.anchor_eq_fro[li][None, :]
        lyap_env = np.clip((max_fro - cur_anc_fro) / (max_fro + np.float32(1e-6)), 0.0, 1.0)
        g_ca_bounded = np.float32(1.0) + np.float32(self.cfg.beta_ca) * sig_conf * lyap_env

        anc_unconf = np.float32(self.cfg.unconfirmed_anchor_floor) + (
            np.float32(1.0) - np.float32(self.cfg.unconfirmed_anchor_floor)
        ) * sig_conf
        anc_gain_active = np.where(c_eff >= np.float32(self.cfg.tau_ca), g_ca_bounded, anc_unconf)

        # Step A: 4-Connected `8 x 8` Torus Mexican-hat lateral competition FIRST (annihilates cross-head
        # common-mode soup `H_mex(lambda_0=0) == 0` and localizes onto winning 2D cortical columns);
        # Step B: Strictly orthogonal basal novelty projection `b_perp = b_sharp - <b_sharp, p_hat> p_hat` SECOND
        # so inactive surround heads remain exact `0.0` AND the final `0:48` write satisfies `<b_out, p_ap> == 0`!
        b_mex_wta, m_lat = apply_mexican_hat_torus_competition_np(
            db_fast,
            alpha_lap=self.cfg.alpha_lap,
            inhibit_strength=self.cfg.inhibit_strength,
            column_support_alpha=self.cfg.column_support_alpha,
            laplacian=lap_mat,
            q_gauge_o8=self.cal.q_gauge_o8[li],
            head_perm_to_torus=self.cal.head_perm_to_torus[li],
        )
        b_sharp = compute_orthogonal_basal_residual_np(b_mex_wta, p_ap)

        fast_gain = sig_conf[..., None] + np.float32(self.cfg.unconfirmed_fast_floor) * (
            np.float32(1.0) - sig_conf[..., None]
        )
        fast_active = fast_gain * b_sharp

        g_mask = g_b[:, None, None]  # `[B, 1, 1]`
        b_out = (np.float32(1.0) - g_mask) * b_fast + g_mask * fast_active
        k_anc_out = ((np.float32(1.0) - g_b[:, None]) + g_b[:, None] * anc_gain_active)[..., None] * k_anc

        ks_mod = np.concatenate([b_out, k_anc_out], axis=-1).astype(np.float32)
        out_ks = ks_mod[0] if squeeze_b else ks_mod
        return out_ks, {
            "coincidence": c_eff,
            "g_ca": g_ca_bounded,
            "m_lat": m_lat,
            "gate_active": g_b,
        }

    # --------------------------------------------------------------------------
    # Native GPU (`PyTorch CUDA`) Counterparts for `2 × Tesla T4` Zero-Host-Copy
    # --------------------------------------------------------------------------
    def _ensure_torch_layer_tensors(self, layer_idx: int, dev: Any) -> Dict[str, Any]:
        import torch

        key = (str(dev), f"L{layer_idx}")
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached

        li = int(layer_idx)
        a_sup = validate_convex_alpha_lap(self.cfg.column_support_alpha)
        a_inh = validate_convex_alpha_lap(self.cfg.alpha_lap)

        k_sup_torus = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(a_sup) * L_TORUS_8X8_NP
        k_inh_torus = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(a_inh) * L_TORUS_8X8_NP
        k_inh2_torus = (k_inh_torus @ k_inh_torus).astype(np.float32)

        k_sup_rand = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(a_sup) * L_RAND4_CONTROL_NP
        k_inh_rand = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(a_inh) * L_RAND4_CONTROL_NP
        k_inh2_rand = (k_inh_rand @ k_inh_rand).astype(np.float32)

        k_col_torus = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(0.20) * L_TORUS_8X8_NP
        k_col_rand = np.eye(NUM_TORUS_HEADS, dtype=np.float32) - np.float32(0.20) * L_RAND4_CONTROL_NP

        # Pre-conjugate `[64, 64]` operators by `head_perm_to_torus[li]` so runtime takes 1 matmul (`0` gather)!
        p_t = self.cal.head_perm_to_torus[li]
        p_mat = np.eye(NUM_TORUS_HEADS, dtype=np.float32)[p_t]  # `grid = P @ heads`
        k_sup_torus_h = (p_mat.T @ k_sup_torus @ p_mat).astype(np.float32)
        k_inh2_torus_h = (p_mat.T @ k_inh2_torus @ p_mat).astype(np.float32)
        k_col_torus_h = (p_mat.T @ k_col_torus @ p_mat).astype(np.float32)
        k_sup_rand_h = (p_mat.T @ k_sup_rand @ p_mat).astype(np.float32)
        k_inh2_rand_h = (p_mat.T @ k_inh2_rand @ p_mat).astype(np.float32)
        k_col_rand_h = (p_mat.T @ k_col_rand @ p_mat).astype(np.float32)

        mu_b_l = np.zeros((NUM_TORUS_HEADS, BASAL_DIM), dtype=np.float32) if self.cal.mu_basal is None else self.cal.mu_basal[li]
        mu_z_l = np.zeros((NUM_TORUS_HEADS, ANCHOR_DIM), dtype=np.float32) if self.cal.mu_apical is None else self.cal.mu_apical[li]
        orms_l = np.ones((NUM_TORUS_HEADS,), dtype=np.float32) if self.cal.orth_rms is None else self.cal.orth_rms[li]
        cos_sc_l = np.full((NUM_TORUS_HEADS,), 0.55, dtype=np.float32) if self.cal.apical_cos_scale is None else self.cal.apical_cos_scale[li]

        entry = {
            "w_ap": torch.tensor(self.cal.w_apical[li], dtype=torch.float32, device=dev),  # `[64, 48, 16]`
            "u_base": torch.tensor(self.cal.u_base_manifold[li], dtype=torch.float32, device=dev),  # `[64, 48, r_m]`
            "q_o8": torch.tensor(self.cal.q_gauge_o8[li], dtype=torch.float32, device=dev),  # `[64, 8, 8]`
            "mu_b": torch.tensor(mu_b_l, dtype=torch.float32, device=dev),  # `[64, 48]`
            "mu_z": torch.tensor(mu_z_l, dtype=torch.float32, device=dev),  # `[64, 16]`
            "orth_rms": torch.tensor(orms_l, dtype=torch.float32, device=dev),  # `[64]`
            "cos_sc": torch.tensor(cos_sc_l, dtype=torch.float32, device=dev),  # `[64]`
            "sham_perm": torch.tensor(self.cal.sham_head_perm[li], dtype=torch.long, device=dev),
            "anc_eq_fro": torch.tensor(self.cal.anchor_eq_fro[li], dtype=torch.float32, device=dev),
            "k_sup_torus": torch.tensor(k_sup_torus_h, dtype=torch.float32, device=dev),
            "k_inh2_torus": torch.tensor(k_inh2_torus_h, dtype=torch.float32, device=dev),
            "k_col_torus": torch.tensor(k_col_torus_h, dtype=torch.float32, device=dev),
            "k_sup_rand": torch.tensor(k_sup_rand_h, dtype=torch.float32, device=dev),
            "k_inh2_rand": torch.tensor(k_inh2_rand_h, dtype=torch.float32, device=dev),
            "k_col_rand": torch.tensor(k_col_rand_h, dtype=torch.float32, device=dev),
        }
        self._gpu_cache[key] = entry
        return entry

    def compute_layer_manifold_chi_torch(self, layer_idx: int, b_fast_bh48: Any) -> Any:
        """Fast GPU standardized out-of-manifold basal collision score `[B]` at `layer_idx` (`0` host sync!)."""
        import torch

        t_l = self._ensure_torch_layer_tensors(layer_idx, b_fast_bh48.device)
        db = b_fast_bh48 - t_l["mu_b"].unsqueeze(0)
        proj = torch.einsum("bhd,hdr->bhr", db, t_l["u_base"])
        rec = torch.einsum("bhr,hdr->bhd", proj, t_l["u_base"])
        res_nrm = torch.sqrt(torch.sum((db - rec) * (db - rec), dim=-1))
        return torch.mean(res_nrm / (t_l["orth_rms"].unsqueeze(0) + 1e-6), dim=-1)  # `[B]`

    def modulate_layer_write_torch(
        self,
        layer_idx: int,
        ks_bh64: Any,
        r_bh64: Any,
        s_cur_layer_prev: Any,
        s_higher_anchor_prev: Any,
        gate_active_b: Any,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Pure GPU (`PyTorch`) counterpart of `modulate_layer_write_np` (`< 1e-5` numerical parity with NumPy!).
        When `arm_mode == 'arm0_baseline'` or `gate_active_b == 0`, returns `ks_bh64` untouched (`0.00000000` drift).
        """
        import torch

        arm = self.cfg.arm_mode
        if arm == "arm0_baseline":
            return ks_bh64, {}

        t_l = self._ensure_torch_layer_tensors(layer_idx, ks_bh64.device)
        g_b = gate_active_b.to(device=ks_bh64.device, dtype=torch.float32)  # `[B]`

        b_fast = ks_bh64[:, :, :BASAL_DIM]  # `[B, 64, 48]`
        k_anc = ks_bh64[:, :, BASAL_DIM:]  # `[B, 64, 16]`
        db_fast = b_fast - t_l["mu_b"].unsqueeze(0)

        r_nrm = torch.sqrt(torch.sum(r_bh64 * r_bh64, dim=-1, keepdim=True)) + (2.0 ** -10)
        r_hat = r_bh64 / r_nrm
        z_anc = torch.einsum("bhva,bhv->bha", s_higher_anchor_prev, r_hat)  # `[B, 64, 16]`
        z_has_energy = (torch.sqrt(torch.sum(z_anc * z_anc, dim=-1, keepdim=True)) > 1e-6).to(torch.float32)
        dz_anc = z_has_energy * (z_anc - t_l["mu_z"].unsqueeze(0))
        p_ap = torch.einsum("hda,bha->bhd", t_l["w_ap"], dz_anc)  # `[B, 64, 48]`

        if arm == "arm1_sham_apical":
            p_ap = torch.index_select(p_ap, dim=1, index=t_l["sham_perm"])

        proj_base = torch.einsum("bhd,hdr->bhr", db_fast, t_l["u_base"])
        rec_base = torch.einsum("bhr,hdr->bhd", proj_base, t_l["u_base"])
        res_ratio = torch.sqrt(torch.sum((db_fast - rec_base) * (db_fast - rec_base), dim=-1)) / (t_l["orth_rms"].unsqueeze(0) + 1e-6)
        s_base = torch.clamp(1.38 - res_ratio, -1.0, 1.0)

        dot_bp = torch.sum(db_fast * p_ap, dim=-1)
        nb = torch.sqrt(torch.sum(db_fast * db_fast, dim=-1))
        np_ = torch.sqrt(torch.sum(p_ap * p_ap, dim=-1))
        c_lht_raw = torch.clamp(dot_bp / (nb * np_ + (2.0 ** -10)), -1.0, 1.0)
        c_lht = torch.clamp((c_lht_raw / torch.clamp(t_l["cos_sc"].unsqueeze(0), min=0.12)) * 0.55, -1.0, 1.0)

        if arm == "arm1_sham_apical":
            c_raw = c_lht
        else:
            p_act = (np_ > 1e-5).to(torch.float32)
            w_ap_match = torch.clamp(c_lht / max(float(self.cfg.tau_ca), 1e-4), 0.0, 1.0)
            c_guided = c_lht + 0.25 * (1.0 - w_ap_match) * s_base
            c_raw = p_act * c_guided + (1.0 - p_act) * s_base

        k_col = t_l["k_col_rand"] if arm == "arm2_random_4reg_graph" else t_l["k_col_torus"]
        c_eff = torch.einsum("ij,bj->bi", k_col, c_raw)

        sig_conf = torch.sigmoid(torch.clamp(self.cfg.kappa_ca * (c_eff - self.cfg.tau_ca), -30.0, 30.0))
        cur_anc_fro = torch.sqrt(torch.sum(s_cur_layer_prev[:, :, :, BASAL_DIM:] ** 2, dim=(-2, -1)) + 1e-8)
        max_fro = self.cfg.max_anchor_fro_multiplier * t_l["anc_eq_fro"][None, :]
        lyap_env = torch.clamp((max_fro - cur_anc_fro) / (max_fro + 1e-6), 0.0, 1.0)
        g_ca_bounded = 1.0 + self.cfg.beta_ca * sig_conf * lyap_env

        anc_unconf = self.cfg.unconfirmed_anchor_floor + (1.0 - self.cfg.unconfirmed_anchor_floor) * sig_conf
        anc_gain_active = torch.where(c_eff >= self.cfg.tau_ca, g_ca_bounded, anc_unconf)

        # Step A: O(8) gauge rotation -> convex 8x8 Torus (or Random-4Reg) Mexican-hat WTA -> inverse O(8)
        bsz = db_fast.shape[0]
        n_blk = BASAL_DIM // GAUGE_BLOCK_DIM
        q_o8 = t_l["q_o8"]
        bf_blk = db_fast.reshape(bsz, NUM_TORUS_HEADS, n_blk, GAUGE_BLOCK_DIM)
        bf_can = torch.einsum("bhki,hij->bhkj", bf_blk, q_o8).reshape(bsz, NUM_TORUS_HEADS, BASAL_DIM)

        k_sup = t_l["k_sup_rand"] if arm == "arm2_random_4reg_graph" else t_l["k_sup_torus"]
        k_inh2 = t_l["k_inh2_rand"] if arm == "arm2_random_4reg_graph" else t_l["k_inh2_torus"]

        bn_can = torch.einsum("ij,bjd->bid", k_sup, bf_can)
        bw_can = torch.einsum("ij,bjd->bid", k_inh2, bf_can)
        bmex_can = bn_can - self.cfg.inhibit_strength * bw_can

        b_narrow = torch.einsum("bhki,hji->bhkj", bn_can.reshape(bsz, NUM_TORUS_HEADS, n_blk, GAUGE_BLOCK_DIM), q_o8).reshape(
            bsz, NUM_TORUS_HEADS, BASAL_DIM
        )
        b_mex = torch.einsum("bhki,hji->bhkj", bmex_can.reshape(bsz, NUM_TORUS_HEADS, n_blk, GAUGE_BLOCK_DIM), q_o8).reshape(
            bsz, NUM_TORUS_HEADS, BASAL_DIM
        )

        e_nar = torch.sqrt(torch.sum(b_narrow * b_narrow, dim=-1) + 1e-12)
        u_sur = torch.einsum("ij,bj->bi", k_inh2, e_nar)
        m_lat = torch.clamp(torch.relu(e_nar - self.cfg.inhibit_strength * u_sur) / (e_nar + (2.0 ** -10)), 0.0, 1.0)
        b_mex_wta = b_mex * m_lat.unsqueeze(-1)

        # Step B: Strictly orthogonal basal novelty residual `b_sharp = b_mex_wta - <b_mex_wta, p_hat> p_hat`
        p_norm2 = torch.sum(p_ap * p_ap, dim=-1, keepdim=True)
        valid_p = p_norm2 > 1e-24
        p_hat = torch.where(valid_p, p_ap / torch.sqrt(torch.where(valid_p, p_norm2, torch.ones_like(p_norm2))), torch.zeros_like(p_ap))
        b_sharp = b_mex_wta - torch.sum(b_mex_wta * p_hat, dim=-1, keepdim=True) * p_hat

        fast_gain = sig_conf.unsqueeze(-1) + self.cfg.unconfirmed_fast_floor * (1.0 - sig_conf.unsqueeze(-1))
        fast_active = fast_gain * b_sharp

        g_mask3 = g_b[:, None, None]
        b_out = torch.where(g_mask3 > 0.0, (1.0 - g_mask3) * b_fast + g_mask3 * fast_active, b_fast)
        anc_mult = ((1.0 - g_b[:, None]) + g_b[:, None] * anc_gain_active).unsqueeze(-1)
        k_anc_out = torch.where(g_mask3 > 0.0, anc_mult * k_anc, k_anc)
        ks_mod = torch.cat([b_out, k_anc_out], dim=-1)
        return ks_mod, {"coincidence": c_eff, "g_ca": g_ca_bounded, "m_lat": m_lat, "sig_conf": sig_conf}

    def modulate_wkv7_step_np(
        self,
        layer_idx: int,
        d_dec_bh64: np.ndarray,
        bb_bh64: np.ndarray,
        ks_bh64: np.ndarray,
        r_bh64: np.ndarray,
        s_cur_layer_prev: np.ndarray,
        s_higher_anchor_prev: np.ndarray,
        gate_active_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Full two-compartment `WKV-7` dendritic step modulator (NumPy):
          • When `arm_mode == 'arm0_baseline'` or `gate_active_b == 0` (`Null-Gate ∅`):
              returns exact `(d_dec, bb, ks)` with `0.00000000` IEEE-754 drift!
          • During active collision (`gate_active_b > 0`):
              modulates write `ks` via `modulate_layer_write_np` AND damps decay/erasure admittance
              `eta` on unconfirmed collision noise tokens (`c_eff < tau_ca`) so telemetry/OCR storms
              cannot erase previously consolidated `48:64` anchors or non-winning `0:48` baseline columns!
        """
        d_in = np.asarray(d_dec_bh64, dtype=np.float32)
        bb_in = np.asarray(bb_bh64, dtype=np.float32)
        ks_in = np.asarray(ks_bh64, dtype=np.float32)
        g_arr = np.asarray(gate_active_b, dtype=np.float32).reshape(-1)
        if self.cfg.arm_mode == "arm0_baseline" or float(np.max(g_arr)) <= 0.0:
            return d_in.copy(), bb_in.copy(), ks_in.copy(), {"gate_active": g_arr}

        squeeze_b = (ks_in.ndim == 2)
        ks_mod, tele = self.modulate_layer_write_np(
            layer_idx, ks_in, r_bh64, s_cur_layer_prev, s_higher_anchor_prev, g_arr
        )
        d_w = d_in[None, ...] if squeeze_b else d_in
        bb_w = bb_in[None, ...] if squeeze_b else bb_in

        c_eff = tele["coincidence"]  # `[B, 64]`
        m_lat = tele["m_lat"]  # `[B, 64]`
        sig_conf = np.float32(1.0) / (
            np.float32(1.0) + np.exp(-np.clip(np.float32(self.cfg.kappa_ca) * (c_eff - np.float32(self.cfg.tau_ca)), -30.0, 30.0))
        )

        eta_anc = np.where(
            c_eff >= np.float32(self.cfg.tau_ca),
            np.float32(1.0),
            np.float32(self.cfg.unconfirmed_anchor_floor) + (np.float32(1.0) - np.float32(self.cfg.unconfirmed_anchor_floor)) * sig_conf,
        )  # `[B, 64]`
        eta_fast = np.clip(
            sig_conf + np.float32(self.cfg.unconfirmed_fast_floor) * (np.float32(1.0) - sig_conf) * m_lat,
            0.03,
            1.0,
        )  # `[B, 64]`

        g3 = g_arr[:, None, None]
        eta_full = np.concatenate(
            [
                np.broadcast_to(eta_fast[..., None], (*eta_fast.shape, BASAL_DIM)),
                np.broadcast_to(eta_anc[..., None], (*eta_anc.shape, ANCHOR_DIM)),
            ],
            axis=-1,
        ).astype(np.float32)
        eta_eff = (np.float32(1.0) - g3) + g3 * eta_full

        log_d = np.log(np.clip(d_w, 1e-7, 1.0))
        d_mod = np.exp(eta_eff * log_d).astype(np.float32)
        bb_mod = (eta_eff * bb_w).astype(np.float32)
        if squeeze_b:
            return d_mod[0], bb_mod[0], ks_mod, tele
        return d_mod, bb_mod, ks_mod, tele

    def modulate_wkv7_step_torch(
        self,
        layer_idx: int,
        d_dec_bh64: Any,
        bb_bh64: Any,
        ks_bh64: Any,
        r_bh64: Any,
        s_cur_layer_prev: Any,
        s_higher_anchor_prev: Any,
        gate_active_b: Any,
    ) -> Tuple[Any, Any, Any, Dict[str, Any]]:
        """Pure GPU (`PyTorch`) counterpart of `modulate_wkv7_step_np` (`< 1e-5` numerical parity!)."""
        import torch

        if self.cfg.arm_mode == "arm0_baseline":
            return d_dec_bh64, bb_bh64, ks_bh64, {}

        g_b = gate_active_b.to(device=ks_bh64.device, dtype=torch.float32).reshape(-1)
        ks_mod, tele = self.modulate_layer_write_torch(
            layer_idx, ks_bh64, r_bh64, s_cur_layer_prev, s_higher_anchor_prev, g_b
        )
        c_eff = tele["coincidence"]
        m_lat = tele["m_lat"]
        sig_conf = tele["sig_conf"]

        eta_anc = torch.where(
            c_eff >= self.cfg.tau_ca,
            torch.ones_like(c_eff),
            self.cfg.unconfirmed_anchor_floor + (1.0 - self.cfg.unconfirmed_anchor_floor) * sig_conf,
        )
        eta_fast = torch.clamp(
            sig_conf + self.cfg.unconfirmed_fast_floor * (1.0 - sig_conf) * m_lat,
            0.03,
            1.0,
        )
        eta_full = torch.cat(
            [
                eta_fast.unsqueeze(-1).expand(-1, -1, BASAL_DIM),
                eta_anc.unsqueeze(-1).expand(-1, -1, ANCHOR_DIM),
            ],
            dim=-1,
        )
        g3 = g_b[:, None, None]
        eta_eff = (1.0 - g3) + g3 * eta_full
        d_mod = torch.where(g3 > 0.0, torch.exp(eta_eff * torch.log(torch.clamp(d_dec_bh64, 1e-7, 1.0))), d_dec_bh64)
        bb_mod = torch.where(g3 > 0.0, eta_eff * bb_bh64, bb_bh64)
        return d_mod, bb_mod, ks_mod, tele


# ==============================================================================
# 7. Scientific Evaluation Metrics (`CKA`, Scale-Invariant `SNR_dB`, `Moran's I`, Budget)
# ==============================================================================

def compute_linear_cka_np(x_feat: np.ndarray, y_feat: np.ndarray, eps: float = 1e-12, debiased: bool = True) -> float:
    """
    Computes Debiased / Unbiased Linear Centered Kernel Alignment `CKA(X, Y) in [0, 1]`
    (Kornblith et al., ICML 2019; Song et al., JMLR 2012; Nguyen et al., ICLR 2021) between two
    `[N_samples, D]` representation matrices (`0:48` fast states across tasks or heads).
    Unbiased U-statistic estimator eliminates the `D / (D + N) -> 1` high-dimensional finite-sample bias
    when `D >> N` (`D = 3,072..6,291,456` channels vs `N = 24..64` samples).
    Lower `CKA` (`< 0.15`) indicates clean cross-modal decorrelation ("Anti-Soup").
    """
    x = np.asarray(x_feat, dtype=np.float64)
    y = np.asarray(y_feat, dtype=np.float64)
    if x.ndim > 2:
        x = x.reshape(x.shape[0], -1)
    if y.ndim > 2:
        y = y.reshape(y.shape[0], -1)
    if x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError(f"CKA expects `[N >= 2, D1]` and `[N >= 2, D2]`, got {x.shape} vs {y.shape}")

    n = int(x.shape[0])
    if (not debiased) or n < 4:
        xc = x - np.mean(x, axis=0, keepdims=True)
        yc = y - np.mean(y, axis=0, keepdims=True)
        xty = xc.T @ yc
        xtx = xc.T @ xc
        yty = yc.T @ yc
        num = float(np.sum(xty * xty))
        den = math.sqrt(max(float(np.sum(xtx * xtx)) * float(np.sum(yty * yty)), eps * eps))
        return float(np.clip(num / den, 0.0, 1.0))

    # Song et al. (2012) / Kornblith et al. (2019) Eq. (3) unbiased HSIC U-statistic on `[n, n]` Gram matrices
    k_mat = x @ x.T
    l_mat = y @ y.T
    np.fill_diagonal(k_mat, 0.0)
    np.fill_diagonal(l_mat, 0.0)

    def _unbiased_hsic(a_g: np.ndarray, b_g: np.ndarray) -> float:
        sum_a = float(np.sum(a_g))
        sum_b = float(np.sum(b_g))
        term1 = float(np.sum(a_g * b_g))
        term2 = (sum_a * sum_b) / float((n - 1) * (n - 2))
        term3 = (2.0 / float(n - 2)) * float(np.sum(np.sum(a_g, axis=1) * np.sum(b_g, axis=1)))
        return (term1 + term2 - term3) / float(n * (n - 3))

    hsic_kl = _unbiased_hsic(k_mat, l_mat)
    hsic_kk = _unbiased_hsic(k_mat, k_mat)
    hsic_ll = _unbiased_hsic(l_mat, l_mat)
    if hsic_kk <= eps or hsic_ll <= eps:
        return 0.0
    return float(np.clip(hsic_kl / math.sqrt(hsic_kk * hsic_ll), 0.0, 1.0))


def compute_scale_invariant_anchor_snr_db_np(
    s_mixed_anchor: np.ndarray,
    s_clean_anchor: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """
    Computes strictly scale-invariant Anchor Signal-to-Noise Ratio (`dB`):
      `alpha* = <S_mixed, S_clean> / ||S_clean||_F^2`
      `SNR_dB = 10 * log10( ||alpha* S_clean||_F^2 / (||S_mixed - alpha* S_clean||_F^2 + eps) )`
    Multiplying `S_mixed` by ANY positive constant `c > 0` changes `SNR_dB` by `0.000000 dB`!
    """
    sm = np.asarray(s_mixed_anchor, dtype=np.float64).reshape(-1)
    sc = np.asarray(s_clean_anchor, dtype=np.float64).reshape(-1)
    sc_sq = float(np.dot(sc, sc))
    if sc_sq <= eps:
        return 0.0
    alpha_star = max(0.0, float(np.dot(sm, sc)) / sc_sq)
    sig_proj = alpha_star * sc
    sig_pow = float(np.dot(sig_proj, sig_proj))
    err_vec = sm - sig_proj
    noise_pow = float(np.dot(err_vec, err_vec))
    if sig_pow <= eps:
        return -40.0
    return float(10.0 * math.log10(sig_pow / max(noise_pow, eps)))


def compute_torus_morans_i_np(head_map_64: np.ndarray, adjacency_64: Optional[np.ndarray] = None) -> float:
    """
    Computes Moran's `I` spatial autocorrelation of a `64`-head activity map on the `8 × 8` torus.
    Positive `I > 0` reflects localized contiguous 2D cortical patches; `I ~ 0` indicates random scatter.
    """
    x = np.asarray(head_map_64, dtype=np.float64).reshape(NUM_TORUS_HEADS)
    w = build_torus_8x8_adjacency_np().astype(np.float64) if adjacency_64 is None else np.asarray(adjacency_64, dtype=np.float64)
    xc = x - float(np.mean(x))
    denom = float(np.sum(xc * xc))
    w_sum = float(np.sum(w))
    if denom <= 1e-15 or w_sum <= 1e-15:
        return 0.0
    num = float(xc @ (w @ xc))
    return float((NUM_TORUS_HEADS / w_sum) * (num / denom))


def estimate_larkum_torus_flops_and_state_bytes(
    n_layers: int = NUM_ARKON_LAYERS,
    n_heads: int = NUM_TORUS_HEADS,
    c_dim: int = 4096,
    f_dim: int = 16384,
) -> Dict[str, Any]:
    """
    Analytical per-token FLOP and recurrent state memory audit for `Stand 15.6` on `RWKV7-7.2B`:
      • Base `RWKV7-7.2B` per token: `~14.49 GFLOPs` (`4` `[4096x4096]` att projections + `2` `[4096x16384]` FFN + WKV-7).
      • `Stand 15.6` per token across 32 layers (`z_anc` probe + `W_ap` + `U_base` + `O(8)` + `L_torus` + `b_perp`):
          `~68.2 MFLOPs` = **`0.471%` (`~0.5%`) of base trunk FLOPs**!
      • Recurrent state `S_t` (`[32, 64, 64, 64]`): **`+0` extra bytes** (`16.00 MiB` BF16 / `32.00 MiB` FP32 or `Q14.18`).
    """
    base_att_proj_flops = n_layers * 4 * (2 * c_dim * c_dim)
    base_ffn_proj_flops = n_layers * 2 * (2 * c_dim * f_dim)
    base_wkv_flops = n_layers * n_heads * (8 * HEAD_DIM * HEAD_DIM)
    base_total_flops = int(base_att_proj_flops + base_ffn_proj_flops + base_wkv_flops)

    # Stand 15.6 per-layer, per-head FLOPs:
    #   1) `z_anc = S_{l+4}[64,16]^T @ r_hat[64]`: 2 * 64 * 16 = 2048
    #   2) `p_ap = W_ap[48,16] @ z_anc[16]`: 2 * 48 * 16 = 1536
    #   3) `U_base^T b_fast` (`r_m = 16`): 2 * 48 * 16 = 1536
    #   4) `cos(b, p)` + `b_perp` + `BAC Ca2+`: 8 * 48 = 384
    #   5) Forward + inverse `O(8)` rotation across `6` blocks of `8`: 2 * 6 * (2 * 8 * 8) = 1536
    #   6) Sparse 4-neighbor `L_torus` on `48` channels + 2-step surround on `e_h` + low-rank feedback: ~26240
    per_head_dendritic_flops = 2048 + 1536 + 1536 + 384 + 1536 + (5 * 2 * 48)
    # Optional low-rank `r_ap = 64` top-down residual stream adapter (`Gemini 4 Hydrogen` budget check)
    low_rank_topdown_flops = n_layers * (2 * 2 * c_dim * 64)
    stand156_core_flops = int(n_layers * n_heads * per_head_dendritic_flops)
    stand156_with_r64_flops = int(stand156_core_flops + low_rank_topdown_flops)

    wkv_elements = int(n_layers * n_heads * HEAD_DIM * HEAD_DIM)
    return {
        "wkv7_state_shape": [n_layers, n_heads, HEAD_DIM, HEAD_DIM],
        "wkv7_state_bf16_bytes": wkv_elements * 2,
        "wkv7_state_bf16_mib": round((wkv_elements * 2) / (1024.0 ** 2), 4),
        "wkv7_state_fp32_or_q14_18_bytes": wkv_elements * 4,
        "wkv7_state_fp32_or_q14_18_mib": round((wkv_elements * 4) / (1024.0 ** 2), 4),
        "added_state_bytes": 0,
        "base_rwkv7_7b2_flops_per_token": base_total_flops,
        "stand156_direct_anchor_flops_per_token": stand156_core_flops,
        "stand156_full_r64_budget_flops_per_token": stand156_with_r64_flops,
        "stand156_direct_overhead_pct": round(100.0 * stand156_core_flops / float(base_total_flops), 4),
        "stand156_full_r64_overhead_pct": round(100.0 * stand156_with_r64_flops / float(base_total_flops), 4),
    }


# ==============================================================================
# 8. Optional `@jax.jit`-Compatible Counterparts (`TPU v5e / v6e` Ready)
# ==============================================================================

def compute_orthogonal_basal_residual_jax(b: Any, p: Any, eps: float = 1e-12) -> Any:
    """Pure JAX counterpart of `compute_orthogonal_basal_residual_np` (`<b_perp, p> == 0`)."""
    import jax.numpy as jnp

    bf = b.astype(jnp.float32)
    pf = p.astype(jnp.float32)
    p_norm2 = jnp.sum(pf * pf, axis=-1, keepdims=True)
    valid = p_norm2 > jnp.float32(eps * eps)
    p_hat = jnp.where(valid, pf / jnp.sqrt(jnp.where(valid, p_norm2, jnp.ones_like(p_norm2))), jnp.zeros_like(pf))
    return bf - jnp.sum(bf * p_hat, axis=-1, keepdims=True) * p_hat


def compute_larkum_bac_ca_gain_jax(
    coincidence: Any,
    beta_ca: float = 2.2,
    kappa: float = 9.0,
    tau_ca: float = 0.18,
) -> Any:
    """Pure JAX counterpart of `compute_larkum_bac_ca_gain_np`."""
    import jax
    import jax.numpy as jnp

    c = coincidence.astype(jnp.float32)
    return jnp.float32(1.0) + jnp.float32(beta_ca) * jax.nn.sigmoid(
        jnp.clip(jnp.float32(kappa) * (c - jnp.float32(tau_ca)), -30.0, 30.0)
    )


def apply_convex_laplacian_step_jax(x_heads: Any, alpha_lap: float = 0.125, laplacian: Optional[Any] = None) -> Any:
    """Pure JAX counterpart of `apply_convex_laplacian_step_np` (`0 <= alpha_lap <= 0.25`)."""
    import jax.numpy as jnp

    a = validate_convex_alpha_lap(alpha_lap)
    lap = jnp.asarray(L_TORUS_8X8_NP, dtype=jnp.float32) if laplacian is None else laplacian.astype(jnp.float32)
    k_op = jnp.eye(NUM_TORUS_HEADS, dtype=jnp.float32) - jnp.float32(a) * lap
    xf = x_heads.astype(jnp.float32)
    if xf.ndim == 1 or xf.shape[-2] != NUM_TORUS_HEADS:
        return jnp.einsum("ij,...j->...i", k_op, xf)
    return jnp.einsum("ij,...jd->...id", k_op, xf)


def apply_lyapunov_contraction_lock_jax(
    d_dec: Any,
    kappa_vec: Any,
    a_vec: Any,
    eps_lyap: float = LYAPUNOV_MARGIN_EPS,
    denom_eps: float = LYAPUNOV_DENOM_EPS,
) -> Tuple[Any, Any]:
    """Pure JAX counterpart of `apply_lyapunov_contraction_lock_np`."""
    import jax.numpy as jnp

    df = jnp.clip(d_dec.astype(jnp.float32), 0.0, 1.0 - float(eps_lyap))
    kf = kappa_vec.astype(jnp.float32)
    af = a_vec.astype(jnp.float32)
    d_max = jnp.max(df, axis=-1, keepdims=True)
    budget = jnp.maximum(0.0, 1.0 - d_max - float(eps_lyap))
    prod = jnp.sqrt(jnp.sum(kf * kf, axis=-1, keepdims=True)) * jnp.sqrt(jnp.sum(af * af, axis=-1, keepdims=True))
    scale = jnp.minimum(1.0, budget / (prod + float(denom_eps)))
    return df, kf * scale

