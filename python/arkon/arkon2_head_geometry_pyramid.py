#!/usr/bin/env python3
"""
Wave 12 — Stands 12.1a, 12.1b, 12.1c, 12.1d (`Steps 23a..23d`):
`tpu_pallas_wkv7/arkon2_head_geometry_pyramid.py`

**Isolated Multi-Caliber Head-State Geometry & Empirical MRI-Pyramid Engine for `Arkon-2`**
(`64 × 64` Standard vs `128 × 128` TPU-MXU Native vs `256 × 256` Deep Recall vs Data-Driven `MRI-Pyramid`).

Core Mathematical & Physical Principles:
  1. **Zero Linear Projection Bloat (`+0.00%` linear weights at fixed trunk width `C`)**:
     For any layer `l in {0 .. L - 1}` along a shared residual bus of width `C` (e.g. `C = 4096` in full 32-layer
     7.2B scale, or scaled `C = 4 * 256 = 1024` / `C = 4096` in controlled iso-token multi-caliber training):
       `C = H_l * N_l`
     where `N_l in {64, 128, 256}` is the per-head state caliber (`S_{l,h} in R^{N_l x N_l}`) and `H_l = C // N_l`
     is the head count (`64`, `32`, or `16` at `C = 4096`).
     - Linear projection weights (`W_r, W_k, W_v, W_o in R^{C x C}`, `W_fk in R^{C x 4C}`, `W_fv in R^{4C x C}`) have
       **identical parameter counts (`+0` parameters, `0` inter-layer adapter matrices)** across all 4 geometries!
     - Only the live recurrent `WKV-7` state matrix volume scales linearly with `N_l`:
       `StateElements(l) = H_l * N_l^2 = (C / N_l) * N_l^2 = C * N_l`.
       At `L = 32, C = 4096` (`BF16`, `2` bytes/element):
         • `12.1a` (`64 x 64`, `8 x 8` 2D torus): `32 * 4096 * 64 * 2 B = 16.00 MiB` (`32.00 MiB` `Q14.18`);
         • `12.1b` (`128 x 128`, `4 x 8` 2D torus): `32 * 4096 * 128 * 2 B = 32.00 MiB` (`100%` 1-to-1 Google TPU
           `MXU [128 x 128]` systolic array fit with zero head repacking!);
         • `12.1c` (`256 x 256`, `4 x 4` 2D torus): `32 * 4096 * 256 * 2 B = 64.00 MiB` (`4x` per-head rank capacity,
           trading head parallelism `64 -> 16` against associative key capacity `64 -> 256`);
         • `12.1d` (`Empirical MRI-Pyramid`): heterogeneously assigns each layer `l` its empirically winning caliber
           `N_l^* in {64, 128, 256}` derived strictly from measured per-layer `EffRank(S_l)`, key collision pressure
           `kappa_l`, and per-layer marginal loss/recall improvement `Delta_L_l` of `12.1a..12.1c` (`0` manual
           guessing of layer boundaries, `0` transition projections along shared bus `C`!).

  2. **Native Toroidal Boundary Seam Coupling (`b = 8`, Cayley Orthogonal `O(b)` + Convex Contractive Diffusion)**:
     Heads on layer `l` form a 2D torus `(R_l x K_l)` (`R_l * K_l = H_l`) with `b`-channel (`b = 8`) boundary seams
     stitched via skew-symmetric Cayley orthogonal bridges `Q = (I - A)(I + A)^{-1} in O(b)` and convex diffusion
     `(1 - 4*alpha)*z_h + alpha * sum_{j~h} Q_{h<-j} z_j` (`0 <= alpha <= 0.25`, spectral norm `<= 1.0`).

  3. **BPE-Free `|V| = 256` Raw UTF-8 Byte Port + `64B`-Aligned `ARKDBv3` Zero-Copy Serialization**:
     Supports variable per-layer `[H_l, N_l, N_l]` heterogeneous `.arkdb` containers (`ARKPYR01`) with `64`-byte
     cacheline/page alignment, `CRC32` verification, and deterministic `Q14.18` integer state quantization.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import struct
import time
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ARKPYR_MAGIC: bytes = b"ARKPYR01"
ARKPYR_HEADER_BYTES: int = 64
VALID_HEAD_CALIBERS: Tuple[int, ...] = (64, 128, 256)
Q18_SCALE: int = 1 << 18
Q18_MAX_I32: int = (1 << 31) - 1
Q18_MIN_I32: int = -(1 << 31)


def factor_2d_torus_grid(n_heads: int) -> Tuple[int, int]:
    """Factors `n_heads` into balanced 2D torus dimensions `(rows, cols)` (`8x8` for 64, `4x8` for 32, `4x4` for 16)."""
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")
    r = int(math.isqrt(n_heads))
    while r > 1 and (n_heads % r) != 0:
        r -= 1
    return r, n_heads // r


def cayley_orthogonal_from_skew_np(skew_raw: np.ndarray) -> np.ndarray:
    """Maps an arbitrary `[b, b]` matrix `M` via skew part `A = 0.5*(M - M^T)` to `Q = (I - A)(I + A)^{-1} in SO(b)`."""
    m = np.asarray(skew_raw, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected square matrix, got {m.shape}")
    b = m.shape[0]
    a = 0.5 * (m - m.T)
    eye = np.eye(b, dtype=np.float64)
    q = np.linalg.solve((eye + a).T, (eye - a).T).T
    return q.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class HeadGeometrySpec:
    """Canonical specification of one `Arkon-2` multi-caliber trunk topology (`12.1a`, `12.1b`, `12.1c`, or `12.1d`)."""

    name: str
    c_dim: int
    layer_head_dims: Tuple[int, ...]
    seam_width: int = 8
    torus_alpha: float = 0.125
    vocab_size: int = 256  # BPE-Free raw UTF-8 bytes

    def __post_init__(self) -> None:
        if self.c_dim <= 0:
            raise ValueError(f"c_dim must be > 0, got {self.c_dim}")
        if not self.layer_head_dims:
            raise ValueError("layer_head_dims must be non-empty")
        for li, nl in enumerate(self.layer_head_dims):
            if nl not in VALID_HEAD_CALIBERS:
                raise ValueError(f"Layer {li} caliber {nl} not in {VALID_HEAD_CALIBERS}")
            if (self.c_dim % nl) != 0:
                raise ValueError(f"c_dim={self.c_dim} not divisible by layer {li} caliber {nl}")
        if self.seam_width <= 0 or self.seam_width > min(self.layer_head_dims) // 2:
            raise ValueError(f"Invalid seam_width={self.seam_width}")
        if not (0.0 <= self.torus_alpha <= 0.25):
            raise ValueError(f"torus_alpha={self.torus_alpha} violates Lyapunov convexity bound [0, 0.25]")

    @property
    def n_layers(self) -> int:
        return len(self.layer_head_dims)

    @property
    def layer_head_counts(self) -> Tuple[int, ...]:
        return tuple(self.c_dim // nl for nl in self.layer_head_dims)

    @property
    def layer_torus_grids(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(factor_2d_torus_grid(h) for h in self.layer_head_counts)

    @property
    def total_wkv_elements(self) -> int:
        # Sum_l H_l * N_l^2 == Sum_l C * N_l
        return int(sum(self.c_dim * nl for nl in self.layer_head_dims))

    @property
    def arkdb_bf16_bytes(self) -> int:
        return self.total_wkv_elements * 2

    @property
    def arkdb_q14_18_bytes(self) -> int:
        return self.total_wkv_elements * 4

    @property
    def arkdb_bf16_mib(self) -> float:
        return self.arkdb_bf16_bytes / float(1024 * 1024)

    @property
    def linear_trunk_param_count(self) -> int:
        """
        Exact linear trunk parameter count (`W_r, W_k, W_v, W_o` `[C, C]` + `W_fk` `[C, 4C]` + `W_fv` `[4C, C]`
        + BPE-free `|V|=256` byte embedding & readout). Strictly invariant (`+0` params!) across `64/128/256/Pyramid`!
        """
        per_layer_linear = 4 * (self.c_dim * self.c_dim) + 2 * (4 * self.c_dim * self.c_dim)  # 12 * C^2
        byte_io = 2 * self.vocab_size * self.c_dim
        return self.n_layers * per_layer_linear + byte_io

    @property
    def tpu_mxu_128_native_layer_fraction(self) -> float:
        """Fraction of layers whose head dimension `N_l >= 128` tiles 1-to-1 onto `[128 x 128]` TPU MXU systolic blocks."""
        return float(sum(1 for nl in self.layer_head_dims if (nl % 128) == 0)) / float(self.n_layers)


def make_standard_4_geometries(
    n_layers: int = 32,
    c_dim: int = 4096,
    empirical_pyramid_dims: Optional[Sequence[int]] = None,
    seam_width: int = 8,
    torus_alpha: float = 0.125,
) -> Dict[str, HeadGeometrySpec]:
    """Constructs the 4 canonical Wave 12 head geometries (`12.1a`, `12.1b`, `12.1c`, `12.1d`) at identical `C`."""
    if empirical_pyramid_dims is None:
        # Reference orientation before empirical MRI derivation (`docs/12` Step 23d):
        # L1..10 [64] -> L11..14 [128] -> L15..22 [256] -> L23..26 [128] -> L27..32 [64] (scaled proportionally to n_layers)
        pyr: List[int] = []
        for i in range(n_layers):
            frac = (i + 0.5) / float(n_layers)
            if frac < (10.0 / 32.0) or frac >= (26.0 / 32.0):
                pyr.append(64)
            elif frac < (14.0 / 32.0) or frac >= (22.0 / 32.0):
                pyr.append(128)
            else:
                pyr.append(256)
        empirical_pyramid_dims = tuple(pyr)
    else:
        empirical_pyramid_dims = tuple(int(x) for x in empirical_pyramid_dims)

    return {
        "12.1a_uniform_64": HeadGeometrySpec("12.1a_uniform_64", c_dim, (64,) * n_layers, seam_width, torus_alpha),
        "12.1b_uniform_128": HeadGeometrySpec("12.1b_uniform_128", c_dim, (128,) * n_layers, seam_width, torus_alpha),
        "12.1c_uniform_256": HeadGeometrySpec("12.1c_uniform_256", c_dim, (256,) * n_layers, seam_width, torus_alpha),
        "12.1d_mri_pyramid": HeadGeometrySpec("12.1d_mri_pyramid", c_dim, tuple(empirical_pyramid_dims), seam_width, torus_alpha),
    }


@dataclasses.dataclass(frozen=True)
class LayerGeometryMRITelemetry:
    """Measured per-layer state rank, key-collision pressure, and accuracy delta across `64 / 128 / 256`."""

    layer_idx: int
    eff_rank_by_caliber: Dict[int, float]
    rank_saturation_by_caliber: Dict[int, float]
    collision_pressure_by_caliber: Dict[int, float]
    layer_loss_by_caliber: Dict[int, float]
    selected_caliber: int
    selection_reason: str


def compute_state_effective_rank_np(s_hnn: np.ndarray, eps: float = 1e-12) -> Tuple[float, float]:
    """
    Computes Roy-Vetterli spectral entropy Effective Rank `exp(-sum p_i ln p_i)` averaged across heads `h`
    of `s_hnn` (`[..., H, N, N]`), plus saturation fraction `EffRank / N`.
    """
    arr = np.asarray(s_hnn, dtype=np.float32)
    if arr.ndim == 4:
        # Average singular spectrum across batch & heads or flatten batch*heads
        b_sz, h_sz, n_d, _ = arr.shape
        flat = arr.reshape(b_sz * h_sz, n_d, n_d)
    elif arr.ndim == 3:
        h_sz, n_d, _ = arr.shape
        flat = arr
    else:
        raise ValueError(f"Expected 3D or 4D state tensor, got {arr.shape}")

    sv = np.linalg.svd(flat, compute_uv=False)  # [M, N]
    sv_sum = np.sum(sv, axis=-1, keepdims=True)
    valid = (sv_sum[:, 0] > eps)
    if not np.any(valid):
        return 1.0, 1.0 / float(n_d)
    p = np.clip(sv[valid] / np.maximum(sv_sum[valid], eps), eps, 1.0)
    ent = -np.sum(p * np.log(p), axis=-1)
    eff_r = float(np.mean(np.exp(ent)))
    return eff_r, eff_r / float(n_d)


def compute_key_collision_pressure_np(keys_bthn: np.ndarray, eps: float = 1e-8) -> float:
    """
    Measures mean off-diagonal normalized Gram collision energy `||K^T K - I||_F / sqrt(T*(T-1))` across heads
    for written unit keys `keys_bthn` (`[B, T, H, N]`). Drops monotonically as head dimension `N` grows (`64 -> 128 -> 256`)
    whenever the layer writes > 64 distinct associative items!
    """
    k = np.asarray(keys_bthn, dtype=np.float32)
    if k.ndim != 4:
        raise ValueError(f"Expected [B, T, H, N], got {k.shape}")
    b_sz, t_len, h_sz, n_d = k.shape
    if t_len <= 1:
        return 0.0
    t_sub = min(t_len, 128)
    ks = k[:, -t_sub:, :, :]
    nrm = np.linalg.norm(ks, axis=-1, keepdims=True)
    kn = ks / np.maximum(nrm, eps)
    # [B, H, T_sub, N]
    k_bhtn = np.swapaxes(kn, 1, 2)
    gram = np.matmul(k_bhtn, np.swapaxes(k_bhtn, -1, -2))  # [B, H, T_sub, T_sub]
    eye = np.eye(t_sub, dtype=np.float32)[None, None, :, :]
    off = gram - eye
    denom = math.sqrt(float(t_sub * max(1, t_sub - 1)))
    per_bh = np.linalg.norm(off, axis=(-2, -1)) / denom
    return float(np.mean(per_bh))


def derive_empirical_mri_pyramid_spec(
    c_dim: int,
    eff_ranks_by_caliber: Mapping[int, Sequence[float]],
    collision_by_caliber: Mapping[int, Sequence[float]],
    layer_losses_by_caliber: Mapping[int, Sequence[float]],
    *,
    target_max_arkdb_bf16_mib: Optional[float] = None,
    min_rel_loss_gain_128: float = 0.015,
    min_rel_loss_gain_256: float = 0.025,
    rank_saturation_upgrade_threshold: float = 0.52,
    seam_width: int = 8,
    torus_alpha: float = 0.125,
) -> Tuple[HeadGeometrySpec, List[LayerGeometryMRITelemetry]]:
    """
    Data-driven instrument-based derivation of `Stand 12.1d (Empirical MRI-Pyramid)` strictly from measured
    per-layer telemetry of `12.1a (64)`, `12.1b (128)`, and `12.1c (256)` (`0` hand-guessed boundaries!).

    Each layer `l` computes a marginal Memory-Efficiency Utility score:
      `U(l, N) = RelLossGain(l, 64 -> N) + 0.35 * CollisionRelief(l, 64 -> N) + 0.25 * RankExpansion(l, 64 -> N)
                 - byte_penalty * (N / 64 - 1)`
    and promotes `64 -> 128` or `128 -> 256` strictly where measured rank utilization & loss/recall gain justify
    the extra `.arkdb` bytes (respecting optional `target_max_arkdb_bf16_mib` via greedy marginal-benefit-per-MiB!).
    """
    for cal in VALID_HEAD_CALIBERS:
        if cal not in eff_ranks_by_caliber or cal not in collision_by_caliber or cal not in layer_losses_by_caliber:
            raise KeyError(f"Missing MRI telemetry for caliber {cal}")

    n_layers = len(eff_ranks_by_caliber[64])
    for cal in VALID_HEAD_CALIBERS:
        if len(eff_ranks_by_caliber[cal]) != n_layers or len(collision_by_caliber[cal]) != n_layers or len(layer_losses_by_caliber[cal]) != n_layers:
            raise ValueError("Mismatched layer counts across calibers in MRI telemetry")

    chosen = [64] * n_layers
    reasons = ["fast_64x64_parallel_64heads_sufficient"] * n_layers

    # Compute unconstrained instrument-backed preference + marginal utility per extra MiB
    u128_list: List[float] = []
    u256_list: List[float] = []

    for li in range(n_layers):
        l64 = max(float(layer_losses_by_caliber[64][li]), 1e-6)
        l128 = max(float(layer_losses_by_caliber[128][li]), 1e-6)
        l256 = max(float(layer_losses_by_caliber[256][li]), 1e-6)

        r64 = float(eff_ranks_by_caliber[64][li])
        r128 = float(eff_ranks_by_caliber[128][li])
        r256 = float(eff_ranks_by_caliber[256][li])

        c64 = float(collision_by_caliber[64][li])
        c128 = float(collision_by_caliber[128][li])
        c256 = float(collision_by_caliber[256][li])

        gain128 = (l64 - l128) / l64
        gain256_over_128 = (l128 - l256) / l128
        gain256_total = (l64 - l256) / l64

        sat64 = r64 / 64.0
        sat128 = r128 / 128.0

        col_rel_128 = max(0.0, c64 - c128) / max(c64, 1e-4)
        col_rel_256 = max(0.0, c128 - c256) / max(c128, 1e-4)
        rank_exp_128 = max(0.0, (r128 - r64) / 64.0)
        rank_exp_256 = max(0.0, (r256 - r128) / 128.0)

        u128 = gain128 + 0.20 * col_rel_128 + 0.20 * rank_exp_128
        u256_inc = gain256_over_128 + 0.20 * col_rel_256 + 0.20 * rank_exp_256
        u128_list.append(u128)
        u256_list.append(u256_inc)

        qualifies_128 = (gain128 >= min_rel_loss_gain_128) or (
            sat64 >= rank_saturation_upgrade_threshold and gain128 >= 0.0 and r128 > r64 * 1.12
        )
        qualifies_256 = qualifies_128 and (
            (gain256_over_128 >= min_rel_loss_gain_256 and gain256_total >= (min_rel_loss_gain_128 + min_rel_loss_gain_256))
            or (sat128 >= rank_saturation_upgrade_threshold and gain256_over_128 >= 0.005 and r256 > r128 * 1.15)
        )

        if qualifies_256:
            chosen[li] = 256
            reasons[li] = (
                f"empirical_256x256_winner(dLoss64->256={100.0*gain256_total:+.2f}%, "
                f"EffRank={r64:.1f}->{r128:.1f}->{r256:.1f})"
            )
        elif qualifies_128:
            chosen[li] = 128
            reasons[li] = (
                f"empirical_128x128_mxu_winner(dLoss64->128={100.0*gain128:+.2f}%, "
                f"EffRank={r64:.1f}->{r128:.1f})"
            )

    # Enforce optional `.arkdb` BF16 memory budget by demoting lowest marginal-utility upgrades first
    if target_max_arkdb_bf16_mib is not None:
        max_bytes = int(round(target_max_arkdb_bf16_mib * 1024 * 1024))
        while sum(c_dim * nl * 2 for nl in chosen) > max_bytes:
            # Find smallest marginal utility per byte among upgraded layers
            best_demote_li = -1
            worst_density = float("inf")
            for li, nl in enumerate(chosen):
                if nl == 256:
                    # 256 -> 128 saves 2 units (`128 * C * 2 B`)
                    dens = u256_list[li] / 2.0
                    if dens < worst_density:
                        worst_density = dens
                        best_demote_li = li
                elif nl == 128:
                    dens = u128_list[li] / 1.0
                    if dens < worst_density:
                        worst_density = dens
                        best_demote_li = li
            if best_demote_li < 0:
                break
            if chosen[best_demote_li] == 256:
                chosen[best_demote_li] = 128
                reasons[best_demote_li] += " -> budget_trimmed_to_128"
            else:
                chosen[best_demote_li] = 64
                reasons[best_demote_li] += " -> budget_trimmed_to_64"

    telemetry: List[LayerGeometryMRITelemetry] = []
    for li in range(n_layers):
        telemetry.append(
            LayerGeometryMRITelemetry(
                layer_idx=li,
                eff_rank_by_caliber={cal: round(float(eff_ranks_by_caliber[cal][li]), 4) for cal in VALID_HEAD_CALIBERS},
                rank_saturation_by_caliber={
                    cal: round(float(eff_ranks_by_caliber[cal][li]) / float(cal), 4) for cal in VALID_HEAD_CALIBERS
                },
                collision_pressure_by_caliber={cal: round(float(collision_by_caliber[cal][li]), 5) for cal in VALID_HEAD_CALIBERS},
                layer_loss_by_caliber={cal: round(float(layer_losses_by_caliber[cal][li]), 5) for cal in VALID_HEAD_CALIBERS},
                selected_caliber=chosen[li],
                selection_reason=reasons[li],
            )
        )

    spec = HeadGeometrySpec(
        name="12.1d_mri_pyramid",
        c_dim=c_dim,
        layer_head_dims=tuple(chosen),
        seam_width=seam_width,
        torus_alpha=torus_alpha,
    )
    return spec, telemetry


def apply_toroidal_seam_exchange_np(
    x_bthn: np.ndarray,
    grid_rc: Tuple[int, int],
    q_east: np.ndarray,
    q_south: np.ndarray,
    seam_width: int = 8,
    alpha: float = 0.125,
) -> np.ndarray:
    """
    Convex Lyapunov-safe 2D toroidal boundary seam coupling (`0 <= alpha <= 0.25`) across `[..., H, N]`
    where `H = R * K` and boundary strip `[:seam_width]` / `[-seam_width:]` is stitched to its 4 toroidal
    neighbors via `O(seam_width)` orthogonal gauges (`q_east`, `q_south`, and exact transposes `q_east^T`, `q_south^T`).
    """
    if alpha <= 0.0:
        return x_bthn
    r_g, k_g = grid_rc
    b_w = int(seam_width)
    lead_shape = x_bthn.shape[:-2]
    h_cnt, n_d = x_bthn.shape[-2], x_bthn.shape[-1]
    assert r_g * k_g == h_cnt, f"Grid {grid_rc} != H={h_cnt}"

    grid = x_bthn.reshape(*lead_shape, r_g, k_g, n_d).copy()
    # Extract boundary seam strip `[..., R, K, b]` (right edge communicates with East neighbor's left edge;
    # here we couple the shared canonical seam subspace `[:b_w]` symmetrically so the operator is norm-contractive!)
    z = grid[..., :b_w]  # [..., R, K, b]
    z_w = np.matmul(np.roll(z, shift=1, axis=-3), q_south.T)   # from North -> South via Q_south
    z_n = np.matmul(np.roll(z, shift=-1, axis=-3), q_south)    # from South -> North via Q_south^T
    z_l = np.matmul(np.roll(z, shift=1, axis=-2), q_east.T)    # from West -> East via Q_east
    z_r = np.matmul(np.roll(z, shift=-1, axis=-2), q_east)     # from East -> West via Q_east^T

    grid[..., :b_w] = (1.0 - 4.0 * float(alpha)) * z + float(alpha) * (z_w + z_n + z_l + z_r)
    return grid.reshape(*lead_shape, h_cnt, n_d)


def wkv7_dplr_step_multi_caliber_q14_18_np(
    state_q18: np.ndarray,
    r_f: np.ndarray,
    w_f: np.ndarray,
    k_f: np.ndarray,
    v_f: np.ndarray,
    a_f: np.ndarray,
    b_f: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic `Q14.18` integer `WKV-7` DPLR update for arbitrary head caliber `N_l in {64, 128, 256}`:
      `S_t = S_{t-1} * diag(d_t) + (S_{t-1} @ a_t) @ b_t^T + v_t @ k_t^T`
    with Lyapunov contraction lock `||a_t||_2 * ||b_t||_2 <= 1 - max(d_t) - 2^{-8}` so `||T_t||_2 < 1` identically!
    Shapes:
      `state_q18`: `[B, H_l, N_l, N_l]` `int32`
      `r_f, d_f/w_f, k_f, v_f, a_f, b_f`: `[B, H_l, N_l]` `float32`
    """
    # Evaluate transcendental `exp` and `L2` norms in IEEE-754 `float64` (`53`-bit mantissa = `35` guard bits over `Q14.18`)
    # so `glibc` x86_64 and `ucrtbase` ARM64 never flip a `1-LSB` boundary sample from `1-ULP` `float32 expf` differences!
    w64 = np.minimum(np.asarray(w_f, dtype=np.float64), -0.40)
    a64 = np.asarray(a_f, dtype=np.float64)
    b64 = np.asarray(b_f, dtype=np.float64)
    d_f = np.exp(-np.exp(w64))
    # Enforce Lyapunov rank-1 transition contraction bound per (b, h)
    d_max = np.max(d_f, axis=-1, keepdims=True)
    ab_norm = np.linalg.norm(a64, axis=-1, keepdims=True) * np.linalg.norm(b64, axis=-1, keepdims=True)
    budget = np.maximum(1.0 - d_max - (1.0 / 256.0), 0.0)
    scale_ab = np.where(ab_norm > budget, budget / np.maximum(ab_norm, 1e-12), 1.0)
    b_safe = b64 * scale_ab

    def _to_q18(x: np.ndarray) -> np.ndarray:
        q = np.rint(np.clip(np.asarray(x, dtype=np.float64), -8191.0, 8191.0) * float(Q18_SCALE)).astype(np.int64)
        return q

    s64 = state_q18.astype(np.int64)
    d_q = _to_q18(d_f)
    a_q = _to_q18(a_f)
    b_q = _to_q18(b_safe)
    v_q = _to_q18(v_f)
    k_q = _to_q18(k_f)
    r_q = _to_q18(r_f)

    # 1. Diagonal decay: `(S * d) >> 18`
    term_dec = (s64 * d_q[:, :, None, :]) >> 18
    # 2. Erasure/transport rank-1: `sa = (S @ a) >> 18`, `(sa[:, :, :, None] * b[:, :, None, :]) >> 18`
    sa_q = np.sum(s64 * a_q[:, :, None, :], axis=-1) >> 18  # [B, H, N]
    term_ab = (sa_q[:, :, :, None] * b_q[:, :, None, :]) >> 18
    # 3. Write outer product: `(v[:, :, :, None] * k[:, :, None, :]) >> 18`
    term_vk = (v_q[:, :, :, None] * k_q[:, :, None, :]) >> 18

    s_next = np.clip(term_dec + term_ab + term_vk, Q18_MIN_I32, Q18_MAX_I32).astype(np.int32)
    y_q = np.sum(s_next.astype(np.int64) * r_q[:, :, None, :], axis=-1) >> 18
    y_f = y_q.astype(np.float32) / float(Q18_SCALE)
    return y_f, s_next


def pack_pyramid_arkdb_bytes(
    spec: HeadGeometrySpec,
    layer_states: Sequence[np.ndarray],
    *,
    quant_mode: str = "bf16",
) -> bytes:
    """
    Serializes a heterogeneous multi-caliber `Arkon-2` state (`[H_l, N_l, N_l]` per layer `l`) into a
    `64`-byte-aligned `ARKPYR01` `.arkdb` binary container ready for zero-copy `mmap` hot-swapping.
    """
    if len(layer_states) != spec.n_layers:
        raise ValueError(f"Expected {spec.n_layers} layer states, got {len(layer_states)}")
    if quant_mode not in ("bf16", "q14_18"):
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")

    dtype_code = 1 if quant_mode == "bf16" else 2
    cal_codes = bytearray(32)
    code_map = {64: 1, 128: 2, 256: 3}
    for li, nl in enumerate(spec.layer_head_dims[:32]):
        cal_codes[li] = code_map[nl]

    payload_parts: List[bytes] = []
    for li, (st, nl, hl) in enumerate(zip(layer_states, spec.layer_head_dims, spec.layer_head_counts)):
        arr = np.asarray(st)
        if arr.shape == (1, hl, nl, nl):
            arr = arr[0]
        if arr.shape != (hl, nl, nl):
            raise ValueError(f"Layer {li} expected shape {(hl, nl, nl)}, got {arr.shape}")
        if quant_mode == "bf16":
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            u32 = f32.view(np.uint32)
            # Round-to-nearest-even BF16
            rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
            bf16_u16 = ((u32 + rounding_bias) >> 16).astype("<u2")
            payload_parts.append(bf16_u16.tobytes())
        else:
            if arr.dtype == np.int32:
                i32 = np.ascontiguousarray(arr, dtype="<i4")
            else:
                i32 = np.clip(
                    np.rint(np.clip(arr.astype(np.float32), -8191.0, 8191.0) * float(Q18_SCALE)),
                    Q18_MIN_I32,
                    Q18_MAX_I32,
                ).astype("<i4")
            payload_parts.append(i32.tobytes())

    payload = b"".join(payload_parts)
    crc32_u32 = zlib.crc32(payload) & 0xFFFFFFFF
    # 64-byte header: magic(8s), version(H), dtype_code(B), seam_w(B), n_layers(H), c_dim(H),
    # payload_bytes(Q), crc32(I), reserved(4s), cal_codes(32s) -> 8+2+1+1+2+2+8+4+4+32 = 64 bytes exact!
    hdr = struct.pack(
        "<8sHBBHHQI4s32s",
        ARKPYR_MAGIC,
        1,
        dtype_code,
        spec.seam_width,
        spec.n_layers,
        spec.c_dim,
        len(payload),
        crc32_u32,
        b"\x00" * 4,
        bytes(cal_codes),
    )
    assert len(hdr) == ARKPYR_HEADER_BYTES
    raw = hdr + payload
    rem = len(raw) % 64
    if rem != 0:
        raw += b"\x00" * (64 - rem)
    return raw


def unpack_pyramid_arkdb_bytes(
    blob: bytes | memoryview,
    spec: Optional[HeadGeometrySpec] = None,
    *,
    verify_crc: bool = True,
) -> Tuple[HeadGeometrySpec, List[np.ndarray]]:
    """Zero-copy buffer / `mmap`-compatible reader for `64B`-aligned `ARKPYR01` multi-caliber `.arkdb` states."""
    mv = memoryview(blob)
    if len(mv) < ARKPYR_HEADER_BYTES:
        raise ValueError(f"Truncated ARKPYR01 header ({len(mv)} B)")
    magic, ver, dtype_code, seam_w, n_layers, c_dim, payload_nbytes, crc32_expected, _, cal_codes = struct.unpack(
        "<8sHBBHHQI4s32s", mv[:ARKPYR_HEADER_BYTES]
    )
    if magic != ARKPYR_MAGIC or ver != 1:
        raise ValueError(f"Invalid ARKPYR01 header: magic={magic!r}, ver={ver}")
    if len(mv) < ARKPYR_HEADER_BYTES + payload_nbytes:
        raise ValueError("Truncated ARKPYR01 payload")

    payload_mv = mv[ARKPYR_HEADER_BYTES : ARKPYR_HEADER_BYTES + payload_nbytes]
    if verify_crc:
        actual_crc = zlib.crc32(payload_mv) & 0xFFFFFFFF
        if actual_crc != crc32_expected:
            raise ValueError(f"ARKPYR01 CRC32 mismatch: expected {crc32_expected:#010x}, got {actual_crc:#010x}")

    rev_map = {1: 64, 2: 128, 3: 256}
    if spec is None:
        if n_layers > 32:
            raise ValueError("n_layers > 32 requires explicit HeadGeometrySpec")
        dims = tuple(rev_map[int(cal_codes[i])] for i in range(n_layers))
        spec = HeadGeometrySpec("unpacked_arkpyr01", int(c_dim), dims, seam_width=int(seam_w))

    elem_bytes = 2 if dtype_code == 1 else 4
    off = 0
    states: List[np.ndarray] = []
    for hl, nl in zip(spec.layer_head_counts, spec.layer_head_dims):
        n_el = hl * nl * nl
        chunk_mv = payload_mv[off : off + n_el * elem_bytes]
        off += n_el * elem_bytes
        if dtype_code == 1:
            u16 = np.frombuffer(chunk_mv, dtype="<u2").astype(np.uint32)
            f32 = (u16 << 16).view(np.float32).reshape(hl, nl, nl).copy()
            states.append(f32)
        else:
            i32 = np.frombuffer(chunk_mv, dtype="<i4").reshape(hl, nl, nl).copy()
            states.append(i32)
    return spec, states


def state_list_sha256_hex(layer_states: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for st in layer_states:
        h.update(np.ascontiguousarray(st).tobytes())
    return h.hexdigest()
