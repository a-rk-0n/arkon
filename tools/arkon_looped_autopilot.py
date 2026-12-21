#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`arkon_looped_autopilot.py` — Wave 7, Stand 7.2:
  **4-Way Functional Block Decomposition + `Surprise-Gated Looped Depth [L12..L26]` &
    Procedural Autopilot `S_proc` via Signed Homeostatic Surprise `δ_t = e_t - ē_t`
    at `0% Softmax Attention` on Frozen `RWKV7-G1n`**.

Core Architectural Principles (Anti-Soup Isolated Mechanism):
  1. **4-Way Functional Block Decomposition (Titans / Cameron Berg AAAI-2026 Principle)**:
     Decouples each macro-step into four orthogonal functional primitives:
       (a) Token Mixing: Pure `O(1)` `16 MiB WKV-7` DPLR state + causal token-shift (`0% Softmax Attention`),
           partitioned into Prefix `L1..L11` (`0..10`), Algorithmic Core `L12..L26` (`11..25`, `15` layers =
           `46.875%` of depth), and Readout Detokenizer `L27..L32` (`26..31`);
       (b) Exact Symbol Lookup: `Single Alphabet-ROSA 256` (`|V| = 256`) queried at most ONCE per external
           token at readout (never re-triggered inside internal `L12..L26` thinking passes);
       (c) Episodic / Crystallized Memory Write-Gating: `g_mem ∈ {0, 1}` with positive-surprise Woodbury
           sufficient-statistic weighting `w_surprise(t) = g_mem * clip(e_t / τ_err, 0, 4)`, suppressing
           routine boilerplate syntax tokens from diluting rank-16 `.arkplug` Gram matrices;
       (d) Adaptive Thinking Depth: `m_t ∈ {1, 2, 3}` recurrent passes over `L12..L26` triggered strictly
           when fast `< 0.15 ms` `L26` homeostatic surprise exceeds `τ_err` (`δ_t = e_t - ē_t > τ_delta`).

  2. **Non-Destructive Shadow-State Rollback Invariant (`S_{t-1}` Guard)**:
     Before Pass 1 of `L12..L26`, `(wkv, att_prev, ffn_prev)_{11..25}` at `t - 1` is preserved as an
     immutable shadow baseline. Intermediate passes `k = 1 .. m_t - 1` do NOT commit into `S_t`; Pass `k + 1`
     evolves from `S_{t-1}` using refined input:
         h_in^{(k+1)} = (1 - β_k) h_{L11} + β_k Proj_loop(LN(h_{L26}^{(k)})) + β_k emb_loop[k]
     Guarantees:
       - Exact `0.000000` bit-identical equivalence to 1-pass `RWKV7-G1n` when `β_k = 0`;
       - Exact 1-step `WKV-7` decay horizon `exp(w_t)` (preventing the `exp(m_t * w_t)` double-decay and
         `xx = prev - cur -> 0` token-shift collapse of naive recurrent looping);
       - Closed-form Woodbury calibration of `Proj_loop` in `< 20 s` with `0` `AdamW` and `0` `jax.grad`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_woodbury_crystallizer import (
        compute_exact_newton_margin_ln_head_target_np,
        solve_weighted_woodbury_ridge_np,
    )
except ImportError:
    from arkon_woodbury_crystallizer import (
        compute_exact_newton_margin_ln_head_target_np,
        solve_weighted_woodbury_ridge_np,
    )


@dataclasses.dataclass(frozen=True)
class SurpriseLoopedAutopilotConfig:
    """Configuration for 4-way decomposed `Surprise-Gated Looped Depth [L12..L26]` + `S_proc` Autopilot."""

    n_layers: int = 32
    hidden_size: int = 4096
    core_start_0b: int = 11       # 1-based L12
    core_end_excl_0b: int = 26    # 1-based L26 inclusive -> 15 layers (15 / 32 = 46.875%)
    probe_rank: int = 64
    probe_subvocab_size: int = 4096
    probe_topk: int = 16
    bridge_rank: int = 128
    tau_err: float = 0.62         # S_proc autopilot boundary (e_t <= tau_err -> m_t=1, g_mem=0)
    tau_high: float = 1.05        # Deep thinking boundary (e_t > tau_high -> m_t=3, g_mem=1)
    ema_eta: float = 0.04         # Running homeostatic expectation update rate
    ema_init: float = 0.42        # Initial routine homeostatic baseline e_bar_0
    use_homeostatic_delta_gate: bool = True
    tau_delta: float = 0.20       # Signed surprise threshold: delta_t = e_t - e_bar_{t-1} > tau_delta
    tau_delta_high: float = 0.62  # Extreme signed surprise threshold for m_t = 3
    alpha_entropy: float = 0.50
    alpha_margin: float = 0.38
    alpha_velocity: float = 0.12
    margin_ref: float = 3.5
    velocity_ref: float = 0.85
    beta_pass2: float = 0.16
    beta_pass3: float = 0.10
    max_surprise_weight: float = 4.0
    boilerplate_anchor_floor: float = 0.0

    @property
    def core_depth(self) -> int:
        return int(self.core_end_excl_0b - self.core_start_0b)

    @property
    def core_depth_fraction(self) -> float:
        return float(self.core_depth) / float(self.n_layers)


@dataclasses.dataclass(frozen=True)
class FunctionalBlockDecompositionSpec:
    """Explicit manifest of the 4 decoupled functional subsystems (0% Softmax Attention)."""

    token_mixing_mechanism: str = "O(1) 16 MiB WKV-7 DPLR + Causal Token-Shift (0% Softmax Attention)"
    exact_symbol_lookup_mechanism: str = "Single Alphabet-ROSA 256 (Decoupled Readout Hook, <=1 lookup/token)"
    memory_write_gate_mechanism: str = "Homeostatic Surprise Write-Gate g_mem in {0, 1} + w_surprise in [0, 4]"
    adaptive_depth_mechanism: str = "Shadow-State Guarded Looped Core L12..L26 (m_t in {1, 2, 3})"
    prefix_range_0b: Tuple[int, int] = (0, 11)
    core_range_0b: Tuple[int, int] = (11, 26)
    readout_range_0b: Tuple[int, int] = (26, 32)


@dataclasses.dataclass
class HomeostaticSurpriseState:
    """Running scalar homeostatic surprise expectation `ē_t`."""

    e_bar: float = 0.42
    steps: int = 0


@dataclasses.dataclass(frozen=True)
class AutopilotStepTelemetry:
    """Per-token telemetry emitted by `SurpriseGatedLoopedAutopilot`."""

    e_t: float
    e_bar_prev: float
    delta_t: float
    m_t: int
    g_mem: int
    w_surprise: float
    is_autopilot_s_proc: bool
    entropy_norm: float
    margin_deficit: float
    velocity_jump: float


@dataclasses.dataclass(frozen=True)
class AutopilotFlopReport:
    """Exact layer-pass and FLOP accounting across `m_t in {1, 2, 3}`."""

    total_tokens: int
    autopilot_m1_tokens: int
    looped_m2_tokens: int
    looped_m3_tokens: int
    autopilot_s_proc_pct: float
    looped_m2_pct: float
    looped_m3_pct: float
    looped_total_pct: float
    mean_core_passes: float
    fractional_layer_flop_overhead: float
    effective_layer_pass_multiplier: float


@dataclasses.dataclass(frozen=True)
class L26SurpriseProbeWeights:
    """Fast `< 0.15 ms` L26 -> Top-K Sub-Vocab Surprise Probe calibrated via Woodbury Ridge."""

    ln26_w: np.ndarray          # [C]
    ln26_b: np.ndarray          # [C]
    w_res_to_32: np.ndarray     # [probe_rank, C]
    ln_out_w: np.ndarray        # [C]
    ln_out_b: np.ndarray        # [C]
    subvocab_ids: np.ndarray    # [V_probe] int32
    w_subhead_i8: np.ndarray    # [C, V_probe] int8
    w_subhead_sc: np.ndarray    # [V_probe] float32


@dataclasses.dataclass(frozen=True)
class LoopedCoreBridgeWeights:
    """
    Closed-form Woodbury Loop Bridge `Proj_loop(LN(h_{L26}^{(k)}))`:
        Proj_loop(u) = d_scale * u + b_shift + (u @ u_down) @ w_up
    where `u = LN_loop(h_{L26}^{(k)})` preserves all `C = 4096` residual channels on the exact `L11`
    norm manifold and `(u @ u_down) @ w_up` injects the rank-`R` Woodbury Newton-Margin refinement.
    """

    ln_w: np.ndarray       # [C]
    ln_b: np.ndarray       # [C]
    d_scale: np.ndarray    # [C]
    b_shift: np.ndarray    # [C]
    u_down: np.ndarray     # [C, R]
    w_up: np.ndarray       # [R, C]
    emb_loop: np.ndarray   # [2, C] (pass 2 and pass 3 loop embeddings, gated by beta_k)


def layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Exact FP32 LayerNorm matching RWKV-7 `_layer_norm_f32`."""
    xf = np.asarray(x, dtype=np.float32)
    mu = np.mean(xf, axis=-1, keepdims=True)
    var = np.mean((xf - mu) ** 2, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + float(eps))
    return ((xf - mu) * inv_std * np.asarray(w, dtype=np.float32) + np.asarray(b, dtype=np.float32)).astype(np.float32)


def compress_block_features_np(x: np.ndarray, rank: int) -> np.ndarray:
    """Fast `O(C)` orthogonal block-sum feature compressor `[..., C] -> [..., rank]`."""
    xf = np.asarray(x, dtype=np.float32)
    c_dim = int(xf.shape[-1])
    r = int(rank)
    if c_dim % r != 0:
        raise ValueError(f"Channel dim {c_dim} must be divisible by rank {r}")
    g = c_dim // r
    sc = np.float32(1.0 / math.sqrt(float(g)))
    return (np.sum(xf.reshape(*xf.shape[:-1], g, r), axis=-2, dtype=np.float32) * sc).astype(np.float32)


def _softplus_np(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return np.log1p(np.exp(-np.abs(arr))) + np.maximum(arr, 0.0)


def compute_autopilot_flop_report(
    m_trace: Sequence[int] | np.ndarray,
    *,
    n_layers: int = 32,
    core_layers: int = 15,
) -> AutopilotFlopReport:
    """
    Computes exact `S_proc` autopilot ratio and fractional layer-FLOP overhead:
        overhead = sum_t (m_t - 1) / N * (core_layers / n_layers)
                 = (f_2 + 2 * f_3) * (15 / 32)
                 = f_loop * (m_loop_mean - 1) * (15 / 32).
    """
    m_arr = np.asarray(m_trace, dtype=np.int32).reshape(-1)
    n_tot = int(m_arr.size)
    if n_tot == 0:
        return AutopilotFlopReport(0, 0, 0, 0, 100.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0)
    n1 = int(np.sum(m_arr == 1))
    n2 = int(np.sum(m_arr == 2))
    n3 = int(np.sum(m_arr >= 3))
    f1 = n1 / float(n_tot)
    f2 = n2 / float(n_tot)
    f3 = n3 / float(n_tot)
    mean_m = float(np.mean(np.maximum(m_arr, 1)))
    core_frac = float(core_layers) / float(n_layers)
    overhead = (mean_m - 1.0) * core_frac
    return AutopilotFlopReport(
        total_tokens=n_tot,
        autopilot_m1_tokens=n1,
        looped_m2_tokens=n2,
        looped_m3_tokens=n3,
        autopilot_s_proc_pct=round(f1 * 100.0, 3),
        looped_m2_pct=round(f2 * 100.0, 3),
        looped_m3_pct=round(f3 * 100.0, 3),
        looped_total_pct=round((f2 + f3) * 100.0, 3),
        mean_core_passes=round(mean_m, 6),
        fractional_layer_flop_overhead=round(overhead, 8),
        effective_layer_pass_multiplier=round(1.0 + overhead, 8),
    )


def evaluate_homeostatic_surprise_from_signals_np(
    probe_logits: np.ndarray,
    h_l11: np.ndarray,
    h_l26_p1: np.ndarray,
    cfg: SurpriseLoopedAutopilotConfig,
    homeo_state: Optional[HomeostaticSurpriseState] = None,
) -> Tuple[AutopilotStepTelemetry, HomeostaticSurpriseState]:
    """
    Evaluates fast `< 0.15 ms` homeostatic surprise `e_t`, signed error `δ_t = e_t - ē_{t-1}`,
    adaptive depth `m_t in {1, 2, 3}`, and memory write-gate `(g_mem, w_surprise)`.
    """
    lg = np.asarray(probe_logits, dtype=np.float32).reshape(-1)
    h11 = np.asarray(h_l11, dtype=np.float32).reshape(-1)
    h26 = np.asarray(h_l26_p1, dtype=np.float32).reshape(-1)

    k = min(int(cfg.probe_topk), int(lg.size))
    if k < 2:
        raise ValueError("probe_logits must have at least 2 classes")
    part_idx = np.argpartition(lg, -k)[-k:]
    top_vals = np.sort(lg[part_idx])[::-1]

    margin_12 = float(top_vals[0] - top_vals[1])
    m_ref = max(float(cfg.margin_ref), 1e-4)
    m_def = float(_softplus_np(m_ref - margin_12)) / m_ref

    tv_shift = top_vals - top_vals[0]
    exp_tv = np.exp(np.clip(tv_shift, -50.0, 0.0))
    p_top = exp_tv / np.maximum(np.sum(exp_tv), 1e-12)
    ent_norm = float(-np.sum(p_top * np.log(np.maximum(p_top, 1e-9))) / math.log(float(k)))

    n11 = float(np.linalg.norm(h11))
    ndiff = float(np.linalg.norm(h26 - h11))
    v_jump = ndiff / max(n11, 1e-5)
    v_exc = float(_softplus_np(v_jump - float(cfg.velocity_ref)))

    e_t = float(
        cfg.alpha_entropy * ent_norm
        + cfg.alpha_margin * m_def
        + cfg.alpha_velocity * v_exc
    )

    st = HomeostaticSurpriseState(e_bar=float(cfg.ema_init), steps=0) if homeo_state is None else homeo_state
    e_bar_prev = float(st.e_bar)
    delta_t = e_t - e_bar_prev

    if cfg.use_homeostatic_delta_gate:
        eff_tau_err = max(float(cfg.tau_err), e_bar_prev + float(cfg.tau_delta))
        eff_tau_high = max(float(cfg.tau_high), e_bar_prev + float(cfg.tau_delta_high))
        trigger_loop = (e_t > float(cfg.tau_err)) and (delta_t > float(cfg.tau_delta) * 0.5)
        trigger_high = (e_t > float(cfg.tau_high)) or (trigger_loop and e_t > eff_tau_high)
    else:
        eff_tau_err = float(cfg.tau_err)
        trigger_loop = e_t > eff_tau_err
        trigger_high = e_t > float(cfg.tau_high)

    if not trigger_loop:
        m_t = 1
        g_mem = 0
        w_surp = float(cfg.boilerplate_anchor_floor)
    else:
        m_t = 3 if trigger_high else 2
        g_mem = 1
        denom = max(float(cfg.tau_err), 1e-5)
        w_surp = float(np.clip(e_t / denom, 0.0, float(cfg.max_surprise_weight)))

    e_clamped = min(max(e_t, 0.0), 2.5 * max(float(cfg.tau_err), 0.1))
    eta = float(np.clip(cfg.ema_eta, 0.0, 1.0))
    new_state = HomeostaticSurpriseState(
        e_bar=(1.0 - eta) * e_bar_prev + eta * e_clamped,
        steps=int(st.steps) + 1,
    )
    telem = AutopilotStepTelemetry(
        e_t=e_t,
        e_bar_prev=e_bar_prev,
        delta_t=delta_t,
        m_t=m_t,
        g_mem=g_mem,
        w_surprise=w_surp,
        is_autopilot_s_proc=(m_t == 1),
        entropy_norm=ent_norm,
        margin_deficit=m_def,
        velocity_jump=v_jump,
    )
    return telem, new_state


def compute_surprise_probe_logits_np(
    h_l26_p1: np.ndarray,
    probe: L26SurpriseProbeWeights,
) -> np.ndarray:
    """Computes sub-vocabulary probe logits `[..., V_probe]` from `h_{L26}^{(1)}` without `L27..L32`."""
    h26 = np.asarray(h_l26_p1, dtype=np.float32)
    u26 = layer_norm_np(h26, probe.ln26_w, probe.ln26_b)
    z26 = compress_block_features_np(u26, int(probe.w_res_to_32.shape[0]))
    h32_hat = h26 + z26 @ np.asarray(probe.w_res_to_32, dtype=np.float32)
    u_out = layer_norm_np(h32_hat, probe.ln_out_w, probe.ln_out_b)
    raw = u_out @ np.asarray(probe.w_subhead_i8, dtype=np.float32)
    return (raw * np.asarray(probe.w_subhead_sc, dtype=np.float32)).astype(np.float32)


def apply_loop_bridge_np(
    h_l11: np.ndarray,
    h_l26_k: np.ndarray,
    bridge: LoopedCoreBridgeWeights,
    beta_k: float,
    pass_idx: int = 0,
) -> np.ndarray:
    """
    Computes refined core entry representation for Pass `k + 1` (`pass_idx = k - 1 in {0, 1}`):
        h_in^{(k+1)} = (1 - β_k) h_{L11} + β_k Proj_loop(LN(h_{L26}^{(k)})) + β_k emb_loop[pass_idx]
    Guarantees exact bit-identical `h_in^{(k+1)} == h_{L11}` (`0.000000` float diff) when `beta_k == 0.0`!
    """
    h11 = np.asarray(h_l11, dtype=np.float32)
    b = float(beta_k)
    if b == 0.0:
        return h11.copy()
    u26 = layer_norm_np(h_l26_k, bridge.ln_w, bridge.ln_b)
    z_low = u26 @ np.asarray(bridge.u_down, dtype=np.float32)
    proj_loop = (
        u26 * np.asarray(bridge.d_scale, dtype=np.float32)
        + np.asarray(bridge.b_shift, dtype=np.float32)
        + z_low @ np.asarray(bridge.w_up, dtype=np.float32)
    )
    p_i = min(max(int(pass_idx), 0), int(bridge.emb_loop.shape[0]) - 1)
    emb_k = np.asarray(bridge.emb_loop[p_i], dtype=np.float32)
    return ((1.0 - b) * h11 + b * proj_loop + b * emb_k).astype(np.float32)


def calibrate_l26_surprise_probe_np(
    h_l26_cal: np.ndarray,
    h_l32_cal: np.ndarray,
    ln_out_w: np.ndarray,
    ln_out_b: np.ndarray,
    w_head_i8: np.ndarray,
    w_head_sc: np.ndarray,
    subvocab_ids: np.ndarray,
    probe_rank: int = 64,
    ridge_ratio: float = 0.15,
) -> L26SurpriseProbeWeights:
    """
    Calibrates the `< 0.15 ms` L26 -> L32 residual Woodbury probe in closed form (`0` `AdamW`, `0` `jax.grad`).
    """
    h26 = np.asarray(h_l26_cal, dtype=np.float32)
    h32 = np.asarray(h_l32_cal, dtype=np.float32)
    c_dim = int(h26.shape[-1])
    ln26_w = np.ones((c_dim,), dtype=np.float32)
    ln26_b = np.zeros((c_dim,), dtype=np.float32)
    u26 = layer_norm_np(h26, ln26_w, ln26_b)
    z26 = compress_block_features_np(u26, int(probe_rank))
    delta_32 = h32 - h26
    w_res = solve_weighted_woodbury_ridge_np(
        z26, delta_32, sample_weights=None, ridge_ratio=float(ridge_ratio), col_standardize=True
    )
    sv_ids = np.asarray(subvocab_ids, dtype=np.int32).reshape(-1)
    sub_i8 = np.asarray(w_head_i8[:, sv_ids], dtype=np.int8, copy=True)
    sub_sc = np.asarray(w_head_sc[sv_ids], dtype=np.float32, copy=True)
    return L26SurpriseProbeWeights(
        ln26_w=ln26_w,
        ln26_b=ln26_b,
        w_res_to_32=w_res.astype(np.float32),
        ln_out_w=np.asarray(ln_out_w, dtype=np.float32, copy=True),
        ln_out_b=np.asarray(ln_out_b, dtype=np.float32, copy=True),
        subvocab_ids=sv_ids,
        w_subhead_i8=sub_i8,
        w_subhead_sc=sub_sc,
    )


def calibrate_woodbury_loop_bridge_np(
    h_l11_cal: np.ndarray,
    h_l26_cal: np.ndarray,
    h_l32_cal: Optional[np.ndarray] = None,
    ln_out_w: Optional[np.ndarray] = None,
    w_head_f32: Optional[np.ndarray] = None,
    logits_cal: Optional[np.ndarray] = None,
    target_ids_cal: Optional[np.ndarray] = None,
    surprise_scores_cal: Optional[np.ndarray] = None,
    tau_err: float = 0.62,
    bridge_rank: int = 128,
    newton_gain: float = 0.35,
    ridge_ratio: float = 0.25,
) -> LoopedCoreBridgeWeights:
    """
    Calibrates `LoopedCoreBridgeWeights` in closed form (`< 5 s`, `0` `AdamW`, `0` `jax.grad`):
      1. Exact per-channel affine alignment `d_scale * LN(h_{L26}) + b_shift -> h_{L11}` preserving
         all `4,096` channels without rank-truncation noise;
      2. Principal orthonormal basis `u_down in R^{C x R}` of centered `LN(h_{L26})`;
      3. Closed-form Woodbury Ridge `w_up in R^{R x C}` targeting the Riemannian Newton-Margin
         refinement `h_{L11} + newton_gain * dx_star_32 - (d_scale * u + b_shift)`, weighted by
         positive homeostatic surprise so easy `S_proc` tokens remain anchored!
    """
    h11 = np.asarray(h_l11_cal, dtype=np.float32)
    h26 = np.asarray(h_l26_cal, dtype=np.float32)
    n_tok, c_dim = h11.shape
    r_dim = min(int(bridge_rank), c_dim, max(1, n_tok))

    ln_w = np.ones((c_dim,), dtype=np.float32)
    ln_b = np.zeros((c_dim,), dtype=np.float32)
    u26 = layer_norm_np(h26, ln_w, ln_b)

    # 1. Exact channel-wise regularized affine alignment u26 -> h11
    u_mean = np.mean(u26, axis=0, keepdims=True)
    h_mean = np.mean(h11, axis=0, keepdims=True)
    uc = u26 - u_mean
    hc = h11 - h_mean
    u_var = np.mean(uc * uc, axis=0) + 1e-3
    cov_uh = np.mean(uc * hc, axis=0)
    d_scale = (cov_uh / u_var).astype(np.float32)
    b_shift = (h_mean[0] - d_scale * u_mean[0]).astype(np.float32)
    base_align = u26 * d_scale[None, :] + b_shift[None, :]

    # 2. Orthonormal top-R basis of u26 via fast Gram / thin SVD
    if n_tok <= c_dim:
        _, _, vt = np.linalg.svd(uc, full_matrices=False)
        u_down = vt[:r_dim].T.astype(np.float32)
    else:
        cov_mat = (uc.T @ uc) / float(max(n_tok, 1))
        eigvals, eigvecs = np.linalg.eigh(cov_mat.astype(np.float64))
        u_down = eigvecs[:, np.argsort(eigvals)[::-1][:r_dim]].astype(np.float32)
    if u_down.shape[1] < int(bridge_rank):
        q_pad, _ = np.linalg.qr(np.eye(c_dim, int(bridge_rank), dtype=np.float32))
        u_down = q_pad[:, : int(bridge_rank)].astype(np.float32)

    # 3. Closed-form Newton-Margin residual target
    target_total = h11.copy()
    w_samples = np.ones((n_tok,), dtype=np.float32)
    if (
        float(newton_gain) > 0.0
        and h_l32_cal is not None
        and ln_out_w is not None
        and w_head_f32 is not None
        and logits_cal is not None
        and target_ids_cal is not None
    ):
        dx_star, w_fisher = compute_exact_newton_margin_ln_head_target_np(
            x_final=h_l32_cal,
            ln_w=ln_out_w,
            w_head=w_head_f32,
            logits_student=logits_cal,
            target_ids=target_ids_cal,
            margin_m=3.5,
            key_weight=3.0,
            anchor_weight=0.25,
            max_dlogit=10.0,
            max_du_l2_norm=8.0,
        )
        target_total = h11 + float(newton_gain) * dx_star
        w_samples = w_fisher

    if surprise_scores_cal is not None:
        s_arr = np.asarray(surprise_scores_cal, dtype=np.float32).reshape(n_tok)
        surp_boost = np.where(s_arr > float(tau_err), np.clip(s_arr / max(float(tau_err), 1e-5), 0.5, 4.0), 0.15)
        w_samples = (w_samples * surp_boost).astype(np.float32)

    z_feat = u26 @ u_down
    residual_y = target_total - base_align
    w_up = solve_weighted_woodbury_ridge_np(
        z_feat=z_feat,
        delta_y=residual_y,
        sample_weights=w_samples,
        ridge_ratio=float(ridge_ratio),
        col_standardize=True,
    )
    emb_loop = np.zeros((2, c_dim), dtype=np.float32)
    return LoopedCoreBridgeWeights(
        ln_w=ln_w,
        ln_b=ln_b,
        d_scale=d_scale,
        b_shift=b_shift,
        u_down=u_down,
        w_up=w_up.astype(np.float32),
        emb_loop=emb_loop,
    )


def make_identity_zero_loop_bridge_np(hidden_size: int, bridge_rank: int = 16) -> LoopedCoreBridgeWeights:
    """Creates a clean near-identity zero-offset bridge (`beta_k = 0` is bit-identical `0.000000` baseline)."""
    c = int(hidden_size)
    r = min(int(bridge_rank), c)
    u_down = np.zeros((c, r), dtype=np.float32)
    u_down[np.arange(r), np.arange(r)] = 1.0
    return LoopedCoreBridgeWeights(
        ln_w=np.ones((c,), dtype=np.float32),
        ln_b=np.zeros((c,), dtype=np.float32),
        d_scale=np.ones((c,), dtype=np.float32),
        b_shift=np.zeros((c,), dtype=np.float32),
        u_down=u_down,
        w_up=np.zeros((r, c), dtype=np.float32),
        emb_loop=np.zeros((2, c), dtype=np.float32),
    )


def compute_surprise_woodbury_weights_np(
    surprise_e: np.ndarray,
    tau_err: float,
    max_weight: float = 4.0,
    boilerplate_floor: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes binary episodic memory write-gate `g_mem in {0, 1}` and continuous Woodbury sample
    weights `w_surprise(t) = g_mem * clip(e_t / tau_err, 0, max_weight) + (1 - g_mem) * boilerplate_floor`.
    """
    e = np.asarray(surprise_e, dtype=np.float32).reshape(-1)
    tau = max(float(tau_err), 1e-6)
    g_mem = (e > tau).astype(np.int32)
    w_pos = np.clip(e / tau, 0.0, float(max_weight)).astype(np.float32)
    w_surp = np.where(g_mem > 0, w_pos, np.float32(boilerplate_floor)).astype(np.float32)
    return g_mem, w_surp


def compute_memory_write_snr_np(weights: np.ndarray, key_entity_mask: np.ndarray) -> float:
    """
    Signal-to-Noise Ratio of episodic / Woodbury memory writes:
        SNR = (mean weight on Key Entities) / max(mean weight on Boilerplate, 1e-6)
        AND total energy ratio `(sum_{key} w_t) / max(sum_{boilerplate} w_t, 1e-6)`.
    Returns total signal-to-boilerplate write energy ratio.
    """
    w = np.maximum(np.asarray(weights, dtype=np.float32).reshape(-1), 0.0)
    km = np.asarray(key_entity_mask, dtype=np.float32).reshape(-1) > 0.5
    sig = float(np.sum(w[km]))
    noise = float(np.sum(w[~km]))
    return sig / max(noise, 1e-6)


# ==============================================================================
# Exact NumPy Reference 32-Layer WKV-7 + Token-Shift Engine for Unit Verification
# ==============================================================================

def wkv7_single_token_layer_np(
    x_t: np.ndarray,
    v_first_in: Optional[np.ndarray],
    lyr: Dict[str, np.ndarray],
    state_l: Dict[str, np.ndarray],
    is_l0: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Authentic single-token `RWKV-7` (`DPLR WKV-7` + `att_prev`/`ffn_prev` causal token-shift + `ReLU^2` FFN)
    reference step in FP32 (`0% Softmax Attention`).
    State evolution per head `h`:
        S_new = S_old @ diag(exp(-exp(w))) + (S_old @ kk_norm) @ (kk_norm * a)^T + v^T @ k_mod  (exact RWKV-7 DPLR)
    """
    x = np.asarray(x_t, dtype=np.float32).reshape(-1)
    c_dim = int(x.shape[0])
    n_head = int(lyr["n_head"])
    head_dim = c_dim // n_head

    ln1_x = layer_norm_np(x, lyr["ln1_w"], lyr["ln1_b"])
    xx = np.asarray(state_l["att_prev"], dtype=np.float32) - ln1_x

    xr = ln1_x + xx * lyr["x_r"]
    xw = ln1_x + xx * lyr["x_w"]
    xk = ln1_x + xx * lyr["x_k"]
    xv = ln1_x + xx * lyr["x_v"]
    xa = ln1_x + xx * lyr["x_a"]
    xg = ln1_x + xx * lyr["x_g"]

    r = xr @ lyr["w_r"]
    k = xk @ lyr["w_k"]
    v_raw = xv @ lyr["w_v"]
    if is_l0 or v_first_in is None:
        v_first = v_raw.copy()
        v = v_raw
    else:
        v_first = np.asarray(v_first_in, dtype=np.float32)
        v_gate = 1.0 / (1.0 + np.exp(-np.clip(lyr["v0"], -30.0, 30.0)))
        v = v_raw + (v_first - v_raw) * v_gate

    w_pre = lyr["w0"] + np.tanh(xw @ lyr["w1"]) @ lyr["w2"]
    w_log = -_softplus_np(-w_pre) - 0.5
    decay = np.exp(-np.exp(w_log)).reshape(n_head, head_dim)

    a = (1.0 / (1.0 + np.exp(-np.clip(lyr["a0"] + (xa @ lyr["a1"]) @ lyr["a2"], -30.0, 30.0)))).reshape(n_head, head_dim)
    g = (1.0 / (1.0 + np.exp(-np.clip(xg @ lyr["g1"], -30.0, 30.0)))) @ lyr["g2"]

    kk = (k * lyr["k_k"]).reshape(n_head, head_dim)
    kk_norm = kk / np.maximum(np.linalg.norm(kk, axis=-1, keepdims=True), 1e-6)
    k_mod = (k * (1.0 + (a.reshape(-1) - 1.0) * lyr["k_a"])).reshape(n_head, head_dim)

    rh = r.reshape(n_head, head_dim)
    vh = v.reshape(n_head, head_dim)
    s_old = np.asarray(state_l["wkv"], dtype=np.float32)  # [H, D, D] (row=v, col=k)

    # Exact RWKV-7 DPLR update: S_t = S_{t-1} * decay - (S_{t-1} @ kk_norm) @ (kk_norm * a)^T + v @ k_mod^T
    sa = np.einsum("hvi,hi->hv", s_old, -kk_norm)
    b_vec = kk_norm * a
    s_new = s_old * decay[:, None, :] + np.einsum("hv,hk->hvk", sa, b_vec) + np.einsum("hv,hk->hvk", vh, k_mod)

    y_wkv = np.einsum("hvk,hk->hv", s_new, rh)
    y_bonus = np.sum(rh * k_mod * lyr["r_k"].reshape(n_head, head_dim), axis=-1, keepdims=True) * vh
    att_h = y_wkv + y_bonus

    # GroupNorm across heads
    mu_h = np.mean(att_h, axis=-1, keepdims=True)
    var_h = np.mean((att_h - mu_h) ** 2, axis=-1, keepdims=True)
    att_gn = ((att_h - mu_h) / np.sqrt(var_h + 64e-5)).reshape(c_dim) * lyr["ln_x_w"] + lyr["ln_x_b"]
    att_out = (att_gn * g) @ lyr["w_o"]
    x_mid = x + att_out

    ln2_x = layer_norm_np(x_mid, lyr["ln2_w"], lyr["ln2_b"])
    kf = ln2_x + (np.asarray(state_l["ffn_prev"], dtype=np.float32) - ln2_x) * lyr["ffn_x_k"]
    act_f = np.square(np.maximum(kf @ lyr["w_fk"], 0.0))
    x_out = x_mid + act_f @ lyr["w_fv"]

    new_state = {
        "att_prev": ln1_x.astype(np.float32),
        "ffn_prev": ln2_x.astype(np.float32),
        "wkv": s_new.astype(np.float32),
    }
    return x_out.astype(np.float32), v_first.astype(np.float32), new_state


class SurpriseGatedLoopedAutopilot:
    """
    Reference 4-Way Decomposed `Surprise-Gated Looped Depth [L12..L26]` + `S_proc` Autopilot controller.

    Supports all 4 isolated experimental arms of Stand 7.2:
      - `arm0_standard_1pass`: `m_t == 1` always, uniform memory write `g_mem == 1, w == 1`;
      - `arm1_naive_looped_no_rollback`: `m_t == 2` always WITHOUT `S_{t-1}` shadow-state rollback
        (demonstrates `WKV-7` double-decay `exp(2 w_t)` and token-shift `xx -> 0` corruption);
      - `arm2_always_looped_shadow_guarded`: `m_t == 2` always WITH `S_{t-1}` shadow-state rollback;
      - `arm3_surprise_gated_autopilot`: adaptive `m_t in {1, 2, 3}` with `S_proc` autopilot (`m_t=1, g_mem=0`)
        on routine tokens (`e_t <= tau_err`) and shadow-state guarded looped depth + surprise-weighted
        memory write (`g_mem=1, w_surprise = clip(e_t / tau_err, 0, 4)`) on high-surprise decision tokens.
    """

    def __init__(
        self,
        cfg: SurpriseLoopedAutopilotConfig,
        bridge: LoopedCoreBridgeWeights,
        probe: Optional[L26SurpriseProbeWeights] = None,
        rosa_symbol_lookup_fn: Optional[Callable[[int, np.ndarray], Optional[np.ndarray]]] = None,
    ) -> None:
        self.cfg = cfg
        self.bridge = bridge
        self.probe = probe
        self.rosa_symbol_lookup_fn = rosa_symbol_lookup_fn
        self.decomposition = FunctionalBlockDecompositionSpec(
            prefix_range_0b=(0, cfg.core_start_0b),
            core_range_0b=(cfg.core_start_0b, cfg.core_end_excl_0b),
            readout_range_0b=(cfg.core_end_excl_0b, cfg.n_layers),
        )
        self.rosa_lookup_calls: int = 0

    @staticmethod
    def clone_layer_states_np(states: Sequence[Dict[str, np.ndarray]]) -> List[Dict[str, np.ndarray]]:
        return [
            {
                "att_prev": np.array(s["att_prev"], dtype=np.float32, copy=True),
                "ffn_prev": np.array(s["ffn_prev"], dtype=np.float32, copy=True),
                "wkv": np.array(s["wkv"], dtype=np.float32, copy=True),
            }
            for s in states
        ]

    def step_token_np(
        self,
        tok_id: int,
        emb_vec: np.ndarray,
        ln0_w: np.ndarray,
        ln0_b: np.ndarray,
        ln_out_w: np.ndarray,
        ln_out_b: np.ndarray,
        w_head_f32: np.ndarray,
        layers: Sequence[Dict[str, np.ndarray]],
        states: List[Dict[str, np.ndarray]],
        homeo_state: Optional[HomeostaticSurpriseState] = None,
        *,
        arm_mode: str = "arm3_surprise_gated_autopilot",
        override_probe_logits: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]], AutopilotStepTelemetry, HomeostaticSurpriseState]:
        """Executes a single macro-token step under the selected experimental arm."""
        if arm_mode not in (
            "arm0_standard_1pass",
            "arm1_naive_looped_no_rollback",
            "arm2_always_looped_shadow_guarded",
            "arm3_surprise_gated_autopilot",
        ):
            raise ValueError(f"Unknown arm_mode={arm_mode!r}")

        c0 = int(self.cfg.core_start_0b)
        c1 = int(self.cfg.core_end_excl_0b)
        n_l = int(self.cfg.n_layers)

        new_states = self.clone_layer_states_np(states)
        x = layer_norm_np(emb_vec, ln0_w, ln0_b)
        v_first: Optional[np.ndarray] = None

        # 1. Prefix L1..L11 (0..c0-1): runs ONCE per token
        for li in range(0, c0):
            x, v_first, new_states[li] = wkv7_single_token_layer_np(
                x, v_first, layers[li], new_states[li], is_l0=(li == 0)
            )
        h_l11 = x.copy()

        # Snapshot immutable pre-token shadow state S_{t-1} for Algorithmic Core L12..L26 (c0..c1-1)
        shadow_core_prev = self.clone_layer_states_np(new_states[c0:c1])

        # 2. Algorithmic Core Pass 1
        cur_core_states = self.clone_layer_states_np(shadow_core_prev)
        h_cur = h_l11
        for idx, li in enumerate(range(c0, c1)):
            h_cur, v_first, cur_core_states[idx] = wkv7_single_token_layer_np(
                h_cur, v_first, layers[li], cur_core_states[idx], is_l0=(li == 0)
            )
        h_l26_p1 = h_cur.copy()

        # 3. Fast Homeostatic Surprise Evaluation at Exit of L26 (before L27..L32!)
        if override_probe_logits is not None:
            p_logits = np.asarray(override_probe_logits, dtype=np.float32)
        elif self.probe is not None:
            p_logits = compute_surprise_probe_logits_np(h_l26_p1, self.probe)
        else:
            u_tmp = layer_norm_np(h_l26_p1, ln_out_w, ln_out_b)
            p_logits = u_tmp @ w_head_f32

        telem_raw, next_homeo = evaluate_homeostatic_surprise_from_signals_np(
            p_logits, h_l11, h_l26_p1, self.cfg, homeo_state
        )

        if arm_mode == "arm0_standard_1pass":
            m_eff, g_mem_eff, w_surp_eff = 1, 1, 1.0
            rollback_guard = True
        elif arm_mode == "arm1_naive_looped_no_rollback":
            m_eff, g_mem_eff, w_surp_eff = 2, 1, 1.0
            rollback_guard = False
        elif arm_mode == "arm2_always_looped_shadow_guarded":
            m_eff, g_mem_eff, w_surp_eff = 2, 1, 1.0
            rollback_guard = True
        else:
            m_eff = int(telem_raw.m_t)
            g_mem_eff = int(telem_raw.g_mem)
            w_surp_eff = float(telem_raw.w_surprise)
            rollback_guard = True

        # 4. Optional Recurrent Thinking Passes k = 2 .. m_eff over L12..L26
        h_l26_k = h_l26_p1
        for pass_num in range(2, m_eff + 1):
            beta_k = float(self.cfg.beta_pass2 if pass_num == 2 else self.cfg.beta_pass3)
            h_in_next = apply_loop_bridge_np(h_l11, h_l26_k, self.bridge, beta_k=beta_k, pass_idx=pass_num - 2)
            # CRITICAL SHADOW-STATE INVARIANT:
            # Shadow-guarded arms reset to `S_{t-1}` (`shadow_core_prev`), whereas Naive Arm 1 evolves
            # sequentially on top of `cur_core_states` (causing double WKV-7 decay & token-shift collapse!).
            base_core_states = (
                self.clone_layer_states_np(shadow_core_prev)
                if rollback_guard
                else self.clone_layer_states_np(cur_core_states)
            )
            h_walk = h_in_next
            for idx, li in enumerate(range(c0, c1)):
                h_walk, v_first, base_core_states[idx] = wkv7_single_token_layer_np(
                    h_walk, v_first, layers[li], base_core_states[idx], is_l0=(li == 0)
                )
            h_l26_k = h_walk
            cur_core_states = base_core_states

        # Commit ONLY final converged pass `k = m_eff` into `new_states[c0:c1]`
        for idx, li in enumerate(range(c0, c1)):
            new_states[li] = cur_core_states[idx]

        # 5. Readout Detokenizer L27..L32 (c1..n_l-1): runs ONCE per token!
        h_read = h_l26_k
        for li in range(c1, n_l):
            h_read, v_first, new_states[li] = wkv7_single_token_layer_np(
                h_read, v_first, layers[li], new_states[li], is_l0=(li == 0)
            )

        # 6. Decoupled Exact Symbol Lookup (`Single Alphabet-ROSA 256` hook): strictly <= 1 call/token!
        if self.rosa_symbol_lookup_fn is not None:
            self.rosa_lookup_calls += 1
            rosa_delta = self.rosa_symbol_lookup_fn(int(tok_id), h_read)
            if rosa_delta is not None:
                h_read = h_read + np.asarray(rosa_delta, dtype=np.float32)

        logits = layer_norm_np(h_read, ln_out_w, ln_out_b) @ w_head_f32
        telem = dataclasses.replace(
            telem_raw,
            m_t=m_eff,
            g_mem=g_mem_eff,
            w_surprise=w_surp_eff,
            is_autopilot_s_proc=(m_eff == 1),
        )
        return logits.astype(np.float32), new_states, telem, next_homeo


# ==============================================================================
# On-Device JAX / TPU v5e Kernels (`0% Softmax Attention`, Zero Host Roundtrips)
# ==============================================================================

def compute_l26_surprise_jax(
    h_l11: Any,
    h_l26_p1: Any,
    probe_d: Dict[str, Any],
    cfg: SurpriseLoopedAutopilotConfig,
    mm_dtype: Any = None,
) -> Tuple[Any, Any, Any, Any]:
    """
    On-device `< 0.05 ms` TPU MXU L26 surprise probe (`[1, 1, C] -> scalar e_t, ent_norm, m_def, v_jump`).
    Avoids running `L27..L32` and projects onto compact `V_probe = 4096` INT8 sub-head.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    dt = jnp.bfloat16 if mm_dtype is None else mm_dtype
    h11 = h_l11.reshape(-1).astype(jnp.float32)
    h26 = h_l26_p1.reshape(-1).astype(jnp.float32)

    mu26 = jnp.mean(h26)
    var26 = jnp.mean(jnp.square(h26 - mu26))
    u26 = (h26 - mu26) * lax.rsqrt(var26 + 1e-5) * probe_d["ln26_w"] + probe_d["ln26_b"]

    r_p = int(probe_d["w_res_to_32"].shape[0])
    g_p = int(h26.shape[0]) // r_p
    z26 = jnp.sum(u26.reshape(g_p, r_p), axis=0) * np.float32(1.0 / math.sqrt(float(g_p)))
    h32_hat = h26 + jnp.matmul(z26, probe_d["w_res_to_32"])

    mu_o = jnp.mean(h32_hat)
    var_o = jnp.mean(jnp.square(h32_hat - mu_o))
    u_out = (h32_hat - mu_o) * lax.rsqrt(var_o + 1e-5) * probe_d["ln_out_w"] + probe_d["ln_out_b"]

    lg_sub = (
        lax.dot_general(
            u_out[None, :].astype(dt),
            probe_d["w_subhead_i8"].astype(dt),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )[0]
        * probe_d["w_subhead_sc"]
    )
    k = int(cfg.probe_topk)
    top_vals, _ = lax.top_k(lg_sub, k)
    margin_12 = top_vals[0] - top_vals[1]
    m_ref = np.float32(max(float(cfg.margin_ref), 1e-4))
    m_def = jax.nn.softplus(m_ref - margin_12) / m_ref

    p_top = jax.nn.softmax(top_vals)
    ent_norm = -jnp.sum(p_top * jnp.log(jnp.maximum(p_top, 1e-9))) / np.float32(math.log(float(k)))

    n11 = jnp.sqrt(jnp.sum(h11 * h11) + 1e-10)
    ndiff = jnp.sqrt(jnp.sum(jnp.square(h26 - h11)) + 1e-10)
    v_jump = ndiff / jnp.maximum(n11, 1e-5)
    v_exc = jax.nn.softplus(v_jump - np.float32(cfg.velocity_ref))

    e_t = (
        np.float32(cfg.alpha_entropy) * ent_norm
        + np.float32(cfg.alpha_margin) * m_def
        + np.float32(cfg.alpha_velocity) * v_exc
    )
    return e_t, ent_norm, m_def, v_jump


def apply_loop_bridge_jax(
    h_l11: Any,
    h_l26_k: Any,
    bridge_d: Dict[str, Any],
    beta_k: Any,
    pass_idx: int = 0,
) -> Any:
    """
    On-device JAX `Proj_loop(LN(h_{L26}^{(k)}))`:
        h_in^{(k+1)} = (1 - β_k) h_{L11} + β_k Proj_loop(LN(h_{L26}^{(k)})) + β_k emb_loop[pass_idx]
    Exact `0.000000` diff vs `h_l11` when `beta_k == 0.0`.
    """
    import jax.numpy as jnp
    from jax import lax

    h11 = h_l11.astype(jnp.float32)
    b = jnp.asarray(beta_k, dtype=jnp.float32)
    h26 = h_l26_k.astype(jnp.float32)
    mu = jnp.mean(h26, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(h26 - mu), axis=-1, keepdims=True)
    u26 = (h26 - mu) * lax.rsqrt(var + 1e-5) * bridge_d["ln_w"] + bridge_d["ln_b"]

    z_low = jnp.matmul(u26, bridge_d["u_down"])
    proj_loop = u26 * bridge_d["d_scale"] + bridge_d["b_shift"] + jnp.matmul(z_low, bridge_d["w_up"])
    emb_k = bridge_d["emb_loop"][int(pass_idx)]
    return jnp.where(b == 0.0, h11, (1.0 - b) * h11 + b * proj_loop + b * emb_k)
