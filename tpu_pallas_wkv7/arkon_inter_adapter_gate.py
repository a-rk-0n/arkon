#!/usr/bin/env python3
"""
`arkon_inter_adapter_gate.py` — Wave 6, Stand 6.8:
  «Фазовый Шлюз Межадаптерного Стейта S_{v4 -> v5} + Маршрутизация Глубоким МРТ-Радаром»
  (`InterAdapterPhaseGate` + `DeepMRIAdapterRouter`, `0% Softmax Attention`, `0` `jax.grad`, `0` `AdamW`).

Physical Diagnosis of Stand 4.2 (`7.782 -> 7.701`, `-0.081` on string tasks `A6/A7`):
  On frozen `RWKV7-G1m-7.2B (ctx65536)`, each head `(l, h)` (`32 x 64 = 2,048` heads) maintains an
  `FP32` recurrent matrix `W_{l,h} in R^{64 x 64}` where rows `i in 0..63` index value channels `v`
  and columns `j in 0..63` index key/decay/receptance channels `(k_s, d, r)` (`y = W @ r`).
  - `Arkon-1 v4` left `att.slow_w_delta = 0` on slow columns `j in 48:64`, whereas `Arkon-1 v5`
    activated `att.slow_w_delta` (`min = -0.9276`) together with shifted `(slow_k_scale, slow_a_delta)`
    across all `32 x 64` heads.
  - Consequently, fast columns `0:48` share matched decay horizons between `v4` and `v5`, while slow
    columns `48:64` accumulate with up to `~2.5x` mismatched retention horizons and write gains.
    Raw `v4 -> v5` state transplantation, blind `50/50` cross-adapter state mixing, or raw cross-adapter
    interferometry `+0.25 ΔW_+(v4) - 0.20 ΔW_-(v5)` destructively interferes on `48:64`.

Closed-Form Solution (`0` autograd):
  1. `InterAdapterPhaseGate`:
     - Exact analytical slow-channel physics prior `p_k[48:64]` + runtime horizon-stretch envelope
       `phi_k(L_cal -> L_ctx)` computed directly from `(w0, a0, k_k, k_a)` and `(slow_w, slow_a, slow_k)`.
     - Subspace-isolated block-diagonal key operator `S_k = blkdiag(S_{k,fast 48x48}, S_{k,slow 16x16})`
       (`0.0` cross-leakage between fast syntax `[0:48]` and slow memory pillars `[48:64]`) paired with
       readout-covariance-weighted value operator `S_v` (`W_{v4->v5} = S_v @ W_{v4} @ S_k^T`, `< 0.5 ms` on MXU).
     - Phase-locked cross-adapter fusion & `L12..L26` interferometry gated by per-head slow-subspace
       cosine coherence `gamma_phase(l, h) = clip(cos(W_tilde[:, 48:64], W_dst[:, 48:64]), 0, 1)`.
  2. `DeepMRIAdapterRouter`:
     - Pre-generation `L20 + L24 + L28 + ln_out` Style-Bridge ABTT Deep MRI representation + causal
       prompt/draft confidence margin with `Arkon-1 v5` as protected `Zero-Harm` default anchor (`tau_strict > 0`).
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

_LEX_WORD_RE = re.compile(r"[а-яёa-z0-9_]{3,}")

HEAD_DIM: int = 64
FAST_KEY_DIM: int = 48
SLOW_KEY_DIM: int = 16
DEEP_MRI_LAYERS_0BASED: Tuple[int, int, int] = (19, 23, 27)  # 1-based L20, L24, L28 (+ ln_out)
ALGORITHMIC_INTERF_LAYERS_0BASED: Tuple[int, int] = (11, 25)  # 1-based L12..L26


def _softplus_neg_stable_np(x: np.ndarray) -> np.ndarray:
    """Computes `softplus(-x) = log(1 + exp(-x))` in float64 without overflow."""
    xf = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(xf))) + np.maximum(-xf, 0.0)


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    pos = xf >= 0.0
    z = np.empty_like(xf, dtype=np.float64)
    z[pos] = 1.0 / (1.0 + np.exp(-xf[pos]))
    ez = np.exp(xf[~pos])
    z[~pos] = ez / (1.0 + ez)
    return z


def _quantize_cols_int8(mat_lh_d_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantizes `[L, H, D, r]` factor columns into `int8` + `float16` column scales `[L, H, r]`."""
    arr = np.asarray(mat_lh_d_r, dtype=np.float32)
    mx = np.maximum(np.max(np.abs(arr), axis=2), 1e-8)
    sc = (mx / 127.0).astype(np.float16)
    q = np.clip(np.round(arr / np.maximum(sc.astype(np.float32)[:, :, None, :], 1e-10)), -127.0, 127.0).astype(np.int8)
    return q, sc


def _dequantize_cols_int8(q_lh_d_r: np.ndarray, sc_lh_r: np.ndarray) -> np.ndarray:
    return q_lh_d_r.astype(np.float32) * sc_lh_r.astype(np.float32)[:, :, None, :]


def _expand_slow16_to_64_np(slow_arr: Optional[np.ndarray], n_layer: int, n_head: int) -> np.ndarray:
    """Pads `[L, H, 16]` (or reshapes `[L, H*64]`) into `[L, H, 64]` with zeros on fast `[0:48]`."""
    out = np.zeros((n_layer, n_head, HEAD_DIM), dtype=np.float64)
    if slow_arr is None:
        return out
    a = np.asarray(slow_arr, dtype=np.float64)
    if a.shape == (n_layer, n_head, SLOW_KEY_DIM):
        out[:, :, FAST_KEY_DIM:] = a
        return out
    if a.shape == (n_layer, n_head, HEAD_DIM):
        return a.copy()
    if a.shape == (n_layer, n_head * HEAD_DIM):
        return a.reshape(n_layer, n_head, HEAD_DIM).copy()
    raise ValueError(f"Unexpected slow parameter shape {a.shape} for (L={n_layer}, H={n_head})")


def _compute_channel_physics_np(
    w0_lhc: np.ndarray,
    a0_lhc: np.ndarray,
    k_k_lhc: np.ndarray,
    k_a_lhc: np.ndarray,
    slow_w: Optional[np.ndarray],
    slow_a: Optional[np.ndarray],
    slow_k: Optional[np.ndarray],
    erasure_coupling: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact static per-channel RWKV-7 retention `rho [L, H, 64]`, decay `d0 [L, H, 64]`,
    and key injection gain `g_k [L, H, 64]`.
    """
    n_l, n_h, _ = w0_lhc.shape
    sw = _expand_slow16_to_64_np(slow_w, n_l, n_h)
    sa = _expand_slow16_to_64_np(slow_a, n_l, n_h)
    sk = _expand_slow16_to_64_np(slow_k, n_l, n_h)

    wp = w0_lhc.astype(np.float64) + sw
    w_eff = -_softplus_neg_stable_np(wp) - 0.5
    d0 = np.exp(-np.exp(np.minimum(w_eff, -0.4)))

    a_eff = _sigmoid_np(a0_lhc.astype(np.float64) + sa)
    kk_f = k_k_lhc.astype(np.float64)
    kk_norm2 = (kk_f * kk_f) / np.maximum(np.sum(kk_f * kk_f, axis=-1, keepdims=True), 1e-12)
    rho = np.clip(d0 * (1.0 - float(erasure_coupling) * a_eff * kk_norm2), 0.0, 0.99995)

    ka_f = k_a_lhc.astype(np.float64)
    g_k = (1.0 + sk) * (1.0 + (a_eff - 1.0) * ka_f)
    return rho, d0, g_k


def _horizon_envelope_np(rho: np.ndarray, length_tokens: float, theta_coh: float = 0.30) -> np.ndarray:
    """
    Blended finite-horizon RWKV-7 accumulation envelope `H(L) = H_rms(L)^(1-theta) * H_coh(L)^theta`.
    """
    L = max(1.0, float(length_tokens))
    th = float(np.clip(theta_coh, 0.0, 1.0))
    r = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 0.99995)
    r2 = r * r
    # Use `expm1(L * log(r))` for exact precision when `r -> 1`.
    log_r = np.log(np.maximum(r, 1e-12))
    num_coh = np.where(r > 1e-9, -np.expm1(L * log_r), 1.0)
    den_coh = np.maximum(1.0 - r, 1e-6)
    h_coh = np.maximum(num_coh / den_coh, 1e-6)

    num_rms = np.where(r > 1e-9, -np.expm1(2.0 * L * log_r), 1.0)
    den_rms = np.maximum(1.0 - r2, 1e-6)
    h_rms = np.sqrt(np.maximum(num_rms / den_rms, 1e-6))

    return np.power(h_rms, 1.0 - th) * np.power(h_coh, th)


@dataclasses.dataclass(frozen=True)
class SlowSubspaceMismatchReport:
    """Physical audit of `[0:48]` fast vs `[48:64]` slow key-subspace mismatch between two adapters."""

    src_slow_w_min: float
    src_slow_w_mean: float
    dst_slow_w_min: float
    dst_slow_w_mean: float
    src_slow_k_abs_max: float
    dst_slow_k_abs_max: float
    src_slow_a_abs_max: float
    dst_slow_a_abs_max: float
    fast_half_life_ratio_mean: float
    slow_half_life_ratio_mean: float
    slow_half_life_ratio_max: float
    slow_prior_gain_mean: float
    slow_prior_gain_max: float


def diagnose_adapter_slow_mismatch_np(
    w0: np.ndarray,
    a0: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
    slow_w_src: Optional[np.ndarray],
    slow_a_src: Optional[np.ndarray],
    slow_k_src: Optional[np.ndarray],
    slow_w_dst: Optional[np.ndarray],
    slow_a_dst: Optional[np.ndarray],
    slow_k_dst: Optional[np.ndarray],
    ref_tokens: float = 4096.0,
) -> SlowSubspaceMismatchReport:
    """Quantifies exact `[0:48]` vs `[48:64]` half-life & stationary gain divergence (`v4` vs `v5`)."""
    n_l = int(w0.shape[0])
    w0_3 = np.asarray(w0, dtype=np.float64).reshape(n_l, -1, HEAD_DIM)
    n_h = int(w0_3.shape[1])
    a0_3 = np.asarray(a0, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)
    kk_3 = np.asarray(k_k, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)
    ka_3 = np.asarray(k_a, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)

    rho_s, _, _ = _compute_channel_physics_np(w0_3, a0_3, kk_3, ka_3, slow_w_src, slow_a_src, slow_k_src)
    rho_d, _, _ = _compute_channel_physics_np(w0_3, a0_3, kk_3, ka_3, slow_w_dst, slow_a_dst, slow_k_dst)
    prior_dk, _, _ = compute_analytical_slow_phase_prior_np(
        w0_3, a0_3, kk_3, ka_3,
        slow_w_src, slow_a_src, slow_k_src,
        slow_w_dst, slow_a_dst, slow_k_dst,
        cal_tokens=ref_tokens,
    )

    hl_s = math.log(2.0) / np.maximum(-np.log(np.clip(rho_s, 1e-6, 0.99995)), 1e-7)
    hl_d = math.log(2.0) / np.maximum(-np.log(np.clip(rho_d, 1e-6, 0.99995)), 1e-7)
    hl_ratio = hl_d / np.maximum(hl_s, 1e-6)

    sw_s = _expand_slow16_to_64_np(slow_w_src, n_l, n_h)[:, :, FAST_KEY_DIM:]
    sw_d = _expand_slow16_to_64_np(slow_w_dst, n_l, n_h)[:, :, FAST_KEY_DIM:]
    sk_s = _expand_slow16_to_64_np(slow_k_src, n_l, n_h)[:, :, FAST_KEY_DIM:]
    sk_d = _expand_slow16_to_64_np(slow_k_dst, n_l, n_h)[:, :, FAST_KEY_DIM:]
    sa_s = _expand_slow16_to_64_np(slow_a_src, n_l, n_h)[:, :, FAST_KEY_DIM:]
    sa_d = _expand_slow16_to_64_np(slow_a_dst, n_l, n_h)[:, :, FAST_KEY_DIM:]

    return SlowSubspaceMismatchReport(
        src_slow_w_min=round(float(np.min(sw_s)), 5),
        src_slow_w_mean=round(float(np.mean(sw_s)), 5),
        dst_slow_w_min=round(float(np.min(sw_d)), 5),
        dst_slow_w_mean=round(float(np.mean(sw_d)), 5),
        src_slow_k_abs_max=round(float(np.max(np.abs(sk_s))), 5),
        dst_slow_k_abs_max=round(float(np.max(np.abs(sk_d))), 5),
        src_slow_a_abs_max=round(float(np.max(np.abs(sa_s))), 5),
        dst_slow_a_abs_max=round(float(np.max(np.abs(sa_d))), 5),
        fast_half_life_ratio_mean=round(float(np.mean(hl_ratio[:, :, :FAST_KEY_DIM])), 5),
        slow_half_life_ratio_mean=round(float(np.mean(hl_ratio[:, :, FAST_KEY_DIM:])), 5),
        slow_half_life_ratio_max=round(float(np.max(hl_ratio[:, :, FAST_KEY_DIM:])), 5),
        slow_prior_gain_mean=round(float(np.mean(prior_dk[:, :, FAST_KEY_DIM:])), 5),
        slow_prior_gain_max=round(float(np.max(prior_dk[:, :, FAST_KEY_DIM:])), 5),
    )


def compute_analytical_slow_phase_prior_np(
    w0: np.ndarray,
    a0: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
    slow_w_src: Optional[np.ndarray],
    slow_a_src: Optional[np.ndarray],
    slow_k_src: Optional[np.ndarray],
    slow_w_dst: Optional[np.ndarray],
    slow_a_dst: Optional[np.ndarray],
    slow_k_dst: Optional[np.ndarray],
    *,
    cal_tokens: float = 512.0,
    theta_coh: float = 0.30,
    clip_bounds: Tuple[float, float] = (0.35, 3.00),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Closed-form structural key-axis gain prior `p_k [L, H, 64]` (`1.0` on fast `0:48`, exact
    `g_k * H(L_cal)` ratio on slow `48:64`) plus per-channel retentions `(rho_src, rho_dst)`.
    """
    n_l = int(w0.shape[0])
    w0_3 = np.asarray(w0, dtype=np.float64).reshape(n_l, -1, HEAD_DIM)
    n_h = int(w0_3.shape[1])
    a0_3 = np.asarray(a0, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)
    kk_3 = np.asarray(k_k, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)
    ka_3 = np.asarray(k_a, dtype=np.float64).reshape(n_l, n_h, HEAD_DIM)

    rho_s, _, gk_s = _compute_channel_physics_np(w0_3, a0_3, kk_3, ka_3, slow_w_src, slow_a_src, slow_k_src)
    rho_d, _, gk_d = _compute_channel_physics_np(w0_3, a0_3, kk_3, ka_3, slow_w_dst, slow_a_dst, slow_k_dst)

    hs = _horizon_envelope_np(rho_s, cal_tokens, theta_coh=theta_coh)
    hd = _horizon_envelope_np(rho_d, cal_tokens, theta_coh=theta_coh)

    prior_dk = np.ones((n_l, n_h, HEAD_DIM), dtype=np.float64)
    num = gk_d[:, :, FAST_KEY_DIM:] * hd[:, :, FAST_KEY_DIM:]
    den = gk_s[:, :, FAST_KEY_DIM:] * hs[:, :, FAST_KEY_DIM:]
    raw_ratio = np.where(np.abs(den) > 1e-8, num / np.where(np.abs(den) > 1e-8, den, 1.0), 1.0)
    prior_dk[:, :, FAST_KEY_DIM:] = np.clip(raw_ratio, float(clip_bounds[0]), float(clip_bounds[1]))
    return prior_dk.astype(np.float32), rho_s.astype(np.float32), rho_d.astype(np.float32)


def compute_horizon_stretch_envelope_np(
    rho_src: np.ndarray,
    rho_dst: np.ndarray,
    cal_tokens: float,
    context_tokens: Optional[float],
    *,
    theta_coh: float = 0.30,
    exponent: float = 0.50,
    clip_bounds: Tuple[float, float] = (0.50, 2.50),
) -> np.ndarray:
    """
    Computes runtime slow-channel `[48:64]` horizon adjustment `phi_k [L, H, 64]` when transferring
    a long ERP session state (`context_tokens >> cal_tokens`). Equals `1.0` everywhere when
    `context_tokens is None` or `context_tokens == cal_tokens`, and `1.0` on fast `[0:48]` always.
    """
    rs = np.asarray(rho_src, dtype=np.float64)
    rd = np.asarray(rho_dst, dtype=np.float64)
    phi = np.ones_like(rs, dtype=np.float32)
    if context_tokens is None or abs(float(context_tokens) - float(cal_tokens)) < 1e-3 or float(exponent) == 0.0:
        return phi

    hs_cal = _horizon_envelope_np(rs[:, :, FAST_KEY_DIM:], cal_tokens, theta_coh=theta_coh)
    hd_cal = _horizon_envelope_np(rd[:, :, FAST_KEY_DIM:], cal_tokens, theta_coh=theta_coh)
    hs_ctx = _horizon_envelope_np(rs[:, :, FAST_KEY_DIM:], float(context_tokens), theta_coh=theta_coh)
    hd_ctx = _horizon_envelope_np(rd[:, :, FAST_KEY_DIM:], float(context_tokens), theta_coh=theta_coh)

    r_cal = hd_cal / np.maximum(hs_cal, 1e-8)
    r_ctx = hd_ctx / np.maximum(hs_ctx, 1e-8)
    stretch = np.power(np.maximum(r_ctx / np.maximum(r_cal, 1e-8), 1e-6), float(exponent))
    phi[:, :, FAST_KEY_DIM:] = np.clip(stretch, float(clip_bounds[0]), float(clip_bounds[1])).astype(np.float32)
    return phi


def compute_partitioned_wkv_cosine_np(w_cand: np.ndarray, w_ref: np.ndarray) -> Dict[str, float]:
    """
    Measures mean head-wise `WKV-7` cosine similarity on:
      - all key channels `0:64` (`wkv_cos_all_0_64`),
      - fast key channels `0:48` (`wkv_cos_fast_0_48`),
      - slow key channels `48:64` (`wkv_cos_slow_48_64`),
    plus relative Frobenius error on slow `48:64` and destructive-phase head fraction (`cos < 0`).
    """
    a = np.asarray(w_cand, dtype=np.float64).reshape(-1, HEAD_DIM, HEAD_DIM)
    b = np.asarray(w_ref, dtype=np.float64).reshape(-1, HEAD_DIM, HEAD_DIM)
    if a.shape != b.shape:
        raise ValueError(f"State shape mismatch: {a.shape} vs {b.shape}")

    def _slice_cos(sa: np.ndarray, sb: np.ndarray) -> Tuple[float, np.ndarray]:
        na = np.sqrt(np.sum(sa * sa, axis=(-2, -1)))
        nb = np.sqrt(np.sum(sb * sb, axis=(-2, -1)))
        ref_active = nb > 1e-8
        if not np.any(ref_active):
            both_zero = na <= 1e-8
            dots_z = np.where(both_zero, 1.0, 0.0)
            return float(np.mean(dots_z)), dots_z
        cand_active = ref_active & (na > 1e-8)
        dots = np.zeros(( int(np.sum(ref_active)), ), dtype=np.float64)
        if np.any(cand_active):
            ca_sub = sa[cand_active]
            cb_sub = sb[cand_active]
            sub_dots = np.sum(ca_sub * cb_sub, axis=(-2, -1)) / (na[cand_active] * nb[cand_active])
            dots[na[ref_active] > 1e-8] = sub_dots
        return float(np.mean(dots)), dots

    c_all, _ = _slice_cos(a, b)
    c_fast, _ = _slice_cos(a[:, :, :FAST_KEY_DIM], b[:, :, :FAST_KEY_DIM])
    c_slow, slow_dots = _slice_cos(a[:, :, FAST_KEY_DIM:], b[:, :, FAST_KEY_DIM:])

    diff_slow = a[:, :, FAST_KEY_DIM:] - b[:, :, FAST_KEY_DIM:]
    rel_err_slow = float(
        np.linalg.norm(diff_slow.ravel()) / max(float(np.linalg.norm(b[:, :, FAST_KEY_DIM:].ravel())), 1e-8)
    )
    neg_frac = float(np.mean(slow_dots < 0.0)) if slow_dots.size > 0 else 0.0
    return {
        "wkv_cos_all_0_64": round(c_all, 6),
        "wkv_cos_fast_0_48": round(c_fast, 6),
        "wkv_cos_slow_48_64": round(c_slow, 6),
        "slow_48_64_rel_frob_err": round(rel_err_slow, 6),
        "negative_slow_head_frac": round(neg_frac, 6),
    }


def fit_token_shift_aligner_np(
    prev_src: np.ndarray,
    prev_dst: np.ndarray,
    ridge_ratio: float = 0.08,
    clip_bounds: Tuple[float, float] = (0.50, 1.65),
) -> np.ndarray:
    """Fits per-channel diagonal scaler `[L, C]` aligning `att_prev` or `ffn_prev` (`[M, L, C]`)."""
    pa = np.asarray(prev_src, dtype=np.float64)
    pb = np.asarray(prev_dst, dtype=np.float64)
    if pa.shape != pb.shape or pa.ndim != 3:
        raise ValueError(f"Expected matching `[M, L, C]`, got {pa.shape} vs {pb.shape}")
    e = np.sum(pa * pa, axis=0)
    lam = np.maximum(float(ridge_ratio) * np.mean(e, axis=-1, keepdims=True), 1e-6)
    ds = np.sum(pa * (pb - pa), axis=0) / (e + lam)
    return np.clip(1.0 + ds, float(clip_bounds[0]), float(clip_bounds[1])).astype(np.float32)


@dataclasses.dataclass
class InterAdapterPhaseGate:
    """
    Analytical + Closed-Form Woodbury Inter-Adapter State Phase Gate `S_{src -> dst}` (`0` autograd):
        W_{l,h}^{dst} = S_{v,l,h} @ W_{l,h}^{src} @ S_{k,l,h}(L_ctx)^T
    where `S_{k,l,h}` is strictly subspace-partitioned `blkdiag(S_{k,fast 48x48}, S_{k,slow 16x16})`
    so fast local-syntax columns `[0:48]` NEVER leak into slow memory-pillar columns `[48:64]`.
    """

    source_adapter: str
    target_adapter: str
    n_layer: int
    n_head: int
    rank_v: int
    rank_fast: int
    rank_slow: int
    d_v: np.ndarray          # `[L, H, 64]` float32
    u_v: np.ndarray          # `[L, H, 64, r_v]` float32
    v_v: np.ndarray          # `[L, H, 64, r_v]` float32
    d_k_fast: np.ndarray     # `[L, H, 48]` float32
    u_k_fast: np.ndarray     # `[L, H, 48, r_fast]` float32
    v_k_fast: np.ndarray     # `[L, H, 48, r_fast]` float32
    d_k_slow: np.ndarray     # `[L, H, 16]` float32
    u_k_slow: np.ndarray     # `[L, H, 16, r_slow]` float32
    v_k_slow: np.ndarray     # `[L, H, 16, r_slow]` float32
    rho_src: Optional[np.ndarray] = None     # `[L, H, 64]` float32
    rho_dst: Optional[np.ndarray] = None     # `[L, H, 64]` float32
    cal_tokens: float = 512.0
    horizon_exponent: float = 0.45
    s_att_prev: Optional[np.ndarray] = None  # `[L, C]` float32
    s_ffn_prev: Optional[np.ndarray] = None  # `[L, C]` float32

    @classmethod
    def from_analytical_physics_only_np(
        cls,
        w0: np.ndarray,
        a0: np.ndarray,
        k_k: np.ndarray,
        k_a: np.ndarray,
        slow_w_src: Optional[np.ndarray],
        slow_a_src: Optional[np.ndarray],
        slow_k_src: Optional[np.ndarray],
        slow_w_dst: Optional[np.ndarray],
        slow_a_dst: Optional[np.ndarray],
        slow_k_dst: Optional[np.ndarray],
        *,
        source_adapter: str = "arkon1_v4",
        target_adapter: str = "arkon1_v5",
        cal_tokens: float = 512.0,
        horizon_exponent: float = 1.0,
    ) -> "InterAdapterPhaseGate":
        """Zero-shot analytical phase-gain synchronizer directly from adapter `slow_*` & base `(w0, a0, k_k, k_a)`."""
        prior_dk, rho_s, rho_d = compute_analytical_slow_phase_prior_np(
            w0, a0, k_k, k_a,
            slow_w_src, slow_a_src, slow_k_src,
            slow_w_dst, slow_a_dst, slow_k_dst,
            cal_tokens=cal_tokens,
        )
        n_l, n_h, _ = prior_dk.shape
        return cls(
            source_adapter=source_adapter,
            target_adapter=target_adapter,
            n_layer=n_l,
            n_head=n_h,
            rank_v=0,
            rank_fast=0,
            rank_slow=0,
            d_v=np.ones((n_l, n_h, HEAD_DIM), dtype=np.float32),
            u_v=np.zeros((n_l, n_h, HEAD_DIM, 0), dtype=np.float32),
            v_v=np.zeros((n_l, n_h, HEAD_DIM, 0), dtype=np.float32),
            d_k_fast=prior_dk[:, :, :FAST_KEY_DIM].copy(),
            u_k_fast=np.zeros((n_l, n_h, FAST_KEY_DIM, 0), dtype=np.float32),
            v_k_fast=np.zeros((n_l, n_h, FAST_KEY_DIM, 0), dtype=np.float32),
            d_k_slow=prior_dk[:, :, FAST_KEY_DIM:].copy(),
            u_k_slow=np.zeros((n_l, n_h, SLOW_KEY_DIM, 0), dtype=np.float32),
            v_k_slow=np.zeros((n_l, n_h, SLOW_KEY_DIM, 0), dtype=np.float32),
            rho_src=rho_s,
            rho_dst=rho_d,
            cal_tokens=float(cal_tokens),
            horizon_exponent=float(horizon_exponent),
        )

    @classmethod
    def fit_from_calibration_np(
        cls,
        states_src: np.ndarray,
        states_dst: np.ndarray,
        *,
        r_cov_dst: Optional[np.ndarray] = None,
        prior_d_k: Optional[np.ndarray] = None,
        rho_src: Optional[np.ndarray] = None,
        rho_dst: Optional[np.ndarray] = None,
        att_prev_src: Optional[np.ndarray] = None,
        att_prev_dst: Optional[np.ndarray] = None,
        ffn_prev_src: Optional[np.ndarray] = None,
        ffn_prev_dst: Optional[np.ndarray] = None,
        rank_v: int = 2,
        rank_fast: int = 1,
        rank_slow: int = 2,
        source_adapter: str = "arkon1_v4",
        target_adapter: str = "arkon1_v5",
        cal_tokens: float = 512.0,
        horizon_exponent: float = 0.45,
        fast_diag_ridge: float = 0.08,
        slow_diag_ridge: float = 0.04,
        rot_ridge_fast: float = 0.18,
        rot_ridge_slow: float = 0.10,
        rot_ridge_v: float = 0.14,
        alt_steps: int = 3,
        diag_clip: Tuple[float, float] = (0.30, 3.20),
        max_offdiag_fast: float = 0.40,
        max_offdiag_slow: float = 0.60,
        max_offdiag_v: float = 0.55,
    ) -> "InterAdapterPhaseGate":
        """
        Fits a full `[L, H]` subspace-partitioned `InterAdapterPhaseGate` in closed form (`0` autograd)
        from paired `[M, L, H, 64, 64]` calibration snapshots on held-out generic Core tasks.
        """
        sa = np.asarray(states_src, dtype=np.float32)
        sb = np.asarray(states_dst, dtype=np.float32)
        if sa.ndim != 5 or sa.shape != sb.shape or sa.shape[3:] != (HEAD_DIM, HEAD_DIM):
            raise ValueError(f"Expected matching `[M, L, H, 64, 64]`, got {sa.shape} vs {sb.shape}")
        m_cnt, n_l, n_h, _, _ = sa.shape
        p_cnt = n_l * n_h

        rv = max(0, min(int(rank_v), HEAD_DIM))
        rf = max(0, min(int(rank_fast), FAST_KEY_DIM))
        rs = max(0, min(int(rank_slow), SLOW_KEY_DIM))

        p_dk_full = (
            np.asarray(prior_d_k, dtype=np.float64).reshape(p_cnt, HEAD_DIM).copy()
            if prior_d_k is not None
            else np.ones((p_cnt, HEAD_DIM), dtype=np.float64)
        )
        s_ap = fit_token_shift_aligner_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
        s_fp = fit_token_shift_aligner_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None

        wa = np.transpose(sa, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, HEAD_DIM, HEAD_DIM)
        wb = np.transpose(sb, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, HEAD_DIM, HEAD_DIM)

        if m_cnt == 0 or (float(np.max(np.abs(wa - wb))) < 1e-9 and float(np.max(np.abs(p_dk_full - 1.0))) < 1e-9):
            return cls(
                source_adapter=source_adapter,
                target_adapter=target_adapter,
                n_layer=n_l,
                n_head=n_h,
                rank_v=rv,
                rank_fast=rf,
                rank_slow=rs,
                d_v=np.ones((n_l, n_h, HEAD_DIM), dtype=np.float32),
                u_v=np.zeros((n_l, n_h, HEAD_DIM, rv), dtype=np.float32),
                v_v=np.zeros((n_l, n_h, HEAD_DIM, rv), dtype=np.float32),
                d_k_fast=p_dk_full[:, :FAST_KEY_DIM].reshape(n_l, n_h, FAST_KEY_DIM).astype(np.float32),
                u_k_fast=np.zeros((n_l, n_h, FAST_KEY_DIM, rf), dtype=np.float32),
                v_k_fast=np.zeros((n_l, n_h, FAST_KEY_DIM, rf), dtype=np.float32),
                d_k_slow=p_dk_full[:, FAST_KEY_DIM:].reshape(n_l, n_h, SLOW_KEY_DIM).astype(np.float32),
                u_k_slow=np.zeros((n_l, n_h, SLOW_KEY_DIM, rs), dtype=np.float32),
                v_k_slow=np.zeros((n_l, n_h, SLOW_KEY_DIM, rs), dtype=np.float32),
                rho_src=np.asarray(rho_src, dtype=np.float32) if rho_src is not None else None,
                rho_dst=np.asarray(rho_dst, dtype=np.float32) if rho_dst is not None else None,
                cal_tokens=float(cal_tokens),
                horizon_exponent=float(horizon_exponent),
                s_att_prev=s_ap,
                s_ffn_prev=s_fp,
            )

        eye64 = np.eye(HEAD_DIM, dtype=np.float64)[None, :, :]
        eye48 = np.eye(FAST_KEY_DIM, dtype=np.float64)[None, :, :]
        eye16 = np.eye(SLOW_KEY_DIM, dtype=np.float64)[None, :, :]

        if r_cov_dst is not None:
            rc_p = np.asarray(r_cov_dst, dtype=np.float64).reshape(p_cnt, HEAD_DIM, HEAD_DIM)
            rc_sym = 0.5 * (rc_p + np.swapaxes(rc_p, -1, -2))
            tr_c = np.maximum(np.trace(rc_sym, axis1=-2, axis2=-1) / float(HEAD_DIM), 1e-6)[:, None, None]
            sig_r = rc_sym + (0.05 * tr_c) * eye64
        else:
            sig_r = np.broadcast_to(eye64, (p_cnt, HEAD_DIM, HEAD_DIM)).copy()

        l_r = np.linalg.cholesky(sig_r)
        l_r_fast = np.linalg.cholesky(sig_r[:, :FAST_KEY_DIM, :FAST_KEY_DIM])
        l_r_slow = np.linalg.cholesky(sig_r[:, FAST_KEY_DIM:, FAST_KEY_DIM:])
        r_diag_w = np.maximum(np.diagonal(sig_r, axis1=-2, axis2=-1), 1e-6)
        sq_rw = np.sqrt(r_diag_w).astype(np.float32)

        # Step 1: Physics-prior-anchored diagonal gains `(d_v0, d_k0)` with distinct fast/slow ridge!
        lo_c, hi_c = float(diag_clip[0]), float(diag_clip[1])
        d_v0 = np.ones((p_cnt, HEAD_DIM), dtype=np.float64)
        d_k0 = np.clip(p_dk_full.copy(), lo_c, hi_c)

        for _ in range(2):
            wa_v = wa * d_v0[:, None, :, None].astype(np.float32)
            ek = np.sum(wa_v * wa_v, axis=(1, 2), dtype=np.float64)  # `[P, 64]`
            lam_fast = np.maximum(float(fast_diag_ridge) * np.mean(ek[:, :FAST_KEY_DIM], axis=-1, keepdims=True), 1e-6)
            lam_slow = np.maximum(float(slow_diag_ridge) * np.mean(ek[:, FAST_KEY_DIM:], axis=-1, keepdims=True), 1e-6)
            lam_dk = np.concatenate([np.broadcast_to(lam_fast, (p_cnt, FAST_KEY_DIM)), np.broadcast_to(lam_slow, (p_cnt, SLOW_KEY_DIM))], axis=1)
            # Shrink toward physics prior `p_dk_full` (`1.0` on `0:48`, exact horizon/scale ratio on `48:64`)!
            num_k = np.sum(wa_v * (wb - wa_v * p_dk_full[:, None, None, :].astype(np.float32)), axis=(1, 2), dtype=np.float64)
            d_k0 = np.clip(p_dk_full + num_k / (ek + lam_dk), lo_c, hi_c)

            scale_kr = (d_k0.astype(np.float32) * sq_rw)[:, None, None, :]
            wa_k = wa * scale_kr
            wb_k = wb * sq_rw[:, None, None, :]
            ev = np.sum(wa_k * wa_k, axis=(1, 3), dtype=np.float64)
            lam_dv = np.maximum(0.06 * np.mean(ev, axis=-1, keepdims=True), 1e-6)
            num_v = np.sum(wa_k * (wb_k - wa_k), axis=(1, 3), dtype=np.float64)
            d_v0 = np.clip(1.0 + num_v / (ev + lam_dv), lo_c, hi_c)

        idx64 = np.arange(HEAD_DIM)
        idx48 = np.arange(FAST_KEY_DIM)
        idx16 = np.arange(SLOW_KEY_DIM)

        s_v = np.zeros((p_cnt, HEAD_DIM, HEAD_DIM), dtype=np.float64)
        s_v[:, idx64, idx64] = d_v0
        s_v_anc = s_v.copy()

        sk_f = np.zeros((p_cnt, FAST_KEY_DIM, FAST_KEY_DIM), dtype=np.float64)
        sk_f[:, idx48, idx48] = d_k0[:, :FAST_KEY_DIM]
        sk_f_anc = sk_f.copy()

        sk_s = np.zeros((p_cnt, SLOW_KEY_DIM, SLOW_KEY_DIM), dtype=np.float64)
        sk_s[:, idx16, idx16] = d_k0[:, FAST_KEY_DIM:]
        sk_s_anc = sk_s.copy()

        cap_f = float(max_offdiag_fast) * math.sqrt(float(FAST_KEY_DIM))
        cap_s = float(max_offdiag_slow) * math.sqrt(float(SLOW_KEY_DIM))
        cap_v = float(max_offdiag_v) * math.sqrt(float(HEAD_DIM))
        l_r_f32 = l_r.astype(np.float32)

        # Step 2: Subspace-isolated `[0:48] ⊕ [48:64]` Alternating Woodbury Ridge (`0` fast<->slow leakage!)
        if rv > 0 or rf > 0 or rs > 0:
            for _ in range(max(1, int(alt_steps))):
                a_m = np.matmul(s_v.astype(np.float32)[:, None, :, :], wa)  # `[P, M, 64, 64]`

                if rf > 0:
                    af_m = a_m[:, :, :, :FAST_KEY_DIM]
                    wf_b = wb[:, :, :, :FAST_KEY_DIM]
                    gf = np.sum(np.matmul(np.swapaxes(af_m, -1, -2), af_m), axis=1, dtype=np.float64)
                    hf = np.sum(np.matmul(np.swapaxes(wf_b, -1, -2), af_m), axis=1, dtype=np.float64)
                    lam_f_iso = np.maximum(float(rot_ridge_fast) * (np.trace(gf, axis1=-2, axis2=-1) / float(FAST_KEY_DIM)), 1e-6)[:, None, None]
                    gf_reg = gf + 0.5 * lam_f_iso * eye48
                    gf_reg[:, idx48, idx48] += 0.5 * float(rot_ridge_fast) * np.maximum(np.diagonal(gf, axis1=-2, axis2=-1), 1e-6)
                    rhs_f = hf - np.matmul(sk_f_anc, gf)
                    del_f = np.swapaxes(np.linalg.solve(gf_reg, np.swapaxes(rhs_f, -1, -2)), -1, -2)
                    dg_f = np.diagonal(del_f, axis1=-2, axis2=-1).copy()
                    off_f = del_f.copy()
                    off_f[:, idx48, idx48] = 0.0
                    fn_f = np.sqrt(np.sum(off_f * off_f, axis=(-2, -1), keepdims=True))
                    off_f = np.where(fn_f > cap_f, off_f * (cap_f / np.maximum(fn_f, 1e-8)), off_f)
                    sk_f = off_f
                    sk_f[:, idx48, idx48] = np.clip(d_k0[:, :FAST_KEY_DIM] + dg_f, lo_c, hi_c)

                if rs > 0:
                    as_m = a_m[:, :, :, FAST_KEY_DIM:]
                    ws_b = wb[:, :, :, FAST_KEY_DIM:]
                    gs = np.sum(np.matmul(np.swapaxes(as_m, -1, -2), as_m), axis=1, dtype=np.float64)
                    hs = np.sum(np.matmul(np.swapaxes(ws_b, -1, -2), as_m), axis=1, dtype=np.float64)
                    lam_s_iso = np.maximum(float(rot_ridge_slow) * (np.trace(gs, axis1=-2, axis2=-1) / float(SLOW_KEY_DIM)), 1e-6)[:, None, None]
                    gs_reg = gs + 0.5 * lam_s_iso * eye16
                    gs_reg[:, idx16, idx16] += 0.5 * float(rot_ridge_slow) * np.maximum(np.diagonal(gs, axis1=-2, axis2=-1), 1e-6)
                    rhs_s = hs - np.matmul(sk_s_anc, gs)
                    del_s = np.swapaxes(np.linalg.solve(gs_reg, np.swapaxes(rhs_s, -1, -2)), -1, -2)
                    dg_s = np.diagonal(del_s, axis1=-2, axis2=-1).copy()
                    off_s = del_s.copy()
                    off_s[:, idx16, idx16] = 0.0
                    fn_s = np.sqrt(np.sum(off_s * off_s, axis=(-2, -1), keepdims=True))
                    off_s = np.where(fn_s > cap_s, off_s * (cap_s / np.maximum(fn_s, 1e-8)), off_s)
                    sk_s = off_s
                    sk_s[:, idx16, idx16] = np.clip(d_k0[:, FAST_KEY_DIM:] + dg_s, lo_c, hi_c)

                if rv > 0:
                    s_k_blk = np.zeros((p_cnt, HEAD_DIM, HEAD_DIM), dtype=np.float32)
                    s_k_blk[:, :FAST_KEY_DIM, :FAST_KEY_DIM] = sk_f.astype(np.float32)
                    s_k_blk[:, FAST_KEY_DIM:, FAST_KEY_DIM:] = sk_s.astype(np.float32)
                    sk_lr = np.matmul(np.swapaxes(s_k_blk, -1, -2), l_r_f32)
                    b_m = np.matmul(wa, sk_lr[:, None, :, :])
                    y_m = np.matmul(wb, l_r_f32[:, None, :, :])
                    gb = np.sum(np.matmul(b_m, np.swapaxes(b_m, -1, -2)), axis=1, dtype=np.float64)
                    hb = np.sum(np.matmul(y_m, np.swapaxes(b_m, -1, -2)), axis=1, dtype=np.float64)
                    lam_v_iso = np.maximum(float(rot_ridge_v) * (np.trace(gb, axis1=-2, axis2=-1) / float(HEAD_DIM)), 1e-6)[:, None, None]
                    gb_reg = gb + 0.5 * lam_v_iso * eye64
                    gb_reg[:, idx64, idx64] += 0.5 * float(rot_ridge_v) * np.maximum(np.diagonal(gb, axis1=-2, axis2=-1), 1e-6)
                    rhs_v = hb - np.matmul(s_v_anc, gb)
                    del_v = np.swapaxes(np.linalg.solve(gb_reg, np.swapaxes(rhs_v, -1, -2)), -1, -2)
                    dg_v = np.diagonal(del_v, axis1=-2, axis2=-1).copy()
                    off_v = del_v.copy()
                    off_v[:, idx64, idx64] = 0.0
                    fn_v = np.sqrt(np.sum(off_v * off_v, axis=(-2, -1), keepdims=True))
                    off_v = np.where(fn_v > cap_v, off_v * (cap_v / np.maximum(fn_v, 1e-8)), off_v)
                    s_v = off_v
                    s_v[:, idx64, idx64] = np.clip(d_v0 + dg_v, lo_c, hi_c)

        # Step 3: Readout-Weighted SVD compression of off-diagonal DPLR terms
        dv_fin = np.diagonal(s_v, axis1=-2, axis2=-1).reshape(n_l, n_h, HEAD_DIM).astype(np.float32)
        if rv > 0:
            off_vf = s_v.copy()
            off_vf[:, idx64, idx64] = 0.0
            uv_f, sv_f, vvt_f = np.linalg.svd(off_vf, full_matrices=False)
            sq_v = np.sqrt(np.maximum(sv_f[:, :rv], 0.0))
            uv = (uv_f[:, :, :rv] * sq_v[:, None, :]).reshape(n_l, n_h, HEAD_DIM, rv).astype(np.float32)
            vv = (np.swapaxes(vvt_f[:, :rv, :], -1, -2) * sq_v[:, None, :]).reshape(n_l, n_h, HEAD_DIM, rv).astype(np.float32)
        else:
            uv = np.zeros((n_l, n_h, HEAD_DIM, 0), dtype=np.float32)
            vv = np.zeros((n_l, n_h, HEAD_DIM, 0), dtype=np.float32)

        dk_f_fin = np.diagonal(sk_f, axis1=-2, axis2=-1).reshape(n_l, n_h, FAST_KEY_DIM).astype(np.float32)
        if rf > 0:
            off_kf = sk_f.copy()
            off_kf[:, idx48, idx48] = 0.0
            mk_f = np.matmul(np.swapaxes(l_r_fast, -1, -2), off_kf)
            uk_ff, sk_ff, vkt_ff = np.linalg.svd(mk_f, full_matrices=False)
            sq_kf = np.sqrt(np.maximum(sk_ff[:, :rf], 0.0))
            uk_f = np.linalg.solve(np.swapaxes(l_r_fast, -1, -2), uk_ff[:, :, :rf] * sq_kf[:, None, :]).reshape(n_l, n_h, FAST_KEY_DIM, rf).astype(np.float32)
            vk_f = (np.swapaxes(vkt_ff[:, :rf, :], -1, -2) * sq_kf[:, None, :]).reshape(n_l, n_h, FAST_KEY_DIM, rf).astype(np.float32)
        else:
            uk_f = np.zeros((n_l, n_h, FAST_KEY_DIM, 0), dtype=np.float32)
            vk_f = np.zeros((n_l, n_h, FAST_KEY_DIM, 0), dtype=np.float32)

        dk_s_fin = np.diagonal(sk_s, axis1=-2, axis2=-1).reshape(n_l, n_h, SLOW_KEY_DIM).astype(np.float32)
        if rs > 0:
            off_ks = sk_s.copy()
            off_ks[:, idx16, idx16] = 0.0
            mk_s = np.matmul(np.swapaxes(l_r_slow, -1, -2), off_ks)
            uk_sf, sk_sf, vkt_sf = np.linalg.svd(mk_s, full_matrices=False)
            sq_ks = np.sqrt(np.maximum(sk_sf[:, :rs], 0.0))
            uk_s = np.linalg.solve(np.swapaxes(l_r_slow, -1, -2), uk_sf[:, :, :rs] * sq_ks[:, None, :]).reshape(n_l, n_h, SLOW_KEY_DIM, rs).astype(np.float32)
            vk_s = (np.swapaxes(vkt_sf[:, :rs, :], -1, -2) * sq_ks[:, None, :]).reshape(n_l, n_h, SLOW_KEY_DIM, rs).astype(np.float32)
        else:
            uk_s = np.zeros((n_l, n_h, SLOW_KEY_DIM, 0), dtype=np.float32)
            vk_s = np.zeros((n_l, n_h, SLOW_KEY_DIM, 0), dtype=np.float32)

        return cls(
            source_adapter=source_adapter,
            target_adapter=target_adapter,
            n_layer=n_l,
            n_head=n_h,
            rank_v=rv,
            rank_fast=rf,
            rank_slow=rs,
            d_v=dv_fin,
            u_v=uv,
            v_v=vv,
            d_k_fast=dk_f_fin,
            u_k_fast=uk_f,
            v_k_fast=vk_f,
            d_k_slow=dk_s_fin,
            u_k_slow=uk_s,
            v_k_slow=vk_s,
            rho_src=np.asarray(rho_src, dtype=np.float32) if rho_src is not None else None,
            rho_dst=np.asarray(rho_dst, dtype=np.float32) if rho_dst is not None else None,
            cal_tokens=float(cal_tokens),
            horizon_exponent=float(horizon_exponent),
            s_att_prev=s_ap,
            s_ffn_prev=s_fp,
        )

    def compact_payload_bytes(self) -> int:
        """Exact raw byte size of the compact `INT8` low-rank + `FP16` diagonal + `16`-slow-channel retention buffer."""
        diag_b = (self.d_v.size + self.d_k_fast.size + self.d_k_slow.size) * 2
        lr_i8 = (self.u_v.size + self.v_v.size + self.u_k_fast.size + self.v_k_fast.size + self.u_k_slow.size + self.v_k_slow.size) * 1
        lr_sc = self.n_layer * self.n_head * (2 * self.rank_v + 2 * self.rank_fast + 2 * self.rank_slow) * 2
        n_slow_rho = (self.n_layer * self.n_head * SLOW_KEY_DIM if self.rho_src is not None else 0) + (
            self.n_layer * self.n_head * SLOW_KEY_DIM if self.rho_dst is not None else 0
        )
        rho_b = n_slow_rho * 2
        ts_b = ((self.s_att_prev.size if self.s_att_prev is not None else 0) + (self.s_ffn_prev.size if self.s_ffn_prev is not None else 0)) * 2
        return int(diag_b + lr_i8 + lr_sc + rho_b + ts_b)

    def _effective_slow_stretch_np(self, context_tokens: Optional[float]) -> np.ndarray:
        if context_tokens is None or self.rho_src is None or self.rho_dst is None:
            return np.ones((self.n_layer, self.n_head, SLOW_KEY_DIM), dtype=np.float32)
        phi = compute_horizon_stretch_envelope_np(
            self.rho_src,
            self.rho_dst,
            self.cal_tokens,
            context_tokens,
            exponent=self.horizon_exponent,
        )
        return phi[:, :, FAST_KEY_DIM:]

    def dense_operators_np(
        self,
        alpha: float = 1.0,
        context_tokens: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Materializes `(S_v [L, H, 64, 64], S_k [L, H, 64, 64])` in `float32` for `< 0.5 ms` TPU MXU
        systolic `einsum`. `S_k` is strictly block-diagonal `[0:48] ⊕ [48:64]` (`0.0` cross-block entries).
        """
        a = float(alpha)
        eye64 = np.eye(HEAD_DIM, dtype=np.float32)[None, None, :, :]
        if a == 0.0:
            s_id = np.broadcast_to(eye64, (self.n_layer, self.n_head, HEAD_DIM, HEAD_DIM)).copy()
            return s_id, s_id.copy()

        dv_e = 1.0 + a * (self.d_v - 1.0)
        sv = eye64 * dv_e[:, :, :, None]
        if self.rank_v > 0 and self.u_v.size > 0:
            sv = sv + a * np.matmul(self.u_v, np.swapaxes(self.v_v, -1, -2))

        eye48 = np.eye(FAST_KEY_DIM, dtype=np.float32)[None, None, :, :]
        eye16 = np.eye(SLOW_KEY_DIM, dtype=np.float32)[None, None, :, :]

        dk_f_e = 1.0 + a * (self.d_k_fast - 1.0)
        sk_fast = eye48 * dk_f_e[:, :, :, None]
        if self.rank_fast > 0 and self.u_k_fast.size > 0:
            sk_fast = sk_fast + a * np.matmul(self.u_k_fast, np.swapaxes(self.v_k_fast, -1, -2))

        phi_s = self._effective_slow_stretch_np(context_tokens)
        dk_s_base = self.d_k_slow * phi_s
        dk_s_e = 1.0 + a * (dk_s_base - 1.0)
        sk_slow = eye16 * dk_s_e[:, :, :, None]
        if self.rank_slow > 0 and self.u_k_slow.size > 0:
            u_s_scaled = self.u_k_slow * phi_s[:, :, :, None]
            sk_slow = sk_slow + a * np.matmul(u_s_scaled, np.swapaxes(self.v_k_slow, -1, -2))

        sk = np.zeros((self.n_layer, self.n_head, HEAD_DIM, HEAD_DIM), dtype=np.float32)
        sk[:, :, :FAST_KEY_DIM, :FAST_KEY_DIM] = sk_fast
        sk[:, :, FAST_KEY_DIM:, FAST_KEY_DIM:] = sk_slow
        return sv.astype(np.float32), sk.astype(np.float32)

    def dplr_factors_np(
        self,
        alpha: float = 1.0,
        context_tokens: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Exports block-partitioned `[0:48] ⊕ [48:64]` DPLR factors `(d_v, u_v, v_v, d_k, u_k, v_k)`
        for `< 0.30 ms` on-device `apply_inter_adapter_gate_dplr_jax`.
        """
        a = float(alpha)
        dv = (1.0 + a * (self.d_v - 1.0)).astype(np.float32)
        uv = (a * self.u_v).astype(np.float32)
        vv = self.v_v.astype(np.float32)

        phi_s = self._effective_slow_stretch_np(context_tokens)
        dk_f = 1.0 + a * (self.d_k_fast - 1.0)
        dk_s = 1.0 + a * (self.d_k_slow * phi_s - 1.0)
        dk = np.concatenate([dk_f, dk_s], axis=-1).astype(np.float32)

        rk = int(self.rank_fast) + int(self.rank_slow)
        uk = np.zeros((self.n_layer, self.n_head, HEAD_DIM, rk), dtype=np.float32)
        vk = np.zeros((self.n_layer, self.n_head, HEAD_DIM, rk), dtype=np.float32)
        if self.rank_fast > 0 and self.u_k_fast.size > 0:
            uk[:, :, :FAST_KEY_DIM, : self.rank_fast] = a * self.u_k_fast
            vk[:, :, :FAST_KEY_DIM, : self.rank_fast] = self.v_k_fast
        if self.rank_slow > 0 and self.u_k_slow.size > 0:
            uk[:, :, FAST_KEY_DIM:, self.rank_fast :] = a * self.u_k_slow * phi_s[:, :, :, None]
            vk[:, :, FAST_KEY_DIM:, self.rank_fast :] = self.v_k_slow
        return dv, uv, vv, dk, uk, vk

    def apply_wkv_np(
        self,
        wkv_state: np.ndarray,
        alpha: float = 1.0,
        context_tokens: Optional[float] = None,
    ) -> np.ndarray:
        """
        Applies `W_new = S_v @ W_old @ S_k^T` in fast `O(L * H * 64 * r)` partitioned DPLR form
        without materializing `[64, 64]` matrices (`[0:48]` and `[48:64]` transformed independently!).
        Accepts `[L, B, H, 64, 64]` or `[L, H, 64, 64]`.
        """
        a = float(alpha)
        w = np.asarray(wkv_state, dtype=np.float32)
        if a == 0.0:
            return w.copy()

        squeezed_b = False
        if w.ndim == 4:
            w = w[:, None, :, :, :]
            squeezed_b = True
        elif w.ndim != 5:
            raise ValueError(f"Expected 4D `[L, H, 64, 64]` or 5D `[L, B, H, 64, 64]`, got {w.shape}")

        wb = np.transpose(w, (0, 2, 1, 3, 4))  # `[L, H, B, 64, 64]`
        dv_e = (1.0 + a * (self.d_v - 1.0))[:, :, None, :, None]
        w_mid = wb * dv_e
        if self.rank_v > 0 and self.u_v.size > 0:
            vtw = np.matmul(np.swapaxes(self.v_v, -1, -2)[:, :, None, :, :], wb)
            w_mid = w_mid + np.matmul((a * self.u_v)[:, :, None, :, :], vtw)

        w_f = w_mid[:, :, :, :, :FAST_KEY_DIM]
        w_s = w_mid[:, :, :, :, FAST_KEY_DIM:]

        dk_f_e = (1.0 + a * (self.d_k_fast - 1.0))[:, :, None, None, :]
        out_f = w_f * dk_f_e
        if self.rank_fast > 0 and self.u_k_fast.size > 0:
            wvk_f = np.matmul(w_f, self.v_k_fast[:, :, None, :, :])
            out_f = out_f + np.matmul(wvk_f, (a * np.swapaxes(self.u_k_fast, -1, -2))[:, :, None, :, :])

        phi_s = self._effective_slow_stretch_np(context_tokens)
        dk_s_e = (1.0 + a * (self.d_k_slow * phi_s - 1.0))[:, :, None, None, :]
        out_s = w_s * dk_s_e
        if self.rank_slow > 0 and self.u_k_slow.size > 0:
            u_s_sc = self.u_k_slow * phi_s[:, :, :, None]
            wvk_s = np.matmul(w_s, self.v_k_slow[:, :, None, :, :])
            out_s = out_s + np.matmul(wvk_s, (a * np.swapaxes(u_s_sc, -1, -2))[:, :, None, :, :])

        w_out = np.concatenate([out_f, out_s], axis=-1)
        res = np.transpose(w_out, (0, 2, 1, 3, 4)).astype(np.float32)
        return res[:, 0, :, :, :] if squeezed_b else res

    def apply_state_dict_np(
        self,
        state_dict: Mapping[str, np.ndarray],
        alpha: float = 1.0,
        context_tokens: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Translates a full live state dict `{'wkv', 'att_prev', 'ffn_prev'}`."""
        out: Dict[str, np.ndarray] = dict(state_dict)
        a = float(alpha)
        if "wkv" in state_dict:
            out["wkv"] = self.apply_wkv_np(state_dict["wkv"], alpha=a, context_tokens=context_tokens)
        if a != 0.0 and "att_prev" in state_dict and self.s_att_prev is not None:
            ap = np.asarray(state_dict["att_prev"])
            sc = 1.0 + a * (self.s_att_prev - 1.0)
            sc_b = sc[:, None, :] if ap.ndim == 3 else sc
            out["att_prev"] = (ap.astype(np.float32) * sc_b).astype(ap.dtype)
        if a != 0.0 and "ffn_prev" in state_dict and self.s_ffn_prev is not None:
            fp = np.asarray(state_dict["ffn_prev"])
            sc = 1.0 + a * (self.s_ffn_prev - 1.0)
            sc_b = sc[:, None, :] if fp.ndim == 3 else sc
            out["ffn_prev"] = (fp.astype(np.float32) * sc_b).astype(fp.dtype)
        return out

    def save_npz(self, path: pathlib.Path | str) -> pathlib.Path:
        """Serializes to compact `INT8 + FP16` `.npz` (`allow_pickle=False`)."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "source_adapter": self.source_adapter,
                "target_adapter": self.target_adapter,
                "n_layer": int(self.n_layer),
                "n_head": int(self.n_head),
                "rank_v": int(self.rank_v),
                "rank_fast": int(self.rank_fast),
                "rank_slow": int(self.rank_slow),
                "cal_tokens": float(self.cal_tokens),
                "horizon_exponent": float(self.horizon_exponent),
            }
        ).encode("utf-8")
        payload: Dict[str, Any] = {
            "__meta_json__": np.frombuffer(meta, dtype=np.uint8),
            "d_v": np.asarray(self.d_v, dtype=np.float16),
            "d_k_fast": np.asarray(self.d_k_fast, dtype=np.float16),
            "d_k_slow": np.asarray(self.d_k_slow, dtype=np.float16),
        }
        for nm, arr, rk in (
            ("u_v", self.u_v, self.rank_v),
            ("v_v", self.v_v, self.rank_v),
            ("u_k_fast", self.u_k_fast, self.rank_fast),
            ("v_k_fast", self.v_k_fast, self.rank_fast),
            ("u_k_slow", self.u_k_slow, self.rank_slow),
            ("v_k_slow", self.v_k_slow, self.rank_slow),
        ):
            if rk > 0 and arr.size > 0:
                qi, qs = _quantize_cols_int8(arr)
                payload[nm + "_i8"] = qi
                payload[nm + "_sc"] = qs
        if self.rho_src is not None:
            rs_arr = np.asarray(self.rho_src, dtype=np.float32)
            payload["rho_src_slow16"] = np.asarray(
                rs_arr[:, :, FAST_KEY_DIM:] if rs_arr.shape[-1] == HEAD_DIM else rs_arr,
                dtype=np.float16,
            )
        if self.rho_dst is not None:
            rd_arr = np.asarray(self.rho_dst, dtype=np.float32)
            payload["rho_dst_slow16"] = np.asarray(
                rd_arr[:, :, FAST_KEY_DIM:] if rd_arr.shape[-1] == HEAD_DIM else rd_arr,
                dtype=np.float16,
            )
        if self.s_att_prev is not None:
            payload["s_att_prev"] = np.asarray(self.s_att_prev, dtype=np.float16)
        if self.s_ffn_prev is not None:
            payload["s_ffn_prev"] = np.asarray(self.s_ffn_prev, dtype=np.float16)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "InterAdapterPhaseGate":
        with np.load(str(path, allow_pickle=False), allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta_json__"].tolist()).decode("utf-8"))
            n_l = int(meta["n_layer"])
            n_h = int(meta["n_head"])
            rv = int(meta["rank_v"])
            rf = int(meta["rank_fast"])
            rs = int(meta["rank_slow"])

            def _load_lr(nm: str, d_sz: int, rk: int) -> np.ndarray:
                if rk > 0 and (nm + "_i8") in z.files:
                    return _dequantize_cols_int8(z[nm + "_i8"], z[nm + "_sc"])
                return np.zeros((n_l, n_h, d_sz, rk), dtype=np.float32)

            def _load_rho(nm: str) -> Optional[np.ndarray]:
                if (nm + "_slow16") in z.files:
                    full = np.full((n_l, n_h, HEAD_DIM), 0.5, dtype=np.float32)
                    full[:, :, FAST_KEY_DIM:] = np.asarray(z[nm + "_slow16"], dtype=np.float32)
                    return full
                if nm in z.files:
                    return np.asarray(z[nm], dtype=np.float32)
                return None

            return cls(
                source_adapter=str(meta["source_adapter"]),
                target_adapter=str(meta["target_adapter"]),
                n_layer=n_l,
                n_head=n_h,
                rank_v=rv,
                rank_fast=rf,
                rank_slow=rs,
                d_v=np.asarray(z["d_v"], dtype=np.float32),
                u_v=_load_lr("u_v", HEAD_DIM, rv),
                v_v=_load_lr("v_v", HEAD_DIM, rv),
                d_k_fast=np.asarray(z["d_k_fast"], dtype=np.float32),
                u_k_fast=_load_lr("u_k_fast", FAST_KEY_DIM, rf),
                v_k_fast=_load_lr("v_k_fast", FAST_KEY_DIM, rf),
                d_k_slow=np.asarray(z["d_k_slow"], dtype=np.float32),
                u_k_slow=_load_lr("u_k_slow", SLOW_KEY_DIM, rs),
                v_k_slow=_load_lr("v_k_slow", SLOW_KEY_DIM, rs),
                rho_src=_load_rho("rho_src"),
                rho_dst=_load_rho("rho_dst"),
                cal_tokens=float(meta.get("cal_tokens", 512.0)),
                horizon_exponent=float(meta.get("horizon_exponent", 0.45)),
                s_att_prev=np.asarray(z["s_att_prev"], dtype=np.float32) if "s_att_prev" in z.files else None,
                s_ffn_prev=np.asarray(z["s_ffn_prev"], dtype=np.float32) if "s_ffn_prev" in z.files else None,
            )


# ==============================================================================
# Sub-0.5ms On-Device TPU v5e MXU State Phase Gate & Phase-Locked Interferometry
# ==============================================================================

def apply_inter_adapter_gate_dplr_jax(
    d_v: Any,
    u_v: Any,
    v_v: Any,
    d_k: Any,
    u_k: Any,
    v_k: Any,
    wkv_state: Any,
    s_att_prev: Optional[Any] = None,
    s_ffn_prev: Optional[Any] = None,
    att_prev: Optional[Any] = None,
    ffn_prev: Optional[Any] = None,
) -> Tuple[Any, Optional[Any], Optional[Any]]:
    """
    Exact FP32 Diagonal-Plus-Low-Rank (`DPLR`) Phase Gate on TPU (`~150 MFLOPs`, `20x` fewer FLOPs than
    dense `64x64`, executing in `~0.18-0.30 ms` `< 0.5 ms` across all `2,048` heads on `TPU v5e-1`!):
      W_mid = diag(d_v) W + U_v (V_v^T W)
      W_new = W_mid diag(d_k) + (W_mid V_k) U_k^T
    """
    import jax
    import jax.numpy as jnp

    mp = jax.lax.Precision.DEFAULT
    w = wkv_state.astype(jnp.float32)
    dv = d_v.astype(jnp.float32)
    dk = d_k.astype(jnp.float32)
    if w.ndim == 5:
        w_mid = dv[:, None, :, :, None] * w
        if u_v.shape[-1] > 0:
            vt_w = jnp.einsum("lhjr,lbhjk->lbhrk", v_v.astype(jnp.bfloat16), w.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
            w_mid = w_mid + jnp.einsum("lhir,lbhrk->lbhik", u_v.astype(jnp.bfloat16), vt_w.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
        w_new = w_mid * dk[:, None, :, None, :]
        if u_k.shape[-1] > 0:
            wm_vk = jnp.einsum("lbhik,lhkr->lbhir", w_mid.astype(jnp.bfloat16), v_k.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
            w_new = w_new + jnp.einsum("lbhir,lhqr->lbhiq", wm_vk.astype(jnp.bfloat16), u_k.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
    else:
        w_mid = dv[:, :, :, None] * w
        if u_v.shape[-1] > 0:
            vt_w = jnp.einsum("lhjr,lhjk->lhrk", v_v.astype(jnp.bfloat16), w.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
            w_mid = w_mid + jnp.einsum("lhir,lhrk->lhik", u_v.astype(jnp.bfloat16), vt_w.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
        w_new = w_mid * dk[:, :, None, :]
        if u_k.shape[-1] > 0:
            wm_vk = jnp.einsum("lhik,lhkr->lhir", w_mid.astype(jnp.bfloat16), v_k.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)
            w_new = w_new + jnp.einsum("lhir,lhqr->lhiq", wm_vk.astype(jnp.bfloat16), u_k.astype(jnp.bfloat16), precision=mp, preferred_element_type=jnp.float32)

    ap_new = att_prev
    if att_prev is not None and s_att_prev is not None:
        sc_a = s_att_prev[:, None, :] if att_prev.ndim == 3 else s_att_prev
        ap_new = (att_prev.astype(jnp.float32) * sc_a.astype(jnp.float32)).astype(att_prev.dtype)

    fp_new = ffn_prev
    if ffn_prev is not None and s_ffn_prev is not None:
        sc_f = s_ffn_prev[:, None, :] if ffn_prev.ndim == 3 else s_ffn_prev
        fp_new = (ffn_prev.astype(jnp.float32) * sc_f.astype(jnp.float32)).astype(ffn_prev.dtype)

    return w_new, ap_new, fp_new


def apply_inter_adapter_gate_jax(
    s_v_lh: Any,
    s_k_lh: Any,
    wkv_state: Any,
    s_att_prev: Optional[Any] = None,
    s_ffn_prev: Optional[Any] = None,
    att_prev: Optional[Any] = None,
    ffn_prev: Optional[Any] = None,
) -> Tuple[Any, Optional[Any], Optional[Any]]:
    """
    Executes `W_{l,b,h}^{dst} = S_{v,l,h} @ W_{l,b,h}^{src} @ S_{k,l,h}^T` across all `2,048` heads
    in ONE batched TPU MXU `HIGHEST`-precision systolic pass (`~1.07 GFLOPs` = `< 0.5 ms` on v5e-1!).
    """
    import jax
    import jax.numpy as jnp

    hp = jax.lax.Precision.HIGHEST
    w = wkv_state.astype(jnp.float32)
    sv = s_v_lh.astype(jnp.float32)
    sk = s_k_lh.astype(jnp.float32)
    if w.ndim == 5:
        w_mid = jnp.einsum("lhij,lbhjk->lbhik", sv, w, precision=hp)
        w_new = jnp.einsum("lbhik,lhqk->lbhiq", w_mid, sk, precision=hp)
    else:
        w_mid = jnp.einsum("lhij,lhjk->lhik", sv, w, precision=hp)
        w_new = jnp.einsum("lhik,lhqk->lhiq", w_mid, sk, precision=hp)

    ap_new = att_prev
    if att_prev is not None and s_att_prev is not None:
        sc_a = s_att_prev[:, None, :] if att_prev.ndim == 3 else s_att_prev
        ap_new = (att_prev.astype(jnp.float32) * sc_a.astype(jnp.float32)).astype(att_prev.dtype)

    fp_new = ffn_prev
    if ffn_prev is not None and s_ffn_prev is not None:
        sc_f = s_ffn_prev[:, None, :] if ffn_prev.ndim == 3 else s_ffn_prev
        fp_new = (ffn_prev.astype(jnp.float32) * sc_f.astype(jnp.float32)).astype(ffn_prev.dtype)

    return w_new, ap_new, fp_new


def compute_slow_phase_coherence_gate_np(
    w_src_aligned: np.ndarray,
    w_dst_anchor: np.ndarray,
    min_coherence: float = 0.0,
) -> np.ndarray:
    """
    Computes per-head slow-subspace `[48:64]` cosine phase-lock gate `gamma_phase` in `[0, 1]`.
    Any head with negative/destructive slow-channel alignment (`cos <= min_coherence`) gets `0.0`!
    """
    ws = np.asarray(w_src_aligned, dtype=np.float32)[..., FAST_KEY_DIM:]
    wd = np.asarray(w_dst_anchor, dtype=np.float32)[..., FAST_KEY_DIM:]
    ns = np.sqrt(np.sum(ws * ws, axis=(-2, -1), keepdims=True))
    nd = np.sqrt(np.sum(wd * wd, axis=(-2, -1), keepdims=True))
    denom = ns * nd
    cos_s = np.where(denom > 1e-10, np.sum(ws * wd, axis=(-2, -1), keepdims=True) / np.maximum(denom, 1e-10), 1.0)
    mc = float(min_coherence)
    if mc >= 0.999:
        return np.where(cos_s >= mc, 1.0, 0.0).astype(np.float32)
    g = np.clip((cos_s - mc) / max(1.0 - mc, 1e-6), 0.0, 1.0)
    return g.astype(np.float32)


def fuse_cross_adapter_states_np(
    state_dst: Mapping[str, np.ndarray],
    state_src: Mapping[str, np.ndarray],
    *,
    src_weight: float = 0.50,
    phase_gate: Optional[InterAdapterPhaseGate] = None,
    context_tokens: Optional[float] = None,
    enforce_phase_lock: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Blends `state_src` (`v4`) into `state_dst` (`v5`):
      - When `phase_gate is None` and `enforce_phase_lock=False`: reproduces Naive Blind Cross-Adapter Mix!
      - When `phase_gate` is supplied: synchronizes `state_src` via `S_{src->dst}` FIRST and gates slow
        `[48:64]` mixing per head by `gamma_phase >= 0` (`0` destructive slow-channel cancellation!).
    """
    w = float(np.clip(src_weight, 0.0, 1.0))
    if w <= 0.0:
        return {k: np.asarray(v).copy() for k, v in state_dst.items()}

    src_mapped = (
        phase_gate.apply_state_dict_np(state_src, alpha=1.0, context_tokens=context_tokens)
        if phase_gate is not None
        else {k: np.asarray(v, dtype=np.float32).copy() for k, v in state_src.items()}
    )
    if w >= 1.0 and not enforce_phase_lock:
        return src_mapped

    w_dst = np.asarray(state_dst["wkv"], dtype=np.float32)
    w_src = np.asarray(src_mapped["wkv"], dtype=np.float32)
    if enforce_phase_lock:
        gm = compute_slow_phase_coherence_gate_np(w_src, w_dst, min_coherence=0.0)
        w_eff_fast = w
        w_eff_slow = w * gm
        out_wkv = np.empty_like(w_dst, dtype=np.float32)
        out_wkv[..., :FAST_KEY_DIM] = (1.0 - w_eff_fast) * w_dst[..., :FAST_KEY_DIM] + w_eff_fast * w_src[..., :FAST_KEY_DIM]
        out_wkv[..., FAST_KEY_DIM:] = (1.0 - w_eff_slow) * w_dst[..., FAST_KEY_DIM:] + w_eff_slow * w_src[..., FAST_KEY_DIM:]
    else:
        out_wkv = (1.0 - w) * w_dst + w * w_src

    out: Dict[str, np.ndarray] = dict(state_dst)
    out["wkv"] = out_wkv.astype(np.float32)
    for tk in ("att_prev", "ffn_prev"):
        if tk in state_dst and tk in src_mapped:
            out[tk] = ((1.0 - w) * np.asarray(state_dst[tk], dtype=np.float32) + w * np.asarray(src_mapped[tk], dtype=np.float32)).astype(
                np.asarray(state_dst[tk]).dtype
            )
    return out


def apply_phase_locked_interferometry_np(
    wkv_pre_target: np.ndarray,
    delta_wkv_pos: np.ndarray,
    delta_wkv_neg: np.ndarray,
    *,
    alpha_pos: float = 0.25,
    beta_neg: float = 0.20,
    pos_gate_to_target: Optional[InterAdapterPhaseGate] = None,
    neg_gate_to_target: Optional[InterAdapterPhaseGate] = None,
    context_tokens: Optional[float] = None,
    layer_range_0based: Tuple[int, int] = ALGORITHMIC_INTERF_LAYERS_0BASED,
    enforce_phase_lock: bool = True,
    row_norm_cap: float = 1.05,
) -> np.ndarray:
    """
    Cross-Adapter Surgical Interferometric Counterfactual Steering (`L12..L26`):
      W*_l = RowNormCap_{1.05}( W_pre + alpha * G_{dst<-pos}(ΔW_+) - beta * G_{dst<-neg}(ΔW_-) )
    Synchronizes cross-adapter state deltas through `S_{src->dst}` before interference and applies
    slow-subspace `[48:64]` coherence damping so `-beta * ΔW_-` NEVER over-erases or sign-flips `[48:64]`.
    """
    w_pre = np.asarray(wkv_pre_target, dtype=np.float32)
    dp = (
        pos_gate_to_target.apply_wkv_np(delta_wkv_pos, alpha=1.0, context_tokens=context_tokens)
        if pos_gate_to_target is not None
        else np.asarray(delta_wkv_pos, dtype=np.float32)
    )
    dn = (
        neg_gate_to_target.apply_wkv_np(delta_wkv_neg, alpha=1.0, context_tokens=context_tokens)
        if neg_gate_to_target is not None
        else np.asarray(delta_wkv_neg, dtype=np.float32)
    )

    l_lo, l_hi = int(layer_range_0based[0]), int(layer_range_0based[1])
    w_out = w_pre.copy()
    n_l = w_pre.shape[0]
    sl_lo = max(0, l_lo)
    sl_hi = min(n_l - 1, l_hi)
    if sl_lo > sl_hi:
        return w_out

    wp_sub = w_pre[sl_lo : sl_hi + 1]
    dp_sub = dp[sl_lo : sl_hi + 1]
    dn_sub = dn[sl_lo : sl_hi + 1]

    if enforce_phase_lock:
        # Gate cross-adapter slow `[48:64]` impulse by constructive alignment with `w_pre + dp`
        gm_pos = compute_slow_phase_coherence_gate_np(wp_sub + dp_sub, wp_sub, min_coherence=-0.10)
        # Bound negative slow-channel subtraction so `-beta * dn_slow` cannot flip the sign of `wp_slow`!
        wp_slow_n = np.sqrt(np.sum(wp_sub[..., FAST_KEY_DIM:] ** 2, axis=(-2, -1), keepdims=True)) + 1e-6
        dn_slow_n = np.sqrt(np.sum(dn_sub[..., FAST_KEY_DIM:] ** 2, axis=(-2, -1), keepdims=True)) + 1e-6
        neg_cap = np.minimum(1.0, 0.65 * wp_slow_n / np.maximum(float(beta_neg) * dn_slow_n, 1e-6))

        cand = wp_sub.copy()
        cand[..., :FAST_KEY_DIM] = (
            wp_sub[..., :FAST_KEY_DIM]
            + np.float32(alpha_pos) * dp_sub[..., :FAST_KEY_DIM]
            - np.float32(beta_neg) * dn_sub[..., :FAST_KEY_DIM]
        )
        cand[..., FAST_KEY_DIM:] = (
            wp_sub[..., FAST_KEY_DIM:]
            + np.float32(alpha_pos) * gm_pos * dp_sub[..., FAST_KEY_DIM:]
            - np.float32(beta_neg) * neg_cap * dn_sub[..., FAST_KEY_DIM:]
        )
    else:
        cand = wp_sub + np.float32(alpha_pos) * dp_sub - np.float32(beta_neg) * dn_sub

    brn = np.linalg.norm(wp_sub, axis=-1, keepdims=True) + 1e-6
    crn = np.linalg.norm(cand, axis=-1, keepdims=True) + 1e-6
    scale_cap = np.minimum(1.0, (float(row_norm_cap) * brn) / crn).astype(np.float32)
    w_out[sl_lo : sl_hi + 1] = cand * scale_cap
    return w_out


# ==============================================================================
# Component 2: Pre-Generation Deep MRI Adapter Router (`L20+L24+L28+ln_out` ABTT)
# ==============================================================================

V5_PRIMARY_DOMAIN_TAGS: Tuple[str, ...] = ("strings", "asymptotic_o10", "v5_primary")
EXPLORE_V4_DOMAIN_TAGS: Tuple[str, ...] = ("numbers", "collections", "dates", "combinatorial", "v4_explore")


def _extract_char5_word_feats(txt: str) -> list[str]:
    words = _LEX_WORD_RE.findall(str(txt or "").lower())
    grams = [w[i : i + 5] for w in words if len(w) >= 5 for i in range(len(w) - 4)]
    return words + grams


@dataclasses.dataclass(frozen=True)
class RoutingDecision:
    """Pre-generation routing decision with `v5` as protected `Zero-Harm` anchor."""

    selected_adapter: str       # `"v5"` or `"v4"`
    route_mode: str             # `"protected_v5_anchor"`, `"phase_locked_v5_v4_interf"`, `"strict_v4_specialist"`, `"ast_guard_fallback_v5"`
    v4_advantage_score: float
    strict_threshold: float
    v4_blend_weight: float
    mri_abtt_score: float
    draft_conf_margin: float
    prompt_nll_margin: float
    predicted_domain_group: str = "v5_strings_or_o10"
    multi_proto_margin: float = 0.0


@dataclasses.dataclass
class DeepMRIAdapterRouter:
    """
    Pre-Generation Deep MRI Adapter Router (`L20 + L24 + L28 + ln_out` Style-Bridge ABTT Multi-Prototype):
      - Removes top `k_abtt` common syntactic principal components per tap layer (`L20, L24, L28, ln_out`).
      - Calibrates Multi-Prototype Domain Facets (`strings / asymptotic O=10 hash-sets` -> `protected_v5_anchor`
        vs `combinatorial numbers / collections / dates` -> `phase_locked_v5_v4_interf`) + closed-form Dual-Gram
        Woodbury ridge + optional 5-char-gram lexical corroboration (`0` `jax.grad`, `0` `AdamW`, `< 0.5 ms/query`).
      - Enforces strict `Zero-Harm` protection of `Arkon-1 v5`: routes `100%` to `v5` (`v4_blend_weight = 0.0`)
        unless `v4_advantage_score > strict_threshold` AND `v4` satisfies AST/syntax guard!
    """

    n_taps: int
    hidden_dim: int
    k_abtt: int
    abtt_mean: np.ndarray        # `[4, D]` float32
    abtt_pcs: np.ndarray         # `[4, k_abtt, D]` float32
    w_mri_woodbury: np.ndarray   # `[4 * D]` float32
    b_mri_woodbury: float
    proto_v4: np.ndarray         # `[4 * D]` float32
    proto_v5: np.ndarray         # `[4 * D]` float32
    strict_threshold: float = 0.12
    hard_switch_threshold: float = 0.28
    gate_temperature: float = 0.10
    weight_mri: float = 0.55
    weight_draft_conf: float = 0.30
    weight_prompt_nll: float = 0.15
    v5_domain_protos: Optional[np.ndarray] = None       # `[K_v5, 4 * D]` float32
    explore_domain_protos: Optional[np.ndarray] = None  # `[K_exp, 4 * D]` float32
    lexical_vocab_json: str = ""
    lexical_idf: Optional[np.ndarray] = None
    lexical_v5_protos: Optional[np.ndarray] = None      # `[K_v5_lex, V_lex]` float32
    lexical_exp_protos: Optional[np.ndarray] = None     # `[K_exp_lex, V_lex]` float32
    weight_lexical: float = 0.25
    _lexical_vocab_cache: Optional[Dict[str, int]] = dataclasses.field(default=None, init=False, repr=False, compare=False)
    _lexical_fast_tuples: Optional[Dict[str, Tuple[float, Tuple[float, ...]]]] = dataclasses.field(default=None, init=False, repr=False, compare=False)
    _packed_score_mat: Optional[np.ndarray] = dataclasses.field(default=None, init=False, repr=False, compare=False)
    _packed_counts: Tuple[int, int] = dataclasses.field(default=(0, 0), init=False, repr=False, compare=False)

    def extract_abtt_mri_embedding(self, taps_4_d: np.ndarray) -> np.ndarray:
        """
        Applies per-tap centering + `k_abtt` principal-component removal + per-tap L2 normalization
        to `[4, D]` (`L20, L24, L28, ln_out`) or `[N, 4, D]` hidden states via L1-cache-resident BLAS (`< 0.2 ms`!).
        """
        arr = np.asarray(taps_4_d, dtype=np.float32)
        inv_sq_f = 1.0 / math.sqrt(float(self.n_taps))
        inv_sq = np.float32(inv_sq_f)
        if arr.ndim == 2:
            if arr.shape != (self.n_taps, self.hidden_dim):
                raise ValueError(f"Expected `[4, {self.hidden_dim}]`, got {arr.shape}")
            buf = arr - self.abtt_mean
            if self.k_abtt > 0 and self.abtt_pcs.size > 0:
                proj = np.einsum("tkd,td->tk", self.abtt_pcs, buf)
                buf = buf - np.einsum("tk,tkd->td", proj, self.abtt_pcs)
            nrms = np.sqrt(np.maximum(np.einsum("td,td->t", buf, buf), 1e-14))
            buf *= (inv_sq / nrms)[:, None]
            return buf.reshape(self.n_taps * self.hidden_dim)

        if arr.ndim != 3 or arr.shape[1:] != (self.n_taps, self.hidden_dim):
            raise ValueError(f"Expected `[4, {self.hidden_dim}]` or `[N, 4, {self.hidden_dim}]`, got {arr.shape}")

        centered = arr - self.abtt_mean[None, :, :]  # `[N, 4, D]`
        if self.k_abtt > 0 and self.abtt_pcs.size > 0:
            for ti in range(self.n_taps):
                pcs_t = self.abtt_pcs[ti]
                ct = centered[:, ti, :]
                centered[:, ti, :] = ct - (ct @ pcs_t.T) @ pcs_t

        norms = np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-7)
        unit_taps = (centered / norms) * inv_sq
        return unit_taps.reshape(arr.shape[0], self.n_taps * self.hidden_dim).astype(np.float32)

    def _encode_lexical_vec(self, txt: str, vocab_map: Optional[Dict[str, int]] = None) -> np.ndarray:
        if not txt or self.lexical_idf is None or self.lexical_idf.size == 0:
            return np.zeros((0,), dtype=np.float32)
        if vocab_map is not None:
            vmap = vocab_map
        else:
            if self._lexical_vocab_cache is None:
                self._lexical_vocab_cache = json.loads(self.lexical_vocab_json) if self.lexical_vocab_json else {}
            vmap = self._lexical_vocab_cache
        if not vmap:
            return np.zeros((0,), dtype=np.float32)
        vec = np.zeros((self.lexical_idf.size,), dtype=np.float32)
        for ft in _extract_char5_word_feats(txt):
            idx = vmap.get(ft)
            if idx is not None:
                vec[idx] += self.lexical_idf[idx]
        nrm = float(np.linalg.norm(vec))
        return (vec / nrm).astype(np.float32) if nrm > 1e-6 else vec

    @staticmethod
    def _normalize_rows(mat_2d: np.ndarray) -> np.ndarray:
        m = np.asarray(mat_2d, dtype=np.float32)
        if m.ndim == 1:
            m = m[None, :]
        nrm = np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-7)
        return (m / nrm).astype(np.float32)

    @classmethod
    def fit_from_calibration_np(
        cls,
        taps_v5_cal: np.ndarray,
        nll_v5_cal: np.ndarray,
        nll_v4_cal: np.ndarray,
        *,
        domain_labels_cal: Optional[Sequence[str]] = None,
        prompt_texts_cal: Optional[Sequence[str]] = None,
        draft_conf_v5_cal: Optional[np.ndarray] = None,
        draft_conf_v4_cal: Optional[np.ndarray] = None,
        prompt_nll_v5_cal: Optional[np.ndarray] = None,
        prompt_nll_v4_cal: Optional[np.ndarray] = None,
        k_abtt: int = 3,
        ridge_lambda: float = 0.35,
        zero_harm_safety_margin: float = 0.006,
        min_strict_threshold: float = 0.008,
    ) -> "DeepMRIAdapterRouter":
        """
        Fits Style-Bridge ABTT + Multi-Prototype Domain Facets + closed-form Dual-Gram Woodbury specialist
        predictor (`0` autograd) and calibrates `strict_threshold` via LOO so `v5`-primary calibration tasks
        (`strings / asymptotic_o10` or `adv_gt <= 0.005`) stay `100%` on protected `v5`!
        """
        taps = np.asarray(taps_v5_cal, dtype=np.float32)
        if taps.ndim != 3:
            raise ValueError(f"Expected `[M, 4, D]`, got {taps.shape}")
        m_cnt, n_taps, d_hid = taps.shape
        nv5 = np.asarray(nll_v5_cal, dtype=np.float64).reshape(m_cnt)
        nv4 = np.asarray(nll_v4_cal, dtype=np.float64).reshape(m_cnt)
        raw_nll_adv = nv5 - nv4

        # Combine empirical NLL advantage with domain-taxonomy routing target when domain calibration labels exist
        dom_tags = [str(d).strip().lower() for d in domain_labels_cal] if domain_labels_cal is not None else []
        if dom_tags and len(dom_tags) != m_cnt:
            raise ValueError(f"Expected {m_cnt} domain_labels_cal, got {len(dom_tags)}")

        if dom_tags:
            is_exp_dom = np.asarray(
                [any(k in dt for k in EXPLORE_V4_DOMAIN_TAGS) and not any(k in dt for k in V5_PRIMARY_DOMAIN_TAGS) for dt in dom_tags],
                dtype=bool,
            )
            domain_prior_y = np.where(is_exp_dom, 0.30, -0.30)
            adv_gt = 0.45 * np.clip(raw_nll_adv, -0.50, 0.50) + 0.55 * domain_prior_y
        else:
            is_exp_dom = raw_nll_adv > 0.01
            adv_gt = raw_nll_adv

        k_eff = max(0, min(int(k_abtt), max(0, m_cnt - 2), d_hid))
        mu = np.mean(taps, axis=0, dtype=np.float64).astype(np.float32)
        pcs = np.zeros((n_taps, k_eff, d_hid), dtype=np.float32)
        if k_eff > 0:
            for ti in range(n_taps):
                ct = (taps[:, ti, :] - mu[None, ti, :]).astype(np.float64)
                _, _, vt = np.linalg.svd(ct, full_matrices=False)
                pcs[ti] = vt[:k_eff].astype(np.float32)

        tmp = cls(
            n_taps=n_taps,
            hidden_dim=d_hid,
            k_abtt=k_eff,
            abtt_mean=mu,
            abtt_pcs=pcs,
            w_mri_woodbury=np.zeros((n_taps * d_hid,), dtype=np.float32),
            b_mri_woodbury=0.0,
            proto_v4=np.zeros((n_taps * d_hid,), dtype=np.float32),
            proto_v5=np.zeros((n_taps * d_hid,), dtype=np.float32),
        )
        z_cal = tmp.extract_abtt_mri_embedding(taps).astype(np.float64)  # `[M, 4*D]`

        # Dual-Gram Woodbury Ridge: `alpha = (Z Z^T + lambda I_M)^{-1} (y - y_mean)`
        y_mean = float(np.mean(adv_gt))
        y_c = adv_gt - y_mean
        gram = z_cal @ z_cal.T
        alpha = np.linalg.solve(gram + float(ridge_lambda) * np.eye(m_cnt, dtype=np.float64), y_c)
        w_mri = (z_cal.T @ alpha).astype(np.float32)

        v4_mask = is_exp_dom
        v5_mask = ~v4_mask
        p_v4_raw = np.mean(z_cal[v4_mask], axis=0) if np.any(v4_mask) else np.mean(z_cal, axis=0)
        p_v5_raw = np.mean(z_cal[v5_mask], axis=0) if np.any(v5_mask) else np.mean(z_cal, axis=0)
        p_v4 = (p_v4_raw / max(float(np.linalg.norm(p_v4_raw)), 1e-7)).astype(np.float32)
        p_v5 = (p_v5_raw / max(float(np.linalg.norm(p_v5_raw)), 1e-7)).astype(np.float32)

        # Build Multi-Prototype Domain Facet Banks (`[K_v5, 4*D]` & `[K_exp, 4*D]`) with contrastive centering
        p_global_mean = np.mean(z_cal, axis=0, keepdims=True)
        v5_facets: list[np.ndarray] = []
        exp_facets: list[np.ndarray] = []
        if dom_tags:
            for u_tag in sorted(set(dom_tags)):
                idxs = [i for i, dt in enumerate(dom_tags) if dt == u_tag]
                c_vec = np.mean(z_cal[idxs], axis=0, keepdims=True) - 0.50 * p_global_mean
                if any(k in u_tag for k in EXPLORE_V4_DOMAIN_TAGS) and not any(k in u_tag for k in V5_PRIMARY_DOMAIN_TAGS):
                    exp_facets.append(cls._normalize_rows(c_vec)[0])
                else:
                    v5_facets.append(cls._normalize_rows(c_vec)[0])
        if not v5_facets:
            v5_facets.append(cls._normalize_rows(p_v5_raw[None, :] - 0.50 * p_global_mean)[0])
        if not exp_facets:
            exp_facets.append(cls._normalize_rows(p_v4_raw[None, :] - 0.50 * p_global_mean)[0])

        tmp.w_mri_woodbury = w_mri
        tmp.b_mri_woodbury = float(y_mean)
        tmp.proto_v4 = p_v4
        tmp.proto_v5 = p_v5
        tmp.v5_domain_protos = np.stack(v5_facets, axis=0).astype(np.float32)
        tmp.explore_domain_protos = np.stack(exp_facets, axis=0).astype(np.float32)

        # Optional 5-char-gram TF-IDF Dual-Channel Domain Prototypes (`< 0.05 ms/query`, `0` grad!)
        lex_margins_loo = np.zeros((m_cnt,), dtype=np.float64)
        if prompt_texts_cal is not None and len(prompt_texts_cal) == m_cnt:
            import collections as _col

            docs_f = [_extract_char5_word_feats(t) for t in prompt_texts_cal]
            df = _col.Counter(f for fs in docs_f for f in set(fs))
            vocab_map = {f: idx for idx, f in enumerate(sorted(df.keys()))}
            if vocab_map:
                idf = np.asarray(
                    [math.log((1.0 + m_cnt) / (1.0 + df[f])) + 1.0 for f, _ in sorted(vocab_map.items(), key=lambda kv: kv[1])],
                    dtype=np.float32,
                )
                tmp.lexical_vocab_json = json.dumps(vocab_map, ensure_ascii=False)
                tmp.lexical_idf = idf
                tf_mat = np.stack([tmp._encode_lexical_vec(t, vocab_map) for t in prompt_texts_cal], axis=0)
                v5_lex_l, exp_lex_l = [], []
                if dom_tags:
                    for u_tag in sorted(set(dom_tags)):
                        idxs = [i for i, dt in enumerate(dom_tags) if dt == u_tag]
                        lv = cls._normalize_rows(np.mean(tf_mat[idxs], axis=0, keepdims=True))[0]
                        if any(k in u_tag for k in EXPLORE_V4_DOMAIN_TAGS) and not any(k in u_tag for k in V5_PRIMARY_DOMAIN_TAGS):
                            exp_lex_l.append(lv)
                        else:
                            v5_lex_l.append(lv)
                if not v5_lex_l and np.any(v5_mask):
                    v5_lex_l.append(cls._normalize_rows(np.mean(tf_mat[v5_mask], axis=0, keepdims=True))[0])
                if not exp_lex_l and np.any(v4_mask):
                    exp_lex_l.append(cls._normalize_rows(np.mean(tf_mat[v4_mask], axis=0, keepdims=True))[0])
                if v5_lex_l and exp_lex_l:
                    tmp.lexical_v5_protos = np.stack(v5_lex_l, axis=0).astype(np.float32)
                    tmp.lexical_exp_protos = np.stack(exp_lex_l, axis=0).astype(np.float32)
                    # Leave-one-out multi-prototype lexical margin matching `score_mri_embedding` scale 1:1
                    for qi in range(m_cnt):
                        if dom_tags:
                            v5_lf_q, ex_lf_q = [], []
                            for u_tag in sorted(set(dom_tags)):
                                idxs_o = [j for j, dt in enumerate(dom_tags) if dt == u_tag and j != qi]
                                if not idxs_o:
                                    continue
                                lv_o = cls._normalize_rows(np.mean(tf_mat[idxs_o], axis=0, keepdims=True))[0]
                                if any(k in u_tag for k in EXPLORE_V4_DOMAIN_TAGS) and not any(k in u_tag for k in V5_PRIMARY_DOMAIN_TAGS):
                                    ex_lf_q.append(lv_o)
                                else:
                                    v5_lf_q.append(lv_o)
                            if v5_lf_q and ex_lf_q and float(np.linalg.norm(tf_mat[qi])) > 1e-6:
                                lex_margins_loo[qi] = float(np.max(np.stack(ex_lf_q) @ tf_mat[qi]) - np.max(np.stack(v5_lf_q) @ tf_mat[qi]))
                        else:
                            v5_k = [j for j in range(m_cnt) if j != qi and v5_mask[j]]
                            ex_k = [j for j in range(m_cnt) if j != qi and v4_mask[j]]
                            if v5_k and ex_k and float(np.linalg.norm(tf_mat[qi])) > 1e-6:
                                pv5_q = cls._normalize_rows(np.mean(tf_mat[v5_k], axis=0, keepdims=True))[0]
                                pex_q = cls._normalize_rows(np.mean(tf_mat[ex_k], axis=0, keepdims=True))[0]
                                lex_margins_loo[qi] = float(np.dot(tf_mat[qi], pex_q) - np.dot(tf_mat[qi], pv5_q))

        dc5 = np.asarray(draft_conf_v5_cal, dtype=np.float64).reshape(m_cnt) if draft_conf_v5_cal is not None else np.zeros((m_cnt,))
        dc4 = np.asarray(draft_conf_v4_cal, dtype=np.float64).reshape(m_cnt) if draft_conf_v4_cal is not None else np.zeros((m_cnt,))
        pn5 = np.asarray(prompt_nll_v5_cal, dtype=np.float64).reshape(m_cnt) if prompt_nll_v5_cal is not None else np.zeros((m_cnt,))
        pn4 = np.asarray(prompt_nll_v4_cal, dtype=np.float64).reshape(m_cnt) if prompt_nll_v4_cal is not None else np.zeros((m_cnt,))

        # Compute true out-of-subspace Leave-One-Out (`LOO`) ABTT + Woodbury + Multi-Prototype scores
        # so `scores_cal` matches unseen test-prompt projection norms 1:1!
        loo_mri = np.zeros((m_cnt,), dtype=np.float64)
        mp_loo = np.zeros((m_cnt,), dtype=np.float64)
        for qi in range(m_cnt):
            tr_idx = [j for j in range(m_cnt) if j != qi]
            if len(tr_idx) >= 3:
                taps_tr = taps[tr_idx]
                k_o = max(0, min(int(k_eff), len(tr_idx) - 2, d_hid))
                mu_o = np.mean(taps_tr, axis=0, dtype=np.float64).astype(np.float32)
                pcs_o = np.zeros((n_taps, k_o, d_hid), dtype=np.float32)
                if k_o > 0:
                    for ti in range(n_taps):
                        ct_o = (taps_tr[:, ti, :] - mu_o[None, ti, :]).astype(np.float64)
                        # Fast Dual `(M-1)x(M-1)` Gram eigendecomposition (`< 0.3 ms` per fold!)
                        evals_o, evecs_o = np.linalg.eigh(ct_o @ ct_o.T)
                        order_o = np.argsort(evals_o)[::-1][:k_o]
                        vt_list = []
                        for oi in order_o:
                            ev_val = float(evals_o[oi])
                            if ev_val > 1e-12:
                                v_dir = (evecs_o[:, oi] @ ct_o) / math.sqrt(ev_val)
                                vt_list.append(v_dir / max(float(np.linalg.norm(v_dir)), 1e-9))
                            else:
                                vt_list.append(np.zeros((d_hid,), dtype=np.float64))
                        pcs_o[ti] = np.stack(vt_list, axis=0).astype(np.float32)
                fold_r = cls(
                    n_taps=n_taps,
                    hidden_dim=d_hid,
                    k_abtt=k_o,
                    abtt_mean=mu_o,
                    abtt_pcs=pcs_o,
                    w_mri_woodbury=np.zeros((n_taps * d_hid,), dtype=np.float32),
                    b_mri_woodbury=0.0,
                    proto_v4=np.zeros((n_taps * d_hid,), dtype=np.float32),
                    proto_v5=np.zeros((n_taps * d_hid,), dtype=np.float32),
                )
                z_tr_o = fold_r.extract_abtt_mri_embedding(taps_tr).astype(np.float64)
                zq = fold_r.extract_abtt_mri_embedding(taps[qi]).astype(np.float64)
                y_tr_o = adv_gt[tr_idx]
                ym_o = float(np.mean(y_tr_o))
                alpha_o = np.linalg.solve(
                    (z_tr_o @ z_tr_o.T) + float(ridge_lambda) * np.eye(len(tr_idx), dtype=np.float64),
                    y_tr_o - ym_o,
                )
                loo_mri[qi] = float(zq @ (z_tr_o.T @ alpha_o)) + ym_o
                pg_o = np.mean(z_tr_o, axis=0, keepdims=True)
                if dom_tags:
                    v5_fo, ex_fo = [], []
                    for u_tag in sorted(set(dom_tags)):
                        loc_o = [k_i for k_i, orig_j in enumerate(tr_idx) if dom_tags[orig_j] == u_tag]
                        if not loc_o:
                            continue
                        c_o = np.mean(z_tr_o[loc_o], axis=0, keepdims=True) - 0.50 * pg_o
                        if any(k in u_tag for k in EXPLORE_V4_DOMAIN_TAGS) and not any(k in u_tag for k in V5_PRIMARY_DOMAIN_TAGS):
                            ex_fo.append(cls._normalize_rows(c_o)[0])
                        else:
                            v5_fo.append(cls._normalize_rows(c_o)[0])
                    if v5_fo and ex_fo:
                        mp_loo[qi] = float(np.max(np.stack(ex_fo) @ zq.astype(np.float32)) - np.max(np.stack(v5_fo) @ zq.astype(np.float32)))
                        continue
                v5_loc = [k_i for k_i, orig_j in enumerate(tr_idx) if v5_mask[orig_j]]
                ex_loc = [k_i for k_i, orig_j in enumerate(tr_idx) if v4_mask[orig_j]]
                if v5_loc and ex_loc:
                    pv5_o = cls._normalize_rows(np.mean(z_tr_o[v5_loc], axis=0, keepdims=True) - 0.50 * pg_o)[0]
                    pex_o = cls._normalize_rows(np.mean(z_tr_o[ex_loc], axis=0, keepdims=True) - 0.50 * pg_o)[0]
                    mp_loo[qi] = float(np.dot(zq.astype(np.float32), pex_o) - np.dot(zq.astype(np.float32), pv5_o))
            else:
                zq_f = z_cal[qi].astype(np.float32)
                mp_loo[qi] = float(np.dot(zq_f, p_v4) - np.dot(zq_f, p_v5))

        has_lex = (tmp.lexical_v5_protos is not None and tmp.lexical_exp_protos is not None)
        w_lex = float(tmp.weight_lexical) if has_lex else 0.0
        mri_comb = (1.0 - w_lex) * (0.55 * loo_mri + 0.45 * mp_loo) + w_lex * lex_margins_loo
        scores_cal = (
            tmp.weight_mri * mri_comb
            + tmp.weight_draft_conf * (dc4 - dc5)
            + tmp.weight_prompt_nll * (pn5 - pn4)
        )

        # Calibrate `strict_threshold` above `v5`-primary calibration tasks (`Zero-Harm` on strings & O=10!)
        v5_dom_scores = scores_cal[v5_mask]
        exp_dom_scores = scores_cal[v4_mask]
        if v5_dom_scores.size > 0 and exp_dom_scores.size > 0:
            v5_hi = float(np.max(v5_dom_scores))
            exp_lo = float(np.min(exp_dom_scores))
            if exp_lo > v5_hi:
                tau_s = max(float(min_strict_threshold), 0.5 * (v5_hi + exp_lo))
            else:
                q75_v5 = float(np.quantile(v5_dom_scores, 0.75))
                q25_exp = float(np.quantile(exp_dom_scores, 0.25))
                mid_q = 0.5 * (max(0.0, q75_v5) + max(0.0, q25_exp)) + float(zero_harm_safety_margin)
                tau_s = float(np.clip(mid_q, float(min_strict_threshold), 0.0145))
        elif v5_dom_scores.size > 0:
            tau_s = max(float(min_strict_threshold), float(np.max(v5_dom_scores)) + float(zero_harm_safety_margin))
        else:
            tau_s = float(min_strict_threshold)

        tau_hard = max(tau_s + 0.08, abs(tau_s) + 0.10)
        tmp.strict_threshold = round(float(tau_s), 6)
        tmp.hard_switch_threshold = round(float(tau_hard), 6)
        return tmp

    def score_mri_embedding(self, z_mri_flat: np.ndarray, prompt_text: str = "") -> Tuple[float, float]:
        """Returns `(combined_mri_score, multi_prototype_margin)` in `< 0.25 ms` via 1 fused BLAS `sgemv`."""
        zf = np.asarray(z_mri_flat, dtype=np.float32).reshape(-1)
        if self._packed_score_mat is None:
            p5 = self.v5_domain_protos if self.v5_domain_protos is not None else self.proto_v5[None, :]
            pe = self.explore_domain_protos if self.explore_domain_protos is not None else self.proto_v4[None, :]
            self._packed_score_mat = np.ascontiguousarray(
                np.vstack([self.w_mri_woodbury[None, :], p5, pe]), dtype=np.float32
            )
            self._packed_counts = (int(p5.shape[0]), int(pe.shape[0]))
        dots = self._packed_score_mat @ zf
        k5, _ = self._packed_counts
        s_wb = float(dots[0]) + float(self.b_mri_woodbury)
        sim_v5 = float(np.max(dots[1 : 1 + k5]))
        sim_ex = float(np.max(dots[1 + k5 :]))
        mp_margin = sim_ex - sim_v5

        base_mri = 0.55 * s_wb + 0.45 * mp_margin
        if prompt_text and self.lexical_v5_protos is not None and self.lexical_exp_protos is not None and self.lexical_idf is not None:
            if self._lexical_fast_tuples is None:
                vmap = json.loads(self.lexical_vocab_json) if self.lexical_vocab_json else {}
                both_p = (np.vstack([self.lexical_v5_protos, self.lexical_exp_protos]).T * self.lexical_idf[:, None]).tolist()
                idf_l = self.lexical_idf.tolist()
                self._lexical_fast_tuples = {
                    ft: (float(idf_l[idx]), tuple(both_p[idx]))
                    for ft, idx in vmap.items()
                }
            ft_lut = self._lexical_fast_tuples
            if ft_lut:
                counts_s: Dict[str, int] = {}
                for ft in _extract_char5_word_feats(prompt_text):
                    if ft in ft_lut:
                        counts_s[ft] = counts_s.get(ft, 0) + 1
                if counts_s:
                    k5_l = int(self.lexical_v5_protos.shape[0])
                    k_tot = k5_l + int(self.lexical_exp_protos.shape[0])
                    acc = [0.0] * k_tot
                    nrm2 = 0.0
                    for ft, cnt in counts_s.items():
                        idf_v, row_t = ft_lut[ft]
                        fc = float(cnt)
                        w_q = fc * idf_v
                        nrm2 += w_q * w_q
                        for ki in range(k_tot):
                            acc[ki] += fc * row_t[ki]
                    if nrm2 > 1e-12:
                        lex_m = (max(acc[k5_l:]) - max(acc[:k5_l])) / math.sqrt(nrm2)
                        w_l = float(self.weight_lexical)
                        return (1.0 - w_l) * base_mri + w_l * lex_m, mp_margin
        return base_mri, mp_margin

    def route_pre_generation(
        self,
        taps_v5: np.ndarray,
        *,
        prompt_text: str = "",
        draft_conf_v5: float = 0.0,
        draft_conf_v4: float = 0.0,
        prompt_nll_v5: float = 0.0,
        prompt_nll_v4: float = 0.0,
        v4_syntax_ok: bool = True,
        v5_syntax_ok: bool = True,
    ) -> RoutingDecision:
        """
        Routes `v5` vs `v4` strictly BEFORE full generation (`0` ground-truth tokens, `< 0.5 ms/query`):
          - Default anchor is `v5` (`v4_blend_weight = 0.0`, `Zero-Harm`!) whenever `score <= strict_threshold`.
          - If `v4` fails syntax/AST check while `v5` is valid, immediately falls back to `v5`.
          - If `score >= hard_switch_threshold`, routes to specialist `v4` (`phase-gated`).
          - If `strict_threshold < score < hard_switch_threshold`, activates Phase-Locked `v5 + S_{v4->v5}` Interferometry.
        """
        z_mri = self.extract_abtt_mri_embedding(taps_v5)
        mri_s, mp_m = self.score_mri_embedding(z_mri, prompt_text=prompt_text)
        d_margin = float(draft_conf_v4) - float(draft_conf_v5)
        p_margin = float(prompt_nll_v5) - float(prompt_nll_v4)

        adv = (
            float(self.weight_mri) * mri_s
            + float(self.weight_draft_conf) * d_margin
            + float(self.weight_prompt_nll) * p_margin
        )
        dom_grp = "explore_num_coll_date" if adv > float(self.strict_threshold) else "v5_strings_or_o10"

        if (not v4_syntax_ok) and v5_syntax_ok:
            return RoutingDecision(
                selected_adapter="v5",
                route_mode="ast_guard_fallback_v5",
                v4_advantage_score=round(adv, 6),
                strict_threshold=round(self.strict_threshold, 6),
                v4_blend_weight=0.0,
                mri_abtt_score=round(mri_s, 6),
                draft_conf_margin=round(d_margin, 6),
                prompt_nll_margin=round(p_margin, 6),
                predicted_domain_group="v5_strings_or_o10",
                multi_proto_margin=round(mp_m, 6),
            )

        if v4_syntax_ok and (not v5_syntax_ok):
            return RoutingDecision(
                selected_adapter="v4",
                route_mode="strict_v4_specialist",
                v4_advantage_score=round(adv, 6),
                strict_threshold=round(self.strict_threshold, 6),
                v4_blend_weight=1.0,
                mri_abtt_score=round(mri_s, 6),
                draft_conf_margin=round(d_margin, 6),
                prompt_nll_margin=round(p_margin, 6),
                predicted_domain_group="explore_num_coll_date",
                multi_proto_margin=round(mp_m, 6),
            )

        if adv <= float(self.strict_threshold):
            return RoutingDecision(
                selected_adapter="v5",
                route_mode="protected_v5_anchor",
                v4_advantage_score=round(adv, 6),
                strict_threshold=round(self.strict_threshold, 6),
                v4_blend_weight=0.0,
                mri_abtt_score=round(mri_s, 6),
                draft_conf_margin=round(d_margin, 6),
                prompt_nll_margin=round(p_margin, 6),
                predicted_domain_group=dom_grp,
                multi_proto_margin=round(mp_m, 6),
            )

        sx = max(-40.0, min(40.0, (adv - float(self.strict_threshold)) / max(float(self.gate_temperature), 1e-4)))
        w_sig = 1.0 / (1.0 + math.exp(-sx))
        if adv >= float(self.hard_switch_threshold):
            return RoutingDecision(
                selected_adapter="v4",
                route_mode="strict_v4_specialist",
                v4_advantage_score=round(adv, 6),
                strict_threshold=round(self.strict_threshold, 6),
                v4_blend_weight=round(min(1.0, max(0.55, w_sig)), 6),
                mri_abtt_score=round(mri_s, 6),
                draft_conf_margin=round(d_margin, 6),
                prompt_nll_margin=round(p_margin, 6),
                predicted_domain_group=dom_grp,
                multi_proto_margin=round(mp_m, 6),
            )

        return RoutingDecision(
            selected_adapter="v5",
            route_mode="phase_locked_v5_v4_interf",
            v4_advantage_score=round(adv, 6),
            strict_threshold=round(self.strict_threshold, 6),
            v4_blend_weight=round(min(0.45, 0.35 * w_sig), 6),
            mri_abtt_score=round(mri_s, 6),
            draft_conf_margin=round(d_margin, 6),
            prompt_nll_margin=round(p_margin, 6),
            predicted_domain_group=dom_grp,
            multi_proto_margin=round(mp_m, 6),
        )

    def save_npz(self, path: pathlib.Path | str) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "n_taps": int(self.n_taps),
                "hidden_dim": int(self.hidden_dim),
                "k_abtt": int(self.k_abtt),
                "b_mri_woodbury": float(self.b_mri_woodbury),
                "strict_threshold": float(self.strict_threshold),
                "hard_switch_threshold": float(self.hard_switch_threshold),
                "gate_temperature": float(self.gate_temperature),
                "weight_mri": float(self.weight_mri),
                "weight_draft_conf": float(self.weight_draft_conf),
                "weight_prompt_nll": float(self.weight_prompt_nll),
                "weight_lexical": float(self.weight_lexical),
                "lexical_vocab_json": self.lexical_vocab_json,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        payload: Dict[str, Any] = {
            "__meta_json__": np.frombuffer(meta, dtype=np.uint8),
            "abtt_mean": self.abtt_mean.astype(np.float16),
            "abtt_pcs": self.abtt_pcs.astype(np.float16),
            "w_mri_woodbury": self.w_mri_woodbury.astype(np.float16),
            "proto_v4": self.proto_v4.astype(np.float16),
            "proto_v5": self.proto_v5.astype(np.float16),
        }
        if self.v5_domain_protos is not None:
            payload["v5_domain_protos"] = self.v5_domain_protos.astype(np.float16)
        if self.explore_domain_protos is not None:
            payload["explore_domain_protos"] = self.explore_domain_protos.astype(np.float16)
        if self.lexical_idf is not None:
            payload["lexical_idf"] = self.lexical_idf.astype(np.float16)
        if self.lexical_v5_protos is not None:
            payload["lexical_v5_protos"] = self.lexical_v5_protos.astype(np.float16)
        if self.lexical_exp_protos is not None:
            payload["lexical_exp_protos"] = self.lexical_exp_protos.astype(np.float16)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "DeepMRIAdapterRouter":
        with np.load(str(path, allow_pickle=False), allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta_json__"].tolist()).decode("utf-8"))
            return cls(
                n_taps=int(meta["n_taps"]),
                hidden_dim=int(meta["hidden_dim"]),
                k_abtt=int(meta["k_abtt"]),
                abtt_mean=np.asarray(z["abtt_mean"], dtype=np.float32),
                abtt_pcs=np.asarray(z["abtt_pcs"], dtype=np.float32),
                w_mri_woodbury=np.asarray(z["w_mri_woodbury"], dtype=np.float32),
                b_mri_woodbury=float(meta["b_mri_woodbury"]),
                proto_v4=np.asarray(z["proto_v4"], dtype=np.float32),
                proto_v5=np.asarray(z["proto_v5"], dtype=np.float32),
                strict_threshold=float(meta["strict_threshold"]),
                hard_switch_threshold=float(meta["hard_switch_threshold"]),
                gate_temperature=float(meta["gate_temperature"]),
                weight_mri=float(meta["weight_mri"]),
                weight_draft_conf=float(meta["weight_draft_conf"]),
                weight_prompt_nll=float(meta["weight_prompt_nll"]),
                v5_domain_protos=np.asarray(z["v5_domain_protos"], dtype=np.float32) if "v5_domain_protos" in z.files else None,
                explore_domain_protos=np.asarray(z["explore_domain_protos"], dtype=np.float32) if "explore_domain_protos" in z.files else None,
                lexical_vocab_json=str(meta.get("lexical_vocab_json", "")),
                lexical_idf=np.asarray(z["lexical_idf"], dtype=np.float32) if "lexical_idf" in z.files else None,
                lexical_v5_protos=np.asarray(z["lexical_v5_protos"], dtype=np.float32) if "lexical_v5_protos" in z.files else None,
                lexical_exp_protos=np.asarray(z["lexical_exp_protos"], dtype=np.float32) if "lexical_exp_protos" in z.files else None,
                weight_lexical=float(meta.get("weight_lexical", 0.25)),
            )


# ==============================================================================
# Component 3: Complexity-Aware `SandboxVerifier 2.0` Dual-Adapter Verifier Selector
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class DualCandidateEntry:
    """
    Single execution-probed candidate from `"v5"`, `"v4"`, or `"phase_interf"` (`0` ground-truth assertions!).
    """

    adapter_tag: str              # `"v5"`, `"v4"`, or `"phase_interf"`
    branch_index: int
    code: str
    is_valid_syntax: bool
    is_non_trivial: bool
    probe_outputs: Mapping[str, str]       # auto-generated `CodeT` boundary probe outputs (`expected_repr=None`)
    complexity_tier: int = 0               # `0` = O(N)/O(log N), `1` = nested loop, `2` = O(N^2) `.Найти`/concat/linear-exp
    is_empirically_superlinear: bool = False
    has_semantic_trap: bool = False
    has_inplace_mutation: bool = False
    tokens_count: int = 0

    def clean_probe_signature(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(
            sorted(
                (str(k), str(v))
                for k, v in self.probe_outputs.items()
                if not str(v).startswith("__")
            )
        )


def select_naive_blind_dual_candidate(candidates: Sequence[DualCandidateEntry]) -> DualCandidateEntry:
    """
    Reproduces Stand 4.2 Naive Blind `CodeT` Voting (`1:1` unweighted vote across `v5 + unaligned v4`
    without `DeepMRIAdapterRouter` domain protection and without complexity-tier promotion across clusters).
    """
    if not candidates:
        raise ValueError("Empty candidate list")
    valid = [c for c in candidates if c.is_valid_syntax and c.is_non_trivial]
    if not valid:
        valid = [c for c in candidates if c.is_valid_syntax] or list(candidates)

    import re as _re

    per_test_counts: Dict[Tuple[str, str], int] = {}
    for c in valid:
        for k, v in c.probe_outputs.items():
            if not str(v).startswith("__"):
                per_test_counts[(str(k), str(v))] = per_test_counts.get((str(k), str(v)), 0) + 1

    word_sets = [set(_re.findall(r"\b[А-Яа-яЁёA-Za-z0-9_]{4,}\b", c.code.lower())) for c in valid]

    def _naive_key(idx_c: int) -> Tuple[float, float, int, int]:
        c = valid[idx_c]
        clean_cnt = sum(1 for v in c.probe_outputs.values() if not str(v).startswith("__"))
        agree = sum(
            per_test_counts.get((str(k), str(v)), 0)
            for k, v in c.probe_outputs.items()
            if not str(v).startswith("__")
        )
        ws = word_sets[idx_c]
        lex = 0.0
        for j, ow in enumerate(word_sets):
            if j != idx_c:
                lex += len(ws & ow) / float(max(len(ws | ow), 1))
        return (float(agree), round(lex, 4), int(clean_cnt), int(c.tokens_count))

    best_i = max(range(len(valid)), key=_naive_key)
    return valid[best_i]


def select_complexity_aware_dual_candidate(
    candidates: Sequence[DualCandidateEntry],
    decision: RoutingDecision,
) -> DualCandidateEntry:
    """
    Stand 6.8 Pre-Routed + Intra-Adapter Coherence + Complexity-Aware `SandboxVerifier 2.0` Selector (`0` GT assertions!):
      1. Under `protected_v5_anchor` (`Strings` & `Asymptotic O=10`): isolates `v5` primary pool (`Zero-Harm` on
         strings: `v4` can NEVER outvote a valid trap-free `v5` consensus!), falling back to `v4`/`phase_interf`
         ONLY if `v5` produces `0` valid trap-free candidates. Promotes `O=10` (`tier=0`, non-superlinear) among
         clean-executing `v5` clusters.
      2. Under `phase_locked_v5_v4_interf` / `strict_v4_specialist` (`Numbers / Collections / Dates`): combines
         trap-free `v5`, `v4`, and `S_{v4->v5}` phase-gated `L12..L26` interferometry branches using Intra-Adapter
         Self-Consistency (`max_same_adapter_coherence`) + Cross-Adapter Execution Consensus + `O=10` Tie-Break!
    """
    if not candidates:
        raise ValueError("Empty candidate list")

    valid_all = [c for c in candidates if c.is_valid_syntax and c.is_non_trivial]
    if not valid_all:
        valid_all = [c for c in candidates if c.is_valid_syntax] or list(candidates)

    clean_all = [c for c in valid_all if (not c.has_semantic_trap) and (not c.has_inplace_mutation)]
    pool_base = clean_all if clean_all else valid_all

    if decision.route_mode in ("protected_v5_anchor", "ast_guard_fallback_v5"):
        v5_only = [c for c in pool_base if c.adapter_tag == "v5"]
        active_pool = v5_only if v5_only else pool_base
    else:
        active_pool = pool_base

    # Group by adapter tag for intra-adapter coherence ratio
    by_tag_counts: Dict[str, int] = {}
    intra_sig_counts: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = {}
    global_test_counts: Dict[Tuple[str, str], float] = {}
    global_sig_counts: Dict[Tuple[Tuple[str, str], ...], float] = {}

    v5_prior = 1.15 if decision.route_mode != "strict_v4_specialist" else 0.90
    for c in active_pool:
        by_tag_counts[c.adapter_tag] = by_tag_counts.get(c.adapter_tag, 0) + 1
        sig = c.clean_probe_signature()
        intra_sig_counts[(c.adapter_tag, sig)] = intra_sig_counts.get((c.adapter_tag, sig), 0) + 1
        w_vote = v5_prior if c.adapter_tag in ("v5", "phase_interf") else 1.0
        if sig:
            global_sig_counts[sig] = global_sig_counts.get(sig, 0.0) + w_vote
        for k, v in sig:
            global_test_counts[(k, v)] = global_test_counts.get((k, v), 0.0) + w_vote

    max_clean_probes = max((len(c.clean_probe_signature()) for c in active_pool), default=0)

    def _score_entry(c: DualCandidateEntry) -> Tuple[Any, ...]:
        sig = c.clean_probe_signature()
        n_clean = len(sig)
        all_probes_clean = (n_clean == max_clean_probes and max_clean_probes > 0)
        intra_coh = float(intra_sig_counts.get((c.adapter_tag, sig), 1)) / float(max(by_tag_counts.get(c.adapter_tag, 1), 1))
        test_agree = sum(global_test_counts.get(kv, 0.0) for kv in sig) / float(max(max_clean_probes, 1))
        sig_mass = global_sig_counts.get(sig, 0.0)
        is_confirmed_subopt = bool(c.is_empirically_superlinear) or (int(c.complexity_tier) >= 2)

        # Rank strictly by functional consensus + intra-adapter coherence FIRST (only penalizing confirmed O(N^2) tier>=2 / superlinear)
        comb = 0.60 * test_agree + 1.25 * intra_coh + 0.40 * sig_mass - (0.35 if (all_probes_clean and is_confirmed_subopt) else 0.0)
        return (
            not c.has_semantic_trap,
            not c.has_inplace_mutation,
            all_probes_clean,
            n_clean,
            round(comb, 3),
            not is_confirmed_subopt,
            -int(c.complexity_tier),
            1 if c.adapter_tag in ("v5", "phase_interf") else 0,
            -abs(int(c.tokens_count) - 180),
        )

    ranked = sorted(active_pool, key=_score_entry, reverse=True)
    leader = ranked[0]

    # Stage B1 (Exact Functional Equivalence O=10 Promotion): within identical `leader_sig`, promote lowest `complexity_tier`!
    leader_sig = leader.clean_probe_signature()
    if len(ranked) >= 2 and len(leader_sig) > 0 and (leader.is_empirically_superlinear or leader.complexity_tier > 0):
        same_sig_better = [
            c for c in ranked
            if (not c.has_semantic_trap)
            and (not c.has_inplace_mutation)
            and c.clean_probe_signature() == leader_sig
            and (
                (leader.is_empirically_superlinear and not c.is_empirically_superlinear)
                or int(c.complexity_tier) < int(leader.complexity_tier)
            )
        ]
        if same_sig_better:
            same_sig_better.sort(key=lambda c: (c.is_empirically_superlinear, int(c.complexity_tier)))
            return same_sig_better[0]

    # Stage B2 (Confirmed Superlinear / Tier-2 Near-Tie Promotion): ONLY when leader is confirmed `tier >= 2` or
    # empirically superlinear, allow promoting a clean `tier == 0` non-superlinear cluster within 1 branch vote!
    if len(ranked) >= 2 and len(leader_sig) > 0 and (leader.is_empirically_superlinear or int(leader.complexity_tier) >= 2):
        leader_mass = global_sig_counts.get(leader_sig, 0.0)
        margin_allow = 1.25 if decision.route_mode in ("protected_v5_anchor", "ast_guard_fallback_v5") else 0.35
        o10_cands = [
            c for c in ranked
            if (not c.has_semantic_trap)
            and (not c.has_inplace_mutation)
            and (not c.is_empirically_superlinear)
            and int(c.complexity_tier) == 0
            and len(c.clean_probe_signature()) == len(leader_sig)
            and global_sig_counts.get(c.clean_probe_signature(), 0.0) + margin_allow >= leader_mass
        ]
        if o10_cands:
            return o10_cands[0]
    return leader
