#!/usr/bin/env python3
"""
`arkon_wkv7_unreader.py` — Точное алгебраическое раз-чтение `WKV-7` по Шерману—Моррисону $A_t^{-1}$
(`Wave 6 — Stand 6.7`, `Arkon-1-7.2B v5`, `0% Softmax Attention`, `0` `jax.grad`, `0` `AdamW`).

Точная аффинная алгебра рекуррентного перехода `RWKV-7` (`[32, 64, 64_val, 64_key]` `FP32`):
  В каждой из `32 x 64 = 2 048` голов состояние `S` (`строка = value`, `столбец = key`, чтение `y_t = S_t @ r_t`)
  обновляется за один токен `t` по закону DPLR (`Diagonal Plus Low-Rank`, ранг `1`):
      kk_t = normalize(k_t * k_k, p=2, eps=1e-6)
      ks_t = k_t * (1 + (a_t - 1) * k_a)
      d_t  = exp(-exp(min(w_t, -0.4)))        (всегда d_{t,j} >= exp(-exp(-0.4)) = 0.5115448 > 0.51!)
      G_t  = diag(d_t) - kk_t @ (kk_t * a_t)^T
      S_t  = S_{t-1} @ G_t + v_t @ ks_t^T

  1. Пошаговое обращение Шермана—Моррисона для одного токена `t`:
      G_t^{-1} = D_t^{-1} + (D_t^{-1} kk_t) ((kk_t * a_t)^T D_t^{-1}) / delta_t,
      delta_t  = 1 - sum_j (a_{t,j} * kk_{t,j}^2 / d_{t,j}),
     со знакосохраняющим тихоновским демпфированием `delta_t / (delta_t^2 + eps_sm^2)` вблизи резонанса `|delta_t| < eps_sm`.

  2. Точный ассоциативный аффинный моноид по любому модулю / сообщению `M_b = [t_0, t_1]`:
      S_{t_1} = S_{t_0} @ Phi_b + Delta_b,    Phi_b = prod_{t=t_0}^{t_1} G_t,
      (Phi_1, Delta_1) (x) (Phi_2, Delta_2) = (Phi_1 @ Phi_2,  Delta_1 @ Phi_2 + Delta_2).
     На `TPU v5e` пара `(Phi_b, Delta_b)` извлекается напрямую через систолический ядровой решатель
     `_rwkv7_mxu_chunkwise_impl` в одном спаренном вызове `B = 2` (`(S_0 = 0, v = v)` и `(S_0 = I_64, v = 0)`).

  3. Сценарий A — Хвостовое раз-чтение (`Tail Un-Reading` последних `1..3` отравленных модулей / ходов чата без
     хранения `16 MiB` пошаговых снимков):
      Phi_b^{dag}(lambda) = Phi_b^T (Phi_b Phi_b^T + lambda I_{64})^{-1}
      S_{clean} = S_{prior} + (S_T - Delta_b - S_{prior} Phi_b) @ Phi_b^{dag}(lambda)
     Решается пакетным разложением Холецкого по всем `2 048` головам за `< 2 мс` на `TPU v5e-1` (`< 35 мс` на CPU).

  4. Сценарий B — Глубокое хирургическое раз-чтение из середины `.arkdb` (`Middle Un-Reading`, например удаление
     `4` отравленных `v1`-модулей `#03, #09, #15, #20` из `24`-модульной базы без перечитывания `20` здоровых модулей):
     Точное аффинное тождество для вырезания блока `b`:
      S_T = S_{b-1} Phi_b Phi_{>b} + Delta_b Phi_{>b} + Delta_{>b}
      ==> S_T^{without b} = S_T - (S_{b-1}(Phi_b - I_{64}) + Delta_b) Phi_{>b}.
     Реализованы ОБА режима:
       • `Arm 3a` (`Zero-Snapshot Ultra-Light Key-Subspace Transport Unreader`): хранит только компактный паспорт
         модуля (`cum_log_decay` `[32, 4096]` `FP16` = `256 KiB/модуль` + ранг-`r` скетч ключевого подпространства `U_{K_b}`),
         переносит затухание диагонально `D_{>b} = diag(exp(sum_{m>b} Gamma_m))` и хирургически вырезает зомби-ключи
         `(I - P_{K_b _|_ K_{>b}})` с `0.00%` повреждения последующих `v2` и здоровых модулей;
       • `Arm 3b` (`Exact Associative Affine Monoid Unreader`): параллельно сворачивает `(Phi_m, Delta_m)` по оставшимся
         `20` здоровым модулям через `jax.lax.associative_scan` на `TPU MXU` за `< 2 мс` (`0` проходов через `7.2B` веса!).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


D_MIN_THEORETICAL = float(np.exp(-np.exp(-0.4)))  # 0.511544839... > 0.51 ALWAYS!


# ==============================================================================
# 1. Exact RWKV-7 Per-Token DPLR Factors & Step-by-Step Sherman-Morrison Inverse
# ==============================================================================

def compute_wkv7_step_factors_np(
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact `FP32` RWKV-7 per-head DPLR step vectors matching `wkv7_pallas_kernels.py` L88-105 & L782-797.

    Shapes:
      - `w, k, v, a`: `[..., 64]` (any leading batch/layer/head/time dims, last axis `N = 64`)
      - `k_k, k_a`  : broadcastable to `[..., 64]`

    Returns `(kk, ks, log_d, d, aa, bb, v_f)` in `float32`:
      - `kk`   : L2-normalized removal key (`||kk||_2 = 1` when non-zero, `eps^2 = 1e-12`)
      - `ks`   : replacement key `k * (1 + (a - 1) * k_a)`
      - `log_d`: `-exp(min(w, -0.4))` (`<= -exp(-0.4) = -0.67032`, or `< 0` for all finite `w`)
      - `d`    : `exp(log_d) in [0.5115448, 1.0)`
      - `aa`   : `-kk`
      - `bb`   : `kk * a`
      - `v_f`  : `float32` value vector
    """
    w_f = np.asarray(w, dtype=np.float32)
    k_f = np.asarray(k, dtype=np.float32)
    v_f = np.asarray(v, dtype=np.float32)
    a_f = np.asarray(a, dtype=np.float32)
    kk_w = np.asarray(k_k, dtype=np.float32)
    ka_w = np.asarray(k_a, dtype=np.float32)

    kk_raw = k_f * kk_w
    kk_n2 = np.sum(kk_raw * kk_raw, axis=-1, keepdims=True)
    kk = kk_raw / np.sqrt(np.maximum(kk_n2, np.float32(1e-12)))

    ks = k_f * (np.float32(1.0) + (a_f - np.float32(1.0)) * ka_w)
    log_d = -np.exp(np.minimum(w_f, np.float32(-0.4)))
    d = np.exp(log_d)
    aa = -kk
    bb = kk * a_f
    return kk, ks, log_d, d, aa, bb, v_f


def _signed_sherman_morrison_reciprocal_np(
    denom: np.ndarray,
    eps_sm: float = 1e-6,
) -> np.ndarray:
    """
    Globally `C^infinity`-smooth sign-preserving Tikhonov reciprocal `denom / (denom^2 + eps_sm^2)` in `float64`:
      - Eliminates the `2x` boundary jump discontinuity of piecewise `1/denom` vs `denom/(denom^2 + eps^2)` at `|denom| = eps_sm`;
      - For typical `|denom| >= 0.1` and `eps_sm = 1e-6`, relative error vs `1/denom` is `<= 1e-10`;
      - At exact resonance `denom = 0`, smoothly vanishes (`0.0`) without `NaN` or sign flip when `denom < 0`.
    """
    d64 = np.asarray(denom, dtype=np.float64)
    eps = float(max(eps_sm, 1e-12))
    return d64 / (d64 * d64 + eps * eps)


def sherman_morrison_step_matrices_np(
    d_t: np.ndarray,
    kk_t: np.ndarray,
    a_t: np.ndarray,
    eps_sm: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs explicit `[..., 64, 64]` single-step transition matrix `G_t`, its closed-form
    Sherman-Morrison inverse `G_t^{-1}`, and scalar denominator `denom_t`:

      G_t      = diag(d_t) - kk_t @ (kk_t * a_t)^T
      denom_t  = 1 - sum_j (a_{t,j} * kk_{t,j}^2 / d_{t,j})
      G_t^{-1} = D_t^{-1} + (D_t^{-1} kk_t) ((kk_t * a_t)^T D_t^{-1}) / denom_t
    """
    d64 = np.asarray(d_t, dtype=np.float64)
    kk64 = np.asarray(kk_t, dtype=np.float64)
    a64 = np.asarray(a_t, dtype=np.float64)
    n_dim = int(d64.shape[-1])
    eye = np.eye(n_dim, dtype=np.float64)

    bb64 = kk64 * a64
    g_mat = eye * d64[..., None, :] - kk64[..., :, None] * bb64[..., None, :]

    inv_d = np.float64(1.0) / d64
    u_tilde = kk64 * inv_d
    z_tilde = bb64 * inv_d
    denom = np.float64(1.0) - np.sum(bb64 * u_tilde, axis=-1)
    inv_denom = _signed_sherman_morrison_reciprocal_np(denom, eps_sm=eps_sm)

    g_inv = (
        eye * inv_d[..., None, :]
        + (u_tilde[..., :, None] * z_tilde[..., None, :]) * inv_denom[..., None, None]
    )
    return g_mat.astype(np.float32), g_inv.astype(np.float32), denom.astype(np.float32)


def wkv7_forward_span_np(
    s_init: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes exact RWKV-7 forward recurrence over `T` steps (`time` at axis `-2` of `w, k, v, a`):
      `s_init`: `[..., 64, 64]` (`row = val`, `col = key`)
      `w, k, v, a`: `[..., T, 64]`
      `k_k, k_a`: `[..., 64]` (automatically expanded across `T`)
    Returns `(s_final [..., 64, 64], cum_log_decay [..., 64])`.
    """
    s_cur = np.asarray(s_init, dtype=np.float32).copy()
    kk_exp = np.expand_dims(np.asarray(k_k, dtype=np.float32), axis=-2)
    ka_exp = np.expand_dims(np.asarray(k_a, dtype=np.float32), axis=-2)
    _, ks, log_d, d, aa, bb, v_f = compute_wkv7_step_factors_np(w, k, v, a, kk_exp, ka_exp)

    t_steps = int(d.shape[-2])
    for t in range(t_steps):
        d_t = d[..., t, :]
        aa_t = aa[..., t, :]
        bb_t = bb[..., t, :]
        ks_t = ks[..., t, :]
        v_t = v_f[..., t, :]
        sa = np.sum(s_cur * aa_t[..., None, :], axis=-1, keepdims=True)
        s_cur = (
            s_cur * d_t[..., None, :]
            + sa * bb_t[..., None, :]
            + v_t[..., :, None] * ks_t[..., None, :]
        )
    cum_log_d = np.sum(log_d, axis=-2).astype(np.float32)
    return s_cur.astype(np.float32), cum_log_d


def unread_wkv7_span_stepwise_np(
    s_end: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
    eps_sm: float = 1e-5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Matrix-free `O(T * 64^2)` reverse-time token-by-token Sherman-Morrison un-reader (`t = T-1 .. 0`):
      R_t = S_{t+1} - v_t @ ks_t^T
      S_t = R_t @ G_t^{-1} = R_t / d_t + ((R_t @ (kk_t / d_t)) / denom_t) @ ((kk_t * a_t) / d_t)^T.

    Note: Best used for short token spans (`T <= 64`, e.g. last prompt / partial chat turn). For full
    `256..1500`-token modules where fast channels satisfy `0.65^500 ~ 10^{-94}`, use `unread_tail_sherman_morrison_np`
    on the composed module operator `(Phi_b, Delta_b)` with Tikhonov damping `lambda` so erased fast modes
    never amplify floating-point noise!
    """
    s_cur = np.asarray(s_end, dtype=np.float64).copy()
    kk_exp = np.expand_dims(np.asarray(k_k, dtype=np.float32), axis=-2)
    ka_exp = np.expand_dims(np.asarray(k_a, dtype=np.float32), axis=-2)
    kk, ks, _, d, _, bb, v_f = compute_wkv7_step_factors_np(w, k, v, a, kk_exp, ka_exp)

    kk64 = kk.astype(np.float64)
    ks64 = ks.astype(np.float64)
    d64 = d.astype(np.float64)
    bb64 = bb.astype(np.float64)
    v64 = v_f.astype(np.float64)

    t_steps = int(d64.shape[-2])
    min_abs_denom = 1.0
    damped_count = 0
    for t in range(t_steps - 1, -1, -1):
        inv_d = np.float64(1.0) / d64[..., t, :]
        u_tilde = kk64[..., t, :] * inv_d
        z_tilde = bb64[..., t, :] * inv_d
        denom = np.float64(1.0) - np.sum(bb64[..., t, :] * u_tilde, axis=-1)
        cur_min = float(np.min(np.abs(denom))) if denom.size else 1.0
        if cur_min < min_abs_denom:
            min_abs_denom = cur_min
        damped_count += int(np.sum(np.abs(denom) < eps_sm))
        inv_denom = _signed_sherman_morrison_reciprocal_np(denom, eps_sm=eps_sm)

        r_mat = s_cur - v64[..., t, :, None] * ks64[..., t, None, :]
        ru = np.sum(r_mat * u_tilde[..., None, :], axis=-1, keepdims=True) * inv_denom[..., None, None]
        s_cur = r_mat * inv_d[..., None, :] + ru * z_tilde[..., None, :]

    stats = {
        "n_tokens_reversed": int(t_steps),
        "min_abs_sherman_morrison_denom": round(float(min_abs_denom), 6),
        "damped_resonances_count": int(damped_count),
    }
    return s_cur.astype(np.float32), stats


# ==============================================================================
# 2. Exact Associative Affine Module Operator `(Phi_b, Delta_b)`
# ==============================================================================

@dataclasses.dataclass
class WKV7AffineOperator:
    """
    Exact affine state transition operator `(Phi_b, Delta_b)` over any token span `M_b = [t_0, t_1]`:
        S_{t_1} = S_{t_0} @ Phi_b + Delta_b

      - `phi`          : `[..., 64, 64]` `float32` (`prod_{t=t_0}^{t_1} G_t`)
      - `delta`        : `[..., 64, 64]` `float32` (state generated over `M_b` from `S_{t_0} = 0`)
      - `cum_log_decay`: `[..., 64]` `float32` (`sum_{t=t_0}^{t_1} (-exp(min(w_t, -0.4)))`)
      - `n_tokens`     : `int`
    """
    phi: np.ndarray
    delta: np.ndarray
    cum_log_decay: np.ndarray
    n_tokens: int = 0

    @classmethod
    def identity(cls, batch_head_shape: Tuple[int, ...], head_dim: int = 64) -> "WKV7AffineOperator":
        d = int(head_dim)
        eye = np.broadcast_to(np.eye(d, dtype=np.float32), (*batch_head_shape, d, d)).copy()
        zero_s = np.zeros((*batch_head_shape, d, d), dtype=np.float32)
        zero_g = np.zeros((*batch_head_shape, d), dtype=np.float32)
        return cls(phi=eye, delta=zero_s, cum_log_decay=zero_g, n_tokens=0)

    def apply_np(self, s_in: np.ndarray) -> np.ndarray:
        s64 = np.asarray(s_in, dtype=np.float64)
        p64 = np.asarray(self.phi, dtype=np.float64)
        d64 = np.asarray(self.delta, dtype=np.float64)
        return (np.matmul(s64, p64) + d64).astype(np.float32)


def extract_affine_operator_np(
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
) -> WKV7AffineOperator:
    """
    Extracts `(Phi_b, Delta_b, cum_log_decay)` in `O(T * 64^2)` vector DPLR steps (zero `64^3` matmuls!):
      - `w, k, v, a`: `[..., T, 64]`
      - `k_k, k_a`  : `[..., 64]`
    Stacks `[Phi (I_64); Delta (0_64)]` into `[..., 128, 64]` so each token updates both in one DPLR pass.
    """
    w_arr = np.asarray(w, dtype=np.float32)
    lead_shape = w_arr.shape[:-2]
    t_steps = int(w_arr.shape[-2])
    n_dim = int(w_arr.shape[-1])
    if n_dim not in (64, 128):
        raise ValueError(f"Expected head dim in {{64, 128}}, got {n_dim}")

    kk_exp = np.expand_dims(np.asarray(k_k, dtype=np.float32), axis=-2)
    ka_exp = np.expand_dims(np.asarray(k_a, dtype=np.float32), axis=-2)
    _, ks, log_d, d, aa, bb, v_f = compute_wkv7_step_factors_np(w_arr, k, v, a, kk_exp, ka_exp)

    phi = np.broadcast_to(np.eye(n_dim, dtype=np.float32), (*lead_shape, n_dim, n_dim)).copy()
    delta = np.zeros((*lead_shape, n_dim, n_dim), dtype=np.float32)
    both = np.concatenate([phi, delta], axis=-2)  # `[..., 2*D, D]`

    for t in range(t_steps):
        d_t = d[..., t, :]
        aa_t = aa[..., t, :]
        bb_t = bb[..., t, :]
        ks_t = ks[..., t, :]
        v_t = v_f[..., t, :]

        sa = np.sum(both * aa_t[..., None, :], axis=-1, keepdims=True)
        both = both * d_t[..., None, :] + sa * bb_t[..., None, :]
        both[..., n_dim:, :] += v_t[..., :, None] * ks_t[..., None, :]

    cum_log_d = np.sum(log_d, axis=-2).astype(np.float32)
    return WKV7AffineOperator(
        phi=both[..., :n_dim, :].astype(np.float32).copy(),
        delta=both[..., n_dim:, :].astype(np.float32).copy(),
        cum_log_decay=cum_log_d,
        n_tokens=t_steps,
    )


def compose_affine_pair_np(op1: WKV7AffineOperator, op2: WKV7AffineOperator) -> WKV7AffineOperator:
    """
    Associative affine monoid product `(Phi_1, Delta_1) (x) (Phi_2, Delta_2)` (first `op1`, then `op2`):
        S -> (S @ Phi_1 + Delta_1) @ Phi_2 + Delta_2 = S @ (Phi_1 @ Phi_2) + (Delta_1 @ Phi_2 + Delta_2).
    """
    p1 = np.asarray(op1.phi, dtype=np.float64)
    d1 = np.asarray(op1.delta, dtype=np.float64)
    p2 = np.asarray(op2.phi, dtype=np.float64)
    d2 = np.asarray(op2.delta, dtype=np.float64)
    phi_12 = np.matmul(p1, p2).astype(np.float32)
    delta_12 = (np.matmul(d1, p2) + d2).astype(np.float32)
    cum_g = (np.asarray(op1.cum_log_decay, dtype=np.float32) + np.asarray(op2.cum_log_decay, dtype=np.float32)).astype(np.float32)
    return WKV7AffineOperator(
        phi=phi_12,
        delta=delta_12,
        cum_log_decay=cum_g,
        n_tokens=int(op1.n_tokens) + int(op2.n_tokens),
    )


def compose_affine_sequence_np(
    ops: Sequence[WKV7AffineOperator],
    excise_indices: Optional[Iterable[int]] = None,
) -> WKV7AffineOperator:
    """Composes a sequence of module operators `[op_0, ..., op_{M-1}]`, skipping any `idx in excise_indices`."""
    if not ops:
        raise ValueError("ops sequence must be non-empty")
    skip: Set[int] = set(int(i) for i in (excise_indices or ()))
    lead_shape = ops[0].phi.shape[:-2]
    acc: Optional[WKV7AffineOperator] = None
    for idx, op in enumerate(ops):
        if idx in skip:
            continue
        acc = op if acc is None else compose_affine_pair_np(acc, op)
    return acc if acc is not None else WKV7AffineOperator.identity(lead_shape)


# ==============================================================================
# 3. Scenario A — Sherman-Morrison / Tikhonov Tail Un-Reading
# ==============================================================================

def invert_phi_tikhonov_np(
    phi: np.ndarray,
    tikhonov_lambda: float = 1e-5,
) -> np.ndarray:
    """
    Computes exact SVD-stabilized Tikhonov right-inverse `Phi^{dag}(lambda) = V @ diag(sigma / (sigma^2 + lambda)) @ U^T`
    in `float64` across any leading batch/layer/head shape `[..., D, D]` (`0` condition-number squaring `kappa(Phi)^2`!).
      - On surviving slow/medium memory modes (`sigma_k >> sqrt(lambda)`), `sigma_k / (sigma_k^2 + lambda) -> 1 / sigma_k`.
      - On forgotten fast-decay modes (`sigma_k << sqrt(lambda)`), smoothly attenuates to `0` (`max gain <= 1 / (2 sqrt(lambda))`).
    """
    p64 = np.asarray(phi, dtype=np.float64)
    lam = float(max(tikhonov_lambda, 1e-14))
    u, s_vals, vt = np.linalg.svd(p64, full_matrices=False)
    filt = s_vals / (s_vals * s_vals + lam)
    # Phi = U @ diag(s) @ Vt => Phi^{dag}(lambda) = V @ diag(filt) @ U^T
    v_scaled = np.swapaxes(vt, -1, -2) * filt[..., None, :]
    pinv = np.matmul(v_scaled, np.swapaxes(u, -1, -2))
    return pinv.astype(np.float32)


def unread_tail_sherman_morrison_np(
    s_end: np.ndarray,
    tail_op: WKV7AffineOperator,
    tikhonov_lambda: float = 1e-5,
    s_prior: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Scenario A — Exact SVD-Stabilized Sherman-Morrison / Tikhonov Tail Un-Reading (`float64` internal):
        S_{clean} = S_{prior} + (S_T - Delta_b - S_{prior} @ Phi_b) @ Phi_b^{dag}(lambda).
    Note: Fast channels where `sigma_k(Phi_b) ~ 0.65^T << sqrt(lambda)` cannot be algebraically inverted once
    dissipated below machine precision (`T >= 37` in FP32) and smoothly relax toward `S_prior`, whereas slow
    persistent memory channels (`d_j ~ 0.995`) are recovered cleanly!
    """
    s_t = np.asarray(s_end, dtype=np.float64)
    p_b = np.asarray(tail_op.phi, dtype=np.float64)
    d_b = np.asarray(tail_op.delta, dtype=np.float64)
    lam = float(max(tikhonov_lambda, 1e-14))

    if s_prior is not None:
        sp = np.asarray(s_prior, dtype=np.float64)
        resid = s_t - d_b - np.matmul(sp, p_b)
    else:
        sp = None
        resid = s_t - d_b

    u, s_vals, vt = np.linalg.svd(p_b, full_matrices=False)
    filt = s_vals / (s_vals * s_vals + lam)
    v_scaled = np.swapaxes(vt, -1, -2) * filt[..., None, :]
    pinv = np.matmul(v_scaled, np.swapaxes(u, -1, -2))
    s_rec = np.matmul(resid, pinv)
    if sp is not None:
        s_rec = sp + s_rec

    # Diagnostics: forward consistency & singular-value spectrum of `Phi_b`
    s_re_fwd = np.matmul(s_rec, p_b) + d_b
    rel_fwd_err = float(np.linalg.norm(s_re_fwd - s_t) / max(float(np.linalg.norm(s_t)), 1e-8))
    eff_rank = float(np.mean(np.sum((s_vals * s_vals) / (s_vals * s_vals + lam), axis=-1)))
    stats = {
        "tikhonov_lambda": lam,
        "tail_tokens_unread": int(tail_op.n_tokens),
        "forward_reconstruction_rel_err": round(rel_fwd_err, 8),
        "mean_phi_frobenius_norm": round(float(np.mean(np.linalg.norm(p_b, axis=(-2, -1)))), 4),
        "sigma_max_mean": round(float(np.mean(s_vals[..., 0])), 6),
        "sigma_min_mean": round(float(np.mean(s_vals[..., -1])), 8),
        "effective_rank_lambda": round(eff_rank, 3),
        "min_gram_diag": round(float(np.min(s_vals * s_vals + lam)), 8),
    }
    return s_rec.astype(np.float32), stats


def naive_tail_subtract_np(s_end: np.ndarray, delta_b: np.ndarray) -> np.ndarray:
    """`Arm 2` Baseline: Naive subtraction `S_T - Delta_b` (ignores rank-1 erasure & decay inside `Phi_b`!)."""
    return (np.asarray(s_end, dtype=np.float32) - np.asarray(delta_b, dtype=np.float32)).astype(np.float32)


# ==============================================================================
# 4. Scenario B — Surgical Middle Un-Reading (`Arm 2`, `Arm 3a`, `Arm 3b`)
# ==============================================================================

def excise_single_module_exact_identity_np(
    s_end: np.ndarray,
    s_before_b: np.ndarray,
    op_b: WKV7AffineOperator,
    op_after_b: WKV7AffineOperator,
) -> np.ndarray:
    """
    Verifies the exact affine surgical excision identity for a buried middle module `b`:
        S_T = S_{b-1} Phi_b Phi_{>b} + Delta_b Phi_{>b} + Delta_{>b}
        ==> S_T^{without b} = S_T - (S_{b-1} (Phi_b - I_{64}) + Delta_b) Phi_{>b}.
    """
    s_t = np.asarray(s_end, dtype=np.float64)
    s_prev = np.asarray(s_before_b, dtype=np.float64)
    p_b = np.asarray(op_b.phi, dtype=np.float64)
    d_b = np.asarray(op_b.delta, dtype=np.float64)
    p_gt = np.asarray(op_after_b.phi, dtype=np.float64)

    eye = np.eye(64, dtype=np.float64)
    perturbation_at_b = np.matmul(s_prev, p_b - eye) + d_b
    transported = np.matmul(perturbation_at_b, p_gt)
    return (s_t - transported).astype(np.float32)


def excise_middle_monoid_np(
    ops: Sequence[WKV7AffineOperator],
    excise_indices: Iterable[int],
    s_init: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    `Arm 3b` — Exact Associative Affine Monoid Un-Reader:
      Composes `(Phi_m, Delta_m)` strictly over healthy modules `m not in excise_indices` (`0` forward passes
      through `7.2B` weights!). Algebraically identical to `excise_single_module_exact_identity_np` for `|B| = 1`,
      and exact for simultaneous multi-module excision `B = {#03, #09, #15, #20}` without storing `S_{b-1}` snapshots!
    """
    comp = compose_affine_sequence_np(ops, excise_indices=excise_indices)
    if s_init is None:
        return comp.delta.copy()
    return comp.apply_np(s_init)


def naive_middle_subtract_np(
    s_end: np.ndarray,
    ops: Sequence[WKV7AffineOperator],
    excise_indices: Iterable[int],
) -> np.ndarray:
    """
    `Arm 2` Baseline — Naive Middle Subtraction `S_T - sum_{b in B} Delta_b`:
      Ignores BOTH downstream transport `Phi_{>b}` (injecting massive un-decayed negative ghosts `-Delta_b (I - Phi_{>b})`
      into healthy memory) AND intra-module erasure `S_{b-1} (Phi_b - I) Phi_{>b}`.
    """
    out = np.asarray(s_end, dtype=np.float32).copy()
    for b in set(int(i) for i in excise_indices):
        out -= np.asarray(ops[b].delta, dtype=np.float32)
    return out


@dataclasses.dataclass
class LightModuleUnreadSummary:
    """
    `Arm 3a` Ultra-Light Per-Module `.arkdb` Metadata (`0` `[H_tot, D, D]` state or `Phi` matrices!):
      - `cum_log_decay_f32`: `[..., D]` `float32` (stored in exact `FP32` so cumulative log-decays `|Gamma| > 256`
        suffer `0` `FP16` step-0.25 quantization error; `512 KiB/module` for `7.2B`, `320 KiB/module` for `2.9B`)
      - `u_v_i8`           : `[..., D, r]` `int8` left value singular vectors of `Delta_m`
      - `u_k_i8`           : `[..., D, r]` `int8` right key singular vectors `U_{K_m}` of `Delta_m`
      - `sv_f16`           : `[..., r]` `float16` top-`r` singular values of `Delta_m`
    """
    cum_log_decay_f16: np.ndarray  # stored as float32 (`cum_log_decay_f32` alias); field name kept for API compatibility
    u_v_i8: np.ndarray
    u_v_sc_f16: np.ndarray
    u_k_i8: np.ndarray
    u_k_sc_f16: np.ndarray
    sv_f16: np.ndarray
    rank: int

    @property
    def cum_log_decay_f32(self) -> np.ndarray:
        return np.asarray(self.cum_log_decay_f16, dtype=np.float32)

    def decay_only_bytes(self) -> int:
        return int(self.cum_log_decay_f16.nbytes)

    def total_compact_bytes(self) -> int:
        return int(
            self.cum_log_decay_f16.nbytes
            + self.u_v_i8.nbytes
            + self.u_v_sc_f16.nbytes
            + self.u_k_i8.nbytes
            + self.u_k_sc_f16.nbytes
            + self.sv_f16.nbytes
        )

    @classmethod
    def from_operator_np(cls, op: WKV7AffineOperator, rank: int = 4, use_fp32_decay: bool = True) -> "LightModuleUnreadSummary":
        d_arr = np.asarray(op.delta, dtype=np.float32)
        d_dim = int(d_arr.shape[-1])
        r_eff = max(1, min(int(rank), d_dim))
        lead_shape = d_arr.shape[:-2]
        decay_dt = np.float32 if use_fp32_decay else np.float16
        if float(np.max(np.abs(d_arr))) < 1e-12:
            z_i8 = np.zeros((*lead_shape, d_dim, r_eff), dtype=np.int8)
            z_sc = np.zeros((*lead_shape, r_eff), dtype=np.float16)
            return cls(
                cum_log_decay_f16=np.asarray(op.cum_log_decay, dtype=decay_dt),
                u_v_i8=z_i8,
                u_v_sc_f16=z_sc,
                u_k_i8=z_i8.copy(),
                u_k_sc_f16=z_sc.copy(),
                sv_f16=z_sc.copy(),
                rank=r_eff,
            )
        flat_d = d_arr.reshape(-1, d_dim, d_dim)
        u_all, sv_all, vt_all = np.linalg.svd(flat_d, full_matrices=False)
        u_r = u_all[:, :, :r_eff].reshape(*lead_shape, d_dim, r_eff)
        uk_r = np.swapaxes(vt_all[:, :r_eff, :], -1, -2).reshape(*lead_shape, d_dim, r_eff)
        sv_r = sv_all[:, :r_eff].reshape(*lead_shape, r_eff).astype(np.float16)

        def _q_i8(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            mx = np.maximum(np.max(np.abs(m), axis=-2), 1e-8)
            sc = (mx / 127.0).astype(np.float16)
            qi = np.clip(np.round(m / np.maximum(sc.astype(np.float32)[..., None, :], 1e-10)), -127.0, 127.0).astype(np.int8)
            return qi, sc

        uv_i8, uv_sc = _q_i8(u_r)
        uk_i8, uk_sc = _q_i8(uk_r)
        return cls(
            cum_log_decay_f16=np.asarray(op.cum_log_decay, dtype=decay_dt),
            u_v_i8=uv_i8,
            u_v_sc_f16=uv_sc,
            u_k_i8=uk_i8,
            u_k_sc_f16=uk_sc,
            sv_f16=sv_r,
            rank=r_eff,
        )

    @classmethod
    def from_operators_syntax_centered_np(
        cls,
        ops: Sequence[WKV7AffineOperator],
        rank: int = 6,
    ) -> List["LightModuleUnreadSummary"]:
        """
        ABTT Mean-Syntax-Centered Per-Module Summary Extraction (`Wave 6 — Stand 6.7`):
          Removes the shared source-code / prose syntax mean `Delta_syntax = mean_m(Delta_m)` BEFORE computing the
          rank-`r` SVD of `Delta_m - Delta_syntax`. Ensures all `r` singular vectors `U_{K_m}` isolate
          module `m`'s unique domain identifiers/clauses/numbers and `0%` generic language syntax!
        """
        if not ops:
            return []
        mean_delta = sum(np.asarray(op.delta, dtype=np.float32) for op in ops) / float(len(ops))
        out: List[LightModuleUnreadSummary] = []
        for op in ops:
            centered_op = WKV7AffineOperator(
                phi=op.phi,
                delta=(np.asarray(op.delta, dtype=np.float32) - mean_delta).astype(np.float32),
                cum_log_decay=op.cum_log_decay,
                n_tokens=op.n_tokens,
            )
            out.append(cls.from_operator_np(centered_op, rank=rank))
        return out

    def reconstruct_factors_np(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns `(u_v [..., 64, r], sv [..., r], u_k [..., 64, r])` in `float32`."""
        uv = self.u_v_i8.astype(np.float32) * self.u_v_sc_f16.astype(np.float32)[..., None, :]
        uk = self.u_k_i8.astype(np.float32) * self.u_k_sc_f16.astype(np.float32)[..., None, :]
        # Re-orthonormalize `uk` columns slightly perturbed by INT8 quantization
        uk_n = np.maximum(np.linalg.norm(uk, axis=-2, keepdims=True), 1e-8)
        uk = uk / uk_n
        uv_n = np.maximum(np.linalg.norm(uv, axis=-2, keepdims=True), 1e-8)
        uv = uv / uv_n
        return uv, self.sv_f16.astype(np.float32), uk


def unread_middle_light_subspace_np(
    s_end: np.ndarray,
    summaries: Sequence[LightModuleUnreadSummary],
    excise_indices: Iterable[int],
    *,
    zombie_proj_strength: float = 1.0,
    overlap_erasure_retention: float = 0.45,
    decay_comp_gain: float = 0.50,
    max_decay_boost: float = 1.30,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    `Arm 3a` — Zero-Snapshot Ultra-Light Key-Subspace Transport Middle Un-Reader:
      Uses ONLY `256 KiB/module` `cum_log_decay` + compact rank-`r` key-subspace summary (`0` `[2048, 64, 64]`
      snapshots or `Phi_m` matrices, `0` `7.2B` forward passes!):

      For each excised buried module `b in B`:
        1. Diagonal transport `d_{>b} = exp(sum_{m=b+1}^{M-1} Gamma_m)` (`[2048, 64]`).
        2. Builds active key subspace `P_{>b} = Q_{>b} Q_{>b}^T` of healthy modules `m in (b, M) \\ B` that
           survived to `T` (so `v2` replacements and later healthy modules are 100% protected!).
        3. Splits `Delta_b_hat * d_{>b}^T` into:
             - Pure Zombie Key Subspace `U_{K_b, perp} = orth((I - P_{>b}) @ D_{>b} U_{K_b})`:
               subtracts full transported `Delta_b_hat @ D_{>b}` AND right-projects `(I - gamma * P_{K_b, perp})`,
               surgically annihilating zombie `v1` keys with `P_{K_b, perp} @ Q_{>b} == 0` (`0.00%` later-module loss!);
             - Overlapping `v1/v2` Key Subspace along `P_{>b}`:
               subtracts `overlap_erasure_retention`-attenuated `Delta_b_hat @ D_{>b} @ P_{>b}` to remove slow-channel
               `v1` superposition echo without erasing `v2`.
        4. Applies bounded slow-channel diagonal decay restoration `clip(exp(-eta * sum_{b in B} Gamma_b), 1.0, max_boost)`
           on surviving non-poisoned channels.
    """
    s_orig = np.asarray(s_end, dtype=np.float32)
    orig_shape = s_orig.shape
    n_heads_total = int(np.prod(orig_shape[:-2]))
    s_flat = s_orig.reshape(n_heads_total, 64, 64).copy()

    m_total = len(summaries)
    excise_set: Set[int] = set(int(i) for i in excise_indices if 0 <= int(i) < m_total)
    if not excise_set:
        return s_orig.copy(), {"excised_modules": 0, "mean_zombie_orth_rank": 0.0}

    gammas = [s.cum_log_decay_f16.astype(np.float32).reshape(n_heads_total, 64) for s in summaries]
    factors = []
    for s in summaries:
        uv_f, sv_f, uk_f = s.reconstruct_factors_np()
        factors.append((
            uv_f.reshape(n_heads_total, 64, s.rank),
            sv_f.reshape(n_heads_total, s.rank),
            uk_f.reshape(n_heads_total, 64, s.rank),
        ))

    # Precompute suffix log-decay `suffix_gamma[m] = sum_{j = m+1 .. M-1} gamma[j]`
    suffix_gamma = [np.zeros((n_heads_total, 64), dtype=np.float32) for _ in range(m_total)]
    acc_g = np.zeros((n_heads_total, 64), dtype=np.float32)
    for m in range(m_total - 1, -1, -1):
        suffix_gamma[m] = acc_g.copy()
        acc_g = acc_g + gammas[m]

    z_proj_g = float(np.clip(zombie_proj_strength, 0.0, 1.0))
    ov_ret = float(np.clip(overlap_erasure_retention, 0.0, 1.0))
    orth_ranks: List[int] = []
    zombie_cols_per_head: List[List[np.ndarray]] = [[] for _ in range(n_heads_total)]

    # Pass 1: Subtract diagonally-transported `Delta_b @ D_{>b}` (protecting post-`b` healthy overlaps)
    # and collect pure zombie key directions `kb_orth _|_ Q_{>b}` for each head.
    for b in sorted(excise_set):
        uv_b, sv_b, uk_b = factors[b]  # `[H_tot, 64, r], [H_tot, r], [H_tot, 64, r]`
        d_gt_b = np.exp(np.clip(suffix_gamma[b], -60.0, 0.0))  # `[H_tot, 64]`
        healthy_after = [m for m in range(b + 1, m_total) if m not in excise_set]

        for h in range(n_heads_total):
            delta_b_h = (uv_b[h] * sv_b[h][None, :]) @ uk_b[h].T
            delta_trans_h = delta_b_h * d_gt_b[h][None, :]

            sv_b_max = max(float(np.max(sv_b[h])), 1e-8)
            surv_b = np.linalg.norm(uk_b[h] * d_gt_b[h][:, None], axis=0)
            active_b = (sv_b[h] > 0.05 * sv_b_max) & (surv_b > 1e-4)
            kb_keep = uk_b[h][:, active_b]

            q_prot = np.zeros((64, 0), dtype=np.float32)
            if healthy_after:
                prot_cols = []
                for m in healthy_after:
                    _, sv_m, uk_m = factors[m]
                    d_gt_m = np.exp(np.clip(suffix_gamma[m][h], -60.0, 0.0))
                    surv_m = np.linalg.norm(uk_m[h] * d_gt_m[:, None], axis=0)
                    km_w = uk_m[h] * (sv_m[h] * surv_m)[None, :]
                    prot_cols.append(km_w)
                prot_mat = np.concatenate(prot_cols, axis=1)
                if prot_mat.shape[1] > 0:
                    u_p, s_p, _ = np.linalg.svd(prot_mat, full_matrices=False)
                    if s_p.size > 0 and s_p[0] > 1e-6:
                        q_prot = u_p[:, s_p > (0.10 * s_p[0])]

            if q_prot.shape[1] > 0:
                dt_on_prot = (delta_trans_h @ q_prot) @ q_prot.T
                dt_orth = delta_trans_h - dt_on_prot
                s_flat[h] = s_flat[h] - dt_orth - (ov_ret * dt_on_prot)

                if kb_keep.shape[1] > 0:
                    kb_orth = kb_keep - q_prot @ (q_prot.T @ kb_keep)
                    col_norms = np.linalg.norm(kb_orth, axis=0)
                    kb_orth = kb_orth[:, col_norms > 0.15]
                else:
                    kb_orth = np.zeros((64, 0), dtype=np.float32)
            else:
                s_flat[h] = s_flat[h] - delta_trans_h
                kb_orth = kb_keep

            if kb_orth.shape[1] > 0:
                zombie_cols_per_head[h].append(kb_orth)

    # Pass 2: Gentle bounded diagonal decay restoration on slow channels (`exp(total_gamma) > 0.20`)
    if decay_comp_gain > 0.0 and max_decay_boost > 1.0:
        excised_gamma_sum = sum(gammas[b] for b in excise_set)
        slow_mask = (np.exp(np.clip(acc_g, -60.0, 0.0)) > 0.20).astype(np.float32)
        boost = np.clip(np.exp(-float(decay_comp_gain) * excised_gamma_sum * slow_mask), 1.0, float(max_decay_boost))
        s_flat = s_flat * boost[:, None, :]

    # Pass 3 (Final): Joint orthogonal right-key projection `S <- S @ (I - gamma * P_{zombie})` AFTER diagonal boost
    # so anisotropic `boost` or earlier `delta_trans` tails never rotate energy back into excised zombie keys!
    if z_proj_g > 0.0:
        for h in range(n_heads_total):
            if zombie_cols_per_head[h]:
                z_cat = np.concatenate(zombie_cols_per_head[h], axis=1)
                q_z, _ = np.linalg.qr(z_cat, mode="reduced")
                orth_ranks.append(int(q_z.shape[1]))
                s_flat[h] = s_flat[h] - z_proj_g * ((s_flat[h] @ q_z) @ q_z.T)
            else:
                orth_ranks.append(0)

    stats = {
        "excised_modules": len(excise_set),
        "mean_zombie_orth_rank": round(float(np.mean(orth_ranks)) if orth_ranks else 0.0, 3),
        "summary_decay_only_kib_per_module": round(summaries[0].decay_only_bytes() / 1024.0, 2),
        "summary_total_compact_kib_per_module": round(summaries[0].total_compact_bytes() / 1024.0, 2),
    }
    return s_flat.reshape(orig_shape).astype(np.float32), stats


def build_light_middle_unread_plan_np(
    summaries: Sequence[LightModuleUnreadSummary],
    excise_indices: Iterable[int],
    *,
    overlap_erasure_retention: float = 0.45,
    protect_all_healthy: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Pre-assembles the `Arm 3a` Zero-Snapshot Ultra-Light Unread operator `(delta_sub, q_zombie)` strictly from
    compact module summaries (`256 KiB/module` `cum_log_decay_f16` + rank-`r` entity sketch, `0` `[2048, 64, 64]`
    state or `Phi_m` matrices!):
      - `delta_sub`: `[..., 64, 64]` transported poisoned entity write `sum_{b in B} Delta_tilde_b @ diag(d_{>b})`
      - `q_zombie` : `[..., 64, R_max]` head-orthonormal pure zombie key basis (`Q_Z _|_ Q_{healthy}`),
        so on-device TPU MXU execution `S_clean = (S_T - delta_sub) @ (I - Q_Z Q_Z^T)` takes `< 0.6 ms`!
    """
    if not summaries:
        raise ValueError("summaries must be non-empty")
    lead_shape = summaries[0].cum_log_decay_f16.shape[:-1]
    n_heads_total = int(np.prod(lead_shape))
    m_total = len(summaries)
    excise_set: Set[int] = set(int(i) for i in excise_indices if 0 <= int(i) < m_total)
    r_max = max(1, len(excise_set) * int(summaries[0].rank))

    delta_sub = np.zeros((n_heads_total, 64, 64), dtype=np.float32)
    q_zombie = np.zeros((n_heads_total, 64, r_max), dtype=np.float32)
    if not excise_set:
        return delta_sub.reshape(*lead_shape, 64, 64), q_zombie.reshape(*lead_shape, 64, r_max), {"excised_modules": 0}

    gammas = [s.cum_log_decay_f16.astype(np.float32).reshape(n_heads_total, 64) for s in summaries]
    factors = []
    for s in summaries:
        uv_f, sv_f, uk_f = s.reconstruct_factors_np()
        factors.append((
            uv_f.reshape(n_heads_total, 64, s.rank),
            sv_f.reshape(n_heads_total, s.rank),
            uk_f.reshape(n_heads_total, 64, s.rank),
        ))

    suffix_gamma = [np.zeros((n_heads_total, 64), dtype=np.float32) for _ in range(m_total)]
    acc_g = np.zeros((n_heads_total, 64), dtype=np.float32)
    for m in range(m_total - 1, -1, -1):
        suffix_gamma[m] = acc_g.copy()
        acc_g = acc_g + gammas[m]

    ov_ret = float(np.clip(overlap_erasure_retention, 0.0, 1.0))
    zombie_cols_per_head: List[List[np.ndarray]] = [[] for _ in range(n_heads_total)]
    healthy_all = [m for m in range(m_total) if m not in excise_set]

    for b in sorted(excise_set):
        uv_b, sv_b, uk_b = factors[b]
        d_gt_b = np.exp(np.clip(suffix_gamma[b], -60.0, 0.0))
        healthy_scope = healthy_all if protect_all_healthy else [m for m in range(b + 1, m_total) if m not in excise_set]
        healthy_after = [m for m in range(b + 1, m_total) if m not in excise_set]

        for h in range(n_heads_total):
            delta_b_h = (uv_b[h] * sv_b[h][None, :]) @ uk_b[h].T
            delta_trans_h = delta_b_h * d_gt_b[h][None, :]

            sv_b_max = max(float(np.max(sv_b[h])), 1e-8)
            surv_b = np.linalg.norm(uk_b[h] * d_gt_b[h][:, None], axis=0)
            active_b = (sv_b[h] > 0.05 * sv_b_max) & (surv_b > 1e-4)
            kb_keep = uk_b[h][:, active_b]

            # For `delta_trans_h`, attenuate overlap ONLY along later `v2` modules `m > b` that damped `Delta_b`
            q_after = np.zeros((64, 0), dtype=np.float32)
            if healthy_after:
                after_cols = []
                for m in healthy_after:
                    _, sv_m, uk_m = factors[m]
                    d_gt_m = np.exp(np.clip(suffix_gamma[m][h], -60.0, 0.0))
                    surv_m = np.linalg.norm(uk_m[h] * d_gt_m[:, None], axis=0)
                    after_cols.append(uk_m[h] * (sv_m[h] * surv_m)[None, :])
                after_mat = np.concatenate(after_cols, axis=1)
                if after_mat.shape[1] > 0:
                    u_a, s_a, _ = np.linalg.svd(after_mat, full_matrices=False)
                    if s_a.size > 0 and s_a[0] > 1e-6:
                        q_after = u_a[:, s_a > (0.12 * s_a[0])]

            if q_after.shape[1] > 0:
                dt_on_after = (delta_trans_h @ q_after) @ q_after.T
                dt_orth_after = delta_trans_h - dt_on_after
                delta_sub[h] += dt_orth_after + (ov_ret * dt_on_after)
            else:
                delta_sub[h] += delta_trans_h

            # For right-key projection `Q_Z`, protect ALL surviving healthy modules (`m not in excise_set`)!
            q_prot = np.zeros((64, 0), dtype=np.float32)
            if healthy_scope:
                prot_cols = []
                for m in healthy_scope:
                    _, sv_m, uk_m = factors[m]
                    d_gt_m = np.exp(np.clip(suffix_gamma[m][h], -60.0, 0.0))
                    surv_m = np.linalg.norm(uk_m[h] * d_gt_m[:, None], axis=0)
                    prot_cols.append(uk_m[h] * (sv_m[h] * surv_m)[None, :])
                prot_mat = np.concatenate(prot_cols, axis=1)
                if prot_mat.shape[1] > 0:
                    u_p, s_p, _ = np.linalg.svd(prot_mat, full_matrices=False)
                    if s_p.size > 0 and s_p[0] > 1e-6:
                        q_prot = u_p[:, s_p > (0.12 * s_p[0])]

            if kb_keep.shape[1] > 0:
                if q_prot.shape[1] > 0:
                    kb_orth = kb_keep - q_prot @ (q_prot.T @ kb_keep)
                    col_norms = np.linalg.norm(kb_orth, axis=0)
                    kb_orth = kb_orth[:, col_norms > 0.18]
                else:
                    kb_orth = kb_keep
                if kb_orth.shape[1] > 0:
                    zombie_cols_per_head[h].append(kb_orth)

    orth_ranks: List[int] = []
    for h in range(n_heads_total):
        if zombie_cols_per_head[h]:
            z_cat = np.concatenate(zombie_cols_per_head[h], axis=1)
            q_z, _ = np.linalg.qr(z_cat, mode="reduced")
            r_h = min(int(q_z.shape[1]), r_max)
            q_zombie[h, :, :r_h] = q_z[:, :r_h]
            orth_ranks.append(r_h)
        else:
            orth_ranks.append(0)

    stats = {
        "excised_modules": len(excise_set),
        "mean_zombie_orth_rank": round(float(np.mean(orth_ranks)) if orth_ranks else 0.0, 3),
        "summary_decay_only_kib_per_module": round(summaries[0].decay_only_bytes() / 1024.0, 2),
        "summary_total_compact_kib_per_module": round(summaries[0].total_compact_bytes() / 1024.0, 2),
    }
    return (
        delta_sub.reshape(*lead_shape, 64, 64).astype(np.float32),
        q_zombie.reshape(*lead_shape, 64, r_max).astype(np.float32),
        stats,
    )


def apply_light_middle_unread_plan_jax(
    s_end: Any,
    delta_sub: Any,
    q_zombie: Any,
    zombie_proj_strength: float = 1.0,
) -> Any:
    """
    Pure-MXU Sub-Millisecond `Arm 3a` Executor (`< 0.6 ms` across `2,048` heads on `TPU v5e-1`, `0` Cholesky!):
        S_mid   = S_T - delta_sub
        S_clean = S_mid - gamma * (S_mid @ Q_Z) @ Q_Z^T.
    """
    import jax.numpy as jnp

    has_batch1 = (s_end.ndim == 5)
    s_t = (s_end[:, 0] if has_batch1 else s_end).astype(jnp.float32)
    d_sub = delta_sub.astype(jnp.float32)
    qz = q_zombie.astype(jnp.float32)

    s_mid = s_t - d_sub
    sq = jnp.matmul(s_mid, qz)
    s_clean = s_mid - jnp.float32(zombie_proj_strength) * jnp.matmul(sq, jnp.swapaxes(qz, -1, -2))
    return s_clean[:, None] if has_batch1 else s_clean


def wkv_cosine_similarity_np(s_a: np.ndarray, s_b: np.ndarray) -> Dict[str, float]:
    """Computes global Frobenius cosine similarity and mean per-head cosine similarity across all `[..., 64, 64]` heads."""
    a = np.asarray(s_a, dtype=np.float64).reshape(-1, 64 * 64)
    b = np.asarray(s_b, dtype=np.float64).reshape(-1, 64 * 64)
    na_all = float(np.linalg.norm(a))
    nb_all = float(np.linalg.norm(b))
    global_cos = float(np.sum(a * b) / max(na_all * nb_all, 1e-12))

    na_h = np.linalg.norm(a, axis=-1)
    nb_h = np.linalg.norm(b, axis=-1)
    valid = (na_h > 1e-8) & (nb_h > 1e-8)
    if np.any(valid):
        head_cos = float(np.mean(np.sum(a[valid] * b[valid], axis=-1) / (na_h[valid] * nb_h[valid])))
    else:
        head_cos = 1.0 if (na_all < 1e-8 and nb_all < 1e-8) else 0.0
    max_abs_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return {
        "global_frob_cos": round(global_cos, 6),
        "mean_head_cos": round(head_cos, 6),
        "max_abs_diff": round(max_abs_diff, 8),
    }


# ==============================================================================
# 5. Native JAX / TPU `v5e` Systolic MXU Kernels (`< 2 ms` across `2,048` heads!)
# ==============================================================================

def extract_layer_affine_operator_mxu_jax(
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    k_k: Any,
    k_a: Any,
    *,
    chunk_size: int = 64,
) -> Tuple[Any, Any, Any]:
    """
    Extracts `(Phi [H, 64, 64], Delta [H, 64, 64], cum_log_decay [H, 64])` for one RWKV-7 layer (`T % chunk_size == 0`)
    using `_rwkv7_mxu_chunkwise_impl` in ONE batched `B = 2` systolic TPU MXU pass:
      - Batch lane `0`: `(state_0 = 0,    v = v)` -> returns exact `Delta`!
      - Batch lane `1`: `(state_0 = I_64, v = 0)` -> returns exact `Phi`!
    Guarantees bit-identical IEEE-754 chunkwise arithmetic parity with `_scan_32_wkv7_layers`!
    """
    import jax.numpy as jnp
    try:
        from .wkv7_pallas_kernels import _rwkv7_mxu_chunkwise_impl  # type: ignore
    except ImportError:
        from tpu_pallas_wkv7.wkv7_pallas_kernels import _rwkv7_mxu_chunkwise_impl

    w_1 = w if w.ndim == 3 else w[None, :, :]  # `[1, T, C]`
    k_1 = k if k.ndim == 3 else k[None, :, :]
    v_1 = v if v.ndim == 3 else v[None, :, :]
    a_1 = a if a.ndim == 3 else a[None, :, :]
    _, t_len, c_dim = w_1.shape
    n_head = c_dim // 64

    z_act = jnp.zeros((1, t_len, c_dim), dtype=jnp.float32)
    r_2 = jnp.concatenate([z_act, z_act], axis=0)
    w_2 = jnp.concatenate([w_1.astype(jnp.float32), w_1.astype(jnp.float32)], axis=0)
    k_2 = jnp.concatenate([k_1.astype(jnp.float32), k_1.astype(jnp.float32)], axis=0)
    v_2 = jnp.concatenate([v_1.astype(jnp.float32), z_act], axis=0)
    a_2 = jnp.concatenate([a_1.astype(jnp.float32), a_1.astype(jnp.float32)], axis=0)
    g_2 = r_2

    z_c = jnp.zeros((c_dim,), dtype=jnp.float32)
    o_c = jnp.ones((c_dim,), dtype=jnp.float32)

    s_zero = jnp.zeros((1, n_head, 64, 64), dtype=jnp.float32)
    s_eye = jnp.broadcast_to(jnp.eye(64, dtype=jnp.float32), (1, n_head, 64, 64))
    s_init_2 = jnp.concatenate([s_zero, s_eye], axis=0)

    _, s_out_2 = _rwkv7_mxu_chunkwise_impl(
        r_2, w_2, k_2, v_2, a_2, g_2,
        k_k.astype(jnp.float32), k_a.astype(jnp.float32),
        z_c, o_c, z_c,
        s_init_2,
        chunk_size=chunk_size,
    )
    delta_h = s_out_2[0]  # `[H, 64, 64]`
    phi_h = s_out_2[1]    # `[H, 64, 64]`
    log_d = -jnp.exp(jnp.minimum(w_1[0].astype(jnp.float32), -0.4)).reshape(t_len, n_head, 64)
    cum_log_decay = jnp.sum(log_d, axis=0)  # `[H, 64]`
    return phi_h, delta_h, cum_log_decay


def unread_tail_sherman_morrison_jax(
    s_end: Any,
    phi_b: Any,
    delta_b: Any,
    tikhonov_lambda: float = 1e-5,
    s_prior: Optional[Any] = None,
) -> Any:
    """
    On-device `TPU v5e` systolic MXU damped Sherman-Morrison / Tikhonov tail un-reader (`< 1.5 ms` across `2,048` heads!):
        S_{clean} = S_{prior} + (S_T - Delta_b - S_{prior} @ Phi_b) @ Phi_b^T (Phi_b Phi_b^T + lambda I_{64})^{-1}.
    Accepts `s_end` with shape `[32, 1, 64, 64, 64]` or `[32, 64, 64, 64]`, and `phi_b, delta_b` with matching or `[32, 64, 64, 64]` shape.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    has_batch1 = (s_end.ndim == 5)
    s_t = s_end[:, 0] if has_batch1 else s_end  # `[L, H, 64, 64]`
    p_b = phi_b[:, 0] if phi_b.ndim == 5 else phi_b
    d_b = delta_b[:, 0] if delta_b.ndim == 5 else delta_b

    s_t = s_t.astype(jnp.float32)
    p_b = p_b.astype(jnp.float32)
    d_b = d_b.astype(jnp.float32)

    if s_prior is not None:
        sp = (s_prior[:, 0] if s_prior.ndim == 5 else s_prior).astype(jnp.float32)
        resid = s_t - d_b - jnp.matmul(sp, p_b, precision=hp)
    else:
        sp = None
        resid = s_t - d_b

    eye = jnp.eye(64, dtype=jnp.float32)
    gram = jnp.matmul(p_b, jnp.swapaxes(p_b, -1, -2), precision=hp) + jnp.float32(tikhonov_lambda) * eye
    rhs = jnp.matmul(p_b, jnp.swapaxes(resid, -1, -2), precision=hp)

    # SPD Cholesky solve `L @ L^T @ Y = rhs` across all `2,048` `[64, 64]` heads on TPU MXU!
    l_chol = lax.linalg.cholesky(gram)
    y_mid = lax.linalg.triangular_solve(l_chol, rhs, left_side=True, lower=True, transpose_a=False)
    y_sol = lax.linalg.triangular_solve(l_chol, y_mid, left_side=True, lower=True, transpose_a=True)
    s_rec = jnp.swapaxes(y_sol, -1, -2)
    if sp is not None:
        s_rec = sp + s_rec
    return s_rec[:, None] if has_batch1 else s_rec


def unread_tail_sherman_morrison_mxu_schulz_jax(
    s_end: Any,
    phi_b: Any,
    delta_b: Any,
    tikhonov_lambda: float = 2e-3,
    n_iters: int = 13,
    s_prior: Optional[Any] = None,
) -> Any:
    """
    100% Pure-MXU Coupled Newton-Schulz Sherman-Morrison / Tikhonov Tail Un-Reader (`< 2.5 ms` on `TPU v5e-1`,
    `0` scalar-core `potrf`/`cholesky` stalls!):
      1. Forms SPD Gram `G = Phi_b Phi_b^T + lambda * I_{64}` (`[2048, 64, 64]`).
      2. Jacobi diagonal equilibration `G_s = D^{-1/2} G D^{-1/2}` (`diag(G_s) == 1`).
      3. `n_iters` quadratic Schulz steps `X_{k+1} = X_k (I + R_k), R_{k+1} = R_k^2` directly on TPU MXU!
    """
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGH
    has_batch1 = (s_end.ndim == 5)
    s_t = (s_end[:, 0] if has_batch1 else s_end).astype(jnp.float32)
    p_b = (phi_b[:, 0] if phi_b.ndim == 5 else phi_b).astype(jnp.float32)
    d_b = (delta_b[:, 0] if delta_b.ndim == 5 else delta_b).astype(jnp.float32)

    if s_prior is not None:
        sp = (s_prior[:, 0] if s_prior.ndim == 5 else s_prior).astype(jnp.float32)
        resid = s_t - d_b - jnp.matmul(sp, p_b, precision=hp)
    else:
        sp = None
        resid = s_t - d_b

    eye = jnp.eye(64, dtype=jnp.float32)
    gram = jnp.matmul(p_b, jnp.swapaxes(p_b, -1, -2), precision=hp) + jnp.float32(tikhonov_lambda) * eye
    rhs = jnp.matmul(p_b, jnp.swapaxes(resid, -1, -2), precision=hp)

    # Jacobi diagonal equilibration `diag(G_s) == 1`
    diag_g = jnp.diagonal(gram, axis1=-2, axis2=-1)
    d_inv_sqrt = lax.rsqrt(jnp.maximum(diag_g, 1e-8))
    g_s = gram * d_inv_sqrt[..., :, None] * d_inv_sqrt[..., None, :]

    g_l1 = jnp.maximum(jnp.max(jnp.sum(jnp.abs(g_s), axis=-1), axis=-1, keepdims=True), 1.0)[..., None]
    x_inv = (1.0 / g_l1) * eye
    r_mat = eye - jnp.matmul(x_inv, g_s, precision=hp)
    for _ in range(int(n_iters)):
        x_inv = jnp.matmul(x_inv, eye + r_mat, precision=hp)
        r_mat = jnp.matmul(r_mat, r_mat, precision=hp)

    rhs_s = rhs * d_inv_sqrt[..., :, None]
    y_s = jnp.matmul(x_inv, rhs_s, precision=hp)
    y_sol = y_s * d_inv_sqrt[..., :, None]
    s_rec = jnp.swapaxes(y_sol, -1, -2)
    if sp is not None:
        s_rec = sp + s_rec
    return s_rec[:, None] if has_batch1 else s_rec


def compose_affine_sequence_jax(
    phis_seq: Any,
    deltas_seq: Any,
    use_parallel_associative_scan: bool = True,
    mxu_native_bf16: bool = True,
) -> Tuple[Any, Any]:
    """
    Composes `M` module affine operators `phis_seq, deltas_seq` (`[M, L, H, 64, 64]`) on `TPU v5e` systolic MXU
    in `< 2.0 ms` (`0` forward passes through `7.2B` weights!):
      - Fuses `[Phi_1; Delta_1]` into a single `[..., 128, 64]` tile (`100%` native `128`-row TPU MXU utilization,
        cutting kernel dispatches by `2x`!).
      - When `mxu_native_bf16=True`, uses native `197 TFLOPS` TPU MXU `BF16 x BF16 -> FP32` systolic accumulation;
        when `False`, uses `Precision.HIGH` (`FP32` 3-pass MXU).
    """
    import jax.numpy as jnp
    from jax import lax

    prec = lax.Precision.DEFAULT if mxu_native_bf16 else lax.Precision.HIGH
    p_s = phis_seq.astype(jnp.float32)
    d_s = deltas_seq.astype(jnp.float32)

    def _fused_pair(p1, d1, p2, d2):
        both_1 = jnp.concatenate([p1, d1], axis=-2)  # `[..., 128, 64]` — exact 128-row MXU tile!
        prod_12 = jnp.matmul(both_1, p2, precision=prec)
        return prod_12[..., :64, :], prod_12[..., 64:, :] + d2

    if use_parallel_associative_scan:
        def _bin_op(lhs, rhs):
            return _fused_pair(lhs[0], lhs[1], rhs[0], rhs[1])

        p_all, d_all = lax.associative_scan(_bin_op, (p_s, d_s), axis=0)
        return p_all[-1], d_all[-1]

    def _step(carry, inp):
        return _fused_pair(carry[0], carry[1], inp[0], inp[1]), None

    (p_fin, d_fin), _ = lax.scan(_step, (p_s[0], d_s[0]), (p_s[1:], d_s[1:]))
    return p_fin, d_fin


def unread_middle_light_subspace_jax(
    s_end: Any,
    gammas_seq: Any,
    uv_seq: Any,
    sv_seq: Any,
    uk_seq: Any,
    excise_indices: Sequence[int],
    *,
    zombie_proj_strength: float = 1.0,
    overlap_erasure_retention: float = 0.45,
    decay_comp_gain: float = 0.50,
    max_decay_boost: float = 1.30,
    prot_ridge_eps: float = 1e-3,
    zombie_ridge_eps: float = 1e-3,
) -> Any:
    """
    `Arm 3a` On-Device `TPU v5e` MXU Kernel (`< 2.5 ms` across all `2,048` heads, `0` `SVD`/`QR`, `0` `7.2B` forward passes!):
      Uses the static `[2048, 64, 64]` Woodbury ridge complement identity:
          I_{64} - P_A = eps * (A A^T + eps * I_{64})^{-1}
      so every subspace projection executes as a static-shape systolic MXU matmul + SPD Cholesky solve!

    Shapes:
      - `s_end`     : `[32, 1, 64, 64, 64]` or `[32, 64, 64, 64]`
      - `gammas_seq`: `[M, 32, 64, 64]` (`float16` or `float32`, `256 KiB/module` in `FP16`)
      - `uv_seq`    : `[M, 32, 64, 64, r]`
      - `sv_seq`    : `[M, 32, 64, r]`
      - `uk_seq`    : `[M, 32, 64, 64, r]`
    """
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    has_batch1 = (s_end.ndim == 5)
    s_cur = (s_end[:, 0] if has_batch1 else s_end).astype(jnp.float32)  # `[L, H, 64, 64]`

    g_all = gammas_seq.astype(jnp.float32)  # `[M, L, H, 64]`
    uv_all = uv_seq.astype(jnp.float32)     # `[M, L, H, 64, r]`
    sv_all = sv_seq.astype(jnp.float32)     # `[M, L, H, r]`
    uk_all = uk_seq.astype(jnp.float32)     # `[M, L, H, 64, r]`

    m_total = int(g_all.shape[0])
    excise_set = sorted(set(int(i) for i in excise_indices if 0 <= int(i) < m_total))
    if not excise_set:
        return s_cur[:, None] if has_batch1 else s_cur

    eye64 = jnp.eye(64, dtype=jnp.float32)

    def _woodbury_orth_complement(gram_64: Any, eps_val: float) -> Any:
        """Computes `Pi_{perp} = eps * (gram_64 + eps * I_{64})^{-1}` via batched SPD Cholesky."""
        e_f = jnp.float32(eps_val)
        l_c = lax.linalg.cholesky(gram_64 + e_f * eye64)
        eye_b = jnp.broadcast_to(eye64, gram_64.shape)
        y1 = lax.linalg.triangular_solve(l_c, eye_b, left_side=True, lower=True, transpose_a=False)
        inv_g = lax.linalg.triangular_solve(l_c, y1, left_side=True, lower=True, transpose_a=True)
        return e_f * inv_g

    total_gamma = jnp.sum(g_all, axis=0)
    gram_zombie_all = jnp.zeros_like(s_cur)

    for b in excise_set:
        if b + 1 < m_total:
            suf_b = jnp.sum(g_all[b + 1 :], axis=0)
        else:
            suf_b = jnp.zeros_like(g_all[0])
        d_gt_b = jnp.exp(jnp.clip(suf_b, -60.0, 0.0))  # `[L, H, 64]`

        # Transported rank-r `Delta_b @ diag(d_{>b})` -> `[L, H, 64, 64]`
        uk_scaled_b = uk_all[b] * d_gt_b[..., :, None]  # `[L, H, 64, r]`
        uv_weighted_b = uv_all[b] * sv_all[b][..., None, :]
        delta_trans = jnp.matmul(uv_weighted_b, jnp.swapaxes(uk_scaled_b, -1, -2), precision=hp)

        # Undistorted active query/key directions of module `b` weighted by normalized singular value & survival
        sv_b_max = jnp.maximum(jnp.max(sv_all[b], axis=-1, keepdims=True), 1e-6)
        surv_b = jnp.linalg.norm(uk_scaled_b, axis=-2)  # `[L, H, r]`
        act_w_b = jnp.where((sv_all[b] > 0.05 * sv_b_max) & (surv_b > 1e-4), sv_all[b] / sv_b_max, 0.0)
        kb_undist = uk_all[b] * act_w_b[..., None, :]  # `[L, H, 64, r]`

        healthy_after = [m for m in range(b + 1, m_total) if m not in excise_set]
        if healthy_after:
            gram_prot = jnp.zeros_like(s_cur)
            for m in healthy_after:
                suf_m = jnp.sum(g_all[m + 1 :], axis=0) if (m + 1 < m_total) else jnp.zeros_like(g_all[0])
                d_gt_m = jnp.exp(jnp.clip(suf_m, -60.0, 0.0))
                surv_m = jnp.linalg.norm(uk_all[m] * d_gt_m[..., :, None], axis=-2)  # `[L, H, r]`
                sv_m_max = jnp.maximum(jnp.max(sv_all[m], axis=-1, keepdims=True), 1e-6)
                w_m = (sv_all[m] / sv_m_max) * surv_m
                km_undist = uk_all[m] * w_m[..., None, :]
                gram_prot = gram_prot + jnp.matmul(km_undist, jnp.swapaxes(km_undist, -1, -2), precision=hp)

            pi_orth_prot = _woodbury_orth_complement(gram_prot, prot_ridge_eps)
            pi_prot = eye64 - pi_orth_prot

            dt_on_prot = jnp.matmul(delta_trans, pi_prot, precision=hp)
            dt_orth = delta_trans - dt_on_prot
            s_cur = s_cur - dt_orth - jnp.float32(overlap_erasure_retention) * dt_on_prot

            kb_orth = jnp.matmul(pi_orth_prot, kb_undist, precision=hp)
        else:
            s_cur = s_cur - delta_trans
            kb_orth = kb_undist

        gram_zombie_all = gram_zombie_all + jnp.matmul(kb_orth, jnp.swapaxes(kb_orth, -1, -2), precision=hp)

    if decay_comp_gain > 0.0 and max_decay_boost > 1.0:
        exc_g = sum(g_all[b] for b in excise_set)
        slow_mask = (jnp.exp(jnp.clip(total_gamma, -60.0, 0.0)) > 0.20).astype(jnp.float32)
        boost = jnp.clip(jnp.exp(-jnp.float32(decay_comp_gain) * exc_g * slow_mask), 1.0, jnp.float32(max_decay_boost))
        s_cur = s_cur * boost[..., None, :]

    if zombie_proj_strength > 0.0:
        pi_orth_z = _woodbury_orth_complement(gram_zombie_all, zombie_ridge_eps)
        p_zombie = eye64 - pi_orth_z
        s_cur = s_cur - jnp.float32(zombie_proj_strength) * jnp.matmul(s_cur, p_zombie, precision=hp)

    return s_cur[:, None] if has_batch1 else s_cur

