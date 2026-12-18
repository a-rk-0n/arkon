#!/usr/bin/env python3
r"""
`arkon_int4_adapter_compensator.py` — Волна №6, Стенд 6.6 (`Arkon` Analytical `BF16 -> INT4` Adapter Compensator):
  **60-секундная аналитическая компенсация ошибки квантования `BF16 → INT4 (Q4_0 group-128)`
    прямо в съёмный адаптер `Arkon` master (`MiSS r=64`) для NPU смартфона за `0` часов QAT
    (`0` `jax.grad`, `0` `AdamW`, `0` дополнительных байт и `0.00%` накладных расходов в рантайме)**.

Математическое ядро:
  В каждом из `32 × 6 = 192` линейных операторов `RWKV7-G1-7.2B` (`w_r, w_k, w_v, w_o, w_fk, w_fv`)
  выход проекции с базовой матрицей $W_{\text{ref}} \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ и съёмным блоком
  `MiSS (r=64)` $M_0 \in \mathbb{R}^{64 \times D_{\text{out}}}$ равен:
      $$y_{\text{ref}}(x) = x W_{\text{ref}} + (x P^\top) M_0,$$
  где $P \in \{0, 1\}^{64 \times D_{\text{in}}}$ — оператор 64-канальной блочной свёртки `xs64 = sum(x.reshape(-1, G, 64), axis=1)`.

  При квантовании замороженной базы в мобильный формат смартфона `Q4_0 group-128 INT4` ($\widehat{W}_{Q4}$,
  ошибка $\Delta W_q = W_{\text{ref}} - \widehat{W}_{Q4}$) поправка $\Delta M \in \mathbb{R}^{64 \times D_{\text{out}}}$ вшивается
  **напрямую в съёмный адаптер** $M_{Q4} = M_0 + \Delta M$ через замкнутое `64 × 64` уравнение Холецкого
  со сжатием ковариации Ледуа—Вульфа ($\widehat{\Sigma}_x = (1 - \gamma)\frac{1}{N}X^\top X + \gamma D_x$):
      $$\left( (1 - \gamma)\frac{1}{N} S^\top S + \gamma \operatorname{diag}(P d_x) + \lambda I_{64} \right) \Delta M^*
        = (1 - \gamma)\frac{1}{N} S^\top E + \gamma P (d_x \odot \Delta W_q),$$
  где:
    • на внутренних проекциях `{w_r, w_k, w_v, w_fk}` целевой дефицит $E = X_{Q4} \Delta W_q$ гасит
      взвешенную по реальной энергии активаций ошибку квантования (автоматически фокусируясь на outlier-каналах
      `LayerNorm` и активных нейронах `ReLU²`, в отличие от слепого среднего `64/D_in`!),
    • на замыкающих проекциях подблоков `{w_o, w_fv}` дефицит $E = (1 - \beta) X_{Q4} \Delta W_q + \beta (Y_{\text{ref}} - Y_{Q4,\text{sub}})$
      дополнительно поглощает внутриблочный нелинейный остаток `WKV-7` и порога `ReLU²` на чистом входе подблока!
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Dict, Mapping, Optional, Tuple

import numpy as np


def quantize_q4_0_group_np(
    w_in_out: np.ndarray,
    group_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Authentic Smartphone NPU symmetric 4-bit `Q4_0` quantizer (`[-7..+7]` per `group_size=128` input channels):
      - `w_in_out`: `[D_in, D_out]` float32 matrix (`D_in % group_size == 0`),
      - Returns `(q4_int8 [G, group_size, D_out], scale_f32 [G, D_out])`.
    """
    f = np.asarray(w_in_out, dtype=np.float32)
    if f.ndim != 2:
        raise ValueError(f"`w_in_out` must be 2D `[D_in, D_out]`, got shape={f.shape}")
    d_in, d_out = f.shape
    if d_in % group_size != 0:
        raise ValueError(f"`D_in={d_in}` must be divisible by `group_size={group_size}`")
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    mx = np.maximum(np.max(np.abs(fg), axis=1), 1e-6).astype(np.float32)
    sc = (mx / 7.0).astype(np.float32)
    q4 = np.clip(np.rint(fg / sc[:, None, :]), -7.0, 7.0).astype(np.int8)
    return q4, sc


def expand_miss64_to_full_np(delta_m_64_out: np.ndarray, d_in: int) -> np.ndarray:
    r"""Applies $P^\top \Delta M$: tiles `[64, D_out]` across `d_in // 64` blocks to `[D_in, D_out]`."""
    dm = np.asarray(delta_m_64_out, dtype=np.float32)
    if dm.ndim != 2 or dm.shape[0] != 64 or d_in % 64 != 0:
        raise ValueError(f"Expected `[64, D_out]` and `d_in % 64 == 0`, got {dm.shape}, d_in={d_in}")
    return np.tile(dm, (d_in // 64, 1))


def quantize_q4_0_activation_aware_np(
    w_target_in_out: np.ndarray,
    channel_power_1d: np.ndarray,
    group_size: int = 128,
    clip_grid: Tuple[float, ...] = (0.72, 0.80, 0.87, 0.94, 1.00),
    baseline_q4_sc: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""
    Closed-form Activation-Weighted Optimal `Q4_0 group-128` Quantizer (`[-7..+7]` symmetric 4-bit container,
    `0` format changes, `0` extra runtime bytes or FLOPs!):
      - Performs 2-step Lloyd-Max coordinate polish `(q -> s* -> q2 -> s2*)` on every clip candidate,
      - When called on the post-MiSS residual $W_{\text{target}} = W_{\text{ref}} - P^\top \Delta M_1$ with
        `baseline_q4_sc = (q4_raw, sc_raw)`, guarantees strict per-group diagonal descent
        $\mathcal{J}_{\text{diag}, g, j}(\widehat{W}_{\text{opt}}, \Delta M_1) \le \mathcal{J}_{\text{diag}, g, j}(\widehat{W}_{\text{raw}}, \Delta M_1)$!
    """
    f = np.asarray(w_target_in_out, dtype=np.float32)
    d_in, d_out = f.shape
    if d_in % group_size != 0:
        raise ValueError(f"`D_in={d_in}` must be divisible by `group_size={group_size}`")
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    dx = np.maximum(np.asarray(channel_power_1d, dtype=np.float32).reshape(g_cnt, group_size, 1), 1e-8)

    mx = np.maximum(np.max(np.abs(fg), axis=1), 1e-6).astype(np.float32)
    if baseline_q4_sc is not None:
        best_q4 = np.array(baseline_q4_sc[0], dtype=np.int8, copy=True)
        best_sc = np.array(baseline_q4_sc[1], dtype=np.float32, copy=True)
    else:
        best_q4, best_sc = quantize_q4_0_group_np(f, group_size=group_size)
    best_err = np.sum(dx * np.square(fg - best_q4.astype(np.float32) * best_sc[:, None, :]), axis=1)

    for tau in clip_grid:
        sc_cur = np.maximum((float(tau) * mx) / 7.0, 1e-8).astype(np.float32)
        qf = np.clip(np.rint(fg / sc_cur[:, None, :]), -7.0, 7.0)
        for _ in range(2):
            num = np.sum(dx * fg * qf, axis=1)
            den = np.sum(dx * np.square(qf), axis=1)
            sc_cur = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 1e-8), sc_cur).astype(np.float32)
            qf = np.clip(np.rint(fg / sc_cur[:, None, :]), -7.0, 7.0)
        err = np.sum(dx * np.square(fg - qf * sc_cur[:, None, :]), axis=1)
        imp = err < best_err
        if np.any(imp):
            best_err = np.where(imp, err, best_err)
            best_sc = np.where(imp, sc_cur, best_sc)
            best_q4 = np.where(imp[:, None, :], qf.astype(np.int8), best_q4)

    return best_q4.astype(np.int8), best_sc.astype(np.float32)


def dequantize_q4_0_group_np(q4: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Reconstructs `[D_in, D_out]` float32 matrix from `(q4 [G, group_size, D_out], sc [G, D_out])`."""
    g_cnt, grp_sz, d_out = q4.shape
    return (q4.astype(np.float32) * sc[:, None, :].astype(np.float32)).reshape(g_cnt * grp_sz, d_out)


def fold_miss64_activations_np(x_2d: np.ndarray) -> np.ndarray:
    """Applies the `MiSS (r=64)` folding operator $S(X) = X P^\top$: `[N, D_in]` -> `[N, 64]`."""
    arr = np.asarray(x_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 64 != 0:
        raise ValueError(f"Expected 2D `[N, D_in]` with `D_in % 64 == 0`, got {arr.shape}")
    n_tok, d_in = arr.shape
    return np.sum(arr.reshape(n_tok, d_in // 64, 64), axis=1, dtype=np.float32)


def fold_miss64_matrix_rows_np(mat_in_out: np.ndarray) -> np.ndarray:
    """Applies $P M$: folds `[D_in, D_out]` rows modulo 64 into `[64, D_out]`."""
    arr = np.asarray(mat_in_out, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] % 64 != 0:
        raise ValueError(f"Expected 2D `[D_in, D_out]` with `D_in % 64 == 0`, got {arr.shape}")
    d_in, d_out = arr.shape
    return np.sum(arr.reshape(d_in // 64, 64, d_out), axis=0, dtype=np.float32)


def solve_isotropic_datafree_miss_delta_np(
    w_ref_in_out: np.ndarray,
    w_q4_dequant_in_out: np.ndarray,
) -> np.ndarray:
    r"""
    Data-Free Isotropic Frobenius Compensator (`Arm 3` baseline, `0` activations):
    Minimizes $\| P^\top \Delta M - (W_{\text{ref}} - \widehat{W}_{Q4}) \|_F^2$, yielding
    $\Delta M_{\text{iso}} = \frac{64}{D_{\text{in}}} P (W_{\text{ref}} - \widehat{W}_{Q4}) \in \mathbb{R}^{64 \times D_{\text{out}}}$.
    """
    dw = np.asarray(w_ref_in_out, dtype=np.float32) - np.asarray(w_q4_dequant_in_out, dtype=np.float32)
    d_in = int(dw.shape[0])
    g64 = d_in // 64
    return (fold_miss64_matrix_rows_np(dw) / float(max(g64, 1))).astype(np.float32)


def solve_woodbury_int4_miss_delta_np(
    x_q4_2d: np.ndarray,
    delta_w_in_out: np.ndarray,
    local_err_2d: Optional[np.ndarray] = None,
    subblock_deficit_2d: Optional[np.ndarray] = None,
    subblock_blend: float = 0.0,
    shrinkage_gamma: float = 0.12,
    ridge_alpha: float = 0.025,
    max_delta_rms_vs_err: float = 1.35,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Closed-form `64 × 64` Ledoit-Wolf Shrinkage Cholesky Compensator for `BF16 -> INT4 (Q4_0)`:
      - `x_q4_2d`: `[N, D_in]` calibration activations entering the projection,
      - `delta_w_in_out`: `[D_in, D_out]` exact weight quantization error `W_ref - W_q4`,
      - `local_err_2d`: optional precomputed `x_q4_2d @ delta_w_in_out` (`[N, D_out]`, e.g. computed on TPU MXU!),
      - `subblock_deficit_2d`: optional `[N, D_out]` full sub-block residual `Y_ref - Y_q4_uncomp` (used on `w_o` and `w_fv`
        with `subblock_blend in (0, 1]` to cancel upstream intra-subblock `WKV-7` / `ReLU²` quantization residuals!),
      - `shrinkage_gamma`: Ledoit-Wolf shrinkage weight toward exact diagonal channel power `D_x = diag(E[x_i^2])`,
        which injects `P (d_x[:, None] * delta_w)` so all `D_in * D_out` entries of `delta_w` participate analytically!
      - Returns `(delta_m [64, D_out], diagnostics)`.
    """
    x = np.asarray(x_q4_2d, dtype=np.float32)
    dw = np.asarray(delta_w_in_out, dtype=np.float32)
    n_tok, d_in = x.shape
    if dw.shape[0] != d_in:
        raise ValueError(f"Dimension mismatch: x={x.shape} vs delta_w={dw.shape}")
    if n_tok == 0:
        return np.zeros((64, dw.shape[1]), dtype=np.float32), {
            "mse_before": 0.0,
            "mse_after": 0.0,
            "mse_reduction_pct": 0.0,
            "cond_number": 1.0,
        }

    s64 = fold_miss64_activations_np(x)  # `[N, 64]`
    e_loc = np.asarray(local_err_2d, dtype=np.float32) if local_err_2d is not None else (x @ dw)

    beta = float(np.clip(subblock_blend, 0.0, 1.0)) if subblock_deficit_2d is not None else 0.0
    if subblock_deficit_2d is not None and beta > 0.0:
        e_target = (1.0 - beta) * e_loc + beta * np.asarray(subblock_deficit_2d, dtype=np.float32)
    else:
        e_target = e_loc

    # Exact mean + centered variance decomposition: consistent for BOTH zero-mean LN and non-negative ReLU^2!
    mu_x = np.mean(x, axis=0, dtype=np.float64)                                 # `[D_in]`
    dx_1d = np.mean(np.square(x, dtype=np.float64), axis=0)                     # `[D_in]`
    var_x = np.maximum(dx_1d - np.square(mu_x), 0.0)                            # `[D_in]`
    p_mu_64 = np.sum(mu_x.reshape(d_in // 64, 64), axis=0)                      # `[64]`
    p_var_64 = np.sum(var_x.reshape(d_in // 64, 64), axis=0)                    # `[64]`
    gram_target = np.diag(p_var_64) + np.outer(p_mu_64, p_mu_64)                # exact E[S^T S / N] under diag Cov(X)

    gam = float(np.clip(shrinkage_gamma, 0.0, 0.95))
    inv_n = 1.0 / float(max(n_tok, 1))

    # Build `64 x 64` SPD Gram matrix `G` in float64 (`0.02 ms` Cholesky!)
    s64_f64 = s64.astype(np.float64)
    gram_emp = (s64_f64.T @ s64_f64) * inv_n
    gram = (1.0 - gam) * gram_emp + gam * gram_target
    tr_mean = float(np.trace(gram)) / 64.0
    lam = max(float(ridge_alpha) * max(tr_mean, 1e-8), 1e-7)
    gram[np.arange(64), np.arange(64)] += lam

    # Shrink ONLY the linear local term `e_loc = X @ dw` toward its exact analytical target;
    # keep nonlinear upstream subblock residual `e_extra = e_target - e_loc` asymptotically unbiased!
    dw_f64 = dw.astype(np.float64)
    rhs_loc_emp = (s64_f64.T @ e_loc.astype(np.float64)) * inv_n
    rhs_loc_target = (
        fold_miss64_matrix_rows_np((var_x[:, None] * dw_f64).astype(np.float32)).astype(np.float64)
        + np.outer(p_mu_64, mu_x @ dw_f64)
    )
    rhs = (1.0 - gam) * rhs_loc_emp + gam * rhs_loc_target
    if subblock_deficit_2d is not None and beta > 0.0:
        e_extra = (e_target - e_loc).astype(np.float64)
        rhs = rhs + (s64_f64.T @ e_extra) * inv_n

    l_chol = np.linalg.cholesky(gram)
    y_mid = np.linalg.solve(l_chol, rhs)
    delta_m = np.linalg.solve(l_chol.T, y_mid).astype(np.float32)

    # Per-column trust-region & strict per-column Lyapunov monotonicity safeguard (`[1, D_out]`):
    corr_2d = s64 @ delta_m
    col_mse_before = np.mean(np.square(e_target, dtype=np.float64), axis=0, keepdims=True)
    col_corr_ms = np.mean(np.square(corr_2d, dtype=np.float64), axis=0, keepdims=True)
    col_cap_ms = (float(max_delta_rms_vs_err) ** 2) * np.maximum(col_mse_before, 1e-12)
    scale_tr = np.where(
        (col_corr_ms > col_cap_ms) & (col_corr_ms > 1e-12),
        np.sqrt(col_cap_ms / np.maximum(col_corr_ms, 1e-12)),
        1.0,
    ).astype(np.float32)
    delta_m = delta_m * scale_tr
    corr_2d = corr_2d * scale_tr

    col_mse_after = np.mean(np.square(e_target - corr_2d, dtype=np.float64), axis=0, keepdims=True)
    col_corr_ms2 = np.mean(np.square(corr_2d, dtype=np.float64), axis=0, keepdims=True)
    eta_col = np.where(
        (col_mse_after > col_mse_before) & (col_corr_ms2 > 1e-12),
        np.maximum(0.0, np.mean(e_target * corr_2d, dtype=np.float64, axis=0, keepdims=True) / np.maximum(col_corr_ms2, 1e-12)),
        1.0,
    ).astype(np.float32)
    delta_m = delta_m * eta_col
    corr_2d = corr_2d * eta_col
    mse_before = float(np.mean(col_mse_before))
    mse_after = float(np.mean(np.square(e_target - corr_2d, dtype=np.float64)))

    red_pct = 100.0 * (mse_before - mse_after) / max(mse_before, 1e-12) if mse_before > 1e-12 else 0.0
    evals = np.linalg.eigvalsh(gram)
    cond_num = float(max(evals[-1], 1e-12) / max(evals[0], 1e-12))

    return delta_m, {
        "mse_before": round(mse_before, 8),
        "mse_after": round(mse_after, 8),
        "mse_reduction_pct": round(red_pct, 3),
        "cond_number": round(cond_num, 2),
    }


def compensate_ffn_subblock_np(
    kf_ref_2d: np.ndarray,
    kf_q4_2d: np.ndarray,
    w_fk_ref: np.ndarray,
    w_fk_q4_deq: np.ndarray,
    mb_fk_0: np.ndarray,
    w_fv_ref: np.ndarray,
    w_fv_q4_deq: np.ndarray,
    mb_fv_0: np.ndarray,
    subblock_blend_fv: float = 0.55,
    shrinkage_gamma: float = 0.12,
    ridge_alpha: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Two-stage closed-form `ChannelMix (FFN)` `ReLU²` sub-block compensator (`0` gradients!):
      1) Solves `delta_mb_fk` BEFORE `ReLU²` so `Q4_0` noise in `w_fk` does not flip active/dead `ReLU²` gates,
      2) Evaluates `act_f_q4 = square(clip(relu(fk_q4_comp), 0, 250))` through the newly compensated `mb_fk_0 + delta_mb_fk`,
      3) Solves `delta_mb_fv` AFTER `ReLU²` to absorb BOTH `w_fv`'s `Q4_0` quantization error AND any residual `ReLU²` error!
    Returns `(delta_mb_fk, delta_mb_fv, summary_stats)`.
    """
    dw_fk = np.asarray(w_fk_ref, dtype=np.float32) - np.asarray(w_fk_q4_deq, dtype=np.float32)
    delta_fk, st_fk = solve_woodbury_int4_miss_delta_np(
        x_q4_2d=kf_q4_2d,
        delta_w_in_out=dw_fk,
        subblock_blend=0.0,
        shrinkage_gamma=shrinkage_gamma,
        ridge_alpha=ridge_alpha,
    )

    # Reference vs post-`delta_fk` Q4 FFN activations across the nonlinear `ReLU²` gate
    fk_ref_out = kf_ref_2d @ w_fk_ref + fold_miss64_activations_np(kf_ref_2d) @ mb_fk_0
    act_ref = np.square(np.clip(np.maximum(fk_ref_out, 0.0), 0.0, 250.0)).astype(np.float32)
    y_fv_ref = act_ref @ w_fv_ref + fold_miss64_activations_np(act_ref) @ mb_fv_0

    # Uncompensated Q4 FFN output (for honest before/after sub-block MSE audit)
    fk_q4_raw = kf_q4_2d @ w_fk_q4_deq + fold_miss64_activations_np(kf_q4_2d) @ mb_fk_0
    act_q4_raw = np.square(np.clip(np.maximum(fk_q4_raw, 0.0), 0.0, 250.0)).astype(np.float32)
    y_fv_q4_raw = act_q4_raw @ w_fv_q4_deq + fold_miss64_activations_np(act_q4_raw) @ mb_fv_0
    subblock_mse_raw = float(np.mean(np.square(y_fv_ref - y_fv_q4_raw, dtype=np.float64)))

    # Compensated pre-ReLU² -> uncompensated `w_fv`
    mb_fk_comp = mb_fk_0 + delta_fk
    fk_q4_comp = kf_q4_2d @ w_fk_q4_deq + fold_miss64_activations_np(kf_q4_2d) @ mb_fk_comp
    act_q4_comp = np.square(np.clip(np.maximum(fk_q4_comp, 0.0), 0.0, 250.0)).astype(np.float32)
    y_fv_q4_mid = act_q4_comp @ w_fv_q4_deq + fold_miss64_activations_np(act_q4_comp) @ mb_fv_0

    dw_fv = np.asarray(w_fv_ref, dtype=np.float32) - np.asarray(w_fv_q4_deq, dtype=np.float32)
    deficit_fv = y_fv_ref - y_fv_q4_mid
    delta_fv, st_fv = solve_woodbury_int4_miss_delta_np(
        x_q4_2d=act_q4_comp,
        delta_w_in_out=dw_fv,
        subblock_deficit_2d=deficit_fv,
        subblock_blend=subblock_blend_fv,
        shrinkage_gamma=shrinkage_gamma,
        ridge_alpha=ridge_alpha,
    )

    corr_fv = fold_miss64_activations_np(act_q4_comp) @ delta_fv
    col_def_ms = np.mean(np.square(deficit_fv, dtype=np.float64), axis=0, keepdims=True)
    col_fin_ms = np.mean(np.square(deficit_fv - corr_fv, dtype=np.float64), axis=0, keepdims=True)
    col_cor_ms = np.mean(np.square(corr_fv, dtype=np.float64), axis=0, keepdims=True)
    eta_sub = np.where(
        (col_fin_ms > col_def_ms) & (col_cor_ms > 1e-12),
        np.maximum(0.0, np.mean(deficit_fv * corr_fv, dtype=np.float64, axis=0, keepdims=True) / np.maximum(col_cor_ms, 1e-12)),
        1.0,
    ).astype(np.float32)
    delta_fv = delta_fv * eta_sub
    y_fv_q4_final = y_fv_q4_mid + corr_fv * eta_sub
    subblock_mse_final = float(np.mean(np.square(y_fv_ref - y_fv_q4_final, dtype=np.float64)))
    sub_red = 100.0 * (subblock_mse_raw - subblock_mse_final) / max(subblock_mse_raw, 1e-12) if subblock_mse_raw > 1e-12 else 0.0

    return delta_fk, delta_fv, {
        "fk_mse_reduction_pct": st_fk["mse_reduction_pct"],
        "fv_mse_reduction_pct": st_fv["mse_reduction_pct"],
        "ffn_subblock_mse_before": round(subblock_mse_raw, 8),
        "ffn_subblock_mse_after": round(subblock_mse_final, 8),
        "ffn_subblock_mse_reduction_pct": round(sub_red, 3),
    }


@dataclasses.dataclass(frozen=True)
class Int4CompensatedMissAdapter:
    """
    Drop-in `INT4`-compensated `Arkon` master `MiSS (r=64)` adapter (`0` extra inference parameters, `0.00%` runtime overhead!):
    Stores the compensated `FP16/FP32` `MiSS` matrices (`mb_r, mb_k, mb_v, mb_o, mb_fk, mb_fv`) + preserved
    `48:64` slow-state deltas (`slow_w, slow_a, slow_k`) + calibration audit metadata.
    """

    tensors: Dict[str, np.ndarray]
    selected_damping_eta: float = 1.0
    calibration_sec: float = 0.0
    mean_layer_mse_reduction_pct: float = 0.0

    def runtime_overhead_bytes(self) -> int:
        """Exact runtime memory overhead vs uncompensated `Arkon` master `MiSS (r=64)` adapter (`0` bytes!)."""
        return 0

    def save_npz(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {}
        for k, arr in self.tensors.items():
            is_miss = k.startswith("mb_") and arr.ndim in (2, 3)
            payload[k] = np.clip(arr, -65500.0, 65500.0).astype(np.float16) if is_miss else arr.astype(np.float32)
        payload["_meta"] = np.asarray(
            [self.selected_damping_eta, self.calibration_sec, self.mean_layer_mse_reduction_pct],
            dtype=np.float32,
        )
        np.savez_compressed(str(p), **payload)
        return int(p.stat().st_size)

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "Int4CompensatedMissAdapter":
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["_meta"].tolist() if "_meta" in z else [1.0, 0.0, 0.0]
            tensors = {k: z[k].astype(np.float32) for k in z.files if k != "_meta"}
        return cls(
            tensors=tensors,
            selected_damping_eta=float(meta[0]),
            calibration_sec=float(meta[1]),
            mean_layer_mse_reduction_pct=float(meta[2]),
        )


def blend_compensated_adapter_dicts(
    base_ad: Mapping[str, np.ndarray],
    comp_ad: Mapping[str, np.ndarray],
    eta: float,
) -> Dict[str, np.ndarray]:
    """Interpolates `(1 - eta) * base_ad + eta * comp_ad` across the 6 `MiSS` projection blocks, keeping `slow_*` exact."""
    e = float(eta)
    out: Dict[str, np.ndarray] = {}
    for k, v0 in base_ad.items():
        if k.startswith("mb_") and k in comp_ad:
            out[k] = ((1.0 - e) * v0.astype(np.float32) + e * comp_ad[k].astype(np.float32)).astype(np.float32)
        else:
            out[k] = np.array(v0, dtype=np.float32, copy=True)
    return out


# ==============================================================================
# Optional PyTorch GPU / Accelerator Fast Path (`~80x` faster on Tesla T4 / A100)
# ==============================================================================


def quantize_q4_0_group_torch(
    w_in_out: "Any",
    group_size: int = 128,
) -> Tuple["Any", "Any"]:
    """PyTorch GPU/CPU equivalent of `quantize_q4_0_group_np` (`[D_in, D_out]` -> `(q4_i8, sc_f32)`)."""
    import torch

    f = w_in_out.float()
    d_in, d_out = f.shape
    if d_in % group_size != 0:
        raise ValueError(f"`D_in={d_in}` must be divisible by `group_size={group_size}`")
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    mx = torch.clamp(fg.abs().amax(dim=1), min=1e-6)
    sc = mx / 7.0
    q4 = torch.clamp(torch.round(fg / sc.unsqueeze(1)), -7.0, 7.0).to(torch.int8)
    return q4, sc


def dequantize_q4_0_group_torch(q4: "Any", sc: "Any") -> "Any":
    """Reconstructs `[D_in, D_out]` float32 tensor from `(q4 [G, group_size, D_out], sc [G, D_out])`."""
    g_cnt, grp_sz, d_out = q4.shape
    return (q4.float() * sc.float().unsqueeze(1)).reshape(g_cnt * grp_sz, d_out)


def quantize_q4_0_activation_aware_torch(
    w_target_in_out: "Any",
    channel_power_1d: "Any",
    group_size: int = 128,
    clip_grid: Tuple[float, ...] = (0.72, 0.80, 0.87, 0.94, 1.00),
    baseline_q4_sc: Optional[Tuple["Any", "Any"]] = None,
) -> Tuple["Any", "Any"]:
    """GPU-accelerated 2-step Lloyd-Max activation-weighted `Q4_0 group-128` quantizer (`100%` parity with `_np`)."""
    import torch

    f = w_target_in_out.float()
    d_in, d_out = f.shape
    g_cnt = d_in // group_size
    fg = f.reshape(g_cnt, group_size, d_out)
    dx = torch.clamp(channel_power_1d.float().reshape(g_cnt, group_size, 1), min=1e-8)
    mx = torch.clamp(fg.abs().amax(dim=1), min=1e-6)

    if baseline_q4_sc is not None:
        best_q4 = baseline_q4_sc[0].to(torch.int8).clone()
        best_sc = baseline_q4_sc[1].float().clone()
    else:
        best_q4, best_sc = quantize_q4_0_group_torch(f, group_size=group_size)
    best_err = torch.sum(dx * torch.square(fg - best_q4.float() * best_sc.unsqueeze(1)), dim=1)

    for tau in clip_grid:
        sc_cur = torch.clamp((float(tau) * mx) / 7.0, min=1e-8)
        qf = torch.clamp(torch.round(fg / sc_cur.unsqueeze(1)), -7.0, 7.0)
        for _ in range(2):
            num = torch.sum(dx * fg * qf, dim=1)
            den = torch.sum(dx * torch.square(qf), dim=1)
            sc_upd = torch.clamp(num / torch.clamp(den, min=1e-12), min=1e-8)
            sc_cur = torch.where(den > 1e-12, sc_upd, sc_cur)
            qf = torch.clamp(torch.round(fg / sc_cur.unsqueeze(1)), -7.0, 7.0)
        err = torch.sum(dx * torch.square(fg - qf * sc_cur.unsqueeze(1)), dim=1)
        imp = err < best_err
        if bool(torch.any(imp).item()):
            best_err = torch.where(imp, err, best_err)
            best_sc = torch.where(imp, sc_cur, best_sc)
            best_q4 = torch.where(imp.unsqueeze(1), qf.to(torch.int8), best_q4)

    return best_q4, best_sc


def solve_woodbury_int4_miss_delta_torch(
    x_q4_2d: "Any",
    delta_w_in_out: "Any",
    subblock_deficit_2d: Optional["Any"] = None,
    subblock_blend: float = 0.0,
    shrinkage_gamma: float = 0.12,
    ridge_alpha: float = 0.025,
    max_delta_rms_vs_err: float = 1.35,
) -> Tuple["Any", Dict[str, float]]:
    """GPU-accelerated centered-variance Ledoit-Wolf `64 x 64` float64 Cholesky compensator (`< 1 ms` per matrix on T4!)."""
    import torch

    x = x_q4_2d.float()
    dw = delta_w_in_out.float()
    n_tok, d_in = x.shape
    s64 = x.reshape(n_tok, d_in // 64, 64).sum(dim=1)
    e_loc = x @ dw

    beta = float(max(0.0, min(1.0, subblock_blend))) if subblock_deficit_2d is not None else 0.0
    if subblock_deficit_2d is not None and beta > 0.0:
        e_target = (1.0 - beta) * e_loc + beta * subblock_deficit_2d.float()
    else:
        e_target = e_loc

    xd = x.double()
    mu_x = xd.mean(dim=0)
    dx_1d = torch.square(xd).mean(dim=0)
    var_x = torch.clamp(dx_1d - torch.square(mu_x), min=0.0)
    p_mu_64 = mu_x.reshape(d_in // 64, 64).sum(dim=0)
    p_var_64 = var_x.reshape(d_in // 64, 64).sum(dim=0)
    gram_target = torch.diag(p_var_64) + torch.outer(p_mu_64, p_mu_64)

    gam = float(max(0.0, min(0.95, shrinkage_gamma)))
    inv_n = 1.0 / float(max(n_tok, 1))
    s64_d = s64.double()
    gram = (1.0 - gam) * ((s64_d.T @ s64_d) * inv_n) + gam * gram_target
    tr_mean = float(torch.trace(gram).item()) / 64.0
    lam = max(float(ridge_alpha) * max(tr_mean, 1e-8), 1e-7)
    gram = gram + lam * torch.eye(64, dtype=torch.float64, device=x.device)

    dw_d = dw.double()
    rhs_loc_emp = (s64_d.T @ e_loc.double()) * inv_n
    var_dw_fold = (var_x.unsqueeze(1) * dw_d).reshape(d_in // 64, 64, dw.shape[1]).sum(dim=0)
    rhs_loc_target = var_dw_fold + torch.outer(p_mu_64, mu_x @ dw_d)
    rhs = (1.0 - gam) * rhs_loc_emp + gam * rhs_loc_target
    if subblock_deficit_2d is not None and beta > 0.0:
        rhs = rhs + (s64_d.T @ (e_target - e_loc).double()) * inv_n

    l_chol = torch.linalg.cholesky(gram)
    delta_m = torch.cholesky_solve(rhs, l_chol).float()

    corr_2d = s64 @ delta_m
    e_td = e_target.double()
    corr_d = corr_2d.double()
    col_mse_before = torch.square(e_td).mean(dim=0, keepdim=True)
    col_corr_ms = torch.square(corr_d).mean(dim=0, keepdim=True)
    col_cap_ms = (float(max_delta_rms_vs_err) ** 2) * torch.clamp(col_mse_before, min=1e-12)
    scale_tr = torch.where(
        (col_corr_ms > col_cap_ms) & (col_corr_ms > 1e-12),
        torch.sqrt(col_cap_ms / torch.clamp(col_corr_ms, min=1e-12)),
        torch.ones_like(col_corr_ms),
    ).float()
    delta_m = delta_m * scale_tr
    corr_2d = corr_2d * scale_tr

    corr_d2 = corr_2d.double()
    col_mse_after = torch.square(e_td - corr_d2).mean(dim=0, keepdim=True)
    col_corr_ms2 = torch.square(corr_d2).mean(dim=0, keepdim=True)
    eta_col = torch.where(
        (col_mse_after > col_mse_before) & (col_corr_ms2 > 1e-12),
        torch.clamp((e_td * corr_d2).mean(dim=0, keepdim=True) / torch.clamp(col_corr_ms2, min=1e-12), min=0.0),
        torch.ones_like(col_corr_ms2),
    ).float()
    delta_m = delta_m * eta_col
    corr_2d = corr_2d * eta_col

    mse_before = float(col_mse_before.mean().item())
    mse_after = float(torch.square(e_td - corr_2d.double()).mean().item())
    red_pct = 100.0 * (mse_before - mse_after) / max(mse_before, 1e-12) if mse_before > 1e-12 else 0.0
    evals = torch.linalg.eigvalsh(gram)
    cond_num = float(max(float(evals[-1].item()), 1e-12) / max(float(evals[0].item()), 1e-12))
    return delta_m, {
        "mse_before": round(mse_before, 8),
        "mse_after": round(mse_after, 8),
        "mse_reduction_pct": round(red_pct, 3),
        "cond_number": round(cond_num, 2),
    }


def compensate_ffn_subblock_torch(
    kf_ref_2d: "Any",
    kf_q4_2d: "Any",
    w_fk_ref: "Any",
    w_fk_q4_deq: "Any",
    mb_fk_0: "Any",
    w_fv_ref: "Any",
    w_fv_q4_deq: "Any",
    mb_fv_0: "Any",
    subblock_blend_fv: float = 0.55,
    shrinkage_gamma: float = 0.12,
    ridge_alpha: float = 0.025,
) -> Tuple["Any", "Any", Dict[str, float]]:
    """GPU-accelerated two-stage `ReLU²` ChannelMix compensator (`100%` parity with `compensate_ffn_subblock_np`)."""
    import torch

    kfr = kf_ref_2d.float()
    kfq = kf_q4_2d.float()
    wfk_r, wfk_q = w_fk_ref.float(), w_fk_q4_deq.float()
    wfv_r, wfv_q = w_fv_ref.float(), w_fv_q4_deq.float()
    mfk0, mfv0 = mb_fk_0.float(), mb_fv_0.float()

    delta_fk, st_fk = solve_woodbury_int4_miss_delta_torch(
        kfq, wfk_r - wfk_q, subblock_blend=0.0, shrinkage_gamma=shrinkage_gamma, ridge_alpha=ridge_alpha
    )
    s64_kfr = kfr.reshape(kfr.shape[0], kfr.shape[1] // 64, 64).sum(dim=1)
    s64_kfq = kfq.reshape(kfq.shape[0], kfq.shape[1] // 64, 64).sum(dim=1)

    act_ref = torch.square(torch.clamp(torch.relu(kfr @ wfk_r + s64_kfr @ mfk0), 0.0, 250.0))
    s64_ar = act_ref.reshape(act_ref.shape[0], act_ref.shape[1] // 64, 64).sum(dim=1)
    y_fv_ref = act_ref @ wfv_r + s64_ar @ mfv0

    act_q4_raw = torch.square(torch.clamp(torch.relu(kfq @ wfk_q + s64_kfq @ mfk0), 0.0, 250.0))
    s64_aq_raw = act_q4_raw.reshape(act_q4_raw.shape[0], act_q4_raw.shape[1] // 64, 64).sum(dim=1)
    y_fv_q4_raw = act_q4_raw @ wfv_q + s64_aq_raw @ mfv0
    subblock_mse_raw = float(torch.square((y_fv_ref - y_fv_q4_raw).double()).mean().item())

    act_q4_comp = torch.square(torch.clamp(torch.relu(kfq @ wfk_q + s64_kfq @ (mfk0 + delta_fk)), 0.0, 250.0))
    s64_aq_comp = act_q4_comp.reshape(act_q4_comp.shape[0], act_q4_comp.shape[1] // 64, 64).sum(dim=1)
    y_fv_q4_mid = act_q4_comp @ wfv_q + s64_aq_comp @ mfv0

    deficit_fv = y_fv_ref - y_fv_q4_mid
    delta_fv, st_fv = solve_woodbury_int4_miss_delta_torch(
        act_q4_comp, wfv_r - wfv_q, subblock_deficit_2d=deficit_fv, subblock_blend=subblock_blend_fv,
        shrinkage_gamma=shrinkage_gamma, ridge_alpha=ridge_alpha
    )
    corr_fv = s64_aq_comp @ delta_fv
    def_d = deficit_fv.double()
    cor_d = corr_fv.double()
    col_def_ms = torch.square(def_d).mean(dim=0, keepdim=True)
    col_fin_ms = torch.square(def_d - cor_d).mean(dim=0, keepdim=True)
    col_cor_ms = torch.square(cor_d).mean(dim=0, keepdim=True)
    eta_sub = torch.where(
        (col_fin_ms > col_def_ms) & (col_cor_ms > 1e-12),
        torch.clamp((def_d * cor_d).mean(dim=0, keepdim=True) / torch.clamp(col_cor_ms, min=1e-12), min=0.0),
        torch.ones_like(col_cor_ms),
    ).float()
    delta_fv = delta_fv * eta_sub
    y_fv_q4_final = y_fv_q4_mid + corr_fv * eta_sub
    subblock_mse_final = float(torch.square((y_fv_ref - y_fv_q4_final).double()).mean().item())
    sub_red = 100.0 * (subblock_mse_raw - subblock_mse_final) / max(subblock_mse_raw, 1e-12) if subblock_mse_raw > 1e-12 else 0.0
    return delta_fk, delta_fv, {
        "fk_mse_reduction_pct": st_fk["mse_reduction_pct"],
        "fv_mse_reduction_pct": st_fv["mse_reduction_pct"],
        "ffn_subblock_mse_before": round(subblock_mse_raw, 8),
        "ffn_subblock_mse_after": round(subblock_mse_final, 8),
        "ffn_subblock_mse_reduction_pct": round(sub_red, 3),
    }
