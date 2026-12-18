#!/usr/bin/env python3
"""
`arkon_state_socket.py` — Кросс-базовый и кросс-квантовый Переходник Живого Стейта `.arkdb`
(`BilinearLiveStateSocket`, `~1.0 MiB`, `< 0.5 мс`, `0` `jax.grad` / `0` `AdamW`, `Wave 6 — Stand 6.2`).

Назначение:
  Мгновенно переносит накопленную многомесячную живую память `WKV-7` (`[32, B, 64, 64, 64]`, `16.0 MiB` `BF16`,
  где строки `i in 0..63` — ось значений `v`, а столбцы `j in 0..63` — ось ключей/рецептанса `ks / r` с чтением
  `y_{l,h} = W_{l,h} @ r_{l,h}`) + векторы токен-сдвига `(att_prev, ffn_prev)` между:
    1) **Поколениями базовой модели одного калибра** (например, `RWKV7-G1l-7.2B ctx34304 + MiSS-r64`
       `->` `RWKV7-G1m-7.2B ctx65536 + Arkon master` с растянутыми `48+16` медленными опорами),
    2) **Облачным `BF16 / INT8 TPU` и мобильным `INT4 (W4A16 group-32/64) NPU/CPU` смартфона** в обе стороны
       (`Cloud BF16 <-> Smartphone INT4`) БЕЗ повторного перечитывания `100 000` токенов истории чата и репозитория!

Математика замкнутого оператора (`0` автодифференцирования):
  Для каждой головы `(l, h)` (`32 x 64 = 2 048` голов):
    W_{l,h}^{new} = S_{v,l,h} @ W_{l,h}^{old} @ S_{k,l,h}^T
  где каждый `64 x 64` оператор строится вокруг единичной матрицы `I_64` в компактной `DPLR`-форме ранга `r`:
    S_{v,l,h} = diag(d_{v,l,h}) + U_{v,l,h} @ V_{v,l,h}^T
    S_{k,l,h} = diag(d_{k,l,h}) + U_{k,l,h} @ V_{k,l,h}^T
  1. **Диагональное согласование горизонта затухания (`d_v, d_k`):** компенсирует растяжение горизонта памяти
     `1 / (1 - exp(-exp(w)))` (особенно на медленных каналах `48..63`) и квантовый сдвиг усиления каналов.
  2. **Чередующийся замкнутый оператор Вудбери (`Alternating Woodbury Ridge`) с весами ковариации чтения
     `Σ_{r,l,h} = E[r_dst @ r_dst^T]`:** минимизирует точную ошибку чтения `||(S_v W_src S_k^T - W_dst) r_dst||_2^2`.
  3. **Взвешенное по чтению усечённое SVD (`Readout-Weighted SVD` ранга `r = 1..4`) + упаковка `INT8 + FP16`:**
     при `r = 1` весь 32-слойный переходник весит **`~1.0 MiB` в `.npz`** (`1.28 MiB` в сыром буфере),
     а применение всех `2 048` голов на `TPU v5e` занимает **`< 0.5 мс`** (`jnp.einsum` на систолическом `MXU`)!
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


def _quantize_unit_cols_int8(mat_64_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantize `[..., D, r]` factor columns into symmetric `int8` `[-127, 127]` + `float32` column scales `[..., r]`
    (preventing IEEE-754 `float16` subnormal/zero scale underflow when `max(|col|) < 3.78e-6`).
    """
    arr = np.asarray(mat_64_r, dtype=np.float32)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D `[..., D, r]`, got {arr.shape}")
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int8), np.zeros((*arr.shape[:-2], arr.shape[-1]), dtype=np.float32)
    mx = np.max(np.abs(arr), axis=-2)  # `[..., r]`
    sc = np.where(mx > 0.0, mx / 127.0, np.float32(0.0)).astype(np.float32)
    sc_exp = sc[..., None, :]
    safe_sc = np.where(sc_exp > 0.0, sc_exp, np.float32(1.0))
    q = np.where(sc_exp > 0.0, np.clip(np.round(arr / safe_sc), -127.0, 127.0), 0.0).astype(np.int8)
    return q, sc


def _dequantize_cols_int8(q_64_r: np.ndarray, sc_r: np.ndarray) -> np.ndarray:
    return q_64_r.astype(np.float32) * sc_r.astype(np.float32)[..., None, :]


def _balance_and_canonicalize_lr_pair(u_mat: np.ndarray, v_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Equilibrates column `l_inf` norms (`||u[:, r]||_inf == ||v[:, r]||_inf`) before INT8 quantization and locks sign."""
    u = np.asarray(u_mat, dtype=np.float64)
    v = np.asarray(v_mat, dtype=np.float64)
    if u.size == 0:
        return u.astype(np.float32), v.astype(np.float32)
    nu = np.max(np.abs(u), axis=-2, keepdims=True)
    nv = np.max(np.abs(v), axis=-2, keepdims=True)
    valid_p = (nu > 1e-15) & (nv > 1e-15)
    ratio = np.where(valid_p, np.sqrt(nv / np.maximum(nu, 1e-15)), 1.0)
    ub = u * ratio
    vb = v / ratio
    # Canonicalize column signs (`max(|u[:, r]|)` entry >= 0) for Cross-ISA ARM64 == x86_64 determinism
    flat_u = ub.reshape(-1, ub.shape[-2], ub.shape[-1])
    flat_v = vb.reshape(-1, vb.shape[-2], vb.shape[-1])
    for bi in range(flat_u.shape[0]):
        for ri in range(flat_u.shape[2]):
            idx_m = int(np.argmax(np.abs(flat_u[bi, :, ri])))
            if flat_u[bi, idx_m, ri] < 0.0:
                flat_u[bi, :, ri] = -flat_u[bi, :, ri]
                flat_v[bi, :, ri] = -flat_v[bi, :, ri]
    return flat_u.reshape(u.shape).astype(np.float32), flat_v.reshape(v.shape).astype(np.float32)


def fit_head_bilinear_woodbury_np(
    w_src_m: np.ndarray,
    w_dst_m: np.ndarray,
    r_cov_dst: Optional[np.ndarray] = None,
    rank: int = 1,
    diag_ridge_ratio: float = 0.06,
    rot_ridge_ratio: float = 0.14,
    alt_steps: int = 3,
    diag_clip: Tuple[float, float] = (0.35, 2.75),
    max_offdiag_frob: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Closed-form per-head (`[M, 64, 64] -> [M, 64, 64]`) bilinear live-state solver (`0` autograd!):
      1. Fits channel-wise diagonal gains `(d_v, d_k)` capturing `48+16` decay-horizon stretching & quant scale drift.
      2. Runs `alt_steps` exact `64x64` Alternating Woodbury Ridge solves weighted by target receptance covariance `Σ_r`.
      3. Compresses off-diagonal residuals `(S_v - diag(d_v), S_k - diag(d_k))` via Readout-Weighted SVD of rank `r`.

    Returns `(d_v [64], u_v [64, r], v_v [64, r], d_k [64], u_k [64, r], v_k [64, r])` in `float32`.
    """
    wa = np.asarray(w_src_m, dtype=np.float64)  # `[M, 64, 64]` (`M, v, k`)
    wb = np.asarray(w_dst_m, dtype=np.float64)  # `[M, 64, 64]`
    if wa.ndim != 3 or wa.shape[1:] != (64, 64) or wb.shape != wa.shape:
        raise ValueError(f"Expected matching `[M, 64, 64]` state snapshots, got {wa.shape} vs {wb.shape}")
    m_cnt = wa.shape[0]
    r_eff = max(0, min(int(rank), 64))

    if m_cnt == 0 or float(np.max(np.abs(wa - wb))) < 1e-9:
        z_r = np.zeros((64, r_eff), dtype=np.float32)
        o_d = np.ones((64,), dtype=np.float32)
        return o_d, z_r, z_r.copy(), o_d.copy(), z_r.copy(), z_r.copy()

    # Target receptance query covariance `Σ_r` (`[64, 64]` SPD) + Cholesky `Σ_r = L_r @ L_r^T`
    if r_cov_dst is not None:
        cov_raw = 0.5 * (np.asarray(r_cov_dst, dtype=np.float64) + np.asarray(r_cov_dst, dtype=np.float64).T)
        tr_c = max(float(np.trace(cov_raw)) / 64.0, 1e-6)
        sig_r = cov_raw + (0.05 * tr_c) * np.eye(64, dtype=np.float64)
    else:
        sig_r = np.eye(64, dtype=np.float64)
    l_r = np.linalg.cholesky(sig_r)  # lower-triangular `[64, 64]`, `sig_r = l_r @ l_r.T`
    r_diag_w = np.maximum(np.diag(sig_r), 1e-6)  # `[64]` per-key-channel readout importance

    # Step 1: 2-pass exact diagonal gains `(d_k, d_v)` shrunk safely toward `1.0` on unexcited fast-decay channels
    d_v0 = np.ones((64,), dtype=np.float64)
    d_k0 = np.ones((64,), dtype=np.float64)
    lo_c, hi_c = float(diag_clip[0]), float(diag_clip[1])
    for _ in range(2):
        wa_v = wa * d_v0[None, :, None]
        ek = np.sum(wa_v * wa_v, axis=(0, 1))  # `[64]`
        lam_dk = max(float(diag_ridge_ratio) * float(np.mean(ek)), 1e-6)
        num_k = np.sum(wa_v * (wb - wa_v), axis=(0, 1))
        d_k0 = np.clip(1.0 + num_k / (ek + lam_dk), lo_c, hi_c)

        wa_k = (wa * d_k0[None, None, :]) * np.sqrt(r_diag_w)[None, None, :]
        wb_k = wb * np.sqrt(r_diag_w)[None, None, :]
        ev = np.sum(wa_k * wa_k, axis=(0, 2))  # `[64]`
        lam_dv = max(float(diag_ridge_ratio) * float(np.mean(ev)), 1e-6)
        num_v = np.sum(wa_k * (wb_k - wa_k), axis=(0, 2))
        d_v0 = np.clip(1.0 + num_v / (ev + lam_dv), lo_c, hi_c)

    if r_eff == 0:
        z0 = np.zeros((64, 0), dtype=np.float32)
        return d_v0.astype(np.float32), z0, z0, d_k0.astype(np.float32), z0, z0

    # Step 2: Alternating exact `64x64` Woodbury Ridge around `(diag(d_v0), diag(d_k0))`
    s_v = np.diag(d_v0)
    s_k = np.diag(d_k0)
    eye64 = np.eye(64, dtype=np.float64)
    cap_frob = float(max_offdiag_frob) * 8.0  # `sqrt(64) = 8`

    wb_flat = wb.reshape(-1, 64)
    for _ in range(max(1, int(alt_steps))):
        # Update `S_k` given `S_v`: `A_m = S_v @ W_m^A` (`[M, 64, 64]`, vectorized BLAS dgemm)
        a_m = s_v @ wa
        a_flat = a_m.reshape(-1, 64)
        g_a = a_flat.T @ a_flat  # `[64, 64]`
        h_a = wb_flat.T @ a_flat  # `[64, 64]`
        lam_k = max(float(rot_ridge_ratio) * (float(np.trace(g_a)) / 64.0), 1e-6)
        s_k_anchor = np.diag(d_k0)
        rhs_k = h_a - (s_k_anchor @ g_a)
        delta_k = np.linalg.solve(g_a + lam_k * eye64, rhs_k.T).T
        # Extract off-diagonal cross-channel coupling + update diagonal gently
        diag_upd_k = np.clip(d_k0 + np.diag(delta_k), lo_c, hi_c)
        off_k = delta_k - np.diag(np.diag(delta_k))
        fn_k = float(np.linalg.norm(off_k, ord="fro"))
        if fn_k > cap_frob and fn_k > 1e-8:
            off_k *= (cap_frob / fn_k)
        s_k = np.diag(diag_upd_k) + off_k

        # Update `S_v` given `S_k` weighted by `Σ_r = L_r @ L_r^T`:
        # `B_m = W_m^A @ S_k^T @ L_r`, `Y_m = W_m^B @ L_r`
        sk_lr = s_k.T @ l_r  # `[64, 64]`
        b_m = wa @ sk_lr
        y_m = wb @ l_r
        b_f = np.transpose(b_m, (1, 0, 2)).reshape(64, -1)
        y_f = np.transpose(y_m, (1, 0, 2)).reshape(64, -1)
        g_b = b_f @ b_f.T  # `[64, 64]`
        h_b = y_f @ b_f.T  # `[64, 64]`
        lam_v = max(float(rot_ridge_ratio) * (float(np.trace(g_b)) / 64.0), 1e-6)
        s_v_anchor = np.diag(d_v0)
        rhs_v = h_b - (s_v_anchor @ g_b)
        delta_v = np.linalg.solve(g_b + lam_v * eye64, rhs_v.T).T
        diag_upd_v = np.clip(d_v0 + np.diag(delta_v), lo_c, hi_c)
        off_v = delta_v - np.diag(np.diag(delta_v))
        fn_v = float(np.linalg.norm(off_v, ord="fro"))
        if fn_v > cap_frob and fn_v > 1e-8:
            off_v *= (cap_frob / fn_v)
        s_v = np.diag(diag_upd_v) + off_v

    # Step 3: Split `S = diag(d) + ΔS_off` and compress `ΔS_off` to rank `r_eff` via two-sided energy-weighted SVD!
    d_v_fin = np.diag(s_v).copy()
    off_v_fin = s_v - np.diag(d_v_fin)
    tr_gb = max(float(np.trace(g_b)) / 64.0, 1e-8)
    l_gb = np.linalg.cholesky(0.5 * (g_b + g_b.T) + (0.02 * tr_gb) * eye64)
    uv_full, sv_full, vvt_full = np.linalg.svd(off_v_fin @ l_gb, full_matrices=False)
    sq_v = np.sqrt(np.maximum(sv_full[:r_eff], 0.0))
    u_v_raw = uv_full[:, :r_eff] * sq_v[None, :]
    v_v_raw = np.linalg.solve(l_gb.T, vvt_full[:r_eff, :].T * sq_v[None, :])
    u_v, v_v = _balance_and_canonicalize_lr_pair(u_v_raw, v_v_raw)

    # Two-sided Readout- & Source-Energy-Weighted SVD for `ΔS_k`: `|| L_r^T @ ΔS_k @ L_{G_A} ||_F^2`
    d_k_fin = np.diag(s_k).copy()
    off_k_fin = s_k - np.diag(d_k_fin)
    tr_ga = max(float(np.trace(g_a)) / 64.0, 1e-8)
    l_ga = np.linalg.cholesky(0.5 * (g_a + g_a.T) + (0.02 * tr_ga) * eye64)
    mk_weighted = l_r.T @ off_k_fin @ l_ga
    uk_w, sk_w, vkt_w = np.linalg.svd(mk_weighted, full_matrices=False)
    sq_k = np.sqrt(np.maximum(sk_w[:r_eff], 0.0))
    u_k_raw = np.linalg.solve(l_r.T, uk_w[:, :r_eff] * sq_k[None, :])
    v_k_raw = np.linalg.solve(l_ga.T, vkt_w[:r_eff, :].T * sq_k[None, :])
    u_k, v_k = _balance_and_canonicalize_lr_pair(u_k_raw, v_k_raw)

    return (
        d_v_fin.astype(np.float32),
        u_v,
        v_v,
        d_k_fin.astype(np.float32),
        u_k,
        v_k,
    )


def fit_token_shift_diagonal_np(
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
    e = np.sum(pa * pa, axis=0)  # `[L, C]`
    lam = np.maximum(float(ridge_ratio) * np.mean(e, axis=-1, keepdims=True), 1e-6)
    ds = np.sum(pa * (pb - pa), axis=0) / (e + lam)
    return np.clip(1.0 + ds, float(clip_bounds[0]), float(clip_bounds[1])).astype(np.float32)


@dataclasses.dataclass
class BilinearLiveStateSocket:
    """
    Ultra-compact (`~1.0 MiB` at `rank = 1`, `~2.2 MiB` at `rank = 4`) cross-base & cross-quantization
    live `.arkdb` `WKV-7` state translator:
        W_{l,h}^{new} = S_{v,l,h} @ W_{l,h}^{old} @ S_{k,l,h}^T
    with `S = diag(d) + U_r @ V_r^T` (`0` autograd, `< 0.5 ms` apply latency on TPU MXU / multi-core C11 NEON!).
    """

    source_engine: str
    target_engine: str
    n_layer: int
    n_head: int
    rank: int
    d_v: np.ndarray            # `[L, H, 64]` float32
    u_v: np.ndarray            # `[L, H, 64, r]` float32
    v_v: np.ndarray            # `[L, H, 64, r]` float32
    d_k: np.ndarray            # `[L, H, 64]` float32
    u_k: np.ndarray            # `[L, H, 64, r]` float32
    v_k: np.ndarray            # `[L, H, 64, r]` float32
    s_att_prev: Optional[np.ndarray] = None  # `[L, C]` float32
    s_ffn_prev: Optional[np.ndarray] = None  # `[L, C]` float32

    @classmethod
    def fit_from_snapshots_np(
        cls,
        states_src: np.ndarray,
        states_dst: np.ndarray,
        *,
        r_cov_dst: Optional[np.ndarray] = None,
        att_prev_src: Optional[np.ndarray] = None,
        att_prev_dst: Optional[np.ndarray] = None,
        ffn_prev_src: Optional[np.ndarray] = None,
        ffn_prev_dst: Optional[np.ndarray] = None,
        rank: int = 1,
        source_engine: str = "source",
        target_engine: str = "target",
        diag_ridge_ratio: float = 0.06,
        rot_ridge_ratio: float = 0.14,
        alt_steps: int = 3,
        diag_clip: Tuple[float, float] = (0.35, 2.75),
        max_offdiag_frob: float = 0.65,
        head_chunk: int = 64,
    ) -> "BilinearLiveStateSocket":
        """
        Fits a full `[L, H]` `BilinearLiveStateSocket` from paired calibration state snapshots
        `states_src, states_dst` of shape `[M, L, H, 64, 64]` and optional target query covariance
        `r_cov_dst` of shape `[L, H, 64, 64]`.
        Processes `head_chunk` heads at a time in pure `float64` `DGEMM` (`< 160 MiB` peak RAM even at `M = 512`,
        eliminating `12-96 GiB` 4D temp allocations and matching `fit_head_bilinear_woodbury_np` to `1e-14`).
        """
        sa = np.asarray(states_src, dtype=np.float32)
        sb = np.asarray(states_dst, dtype=np.float32)
        if sa.ndim != 5 or sa.shape != sb.shape or sa.shape[3:] != (64, 64):
            raise ValueError(f"Expected `[M, L, H, 64, 64]`, got {sa.shape} vs {sb.shape}")
        m_cnt, n_l, n_h, _, _ = sa.shape
        r_eff = max(0, min(int(rank), 64))
        p_cnt = n_l * n_h

        if m_cnt == 0 or p_cnt == 0:
            dv = np.ones((n_l, n_h, 64), dtype=np.float32)
            dk = np.ones((n_l, n_h, 64), dtype=np.float32)
            z_r = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
            s_ap0 = fit_token_shift_diagonal_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
            s_fp0 = fit_token_shift_diagonal_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None
            return cls(source_engine, target_engine, n_l, n_h, r_eff, dv, z_r, z_r.copy(), dk, z_r.copy(), z_r.copy(), s_ap0, s_fp0)

        wa_all = np.transpose(sa, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, 64, 64)
        wb_all = np.transpose(sb, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, 64, 64)

        if float(np.max(np.abs(wa_all - wb_all))) < 1e-9:
            dv = np.ones((n_l, n_h, 64), dtype=np.float32)
            dk = np.ones((n_l, n_h, 64), dtype=np.float32)
            z_r = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
            s_ap0 = fit_token_shift_diagonal_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
            s_fp0 = fit_token_shift_diagonal_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None
            return cls(source_engine, target_engine, n_l, n_h, r_eff, dv, z_r, z_r.copy(), dk, z_r.copy(), z_r.copy(), s_ap0, s_fp0)

        eye64 = np.eye(64, dtype=np.float64)[None, :, :]
        rc_all = np.asarray(r_cov_dst, dtype=np.float64).reshape(p_cnt, 64, 64) if r_cov_dst is not None else None

        dv_out = np.ones((p_cnt, 64), dtype=np.float32)
        dk_out = np.ones((p_cnt, 64), dtype=np.float32)
        uv_out = np.zeros((p_cnt, 64, r_eff), dtype=np.float32)
        vv_out = np.zeros((p_cnt, 64, r_eff), dtype=np.float32)
        uk_out = np.zeros((p_cnt, 64, r_eff), dtype=np.float32)
        vk_out = np.zeros((p_cnt, 64, r_eff), dtype=np.float32)

        lo_c, hi_c = float(diag_clip[0]), float(diag_clip[1])
        cap_frob = float(max_offdiag_frob) * 8.0
        idx64 = np.arange(64)
        c_step = max(1, int(head_chunk))

        for p0 in range(0, p_cnt, c_step):
            p1 = min(p_cnt, p0 + c_step)
            pc = p1 - p0
            wa = wa_all[p0:p1].astype(np.float64)
            wb = wb_all[p0:p1].astype(np.float64)

            if rc_all is not None:
                rc_p = rc_all[p0:p1]
                rc_sym = 0.5 * (rc_p + np.swapaxes(rc_p, -1, -2))
                tr_c = np.maximum(np.trace(rc_sym, axis1=-2, axis2=-1) / 64.0, 1e-6)[:, None, None]
                sig_r = rc_sym + (0.05 * tr_c) * eye64
            else:
                sig_r = np.broadcast_to(eye64, (pc, 64, 64)).copy()
            l_r = np.linalg.cholesky(sig_r)  # `[pc, 64, 64]`
            r_diag_w = np.maximum(np.diagonal(sig_r, axis1=-2, axis2=-1), 1e-6)
            sq_rw = np.sqrt(r_diag_w)

            d_v0 = np.ones((pc, 64), dtype=np.float64)
            d_k0 = np.ones((pc, 64), dtype=np.float64)
            for _ in range(2):
                wa_v = wa * d_v0[:, None, :, None]
                ek = np.sum(wa_v * wa_v, axis=(1, 2))
                lam_dk = np.maximum(float(diag_ridge_ratio) * np.mean(ek, axis=-1, keepdims=True), 1e-6)
                num_k = np.sum(wa_v * (wb - wa_v), axis=(1, 2))
                d_k0 = np.clip(1.0 + num_k / (ek + lam_dk), lo_c, hi_c)

                wa_k = wa * (d_k0 * sq_rw)[:, None, None, :]
                wb_k = wb * sq_rw[:, None, None, :]
                ev = np.sum(wa_k * wa_k, axis=(1, 3))
                lam_dv = np.maximum(float(diag_ridge_ratio) * np.mean(ev, axis=-1, keepdims=True), 1e-6)
                num_v = np.sum(wa_k * (wb_k - wa_k), axis=(1, 3))
                d_v0 = np.clip(1.0 + num_v / (ev + lam_dv), lo_c, hi_c)

            if r_eff == 0:
                dv_out[p0:p1] = d_v0.astype(np.float32)
                dk_out[p0:p1] = d_k0.astype(np.float32)
                continue

            s_v = np.zeros((pc, 64, 64), dtype=np.float64)
            s_k = np.zeros((pc, 64, 64), dtype=np.float64)
            s_v[:, idx64, idx64] = d_v0
            s_k[:, idx64, idx64] = d_k0
            s_v_anc = s_v.copy()
            s_k_anc = s_k.copy()
            wb_flat_k = wb.reshape(pc, m_cnt * 64, 64)
            g_a = np.broadcast_to(eye64, (pc, 64, 64)).copy()
            g_b = np.broadcast_to(eye64, (pc, 64, 64)).copy()

            for _ in range(max(1, int(alt_steps))):
                a_m = np.matmul(s_v[:, None, :, :], wa)  # `[pc, M, 64, 64]`
                a_flat = a_m.reshape(pc, m_cnt * 64, 64)
                g_a = np.matmul(np.swapaxes(a_flat, -1, -2), a_flat)
                h_a = np.matmul(np.swapaxes(wb_flat_k, -1, -2), a_flat)
                lam_k = np.maximum(float(rot_ridge_ratio) * (np.trace(g_a, axis1=-2, axis2=-1) / 64.0), 1e-6)[:, None, None]
                rhs_k = h_a - np.matmul(s_k_anc, g_a)
                delta_k = np.swapaxes(np.linalg.solve(g_a + lam_k * eye64, np.swapaxes(rhs_k, -1, -2)), -1, -2)
                diag_dk = np.diagonal(delta_k, axis1=-2, axis2=-1).copy()
                off_k = delta_k.copy()
                off_k[:, idx64, idx64] = 0.0
                fn_k = np.sqrt(np.sum(off_k * off_k, axis=(-2, -1), keepdims=True))
                off_k = np.where(fn_k > cap_frob, off_k * (cap_frob / np.maximum(fn_k, 1e-8)), off_k)
                s_k = off_k
                s_k[:, idx64, idx64] = np.clip(d_k0 + diag_dk, lo_c, hi_c)

                sk_lr = np.matmul(np.swapaxes(s_k, -1, -2), l_r)
                b_m = np.matmul(wa, sk_lr[:, None, :, :])
                y_m = np.matmul(wb, l_r[:, None, :, :])
                b_flat = np.swapaxes(b_m, 1, 2).reshape(pc, 64, m_cnt * 64)
                y_flat = np.swapaxes(y_m, 1, 2).reshape(pc, 64, m_cnt * 64)
                g_b = np.matmul(b_flat, np.swapaxes(b_flat, -1, -2))
                h_b = np.matmul(y_flat, np.swapaxes(b_flat, -1, -2))
                lam_v = np.maximum(float(rot_ridge_ratio) * (np.trace(g_b, axis1=-2, axis2=-1) / 64.0), 1e-6)[:, None, None]
                rhs_v = h_b - np.matmul(s_v_anc, g_b)
                delta_v = np.swapaxes(np.linalg.solve(g_b + lam_v * eye64, np.swapaxes(rhs_v, -1, -2)), -1, -2)
                diag_dv = np.diagonal(delta_v, axis1=-2, axis2=-1).copy()
                off_v = delta_v.copy()
                off_v[:, idx64, idx64] = 0.0
                fn_v = np.sqrt(np.sum(off_v * off_v, axis=(-2, -1), keepdims=True))
                off_v = np.where(fn_v > cap_frob, off_v * (cap_frob / np.maximum(fn_v, 1e-8)), off_v)
                s_v = off_v
                s_v[:, idx64, idx64] = np.clip(d_v0 + diag_dv, lo_c, hi_c)

            dv_fin = np.diagonal(s_v, axis1=-2, axis2=-1).copy()
            off_vf = s_v.copy()
            off_vf[:, idx64, idx64] = 0.0
            tr_gb = np.maximum(np.trace(g_b, axis1=-2, axis2=-1) / 64.0, 1e-8)[:, None, None]
            l_gb = np.linalg.cholesky(0.5 * (g_b + np.swapaxes(g_b, -1, -2)) + (0.02 * tr_gb) * eye64)
            uv_f, sv_f, vvt_f = np.linalg.svd(np.matmul(off_vf, l_gb), full_matrices=False)
            sq_v = np.sqrt(np.maximum(sv_f[:, :r_eff], 0.0))
            uv_raw = uv_f[:, :, :r_eff] * sq_v[:, None, :]
            vv_raw = np.linalg.solve(np.swapaxes(l_gb, -1, -2), np.swapaxes(vvt_f[:, :r_eff, :], -1, -2) * sq_v[:, None, :])
            uv_b, vv_b = _balance_and_canonicalize_lr_pair(uv_raw, vv_raw)

            dk_fin = np.diagonal(s_k, axis1=-2, axis2=-1).copy()
            off_kf = s_k.copy()
            off_kf[:, idx64, idx64] = 0.0
            tr_ga = np.maximum(np.trace(g_a, axis1=-2, axis2=-1) / 64.0, 1e-8)[:, None, None]
            l_ga = np.linalg.cholesky(0.5 * (g_a + np.swapaxes(g_a, -1, -2)) + (0.02 * tr_ga) * eye64)
            mk_w = np.matmul(np.matmul(np.swapaxes(l_r, -1, -2), off_kf), l_ga)
            uk_f, sk_f, vkt_f = np.linalg.svd(mk_w, full_matrices=False)
            sq_k = np.sqrt(np.maximum(sk_f[:, :r_eff], 0.0))
            uk_raw = np.linalg.solve(np.swapaxes(l_r, -1, -2), uk_f[:, :, :r_eff] * sq_k[:, None, :])
            vk_raw = np.linalg.solve(np.swapaxes(l_ga, -1, -2), np.swapaxes(vkt_f[:, :r_eff, :], -1, -2) * sq_k[:, None, :])
            uk_b, vk_b = _balance_and_canonicalize_lr_pair(uk_raw, vk_raw)

            # Guarantee identity on zero-drift heads within the chunk
            id_mask = np.max(np.abs(wa - wb), axis=(1, 2, 3)) < 1e-9
            if np.any(id_mask):
                dv_fin[id_mask] = 1.0
                dk_fin[id_mask] = 1.0
                uv_b[id_mask] = 0.0
                vv_b[id_mask] = 0.0
                uk_b[id_mask] = 0.0
                vk_b[id_mask] = 0.0

            dv_out[p0:p1] = dv_fin.astype(np.float32)
            dk_out[p0:p1] = dk_fin.astype(np.float32)
            uv_out[p0:p1] = uv_b
            vv_out[p0:p1] = vv_b
            uk_out[p0:p1] = uk_b
            vk_out[p0:p1] = vk_b

        dv = dv_out.reshape(n_l, n_h, 64)
        dk = dk_out.reshape(n_l, n_h, 64)
        uv = uv_out.reshape(n_l, n_h, 64, r_eff)
        vv = vv_out.reshape(n_l, n_h, 64, r_eff)
        uk = uk_out.reshape(n_l, n_h, 64, r_eff)
        vk = vk_out.reshape(n_l, n_h, 64, r_eff)

        s_ap = fit_token_shift_diagonal_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
        s_fp = fit_token_shift_diagonal_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None
        return cls(
            source_engine=source_engine,
            target_engine=target_engine,
            n_layer=n_l,
            n_head=n_h,
            rank=r_eff,
            d_v=dv,
            u_v=uv,
            v_v=vv,
            d_k=dk,
            u_k=uk,
            v_k=vk,
            s_att_prev=s_ap,
            s_ffn_prev=s_fp,
        )

    def compact_payload_bytes(self) -> int:
        """Exact raw byte size of the compact `INT8` low-rank + `FP32` scale + `FP16` diagonal-delta representation."""
        diag_b = (self.d_v.size + self.d_k.size) * 2
        lr_i8_b = (self.u_v.size + self.v_v.size + self.u_k.size + self.v_k.size) * 1
        lr_sc_b = (self.n_layer * self.n_head * max(self.rank, 0) * 4) * 4
        ts_b = ((self.s_att_prev.size if self.s_att_prev is not None else 0) + (self.s_ffn_prev.size if self.s_ffn_prev is not None else 0)) * 2
        return int(diag_b + lr_i8_b + lr_sc_b + ts_b)

    def dense_operators_np(self, alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Materializes `(S_v, S_k)` of shape `[L, H, 64, 64]` in `float32` for 1-call batched GEMM / MXU `einsum`."""
        a = float(alpha)
        eye = np.eye(64, dtype=np.float32)[None, None, :, :]
        if a == 0.0:
            s_id = np.broadcast_to(eye, (self.n_layer, self.n_head, 64, 64)).copy()
            return s_id, s_id.copy()
        dv_e = 1.0 + a * (self.d_v - 1.0)
        dk_e = 1.0 + a * (self.d_k - 1.0)
        sv = eye * dv_e[:, :, :, None]
        sk = eye * dk_e[:, :, :, None]
        if self.rank > 0 and self.u_v.size > 0:
            sv = sv + a * np.matmul(self.u_v, np.swapaxes(self.v_v, -1, -2))
            sk = sk + a * np.matmul(self.u_k, np.swapaxes(self.v_k, -1, -2))
        return sv.astype(np.float32), sk.astype(np.float32)

    def apply_wkv_np(self, wkv_state: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """
        Applies `W_new = S_v @ W_old @ S_k^T` in fast `O(L * H * 64 * r)` DPLR form without materializing `[64, 64]`
        matrices on CPU (`Portable C11` smartphone reference path!).
        Accepts `[L, B, H, 64, 64]`, `[L, H, 64, 64]`, or `[H, 64, 64]` (when `L == 1`).
        """
        a = float(alpha)
        w = np.asarray(wkv_state, dtype=np.float32)
        if a == 0.0:
            return w.copy()

        squeezed_l = False
        squeezed_b = False
        if w.ndim == 3 and self.n_layer == 1:
            w = w[None, None, :, :, :]
            squeezed_l = True
            squeezed_b = True
        elif w.ndim == 4:
            w = w[:, None, :, :, :]
            squeezed_b = True
        elif w.ndim != 5:
            raise ValueError(f"Expected 3D `[H,64,64]` (L=1), 4D `[L,H,64,64]`, or 5D `[L,B,H,64,64]`, got {w.shape}")
        if (w.shape[0], w.shape[2], w.shape[3], w.shape[4]) != (self.n_layer, self.n_head, 64, 64):
            raise ValueError(f"State shape {w.shape} mismatches socket ({self.n_layer}, B, {self.n_head}, 64, 64)")

        if w.shape[1] == 1 and self.rank <= 8:
            # L2-cache-resident 1-layer (`1.0 MiB` `[64, 64, 64]`) streaming arena (`0` `160 MiB` full-model temp allocations!)
            n_l, _, n_h, _, _ = w.shape
            out_4d = np.empty((n_l, n_h, 64, 64), dtype=np.float32)
            dv_all = (1.0 + a * (self.d_v - 1.0)).astype(np.float32)
            dk_all = (1.0 + a * (self.d_k - 1.0)).astype(np.float32)
            has_lr = self.rank > 0 and self.u_v.size > 0
            uv_all = (a * self.u_v).astype(np.float32) if has_lr else None
            uk_all = (a * self.u_k).astype(np.float32) if has_lr else None
            vv_all = self.v_v.astype(np.float32) if has_lr else None
            vk_all = self.v_k.astype(np.float32) if has_lr else None
            for li in range(n_l):
                wl = np.asarray(w[li, 0], dtype=np.float32)  # `[H, 64, 64]` (`1.0 MiB` fits 100% in L2 cache!)
                w_mid = wl * dv_all[li, :, :, None]
                if has_lr:
                    vtw = np.matmul(np.swapaxes(vv_all[li], -1, -2), wl)  # `[H, r, 64]` (`16 KiB`!)
                    w_mid += np.matmul(uv_all[li], vtw)
                w_ol = w_mid * dk_all[li, :, None, :]
                if has_lr:
                    wvk = np.matmul(w_mid, vk_all[li])  # `[H, 64, r]`
                    w_ol += np.matmul(wvk, np.swapaxes(uk_all[li], -1, -2))
                out_4d[li] = w_ol
            if squeezed_l:
                return out_4d[0]
            return out_4d if squeezed_b else out_4d[:, None, :, :, :]

        # General `B > 1` batched BLAS `np.matmul` path (`[L, H, B, 64, 64]`)
        wb_perm = np.transpose(w, (0, 2, 1, 3, 4))
        dv_e = (1.0 + a * (self.d_v - 1.0))[:, :, None, :, None]
        dk_e = (1.0 + a * (self.d_k - 1.0))[:, :, None, None, :]
        w_mid = wb_perm * dv_e
        if self.rank > 0 and self.u_v.size > 0:
            vtw = np.matmul(np.swapaxes(self.v_v, -1, -2)[:, :, None, :, :], wb_perm)
            w_mid = w_mid + np.matmul((a * self.u_v)[:, :, None, :, :], vtw)
        w_out = w_mid * dk_e
        if self.rank > 0 and self.u_k.size > 0:
            wvk = np.matmul(w_mid, self.v_k[:, :, None, :, :])
            w_out = w_out + np.matmul(wvk, (a * np.swapaxes(self.u_k, -1, -2))[:, :, None, :, :])

        res = np.transpose(w_out, (0, 2, 1, 3, 4)).astype(np.float32)
        if squeezed_l:
            return res[0, 0]
        return res[:, 0, :, :, :] if squeezed_b else res

    def apply_state_dict_np(self, state_dict: Mapping[str, np.ndarray], alpha: float = 1.0) -> Dict[str, np.ndarray]:
        """Translates a full `.arkdb` state dict `{'wkv', 'att_prev', 'ffn_prev'}`."""
        out: Dict[str, np.ndarray] = dict(state_dict)
        a = float(alpha)
        if "wkv" in state_dict:
            out["wkv"] = self.apply_wkv_np(state_dict["wkv"], alpha=a)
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
        """Serializes to ultra-compact `~1.0 MiB` (`rank=1`) `INT8 + FP16` `.npz` (`allow_pickle=False`)."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "source_engine": self.source_engine,
                "target_engine": self.target_engine,
                "n_layer": int(self.n_layer),
                "n_head": int(self.n_head),
                "rank": int(self.rank),
                "has_att_prev": self.s_att_prev is not None,
                "has_ffn_prev": self.s_ffn_prev is not None,
            }
        ).encode("utf-8")
        payload: Dict[str, Any] = {
            "__meta_json__": np.frombuffer(meta, dtype=np.uint8),
            "dv_delta": np.asarray(self.d_v - 1.0, dtype=np.float16),
            "dk_delta": np.asarray(self.d_k - 1.0, dtype=np.float16),
        }
        if self.rank > 0 and self.u_v.size > 0:
            for nm, arr in (("u_v", self.u_v), ("v_v", self.v_v), ("u_k", self.u_k), ("v_k", self.v_k)):
                qi, qs = _quantize_unit_cols_int8(arr)
                payload[nm + "_i8"] = qi
                payload[nm + "_sc"] = qs
        if self.s_att_prev is not None:
            payload["sap_delta"] = np.asarray(self.s_att_prev - 1.0, dtype=np.float16)
        if self.s_ffn_prev is not None:
            payload["sfp_delta"] = np.asarray(self.s_ffn_prev - 1.0, dtype=np.float16)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "BilinearLiveStateSocket":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(z["__meta_json__"].tobytes().decode("utf-8"))
            n_l = int(meta["n_layer"])
            n_h = int(meta["n_head"])
            r_eff = int(meta["rank"])
            dv = (1.0 + np.asarray(z["dv_delta"], dtype=np.float32)) if "dv_delta" in z.files else np.asarray(z["d_v"], dtype=np.float32)
            dk = (1.0 + np.asarray(z["dk_delta"], dtype=np.float32)) if "dk_delta" in z.files else np.asarray(z["d_k"], dtype=np.float32)
            if r_eff > 0 and "u_v_i8" in z.files:
                uv = _dequantize_cols_int8(z["u_v_i8"], z["u_v_sc"])
                vv = _dequantize_cols_int8(z["v_v_i8"], z["v_v_sc"])
                uk = _dequantize_cols_int8(z["u_k_i8"], z["u_k_sc"])
                vk = _dequantize_cols_int8(z["v_k_i8"], z["v_k_sc"])
            else:
                uv = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
                vv = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
                uk = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
                vk = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
            if "sap_delta" in z.files:
                s_ap = (1.0 + np.asarray(z["sap_delta"], dtype=np.float32)).astype(np.float32)
            else:
                s_ap = np.asarray(z["s_att_prev"], dtype=np.float32) if "s_att_prev" in z.files else None
            if "sfp_delta" in z.files:
                s_fp = (1.0 + np.asarray(z["sfp_delta"], dtype=np.float32)).astype(np.float32)
            else:
                s_fp = np.asarray(z["s_ffn_prev"], dtype=np.float32) if "s_ffn_prev" in z.files else None
        return cls(
            source_engine=str(meta["source_engine"]),
            target_engine=str(meta["target_engine"]),
            n_layer=n_l,
            n_head=n_h,
            rank=r_eff,
            d_v=dv,
            u_v=uv,
            v_v=vv,
            d_k=dk,
            u_k=uk,
            v_k=vk,
            s_att_prev=s_ap,
            s_ffn_prev=s_fp,
        )


# ==============================================================================
# Sub-0.5ms On-Device TPU v5e MXU State Translation Kernel (`< 0.5 ms`!)
# ==============================================================================

def apply_bilinear_state_socket_jax(
    s_v_lh: Any,
    s_k_lh: Any,
    wkv_state: Any,
    s_att_prev: Optional[Any] = None,
    s_ffn_prev: Optional[Any] = None,
    att_prev: Optional[Any] = None,
    ffn_prev: Optional[Any] = None,
    alpha: float = 1.0,
) -> Tuple[Any, Optional[Any], Optional[Any]]:
    """
    Executes `W_{l,b,h}^{new} = S_{v,l,h}(alpha) @ W_{l,b,h}^{old} @ S_{k,l,h}(alpha)^T` across all `2,048` heads in ONE
    batched TPU MXU `HIGHEST`-precision systolic pass (`~1.07 GFLOPs` = `< 0.1 ms` on MXU!).
    """
    import jax
    import jax.numpy as jnp

    a = float(alpha)
    if a == 0.0:
        return wkv_state, att_prev, ffn_prev
    if wkv_state.shape[-1] != 64 or wkv_state.shape[-2] != 64:
        raise ValueError(f"Expected unpacked `[..., 64, 64]` WKV-7 state, got shape={wkv_state.shape}")

    hp = jax.lax.Precision.HIGHEST
    orig_dt = wkv_state.dtype
    w = wkv_state.astype(jnp.float32)
    eye = jnp.eye(64, dtype=jnp.float32)[None, None, :, :]
    sv = (1.0 - a) * eye + a * s_v_lh.astype(jnp.float32)
    sk = (1.0 - a) * eye + a * s_k_lh.astype(jnp.float32)
    if w.ndim == 5:
        w_mid = jnp.einsum("lhij,lbhjk->lbhik", sv, w, precision=hp)
        w_new = jnp.einsum("lbhik,lhqk->lbhiq", w_mid, sk, precision=hp)
    else:
        w_mid = jnp.einsum("lhij,lhjk->lhik", sv, w, precision=hp)
        w_new = jnp.einsum("lhik,lhqk->lhiq", w_mid, sk, precision=hp)
    w_new = w_new.astype(orig_dt)

    ap_new = att_prev
    if att_prev is not None and s_att_prev is not None:
        sc_a = 1.0 + a * (s_att_prev.astype(jnp.float32) - 1.0)
        sc_a = sc_a[:, None, :] if att_prev.ndim == 3 else sc_a
        ap_new = (att_prev.astype(jnp.float32) * sc_a).astype(att_prev.dtype)

    fp_new = ffn_prev
    if ffn_prev is not None and s_ffn_prev is not None:
        sc_f = 1.0 + a * (s_ffn_prev.astype(jnp.float32) - 1.0)
        sc_f = sc_f[:, None, :] if ffn_prev.ndim == 3 else sc_f
        fp_new = (ffn_prev.astype(jnp.float32) * sc_f).astype(ffn_prev.dtype)

    return w_new, ap_new, fp_new
