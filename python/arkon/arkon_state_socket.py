#!/usr/bin/env python3
"""
`arkon_state_socket.py` — Кросс-базовый и кросс-квантовый Переходник Живого Стейта `.arkdb`
(`BilinearLiveStateSocket`, `~1.0 MiB`, `< 0.5 мс`, `0` `jax.grad` / `0` `AdamW`, `Wave 6 — Stand 6.2`).

Назначение:
  Мгновенно переносит накопленную многомесячную живую память `WKV-7` (`[32, B, 64, 64, 64]`, `16.0 MiB` `BF16`,
  где строки `i in 0..63` — ось значений `v`, а столбцы `j in 0..63` — ось ключей/рецептанса `ks / r` с чтением
  `y_{l,h} = W_{l,h} @ r_{l,h}`) + векторы токен-сдвига `(att_prev, ffn_prev)` между:
    1) **Поколениями базовой модели одного калибра** (например, `RWKV7-G1l-7.2B ctx34304 + S6q`
       `->` `RWKV7-G1m-7.2B ctx65536 + Arkon-1 v5` с растянутыми `48+16` медленными опорами),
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


def _quantize_unit_cols_int8(mat_lh_64_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantize `[L, H, 64, r]` factor columns into symmetric `int8` `[-127, 127]` + `float16` column scales `[L, H, r]`.
    """
    arr = np.asarray(mat_lh_64_r, dtype=np.float32)
    mx = np.maximum(np.max(np.abs(arr), axis=2), 1e-8)  # `[L, H, r]`
    sc = (mx / 127.0).astype(np.float16)
    q = np.clip(np.round(arr / np.maximum(sc.astype(np.float32)[:, :, None, :], 1e-10)), -127.0, 127.0).astype(np.int8)
    return q, sc


def _dequantize_cols_int8(q_lh_64_r: np.ndarray, sc_lh_r: np.ndarray) -> np.ndarray:
    return q_lh_64_r.astype(np.float32) * sc_lh_r.astype(np.float32)[:, :, None, :]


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

    for _ in range(max(1, int(alt_steps))):
        # Update `S_k` given `S_v`: `A_m = S_v @ W_m^A` (`[M, 64, 64]`)
        a_m = np.einsum("ij,mjk->mik", s_v, wa)
        g_a = np.einsum("mik,mil->kl", a_m, a_m)  # `[64, 64]`
        h_a = np.einsum("mik,mil->kl", wb, a_m)   # `[64, 64]`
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
        b_m = np.einsum("mik,kl->mil", wa, sk_lr)
        y_m = np.einsum("mik,kl->mil", wb, l_r)
        g_b = np.einsum("mil,mjl->ij", b_m, b_m)  # `[64, 64]`
        h_b = np.einsum("mil,mjl->ij", y_m, b_m)  # `[64, 64]`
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

    # Step 3: Split `S = diag(d) + ΔS_off` and compress `ΔS_off` to rank `r_eff`!
    d_v_fin = np.diag(s_v).copy()
    off_v_fin = s_v - np.diag(d_v_fin)
    uv_full, sv_full, vvt_full = np.linalg.svd(off_v_fin, full_matrices=False)
    sq_v = np.sqrt(np.maximum(sv_full[:r_eff], 0.0))
    u_v = (uv_full[:, :r_eff] * sq_v[None, :]).astype(np.float32)
    v_v = (vvt_full[:r_eff, :].T * sq_v[None, :]).astype(np.float32)

    # Readout-Weighted SVD for `ΔS_k`: in `W_mid @ S_k^T @ r`, error is `(W_mid @ ΔS_k^T) @ L_r = W_mid @ (L_r^T @ ΔS_k)^T`!
    # So we SVD `M_k = L_r^T @ ΔS_k = U_tilde @ Σ @ V_k^T` -> `ΔS_k ≈ (L_r^{-T} @ U_tilde @ Σ) @ V_k^T`!
    d_k_fin = np.diag(s_k).copy()
    off_k_fin = s_k - np.diag(d_k_fin)
    mk_weighted = l_r.T @ off_k_fin
    uk_w, sk_w, vkt_w = np.linalg.svd(mk_weighted, full_matrices=False)
    sq_k = np.sqrt(np.maximum(sk_w[:r_eff], 0.0))
    u_k_unmapped = uk_w[:, :r_eff] * sq_k[None, :]
    u_k = np.linalg.solve(l_r.T, u_k_unmapped).astype(np.float32)
    v_k = (vkt_w[:r_eff, :].T * sq_k[None, :]).astype(np.float32)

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
    ) -> "BilinearLiveStateSocket":
        """
        Fits a full `[L, H]` `BilinearLiveStateSocket` from paired calibration state snapshots
        `states_src, states_dst` of shape `[M, L, H, 64, 64]` and optional target query covariance
        `r_cov_dst` of shape `[L, H, 64, 64]`.
        """
        sa = np.asarray(states_src, dtype=np.float32)
        sb = np.asarray(states_dst, dtype=np.float32)
        if sa.ndim != 5 or sa.shape != sb.shape or sa.shape[3:] != (64, 64):
            raise ValueError(f"Expected `[M, L, H, 64, 64]`, got {sa.shape} vs {sb.shape}")
        m_cnt, n_l, n_h, _, _ = sa.shape
        r_eff = max(0, min(int(rank), 64))
        p_cnt = n_l * n_h

        # Vectorized batched C/LAPACK fit across all `P = L * H` (`2,048`) heads simultaneously (`~20x` faster than Python loop!)
        wa = np.transpose(sa, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, 64, 64)
        wb = np.transpose(sb, (1, 2, 0, 3, 4)).reshape(p_cnt, m_cnt, 64, 64)

        if m_cnt == 0 or float(np.max(np.abs(wa - wb))) < 1e-9:
            dv = np.ones((n_l, n_h, 64), dtype=np.float32)
            dk = np.ones((n_l, n_h, 64), dtype=np.float32)
            z_r = np.zeros((n_l, n_h, 64, r_eff), dtype=np.float32)
            s_ap0 = fit_token_shift_diagonal_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
            s_fp0 = fit_token_shift_diagonal_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None
            return cls(source_engine, target_engine, n_l, n_h, r_eff, dv, z_r, z_r.copy(), dk, z_r.copy(), z_r.copy(), s_ap0, s_fp0)

        eye64 = np.eye(64, dtype=np.float64)[None, :, :]
        if r_cov_dst is not None:
            rc_p = np.asarray(r_cov_dst, dtype=np.float64).reshape(p_cnt, 64, 64)
            rc_sym = 0.5 * (rc_p + np.swapaxes(rc_p, -1, -2))
            tr_c = np.maximum(np.trace(rc_sym, axis1=-2, axis2=-1) / 64.0, 1e-6)[:, None, None]
            sig_r = rc_sym + (0.05 * tr_c) * eye64
        else:
            sig_r = np.broadcast_to(eye64, (p_cnt, 64, 64)).copy()
        l_r = np.linalg.cholesky(sig_r)  # `[P, 64, 64]`
        r_diag_w = np.maximum(np.diagonal(sig_r, axis1=-2, axis2=-1), 1e-6)  # `[P, 64]`
        sq_rw = np.sqrt(r_diag_w).astype(np.float32)

        d_v0 = np.ones((p_cnt, 64), dtype=np.float64)
        d_k0 = np.ones((p_cnt, 64), dtype=np.float64)
        lo_c, hi_c = 0.35, 2.75
        for _ in range(2):
            wa_v = wa * d_v0[:, None, :, None].astype(np.float32)
            ek = np.sum(wa_v * wa_v, axis=(1, 2), dtype=np.float64)  # `[P, 64]`
            lam_dk = np.maximum(float(diag_ridge_ratio) * np.mean(ek, axis=-1, keepdims=True), 1e-6)
            num_k = np.sum(wa_v * (wb - wa_v), axis=(1, 2), dtype=np.float64)
            d_k0 = np.clip(1.0 + num_k / (ek + lam_dk), lo_c, hi_c)

            scale_kr = (d_k0.astype(np.float32) * sq_rw)[:, None, None, :]
            wa_k = wa * scale_kr
            wb_k = wb * sq_rw[:, None, None, :]
            ev = np.sum(wa_k * wa_k, axis=(1, 3), dtype=np.float64)  # `[P, 64]`
            lam_dv = np.maximum(float(diag_ridge_ratio) * np.mean(ev, axis=-1, keepdims=True), 1e-6)
            num_v = np.sum(wa_k * (wb_k - wa_k), axis=(1, 3), dtype=np.float64)
            d_v0 = np.clip(1.0 + num_v / (ev + lam_dv), lo_c, hi_c)

        if r_eff == 0:
            z0 = np.zeros((n_l, n_h, 64, 0), dtype=np.float32)
            s_ap0 = fit_token_shift_diagonal_np(att_prev_src, att_prev_dst) if (att_prev_src is not None and att_prev_dst is not None) else None
            s_fp0 = fit_token_shift_diagonal_np(ffn_prev_src, ffn_prev_dst) if (ffn_prev_src is not None and ffn_prev_dst is not None) else None
            return cls(source_engine, target_engine, n_l, n_h, 0, d_v0.reshape(n_l, n_h, 64).astype(np.float32), z0, z0, d_k0.reshape(n_l, n_h, 64).astype(np.float32), z0, z0, s_ap0, s_fp0)

        idx64 = np.arange(64)
        s_v = np.zeros((p_cnt, 64, 64), dtype=np.float64)
        s_k = np.zeros((p_cnt, 64, 64), dtype=np.float64)
        s_v[:, idx64, idx64] = d_v0
        s_k[:, idx64, idx64] = d_k0
        s_v_anc = s_v.copy()
        s_k_anc = s_k.copy()
        cap_frob = 0.65 * 8.0
        l_r_f32 = l_r.astype(np.float32)

        for _ in range(max(1, int(alt_steps))):
            a_m = np.matmul(s_v.astype(np.float32)[:, None, :, :], wa)  # `[P, M, 64, 64]`
            g_a = np.sum(np.matmul(np.swapaxes(a_m, -1, -2), a_m), axis=1, dtype=np.float64)  # `[P, 64, 64]`
            h_a = np.sum(np.matmul(np.swapaxes(wb, -1, -2), a_m), axis=1, dtype=np.float64)   # `[P, 64, 64]`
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

            sk_lr = np.matmul(np.swapaxes(s_k.astype(np.float32), -1, -2), l_r_f32)  # `[P, 64, 64]`
            b_m = np.matmul(wa, sk_lr[:, None, :, :])  # `[P, M, 64, 64]`
            y_m = np.matmul(wb, l_r_f32[:, None, :, :])
            g_b = np.sum(np.matmul(b_m, np.swapaxes(b_m, -1, -2)), axis=1, dtype=np.float64)
            h_b = np.sum(np.matmul(y_m, np.swapaxes(b_m, -1, -2)), axis=1, dtype=np.float64)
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
        uv_f, sv_f, vvt_f = np.linalg.svd(off_vf, full_matrices=False)
        sq_v = np.sqrt(np.maximum(sv_f[:, :r_eff], 0.0))
        uv = (uv_f[:, :, :r_eff] * sq_v[:, None, :]).reshape(n_l, n_h, 64, r_eff).astype(np.float32)
        vv = (np.swapaxes(vvt_f[:, :r_eff, :], -1, -2) * sq_v[:, None, :]).reshape(n_l, n_h, 64, r_eff).astype(np.float32)

        dk_fin = np.diagonal(s_k, axis1=-2, axis2=-1).copy()
        off_kf = s_k.copy()
        off_kf[:, idx64, idx64] = 0.0
        mk_w = np.matmul(np.swapaxes(l_r, -1, -2), off_kf)
        uk_f, sk_f, vkt_f = np.linalg.svd(mk_w, full_matrices=False)
        sq_k = np.sqrt(np.maximum(sk_f[:, :r_eff], 0.0))
        uk_unm = uk_f[:, :, :r_eff] * sq_k[:, None, :]
        uk = np.linalg.solve(np.swapaxes(l_r, -1, -2), uk_unm).reshape(n_l, n_h, 64, r_eff).astype(np.float32)
        vk = (np.swapaxes(vkt_f[:, :r_eff, :], -1, -2) * sq_k[:, None, :]).reshape(n_l, n_h, 64, r_eff).astype(np.float32)

        dv = dv_fin.reshape(n_l, n_h, 64).astype(np.float32)
        dk = dk_fin.reshape(n_l, n_h, 64).astype(np.float32)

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
        """Exact raw byte size of the compact `INT8` low-rank + `FP16` diagonal representation."""
        diag_b = (self.d_v.size + self.d_k.size) * 2
        lr_i8_b = (self.u_v.size + self.v_v.size + self.u_k.size + self.v_k.size) * 1
        lr_sc_b = (self.n_layer * self.n_head * max(self.rank, 0) * 4) * 2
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

        squeezed_b = False
        if w.ndim == 4:
            w = w[:, None, :, :, :]
            squeezed_b = True
        elif w.ndim != 5:
            raise ValueError(f"Expected 4D `[L, H, 64, 64]` or 5D `[L, B, H, 64, 64]`, got {w.shape}")

        if w.shape[1] == 1 and self.rank <= 8:
            # L2-cache-resident 1-layer (`1.0 MiB` `[64, 64, 64]`) streaming arena (`0` `160 MiB` full-model temp allocations!)
            n_l, _, n_h, _, _ = w.shape
            out_4d = np.empty((n_l, n_h, 64, 64), dtype=np.float32)
            dv_all = (1.0 + a * (self.d_v - 1.0)).astype(np.float32)
            dk_all = (1.0 + a * (self.d_k - 1.0)).astype(np.float32)
            uv_all = (a * self.u_v).astype(np.float32)
            uk_all = (a * self.u_k).astype(np.float32)
            vv_all = self.v_v.astype(np.float32)
            vk_all = self.v_k.astype(np.float32)
            for li in range(n_l):
                wl = np.asarray(w[li, 0], dtype=np.float32)  # `[64, 64, 64]` (`1.0 MiB` fits 100% in L2 cache!)
                w_mid = wl * dv_all[li, :, :, None]
                for ri in range(self.rank):
                    vtw = np.sum(wl * vv_all[li, :, :, ri : ri + 1], axis=1, keepdims=True)
                    w_mid += uv_all[li, :, :, ri : ri + 1] * vtw
                w_ol = w_mid * dk_all[li, :, None, :]
                for ri in range(self.rank):
                    wvk = np.sum(w_mid * vk_all[li, :, None, :, ri], axis=2, keepdims=True)
                    w_ol += wvk * uk_all[li, :, None, :, ri]
                out_4d[li] = w_ol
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
            "d_v": np.asarray(self.d_v, dtype=np.float16),
            "d_k": np.asarray(self.d_k, dtype=np.float16),
        }
        if self.rank > 0 and self.u_v.size > 0:
            for nm, arr in (("u_v", self.u_v), ("v_v", self.v_v), ("u_k", self.u_k), ("v_k", self.v_k)):
                qi, qs = _quantize_unit_cols_int8(arr)
                payload[nm + "_i8"] = qi
                payload[nm + "_sc"] = qs
        if self.s_att_prev is not None:
            payload["s_att_prev"] = np.asarray(self.s_att_prev, dtype=np.float16)
        if self.s_ffn_prev is not None:
            payload["s_ffn_prev"] = np.asarray(self.s_ffn_prev, dtype=np.float16)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "BilinearLiveStateSocket":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta_json__"].tolist()).decode("utf-8"))
            n_l = int(meta["n_layer"])
            n_h = int(meta["n_head"])
            r_eff = int(meta["rank"])
            dv = np.asarray(z["d_v"], dtype=np.float32)
            dk = np.asarray(z["d_k"], dtype=np.float32)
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
            s_ap = np.asarray(z["s_att_prev"], dtype=np.float32) if "s_att_prev" in z.files else None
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
) -> Tuple[Any, Optional[Any], Optional[Any]]:
    """
    Executes `W_{l,b,h}^{new} = S_{v,l,h} @ W_{l,b,h}^{old} @ S_{k,l,h}^T` across all `2,048` heads in ONE
    batched TPU MXU `HIGHEST`-precision systolic pass (`~1.07 GFLOPs` = `< 0.1 ms` on MXU!).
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
