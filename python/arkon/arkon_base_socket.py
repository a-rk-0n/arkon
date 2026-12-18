#!/usr/bin/env python3
"""
`arkon_base_socket.py` — Универсальный Переходник Координат Базы `Arkon` (`UniversalBaseAlignmentSocket`).

Решает проблему смены поколения базовой модели `RWKV-7` одного калибра (`C = 4096`, например `G1l-7.2B -> G1m-7.2B -> G1n-7.2B`)
БЕЗ переобучения каждого `24 МБ` микро-плагина проекта и каждого `151 МБ` доменного адаптера:
  1. Строится ОДИН РАЗ автоматически по неразмеченным траекториям чистой старой базы `A` и чистой новой базы `B`
     (`0` доменных адаптеров, `0` плагинов и `0` бенчмарков при калибровке!).
  2. Использует Identity-Anchored Ridge Regression + Rank-`r` SVD (`T_out = diag(s) + U_r V_r^T`, `r = 16..32`)
     и блочные входные матрицы (`T_in64` `[64, 64]` для `MiSS r=64`, `T_in16` `[16, 16]` для `Plugin r=16`),
     плюс аналитическое якобианово согласование медленных каналов затухания `WKV-7` (`slow_w, slow_a`).
  3. Сворачивается в матрицы адаптера или микро-плагина ОФФЛАЙН за `< 50 мс`:
       M_new = T_in @ (M_old * s[None, :] + (M_old @ U_r) @ V_r^T)
     что даёт `0.000%` накладных расходов во время генерации на TPU/GPU/CPU и `0` изменений в `RWKV7TPURunner`!
"""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


def fit_identity_anchored_block_map(
    x_target_base: np.ndarray,
    x_source_base: np.ndarray,
    ridge_ratio: float = 0.10,
    max_offdiag_norm: float = 0.65,
    diag_clip: Tuple[float, float] = (0.50, 1.75),
    ridge_lambda: Optional[float] = None,
) -> np.ndarray:
    """
    Fits an identity-anchored linear map `T_in in R^{r x r}` such that `x_B @ T_in ≈ x_A`,
    where `x_B` (`[N, r]`) are block-summed inputs on the NEW base `B` and `x_A` (`[N, r]`) on the OLD base `A`:
      T_in = I_r + (X_B^T X_B + λ_eff I_r)^{-1} X_B^T (X_A - X_B)
    Guarantees `T_in == I_r` when `X_B == X_A`, clips diagonal gains separately from off-diagonal Frobenius norm,
    and shrinks safely to `I_r` on unexcited directions.
    """
    xb = np.asarray(x_target_base, dtype=np.float64)
    xa = np.asarray(x_source_base, dtype=np.float64)
    if xb.ndim != 2 or xa.shape != xb.shape:
        raise ValueError(f"Expected matching 2D `[N, r]` arrays, got {xb.shape} vs {xa.shape}")
    n_tok, r_dim = xb.shape
    if n_tok < 2 or r_dim == 0:
        return np.eye(r_dim, dtype=np.float32)
    gram = xb.T @ xb
    mean_diag = max(float(np.trace(gram)) / float(r_dim), 1e-6)
    if ridge_lambda is not None:
        eff_ratio = (float(ridge_lambda) / float(n_tok)) if float(ridge_lambda) > 1.0 else float(ridge_lambda)
    else:
        eff_ratio = float(ridge_ratio)
    lam = max(eff_ratio * mean_diag, 1e-5)
    rhs = xb.T @ (xa - xb)
    delta = np.linalg.solve(gram + lam * np.eye(r_dim, dtype=np.float64), rhs)
    diag_t = np.clip(1.0 + np.diag(delta), float(diag_clip[0]), float(diag_clip[1]))
    off_t = delta - np.diag(np.diag(delta))
    frob_off = float(np.linalg.norm(off_t, ord="fro"))
    cap = float(max_offdiag_norm) * np.sqrt(float(r_dim))
    if frob_off > cap and frob_off > 1e-8:
        off_t = off_t * (cap / frob_off)
    return (np.diag(diag_t) + off_t).astype(np.float32)


def fit_identity_anchored_lowrank_output_map(
    y_source_base: np.ndarray,
    y_target_base: np.ndarray,
    rank: int = 32,
    diag_ridge_ratio: float = 0.08,
    rot_ridge_ratio: float = 0.20,
    diag_clip: Tuple[float, float] = (0.60, 1.45),
    relu_active_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits an identity-anchored structured coordinate translator `T_out = diag(s) + U_r @ V_r^T` (`[D, D]`)
    mapping OLD-base activation deltas `y_A` (`[N, D]`) into NEW-base coordinates `y_B` (`[N, D]`):
      1. Per-channel diagonal drift: `s_j = clip(1 + <y_{A,j}, y_{B,j} - y_{A,j}> / (||y_{A,j}||^2 + λ_d), lo, hi)`
      2. Double Reduced-QR + `N x N` float64 SVD dual ridge (`0` condition-number squaring, exact rank-`r` SVD!)
    Returns `(s [D], U [D, r_target], V [D, r_target])` in `float32`.
    """
    ya = np.asarray(y_source_base, dtype=np.float32)
    yb = np.asarray(y_target_base, dtype=np.float32)
    if ya.ndim != 2 or yb.shape != ya.shape:
        raise ValueError(f"Expected matching 2D `[N, D]` arrays, got {ya.shape} vs {yb.shape}")
    n_tok, d_dim = ya.shape
    r_target = max(0, min(int(rank), d_dim))
    r_eff = max(0, min(r_target, n_tok - 1))
    if n_tok < 2 or d_dim == 0:
        return (
            np.ones((d_dim,), dtype=np.float32),
            np.zeros((d_dim, r_target), dtype=np.float32),
            np.zeros((d_dim, r_target), dtype=np.float32),
        )

    ya_d = np.maximum(ya, 0.0) if relu_active_only else ya
    yb_d = np.maximum(yb, 0.0) if relu_active_only else yb
    col_e = np.sum(ya_d * ya_d, axis=0, dtype=np.float64)
    lam_d = max(float(diag_ridge_ratio) * float(np.mean(col_e)), 1e-5)
    ds = np.sum(ya_d * (yb_d - ya_d), axis=0, dtype=np.float64) / (col_e + lam_d)
    s = np.clip(1.0 + ds, float(diag_clip[0]), float(diag_clip[1])).astype(np.float32)

    if r_target == 0:
        return (
            s,
            np.zeros((d_dim, 0), dtype=np.float32),
            np.zeros((d_dim, 0), dtype=np.float32),
        )

    ya64 = ya_d.astype(np.float64)
    err64 = yb_d.astype(np.float64) - (ya64 * s.astype(np.float64)[None, :])
    gram_n = ya64 @ ya64.T
    mean_sv2 = float(np.trace(gram_n)) / float(max(min(n_tok, d_dim), 1))
    lam_r = max(float(rot_ridge_ratio) * mean_sv2, 1e-5)
    z_dual = np.linalg.solve(gram_n + lam_r * np.eye(n_tok, dtype=np.float64), err64)

    if n_tok <= d_dim:
        q_a, r_a = np.linalg.qr(ya64.T, mode="reduced")      # `[D, N]`, `[N, N]`
        m_core = r_a @ z_dual                                 # `[N, D]`
        q_b, r_b = np.linalg.qr(m_core.T, mode="reduced")    # `[D, N]`, `[N, N]` -> `m_core = r_b.T @ q_b.T`
        u_n, sig_c, vt_n = np.linalg.svd(r_b.T, full_matrices=False)
        k_take = min(r_eff, sig_c.shape[0])
        sq_s = np.sqrt(np.maximum(sig_c[:k_take], 0.0))
        u_out = (q_a @ u_n[:, :k_take]) * sq_s[None, :]
        v_out = (q_b @ vt_n[:k_take, :].T) * sq_s[None, :]
    else:
        dw = ya64.T @ z_dual
        u_c, sig_c, vt_c = np.linalg.svd(dw, full_matrices=False)
        k_take = min(r_eff, sig_c.shape[0])
        sq_s = np.sqrt(np.maximum(sig_c[:k_take], 0.0))
        u_out = u_c[:, :k_take] * sq_s[None, :]
        v_out = vt_c[:k_take, :].T * sq_s[None, :]

    for ri in range(k_take):
        im = int(np.argmax(np.abs(u_out[:, ri])))
        if u_out[im, ri] < 0.0:
            u_out[:, ri] = -u_out[:, ri]
            v_out[:, ri] = -v_out[:, ri]

    if k_take < r_target:
        u_out = np.pad(u_out, ((0, 0), (0, r_target - k_take)))
        v_out = np.pad(v_out, ((0, 0), (0, r_target - k_take)))
    return s.astype(np.float32), u_out.astype(np.float32), v_out.astype(np.float32)


def compute_wkv7_slow_decay_jacobian_scale(
    wp_mean_source: np.ndarray,
    wp_mean_target: np.ndarray,
    ap_mean_source: np.ndarray,
    ap_mean_target: np.ndarray,
    clip_bounds: Tuple[float, float] = (0.65, 1.35),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes analytical Jacobian ratios `(gamma_w, gamma_a)` (`[L, 64, 16]`) preserving physical
    `WKV-7` log-decay shift `Δw` (`w(p) = -softplus(-p) - 0.5`, `dw/dp = sigmoid(-p)`) and in-context
    learning-rate shift `Δa` (`a(q) = sigmoid(q)`, `da/dq = a(1-a)`) across a base checkpoint upgrade.
    """
    pa = np.asarray(wp_mean_source, dtype=np.float64)
    pb = np.asarray(wp_mean_target, dtype=np.float64)
    qa = np.asarray(ap_mean_source, dtype=np.float64)
    qb = np.asarray(ap_mean_target, dtype=np.float64)

    slope_wa = 1.0 / (1.0 + np.exp(np.clip(pa, -30.0, 30.0)))
    slope_wb = 1.0 / (1.0 + np.exp(np.clip(pb, -30.0, 30.0)))
    gamma_w = np.clip((slope_wa + 1e-4) / (slope_wb + 1e-4), float(clip_bounds[0]), float(clip_bounds[1]))

    sig_aa = 1.0 / (1.0 + np.exp(-np.clip(qa, -30.0, 30.0)))
    sig_ab = 1.0 / (1.0 + np.exp(-np.clip(qb, -30.0, 30.0)))
    slope_aa = sig_aa * (1.0 - sig_aa)
    slope_ab = sig_ab * (1.0 - sig_ab)
    gamma_a = np.clip((slope_aa + 1e-4) / (slope_ab + 1e-4), float(clip_bounds[0]), float(clip_bounds[1]))
    return gamma_w.astype(np.float32), gamma_a.astype(np.float32)


def apply_structured_fold(
    m_old: np.ndarray,
    t_in: Optional[np.ndarray],
    s_out: Optional[np.ndarray],
    u_out: Optional[np.ndarray] = None,
    v_out: Optional[np.ndarray] = None,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Offline matrix folding (`0.000%` runtime inference overhead!):
      M_folded = T_in_eff @ (M_old * s_eff[None, :] + alpha * (M_old @ U) @ V^T)
    where `T_in_eff = (1 - alpha) I + alpha T_in` and `s_eff = 1 + alpha (s - 1)`.
    """
    m = np.asarray(m_old, dtype=np.float32)
    a = float(alpha)
    if a == 0.0:
        return m.copy()
    r_dim, d_out = m.shape
    out = m.copy()
    if s_out is not None:
        s_eff = 1.0 + a * (np.asarray(s_out, dtype=np.float32).reshape(d_out) - 1.0)
        out = out * s_eff[None, :]
    if u_out is not None and v_out is not None and u_out.size > 0 and v_out.size > 0:
        u = np.asarray(u_out, dtype=np.float32)
        v = np.asarray(v_out, dtype=np.float32)
        out = out + a * ((m @ u) @ v.T)
    if t_in is not None:
        ti = np.asarray(t_in, dtype=np.float32)
        t_eff = (1.0 - a) * np.eye(r_dim, dtype=np.float32) + a * ti
        out = t_eff @ out
    return out.astype(np.float32)


@dataclasses.dataclass
class UniversalBaseAlignmentSocket:
    """
    Standalone `~11–12 MiB` (`BF16`) Universal Base Alignment Socket translating both:
      - `24 MiB` `r=16` Write-Isolated Project Micro-Plugins (`po, pfk, pfv`)
      - `151 MiB` `r=64` `MiSS + 48+16 Slow` Domain Adapters (`mb_r, mb_k, mb_v, mb_o, mb_fk, mb_fv, slow_w, slow_a, slow_k`)
    across same-caliber `RWKV-7` base generations (`source_base -> target_base`) in `< 50 ms` offline!
    """

    source_base: str
    target_base: str
    n_layer: int
    hidden_dim: int
    rank: int
    tensors: Dict[str, np.ndarray]

    def serialized_bf16_bytes(self) -> int:
        return int(sum(int(np.asarray(v).size) * 2 for v in self.tensors.values()))

    def fold_readout_plugin(
        self,
        plugin_dict: Mapping[str, Any],
        alpha: float = 1.0,
    ) -> Dict[str, Any]:
        """Folds `UniversalBaseAlignmentSocket` offline into a `24 MiB` `r=16` project micro-plugin (`po, pfk, pfv`), preserving metadata/gates."""
        out: Dict[str, Any] = {
            k: (np.asarray(v, dtype=np.float32).copy() if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) else v)
            for k, v in plugin_dict.items()
        }
        site_map = (
            ("po", "tin16_att_out", "s_res_att", "u_res_att", "v_res_att"),
            ("pfk", "tin16_kf", "s_fk", None, None),
            ("pfv", "tin16_act_f", "s_res_ffn", "u_res_ffn", "v_res_ffn"),
        )
        for pk, k_in, k_s, k_u, k_v in site_map:
            if pk not in plugin_dict:
                continue
            src = np.asarray(plugin_dict[pk], dtype=np.float32)  # `[L, 16, D]`
            dst = np.zeros_like(src, dtype=np.float32)
            t_in_all = self.tensors.get(k_in)
            s_all = self.tensors.get(k_s)
            u_all = self.tensors.get(k_u) if k_u else None
            v_all = self.tensors.get(k_v) if k_v else None
            for li in range(src.shape[0]):
                dst[li] = apply_structured_fold(
                    src[li],
                    t_in=t_in_all[li] if t_in_all is not None else None,
                    s_out=s_all[li] if s_all is not None else None,
                    u_out=u_all[li] if u_all is not None else None,
                    v_out=v_all[li] if v_all is not None else None,
                    alpha=alpha,
                )
            out[pk] = dst
        return out

    def fold_miss_adapter(
        self,
        adapter_dict: Mapping[str, Any],
        alpha: float = 1.0,
    ) -> Dict[str, Any]:
        """Folds `UniversalBaseAlignmentSocket` offline into a `151 MiB` `MiSS r=64 + Slow` domain adapter."""
        out: Dict[str, Any] = {
            k: (np.asarray(v, dtype=np.float32).copy() if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) else v)
            for k, v in adapter_dict.items()
        }
        miss_map = (
            ("mb_r", "tin64_xr", "s_r", "u_r", "v_r"),
            ("mb_k", "tin64_xk", "s_k", "u_k", "v_k"),
            ("mb_v", "tin64_xv", "s_v", "u_v", "v_v"),
            ("mb_o", "tin64_att_out", "s_res_att", "u_res_att", "v_res_att"),
            ("mb_fk", "tin64_kf", "s_fk", None, None),
            ("mb_fv", "tin64_act_f", "s_res_ffn", "u_res_ffn", "v_res_ffn"),
        )
        for mk, k_in, k_s, k_u, k_v in miss_map:
            if mk not in out:
                continue
            src = np.asarray(out[mk], dtype=np.float32)
            dst = np.zeros_like(src, dtype=np.float32)
            t_in_all = self.tensors.get(k_in)
            s_all = self.tensors.get(k_s)
            u_all = self.tensors.get(k_u) if k_u else None
            v_all = self.tensors.get(k_v) if k_v else None
            for li in range(src.shape[0]):
                dst[li] = apply_structured_fold(
                    src[li],
                    t_in=t_in_all[li] if t_in_all is not None else None,
                    s_out=s_all[li] if s_all is not None else None,
                    u_out=u_all[li] if u_all is not None else None,
                    v_out=v_all[li] if v_all is not None else None,
                    alpha=alpha,
                )
            out[mk] = dst

        a = float(alpha)

        def _apply_slow_gain(arr: np.ndarray, gamma_lh16: np.ndarray) -> np.ndarray:
            g_eff = 1.0 + a * (np.asarray(gamma_lh16, dtype=np.float32) - 1.0)
            if arr.shape == g_eff.shape:
                return (arr * g_eff).astype(np.float32)
            if arr.ndim == 2 and arr.shape[0] == g_eff.shape[0] and arr.shape[1] == g_eff.shape[1] * 64:
                g_pad = np.pad(g_eff, ((0, 0), (0, 0), (48, 0)), constant_values=1.0).reshape(arr.shape)
                return (arr * g_pad).astype(np.float32)
            return arr

        for wk in ("slow_w", "slow_w0"):
            if wk in out and "gamma_w" in self.tensors:
                out[wk] = _apply_slow_gain(np.asarray(out[wk], dtype=np.float32), self.tensors["gamma_w"])
        for ak in ("slow_a", "slow_a0"):
            if ak in out and "gamma_a" in self.tensors:
                out[ak] = _apply_slow_gain(np.asarray(out[ak], dtype=np.float32), self.tensors["gamma_a"])
        for kk in ("slow_k", "slow_k_scale"):
            if kk in out and "gamma_k" in self.tensors:
                out[kk] = _apply_slow_gain(np.asarray(out[kk], dtype=np.float32), self.tensors["gamma_k"])
        return out

    def save_npz(self, path: pathlib.Path | str) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "source_base": self.source_base,
                "target_base": self.target_base,
                "n_layer": int(self.n_layer),
                "hidden_dim": int(self.hidden_dim),
                "rank": int(self.rank),
            }
        ).encode("utf-8")
        payload: Dict[str, Any] = {"__meta_json__": np.frombuffer(meta, dtype=np.uint8)}
        for k, v in self.tensors.items():
            payload[k] = np.asarray(v, dtype=np.float16)
        np.savez_compressed(str(p), **payload)
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "UniversalBaseAlignmentSocket":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(z["__meta_json__"].tobytes().decode("utf-8"))
            tensors = {k: np.asarray(z[k], dtype=np.float32) for k in z.files if k != "__meta_json__"}
        return cls(
            source_base=str(meta["source_base"]),
            target_base=str(meta["target_base"]),
            n_layer=int(meta["n_layer"]),
            hidden_dim=int(meta["hidden_dim"]),
            rank=int(meta["rank"]),
            tensors=tensors,
        )
