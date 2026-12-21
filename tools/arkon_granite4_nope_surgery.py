#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tools/arkon_granite4_nope_surgery.py` — Surgical Hybrid-to-Recurrent Conversion of
`IBM Granite-4.0-H-Tiny` (`Apache-2.0`, 40 layers: 36 `Mamba-2 + 64-Expert MoE` + 4 `NoPE GQA`)
into a fully recurrent `O(1)`-state MoE engine (`0 B` attention KV-cache at any context length, `29.1973 MiB` `FP16` total state):
  - Keeps all `36` pretrained `Mamba-2 (d_state=128) + 64-Expert Shared/Routed MoE` layers 100% frozen;
  - Surgically replaces ONLY the `4` `NoPE GQA Attention` layers (`[5, 15, 25, 35]`, `C=1536`, `n_q=12`, `n_kv=4`,
    `d_head=128`) with `4` `RWKV-7 DPLR` Delta Layers (`12` heads x `[128 x 128]`):
      * Exact GQA unfolding (`W_r <- W_q`, `W_k <- repeat_interleave(W_k_gqa, 3)`, `W_v <- repeat_interleave(W_v_gqa, 3)`, `W_o <- W_o_gqa`);
      * Closed-form Woodbury Ridge readout calibration + variance matching `alpha = std(y_teach) / std(y_stud)`;
      * Includes both `Scalar Decay Control (a_t = 0)` and `Full RWKV-7 Vector Decay + Rank-1 Delta Erasure`
        to isolate the exact gain of delta-rule associative erasure on `Exact NIAH` and `MQAR-Fuzzy`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np


@dataclass
class TransplantedRWKV7DeltaLayer:
    """Parameters of 1 surgical `RWKV-7 DPLR` layer replacing a `Granite-4.0-H` `NoPE GQA` attention block."""

    layer_idx: int
    d_model: int
    n_heads: int
    head_dim: int
    w_r: np.ndarray          # [C, C]
    w_k: np.ndarray          # [C, C]
    w_v: np.ndarray          # [C, C]
    w_o: np.ndarray          # [C, C]
    w0: np.ndarray           # [H, D] log-log decay base
    a0: np.ndarray           # [H, D] in-context learning rate logit base
    k_k: np.ndarray          # [H, D] erasure key normalization scale
    k_a: np.ndarray          # [H, D] replacement key blend
    r_k: np.ndarray          # [H, D] direct diagonal bonus
    x_shift_mix: np.ndarray  # [5, C] token-shift mix for (r, k, v, w, a)
    out_scale: float         # variance-matched output scale


def compute_granite4_htiny_arkdb_bytes(
    n_mamba_layers: int = 36,
    mamba_n_heads: int = 48,
    mamba_d_head: int = 64,
    mamba_d_state: int = 128,
    mamba_d_conv: int = 4,
    n_rwkv_layers: int = 4,
    rwkv_n_heads: int = 12,
    rwkv_head_dim: int = 128,
    d_model: int = 1536,
    bytes_per_elem: int = 2,
) -> Dict[str, Any]:
    """
    Exact `O(1)` `.arkdb` state footprint of surgically converted `Granite-4.0-H-Tiny` (`0 B` KV-cache at any length):
      - 36 Mamba-2 SSM states `[48, 64, 128]` + conv rings `[3072 + 2*128, 3]`;
      - 4 RWKV-7 DPLR states `[12, 128, 128]` + token-shift `[1536]`.
    """
    mamba_ssm = n_mamba_layers * mamba_n_heads * mamba_d_head * mamba_d_state * bytes_per_elem
    conv_channels = mamba_n_heads * mamba_d_head + 2 * mamba_d_state
    mamba_conv = n_mamba_layers * conv_channels * max(0, mamba_d_conv - 1) * bytes_per_elem
    rwkv_wkv = n_rwkv_layers * rwkv_n_heads * rwkv_head_dim * rwkv_head_dim * bytes_per_elem
    rwkv_shift = n_rwkv_layers * d_model * bytes_per_elem
    total = int(mamba_ssm + mamba_conv + rwkv_wkv + rwkv_shift)
    return {
        "mamba_36_ssm_bytes": int(mamba_ssm),
        "mamba_36_conv_bytes": int(mamba_conv),
        "rwkv7_4_wkv_bytes": int(rwkv_wkv),
        "rwkv7_4_shift_bytes": int(rwkv_shift),
        "total_bytes": total,
        "total_mib": round(total / (1024.0 * 1024.0), 4),
        "kv_cache_bytes_at_128k": 0,
    }


def unfold_gqa_kv_projection_np(w_kv: np.ndarray, n_q_heads: int, n_kv_heads: int, head_dim: int) -> np.ndarray:
    """
    Unfolds GQA `W_k` or `W_v` of shape `[n_kv * head_dim, C]` into `[n_q * head_dim, C]`
    via exact head-group `repeat_interleave` (`12 / 4 = 3x` for `Granite-4.0-H-Tiny`).
    """
    w_f = np.asarray(w_kv, dtype=np.float32)
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads={n_q_heads} not divisible by n_kv_heads={n_kv_heads}")
    rep = n_q_heads // n_kv_heads
    c_in = w_f.shape[1]
    grouped = w_f.reshape(n_kv_heads, head_dim, c_in)
    expanded = np.repeat(grouped, repeats=rep, axis=0)
    return np.ascontiguousarray(expanded.reshape(n_q_heads * head_dim, c_in))


def transplant_nope_gqa_to_rwkv7_np(
    layer_idx: int,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    *,
    n_q_heads: int = 12,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    scalar_mamba_control: bool = False,
) -> TransplantedRWKV7DeltaLayer:
    """
    Initializes a transplanted `RWKV-7 DPLR` layer from a donor `NoPE GQA` attention layer.
    When `scalar_mamba_control=True`, disables rank-1 delta erasure (`a_t = 0`) and uses uniform head decay.
    """
    c_dim = int(w_q.shape[1])
    w_r_full = np.asarray(w_q, dtype=np.float32).copy()
    w_k_full = unfold_gqa_kv_projection_np(w_k, n_q_heads, n_kv_heads, head_dim)
    w_v_full = unfold_gqa_kv_projection_np(w_v, n_q_heads, n_kv_heads, head_dim)
    w_o_full = np.asarray(w_o, dtype=np.float32).copy()

    w0 = np.full((n_q_heads, head_dim), -5.8, dtype=np.float32)
    for h_i in range(n_q_heads):
        base_w = -3.6 - (4.2 * float(h_i) / max(float(n_q_heads - 1), 1.0))
        if scalar_mamba_control:
            w0[h_i, :] = base_w
        else:
            ch_ramp = np.linspace(0.35, -0.65, head_dim, dtype=np.float32)
            w0[h_i, :] = base_w + ch_ramp
            w0[h_i, (3 * head_dim) // 4 :] = base_w - 1.1

    a0 = np.full((n_q_heads, head_dim), -18.0 if scalar_mamba_control else -0.4, dtype=np.float32)
    k_k = np.ones((n_q_heads, head_dim), dtype=np.float32)
    k_a = np.full((n_q_heads, head_dim), 0.0 if scalar_mamba_control else 0.85, dtype=np.float32)
    r_k = np.full((n_q_heads, head_dim), 0.05, dtype=np.float32)
    x_mix = np.full((5, c_dim), 0.15, dtype=np.float32)

    return TransplantedRWKV7DeltaLayer(
        layer_idx=int(layer_idx),
        d_model=c_dim,
        n_heads=int(n_q_heads),
        head_dim=int(head_dim),
        w_r=w_r_full,
        w_k=w_k_full,
        w_v=w_v_full,
        w_o=w_o_full,
        w0=w0,
        a0=a0,
        k_k=k_k,
        k_a=k_a,
        r_k=r_k,
        x_shift_mix=x_mix,
        out_scale=1.0,
    )


def forward_transplanted_rwkv7_np(
    x_seq: np.ndarray,
    layer: TransplantedRWKV7DeltaLayer,
    init_state: Optional[np.ndarray] = None,
    prev_x: Optional[np.ndarray] = None,
    *,
    return_pre_wo: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs exact `RWKV-7 DPLR` recurrence (`S_t = S_{t-1}(diag(d_t) - k_hat (a_t * k_hat)^T) + v_t k_t^T`, `o_t = S_t r_t`).
    Returns `(y_out [T, C] or pre_wo [T, H*D], final_state [H, D, D], last_x [C])`.
    """
    x_f = np.asarray(x_seq, dtype=np.float32)
    t_len, c_dim = x_f.shape
    h_n, d_h = layer.n_heads, layer.head_dim

    p0 = np.zeros((1, c_dim), dtype=np.float32) if prev_x is None else np.asarray(prev_x, dtype=np.float32).reshape(1, c_dim)
    dx = np.concatenate([p0, x_f[:-1]], axis=0) - x_f

    r_all = ((x_f + dx * layer.x_shift_mix[0]) @ layer.w_r.T).reshape(t_len, h_n, d_h)
    k_all = ((x_f + dx * layer.x_shift_mix[1]) @ layer.w_k.T).reshape(t_len, h_n, d_h)
    v_all = ((x_f + dx * layer.x_shift_mix[2]) @ layer.w_v.T).reshape(t_len, h_n, d_h)

    d_vec = np.exp(-np.exp(layer.w0))
    a_vec = np.minimum(1.0 / (1.0 + np.exp(-layer.a0)), 0.98)

    kk_raw = k_all * layer.k_k[None, :, :]
    kk_nrm = np.maximum(np.linalg.norm(kk_raw, axis=-1, keepdims=True), 1e-6)
    kk_hat = kk_raw / kk_nrm
    k_write = (k_all / np.sqrt(float(d_h))) * (1.0 + (a_vec[None, :, :] - 1.0) * layer.k_a[None, :, :])

    st = np.zeros((h_n, d_h, d_h), dtype=np.float32) if init_state is None else np.asarray(init_state, dtype=np.float32).copy()
    pre_wo = np.zeros((t_len, h_n * d_h), dtype=np.float32)

    for ti in range(t_len):
        kt = kk_hat[ti]
        kw = k_write[ti]
        vt = v_all[ti]
        rt = r_all[ti]
        sa = -np.matmul(st, kt[:, :, None])[:, :, 0]
        st = (
            st * d_vec[:, None, :]
            + np.matmul(sa[:, :, None], (kt * a_vec)[:, None, :])
            + np.matmul(vt[:, :, None], kw[:, None, :])
        )
        yi = np.matmul(st, rt[:, :, None])[:, :, 0]
        rms = np.sqrt(np.mean(yi * yi, axis=-1, keepdims=True) + 1e-5)
        yi_norm = (yi / rms) + np.sum(rt * kw * layer.r_k, axis=-1, keepdims=True) * vt
        pre_wo[ti] = yi_norm.reshape(h_n * d_h)

    if return_pre_wo:
        return pre_wo, st, x_f[-1].copy()

    y_out = (pre_wo @ layer.w_o.T) * float(layer.out_scale)
    return y_out, st, x_f[-1].copy()


def calibrate_transplanted_wo_ridge_np(
    x_cal_seqs: np.ndarray,
    y_teacher_seqs: np.ndarray,
    layer: TransplantedRWKV7DeltaLayer,
    *,
    ridge_lambda: float = 1e-2,
) -> Tuple[TransplantedRWKV7DeltaLayer, Dict[str, float]]:
    """
    Closed-form Woodbury/Cholesky Ridge alignment of `W_o` + variance matching `alpha = std(y_teach)/std(y_stud)`
    so the transplanted `RWKV-7` delta layer matches the donor `NoPE GQA` residual distribution cleanly.
    """
    b_sz, t_len, c_dim = x_cal_seqs.shape
    pre_list = []
    for bi in range(b_sz):
        pw, _, _ = forward_transplanted_rwkv7_np(x_cal_seqs[bi], layer, return_pre_wo=True)
        pre_list.append(pw)
    z_mat = np.concatenate(pre_list, axis=0)
    y_tgt = y_teacher_seqs.reshape(b_sz * t_len, c_dim)

    mse_before = float(np.mean((z_mat @ layer.w_o.T - y_tgt) ** 2))
    z_scale = max(float(np.mean(z_mat * z_mat)), 1e-4)
    hd = z_mat.shape[1]
    gram = (z_mat.T @ z_mat) / float(z_mat.shape[0]) + float(ridge_lambda) * z_scale * np.eye(hd, dtype=np.float32)
    rhs = (z_mat.T @ y_tgt) / float(z_mat.shape[0])
    wo_t = np.linalg.solve(gram, rhs).astype(np.float32)
    y_pred = z_mat @ wo_t

    std_t = float(np.std(y_tgt)) + 1e-8
    std_s = float(np.std(y_pred)) + 1e-8
    alpha = float(np.clip(std_t / std_s, 0.25, 4.0))
    y_scaled = y_pred * alpha
    mse_after = float(np.mean((y_scaled - y_tgt) ** 2))
    cos_after = float(
        np.sum(y_scaled * y_tgt)
        / max(float(np.linalg.norm(y_scaled) * np.linalg.norm(y_tgt)), 1e-8)
    )

    updated = TransplantedRWKV7DeltaLayer(
        layer_idx=layer.layer_idx,
        d_model=layer.d_model,
        n_heads=layer.n_heads,
        head_dim=layer.head_dim,
        w_r=layer.w_r,
        w_k=layer.w_k,
        w_v=layer.w_v,
        w_o=np.ascontiguousarray(wo_t.T),
        w0=layer.w0,
        a0=layer.a0,
        k_k=layer.k_k,
        k_a=layer.k_a,
        r_k=layer.r_k,
        x_shift_mix=layer.x_shift_mix,
        out_scale=alpha,
    )
    return updated, {
        "mse_before": round(mse_before, 6),
        "mse_after": round(mse_after, 6),
        "cosine_vs_teacher": round(cos_after, 6),
        "variance_alpha": round(alpha, 5),
    }


__all__ = [
    "TransplantedRWKV7DeltaLayer",
    "compute_granite4_htiny_arkdb_bytes",
    "unfold_gqa_kv_projection_np",
    "transplant_nope_gqa_to_rwkv7_np",
    "forward_transplanted_rwkv7_np",
    "calibrate_transplanted_wo_ridge_np",
]
