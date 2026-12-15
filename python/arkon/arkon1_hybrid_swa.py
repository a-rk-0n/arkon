"""
`Arkon-1` (`ARK + O(N)`) Hybrid Architecture — Surgical Zero-Init `GQA-SWA-1024` Organ
(`tpu_pallas_wkv7/arkon1_hybrid_swa.py`).

`Arkon-1-7.2B` fuses three constant-memory `O(1)` neural organs into a single native linear-time
language & code reasoning architecture (`ctx65536+`, `56.21 MiB` total fixed state at ANY length):

  1. **Recurrent State-Space Backbone (`100%` of 32 layers, `32.00 MiB` BF16 state)**:
     `RWKV7-G1m-7.2B (ctx65536)` + `S6q` (`MiSS r=64` RLVR champion) generalized delta-rule `WKV-7`.
  2. **Surgical Zero-Init `GQA-SWA-1024` Verbatim Retrieval Micro-Heads (`4.00 MiB` BF16 ring buffer)**:
     Grafted in parallel onto normalized `ln1_x` at the two empirically softest `TimeMix` layers
     discovered by our 582-run 32-layer causal knockout X-ray (`docs/07_RWKV7_32Layer_Empirical_Passport_100pct.md`):
       - `L10` (`blocks.9`, `TimeMix KL = 0.0025` — #1 lowest in the 32-layer stack; early lexical/TZ reader)
       - `L16` (`blocks.15`, `TimeMix KL = 0.0044`, `Layer KL = 0.0109`; mid-stack schema & signature binder)
     Features:
       - `GQA 4:1` (`H_q = 16`, `H_kv = 4`, `d_h = 128` -> `2.00 MiB` BF16 circular KV ring buffer per layer!)
       - `Token-Shift` (`mu_q`, `mu_k`) for 1-step induction-head lookback without wasting an attention layer
       - `QK-RMSNorm` + exact `RoPE` (`theta = 10000.0`) baked into circular ring-buffer slots (`0` shifts/copies!)
       - Learned per-head `Attention Sink` (`sink_logit`, StreamingLLM / GPT-OSS style) so heads stay silent
         when no verbatim identifier copy is needed
       - Subspace warm-start of `W_q, W_k, W_v` from RWKV-7 `att.{receptance,key,value}` + **Exact `Zero-Init`
         `W_o = 0`** (`0.000000` logit perturbation vs the champion at Step 0, non-zero `dL/dW_o` on Step 1!).
  3. **Multi-Layer Sparse Plastic `ChannelMix` Fast-Weights (`20.21 MiB` BF16 state)**:
     Online Widrow-Hoff delta-rule `ΔS_t` on `L13, L16, L24, L32` (`rwkv7_plastic_channelmix.py`).

Supports NumPy, JAX (`TPU v5e-1` / `TPU v5e-8` MXU + `jax.grad` + `jax.checkpoint` + `lax.fori_loop`
ring decode), and PyTorch (`nn.Module`) with a unified `.npz` checkpoint format.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .rwkv7_plastic_channelmix import bf16_bits_to_fp32, fp32_to_bf16_bits

DEFAULT_ARKON1_SWA_LAYERS_1BASED: Tuple[int, ...] = (10, 16)
ARKON1_MODEL_FAMILY: str = "Arkon-1"
ARKON1_DEFAULT_MODEL_ID: str = "Arkon-1-7.2B"


@dataclasses.dataclass
class Arkon1Config:
    """Architectural specification for an `Arkon-1` hybrid model."""

    model_name: str = ARKON1_DEFAULT_MODEL_ID
    family: str = ARKON1_MODEL_FAMILY
    base_backbone: str = "rwkv7-g1m-7.2b-20261130-ctx65536"
    swa_layers_1based: Tuple[int, ...] = DEFAULT_ARKON1_SWA_LAYERS_1BASED
    hidden_size: int = 4096
    num_q_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    window_size: int = 1024
    landmark_slots: int = 0
    min_context_tokens: int = 0
    full_context_tokens: int = 0
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6
    sink_init: float = 2.0

    def __post_init__(self) -> None:
        self.swa_layers_1based = tuple(int(x) for x in self.swa_layers_1based)
        if self.num_q_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_q_heads and num_kv_heads must be positive")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.window_size <= 0:
            raise ValueError(f"window_size ({self.window_size}) must be positive")
        if self.landmark_slots < 0 or self.landmark_slots >= self.window_size:
            raise ValueError(f"landmark_slots ({self.landmark_slots}) must satisfy 0 <= landmark_slots < window_size ({self.window_size})")
        if self.min_context_tokens < 0 or self.full_context_tokens < 0:
            raise ValueError("min_context_tokens and full_context_tokens must be >= 0")

    def compute_context_gate(self, prompt_tokens: int, competing_schemas: int = 0) -> float:
        """
        Adaptive context-pressure gate `g_ctx in [0, 1]`:
          - Immediately `1.0` if `competing_schemas >= 2` (multi-table Core metadata TZ).
          - `1.0` when `full_context_tokens <= 0` or `full_context_tokens <= min_context_tokens` (un-gated mode).
          - `0.0` for short single-function algorithmic prompts (`prompt_tokens <= min_context_tokens`),
            linearly ramping to `1.0` at `prompt_tokens >= full_context_tokens`.
        """
        if int(competing_schemas) >= 2:
            return 1.0
        if self.full_context_tokens <= 0 or self.full_context_tokens <= self.min_context_tokens:
            return 1.0
        span = float(self.full_context_tokens - self.min_context_tokens)
        val = (float(prompt_tokens) - float(self.min_context_tokens)) / span
        return float(min(1.0, max(0.0, val)))

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def kv_groups(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    def memory_passport(self, wkv_layers: int = 32, plastic_bf16_bytes: int = 21_193_728) -> Dict[str, Any]:
        """Compute exact constant `O(1)` state & parameter memory footprint of `Arkon-1`."""
        n_swa = len(self.swa_layers_1based)
        ring_bf16_per_layer = 2 * self.window_size * self.num_kv_heads * self.head_dim * 2
        ring_bf16_total = n_swa * ring_bf16_per_layer
        wkv_bf16_total = wkv_layers * (self.hidden_size // 64) * 64 * 64 * 2
        wkv_fp32_total = wkv_layers * (self.hidden_size // 64) * 64 * 64 * 4
        params_per_layer = (
            self.hidden_size * self.q_dim  # w_q
            + self.hidden_size * self.kv_dim  # w_k
            + self.hidden_size * self.kv_dim  # w_v
            + self.q_dim * self.hidden_size  # w_o
            + 2 * self.hidden_size  # mu_q, mu_k
            + 2 * self.head_dim  # q_norm_w, k_norm_w
            + 2 * self.num_q_heads  # sink_logit, head_gain
        )
        total_swa_params = n_swa * params_per_layer
        total_state_bf16 = wkv_bf16_total + ring_bf16_total + plastic_bf16_bytes
        return {
            "model_name": self.model_name,
            "family": self.family,
            "base_backbone": self.base_backbone,
            "swa_layers_1based": list(self.swa_layers_1based),
            "window_size": self.window_size,
            "pinned_landmark_slots": self.landmark_slots,
            "sliding_ring_slots": self.window_size - self.landmark_slots,
            "gqa_ratio": f"{self.num_q_heads}:{self.num_kv_heads}",
            "swa_params_per_layer": params_per_layer,
            "swa_params_total": total_swa_params,
            "swa_weights_bf16_mib": round(total_swa_params * 2 / (1024 * 1024), 3),
            "swa_ring_buffer_bf16_mib": round(ring_bf16_total / (1024 * 1024), 3),
            "wkv7_state_bf16_mib": round(wkv_bf16_total / (1024 * 1024), 3),
            "wkv7_state_fp32_mib": round(wkv_fp32_total / (1024 * 1024), 3),
            "plastic_channelmix_bf16_mib": round(plastic_bf16_bytes / (1024 * 1024), 3),
            "total_constant_state_bf16_mib": round(total_state_bf16 / (1024 * 1024), 3),
            "total_constant_state_mixed_fp32wkv_mib": round((wkv_fp32_total + ring_bf16_total + plastic_bf16_bytes) / (1024 * 1024), 3),
        }


def _ortho_matrix_np(rng: np.random.Generator, rows: int, cols: int, scale: float = 1.0) -> np.ndarray:
    """Generate semi-orthogonal `float32` matrix `[rows, cols]` via QR decomposition."""
    tall = max(rows, cols)
    mat = rng.standard_normal((tall, min(rows, cols)), dtype=np.float32)
    q, r = np.linalg.qr(mat)
    diag_sign = np.where(np.diag(r) >= 0.0, 1.0, -1.0).astype(np.float32)
    q = q * diag_sign[None, :]
    out = q if rows >= cols else q.T
    return (out[:rows, :cols] * np.float32(scale)).astype(np.float32)


def _group_fold_projection_np(weight_out_in: np.ndarray, target_out_dim: int) -> np.ndarray:
    """
    Fold a pretrained RWKV-7 `[C_out, C_in]` matrix (`w_r`, `w_k`, or `w_v`) into `[C_in, target_out_dim]`
    while preserving per-channel variance (`sqrt(group)` scaling).
    """
    w = np.asarray(weight_out_in, dtype=np.float32)
    c_out, c_in = w.shape
    w_in_out = w.T  # [C_in, C_out]
    if c_out == target_out_dim:
        return np.ascontiguousarray(w_in_out)
    if c_out > target_out_dim and c_out % target_out_dim == 0:
        grp = c_out // target_out_dim
        folded = w_in_out.reshape(c_in, target_out_dim, grp).mean(axis=2) * math.sqrt(float(grp))
        return np.ascontiguousarray(folded, dtype=np.float32)
    return np.ascontiguousarray(w_in_out[:, :target_out_dim], dtype=np.float32)


def init_arkon1_swa_layer_np(
    cfg: Arkon1Config,
    layer_1based: int,
    *,
    rwkv_w_r_out_in: Optional[np.ndarray] = None,
    rwkv_w_k_out_in: Optional[np.ndarray] = None,
    rwkv_w_v_out_in: Optional[np.ndarray] = None,
    rwkv_x_r: Optional[np.ndarray] = None,
    rwkv_x_k: Optional[np.ndarray] = None,
    zero_init_head_gain: bool = False,
    seed: int = 20261206,
) -> Dict[str, np.ndarray]:
    """
    Initialize surgical `GQA-SWA-1024` parameters for one layer `layer_1based`.
    - Warm-starts `w_q, w_k, w_v` and `mu_q, mu_k` from the RWKV-7 layer's own `att.{r,k,v,x_r,x_k}`
      subspace when provided (otherwise semi-orthogonal init).
    - Sets `w_o = 0.0` (`Exact Zero-Init`) so Step 0 preserves `100.000%` bit-exact champion logits
      while yielding immediate non-zero `dL/dw_o` gradients on Step 1.
    """
    rng = np.random.Generator(np.random.PCG64(int(seed) + int(layer_1based) * 7919))
    c = cfg.hidden_size

    if rwkv_x_r is not None:
        mu_q = np.asarray(rwkv_x_r, dtype=np.float32).reshape(c).copy()
    else:
        mu_q = np.full((c,), 0.25, dtype=np.float32)

    if rwkv_x_k is not None:
        mu_k = np.asarray(rwkv_x_k, dtype=np.float32).reshape(c).copy()
    else:
        # Non-zero Token-Shift on K gives immediate 1-step induction-head lookback!
        mu_k = np.full((c,), 0.50, dtype=np.float32)

    if rwkv_w_r_out_in is not None:
        w_q = _group_fold_projection_np(rwkv_w_r_out_in, cfg.q_dim)
    else:
        w_q = _ortho_matrix_np(rng, c, cfg.q_dim, scale=1.0)

    if rwkv_w_k_out_in is not None:
        w_k = _group_fold_projection_np(rwkv_w_k_out_in, cfg.kv_dim)
    else:
        w_k = _ortho_matrix_np(rng, c, cfg.kv_dim, scale=1.0)

    if rwkv_w_v_out_in is not None:
        w_v = _group_fold_projection_np(rwkv_w_v_out_in, cfg.kv_dim)
    else:
        w_v = _ortho_matrix_np(rng, c, cfg.kv_dim, scale=1.0 / math.sqrt(float(c)))

    if zero_init_head_gain:
        # Flamingo-style smooth Zero-Init: small orthogonal W_o + exact 0.0 per-head gain
        # Eliminates AdamW Step-1 sign(grad) Frobenius shockwave across 8.39M W_o entries!
        w_o = _ortho_matrix_np(rng, cfg.q_dim, c, scale=0.02)
        head_gain = np.zeros((cfg.num_q_heads,), dtype=np.float32)
    else:
        # Classic LoRA-style Zero-Init output projection: Step-0 residual delta == 0.0!
        w_o = np.zeros((cfg.q_dim, c), dtype=np.float32)
        head_gain = np.ones((cfg.num_q_heads,), dtype=np.float32)
    q_norm_w = np.ones((cfg.head_dim,), dtype=np.float32)
    k_norm_w = np.ones((cfg.head_dim,), dtype=np.float32)
    sink_logit = np.full((cfg.num_q_heads,), float(cfg.sink_init), dtype=np.float32)

    return {
        "mu_q": mu_q,
        "mu_k": mu_k,
        "w_q": w_q,
        "w_k": w_k,
        "w_v": w_v,
        "w_o": w_o,
        "q_norm_w": q_norm_w,
        "k_norm_w": k_norm_w,
        "sink_logit": sink_logit,
        "head_gain": head_gain,
    }


def _rope_cos_sin_np(positions: np.ndarray, head_dim: int, theta: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `[..., head_dim // 2]` RoPE `(cos, sin)` tables in `float32`."""
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float32) / float(half)))
    angles = np.asarray(positions, dtype=np.float32)[..., None] * inv_freq
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply split-half RoPE rotation to `x` (`[..., n_heads, head_dim]`) with `cos, sin` (`[..., 1, half]`)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _rmsnorm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * weight


def init_arkon1_ring_state_np(
    cfg: Arkon1Config,
    batch_size: int = 1,
    dtype: Any = np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int32]:
    """Allocate constant `O(1)` circular KV ring-buffer state `(prev_x, ring_k, ring_v, ring_abs_pos, ring_pos)`."""
    prev_x = np.zeros((batch_size, cfg.hidden_size), dtype=np.float32)
    ring_k = np.zeros((batch_size, cfg.window_size, cfg.num_kv_heads, cfg.head_dim), dtype=dtype)
    ring_v = np.zeros((batch_size, cfg.window_size, cfg.num_kv_heads, cfg.head_dim), dtype=dtype)
    ring_abs_pos = np.full((cfg.window_size,), -1_000_000_000, dtype=np.int32)
    return prev_x, ring_k, ring_v, ring_abs_pos, np.int32(0)


def arkon1_swa_forward_np(
    ln1_x: np.ndarray,
    params: Mapping[str, np.ndarray],
    cfg: Arkon1Config,
    *,
    prev_x: Optional[np.ndarray] = None,
    start_pos: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reference NumPy causal `GQA-SWA` forward pass over `[B, T, C]`.
    Returns `(dx_swa [B, T, C], last_ln1_x [B, C])`.
    """
    x = np.asarray(ln1_x, dtype=np.float32)
    bsz, t_len, c_dim = x.shape
    p0 = np.zeros((bsz, c_dim), dtype=np.float32) if prev_x is None else np.asarray(prev_x, dtype=np.float32)
    prev_seq = np.concatenate([p0[:, None, :], x[:, :-1, :]], axis=1)
    xx = prev_seq - x

    xq = x + xx * params["mu_q"].astype(np.float32)
    xk = x + xx * params["mu_k"].astype(np.float32)

    hq, hkv, dh = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    grp = cfg.kv_groups

    q = (xq @ params["w_q"].astype(np.float32)).reshape(bsz, t_len, hq, dh)
    k = (xk @ params["w_k"].astype(np.float32)).reshape(bsz, t_len, hkv, dh)
    v = (x @ params["w_v"].astype(np.float32)).reshape(bsz, t_len, hkv, dh)

    q = _rmsnorm_np(q, params["q_norm_w"].astype(np.float32), cfg.rmsnorm_eps)
    k = _rmsnorm_np(k, params["k_norm_w"].astype(np.float32), cfg.rmsnorm_eps)

    pos = np.arange(start_pos, start_pos + t_len, dtype=np.int32)
    cos, sin = _rope_cos_sin_np(pos, dh, cfg.rope_theta)
    cos_b = cos[None, :, None, :]
    sin_b = sin[None, :, None, :]
    q_loc = _apply_rope_np(q, cos_b, sin_b)
    k_rot = _apply_rope_np(k, cos_b, sin_b)

    scale = np.float32(1.0 / math.sqrt(float(dh)))
    q_g = q_loc.reshape(bsz, t_len, hkv, grp, dh) * scale
    scores = np.einsum("btghd,bsgd->bghts", q_g, k_rot, optimize=True).reshape(bsz, hq, t_len, t_len)

    k_pin = int(cfg.landmark_slots)
    if k_pin > 0:
        pos_cap = np.minimum(pos, np.int32(cfg.window_size - 1))
        cos_p, sin_p = _rope_cos_sin_np(pos_cap, dh, cfg.rope_theta)
        q_pin = _apply_rope_np(q, cos_p[None, :, None, :], sin_p[None, :, None, :])
        q_pin_g = q_pin.reshape(bsz, t_len, hkv, grp, dh) * scale
        scores_pin = np.einsum("btghd,bsgd->bghts", q_pin_g, k_rot, optimize=True).reshape(bsz, hq, t_len, t_len)
        is_pin_col = (pos[None, :] < k_pin)
        scores = np.where(is_pin_col[None, None, :, :], scores_pin, scores)

    diff = pos[:, None] - pos[None, :]
    if k_pin > 0:
        valid = (diff >= 0) & ((pos[None, :] < k_pin) | (diff < (cfg.window_size - k_pin)))
    else:
        valid = (diff >= 0) & (diff < cfg.window_size)
    scores = np.where(valid[None, None, :, :], scores, np.float32(-1e30))

    sink_col = np.broadcast_to(
        params["sink_logit"].astype(np.float32)[None, :, None, None],
        (bsz, hq, t_len, 1),
    )
    logits_all = np.concatenate([scores, sink_col], axis=-1)
    logits_max = np.max(logits_all, axis=-1, keepdims=True)
    exp_all = np.exp(logits_all - logits_max)
    probs_all = exp_all / np.maximum(np.sum(exp_all, axis=-1, keepdims=True), 1e-12)
    probs = probs_all[..., :t_len].reshape(bsz, hkv, grp, t_len, t_len)

    ctx = np.einsum("bghts,bsgd->btghd", probs, v, optimize=True).reshape(bsz, t_len, hq, dh)
    ctx = ctx * params["head_gain"].astype(np.float32)[None, None, :, None]
    dx = ctx.reshape(bsz, t_len, cfg.q_dim) @ params["w_o"].astype(np.float32)
    if "ctx_gate" in params:
        dx = dx * np.asarray(params["ctx_gate"], dtype=np.float32).reshape(())
    return dx.astype(np.float32), x[:, -1, :]


def arkon1_swa_step_ring_np(
    ln1_x_t: np.ndarray,
    ring_state: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any],
    params: Mapping[str, np.ndarray],
    cfg: Arkon1Config,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int32]]:
    """
    Exact `O(1)` constant-memory circular ring-buffer step for single-token (`[B, C]` or `[B, 1, C]`) decode.
    Zero copies/shifts of the `W = 1024` buffer: RoPE is baked into `k_t` at absolute `ring_pos` on write,
    and slot `ring_pos % W` evicts specifically token `ring_pos - W`.
    """
    squeeze_t = ln1_x_t.ndim == 2
    x_t = np.asarray(ln1_x_t, dtype=np.float32)
    if not squeeze_t:
        if x_t.shape[1] != 1:
            raise ValueError(f"arkon1_swa_step_ring_np expects T=1, got shape {x_t.shape}")
        x_t = x_t[:, 0, :]

    prev_x, ring_k, ring_v, ring_abs_pos, ring_pos = ring_state
    pos_int = int(ring_pos)
    bsz, _ = x_t.shape
    hq, hkv, dh, w_sz = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.window_size
    grp = cfg.kv_groups

    xx = prev_x.astype(np.float32) - x_t
    xq = x_t + xx * params["mu_q"].astype(np.float32)
    xk = x_t + xx * params["mu_k"].astype(np.float32)

    q_t = (xq @ params["w_q"].astype(np.float32)).reshape(bsz, hq, dh)
    k_t = (xk @ params["w_k"].astype(np.float32)).reshape(bsz, hkv, dh)
    v_t = (x_t @ params["w_v"].astype(np.float32)).reshape(bsz, hkv, dh)

    q_norm = _rmsnorm_np(q_t, params["q_norm_w"].astype(np.float32), cfg.rmsnorm_eps)
    k_t = _rmsnorm_np(k_t, params["k_norm_w"].astype(np.float32), cfg.rmsnorm_eps)

    cos, sin = _rope_cos_sin_np(np.asarray([pos_int], dtype=np.int32), dh, cfg.rope_theta)
    cos_s = cos[:, None, :]  # [1, 1, half]
    sin_s = sin[:, None, :]
    q_t = _apply_rope_np(q_norm, cos_s, sin_s)
    k_t = _apply_rope_np(k_t, cos_s, sin_s)

    k_pin = int(cfg.landmark_slots)
    if k_pin > 0:
        slot = pos_int if pos_int < k_pin else (k_pin + ((pos_int - k_pin) % (w_sz - k_pin)))
    else:
        slot = pos_int % w_sz
    new_ring_k = ring_k.copy()
    new_ring_v = ring_v.copy()
    new_abs_pos = ring_abs_pos.copy()
    new_ring_k[:, slot, :, :] = k_t.astype(ring_k.dtype)
    new_ring_v[:, slot, :, :] = v_t.astype(ring_v.dtype)
    new_abs_pos[slot] = np.int32(pos_int)
    new_pos = np.int32(pos_int + 1)

    scale = np.float32(1.0 / math.sqrt(float(dh)))
    q_g = q_t.reshape(bsz, hkv, grp, dh) * scale
    rk_f32 = new_ring_k.astype(np.float32)
    rv_f32 = new_ring_v.astype(np.float32)
    if k_pin > 0:
        pos_cap = min(pos_int, w_sz - 1)
        cos_p, sin_p = _rope_cos_sin_np(np.asarray([pos_cap], dtype=np.int32), dh, cfg.rope_theta)
        q_pin = _apply_rope_np(q_norm, cos_p[:, None, :], sin_p[:, None, :])
        q_pin_g = q_pin.reshape(bsz, hkv, grp, dh) * scale
        sc_pin = np.einsum("bghd,bsgd->bghs", q_pin_g, rk_f32[:, :k_pin], optimize=True)
        sc_loc = np.einsum("bghd,bsgd->bghs", q_g, rk_f32[:, k_pin:], optimize=True)
        scores = np.concatenate([sc_pin, sc_loc], axis=-1).reshape(bsz, hq, w_sz)
        age = pos_int - new_abs_pos
        valid_mask = (new_abs_pos >= 0) & (age >= 0) & ((new_abs_pos < k_pin) | (age < (w_sz - k_pin)))
    else:
        scores = np.einsum("bghd,bsgd->bghs", q_g, rk_f32, optimize=True).reshape(bsz, hq, w_sz)
        age = pos_int - new_abs_pos
        valid_mask = (new_abs_pos >= 0) & (age >= 0) & (age < w_sz)
    scores = np.where(valid_mask[None, None, :], scores, np.float32(-1e30))

    sink_col = np.broadcast_to(params["sink_logit"].astype(np.float32)[None, :, None], (bsz, hq, 1))
    logits_all = np.concatenate([scores, sink_col], axis=-1)
    logits_max = np.max(logits_all, axis=-1, keepdims=True)
    exp_all = np.exp(logits_all - logits_max)
    probs_all = exp_all / np.maximum(np.sum(exp_all, axis=-1, keepdims=True), 1e-12)
    probs = probs_all[..., :w_sz].reshape(bsz, hkv, grp, w_sz)

    ctx = np.einsum("bghs,bsgd->bghd", probs, rv_f32, optimize=True).reshape(bsz, hq, dh)
    ctx = ctx * params["head_gain"].astype(np.float32)[None, :, None]
    dx_t = ctx.reshape(bsz, cfg.q_dim) @ params["w_o"].astype(np.float32)
    if "ctx_gate" in params:
        dx_t = dx_t * np.asarray(params["ctx_gate"], dtype=np.float32).reshape(())
    if not squeeze_t:
        dx_t = dx_t[:, None, :]
    return dx_t.astype(np.float32), (x_t, new_ring_k, new_ring_v, new_abs_pos, new_pos)


def arkon1_swa_chunk_with_ring_np(
    ln1_x: np.ndarray,
    ring_state: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any],
    params: Mapping[str, np.ndarray],
    cfg: Arkon1Config,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int32]]:
    """
    Unified arbitrary-chunk (`T >= 1`) `GQA-SWA` with `O(1)` ring-buffer continuity.
    Identical across any split of `[B, T_total, C]` into chunks (`[64, 64, 1, 1, ...]`).
    """
    x = np.asarray(ln1_x, dtype=np.float32)
    if x.shape[1] == 1:
        return arkon1_swa_step_ring_np(x, ring_state, params, cfg)

    prev_x, ring_k, ring_v, ring_abs_pos, ring_pos = ring_state
    pos0 = int(ring_pos)
    bsz, t_len, _ = x.shape
    hq, hkv, dh, w_sz = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.window_size
    grp = cfg.kv_groups

    prev_seq = np.concatenate([prev_x.astype(np.float32)[:, None, :], x[:, :-1, :]], axis=1)
    xx = prev_seq - x
    xq = x + xx * params["mu_q"].astype(np.float32)
    xk = x + xx * params["mu_k"].astype(np.float32)

    q_norm = _rmsnorm_np((xq @ params["w_q"].astype(np.float32)).reshape(bsz, t_len, hq, dh), params["q_norm_w"].astype(np.float32), cfg.rmsnorm_eps)
    k = _rmsnorm_np((xk @ params["w_k"].astype(np.float32)).reshape(bsz, t_len, hkv, dh), params["k_norm_w"].astype(np.float32), cfg.rmsnorm_eps)
    v = (x @ params["w_v"].astype(np.float32)).reshape(bsz, t_len, hkv, dh)

    chunk_pos = np.arange(pos0, pos0 + t_len, dtype=np.int32)
    cos, sin = _rope_cos_sin_np(chunk_pos, dh, cfg.rope_theta)
    q = _apply_rope_np(q_norm, cos[None, :, None, :], sin[None, :, None, :])
    k = _apply_rope_np(k, cos[None, :, None, :], sin[None, :, None, :])

    k_all = np.concatenate([ring_k.astype(np.float32), k], axis=1)
    v_all = np.concatenate([ring_v.astype(np.float32), v], axis=1)
    p_all = np.concatenate([ring_abs_pos, chunk_pos], axis=0)  # [W + T]

    scale = np.float32(1.0 / math.sqrt(float(dh)))
    q_g = q.reshape(bsz, t_len, hkv, grp, dh) * scale
    scores = np.einsum("btghd,bsgd->bghts", q_g, k_all, optimize=True).reshape(bsz, hq, t_len, w_sz + t_len)

    k_pin = int(cfg.landmark_slots)
    age = chunk_pos[:, None] - p_all[None, :]  # [T, W + T]
    if k_pin > 0:
        # Mask out duplicate positions when pinned tokens in `ring_k[:k_pin]` also appear in `chunk_pos`?
        # Since `chunk_pos = [pos0 .. pos0+T-1]` only adds NEW positions >= pos0 > max(ring_abs_pos), `p_all` has strictly unique valid positions!
        pos_cap = np.minimum(chunk_pos, np.int32(w_sz - 1))
        cos_p, sin_p = _rope_cos_sin_np(pos_cap, dh, cfg.rope_theta)
        q_pin = _apply_rope_np(q_norm, cos_p[None, :, None, :], sin_p[None, :, None, :])
        q_pin_g = q_pin.reshape(bsz, t_len, hkv, grp, dh) * scale
        scores_pin = np.einsum("btghd,bsgd->bghts", q_pin_g, k_all, optimize=True).reshape(bsz, hq, t_len, w_sz + t_len)
        is_pin_col = (p_all[None, :] >= 0) & (p_all[None, :] < k_pin)
        scores = np.where(is_pin_col[None, None, :, :], scores_pin, scores)
        valid = (p_all[None, :] >= 0) & (age >= 0) & ((p_all[None, :] < k_pin) | (age < (w_sz - k_pin)))
    else:
        valid = (p_all[None, :] >= 0) & (age >= 0) & (age < w_sz)
    scores = np.where(valid[None, None, :, :], scores, np.float32(-1e30))

    sink_col = np.broadcast_to(params["sink_logit"].astype(np.float32)[None, :, None, None], (bsz, hq, t_len, 1))
    logits_all = np.concatenate([scores, sink_col], axis=-1)
    logits_max = np.max(logits_all, axis=-1, keepdims=True)
    exp_all = np.exp(logits_all - logits_max)
    probs_all = exp_all / np.maximum(np.sum(exp_all, axis=-1, keepdims=True), 1e-12)
    probs = probs_all[..., : (w_sz + t_len)].reshape(bsz, hkv, grp, t_len, w_sz + t_len)

    ctx = np.einsum("bghts,bsgd->btghd", probs, v_all, optimize=True).reshape(bsz, t_len, hq, dh)
    ctx = ctx * params["head_gain"].astype(np.float32)[None, None, :, None]
    dx = ctx.reshape(bsz, t_len, cfg.q_dim) @ params["w_o"].astype(np.float32)
    if "ctx_gate" in params:
        dx = dx * np.asarray(params["ctx_gate"], dtype=np.float32).reshape(())

    new_rk = ring_k.copy()
    new_rv = ring_v.copy()
    new_ap = ring_abs_pos.copy()
    if k_pin > 0:
        ring_span = w_sz - k_pin
        pin_end = max(0, min(t_len, k_pin - pos0))
        tail_start = max(pin_end, t_len - ring_span)
        write_indices = list(range(0, pin_end)) + list(range(tail_start, t_len))
        for idx in write_indices:
            p_abs = pos0 + idx
            sl = p_abs if p_abs < k_pin else (k_pin + ((p_abs - k_pin) % ring_span))
            new_rk[:, sl, :, :] = k[:, idx, :, :].astype(ring_k.dtype)
            new_rv[:, sl, :, :] = v[:, idx, :, :].astype(ring_v.dtype)
            new_ap[sl] = np.int32(p_abs)
    else:
        tail_start = max(0, t_len - w_sz)
        for idx in range(tail_start, t_len):
            p_abs = pos0 + idx
            sl = p_abs % w_sz
            new_rk[:, sl, :, :] = k[:, idx, :, :].astype(ring_k.dtype)
            new_rv[:, sl, :, :] = v[:, idx, :, :].astype(ring_v.dtype)
            new_ap[sl] = np.int32(p_abs)
    return dx.astype(np.float32), (x[:, -1, :], new_rk, new_rv, new_ap, np.int32(pos0 + t_len))


# ---------------------------------------------------------------------------
# JAX / Google TPU (`v5e-1` / `v5e-8` MXU + `jax.grad` + `lax.fori_loop`) Backend
# ---------------------------------------------------------------------------


def _rope_cos_sin_jax(positions: Any, head_dim: int, theta: float = 10000.0) -> Tuple[Any, Any]:
    import jax.numpy as jnp

    half = head_dim // 2
    inv_freq = 1.0 / (jnp.float32(theta) ** (jnp.arange(0, half, dtype=jnp.float32) / jnp.float32(half)))
    angles = positions.astype(jnp.float32)[..., None] * inv_freq
    return jnp.cos(angles), jnp.sin(angles)


def _apply_rope_jax(x: Any, cos: Any, sin: Any) -> Any:
    import jax.numpy as jnp

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _rmsnorm_jax(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    import jax.numpy as jnp
    from jax import lax

    xf = x.astype(jnp.float32)
    ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return xf * lax.rsqrt(ms + jnp.float32(eps)) * weight.astype(jnp.float32)


def init_arkon1_ring_state_jax(
    cfg: Arkon1Config,
    batch_size: int = 1,
    dtype: Any = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Allocate on-device TPU circular KV ring-buffer state `(prev_x, ring_k, ring_v, ring_abs_pos, ring_pos)`."""
    import jax.numpy as jnp

    dt = jnp.bfloat16 if dtype is None else dtype
    prev_x = jnp.zeros((batch_size, cfg.hidden_size), dtype=dt)
    ring_k = jnp.zeros((batch_size, cfg.window_size, cfg.num_kv_heads, cfg.head_dim), dtype=dt)
    ring_v = jnp.zeros((batch_size, cfg.window_size, cfg.num_kv_heads, cfg.head_dim), dtype=dt)
    ring_abs_pos = jnp.full((cfg.window_size,), -1_000_000_000, dtype=jnp.int32)
    ring_pos = jnp.int32(0)
    return prev_x, ring_k, ring_v, ring_abs_pos, ring_pos


def arkon1_swa_forward_jax(
    ln1_x: Any,
    params: Mapping[str, Any],
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    window_size: int = 1024,
    landmark_slots: int = 0,
    rope_theta: float = 10000.0,
    rmsnorm_eps: float = 1e-6,
    prev_x: Optional[Any] = None,
    start_pos: Any = 0,
) -> Tuple[Any, Any]:
    """
    Differentiable TPU MXU causal `GQA-SWA` forward pass (`[B, T, C] -> (dx_swa_f32 [B, T, C], last_x)`).
    Executes projections on MXU in `ln1_x.dtype` (`bfloat16` or `float32`) and softmax/RoPE in `float32`.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    bsz, t_len, c_dim = ln1_x.shape
    dt = ln1_x.dtype
    hq = int(num_q_heads)
    hkv = int(num_kv_heads)
    dh = int(head_dim)
    grp = hq // hkv
    q_dim = hq * dh

    p0 = jnp.zeros((bsz, c_dim), dtype=dt) if prev_x is None else prev_x.astype(dt)
    prev_seq = jnp.concatenate([p0[:, None, :], ln1_x[:, :-1, :]], axis=1)
    xx = (prev_seq.astype(jnp.float32) - ln1_x.astype(jnp.float32))

    xq = (ln1_x.astype(jnp.float32) + xx * params["mu_q"].astype(jnp.float32)).astype(dt)
    xk = (ln1_x.astype(jnp.float32) + xx * params["mu_k"].astype(jnp.float32)).astype(dt)

    q_raw = lax.dot_general(
        xq, params["w_q"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hq, dh)
    k_raw = lax.dot_general(
        xk, params["w_k"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hkv, dh)
    v = lax.dot_general(
        ln1_x, params["w_v"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hkv, dh)

    q_norm = _rmsnorm_jax(q_raw, params["q_norm_w"], rmsnorm_eps)
    k = _rmsnorm_jax(k_raw, params["k_norm_w"], rmsnorm_eps)

    pos = jnp.asarray(start_pos, dtype=jnp.int32) + jnp.arange(t_len, dtype=jnp.int32)
    cos, sin = _rope_cos_sin_jax(pos, dh, rope_theta)
    cos_b = cos[None, :, None, :]
    sin_b = sin[None, :, None, :]
    q = _apply_rope_jax(q_norm, cos_b, sin_b)
    k = _apply_rope_jax(k, cos_b, sin_b)

    scale = jnp.float32(1.0 / math.sqrt(float(dh)))
    q_g = (q.reshape(bsz, t_len, hkv, grp, dh) * scale).astype(dt)
    k_dt = k.astype(dt)
    scores = jnp.einsum("btghd,bsgd->bghts", q_g, k_dt, preferred_element_type=jnp.float32).reshape(
        bsz, hq, t_len, t_len
    )

    k_pin = int(landmark_slots)
    diff = pos[:, None] - pos[None, :]
    if k_pin > 0:
        pos_cap = jnp.minimum(pos, jnp.int32(int(window_size) - 1))
        cos_p, sin_p = _rope_cos_sin_jax(pos_cap, dh, rope_theta)
        q_pin = _apply_rope_jax(q_norm, cos_p[None, :, None, :], sin_p[None, :, None, :])
        q_pin_g = (q_pin.reshape(bsz, t_len, hkv, grp, dh) * scale).astype(dt)
        scores_pin = jnp.einsum("btghd,bsgd->bghts", q_pin_g, k_dt, preferred_element_type=jnp.float32).reshape(
            bsz, hq, t_len, t_len
        )
        is_pin_col = pos[None, :] < jnp.int32(k_pin)
        scores = jnp.where(is_pin_col[None, None, :, :], scores_pin, scores)
        valid = (diff >= 0) & ((pos[None, :] < jnp.int32(k_pin)) | (diff < jnp.int32(int(window_size) - k_pin)))
    else:
        valid = (diff >= 0) & (diff < int(window_size))
    scores = jnp.where(valid[None, None, :, :], scores, jnp.float32(-1e30))

    sink_col = jnp.broadcast_to(
        params["sink_logit"].astype(jnp.float32)[None, :, None, None],
        (bsz, hq, t_len, 1),
    )
    logits_all = jnp.concatenate([scores, sink_col], axis=-1)
    probs_all = jax.nn.softmax(logits_all, axis=-1)
    probs = probs_all[..., :t_len].reshape(bsz, hkv, grp, t_len, t_len).astype(dt)

    ctx = jnp.einsum("bghts,bsgd->btghd", probs, v.astype(dt), preferred_element_type=jnp.float32).reshape(
        bsz, t_len, hq, dh
    )
    ctx = (ctx * params["head_gain"].astype(jnp.float32)[None, None, :, None]).reshape(bsz, t_len, q_dim).astype(dt)
    dx = lax.dot_general(
        ctx, params["w_o"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if "ctx_gate" in params:
        dx = dx * params["ctx_gate"].astype(jnp.float32).reshape(())
    return dx, ln1_x[:, -1, :]


def arkon1_swa_step_ring_jax(
    ln1_x_t: Any,
    ring_state: Tuple[Any, Any, Any, Any, Any],
    params: Mapping[str, Any],
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    window_size: int = 1024,
    landmark_slots: int = 0,
    rope_theta: float = 10000.0,
    rmsnorm_eps: float = 1e-6,
) -> Tuple[Any, Tuple[Any, Any, Any, Any, Any]]:
    """
    On-device `O(1)` circular ring-buffer decode step (`lax.fori_loop` compatible, 0 dynamic shapes!).
    Updates single slot `ring_pos % window_size` via `lax.dynamic_update_slice`.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    squeeze_t = ln1_x_t.ndim == 2
    x_t = ln1_x_t if squeeze_t else ln1_x_t[:, 0, :]
    dt = x_t.dtype
    bsz, _ = x_t.shape
    hq = int(num_q_heads)
    hkv = int(num_kv_heads)
    dh = int(head_dim)
    w_sz = int(window_size)
    grp = hq // hkv
    q_dim = hq * dh

    prev_x, ring_k, ring_v, ring_abs_pos, ring_pos = ring_state
    pos_i32 = jnp.asarray(ring_pos, dtype=jnp.int32)

    xx = prev_x.astype(jnp.float32) - x_t.astype(jnp.float32)
    xq = (x_t.astype(jnp.float32) + xx * params["mu_q"].astype(jnp.float32)).astype(dt)
    xk = (x_t.astype(jnp.float32) + xx * params["mu_k"].astype(jnp.float32)).astype(dt)

    q_raw = lax.dot_general(
        xq, params["w_q"].astype(dt), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, hq, dh)
    k_raw = lax.dot_general(
        xk, params["w_k"].astype(dt), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, hkv, dh)
    v_t = lax.dot_general(
        x_t, params["w_v"].astype(dt), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, hkv, dh)

    q_norm = _rmsnorm_jax(q_raw, params["q_norm_w"], rmsnorm_eps)
    k_t = _rmsnorm_jax(k_raw, params["k_norm_w"], rmsnorm_eps)

    cos, sin = _rope_cos_sin_jax(pos_i32[None], dh, rope_theta)
    cos_s = cos[:, None, :]
    sin_s = sin[:, None, :]
    q_t = _apply_rope_jax(q_norm, cos_s, sin_s)
    k_t = _apply_rope_jax(k_t, cos_s, sin_s)

    k_pin = int(landmark_slots)
    if k_pin > 0:
        slot = jnp.where(
            pos_i32 < jnp.int32(k_pin),
            pos_i32,
            jnp.int32(k_pin) + jnp.mod(pos_i32 - jnp.int32(k_pin), jnp.int32(w_sz - k_pin)),
        )
    else:
        slot = jnp.mod(pos_i32, jnp.int32(w_sz))
    new_ring_k = lax.dynamic_update_slice(ring_k, k_t[:, None, :, :].astype(ring_k.dtype), (0, slot, 0, 0))
    new_ring_v = lax.dynamic_update_slice(ring_v, v_t[:, None, :, :].astype(ring_v.dtype), (0, slot, 0, 0))
    new_abs_pos = lax.dynamic_update_slice(ring_abs_pos, pos_i32[None], (slot,))
    new_pos = pos_i32 + jnp.int32(1)

    scale = jnp.float32(1.0 / math.sqrt(float(dh)))
    q_g = (q_t.reshape(bsz, hkv, grp, dh) * scale).astype(dt)
    if k_pin > 0:
        pos_cap = jnp.minimum(pos_i32, jnp.int32(w_sz - 1))
        cos_p, sin_p = _rope_cos_sin_jax(pos_cap[None], dh, rope_theta)
        q_pin = _apply_rope_jax(q_norm, cos_p[:, None, :], sin_p[:, None, :])
        q_pin_g = (q_pin.reshape(bsz, hkv, grp, dh) * scale).astype(dt)
        rk_dt = new_ring_k.astype(dt)
        sc_pin = jnp.einsum("bghd,bsgd->bghs", q_pin_g, rk_dt[:, :k_pin], preferred_element_type=jnp.float32)
        sc_loc = jnp.einsum("bghd,bsgd->bghs", q_g, rk_dt[:, k_pin:], preferred_element_type=jnp.float32)
        scores = jnp.concatenate([sc_pin, sc_loc], axis=-1).reshape(bsz, hq, w_sz)
        age = pos_i32 - new_abs_pos
        valid_mask = (new_abs_pos >= 0) & (age >= 0) & ((new_abs_pos < jnp.int32(k_pin)) | (age < jnp.int32(w_sz - k_pin)))
    else:
        scores = jnp.einsum("bghd,bsgd->bghs", q_g, new_ring_k.astype(dt), preferred_element_type=jnp.float32).reshape(
            bsz, hq, w_sz
        )
        age = pos_i32 - new_abs_pos
        valid_mask = (new_abs_pos >= 0) & (age >= 0) & (age < jnp.int32(w_sz))
    scores = jnp.where(valid_mask[None, None, :], scores, jnp.float32(-1e30))

    sink_col = jnp.broadcast_to(params["sink_logit"].astype(jnp.float32)[None, :, None], (bsz, hq, 1))
    logits_all = jnp.concatenate([scores, sink_col], axis=-1)
    probs_all = jax.nn.softmax(logits_all, axis=-1)
    probs = probs_all[..., :w_sz].reshape(bsz, hkv, grp, w_sz).astype(dt)

    ctx = jnp.einsum("bghs,bsgd->bghd", probs, new_ring_v.astype(dt), preferred_element_type=jnp.float32).reshape(
        bsz, hq, dh
    )
    ctx = (ctx * params["head_gain"].astype(jnp.float32)[None, :, None]).reshape(bsz, q_dim).astype(dt)
    dx_t = lax.dot_general(
        ctx, params["w_o"].astype(dt), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if "ctx_gate" in params:
        dx_t = dx_t * params["ctx_gate"].astype(jnp.float32).reshape(())
    if not squeeze_t:
        dx_t = dx_t[:, None, :]
    return dx_t, (x_t.astype(prev_x.dtype), new_ring_k, new_ring_v, new_abs_pos, new_pos)


def arkon1_swa_chunk_with_ring_jax(
    ln1_x: Any,
    ring_state: Tuple[Any, Any, Any, Any, Any],
    params: Mapping[str, Any],
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    window_size: int = 1024,
    landmark_slots: int = 0,
    rope_theta: float = 10000.0,
    rmsnorm_eps: float = 1e-6,
) -> Tuple[Any, Tuple[Any, Any, Any, Any, Any]]:
    """
    On-device TPU MXU arbitrary-chunk (`T >= 1`) `GQA-SWA` with exact `O(1)` circular ring-buffer update.
    Dispatches `T == 1` to `arkon1_swa_step_ring_jax` and `T > 1` to parallel MXU `[T, W + T]` attention.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    if ln1_x.shape[1] == 1:
        return arkon1_swa_step_ring_jax(
            ln1_x,
            ring_state,
            params,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            window_size=window_size,
            landmark_slots=landmark_slots,
            rope_theta=rope_theta,
            rmsnorm_eps=rmsnorm_eps,
        )

    prev_x, ring_k, ring_v, ring_abs_pos, ring_pos = ring_state
    pos0 = jnp.asarray(ring_pos, dtype=jnp.int32)
    bsz, t_len, _ = ln1_x.shape
    dt = ln1_x.dtype
    hq, hkv, dh, w_sz = int(num_q_heads), int(num_kv_heads), int(head_dim), int(window_size)
    grp = hq // hkv
    q_dim = hq * dh

    prev_seq = jnp.concatenate([prev_x.astype(dt)[:, None, :], ln1_x[:, :-1, :]], axis=1)
    xx = prev_seq.astype(jnp.float32) - ln1_x.astype(jnp.float32)
    xq = (ln1_x.astype(jnp.float32) + xx * params["mu_q"].astype(jnp.float32)).astype(dt)
    xk = (ln1_x.astype(jnp.float32) + xx * params["mu_k"].astype(jnp.float32)).astype(dt)

    q_raw = lax.dot_general(
        xq, params["w_q"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hq, dh)
    k_raw = lax.dot_general(
        xk, params["w_k"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hkv, dh)
    v = lax.dot_general(
        ln1_x, params["w_v"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).reshape(bsz, t_len, hkv, dh)

    q_norm = _rmsnorm_jax(q_raw, params["q_norm_w"], rmsnorm_eps)
    k = _rmsnorm_jax(k_raw, params["k_norm_w"], rmsnorm_eps)

    chunk_pos = pos0 + jnp.arange(t_len, dtype=jnp.int32)
    cos, sin = _rope_cos_sin_jax(chunk_pos, dh, rope_theta)
    q = _apply_rope_jax(q_norm, cos[None, :, None, :], sin[None, :, None, :])
    k = _apply_rope_jax(k, cos[None, :, None, :], sin[None, :, None, :])

    k_all = jnp.concatenate([ring_k.astype(dt), k.astype(dt)], axis=1)
    v_all = jnp.concatenate([ring_v.astype(dt), v.astype(dt)], axis=1)
    p_all = jnp.concatenate([ring_abs_pos, chunk_pos], axis=0)

    scale = jnp.float32(1.0 / math.sqrt(float(dh)))
    q_g = (q.reshape(bsz, t_len, hkv, grp, dh) * scale).astype(dt)
    scores = jnp.einsum("btghd,bsgd->bghts", q_g, k_all, preferred_element_type=jnp.float32).reshape(
        bsz, hq, t_len, w_sz + t_len
    )

    k_pin = int(landmark_slots)
    age = chunk_pos[:, None] - p_all[None, :]
    if k_pin > 0:
        pos_cap = jnp.minimum(chunk_pos, jnp.int32(w_sz - 1))
        cos_p, sin_p = _rope_cos_sin_jax(pos_cap, dh, rope_theta)
        q_pin = _apply_rope_jax(q_norm, cos_p[None, :, None, :], sin_p[None, :, None, :])
        q_pin_g = (q_pin.reshape(bsz, t_len, hkv, grp, dh) * scale).astype(dt)
        scores_pin = jnp.einsum("btghd,bsgd->bghts", q_pin_g, k_all, preferred_element_type=jnp.float32).reshape(
            bsz, hq, t_len, w_sz + t_len
        )
        is_pin_col = (p_all[None, :] >= 0) & (p_all[None, :] < jnp.int32(k_pin))
        scores = jnp.where(is_pin_col[None, None, :, :], scores_pin, scores)
        valid = (p_all[None, :] >= 0) & (age >= 0) & ((p_all[None, :] < jnp.int32(k_pin)) | (age < jnp.int32(w_sz - k_pin)))
    else:
        valid = (p_all[None, :] >= 0) & (age >= 0) & (age < jnp.int32(w_sz))
    scores = jnp.where(valid[None, None, :, :], scores, jnp.float32(-1e30))

    sink_col = jnp.broadcast_to(params["sink_logit"].astype(jnp.float32)[None, :, None, None], (bsz, hq, t_len, 1))
    logits_all = jnp.concatenate([scores, sink_col], axis=-1)
    probs_all = jax.nn.softmax(logits_all, axis=-1)
    probs = probs_all[..., : (w_sz + t_len)].reshape(bsz, hkv, grp, t_len, w_sz + t_len).astype(dt)

    ctx = jnp.einsum("bghts,bsgd->btghd", probs, v_all, preferred_element_type=jnp.float32).reshape(
        bsz, t_len, hq, dh
    )
    ctx = (ctx * params["head_gain"].astype(jnp.float32)[None, None, :, None]).reshape(bsz, t_len, q_dim).astype(dt)
    dx = lax.dot_general(
        ctx, params["w_o"].astype(dt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if "ctx_gate" in params:
        dx = dx * params["ctx_gate"].astype(jnp.float32).reshape(())

    if k_pin > 0:
        ring_span = w_sz - k_pin

        def _write_pin_and_ring(idx, carry):
            rk_c, rv_c, ap_c = carry
            p_abs = pos0 + jnp.int32(idx)
            sl = jnp.where(
                p_abs < jnp.int32(k_pin),
                p_abs,
                jnp.int32(k_pin) + jnp.mod(p_abs - jnp.int32(k_pin), jnp.int32(ring_span)),
            )
            ki = lax.dynamic_slice_in_dim(k, idx, 1, axis=1).astype(rk_c.dtype)
            vi = lax.dynamic_slice_in_dim(v, idx, 1, axis=1).astype(rv_c.dtype)
            rk_n = lax.dynamic_update_slice(rk_c, ki, (0, sl, 0, 0))
            rv_n = lax.dynamic_update_slice(rv_c, vi, (0, sl, 0, 0))
            ap_n = lax.dynamic_update_slice(ap_c, p_abs[None], (sl,))
            return rk_n, rv_n, ap_n

        new_rk, new_rv, new_ap = lax.fori_loop(0, t_len, _write_pin_and_ring, (ring_k, ring_v, ring_abs_pos))
    else:
        tail_start = max(0, t_len - w_sz)

        def _write_slot(idx, carry):
            rk_c, rv_c, ap_c = carry
            p_abs = pos0 + jnp.int32(idx)
            sl = jnp.mod(p_abs, jnp.int32(w_sz))
            ki = lax.dynamic_slice_in_dim(k, idx, 1, axis=1).astype(rk_c.dtype)
            vi = lax.dynamic_slice_in_dim(v, idx, 1, axis=1).astype(rv_c.dtype)
            rk_n = lax.dynamic_update_slice(rk_c, ki, (0, sl, 0, 0))
            rv_n = lax.dynamic_update_slice(rv_c, vi, (0, sl, 0, 0))
            ap_n = lax.dynamic_update_slice(ap_c, p_abs[None], (sl,))
            return rk_n, rv_n, ap_n

        new_rk, new_rv, new_ap = lax.fori_loop(tail_start, t_len, _write_slot, (ring_k, ring_v, ring_abs_pos))
    return dx, (ln1_x[:, -1, :].astype(prev_x.dtype), new_rk, new_rv, new_ap, pos0 + jnp.int32(t_len))


# ---------------------------------------------------------------------------
# Cross-Framework `.npz` Serialization (`BF16` or `FP32`) + Multi-Layer Organ
# ---------------------------------------------------------------------------

_MATRIX_KEYS = ("w_q", "w_k", "w_v", "w_o")
_VECTOR_KEYS = ("mu_q", "mu_k", "q_norm_w", "k_norm_w", "sink_logit", "head_gain")


class Arkon1SWAOrgan:
    """
    Manages the multi-layer surgical `GQA-SWA-1024` organ of an `Arkon-1` model
    (default `L10, L16` = `blocks.9, blocks.15`), including initialization from RWKV-7 checkpoints,
    `BF16/FP32` `.npz` persistence, and JAX/TPU device export.
    """

    def __init__(self, cfg: Optional[Arkon1Config] = None, layer_params: Optional[Dict[int, Dict[str, np.ndarray]]] = None):
        self.cfg = cfg or Arkon1Config()
        self.layers: Dict[int, Dict[str, np.ndarray]] = {}
        if layer_params is not None:
            for l1, p in layer_params.items():
                self.layers[int(l1)] = {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}
        else:
            for l1 in self.cfg.swa_layers_1based:
                self.layers[int(l1)] = init_arkon1_swa_layer_np(self.cfg, int(l1))

    @classmethod
    def from_rwkv7_state_dict(
        cls,
        sd: Mapping[str, Any],
        cfg: Optional[Arkon1Config] = None,
        *,
        zero_init_head_gain: bool = True,
    ) -> "Arkon1SWAOrgan":
        """Warm-start `Arkon-1` `SWA-1024` projections from an RWKV-7 `.pth` state dict (`head_gain = 0`)."""
        c_obj = cfg or Arkon1Config()
        layer_map: Dict[int, Dict[str, np.ndarray]] = {}

        def _to_np(val: Any) -> np.ndarray:
            if hasattr(val, "detach"):
                return val.detach().float().cpu().numpy()
            return np.asarray(val, dtype=np.float32)

        for l1 in c_obj.swa_layers_1based:
            li = int(l1) - 1
            pfx = f"blocks.{li}.att."
            layer_map[int(l1)] = init_arkon1_swa_layer_np(
                c_obj,
                int(l1),
                rwkv_w_r_out_in=_to_np(sd[pfx + "receptance.weight"]) if (pfx + "receptance.weight") in sd else None,
                rwkv_w_k_out_in=_to_np(sd[pfx + "key.weight"]) if (pfx + "key.weight") in sd else None,
                rwkv_w_v_out_in=_to_np(sd[pfx + "value.weight"]) if (pfx + "value.weight") in sd else None,
                rwkv_x_r=_to_np(sd[pfx + "x_r"]) if (pfx + "x_r") in sd else None,
                rwkv_x_k=_to_np(sd[pfx + "x_k"]) if (pfx + "x_k") in sd else None,
                zero_init_head_gain=zero_init_head_gain,
            )
        return cls(cfg=c_obj, layer_params=layer_map)

    def save_npz(self, path: pathlib.Path | str, *, save_bf16: bool = True, extra_meta: Optional[Dict[str, Any]] = None) -> pathlib.Path:
        """Save `Arkon-1` `SWA-1024` organ to compact `.npz` (`~80 MiB` in `BF16`, compressed `< 55 MiB`)."""
        out_p = pathlib.Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        meta = dataclasses.asdict(self.cfg)
        meta["storage_dtype"] = "bf16" if save_bf16 else "fp32"
        if extra_meta:
            meta["extra"] = extra_meta
        payload: Dict[str, Any] = {
            "arkon1_config_json": np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        }
        for l1, p in sorted(self.layers.items()):
            for mk in _MATRIX_KEYS:
                arr = np.asarray(p[mk], dtype=np.float32)
                if save_bf16:
                    payload[f"L{l1}_{mk}_bf16"] = fp32_to_bf16_bits(arr)
                else:
                    payload[f"L{l1}_{mk}_fp32"] = arr
            for vk in _VECTOR_KEYS:
                payload[f"L{l1}_{vk}_fp32"] = np.asarray(p[vk], dtype=np.float32)
        np.savez_compressed(out_p, **payload)
        return out_p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "Arkon1SWAOrgan":
        """Load `Arkon-1` `SWA-1024` organ from `.npz`."""
        with np.load(pathlib.Path(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["arkon1_config_json"]).decode("utf-8"))
            cfg_fields = {f.name for f in dataclasses.fields(Arkon1Config)}
            cfg_kw = {k: v for k, v in meta.items() if k in cfg_fields}
            if "swa_layers_1based" in cfg_kw:
                cfg_kw["swa_layers_1based"] = tuple(int(x) for x in cfg_kw["swa_layers_1based"])
            cfg = Arkon1Config(**cfg_kw)
            layer_map: Dict[int, Dict[str, np.ndarray]] = {}
            for l1 in cfg.swa_layers_1based:
                p: Dict[str, np.ndarray] = {}
                for mk in _MATRIX_KEYS:
                    kb = f"L{l1}_{mk}_bf16"
                    kf = f"L{l1}_{mk}_fp32"
                    p[mk] = bf16_bits_to_fp32(z[kb]) if kb in z else np.asarray(z[kf], dtype=np.float32)
                for vk in _VECTOR_KEYS:
                    p[vk] = np.asarray(z[f"L{l1}_{vk}_fp32"], dtype=np.float32)
                layer_map[int(l1)] = p
        return cls(cfg=cfg, layer_params=layer_map)

    def export_jax_device_tensors(self, dtype: Any = None) -> Dict[int, Dict[str, Any]]:
        """Export per-layer parameter dicts to JAX arrays (`BF16` matrices, `FP32` norms/gates/sinks)."""
        import jax.numpy as jnp

        dt = jnp.bfloat16 if dtype is None else dtype
        out: Dict[int, Dict[str, Any]] = {}
        for l1, p in self.layers.items():
            d: Dict[str, Any] = {}
            for mk in _MATRIX_KEYS:
                d[mk] = jnp.asarray(p[mk], dtype=dt)
            for vk in _VECTOR_KEYS:
                d[vk] = jnp.asarray(p[vk], dtype=jnp.float32)
            d["ctx_gate"] = jnp.ones((1,), dtype=jnp.float32)
            out[int(l1)] = d
        return out


def build_arkon1_torch_layer(cfg: Arkon1Config, init_params: Optional[Mapping[str, np.ndarray]] = None, layer_1based: int = 10) -> Any:
    """
    Construct a PyTorch `nn.Module` implementing one surgical `Arkon-1` `GQA-SWA` layer
    with exact `Zero-Init` `w_o`, `Token-Shift`, `QK-RMSNorm`, `RoPE`, and `Attention Sink`.
    """
    import torch
    import torch.nn as nn

    p0 = dict(init_params) if init_params is not None else init_arkon1_swa_layer_np(cfg, layer_1based)

    class Arkon1SurgicalSWATorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.mu_q = nn.Parameter(torch.from_numpy(np.asarray(p0["mu_q"], dtype=np.float32).copy()))
            self.mu_k = nn.Parameter(torch.from_numpy(np.asarray(p0["mu_k"], dtype=np.float32).copy()))
            self.w_q = nn.Parameter(torch.from_numpy(np.asarray(p0["w_q"], dtype=np.float32).copy()))
            self.w_k = nn.Parameter(torch.from_numpy(np.asarray(p0["w_k"], dtype=np.float32).copy()))
            self.w_v = nn.Parameter(torch.from_numpy(np.asarray(p0["w_v"], dtype=np.float32).copy()))
            self.w_o = nn.Parameter(torch.from_numpy(np.asarray(p0["w_o"], dtype=np.float32).copy()))
            self.q_norm_w = nn.Parameter(torch.from_numpy(np.asarray(p0["q_norm_w"], dtype=np.float32).copy()))
            self.k_norm_w = nn.Parameter(torch.from_numpy(np.asarray(p0["k_norm_w"], dtype=np.float32).copy()))
            self.sink_logit = nn.Parameter(torch.from_numpy(np.asarray(p0["sink_logit"], dtype=np.float32).copy()))
            self.head_gain = nn.Parameter(torch.from_numpy(np.asarray(p0["head_gain"], dtype=np.float32).copy()))

        def export_numpy(self) -> Dict[str, np.ndarray]:
            return {
                k: getattr(self, k).detach().float().cpu().numpy().copy()
                for k in (*_MATRIX_KEYS, *_VECTOR_KEYS)
            }

        def forward(self, ln1_x: "torch.Tensor", prev_x: Optional["torch.Tensor"] = None, start_pos: int = 0) -> Tuple["torch.Tensor", "torch.Tensor"]:
            bsz, t_len, c_dim = ln1_x.shape
            hq, hkv, dh, w_sz = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.window_size
            grp = cfg.kv_groups
            xf = ln1_x.float()
            p_prev = torch.zeros((bsz, c_dim), dtype=torch.float32, device=ln1_x.device) if prev_x is None else prev_x.float()
            prev_seq = torch.cat([p_prev.unsqueeze(1), xf[:, :-1, :]], dim=1)
            xx = prev_seq - xf

            xq = xf + xx * self.mu_q
            xk = xf + xx * self.mu_k

            q = (xq @ self.w_q).view(bsz, t_len, hq, dh)
            k = (xk @ self.w_k).view(bsz, t_len, hkv, dh)
            v = (xf @ self.w_v).view(bsz, t_len, hkv, dh)

            q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + cfg.rmsnorm_eps) * self.q_norm_w
            k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + cfg.rmsnorm_eps) * self.k_norm_w

            half = dh // 2
            inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float32, device=ln1_x.device) / float(half)))
            pos = torch.arange(start_pos, start_pos + t_len, dtype=torch.float32, device=ln1_x.device)
            angles = pos.unsqueeze(-1) * inv_freq
            cos = torch.cos(angles).view(1, t_len, 1, half)
            sin = torch.sin(angles).view(1, t_len, 1, half)

            q = torch.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
            k = torch.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)

            q_g = q.view(bsz, t_len, hkv, grp, dh) * (1.0 / math.sqrt(float(dh)))
            scores = torch.einsum("btghd,bsgd->bghts", q_g, k).reshape(bsz, hq, t_len, t_len)

            t_idx = torch.arange(t_len, device=ln1_x.device).unsqueeze(1)
            s_idx = torch.arange(t_len, device=ln1_x.device).unsqueeze(0)
            diff = t_idx - s_idx
            valid = (diff >= 0) & (diff < w_sz)
            scores = scores.masked_fill(~valid.view(1, 1, t_len, t_len), -1e30)

            sink_col = self.sink_logit.view(1, hq, 1, 1).expand(bsz, hq, t_len, 1)
            probs_all = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)
            probs = probs_all[..., :t_len].view(bsz, hkv, grp, t_len, t_len)

            ctx = torch.einsum("bghts,bsgd->btghd", probs, v).reshape(bsz, t_len, hq, dh)
            ctx = (ctx * self.head_gain.view(1, 1, hq, 1)).reshape(bsz, t_len, cfg.q_dim)
            dx = (ctx @ self.w_o).to(ln1_x.dtype)
            return dx, ln1_x[:, -1, :]

    return Arkon1SurgicalSWATorch()
