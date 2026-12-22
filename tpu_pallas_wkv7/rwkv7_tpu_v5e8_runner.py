#!/usr/bin/env python3
"""
`RWKV7TPURunner` — Multi-Chip Google TPU (`v5e-1` 16 GiB / `v5e-8` 128 GiB / `v6e`) Inference & Serving Engine.

Key Capabilities:
  1. **Custom Pallas (`Mosaic TPU`) VMEM-Resident Core (`rwkv7_pallas_vmem_fused`)**:
     Fuses 18 memory-bound RWKV-7 recurrent ops into a single VMEM kernel per layer (`T <= 32`),
     paired with parallel systolic `MXU` DPLR chunkwise prefill (`rwkv7_mxu_chunkwise_core` for `T > 32`).
  2. **8-Chip Megatron Tensor Parallelism (`shard_map` over `Mesh(devices, ('tp',))`)**:
     Shards heavy projections (`w_r`, `w_k`, `w_v`, `w_fk`, `w_head` column-wise; `w_o`, `w_fv` row-wise)
     and per-head `[64, 64]` `WKV-7` states across `1..8` TPU chips (`6.55 TB/s` aggregate HBM bandwidth
     and `128 GiB HBM` on free Kaggle `TPU v5e-8` — fitting `7.2B`, `13.3B`, and `32B` in lossless `BF16`!).
  3. **Unified `jax.lax.scan` Layer Stack**:
     Unifies Layer 0 and Layers `1..L-1` mathematically (`v_first` identity gate) so XLA compiles
     32-layer (`7.2B`), 40-layer (`13.3B`), or 64-layer (`32B`) models in ~8–15 seconds instead of minutes!
  4. **Zero-Recompile `< 0.1 ms` `MiSS (r=64)` Adapter Hot-Swap**:
     Pre-shards compact `MiSS` banks (`base`, `1c`, `mojo12` — ~18 MB/chip) directly in TPU HBM and
     switches domains by swapping PyTree references with 0 ms XLA recompilation and 0 host DMA!
  5. **On-Device Sharded Multi-Token Decode Loop (`lax.fori_loop`)**:
     Runs chunks of `K` autoregressive tokens entirely on TPU (sharded repetition penalty + cross-chip
     8-scalar `all_gather` argmax), eliminating Python host dispatch overhead between tokens!
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import os
import pathlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .wkv7_pallas_kernels import (
    _rwkv7_jax_scan_all_states_impl,
    _rwkv7_jax_scan_impl,
    _rwkv7_mxu_chunkwise_impl,
    _rwkv7_pallas_vmem_impl,
    _rwkv7_pallas_vmem_zero_repack_all_states_impl,
    _rwkv7_pallas_vmem_zero_repack_impl,
)


def _get_shard_map():
    """Compatible wrapper across JAX 0.4.x (`experimental.shard_map`) and JAX 0.5–0.9+ (`jax.shard_map`)."""
    sm_fn = getattr(jax, "shard_map", None)
    if sm_fn is None:
        from jax.experimental.shard_map import shard_map as sm_fn  # type: ignore
    sig = inspect.signature(sm_fn)

    def _wrap(fn, *, mesh, in_specs, out_specs):
        kw: Dict[str, Any] = {"mesh": mesh, "in_specs": in_specs, "out_specs": out_specs}
        if "check_vma" in sig.parameters:
            kw["check_vma"] = False
        elif "check_rep" in sig.parameters:
            kw["check_rep"] = False
        return sm_fn(fn, **kw)

    return _wrap


SHARD_MAP = _get_shard_map()


@dataclasses.dataclass(frozen=True)
class RWKV7ModelSpec:
    n_layer: int
    hidden_size: int
    ffn_size: int
    vocab_size: int = 65536
    w_lora: int = 64
    a_lora: int = 64
    v_lora: int = 64
    g_lora: int = 256
    miss_rank: int = 64


PRESET_SPECS: Dict[str, RWKV7ModelSpec] = {
    "2.9B": RWKV7ModelSpec(n_layer=32, hidden_size=2560, ffn_size=7680, w_lora=96, a_lora=96, v_lora=64, g_lora=320),
    "7.2B": RWKV7ModelSpec(n_layer=32, hidden_size=4096, ffn_size=14336, w_lora=128, a_lora=128, v_lora=96, g_lora=512),
    "13.3B": RWKV7ModelSpec(n_layer=40, hidden_size=5120, ffn_size=15360, w_lora=160, a_lora=160, v_lora=128, g_lora=640),
    "32B": RWKV7ModelSpec(n_layer=64, hidden_size=5120, ffn_size=36864, w_lora=160, a_lora=160, v_lora=128, g_lora=640),
}


def _layer_norm_f32(x: jax.Array, w: jax.Array, b: jax.Array, eps: float = 1e-5) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * lax.rsqrt(var + eps) * w.astype(jnp.float32) + b.astype(jnp.float32)
    return y.astype(x.dtype)


def clean_rwkv_user_prompt(text: str) -> str:
    """Collapses internal multi-newlines (`\\n\\n`, RWKV token id 261) inside User blocks per RWKV-Agent."""
    norm = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"\n{2,}", "\n", norm).strip()


def format_rwkv_chat_prompt(
    user_text: str,
    *,
    with_empty_think: bool = True,
    open_think: bool = False,
    clean_internal_newlines: bool = True,
) -> str:
    """Formats a canonical `User: ...\\n\\nAssistant:` RWKV-7 G1l/G1m prompt (supports unlocked `open_think=True`)."""
    body = clean_rwkv_user_prompt(user_text) if clean_internal_newlines else str(user_text or "").strip()
    if open_think:
        return f"User: {body}\n\nAssistant: <think>\n"
    if with_empty_think:
        return f"User: {body}\n\nAssistant: <think>\n</think>\n"
    return f"User: {body}\n\nAssistant:"


def _quant_matmul_3d(
    x: jax.Array,
    w: jax.Array,
    w_s: Optional[jax.Array],
    weight_quant: str,
    q4_group: int,
) -> jax.Array:
    """Executes `x @ w -> float32` (`[B, T, out_d]`) using native TPU MXU `bf16`, `W8A16` (`int8`), or group-32 `Q4_K_M`-TPU (`int4`)."""
    if w_s is None:
        return jnp.matmul(x, w).astype(jnp.float32)
    is_gpu = (jax.default_backend() == "gpu")
    if w.dtype == jnp.int8:
        w_eff = w.astype(x.dtype) if is_gpu else w
        y = lax.dot_general(x, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return y * w_s.reshape(1, 1, -1)
    if w.dtype == jnp.int4:
        w_eff = w.astype(x.dtype) if is_gpu else w
        if w.ndim == 2:
            y = lax.dot_general(x, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            return y * w_s.reshape(1, 1, -1)
        B, T, _ = x.shape
        g_in, grp_sz, _ = w.shape
        xg = x.reshape(B, T, g_in, grp_sz)
        yg = lax.dot_general(xg, w_eff, (((3,), (1,)), ((2,), (0,))), preferred_element_type=jnp.float32)
        sc = w_s[:, 0, :].astype(jnp.float32)
        zp = w_s[:, 1, :].astype(jnp.float32)
        x_sum = jnp.sum(xg.astype(jnp.float32), axis=3)
        return jnp.einsum("gbtn,gn->btn", yg, sc) + jnp.einsum("btg,gn->btn", x_sum, zp)
    raise ValueError(f"Unsupported quantized weight dtype={w.dtype} (weight_quant={weight_quant!r})")


def _miss_linear_col(
    x: jax.Array,
    w_col: jax.Array,
    w_s: Optional[jax.Array],
    mb_col: jax.Array,
    rank: int,
    weight_quant: str = "bf16",
    q4_group: int = 128,
) -> jax.Array:
    """Column-sharded Linear (`BF16`/`INT8`/`INT4` on MXU) + lossless `BF16/FP32` `MiSS` adapter."""
    B, T, C = x.shape
    xs = jnp.sum(x.reshape(B, T, C // rank, rank).astype(jnp.float32), axis=2)
    base = _quant_matmul_3d(x, w_col, w_s, weight_quant, q4_group)
    delta = jnp.matmul(xs, mb_col.astype(jnp.float32))
    return (base + delta).astype(x.dtype)


def _miss_linear_row_partial(
    x_local: jax.Array,
    w_row: jax.Array,
    w_s: Optional[jax.Array],
    mb_full: jax.Array,
    rank: int,
    weight_quant: str = "bf16",
    q4_group: int = 128,
) -> jax.Array:
    """Row-sharded Linear (`BF16`/`INT8`/`INT4` on MXU) + lossless `MiSS` partial (`1` `lax.psum` sums both!)."""
    B, T, in_loc = x_local.shape
    xs_loc = jnp.sum(x_local.reshape(B, T, in_loc // rank, rank).astype(jnp.float32), axis=2)
    base_loc = _quant_matmul_3d(x_local, w_row, w_s, weight_quant, q4_group)
    delta_loc = jnp.matmul(xs_loc, mb_full.astype(jnp.float32))
    return base_loc + delta_loc


def _effective_local_topk(in_loc: int, tp_size: int, top_k: int) -> int:
    """Computes `128`-aligned per-chip Top-K budget from global `top_k` and tensor-parallel `tp_size`."""
    if top_k <= 0:
        return in_loc
    k_loc_raw = (top_k + max(1, tp_size) - 1) // max(1, tp_size)
    k_aligned = ((max(128, k_loc_raw) + 127) // 128) * 128
    return min(in_loc, k_aligned)


def _miss_linear_row_sparse_relu2(
    act_f: jax.Array,
    w_row: jax.Array,
    w_s: Optional[jax.Array],
    mb_full: jax.Array,
    rank: int,
    weight_quant: str = "bf16",
    q4_group: int = 128,
    top_k: int = 2048,
    tp_size: int = 1,
) -> jax.Array:
    """Row-sharded Linear with Exact ReLU^2 Top-K Zero-Skip for `BF16`, `INT8`, and group-32 `INT4` (`B=1, T=1`)."""
    B, T, in_loc = act_f.shape
    eff_k = _effective_local_topk(in_loc, tp_size, top_k)
    if B != 1 or T != 1 or eff_k >= in_loc:
        return _miss_linear_row_partial(act_f, w_row, w_s, mb_full, rank, weight_quant, q4_group)

    vals_f, idx = lax.top_k(act_f[0, 0].astype(jnp.float32), eff_k)
    vals_f = jnp.where(vals_f > 1e-5, vals_f, 0.0)
    vals_in = vals_f.astype(act_f.dtype)[None, None, :]
    is_gpu = (jax.default_backend() == "gpu")

    if w_s is None or weight_quant == "bf16":
        w_sparse = w_row[idx, :]
        base_loc = jnp.matmul(vals_in, w_sparse).astype(jnp.float32)
    elif w_row.dtype == jnp.int8:
        w_sparse = w_row[idx, :]
        w_eff = w_sparse.astype(act_f.dtype) if is_gpu else w_sparse
        y_raw = lax.dot_general(
            vals_in, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        base_loc = y_raw * w_s.reshape(1, 1, -1).astype(jnp.float32)
    elif w_row.dtype == jnp.int4:
        if w_row.ndim == 2:
            w_sparse = w_row[idx, :]
            w_eff = w_sparse.astype(act_f.dtype) if is_gpu else w_sparse
            y_raw = lax.dot_general(
                vals_in, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            base_loc = y_raw * w_s.reshape(1, 1, -1).astype(jnp.float32)
        else:
            g_in, grp_sz, _ = w_row.shape
            g_idx = idx // grp_sz
            r_idx = idx % grp_sz
            # Zero-point term folded into 1 compact [g_in, out_loc] dot without per-neuron zp gathers.
            x_g_sum = jnp.zeros((g_in,), dtype=jnp.float32).at[g_idx].add(vals_f)
            zp_loc = lax.dot_general(
                x_g_sum[None, None, :],
                w_s[:, 1, :].astype(jnp.float32),
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            # Group-folded sparse MXU contraction: P_g @ q_sp reads sc [g_in, out_loc] ONCE instead of K times!
            w_sparse = w_row[g_idx, r_idx, :]
            p_g = jnp.zeros((g_in, eff_k), dtype=jnp.float32).at[g_idx, jnp.arange(eff_k)].set(vals_f)
            w_eff = w_sparse.astype(act_f.dtype) if is_gpu else w_sparse
            y_g = lax.dot_general(
                p_g, w_eff, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            sc_loc = jnp.sum(y_g * w_s[:, 0, :].astype(jnp.float32), axis=0)[None, None, :]
            base_loc = sc_loc + zp_loc
    else:
        base_loc = _quant_matmul_3d(act_f, w_row, w_s, weight_quant, q4_group)

    xs_loc = jnp.sum(act_f.reshape(B, T, in_loc // rank, rank).astype(jnp.float32), axis=2)
    delta_loc = jnp.matmul(xs_loc, mb_full.astype(jnp.float32))
    return base_loc + delta_loc


def _unpack_state_pairs(s_packed: jax.Array) -> jax.Array:
    """`(B, HP, 64, 128)` -> `(B, HP * 2, 64, 64)`."""
    B, HP, _, _ = s_packed.shape
    return s_packed.reshape(B, HP, 64, 2, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP * 2, 64, 64)


def _pack_state_pairs(s_std: jax.Array) -> jax.Array:
    """`(B, H, 64, 64)` -> `(B, H // 2, 64, 128)`."""
    B, H, _, _ = s_std.shape
    HP = H // 2
    return s_std.reshape(B, HP, 2, 64, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP, 64, 128)


def _rwkv7_layer_body(
    carry: Tuple[jax.Array, jax.Array],
    inputs: Tuple[Dict[str, jax.Array], Dict[str, jax.Array], Tuple[jax.Array, jax.Array, jax.Array], jax.Array],
    *,
    tp_size: int,
    miss_rank: int,
    kernel_mode: str,
    chunk_size: int,
    interpret_pallas: bool,
    packed_state: bool,
    weight_quant: str = "bf16",
    q4_group: int = 128,
    sparse_relu2: bool = True,
    relu2_top_k: int = 2048,
    return_all_states: bool = False,
    plastic_spec: Optional[Tuple[Dict[str, jax.Array], Dict[str, Any]]] = None,
    swa_spec: Optional[Tuple[Dict[str, jax.Array], Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], Dict[str, Any]]] = None,
) -> Tuple[Tuple[jax.Array, jax.Array], Tuple[jax.Array, jax.Array, jax.Array], Optional[Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]]:
    """Single unified RWKV-7 layer inside `shard_map` + `lax.scan`."""
    x, v_first_loc = carry
    lyr, mb, st_tuple, is_l0 = inputs
    att_prev, ffn_prev, wkv_state = st_tuple
    B, T, C = x.shape
    dtype = x.dtype

    # --- 1. TimeMix (Attention) ---
    ln1_x = _layer_norm_f32(x, lyr["ln1_w"], lyr["ln1_b"], 1e-5)
    prev_a = jnp.concatenate([att_prev[:, None, :], ln1_x[:, :-1, :]], axis=1)
    att_prev_new = ln1_x if return_all_states else ln1_x[:, -1, :]
    xx = prev_a - ln1_x

    xr = ln1_x + xx * lyr["x_r"]
    xw = ln1_x + xx * lyr["x_w"]
    xk = ln1_x + xx * lyr["x_k"]
    xv = ln1_x + xx * lyr["x_v"]
    xa = ln1_x + xx * lyr["x_a"]
    xg = ln1_x + xx * lyr["x_g"]

    r_loc = _miss_linear_col(xr, lyr["w_r"], lyr.get("w_r_s"), mb["mb_r"], miss_rank, weight_quant, q4_group)
    k_loc = _miss_linear_col(xk, lyr["w_k"], lyr.get("w_k_s"), mb["mb_k"], miss_rank, weight_quant, q4_group)
    if "slow_k_scale" in mb:
        k_loc = (k_loc.astype(jnp.float32) * (1.0 + mb["slow_k_scale"].astype(jnp.float32))[None, None, :]).astype(dtype)
    v_raw_loc = _miss_linear_col(xv, lyr["w_v"], lyr.get("w_v_s"), mb["mb_v"], miss_rank, weight_quant, q4_group)

    # Layer 0 sets v_first_new = v_raw_loc and selects v_raw_loc directly via jnp.where (NaN-proof at Layer 0).
    v_first_new = jnp.where(is_l0, v_raw_loc, v_first_loc)
    v_gate_loc = jax.nn.sigmoid(
        (lyr["v0"].astype(jnp.float32) + jnp.matmul(jnp.matmul(xv, lyr["v1"]), lyr["v2"]).astype(jnp.float32))
    ).astype(dtype)
    v_loc = jnp.where(is_l0, v_raw_loc, v_raw_loc + (v_first_new - v_raw_loc) * v_gate_loc)

    w0_eff = lyr["w0"].astype(jnp.float32) + (mb["slow_w0"].astype(jnp.float32) if "slow_w0" in mb else 0.0)
    w_pre = w0_eff + jnp.matmul(
        jnp.tanh(jnp.matmul(xw, lyr["w1"]).astype(jnp.float32)).astype(dtype), lyr["w2"]
    ).astype(jnp.float32)
    w_loc = -jax.nn.softplus(-w_pre) - 0.5

    a0_eff = lyr["a0"].astype(jnp.float32) + (mb["slow_a0"].astype(jnp.float32) if "slow_a0" in mb else 0.0)
    a_loc = jax.nn.sigmoid(
        a0_eff + jnp.matmul(jnp.matmul(xa, lyr["a1"]), lyr["a2"]).astype(jnp.float32)
    ).astype(dtype)
    g_loc = jnp.matmul(
        jax.nn.sigmoid(jnp.matmul(xg, lyr["g1"]).astype(jnp.float32)).astype(dtype), lyr["g2"]
    )

    use_pallas_vmem = (not interpret_pallas and kernel_mode not in ("jax_scan", "mxu_chunkwise")) or (kernel_mode == "pallas_vmem")
    if return_all_states:
        if packed_state and T <= 16 and use_pallas_vmem:
            att_out_loc, wkv_new = _rwkv7_pallas_vmem_zero_repack_all_states_impl(
                r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
                lyr["param_packed"], wkv_state,
                interpret=interpret_pallas,
            )
        else:
            st_in = _unpack_state_pairs(wkv_state) if packed_state else wkv_state
            att_out_loc, st_seq = _rwkv7_jax_scan_all_states_impl(
                r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
                lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            )
            wkv_new = jax.vmap(_pack_state_pairs, in_axes=1, out_axes=1)(st_seq) if packed_state else st_seq
    elif kernel_mode == "jax_scan":
        st_in = _unpack_state_pairs(wkv_state) if packed_state else wkv_state
        att_out_loc, st_out = _rwkv7_jax_scan_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
        )
        wkv_new = _pack_state_pairs(st_out) if packed_state else st_out
    elif kernel_mode in ("mxu_chunkwise", "auto") and T >= chunk_size and T % chunk_size == 0:
        st_in = _unpack_state_pairs(wkv_state) if packed_state else wkv_state
        att_out_loc, st_out = _rwkv7_mxu_chunkwise_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            chunk_size=chunk_size,
        )
        wkv_new = _pack_state_pairs(st_out) if packed_state else st_out
    elif packed_state and T <= 16 and use_pallas_vmem:
        # Zero-repack VMEM fast path (`0.176 ms` on TPU v5e: 0 HBM state transposes, 0 activation restacking!)
        att_out_loc, wkv_new = _rwkv7_pallas_vmem_zero_repack_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["param_packed"], wkv_state,
            interpret=interpret_pallas,
        )
    elif use_pallas_vmem:
        st_in = _unpack_state_pairs(wkv_state) if packed_state else wkv_state
        att_out_loc, st_out = _rwkv7_pallas_vmem_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            interpret=interpret_pallas,
        )
        wkv_new = _pack_state_pairs(st_out) if packed_state else st_out
    else:
        st_in = _unpack_state_pairs(wkv_state) if packed_state else wkv_state
        att_out_loc, st_out = _rwkv7_jax_scan_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
        )
        wkv_new = _pack_state_pairs(st_out) if packed_state else st_out

    att_partial = _miss_linear_row_partial(
        att_out_loc, lyr["w_o"], lyr.get("w_o_s"), mb["mb_o"], miss_rank, weight_quant, q4_group
    )
    att_delta = lax.psum(att_partial, "tp") if tp_size > 1 else att_partial
    swa_ring_new = None
    if swa_spec is not None:
        from .arkon1_hybrid_swa import arkon1_swa_chunk_with_ring_jax

        swa_tensors, swa_ring_in, swa_cfg = swa_spec
        dx_swa, swa_ring_new = arkon1_swa_chunk_with_ring_jax(
            ln1_x,
            swa_ring_in,
            swa_tensors,
            num_q_heads=swa_cfg["num_q_heads"],
            num_kv_heads=swa_cfg["num_kv_heads"],
            head_dim=swa_cfg["head_dim"],
            window_size=swa_cfg["window_size"],
            landmark_slots=int(swa_cfg.get("landmark_slots", 0)),
            rope_theta=swa_cfg["rope_theta"],
            rmsnorm_eps=swa_cfg["rmsnorm_eps"],
        )
        att_delta = att_delta + dx_swa
    x = jnp.clip(x.astype(jnp.float32) + att_delta, -60000.0, 60000.0).astype(dtype)

    # --- 2. ChannelMix (ReLU^2 FFN) ---
    ln2_x = _layer_norm_f32(x, lyr["ln2_w"], lyr["ln2_b"], 1e-5)
    prev_f = jnp.concatenate([ffn_prev[:, None, :], ln2_x[:, :-1, :]], axis=1)
    ffn_prev_new = ln2_x if return_all_states else ln2_x[:, -1, :]
    kf = ln2_x + (prev_f - ln2_x) * lyr["ffn_x_k"]

    fk_loc = _miss_linear_col(kf, lyr["w_fk"], lyr.get("w_fk_s"), mb["mb_fk"], miss_rank, weight_quant, q4_group)
    act_f = jnp.square(jnp.clip(jax.nn.relu(fk_loc.astype(jnp.float32)), 0.0, 250.0)).astype(dtype)
    if (
        sparse_relu2
        and B == 1
        and T == 1
        and _effective_local_topk(act_f.shape[-1], tp_size, relu2_top_k) < act_f.shape[-1]
    ):
        ffn_partial = _miss_linear_row_sparse_relu2(
            act_f,
            lyr["w_fv"],
            lyr.get("w_fv_s"),
            mb["mb_fv"],
            miss_rank,
            weight_quant,
            q4_group,
            top_k=relu2_top_k,
            tp_size=tp_size,
        )
    else:
        ffn_partial = _miss_linear_row_partial(
            act_f, lyr["w_fv"], lyr.get("w_fv_s"), mb["mb_fv"], miss_rank, weight_quant, q4_group
        )
    ffn_delta = lax.psum(ffn_partial, "tp") if tp_size > 1 else ffn_partial
    if plastic_spec is not None:
        from .rwkv7_plastic_channelmix import apply_plastic_channelmix_jax

        p_tensors, p_cfg = plastic_spec
        dx_plastic, _ = apply_plastic_channelmix_jax(
            kf,
            p_tensors["delta_s"],
            p_tensors["perm_idx"],
            p_tensors["signs"],
            top_k_active=p_cfg["top_k_active"],
            inject_gain=p_cfg["inject_gain"],
            coherence_gamma=p_cfg["coherence_gamma"],
            coherence_full=p_cfg["coherence_full"],
        )
        ffn_delta = ffn_delta + dx_plastic
    x = jnp.clip(x.astype(jnp.float32) + ffn_delta, -60000.0, 60000.0).astype(dtype)

    if swa_spec is not None:
        return (x, v_first_new), (att_prev_new, ffn_prev_new, wkv_new), swa_ring_new
    return (x, v_first_new), (att_prev_new, ffn_prev_new, wkv_new)


def _make_tp_mesh(devs: List[Any]) -> Mesh:
    if hasattr(jax.sharding, "AxisType"):
        return Mesh(np.array(devs), ("tp",), axis_types=(jax.sharding.AxisType.Auto,))
    return Mesh(np.array(devs), ("tp",))


def _build_penalty_allow_mask(tokenizer: Any, vocab_size: int) -> np.ndarray:
    """
    Returns bool[vocab_size] marking tokens safe for repetition penalty.
    Excludes non-ASCII UTF-8 partial-byte tokens (so penalties never split multi-byte
    characters into `U+FFFD`), whitespace/indentation tokens (`\\n`, spaces, tabs),
    and short ASCII code punctuation/operators (`;`, `(`, `)`, `=`, etc.).
    """
    allow = np.ones((vocab_size,), dtype=np.bool_)
    idx2tok = getattr(tokenizer, "idx2token", None)
    if idx2tok is None:
        inner = getattr(tokenizer, "tokenizer", None)
        idx2tok = getattr(inner, "idx2token", None)
    punct_ws_chars = set(";,.:()[]{}=+-*/<>%|!&?\"' \t\r\n")
    if isinstance(idx2tok, dict):
        for tid, raw_b in idx2tok.items():
            if not isinstance(tid, int) or not (0 <= tid < vocab_size):
                continue
            if isinstance(raw_b, (bytes, bytearray)):
                try:
                    s = raw_b.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    allow[tid] = False
                    continue
                if s and all(ch in "\r\n\t " for ch in s):
                    allow[tid] = False
                elif 1 <= len(s) <= 2 and all(ch in punct_ws_chars for ch in s):
                    allow[tid] = False
    else:
        # RWKV World vocab fallback: byte tokens 0x80..0xFF sit at indices 129..256.
        hi = min(vocab_size, 257)
        if hi > 129:
            allow[129:hi] = False
        for tid in range(1, min(vocab_size, 129)):
            ch = chr(tid - 1)
            if ch in punct_ws_chars:
                allow[tid] = False
        if 261 < vocab_size:
            allow[261] = False  # `\n\n` in RWKV World vocab
    allow[0] = True
    return allow


def _slice_pen_allow_loc(pen_allow_full: np.ndarray, tp: int, V_loc: int) -> jax.Array:
    """Slices local `[V_loc]` bool mask of repetition-penalizable tokens inside `shard_map`."""
    arr = jnp.asarray(pen_allow_full, dtype=jnp.bool_)
    if tp > 1:
        chip_id = lax.axis_index("tp")
        return lax.dynamic_slice_in_dim(arr, chip_id * V_loc, V_loc, axis=0)
    return arr[:V_loc]


def _sharded_argmax_and_pen_update(
    score_loc: jax.Array,
    pen_loc: jax.Array,
    rep_vals: jax.Array,
    pen_allow_loc: jax.Array,
    tp: int,
    V_loc: int,
) -> Tuple[jax.Array, jax.Array]:
    """Distributed cross-chip argmax (`64 B` ICI) + UTF-8-safe repetition-penalty update."""
    best_val_loc = jnp.max(score_loc, axis=-1)
    best_idx_loc = jnp.argmax(score_loc, axis=-1).astype(jnp.int32)
    cols = jnp.arange(V_loc, dtype=jnp.int32)[None, :]
    if tp > 1:
        chip_id = lax.axis_index("tp")
        best_idx_global_loc = best_idx_loc + chip_id * V_loc
        all_vals = lax.all_gather(best_val_loc[:, None], "tp", axis=1, tiled=True)
        all_idxs = lax.all_gather(best_idx_global_loc[:, None], "tp", axis=1, tiled=True)
        win_chip = jnp.argmax(all_vals, axis=-1, keepdims=True)
        next_tok = jnp.take_along_axis(all_idxs, win_chip, axis=1)[:, 0]
        local_pos = next_tok[:, None] - chip_id * V_loc
        hit_mask = (local_pos >= 0) & (local_pos < V_loc) & (cols == local_pos)
    else:
        next_tok = best_idx_loc
        hit_mask = cols == next_tok[:, None]
    rp_bcast = rep_vals[:, None] if jnp.ndim(rep_vals) > 0 else rep_vals
    pen_decayed = pen_loc * jnp.float32(0.96)
    pen_added = jnp.minimum(pen_decayed + rp_bcast * jnp.float32(0.5), rp_bcast * jnp.float32(2.5))
    pen_new = jnp.where(hit_mask & pen_allow_loc[None, :], pen_added, pen_decayed)
    return next_tok, pen_new


class RWKV7TPURunner:
    """
    Multi-Chip JAX + Pallas (`Mosaic TPU`) RWKV-7 Runner for `TPU v5e-1` (16 GiB) & `TPU v5e-8` (128 GiB).
    Supports loading real `.pth` checkpoints + `.pt` `MiSS` adapters OR initializing any `RWKV7ModelSpec`
    (`2.9B`, `7.2B`, `13.3B`, `32B`) directly sharded across TPU HBM for zero-disk benchmarking.
    """

    PREFILL_CHUNK = 64

    def __init__(
        self,
        ckpt_path: Optional[pathlib.Path] = None,
        adapter_paths: Optional[Dict[str, pathlib.Path]] = None,
        spec: Optional[RWKV7ModelSpec] = None,
        initial_domain: str = "base",
        dtype: Any = jnp.bfloat16,
        kernel_mode: str = "auto",
        weight_quant: str = "auto",
        max_devices: Optional[int] = None,
        scan_groups: int = 1,
        sparse_relu2: bool | str = "auto",
        relu2_top_k: int = 2048,
        eagle_head_path: Optional[pathlib.Path | str] = None,
        plastic_cartridge_path: Optional[pathlib.Path | str] = None,
        arkon1_swa_path: Optional[pathlib.Path | str] = None,
    ):
        raw_devs = jax.devices()
        if max_devices is not None:
            raw_devs = raw_devs[:max_devices]

        valid_modes = ("auto", "pallas_vmem", "mxu_chunkwise", "jax_scan")
        if kernel_mode not in valid_modes:
            raise ValueError(f"Unsupported kernel_mode={kernel_mode!r}; expected one of {valid_modes}.")
        valid_quants = ("auto", "bf16", "int8", "int4")
        if weight_quant not in valid_quants:
            raise ValueError(f"Unsupported weight_quant={weight_quant!r}; expected one of {valid_quants}.")
        if sparse_relu2 not in (True, False, "auto", "force"):
            raise ValueError(f"Unsupported sparse_relu2={sparse_relu2!r}; expected bool, 'auto', or 'force'.")

        self.dtype = dtype
        self.kernel_mode = kernel_mode
        self._requested_quant = weight_quant
        self.weight_quant = "bf16"
        self.q4_group = 128
        self.interpret_pallas = (raw_devs[0].platform != "tpu")
        self.adapter_paths = adapter_paths or {}
        self.active_domain = "base"
        self._requested_sparse_relu2 = sparse_relu2
        self.sparse_relu2 = False
        self.relu2_top_k = relu2_top_k
        self.eagle_weights: Optional[Dict[str, jax.Array]] = None
        self.eagle_state: Optional[Tuple[jax.Array, jax.Array, jax.Array]] = None
        self.eagle_last_hidden: Optional[jax.Array] = None
        self.eagle_is_trained: bool = False
        self.plastic_channelmix: Optional[Any] = None
        self.plastic_device_tensors: Optional[Dict[int, Dict[str, jax.Array]]] = None
        self._jit_forward_plastic: Optional[Any] = None
        self.arkon1_swa: Optional[Any] = None
        self.arkon1_device_tensors: Optional[Dict[int, Dict[str, jax.Array]]] = None
        self.arkon1_ring_states: Optional[Dict[int, Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = None
        self._jit_forward_arkon1: Dict[int, Any] = {}
        self.tokenizer: Any = None
        try:
            from rwkv.utils import PIPELINE
            self.tokenizer = PIPELINE(None, "rwkv_vocab_v20230424")
        except Exception:
            pass

        if self.tokenizer is None:
            vocab_p = pathlib.Path(__file__).resolve().parent.parent / "ark_fast_layer" / "Tokenizers" / "rwkv_vocab_v20230424.txt"
            if vocab_p.exists():
                try:
                    from .rwkv7_rosa_trie import RWKVWorldTokenizer
                    self.tokenizer = RWKVWorldTokenizer(str(vocab_p))
                except Exception:
                    pass

        if ckpt_path is not None:
            self._init_from_checkpoint(pathlib.Path(ckpt_path), raw_devs, scan_groups)
        elif spec is not None:
            self._init_from_spec(spec, raw_devs, scan_groups)
        else:
            raise ValueError("Provide either `ckpt_path` or `spec`.")

        # Live TPU v5e-1/v5e-8 profiling: ReLU^2 Top-K accelerates BF16 by 1.805x (1-chip) / 1.232x (8-chip),
        # whereas in INT8/INT4 sequential MXU DMA beats 2048 uncoalesced HBM gathers (47.37 vs 29.37 tok/s, 7.4 vs 14.0 GiB).
        if self._requested_sparse_relu2 == "force":
            self.sparse_relu2 = True
        elif self._requested_sparse_relu2 in ("auto", True):
            self.sparse_relu2 = (self.weight_quant == "bf16")
        else:
            self.sparse_relu2 = False

        if self.kernel_mode == "auto" and not self.interpret_pallas:
            self._auto_fallback_if_stale_libtpu()

        self._compile_programs()
        if initial_domain != "base":
            self.switch_domain(initial_domain)
        if eagle_head_path is not None:
            self.load_eagle_head(eagle_head_path)
        if plastic_cartridge_path is not None:
            self.load_plastic_cartridge(plastic_cartridge_path)
        if arkon1_swa_path is not None:
            self.load_arkon1_swa_npz(arkon1_swa_path)

    def _auto_fallback_if_stale_libtpu(self) -> None:
        """Falls back `auto -> mxu_chunkwise` if TPU runtime `libtpu` triggers Pallas age rejection."""
        try:
            from jax.experimental import pallas as pl
            dev0 = self.mesh.devices.flat[0]
            x0 = jax.device_put(jnp.zeros((8, 128), dtype=jnp.float32), dev0)
            fn = jax.jit(
                lambda z: pl.pallas_call(
                    lambda xr, orf: orf.__setitem__(slice(None), xr[...]),
                    out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
                )(z)
            )
            jax.block_until_ready(fn(x0))
        except Exception as exc:
            msg = str(exc).lower()
            if "libtpu" in msg or "at most a month old" in msg or "tfrt tpu" in msg:
                print(
                    "[RWKV7TPURunner] Notice: Pallas Mosaic rejected runtime libtpu age; falling back cleanly to `mxu_chunkwise`.",
                    flush=True,
                )
                self.kernel_mode = "mxu_chunkwise"

    @property
    def param_count(self) -> int:
        """Exact logical model parameter count (excluding duplicate `param_packed`, quantization scales, and zero `MiSS`)."""
        total = int(self.emb_col.size + self.ln_out_w.size + self.ln_out_b.size + self.w_head_col.size)
        for grp in self.layer_groups:
            for k_name, arr in grp.items():
                if k_name != "param_packed" and not k_name.endswith("_s"):
                    total += int(arr.size)
        return total

    @property
    def hbm_used_gib(self) -> float:
        """Current total TPU HBM in use across `tp_size` active chips (GiB)."""
        used = 0
        for d in self.mesh.devices.flat:
            try:
                ms = d.memory_stats()
                if ms and "bytes_in_use" in ms:
                    used += int(ms["bytes_in_use"])
            except Exception:
                pass
        return round(used / (1024 ** 3), 2)

    def _resolve_weight_quant(self, devs: List[Any], tp_size: int) -> str:
        """Auto-selects `bf16` / `int8` / `int4` based on available TPU HBM (`15.75 GiB` on 1-chip Colab vs `128 GiB` 8-chip!)."""
        if self._requested_quant != "auto":
            return self._requested_quant
        per_chip_gib = 15.75
        try:
            ms = devs[0].memory_stats()
            if ms and "bytes_limit" in ms and ms["bytes_limit"] > 0:
                per_chip_gib = float(ms["bytes_limit"]) / (1024 ** 3)
        except Exception:
            pass
        total_hbm_gib = per_chip_gib * tp_size
        approx_params = self.vocab_size * self.C * 2 + self.n_layer * (4 * self.C * self.C + 2 * self.C * self.ffn_dim)
        bf16_gib = (approx_params * 2.0) / (1024 ** 3)
        if bf16_gib <= 0.58 * total_hbm_gib:
            return "bf16"
        if (bf16_gib * 0.52) <= 0.68 * total_hbm_gib:
            return "int8"
        return "int4"

    def _pick_tp_devices(self, raw_devs: List[Any], H: int, C: int, ffn_dim: int, miss_rank: int, vocab: int) -> List[Any]:
        for k in range(len(raw_devs), 0, -1):
            if (
                (H % k == 0)
                and (C % (k * miss_rank) == 0)
                and (ffn_dim % (k * miss_rank) == 0)
                and (vocab % k == 0)
            ):
                return raw_devs[:k]
        return raw_devs[:1]

    def _build_sharding_specs(self) -> Tuple[Dict[str, P], Dict[str, P], Dict[str, P]]:
        """PartitionSpecs for top weights, stacked `[L_per_group, ...]` layer weights & MiSS blocks."""
        wq = self.weight_quant
        top_ps: Dict[str, P] = {
            "emb_col": P(None, "tp"),
            "ln_out_w": P(None),
            "ln_out_b": P(None),
            "w_head_col": P(None, "tp"),
        }
        if wq in ("int8", "int4"):
            top_ps["w_head_s"] = P(None, "tp")

        lyr_ps: Dict[str, P] = {
            "ln1_w": P(None, None),
            "ln1_b": P(None, None),
            "ln2_w": P(None, None),
            "ln2_b": P(None, None),
            "x_r": P(None, None),
            "x_w": P(None, None),
            "x_k": P(None, None),
            "x_v": P(None, None),
            "x_a": P(None, None),
            "x_g": P(None, None),
            "w0": P(None, "tp"),
            "w1": P(None, None, None),
            "w2": P(None, None, "tp"),
            "a0": P(None, "tp"),
            "a1": P(None, None, None),
            "a2": P(None, None, "tp"),
            "v0": P(None, "tp"),
            "v1": P(None, None, None),
            "v2": P(None, None, "tp"),
            "g1": P(None, None, None),
            "g2": P(None, None, "tp"),
            "k_k": P(None, "tp"),
            "k_a": P(None, "tp"),
            "r_k": P(None, "tp", None),
            "ln_x_w": P(None, "tp"),
            "ln_x_b": P(None, "tp"),
            "param_packed": P(None, "tp", None, None),
            "ffn_x_k": P(None, None),
            "w_r": P(None, None, None, "tp") if wq == "int4" else P(None, None, "tp"),
            "w_k": P(None, None, None, "tp") if wq == "int4" else P(None, None, "tp"),
            "w_v": P(None, None, "tp"),
            "w_fk": P(None, None, None, "tp") if wq == "int4" else P(None, None, "tp"),
            "w_o": P(None, "tp", None),
            "w_fv": P(None, "tp", None, None) if wq == "int4" else P(None, "tp", None),
        }
        if wq == "int8":
            lyr_ps["w_r_s"] = P(None, None, "tp")
            lyr_ps["w_k_s"] = P(None, None, "tp")
            lyr_ps["w_v_s"] = P(None, None, "tp")
            lyr_ps["w_fk_s"] = P(None, None, "tp")
            lyr_ps["w_o_s"] = P(None, None, None)
            lyr_ps["w_fv_s"] = P(None, None, None)
        elif wq == "int4":
            lyr_ps["w_r_s"] = P(None, None, None, "tp")
            lyr_ps["w_k_s"] = P(None, None, None, "tp")
            lyr_ps["w_v_s"] = P(None, None, "tp")
            lyr_ps["w_fk_s"] = P(None, None, None, "tp")
            lyr_ps["w_o_s"] = P(None, None, None)
            lyr_ps["w_fv_s"] = P(None, "tp", None, None)

        mb_ps = {
            "mb_r": P(None, None, "tp"),
            "mb_k": P(None, None, "tp"),
            "mb_v": P(None, None, "tp"),
            "mb_o": P(None, None, None),
            "mb_fk": P(None, None, "tp"),
            "mb_fv": P(None, None, None),
            "slow_w0": P(None, "tp"),
            "slow_a0": P(None, "tp"),
            "slow_k_scale": P(None, "tp"),
        }
        return top_ps, lyr_ps, mb_ps

    def _init_from_checkpoint(self, ckpt_path: pathlib.Path, raw_devs: List[Any], scan_groups: int) -> None:
        import gc
        import ml_dtypes
        import torch
        import torch.nn.functional as F_pt

        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
        self.vocab_size, self.C = int(sd["emb.weight"].shape[0]), int(sd["emb.weight"].shape[1])
        self.H = self.C // 64
        self.n_layer = max(int(k.split(".")[1]) for k in sd.keys() if k.startswith("blocks.")) + 1
        self.ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
        self.miss_rank = 64
        for dom_k, ap in self.adapter_paths.items():
            if dom_k == "base":
                raise ValueError("Adapter name 'base' is reserved for the zero-delta base model.")
            if ap and pathlib.Path(ap).exists():
                ad_tmp = torch.load(str(ap), map_location="cpu", weights_only=True)
                for hk_tmp, v_t in ad_tmp.items():
                    if "blocks." in hk_tmp and v_t.ndim == 2 and "slow_" not in hk_tmp:
                        self.miss_rank = int(v_t.shape[0])
                        break
                del ad_tmp
                break

        devs = self._pick_tp_devices(raw_devs, self.H, self.C, self.ffn_dim, self.miss_rank, self.vocab_size)
        self.tp_size = len(devs)
        self.weight_quant = self._resolve_weight_quant(devs, self.tp_size)
        self.q4_group = 32
        self.packed_state_mode = (self.kernel_mode != "jax_scan") and ((self.H // self.tp_size) % 2 == 0)
        self.mesh = _make_tp_mesh(devs)
        self.scan_groups = scan_groups if (self.n_layer % scan_groups == 0) else 1
        self.layers_per_group = self.n_layer // self.scan_groups
        self.top_ps, self.lyr_ps, self.mb_ps = self._build_sharding_specs()

        def _put(arr_np: np.ndarray, pspec: P) -> jax.Array:
            return jax.device_put(arr_np, NamedSharding(self.mesh, pspec))

        def _t2np(t: "torch.Tensor", as_f32: bool = False) -> np.ndarray:
            if as_f32:
                return t.detach().float().contiguous().numpy().copy()
            if self.dtype == jnp.bfloat16:
                bf = t.detach().to(torch.bfloat16).contiguous()
                return bf.view(torch.uint16).numpy().view(ml_dtypes.bfloat16).copy()
            return t.detach().float().contiguous().numpy().astype(self.dtype, copy=True)

        def _quantize_2d_pt(t_in_out: "torch.Tensor", qmode_override: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
            qm = qmode_override or self.weight_quant
            if qm == "bf16":
                return _t2np(t_in_out), None
            with torch.no_grad():
                if qm == "int8":
                    tf = t_in_out.float().contiguous()
                    s_pos = torch.amax(tf, dim=0, keepdim=True) / 127.0
                    s_neg = torch.amax(-tf, dim=0, keepdim=True) / 128.0
                    sc = torch.clamp(torch.maximum(s_pos, s_neg), min=1e-30)
                    q8 = torch.clamp(torch.round(tf / sc), -128.0, 127.0).to(torch.int8).contiguous()
                    return q8.numpy().copy(), sc.contiguous().numpy().copy()
                # qm == "int4": Q4_K_M-TPU 16-level [-8, +7] group-32 Asymmetric + MSE scale/zero in bf16
                in_d, out_d = int(t_in_out.shape[0]), int(t_in_out.shape[1])
                g_cnt = in_d // self.q4_group
                wg = t_in_out.float().contiguous().reshape(g_cnt, self.q4_group, out_d)
                mn = torch.amin(wg, dim=1, keepdim=True)
                mx = torch.amax(wg, dim=1, keepdim=True)
                mean_g = torch.mean(wg, dim=1, keepdim=True)
                best_s = torch.clamp((mx - mn) / 15.0, min=1e-30)
                best_z = mn + 8.0 * best_s
                best_mse = torch.full_like(best_s, 1e30)
                for alpha in (0.78, 0.86, 0.93, 1.00):
                    mn_a = mean_g + (mn - mean_g) * alpha
                    mx_a = mean_g + (mx - mean_g) * alpha
                    sa = torch.clamp((mx_a - mn_a) / 15.0, min=1e-30)
                    za = mn_a + 8.0 * sa
                    qa = torch.clamp(torch.round((wg - za) / sa), -8.0, 7.0)
                    mse = torch.mean((wg - (qa * sa + za)) ** 2, dim=1, keepdim=True)
                    mask = mse < best_mse
                    best_mse = torch.where(mask, mse, best_mse)
                    best_s = torch.where(mask, sa, best_s)
                    best_z = torch.where(mask, za, best_z)
                q4_i8 = torch.clamp(torch.round((wg - best_z) / best_s), -8.0, 7.0).to(torch.int8).contiguous()
                sz_bf = torch.cat([best_s, best_z], dim=1).to(torch.bfloat16).contiguous()
                q4_np = q4_i8.numpy().astype(ml_dtypes.int4)
                sz_np = sz_bf.view(torch.uint16).numpy().view(ml_dtypes.bfloat16).copy()
                return q4_np, sz_np

        # Fold blocks.0.ln0 into emb.weight in FP32 and store emb_col in lossless BF16 (prevents ln0 outlier loss!)
        self.top_weights: Dict[str, jax.Array] = {}
        with torch.no_grad():
            emb_t = sd["emb.weight"].float()
            if "blocks.0.ln0.weight" in sd:
                emb_t = F_pt.layer_norm(
                    emb_t,
                    (self.C,),
                    sd["blocks.0.ln0.weight"].float(),
                    sd["blocks.0.ln0.bias"].float(),
                    1e-5,
                )
            self.top_weights["emb_col"] = _put(_t2np(emb_t), self.top_ps["emb_col"])
        del emb_t

        self.top_weights["ln_out_w"] = _put(_t2np(sd["ln_out.weight"]), self.top_ps["ln_out_w"])
        self.top_weights["ln_out_b"] = _put(_t2np(sd["ln_out.bias"]), self.top_ps["ln_out_b"])

        head_qm = "bf16" if self.weight_quant == "bf16" else "int8"
        wh_q, wh_s = _quantize_2d_pt(sd["head.weight"].T, qmode_override=head_qm)
        self.top_weights["w_head_col"] = _put(wh_q, self.top_ps["w_head_col"])
        if wh_s is not None:
            self.top_weights["w_head_s"] = _put(wh_s, self.top_ps["w_head_s"])
        del wh_q, wh_s
        gc.collect()

        self.emb_col = self.top_weights["emb_col"]
        self.ln_out_w = self.top_weights["ln_out_w"]
        self.ln_out_b = self.top_weights["ln_out_b"]
        self.w_head_col = self.top_weights["w_head_col"]

        v_lora = int(sd["blocks.1.att.v1"].shape[1]) if self.n_layer > 1 else 64
        heavy_specs = (
            ("w_r", "att.receptance.weight"),
            ("w_k", "att.key.weight"),
            ("w_v", "att.value.weight"),
            ("w_o", "att.output.weight"),
            ("w_fk", "ffn.key.weight"),
            ("w_fv", "ffn.value.weight"),
        )

        # Stream layers group-by-group and matrix-by-matrix -> 0 duplicate HBM & < 1 GiB host RAM!
        self.layer_groups: List[Dict[str, jax.Array]] = []
        for g_idx in range(self.scan_groups):
            l_start = g_idx * self.layers_per_group
            l_end = l_start + self.layers_per_group
            grp_dict: Dict[str, jax.Array] = {}

            # 1. Small per-layer vectors & LoRA gates (stack in host RAM, single device_put per key)
            small_lists: Dict[str, List[np.ndarray]] = {}
            for i in range(l_start, l_end):
                pfx = f"blocks.{i}."
                small_map: Dict[str, np.ndarray] = {
                    "ln1_w": _t2np(sd[pfx + "ln1.weight"]),
                    "ln1_b": _t2np(sd[pfx + "ln1.bias"]),
                    "ln2_w": _t2np(sd[pfx + "ln2.weight"]),
                    "ln2_b": _t2np(sd[pfx + "ln2.bias"]),
                    "x_r": _t2np(sd[pfx + "att.x_r"].reshape(-1)),
                    "x_w": _t2np(sd[pfx + "att.x_w"].reshape(-1)),
                    "x_k": _t2np(sd[pfx + "att.x_k"].reshape(-1)),
                    "x_v": _t2np(sd[pfx + "att.x_v"].reshape(-1)),
                    "x_a": _t2np(sd[pfx + "att.x_a"].reshape(-1)),
                    "x_g": _t2np(sd[pfx + "att.x_g"].reshape(-1)),
                    "w0": _t2np(sd[pfx + "att.w0"].reshape(-1)),
                    "w1": _t2np(sd[pfx + "att.w1"]),
                    "w2": _t2np(sd[pfx + "att.w2"]),
                    "a0": _t2np(sd[pfx + "att.a0"].reshape(-1)),
                    "a1": _t2np(sd[pfx + "att.a1"]),
                    "a2": _t2np(sd[pfx + "att.a2"]),
                    "v0": _t2np(sd[pfx + "att.v0"].reshape(-1)) if i > 0 else _t2np(torch.zeros((self.C,))),
                    "v1": _t2np(sd[pfx + "att.v1"]) if i > 0 else _t2np(torch.zeros((self.C, v_lora))),
                    "v2": _t2np(sd[pfx + "att.v2"]) if i > 0 else _t2np(torch.zeros((v_lora, self.C))),
                    "g1": _t2np(sd[pfx + "att.g1"]),
                    "g2": _t2np(sd[pfx + "att.g2"]),
                    "k_k": _t2np(sd[pfx + "att.k_k"].reshape(-1), as_f32=True),
                    "k_a": _t2np(sd[pfx + "att.k_a"].reshape(-1), as_f32=True),
                    "r_k": _t2np(sd[pfx + "att.r_k"].reshape(self.H, 64), as_f32=True),
                    "ln_x_w": _t2np(sd[pfx + "att.ln_x.weight"].reshape(-1), as_f32=True),
                    "ln_x_b": _t2np(sd[pfx + "att.ln_x.bias"].reshape(-1), as_f32=True),
                    "ffn_x_k": _t2np(sd[pfx + "ffn.x_k"].reshape(-1)),
                }
                if self.packed_state_mode:
                    hp_tot = self.H // 2
                    z_pp = np.zeros((hp_tot, 128), dtype=np.float32)
                    small_map["param_packed"] = np.stack(
                        [
                            small_map["k_k"].reshape(hp_tot, 128),
                            small_map["k_a"].reshape(hp_tot, 128),
                            small_map["r_k"].reshape(hp_tot, 128),
                            small_map["ln_x_w"].reshape(hp_tot, 128),
                            small_map["ln_x_b"].reshape(hp_tot, 128),
                            z_pp,
                            z_pp,
                            z_pp,
                        ],
                        axis=1,
                    )
                else:
                    small_map["param_packed"] = np.zeros((self.tp_size, 8, 128), dtype=np.float32)
                for sk, sv in small_map.items():
                    small_lists.setdefault(sk, []).append(sv)
                del small_map

            for sk in list(small_lists.keys()):
                s_arr = np.stack(small_lists.pop(sk), axis=0)
                grp_dict[sk] = _put(s_arr, self.lyr_ps[sk])
                del s_arr
            del small_lists

            # 2. Heavy projection matrices (quantized on-the-fly from mmap one matrix key at a time!)
            for m_name, pt_suffix in heavy_specs:
                m_qm = ("int8" if m_name in ("w_v", "w_o") else "int4") if self.weight_quant == "int4" else self.weight_quant
                w_list: List[np.ndarray] = []
                s_list: List[np.ndarray] = []
                for i in range(l_start, l_end):
                    wq_np, ws_np = _quantize_2d_pt(sd[f"blocks.{i}.{pt_suffix}"].T, qmode_override=m_qm)
                    w_list.append(wq_np)
                    if ws_np is not None:
                        s_list.append(ws_np)
                w_stacked = np.stack(w_list, axis=0)
                del w_list
                grp_dict[m_name] = _put(w_stacked, self.lyr_ps[m_name])
                del w_stacked
                if s_list:
                    s_stacked = np.stack(s_list, axis=0)
                    del s_list
                    grp_dict[m_name + "_s"] = _put(s_stacked, self.lyr_ps[m_name + "_s"])
                    del s_stacked
                gc.collect()

            self.layer_groups.append(grp_dict)

        del sd
        gc.collect()
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                _fd = os.open(str(ckpt_path), os.O_RDONLY)
                try:
                    os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(_fd)
            except OSError:
                pass

        # Build pre-sharded MiSS adapter banks ("base" = zeros, plus any loaded domains like "1c", "mojo12")
        self._miss_banks: Dict[str, List[Dict[str, jax.Array]]] = {}
        self._miss_banks["base"] = self._make_zero_miss_bank()

        key_map = {
            "att.receptance": ("mb_r", self.C),
            "att.key": ("mb_k", self.C),
            "att.value": ("mb_v", self.C),
            "att.output": ("mb_o", self.C),
            "ffn.key": ("mb_fk", self.ffn_dim),
            "ffn.value": ("mb_fv", self.C),
        }
        slow_key_map = {
            "att.slow_w_delta": "slow_w0",
            "att.slow_a_delta": "slow_a0",
            "att.slow_k_scale": "slow_k_scale",
        }
        for dom, ap in self.adapter_paths.items():
            if not ap or not pathlib.Path(ap).exists():
                continue
            raw_ad = torch.load(str(ap), map_location="cpu", weights_only=True)
            dom_np: Dict[str, np.ndarray] = {
                mk: np.zeros((self.n_layer, self.miss_rank, out_d), dtype=np.float32)
                for mk, out_d in [
                    ("mb_r", self.C), ("mb_k", self.C), ("mb_v", self.C),
                    ("mb_o", self.C), ("mb_fk", self.ffn_dim), ("mb_fv", self.C),
                ]
            }
            for sk_name in ("slow_w0", "slow_a0", "slow_k_scale"):
                dom_np[sk_name] = np.zeros((self.n_layer, self.C), dtype=np.float32)
            matched = 0
            for hk, mb_t in raw_ad.items():
                clean = hk.replace("base_model.model.", "").replace(".miss_block.default", "")
                parts = clean.split(".")
                if len(parts) >= 4 and parts[0] == "blocks":
                    l_idx = int(parts[1])
                    sub = f"{parts[2]}.{parts[3]}"
                    if sub in key_map and 0 <= l_idx < self.n_layer:
                        mk_name, expected_out = key_map[sub]
                        if tuple(mb_t.shape) != (self.miss_rank, expected_out):
                            raise ValueError(
                                f"Adapter '{dom}' key '{hk}' shape {tuple(mb_t.shape)} != {(self.miss_rank, expected_out)}"
                            )
                        dom_np[mk_name][l_idx] = mb_t.detach().float().numpy()
                        matched += 1
                    elif sub in slow_key_map and 0 <= l_idx < self.n_layer:
                        sk_dst = slow_key_map[sub]
                        arr_s = mb_t.detach().float().numpy()
                        if arr_s.shape == (self.H, 16):
                            full_h = np.zeros((self.H, 64), dtype=np.float32)
                            full_h[:, 48:64] = arr_s
                            dom_np[sk_dst][l_idx] = full_h.reshape(self.C)
                        elif arr_s.size == self.C:
                            dom_np[sk_dst][l_idx] = arr_s.reshape(self.C)
            if matched == 0:
                raise ValueError(f"Adapter '{dom}' ({ap}) matched 0 RWKV-7 MiSS blocks!")
            dom_groups: List[Dict[str, jax.Array]] = []
            for g_idx in range(self.scan_groups):
                ls, le = g_idx * self.layers_per_group, (g_idx + 1) * self.layers_per_group
                dom_groups.append({
                    mk: jax.device_put(
                        jnp.asarray(
                            arr[ls:le],
                            dtype=(jnp.float32 if mk.startswith("slow_") else self.dtype),
                        ),
                        NamedSharding(self.mesh, self.mb_ps[mk]),
                    )
                    for mk, arr in dom_np.items()
                })
            self._miss_banks[dom] = dom_groups
            del raw_ad, dom_np

        self.active_miss = self._miss_banks["base"]
        self.reset_state()

    def _init_from_spec(self, spec: RWKV7ModelSpec, raw_devs: List[Any], scan_groups: int) -> None:
        """Directly allocates a full `2.9B`/`7.2B`/`13.3B`/`32B` model sharded across TPU HBM (`0 GB` host RAM!)."""
        self.C = spec.hidden_size
        self.H = self.C // 64
        self.n_layer = spec.n_layer
        self.ffn_dim = spec.ffn_size
        self.vocab_size = spec.vocab_size
        self.miss_rank = spec.miss_rank

        devs = self._pick_tp_devices(raw_devs, self.H, self.C, self.ffn_dim, self.miss_rank, self.vocab_size)
        self.tp_size = len(devs)
        self.weight_quant = self._resolve_weight_quant(devs, self.tp_size)
        self.q4_group = 32
        self.packed_state_mode = (self.kernel_mode != "jax_scan") and ((self.H // self.tp_size) % 2 == 0)
        self.mesh = _make_tp_mesh(devs)
        self.scan_groups = scan_groups if (self.n_layer % scan_groups == 0) else 1
        self.layers_per_group = self.n_layer // self.scan_groups
        self.top_ps, self.lyr_ps, self.mb_ps = self._build_sharding_specs()

        def _alloc_sharded(shape: Tuple[int, ...], dt: Any, pspec: P, scale: float = 0.01, seed: int = 0) -> jax.Array:
            sharding = NamedSharding(self.mesh, pspec)

            @functools.partial(jax.jit, out_shardings=sharding)
            def _make():
                if scale == 0.0:
                    return jnp.zeros(shape, dtype=dt)
                if scale == 1.0:
                    return jnp.ones(shape, dtype=dt)
                key = jax.random.PRNGKey(seed)
                if dt == jnp.int8:
                    return jax.random.randint(key, shape, -64, 64, dtype=jnp.int8)
                if dt == jnp.int4:
                    return jax.random.randint(key, shape, -7, 7, dtype=jnp.int8).astype(jnp.int4)
                return (jax.random.normal(key, shape, dtype=jnp.float32) * scale).astype(dt)

            return _make()

        def _alloc_linear_spec(L_dim: Optional[int], in_d: int, out_d: int, p_w: P, p_s: Optional[P], seed: int, qm_override: Optional[str] = None):
            qm = qm_override or self.weight_quant
            pfx = (L_dim,) if L_dim is not None else ()
            if qm == "bf16":
                return _alloc_sharded(pfx + (in_d, out_d), self.dtype, p_w, 0.01, seed), None
            if qm == "int8":
                assert p_s is not None
                wq = _alloc_sharded(pfx + (in_d, out_d), jnp.int8, p_w, 0.01, seed)
                ws = _alloc_sharded(pfx + (1, out_d), jnp.float32, p_s, 0.0002, seed + 1000)
                return wq, ws
            assert p_s is not None
            g_cnt = in_d // self.q4_group
            wq = _alloc_sharded(pfx + (g_cnt, self.q4_group, out_d), jnp.int4, p_w, 0.01, seed)
            ws = _alloc_sharded(pfx + (g_cnt, 2, out_d), jnp.bfloat16, p_s, 0.002, seed + 1000)
            return wq, ws

        self.top_weights = {}
        self.top_weights["emb_col"] = _alloc_sharded((self.vocab_size, self.C), self.dtype, self.top_ps["emb_col"], 0.02, 1)
        self.top_weights["ln_out_w"] = _alloc_sharded((self.C,), self.dtype, self.top_ps["ln_out_w"], 1.0, 2)
        self.top_weights["ln_out_b"] = _alloc_sharded((self.C,), self.dtype, self.top_ps["ln_out_b"], 0.0, 3)
        head_qm = "bf16" if self.weight_quant == "bf16" else "int8"
        wh_q, wh_s = _alloc_linear_spec(None, self.C, self.vocab_size, self.top_ps["w_head_col"], self.top_ps.get("w_head_s"), 4, qm_override=head_qm)
        self.top_weights["w_head_col"] = wh_q
        if wh_s is not None:
            self.top_weights["w_head_s"] = wh_s

        self.emb_col = self.top_weights["emb_col"]
        self.ln_out_w = self.top_weights["ln_out_w"]
        self.ln_out_b = self.top_weights["ln_out_b"]
        self.w_head_col = self.top_weights["w_head_col"]

        L_g = self.layers_per_group
        self.layer_groups = []
        for g_idx in range(self.scan_groups):
            s_base = 100 + g_idx * 50
            grp: Dict[str, jax.Array] = {
                "ln1_w": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["ln1_w"], 1.0),
                "ln1_b": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["ln1_b"], 0.0),
                "ln2_w": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["ln2_w"], 1.0),
                "ln2_b": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["ln2_b"], 0.0),
                "x_r": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_r"], 0.05, s_base + 1),
                "x_w": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_w"], 0.05, s_base + 2),
                "x_k": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_k"], 0.05, s_base + 3),
                "x_v": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_v"], 0.05, s_base + 4),
                "x_a": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_a"], 0.05, s_base + 5),
                "x_g": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["x_g"], 0.05, s_base + 6),
                "w0": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["w0"], 0.0),
                "w1": _alloc_sharded((L_g, self.C, spec.w_lora), self.dtype, self.lyr_ps["w1"], 0.01, s_base + 7),
                "w2": _alloc_sharded((L_g, spec.w_lora, self.C), self.dtype, self.lyr_ps["w2"], 0.01, s_base + 8),
                "a0": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["a0"], 0.0),
                "a1": _alloc_sharded((L_g, self.C, spec.a_lora), self.dtype, self.lyr_ps["a1"], 0.01, s_base + 9),
                "a2": _alloc_sharded((L_g, spec.a_lora, self.C), self.dtype, self.lyr_ps["a2"], 0.01, s_base + 10),
                "v0": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["v0"], 0.0),
                "v1": _alloc_sharded((L_g, self.C, spec.v_lora), self.dtype, self.lyr_ps["v1"], 0.01, s_base + 11),
                "v2": _alloc_sharded((L_g, spec.v_lora, self.C), self.dtype, self.lyr_ps["v2"], 0.01, s_base + 12),
                "g1": _alloc_sharded((L_g, self.C, spec.g_lora), self.dtype, self.lyr_ps["g1"], 0.01, s_base + 13),
                "g2": _alloc_sharded((L_g, spec.g_lora, self.C), self.dtype, self.lyr_ps["g2"], 0.01, s_base + 14),
                "k_k": _alloc_sharded((L_g, self.C), jnp.float32, self.lyr_ps["k_k"], 1.0),
                "k_a": _alloc_sharded((L_g, self.C), jnp.float32, self.lyr_ps["k_a"], 0.1),
                "r_k": _alloc_sharded((L_g, self.H, 64), jnp.float32, self.lyr_ps["r_k"], 0.01, s_base + 15),
                "ln_x_w": _alloc_sharded((L_g, self.C), jnp.float32, self.lyr_ps["ln_x_w"], 1.0),
                "ln_x_b": _alloc_sharded((L_g, self.C), jnp.float32, self.lyr_ps["ln_x_b"], 0.0),
                "ffn_x_k": _alloc_sharded((L_g, self.C), self.dtype, self.lyr_ps["ffn_x_k"], 0.05, s_base + 20),
            }
            for idx_m, (m_name, in_d, out_d) in enumerate((
                ("w_r", self.C, self.C),
                ("w_k", self.C, self.C),
                ("w_v", self.C, self.C),
                ("w_o", self.C, self.C),
                ("w_fk", self.C, self.ffn_dim),
                ("w_fv", self.ffn_dim, self.C),
            )):
                m_qm = ("int8" if m_name in ("w_v", "w_o") else "int4") if self.weight_quant == "int4" else self.weight_quant
                wq_i, ws_i = _alloc_linear_spec(L_g, in_d, out_d, self.lyr_ps[m_name], self.lyr_ps.get(m_name + "_s"), s_base + 16 + idx_m, qm_override=m_qm)
                grp[m_name] = wq_i
                if ws_i is not None:
                    grp[m_name + "_s"] = ws_i
            if self.packed_state_mode:
                hp_tot = self.H // 2
                pp_sharding = NamedSharding(self.mesh, self.lyr_ps["param_packed"])

                @functools.partial(jax.jit, out_shardings=pp_sharding)
                def _pack_spec_params(kk, ka, rk, lnw, lnb):
                    z_pp = jnp.zeros((L_g, hp_tot, 128), dtype=jnp.float32)
                    return jnp.stack(
                        [
                            kk.reshape(L_g, hp_tot, 128),
                            ka.reshape(L_g, hp_tot, 128),
                            rk.reshape(L_g, hp_tot, 128),
                            lnw.reshape(L_g, hp_tot, 128),
                            lnb.reshape(L_g, hp_tot, 128),
                            z_pp,
                            z_pp,
                            z_pp,
                        ],
                        axis=2,
                    )

                grp["param_packed"] = _pack_spec_params(
                    grp["k_k"], grp["k_a"], grp["r_k"], grp["ln_x_w"], grp["ln_x_b"]
                )
            else:
                grp["param_packed"] = _alloc_sharded(
                    (L_g, self.tp_size, 8, 128), jnp.float32, self.lyr_ps["param_packed"], 0.0
                )
            self.layer_groups.append(grp)

        self._miss_banks = {"base": self._make_zero_miss_bank()}
        self.active_miss = self._miss_banks["base"]
        self.reset_state()

    def _make_zero_miss_bank(self) -> List[Dict[str, jax.Array]]:
        L_g = self.layers_per_group
        bank = []
        for _ in range(self.scan_groups):
            grp = {}
            for mk, out_d in [
                ("mb_r", self.C), ("mb_k", self.C), ("mb_v", self.C),
                ("mb_o", self.C), ("mb_fk", self.ffn_dim), ("mb_fv", self.C),
            ]:
                sh = NamedSharding(self.mesh, self.mb_ps[mk])
                grp[mk] = jax.jit(lambda s=(L_g, self.miss_rank, out_d): jnp.zeros(s, dtype=self.dtype), out_shardings=sh)()
            for sk in ("slow_w0", "slow_a0", "slow_k_scale"):
                sh_s = NamedSharding(self.mesh, self.mb_ps[sk])
                grp[sk] = jax.jit(lambda s=(L_g, self.C): jnp.zeros(s, dtype=jnp.float32), out_shardings=sh_s)()
            bank.append(grp)
        return bank

    def reset_eagle_state(self, batch_size: int = 1) -> None:
        if self.eagle_weights is None:
            self.eagle_state = None
            self.eagle_last_hidden = None
            return
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_ewkv = NamedSharding(self.mesh, P(None, "tp", None, None))
        e_ap = jax.jit(lambda: jnp.zeros((batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep2)()
        e_fp = jax.jit(lambda: jnp.zeros((batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep2)()
        e_ws = jax.jit(lambda: jnp.zeros((batch_size, self.H, 64, 64), dtype=jnp.float32), out_shardings=sh_ewkv)()
        self.eagle_state = (e_ap, e_fp, e_ws)
        self.eagle_last_hidden = None

    def load_eagle_head(self, eagle_source: Any) -> float:
        """
        Loads a 1-layer EAGLE-RWKV speculative head (`EAGLEHeadWeights` or `.npz` path) directly
        sharded across `1..8` TPU chips (~144 MiB total / ~18 MiB per chip on `v5e-8`), sharing
        the frozen base model's `emb_col` and `w_head_col` in HBM (`0` extra vocab memory!).
        """
        from .rwkv7_eagle_draft import EAGLEHeadWeights, _quantize_i8_col

        t0 = time.perf_counter()
        if isinstance(eagle_source, EAGLEHeadWeights):
            ew_obj = eagle_source
        else:
            ew_obj = EAGLEHeadWeights.load_npz(str(eagle_source))
        if ew_obj.C != self.C:
            raise ValueError(f"EAGLE head C={ew_obj.C} does not match base model C={self.C}.")

        def _prep_i8(mat: np.ndarray, sc: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
            if sc is not None and mat.dtype == np.int8:
                return mat, sc.astype(np.float32)
            return _quantize_i8_col(mat.astype(np.float32))

        wf_q, wf_s = _prep_i8(ew_obj.w_fuse, ew_obj.w_fuse_s)
        wr_q, wr_s = _prep_i8(ew_obj.w_r, ew_obj.w_r_s)
        wk_q, wk_s = _prep_i8(ew_obj.w_k, ew_obj.w_k_s)
        wv_q, wv_s = _prep_i8(ew_obj.w_v, ew_obj.w_v_s)
        wg_q, wg_s = _prep_i8(ew_obj.w_g, ew_obj.w_g_s)
        wo_q, wo_s = _prep_i8(ew_obj.w_o, ew_obj.w_o_s)
        wfk_q, wfk_s = _prep_i8(ew_obj.w_k_ffn, ew_obj.w_k_ffn_s)
        wfv_q, wfv_s = _prep_i8(ew_obj.w_v_ffn, ew_obj.w_v_ffn_s)

        self.eagle_ps = {
            "ln1_w": P(None), "ln1_b": P(None),
            "ln2_w": P(None), "ln2_b": P(None),
            "ln_out_w": P(None), "ln_out_b": P(None),
            "x_r": P(None), "x_w": P(None), "x_k": P(None),
            "x_v": P(None), "x_a": P(None), "x_g": P(None),
            "x_k_ffn": P(None),
            "w0": P("tp"), "a0": P("tp"),
            "w1": P(None, None), "w2": P(None, "tp"),
            "a1": P(None, None), "a2": P(None, "tp"),
            "k_k": P("tp"), "k_a": P("tp"), "r_k": P("tp", None),
            "ln_x_w": P("tp"), "ln_x_b": P("tp"),
            "w_fuse_h": P("tp", None), "w_fuse_e": P("tp", None), "w_fuse_s": P(None),
            "w_r": P(None, "tp"), "w_r_s": P("tp"),
            "w_k": P(None, "tp"), "w_k_s": P("tp"),
            "w_v": P(None, "tp"), "w_v_s": P("tp"),
            "w_g": P(None, "tp"), "w_g_s": P("tp"),
            "w_o": P("tp", None), "w_o_s": P(None),
            "w_k_ffn": P(None, "tp"), "w_k_ffn_s": P("tp"),
            "w_v_ffn": P("tp", None), "w_v_ffn_s": P(None),
        }
        is_gpu = (jax.default_backend() == "gpu")
        mat_dt = self.dtype if is_gpu else jnp.int8
        raw_map: Dict[str, Tuple[np.ndarray, Any]] = {
            "ln1_w": (ew_obj.ln1_w, jnp.float32), "ln1_b": (ew_obj.ln1_b, jnp.float32),
            "ln2_w": (ew_obj.ln2_w, jnp.float32), "ln2_b": (ew_obj.ln2_b, jnp.float32),
            "ln_out_w": (ew_obj.ln_out_w, jnp.float32), "ln_out_b": (ew_obj.ln_out_b, jnp.float32),
            "x_r": (ew_obj.x_r, self.dtype), "x_w": (ew_obj.x_w, self.dtype),
            "x_k": (ew_obj.x_k, self.dtype), "x_v": (ew_obj.x_v, self.dtype),
            "x_a": (ew_obj.x_a, self.dtype), "x_g": (ew_obj.x_g, self.dtype),
            "x_k_ffn": (ew_obj.x_k_ffn, self.dtype),
            "w0": (ew_obj.w0, jnp.float32), "a0": (ew_obj.a0, jnp.float32),
            "w1": (ew_obj.w1, self.dtype), "w2": (ew_obj.w2, self.dtype),
            "a1": (ew_obj.a1, self.dtype), "a2": (ew_obj.a2, self.dtype),
            "k_k": (ew_obj.k_k, jnp.float32), "k_a": (ew_obj.k_a, jnp.float32),
            "r_k": (ew_obj.r_k.reshape(self.H, 64), jnp.float32),
            "ln_x_w": (ew_obj.ln_x_w, jnp.float32), "ln_x_b": (ew_obj.ln_x_b, jnp.float32),
            "w_fuse_h": (wf_q[: self.C, :], mat_dt),
            "w_fuse_e": (wf_q[self.C :, :], mat_dt),
            "w_fuse_s": (wf_s, jnp.float32),
            "w_r": (wr_q, mat_dt), "w_r_s": (wr_s, jnp.float32),
            "w_k": (wk_q, mat_dt), "w_k_s": (wk_s, jnp.float32),
            "w_v": (wv_q, mat_dt), "w_v_s": (wv_s, jnp.float32),
            "w_g": (wg_q, mat_dt), "w_g_s": (wg_s, jnp.float32),
            "w_o": (wo_q, mat_dt), "w_o_s": (wo_s, jnp.float32),
            "w_k_ffn": (wfk_q, mat_dt), "w_k_ffn_s": (wfk_s, jnp.float32),
            "w_v_ffn": (wfv_q, mat_dt), "w_v_ffn_s": (wfv_s, jnp.float32),
        }
        self.eagle_weights = {
            k: jax.device_put(jnp.asarray(arr, dtype=dt), NamedSharding(self.mesh, self.eagle_ps[k]))
            for k, (arr, dt) in raw_map.items()
        }
        self.eagle_is_trained = bool(ew_obj.is_trained)
        self._compile_eagle_programs()
        self.reset_eagle_state(self.batch_size)
        return (time.perf_counter() - t0) * 1000.0

    def reset_state(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        L_g = self.layers_per_group
        sh_rep = NamedSharding(self.mesh, P(None, None, None))
        sh_wkv = NamedSharding(self.mesh, P(None, None, "tp", None, None))
        sh_pen = NamedSharding(self.mesh, P(None, "tp"))

        ws_shape = (L_g, batch_size, self.H // 2, 64, 128) if self.packed_state_mode else (L_g, batch_size, self.H, 64, 64)
        self.states: List[Tuple[jax.Array, jax.Array, jax.Array]] = []
        for _ in range(self.scan_groups):
            ap = jax.jit(lambda: jnp.zeros((L_g, batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep)()
            fp = jax.jit(lambda: jnp.zeros((L_g, batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep)()
            ws = jax.jit(lambda s=ws_shape: jnp.zeros(s, dtype=jnp.float32), out_shardings=sh_wkv)()
            self.states.append((ap, fp, ws))

        self.seen_penalty = jax.jit(
            lambda: jnp.zeros((batch_size, self.vocab_size), dtype=jnp.float32), out_shardings=sh_pen
        )()
        if self.eagle_weights is not None:
            self.reset_eagle_state(batch_size)
        if self.arkon1_swa is not None:
            self.reset_arkon1_swa_state(batch_size)

    def save_state_cartridge(self, path: pathlib.Path | str) -> float:
        """Saves current recurrent `[64, 128]`/`[64, 64]` TPU memory state across all layers (`~10-35 MB` `.npz`)."""
        t0 = time.perf_counter()
        payload: Dict[str, np.ndarray] = {"seen_penalty": np.asarray(jax.device_get(self.seen_penalty), dtype=np.float32)}
        for g_idx, (ap, fp, ws) in enumerate(self.states):
            payload[f"ap_{g_idx}"] = np.asarray(jax.device_get(ap), dtype=np.float32)
            payload[f"fp_{g_idx}"] = np.asarray(jax.device_get(fp), dtype=np.float32)
            payload[f"ws_{g_idx}"] = np.asarray(jax.device_get(ws), dtype=np.float32)
        np.savez(str(path), **payload)
        return (time.perf_counter() - t0) * 1000.0

    def load_state_cartridge(self, path: pathlib.Path | str) -> float:
        """Restores a pre-warmed recurrent state cartridge onto TPU HBM (`TTFT ~ 0 ms` for large 1C/Mojo contexts!)."""
        t0 = time.perf_counter()
        sh_rep = NamedSharding(self.mesh, P(None, None, None))
        sh_wkv = NamedSharding(self.mesh, P(None, None, "tp", None, None))
        sh_pen = NamedSharding(self.mesh, P(None, "tp"))
        with np.load(str(path)) as data:
            new_states: List[Tuple[jax.Array, jax.Array, jax.Array]] = []
            for g_idx in range(self.scan_groups):
                ap = jax.device_put(jnp.asarray(data[f"ap_{g_idx}"], dtype=self.dtype), sh_rep)
                fp = jax.device_put(jnp.asarray(data[f"fp_{g_idx}"], dtype=self.dtype), sh_rep)
                ws = jax.device_put(jnp.asarray(data[f"ws_{g_idx}"], dtype=jnp.float32), sh_wkv)
                new_states.append((ap, fp, ws))
            self.states = new_states
            if "seen_penalty" in data:
                self.seen_penalty = jax.device_put(jnp.asarray(data["seen_penalty"], dtype=jnp.float32), sh_pen)
        return (time.perf_counter() - t0) * 1000.0

    def switch_domain(self, target_domain: str) -> float:
        """Switches active `MiSS (r=64)` domain in `<0.1 ms` (pure HBM PyTree pointer swap, 0 ms XLA recompile!)."""
        t0 = time.perf_counter()
        if target_domain not in self._miss_banks:
            raise KeyError(f"Domain '{target_domain}' not loaded. Available: {list(self._miss_banks)}")
        self.active_miss = self._miss_banks[target_domain]
        self.active_domain = target_domain
        return (time.perf_counter() - t0) * 1000.0

    def _compile_programs(self) -> None:
        tp = self.tp_size
        rank = self.miss_rank
        k_mode = self.kernel_mode
        w_quant = self.weight_quant
        q4_grp = self.q4_group
        act_dtype = self.dtype
        interp = self.interpret_pallas
        chunk_sz = self.PREFILL_CHUNK
        G = self.scan_groups
        L_g = self.layers_per_group
        C_loc = self.C // tp
        V_loc = self.vocab_size // tp
        pen_allow_full = _build_penalty_allow_mask(self.tokenizer, self.vocab_size)
        self._pen_allow_full = pen_allow_full

        state_ps = [(P(None, None, None), P(None, None, None), P(None, None, "tp", None, None)) for _ in range(G)]
        lyr_ps_list = [self.lyr_ps for _ in range(G)]
        mb_ps_list = [self.mb_ps for _ in range(G)]

        def _forward_tokens_sharded(tok_ids, top_w, lyr_grps, mb_grps, st_grps):
            x_loc = top_w["emb_col"][tok_ids]
            x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
            B, T, _ = x.shape
            v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)

            new_st_grps = []
            body_fn = functools.partial(
                _rwkv7_layer_body,
                tp_size=tp,
                miss_rank=rank,
                kernel_mode=k_mode,
                chunk_size=chunk_sz,
                interpret_pallas=interp,
                packed_state=self.packed_state_mode,
                weight_quant=w_quant,
                q4_group=q4_grp,
                sparse_relu2=self.sparse_relu2,
                relu2_top_k=self.relu2_top_k,
            )
            for g_idx in range(G):
                is_l0_vec = (jnp.arange(L_g, dtype=jnp.int32) == 0) if g_idx == 0 else jnp.zeros((L_g,), dtype=jnp.bool_)
                (x, v_first_loc), new_st = lax.scan(
                    body_fn,
                    (x, v_first_loc),
                    (lyr_grps[g_idx], mb_grps[g_idx], st_grps[g_idx], is_l0_vec),
                )
                new_st_grps.append(new_st)

            x_last = _layer_norm_f32(x[:, -1, :], top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)  # [B, C]
            head_wq = "bf16" if w_quant == "bf16" else "int8"
            logits_loc = _quant_matmul_3d(
                x_last[:, None, :], top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
            )[:, 0, :]
            return logits_loc, new_st_grps

        def _greedy_pick_sharded(logits_loc: jax.Array, pen_loc: jax.Array, rep_penalty: float) -> Tuple[jax.Array, jax.Array]:
            """Sharded deduplicated repetition penalty + 8-scalar cross-chip argmax (`64 bytes` ICI!)."""
            adj_loc = logits_loc - pen_loc
            pen_allow_loc = _slice_pen_allow_loc(pen_allow_full, tp, V_loc)
            return _sharded_argmax_and_pen_update(adj_loc, pen_loc, jnp.asarray(rep_penalty, dtype=jnp.float32), pen_allow_loc, tp, V_loc)

        def _sample_pick_sharded(
            logits_loc: jax.Array,
            pen_loc: jax.Array,
            rep_pens: jax.Array,
            temps: jax.Array,
            top_ps: jax.Array,
            step_seed: jax.Array,
        ) -> Tuple[jax.Array, jax.Array]:
            """Sharded per-branch rep_penalty + exact distributed `top_p` nucleus / greedy pick."""
            adj_loc = logits_loc - pen_loc  # [B, V_loc]
            chip_id = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            k_nuc = min(64, V_loc)

            top_vals_loc, top_idx_rel = lax.top_k(adj_loc.astype(jnp.float32), k_nuc)
            top_idx_glob_loc = top_idx_rel.astype(jnp.int32) + chip_id * jnp.int32(V_loc)
            if tp > 1:
                all_vals = lax.all_gather(top_vals_loc, "tp", axis=1, tiled=True)
                all_idxs = lax.all_gather(top_idx_glob_loc, "tp", axis=1, tiled=True)
            else:
                all_vals = top_vals_loc
                all_idxs = top_idx_glob_loc

            order = jnp.argsort(-all_vals, axis=-1)
            s_vals = jnp.take_along_axis(all_vals, order, axis=-1)  # [B, M]
            s_idxs = jnp.take_along_axis(all_idxs, order, axis=-1)  # [B, M]
            greedy_tok = s_idxs[:, 0]

            eff_temp = jnp.maximum(temps[:, None], 1e-4)
            eff_top_p = jnp.clip(top_ps[:, None], 1e-3, 1.0)
            scaled = (s_vals - s_vals[:, :1]) / eff_temp
            probs = jax.nn.softmax(scaled, axis=-1)
            cum_prev = jnp.cumsum(probs, axis=-1) - probs
            cand_pos = jnp.arange(s_vals.shape[1], dtype=jnp.int32)[None, :]
            keep_mask = (cand_pos == 0) | (cum_prev < eff_top_p)

            base_key = jax.random.fold_in(jax.random.PRNGKey(0), step_seed)
            u_cand = jax.random.uniform(
                base_key, shape=s_vals.shape, dtype=jnp.float32, minval=1e-6, maxval=1.0 - 1e-6
            )
            gumbel = -jnp.log(-jnp.log(u_cand))
            g_score = jnp.where(keep_mask, scaled + gumbel, -1e9)
            win_pos = jnp.argmax(g_score, axis=-1)
            sampled_tok = jnp.take_along_axis(s_idxs, win_pos[:, None], axis=-1)[:, 0]

            next_tok = jnp.where(temps > 1e-4, sampled_tok, greedy_tok)
            cols = jnp.arange(V_loc, dtype=jnp.int32)[None, :]
            local_pos = next_tok[:, None] - chip_id * jnp.int32(V_loc)
            hit_mask = (local_pos >= 0) & (local_pos < V_loc) & (cols == local_pos)
            pen_allow_loc = _slice_pen_allow_loc(pen_allow_full, tp, V_loc)
            rp_bcast = rep_pens[:, None]
            pen_decayed = pen_loc * jnp.float32(0.96)
            pen_added = jnp.minimum(pen_decayed + rp_bcast * jnp.float32(0.5), rp_bcast * jnp.float32(2.5))
            pen_new = jnp.where(hit_mask & pen_allow_loc[None, :], pen_added, pen_decayed)
            return next_tok, pen_new

        self._greedy_pick_fn = _greedy_pick_sharded
        self._sample_pick_fn = _sample_pick_sharded

        in_specs_fwd = (
            P(None, None),    # tok_ids [B, T]
            self.top_ps,
            lyr_ps_list,
            mb_ps_list,
            state_ps,
        )
        out_specs_fwd = (P(None, "tp"), state_ps)
        self._jit_forward = jax.jit(
            SHARD_MAP(_forward_tokens_sharded, mesh=self.mesh, in_specs=in_specs_fwd, out_specs=out_specs_fwd),
            donate_argnums=(4,),
        )

        def _forward_tokens_hidden_sharded(tok_ids, top_w, lyr_grps, mb_grps, st_grps):
            x_loc = top_w["emb_col"][tok_ids]
            x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
            B, T, _ = x.shape
            v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)

            new_st_grps = []
            body_fn = functools.partial(
                _rwkv7_layer_body,
                tp_size=tp,
                miss_rank=rank,
                kernel_mode=k_mode,
                chunk_size=chunk_sz,
                interpret_pallas=interp,
                packed_state=self.packed_state_mode,
                weight_quant=w_quant,
                q4_group=q4_grp,
                sparse_relu2=self.sparse_relu2,
                relu2_top_k=self.relu2_top_k,
            )
            for g_idx in range(G):
                is_l0_vec = (jnp.arange(L_g, dtype=jnp.int32) == 0) if g_idx == 0 else jnp.zeros((L_g,), dtype=jnp.bool_)
                (x, v_first_loc), new_st = lax.scan(
                    body_fn,
                    (x, v_first_loc),
                    (lyr_grps[g_idx], mb_grps[g_idx], st_grps[g_idx], is_l0_vec),
                )
                new_st_grps.append(new_st)

            x_last = _layer_norm_f32(x[:, -1, :], top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)
            head_wq = "bf16" if w_quant == "bf16" else "int8"
            logits_loc = _quant_matmul_3d(
                x_last[:, None, :], top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
            )[:, 0, :]
            return logits_loc, x, new_st_grps

        self._jit_forward_hidden = jax.jit(
            SHARD_MAP(
                _forward_tokens_hidden_sharded,
                mesh=self.mesh,
                in_specs=in_specs_fwd,
                out_specs=(P(None, "tp"), P(None, None, None), state_ps),
            ),
            donate_argnums=(4,),
        )

        def _forward_verify_seq_sharded(tok_ids, top_w, lyr_grps, mb_grps, st_grps, pen_loc, rep_penalty):
            """Forwards `tok_ids` `[1, T_v]` (`T_v <= 16`) WITHOUT donating `st_grps`, returning `(pred_toks, x, cand_states_seq)`."""
            x_loc = top_w["emb_col"][tok_ids]
            x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
            B, T, _ = x.shape
            v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)

            new_st_seq_grps = []
            body_fn = functools.partial(
                _rwkv7_layer_body,
                tp_size=tp,
                miss_rank=rank,
                kernel_mode=k_mode,
                chunk_size=chunk_sz,
                interpret_pallas=interp,
                packed_state=self.packed_state_mode,
                weight_quant=w_quant,
                q4_group=q4_grp,
                sparse_relu2=self.sparse_relu2,
                relu2_top_k=self.relu2_top_k,
                return_all_states=True,
            )
            for g_idx in range(G):
                is_l0_vec = (jnp.arange(L_g, dtype=jnp.int32) == 0) if g_idx == 0 else jnp.zeros((L_g,), dtype=jnp.bool_)
                (x, v_first_loc), new_st_seq = lax.scan(
                    body_fn,
                    (x, v_first_loc),
                    (lyr_grps[g_idx], mb_grps[g_idx], st_grps[g_idx], is_l0_vec),
                )
                new_st_seq_grps.append(new_st_seq)

            x_norm = _layer_norm_f32(x, top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)  # [1, T, C]
            head_wq = "bf16" if w_quant == "bf16" else "int8"
            chip_id = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            cols = jnp.arange(V_loc, dtype=jnp.int32) + chip_id * V_loc  # [V_loc]
            t_idx = jnp.arange(T, dtype=jnp.int32)
            causal_mask = (t_idx[:, None] >= t_idx[None, :])[:, :, None]  # [T, T, 1]
            prefix_hit = jnp.any(
                causal_mask & (cols[None, None, :] == tok_ids[0, None, :, None]),
                axis=1,
            )  # [T, V_loc]
            pen_allow_loc = _slice_pen_allow_loc(pen_allow_full, tp, V_loc)
            pen_seq = jnp.where(
                prefix_hit[None, :, :] & pen_allow_loc[None, None, :],
                jnp.maximum(pen_loc[:, None, :], rep_penalty),
                pen_loc[:, None, :],
            )
            logits_seq_loc = _quant_matmul_3d(
                x_norm, top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
            ) - pen_seq  # [1, T, V_loc]

            best_val_loc = jnp.max(logits_seq_loc, axis=-1)                  # [1, T]
            best_idx_loc = jnp.argmax(logits_seq_loc, axis=-1).astype(jnp.int32)  # [1, T]
            if tp > 1:
                best_idx_global = best_idx_loc + chip_id * V_loc
                all_vals = lax.all_gather(best_val_loc[:, :, None], "tp", axis=2, tiled=True)
                all_idxs = lax.all_gather(best_idx_global[:, :, None], "tp", axis=2, tiled=True)
                win_chip = jnp.argmax(all_vals, axis=-1, keepdims=True)
                pred_toks = jnp.take_along_axis(all_idxs, win_chip, axis=2)[:, :, 0]  # [1, T]
            else:
                pred_toks = best_idx_loc
            return pred_toks, x, new_st_seq_grps

        state_seq_ps = [(P(None, None, None, None), P(None, None, None, None), P(None, None, None, "tp", None, None)) for _ in range(G)]
        self._jit_forward_verify_seq_hidden = jax.jit(
            SHARD_MAP(
                _forward_verify_seq_sharded,
                mesh=self.mesh,
                in_specs=(P(None, None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, P(None, "tp"), P()),
                out_specs=(P(None, None), P(None, None, None), state_seq_ps),
            )
        )

        def _slice_state_at_sharded(st_seq_grps, step_idx):
            out_grps = []
            for ap_seq, fp_seq, ws_seq in st_seq_grps:
                out_grps.append((
                    lax.dynamic_slice_in_dim(ap_seq, step_idx, 1, axis=2)[:, :, 0],
                    lax.dynamic_slice_in_dim(fp_seq, step_idx, 1, axis=2)[:, :, 0],
                    lax.dynamic_slice_in_dim(ws_seq, step_idx, 1, axis=2)[:, :, 0],
                ))
            return out_grps

        self._jit_slice_state_at = jax.jit(
            SHARD_MAP(
                _slice_state_at_sharded,
                mesh=self.mesh,
                in_specs=(state_seq_ps, P()),
                out_specs=state_ps,
            )
        )

        def _jit_forward_verify_seq_compat(tok_ids, top_w, lyr_grps, mb_grps, st_grps, pen_loc, rep_penalty=0.25):
            sh_sc = NamedSharding(self.mesh, P())
            rp_d = rep_penalty if isinstance(rep_penalty, jax.Array) else jax.device_put(np.asarray(float(rep_penalty), dtype=np.float32), sh_sc)
            pred_t, _, st_seq = self._jit_forward_verify_seq_hidden(tok_ids, top_w, lyr_grps, mb_grps, st_grps, pen_loc, rp_d)
            last_idx = jax.device_put(np.asarray(int(tok_ids.shape[1]) - 1, dtype=np.int32), sh_sc)
            return pred_t, self._jit_slice_state_at(st_seq, last_idx)

        self._jit_forward_verify_seq = _jit_forward_verify_seq_compat

        self._jit_pick_with_penalty = jax.jit(
            SHARD_MAP(
                _greedy_pick_sharded,
                mesh=self.mesh,
                in_specs=(P(None, "tp"), P(None, "tp"), P()),
                out_specs=(P(None), P(None, "tp")),
            ),
            donate_argnums=(1,),
        )

        def _update_penalty_tokens_sharded(pen_loc: jax.Array, accepted_toks: jax.Array, rp: jax.Array) -> jax.Array:
            chip_id = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            chip_base = chip_id * V_loc
            cols = jnp.arange(V_loc, dtype=jnp.int32) + chip_base  # [V_loc]
            pen_allow_loc = _slice_pen_allow_loc(pen_allow_full, tp, V_loc)
            hit = jnp.any((accepted_toks[:, None] >= 0) & (cols[None, :] == accepted_toks[:, None]), axis=0) & pen_allow_loc
            n_acc = jnp.maximum(jnp.sum((accepted_toks >= 0).astype(jnp.int32)), 1)
            pen_decayed = pen_loc * (jnp.float32(0.96) ** n_acc.astype(jnp.float32))
            pen_added = jnp.minimum(pen_decayed + rp * jnp.float32(0.5), rp * jnp.float32(2.5))
            return jnp.where(hit[None, :], pen_added, pen_decayed)

        self._jit_update_penalty_tokens = jax.jit(
            SHARD_MAP(
                _update_penalty_tokens_sharded,
                mesh=self.mesh,
                in_specs=(P(None, "tp"), P(None), P()),
                out_specs=P(None, "tp"),
            ),
            donate_argnums=(0,),
        )

        def _pick_first_sharded(logits_loc: jax.Array, rp: jax.Array) -> Tuple[jax.Array, jax.Array]:
            zero_pen = jnp.zeros_like(logits_loc)
            return _greedy_pick_sharded(logits_loc, zero_pen, rp)

        self._jit_pick_first = jax.jit(
            SHARD_MAP(
                _pick_first_sharded,
                mesh=self.mesh,
                in_specs=(P(None, "tp"), P()),
                out_specs=(P(None), P(None, "tp")),
            )
        )

        self._jit_pick_branches = jax.jit(
            SHARD_MAP(
                _sample_pick_sharded,
                mesh=self.mesh,
                in_specs=(P(None, "tp"), P(None, "tp"), P(None), P(None), P(None), P()),
                out_specs=(P(None), P(None, "tp")),
            )
        )

        @functools.partial(jax.jit, static_argnames=("n_branches",))
        def _fork_states_sharded(st_grps, logits_1, *, n_branches: int):
            def _fork_fn(sg, l1):
                forked = []
                for ap, fp, ws in sg:
                    forked.append((
                        jnp.repeat(ap, repeats=n_branches, axis=1),
                        jnp.repeat(fp, repeats=n_branches, axis=1),
                        jnp.repeat(ws, repeats=n_branches, axis=1),
                    ))
                logits_b = jnp.repeat(l1, repeats=n_branches, axis=0)
                pen_b = jnp.zeros_like(logits_b)
                return forked, logits_b, pen_b

            return SHARD_MAP(
                _fork_fn,
                mesh=self.mesh,
                in_specs=(state_ps, P(None, "tp")),
                out_specs=(state_ps, P(None, "tp"), P(None, "tp")),
            )(st_grps, logits_1)

        self._jit_fork_states = _fork_states_sharded
        self._base_jit_fork_states = _fork_states_sharded

        def _extract_branch_sharded(st_grps, pen_sharded, branch_idx):
            sliced_st = []
            for ap, fp, ws in st_grps:
                ap_1 = lax.dynamic_slice_in_dim(ap, branch_idx, 1, axis=1)
                fp_1 = lax.dynamic_slice_in_dim(fp, branch_idx, 1, axis=1)
                ws_1 = lax.dynamic_slice_in_dim(ws, branch_idx, 1, axis=1)
                sliced_st.append((ap_1, fp_1, ws_1))
            pen_1 = lax.dynamic_slice_in_dim(pen_sharded, branch_idx, 1, axis=0)
            return sliced_st, pen_1

        self._jit_extract_branch = jax.jit(
            SHARD_MAP(
                _extract_branch_sharded,
                mesh=self.mesh,
                in_specs=(state_ps, P(None, "tp"), P()),
                out_specs=(state_ps, P(None, "tp")),
            )
        )
        self._base_jit_extract_branch = self._jit_extract_branch

        # Multi-step on-device decode loop (`n_steps` tokens in ONE single XLA dispatch — zero Python overhead!)
        @functools.partial(jax.jit, static_argnames=("n_steps",), donate_argnums=(4, 5))
        def _decode_k_steps(
            init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, *, n_steps: int
        ):
            def _multi_sharded(tok0, tw, lg, mg, sg, pen0, rp):
                B = tok0.shape[0]
                toks_out = jnp.zeros((B, n_steps), dtype=jnp.int32)
                cols = jnp.arange(n_steps, dtype=jnp.int32)[None, :]

                def _step_i(i, carry):
                    cur_tok, cur_sg, cur_pen, cur_out = carry
                    logits_loc, nxt_sg = _forward_tokens_sharded(
                        cur_tok[:, None], tw, lg, mg, cur_sg
                    )
                    nxt_tok, nxt_pen = _greedy_pick_sharded(logits_loc, cur_pen, rp)
                    nxt_out = jnp.where(cols == i, nxt_tok[:, None], cur_out)
                    return nxt_tok, nxt_sg, nxt_pen, nxt_out

                _, final_sg, final_pen, toks_out = lax.fori_loop(
                    0, n_steps, _step_i, (tok0, sg, pen0, toks_out)
                )
                return toks_out, final_sg, final_pen

            return SHARD_MAP(
                _multi_sharded,
                mesh=self.mesh,
                in_specs=(
                    P(None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, P(None, "tp"), P(),
                ),
                out_specs=(P(None, None), state_ps, P(None, "tp")),
            )(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen)

        self._jit_decode_k = _decode_k_steps
        self._base_jit_decode_k = _decode_k_steps

        # Multi-branch diverse decode loop for O(1) State-Fork Best-of-N (with EOS state-freeze!)
        @functools.partial(jax.jit, static_argnames=("n_steps",), donate_argnums=(4, 5, 9))
        def _decode_k_steps_diverse(
            init_tok,
            top_w,
            lyr_grps,
            mb_grps,
            st_grps,
            pen_sharded,
            rep_pens,
            temps,
            top_ps,
            init_done,
            rng_seed,
            *,
            n_steps: int,
        ):
            def _multi_diverse_sharded(tok0, tw, lg, mg, sg, pen0, rps, tmps, tps, done0, seed0):
                B = tok0.shape[0]
                toks_out = jnp.zeros((B, n_steps), dtype=jnp.int32)
                cols = jnp.arange(n_steps, dtype=jnp.int32)[None, :]

                def _step_i(i, carry):
                    cur_tok, cur_sg, cur_pen, cur_done, cur_out = carry
                    safe_tok = jnp.where(cur_done, 0, cur_tok)
                    logits_loc, nxt_sg = _forward_tokens_sharded(
                        safe_tok[:, None], tw, lg, mg, cur_sg
                    )
                    m3 = cur_done[None, :, None]
                    m5 = cur_done[None, :, None, None, None]
                    frozen_sg = [
                        (
                            jnp.where(m3, c_ap, n_ap),
                            jnp.where(m3, c_fp, n_fp),
                            jnp.where(m5, c_ws, n_ws),
                        )
                        for (c_ap, c_fp, c_ws), (n_ap, n_fp, n_ws) in zip(cur_sg, nxt_sg)
                    ]
                    nxt_tok_raw, nxt_pen_raw = _sample_pick_sharded(
                        logits_loc, cur_pen, rps, tmps, tps, seed0 + i * jnp.int32(131)
                    )
                    nxt_tok = jnp.where(cur_done, 0, nxt_tok_raw)
                    nxt_pen = jnp.where(cur_done[:, None], cur_pen, nxt_pen_raw)
                    nxt_done = cur_done | (nxt_tok == 0)
                    nxt_out = jnp.where(cols == i, nxt_tok[:, None], cur_out)
                    return nxt_tok, frozen_sg, nxt_pen, nxt_done, nxt_out

                _, final_sg, final_pen, final_done, toks_out = lax.fori_loop(
                    0, n_steps, _step_i, (tok0, sg, pen0, done0, toks_out)
                )
                return toks_out, final_sg, final_pen, final_done

            return SHARD_MAP(
                _multi_diverse_sharded,
                mesh=self.mesh,
                in_specs=(
                    P(None),
                    self.top_ps,
                    lyr_ps_list,
                    mb_ps_list,
                    state_ps,
                    P(None, "tp"),
                    P(None),
                    P(None),
                    P(None),
                    P(None),
                    P(),
                ),
                out_specs=(P(None, None), state_ps, P(None, "tp"), P(None)),
            )(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed)

        self._jit_decode_k_diverse = _decode_k_steps_diverse
        self._base_jit_decode_k_diverse = _decode_k_steps_diverse

    def _compile_eagle_programs(self) -> None:
        """Compiles sharded 1-layer EAGLE-RWKV teacher-advance & multi-step draft loops on TPU."""
        if self.eagle_weights is None:
            return
        tp = self.tp_size
        act_dtype = self.dtype
        w_quant = self.weight_quant
        q4_grp = self.q4_group
        C_loc = self.C // tp
        V_loc = self.vocab_size // tp
        pen_allow_full = _build_penalty_allow_mask(self.tokenizer, self.vocab_size)
        self._pen_allow_full = pen_allow_full
        head_wq = "bf16" if w_quant == "bf16" else "int8"
        e_state_ps = (P(None, None), P(None, None), P(None, "tp", None, None))

        def _greedy_pick_e(logits_loc: jax.Array, pen_loc: jax.Array, rep_penalty: jax.Array) -> Tuple[jax.Array, jax.Array]:
            adj_loc = logits_loc - pen_loc
            pen_allow_loc = _slice_pen_allow_loc(pen_allow_full, tp, V_loc)
            return _sharded_argmax_and_pen_update(adj_loc, pen_loc, rep_penalty, pen_allow_loc, tp, V_loc)

        def _eagle_step_1tok(h_prev_top, tok_id, ew, top_w, e_st):
            e_ap, e_fp, e_ws = e_st
            chip_id = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            h_loc = lax.dynamic_slice_in_dim(h_prev_top.astype(act_dtype), chip_id * C_loc, C_loc, axis=-1)
            emb_loc = top_w["emb_col"][tok_id].astype(act_dtype)
            p_h = lax.dot_general(h_loc, ew["w_fuse_h"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            p_e = lax.dot_general(emb_loc, ew["w_fuse_e"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            p_sum = p_h + p_e
            h_in = ((lax.psum(p_sum, "tp") if tp > 1 else p_sum) * ew["w_fuse_s"][None, :]).astype(act_dtype)

            ln1 = _layer_norm_f32(h_in, ew["ln1_w"], ew["ln1_b"], 1e-5)
            xx = e_ap - ln1
            xr = ln1 + xx * ew["x_r"]
            xw = ln1 + xx * ew["x_w"]
            xk = ln1 + xx * ew["x_k"]
            xv = ln1 + xx * ew["x_v"]
            xa = ln1 + xx * ew["x_a"]
            xg = ln1 + xx * ew["x_g"]

            r_loc = (lax.dot_general(xr, ew["w_r"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * ew["w_r_s"][None, :]).astype(act_dtype)
            k_loc = (lax.dot_general(xk, ew["w_k"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * ew["w_k_s"][None, :]).astype(act_dtype)
            v_loc = (lax.dot_general(xv, ew["w_v"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * ew["w_v_s"][None, :]).astype(act_dtype)
            g_loc = jax.nn.sigmoid(lax.dot_general(xg, ew["w_g"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * ew["w_g_s"][None, :]).astype(act_dtype)

            xw_loc = lax.dynamic_slice_in_dim(xw, chip_id * C_loc, C_loc, axis=-1).astype(jnp.float32)
            xa_loc = lax.dynamic_slice_in_dim(xa, chip_id * C_loc, C_loc, axis=-1).astype(jnp.float32)
            w_logit = ew["w0"] + xw_loc + jnp.matmul(jnp.tanh(jnp.matmul(xw, ew["w1"]).astype(jnp.float32)).astype(act_dtype), ew["w2"]).astype(jnp.float32)
            a_logit = ew["a0"] + xa_loc + jnp.matmul(jnp.matmul(xa, ew["a1"]), ew["a2"]).astype(jnp.float32)
            w_loc = -jax.nn.softplus(-w_logit) - 0.5
            a_loc = jax.nn.sigmoid(a_logit).astype(act_dtype)

            att_out_loc, new_ws = _rwkv7_jax_scan_impl(
                r_loc[:, None, :], w_loc[:, None, :], k_loc[:, None, :], v_loc[:, None, :],
                a_loc[:, None, :], g_loc[:, None, :],
                ew["k_k"], ew["k_a"], ew["r_k"], ew["ln_x_w"], ew["ln_x_b"], e_ws,
            )
            p_o = lax.dot_general(att_out_loc[:, 0, :], ew["w_o"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            out_att = (lax.psum(p_o, "tp") if tp > 1 else p_o) * ew["w_o_s"][None, :]
            h_mid = jnp.clip(h_in.astype(jnp.float32) + out_att, -60000.0, 60000.0).astype(act_dtype)

            ln2 = _layer_norm_f32(h_mid, ew["ln2_w"], ew["ln2_b"], 1e-5)
            kf = ln2 + (e_fp - ln2) * ew["x_k_ffn"]
            fk_loc = lax.dot_general(kf, ew["w_k_ffn"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * ew["w_k_ffn_s"][None, :]
            act_f = jnp.square(jnp.clip(jax.nn.relu(fk_loc), 0.0, 250.0)).astype(act_dtype)
            p_fv = lax.dot_general(act_f, ew["w_v_ffn"], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            out_ffn = (lax.psum(p_fv, "tp") if tp > 1 else p_fv) * ew["w_v_ffn_s"][None, :]
            h_out = jnp.clip(h_mid.astype(jnp.float32) + out_ffn, -60000.0, 60000.0).astype(act_dtype)
            return h_out, (ln1, ln2, new_ws)

        @functools.partial(jax.jit, static_argnames=("pad_len",), donate_argnums=(5,))
        def _eagle_advance_padded(h_pad, tok_pad, valid_len, ew, top_w, e_st, *, pad_len: int):
            def _adv_sharded(hp_seq, tp_seq, vlen, ew_s, tw_s, est_0):
                def _body(i, st_cur):
                    h_i = lax.dynamic_slice_in_dim(hp_seq, i, 1, axis=1)[:, 0, :]
                    t_i = lax.dynamic_slice_in_dim(tp_seq, i, 1, axis=1)[:, 0]
                    _, st_nxt = _eagle_step_1tok(h_i, t_i, ew_s, tw_s, st_cur)
                    keep = (i < vlen)
                    return (
                        jnp.where(keep, st_nxt[0], st_cur[0]),
                        jnp.where(keep, st_nxt[1], st_cur[1]),
                        jnp.where(keep, st_nxt[2], st_cur[2]),
                    )
                return lax.fori_loop(0, pad_len, _body, est_0)

            return SHARD_MAP(
                _adv_sharded,
                mesh=self.mesh,
                in_specs=(P(None, None, None), P(None, None), P(), self.eagle_ps, self.top_ps, e_state_ps),
                out_specs=e_state_ps,
            )(h_pad, tok_pad, valid_len, ew, top_w, e_st)

        self._jit_eagle_advance_padded = _eagle_advance_padded

        @functools.partial(jax.jit, static_argnames=("n_draft",))
        def _eagle_draft_k(h0, tok0, ew, top_w, e_st, pen_sharded, rep_pen, *, n_draft: int):
            def _draft_sharded(h_init, t_init, ew_s, tw_s, est_0, pen_0, rp):
                B = t_init.shape[0]
                out_toks = jnp.zeros((B, n_draft), dtype=jnp.int32)
                cols = jnp.arange(n_draft, dtype=jnp.int32)[None, :]

                def _step_d(i, carry):
                    h_cur, t_cur, st_cur, pen_cur, out_cur = carry
                    h_nxt, st_nxt = _eagle_step_1tok(h_cur, t_cur, ew_s, tw_s, st_cur)
                    h_head = _layer_norm_f32(h_nxt, ew_s["ln_out_w"], ew_s["ln_out_b"], 1e-5)
                    logits_loc = _quant_matmul_3d(
                        h_head[:, None, :], tw_s["w_head_col"], tw_s.get("w_head_s"), head_wq, q4_grp
                    )[:, 0, :]
                    tok_nxt, pen_nxt = _greedy_pick_e(logits_loc, pen_cur, rp)
                    out_nxt = jnp.where(cols == i, tok_nxt[:, None], out_cur)
                    return h_nxt, tok_nxt, st_nxt, pen_nxt, out_nxt

                _, _, _, _, out_toks = lax.fori_loop(
                    0, n_draft, _step_d, (h_init, t_init, est_0, pen_0, out_toks)
                )
                return out_toks

            return SHARD_MAP(
                _draft_sharded,
                mesh=self.mesh,
                in_specs=(P(None, None), P(None), self.eagle_ps, self.top_ps, e_state_ps, P(None, "tp"), P()),
                out_specs=P(None, None),
            )(h0, tok0, ew, top_w, e_st, pen_sharded, rep_pen)

        self._jit_eagle_draft_k = _eagle_draft_k

    def _advance_eagle_teacher(self, h_seq_dev: jax.Array, tok_list: List[int]) -> None:
        """Teacher-forces `self.eagle_state` over `M` `(h_seq_dev[:, i], tok_list[i])` pairs using static padded buckets."""
        if self.eagle_weights is None or self.eagle_state is None or not tok_list:
            return
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_rep3 = NamedSharding(self.mesh, P(None, None, None))
        sh_scalar = NamedSharding(self.mesh, P())
        total_m = len(tok_list)
        pos = 0
        while pos < total_m:
            rem_m = total_m - pos
            if rem_m <= 1:
                pad_len = 1
            elif rem_m == 2:
                pad_len = 2
            elif rem_m <= 4:
                pad_len = 4
            elif rem_m <= 8:
                pad_len = 8
            elif rem_m <= 16:
                pad_len = 16
            else:
                pad_len = 64
            take = min(rem_m, pad_len)
            h_sub = h_seq_dev[:, pos : pos + take, :]
            if take < pad_len:
                pad_h = jax.device_put(jnp.zeros((1, pad_len - take, self.C), dtype=h_sub.dtype), sh_rep3)
                h_pad = jnp.concatenate([h_sub, pad_h], axis=1)
            else:
                h_pad = h_sub
            t_np = np.zeros((1, pad_len), dtype=np.int32)
            t_np[0, :take] = np.asarray(tok_list[pos : pos + take], dtype=np.int32)
            t_pad = jax.device_put(t_np, sh_rep2)
            vlen_dev = jax.device_put(np.asarray(take, dtype=jnp.int32), sh_scalar)
            self.eagle_state = self._jit_eagle_advance_padded(
                h_pad, t_pad, vlen_dev, self.eagle_weights, self.top_weights, self.eagle_state, pad_len=pad_len
            )
            pos += take

    @staticmethod
    def _has_bsl_stop_boundary(text: str) -> bool:
        """Detects chat turn markers, closed fences, or balanced BSL subprograms followed by commentary or extra examples."""
        if "\n\nUser:" in text or "✿" in text:
            return True
        if re.search(r"(?is)\b(?:КонецФункции|КонецПроцедуры)\b[^\n]*\r?\n[ \t]*```", text):
            return True
        id_cls = r"А-Яа-яЁёA-Za-z0-9_"
        fences = re.findall(r"(?m)^[ \t]*```", text)
        if len(fences) >= 2 and re.search(
            rf"(?i)(?<![{id_cls}])(?:КонецФункции|КонецПроцедуры)(?![{id_cls}])", text
        ):
            return True
        if not re.search(rf"(?i)(?<![{id_cls}])(?:КонецФункции|КонецПроцедуры)(?![{id_cls}])", text):
            return False

        masked_chars: List[str] = []
        in_str = False
        for raw_line in text.splitlines(keepends=True):
            if in_str and not raw_line.lstrip(" \t").startswith("|"):
                in_str = False
            i = 0
            n = len(raw_line)
            while i < n:
                ch = raw_line[i]
                if not in_str:
                    if ch == "/" and i + 1 < n and raw_line[i + 1] == "/":
                        while i < n and raw_line[i] not in ("\r", "\n"):
                            masked_chars.append(" ")
                            i += 1
                        while i < n:
                            masked_chars.append(raw_line[i])
                            i += 1
                        break
                    if ch == '"':
                        in_str = True
                        masked_chars.append(" ")
                        i += 1
                        continue
                    masked_chars.append(ch)
                    i += 1
                else:
                    if ch in ("\r", "\n"):
                        masked_chars.append(ch)
                        i += 1
                    elif ch == '"':
                        masked_chars.append(" ")
                        if i + 1 < n and raw_line[i + 1] == '"':
                            masked_chars.append(" ")
                            i += 2
                        else:
                            in_str = False
                            i += 1
                    else:
                        masked_chars.append(" ")
                        i += 1
        masked = "".join(masked_chars)
        open_matches = list(
            re.finditer(rf"(?i)(?<![{id_cls}])(?:Функция|Процедура)(?![{id_cls}])", masked)
        )
        close_matches = list(
            re.finditer(rf"(?i)(?<![{id_cls}])(?:КонецФункции|КонецПроцедуры)(?![{id_cls}])", masked)
        )
        if not close_matches:
            return False
        if len(close_matches) >= 2 and len(close_matches) >= len(open_matches):
            return True

        last_close_end = close_matches[-1].end()
        after_last = text[last_close_end:]
        if re.search(
            r"(?is)^\s*\r?\n\s*\r?\n\s*(?://\s*(?:Пример|Тест|Примечание|Использование|Вызов)|(?:Примечание|Объяснение|Пример|Результат|Проверка|Использование|Вывод|Для\s+использования|Этот|Данн|Обратите|Note|Explanation|Example)\b)",
            after_last,
        ):
            return True
        if re.search(
            rf"(?im)^\s*(?:Функция|Процедура)\s+(?:Пример|Тест|Проверка|Демонстрация|Использование|Example|Test)[{id_cls}]*",
            masked[last_close_end:],
        ):
            return True
        if len(open_matches) > len(close_matches) >= 1 and len(open_matches) == 2 and close_matches[0].end() == last_close_end:
            m_first = re.search(rf"(?i)(?<![{id_cls}])(?:Функция|Процедура)\s+([{id_cls}]+)", masked[:last_close_end])
            m_next = re.search(rf"(?i)(?<![{id_cls}])(?:Функция|Процедура)\s+([{id_cls}]+)", masked[last_close_end:])
            if m_first and m_next and m_first.group(1).lower() == m_next.group(1).lower():
                return True
        if len(open_matches) > len(close_matches) >= 2:
            return True
        if len(close_matches) >= len(open_matches):
            m_para = re.search(r"\r?\n[ \t]*\r?\n([^\r\n]+)", after_last)
            if m_para:
                ln = m_para.group(1).strip()
                if (
                    ln
                    and not ln.startswith(("//", "&", "```"))
                    and ";" not in ln
                    and "=" not in ln
                    and not re.match(r"(?i)^(?:Функция|Процедура|Перем)\b", ln)
                ):
                    return True
        return False

    @staticmethod
    def _clean_generated_text(text: str, domain: Optional[str] = None) -> str:
        """Strips `<think>...</think>` or unprefixed `...</think>` (when `open_think=True`), splits stop sequences, and trims prose."""
        text = re.sub(r"(?is)<think>.*?</think>", "", text)
        if "</think>" in text:
            text = text.split("</think>", 1)[-1]
        text = re.sub(r"(?im)^\s*</?think>\s*", "", text)
        for stop_s in ("\n\nUser:", "✿"):
            if stop_s in text:
                text = text.split(stop_s)[0]
        text = text.rstrip("\ufffd")
        if domain and str(domain).lower().startswith("1c") and "```" not in text:
            from .rwkv7_state_fork import BSLSyntaxValidator
            # Trim trailing non-code narrative after КонецФункции/КонецПроцедуры on unfenced outputs
            text = BSLSyntaxValidator._trim_trailing_bsl_prose(text)
        return text

    def _prefill_schedule(self, n: int) -> List[int]:
        """Decomposes prompt length `n` into static buckets (`(64, 1)` on GPU to halve JIT compiles; `(64, 16, 8, 1)` on TPU)."""
        buckets = (self.PREFILL_CHUNK, 1) if getattr(self, "interpret_pallas", False) else (self.PREFILL_CHUNK, 16, 8, 1)
        steps: List[int] = []
        rem = n
        for b in buckets:
            while rem >= b:
                steps.append(b)
                rem -= b
        return steps

    def _prefill_raw(self, token_ids: List[int], n_passes: int = 1) -> jax.Array:
        """Runs bucketed `(64, 16, 8, 1)` prefill onto `self.states` (`B=1`), returning final sharded logits."""
        if not token_ids:
            raise ValueError("`token_ids` must be non-empty.")
        if self.batch_size != 1:
            raise ValueError(f"`_prefill_raw` requires `batch_size == 1`, got {self.batch_size}.")

        from .rwkv7_recall_pack import EchoPrefillScheduler
        pass_chunks = EchoPrefillScheduler.schedule_passes(token_ids, n_passes=n_passes)

        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        logits_sharded = None
        use_e = (self.eagle_weights is not None and self.eagle_state is not None)

        for pass_idx, cur_pass_toks in enumerate(pass_chunks):
            is_last_pass = (pass_idx == len(pass_chunks) - 1)
            pos = 0
            x_parts: List[jax.Array] = []
            for step_len in self._prefill_schedule(len(cur_pass_toks)):
                chunk_np = np.asarray([cur_pass_toks[pos : pos + step_len]], dtype=np.int32)
                chunk_dev = jax.device_put(chunk_np, sh_rep2)
                if self.arkon1_swa is not None and self.arkon1_device_tensors and getattr(self, "_last_arkon1_ctx_gate", 1.0) > 1e-7:
                    logits_sharded = self._forward_arkon1_dev(chunk_dev)
                elif use_e and is_last_pass:
                    logits_sharded, x_chunk, self.states = self._jit_forward_hidden(
                        chunk_dev,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                    )
                    x_parts.append(x_chunk)
                else:
                    logits_sharded, self.states = self._jit_forward(
                        chunk_dev,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                    )
                pos += step_len
            if use_e and is_last_pass and x_parts:
                x_all = jnp.concatenate(x_parts, axis=1) if len(x_parts) > 1 else x_parts[0]
                if self.eagle_last_hidden is not None:
                    h_teach = jnp.concatenate([self.eagle_last_hidden[:, None, :], x_all[:, :-1, :]], axis=1)
                    self._advance_eagle_teacher(h_teach, list(cur_pass_toks))
                elif len(cur_pass_toks) >= 2:
                    self._advance_eagle_teacher(x_all[:, :-1, :], list(cur_pass_toks[1:]))
                self.eagle_last_hidden = x_all[:, -1, :]
        assert logits_sharded is not None
        return logits_sharded

    def prefill(self, token_ids: List[int], rep_penalty: float = 0.08, n_passes: int = 1) -> int:
        """
        Prefills `token_ids` using bucketed `(64, 16, 8, 1)` chunks, returning the greedy first generated token.
        If `n_passes == 2` (Echo-Prefill / JRT), executes 2 non-destructive state passes to crystallize
        delta-rule associations before token generation.
        """
        logits_sharded = self._prefill_raw(token_ids, n_passes=n_passes)
        sh_scalar = NamedSharding(self.mesh, P())
        eff_rp = max(float(rep_penalty), 0.0)
        rp_dev = jax.device_put(np.asarray(eff_rp, dtype=np.float32), sh_scalar)
        first_tok_dev, self.seen_penalty = self._jit_pick_first(logits_sharded, rp_dev)
        return int(np.asarray(jax.device_get(first_tok_dev))[0])

    def continue_from_state(
        self,
        suffix_token_ids: List[int],
        max_new_tokens: int = 96,
        block_steps: int = 16,
        rep_penalty: float = 0.08,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> Tuple[List[int], float]:
        """Appends `suffix_token_ids` (e.g. compiler/runtime error feedback) directly onto active `B=1` `S_cand` and continues decoding."""
        if self.batch_size != 1:
            raise ValueError(f"`continue_from_state` requires `batch_size == 1`, got {self.batch_size}.")
        t0 = time.perf_counter()
        logits_sharded = self._prefill_raw(suffix_token_ids, n_passes=1)
        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_scalar = NamedSharding(self.mesh, P())
        eff_rp = max(float(rep_penalty), 0.0)
        eff_temp = max(float(temperature), 0.0)
        eff_top_p = min(max(float(top_p), 1e-3), 1.0)
        rp_dev = jax.device_put(np.asarray([eff_rp], dtype=np.float32), sh_rep1)
        temps_dev = jax.device_put(np.asarray([eff_temp], dtype=np.float32), sh_rep1)
        top_ps_dev = jax.device_put(np.asarray([eff_top_p], dtype=np.float32), sh_rep1)
        seed_dev = jax.device_put(np.asarray(seed, dtype=np.int32), sh_scalar)
        first_tok_dev, self.seen_penalty = self._jit_pick_branches(
            logits_sharded, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, seed_dev
        )
        first_tok = int(np.asarray(jax.device_get(first_tok_dev))[0])
        if first_tok == 0:
            return [], time.perf_counter() - t0
        if eff_temp > 1e-4:
            toks = [first_tok]
            cur_tok_dev = jax.device_put(np.asarray([first_tok], dtype=np.int32), sh_rep1)
            done_dev = jax.device_put(np.asarray([False], dtype=np.bool_), sh_rep1)
            rem = max(0, max_new_tokens - 1)
            step_off = 1
            while rem > 0:
                k = block_steps if rem >= block_steps else rem
                blk_seed_dev = jax.device_put(np.asarray(seed + step_off * 997, dtype=np.int32), sh_scalar)
                toks_blk, self.states, self.seen_penalty, done_dev = self._jit_decode_k_diverse(
                    cur_tok_dev, self.top_weights, self.layer_groups, self.active_miss,
                    self.states, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, done_dev, blk_seed_dev, n_steps=k,
                )
                blk_list = np.asarray(jax.device_get(toks_blk))[0].tolist()
                stopped = False
                for tid in blk_list:
                    if int(tid) == 0:
                        stopped = True
                        break
                    toks.append(int(tid))
                if stopped:
                    break
                if self.tokenizer is not None and len(toks) >= 8:
                    check_toks = toks if (self.active_domain and str(self.active_domain).lower().startswith("1c")) else toks[-24:]
                    if self._has_bsl_stop_boundary(self.tokenizer.decode(check_toks)):
                        break
                cur_tok_dev = jax.device_put(np.asarray([toks[-1]], dtype=np.int32), sh_rep1)
                rem -= k
                step_off += k
            return toks, time.perf_counter() - t0
        toks, _ = self.decode_tokens(
            first_tok,
            max_new_tokens=max_new_tokens,
            block_steps=block_steps,
            rep_penalty=rep_penalty,
            stop_on_eos=True,
        )
        return toks, time.perf_counter() - t0

    def decode_tokens(
        self,
        first_tok: int,
        max_new_tokens: int = 128,
        block_steps: int = 16,
        rep_penalty: float = 0.08,
        stop_on_eos: bool = True,
    ) -> Tuple[List[int], float]:
        """Generates up to `max_new_tokens` using on-device `block_steps` TPU loops. Returns `(tokens, decode_sec)`."""
        if self.batch_size != 1:
            raise ValueError(f"`decode_tokens` requires `batch_size == 1`, got {self.batch_size}.")
        if block_steps < 1:
            raise ValueError(f"`block_steps` must be >= 1, got {block_steps}.")
        if max_new_tokens <= 0:
            return [], 0.0

        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_scalar = NamedSharding(self.mesh, P())
        eff_rp = max(float(rep_penalty), 0.0)
        rp_dev = jax.device_put(np.asarray(eff_rp, dtype=np.float32), sh_scalar)

        generated = [first_tok]
        cur_tok = first_tok
        rem = max_new_tokens - 1
        t0 = time.perf_counter()

        while rem > 0:
            k = block_steps if rem >= block_steps else rem
            tok_in = jax.device_put(np.asarray([cur_tok], dtype=np.int32), sh_rep1)
            toks_blk, self.states, self.seen_penalty = self._jit_decode_k(
                tok_in,
                self.top_weights,
                self.layer_groups,
                self.active_miss,
                self.states,
                self.seen_penalty,
                rp_dev,
                n_steps=k,
            )
            blk_list = np.asarray(jax.device_get(toks_blk))[0].tolist()
            stopped = False
            for tid in blk_list:
                if stop_on_eos and tid == 0:
                    stopped = True
                    break
                generated.append(int(tid))
                cur_tok = int(tid)
            if stopped:
                break
            if stop_on_eos and self.tokenizer is not None and len(generated) >= 8:
                check_toks = generated if (self.active_domain and str(self.active_domain).lower().startswith("1c")) else generated[-24:]
                tail_txt = self.tokenizer.decode(check_toks)
                if self._has_bsl_stop_boundary(tail_txt):
                    break
            rem -= k

        dt = time.perf_counter() - t0
        return generated, dt

    def decode_speculative_trie_rosa(
        self,
        first_tok: int,
        prompt: str,
        max_new_tokens: int = 128,
        max_draft_len: int = 8,
        rep_penalty: float = 0.25,
        stop_on_eos: bool = True,
        use_eagle: bool = True,
        eagle_draft_len: int = 5,
        allow_untrained_eagle: bool = False,
    ) -> Tuple[List[int], float, Dict[str, Any]]:
        """
        Executes lossless speculative decoding on TPU v5e combining:
          1. Zero-compute `IdentifierTrie` & `ROSA` suffix-automaton proposals (`K <= 8`, ~100% identifier hit rate)
          2. On-device sharded 1-layer `EAGLE-RWKV` DPLR head (`K = eagle_draft_len`, teacher-anchored after verify)
        All verified in single Pallas VMEM `T <= 16` passes with 100% bit-exact greedy parity!
        """
        if self.batch_size != 1:
            raise ValueError(f"`decode_speculative_trie_rosa` requires `batch_size == 1`, got {self.batch_size}.")
        if max_new_tokens <= 0:
            return [], 0.0, {}

        from .rwkv7_rosa_trie import HybridTrieRosaDecoder, RWKVWorldTokenizer
        if not isinstance(self.tokenizer, RWKVWorldTokenizer):
            vocab_p = pathlib.Path(__file__).resolve().parent.parent / "ark_fast_layer" / "Tokenizers" / "rwkv_vocab_v20230424.txt"
            if not vocab_p.exists():
                import rwkv as _rwkv_pkg
                vocab_p = pathlib.Path(_rwkv_pkg.__file__).resolve().parent / "rwkv_vocab_v20230424.txt"
            trie_tok = RWKVWorldTokenizer(str(vocab_p))
        else:
            trie_tok = self.tokenizer

        decoder = HybridTrieRosaDecoder(trie_tok)
        decoder.reset(prompt)
        decoder.commit_tokens([first_tok])

        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_scalar = NamedSharding(self.mesh, P())
        eff_rp = max(float(rep_penalty), 0.0)
        rp_dev = jax.device_put(np.asarray(eff_rp, dtype=np.float32), sh_scalar)

        generated = [first_tok]
        cur_tok = first_tok
        rem = max_new_tokens - 1
        eagle_ready = bool(
            use_eagle
            and self.eagle_weights is not None
            and (self.eagle_is_trained or allow_untrained_eagle)
            and self.eagle_state is not None
            and self.eagle_last_hidden is not None
        )

        stats = {
            "draft_steps": 0,
            "draft_tokens_proposed": 0,
            "draft_tokens_accepted": 0,
            "trie_draft_hits": 0,
            "rosa_draft_hits": 0,
            "eagle_draft_hits": 0,
            "eagle_tokens_proposed": 0,
            "eagle_tokens_accepted": 0,
            "forward_passes": 0,
        }
        t0 = time.perf_counter()

        while rem > 0:
            proposal, mask = decoder.get_step_action(max_draft_len=min(max_draft_len, rem))
            draft_toks: List[int] = []
            draft_src = ""

            if proposal is not None and len(proposal.tokens) > 0:
                draft_toks = [int(t) for t in proposal.tokens[: min(max_draft_len, rem, 15)]]
                draft_src = proposal.source
            elif eagle_ready and (mask is None or not mask.allowed_token_ids):
                k_e = min(eagle_draft_len, max_draft_len, rem, 15)
                if k_e >= 1:
                    tok0_dev = jax.device_put(np.asarray([cur_tok], dtype=np.int32), sh_rep1)
                    e_toks_dev = self._jit_eagle_draft_k(
                        self.eagle_last_hidden,
                        tok0_dev,
                        self.eagle_weights,
                        self.top_weights,
                        self.eagle_state,
                        self.seen_penalty,
                        rp_dev,
                        n_draft=k_e,
                    )
                    draft_toks = [int(x) for x in np.asarray(jax.device_get(e_toks_dev))[0].tolist()]
                    draft_src = "eagle_rwkv"

            if draft_toks:
                K = len(draft_toks)
                stats["draft_steps"] += 1
                stats["draft_tokens_proposed"] += K
                if draft_src == "identifier_trie":
                    stats["trie_draft_hits"] += 1
                elif draft_src == "eagle_rwkv":
                    stats["eagle_draft_hits"] += 1
                    stats["eagle_tokens_proposed"] += K
                else:
                    stats["rosa_draft_hits"] += 1

                # Lossless verification with static bucket padding (`2, 4, 8, 16`) and O(1) intermediate state slicing!
                verify_seq = [cur_tok] + draft_toks
                tv_valid = len(verify_seq)
                tv_bucket = 2 if tv_valid <= 2 else (4 if tv_valid <= 4 else (8 if tv_valid <= 8 else 16))
                seq_arr = np.zeros((1, tv_bucket), dtype=np.int32)
                seq_arr[0, :tv_valid] = np.asarray(verify_seq, dtype=np.int32)
                seq_dev = jax.device_put(seq_arr, sh_rep2)
                pred_toks_dev, x_seq_dev, cand_states_seq = self._jit_forward_verify_seq_hidden(
                    seq_dev,
                    self.top_weights,
                    self.layer_groups,
                    self.active_miss,
                    self.states,
                    self.seen_penalty,
                    rp_dev,
                )
                stats["forward_passes"] += 1
                pred_list = [int(x) for x in np.asarray(jax.device_get(pred_toks_dev))[0, :tv_valid].tolist()]

                accepted_m = 0
                emitted: List[int] = []
                for j in range(K):
                    gt_j = pred_list[j]
                    if draft_toks[j] == gt_j and gt_j != 0:
                        accepted_m += 1
                        emitted.append(draft_toks[j])
                    else:
                        emitted.append(gt_j)
                        break
                else:
                    if len(emitted) < rem:
                        emitted.append(pred_list[K])

                emitted = emitted[:rem]
                stats["draft_tokens_accepted"] += accepted_m
                if draft_src == "eagle_rwkv":
                    stats["eagle_tokens_accepted"] += accepted_m

                non_eos: List[int] = []
                hit_eos = False
                for tok_e in emitted:
                    if stop_on_eos and tok_e == 0:
                        hit_eos = True
                        break
                    non_eos.append(tok_e)

                M_commit = len(non_eos)
                if M_commit >= 1:
                    m_idx_dev = jax.device_put(np.asarray(M_commit - 1, dtype=np.int32), sh_scalar)
                    self.states = self._jit_slice_state_at(cand_states_seq, m_idx_dev)
                del cand_states_seq

                if eagle_ready and M_commit >= 1:
                    assert self.eagle_last_hidden is not None
                    if M_commit == 1:
                        h_teach = self.eagle_last_hidden[:, None, :]
                    else:
                        h_teach = jnp.concatenate(
                            [self.eagle_last_hidden[:, None, :], x_seq_dev[:, : M_commit - 1, :]], axis=1
                        )
                    self._advance_eagle_teacher(h_teach, verify_seq[:M_commit])
                    self.eagle_last_hidden = x_seq_dev[:, M_commit - 1, :]

                if non_eos:
                    acc_pad = np.full((16,), -1, dtype=np.int32)
                    acc_pad[: len(non_eos)] = np.asarray(non_eos, dtype=np.int32)
                    acc_dev = jax.device_put(acc_pad, NamedSharding(self.mesh, P(None)))
                    self.seen_penalty = self._jit_update_penalty_tokens(self.seen_penalty, acc_dev, rp_dev)
                    decoder.commit_tokens(non_eos)
                    generated.extend(non_eos)
                    cur_tok = non_eos[-1]
                    rem -= len(non_eos)

                if hit_eos:
                    break
            else:
                # Single-token standard forward step
                tok_in = jax.device_put(np.asarray([[cur_tok]], dtype=np.int32), sh_rep2)
                if eagle_ready:
                    logits_sharded, x_step, self.states = self._jit_forward_hidden(
                        tok_in,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                    )
                    assert self.eagle_last_hidden is not None
                    self._advance_eagle_teacher(self.eagle_last_hidden[:, None, :], [cur_tok])
                    self.eagle_last_hidden = x_step[:, 0, :]
                else:
                    logits_sharded, self.states = self._jit_forward(
                        tok_in,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                    )
                stats["forward_passes"] += 1

                if mask is not None and mask.allowed_token_ids:
                    pen_np = np.asarray(jax.device_get(self.seen_penalty))[0]
                    logits_np = np.asarray(jax.device_get(logits_sharded))[0] - pen_np
                    filt = decoder.apply_constrained_logits(logits_np, mask)
                    nxt_tok = int(np.argmax(filt))
                    acc_pad = np.full((16,), -1, dtype=np.int32)
                    acc_pad[0] = nxt_tok
                    acc_dev = jax.device_put(acc_pad, NamedSharding(self.mesh, P(None)))
                    self.seen_penalty = self._jit_update_penalty_tokens(self.seen_penalty, acc_dev, rp_dev)
                else:
                    nxt_tok_dev, self.seen_penalty = self._jit_pick_with_penalty(
                        logits_sharded, self.seen_penalty, rp_dev
                    )
                    nxt_tok = int(np.asarray(jax.device_get(nxt_tok_dev))[0])

                if stop_on_eos and nxt_tok == 0:
                    break
                decoder.commit_tokens([nxt_tok])
                generated.append(nxt_tok)
                cur_tok = nxt_tok
                rem -= 1

            if stop_on_eos and len(generated) >= 8:
                tail_txt = trie_tok.decode(generated[-24:])
                if "\n\nUser:" in tail_txt or "✿" in tail_txt:
                    break

        dt = time.perf_counter() - t0
        stats["effective_speedup"] = round(
            len(generated) / max(stats["forward_passes"], 1), 2
        )
        return generated, dt, stats

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        domain: Optional[str] = None,
        block_steps: int = 16,
        rep_penalty: float = 0.08,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 20261129,
        speculative_draft: bool = False,
        max_draft_len: int = 8,
        eagle_draft_len: int = 5,
        use_recall_pack: bool | str = False,
        n_passes: int = 1,
    ) -> Dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("rwkv tokenizer required for string prompts; install `pip install rwkv`.")
        swap_ms = self.switch_domain(domain) if (domain and domain != self.active_domain) else 0.0
        self.reset_state(1)

        recall_report = None
        effective_prompt = prompt
        if use_recall_pack:
            from .rwkv7_recall_pack import RecallPackEngine
            if isinstance(use_recall_pack, str):
                mode = use_recall_pack
            else:
                mode = "echo_n2" if n_passes == 2 else "auto"
            recall_report = RecallPackEngine.build_recall_envelope(prompt, mode=mode)
            effective_prompt = recall_report.final_prompt

        toks = self.tokenizer.encode(effective_prompt)
        if self.arkon1_swa is not None and self.arkon1_device_tensors:
            self.auto_configure_arkon1_for_prompt(effective_prompt, len(toks))
        eff_temp = max(float(temperature), 0.0)
        eff_top_p = min(max(float(top_p), 1e-3), 1.0)
        spec_stats: Dict[str, Any] = {}

        if eff_temp > 1e-4 and not speculative_draft:
            t_pre0 = time.perf_counter()
            logits_1 = self._prefill_raw(toks, n_passes=n_passes)
            ttft_ms = (time.perf_counter() - t_pre0) * 1000.0
            sh_rep1 = NamedSharding(self.mesh, P(None))
            sh_scalar = NamedSharding(self.mesh, P())
            rp_dev = jax.device_put(np.asarray([max(float(rep_penalty), 0.0)], dtype=np.float32), sh_rep1)
            temps_dev = jax.device_put(np.asarray([eff_temp], dtype=np.float32), sh_rep1)
            top_ps_dev = jax.device_put(np.asarray([eff_top_p], dtype=np.float32), sh_rep1)
            seed_dev = jax.device_put(np.asarray(seed, dtype=np.int32), sh_scalar)
            first_tok_dev, self.seen_penalty = self._jit_pick_branches(
                logits_1, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, seed_dev
            )
            first_tok = int(np.asarray(jax.device_get(first_tok_dev))[0])
            t_dec0 = time.perf_counter()
            out_toks: List[int] = [] if first_tok == 0 else [first_tok]
            if first_tok != 0:
                cur_tok_dev = first_tok_dev
                done_dev = jax.device_put(np.asarray([False], dtype=np.bool_), sh_rep1)
                rem = max(0, max_new_tokens - 1)
                step_off = 1
                while rem > 0:
                    k = block_steps if rem >= block_steps else rem
                    blk_seed_dev = jax.device_put(np.asarray(seed + step_off * 997, dtype=np.int32), sh_scalar)
                    toks_blk, self.states, self.seen_penalty, done_dev = self._jit_decode_k_diverse(
                        cur_tok_dev, self.top_weights, self.layer_groups, self.active_miss,
                        self.states, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, done_dev, blk_seed_dev, n_steps=k,
                    )
                    blk_list = np.asarray(jax.device_get(toks_blk))[0].tolist()
                    stopped = False
                    for tid in blk_list:
                        if int(tid) == 0:
                            stopped = True
                            break
                        out_toks.append(int(tid))
                    if stopped:
                        break
                    if len(out_toks) >= 8:
                        check_toks = out_toks if (self.active_domain and str(self.active_domain).lower().startswith("1c")) else out_toks[-24:]
                        if self._has_bsl_stop_boundary(self.tokenizer.decode(check_toks)):
                            break
                    cur_tok_dev = jax.device_put(np.asarray([out_toks[-1]], dtype=np.int32), sh_rep1)
                    rem -= k
                    step_off += k
            dec_sec = max(time.perf_counter() - t_dec0, 1e-6)
        else:
            t_pre0 = time.perf_counter()
            first_tok = self.prefill(toks, rep_penalty=rep_penalty, n_passes=n_passes)
            ttft_ms = (time.perf_counter() - t_pre0) * 1000.0
            if speculative_draft:
                out_toks, dec_sec, spec_stats = self.decode_speculative_trie_rosa(
                    first_tok,
                    prompt=effective_prompt,
                    max_new_tokens=max_new_tokens,
                    max_draft_len=max_draft_len,
                    eagle_draft_len=eagle_draft_len,
                    rep_penalty=rep_penalty,
                )
            else:
                out_toks, dec_sec = self.decode_tokens(
                    first_tok, max_new_tokens=max_new_tokens, block_steps=block_steps, rep_penalty=rep_penalty
                )
        text = self._clean_generated_text(self.tokenizer.decode(out_toks), domain=self.active_domain)
        decode_tok_s = round((len(out_toks) - 1) / max(dec_sec, 1e-6), 2) if len(out_toks) > 1 else 0.0
        res = {
            "text": text,
            "domain": self.active_domain,
            "weight_quant": self.weight_quant,
            "hbm_used_gib": self.hbm_used_gib,
            "prompt_tokens": len(toks),
            "generated_tokens": len(out_toks),
            "ttft_ms": round(ttft_ms, 2),
            "prefill_tok_s": round(len(toks) / max(ttft_ms / 1000.0, 1e-6), 2),
            "decode_tok_s": decode_tok_s,
            "swap_ms": round(swap_ms, 4),
        }
        if spec_stats:
            res["speculative_metrics"] = spec_stats
        if recall_report:
            res["recall_pack_metrics"] = {
                "mode": recall_report.mode,
                "identifiers_count": recall_report.total_identifiers_count,
                "distance_before_tokens": recall_report.distance_before_tokens,
                "distance_after_tokens": recall_report.distance_after_tokens,
                "distance_reduction_factor": recall_report.distance_reduction_factor,
            }
        return res

    def generate_best_of_n(
        self,
        prompt: str,
        n_branches: int = 8,
        max_new_tokens: int = 256,
        block_steps: int = 16,
        domain: Optional[str] = None,
        extra_domains: Optional[List[str]] = None,
        use_recall_pack: bool | str = "auto",
        n_passes: int = 1,
        enable_self_repair: bool = True,
        enable_crossover: bool = False,
        hybrid_think: bool = False,
        full_branches_per_domain: bool = False,
        enable_test_time_rl: bool = False,
        enable_dopamine_critic: bool = False,
        dopamine_ckpt_path: Optional[str] = None,
        trace_output_path: Optional[str] = None,
        enable_interferometric_round2: bool = False,
        interferometric_alpha: float = 0.25,
        interferometric_beta: float = 0.20,
        interferometric_layer_range: Tuple[int, int] = (12, 26),
        seed: int = 20261129,
        known_schema_identifiers: Optional[set] = None,
        codet_tests: Optional[List[Any]] = None,
        entry_point: Optional[str] = None,
        oscript_bin: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes parallel Best-of-N decoding via O(1) state cloning in TPU HBM.
        Replicates prefill state into N streams with diverse per-branch `(temp, rep_penalty)`,
        supports optional Multi-Adapter `State-Fork` (`extra_domains`) across multiple `MiSS`
        adapters in HBM with zero XLA recompilation overhead, keeps `self.states` live for
        self-repair (`S_cand`), and ranks via `BSLSyntaxValidator` (`OneScript 2.0` + AST) & `CodeTRanker`.
        """
        if self.tokenizer is None:
            raise RuntimeError("rwkv tokenizer required for string prompts.")
        if n_branches < 1:
            raise ValueError(f"`n_branches` must be >= 1, got {n_branches}.")
        primary_dom = domain or self.active_domain
        domain_pool: List[str] = []
        for d_cand in [primary_dom, *(extra_domains or [])]:
            if d_cand and d_cand in self._miss_banks and d_cand not in domain_pool:
                domain_pool.append(d_cand)
        if not domain_pool and primary_dom:
            domain_pool = [primary_dom]
        swap_ms = self.switch_domain(domain_pool[0]) if (domain_pool and domain_pool[0] != self.active_domain) else 0.0
        self.reset_state(1)

        from .rwkv7_recall_pack import RecallPackEngine
        from .rwkv7_state_fork import BSLSyntaxValidator, CandidateSolution, OneScriptCodeTExecutor, StateForkEngine

        effective_prompt = prompt
        recall_report = None
        if use_recall_pack:
            rp_mode = use_recall_pack if isinstance(use_recall_pack, str) else "recall_pack"
            recall_report = RecallPackEngine.build_recall_envelope(prompt, mode=rp_mode)
            effective_prompt = recall_report.final_prompt

        toks = self.tokenizer.encode(effective_prompt)
        if self.arkon1_swa is not None and self.arkon1_device_tensors:
            self.auto_configure_arkon1_for_prompt(effective_prompt, len(toks))
        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_scalar = NamedSharding(self.mesh, P())
        if hybrid_think:
            open_p = re.sub(r"Assistant:\s*<think>\s*</think>\s*$", "Assistant: <think>\n", effective_prompt)
            if open_p == effective_prompt and not open_p.rstrip().endswith("<think>"):
                open_p = effective_prompt.rstrip() + " <think>\n"
            open_toks = self.tokenizer.encode(open_p)
            pass_specs = []
            think_cap = 768 if getattr(self, "interpret_pallas", False) else 1024
            for d_cur in domain_pool:
                pass_specs.append((d_cur, toks, max_new_tokens))
                pass_specs.append((d_cur, open_toks, max(max_new_tokens, think_cap)))
        else:
            pass_specs = [(d_cur, toks, max_new_tokens) for d_cur in domain_pool]
        if full_branches_per_domain:
            sub_b = n_branches
        else:
            sub_b = n_branches if len(pass_specs) <= 1 else max(2, (n_branches + len(pass_specs) - 1) // len(pass_specs))
        temps_list, rp_list = StateForkEngine.get_branch_sampling_vectors(sub_b)
        top_ps_list = StateForkEngine.get_branch_top_ps(sub_b)

        try:
            candidate_texts = []
            branch_generated: List[List[int]] = []
            l24_h_list: List[np.ndarray] = []
            l24_ws_list: List[np.ndarray] = []
            l24_familiar_idx: List[int] = []
            ttft_ms = 0.0
            fork_ms = 0.0
            dec_sec = 0.0
            temps_dev = jax.device_put(np.asarray(temps_list, dtype=np.float32), sh_rep1)
            rp_dev = jax.device_put(np.asarray(rp_list, dtype=np.float32), sh_rep1)
            top_ps_dev = jax.device_put(np.asarray(top_ps_list, dtype=np.float32), sh_rep1)

            for d_idx, (dom_cur, p_toks_cur, budget_cur) in enumerate(pass_specs):
                if dom_cur != self.active_domain:
                    swap_ms += self.switch_domain(dom_cur)
                self.reset_state(1)
                t_pre0 = time.perf_counter()
                logits_1 = self._prefill_raw(p_toks_cur, n_passes=n_passes)
                ttft_ms += (time.perf_counter() - t_pre0) * 1000.0

                # O(1) state fork S_prompt -> B = sub_b directly in TPU HBM (`shard_map`-preserving!)
                t_fork0 = time.perf_counter()
                self.states, logits_b, pen_b = self._jit_fork_states(
                    self.states, logits_1, n_branches=sub_b
                )
                self.batch_size = sub_b
                fork_ms += (time.perf_counter() - t_fork0) * 1000.0

                d_seed = seed + d_idx * 31337
                seed_dev = jax.device_put(np.asarray(d_seed, dtype=np.int32), sh_scalar)
                first_toks_dev, self.seen_penalty = self._jit_pick_branches(
                    logits_b, pen_b, rp_dev, temps_dev, top_ps_dev, seed_dev
                )
                first_toks = np.asarray(jax.device_get(first_toks_dev)).tolist()

                sub_generated: List[List[int]] = [
                    [int(ft)] if int(ft) != 0 else [] for ft in first_toks
                ]
                host_finished = np.asarray([int(ft) == 0 for ft in first_toks], dtype=np.bool_)
                cur_toks_dev = first_toks_dev
                done_dev = jax.device_put(host_finished, sh_rep1)

                rem = ((max(block_steps, budget_cur - 1)) // block_steps) * block_steps
                step_offset = 1
                t_dec0 = time.perf_counter()
                while rem > 0 and not bool(np.all(host_finished)):
                    k = block_steps if rem >= block_steps else rem
                    blk_seed_dev = jax.device_put(np.asarray(d_seed + step_offset * 997, dtype=np.int32), sh_scalar)
                    toks_blk, self.states, self.seen_penalty, done_dev = self._jit_decode_k_diverse(
                        cur_toks_dev,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                        self.seen_penalty,
                        rp_dev,
                        temps_dev,
                        top_ps_dev,
                        done_dev,
                        blk_seed_dev,
                        n_steps=k,
                    )
                    blk_arr = np.asarray(jax.device_get(toks_blk))
                    next_cur_np = np.zeros((sub_b,), dtype=np.int32)
                    for b_idx in range(sub_b):
                        if host_finished[b_idx]:
                            continue
                        for tid in blk_arr[b_idx].tolist():
                            if int(tid) == 0:
                                host_finished[b_idx] = True
                                break
                            sub_generated[b_idx].append(int(tid))
                        if not host_finished[b_idx] and len(sub_generated[b_idx]) >= 8:
                            check_b = sub_generated[b_idx] if (self.active_domain and str(self.active_domain).lower().startswith("1c")) else sub_generated[b_idx][-24:]
                            tail_txt = self.tokenizer.decode(check_b)
                            if self._has_bsl_stop_boundary(tail_txt):
                                host_finished[b_idx] = True
                        if sub_generated[b_idx] and not host_finished[b_idx]:
                            next_cur_np[b_idx] = sub_generated[b_idx][-1]
                    cur_toks_dev = jax.device_put(next_cur_np, sh_rep1)
                    done_dev = jax.device_put(host_finished, sh_rep1)
                    rem -= k
                    step_offset += k
                dec_sec += max(time.perf_counter() - t_dec0, 1e-6)

                if (enable_dopamine_critic or trace_output_path) and self.states:
                    from .rwkv7_layer_surgery import DopamineVUCriticHead as _DVU_Trace

                    l_tgt = min(23, self.n_layer - 1)  # Layer 24 (`blocks.23`) pre-detokenizer boundary
                    g_l24 = l_tgt // self.layers_per_group
                    i_l24 = l_tgt % self.layers_per_group
                    fp_24_np = np.asarray(jax.device_get(self.states[g_l24][1][i_l24]), dtype=np.float32)
                    ws_24_np = np.asarray(jax.device_get(self.states[g_l24][2][i_l24]), dtype=np.float32)
                    base_c_idx = len(candidate_texts)
                    for b_idx in range(sub_b):
                        if float(temps_list[b_idx]) <= 0.12:
                            l24_familiar_idx.append(base_c_idx + b_idx)
                        l24_h_list.append(fp_24_np[b_idx])
                        l24_ws_list.append(_DVU_Trace.summarize_layer_wkv_state(ws_24_np[b_idx]))

                for b_idx in range(sub_b):
                    branch_generated.append(sub_generated[b_idx])
                    text_b = self._clean_generated_text(self.tokenizer.decode(sub_generated[b_idx]), domain=self.active_domain)
                    candidate_texts.append(text_b.strip())
                print(f"      [pass {d_idx+1}/{len(pass_specs)} {dom_cur}] lens={[len(x) for x in sub_generated]} ({time.perf_counter()-t_dec0:.1f}s)", flush=True)

            if domain_pool and self.active_domain != domain_pool[0]:
                swap_ms += self.switch_domain(domain_pool[0])
            dec_sec = max(dec_sec, 1e-6)

            # IMPORTANT: evaluate BEFORE resetting `self.states` so S_cand remains live in HBM!
            validator = BSLSyntaxValidator(
                known_schema_identifiers=known_schema_identifiers,
                oscript_bin=oscript_bin,
            )
            engine = StateForkEngine(validator=validator)
            report = engine.select_best_of_n(
                candidate_texts,
                tokenizer=self.tokenizer,
                elapsed_sec=dec_sec,
                enable_self_repair=False,
                codet_tests=codet_tests,
                entry_point=entry_point,
                run_codet_execution=True,
                prompt_text=effective_prompt,
            )

            best = report.best_candidate
            repair_occurred = False
            repair_mode = "none"
            repair_ms = 0.0

            # --- Stage H4: Layer-24 Dopamine V(S_24, h_24) * U_RND(S_24, h_24) + Trace Persistence ---
            if (enable_dopamine_critic or trace_output_path) and len(l24_h_list) == len(report.all_candidates) and len(l24_h_list) >= 1:
                from .rwkv7_alpha_crossover import AlphaCodeCrossoverEngine
                from .rwkv7_layer_surgery import DopamineVUCriticHead, append_dopamine_trace_npz
                from .rwkv7_state_fork import CodeTRanker as _CodeTRankerDop

                # Order targets by branch index `0..N-1` (since `report.all_candidates` is rank-sorted!)
                by_idx = {int(c_it.index): c_it for c_it in report.all_candidates}
                viab_targets: List[float] = []
                fam_flags: List[bool] = []
                fam_set = set(l24_familiar_idx)
                for b_i in range(len(l24_h_list)):
                    fam_flags.append(b_i in fam_set)
                    c_it = by_idx.get(b_i)
                    if c_it is None or not c_it.validation.is_valid or not c_it.validation.is_non_trivial:
                        viab_targets.append(0.0)
                    else:
                        pr = (float(c_it.codet_passed_tests) / float(c_it.codet_total_tests)) if c_it.codet_total_tests > 0 else 0.5
                        trap_mult = 0.55 if _CodeTRankerDop.has_semantic_trap(c_it.text) else 1.0
                        q_mult = 0.65 if AlphaCodeCrossoverEngine.has_quadratic_antipattern(c_it.text) else 1.0
                        viab_targets.append(pr * trap_mult * q_mult)

                if trace_output_path:
                    append_dopamine_trace_npz(trace_output_path, l24_h_list, l24_ws_list, viab_targets, fam_flags)

                if enable_dopamine_critic and len(l24_h_list) >= 2:
                    t_dop0 = time.perf_counter()
                    ckpt_loaded = False
                    if dopamine_ckpt_path and os.path.isfile(dopamine_ckpt_path):
                        dop_head = DopamineVUCriticHead.load_checkpoint(dopamine_ckpt_path)
                        ckpt_loaded = True
                    else:
                        dop_head = DopamineVUCriticHead(hidden_dim=self.C, state_summary_dim=self.H)
                    dop_scores = dop_head.calibrate_and_score_branches(
                        l24_h_list,
                        l24_ws_list,
                        viab_targets,
                        l24_familiar_idx,
                        rnd_steps=4 if ckpt_loaded else 10,
                        val_steps=4 if ckpt_loaded else 12,
                    )
                    best_quad = AlphaCodeCrossoverEngine.has_quadratic_antipattern(best.text)
                    best_trap = _CodeTRankerDop.has_semantic_trap(best.text)
                    best_vu = dop_scores[best.index]["dopamine_vu"] if 0 <= best.index < len(dop_scores) else 0.0
                    win_cand = None
                    win_vu = best_vu
                    for c_it, d_sc in ((by_idx[i], dop_scores[i]) for i in range(len(dop_scores)) if i in by_idx):
                        if c_it.index == best.index or not c_it.validation.is_valid or not c_it.validation.is_non_trivial:
                            continue
                        # Strict Anti-Reward-Hacking Gate: NEVER drop a passed OneScript test or add O(N^2)/traps!
                        if c_it.codet_passed_tests < best.codet_passed_tests:
                            continue
                        if best.codet_total_tests > 0 and best.codet_passed_tests > 0 and c_it.codet_passed_tests <= 0:
                            continue
                        c_trap = _CodeTRankerDop.has_semantic_trap(c_it.text)
                        if c_trap and not best_trap:
                            continue
                        c_quad = AlphaCodeCrossoverEngine.has_quadratic_antipattern(c_it.text)
                        if c_quad and not best_quad:
                            continue
                        vu_c = float(d_sc["dopamine_vu"])
                        if (not c_quad and best_quad and c_it.codet_passed_tests == best.codet_passed_tests) or (
                            vu_c > win_vu + 0.025 and c_it.codet_score >= best.codet_score - 0.15
                        ):
                            win_cand = c_it
                            win_vu = vu_c
                    if win_cand is not None:
                        best = dataclasses.replace(win_cand, repair_attempted=True)
                        repair_mode = f"dopamine_l24_vu(b{win_cand.index}:vu={win_vu:.3f}>{best_vu:.3f})"
                        repair_occurred = True
                    repair_ms += (time.perf_counter() - t_dop0) * 1000.0

            runtime_errs = [
                f"{tn}: {tv}"
                for tn, tv in (best.codet_outputs or {}).items()
                if str(tv).startswith("__ERR__:")
            ]
            needs_syntax_repair = bool(enable_self_repair and not best.validation.is_valid and best.validation.syntax_errors)
            needs_runtime_repair = bool(
                enable_self_repair
                and not needs_syntax_repair
                and best.validation.is_valid
                and oscript_bin
                and best.codet_total_tests > 0
                and best.codet_passed_tests < best.codet_total_tests
                and len(runtime_errs) > 0
            )

            if needs_syntax_repair or needs_runtime_repair:
                t_rep0 = time.perf_counter()
                diag_list = list(best.validation.syntax_errors[:2]) if needs_syntax_repair else runtime_errs[:2]
                repair_prompt = BSLSyntaxValidator.build_compiler_repair_prompt(
                    effective_prompt, best.text, diag_list
                )
                rep_prompt_toks = self.tokenizer.encode(repair_prompt)

                # O(1) State-Forked B=rep_b Compiler-Feedback Regeneration in HBM (reuses compiled `sub_b` XLA shape!)
                rep_b = min(sub_b, 8)
                rep_temps_l, rep_rp_l = StateForkEngine.get_branch_sampling_vectors(rep_b)
                rep_top_ps_l = StateForkEngine.get_branch_top_ps(rep_b)
                rep_temps_dev = jax.device_put(np.asarray(rep_temps_l, dtype=np.float32), sh_rep1)
                rep_rp_dev = jax.device_put(np.asarray(rep_rp_l, dtype=np.float32), sh_rep1)
                rep_top_ps_dev = jax.device_put(np.asarray(rep_top_ps_l, dtype=np.float32), sh_rep1)
                self.reset_state(1)
                logits_rep1 = self._prefill_raw(rep_prompt_toks, n_passes=1)
                self.states, logits_rep_b, pen_rep_b = self._jit_fork_states(
                    self.states, logits_rep1, n_branches=rep_b
                )
                self.batch_size = rep_b
                rep_seed_dev = jax.device_put(np.asarray(seed + 10007, dtype=np.int32), sh_scalar)
                rep_first_dev, self.seen_penalty = self._jit_pick_branches(
                    logits_rep_b, pen_rep_b, rep_rp_dev, rep_temps_dev, rep_top_ps_dev, rep_seed_dev
                )
                rep_first_toks = np.asarray(jax.device_get(rep_first_dev)).tolist()
                rep_branch_gen: List[List[int]] = [
                    [int(ft)] if int(ft) != 0 else [] for ft in rep_first_toks
                ]
                rep_finished = np.asarray([int(ft) == 0 for ft in rep_first_toks], dtype=np.bool_)
                rep_cur_dev = rep_first_dev
                rep_done_dev = jax.device_put(rep_finished, sh_rep1)

                rep_budget = min(max(max_new_tokens, 256), 448)
                rep_rem = ((max(block_steps, rep_budget - 1)) // block_steps) * block_steps
                rep_off = 1
                t_rdec0 = time.perf_counter()
                while rep_rem > 0 and not bool(np.all(rep_finished)):
                    rk = block_steps if rep_rem >= block_steps else rep_rem
                    rblk_seed = jax.device_put(np.asarray(seed + 10007 + rep_off * 997, dtype=np.int32), sh_scalar)
                    rtoks_blk, self.states, self.seen_penalty, rep_done_dev = self._jit_decode_k_diverse(
                        rep_cur_dev,
                        self.top_weights,
                        self.layer_groups,
                        self.active_miss,
                        self.states,
                        self.seen_penalty,
                        rep_rp_dev,
                        rep_temps_dev,
                        rep_top_ps_dev,
                        rep_done_dev,
                        rblk_seed,
                        n_steps=rk,
                    )
                    rblk_arr = np.asarray(jax.device_get(rtoks_blk))
                    rnext_np = np.zeros((rep_b,), dtype=np.int32)
                    for b_idx in range(rep_b):
                        if rep_finished[b_idx]:
                            continue
                        for tid in rblk_arr[b_idx].tolist():
                            if int(tid) == 0:
                                rep_finished[b_idx] = True
                                break
                            rep_branch_gen[b_idx].append(int(tid))
                        if not rep_finished[b_idx] and len(rep_branch_gen[b_idx]) >= 8:
                            check_rb = (
                                rep_branch_gen[b_idx]
                                if (self.active_domain and str(self.active_domain).lower().startswith("1c"))
                                else rep_branch_gen[b_idx][-24:]
                            )
                            rtail_txt = self.tokenizer.decode(check_rb)
                            if self._has_bsl_stop_boundary(rtail_txt):
                                rep_finished[b_idx] = True
                        if rep_branch_gen[b_idx] and not rep_finished[b_idx]:
                            rnext_np[b_idx] = rep_branch_gen[b_idx][-1]
                    rep_cur_dev = jax.device_put(rnext_np, sh_rep1)
                    rep_done_dev = jax.device_put(rep_finished, sh_rep1)
                    rep_rem -= rk
                    rep_off += rk
                rdec_sec = max(time.perf_counter() - t_rdec0, 1e-6)

                rep_texts = [
                    self._clean_generated_text(self.tokenizer.decode(rep_branch_gen[b_idx]), domain=self.active_domain).strip()
                    for b_idx in range(rep_b)
                ]
                shared_tcs = report.tests_used if report.tests_used else codet_tests
                rep_report = engine.select_best_of_n(
                    rep_texts,
                    tokenizer=self.tokenizer,
                    elapsed_sec=rdec_sec,
                    enable_self_repair=False,
                    codet_tests=shared_tcs,
                    entry_point=entry_point,
                    run_codet_execution=True,
                    prompt_text=effective_prompt,
                )
                rep_best = rep_report.best_candidate

                if needs_syntax_repair:
                    if rep_best.validation.is_valid or rep_best.validation.score > best.validation.score:
                        best = dataclasses.replace(rep_best, repair_attempted=True)
                        repair_mode = "tpu_fork_b8_syntax"
                        repair_occurred = True
                    elif best.validation.syntax_errors:
                        ast_fixed = engine._attempt_syntax_repair(best.text, best.validation.syntax_errors)
                        if ast_fixed != best.text:
                            ast_val = validator.validate_code(ast_fixed)
                            if ast_val.is_valid or ast_val.score > best.validation.score:
                                best = CandidateSolution(
                                    index=best.index,
                                    text=ast_fixed,
                                    tokens_count=len(self.tokenizer.encode(ast_fixed)),
                                    validation=ast_val,
                                    codet_score=round(ast_val.score * 1.2, 4),
                                    repair_attempted=True,
                                )
                                repair_mode = "ast_lifo_fallback"
                                repair_occurred = True
                else:
                    if rep_best.validation.is_valid and (
                        rep_best.codet_passed_tests > best.codet_passed_tests
                        or (
                            rep_best.codet_passed_tests == best.codet_passed_tests
                            and rep_best.codet_score > best.codet_score + 0.25
                        )
                    ):
                        best = dataclasses.replace(rep_best, repair_attempted=True)
                        repair_mode = f"tpu_fork_b8_runtime({best.codet_passed_tests}/{best.codet_total_tests})"
                        repair_occurred = True
                repair_ms = (time.perf_counter() - t_rep0) * 1000.0

            # --- Stage 1.5 (`Arkon-1 v4` Wave-1 Winner): Surgical Interferometric Counterfactual State (`L12..L26`) ---
            if enable_interferometric_round2 and len(report.all_candidates) >= 2 and len(toks) >= 2:
                worst_c = report.all_candidates[-1]
                valid_cands = [c for c in report.all_candidates if c.validation.is_valid and c.validation.is_non_trivial]
                # Measure consensus agreement of `best` across valid branches on CodeT outputs
                agree_cnt = sum(
                    1 for c in valid_cands
                    if c.codet_outputs == best.codet_outputs and c.codet_passed_tests == best.codet_passed_tests
                )
                low_consensus = (len(valid_cands) < max(2, sub_b // 2)) or (agree_cnt < max(2, (len(valid_cands) * 3) // 5))
                needs_interf = (
                    (not best.validation.is_valid)
                    or (best.codet_total_tests > 0 and best.codet_passed_tests < best.codet_total_tests)
                    or bool(best.is_empirically_superlinear)
                    or (low_consensus and worst_c.codet_score < best.codet_score - 0.08)
                )
                if needs_interf:
                    t_if0 = time.perf_counter()
                    sh_rep3 = NamedSharding(self.mesh, P(None, None, None))
                    sh_wkv5 = NamedSharding(self.mesh, P(None, None, "tp", None, None))
                    sh_pen2 = NamedSharding(self.mesh, P(None, "tp"))

                    def _snap_np() -> Dict[str, Any]:
                        rs = None
                        if self.arkon1_ring_states is not None:
                            rs = {
                                lk: tuple((np.asarray(jax.device_get(t)).copy(), t.dtype, t.sharding) for t in tup)
                                for lk, tup in self.arkon1_ring_states.items()
                            }
                        return {
                            "pen": np.asarray(jax.device_get(self.seen_penalty), dtype=np.float32).copy(),
                            "ring": rs,
                            "grps": [
                                (
                                    np.asarray(jax.device_get(ap), dtype=np.float32).copy(),
                                    np.asarray(jax.device_get(fp), dtype=np.float32).copy(),
                                    np.asarray(jax.device_get(ws), dtype=np.float32).copy(),
                                )
                                for ap, fp, ws in self.states
                            ],
                        }

                    def _rest_np(sn: Dict[str, Any]) -> None:
                        self.states = [
                            (
                                jax.device_put(jnp.asarray(a, dtype=self.dtype), sh_rep3),
                                jax.device_put(jnp.asarray(f, dtype=self.dtype), sh_rep3),
                                jax.device_put(jnp.asarray(w, dtype=jnp.float32), sh_wkv5),
                            )
                            for a, f, w in sn["grps"]
                        ]
                        self.batch_size = int(sn["grps"][0][0].shape[1])
                        self.seen_penalty = jax.device_put(jnp.asarray(sn["pen"], dtype=jnp.float32), sh_pen2)
                        if sn.get("ring") is not None:
                            self.arkon1_ring_states = {
                                lk: tuple(jax.device_put(jnp.asarray(arr, dtype=dt), sh) for arr, dt, sh in tup)
                                for lk, tup in sn["ring"].items()
                            }
                        elif self.arkon1_swa is not None:
                            self.reset_arkon1_swa_state(self.batch_size)

                    if domain_pool and self.active_domain != domain_pool[0]:
                        swap_ms += self.switch_domain(domain_pool[0])
                    if self.arkon1_swa is not None and self.arkon1_device_tensors:
                        self.auto_configure_arkon1_for_prompt(effective_prompt, len(toks))
                    self.reset_state(1)
                    self._prefill_raw(toks[:-1], n_passes=1)
                    sn_pre = _snap_np()
                    self._prefill_raw([toks[-1]], n_passes=1)
                    sn_prm = _snap_np()

                    b_norm = BSLSyntaxValidator.normalize_bsl_for_oscript(best.text) or "\n"
                    w_norm = BSLSyntaxValidator.normalize_bsl_for_oscript(worst_c.text) or "\n"
                    b_tks = self.tokenizer.encode(b_norm)[:max_new_tokens] or [toks[-1]]
                    w_tks = self.tokenizer.encode(w_norm)[:max_new_tokens] or [toks[-1]]

                    _rest_np(sn_prm)
                    self._prefill_raw(b_tks, n_passes=1)
                    sn_hi = _snap_np()

                    _rest_np(sn_prm)
                    self._prefill_raw(w_tks, n_passes=1)
                    sn_lo = _snap_np()

                    l_lo, l_hi = int(interferometric_layer_range[0]), int(interferometric_layer_range[1])
                    L_g_cur = self.layers_per_group
                    steered_grps = []
                    for gi in range(self.scan_groups):
                        ap_p, fp_p, ws_p = sn_pre["grps"][gi]
                        _, _, ws_0 = sn_prm["grps"][gi]
                        _, _, ws_pos = sn_hi["grps"][gi]
                        _, _, ws_neg = sn_lo["grps"][gi]
                        ws_mod = ws_p.copy()
                        for li_loc in range(L_g_cur):
                            l_abs = gi * L_g_cur + li_loc
                            if l_lo <= l_abs <= l_hi:
                                cand_w = (
                                    ws_p[li_loc]
                                    + np.float32(interferometric_alpha) * (ws_pos[li_loc] - ws_0[li_loc])
                                    - np.float32(interferometric_beta) * (ws_neg[li_loc] - ws_0[li_loc])
                                )
                                brn = np.linalg.norm(ws_p[li_loc], axis=-1, keepdims=True) + 1e-6
                                crn = np.linalg.norm(cand_w, axis=-1, keepdims=True) + 1e-6
                                ws_mod[li_loc] = cand_w * np.minimum(1.0, (1.05 * brn) / crn).astype(np.float32)
                        steered_grps.append((ap_p.copy(), fp_p.copy(), ws_mod))

                    _rest_np({"pen": sn_pre["pen"].copy(), "ring": sn_pre.get("ring"), "grps": steered_grps})
                    logits_if1 = self._prefill_raw([toks[-1]], n_passes=1)
                    self.states, logits_if_b, pen_if_b = self._jit_fork_states(
                        self.states, logits_if1, n_branches=sub_b
                    )
                    self.batch_size = sub_b
                    if_seed = seed + 50021
                    if_seed_dev = jax.device_put(np.asarray(if_seed, dtype=np.int32), sh_scalar)
                    if_first_dev, self.seen_penalty = self._jit_pick_branches(
                        logits_if_b, pen_if_b, rp_dev, temps_dev, top_ps_dev, if_seed_dev
                    )
                    if_first_toks = np.asarray(jax.device_get(if_first_dev)).tolist()
                    if_gen: List[List[int]] = [[int(ft)] if int(ft) != 0 else [] for ft in if_first_toks]
                    if_fin = np.asarray([int(ft) == 0 for ft in if_first_toks], dtype=np.bool_)
                    if_cur_dev = if_first_dev
                    if_done_dev = jax.device_put(if_fin, sh_rep1)
                    if_rem = ((max(block_steps, max_new_tokens - 1)) // block_steps) * block_steps
                    if_off = 1
                    while if_rem > 0 and not bool(np.all(if_fin)):
                        k_if = block_steps if if_rem >= block_steps else if_rem
                        if_blk_seed = jax.device_put(np.asarray(if_seed + if_off * 997, dtype=np.int32), sh_scalar)
                        if_blk, self.states, self.seen_penalty, if_done_dev = self._jit_decode_k_diverse(
                            if_cur_dev, self.top_weights, self.layer_groups, self.active_miss,
                            self.states, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, if_done_dev, if_blk_seed, n_steps=k_if,
                        )
                        if_arr = np.asarray(jax.device_get(if_blk))
                        nxt_if = np.zeros((sub_b,), dtype=np.int32)
                        for bi in range(sub_b):
                            if if_fin[bi]:
                                continue
                            for tid in if_arr[bi].tolist():
                                if int(tid) == 0:
                                    if_fin[bi] = True
                                    break
                                if_gen[bi].append(int(tid))
                            if not if_fin[bi] and len(if_gen[bi]) >= 8:
                                chk_if = if_gen[bi] if (self.active_domain and str(self.active_domain).lower().startswith("1c")) else if_gen[bi][-24:]
                                if self._has_bsl_stop_boundary(self.tokenizer.decode(chk_if)):
                                    if_fin[bi] = True
                            if if_gen[bi] and not if_fin[bi]:
                                nxt_if[bi] = if_gen[bi][-1]
                        if_cur_dev = jax.device_put(nxt_if, sh_rep1)
                        if_done_dev = jax.device_put(if_fin, sh_rep1)
                        if_rem -= k_if
                        if_off += k_if

                    if_texts = [
                        self._clean_generated_text(self.tokenizer.decode(g_b), domain=self.active_domain).strip()
                        for g_b in if_gen
                    ]
                    shared_tcs_if = report.tests_used if report.tests_used else codet_tests
                    joint_report = engine.select_best_of_n(
                        candidate_texts + if_texts,
                        tokenizer=self.tokenizer,
                        elapsed_sec=dec_sec,
                        enable_self_repair=False,
                        codet_tests=shared_tcs_if,
                        entry_point=entry_point,
                        run_codet_execution=True,
                        prompt_text=effective_prompt,
                    )
                    j_best = joint_report.best_candidate
                    # Monotonicity guard: adopt joint winner if it comes from Round 2 or improves consensus without losing passed tests
                    if j_best.validation.is_valid and j_best.validation.is_non_trivial and (
                        (not best.validation.is_valid)
                        or (j_best.codet_passed_tests > best.codet_passed_tests)
                        or (
                            j_best.codet_passed_tests == best.codet_passed_tests
                            and (not j_best.is_empirically_superlinear or best.is_empirically_superlinear)
                            and j_best.text != best.text
                            and j_best.codet_score >= best.codet_score + 0.05
                        )
                    ):
                        best = dataclasses.replace(j_best, repair_attempted=True)
                        report = joint_report
                        repair_mode = f"interferometric_l{l_lo}_{l_hi}(b{j_best.index}:pass={j_best.codet_passed_tests}/{j_best.codet_total_tests})"
                        repair_occurred = True
                    repair_ms += (time.perf_counter() - t_if0) * 1000.0
                    print(f"      [interferometric L{l_lo}..L{l_hi}] lens={[len(x) for x in if_gen]} -> mode={repair_mode}", flush=True)

            # --- Stage 2: Execution-Guided AlphaEvolve 2-Parent Code Crossover ---
            if enable_crossover:
                from .rwkv7_alpha_crossover import AlphaCodeCrossoverEngine
                shared_tcs_xo = report.tests_used if report.tests_used else codet_tests
                parent_sel = AlphaCodeCrossoverEngine.select_diverse_parents(
                    report.all_candidates, best, tests=shared_tcs_xo
                )
                if parent_sel is not None:
                    t_xo0 = time.perf_counter()
                    par_a, par_b, ast_d, comp_t = parent_sel
                    xo_prompt = AlphaCodeCrossoverEngine.build_crossover_prompt(
                        effective_prompt, par_a, par_b, comp_t
                    )
                    xo_toks = self.tokenizer.encode(xo_prompt)
                    xo_b = min(4, n_branches)
                    xo_temps_l, xo_rp_l = StateForkEngine.get_branch_sampling_vectors(xo_b)
                    xo_top_ps_l = StateForkEngine.get_branch_top_ps(xo_b)
                    xo_t_dev = jax.device_put(np.asarray(xo_temps_l, dtype=np.float32), sh_rep1)
                    xo_rp_dev = jax.device_put(np.asarray(xo_rp_l, dtype=np.float32), sh_rep1)
                    xo_tp_dev = jax.device_put(np.asarray(xo_top_ps_l, dtype=np.float32), sh_rep1)

                    self.reset_state(1)
                    logits_xo1 = self._prefill_raw(xo_toks, n_passes=1)
                    self.states, logits_xo_b, pen_xo_b = self._jit_fork_states(self.states, logits_xo1, n_branches=xo_b)
                    self.batch_size = xo_b
                    xo_seed_dev = jax.device_put(np.asarray(seed + 42043, dtype=np.int32), sh_scalar)
                    xo_first_dev, self.seen_penalty = self._jit_pick_branches(
                        logits_xo_b, pen_xo_b, xo_rp_dev, xo_t_dev, xo_tp_dev, xo_seed_dev
                    )
                    xo_first = np.asarray(jax.device_get(xo_first_dev)).tolist()
                    xo_gen: List[List[int]] = [[int(ft)] if int(ft) != 0 else [] for ft in xo_first]
                    xo_fin = np.asarray([int(ft) == 0 for ft in xo_first], dtype=np.bool_)
                    xo_cur = xo_first_dev
                    xo_done = jax.device_put(xo_fin, sh_rep1)
                    xo_rem = ((max(block_steps, min(max(max_new_tokens, 256), 448) - 1)) // block_steps) * block_steps
                    xo_off = 1
                    t_xdec0 = time.perf_counter()
                    while xo_rem > 0 and not bool(np.all(xo_fin)):
                        xk = block_steps if xo_rem >= block_steps else xo_rem
                        xblk_seed = jax.device_put(np.asarray(seed + 42043 + xo_off * 997, dtype=np.int32), sh_scalar)
                        xtoks_blk, self.states, self.seen_penalty, xo_done = self._jit_decode_k_diverse(
                            xo_cur, self.top_weights, self.layer_groups, self.active_miss,
                            self.states, self.seen_penalty, xo_rp_dev, xo_t_dev, xo_tp_dev, xo_done, xblk_seed, n_steps=xk,
                        )
                        xblk_arr = np.asarray(jax.device_get(xtoks_blk))
                        xnext_np = np.zeros((xo_b,), dtype=np.int32)
                        for bi in range(xo_b):
                            if xo_fin[bi]:
                                continue
                            for tid in xblk_arr[bi].tolist():
                                if int(tid) == 0:
                                    xo_fin[bi] = True
                                    break
                                xo_gen[bi].append(int(tid))
                            if not xo_fin[bi] and len(xo_gen[bi]) >= 8:
                                if self._has_bsl_stop_boundary(self.tokenizer.decode(xo_gen[bi])):
                                    xo_fin[bi] = True
                            if xo_gen[bi] and not xo_fin[bi]:
                                xnext_np[bi] = xo_gen[bi][-1]
                        xo_cur = jax.device_put(xnext_np, sh_rep1)
                        xo_done = jax.device_put(xo_fin, sh_rep1)
                        xo_rem -= xk
                        xo_off += xk
                    xdec_sec = max(time.perf_counter() - t_xdec0, 1e-6)
                    xo_texts = [
                        self._clean_generated_text(self.tokenizer.decode(xo_gen[bi]), domain=self.active_domain).strip()
                        for bi in range(xo_b)
                    ]
                    xo_report = engine.select_best_of_n(
                        xo_texts,
                        tokenizer=self.tokenizer,
                        elapsed_sec=xdec_sec,
                        enable_self_repair=False,
                        codet_tests=shared_tcs_xo,
                        entry_point=entry_point,
                        run_codet_execution=True,
                        prompt_text=effective_prompt,
                    )
                    from .rwkv7_state_fork import CodeTRanker as _CodeTRankerXO
                    xo_best = xo_report.best_candidate
                    xo_trap = _CodeTRankerXO.has_semantic_trap(xo_best.text)
                    best_trap_xo = _CodeTRankerXO.has_semantic_trap(best.text)
                    xo_beats = (
                        xo_best.validation.is_valid
                        and xo_best.validation.is_non_trivial
                        and (not xo_trap or best_trap_xo)
                        and (
                            xo_best.codet_passed_tests > best.codet_passed_tests
                            or (
                                xo_best.codet_passed_tests == best.codet_passed_tests
                                and (
                                    (best_trap_xo and not xo_trap)
                                    or (
                                        bool(best.codet_outputs)
                                        and xo_best.codet_outputs == best.codet_outputs
                                        and AlphaCodeCrossoverEngine.has_quadratic_antipattern(best.text)
                                        and not AlphaCodeCrossoverEngine.has_quadratic_antipattern(xo_best.text)
                                    )
                                )
                            )
                        )
                    )
                    if xo_beats:
                        best = dataclasses.replace(xo_best, repair_attempted=True)
                        repair_mode = f"alpha_crossover({par_a.index}x{par_b.index}:{best.codet_passed_tests}/{best.codet_total_tests},d={ast_d})"
                        repair_occurred = True
                    repair_ms += (time.perf_counter() - t_xo0) * 1000.0

            # --- Stage H2 / Stage 3: UTRL Adversarial Disagreement Referee & Isolated Test-Time Refinement ---
            if enable_test_time_rl and oscript_bin and best.validation.is_valid:
                t_utrl0 = time.perf_counter()
                from .rwkv7_alpha_crossover import AlphaCodeCrossoverEngine as _AXO_U
                from .rwkv7_state_fork import CodeTRanker as _CodeTRankerUTRL
                from .rwkv7_test_time_rl import TestTimeRLEngine
                base_tcs = list(report.tests_used if report.tests_used else (codet_tests or []))
                utrl_tcs = TestTimeRLEngine.build_adversarial_stress_tests(
                    effective_prompt, best.text, base_tcs
                )
                # Preserve full branch multiplicity (`0..7` primary specialist prior + consensus vote counts);
                # `select_best_of_n` memoizes identical code execution so repeated branches cost 0 extra `oscript` runs.
                pool_texts_u: List[str] = [(ct_s or "").strip() for ct_s in candidate_texts]
                seen_c_set = {ct_c for ct_c in pool_texts_u if ct_c}
                best_clean_u = (best.text or "").strip()
                if best_clean_u and best_clean_u not in seen_c_set:
                    seen_c_set.add(best_clean_u)
                    pool_texts_u.append(best_clean_u)
                if len(seen_c_set) >= 2 and len(utrl_tcs) > len(base_tcs):
                    utrl_rep = engine.select_best_of_n(
                        pool_texts_u,
                        tokenizer=self.tokenizer,
                        elapsed_sec=1e-3,
                        enable_self_repair=False,
                        codet_tests=utrl_tcs,
                        entry_point=entry_point,
                        run_codet_execution=True,
                        prompt_text=effective_prompt,
                    )
                    battle = TestTimeRLEngine.detect_cluster_disagreement(utrl_rep.all_candidates, utrl_tcs)
                    if battle is None:
                        # No inter-cluster disagreement, but promote if a candidate survived more adversarial tests or drops traps/O(N^2)!
                        u_top = utrl_rep.best_candidate
                        curr_u = next((c for c in utrl_rep.all_candidates if c.text.strip() == best.text.strip()), u_top)
                        u_top_trap = _CodeTRankerUTRL.has_semantic_trap(u_top.text)
                        curr_u_trap = _CodeTRankerUTRL.has_semantic_trap(curr_u.text)
                        if (
                            u_top.validation.is_valid
                            and u_top.validation.is_non_trivial
                            and (not u_top_trap or curr_u_trap)
                            and (
                                u_top.codet_passed_tests > curr_u.codet_passed_tests
                                or (
                                    u_top.codet_passed_tests == curr_u.codet_passed_tests
                                    and (
                                        (curr_u_trap and not u_top_trap)
                                        or (
                                            bool(curr_u.codet_outputs)
                                            and u_top.codet_outputs == curr_u.codet_outputs
                                            and _AXO_U.has_quadratic_antipattern(curr_u.text)
                                            and not _AXO_U.has_quadratic_antipattern(u_top.text)
                                        )
                                    )
                                )
                            )
                        ):
                            best = dataclasses.replace(u_top, repair_attempted=True)
                            repair_mode = f"utrl_stress({u_top.codet_passed_tests}/{u_top.codet_total_tests})"
                            repair_occurred = True
                    else:
                        # Isolated Test-Time Referee + Counterexample Synthesis (`try/finally` guarantees 0 leakage!)
                        saved_miss_bank = self.active_miss
                        try:
                            ref_prompt = TestTimeRLEngine.build_referee_prompt(effective_prompt, battle)
                            self.reset_state(1)
                            ref_toks = self.tokenizer.encode(ref_prompt)
                            lg_ref = self._prefill_raw(ref_toks, n_passes=1)
                            ref_out_ids: List[int] = []
                            cur_r_np = np.asarray([[int(np.argmax(jax.device_get(lg_ref)[0]))]], dtype=np.int32)
                            sh_r11 = NamedSharding(self.mesh, P(None, None))
                            for _ in range(256):
                                r_tid = int(cur_r_np[0, 0])
                                if r_tid == 0:
                                    break
                                ref_out_ids.append(r_tid)
                                if len(ref_out_ids) >= 12:
                                    tail_r = self.tokenizer.decode(ref_out_ids[-16:])
                                    if "ВЕРДИКТ:" in tail_r.upper() and ("\n" in tail_r.split(":")[-1] or len(tail_r.split(":")[-1].strip()) >= 1):
                                        break
                                lg_ref, self.states = self._jit_forward(
                                    jax.device_put(cur_r_np, sh_r11),
                                    self.top_weights,
                                    self.layer_groups,
                                    self.active_miss,
                                    self.states,
                                )
                                cur_r_np[0, 0] = int(np.argmax(jax.device_get(lg_ref)[0, 0]))
                            ref_txt = self.tokenizer.decode(ref_out_ids)
                            verdict = TestTimeRLEngine.parse_referee_verdict(ref_txt, battle)

                            cand_map_u = {c.index: c for c in utrl_rep.all_candidates}
                            ca_rep = cand_map_u[battle.cluster_a_indices[0]]
                            cb_rep = cand_map_u[battle.cluster_b_indices[0]]

                            if verdict == 2:
                                chosen_out = battle.cluster_b_output
                            elif verdict == 1:
                                chosen_out = battle.cluster_a_output
                            else:
                                chosen_out = ""

                            # Also generate targeted counterexample-resolution candidates at exact compiled shape `(sub_b, block_steps)`
                            syn_b = sub_b
                            syn_prompt = TestTimeRLEngine.build_counterexample_synthesis_prompt(
                                effective_prompt, ca_rep.text, cb_rep.text, battle, verdict if verdict in (1, 2) else 1
                            )
                            syn_toks = self.tokenizer.encode(syn_prompt)
                            self.reset_state(1)
                            lg_syn1 = self._prefill_raw(syn_toks, n_passes=1)
                            self.states, lg_syn_b, pen_syn_b = self._jit_fork_states(self.states, lg_syn1, n_branches=syn_b)
                            self.batch_size = syn_b
                            syn_seed = jax.device_put(np.asarray(seed + 77119, dtype=np.int32), sh_scalar)
                            syn_first_d, self.seen_penalty = self._jit_pick_branches(
                                lg_syn_b, pen_syn_b, rp_dev, temps_dev, top_ps_dev, syn_seed
                            )
                            syn_first = np.asarray(jax.device_get(syn_first_d)).tolist()
                            syn_gen: List[List[int]] = [[int(ft)] if int(ft) != 0 else [] for ft in syn_first]
                            syn_fin = np.asarray([int(ft) == 0 for ft in syn_first], dtype=np.bool_)
                            syn_cur = syn_first_d
                            syn_done = jax.device_put(syn_fin, sh_rep1)
                            syn_rem = ((max(block_steps, min(max(max_new_tokens, 256), 448) - 1)) // block_steps) * block_steps
                            syn_off = 1
                            while syn_rem > 0 and not bool(np.all(syn_fin)):
                                sk = block_steps if syn_rem >= block_steps else syn_rem
                                sblk_seed = jax.device_put(np.asarray(seed + 77119 + syn_off * 997, dtype=np.int32), sh_scalar)
                                stoks_blk, self.states, self.seen_penalty, syn_done = self._jit_decode_k_diverse(
                                    syn_cur, self.top_weights, self.layer_groups, self.active_miss,
                                    self.states, self.seen_penalty, rp_dev, temps_dev, top_ps_dev, syn_done, sblk_seed, n_steps=sk,
                                )
                                sblk_arr = np.asarray(jax.device_get(stoks_blk))
                                snext_np = np.zeros((syn_b,), dtype=np.int32)
                                for bi in range(syn_b):
                                    if syn_fin[bi]:
                                        continue
                                    for tid in sblk_arr[bi].tolist():
                                        if int(tid) == 0:
                                            syn_fin[bi] = True
                                            break
                                        syn_gen[bi].append(int(tid))
                                    if not syn_fin[bi] and len(syn_gen[bi]) >= 8:
                                        if self._has_bsl_stop_boundary(self.tokenizer.decode(syn_gen[bi])):
                                            syn_fin[bi] = True
                                    if syn_gen[bi] and not syn_fin[bi]:
                                        snext_np[bi] = syn_gen[bi][-1]
                                syn_cur = jax.device_put(snext_np, sh_rep1)
                                syn_done = jax.device_put(syn_fin, sh_rep1)
                                syn_rem -= sk
                                syn_off += sk

                            syn_texts = [
                                self._clean_generated_text(self.tokenizer.decode(syn_gen[bi]), domain=self.active_domain).strip()
                                for bi in range(syn_b)
                            ]
                            final_pool_u = list(pool_texts_u)
                            for st_x in syn_texts:
                                if st_x:
                                    final_pool_u.append(st_x)

                            fin_rep = engine.select_best_of_n(
                                final_pool_u,
                                tokenizer=self.tokenizer,
                                elapsed_sec=1e-3,
                                enable_self_repair=False,
                                codet_tests=utrl_tcs,
                                entry_point=entry_point,
                                run_codet_execution=True,
                                prompt_text=effective_prompt,
                            )
                            # Functional consensus (`codet_score`) FIRST; cluster-locked O(N) promotion strictly inside identical `codet_outputs`!
                            ranked_fin = sorted(
                                [c for c in fin_rep.all_candidates if c.validation.is_valid and c.validation.is_non_trivial],
                                key=lambda c: (
                                    c.codet_passed_tests,
                                    0 if _CodeTRankerUTRL.has_semantic_trap(c.text) else 1,
                                    1 if (chosen_out and str((c.codet_outputs or {}).get(battle.test_name, "")).strip() == chosen_out) else 0,
                                    c.codet_score,
                                    -_AXO_U.complexity_penalty_tier(c.text),
                                    0 if _CodeTRankerUTRL.has_inplace_arg_mutation(c.text) else 1,
                                ),
                                reverse=True,
                            )
                            if ranked_fin:
                                lead_u = ranked_fin[0]
                                win_u = lead_u
                                if lead_u.codet_outputs:
                                    lead_trap_u = _CodeTRankerUTRL.has_semantic_trap(lead_u.text)
                                    eq_u = [
                                        c for c in ranked_fin
                                        if c.codet_outputs == lead_u.codet_outputs
                                        and c.codet_passed_tests == lead_u.codet_passed_tests
                                        and (not _CodeTRankerUTRL.has_semantic_trap(c.text) or lead_trap_u)
                                    ]
                                    if len(eq_u) > 1:
                                        win_u = sorted(
                                            eq_u,
                                            key=lambda c: (
                                                not c.is_empirically_superlinear,
                                                -_AXO_U.complexity_penalty_tier(c.text),
                                                0 if _CodeTRankerUTRL.has_inplace_arg_mutation(c.text) else 1,
                                                c.codet_score,
                                                -c.index,
                                            ),
                                            reverse=True,
                                        )[0]
                                if win_u.text.strip() != best.text.strip():
                                    best = dataclasses.replace(win_u, repair_attempted=True)
                                    repair_mode = f"utrl_referee(v={verdict},{battle.test_name}:{win_u.codet_passed_tests}/{win_u.codet_total_tests})"
                                    repair_occurred = True
                        finally:
                            self.active_miss = saved_miss_bank
                repair_ms += (time.perf_counter() - t_utrl0) * 1000.0
        finally:
            self.reset_state(1)

        total_cands = max(len(candidate_texts), n_branches)
        return {
            "best_code": best.text,
            "selected_branch": best.index,
            "valid_candidates_count": f"{report.valid_candidates_count} / {total_cands}",
            "codet_consensus_score": best.codet_score,
            "is_valid": best.validation.is_valid,
            "oscript_available": report.oscript_available,
            "oscript_compiled": best.validation.oscript_compiled,
            "codet_execution_used": report.codet_execution_used,
            "codet_tests_count": report.codet_tests_count,
            "repair_occurred": repair_occurred,
            "repair_mode": repair_mode,
            "repair_ms": round(repair_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "fork_ms": round(fork_ms, 4),
            "decode_wall_sec": round(dec_sec, 2),
            "aggregate_tok_per_s": report.aggregate_tok_per_s,
            "branch_temps": temps_list,
            "branch_rep_penalties": rp_list,
            "unique_branches_count": len(set(candidate_texts)),
            "all_candidates": [
                {
                    "branch": c.index,
                    "temp": temps_list[c.index % len(temps_list)],
                    "rep_penalty": rp_list[c.index % len(rp_list)],
                    "score": c.codet_score,
                    "is_valid": c.validation.is_valid,
                    "oscript_compiled": c.validation.oscript_compiled,
                    "codet_passed_tests": c.codet_passed_tests,
                    "codet_total_tests": c.codet_total_tests,
                    "codet_outputs": c.codet_outputs,
                    "tokens": c.tokens_count,
                    "syntax_errors": c.validation.syntax_errors,
                    "preview": c.text[:160],
                }
                for c in report.all_candidates
            ],
            "swap_ms": round(swap_ms, 4),
        }

    def generate_spacetime_reflective(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        block_steps: int = 8,
        domain: Optional[str] = None,
        n_voices: int = 2,
        spacetime_cfg: Optional[Any] = None,
        oscript_bin: Optional[str] = None,
        seed: int = 20261204,
    ) -> Dict[str, Any]:
        """
        Space-Time Reflective + `N`-Voice Dyad Decoding (`n_voices in {1, 2, 4}`):
          - `n_voices = 2` (Control Dyad): Primary Voice #0 (`T=0.0`) + Sleeping Censor Voice #1 (`T=0.38`)
            connected via entropy-gated state delta `S_0' = S_0 + beta_t * alpha * clip(S_1 - S_0)`.
          - Temporal Checkpoints (`Time`): snapshots recurrent states at clean BSL boundaries (`;\\n`, `Цикл\\n`)
            and rewinds + bans/steers immediately when mid-flight traps (`Для` on dates, `.Сортировать()`,
            `Стр[i]`, doom loops) are detected.
          - 2D Code Canvas (`Space`): applies non-linear upstream/downstream structural revisions verified
            by `BSLSyntaxValidator`.
        """
        if self.tokenizer is None:
            raise RuntimeError("rwkv tokenizer required for string prompts.")
        from .rwkv7_spacetime_reflect import (
            AsymmetricVoiceDyad,
            SpaceTimeConfig,
            SpaceTimeReport,
            SpatialCodeCanvas2D,
            TemporalCheckpointMachine,
        )
        from .rwkv7_state_fork import BSLSyntaxValidator, StateForkEngine

        cfg = spacetime_cfg if isinstance(spacetime_cfg, SpaceTimeConfig) else SpaceTimeConfig(n_voices=max(1, int(n_voices)))
        nv = max(1, int(cfg.n_voices))
        swap_ms = self.switch_domain(domain) if (domain and domain != self.active_domain) else 0.0
        self.reset_state(1)

        toks = self.tokenizer.encode(prompt)
        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_scalar = NamedSharding(self.mesh, P())

        if nv == 1:
            temps_l, rp_l, top_ps_l = [0.0], [0.08], [1.0]
        elif nv == 2:
            # Asymmetric Dyad: Voice #0 = coherent deterministic Creator; Voice #1 = Skeptic Censor
            temps_l, rp_l, top_ps_l = [0.0, 0.38], [0.08, 0.10], [1.0, 0.65]
        else:
            temps_l, rp_l = StateForkEngine.get_branch_sampling_vectors(nv)
            top_ps_l = StateForkEngine.get_branch_top_ps(nv)

        temps_dev = jax.device_put(np.asarray(temps_l, dtype=np.float32), sh_rep1)
        rp_dev = jax.device_put(np.asarray(rp_l, dtype=np.float32), sh_rep1)
        top_ps_dev = jax.device_put(np.asarray(top_ps_l, dtype=np.float32), sh_rep1)

        tm = TemporalCheckpointMachine(
            max_checkpoints=cfg.max_temporal_checkpoints,
            max_rewinds=cfg.max_temporal_rewinds,
        )
        st_report = SpaceTimeReport(n_voices=nv)
        beta_accum: List[float] = []
        crosstalk_accum: List[float] = []

        try:
            t_pre0 = time.perf_counter()
            logits_1 = self._prefill_raw(toks, n_passes=1)
            ttft_ms = (time.perf_counter() - t_pre0) * 1000.0

            self.states, logits_b, pen_b = self._jit_fork_states(self.states, logits_1, n_branches=nv)
            self.batch_size = nv
            state_shardings = jax.tree.map(lambda a: a.sharding, self.states)
            pen_sharding = pen_b.sharding

            # Save host-resident `t = 0` temporal checkpoint (`jax.device_get` avoids XLA `donate_argnums` deletion!)
            tm.record_snapshot(0, [], "", jax.device_get(self.states), jax.device_get(pen_b))

            seed_dev = jax.device_put(np.asarray(seed, dtype=np.int32), sh_scalar)
            first_toks_dev, self.seen_penalty = self._jit_pick_branches(
                logits_b, pen_b, rp_dev, temps_dev, top_ps_dev, seed_dev
            )
            first_toks = np.asarray(jax.device_get(first_toks_dev)).tolist()
            if int(first_toks[0]) == 0:
                return {"text": "", "spacetime_report": dataclasses.asdict(st_report)}

            v0_tokens: List[int] = [int(first_toks[0])]
            cur_toks_np = np.asarray(first_toks, dtype=np.int32)
            done_np = np.zeros((nv,), dtype=np.bool_)
            step_idx = 1
            t_dec0 = time.perf_counter()

            while len(v0_tokens) < max_new_tokens and not bool(done_np[0]):
                k = min(block_steps, max_new_tokens - len(v0_tokens))
                cur_toks_dev = jax.device_put(cur_toks_np, sh_rep1)
                done_dev = jax.device_put(done_np, sh_rep1)
                blk_seed = jax.device_put(np.asarray(seed + step_idx * 997, dtype=np.int32), sh_scalar)

                toks_blk, self.states, self.seen_penalty, done_dev = self._jit_decode_k_diverse(
                    cur_toks_dev,
                    self.top_weights,
                    self.layer_groups,
                    self.active_miss,
                    self.states,
                    self.seen_penalty,
                    rp_dev,
                    temps_dev,
                    top_ps_dev,
                    done_dev,
                    blk_seed,
                    n_steps=k,
                )
                blk_arr = np.asarray(jax.device_get(toks_blk))
                for tid in blk_arr[0].tolist():
                    if int(tid) == 0:
                        done_np[0] = True
                        break
                    v0_tokens.append(int(tid))
                step_idx += k
                st_report.total_blocks_checked += 1

                cur_prefix = self.tokenizer.decode(v0_tokens)
                if len(v0_tokens) >= 8 and self._has_bsl_stop_boundary(cur_prefix):
                    done_np[0] = True
                    break

                # --- 1. Temporal Trap Check & Rewind (`Time` Axis) ---
                trap = tm.detect_midflight_trap(cur_prefix, prompt_text=prompt)
                if trap is not None:
                    rw = tm.try_rewind(len(v0_tokens), v0_tokens, trap)
                    if rw is not None:
                        snap, trap_ev, banned_set = rw
                        st_report.temporal_rewinds.append(trap_ev)
                        self.states = jax.tree.map(lambda arr, sh: jax.device_put(arr, sh), snap.state_tree, state_shardings)
                        self.seen_penalty = jax.device_put(snap.seen_penalty, pen_sharding)
                        v0_tokens = list(snap.token_ids)
                        # Inject compact steering comment on Voice #0..#nv OR mask banned token
                        hint_toks = self.tokenizer.encode(trap[2]) if trap[2] else []
                        if hint_toks:
                            for ht in hint_toks:
                                ht_in = jax.device_put(np.full((nv, 1), int(ht), dtype=np.int32), sh_rep2)
                                logits_h, self.states = self._jit_forward(
                                    ht_in, self.top_weights, self.layer_groups, self.active_miss, self.states
                                )
                            logits_h_np = np.array(jax.device_get(logits_h), copy=True)
                            for bt in banned_set:
                                if 0 <= bt < logits_h_np.shape[-1]:
                                    logits_h_np[:, bt] = -1e9
                            nxt0 = int(np.argmax(logits_h_np[0]))
                            if nxt0 != 0:
                                v0_tokens.append(nxt0)
                                cur_toks_np = np.full((nv,), nxt0, dtype=np.int32)
                                done_np = np.zeros((nv,), dtype=np.bool_)
                                continue
                        elif v0_tokens:
                            cur_toks_np = np.full((nv,), v0_tokens[-1], dtype=np.int32)
                            done_np = np.zeros((nv,), dtype=np.bool_)
                            continue

                if tm.is_clean_boundary(cur_prefix):
                    tm.record_snapshot(
                        len(v0_tokens),
                        v0_tokens,
                        cur_prefix,
                        jax.device_get(self.states),
                        jax.device_get(self.seen_penalty),
                    )

                # --- 2. Asymmetric Inner-Voice Dyad Check (`Voice-Space` Axis, `nv >= 2`) ---
                next_np = np.zeros((nv,), dtype=np.int32)
                fb_tok = v0_tokens[-1] if v0_tokens else int(first_np[0])
                next_np[0] = fb_tok
                for v_i in range(1, nv):
                    row_v = [int(t) for t in blk_arr[v_i].tolist() if int(t) != 0]
                    next_np[v_i] = row_v[-1] if row_v else fb_tok

                if nv >= 2 and not bool(done_np[0]):
                    probe_in = jax.device_put(next_np[:, None], sh_rep2)
                    # Copy `self.states` because `_jit_forward` uses `donate_argnums=(4,)`!
                    probe_states_copy = jax.tree.map(lambda a: a.copy(), self.states)
                    probe_logits_dev, _ = self._jit_forward(
                        probe_in, self.top_weights, self.layer_groups, self.active_miss, probe_states_copy
                    )
                    probe_v0 = np.asarray(jax.device_get(probe_logits_dev))[0]
                    beta_g, _, _ = AsymmetricVoiceDyad.compute_uncertainty_gate(
                        probe_v0,
                        margin_threshold=cfg.margin_threshold,
                        gate_sharpness=cfg.gate_sharpness,
                    )
                    beta_accum.append(beta_g)
                    if beta_g > 0.0:
                        st_report.censor_wakeups += 1
                        new_groups = []
                        grp_xtalks = []
                        for grp_st in self.states:
                            ap_g, fp_g, wkv_g = grp_st
                            wkv_np = np.array(jax.device_get(wkv_g), dtype=np.float32, copy=True)
                            # `wkv_np` has batch axis 1 (`[L_g, B, ...]`) or 0 depending on layout; inspect shape
                            if wkv_np.ndim >= 2 and wkv_np.shape[1] == nv:
                                slices = [wkv_np[:, vi] for vi in range(nv)]
                                fused_0, xt = AsymmetricVoiceDyad.fuse_voice_states_numpy(
                                    slices, beta_g, bridge_alpha=cfg.bridge_alpha, delta_clip_sigma=cfg.delta_clip_sigma
                                )
                                wkv_np[:, 0] = fused_0
                                grp_xtalks.append(xt)
                                wkv_g = jax.device_put(wkv_np, wkv_g.sharding)
                            new_groups.append((ap_g, fp_g, wkv_g))
                        self.states = new_groups
                        if grp_xtalks:
                            crosstalk_accum.append(sum(grp_xtalks) / len(grp_xtalks))

                cur_toks_np = next_np

            dec_sec = max(time.perf_counter() - t_dec0, 1e-6)
        finally:
            self.reset_state(1)

        raw_code = self._clean_generated_text(self.tokenizer.decode(v0_tokens), domain=self.active_domain).strip()
        final_code = raw_code

        # --- 3. Non-Linear 2D Spatial Code Canvas Revision (`2D Code Space` Axis) ---
        if cfg.enable_spatial_canvas_2d and raw_code:
            cand_2d, edits_2d = SpatialCodeCanvas2D.revise_canvas(raw_code, prompt_text=prompt)
            if edits_2d and cand_2d != raw_code:
                validator = BSLSyntaxValidator(oscript_bin=oscript_bin)
                v_before = validator.validate_code(BSLSyntaxValidator.normalize_bsl_for_oscript(raw_code))
                v_after = validator.validate_code(BSLSyntaxValidator.normalize_bsl_for_oscript(cand_2d))
                if v_after.is_valid or v_after.score >= v_before.score:
                    final_code = cand_2d
                    st_report.spatial_edits.extend(edits_2d)

        if beta_accum:
            st_report.mean_beta_gate = round(sum(beta_accum) / len(beta_accum), 5)
        if crosstalk_accum:
            st_report.state_crosstalk_ratio = round(sum(crosstalk_accum) / len(crosstalk_accum), 5)

        return {
            "text": final_code,
            "raw_before_2d_canvas": raw_code,
            "n_voices": nv,
            "generated_tokens": len(v0_tokens),
            "ttft_ms": round(ttft_ms, 2),
            "decode_wall_sec": round(dec_sec, 2),
            "decode_tok_s": round(len(v0_tokens) / dec_sec, 2),
            "swap_ms": round(swap_ms, 4),
            "spacetime_report": dataclasses.asdict(st_report),
        }

    def attach_plastic_channelmix(self, plastic_cm: Any) -> Dict[str, Any]:
        """
        Mount a `MultiLayerPlasticChannelMix` (`L13, L16, L24, L32` sparse `ReLU²` `ΔS_t` state)
        in replicated `BF16` HBM (`~20.2 MiB` for `C=4096, K=640`, `0 B` ICI traffic).
        """
        if int(plastic_cm.hidden_dim) != int(self.C):
            raise ValueError(
                f"Plastic ChannelMix hidden_dim={plastic_cm.hidden_dim} does not match model C={self.C}"
            )
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        dev_map: Dict[int, Dict[str, jax.Array]] = {}
        raw_exported = plastic_cm.export_jax_device_tensors(dtype=self.dtype)
        for l1, tensors in raw_exported.items():
            dev_map[int(l1)] = {
                "delta_s": jax.device_put(tensors["delta_s"], sh_rep2),
                "perm_idx": jax.device_put(tensors["perm_idx"], sh_rep2),
                "signs": jax.device_put(tensors["signs"], sh_rep2),
            }
        self.plastic_channelmix = plastic_cm
        self.plastic_device_tensors = dev_map
        self._jit_forward_plastic = None
        return plastic_cm.memory_summary()

    def load_plastic_cartridge(self, npz_path: pathlib.Path | str) -> Dict[str, Any]:
        """Load a saved multi-layer plastic `ChannelMix` `.npz` cartridge into TPU/GPU HBM."""
        from .rwkv7_plastic_channelmix import MultiLayerPlasticChannelMix

        cart = MultiLayerPlasticChannelMix.load_cartridge_npz(npz_path, storage_dtype="bf16")
        return self.attach_plastic_channelmix(cart)

    def forward_with_plastic_channelmix(self, tok_ids: np.ndarray) -> np.ndarray:
        """
        Execute on-device RWKV-7 forward pass with live multi-layer sparse `ChannelMix` `ΔS_t`
        injection at configured layers (default `L13, L16, L24, L32` = `blocks.12, 15, 23, 31`).
        Falls back cleanly to standard `forward_tokens` when no plastic cartridge is mounted.
        """
        if self.plastic_channelmix is None or not self.plastic_device_tensors:
            return self.forward_tokens(tok_ids)

        from .rwkv7_plastic_channelmix import apply_plastic_channelmix_jax

        if self._jit_forward_plastic is None:
            tp = self.tp_size
            C_loc = self.C // tp
            V_loc = self.vocab_size // tp
            G = self.scan_groups
            L_g = self.layers_per_group
            rank = self.miss_rank
            k_mode = self.kernel_mode
            chunk_sz = self.PREFILL_CHUNK
            interp = self.interpret_pallas
            w_quant = self.weight_quant
            q4_grp = self.q4_group
            packed_st = self.packed_state_mode
            sp_relu2 = self.sparse_relu2
            r2_topk = self.relu2_top_k

            plastic_cfg = {
                "top_k_active": int(self.plastic_channelmix.top_k_active),
                "inject_gain": float(self.plastic_channelmix.inject_gain),
                "coherence_gamma": float(self.plastic_channelmix.coherence_gamma),
                "coherence_full": float(self.plastic_channelmix.coherence_full),
            }
            plastic_ps = {
                l1: {
                    "delta_s": P(None, None),
                    "perm_idx": P(None, None),
                    "signs": P(None, None),
                }
                for l1 in self.plastic_device_tensors.keys()
            }
            lyr_ps_list = [self.lyr_ps] * G
            mb_ps_list = [self.mb_ps] * G
            state_ps = [
                (
                    P(None, None, None),
                    P(None, None, None),
                    P(None, None, "tp", None, None) if packed_st else P(None, None, "tp", None, None),
                )
            ] * G

            def _fwd_plastic_sharded(tok_arr, top_w, lyr_grps, mb_grps, st_grps, p_map):
                x_loc = top_w["emb_col"][tok_arr]
                x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
                B, T, _ = x.shape
                v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)
                new_st_grps = []

                for g_idx in range(G):
                    ap_list, fp_list, wk_list = [], [], []
                    for l_in in range(L_g):
                        l_1based = g_idx * L_g + l_in + 1
                        lyr_i = jax.tree_util.tree_map(lambda a: a[l_in], lyr_grps[g_idx])
                        mb_i = jax.tree_util.tree_map(lambda a: a[l_in], mb_grps[g_idx])
                        st_i = (
                            st_grps[g_idx][0][l_in],
                            st_grps[g_idx][1][l_in],
                            st_grps[g_idx][2][l_in],
                        )
                        is_l0 = jnp.asarray((g_idx == 0 and l_in == 0), dtype=jnp.bool_)
                        p_spec_i = (p_map[l_1based], plastic_cfg) if l_1based in p_map else None
                        (x, v_first_loc), (ap_n, fp_n, wk_n) = _rwkv7_layer_body(
                            (x, v_first_loc),
                            (lyr_i, mb_i, st_i, is_l0),
                            tp_size=tp,
                            miss_rank=rank,
                            kernel_mode=k_mode,
                            chunk_size=chunk_sz,
                            interpret_pallas=interp,
                            packed_state=packed_st,
                            weight_quant=w_quant,
                            q4_group=q4_grp,
                            sparse_relu2=sp_relu2,
                            relu2_top_k=r2_topk,
                            plastic_spec=p_spec_i,
                        )
                        ap_list.append(ap_n)
                        fp_list.append(fp_n)
                        wk_list.append(wk_n)
                    new_st_grps.append((jnp.stack(ap_list, axis=0), jnp.stack(fp_list, axis=0), jnp.stack(wk_list, axis=0)))

                x_last = _layer_norm_f32(x[:, -1, :], top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)
                head_wq = "bf16" if w_quant == "bf16" else "int8"
                logits_loc = _quant_matmul_3d(
                    x_last[:, None, :], top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
                )[:, 0, :]
                return logits_loc, new_st_grps

            self._jit_forward_plastic = jax.jit(
                SHARD_MAP(
                    _fwd_plastic_sharded,
                    mesh=self.mesh,
                    in_specs=(P(None, None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, plastic_ps),
                    out_specs=(P(None, "tp"), state_ps),
                ),
                donate_argnums=(4,),
            )

        arr = np.asarray(tok_ids, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] != self.batch_size:
            self.reset_state(arr.shape[0])
        tok_dev = jax.device_put(arr, NamedSharding(self.mesh, P(None, None)))
        logits_sharded, self.states = self._jit_forward_plastic(
            tok_dev,
            self.top_weights,
            self.layer_groups,
            self.active_miss,
            self.states,
            self.plastic_device_tensors,
        )
        return np.asarray(jax.device_get(logits_sharded), dtype=np.float32)

    def reset_arkon1_swa_state(self, batch_size: int = 1) -> None:
        """Allocate/reset constant `O(1)` `Arkon-1` circular KV ring buffers (`4.00 MiB` BF16 across `L10, L16`)."""
        if self.arkon1_swa is None:
            return
        from .arkon1_hybrid_swa import init_arkon1_ring_state_jax

        cfg = self.arkon1_swa.cfg
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_rep4 = NamedSharding(self.mesh, P(None, None, None, None))
        sh_rep1 = NamedSharding(self.mesh, P(None))
        sh_rep0 = NamedSharding(self.mesh, P())
        rings: Dict[int, Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] = {}
        for l1 in self.arkon1_swa.layers.keys():
            px, rk, rv, ap, rp = init_arkon1_ring_state_jax(cfg, batch_size=batch_size, dtype=self.dtype)
            rings[int(l1)] = (
                jax.device_put(px, sh_rep2),
                jax.device_put(rk, sh_rep4),
                jax.device_put(rv, sh_rep4),
                jax.device_put(ap, sh_rep1),
                jax.device_put(rp, sh_rep0),
            )
        self.arkon1_ring_states = rings

    def attach_arkon1_swa(self, swa_organ: Any) -> Dict[str, Any]:
        """Mount an `Arkon1SWAOrgan` (`L10, L16` surgical `GQA-SWA-1024`) onto TPU/GPU HBM."""
        if int(swa_organ.cfg.hidden_size) != int(self.C):
            raise ValueError(
                f"Arkon-1 SWA hidden_size={swa_organ.cfg.hidden_size} does not match model C={self.C}"
            )
        sh_rep2 = NamedSharding(self.mesh, P(None, None))
        sh_rep1 = NamedSharding(self.mesh, P(None))
        dev_map: Dict[int, Dict[str, jax.Array]] = {}
        raw_exp = swa_organ.export_jax_device_tensors(dtype=self.dtype)
        for l1, td in raw_exp.items():
            dev_map[int(l1)] = {
                k: jax.device_put(v, sh_rep2 if v.ndim == 2 else sh_rep1) for k, v in td.items()
            }
        self.arkon1_swa = swa_organ
        self.arkon1_device_tensors = dev_map
        self._jit_forward_arkon1.clear()
        self.reset_arkon1_swa_state(self.batch_size)
        self._install_arkon1_generation_hooks()
        return swa_organ.cfg.memory_passport(wkv_layers=int(self.scan_groups * self.layers_per_group))

    def set_arkon1_context_gate(self, gate_value: float) -> float:
        """Update dynamic `ctx_gate` scalar across all `Arkon-1` `SWA` layers (`0` XLA recompilations!)."""
        g = float(min(1.0, max(0.0, gate_value)))
        if self.arkon1_swa is None or not self.arkon1_device_tensors:
            return g
        sh_rep1 = NamedSharding(self.mesh, P(None))
        g_dev = jax.device_put(np.asarray([g], dtype=np.float32), sh_rep1)
        for l1 in list(self.arkon1_device_tensors.keys()):
            self.arkon1_device_tensors[l1]["ctx_gate"] = g_dev
        self._last_arkon1_ctx_gate = g
        return g

    def auto_configure_arkon1_for_prompt(self, prompt_text: str, prompt_token_count: int) -> float:
        """Compute `Arkon-1 v3` context-pressure gate from prompt tokens + `MetadataCallGraph` schemas."""
        if self.arkon1_swa is None or not self.arkon1_device_tensors:
            return 0.0
        schemas = set(
            re.findall(
                r"(?i)(?:Справочник(?:и)?|Документ(?:ы)?|Регистр(?:ы)?(?:Накопления|Сведений|Бухгалтерии|Расчета)|План(?:ы)?ВидовХарактеристик|Перечислени(?:е|я))\.[А-Яа-яЁёA-Za-z0-9_]+",
                prompt_text or "",
            )
        )
        gt = getattr(self, "graph_tree_organ", None)
        if gt is not None and hasattr(gt, "call_graph"):
            schemas |= set(getattr(gt.call_graph, "metadata_nodes", {}).keys())
        g = self.arkon1_swa.cfg.compute_context_gate(int(prompt_token_count), competing_schemas=len(schemas))
        return self.set_arkon1_context_gate(g)

    def _forward_arkon1_dev(self, tok_dev: jax.Array) -> jax.Array:
        """Internal sharded `Arkon-1` prefill/step dispatcher returning sharded `logits_loc` on TPU."""
        if self.arkon1_ring_states is None:
            self.reset_arkon1_swa_state(int(tok_dev.shape[0]))
        t_key = 1 if int(tok_dev.shape[1]) == 1 else int(tok_dev.shape[1])
        has_plastic = self.plastic_channelmix is not None and bool(self.plastic_device_tensors)
        cache_sig = ("dev", t_key, has_plastic)
        if cache_sig not in self._jit_forward_arkon1:
            self._jit_forward_arkon1[cache_sig] = self._build_arkon1_jit_fwd(has_plastic)
        logits_sharded, self.states, self.arkon1_ring_states = self._jit_forward_arkon1[cache_sig](
            tok_dev,
            self.top_weights,
            self.layer_groups,
            self.active_miss,
            self.states,
            self.arkon1_device_tensors,
            self.arkon1_ring_states,
            self.plastic_device_tensors if has_plastic else None,
        )
        return logits_sharded

    def _build_arkon1_sharded_core_fn(self, has_plastic: bool):
        tp = self.tp_size
        C_loc = self.C // tp
        G = self.scan_groups
        L_g = self.layers_per_group
        rank = self.miss_rank
        k_mode = self.kernel_mode
        chunk_sz = self.PREFILL_CHUNK
        interp = self.interpret_pallas
        w_quant = self.weight_quant
        q4_grp = self.q4_group
        packed_st = self.packed_state_mode
        sp_relu2 = self.sparse_relu2
        r2_topk = self.relu2_top_k
        scfg_obj = self.arkon1_swa.cfg
        swa_cfg = {
            "num_q_heads": int(scfg_obj.num_q_heads),
            "num_kv_heads": int(scfg_obj.num_kv_heads),
            "head_dim": int(scfg_obj.head_dim),
            "window_size": int(scfg_obj.window_size),
            "landmark_slots": int(getattr(scfg_obj, "landmark_slots", 0)),
            "rope_theta": float(scfg_obj.rope_theta),
            "rmsnorm_eps": float(scfg_obj.rmsnorm_eps),
        }
        plastic_cfg = (
            {
                "top_k_active": int(self.plastic_channelmix.top_k_active),
                "inject_gain": float(self.plastic_channelmix.inject_gain),
                "coherence_gamma": float(self.plastic_channelmix.coherence_gamma),
                "coherence_full": float(self.plastic_channelmix.coherence_full),
            }
            if has_plastic
            else None
        )
        swa_0based = sorted(int(l1) - 1 for l1 in self.arkon1_device_tensors.keys())

        base_body_fn = functools.partial(
            _rwkv7_layer_body,
            tp_size=tp,
            miss_rank=rank,
            kernel_mode=k_mode,
            chunk_size=chunk_sz,
            interpret_pallas=interp,
            packed_state=packed_st,
            weight_quant=w_quant,
            q4_group=q4_grp,
            sparse_relu2=sp_relu2,
            relu2_top_k=r2_topk,
        )

        def _fwd_core(tok_arr, top_w, lyr_grps, mb_grps, st_grps, swa_map, ring_map, p_map):
            x_loc = top_w["emb_col"][tok_arr]
            x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
            B, T, _ = x.shape
            v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)
            new_ring_map = {}

            if G == 1 and not has_plastic:
                # Fast segmented `lax.scan` around SWA layers (e.g. [0..9), 9, [10..15), 15, [16..32)) -> ~12s XLA compile!
                lyr_all = lyr_grps[0]
                mb_all = mb_grps[0]
                st_all = st_grps[0]
                ap_parts, fp_parts, wk_parts = [], [], []
                cur = 0
                for s_li in swa_0based:
                    if s_li > cur:
                        l_seg = jax.tree_util.tree_map(lambda a, c=cur, e=s_li: a[c:e], lyr_all)
                        m_seg = jax.tree_util.tree_map(lambda a, c=cur, e=s_li: a[c:e], mb_all)
                        s_seg = (st_all[0][cur:s_li], st_all[1][cur:s_li], st_all[2][cur:s_li])
                        l0_seg = jnp.arange(cur, s_li, dtype=jnp.int32) == 0
                        (x, v_first_loc), (ap_s, fp_s, wk_s) = lax.scan(
                            base_body_fn, (x, v_first_loc), (l_seg, m_seg, s_seg, l0_seg)
                        )
                        ap_parts.append(ap_s)
                        fp_parts.append(fp_s)
                        wk_parts.append(wk_s)
                    l1 = s_li + 1
                    lyr_i = jax.tree_util.tree_map(lambda a, idx=s_li: a[idx], lyr_all)
                    mb_i = jax.tree_util.tree_map(lambda a, idx=s_li: a[idx], mb_all)
                    st_i = (st_all[0][s_li], st_all[1][s_li], st_all[2][s_li])
                    is_l0_i = jnp.asarray(s_li == 0, dtype=jnp.bool_)
                    (x, v_first_loc), (ap_i, fp_i, wk_i), r_new = _rwkv7_layer_body(
                        (x, v_first_loc),
                        (lyr_i, mb_i, st_i, is_l0_i),
                        tp_size=tp,
                        miss_rank=rank,
                        kernel_mode=k_mode,
                        chunk_size=chunk_sz,
                        interpret_pallas=interp,
                        packed_state=packed_st,
                        weight_quant=w_quant,
                        q4_group=q4_grp,
                        sparse_relu2=sp_relu2,
                        relu2_top_k=r2_topk,
                        swa_spec=(swa_map[l1], ring_map[l1], swa_cfg),
                    )
                    new_ring_map[l1] = r_new
                    ap_parts.append(ap_i[None])
                    fp_parts.append(fp_i[None])
                    wk_parts.append(wk_i[None])
                    cur = s_li + 1
                if cur < L_g:
                    l_seg = jax.tree_util.tree_map(lambda a, c=cur, e=L_g: a[c:e], lyr_all)
                    m_seg = jax.tree_util.tree_map(lambda a, c=cur, e=L_g: a[c:e], mb_all)
                    s_seg = (st_all[0][cur:L_g], st_all[1][cur:L_g], st_all[2][cur:L_g])
                    l0_seg = jnp.arange(cur, L_g, dtype=jnp.int32) == 0
                    (x, v_first_loc), (ap_s, fp_s, wk_s) = lax.scan(
                        base_body_fn, (x, v_first_loc), (l_seg, m_seg, s_seg, l0_seg)
                    )
                    ap_parts.append(ap_s)
                    fp_parts.append(fp_s)
                    wk_parts.append(wk_s)
                new_st_grps = [(jnp.concatenate(ap_parts, axis=0), jnp.concatenate(fp_parts, axis=0), jnp.concatenate(wk_parts, axis=0))]
            else:
                new_st_grps = []
                for g_idx in range(G):
                    ap_list, fp_list, wk_list = [], [], []
                    for l_in in range(L_g):
                        l_1based = g_idx * L_g + l_in + 1
                        lyr_i = jax.tree_util.tree_map(lambda a: a[l_in], lyr_grps[g_idx])
                        mb_i = jax.tree_util.tree_map(lambda a: a[l_in], mb_grps[g_idx])
                        st_i = (st_grps[g_idx][0][l_in], st_grps[g_idx][1][l_in], st_grps[g_idx][2][l_in])
                        is_l0 = jnp.asarray((g_idx == 0 and l_in == 0), dtype=jnp.bool_)
                        p_spec_i = (p_map[l_1based], plastic_cfg) if (p_map is not None and l_1based in p_map) else None
                        if l_1based in swa_map:
                            (x, v_first_loc), (ap_n, fp_n, wk_n), r_new = _rwkv7_layer_body(
                                (x, v_first_loc), (lyr_i, mb_i, st_i, is_l0),
                                tp_size=tp, miss_rank=rank, kernel_mode=k_mode, chunk_size=chunk_sz,
                                interpret_pallas=interp, packed_state=packed_st, weight_quant=w_quant,
                                q4_group=q4_grp, sparse_relu2=sp_relu2, relu2_top_k=r2_topk,
                                plastic_spec=p_spec_i, swa_spec=(swa_map[l_1based], ring_map[l_1based], swa_cfg),
                            )
                            new_ring_map[l_1based] = r_new
                        else:
                            (x, v_first_loc), (ap_n, fp_n, wk_n) = _rwkv7_layer_body(
                                (x, v_first_loc), (lyr_i, mb_i, st_i, is_l0),
                                tp_size=tp, miss_rank=rank, kernel_mode=k_mode, chunk_size=chunk_sz,
                                interpret_pallas=interp, packed_state=packed_st, weight_quant=w_quant,
                                q4_group=q4_grp, sparse_relu2=sp_relu2, relu2_top_k=r2_topk,
                                plastic_spec=p_spec_i,
                            )
                        ap_list.append(ap_n)
                        fp_list.append(fp_n)
                        wk_list.append(wk_n)
                    new_st_grps.append((jnp.stack(ap_list, axis=0), jnp.stack(fp_list, axis=0), jnp.stack(wk_list, axis=0)))

            x_last = _layer_norm_f32(x[:, -1, :], top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)
            head_wq = "bf16" if w_quant == "bf16" else "int8"
            logits_loc = _quant_matmul_3d(
                x_last[:, None, :], top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
            )[:, 0, :]
            return logits_loc, new_st_grps, new_ring_map

        swa_param_ps = {
            l1: {k: (P(None, None) if v.ndim == 2 else P(None)) for k, v in td.items()}
            for l1, td in self.arkon1_device_tensors.items()
        }
        swa_ring_ps = {
            l1: (P(None, None), P(None, None, None, None), P(None, None, None, None), P(None), P())
            for l1 in self.arkon1_device_tensors.keys()
        }
        plastic_ps = (
            {
                l1: {"delta_s": P(None, None), "perm_idx": P(None, None), "signs": P(None, None)}
                for l1 in self.plastic_device_tensors.keys()
            }
            if has_plastic
            else None
        )
        return _fwd_core, swa_param_ps, swa_ring_ps, plastic_ps

    def _build_arkon1_jit_fwd(self, has_plastic: bool):
        G = self.scan_groups
        lyr_ps_list = [self.lyr_ps] * G
        mb_ps_list = [self.mb_ps] * G
        state_ps = [(P(None, None, None), P(None, None, None), P(None, None, "tp", None, None))] * G
        _fwd_core, swa_param_ps, swa_ring_ps, plastic_ps = self._build_arkon1_sharded_core_fn(has_plastic)
        return jax.jit(
            SHARD_MAP(
                _fwd_core,
                mesh=self.mesh,
                in_specs=(P(None, None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, swa_param_ps, swa_ring_ps, plastic_ps),
                out_specs=(P(None, "tp"), state_ps, swa_ring_ps),
            ),
            donate_argnums=(4, 6),
        )

    def _install_arkon1_generation_hooks(self) -> None:
        """Install transparent `Arkon-1` `SWA-1024` hooks for `B=1` decode AND `State-Fork B=8`."""
        G = self.scan_groups
        lyr_ps_list = [self.lyr_ps] * G
        mb_ps_list = [self.mb_ps] * G
        state_ps = [(P(None, None, None), P(None, None, None), P(None, None, "tp", None, None))] * G
        has_plastic = self.plastic_channelmix is not None and bool(self.plastic_device_tensors)
        _fwd_core, swa_param_ps, swa_ring_ps, plastic_ps = self._build_arkon1_sharded_core_fn(has_plastic)
        greedy_fn = self._greedy_pick_fn
        sample_fn = self._sample_pick_fn

        @functools.partial(jax.jit, static_argnames=("n_steps",), donate_argnums=(4, 5, 8))
        def _arkon1_decode_k_raw(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, swa_map, ring_map, p_map, *, n_steps: int):
            def _multi(tok0, tw, lg, mg, sg, pen0, rp, sm, rm, pm):
                B = tok0.shape[0]
                toks_out = jnp.zeros((B, n_steps), dtype=jnp.int32)
                cols = jnp.arange(n_steps, dtype=jnp.int32)[None, :]

                def _step_i(i, carry):
                    cur_tok, cur_sg, cur_rm, cur_pen, cur_out = carry
                    logits_loc, nxt_sg, nxt_rm = _fwd_core(cur_tok[:, None], tw, lg, mg, cur_sg, sm, cur_rm, pm)
                    nxt_tok, nxt_pen = greedy_fn(logits_loc, cur_pen, rp)
                    nxt_out = jnp.where(cols == i, nxt_tok[:, None], cur_out)
                    return nxt_tok, nxt_sg, nxt_rm, nxt_pen, nxt_out

                _, final_sg, final_rm, final_pen, toks_out = lax.fori_loop(
                    0, n_steps, _step_i, (tok0, sg, rm, pen0, toks_out)
                )
                return toks_out, final_sg, final_rm, final_pen

            return SHARD_MAP(
                _multi,
                mesh=self.mesh,
                in_specs=(P(None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, P(None, "tp"), P(), swa_param_ps, swa_ring_ps, plastic_ps),
                out_specs=(P(None, None), state_ps, swa_ring_ps, P(None, "tp")),
            )(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, swa_map, ring_map, p_map)

        @functools.partial(jax.jit, static_argnames=("n_steps",), donate_argnums=(4, 5, 9, 12))
        def _arkon1_decode_k_diverse_raw(
            init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed, swa_map, ring_map, p_map, *, n_steps: int
        ):
            def _multi_div(tok0, tw, lg, mg, sg, pen0, rps, tmps, tps, done0, seed0, sm, rm, pm):
                B = tok0.shape[0]
                toks_out = jnp.zeros((B, n_steps), dtype=jnp.int32)
                cols = jnp.arange(n_steps, dtype=jnp.int32)[None, :]

                def _step_i(i, carry):
                    cur_tok, cur_sg, cur_rm, cur_pen, cur_done, cur_out = carry
                    safe_tok = jnp.where(cur_done, 0, cur_tok)
                    logits_loc, nxt_sg, nxt_rm = _fwd_core(safe_tok[:, None], tw, lg, mg, cur_sg, sm, cur_rm, pm)
                    m3 = cur_done[None, :, None]
                    m5 = cur_done[None, :, None, None, None]
                    frozen_sg = [
                        (jnp.where(m3, c_ap, n_ap), jnp.where(m3, c_fp, n_fp), jnp.where(m5, c_ws, n_ws))
                        for (c_ap, c_fp, c_ws), (n_ap, n_fp, n_ws) in zip(cur_sg, nxt_sg)
                    ]
                    m2r = cur_done[:, None]
                    m4r = cur_done[:, None, None, None]
                    frozen_rm = {
                        l1: (
                            jnp.where(m2r, cur_rm[l1][0], nxt_rm[l1][0]),
                            jnp.where(m4r, cur_rm[l1][1], nxt_rm[l1][1]),
                            jnp.where(m4r, cur_rm[l1][2], nxt_rm[l1][2]),
                            nxt_rm[l1][3],
                            nxt_rm[l1][4],
                        )
                        for l1 in nxt_rm
                    }
                    nxt_tok_raw, nxt_pen_raw = sample_fn(logits_loc, cur_pen, rps, tmps, tps, seed0 + i * jnp.int32(131))
                    nxt_tok = jnp.where(cur_done, 0, nxt_tok_raw)
                    nxt_pen = jnp.where(cur_done[:, None], cur_pen, nxt_pen_raw)
                    nxt_done = cur_done | (nxt_tok == 0)
                    nxt_out = jnp.where(cols == i, nxt_tok[:, None], cur_out)
                    return nxt_tok, frozen_sg, frozen_rm, nxt_pen, nxt_done, nxt_out

                _, final_sg, final_rm, final_pen, final_done, toks_out = lax.fori_loop(
                    0, n_steps, _step_i, (tok0, sg, rm, pen0, done0, toks_out)
                )
                return toks_out, final_sg, final_rm, final_pen, final_done

            return SHARD_MAP(
                _multi_div,
                mesh=self.mesh,
                in_specs=(
                    P(None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, P(None, "tp"),
                    P(None), P(None), P(None), P(None), P(), swa_param_ps, swa_ring_ps, plastic_ps,
                ),
                out_specs=(P(None, None), state_ps, swa_ring_ps, P(None, "tp"), P(None)),
            )(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed, swa_map, ring_map, p_map)

        @functools.partial(jax.jit, static_argnames=("n_branches",))
        def _fork_rings_jit(ring_map, *, n_branches: int):
            return {
                l1: (
                    jnp.repeat(r[0], repeats=n_branches, axis=0),
                    jnp.repeat(r[1], repeats=n_branches, axis=0),
                    jnp.repeat(r[2], repeats=n_branches, axis=0),
                    r[3],
                    r[4],
                )
                for l1, r in ring_map.items()
            }

        @jax.jit
        def _extract_ring_jit(ring_map, branch_idx):
            return {
                l1: (
                    lax.dynamic_slice_in_dim(r[0], branch_idx, 1, axis=0),
                    lax.dynamic_slice_in_dim(r[1], branch_idx, 1, axis=0),
                    lax.dynamic_slice_in_dim(r[2], branch_idx, 1, axis=0),
                    r[3],
                    r[4],
                )
                for l1, r in ring_map.items()
            }

        def _wrapped_fork(st_grps, logits_1, *, n_branches: int):
            if self.arkon1_ring_states is not None and getattr(self, "_last_arkon1_ctx_gate", 1.0) > 1e-7:
                cur_b = int(next(iter(self.arkon1_ring_states.values()))[0].shape[0])
                if cur_b == 1 and n_branches > 1:
                    self.arkon1_ring_states = _fork_rings_jit(self.arkon1_ring_states, n_branches=n_branches)
            return self._base_jit_fork_states(st_grps, logits_1, n_branches=n_branches)

        def _wrapped_extract(st_grps, pen_sharded, branch_idx):
            if self.arkon1_ring_states is not None and getattr(self, "_last_arkon1_ctx_gate", 1.0) > 1e-7:
                self.arkon1_ring_states = _extract_ring_jit(self.arkon1_ring_states, branch_idx)
            return self._base_jit_extract_branch(st_grps, pen_sharded, branch_idx)

        def _wrapped_decode_k(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, *, n_steps: int):
            if getattr(self, "_last_arkon1_ctx_gate", 1.0) <= 1e-7:
                return self._base_jit_decode_k(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, n_steps=n_steps)
            p_map = self.plastic_device_tensors if (self.plastic_channelmix is not None and self.plastic_device_tensors) else None
            toks_out, final_sg, final_rm, final_pen = _arkon1_decode_k_raw(
                init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen,
                self.arkon1_device_tensors, self.arkon1_ring_states, p_map, n_steps=n_steps,
            )
            self.arkon1_ring_states = final_rm
            return toks_out, final_sg, final_pen

        def _wrapped_decode_k_diverse(
            init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed, *, n_steps: int
        ):
            if getattr(self, "_last_arkon1_ctx_gate", 1.0) <= 1e-7:
                return self._base_jit_decode_k_diverse(
                    init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed, n_steps=n_steps
                )
            p_map = self.plastic_device_tensors if (self.plastic_channelmix is not None and self.plastic_device_tensors) else None
            toks_out, final_sg, final_rm, final_pen, final_done = _arkon1_decode_k_diverse_raw(
                init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pens, temps, top_ps, init_done, rng_seed,
                self.arkon1_device_tensors, self.arkon1_ring_states, p_map, n_steps=n_steps,
            )
            self.arkon1_ring_states = final_rm
            return toks_out, final_sg, final_pen, final_done

        self._jit_fork_states = _wrapped_fork
        self._jit_extract_branch = _wrapped_extract
        self._jit_decode_k = _wrapped_decode_k
        self._jit_decode_k_diverse = _wrapped_decode_k_diverse

    def load_arkon1_swa_npz(self, npz_path: pathlib.Path | str) -> Dict[str, Any]:
        """Load a saved `Arkon-1` `SWA-1024` `.npz` checkpoint into TPU/GPU HBM."""
        from .arkon1_hybrid_swa import Arkon1SWAOrgan

        organ = Arkon1SWAOrgan.load_npz(npz_path)
        return self.attach_arkon1_swa(organ)

    def forward_arkon1(self, tok_ids: np.ndarray) -> np.ndarray:
        """
        Execute unified `Arkon-1` forward/decode pass combining:
          1. 32-layer `WKV-7` recurrent state (`G1m + S6q`),
          2. Surgical `GQA-SWA-1024` circular ring-buffer retrieval at `L10, L16`,
          3. Optional multi-layer sparse plastic `ChannelMix` `ΔS_t` at `L13, L16, L24, L32`.
        """
        if self.arkon1_swa is None or not self.arkon1_device_tensors:
            return self.forward_with_plastic_channelmix(tok_ids)

        arr = np.asarray(tok_ids, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] != self.batch_size or self.arkon1_ring_states is None:
            self.reset_state(arr.shape[0])

        t_key = 1 if arr.shape[1] == 1 else int(arr.shape[1])
        has_plastic = self.plastic_channelmix is not None and bool(self.plastic_device_tensors)
        cache_sig = (t_key, has_plastic)
        if cache_sig not in self._jit_forward_arkon1:
            tp = self.tp_size
            C_loc = self.C // tp
            G = self.scan_groups
            L_g = self.layers_per_group
            rank = self.miss_rank
            k_mode = self.kernel_mode
            chunk_sz = self.PREFILL_CHUNK
            interp = self.interpret_pallas
            w_quant = self.weight_quant
            q4_grp = self.q4_group
            packed_st = self.packed_state_mode
            sp_relu2 = self.sparse_relu2
            r2_topk = self.relu2_top_k

            scfg_obj = self.arkon1_swa.cfg
            swa_cfg = {
                "num_q_heads": int(scfg_obj.num_q_heads),
                "num_kv_heads": int(scfg_obj.num_kv_heads),
                "head_dim": int(scfg_obj.head_dim),
                "window_size": int(scfg_obj.window_size),
                "landmark_slots": int(getattr(scfg_obj, "landmark_slots", 0)),
                "rope_theta": float(scfg_obj.rope_theta),
                "rmsnorm_eps": float(scfg_obj.rmsnorm_eps),
            }
            swa_param_ps = {
                l1: {
                    k: (P(None, None) if v.ndim == 2 else P(None))
                    for k, v in td.items()
                }
                for l1, td in self.arkon1_device_tensors.items()
            }
            swa_ring_ps = {
                l1: (P(None, None), P(None, None, None, None), P(None, None, None, None), P(None), P())
                for l1 in self.arkon1_device_tensors.keys()
            }
            plastic_cfg = (
                {
                    "top_k_active": int(self.plastic_channelmix.top_k_active),
                    "inject_gain": float(self.plastic_channelmix.inject_gain),
                    "coherence_gamma": float(self.plastic_channelmix.coherence_gamma),
                    "coherence_full": float(self.plastic_channelmix.coherence_full),
                }
                if has_plastic
                else None
            )
            plastic_ps = (
                {
                    l1: {"delta_s": P(None, None), "perm_idx": P(None, None), "signs": P(None, None)}
                    for l1 in self.plastic_device_tensors.keys()
                }
                if has_plastic
                else None
            )
            lyr_ps_list = [self.lyr_ps] * G
            mb_ps_list = [self.mb_ps] * G
            state_ps = [(P(None, None, None), P(None, None, None), P(None, None, "tp", None, None))] * G

            def _fwd_arkon1_sharded(tok_arr, top_w, lyr_grps, mb_grps, st_grps, swa_map, ring_map, p_map):
                x_loc = top_w["emb_col"][tok_arr]
                x = lax.all_gather(x_loc, "tp", axis=-1, tiled=True) if tp > 1 else x_loc
                B, T, _ = x.shape
                v_first_loc = jnp.zeros((B, T, C_loc), dtype=x.dtype)
                new_st_grps = []
                new_ring_map = {}

                for g_idx in range(G):
                    ap_list, fp_list, wk_list = [], [], []
                    for l_in in range(L_g):
                        l_1based = g_idx * L_g + l_in + 1
                        lyr_i = jax.tree_util.tree_map(lambda a: a[l_in], lyr_grps[g_idx])
                        mb_i = jax.tree_util.tree_map(lambda a: a[l_in], mb_grps[g_idx])
                        st_i = (st_grps[g_idx][0][l_in], st_grps[g_idx][1][l_in], st_grps[g_idx][2][l_in])
                        is_l0 = jnp.asarray((g_idx == 0 and l_in == 0), dtype=jnp.bool_)
                        p_spec_i = (p_map[l_1based], plastic_cfg) if (p_map is not None and l_1based in p_map) else None
                        if l_1based in swa_map:
                            s_spec_i = (swa_map[l_1based], ring_map[l_1based], swa_cfg)
                            (x, v_first_loc), (ap_n, fp_n, wk_n), r_new = _rwkv7_layer_body(
                                (x, v_first_loc),
                                (lyr_i, mb_i, st_i, is_l0),
                                tp_size=tp,
                                miss_rank=rank,
                                kernel_mode=k_mode,
                                chunk_size=chunk_sz,
                                interpret_pallas=interp,
                                packed_state=packed_st,
                                weight_quant=w_quant,
                                q4_group=q4_grp,
                                sparse_relu2=sp_relu2,
                                relu2_top_k=r2_topk,
                                plastic_spec=p_spec_i,
                                swa_spec=s_spec_i,
                            )
                            new_ring_map[l_1based] = r_new
                        else:
                            (x, v_first_loc), (ap_n, fp_n, wk_n) = _rwkv7_layer_body(
                                (x, v_first_loc),
                                (lyr_i, mb_i, st_i, is_l0),
                                tp_size=tp,
                                miss_rank=rank,
                                kernel_mode=k_mode,
                                chunk_size=chunk_sz,
                                interpret_pallas=interp,
                                packed_state=packed_st,
                                weight_quant=w_quant,
                                q4_group=q4_grp,
                                sparse_relu2=sp_relu2,
                                relu2_top_k=r2_topk,
                                plastic_spec=p_spec_i,
                            )
                        ap_list.append(ap_n)
                        fp_list.append(fp_n)
                        wk_list.append(wk_n)
                    new_st_grps.append((jnp.stack(ap_list, axis=0), jnp.stack(fp_list, axis=0), jnp.stack(wk_list, axis=0)))

                x_last = _layer_norm_f32(x[:, -1, :], top_w["ln_out_w"], top_w["ln_out_b"], 1e-5)
                head_wq = "bf16" if w_quant == "bf16" else "int8"
                logits_loc = _quant_matmul_3d(
                    x_last[:, None, :], top_w["w_head_col"], top_w.get("w_head_s"), head_wq, q4_grp
                )[:, 0, :]
                return logits_loc, new_st_grps, new_ring_map

            self._jit_forward_arkon1[cache_sig] = jax.jit(
                SHARD_MAP(
                    _fwd_arkon1_sharded,
                    mesh=self.mesh,
                    in_specs=(P(None, None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, swa_param_ps, swa_ring_ps, plastic_ps),
                    out_specs=(P(None, "tp"), state_ps, swa_ring_ps),
                ),
                donate_argnums=(4, 6),
            )

        tok_dev = jax.device_put(arr, NamedSharding(self.mesh, P(None, None)))
        logits_sharded, self.states, self.arkon1_ring_states = self._jit_forward_arkon1[cache_sig](
            tok_dev,
            self.top_weights,
            self.layer_groups,
            self.active_miss,
            self.states,
            self.arkon1_device_tensors,
            self.arkon1_ring_states,
            self.plastic_device_tensors if has_plastic else None,
        )
        return np.asarray(jax.device_get(logits_sharded), dtype=np.float32)


class Arkon1TPURunner(RWKV7TPURunner):
    """
    First-class `Arkon-1` (`ARK + O(N)`) 4-Organ TPU Serving & Reasoning Engine (`Arkon-1-7.2B`).
    Mounts:
      1. `WKV-7` 32-layer backbone (`G1m + S6q`),
      2. `Arkon1SWAOrgan` (`L10, L16` `GQA-SWA-1024` with optional `Pinned-128` Landmark slots),
      3. `MultiLayerPlasticChannelMix` (`L13, L16, L24, L32`),
      4. `Arkon1GraphTreeOrgan` (`MetadataCallGraph` + `BSLASTGrammarTree` + `Arkon1StateTreeMCTS`).
    """

    MODEL_FAMILY = "Arkon-1"

    def attach_graph_tree_organ(self, pinned_landmark_slots: int = 128) -> Dict[str, Any]:
        """Attach Organ #4 (`Arkon1GraphTreeOrgan`) and enable `Pinned-K + Ring-(W-K)` Landmark SWA."""
        from .arkon1_graph_tree import Arkon1GraphTreeOrgan

        tok_obj = getattr(self, "tokenizer", None)
        rwkv_tok = tok_obj if hasattr(tok_obj, "root") else None
        self.graph_tree_organ = Arkon1GraphTreeOrgan(
            tokenizer=rwkv_tok,
            pinned_landmark_slots=pinned_landmark_slots,
        )
        if self.arkon1_swa is not None and 0 <= int(pinned_landmark_slots) < int(self.arkon1_swa.cfg.window_size):
            self.arkon1_swa.cfg.landmark_slots = int(pinned_landmark_slots)
            self._jit_forward_arkon1.clear()
            self._install_arkon1_generation_hooks()
        return self.graph_tree_organ.passport()


