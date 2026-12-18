#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`rwkv7_tpu_runner.py` (`v2.0.0`) — Standalone `1..8`-Chip Google Cloud TPU (`v5e-1` 15.8 GiB / `v5e-8` 128 GiB /
`v6e` / `v5p`) Execution Engine for `RWKV-7` (`D = 64`) and `Arkon-Zero` (`D = 128`).

Key Capabilities (`v2.0.0`):
  1. **Custom Pallas (`Mosaic TPU`) VMEM + `128 x 128` Systolic MXU Execution**:
     - `D = 64`: 2-head-packed `[64, 128]` zero-repack VMEM decode (`T <= 16`), general VMEM (`T < chunk_size`),
       and `log2(K)` Block-Recursive Schur Doubling MXU chunkwise prefill + VMEM tail stitch (`T >= chunk_size`).
     - `D = 128` (`Arkon-Zero`): native 1-to-1 `[128, 128]` VMEM/MXU state execution (`0` head-pair packing!).
  2. **`1..8`-Chip Megatron Tensor Parallelism (`shard_map` over `Mesh(devices, ('tp',))`)**:
     Shards heavy projections (`w_r`, `w_k`, `w_v`, `w_fk`, `w_head` column-wise; `w_o`, `w_fv` row-wise)
     and per-head recurrent states across `1..8` TPU chips with `64-byte` 8-scalar cross-chip argmax.
  3. **Strict Exact Dense MXU FFN by Default (`approx_ffn_topk = 0`)**:
     Lossless `BF16` embeddings (`ln0`-folded in `FP32`) + native MXU `BF16`, `W8A16` (`int8`), and
     group-32 `Q4_K_M`-TPU (`int4` `W4A16`). Optional `approx_ffn_topk > 0` is explicitly opt-in.
  4. **Zero-Recompile `< 0.1 ms` `MiSS (r=64)` HBM Adapter Hot-Swap & Persistent `State Cartridges`**.
  5. **Built-In Zero-Dependency Greedy `RWKV World` Byte-Trie Tokenizer (`RWKVWorldTrieTokenizer`)**.
"""

from __future__ import annotations

import ast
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
    _rwkv7_jax_scan_impl,
    _rwkv7_mxu_chunkwise_impl,
    _rwkv7_pallas_vmem_impl,
    _rwkv7_pallas_vmem_zero_repack_impl,
)


def _get_shard_map():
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


def _make_tp_mesh(devices: List[Any]) -> Mesh:
    return Mesh(np.asarray(devices, dtype=object), ("tp",))


class RWKVWorldTrieTokenizer:
    """Zero-dependency greedy longest-prefix Byte-Trie tokenizer for `rwkv_vocab_v20230424.txt`."""

    def __init__(self, vocab_path: pathlib.Path | str) -> None:
        self.idx2token: Dict[int, bytes] = {0: b""}
        self.root: List[Any] = [None, {}]  # [token_id, {byte_int: node}]
        with open(vocab_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                sp0 = line.find(" ")
                sp1 = line.rfind(" ")
                if sp0 <= 0 or sp1 <= sp0:
                    continue
                tid = int(line[:sp0])
                lit = line[sp0 + 1 : sp1]
                val = ast.literal_eval(lit)
                b_tok = val.encode("utf-8") if isinstance(val, str) else bytes(val)
                self.idx2token[tid] = b_tok
                node = self.root
                for b in b_tok:
                    nxt = node[1].get(b)
                    if nxt is None:
                        nxt = [None, {}]
                        node[1][b] = nxt
                    node = nxt
                node[0] = tid

    def encode(self, text: str | bytes) -> List[int]:
        src = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        n = len(src)
        out: List[int] = []
        i = 0
        while i < n:
            node = self.root
            best_id: Optional[int] = None
            best_end = i
            j = i
            while j < n:
                nxt = node[1].get(src[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if node[0] is not None:
                    best_id = node[0]
                    best_end = j
            if best_id is None:
                best_id = src[i] + 1
                best_end = i + 1
            out.append(int(best_id))
            i = best_end
        return out

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.idx2token.get(int(t), b"") for t in ids if int(t) != 0)
        return raw.decode("utf-8", errors="replace")


@dataclasses.dataclass(frozen=True)
class RWKV7ModelSpec:
    n_layer: int
    hidden_size: int
    ffn_size: int
    head_size: int = 64
    vocab_size: int = 65536
    w_lora: int = 64
    a_lora: int = 64
    v_lora: int = 64
    g_lora: int = 256
    miss_rank: int = 64


PRESET_SPECS: Dict[str, RWKV7ModelSpec] = {
    "0.1B": RWKV7ModelSpec(n_layer=12, hidden_size=768, ffn_size=2304, head_size=64, w_lora=64, a_lora=64, v_lora=32, g_lora=128),
    "2.9B": RWKV7ModelSpec(n_layer=32, hidden_size=2560, ffn_size=7680, head_size=64, w_lora=96, a_lora=96, v_lora=64, g_lora=320),
    "7.2B": RWKV7ModelSpec(n_layer=32, hidden_size=4096, ffn_size=14336, head_size=64, w_lora=128, a_lora=128, v_lora=96, g_lora=512),
    "13.3B": RWKV7ModelSpec(n_layer=40, hidden_size=5120, ffn_size=15360, head_size=64, w_lora=160, a_lora=160, v_lora=128, g_lora=640),
    "32B": RWKV7ModelSpec(n_layer=64, hidden_size=5120, ffn_size=36864, head_size=64, w_lora=160, a_lora=160, v_lora=128, g_lora=640),
    "Arkon-Zero-0.3B-D128": RWKV7ModelSpec(n_layer=12, hidden_size=1024, ffn_size=3072, head_size=128, w_lora=64, a_lora=64, v_lora=64, g_lora=128),
    "Arkon-Zero-2.9B-D128": RWKV7ModelSpec(n_layer=32, hidden_size=2560, ffn_size=7680, head_size=128, w_lora=96, a_lora=96, v_lora=64, g_lora=320),
}


def _layer_norm_f32(x: jax.Array, w: jax.Array, b: jax.Array, eps: float = 1e-5) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * lax.rsqrt(var + eps) * w.astype(jnp.float32) + b.astype(jnp.float32)
    return y.astype(x.dtype)


def clean_rwkv_user_prompt(text: str) -> str:
    norm = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"\n{2,}", "\n", norm).strip()


def format_rwkv_chat_prompt(
    user_text: str,
    *,
    with_empty_think: bool = True,
    open_think: bool = False,
    clean_internal_newlines: bool = True,
) -> str:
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
    """Executes `x @ w -> float32` (`[B, T, out_d]`) using TPU MXU `bf16`, `W8A16` (`int8`), or group-32 `int4`."""
    if w_s is None:
        return jnp.matmul(x, w).astype(jnp.float32)
    is_gpu = jax.default_backend() == "gpu"
    if w.dtype == jnp.int8:
        w_eff = w.astype(x.dtype) if is_gpu else w
        y = lax.dot_general(x, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return y * w_s.astype(jnp.float32).reshape(1, 1, -1)
    if w.dtype == jnp.int4:
        w_eff = w.astype(x.dtype) if is_gpu else w
        if w.ndim == 2:
            y = lax.dot_general(x, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            return y * w_s.astype(jnp.float32).reshape(1, 1, -1)
        B, T, _ = x.shape
        g_in, grp_sz, _ = w.shape
        xg = x.reshape(B, T, g_in, grp_sz)
        yg = lax.dot_general(xg, w_eff, (((3,), (1,)), ((2,), (0,))), preferred_element_type=jnp.float32)
        sc = w_s[:, 0, :].astype(jnp.float32)
        zp = w_s[:, 1, :].astype(jnp.float32)
        x_sum = jnp.sum(xg.astype(jnp.float32), axis=3)
        return jnp.einsum("gbtn,gn->btn", yg, sc) + jnp.einsum("btg,gn->btn", x_sum, zp)
    raise ValueError(
        f"Unsupported quantized weight dtype={w.dtype} (weight_quant={weight_quant!r}; expected 'bf16', 'int8', 'int4')"
    )


def _miss_linear_col(
    x: jax.Array,
    w_col: jax.Array,
    w_s: Optional[jax.Array],
    mb_col: jax.Array,
    rank: int,
    weight_quant: str = "bf16",
    q4_group: int = 32,
) -> jax.Array:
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
    q4_group: int = 32,
) -> jax.Array:
    B, T, in_loc = x_local.shape
    xs_loc = jnp.sum(x_local.reshape(B, T, in_loc // rank, rank).astype(jnp.float32), axis=2)
    base_loc = _quant_matmul_3d(x_local, w_row, w_s, weight_quant, q4_group)
    delta_loc = jnp.matmul(xs_loc, mb_full.astype(jnp.float32))
    return base_loc + delta_loc


def _effective_local_topk(in_loc: int, tp_size: int, top_k: int) -> int:
    if top_k <= 0:
        return in_loc
    k_loc_raw = (top_k + max(1, tp_size) - 1) // max(1, tp_size)
    k_aligned = ((max(128, k_loc_raw) + 127) // 128) * 128
    return min(in_loc, k_aligned)


def _miss_linear_row_approx_topk_relu2(
    act_f: jax.Array,
    w_row: jax.Array,
    w_s: Optional[jax.Array],
    mb_full: jax.Array,
    rank: int,
    weight_quant: str = "bf16",
    q4_group: int = 32,
    top_k: int = 2048,
    tp_size: int = 1,
    eps_skip: float = 1e-5,
) -> jax.Array:
    """Opt-in **approximate** Top-K sparse FFN down-projection (`B=1, T=1` only; disabled by default `approx_ffn_topk=0`).
    Selects the top `eff_k` post-`ReLU^2` activations (`> eps_skip`); truncates tail activations when active > `eff_k`.
    """
    B, T, in_loc = act_f.shape
    eff_k = _effective_local_topk(in_loc, tp_size, top_k)
    if B != 1 or T != 1 or eff_k >= in_loc:
        return _miss_linear_row_partial(act_f, w_row, w_s, mb_full, rank, weight_quant, q4_group)

    vals_f, idx = lax.top_k(act_f[0, 0].astype(jnp.float32), eff_k)
    vals_f = jnp.where(vals_f > eps_skip, vals_f, 0.0)
    vals_in = vals_f.astype(act_f.dtype)[None, None, :]
    is_gpu = jax.default_backend() == "gpu"

    if w_s is None or weight_quant == "bf16":
        w_sparse = w_row[idx, :]
        base_loc = jnp.matmul(vals_in, w_sparse).astype(jnp.float32)
    elif w_row.dtype == jnp.int8:
        w_sparse = w_row[idx, :]
        w_eff = w_sparse.astype(act_f.dtype) if is_gpu else w_sparse
        y_raw = lax.dot_general(vals_in, w_eff, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        base_loc = y_raw * w_s.reshape(1, 1, -1).astype(jnp.float32)
    elif w_row.dtype == jnp.int4 and w_row.ndim == 3:
        g_in, grp_sz, _ = w_row.shape
        g_idx = idx // grp_sz
        r_idx = idx % grp_sz
        x_g_sum = jnp.zeros((g_in,), dtype=jnp.float32).at[g_idx].add(vals_f)
        zp_loc = lax.dot_general(
            x_g_sum[None, None, :],
            w_s[:, 1, :].astype(jnp.float32),
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        w_sparse = w_row[g_idx, r_idx, :]
        p_g = jnp.zeros((g_in, eff_k), dtype=jnp.float32).at[g_idx, jnp.arange(eff_k)].set(vals_f)
        w_eff = w_sparse.astype(act_f.dtype) if is_gpu else w_sparse
        y_g = lax.dot_general(p_g, w_eff, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        sc_loc = jnp.sum(y_g * w_s[:, 0, :].astype(jnp.float32), axis=0)[None, None, :]
        base_loc = sc_loc + zp_loc
    else:
        base_loc = _quant_matmul_3d(act_f, w_row, w_s, weight_quant, q4_group)

    xs_loc = jnp.sum(act_f.reshape(B, T, in_loc // rank, rank).astype(jnp.float32), axis=2)
    delta_loc = jnp.matmul(xs_loc, mb_full.astype(jnp.float32))
    return base_loc + delta_loc


def _unpack_state(wkv_state: jax.Array, head_size: int, packed_state: bool) -> jax.Array:
    if not packed_state or head_size == 128:
        return wkv_state
    B, HP, _, _ = wkv_state.shape
    return wkv_state.reshape(B, HP, 64, 2, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP * 2, 64, 64)


def _pack_state(st_std: jax.Array, head_size: int, packed_state: bool) -> jax.Array:
    if not packed_state or head_size == 128:
        return st_std
    B, H, _, _ = st_std.shape
    HP = H // 2
    return st_std.reshape(B, HP, 2, 64, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP, 64, 128)


def _rwkv7_layer_body(
    carry: Tuple[jax.Array, jax.Array],
    inputs: Tuple[Dict[str, jax.Array], Dict[str, jax.Array], Tuple[jax.Array, jax.Array, jax.Array], jax.Array],
    *,
    tp_size: int,
    head_size: int,
    miss_rank: int,
    kernel_mode: str,
    chunk_size: int,
    interpret_pallas: bool,
    packed_state: bool,
    weight_quant: str = "bf16",
    q4_group: int = 32,
    approx_ffn_topk: int = 0,
    clamp_w: Optional[float] = None,
) -> Tuple[Tuple[jax.Array, jax.Array], Tuple[jax.Array, jax.Array, jax.Array]]:
    """Unified RWKV-7 / Arkon-Zero layer inside `shard_map` + `lax.scan` (`head_size in {64, 128}`)."""
    x, v_first_loc = carry
    lyr, mb, st_tuple, is_l0 = inputs
    att_prev, ffn_prev, wkv_state = st_tuple
    B, T, _ = x.shape
    dtype = x.dtype

    # --- 1. TimeMix ---
    ln1_x = _layer_norm_f32(x, lyr["ln1_w"], lyr["ln1_b"], 1e-5)
    prev_a = jnp.concatenate([att_prev[:, None, :], ln1_x[:, :-1, :]], axis=1)
    att_prev_new = ln1_x[:, -1, :]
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

    if kernel_mode == "jax_scan":
        st_in = _unpack_state(wkv_state, head_size, packed_state)
        att_out_loc, st_out = _rwkv7_jax_scan_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            clamp_w=clamp_w,
        )
        wkv_new = _pack_state(st_out, head_size, packed_state)
    elif kernel_mode in ("mxu_chunkwise", "auto") and T >= chunk_size:
        t_main = (T // chunk_size) * chunk_size
        t_tail = T - t_main
        st_in = _unpack_state(wkv_state, head_size, packed_state)
        out_main, st_mid = _rwkv7_mxu_chunkwise_impl(
            r_loc[:, :t_main], w_loc[:, :t_main], k_loc[:, :t_main], v_loc[:, :t_main], a_loc[:, :t_main], g_loc[:, :t_main],
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            chunk_size=chunk_size, clamp_w=clamp_w,
        )
        if t_tail == 0:
            att_out_loc = out_main
            wkv_new = _pack_state(st_mid, head_size, packed_state)
        elif packed_state and t_tail <= 16 and use_pallas_vmem:
            st_mid_p = _pack_state(st_mid, head_size, packed_state)
            out_tail, wkv_new = _rwkv7_pallas_vmem_zero_repack_impl(
                r_loc[:, t_main:], w_loc[:, t_main:], k_loc[:, t_main:], v_loc[:, t_main:], a_loc[:, t_main:], g_loc[:, t_main:],
                lyr["param_packed"], st_mid_p,
                head_dim=head_size, clamp_w=clamp_w, interpret=interpret_pallas,
            )
            att_out_loc = jnp.concatenate([out_main, out_tail], axis=1)
        elif use_pallas_vmem:
            out_tail, st_end = _rwkv7_pallas_vmem_impl(
                r_loc[:, t_main:], w_loc[:, t_main:], k_loc[:, t_main:], v_loc[:, t_main:], a_loc[:, t_main:], g_loc[:, t_main:],
                lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_mid,
                clamp_w=clamp_w, interpret=interpret_pallas,
            )
            att_out_loc = jnp.concatenate([out_main, out_tail], axis=1)
            wkv_new = _pack_state(st_end, head_size, packed_state)
        else:
            out_tail, st_end = _rwkv7_jax_scan_impl(
                r_loc[:, t_main:], w_loc[:, t_main:], k_loc[:, t_main:], v_loc[:, t_main:], a_loc[:, t_main:], g_loc[:, t_main:],
                lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_mid,
                clamp_w=clamp_w,
            )
            att_out_loc = jnp.concatenate([out_main, out_tail], axis=1)
            wkv_new = _pack_state(st_end, head_size, packed_state)
    elif packed_state and T <= 16 and use_pallas_vmem:
        att_out_loc, wkv_new = _rwkv7_pallas_vmem_zero_repack_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["param_packed"], wkv_state,
            head_dim=head_size, clamp_w=clamp_w, interpret=interpret_pallas,
        )
    elif use_pallas_vmem:
        st_in = _unpack_state(wkv_state, head_size, packed_state)
        att_out_loc, st_out = _rwkv7_pallas_vmem_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            clamp_w=clamp_w, interpret=interpret_pallas,
        )
        wkv_new = _pack_state(st_out, head_size, packed_state)
    else:
        st_in = _unpack_state(wkv_state, head_size, packed_state)
        att_out_loc, st_out = _rwkv7_jax_scan_impl(
            r_loc, w_loc, k_loc, v_loc, a_loc, g_loc,
            lyr["k_k"], lyr["k_a"], lyr["r_k"], lyr["ln_x_w"], lyr["ln_x_b"], st_in,
            clamp_w=clamp_w,
        )
        wkv_new = _pack_state(st_out, head_size, packed_state)

    att_partial = _miss_linear_row_partial(
        att_out_loc, lyr["w_o"], lyr.get("w_o_s"), mb["mb_o"], miss_rank, weight_quant, q4_group
    )
    att_delta = lax.psum(att_partial, "tp") if tp_size > 1 else att_partial
    x = jnp.clip(x.astype(jnp.float32) + att_delta, -60000.0, 60000.0).astype(dtype)

    # --- 2. ChannelMix (ReLU^2 FFN) ---
    ln2_x = _layer_norm_f32(x, lyr["ln2_w"], lyr["ln2_b"], 1e-5)
    prev_f = jnp.concatenate([ffn_prev[:, None, :], ln2_x[:, :-1, :]], axis=1)
    ffn_prev_new = ln2_x[:, -1, :]
    xk_f = ln2_x + (prev_f - ln2_x) * lyr["ffn_x_k"]

    fk_loc = _miss_linear_col(xk_f, lyr["w_fk"], lyr.get("w_fk_s"), mb["mb_fk"], miss_rank, weight_quant, q4_group)
    act_f = jnp.square(jnp.clip(jax.nn.relu(fk_loc.astype(jnp.float32)), 0.0, 250.0)).astype(dtype)

    if approx_ffn_topk > 0 and T == 1:
        ffn_partial = _miss_linear_row_approx_topk_relu2(
            act_f, lyr["w_fv"], lyr.get("w_fv_s"), mb["mb_fv"], miss_rank,
            weight_quant, q4_group, top_k=approx_ffn_topk, tp_size=tp_size,
        )
    else:
        ffn_partial = _miss_linear_row_partial(
            act_f, lyr["w_fv"], lyr.get("w_fv_s"), mb["mb_fv"], miss_rank, weight_quant, q4_group
        )
    ffn_delta = lax.psum(ffn_partial, "tp") if tp_size > 1 else ffn_partial
    x = jnp.clip(x.astype(jnp.float32) + ffn_delta, -60000.0, 60000.0).astype(dtype)

    return (x, v_first_new), (att_prev_new, ffn_prev_new, wkv_new)


class RWKV7TPURunner:
    """`1..8`-Chip Google Cloud TPU (`v5e` / `v6e` / `v5p`) Execution Engine (`D = 64` & `Arkon-Zero D = 128`)."""

    PREFILL_CHUNK = 64

    def __init__(
        self,
        checkpoint_path: Optional[pathlib.Path | str] = None,
        vocab_path: Optional[pathlib.Path | str] = None,
        *,
        spec_or_preset: Optional[RWKV7ModelSpec | str] = None,
        adapter_paths: Optional[Dict[str, pathlib.Path | str]] = None,
        devices: Optional[List[Any]] = None,
        dtype: Any = jnp.bfloat16,
        weight_quant: str = "bf16",
        kernel_mode: str = "auto",
        scan_groups: int = 1,
        approx_ffn_topk: int = 0,
        clamp_w: Optional[float] = None,
        interpret_pallas: Optional[bool] = None,
    ) -> None:
        self.dtype = dtype
        if weight_quant not in ("auto", "bf16", "int8", "int4"):
            raise ValueError(f"weight_quant must be one of ('auto','bf16','int8','int4'), got {weight_quant!r}")
        self._requested_weight_quant = weight_quant
        self.weight_quant = "bf16"
        self.q4_group = 32
        self.kernel_mode = kernel_mode
        self.approx_ffn_topk = int(approx_ffn_topk)
        self.clamp_w = clamp_w
        self.adapter_paths = dict(adapter_paths or {})
        self.active_domain = "base"

        raw_devs = list(devices) if devices is not None else list(jax.devices())
        if interpret_pallas is None:
            self.interpret_pallas = raw_devs[0].platform != "tpu"
        else:
            self.interpret_pallas = bool(interpret_pallas)

        self.tokenizer: Optional[RWKVWorldTrieTokenizer] = None
        if vocab_path is not None and pathlib.Path(vocab_path).is_file():
            self.tokenizer = RWKVWorldTrieTokenizer(vocab_path)

        if checkpoint_path is not None and pathlib.Path(checkpoint_path).is_file():
            self._init_from_checkpoint(pathlib.Path(checkpoint_path), raw_devs, scan_groups)
        else:
            if isinstance(spec_or_preset, str):
                spec = PRESET_SPECS[spec_or_preset]
            elif isinstance(spec_or_preset, RWKV7ModelSpec):
                spec = spec_or_preset
            else:
                spec = PRESET_SPECS["2.9B"]
            self._init_from_spec(spec, raw_devs, scan_groups)

        self._compile_programs()

    def _pick_tp_devices(self, raw_devs: List[Any], H: int, C: int, F: int, rank: int, V: int) -> List[Any]:
        for target in (len(raw_devs), 8, 4, 2, 1):
            if target <= len(raw_devs) and (target & (target - 1)) == 0:
                if (
                    H % target == 0
                    and C % (target * rank) == 0
                    and F % (target * rank) == 0
                    and (C // target) % 32 == 0
                    and (F // target) % 32 == 0
                    and V % target == 0
                ):
                    return raw_devs[:target]
        return raw_devs[:1]

    def _resolve_weight_quant(self, devs: List[Any], tp_size: int) -> str:
        if self._requested_weight_quant != "auto":
            return self._requested_weight_quant
        total_params_est = self.vocab_size * self.C * 2 + self.n_layer * (4 * self.C * self.C + 2 * self.C * self.ffn_dim)
        bf16_bytes_per_chip = (total_params_est * 2) / max(1, tp_size)
        if bf16_bytes_per_chip <= 11.5 * (1024 ** 3):
            return "bf16"
        int8_bytes_per_chip = (total_params_est * 1.05) / max(1, tp_size)
        if int8_bytes_per_chip <= 11.5 * (1024 ** 3):
            return "int8"
        return "int4"

    def _build_sharding_specs(self) -> Tuple[Dict[str, P], Dict[str, P], Dict[str, P]]:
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
            for k_s in ("w_r_s", "w_k_s", "w_v_s", "w_fk_s"):
                lyr_ps[k_s] = P(None, None, "tp")
            lyr_ps["w_o_s"] = P(None, None, None)
            lyr_ps["w_fv_s"] = P(None, None, None)
        elif wq == "int4":
            for k_s in ("w_r_s", "w_k_s", "w_fk_s"):
                lyr_ps[k_s] = P(None, None, None, "tp")
            lyr_ps["w_v_s"] = P(None, None, "tp")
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

    def _make_zero_miss_bank(self) -> List[Dict[str, jax.Array]]:
        L_g = self.layers_per_group
        bank: List[Dict[str, jax.Array]] = []
        specs = [
            ("mb_r", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_k", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_v", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_o", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_fk", (L_g, self.miss_rank, self.ffn_dim), self.dtype),
            ("mb_fv", (L_g, self.miss_rank, self.C), self.dtype),
            ("slow_w0", (L_g, self.C), jnp.float32),
            ("slow_a0", (L_g, self.C), jnp.float32),
            ("slow_k_scale", (L_g, self.C), jnp.float32),
        ]
        for _ in range(self.scan_groups):
            grp: Dict[str, jax.Array] = {}
            for k_name, shp, dt in specs:
                sh = NamedSharding(self.mesh, self.mb_ps[k_name])
                grp[k_name] = jax.jit(lambda s=shp, d=dt: jnp.zeros(s, dtype=d), out_shardings=sh)()
            bank.append(grp)
        return bank

    def register_synthetic_miss_domain(self, domain_name: str, scale: float = 0.002, seed: int = 42) -> float:
        """Allocates a deterministic non-zero `MiSS (r=64)` adapter directly in TPU HBM for hot-swap benchmarking."""
        if domain_name == "base":
            raise ValueError("'base' is reserved for the zero-delta base model.")
        t0 = time.perf_counter()
        L_g = self.layers_per_group
        specs = [
            ("mb_r", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_k", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_v", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_o", (L_g, self.miss_rank, self.C), self.dtype),
            ("mb_fk", (L_g, self.miss_rank, self.ffn_dim), self.dtype),
            ("mb_fv", (L_g, self.miss_rank, self.C), self.dtype),
            ("slow_w0", (L_g, self.C), jnp.float32),
            ("slow_a0", (L_g, self.C), jnp.float32),
            ("slow_k_scale", (L_g, self.C), jnp.float32),
        ]
        bank: List[Dict[str, jax.Array]] = []
        for g_idx in range(self.scan_groups):
            grp: Dict[str, jax.Array] = {}
            for i_s, (k_name, shp, dt) in enumerate(specs):
                sh = NamedSharding(self.mesh, self.mb_ps[k_name])
                sc = 0.0 if k_name.startswith("slow_") else scale
                k_seed = seed + g_idx * 31 + i_s

                @functools.partial(jax.jit, out_shardings=sh)
                def _mk(s=shp, d=dt, st=sc, sd_v=k_seed):
                    if st == 0.0:
                        return jnp.zeros(s, dtype=d)
                    return (jax.random.normal(jax.random.PRNGKey(sd_v), s, dtype=jnp.float32) * st).astype(d)

                grp[k_name] = _mk()
            bank.append(grp)
        jax.block_until_ready(bank[0]["mb_r"])
        self._miss_banks[domain_name] = bank
        return (time.perf_counter() - t0) * 1000.0

    def _init_from_checkpoint(self, ckpt_path: pathlib.Path, raw_devs: List[Any], scan_groups: int) -> None:
        import gc
        import ml_dtypes
        import torch
        import torch.nn.functional as F_pt

        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
        self.vocab_size, self.C = int(sd["emb.weight"].shape[0]), int(sd["emb.weight"].shape[1])
        rk0 = sd["blocks.0.att.r_k"]
        self.head_size = int(rk0.shape[-1]) if rk0.ndim == 2 else 64
        if self.head_size not in (64, 128):
            raise ValueError(f"Unsupported checkpoint head_size={self.head_size}; expected 64 or 128.")
        self.H = self.C // self.head_size
        self.n_layer = max(int(k.split(".")[1]) for k in sd.keys() if k.startswith("blocks.")) + 1
        self.ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
        self.miss_rank = 64

        devs = self._pick_tp_devices(raw_devs, self.H, self.C, self.ffn_dim, self.miss_rank, self.vocab_size)
        self.tp_size = len(devs)
        self.weight_quant = self._resolve_weight_quant(devs, self.tp_size)
        self.q4_group = 32
        if self.head_size == 128:
            self.packed_state_mode = self.kernel_mode != "jax_scan"
        else:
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

        v_lora = int(sd["blocks.1.att.v1"].shape[1]) if self.n_layer > 1 else 32
        heavy_specs = (
            ("w_r", "att.receptance.weight"),
            ("w_k", "att.key.weight"),
            ("w_v", "att.value.weight"),
            ("w_o", "att.output.weight"),
            ("w_fk", "ffn.key.weight"),
            ("w_fv", "ffn.value.weight"),
        )

        self.layer_groups: List[Dict[str, jax.Array]] = []
        for g_idx in range(self.scan_groups):
            l_start = g_idx * self.layers_per_group
            l_end = l_start + self.layers_per_group
            grp_dict: Dict[str, jax.Array] = {}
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
                    "r_k": _t2np(sd[pfx + "att.r_k"].reshape(self.H, self.head_size), as_f32=True),
                    "ln_x_w": _t2np(sd[pfx + "att.ln_x.weight"].reshape(-1), as_f32=True),
                    "ln_x_b": _t2np(sd[pfx + "att.ln_x.bias"].reshape(-1), as_f32=True),
                    "ffn_x_k": _t2np(sd[pfx + "ffn.x_k"].reshape(-1)),
                }
                if self.packed_state_mode:
                    p_tiles = self.H if self.head_size == 128 else (self.H // 2)
                    z_pp = np.zeros((p_tiles, 128), dtype=np.float32)
                    small_map["param_packed"] = np.stack(
                        [
                            small_map["k_k"].reshape(p_tiles, 128),
                            small_map["k_a"].reshape(p_tiles, 128),
                            small_map["r_k"].reshape(p_tiles, 128),
                            small_map["ln_x_w"].reshape(p_tiles, 128),
                            small_map["ln_x_b"].reshape(p_tiles, 128),
                            z_pp, z_pp, z_pp,
                        ],
                        axis=1,
                    )
                else:
                    small_map["param_packed"] = np.zeros((self.tp_size, 8, 128), dtype=np.float32)
                for sk, sv in small_map.items():
                    small_lists.setdefault(sk, []).append(sv)
            for sk in list(small_lists.keys()):
                grp_dict[sk] = _put(np.stack(small_lists.pop(sk), axis=0), self.lyr_ps[sk])
            del small_lists

            for m_name, pt_suffix in heavy_specs:
                m_qm = ("int8" if m_name in ("w_v", "w_o") else "int4") if self.weight_quant == "int4" else self.weight_quant
                w_list: List[np.ndarray] = []
                s_list: List[np.ndarray] = []
                for i in range(l_start, l_end):
                    wq_np, ws_np = _quantize_2d_pt(sd[f"blocks.{i}.{pt_suffix}"].T, qmode_override=m_qm)
                    w_list.append(wq_np)
                    if ws_np is not None:
                        s_list.append(ws_np)
                grp_dict[m_name] = _put(np.stack(w_list, axis=0), self.lyr_ps[m_name])
                del w_list
                if s_list:
                    grp_dict[m_name + "_s"] = _put(np.stack(s_list, axis=0), self.lyr_ps[m_name + "_s"])
                    del s_list
                gc.collect()
            self.layer_groups.append(grp_dict)

        del sd
        gc.collect()
        self._miss_banks: Dict[str, List[Dict[str, jax.Array]]] = {"base": self._make_zero_miss_bank()}
        self.active_miss = self._miss_banks["base"]
        self.reset_state()

    def _init_from_spec(self, spec: RWKV7ModelSpec, raw_devs: List[Any], scan_groups: int) -> None:
        self.C = spec.hidden_size
        self.head_size = spec.head_size
        if self.head_size not in (64, 128):
            raise ValueError(f"RWKV7ModelSpec.head_size must be 64 or 128, got {self.head_size}.")
        self.H = self.C // self.head_size
        self.n_layer = spec.n_layer
        self.ffn_dim = spec.ffn_size
        self.vocab_size = spec.vocab_size
        self.miss_rank = spec.miss_rank

        devs = self._pick_tp_devices(raw_devs, self.H, self.C, self.ffn_dim, self.miss_rank, self.vocab_size)
        self.tp_size = len(devs)
        self.weight_quant = self._resolve_weight_quant(devs, self.tp_size)
        self.q4_group = 32
        if self.head_size == 128:
            self.packed_state_mode = self.kernel_mode != "jax_scan"
        else:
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
                return (
                    _alloc_sharded(pfx + (in_d, out_d), jnp.int8, p_w, 0.01, seed),
                    _alloc_sharded(pfx + (1, out_d), jnp.float32, p_s, 0.0002, seed + 1000),
                )
            assert p_s is not None
            g_cnt = in_d // self.q4_group
            return (
                _alloc_sharded(pfx + (g_cnt, self.q4_group, out_d), jnp.int4, p_w, 0.01, seed),
                _alloc_sharded(pfx + (g_cnt, 2, out_d), jnp.bfloat16, p_s, 0.002, seed + 1000),
            )

        self.top_weights = {
            "emb_col": _alloc_sharded((self.vocab_size, self.C), self.dtype, self.top_ps["emb_col"], 0.02, 1),
            "ln_out_w": _alloc_sharded((self.C,), self.dtype, self.top_ps["ln_out_w"], 1.0, 2),
            "ln_out_b": _alloc_sharded((self.C,), self.dtype, self.top_ps["ln_out_b"], 0.0, 3),
        }
        head_qm = "bf16" if self.weight_quant == "bf16" else "int8"
        wh_q, wh_s = _alloc_linear_spec(None, self.C, self.vocab_size, self.top_ps["w_head_col"], self.top_ps.get("w_head_s"), 4, qm_override=head_qm)
        self.top_weights["w_head_col"] = wh_q
        if wh_s is not None:
            self.top_weights["w_head_s"] = wh_s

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
                "r_k": _alloc_sharded((L_g, self.H, self.head_size), jnp.float32, self.lyr_ps["r_k"], 0.01, s_base + 15),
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
                p_tiles = self.H if self.head_size == 128 else (self.H // 2)
                pp_sharding = NamedSharding(self.mesh, self.lyr_ps["param_packed"])

                @functools.partial(jax.jit, out_shardings=pp_sharding)
                def _pack_spec_params(kk, ka, rk, lnw, lnb, pt=p_tiles):
                    z_pp = jnp.zeros((L_g, pt, 128), dtype=jnp.float32)
                    return jnp.stack(
                        [
                            kk.reshape(L_g, pt, 128),
                            ka.reshape(L_g, pt, 128),
                            rk.reshape(L_g, pt, 128),
                            lnw.reshape(L_g, pt, 128),
                            lnb.reshape(L_g, pt, 128),
                            z_pp, z_pp, z_pp,
                        ],
                        axis=2,
                    )

                grp["param_packed"] = _pack_spec_params(grp["k_k"], grp["k_a"], grp["r_k"], grp["ln_x_w"], grp["ln_x_b"])
            else:
                grp["param_packed"] = _alloc_sharded((L_g, self.tp_size, 8, 128), jnp.float32, self.lyr_ps["param_packed"], 0.0)
            self.layer_groups.append(grp)

        self._miss_banks = {"base": self._make_zero_miss_bank()}
        self.active_miss = self._miss_banks["base"]
        self.reset_state()

    def reset_state(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        L_g = self.layers_per_group
        sh_rep = NamedSharding(self.mesh, P(None, None, None))
        sh_wkv = NamedSharding(self.mesh, P(None, None, "tp", None, None))
        sh_pen = NamedSharding(self.mesh, P(None, "tp"))

        if self.head_size == 128:
            ws_shape = (L_g, batch_size, self.H, 128, 128)
        elif self.packed_state_mode:
            ws_shape = (L_g, batch_size, self.H // 2, 64, 128)
        else:
            ws_shape = (L_g, batch_size, self.H, 64, 64)

        self.states: List[Tuple[jax.Array, jax.Array, jax.Array]] = []
        for _ in range(self.scan_groups):
            ap = jax.jit(lambda: jnp.zeros((L_g, batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep)()
            fp = jax.jit(lambda: jnp.zeros((L_g, batch_size, self.C), dtype=self.dtype), out_shardings=sh_rep)()
            ws = jax.jit(lambda s=ws_shape: jnp.zeros(s, dtype=jnp.float32), out_shardings=sh_wkv)()
            self.states.append((ap, fp, ws))

        self.seen_penalty = jax.jit(
            lambda: jnp.zeros((batch_size, self.vocab_size), dtype=jnp.float32), out_shardings=sh_pen
        )()

    def save_state_cartridge(self, path: pathlib.Path | str) -> float:
        t0 = time.perf_counter()
        payload: Dict[str, np.ndarray] = {"seen_penalty": np.asarray(jax.device_get(self.seen_penalty), dtype=np.float32)}
        for g_idx, (ap, fp, ws) in enumerate(self.states):
            payload[f"ap_{g_idx}"] = np.asarray(jax.device_get(ap), dtype=np.float32)
            payload[f"fp_{g_idx}"] = np.asarray(jax.device_get(fp), dtype=np.float32)
            payload[f"ws_{g_idx}"] = np.asarray(jax.device_get(ws), dtype=np.float32)
        np.savez(str(path), **payload)
        return (time.perf_counter() - t0) * 1000.0

    def load_state_cartridge(self, path: pathlib.Path | str) -> float:
        """Restores a pre-warmed recurrent state cartridge directly onto TPU HBM (`TTFT ~ 0 ms`!)."""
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
            jax.block_until_ready(new_states[0][2])
            self.states = new_states
            if "seen_penalty" in data:
                self.seen_penalty = jax.device_put(jnp.asarray(data["seen_penalty"], dtype=jnp.float32), sh_pen)
        return (time.perf_counter() - t0) * 1000.0

    def switch_domain(self, target_domain: str) -> float:
        """Switches active `MiSS (r=64)` domain in `< 0.1 ms` (pure HBM PyTree reference swap, 0 ms XLA recompile!)."""
        t0 = time.perf_counter()
        if target_domain not in self._miss_banks:
            raise KeyError(f"Domain '{target_domain}' not loaded. Available: {list(self._miss_banks)}")
        self.active_miss = self._miss_banks[target_domain]
        self.active_domain = target_domain
        return (time.perf_counter() - t0) * 1000.0

    def hbm_memory_stats_gib(self) -> Dict[str, float]:
        dev0 = self.mesh.devices.flat[0]
        ms_fn = getattr(dev0, "memory_stats", None)
        if ms_fn is None:
            return {}
        st = ms_fn() or {}
        return {
            "bytes_in_use_gib": round(float(st.get("bytes_in_use", 0)) / (1024 ** 3), 4),
            "peak_bytes_in_use_gib": round(float(st.get("peak_bytes_in_use", 0)) / (1024 ** 3), 4),
            "bytes_limit_gib": round(float(st.get("bytes_limit", 0)) / (1024 ** 3), 4),
        }

    def _compile_programs(self) -> None:
        tp = self.tp_size
        hd = self.head_size
        rank = self.miss_rank
        k_mode = self.kernel_mode
        w_quant = self.weight_quant
        q4_grp = self.q4_group
        interp = self.interpret_pallas
        chunk_sz = self.PREFILL_CHUNK
        G = self.scan_groups
        L_g = self.layers_per_group
        C_loc = self.C // tp
        V_loc = self.vocab_size // tp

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
                head_size=hd,
                miss_rank=rank,
                kernel_mode=k_mode,
                chunk_size=chunk_sz,
                interpret_pallas=interp,
                packed_state=self.packed_state_mode,
                weight_quant=w_quant,
                q4_group=q4_grp,
                approx_ffn_topk=self.approx_ffn_topk,
                clamp_w=self.clamp_w,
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
            return logits_loc, new_st_grps

        def _greedy_pick_sharded(logits_loc: jax.Array, pen_loc: jax.Array, rep_penalty: jax.Array) -> Tuple[jax.Array, jax.Array]:
            adj_loc = logits_loc.astype(jnp.float32) - pen_loc
            chip_id = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            best_val_loc = jnp.max(adj_loc, axis=-1)
            best_idx_loc = jnp.argmax(adj_loc, axis=-1).astype(jnp.int32) + chip_id * jnp.int32(V_loc)
            if tp > 1:
                all_vals = lax.all_gather(best_val_loc[:, None], "tp", axis=1, tiled=True)
                all_idxs = lax.all_gather(best_idx_loc[:, None], "tp", axis=1, tiled=True)
                win_chip = jnp.argmax(all_vals, axis=-1, keepdims=True)
                next_tok = jnp.take_along_axis(all_idxs, win_chip, axis=1)[:, 0]
            else:
                next_tok = best_idx_loc
            cols = jnp.arange(V_loc, dtype=jnp.int32)[None, :]
            local_pos = next_tok[:, None] - chip_id * jnp.int32(V_loc)
            hit_mask = (local_pos >= 0) & (local_pos < V_loc) & (cols == local_pos) & ((chip_id * V_loc + cols) > 0)
            pen_decayed = pen_loc * jnp.float32(0.96)
            pen_added = jnp.minimum(pen_decayed + rep_penalty * jnp.float32(0.5), rep_penalty * jnp.float32(2.5))
            pen_new = jnp.where(hit_mask, pen_added, pen_decayed)
            return next_tok, pen_new

        in_specs_fwd = (P(None, None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps)
        out_specs_fwd = (P(None, "tp"), state_ps)
        self._jit_forward = jax.jit(
            SHARD_MAP(_forward_tokens_sharded, mesh=self.mesh, in_specs=in_specs_fwd, out_specs=out_specs_fwd),
            donate_argnums=(4,),
        )
        self._jit_pick = jax.jit(
            SHARD_MAP(
                _greedy_pick_sharded,
                mesh=self.mesh,
                in_specs=(P(None, "tp"), P(None, "tp"), P()),
                out_specs=(P(None), P(None, "tp")),
            ),
            donate_argnums=(1,),
        )

        @functools.partial(jax.jit, static_argnames=("n_steps",), donate_argnums=(4, 5))
        def _decode_k_steps(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen, *, n_steps: int):
            def _multi_sharded(tok0, tw, lg, mg, sg, pen0, rp):
                B = tok0.shape[0]
                toks_out = jnp.zeros((B, n_steps), dtype=jnp.int32)
                cols = jnp.arange(n_steps, dtype=jnp.int32)[None, :]

                def _step_i(i, carry):
                    cur_tok, cur_sg, cur_pen, cur_out = carry
                    logits_loc, nxt_sg = _forward_tokens_sharded(cur_tok[:, None], tw, lg, mg, cur_sg)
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
                in_specs=(P(None), self.top_ps, lyr_ps_list, mb_ps_list, state_ps, P(None, "tp"), P()),
                out_specs=(P(None, None), state_ps, P(None, "tp")),
            )(init_tok, top_w, lyr_grps, mb_grps, st_grps, pen_sharded, rep_pen)

        self._jit_decode_k = _decode_k_steps

    def forward_tokens(self, token_ids: List[int] | np.ndarray | jax.Array) -> jax.Array:
        """Forwards `token_ids` (`[T]` or `[B, T]`) updating persistent HBM states; returns full `[B, vocab_size]` logits."""
        arr = jnp.asarray(token_ids, dtype=jnp.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        logits_sharded, self.states = self._jit_forward(
            arr, self.top_weights, self.layer_groups, self.active_miss, self.states
        )
        return logits_sharded

    def prefill_and_pick(self, token_ids: List[int] | np.ndarray, rep_penalty: float = 0.0) -> int:
        """Prefills variable-length `token_ids` using fixed `PREFILL_CHUNK=64` + padded tail without XLA re-tracing."""
        ids = [int(t) for t in token_ids]
        if not ids:
            ids = [0]
        T = len(ids)
        t_main = (T // self.PREFILL_CHUNK) * self.PREFILL_CHUNK
        logits_loc = None
        for off in range(0, t_main, self.PREFILL_CHUNK):
            blk = jnp.asarray(ids[off : off + self.PREFILL_CHUNK], dtype=jnp.int32)[None, :]
            logits_loc, self.states = self._jit_forward(
                blk, self.top_weights, self.layer_groups, self.active_miss, self.states
            )
        for idx_t in range(t_main, T):
            t1 = jnp.asarray([[ids[idx_t]]], dtype=jnp.int32)
            logits_loc, self.states = self._jit_forward(
                t1, self.top_weights, self.layer_groups, self.active_miss, self.states
            )
        assert logits_loc is not None
        nxt_tok, self.seen_penalty = self._jit_pick(
            logits_loc, self.seen_penalty, jnp.asarray(rep_penalty, dtype=jnp.float32)
        )
        return int(jax.device_get(nxt_tok)[0])

    def decode_k_tokens(self, first_token: int, n_steps: int = 32, rep_penalty: float = 0.0) -> List[int]:
        """Executes `n_steps` autoregressive decode steps inside ONE single on-device `lax.fori_loop` XLA dispatch."""
        tok0 = jnp.asarray([int(first_token)], dtype=jnp.int32)
        toks_out, self.states, self.seen_penalty = self._jit_decode_k(
            tok0,
            self.top_weights,
            self.layer_groups,
            self.active_miss,
            self.states,
            self.seen_penalty,
            jnp.asarray(rep_penalty, dtype=jnp.float32),
            n_steps=int(n_steps),
        )
        arr = np.asarray(jax.device_get(toks_out))[0]
        return [int(x) for x in arr]

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        rep_penalty: float = 0.0,
        reset: bool = True,
    ) -> Dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("RWKV7TPURunner.tokenizer is not initialized; pass vocab_path to __init__.")
        if reset:
            self.reset_state(1)
        p_ids = self.tokenizer.encode(prompt)
        t0 = time.perf_counter()
        first_tok = self.prefill_and_pick(p_ids, rep_penalty=rep_penalty)
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        if max_new_tokens <= 1:
            gen_ids = [first_tok]
            decode_ms = 0.0
        else:
            t1 = time.perf_counter()
            tail_ids = self.decode_k_tokens(first_tok, n_steps=max_new_tokens - 1, rep_penalty=rep_penalty)
            decode_ms = (time.perf_counter() - t1) * 1000.0
            gen_ids = [first_tok] + tail_ids
        return {
            "prompt_tokens": len(p_ids),
            "generated_ids": gen_ids,
            "generated_text": self.tokenizer.decode(gen_ids),
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "decode_tok_per_s": round(((max_new_tokens - 1) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0, 2),
        }
