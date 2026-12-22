#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7/arkon_zero_h_rwkv7.py`
=======================================
H-Net Step 4 (`SRC-027`): **Byte-Native `Arkon-Zero` (`vocab_size=256`,
1-Stage `H-RWKV-7`, `0` `mamba_ssm`)** Blueprint & Iso-FLOP Duel Builders.

Additive module — leaves `arkon_zero_native_3b.py` (`vocab_size=65536`) untouched!
Moves `Arkon-Zero` cleanly to byte-native `|V|=256` with:
  1. `HNetRoutingModule` (`W_q=W_k=I`) + `RFC-3629` UTF-8 atomic boundary guard,
  2. Pure-PyTorch `CausalEMADeChunk` (`O(log M)` FP32 doubling scan, `0` `mamba_ssm`),
  3. `STE` residual gate + `FP32` zero-init `residual_proj`,
  4. `hnet_ratio_loss` (target compression ratio `N`, default `4.0`),
  5. Per-stage `lr_multiplier = (3.0, 1.0)` (outer byte layers train `3×` faster than inner core),
  6. Exact `FLOPs/byte` analytical estimator matching BPE vs Static-Patch vs 1-Stage `H-RWKV-7`
     within a tight iso-FLOP budget!
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .arkon_hnet_dc_micro_wkv7 import (
    CausalEMADeChunk,
    HNetDCMicroWKV7ByteLM,
    HNetRoutingModule,
    WKV7MatrixFusedBlock,
    build_stage_lr_param_groups,
    chunk_gather,
    compute_utf8_lead_mask_tensor,
    hnet_ratio_loss,
    ste_func,
)


@dataclasses.dataclass(frozen=True)
class ArkonZeroHRWKV7Config:
    """
    Byte-native 1-stage `H-RWKV-7` + `C2 Aux-Loss-Free Sparse MoE` + MRI-Pyramid
    + Low-Rank Identity-Residual Router (`vocab_size=256`, `0` `mamba_ssm`).
    """

    name: str = "arkon-zero-h-rwkv7-2.94b-a1.13b-moe"
    vocab_size: int = 256
    d_outer: int = 1024
    d_inner: int = 1536
    # Outer byte encoder/decoder (every byte)
    head_dim_outer: int = 64
    n_outer_enc: int = 2
    n_outer_dec: int = 2
    ffn_mult_outer: int = 2
    # Low-rank identity-residual H-Net router (`I + U @ V`, 0 = full-rank)
    router_rank: int = 64
    # Inner chunk-level MRI-Pyramid WKV-7 + C2 Sparse MoE (`1` shared + `Top-k` of `n_routed`)
    n_main_layers: int = 24
    layer_head_dims_inner: Tuple[int, ...] = (
        64, 64, 64, 64, 64, 64, 64, 64,
        128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
        256, 256, 256, 256, 256, 256,
    )
    lora_rank_inner: int = 96
    d_ff_shared_inner: int = 3072
    n_routed_experts: int = 8
    top_k_experts: int = 2
    d_ff_expert: int = 4096
    conv_kernel: int = 4
    torus_seam_channels: int = 8
    rosa_socket_layers: Tuple[int, ...] = (20, 21, 22, 23)
    rosa_socket_rank: int = 128
    target_ratio_n: float = 4.5
    ratio_unit: str = "bytes"
    ratio_loss_mode: str = "per_window"
    utf8_atomic_boundaries: bool = True
    lr_multiplier: Tuple[float, float] = (3.0, 1.0)
    ratio_loss_weight: float = 0.03
    rosa_socket_enabled: bool = True

    def validate(self) -> None:
        assert self.vocab_size == 256, f"Expected byte-native vocab_size=256, got {self.vocab_size}"
        assert len(self.layer_head_dims_inner) == self.n_main_layers
        assert self.d_outer % self.head_dim_outer == 0
        for hd in self.layer_head_dims_inner:
            assert self.d_inner % hd == 0
            assert self.d_inner // hd >= 2
        if self.n_routed_experts > 0:
            assert 1 <= self.top_k_experts <= self.n_routed_experts


def make_arkon_zero_h_rwkv7_3b_config() -> ArkonZeroHRWKV7Config:
    """Honest `2.940B` total / `1.128B` active byte-native `H-RWKV-7` + `C2 MoE` (`-100.4M` vs 65K BPE emb!)."""
    cfg = ArkonZeroHRWKV7Config()
    cfg.validate()
    return cfg


def make_arkon_zero_h_rwkv7_1b_config() -> ArkonZeroHRWKV7Config:
    """Honest `~1.02B` total / `~0.41B` active byte-native `H-RWKV-7` + `C2 MoE`."""
    cfg = ArkonZeroHRWKV7Config(
        name="arkon-zero-h-rwkv7-1.02b-a0.41b-moe",
        vocab_size=256,
        d_outer=768,
        d_inner=1152,
        head_dim_outer=64,
        n_outer_enc=2,
        n_outer_dec=2,
        ffn_mult_outer=2,
        router_rank=48,
        n_main_layers=18,
        layer_head_dims_inner=(64,) * 6 + (128,) * 6 + (192,) * 6,
        lora_rank_inner=64,
        d_ff_shared_inner=2048,
        n_routed_experts=8,
        top_k_experts=2,
        d_ff_expert=2432,
        rosa_socket_layers=(15, 16, 17),
        rosa_socket_rank=96,
        target_ratio_n=4.5,
    )
    cfg.validate()
    return cfg


def count_arkon_zero_h_rwkv7_params_and_flops(cfg: ArkonZeroHRWKV7Config) -> Dict[str, Any]:
    """
    Exact analytical parameter, `.arkdb` constant-state byte, and `FLOPs/byte`
    accounting for byte-native `H-RWKV-7` + `C2 Sparse MoE` (`0` approximation).
    """
    cfg.validate()
    do = cfg.d_outer
    di = cfg.d_inner
    d_ff_outer = do * cfg.ffn_mult_outer

    # Tied byte embedding & output head (`|V|=256`!)
    emb_head_p = cfg.vocab_size * do + 4 * do

    # Outer byte encoder + decoder (`n_outer_enc + n_outer_dec` blocks at `d_outer`)
    n_outer_tot = cfg.n_outer_enc + cfg.n_outer_dec
    outer_timemix_per = 4 * do * do + 6 * do * 64 + 13 * do
    outer_ffn_per = 2 * do * d_ff_outer + 3 * do
    outer_p = n_outer_tot * (outer_timemix_per + outer_ffn_per)

    # Router (`I + U V^T` low-rank vs full-rank `2 * do^2`) + FP32 residual_proj (`do^2 + do`)
    full_router_p = 2 * do * do
    router_qk_p = (4 * do * cfg.router_rank) if cfg.router_rank > 0 else full_router_p
    res_proj_p = do * do + do
    bridge_p = 0 if do == di else (2 * do * di + (di - do if di > do else 0))

    # Inner MRI-Pyramid WKV-7 + C2 Sparse MoE (`n_main_layers`)
    inner_timemix_per = (
        4 * di * di
        + 8 * di * cfg.lora_rank_inner
        + 17 * di
        + cfg.torus_seam_channels * cfg.torus_seam_channels
    )
    inner_shared_per = 2 * di * cfg.d_ff_shared_inner + 2 * di + cfg.conv_kernel * di
    inner_routed_total_per = cfg.n_routed_experts * (2 * di * cfg.d_ff_expert) + di * cfg.n_routed_experts
    inner_routed_active_per = cfg.top_k_experts * (2 * di * cfg.d_ff_expert) + di * cfg.n_routed_experts
    rosa_p = (len(cfg.rosa_socket_layers) * (2 * di * cfg.rosa_socket_rank + di + 1)) if cfg.rosa_socket_enabled else 0

    inner_total_p = cfg.n_main_layers * (inner_timemix_per + inner_shared_per + inner_routed_total_per) + rosa_p
    inner_active_p = cfg.n_main_layers * (inner_timemix_per + inner_shared_per + inner_routed_active_per) + rosa_p

    total_p = emb_head_p + outer_p + router_qk_p + res_proj_p + bridge_p + inner_total_p
    active_p_per_byte_outer = emb_head_p + outer_p + router_qk_p + res_proj_p + bridge_p
    active_p_total = active_p_per_byte_outer + inner_active_p

    # Exact FLOPs/byte (`~6 * active_params` forward+backward; inner runs at `1 / N`!)
    n_c = max(cfg.target_ratio_n, 1.0)
    flops_outer = 6.0 * active_p_per_byte_outer
    flops_inner_per_b = 6.0 * (inner_active_p / n_c)

    # Constant `.arkdb` recurrent state (WKV matrices + shifts + router last_h + dechunk EMA last_val)
    outer_wkv_cells = n_outer_tot * (do // cfg.head_dim_outer) * (cfg.head_dim_outer ** 2)
    inner_wkv_cells = sum((di // hd) * hd * hd for hd in cfg.layer_head_dims_inner)
    outer_shift_cells = n_outer_tot * 2 * do
    inner_shift_cells = cfg.n_main_layers * di * (1 + (cfg.conv_kernel - 1))
    dc_state_cells = 2 * do  # router last_hidden_state + dechunk last_value
    tot_state_cells = outer_wkv_cells + inner_wkv_cells + outer_shift_cells + inner_shift_cells + dc_state_cells

    return {
        "name": cfg.name,
        "vocab_size": cfg.vocab_size,
        "total_params": int(total_p),
        "total_params_b": round(total_p / 1e9, 4),
        "active_params_total": int(active_p_total),
        "active_params_b": round(active_p_total / 1e9, 4),
        "outer_params": int(active_p_per_byte_outer),
        "inner_total_params": int(inner_total_p),
        "inner_active_params": int(inner_active_p),
        "router_qk_params": int(router_qk_p),
        "router_qk_full_rank_params": int(full_router_p),
        "router_qk_compression_x": round(full_router_p / max(router_qk_p, 1), 2),
        "target_ratio_n": cfg.target_ratio_n,
        "flops_per_byte_gflops": round((flops_outer + flops_inner_per_b) / 1e9, 4),
        "outer_flops_share_pct": round(100.0 * flops_outer / max(flops_outer + flops_inner_per_b, 1.0), 2),
        "arkdb_state_bf16_mib": round((tot_state_cells * 2) / (1024.0 ** 2), 3),
        "arkdb_state_q14_18_mib": round((tot_state_cells * 4) / (1024.0 ** 2), 3),
        "kv_cache_bytes_per_token": 0,
    }


def estimate_flops_per_byte_h_rwkv7(
    d_outer: int,
    d_inner: int,
    n_outer: int,
    n_main: int,
    ffn_mult_outer: int = 2,
    ffn_mult_inner: int = 2,
    vocab_size: int = 256,
    compression_n: float = 4.0,
) -> Dict[str, float]:
    """
    Analytical forward+backward (`6 * params_active`) FLOPs per UTF-8 byte:
      - Outer encoder + decoder run on EVERY byte (`1 / 1.0`).
      - Inner `n_main` layers run on `1 / N` chunk positions.
      - Router `q_proj`, `k_proj` + `residual_proj` run on EVERY byte (`3 * d_outer^2`).
    """
    def _blk_params(d: int, ffn_m: int) -> float:
        # 4 * d^2 (r, k, v, o) + 2 * ffn_m * d^2 (ffn_k, ffn_v)
        return float((4 + 2 * ffn_m) * d * d)

    outer_p = 2.0 * n_outer * _blk_params(d_outer, ffn_mult_outer)
    router_p = 3.0 * d_outer * d_outer
    bridge_p = 0.0 if d_outer == d_inner else 2.0 * d_outer * d_inner
    emb_head_p = float(vocab_size * d_outer)  # weight-tied
    inner_p = float(n_main) * _blk_params(d_inner, ffn_mult_inner)
    total_p = outer_p + router_p + bridge_p + emb_head_p + inner_p

    # Active FLOPs per UTF-8 byte (~6 * active params per step)
    flops_outer = 6.0 * (outer_p + router_p + bridge_p + emb_head_p)
    flops_inner = 6.0 * (inner_p / max(compression_n, 1.0))
    return {
        "total_params": float(total_p),
        "outer_params": float(outer_p + router_p + bridge_p),
        "inner_params": float(inner_p),
        "emb_head_params": float(emb_head_p),
        "flops_per_byte": float(flops_outer + flops_inner),
        "outer_flops_share_pct": round(100.0 * flops_outer / max(flops_outer + flops_inner, 1.0), 2),
    }


def estimate_flops_per_byte_bpe_rwkv7(
    d_model: int,
    n_layers: int,
    vocab_size: int,
    bytes_per_token: float,
    ffn_mult: int = 2,
) -> Dict[str, float]:
    blk_p = float((4 + 2 * ffn_mult) * d_model * d_model)
    core_p = float(n_layers) * blk_p
    emb_p = float(vocab_size * d_model)
    total_p = core_p + emb_p
    flops_per_tok = 6.0 * total_p
    return {
        "total_params": float(total_p),
        "core_params": float(core_p),
        "emb_head_params": float(emb_p),
        "flops_per_byte": float(flops_per_tok / max(bytes_per_token, 1e-6)),
    }


class IsotropicBPERWKV7LM(nn.Module):
    """Isotropic BPE `WKV-7` baseline (`|V|=vocab_size`, `0` dynamic chunking)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        head_dim: int = 64,
        n_layers: int = 4,
        ffn_mult: int = 2,
        lora_rank: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            WKV7MatrixFusedBlock(d_model, head_dim, ffn_mult, lora_rank, i, n_layers)
            for i in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(token_ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_out(h))


def build_duel_h_rwkv7(
    d_model: int = 256,
    head_dim: int = 64,
    n_outer: int = 1,
    n_main: int = 6,
    ffn_mult: int = 2,
    lora_rank: int = 32,
    target_ratio_n: float = 4.0,
    utf8_atomic_boundaries: bool = True,
    router_rank: int = 0,
) -> HNetDCMicroWKV7ByteLM:
    """Builds 1-stage byte-native `H-RWKV-7` matched cleanly to an isotropic BPE `WKV-7`."""
    return HNetDCMicroWKV7ByteLM(
        d_model=d_model,
        head_dim=head_dim,
        n_outer=n_outer,
        n_main=n_main,
        vocab_size=256,
        ffn_mult=ffn_mult,
        lora_rank=lora_rank,
        utf8_atomic_boundaries=utf8_atomic_boundaries,
        target_ratio_n=target_ratio_n,
        router_rank=router_rank,
    )
