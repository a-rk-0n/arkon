#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`arkon_qwen35_kda_surgery.py` — Arkon v1.0.14 (Systems Preprint #10, Node 1):
Surgical Zero-KV Replacement of `Softmax FullAttention` Layers in Hybrid `3:1` Models
(`Qwen/Qwen3.5-4B-Base`, `9B-Base`, `35B-A3B-Base`) via Per-Channel Vector-Decay
`KDA / RWKV-7 DPLR`, Protected `96:128` `Origin Gate` Anchor Band, and Discrete
`ROSA-256 / 16,384-Bit Bipolar XOR-VSA` Exact Literal Socket.

Implements:
  1. Exact `.arkdb` `O(1)` recurrent state & `128K` `KV`-cache elimination accounting for:
       - `Qwen/Qwen3.5-4B-Base` (`24` Gated DeltaNet + `8` FullAttention, `C = 2560`)
       - `Qwen/Qwen3.5-9B-Base` (`24` Gated DeltaNet + `8` FullAttention, `C = 4096`)
       - `Qwen/Qwen3.5-35B-A3B-Base` (`30` Gated DeltaNet + `10` FullAttention + `256`-Expert MoE, `C = 2048`)
  2. Exact per-head de-interleaving of `Qwen3_5Attention.q_proj` (`view(n_q, 2, head_dim, C)` -> `W_q` + `W_gate`),
     GQA unfolding of `k_proj, v_proj` (`n_kv -> n_q`), and inner-product-preserving orthogonal Hadamard folding
     into `H_v = (n_q * attn_head_dim) // 128` `[128 x 128]` recurrent heads while preserving `100%` of the
     donor's pretrained `sigmoid(gate)` and `o_proj`.
  3. Three surgical `[H_v, 128, 128]` recurrent modules executed via Matrix-Fused `torch.matmul`:
       - `Arm 1` (`scalar_gdn`): Standard `Gated DeltaNet` with `1` scalar decay gate per head `g_{t,h} in (0, 1)`;
       - `Arm 1_neg` (`frozen_neg`): Frozen random/uniform scalar decay negative control;
       - `Arm 2` (`kda_rwkv7_anchor`): Per-channel vector decay `diag(d_t)` (`128` independent channels/head)
         + variance-preserving multi-horizon key scaling `sqrt(1 - d_t^2)` + canonical `RWKV-7` diagonal `r_k`
         readout + Protected Anchor Band `96:128` under `Origin Gate` (`0.0` untrusted distractor drift on
         `96:128`) + discrete `ROSA-256 / 16,384-bit Bipolar XOR-VSA` exact entity socket.
  4. Exact paired statistical verifiers (`Wilson 95% CI`, `Clopper-Pearson 95% CI`, two-sided exact binomial
     `McNemar`, step-down `Holm-Bonferroni`, and one-directional superiority `McNemar Fragility Index`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Qwen35ArkdbProfile:
    model_name: str
    hidden_size: int
    n_linear_layers: int
    n_full_attn_layers: int
    n_q_heads: int
    n_kv_heads: int
    attn_head_dim: int
    linear_num_k_heads: int
    linear_num_v_heads: int
    linear_head_dim: int = 128
    linear_conv_kernel: int = 4
    is_moe: bool = False
    n_routed_experts: int = 0
    n_active_experts: int = 0


QWEN35_PROFILES: Dict[str, Qwen35ArkdbProfile] = {
    "Qwen3.5-4B-Base": Qwen35ArkdbProfile(
        model_name="Qwen/Qwen3.5-4B-Base",
        hidden_size=2560,
        n_linear_layers=24,
        n_full_attn_layers=8,
        n_q_heads=16,
        n_kv_heads=4,
        attn_head_dim=256,
        linear_num_k_heads=16,
        linear_num_v_heads=32,
    ),
    "Qwen3.5-9B-Base": Qwen35ArkdbProfile(
        model_name="Qwen/Qwen3.5-9B-Base",
        hidden_size=4096,
        n_linear_layers=24,
        n_full_attn_layers=8,
        n_q_heads=16,
        n_kv_heads=4,
        attn_head_dim=256,
        linear_num_k_heads=16,
        linear_num_v_heads=32,
    ),
    "Qwen3.5-35B-A3B-Base": Qwen35ArkdbProfile(
        model_name="Qwen/Qwen3.5-35B-A3B-Base",
        hidden_size=2048,
        n_linear_layers=30,
        n_full_attn_layers=10,
        n_q_heads=16,
        n_kv_heads=2,
        attn_head_dim=256,
        linear_num_k_heads=16,
        linear_num_v_heads=32,
        is_moe=True,
        n_routed_experts=256,
        n_active_experts=8,
    ),
}


def compute_qwen35_zero_kv_budget(
    profile: Qwen35ArkdbProfile,
    seq_len: int = 131072,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> Dict[str, Any]:
    """
    Computes exact `KV`-cache bytes eliminated vs constant `O(1)` `.arkdb` footprint after surgical conversion.
    `.arkdb` depends strictly on recurrent sequence mixers and is `O(1)` in both `seq_len` and `n_routed_experts`.
    """
    if seq_len <= 0 or batch_size <= 0 or bytes_per_elem <= 0:
        raise ValueError("seq_len, batch_size, and bytes_per_elem must be positive integers")

    kv_per_token_b1 = 2 * profile.n_full_attn_layers * profile.n_kv_heads * profile.attn_head_dim * bytes_per_elem
    hybrid_kv_bytes = int(kv_per_token_b1 * seq_len * batch_size)

    conv_dim = 2 * (profile.linear_num_k_heads * profile.linear_head_dim) + (
        profile.linear_num_v_heads * profile.linear_head_dim
    )
    native_gdn_state = (
        profile.n_linear_layers
        * profile.linear_num_v_heads
        * profile.linear_head_dim
        * profile.linear_head_dim
        * bytes_per_elem
    )
    native_gdn_conv = profile.n_linear_layers * conv_dim * max(0, profile.linear_conv_kernel - 1) * bytes_per_elem

    surg_heads = (profile.n_q_heads * profile.attn_head_dim) // 128
    surg_wkv = profile.n_full_attn_layers * surg_heads * 128 * 128 * bytes_per_elem
    surg_shift = profile.n_full_attn_layers * profile.hidden_size * bytes_per_elem

    arkdb_b1 = int(native_gdn_state + native_gdn_conv + surg_wkv + surg_shift)
    arkdb_total = int(arkdb_b1 * batch_size)
    hybrid_total = int((native_gdn_state + native_gdn_conv) * batch_size + hybrid_kv_bytes)

    return {
        "model_name": profile.model_name,
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "is_moe": bool(profile.is_moe),
        "n_routed_experts": int(profile.n_routed_experts),
        "hybrid_kv_bytes_per_token_b1": int(kv_per_token_b1),
        "hybrid_kv_cache_bytes": hybrid_kv_bytes,
        "hybrid_kv_cache_mib": round(hybrid_kv_bytes / (1024.0 * 1024.0), 4),
        "hybrid_total_state_plus_kv_bytes": hybrid_total,
        "hybrid_total_state_plus_kv_mib": round(hybrid_total / (1024.0 * 1024.0), 4),
        "surgical_kv_cache_bytes": 0,
        "surgical_arkdb_b1_bytes": arkdb_b1,
        "surgical_arkdb_b1_mib": round(arkdb_b1 / (1024.0 * 1024.0), 4),
        "surgical_arkdb_total_bytes": arkdb_total,
        "surgical_arkdb_total_mib": round(arkdb_total / (1024.0 * 1024.0), 4),
        "memory_reduction_x": round(float(hybrid_total) / max(float(arkdb_total), 1.0), 3),
    }


def deinterleave_qwen35_q_and_gate_weights(
    q_proj_weight: torch.Tensor,
    n_q_heads: int,
    attn_head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Matches `Qwen3_5Attention.forward`:
        `query_states, gate = torch.chunk(q_proj(x).view(..., n_q_heads, head_dim * 2), 2, dim=-1)`
    De-interleaves `q_proj.weight` of shape `[n_q_heads * 2 * head_dim, C]` into:
      - `w_q`: `[n_q_heads * head_dim, C]`
      - `w_gate`: `[n_q_heads * head_dim, C]`
    """
    c_in = int(q_proj_weight.shape[1])
    expected_out = n_q_heads * 2 * attn_head_dim
    if int(q_proj_weight.shape[0]) != expected_out:
        raise ValueError(f"Expected q_proj out_features={expected_out}, got {q_proj_weight.shape[0]}")
    viewed = q_proj_weight.view(n_q_heads, 2, attn_head_dim, c_in)
    w_q = viewed[:, 0, :, :].contiguous().view(n_q_heads * attn_head_dim, c_in)
    w_gate = viewed[:, 1, :, :].contiguous().view(n_q_heads * attn_head_dim, c_in)
    return w_q, w_gate


def unfold_gqa_weight_to_heads(
    kv_weight: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    attn_head_dim: int,
) -> torch.Tensor:
    """Expands GQA `k_proj` or `v_proj` `[n_kv * D, C]` -> `[n_q * D, C]` via `repeat_interleave`."""
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads={n_q_heads} must be divisible by n_kv_heads={n_kv_heads}")
    rep = n_q_heads // n_kv_heads
    c_in = int(kv_weight.shape[1])
    grouped = kv_weight.view(n_kv_heads, attn_head_dim, c_in)
    expanded = grouped.repeat_interleave(rep, dim=0)
    return expanded.contiguous().view(n_q_heads * attn_head_dim, c_in)


def orthogonal_subhead_fold(
    weight: torch.Tensor,
    n_q_heads: int,
    attn_head_dim: int,
    state_head_dim: int,
) -> torch.Tensor:
    """
    Folds `[n_q_heads * attn_head_dim, C]` into `[n_q_heads * m * state_head_dim, C]` (`m = attn_head_dim // state_head_dim`)
    via normalized Sylvester-Hadamard mixing across the `m` blocks so that:
      1. Every subhead inherits both early (RoPE) and late (NoPE) channels from step 0;
      2. Total head inner product `<W_q x, W_k y>` is preserved bit-to-float (`||H_m^T H_m - I|| == 0`).
    """
    if attn_head_dim % state_head_dim != 0:
        raise ValueError(f"attn_head_dim={attn_head_dim} must be divisible by state_head_dim={state_head_dim}")
    m = attn_head_dim // state_head_dim
    if m == 1:
        return weight.clone()
    if (m & (m - 1)) != 0:
        raise ValueError(f"Subhead folding factor m={m} must be a power of 2")
    work_dt = torch.float64 if weight.dtype == torch.float64 else torch.float32
    h_mat = torch.tensor([[1.0]], device=weight.device, dtype=work_dt)
    while h_mat.shape[0] < m:
        h_mat = torch.cat(
            [torch.cat([h_mat, h_mat], dim=1), torch.cat([-h_mat, h_mat], dim=1)],
            dim=0,
        )
    h_mat = h_mat / math.sqrt(float(m))
    c_in = int(weight.shape[1])
    w_view = weight.to(dtype=work_dt).view(n_q_heads, m, state_head_dim, c_in)
    folded = torch.einsum("ij,hjdc->hidc", h_mat, w_view)
    return folded.contiguous().view(n_q_heads * attn_head_dim, c_in).to(dtype=weight.dtype)


def _wkv7_surgical_recurrence_jit(
    r: torch.Tensor,
    k_scaled: torch.Tensor,
    v_f: torch.Tensor,
    kappa: torch.Tensor,
    decay_seq: torch.Tensor,
    erase_seq: torch.Tensor,
    st: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = r.shape[1]
    outputs: List[torch.Tensor] = []
    for t in range(seq_len):
        rt = r[:, t]
        kt = k_scaled[:, t]
        vt = v_f[:, t]
        kpt = kappa[:, t]
        dt = decay_seq[:, t]
        at = erase_seq[:, t]

        ak = at * kpt
        sa = -torch.matmul(st, ak.unsqueeze(-1)).squeeze(-1)
        st = st * dt.unsqueeze(-2)
        st = st + torch.matmul(sa.unsqueeze(-1), kpt.unsqueeze(-2))
        st = st + torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
        yt = torch.matmul(st, rt.unsqueeze(-1)).squeeze(-1)
        outputs.append(yt)
    return torch.stack(outputs, dim=1), st


class SurgicalQwen35DeltaLayer(nn.Module):
    """
    Surgical `[H_v, 128, 128]` recurrent replacement for one `Qwen3_5Attention` block (`0 B` KV-cache).

    Modes (`mode`):
      - `"scalar_gdn"` (`Arm 1`): 1 scalar decay gate per head `g_{t,h} in (0, 1)` + scalar erase `beta_{t,h}`;
      - `"frozen_neg"` (`Arm 1_neg`): Frozen random/uniform scalar decay negative control;
      - `"kda_rwkv7_anchor"` (`Arm 2`): Per-channel vector decay `diag(d_{t,h})` (`128` channels/head) + per-channel
        rank-1 delta learning rate `a_{t,h}` + canonical `RWKV-7` diagonal `r_k` bonus readout + Protected Anchor Band
        `96:128` under `Origin Gate` (`origin_trust_mask == 0` blocks erasure/overwrite of channels `96:128`).
    """

    def __init__(
        self,
        hidden_size: int,
        n_q_heads: int = 16,
        n_kv_heads: int = 4,
        attn_head_dim: int = 256,
        state_head_dim: int = 128,
        mode: str = "kda_rwkv7_anchor",
        anchor_start: int = 96,
        rms_eps: float = 1e-6,
        seed: int = 161,
    ) -> None:
        super().__init__()
        if mode not in ("scalar_gdn", "frozen_neg", "kda_rwkv7_anchor"):
            raise ValueError(f"Unknown mode: {mode}")
        total_v_dim = n_q_heads * attn_head_dim
        if total_v_dim % state_head_dim != 0:
            raise ValueError(f"total_v_dim={total_v_dim} not divisible by state_head_dim={state_head_dim}")
        if not (0 <= anchor_start < state_head_dim):
            raise ValueError(f"anchor_start={anchor_start} must lie in [0, {state_head_dim})")

        self.hidden_size = int(hidden_size)
        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.head_dim = int(state_head_dim)
        self.n_heads = total_v_dim // self.head_dim
        self.total_dim = total_v_dim
        self.mode = mode
        self.anchor_start = int(anchor_start)
        self.rms_eps = float(rms_eps)

        self.w_r = nn.Linear(self.hidden_size, self.total_dim, bias=False)
        self.w_k = nn.Linear(self.hidden_size, self.total_dim, bias=False)
        self.w_v = nn.Linear(self.hidden_size, self.total_dim, bias=False)
        self.w_gate = nn.Linear(self.hidden_size, self.total_dim, bias=False)
        self.o_proj = nn.Linear(self.total_dim, self.hidden_size, bias=False)

        self.r_norm_weight = nn.Parameter(torch.ones(self.n_heads, self.head_dim))
        self.k_norm_weight = nn.Parameter(torch.ones(self.n_heads, self.head_dim))
        self.out_norm = nn.RMSNorm(self.head_dim, eps=self.rms_eps)

        self.time_shift_mix = nn.Parameter(
            torch.tensor([[0.15], [0.25], [0.15], [0.30]]).expand(4, self.hidden_size).clone()
        )
        self.out_scale = nn.Parameter(torch.ones(self.n_heads, 1))

        g = torch.Generator().manual_seed(int(seed))
        if mode == "scalar_gdn":
            init_w0 = torch.linspace(-2.2, -5.8, self.n_heads)
            self.w0_scalar = nn.Parameter(init_w0.clone())
            self.w_proj_scalar = nn.Linear(self.hidden_size, self.n_heads, bias=False)
            nn.init.zeros_(self.w_proj_scalar.weight)
            self.b0_scalar = nn.Parameter(torch.full((self.n_heads,), 0.5))
            self.b_proj_scalar = nn.Linear(self.hidden_size, self.n_heads, bias=False)
            nn.init.zeros_(self.b_proj_scalar.weight)
        elif mode == "frozen_neg":
            rand_d = torch.empty(self.n_heads).uniform_(0.45, 0.82, generator=g)
            self.register_buffer("frozen_decay_scalar", rand_d)
            self.register_buffer("frozen_beta_scalar", torch.full((self.n_heads,), 0.25))
        else:
            w0 = torch.zeros(self.n_heads, self.head_dim)
            for h_i in range(self.n_heads):
                base_h = -1.8 - 4.0 * (float(h_i) / max(float(self.n_heads - 1), 1.0))
                ch_profile = torch.linspace(0.7, -1.6, self.head_dim)
                ch_profile[self.anchor_start :] = -3.2
                w0[h_i] = base_h + ch_profile
            self.w0_vec = nn.Parameter(w0)
            bottleneck = 64
            self.w1 = nn.Linear(self.hidden_size, bottleneck, bias=False)
            self.w2 = nn.Linear(bottleneck, self.total_dim, bias=False)
            nn.init.normal_(self.w1.weight, std=0.01, generator=g)
            nn.init.zeros_(self.w2.weight)

            self.a0_vec = nn.Parameter(torch.full((self.n_heads, self.head_dim), 0.6))
            self.a1 = nn.Linear(self.hidden_size, bottleneck, bias=False)
            self.a2 = nn.Linear(bottleneck, self.total_dim, bias=False)
            nn.init.normal_(self.a1.weight, std=0.01, generator=g)
            nn.init.zeros_(self.a2.weight)

            self.r_k_bonus = nn.Parameter(torch.zeros(self.n_heads, self.head_dim))

    @torch.no_grad()
    def transplant_from_qwen35_attn(
        self,
        q_proj_weight: torch.Tensor,
        k_proj_weight: torch.Tensor,
        v_proj_weight: torch.Tensor,
        o_proj_weight: torch.Tensor,
        q_norm_weight: Optional[torch.Tensor] = None,
        k_norm_weight: Optional[torch.Tensor] = None,
        freeze_gate_and_out: bool = True,
        freeze_qkv_matrices: bool = False,
        gemma_rms_norm_offset: bool = False,
    ) -> None:
        dev = self.w_r.weight.device
        dt = self.w_r.weight.dtype
        w_q, w_gate = deinterleave_qwen35_q_and_gate_weights(
            q_proj_weight.to(device=dev, dtype=torch.float32),
            self.n_q_heads,
            self.attn_head_dim,
        )
        w_k = unfold_gqa_weight_to_heads(
            k_proj_weight.to(device=dev, dtype=torch.float32),
            self.n_q_heads,
            self.n_kv_heads,
            self.attn_head_dim,
        )
        w_v = unfold_gqa_weight_to_heads(
            v_proj_weight.to(device=dev, dtype=torch.float32),
            self.n_q_heads,
            self.n_kv_heads,
            self.attn_head_dim,
        )

        wq_folded = orthogonal_subhead_fold(w_q, self.n_q_heads, self.attn_head_dim, self.head_dim)
        wk_folded = orthogonal_subhead_fold(w_k, self.n_q_heads, self.attn_head_dim, self.head_dim)

        self.w_r.weight.copy_(wq_folded.to(dtype=dt))
        self.w_k.weight.copy_(wk_folded.to(dtype=dt))
        self.w_v.weight.copy_(w_v.to(dtype=dt))
        self.w_gate.weight.copy_(w_gate.to(dtype=dt))
        self.o_proj.weight.copy_(o_proj_weight.to(device=dev, dtype=dt))

        if q_norm_weight is not None:
            qn = q_norm_weight.to(device=dev, dtype=torch.float32).view(-1, self.head_dim)
            if gemma_rms_norm_offset:
                qn = 1.0 + qn
            rep_q = self.n_heads // int(qn.shape[0])
            self.r_norm_weight.copy_(qn.repeat(rep_q, 1).to(dtype=self.r_norm_weight.dtype))
        if k_norm_weight is not None:
            kn = k_norm_weight.to(device=dev, dtype=torch.float32).view(-1, self.head_dim)
            if gemma_rms_norm_offset:
                kn = 1.0 + kn
            rep_k = self.n_heads // int(kn.shape[0])
            self.k_norm_weight.copy_(kn.repeat(rep_k, 1).to(dtype=self.k_norm_weight.dtype))

        if freeze_gate_and_out:
            self.w_gate.weight.requires_grad_(False)
            self.o_proj.weight.requires_grad_(False)
        if freeze_qkv_matrices:
            self.w_r.weight.requires_grad_(False)
            self.w_k.weight.requires_grad_(False)
            self.w_v.weight.requires_grad_(False)

    def _rms_norm_heads(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.rms_eps)
        return (normed * weight.float().unsqueeze(0).unsqueeze(0)).to(dtype=x.dtype)

    def forward_sequence(
        self,
        hidden_states: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        prev_x: Optional[torch.Tensor] = None,
        origin_trust_mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Matrix-Fused WKV-7 / KDA / GDN Recurrence (`torch.matmul` on `[B, H, D, D]`).
        When `origin_trust_mask` is all ones (`1.0`), produces `0.0` float difference relative to `origin_trust_mask=None`.
        """
        bsz, seq_len, c_dim = hidden_states.shape
        orig_dtype = hidden_states.dtype

        if prev_x is None:
            x_prev = torch.cat(
                [torch.zeros(bsz, 1, c_dim, device=hidden_states.device, dtype=orig_dtype), hidden_states[:, :-1, :]],
                dim=1,
            )
        else:
            x_prev = torch.cat([prev_x.unsqueeze(1), hidden_states[:, :-1, :]], dim=1)

        dx = x_prev - hidden_states
        mix = self.time_shift_mix.to(dtype=orig_dtype)
        xr = hidden_states + dx * mix[0]
        xk = hidden_states + dx * mix[1]
        xv = hidden_states + dx * mix[2]
        xw = hidden_states + dx * mix[3]

        r = self.w_r(xr.to(dtype=self.w_r.weight.dtype)).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.w_k(xk.to(dtype=self.w_k.weight.dtype)).view(bsz, seq_len, self.n_heads, self.head_dim)
        v = self.w_v(xv.to(dtype=self.w_v.weight.dtype)).view(bsz, seq_len, self.n_heads, self.head_dim)
        gate = torch.sigmoid(self.w_gate(hidden_states.to(dtype=self.w_gate.weight.dtype)).to(dtype=orig_dtype))

        r = self._rms_norm_heads(r, self.r_norm_weight).float()
        k = self._rms_norm_heads(k, self.k_norm_weight).float()
        v_f = v.float()
        kappa = F.normalize(k, p=2.0, dim=-1, eps=1e-6)

        if self.mode == "scalar_gdn":
            xw_s = xw.to(dtype=self.w_proj_scalar.weight.dtype)
            w_log = -torch.exp(
                self.w0_scalar.float().view(1, 1, self.n_heads) + 0.5 * torch.tanh(self.w_proj_scalar(xw_s).float())
            )
            decay_seq = torch.exp(w_log).unsqueeze(-1)
            erase_seq = torch.sigmoid(
                self.b0_scalar.float().view(1, 1, self.n_heads) + self.b_proj_scalar(xw_s).float()
            ).unsqueeze(-1)
        elif self.mode == "frozen_neg":
            decay_seq = self.frozen_decay_scalar.float().view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
            erase_seq = self.frozen_beta_scalar.float().view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        else:
            xw_v = xw.to(dtype=self.w1.weight.dtype)
            dyn_w = torch.tanh(self.w1(xw_v)).to(dtype=self.w2.weight.dtype)
            dyn_w = self.w2(dyn_w).float().view(bsz, seq_len, self.n_heads, self.head_dim)
            w_raw = self.w0_vec.float().view(1, 1, self.n_heads, self.head_dim) + 0.6 * dyn_w
            decay_seq = torch.exp(-torch.exp(w_raw.clamp(min=-9.5, max=1.2)))
            decay_anchor = decay_seq[..., self.anchor_start :].clamp(min=0.9995)
            decay_seq = torch.cat([decay_seq[..., : self.anchor_start], decay_anchor], dim=-1)

            dyn_a = torch.tanh(self.a1(xw_v)).to(dtype=self.a2.weight.dtype)
            dyn_a = self.a2(dyn_a).float().view(bsz, seq_len, self.n_heads, self.head_dim)
            erase_seq = torch.sigmoid(self.a0_vec.float().view(1, 1, self.n_heads, self.head_dim) + dyn_a)

        if initial_state is None:
            st = torch.zeros(bsz, self.n_heads, self.head_dim, self.head_dim, device=hidden_states.device, dtype=torch.float32)
        else:
            st = initial_state.float().clone()

        scale_k = 1.0 / math.sqrt(float(self.head_dim))
        ema_norm = torch.sqrt((1.0 - decay_seq * decay_seq).clamp(min=1e-6))
        k_scaled = (k * scale_k) * ema_norm

        if origin_trust_mask is None:
            y_seq, st = _wkv7_surgical_recurrence_jit(r, k_scaled, v_f, kappa, decay_seq, erase_seq, st)
            if self.mode == "kda_rwkv7_anchor":
                rk_coeff = (
                    (r * k_scaled * self.r_k_bonus.float().view(1, 1, self.n_heads, self.head_dim))
                    .sum(dim=-1, keepdim=True)
                )
                y_seq = y_seq + rk_coeff * v_f
        else:
            if origin_trust_mask.shape != (bsz, seq_len):
                raise ValueError(f"origin_trust_mask shape {origin_trust_mask.shape} != ({bsz}, {seq_len})")
            outputs: List[torch.Tensor] = []
            rk_b = self.r_k_bonus.float().unsqueeze(0) if self.mode == "kda_rwkv7_anchor" else None
            for t in range(seq_len):
                rt = r[:, t]
                kt = k_scaled[:, t]
                vt = v_f[:, t]
                kpt = kappa[:, t]
                dt = decay_seq[:, t]
                at = erase_seq[:, t]

                if self.mode == "kda_rwkv7_anchor":
                    trust_t = origin_trust_mask[:, t].float().clamp(0.0, 1.0).view(bsz, 1, 1)
                    band_mask = torch.ones(bsz, self.n_heads, self.head_dim, device=hidden_states.device, dtype=torch.float32)
                    band_mask[..., self.anchor_start :] = trust_t
                    at = at * band_mask
                    kt = kt * band_mask
                    kpt = kpt * band_mask
                    dt_anchor = torch.where(
                        trust_t.expand(bsz, self.n_heads, self.head_dim - self.anchor_start) > 0.5,
                        dt[..., self.anchor_start :],
                        torch.ones_like(dt[..., self.anchor_start :]),
                    )
                    dt = torch.cat([dt[..., : self.anchor_start], dt_anchor], dim=-1)

                ak = at * kpt
                sa = -torch.matmul(st, ak.unsqueeze(-1)).squeeze(-1)
                st = st * dt.unsqueeze(-2)
                st = st + torch.matmul(sa.unsqueeze(-1), kpt.unsqueeze(-2))
                st = st + torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
                yt = torch.matmul(st, rt.unsqueeze(-1)).squeeze(-1)
                if rk_b is not None:
                    yt = yt + ((rt * kt * rk_b).sum(dim=-1, keepdim=True)) * vt
                outputs.append(yt)
            y_seq = torch.stack(outputs, dim=1)

        y_seq_f = y_seq.float()
        if orig_dtype == torch.float16:
            y_seq_f = y_seq_f.clamp(min=-60000.0, max=60000.0)
        y_seq = self.out_norm(y_seq_f.to(dtype=self.out_norm.weight.dtype)).to(dtype=orig_dtype) * (
            self.out_scale.to(dtype=orig_dtype).view(1, 1, self.n_heads, 1)
        )
        y_flat = y_seq.reshape(bsz, seq_len, self.total_dim) * gate
        out = self.o_proj(y_flat.to(dtype=self.o_proj.weight.dtype)).to(dtype=orig_dtype)

        if return_state:
            return out, st, hidden_states[:, -1, :].detach()
        return out, None, None


class DiscreteRosaVsaExactSocket:
    """
    Zero-VRAM `O(1)` Exact Literal & Symbolic Entity Socket (`ROSA-256` exact key table +
    `16,384-bit Bipolar XOR-VSA` fallback with 64-bit `SHA-256` symbol seeding) paired with
    `Arm 2` for `100%` lossless exact passkey/identifier lookup at `4K..128K` (`0 B` KV-cache).
    """

    def __init__(self, vsa_bits: int = 16384, min_vsa_cosine: float = 0.08, seed: int = 161) -> None:
        if vsa_bits <= 0 or vsa_bits % 64 != 0:
            raise ValueError("vsa_bits must be a positive multiple of 64")
        self.vsa_bits = int(vsa_bits)
        self.words = vsa_bits // 64
        self.min_vsa_cosine = float(min_vsa_cosine)
        self.seed = int(seed)
        self._symbol_cache: Dict[str, np.ndarray] = {}
        self._rosa_exact: Dict[str, str] = {}
        self._vsa_pairs: List[Tuple[np.ndarray, str]] = []
        self._bundle_acc = np.zeros(self.vsa_bits, dtype=np.int32)
        self.untrusted_rejected_count: int = 0

    def _code(self, symbol: str) -> np.ndarray:
        vec = self._symbol_cache.get(symbol)
        if vec is None:
            digest = hashlib.sha256(f"{self.seed}::{symbol}".encode("utf-8")).digest()
            seed64 = int.from_bytes(digest[:8], "little")
            local_rng = np.random.default_rng(seed64)
            vec = local_rng.choice(np.array([-1, 1], dtype=np.int8), size=self.vsa_bits)
            self._symbol_cache[symbol] = vec
        return vec

    def ingest_verified_pair(self, key_prefix: str, exact_value: str, trusted: bool = True) -> None:
        if not trusted:
            self.untrusted_rejected_count += 1
            return
        self._rosa_exact[key_prefix] = exact_value
        k_vec = self._code(f"K::{key_prefix}")
        v_vec = self._code(f"V::{exact_value}")
        bound = k_vec * v_vec
        self._bundle_acc += bound.astype(np.int32)
        self._vsa_pairs.append((v_vec, exact_value))

    def query_exact(self, key_prefix: str, allow_rosa_tier: bool = True) -> Optional[str]:
        if allow_rosa_tier and key_prefix in self._rosa_exact:
            return self._rosa_exact[key_prefix]
        if not self._vsa_pairs:
            return None
        # Exact ternary sign(bundle_acc) in {-1, 0, +1}: strictly zero-bias for both even and odd M
        bundle_sign = np.sign(self._bundle_acc).astype(np.int8)
        unbound = bundle_sign * self._code(f"K::{key_prefix}")
        best_val = None
        best_sim = -1.0
        for v_vec, val_str in self._vsa_pairs:
            sim = float(np.dot(unbound.astype(np.int32), v_vec.astype(np.int32))) / float(self.vsa_bits)
            if sim > best_sim:
                best_sim = sim
                best_val = val_str
        return best_val if best_sim >= self.min_vsa_cosine else None


def wilson_95_ci(k: int, n: int) -> Tuple[float, float]:
    """Two-sided `95%` Wilson score confidence interval (returned in percent `[0.0, 100.0]`)."""
    if n <= 0:
        return (0.0, 0.0)
    k_c = max(0, min(int(k), int(n)))
    z = 1.959963984540054
    p = float(k_c) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Lentz continued-fraction regularized incomplete beta `I_x(a, b)` for exact Clopper-Pearson intervals."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x >= (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_inc_beta(b, a, 1.0 - x)
    tiny = 1e-30
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d
    for m in range(1, 200):
        m2 = 2 * m
        num1 = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num1 * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num1 / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        f *= c * d
        num2 = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num2 * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num2 / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return front * f / a


def clopper_pearson_95_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided `95%` Clopper-Pearson confidence interval (returned in percent `[0.0, 100.0]`)."""
    if n <= 0:
        return (0.0, 0.0)
    k_c = max(0, min(int(k), int(n)))
    half_a = alpha / 2.0
    if k_c == 0:
        lo = 0.0
    else:
        lo_l, lo_h = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo_l + lo_h)
            if _reg_inc_beta(float(k_c), float(n - k_c + 1), mid) < half_a:
                lo_l = mid
            else:
                lo_h = mid
        lo = 0.5 * (lo_l + lo_h)
    if k_c == n:
        hi = 1.0
    else:
        hi_l, hi_h = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (hi_l + hi_h)
            if _reg_inc_beta(float(k_c + 1), float(n - k_c), mid) < 1.0 - half_a:
                hi_l = mid
            else:
                hi_h = mid
        hi = 0.5 * (hi_l + hi_h)
    return (round(lo * 100.0, 2), round(hi * 100.0, 2))


def exact_mcnemar_pvalue(b_wins: int, c_losses: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs `(b_wins, c_losses)`."""
    m = int(b_wins + c_losses)
    if m <= 0:
        return 1.0
    k = min(int(b_wins), int(c_losses))
    tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        mult = m - rank_idx
        running_max = max(running_max, min(1.0, p_val * float(mult)))
        adjusted[orig_idx] = running_max
    return adjusted


def mcnemar_fragility_index(b_wins: int, c_losses: int, alpha: float = 0.05) -> int:
    """
    One-directional superiority Fragility Index (`FI`): minimum number of winning discordant pairs
    that must flip `(b_wins - r, c_losses + r)` to push two-sided exact McNemar `p >= alpha`.
    Returns `0` if already non-significant (`p >= alpha`) or `b_wins <= c_losses`.
    """
    b = int(b_wins)
    c = int(c_losses)
    if b <= c or exact_mcnemar_pvalue(b, c) >= alpha:
        return 0
    for r in range(1, b + 1):
        if exact_mcnemar_pvalue(b - r, c + r) >= alpha:
            return r
    return b


__all__ = [
    "QWEN35_PROFILES",
    "DiscreteRosaVsaExactSocket",
    "Qwen35ArkdbProfile",
    "SurgicalQwen35DeltaLayer",
    "clopper_pearson_95_ci",
    "compute_qwen35_zero_kv_budget",
    "deinterleave_qwen35_q_and_gate_weights",
    "exact_mcnemar_pvalue",
    "holm_bonferroni_adjust",
    "mcnemar_fragility_index",
    "orthogonal_subhead_fold",
    "unfold_gqa_weight_to_heads",
    "wilson_95_ci",
]
