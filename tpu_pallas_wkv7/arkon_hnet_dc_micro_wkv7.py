#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7/arkon_hnet_dc_micro_wkv7.py`
=============================================
H-Net Dynamic Chunking (`arXiv:2507.07955v2`, `goombalab/hnet` v1/`LH-Net`)
ported cleanly to **100% pure PyTorch** (`0` `mamba_ssm` dependency!) +
**`RFC-3629 UTF-8` Atomic Boundary Guard** (fixes `LH-Net`'s mid-codepoint
Cyrillic/CJK split flaw!) + **`1-Layer Micro-WKV-7` (`d=512, H=8×64`, `|V|=256/257`)**.

Exact mechanisms preserved from `goombalab/hnet` (`dc.py`, `hnet.py`, `train.py`):
  1. `HNetRoutingModule`: `q_proj`, `k_proj` initialized to `I`,
     `p_t = clamp((1 - cos(q(h_{t-1}), k(h_t))) / 2, 0, 1)`, `p_0 = 1.0`,
     optional `utf8_atomic_boundaries=True` masking continuation bytes `0x80..0xBF`
     to `False` so multi-byte UTF-8 characters are NEVER split mid-character.
  2. `CausalEMADeChunk`: exact causal EMA `z_bar_m = p_m * z_hat_m + (1 - p_m) * z_bar_{m-1}`
     computed via **non-in-place `O(log M)` parallel affine doubling scan** in `FP32`
     (zero `mamba_ssm`, zero `exp/log` underflow, full autograd, exact parity with `.step()`!).
  3. `STE` residual gate: `out * ste_func(selected_probs) + residual_proj(h_enc)` with
     `FP32` zero-initialized `residual_proj`.
  4. `hnet_ratio_loss`: `N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))` (minimized at `F=G=1/N`).
  5. `build_stage_lr_param_groups`: per-stage `lr_multiplier` (e.g. `[3.0, 1.7, 0.9]`),
     `weight_decay=0.0` on biases and normalization scales.
  6. Matrix-fused `WKV-7` DPLR recurrence (`torch.matmul` on `[B, H, D, D]`, Rule #6).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Exact UTF-8 RFC-3629 Lead-Boundary Mask Helper
# ==============================================================================

def compute_utf8_lead_mask_tensor(byte_ids: torch.Tensor) -> torch.Tensor:
    """
    Returns bool tensor of same shape as `byte_ids`:
      `True` iff byte is a valid UTF-8 character start (`(b & 0xC0) != 0x80`),
      with position `0` forced `True` for every batch row.
    """
    is_lead = (byte_ids & 0xC0) != 0x80
    if byte_ids.ndim >= 1 and byte_ids.shape[-1] > 0:
        is_lead = is_lead.clone()
        is_lead[..., 0] = True
    return is_lead


# ==============================================================================
# 2. Pure-PyTorch H-Net Dynamic Chunking Primitives (`0` `mamba_ssm`!)
# ==============================================================================

class _HNetSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def ste_func(x: torch.Tensor) -> torch.Tensor:
    return _HNetSTE.apply(x)


@dataclasses.dataclass
class HNetRoutingOutput:
    boundary_prob: torch.Tensor    # [B, L, 2] = (1 - p, p)
    boundary_mask: torch.Tensor    # [B, L] bool
    selected_probs: torch.Tensor   # [B, L, 1]


class HNetRoutingModule(nn.Module):
    """
    H-Net cosine-similarity router with exact `I` initialization at `step=0` +
    optional **low-rank residual delta** (`I + U @ V`, `V=0` init — inspired by
    Step 6 spectral audit of `cartesia-ai/hnet_1stage_L.pt` top-5 SV
    `[160.08, 57.31, 26.34, 13.41, 3.57]`) + optional RFC-3629 UTF-8 atomic guard.
    """

    def __init__(self, d_model: int, router_rank: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.router_rank = int(router_rank)
        if self.router_rank > 0:
            r = min(self.router_rank, self.d_model)
            self.router_rank = r
            # Residual identity + low-rank adapter: `q(x) = x + (x @ U_q) @ V_q`, exact `I` at step=0!
            self.q_proj = None
            self.k_proj = None
            self.q_u = nn.Linear(self.d_model, r, bias=False)
            self.q_v = nn.Linear(r, self.d_model, bias=False)
            self.k_u = nn.Linear(self.d_model, r, bias=False)
            self.k_v = nn.Linear(r, self.d_model, bias=False)
            nn.init.normal_(self.q_u.weight, std=1.0 / (self.d_model ** 0.5))
            nn.init.normal_(self.k_u.weight, std=1.0 / (self.d_model ** 0.5))
            nn.init.zeros_(self.q_v.weight)
            nn.init.zeros_(self.k_v.weight)
            for p in (self.q_u.weight, self.q_v.weight, self.k_u.weight, self.k_v.weight):
                p._no_reinit = True  # type: ignore[attr-defined]
        else:
            self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            with torch.no_grad():
                self.q_proj.weight.copy_(torch.eye(self.d_model))
                self.k_proj.weight.copy_(torch.eye(self.d_model))
            self.q_proj.weight._no_reinit = True  # type: ignore[attr-defined]
            self.k_proj.weight._no_reinit = True  # type: ignore[attr-defined]
            self.q_u = self.q_v = self.k_u = self.k_v = None

    def _apply_q(self, x: torch.Tensor) -> torch.Tensor:
        if self.router_rank > 0:
            # Compute adapter in caller dtype, return fp32 for cosine stability
            xf = x.float()
            return xf + self.q_v(self.q_u(x)).float()
        return self.q_proj(x).float()  # type: ignore[misc]

    def _apply_k(self, x: torch.Tensor) -> torch.Tensor:
        if self.router_rank > 0:
            xf = x.float()
            return xf + self.k_v(self.k_u(x)).float()
        return self.k_proj(x).float()  # type: ignore[misc]

    def router_param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        utf8_lead_mask: Optional[torch.Tensor] = None,
        utf8_atomic_boundaries: bool = False,
        force_prob_override: Optional[torch.Tensor] = None,
    ) -> HNetRoutingOutput:
        B, L, _ = hidden_states.shape
        if mask is None:
            mask = torch.ones((B, L), dtype=torch.bool, device=hidden_states.device)

        if force_prob_override is not None:
            p = force_prob_override.clamp(0.0, 1.0)
        else:
            q = F.normalize(self._apply_q(hidden_states[:, :-1]), dim=-1, eps=1e-6)
            k = F.normalize(self._apply_k(hidden_states[:, 1:]), dim=-1, eps=1e-6)
            cos_sim = (q * k).sum(dim=-1)
            p_tail = ((1.0 - cos_sim) * 0.5).clamp(0.0, 1.0)
            p = F.pad(p_tail, (1, 0), mode="constant", value=1.0)

        boundary_prob = torch.stack((1.0 - p, p), dim=-1)  # [B, L, 2]
        selected_idx = torch.argmax(boundary_prob, dim=-1)  # [B, L], 1 iff p > 0.5
        boundary_mask = (selected_idx == 1) & mask

        # Guarantee sequence start is always a boundary
        boundary_mask = boundary_mask.clone()
        boundary_mask[:, 0] = mask[:, 0]

        if utf8_atomic_boundaries and utf8_lead_mask is not None:
            allowed = utf8_lead_mask.bool()
            boundary_mask = boundary_mask & allowed
            boundary_mask[:, 0] = mask[:, 0]

        selected_probs = boundary_prob.gather(dim=-1, index=selected_idx.unsqueeze(-1))
        return HNetRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=selected_probs,
        )

    def step(
        self,
        h_t: torch.Tensor,
        last_h: Optional[torch.Tensor],
        has_seen: torch.Tensor,
        is_utf8_lead: Optional[torch.Tensor] = None,
        utf8_atomic_boundaries: bool = False,
    ) -> Tuple[HNetRoutingOutput, torch.Tensor, torch.Tensor]:
        """Single-step streaming router matching `forward()` exactly (`h_t`: [B, D])."""
        B = h_t.shape[0]
        if last_h is None:
            last_h = torch.zeros_like(h_t)
        q = F.normalize(self._apply_q(last_h), dim=-1, eps=1e-6)
        k = F.normalize(self._apply_k(h_t), dim=-1, eps=1e-6)
        cos_sim = (q * k).sum(dim=-1)
        p = ((1.0 - cos_sim) * 0.5).clamp(0.0, 1.0)
        p = torch.where(has_seen, p, torch.ones_like(p))
        bprob = torch.stack((1.0 - p, p), dim=-1)
        bmask = p > 0.5
        bmask = torch.where(has_seen, bmask, torch.ones_like(bmask))
        if utf8_atomic_boundaries and is_utf8_lead is not None:
            bmask = bmask & is_utf8_lead.bool()
        sel_idx = (bprob[..., 1] > 0.5).long().unsqueeze(-1)
        sel_p = bprob.gather(dim=-1, index=sel_idx)
        return (
            HNetRoutingOutput(
                boundary_prob=bprob.unsqueeze(1),
                boundary_mask=bmask.unsqueeze(1),
                selected_probs=sel_p.unsqueeze(1),
            ),
            h_t.detach(),
            torch.ones((B,), dtype=torch.bool, device=h_t.device),
        )


def chunk_gather(
    hidden_states: torch.Tensor,
    boundary_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Packs boundary positions `[B, L, D]` -> `[B, M_max, D]` preserving sequence order.
    Returns `(chunked_h [B, M_max, D], chunk_mask [B, M_max], sorted_indices [B, M_max])`.
    """
    B, L, D = hidden_states.shape
    device = hidden_states.device
    num_tokens = boundary_mask.sum(dim=-1)
    m_max = int(max(int(num_tokens.max().item()), 1))
    token_idx = torch.arange(L, device=device)[None, :] + (~boundary_mask).long() * L
    seq_sorted_indices = torch.argsort(token_idx, dim=1)[:, :m_max]
    chunked_h = torch.gather(
        hidden_states,
        dim=1,
        index=seq_sorted_indices.unsqueeze(-1).expand(-1, -1, D),
    )
    chunk_mask = torch.arange(m_max, device=device)[None, :] < num_tokens[:, None]
    return chunked_h, chunk_mask, seq_sorted_indices


def causal_ema_parallel_scan_fp32(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """
    Exact pure-PyTorch `O(log M)` non-in-place Blelloch/doubling affine scan in `FP32`:
      `y_0 = p_0 * x_0`
      `y_t = (1 - p_t) * y_{t-1} + p_t * x_t`
    Zero `mamba_ssm` dependency, zero `exp/log` underflow, full autograd support!
    Matches sequential `.step()` recurrence to ~`1e-6` FP32.
    """
    a = (1.0 - p.float()).unsqueeze(-1)     # [B, M, 1]
    b = p.float().unsqueeze(-1) * x.float()  # [B, M, D]
    M = x.shape[1]
    stride = 1
    while stride < M:
        # Compose (a_t, b_t) o (a_{t-stride}, b_{t-stride}) = (a_t * a_{t-s}, a_t * b_{t-s} + b_t)
        a_hi = a[:, stride:]
        b_hi = a_hi * b[:, :-stride] + b[:, stride:]
        a_new_hi = a_hi * a[:, :-stride]
        b = torch.cat((b[:, :stride], b_hi), dim=1)
        a = torch.cat((a[:, :stride], a_new_hi), dim=1)
        stride <<= 1
    return b


class CausalEMADeChunk(nn.Module):
    """Pure-PyTorch drop-in replacement for `hnet.modules.dc.DeChunkLayer` (`0` `mamba_ssm`)."""

    def __init__(self, d_model: int, p_eps: float = 1e-4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.p_eps = float(p_eps)

    def forward(
        self,
        chunk_hidden: torch.Tensor,
        boundary_mask: torch.Tensor,
        boundary_prob: torch.Tensor,
        sorted_indices: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = chunk_hidden.dtype
        p_all = boundary_prob[..., -1].float().clamp(min=self.p_eps, max=1.0 - self.p_eps)
        p_chunk = torch.gather(p_all, dim=1, index=sorted_indices)  # [B, M_max]
        ema_chunk = causal_ema_parallel_scan_fp32(chunk_hidden, p_chunk)  # [B, M_max, D]
        # Repeat-scatter back onto full byte sequence `[B, L, D]`
        plug_back_idx = (torch.cumsum(boundary_mask.long(), dim=1) - 1).clamp(min=0, max=ema_chunk.shape[1] - 1)
        out = torch.gather(
            ema_chunk,
            dim=1,
            index=plug_back_idx.unsqueeze(-1).expand(-1, -1, self.d_model),
        )
        return out.to(orig_dtype)

    def step(
        self,
        chunk_h_t: Optional[torch.Tensor],
        is_boundary: torch.Tensor,
        boundary_prob_t: torch.Tensor,
        last_value: torch.Tensor,
    ) -> torch.Tensor:
        """Exact streaming EMA step (`last_value`: `[B, D]`, `is_boundary`: `[B]`)."""
        p = torch.zeros_like(boundary_prob_t[:, -1].float())
        p = torch.where(
            is_boundary,
            boundary_prob_t[:, -1].float().clamp(min=self.p_eps, max=1.0 - self.p_eps),
            p,
        )
        cur = torch.zeros_like(last_value.float())
        if chunk_h_t is not None and is_boundary.any():
            cur[is_boundary] = chunk_h_t.float()
        res = p.unsqueeze(-1) * cur + (1.0 - p).unsqueeze(-1) * last_value.float()
        return res.to(last_value.dtype)


def hnet_ratio_loss(
    router_output: HNetRoutingOutput,
    target_ratio_n: float,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact H-Net load-balancing (`ratio`) loss from `goombalab/hnet/hnet/utils/train.py`:
      `L_ratio = N/(N-1) * ((N-1) * F * G + (1 - F) * (1 - G))`
    where `F = mean(boundary_mask)` and `G = mean(P_boundary)`.
    Minimized strictly at `F = G = 1/N` (`L_ratio = 1.0`).
    """
    n_val = float(target_ratio_n)
    if n_val <= 1.0:
        raise ValueError(f"target_ratio_n must be > 1.0, got {target_ratio_n}")
    p = router_output.boundary_prob[..., -1].float()
    b = router_output.boundary_mask.float()
    if valid_mask is not None:
        m = valid_mask.float()
        denom = m.sum().clamp(min=1.0)
        true_ratio = (b * m).sum() / denom
        avg_prob = (p * m).sum() / denom
    else:
        true_ratio = b.mean()
        avg_prob = p.mean()
    return ((1.0 - true_ratio) * (1.0 - avg_prob) + true_ratio * avg_prob * (n_val - 1.0)) * (n_val / (n_val - 1.0))


def hnet_ratio_loss_per_window(
    router_output: HNetRoutingOutput,
    target_bytes_per_chunk: float,
    utf8_lead_mask: Optional[torch.Tensor] = None,
    ratio_unit: str = "bytes",
    exclude_pos0: bool = True,
) -> torch.Tensor:
    """
    Fixes rare-script (`zh` / Cyrillic / CJK) boundary starvation by computing
    the H-Net ratio loss **independently per sequence window** `[B]` and taking
    the unweighted mean across windows.

    When `ratio_unit == "bytes"` (default) and `utf8_lead_mask` is provided:
      - `bpl_b = L_eff / n_leads_b` (average UTF-8 bytes per codepoint in window `b`:
        `1.0` ASCII, `~1.8-2.0` Cyrillic, `~3.0` CJK).
      - `N_eff_b = max(1.25, target_bytes_per_chunk / bpl_b)`, so the router targets
        `~target_bytes_per_chunk` UTF-8 bytes/chunk **per window** instead of starving
        multi-byte scripts whose continuation bytes (`0x80..0xBF`) are masked!
    When `ratio_unit == "codepoints"`:
      - `N_eff_b = max(1.25, target_bytes_per_chunk)` over lead bytes.
    """
    p = router_output.boundary_prob[..., -1].float()  # [B, L]
    b = router_output.boundary_mask.float()            # [B, L]
    B, L = p.shape
    if utf8_lead_mask is not None:
        m = utf8_lead_mask.float()
    else:
        m = torch.ones_like(p)
    if exclude_pos0 and L > 1:
        p = p[:, 1:]
        b = b[:, 1:]
        m = m[:, 1:]
    l_eff = float(p.shape[1])
    n_valid = m.sum(dim=-1).clamp(min=1.0)  # [B]
    true_ratio = (b * m).sum(dim=-1) / n_valid
    avg_prob = (p * m).sum(dim=-1) / n_valid

    if ratio_unit == "bytes" and utf8_lead_mask is not None:
        bpl = l_eff / n_valid  # bytes per UTF-8 codepoint in window b
        n_eff = (float(target_bytes_per_chunk) / bpl).clamp(min=1.25)
    else:
        n_eff = torch.full((B,), max(1.25, float(target_bytes_per_chunk)), device=p.device, dtype=torch.float32)

    losses = ((1.0 - true_ratio) * (1.0 - avg_prob) + true_ratio * avg_prob * (n_eff - 1.0)) * (n_eff / (n_eff - 1.0))
    return losses.mean()


def hnet_ratio_loss_per_domain(
    router_output: HNetRoutingOutput,
    domain_ids: torch.Tensor,
    target_bytes_per_chunk: float,
    utf8_lead_mask: Optional[torch.Tensor] = None,
    ratio_unit: str = "bytes",
    exclude_pos0: bool = True,
) -> torch.Tensor:
    """
    Computes the H-Net ratio loss **per domain group** inside a batch (each unique
    `domain_id` receives equal weight regardless of how many bytes/samples it has
    in the batch — preventing a dominant ASCII/EN domain from starving rare scripts!).
    """
    p = router_output.boundary_prob[..., -1].float()
    b = router_output.boundary_mask.float()
    L = p.shape[1]
    m = utf8_lead_mask.float() if utf8_lead_mask is not None else torch.ones_like(p)
    if exclude_pos0 and L > 1:
        p = p[:, 1:]
        b = b[:, 1:]
        m = m[:, 1:]
    l_eff = float(p.shape[1])

    uniq = torch.unique(domain_ids)
    dom_losses: List[torch.Tensor] = []
    for d_id in uniq:
        sel = domain_ids == d_id
        pd, bd, md = p[sel], b[sel], m[sel]
        n_valid = md.sum().clamp(min=1.0)
        true_r = (bd * md).sum() / n_valid
        avg_p = (pd * md).sum() / n_valid
        if ratio_unit == "bytes" and utf8_lead_mask is not None:
            bpl = (float(pd.shape[0]) * l_eff) / n_valid
            n_eff = max(1.25, float(target_bytes_per_chunk) / float(bpl.item()))
        else:
            n_eff = max(1.25, float(target_bytes_per_chunk))
        dom_losses.append(
            ((1.0 - true_r) * (1.0 - avg_p) + true_r * avg_p * (n_eff - 1.0)) * (n_eff / (n_eff - 1.0))
        )
    return torch.stack(dom_losses).mean()


class BalancedMultilingualByteSampler:
    """
    Domain-balanced UTF-8-aligned random byte-window sampler.
    Guarantees every batch allocates `weights[d]` share to domain `d` (default: uniform
    `1 / n_domains`!), snapping every window start to a valid RFC-3629 UTF-8 lead byte.
    """

    def __init__(
        self,
        domain_bytes: Dict[str, bytes],
        weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ) -> None:
        import numpy as np
        self.domain_names: List[str] = sorted(domain_bytes.keys())
        self.arrays = [np.frombuffer(domain_bytes[k], dtype=np.uint8) for k in self.domain_names]
        if weights is None:
            w = [1.0 / len(self.domain_names)] * len(self.domain_names)
        else:
            raw_w = [max(0.0, float(weights.get(k, 0.0))) for k in self.domain_names]
            s = sum(raw_w)
            w = [x / s for x in raw_w]
        self.probs = w
        self.rng = np.random.default_rng(int(seed))

    def sample_batch(self, bs: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        import numpy as np
        n_dom = len(self.domain_names)
        dom_ids = self.rng.choice(n_dom, size=(bs,), p=self.probs)
        rows = np.empty((bs, seq_len + 1), dtype=np.int64)
        for i, d_i in enumerate(dom_ids):
            arr = self.arrays[int(d_i)]
            mx = len(arr) - seq_len - 5
            if mx <= 0:
                # Wrap repeat cleanly if tiny corpus
                reps = (seq_len + 8) // max(len(arr), 1) + 2
                arr_rep = np.tile(arr, reps)
                s = int(self.rng.integers(0, max(len(arr_rep) - seq_len - 5, 1)))
                while s + seq_len + 1 < len(arr_rep) and (int(arr_rep[s]) & 0xC0) == 0x80:
                    s += 1
                rows[i] = arr_rep[s : s + seq_len + 1]
            else:
                s = int(self.rng.integers(0, mx))
                while s < mx and (int(arr[s]) & 0xC0) == 0x80:
                    s += 1
                rows[i] = arr[s : s + seq_len + 1]
        return torch.from_numpy(rows).to(device), torch.from_numpy(dom_ids.astype(np.int64)).to(device)


# ==============================================================================
# 3. Matrix-Fused Pure-PyTorch `WKV-7` DPLR Block (`Rule #6`, zero 4D broadcast!)
# ==============================================================================

@torch.jit.script
def _wkv7_dplr_scan_jit(
    kk: torch.Tensor,
    kka: torch.Tensor,
    ks: torch.Tensor,
    v_f: torch.Tensor,
    r_f: torch.Tensor,
    d_decay: torch.Tensor,
) -> torch.Tensor:
    """JIT-scripted matrix-fused WKV-7 DPLR recurrence (`[B, L, H, D]` -> `[B, L, H, D]`, FP32 state)."""
    B = kk.shape[0]
    L = kk.shape[1]
    H = kk.shape[2]
    D = kk.shape[3]
    st = torch.zeros((B, H, D, D), dtype=torch.float32, device=kk.device)
    out = torch.empty((B, L, H, D), dtype=torch.float32, device=kk.device)
    for t in range(L):
        kk_t = kk[:, t]
        kka_t = kka[:, t]
        ks_t = ks[:, t]
        v_t = v_f[:, t]
        r_t = r_f[:, t]
        d_t = d_decay[:, t]
        sa = -torch.matmul(st, kk_t.unsqueeze(-1)).squeeze(-1)
        st = (
            st * d_t.unsqueeze(-2)
            + torch.matmul(sa.unsqueeze(-1), kka_t.unsqueeze(-2))
            + torch.matmul(v_t.unsqueeze(-1), ks_t.unsqueeze(-2))
        )
        out[:, t] = torch.matmul(st, r_t.unsqueeze(-1)).squeeze(-1)
    return out


class WKV7MatrixFusedBlock(nn.Module):
    """Pure-PyTorch `WKV-7` TimeMix + `ReLU^2` ChannelMix with `torch.matmul` state updates."""

    def __init__(
        self,
        d_model: int,
        head_dim: int = 64,
        ffn_mult: int = 2,
        lora_rank: int = 32,
        layer_id: int = 0,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        assert d_model % head_dim == 0
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        self.n_head = self.d_model // self.head_dim
        self.ffn_dim = int(d_model * ffn_mult)
        self.lora_rank = int(lora_rank)

        self.ln1 = nn.LayerNorm(self.d_model)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.gn_x = nn.GroupNorm(self.n_head, self.d_model, eps=64e-5)

        ratio_0_to_1 = layer_id / max(n_layers - 1, 1)
        self.x_r = nn.Parameter(torch.full((self.d_model,), 0.35))
        self.x_w = nn.Parameter(torch.full((self.d_model,), 0.45))
        self.x_k = nn.Parameter(torch.full((self.d_model,), 0.45))
        self.x_v = nn.Parameter(torch.full((self.d_model,), 0.50))
        self.x_a = nn.Parameter(torch.full((self.d_model,), 0.40))
        self.x_g = nn.Parameter(torch.full((self.d_model,), 0.35))

        self.w_r = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)

        # Multi-scale decay grid across channels within each head
        ch_grid = torch.linspace(1.8 - 0.3 * ratio_0_to_1, -4.8, self.head_dim)
        self.w0 = nn.Parameter(ch_grid.repeat(self.n_head))
        self.w1 = nn.Linear(self.d_model, self.lora_rank, bias=False)
        self.w2 = nn.Linear(self.lora_rank, self.d_model, bias=False)

        self.a0 = nn.Parameter(torch.full((self.d_model,), -0.25))
        self.a1 = nn.Linear(self.d_model, self.lora_rank, bias=False)
        self.a2 = nn.Linear(self.lora_rank, self.d_model, bias=False)

        self.g1 = nn.Linear(self.d_model, self.lora_rank, bias=False)
        self.g2 = nn.Linear(self.lora_rank, self.d_model, bias=False)

        self.k_k = nn.Parameter(torch.full((self.d_model,), 0.85))
        self.k_a = nn.Parameter(torch.full((self.d_model,), 0.65))
        self.r_k = nn.Parameter(torch.zeros((self.d_model,)))

        self.ffn_x_k = nn.Parameter(torch.full((self.d_model,), 0.50))
        self.ffn_k = nn.Linear(self.d_model, self.ffn_dim, bias=False)
        self.ffn_v = nn.Linear(self.ffn_dim, self.d_model, bias=False)

        # Clean RWKV-style residual init
        scale_res = 0.02 / max(float(n_layers) ** 0.5, 1.0)
        nn.init.normal_(self.w_r.weight, std=0.02)
        nn.init.normal_(self.w_k.weight, std=0.02)
        nn.init.normal_(self.w_v.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=scale_res)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w2.weight)
        nn.init.normal_(self.a1.weight, std=0.02)
        nn.init.zeros_(self.a2.weight)
        nn.init.normal_(self.g1.weight, std=0.02)
        nn.init.normal_(self.g2.weight, std=0.02)
        nn.init.normal_(self.ffn_k.weight, std=0.02)
        nn.init.normal_(self.ffn_v.weight, std=scale_res)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Matrix-fused `WKV-7` forward (`torch.matmul` on `[B, H, D, D]`, FP32 recurrent state!).
        """
        B, L, C = x.shape
        H, D = self.n_head, self.head_dim

        x1 = self.ln1(x)
        x_prev = F.pad(x1[:, :-1], (0, 0, 1, 0))
        xx = x_prev - x1

        r = self.w_r(x1 + xx * self.x_r).view(B, L, H, D)
        k = self.w_k(x1 + xx * self.x_k)
        v = self.w_v(x1 + xx * self.x_v).view(B, L, H, D)
        wp = self.w0 + torch.tanh(self.w1(x1 + xx * self.x_w)) @ self.w2.weight.T
        w = (-F.softplus(-wp.float()) - 0.5).view(B, L, H, D)
        a = torch.sigmoid((self.a0 + self.a2(self.a1(x1 + xx * self.x_a))).float()).view(B, L, H, D)
        g = self.g2(torch.sigmoid(self.g1(x1 + xx * self.x_g)))

        kk_raw = (k * self.k_k).view(B, L, H, D).float()
        kk = F.normalize(kk_raw, dim=-1, eps=1e-6)
        ks = (k * (1.0 + (a.view(B, L, C).to(k.dtype) - 1.0) * self.k_a)).view(B, L, H, D).float()
        d_decay = torch.exp(-torch.exp(w.clamp(max=-0.4)))  # [B, L, H, D]
        r_f = r.float()
        v_f = v.float()
        kka = kk * a  # [B, L, H, D]

        if mask is not None:
            mf = mask.float().view(B, L, 1, 1)
            d_decay = torch.where(mf > 0.5, d_decay, torch.ones_like(d_decay))
            ks = ks * mf
            kk = kk * mf
            kka = kka * mf

        # Matrix-fused JIT-scripted DPLR recurrence in FP32 (`Rule #6`: zero 4D broadcast!)
        y = _wkv7_dplr_scan_jit(kk, kka, ks, v_f, r_f, d_decay)  # [B, L, H, D]
        y_gn = self.gn_x(y.to(x.dtype).reshape(B * L, C)).view(B, L, C)
        bonus = (r_f * ks * self.r_k.view(1, 1, H, D).float()).sum(dim=-1, keepdim=True) * v_f
        att_out = self.w_o((y_gn + bonus.to(x.dtype).view(B, L, C)) * g)
        x = x + att_out

        # ChannelMix ReLU^2
        x2 = self.ln2(x)
        xp2 = F.pad(x2[:, :-1], (0, 0, 1, 0))
        kf = x2 + (xp2 - x2) * self.ffn_x_k
        h_ff = F.relu(self.ffn_k(kf)).clamp(max=32.0)
        x = x + self.ffn_v(h_ff * h_ff)
        return x


# ==============================================================================
# 4. Complete 1-Stage `H-Net DC + Micro-WKV-7` Byte Language Model
# ==============================================================================

class HNetDCMicroWKV7ByteLM(nn.Module):
    """
    Pure-PyTorch 1-stage Hierarchical Byte Language Model (`|V|=256`, `0` `mamba_ssm`):
      - `encoder`: outer byte-level `WKV-7` (`n_outer` layers, default `1`),
      - `router`:  `HNetRoutingModule` (`W_q=W_k=I`) + optional `RFC-3629` UTF-8 atomic guard,
      - `main`:    compressed chunk-level `WKV-7` (`n_main` layers, default `2`),
      - `dechunk`: `CausalEMADeChunk` (`O(log M)` pure-PyTorch FP32 doubling scan),
      - `residual_proj`: `FP32` zero-init + `STE` gate (`out * ste(p) + residual`),
      - `decoder`: outer byte-level `WKV-7` (`n_outer` layers, default `1`).

    Supports `mode`:
      - `"dc_learnable"`: end-to-end learned H-Net `DC` (with optional `utf8_atomic_boundaries`),
      - `"fixed_stride"`: static fixed-stride-`N` chunking control (`p = 1` at `t % N == 0`),
      - `"static_mask"`:  external static boundary mask control (e.g., `BytePatchBoundaryFilter`).
    """

    def __init__(
        self,
        d_model: int = 256,
        head_dim: int = 64,
        n_outer: int = 1,
        n_main: int = 2,
        vocab_size: int = 256,
        ffn_mult: int = 2,
        lora_rank: int = 32,
        utf8_atomic_boundaries: bool = True,
        target_ratio_n: float = 4.0,
        router_rank: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.utf8_atomic_boundaries = bool(utf8_atomic_boundaries)
        self.target_ratio_n = float(target_ratio_n)
        self.router_rank = int(router_rank)

        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)

        total_l = 2 * n_outer + n_main
        self.encoder = nn.ModuleList([
            WKV7MatrixFusedBlock(d_model, head_dim, ffn_mult, lora_rank, i, total_l)
            for i in range(n_outer)
        ])
        self.router = HNetRoutingModule(d_model, router_rank=self.router_rank)
        self.main_net = nn.ModuleList([
            WKV7MatrixFusedBlock(d_model, head_dim, ffn_mult, lora_rank, n_outer + i, total_l)
            for i in range(n_main)
        ])
        self.dechunk = CausalEMADeChunk(d_model)
        self.residual_proj = nn.Linear(d_model, d_model, bias=True).to(dtype=torch.float32)
        nn.init.zeros_(self.residual_proj.weight)
        nn.init.zeros_(self.residual_proj.bias)
        self.residual_proj.weight._no_reinit = True  # type: ignore[attr-defined]
        self.decoder = nn.ModuleList([
            WKV7MatrixFusedBlock(d_model, head_dim, ffn_mult, lora_rank, n_outer + n_main + i, total_l)
            for i in range(n_outer)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight-tied

    def forward(
        self,
        byte_ids: torch.Tensor,
        mode: str = "dc_learnable",
        static_boundary_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, object]:
        B, L = byte_ids.shape
        seq_mask = torch.ones((B, L), dtype=torch.bool, device=byte_ids.device)
        utf8_lead = compute_utf8_lead_mask_tensor(byte_ids)

        h = self.emb(byte_ids)
        for blk in self.encoder:
            h = blk(h, mask=seq_mask)
        h_enc = h

        # Always compute residual in FP32 (`hnet.py:253`)
        residual = self.residual_proj(h_enc.float())

        if mode == "dc_learnable":
            rout = self.router(
                h_enc,
                mask=seq_mask,
                utf8_lead_mask=utf8_lead,
                utf8_atomic_boundaries=self.utf8_atomic_boundaries,
            )
        elif mode == "fixed_stride":
            stride = max(2, int(round(self.target_ratio_n)))
            p_fix = torch.full((B, L), 0.05, dtype=torch.float32, device=byte_ids.device)
            p_fix[:, ::stride] = 1.0
            rout = self.router(
                h_enc,
                mask=seq_mask,
                utf8_lead_mask=utf8_lead,
                utf8_atomic_boundaries=self.utf8_atomic_boundaries,
                force_prob_override=p_fix,
            )
        elif mode == "static_mask":
            assert static_boundary_mask is not None
            bm = static_boundary_mask.bool()
            p_st = torch.where(bm, torch.ones((B, L), device=byte_ids.device), torch.full((B, L), 0.05, device=byte_ids.device))
            rout = self.router(
                h_enc,
                mask=seq_mask,
                utf8_lead_mask=utf8_lead,
                utf8_atomic_boundaries=False,
                force_prob_override=p_st,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ch_h, ch_mask, sorted_idx = chunk_gather(h_enc, rout.boundary_mask)
        for blk in self.main_net:
            ch_h = blk(ch_h, mask=ch_mask)

        h_up = self.dechunk(ch_h, rout.boundary_mask, rout.boundary_prob, sorted_idx)
        h_mid = (h_up.float() * ste_func(rout.selected_probs.float()) + residual).to(h_enc.dtype)

        h_dec = h_mid
        for blk in self.decoder:
            h_dec = blk(h_dec, mask=seq_mask)

        logits = self.head(self.ln_out(h_dec))
        out: Dict[str, object] = {
            "logits": logits,
            "router_output": rout,
            "avg_chunk_len": float(L) / max(float(rout.boundary_mask.float().sum(dim=-1).mean().item()), 1.0),
            "utf8_lead_mask": utf8_lead,
        }
        if return_hidden:
            out["h_enc"] = h_enc
            out["h_dec"] = h_dec
        return out


# ==============================================================================
# 5. Per-Stage LR Multiplier Parameter Grouping (`goombalab/hnet/utils/train.py`)
# ==============================================================================

def build_stage_lr_param_groups(
    model: nn.Module,
    base_lr: float,
    lr_multiplier: Sequence[float] = (3.0, 1.0),
    weight_decay: float = 0.01,
) -> List[Dict[str, object]]:
    """
    Assigns outer byte layers (`encoder`, `decoder`, `emb`, `router`, `residual_proj`, `ln_out`)
    `base_lr * lr_multiplier[0]` and inner core (`main_net`) `base_lr * lr_multiplier[-1]`,
    with `weight_decay = 0.0` on biases and norm parameters.
    """
    m_outer = float(lr_multiplier[0])
    m_inner = float(lr_multiplier[-1])
    buckets: Dict[Tuple[float, float], List[nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr_here = base_lr * (m_inner if name.startswith("main_net.") else m_outer)
        is_no_wd = (
            p.ndim <= 1
            or name.endswith(".bias")
            or ".ln" in name
            or ".gn" in name
            or name.startswith("emb.")
        )
        wd_here = 0.0 if is_no_wd else float(weight_decay)
        buckets.setdefault((lr_here, wd_here), []).append(p)

    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in sorted(buckets.items())]
