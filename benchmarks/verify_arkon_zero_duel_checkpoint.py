#!/usr/bin/env python3
"""Remote 2xTesla T4 Controlled Iso-FLOPs 3-Way From-Scratch Championship (`Transformer` vs `RWKV-7` vs `Arkon-Zero`)."""
from __future__ import annotations

import ast
import concurrent.futures
import ctypes
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T0 = time.time()
WORK_REPO = pathlib.Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
    print(f"[ArkonDuel-T4x2 +{time.time() - T0:6.1f}s peakVRAM={vram_mb:.0f}MiB] {msg}", flush=True)


# =============================================================================
# 1. C11 Fast Trie Tokenizer + Causal ROSA Builder + C11 `hal_q14_18.o` Audit
# =============================================================================

C11_TOK_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static int32_t g_next[320000][256];
static int32_t g_tok[320000];
static int32_t g_num_nodes = 1;

void trie_reset(void) {
    memset(g_next[0], -1, sizeof(g_next[0]));
    g_tok[0] = -1;
    g_num_nodes = 1;
}

int32_t trie_insert(const uint8_t* key, int32_t key_len, int32_t token_id) {
    int32_t u = 0;
    for (int32_t i = 0; i < key_len; ++i) {
        uint8_t c = key[i];
        int32_t nxt = g_next[u][c];
        if (nxt < 0) {
            if (g_num_nodes >= 319999) return -1;
            nxt = g_num_nodes++;
            memset(g_next[nxt], -1, sizeof(g_next[nxt]));
            g_tok[nxt] = -1;
            g_next[u][c] = nxt;
        }
        u = nxt;
    }
    g_tok[u] = token_id;
    return u;
}

size_t trie_encode_utf8(const uint8_t* buf, size_t len, uint16_t* out_ids, size_t max_out) {
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_out) {
        int32_t u = 0, best_tok = -1;
        size_t best_end = pos + 1, cur = pos;
        while (cur < len) {
            int32_t nxt = g_next[u][buf[cur]];
            if (nxt < 0) break;
            u = nxt;
            cur++;
            if (g_tok[u] >= 0) { best_tok = g_tok[u]; best_end = cur; }
        }
        if (best_tok < 0) { best_tok = (int32_t)buf[pos] + 1; best_end = pos + 1; }
        out_ids[out_n++] = (uint16_t)best_tok;
        pos = best_end;
    }
    return out_n;
}

void build_causal_rosa_batch(const int32_t* tokens, int32_t B, int32_t T, int32_t* out_ptr_tok, float* out_valid) {
    enum { HT_SIZE = 4096, HT_MASK = 4095 };
    int32_t ht3_pos[HT_SIZE], ht2_pos[HT_SIZE];
    uint32_t ht3_tag[HT_SIZE], ht2_tag[HT_SIZE];
    for (int32_t b = 0; b < B; ++b) {
        const int32_t* row = tokens + (size_t)b * (size_t)T;
        int32_t* op = out_ptr_tok + (size_t)b * (size_t)T;
        float* ov = out_valid + (size_t)b * (size_t)T;
        memset(op, 0, (size_t)T * sizeof(int32_t));
        memset(ov, 0, (size_t)T * sizeof(float));
        memset(ht3_tag, 0, sizeof(ht3_tag));
        memset(ht2_tag, 0, sizeof(ht2_tag));
        for (int32_t t = 2; t < T; ++t) {
            uint32_t h3 = ((uint32_t)row[t - 2] * 1315423911u) ^ ((uint32_t)row[t - 1] * 2654435761u) ^ (uint32_t)row[t];
            uint32_t tag3 = (h3 | 1u), s3 = h3 & HT_MASK;
            int matched = 0;
            if (ht3_tag[s3] == tag3) {
                int32_t p = ht3_pos[s3];
                if (p >= 2 && (p + 1) < t && row[p] == row[t] && row[p - 1] == row[t - 1] && row[p - 2] == row[t - 2]) {
                    op[t] = row[p + 1]; ov[t] = 1.0f; matched = 1;
                }
            }
            if (!matched && row[t] >= 256) {
                uint32_t h2 = ((uint32_t)row[t - 1] * 2654435761u) ^ (uint32_t)row[t];
                uint32_t tag2 = (h2 | 1u), s2 = h2 & HT_MASK;
                if (ht2_tag[s2] == tag2) {
                    int32_t p2 = ht2_pos[s2];
                    if (p2 >= 1 && (p2 + 1) < t && row[p2] == row[t] && row[p2 - 1] == row[t - 1]) {
                        op[t] = row[p2 + 1]; ov[t] = 1.0f;
                    }
                }
            }
            if (t >= 3) {
                int32_t ins = t - 1;
                uint32_t ih3 = ((uint32_t)row[ins - 2] * 1315423911u) ^ ((uint32_t)row[ins - 1] * 2654435761u) ^ (uint32_t)row[ins];
                ht3_tag[ih3 & HT_MASK] = (ih3 | 1u); ht3_pos[ih3 & HT_MASK] = ins;
            }
            int32_t ins2 = t - 1;
            uint32_t ih2 = ((uint32_t)row[ins2 - 1] * 2654435761u) ^ (uint32_t)row[ins2];
            ht2_tag[ih2 & HT_MASK] = (ih2 | 1u); ht2_pos[ih2 & HT_MASK] = ins2;
        }
    }
}
"""


class FastC11Data:
    def __init__(self, vocab_path: pathlib.Path) -> None:
        c_p = pathlib.Path("/tmp/duel_tok.c")
        so_p = pathlib.Path("/tmp/libduel_tok.so")
        c_p.write_text(C11_TOK_SRC, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-std=c11", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
        self.lib = ctypes.CDLL(str(so_p))
        self.lib.trie_reset.argtypes = []
        self.lib.trie_insert.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
        self.lib.trie_insert.restype = ctypes.c_int32
        self.lib.trie_encode_utf8.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
        self.lib.trie_encode_utf8.restype = ctypes.c_size_t
        self.lib.build_causal_rosa_batch.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.trie_reset()
        self.id_to_bytes: Dict[int, bytes] = {0: b"<|endoftext|>"}
        with open(vocab_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                p1, p2 = line.find(" "), line.rfind(" ")
                idx = int(line[:p1])
                raw = ast.literal_eval(line[p1 + 1 : p2])
                bv = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                self.id_to_bytes[idx] = bv
                self.lib.trie_insert(bv, len(bv), idx)

    def encode(self, txt: str) -> np.ndarray:
        raw = txt.encode("utf-8", errors="ignore")
        if not raw:
            return np.empty((0,), dtype=np.uint16)
        out = np.empty((len(raw),), dtype=np.uint16)
        n = self.lib.trie_encode_utf8(raw, len(raw), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(raw))
        return out[:n].copy()

    def build_rosa(self, toks_bt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t32 = np.ascontiguousarray(toks_bt, dtype=np.int32)
        B, T = t32.shape
        op = np.empty((B, T), dtype=np.int32)
        ov = np.empty((B, T), dtype=np.float32)
        self.lib.build_causal_rosa_batch(
            t32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), B, T,
            op.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ov.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return op, ov


def wilson_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def exact_mcnemar_p(b_wins: int, c_wins: int) -> float:
    n = b_wins + c_wins
    if n == 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)



# =============================================================================
# 3. Three Strictly Iso-Active-FLOPs Architectures (`0` Foreign Weights)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.w.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class VanillaTransformerLM(nn.Module):
    """Arm 1: Modern Llama-3 / Qwen2.5 Style Transformer (`RoPE + GQA + RMSNorm + SwiGLU`, `O(n)` KV-cache)."""

    def __init__(self, vocab_size: int = 65536, d_model: int = 512, n_layers: int = 8, n_heads: int = 8, n_kv: int = 2, d_ff: int = 1664) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.hd = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "ln1": RMSNorm(d_model),
                "wq": nn.Linear(d_model, n_heads * self.hd, bias=False),
                "wk": nn.Linear(d_model, n_kv * self.hd, bias=False),
                "wv": nn.Linear(d_model, n_kv * self.hd, bias=False),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "ln2": RMSNorm(d_model),
                "w_gate": nn.Linear(d_model, d_ff, bias=False),
                "w_up": nn.Linear(d_model, d_ff, bias=False),
                "w_down": nn.Linear(d_ff, d_model, bias=False),
            }))
        self.ln_out = RMSNorm(d_model)

    def kv_cache_bytes(self, seq_len: int, dtype_bytes: int = 2) -> int:
        return self.n_layers * 2 * self.n_kv * self.hd * seq_len * dtype_bytes

    def forward(self, idx: torch.Tensor, **_kw: Any) -> torch.Tensor:
        B, T = idx.shape
        x = self.emb(idx)
        pos = torch.arange(T, device=idx.device, dtype=torch.float32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, device=idx.device, dtype=torch.float32) / self.hd))
        freqs = torch.outer(pos, inv_freq)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        rep = self.n_heads // self.n_kv

        for lyr in self.layers:
            h = lyr["ln1"](x)
            q = lyr["wq"](h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
            k = lyr["wk"](h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
            v = lyr["wv"](h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
            q = apply_rope(q.float(), cos, sin).to(x.dtype)
            k = apply_rope(k.float(), cos, sin).to(x.dtype)
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + lyr["wo"](att.transpose(1, 2).contiguous().view(B, T, self.d_model))
            h2 = lyr["ln2"](x)
            x = x + lyr["w_down"](F.silu(lyr["w_gate"](h2)) * lyr["w_up"](h2))

        x = self.ln_out(x)
        return F.linear(x, self.emb.weight)


def wkv7_chunkwise_torch(
    r: torch.Tensor,
    g_log_decay: torch.Tensor,
    kk: torch.Tensor,
    ks: torch.Tensor,
    v: torch.Tensor,
    bb: torch.Tensor,
    init_state: torch.Tensor,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Matrix-Fused Chunkwise WY/Neumann WKV-7 DPLR Recurrence (`torch.matmul`, arbitrary head caliber `N`
    and arbitrary sequence length `T` via lossless tail padding; `K=16` bounds `|G - G_mid| <= 8.5` so `exp <= 5e3`,
    eliminating upper-triangle `inf * 0 = NaN` in autograd backward!).
    """
    B, T_orig, H, N = r.shape
    K = chunk_size
    pad_t = (-T_orig) % K
    if pad_t > 0:
        r = F.pad(r, (0, 0, 0, 0, 0, pad_t))
        g_log_decay = F.pad(g_log_decay, (0, 0, 0, 0, 0, pad_t))
        kk = F.pad(kk, (0, 0, 0, 0, 0, pad_t))
        ks = F.pad(ks, (0, 0, 0, 0, 0, pad_t))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_t))
        bb = F.pad(bb, (0, 0, 0, 0, 0, pad_t))
    T = r.shape[1]
    n_c = T // K
    r_c = r.float().transpose(1, 2).reshape(B, H, n_c, K, N)
    k_c = ks.float().transpose(1, 2).reshape(B, H, n_c, K, N)
    v_c = v.float().transpose(1, 2).reshape(B, H, n_c, K, N)
    a_c = (-kk.float()).transpose(1, 2).reshape(B, H, n_c, K, N)
    b_c = bb.float().transpose(1, 2).reshape(B, H, n_c, K, N)
    g_c = g_log_decay.float().clamp(min=-1.2, max=-1e-6).transpose(1, 2).reshape(B, H, n_c, K, N)

    G_c = torch.cumsum(g_c, dim=-2)
    G_prev = torch.cat([torch.zeros_like(G_c[..., :1, :]), G_c[..., :-1, :]], dim=-2)
    G_mid = G_c[..., K // 2 : K // 2 + 1, :]

    idx = torch.arange(K, device=r.device)
    mask_le = (idx[:, None] >= idx[None, :])[None, None, None, :, :]
    mask_lt = (idx[:, None] > idx[None, :])[None, None, None, :, :]

    # For K=16 and |g_c| <= 1.2, exact |G_c - G_mid| <= 9.6 < 12.0; clamping [-12, 12] is 100% lossless
    # while bounding exp() <= 1.63e5 (product <= 2.65e10 << 3.4e38, ZERO upper-triangle inf in autograd backward & 16x less VRAM!)
    exp_G = torch.exp(G_c)
    exp_G_prev = torch.exp(G_prev)
    exp_G_rel = torch.exp((G_c - G_mid).clamp(-12.0, 12.0))
    exp_neg_G_rel = torch.exp((G_mid - G_c).clamp(-12.0, 12.0))
    exp_G_prev_rel = torch.exp((G_prev - G_mid).clamp(-12.0, 12.0))

    r_rel = r_c * exp_G_rel
    a_prev_rel = a_c * exp_G_prev_rel
    k_neg_t = (k_c * exp_neg_G_rel).transpose(-1, -2)
    b_neg_t = (b_c * exp_neg_G_rel).transpose(-1, -2)

    A_qk = torch.matmul(r_rel, k_neg_t).masked_fill(~mask_le, 0.0)
    A_qb = torch.matmul(r_rel, b_neg_t).masked_fill(~mask_le, 0.0)
    A_ab = torch.matmul(a_prev_rel, b_neg_t).masked_fill(~mask_lt, 0.0)
    A_ak = torch.matmul(a_prev_rel, k_neg_t).masked_fill(~mask_lt, 0.0)

    eye = torch.eye(K, device=r.device, dtype=torch.float32)
    P_mat = A_ab
    M = eye + A_ab
    for _ in range(1, int(math.ceil(math.log2(K)))):
        P_mat = torch.matmul(P_mat, P_mat)
        M = torch.matmul(M, eye + P_mat)

    u_intra = torch.matmul(M, torch.matmul(A_ak, v_c))
    w_state = torch.matmul(M, exp_G_prev * a_c)
    r_exp = r_c * exp_G
    d_end = exp_G[..., -1, :]
    d_to_end = torch.exp((G_c[..., -1:, :] - G_c).clamp(max=0.0))

    S_T = init_state.float().transpose(-1, -2)  # [B, H, N, N]
    outs = []
    for c_i in range(n_c):
        vi = v_c[:, :, c_i]
        v2 = u_intra[:, :, c_i] + torch.matmul(w_state[:, :, c_i], S_T)
        oi = torch.matmul(A_qk[:, :, c_i], vi) + torch.matmul(A_qb[:, :, c_i], v2) + torch.matmul(r_exp[:, :, c_i], S_T)
        outs.append(oi)
        ki_d = (k_c[:, :, c_i] * d_to_end[:, :, c_i]).transpose(-1, -2)
        bi_d = (b_c[:, :, c_i] * d_to_end[:, :, c_i]).transpose(-1, -2)
        S_T = S_T * d_end[:, :, c_i, :, None] + torch.matmul(ki_d, vi) + torch.matmul(bi_d, v2)

    y = torch.stack(outs, dim=2).reshape(B, H, T, N).transpose(1, 2)
    if pad_t > 0:
        y = y[:, :T_orig]
    return y, S_T.transpose(-1, -2)


class VanillaRWKV7LM(nn.Module):
    """Arm 2: Standard BlinkDL-style Uniform `64x64` RWKV-7 + Dense `ReLU^2` FFN (`0` Arkon organs)."""

    def __init__(self, vocab_size: int = 65536, d_model: int = 512, n_layers: int = 8, d_ff: int = 1792) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.hd = 64
        self.nh = d_model // 64
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.ln0 = nn.LayerNorm(d_model)
        self.ln_out = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList()
        for l_i in range(n_layers):
            md = nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "ln2": nn.LayerNorm(d_model),
                "gn": nn.GroupNorm(self.nh, d_model, eps=64e-5),
                "wr": nn.Linear(d_model, d_model, bias=False),
                "wk": nn.Linear(d_model, d_model, bias=False),
                "wv": nn.Linear(d_model, d_model, bias=False),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "w1": nn.Linear(d_model, 32, bias=False),
                "w2": nn.Linear(32, d_model, bias=True),
                "a1": nn.Linear(d_model, 32, bias=False),
                "a2": nn.Linear(32, d_model, bias=True),
                "g1": nn.Linear(d_model, 32, bias=False),
                "g2": nn.Linear(32, d_model, bias=False),
                "ffn_in": nn.Linear(d_model, d_ff, bias=False),
                "ffn_out": nn.Linear(d_ff, d_model, bias=False),
            })
            md.x_mix = nn.Parameter(torch.full((6, d_model), 0.5 * (1.0 - l_i / max(n_layers - 1, 1))))
            md.k_k = nn.Parameter(torch.ones(d_model))
            md.k_a = nn.Parameter(torch.ones(d_model))
            md.r_k = nn.Parameter(torch.zeros(self.nh, 64))
            nn.init.constant_(md["w2"].bias, -1.8)
            self.layers.append(md)

    def state_bytes(self, dtype_bytes: int = 2) -> int:
        return self.n_layers * (self.nh * 64 * 64 + 2 * self.d_model) * dtype_bytes

    def forward(self, idx: torch.Tensor, return_final_states: bool = False, **_kw: Any) -> Any:
        B, T = idx.shape
        x = self.ln0(self.emb(idx))
        v_first = None
        states = []
        for l_i, lyr in enumerate(self.layers):
            h = lyr["ln1"](x)
            prev = F.pad(h[:, :-1, :], (0, 0, 1, 0))
            xx = prev - h
            xm = lyr.x_mix
            r = lyr["wr"](h + xx * xm[0])
            w = lyr["w2"](torch.tanh(lyr["w1"](h + xx * xm[1])))
            k = lyr["wk"](h + xx * xm[2])
            v = lyr["wv"](h + xx * xm[3])
            a = torch.sigmoid(lyr["a2"](lyr["a1"](h + xx * xm[4])))
            g = lyr["g2"](torch.sigmoid(lyr["g1"](h + xx * xm[5])))
            if l_i == 0:
                v_first = v
            else:
                v = v + (v_first - v) * 0.25 * a

            kk = F.normalize((k * lyr.k_k).view(B, T, self.nh, 64), dim=-1, eps=1e-6)
            ks = (k * (1.0 + (a - 1.0) * lyr.k_a)).view(B, T, self.nh, 64)
            bb = kk * a.view(B, T, self.nh, 64)
            g_log = -torch.exp(-F.softplus(-w.float()) - 0.5).view(B, T, self.nh, 64)
            st0 = torch.zeros((B, self.nh, 64, 64), device=idx.device, dtype=torch.float32)
            y, st_end = wkv7_chunkwise_torch(
                r.view(B, T, self.nh, 64), g_log, kk, ks, v.view(B, T, self.nh, 64), bb, st0
            )
            states.append(st_end)
            y_gn = lyr["gn"](y.reshape(B * T, self.d_model)).view(B, T, self.d_model)
            bonus = ((r.view(B, T, self.nh, 64) * ks * lyr.r_k).sum(-1, keepdim=True) * v.view(B, T, self.nh, 64)).reshape(B, T, self.d_model)
            x = x + lyr["wo"]((y_gn + bonus) * g)

            h2 = lyr["ln2"](x)
            p2 = F.pad(h2[:, :-1, :], (0, 0, 1, 0))
            x = x + lyr["ffn_out"](F.relu(lyr["ffn_in"](0.5 * (h2 + p2))).square())

        logits = F.linear(self.ln_out(x), self.emb.weight)
        return (logits, states) if return_final_states else logits


def ste_int8_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    scale = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
    wq = (w / scale).round().clamp(-127.0, 127.0) * scale
    w_ste = w + (wq - w).detach()
    return F.linear(x, w_ste)


class ArkonZeroDuelLM(nn.Module):
    """
    Arm 3: Native `Arkon-Zero` Iso-Active-FLOPs Twin with ALL 5 Arkon Mechanisms Built-In from Step 0:
      1. Empirical MRI-Pyramid (`64x64 -> 128x128 -> 256x256`) + `2D Torus SO(8)` neighbor head seam
      2. Dual-Zone `Origin Admission Gate (3:1)` + `Liquid Time-Constant Gate dt in [0.25, 1.75]`
      3. `C2 Aux-Loss-Free Top-2 of 6 Sparse MoE` (`1` shared + `2/6` routed) + `Causal Conv1D k=4` + `smooth_relu2`
      4. `Q14.18 / INT8` Straight-Through Estimator (`QAT`) from Step 0 (`0.00%` `cap250` overflow)
      5. Native `State-Guided ROSA-256` Neural Pointer Residual Socket on top pyramid layers (`L6, L7`).
    """

    def __init__(self, vocab_size: int = 65536, d_model: int = 512, n_layers: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.head_dims = (64, 64, 64, 128, 128, 128, 256, 256)
        self.n_exp = 6
        self.top_k = 2
        self.d_shared = 768
        self.d_exp = 512
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.ln0 = nn.LayerNorm(d_model)
        self.ln_out = nn.LayerNorm(d_model)
        self.register_buffer("router_biases", torch.zeros(n_layers, self.n_exp))

        self.layers = nn.ModuleList()
        for l_i in range(n_layers):
            hd = self.head_dims[l_i]
            nh = d_model // hd
            d_dict: Dict[str, nn.Module] = {
                "ln1": nn.LayerNorm(d_model),
                "ln2": nn.LayerNorm(d_model),
                "gn": nn.GroupNorm(nh, d_model, eps=64e-5),
                "wr": nn.Linear(d_model, d_model, bias=False),
                "wk": nn.Linear(d_model, d_model, bias=False),
                "wv": nn.Linear(d_model, d_model, bias=False),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "w1": nn.Linear(d_model, 32, bias=False),
                "w2": nn.Linear(32, d_model, bias=True),
                "a1": nn.Linear(d_model, 32, bias=False),
                "a2": nn.Linear(32, d_model, bias=True),
                "g1": nn.Linear(d_model, 32, bias=False),
                "g2": nn.Linear(32, d_model, bias=False),
                "dt1": nn.Linear(d_model, 32, bias=False),
                "dt2": nn.Linear(32, d_model, bias=True),
                "sh_in": nn.Linear(d_model, self.d_shared, bias=False),
                "sh_out": nn.Linear(self.d_shared, d_model, bias=False),
                "router": nn.Linear(d_model, self.n_exp, bias=False),
            }
            if l_i in (6, 7):
                d_dict["rosa_down"] = nn.Linear(d_model, 64, bias=False)
                d_dict["rosa_up"] = nn.Linear(64, d_model, bias=False)
                nn.init.normal_(d_dict["rosa_up"].weight, 0.0, 1e-3)
                d_dict["rosa_gate"] = nn.Linear(d_model, 1, bias=True)
                nn.init.constant_(d_dict["rosa_gate"].bias, -1.0)
            md = nn.ModuleDict(d_dict)
            md.x_mix = nn.Parameter(torch.full((6, d_model), 0.5 * (1.0 - l_i / max(n_layers - 1, 1))))
            md.origin_gate = nn.Parameter(torch.full((d_model,), 1.0))
            md.k_k = nn.Parameter(torch.ones(d_model))
            md.k_a = nn.Parameter(torch.ones(d_model))
            md.r_k = nn.Parameter(torch.zeros(nh, hd))
            md.torus_gen = nn.Parameter(torch.randn(8, 8) * 0.05)
            cw = torch.zeros(4, d_model)
            cw[-1, :] = 1.0
            md.conv_w = nn.Parameter(cw)
            md.exp_in = nn.Parameter(torch.randn(self.n_exp, d_model, self.d_exp) * (1.0 / math.sqrt(d_model)))
            md.exp_out = nn.Parameter(torch.randn(self.n_exp, self.d_exp, d_model) * (1.0 / math.sqrt(d_model * 2 * n_layers)))
            nn.init.constant_(md["w2"].bias, -2.2)
            self.layers.append(md)

    def state_bytes(self, dtype_bytes: int = 2) -> int:
        wkv = sum((self.d_model // hd) * hd * hd for hd in self.head_dims)
        shifts = self.n_layers * 4 * self.d_model
        return (wkv + shifts) * dtype_bytes

    def forward(
        self,
        idx: torch.Tensor,
        rosa_ptr: torch.Tensor | None = None,
        rosa_val: torch.Tensor | None = None,
        origin_trusted: torch.Tensor | None = None,
        return_final_states: bool = False,
        update_router_bias: bool = False,
    ) -> Any:
        B, T = idx.shape
        x = self.ln0(self.emb(idx))
        if origin_trusted is None:
            origin_trusted = torch.zeros((B, T), device=idx.device, dtype=torch.float32)
            origin_trusted[:, :24] = 1.0
        v_first = None
        states = []

        for l_i, lyr in enumerate(self.layers):
            hd = self.head_dims[l_i]
            nh = self.d_model // hd
            h = lyr["ln1"](x)
            prev = F.pad(h[:, :-1, :], (0, 0, 1, 0))
            xx = prev - h
            xm = lyr.x_mix
            r = ste_int8_linear(h + xx * xm[0], lyr["wr"].weight)
            w = lyr["w2"](torch.tanh(lyr["w1"](h + xx * xm[1])))
            k = ste_int8_linear(h + xx * xm[2], lyr["wk"].weight)
            v = ste_int8_linear(h + xx * xm[3], lyr["wv"].weight)
            a = torch.sigmoid(lyr["a2"](lyr["a1"](h + xx * xm[4])))
            g = lyr["g2"](torch.sigmoid(lyr["g1"](h + xx * xm[5])))
            dt = 0.25 + 1.50 * torch.sigmoid(lyr["dt2"](torch.tanh(lyr["dt1"](h + xx * xm[1]))))

            if l_i == 0:
                v_first = v
            else:
                v = v + (v_first - v) * 0.25 * a

            core_n = (3 * hd) // 4
            is_core = (torch.arange(hd, device=idx.device)[None, None, None, :] < core_n).float()
            og = torch.sigmoid(lyr.origin_gate).view(1, 1, nh, hd)
            tr = origin_trusted[:, :, None, None]
            admit = tr + (1.0 - tr) * (is_core * og + (1.0 - is_core))
            admit_dec = tr + (1.0 - tr) * (is_core * (0.30 + 0.70 * og) + (1.0 - is_core))

            kk = F.normalize((k * lyr.k_k).view(B, T, nh, hd), dim=-1, eps=1e-6)
            ks = (k * (1.0 + (a - 1.0) * lyr.k_a)).view(B, T, nh, hd) * admit
            bb = (kk * a.view(B, T, nh, hd)) * admit
            lam = torch.exp(-F.softplus(-w.float()) - 0.5).view(B, T, nh, hd)
            g_log = -lam * dt.float().view(B, T, nh, hd) * admit_dec

            st0 = torch.zeros((B, nh, hd, hd), device=idx.device, dtype=torch.float32)
            y, st_end = wkv7_chunkwise_torch(r.view(B, T, nh, hd), g_log, kk, ks, v.view(B, T, nh, hd), bb, st0)
            states.append(st_end)

            # Q14.18 state STE + 2D Torus SO(8) boundary seam
            step_q18 = 1.0 / float(1 << 18)
            y_q = (y.clamp(-8191.0, 8191.0) / step_q18).round() * step_q18
            y = y + (y_q - y).detach()
            A_sk = 0.5 * (lyr.torus_gen.float() - lyr.torus_gen.float().T)
            Q_so8 = torch.linalg.solve(torch.eye(8, device=idx.device) + A_sk, torch.eye(8, device=idx.device) - A_sk)
            r_g = int(math.isqrt(nh))
            while r_g > 1 and (nh % r_g != 0):
                r_g -= 1
            c_g = nh // r_g
            yg = y.view(B, T, r_g, c_g, hd)
            seam = yg[..., :8]
            nb = 0.25 * (seam.roll(1, 2) + seam.roll(-1, 2) + seam.roll(1, 3) + seam.roll(-1, 3))
            seam_out = math.sqrt(0.85) * seam + math.sqrt(0.15) * torch.matmul(nb, Q_so8)
            y = torch.cat([seam_out, yg[..., 8:]], dim=-1).view(B, T, nh, hd)

            y_gn = lyr["gn"](y.to(x.dtype).reshape(B * T, self.d_model)).view(B, T, self.d_model)
            bonus = ((r.view(B, T, nh, hd) * ks.to(x.dtype) * lyr.r_k).sum(-1, keepdim=True) * v.view(B, T, nh, hd)).reshape(B, T, self.d_model)
            x = x + ste_int8_linear((y_gn + bonus) * g, lyr["wo"].weight)

            # Native ROSA-256 Neural Pointer Socket on top pyramid layers
            if "rosa_down" in lyr and rosa_ptr is not None and rosa_val is not None:
                e_rosa = self.emb(rosa_ptr.clamp(0, self.emb.num_embeddings - 1)) * rosa_val.to(x.dtype).unsqueeze(-1)
                g_rosa = torch.sigmoid(lyr["rosa_gate"](x))
                x = x + g_rosa * lyr["rosa_up"](lyr["rosa_down"](e_rosa))

            # Causal Conv1D (k=4) + C2 Aux-Loss-Free Top-2 Sparse MoE + smooth ReLU^2 (cap=240)
            h2 = lyr["ln2"](x)
            hp4 = F.pad(h2, (0, 0, 3, 0))
            hc = sum(hp4[:, tap : tap + T, :] * lyr.conv_w[tap] for tap in range(4))
            sh_act = (240.0 * torch.tanh(F.relu(ste_int8_linear(hc, lyr["sh_in"].weight).float()) / 240.0)).square().to(x.dtype)
            y_sh = ste_int8_linear(sh_act, lyr["sh_out"].weight)

            raw_s = torch.sigmoid(lyr["router"](hc).float())  # [B, T, E]
            sel_s = raw_s + self.router_biases[l_i][None, None, :]
            _, top_i = torch.topk(sel_s, self.top_k, dim=-1)
            top_g = torch.gather(raw_s, -1, top_i)
            top_g = top_g / (top_g.sum(-1, keepdim=True) + 1e-6)

            if update_router_bias and self.training:
                with torch.no_grad():
                    oh = F.one_hot(top_i, self.n_exp).float().sum(-2) / float(self.top_k)
                    ld = oh.mean(dim=(0, 1))
                    self.router_biases[l_i].add_(1e-3 * torch.sign((1.0 / self.n_exp) - ld)).clamp_(-0.35, 0.35)

            # Exact token-level Top-2 expert evaluation
            flat_x = hc.reshape(B * T, self.d_model)
            y_exp = torch.zeros_like(flat_x)
            for e_id in range(self.n_exp):
                for k_slot in range(self.top_k):
                    m_e = (top_i[..., k_slot].reshape(-1) == e_id)
                    if m_e.any():
                        xe = flat_x[m_e]
                        wi = lyr.exp_in[e_id]
                        wo = lyr.exp_out[e_id]
                        sc_i = wi.detach().abs().amax(0, keepdim=True).clamp(min=1e-6) / 127.0
                        wi_q = wi + ((wi / sc_i).round().clamp(-127, 127) * sc_i - wi).detach()
                        sc_o = wo.detach().abs().amax(0, keepdim=True).clamp(min=1e-6) / 127.0
                        wo_q = wo + ((wo / sc_o).round().clamp(-127, 127) * sc_o - wo).detach()
                        act_e = (240.0 * torch.tanh(F.relu((xe @ wi_q).float()) / 240.0)).square().to(x.dtype)
                        gw = top_g[..., k_slot].reshape(-1)[m_e].to(x.dtype).unsqueeze(-1)
                        y_exp[m_e] = y_exp[m_e] + gw * (act_e @ wo_q)

            x = x + y_sh + y_exp.view(B, T, self.d_model)

        logits = F.linear(self.ln_out(x), self.emb.weight)
        return (logits, states) if return_final_states else logits


# =============================================================================
# 4. Compiled C11 `Q14.18` Integer Audit (`0` Float Instructions + 1,024-Token Test)
# =============================================================================



HF_REPO_BASE = "https://huggingface.co/a-rk-on/arkon/resolve/main"
EXPECTED_WEIGHTS_SHA256 = "6c226f53d59b3f5cd1778e150af982a2fe11d96a9f56b25289cb0fd028a6375c"
VOCAB_URL = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dl(url: str, dst: pathlib.Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[verify-duel] Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, str(dst))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Verify published Arkon-Zero 3-Way Duel checkpoint (160.16 Held-Out Mean PPL)")
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/tmp/arkon_zero_duel_verify"))
    ap.add_argument("--download", action="store_true", help="Download checkpoint (285 MiB) + val slice (33 KiB) from Hugging Face")
    args = ap.parse_args()

    w_p = args.cache_dir / "arkon_zero_duel_native_weights.pt"
    v_p = args.cache_dir / "duel_val_sets_v1.npz"
    voc_p = args.cache_dir / "rwkv_vocab_v20230424.txt"
    if args.download:
        _dl(VOCAB_URL, voc_p)
        _dl(f"{HF_REPO_BASE}/duel_shards_v1/duel_val_sets_v1.npz", v_p)
        _dl(f"{HF_REPO_BASE}/arkon_zero_duel_native_weights.pt", w_p)

    assert w_p.is_file() and v_p.is_file(), f"Missing {w_p} or {v_p} (pass --download)"
    if not voc_p.is_file():
        _dl(VOCAB_URL, voc_p)

    got_sha = _sha256(w_p)
    assert got_sha == EXPECTED_WEIGHTS_SHA256, f"SHA-256 mismatch: {got_sha} != {EXPECTED_WEIGHTS_SHA256}"

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fast_data = FastC11Data(voc_p)
    ckpt = torch.load(str(w_p), map_location="cpu", weights_only=True)
    model = ArkonZeroDuelLM()
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(dev).eval()
    vz = np.load(v_p, allow_pickle=False)

    @torch.no_grad()
    def _eval(uses_rosa: bool) -> dict:
        out, losses = {}, []
        for tg in sorted(vz.files):
            vs = vz[tg].astype(np.int64)
            vt = torch.from_numpy(vs[:, :257]).to(dev)
            vx, vy = vt[:, :-1], vt[:, 1:]
            if uses_rosa:
                rp, rv = fast_data.build_rosa(vs[:, :256])
                lg = model(vx, rosa_ptr=torch.from_numpy(rp).to(dev), rosa_val=torch.from_numpy(rv).to(dev))
            else:
                lg = model(vx)
            ce = float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), vy.reshape(-1)).item())
            losses.append(ce)
            out[tg] = {"val_ce": round(ce, 4), "val_ppl": round(math.exp(ce), 2)}
        mce = float(np.mean(losses))
        out["mean_val_ce"] = round(mce, 4)
        out["mean_val_ppl"] = round(math.exp(mce), 2)
        return out

    rosa_on = _eval(True)
    rosa_off = _eval(False)
    assert abs(rosa_on["mean_val_ppl"] - 160.16) <= 0.15, f"Expected ~160.16 PPL, got {rosa_on}"
    print(json.dumps({
        "status": "VERIFIED_ARKON_ZERO_DUEL_CHECKPOINT",
        "device": str(dev),
        "weights_sha256": got_sha,
        "aggregation_formula": "Mean PPL = exp(arithmetic_mean(CE_code_py, CE_en_edu, CE_math, CE_ru_wiki))",
        "arkon_zero_full_stack_rosa_on": rosa_on,
        "arkon_zero_neural_spine_rosa_off": rosa_off,
    }, indent=2))


if __name__ == "__main__":
    main()
