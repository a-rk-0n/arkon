#!/usr/bin/env python3
"""
`arkon_alphabet_micro_wkv7.py` — Волна №6, Стенд 6.5c (`Arkon-1` Recurrent Micro-WKV-7 Byte Decoder):
  **Рекуррентная байтовая микро-ячейка `1-Layer WKV-7 (d = 512, H = 8 × 64, |V_byte| = 257)`
  для двухскоростной BPE-free головы — беспотерьная свободная авторегрессия без `1.00 GiB` BPE-таблиц**.

Решает фундаментальный сбой плоской линейной слотовой головы Стенда 6.5b (`0/36` и `0/12` в свободной
генерации без teacher forcing из-за отсутствия внутрипатчевого рекуррентного состояния):
  1. **Непрерывный байтовый DPLR-стейт `S_micro ∈ R^{8 × 64 × 64}` (`128 KiB` FP32) + `x_prev ∈ R^{512}`:**
     Стейт микро-ячейки НЕ сбрасывается на границах макро-патчей, а течёт непрерывно сквозь весь документ
     и генерацию (`BOS=257, b_{0,0}, ..., b_{0,m_0-1}, EOP=256, b_{1,0}, ...`), синхронизируясь на каждом
     макро-шаге `t` через вентильную проекцию макро-вектора `xo_t ∈ R^{4096}` (`W_cond: 4096 -> 512`, `4.0 MiB` BF16).
  2. **Точная `1-Layer WKV-7` (`H = 8` голов × `64`, `GroupNorm`, `ChannelMix ReLU² 512 -> 1024 -> 512`):**
     Общий объём весов `< 8.5 MiB` `BF16` (`~8.43 MiB` вместо `512.0 MiB` `head.weight` — сжатие в `60.7×`,
     а вместе с `16.0 MiB` `AlphabetBytePatchWoodburyEncoder` + `0.125 MiB` `BytePatchBoundaryFilter` =
     `~24.55 MiB` полного BPE-free I/O вместо `1 024.0 MiB` `emb + head` — экономия `~1.00 GiB` HBM/RAM!).
  3. **Факторизованное слияние `P_micro(EOP = 256)` × `RFC-3629 UTF-8 FSM` × `StateGuidedAlphabetROSA (|V| = 256)`:**
     Решение о завершении макро-патча (`EOP = 256`) принимается по несмещённой вероятности `P_micro(EOP)`
     строго на границах полных кодовых точек UTF-8 (`100%` валидный UTF-8 по построению!), после чего
     байтовый приор единого автомата `StateGuidedAlphabetROSA (256)` направляет выбор байта `0..255`
     без растяжения и отравления границ макро-патчей.
  4. **Анонимный битовый сегментатор `BytePatchBoundaryFilter` (`128 KiB`, `0` `RWKVWorldTokenizer`, `0` token IDs):**
     Позволяет в режиме `Arm 5c` полностью удалить `RWKVWorldTokenizer`, `emb.weight` и `head.weight` на инференсе
     (`bytes -> PatchEncoder -> 7.2B Macro WKV-7 -> Micro-WKV7 Byte Decoder -> bytes`).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_alphabet_rosa import StateGuidedAlphabetROSA, is_utf8_lead_boundary
except ImportError:
    from arkon_alphabet_rosa import StateGuidedAlphabetROSA, is_utf8_lead_boundary  # type: ignore[no-redef]

EOP_TOKEN_ID: int = 256
BOS_TOKEN_ID: int = 257
MICRO_VOCAB_SIZE: int = 257        # 0..255 UTF-8 bytes + 256 EOP
MICRO_INPUT_VOCAB_SIZE: int = 258  # 0..255 UTF-8 bytes + 256 EOP + 257 BOS


# ==============================================================================
# 1. Exact RFC-3629 UTF-8 Byte-Level Finite-State Machine (`100%` Valid UTF-8)
# ==============================================================================

def utf8_expected_continuation_bytes(lead_byte: int) -> int:
    """
    Returns expected number of UTF-8 continuation bytes (`0..3`) after `lead_byte`,
    or `-1` if `lead_byte` is not a valid RFC-3629 UTF-8 lead byte.
    """
    b = int(lead_byte)
    if 0x00 <= b <= 0x7F:
        return 0
    if 0xC2 <= b <= 0xDF:
        return 1
    if 0xE0 <= b <= 0xEF:
        return 2
    if 0xF0 <= b <= 0xF4:
        return 3
    return -1


def utf8_valid_byte_mask_256(
    need_cont: int,
    active_lead: int = -1,
    is_first_cont: bool = False,
) -> np.ndarray:
    """
    Returns a `bool[256]` mask of RFC-3629 valid next UTF-8 bytes given current multi-byte state:
      - `need_cont == 0`: ASCII `0x00..0x7F` and valid multi-byte leads `0xC2..0xF4` (excludes `0xC0..0xC1`, `0xF5..0xFF`, `0x80..0xBF`),
      - `need_cont > 0`: continuation bytes `0x80..0xBF`, tightened on `is_first_cont` for `0xE0` (no overlong),
        `0xED` (no UTF-16 surrogates `U+D800..U+DFFF`), `0xF0` (no overlong 4-byte), and `0xF4` (`<= U+10FFFF`).
    """
    mask = np.zeros((256,), dtype=np.bool_)
    if need_cont <= 0:
        mask[0x00:0x80] = True
        mask[0xC2:0xF5] = True
        return mask

    if is_first_cont:
        if active_lead == 0xE0:
            mask[0xA0:0xC0] = True
            return mask
        if active_lead == 0xED:
            mask[0x80:0xA0] = True
            return mask
        if active_lead == 0xF0:
            mask[0x90:0xC0] = True
            return mask
        if active_lead == 0xF4:
            mask[0x80:0x90] = True
            return mask

    mask[0x80:0xC0] = True
    return mask


def is_valid_utf8_bytes(raw: bytes | bytearray | memoryview) -> bool:
    """Returns `True` iff `raw` is strictly valid RFC-3629 UTF-8."""
    try:
        bytes(raw).decode("utf-8", errors="strict")
        return True
    except UnicodeDecodeError:
        return False


def utf8_tail_state(prefix_bytes: bytes | bytearray) -> Tuple[int, int, bool]:
    """
    Inspects up to the last 3 bytes of `prefix_bytes` and returns `(need_cont, active_lead, is_first_cont)`
    in case `prefix_bytes` ended inside an unfinished multi-byte UTF-8 character (`0` if complete).
    """
    n = len(prefix_bytes)
    if n == 0:
        return 0, -1, False
    # Scan back at most 3 continuation bytes `0x80..0xBF`
    cont_seen = 0
    idx = n - 1
    while idx >= 0 and cont_seen < 3 and (prefix_bytes[idx] & 0xC0) == 0x80:
        cont_seen += 1
        idx -= 1
    if idx < 0:
        return 0, -1, False
    lead = int(prefix_bytes[idx])
    exp_c = utf8_expected_continuation_bytes(lead)
    if exp_c <= 0 or cont_seen >= exp_c:
        return 0, -1, False
    rem = exp_c - cont_seen
    return rem, lead, (cont_seen == 0)


# ==============================================================================
# 2. `BytePatchBoundaryFilter` (`128 KiB` Anonymous `0`-Tokenizer Patch Segmenter)
# ==============================================================================

_HASH_SALTS_64 = (
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xD6E8FEB86659FD93,
    0xA0761D6478BD642F,
    0xE7037ED1A0B428DB,
)


def _bloom_positions_6(span: bytes, num_bits: int) -> Tuple[int, int, int, int, int, int]:
    mask64 = 0xFFFFFFFFFFFFFFFF
    h1 = 0xCBF29CE484222325
    h2 = len(span) * 0x9E3779B97F4A7C15
    for idx_b, b in enumerate(span):
        ub = int(b)
        h1 = ((h1 ^ ub) * 0x100000001B3) & mask64
        h2 = ((h2 + ((ub + 17) * (idx_b + 1) * 0xBF58476D1CE4E5B9)) ^ (h1 >> 23)) & mask64
    m = int(num_bits)
    p0 = int((((h1 ^ _HASH_SALTS_64[0]) * 0xBF58476D1CE4E5B9) & mask64) % m)
    p1 = int((((h2 ^ _HASH_SALTS_64[1]) * 0x94D049BB133111EB) & mask64) % m)
    p2 = int(((((h1 >> 13) ^ h2 ^ _HASH_SALTS_64[2]) * 0xD6E8FEB86659FD93) & mask64) % m)
    p3 = int(((((h2 >> 19) ^ h1 ^ _HASH_SALTS_64[3]) * 0x9E3779B97F4A7C15) & mask64) % m)
    p4 = int(((((h1 >> 29) + h2 + _HASH_SALTS_64[4]) * 0xA0761D6478BD642F) & mask64) % m)
    p5 = int(((((h2 >> 37) + h1 + _HASH_SALTS_64[5]) * 0xE7037ED1A0B428DB) & mask64) % m)
    return (p0, p1, p2, p3, p4, p5)


@dataclasses.dataclass(frozen=True)
class BytePatchBoundaryFilter:
    """
    `128..256 KiB` (`0.125..0.25 MiB`) anonymous bitset for BPE-table-free (`0` `RWKVWorldTokenizer`, `0` token IDs,
    `0` vocabulary strings!) greedy UTF-8 input byte-patch segmentation in `Arm 5c`:
      - Every single UTF-8 codepoint (`1..4` bytes) is always a valid atomic fallback patch,
      - Multi-byte UTF-8-aligned spans (`2..max_patch_bytes`) are tested against 6 SplitMix64/FNV-1a bits,
        preserving exact `b"".join(patches) == raw_bytes` lossless UTF-8 identity!
    """

    bit_words: np.ndarray  # uint64[num_bits // 64]
    num_bits: int = 2_097_152
    max_patch_bytes: int = 16

    def serialized_bytes(self) -> int:
        return int(self.bit_words.nbytes)

    @classmethod
    def fit_from_patches(
        cls,
        patches: Sequence[bytes],
        num_bits: int = 2_097_152,
        max_patch_bytes: int = 16,
    ) -> "BytePatchBoundaryFilter":
        if num_bits % 64 != 0 or num_bits <= 0:
            raise ValueError(f"`num_bits` must be a positive multiple of 64, got {num_bits}")
        words = np.zeros((num_bits // 64,), dtype=np.uint64)
        for pb in patches:
            b = bytes(pb)
            if 2 <= len(b) <= max_patch_bytes:
                for pos in _bloom_positions_6(b, num_bits):
                    words[pos >> 6] |= np.uint64(1) << np.uint64(pos & 63)
        return cls(bit_words=words, num_bits=int(num_bits), max_patch_bytes=int(max_patch_bytes))

    def contains_multi_byte(self, span: bytes) -> bool:
        if len(span) < 2 or len(span) > self.max_patch_bytes:
            return len(span) == 1
        w = self.bit_words
        for pos in _bloom_positions_6(span, self.num_bits):
            if (int(w[pos >> 6]) & (1 << (pos & 63))) == 0:
                return False
        return True

    def _single_codepoint_len(self, buf: bytes, idx: int) -> int:
        n = len(buf)
        exp_c = utf8_expected_continuation_bytes(buf[idx])
        if exp_c <= 0:
            return 1
        end = min(n, idx + 1 + exp_c)
        j = idx + 1
        while j < end and (buf[j] & 0xC0) == 0x80:
            j += 1
        return max(1, j - idx)

    def first_patch(self, raw_bytes: bytes | bytearray) -> bytes:
        b = bytes(raw_bytes)
        n = len(b)
        if n == 0:
            return b""
        max_l = min(self.max_patch_bytes, n)
        for ln in range(max_l, 1, -1):
            if is_utf8_lead_boundary(b, ln) and self.contains_multi_byte(b[:ln]):
                return b[:ln]
        cp_l = self._single_codepoint_len(b, 0)
        return b[:cp_l]

    def segment_bytes(self, raw_bytes: bytes | bytearray) -> List[bytes]:
        b = bytes(raw_bytes)
        n = len(b)
        if n == 0:
            return []
        out: List[bytes] = []
        idx = 0
        max_p = self.max_patch_bytes
        while idx < n:
            max_l = min(max_p, n - idx)
            matched_len = 0
            for ln in range(max_l, 1, -1):
                if is_utf8_lead_boundary(b, idx + ln) and self.contains_multi_byte(b[idx : idx + ln]):
                    matched_len = ln
                    break
            if matched_len <= 0:
                matched_len = self._single_codepoint_len(b, idx)
            out.append(b[idx : idx + matched_len])
            idx += matched_len
        return out


# ==============================================================================
# 3. `MicroWKV7ByteDecoder` (`1-Layer WKV-7`, `d=512`, `H=8×64`, `|V_byte|=257`)
# ==============================================================================

def _ln_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return (np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(np.clip(x, -50.0, 50.0))))).astype(np.float32)


@dataclasses.dataclass
class MicroWKV7State:
    """
    Persistent continuous byte-level recurrent state (`132 KiB` total FP32 at `d=512, H=8×64`):
      - `wkv`: `[H, head_dim, head_dim]` (`[8, 64, 64]` = `128.0 KiB` FP32 DPLR matrix state),
      - `att_prev`: `[d_model]` (`2.0 KiB` TimeMix token-shift vector),
      - `ffn_prev`: `[d_model]` (`2.0 KiB` ChannelMix token-shift vector).
    """

    wkv: np.ndarray
    att_prev: np.ndarray
    ffn_prev: np.ndarray

    @classmethod
    def zero(cls, n_head: int = 8, head_dim: int = 64, d_model: int = 512) -> "MicroWKV7State":
        return cls(
            wkv=np.zeros((int(n_head), int(head_dim), int(head_dim)), dtype=np.float32),
            att_prev=np.zeros((int(d_model),), dtype=np.float32),
            ffn_prev=np.zeros((int(d_model),), dtype=np.float32),
        )

    def copy(self) -> "MicroWKV7State":
        return MicroWKV7State(
            wkv=self.wkv.copy(),
            att_prev=self.att_prev.copy(),
            ffn_prev=self.ffn_prev.copy(),
        )

    def state_bytes_fp32(self) -> int:
        return int(self.wkv.nbytes + self.att_prev.nbytes + self.ffn_prev.nbytes)


@dataclasses.dataclass
class MicroWKV7ByteDecoder:
    """
    `1-Layer Micro-WKV-7` Recurrent Byte+EOP Decoder (`< 8.5 MiB` `BF16` at `d_macro=4096, d_model=512, H=8×64`):
      - `w_cond` (`[4096, 512]`, `4.00 MiB` BF16) + slot-gated conditioning `g_slot`, `alpha_macro`,
      - `e_byte` (`[258, 512]`: `0..255` UTF-8 bytes, `256` EOP, `257` BOS) + `e_slot` (`[12, 512]`),
      - Exact `1-Layer WKV-7` (`H = 8` heads × `64` dim, `S_micro ∈ R^{8×64×64}` continuous across patches!),
      - `ChannelMix ReLU²` (`512 -> 1024 -> 512`),
      - Weight-tied + low-rank decoupled `[512 -> 257]` byte + `EOP=256` readout (`E_byte[:257].T + u_out @ v_out + b_out`).
    """

    d_macro: int
    d_model: int
    n_head: int
    head_dim: int
    ffn_dim: int
    vocab_size: int
    n_slots: int
    lora_rank: int
    out_rank: int

    # Macro conditioning & byte/slot embeddings
    w_cond: np.ndarray        # [d_macro, d_model]
    b_cond: np.ndarray        # [d_model]
    e_byte: np.ndarray        # [258, d_model]
    e_slot: np.ndarray        # [n_slots, d_model]
    g_slot: np.ndarray        # [n_slots, d_model]
    alpha_macro: np.ndarray   # [n_slots, d_model]
    ln_in_w: np.ndarray       # [d_model]
    ln_in_b: np.ndarray       # [d_model]

    # 1-Layer WKV-7 TimeMix
    ln1_w: np.ndarray         # [d_model]
    ln1_b: np.ndarray         # [d_model]
    x_r: np.ndarray           # [d_model]
    x_w: np.ndarray           # [d_model]
    x_k: np.ndarray           # [d_model]
    x_v: np.ndarray           # [d_model]
    x_a: np.ndarray           # [d_model]
    x_g: np.ndarray           # [d_model]
    w_r: np.ndarray           # [d_model, d_model]
    w_k: np.ndarray           # [d_model, d_model]
    w_v: np.ndarray           # [d_model, d_model]
    w_o: np.ndarray           # [d_model, d_model]
    w0: np.ndarray            # [d_model]
    w1: np.ndarray            # [d_model, lora_rank]
    w2: np.ndarray            # [lora_rank, d_model]
    a0: np.ndarray            # [d_model]
    a1: np.ndarray            # [d_model, lora_rank]
    a2: np.ndarray            # [lora_rank, d_model]
    g1: np.ndarray            # [d_model, lora_rank]
    g2: np.ndarray            # [lora_rank, d_model]
    k_k: np.ndarray           # [d_model]
    k_a: np.ndarray           # [d_model]
    r_k: np.ndarray           # [d_model]
    ln_x_w: np.ndarray        # [d_model]
    ln_x_b: np.ndarray        # [d_model]

    # ChannelMix ReLU^2 (`d_model -> ffn_dim -> d_model`)
    ln2_w: np.ndarray         # [d_model]
    ln2_b: np.ndarray         # [d_model]
    ffn_x_k: np.ndarray       # [d_model]
    w_fk: np.ndarray          # [d_model, ffn_dim]
    w_fv: np.ndarray          # [ffn_dim, d_model]

    # Output LayerNorm + `[d_model -> 257]` Head (`E_byte[:257].T + u_out @ v_out + b_out`)
    ln_out_w: np.ndarray      # [d_model]
    ln_out_b: np.ndarray      # [d_model]
    u_out: np.ndarray         # [d_model, out_rank]
    v_out: np.ndarray         # [out_rank, vocab_size]
    b_out: np.ndarray         # [vocab_size]

    train_loss_start: float = 0.0
    train_loss_end: float = 0.0

    def zero_state(self) -> MicroWKV7State:
        return MicroWKV7State.zero(n_head=self.n_head, head_dim=self.head_dim, d_model=self.d_model)

    def param_arrays(self) -> Dict[str, np.ndarray]:
        names = (
            "w_cond", "b_cond", "e_byte", "e_slot", "g_slot", "alpha_macro", "ln_in_w", "ln_in_b",
            "ln1_w", "ln1_b", "x_r", "x_w", "x_k", "x_v", "x_a", "x_g",
            "w_r", "w_k", "w_v", "w_o",
            "w0", "w1", "w2", "a0", "a1", "a2", "g1", "g2",
            "k_k", "k_a", "r_k", "ln_x_w", "ln_x_b",
            "ln2_w", "ln2_b", "ffn_x_k", "w_fk", "w_fv",
            "ln_out_w", "ln_out_b", "u_out", "v_out", "b_out",
        )
        return {k: getattr(self, k) for k in names}

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self.param_arrays().values()))

    def serialized_bytes_bf16(self) -> int:
        return int(self.param_count() * 2)

    def serialized_mib_bf16(self) -> float:
        return round(self.serialized_bytes_bf16() / float(1024 * 1024), 4)

    @classmethod
    def init_random(
        cls,
        d_macro: int = 4096,
        d_model: int = 512,
        n_head: int = 8,
        head_dim: int = 64,
        ffn_dim: int = 1024,
        vocab_size: int = MICRO_VOCAB_SIZE,
        n_slots: int = 12,
        lora_rank: int = 16,
        out_rank: int = 16,
        seed: int = 20261212,
        macro_sample_mat: Optional[np.ndarray] = None,
        target_token_counts: Optional[np.ndarray] = None,
    ) -> "MicroWKV7ByteDecoder":
        if n_head * head_dim != d_model:
            raise ValueError(f"Expected n_head * head_dim == d_model, got {n_head} * {head_dim} != {d_model}")
        rng = np.random.default_rng(int(seed))

        def _orth_or_gauss(rows: int, cols: int, scale: float = 1.0) -> np.ndarray:
            g = rng.standard_normal((rows, cols)).astype(np.float32)
            if rows >= cols:
                q, _ = np.linalg.qr(g, mode="reduced")
                return (q * float(scale)).astype(np.float32)
            q, _ = np.linalg.qr(g.T, mode="reduced")
            return (q.T * float(scale)).astype(np.float32)

        # 1. Whitened SVD / PCA warmstart of `w_cond` (`d_macro -> d_model`)
        w_cond = _orth_or_gauss(d_macro, d_model, scale=0.55)
        if macro_sample_mat is not None and macro_sample_mat.shape[0] >= 16 and macro_sample_mat.shape[1] == d_macro:
            sub = np.asarray(macro_sample_mat[:4096], dtype=np.float32)
            rms_s = np.sqrt(np.mean(sub * sub, axis=-1, keepdims=True) + 1e-6)
            x_rms = sub / rms_s
            x_centered = x_rms - np.mean(x_rms, axis=0, keepdims=True)
            r_svd = min(int(d_model * 3 // 4), x_centered.shape[0] - 1, d_macro)
            if r_svd >= 4:
                if x_centered.shape[0] <= d_macro:
                    gram = (x_centered @ x_centered.T).astype(np.float64)
                    evals, evecs = np.linalg.eigh(gram)
                    idx_top = np.argsort(evals)[::-1][:r_svd]
                    v_raw = x_centered.T @ evecs[:, idx_top].astype(np.float32)
                    q_top, _ = np.linalg.qr(v_raw, mode="reduced")
                else:
                    cov = ((x_centered.T @ x_centered) / float(x_centered.shape[0])).astype(np.float64)
                    evals, evecs = np.linalg.eigh(cov)
                    idx_top = np.argsort(evals)[::-1][:r_svd]
                    q_top = evecs[:, idx_top].astype(np.float32)
                proj_std = np.std(x_rms @ q_top, axis=0, keepdims=True)
                w_svd = (q_top / np.maximum(proj_std, 0.35)) * 0.55
                w_cond[:, : q_top.shape[1]] = w_svd.astype(np.float32)

        b_cond = np.zeros((d_model,), dtype=np.float32)
        e_byte = (rng.standard_normal((MICRO_INPUT_VOCAB_SIZE, d_model)).astype(np.float32) * (0.65 / math.sqrt(d_model)))
        e_slot = (rng.standard_normal((n_slots, d_model)).astype(np.float32) * (0.35 / math.sqrt(d_model)))
        g_slot = np.full((n_slots, d_model), 1.1, dtype=np.float32)
        alpha_macro = np.full((n_slots, d_model), 0.30, dtype=np.float32)

        # Multi-scale RWKV-7 decay `w0`: fast (`+2.0`, ~1.3 bytes) -> slow (`-5.2`, ~285 bytes) per head
        ch_grid = np.linspace(2.0, -5.2, head_dim, dtype=np.float32)
        w0 = np.tile(ch_grid, n_head).astype(np.float32)
        a0 = np.full((d_model,), -0.25, dtype=np.float32)

        s_in = 1.0 / math.sqrt(float(d_model))
        s_res = 0.15 / math.sqrt(float(d_model))
        s_lora = 0.05 / math.sqrt(float(lora_rank))

        b_out = np.zeros((vocab_size,), dtype=np.float32)
        if target_token_counts is not None and target_token_counts.shape[0] == vocab_size:
            cnt = np.maximum(np.asarray(target_token_counts, dtype=np.float64), 0.5)
            b_out = np.log(cnt / np.sum(cnt)).astype(np.float32)

        return cls(
            d_macro=int(d_macro),
            d_model=int(d_model),
            n_head=int(n_head),
            head_dim=int(head_dim),
            ffn_dim=int(ffn_dim),
            vocab_size=int(vocab_size),
            n_slots=int(n_slots),
            lora_rank=int(lora_rank),
            out_rank=int(out_rank),
            w_cond=w_cond,
            b_cond=b_cond,
            e_byte=e_byte,
            e_slot=e_slot,
            g_slot=g_slot,
            alpha_macro=alpha_macro,
            ln_in_w=np.ones((d_model,), dtype=np.float32),
            ln_in_b=np.zeros((d_model,), dtype=np.float32),
            ln1_w=np.ones((d_model,), dtype=np.float32),
            ln1_b=np.zeros((d_model,), dtype=np.float32),
            x_r=np.full((d_model,), 0.35, dtype=np.float32),
            x_w=np.full((d_model,), 0.45, dtype=np.float32),
            x_k=np.full((d_model,), 0.45, dtype=np.float32),
            x_v=np.full((d_model,), 0.50, dtype=np.float32),
            x_a=np.full((d_model,), 0.40, dtype=np.float32),
            x_g=np.full((d_model,), 0.35, dtype=np.float32),
            w_r=(rng.standard_normal((d_model, d_model)).astype(np.float32) * s_in),
            w_k=(rng.standard_normal((d_model, d_model)).astype(np.float32) * s_in),
            w_v=(rng.standard_normal((d_model, d_model)).astype(np.float32) * s_in),
            w_o=(rng.standard_normal((d_model, d_model)).astype(np.float32) * s_res),
            w0=w0,
            w1=(rng.standard_normal((d_model, lora_rank)).astype(np.float32) * s_in),
            w2=(rng.standard_normal((lora_rank, d_model)).astype(np.float32) * s_lora),
            a0=a0,
            a1=(rng.standard_normal((d_model, lora_rank)).astype(np.float32) * s_in),
            a2=(rng.standard_normal((lora_rank, d_model)).astype(np.float32) * s_lora),
            g1=(rng.standard_normal((d_model, lora_rank)).astype(np.float32) * s_in),
            g2=(rng.standard_normal((lora_rank, d_model)).astype(np.float32) * (1.0 / math.sqrt(float(lora_rank)))),
            k_k=np.full((d_model,), 0.85, dtype=np.float32),
            k_a=np.full((d_model,), 0.65, dtype=np.float32),
            r_k=np.zeros((d_model,), dtype=np.float32),
            ln_x_w=np.ones((d_model,), dtype=np.float32),
            ln_x_b=np.zeros((d_model,), dtype=np.float32),
            ln2_w=np.ones((d_model,), dtype=np.float32),
            ln2_b=np.zeros((d_model,), dtype=np.float32),
            ffn_x_k=np.full((d_model,), 0.50, dtype=np.float32),
            w_fk=(rng.standard_normal((d_model, ffn_dim)).astype(np.float32) * s_in),
            w_fv=(rng.standard_normal((ffn_dim, d_model)).astype(np.float32) * (0.15 / math.sqrt(float(ffn_dim)))),
            ln_out_w=np.ones((d_model,), dtype=np.float32),
            ln_out_b=np.zeros((d_model,), dtype=np.float32),
            u_out=(rng.standard_normal((d_model, out_rank)).astype(np.float32) * s_in),
            v_out=np.zeros((out_rank, vocab_size), dtype=np.float32),
            b_out=b_out,
        )

    def project_macro_xo_np(self, macro_xo: np.ndarray) -> np.ndarray:
        """Computes `c_base = RMSNorm(macro_xo) @ W_cond + b_cond` (`[d_model]` or `[N, d_model]`)."""
        xo = np.asarray(macro_xo, dtype=np.float32)
        rms = np.sqrt(np.mean(xo * xo, axis=-1, keepdims=True) + 1e-6)
        return ((xo / rms) @ self.w_cond + self.b_cond).astype(np.float32)

    def _effective_w_out_np(self) -> np.ndarray:
        return (self.e_byte[: self.vocab_size].T + (self.u_out @ self.v_out)).astype(np.float32)

    def step_one_from_cbase_np(
        self,
        state: MicroWKV7State,
        prev_tok: int,
        c_base: np.ndarray,
        slot: int,
        w_out_cached: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, MicroWKV7State]:
        """Executes 1 exact recurrent `Micro-WKV-7` byte step given pre-projected `c_base ∈ R^{d_model}`."""
        H, N = self.n_head, self.head_dim
        s_cl = min(max(int(slot), 0), self.n_slots - 1)
        pt_cl = min(max(int(prev_tok), 0), MICRO_INPUT_VOCAB_SIZE - 1)

        c_tk = c_base * _sigmoid_np(self.g_slot[s_cl])
        u_raw = self.e_byte[pt_cl] + c_tk + self.e_slot[s_cl]
        x0 = _ln_np(u_raw, self.ln_in_w, self.ln_in_b)

        ln1_x = _ln_np(x0, self.ln1_w, self.ln1_b)
        xx = state.att_prev - ln1_x
        xr = ln1_x + xx * self.x_r
        xw = ln1_x + xx * self.x_w
        xk = ln1_x + xx * self.x_k
        xv = ln1_x + xx * self.x_v
        xa = ln1_x + xx * self.x_a
        xg = ln1_x + xx * self.x_g

        r = xr @ self.w_r
        k = xk @ self.w_k
        v = xv @ self.w_v
        wp = self.w0 + np.tanh(xw @ self.w1) @ self.w2
        w = -_softplus_np(-wp) - 0.5
        a = _sigmoid_np(self.a0 + (xa @ self.a1) @ self.a2)
        g = _sigmoid_np(xg @ self.g1) @ self.g2

        kk_raw = (k * self.k_k).reshape(H, N)
        kk = kk_raw / np.sqrt(np.maximum(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks = (k * (1.0 + (a - 1.0) * self.k_a)).reshape(H, N)
        d = np.exp(-np.exp(np.minimum(w.reshape(H, N), -0.4))).astype(np.float32)

        r_h = r.reshape(H, N)
        v_h = v.reshape(H, N)
        a_h = a.reshape(H, N)

        # Exact DPLR state update: `S_new = S * d - (S @ kk) @ (kk * a)^T + v @ ks^T`
        sa = np.sum(state.wkv * (-kk)[:, None, :], axis=-1)  # [H, N]
        wkv_new = (
            state.wkv * d[:, None, :]
            + sa[:, :, None] * (kk * a_h)[:, None, :]
            + v_h[:, :, None] * ks[:, None, :]
        ).astype(np.float32)

        y_h = np.sum(wkv_new * r_h[:, None, :], axis=-1)  # [H, N]
        mu_y = np.mean(y_h, axis=-1, keepdims=True)
        var_y = np.mean((y_h - mu_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y_h - mu_y) / np.sqrt(var_y + 64e-5)).reshape(self.d_model) * self.ln_x_w + self.ln_x_b
        bonus = (np.sum(r_h * ks * self.r_k.reshape(H, N), axis=-1, keepdims=True) * v_h).reshape(self.d_model)
        att_out = ((y_gn + bonus) * g) @ self.w_o
        x1 = x0 + att_out

        ln2_x = _ln_np(x1, self.ln2_w, self.ln2_b)
        kf = ln2_x + (state.ffn_prev - ln2_x) * self.ffn_x_k
        act = np.square(np.clip(np.maximum(kf @ self.w_fk, 0.0), 0.0, 32.0))
        x2 = x1 + act @ self.w_fv

        x_pre = x2 + self.alpha_macro[s_cl] * c_tk
        h_out = _ln_np(x_pre, self.ln_out_w, self.ln_out_b)
        w_out = w_out_cached if w_out_cached is not None else self._effective_w_out_np()
        logits = (h_out @ w_out + self.b_out).astype(np.float32)
        return logits, MicroWKV7State(wkv=wkv_new, att_prev=ln1_x.astype(np.float32), ffn_prev=ln2_x.astype(np.float32))

    def step_one_np(
        self,
        state: MicroWKV7State,
        prev_tok: int,
        macro_xo: np.ndarray,
        slot: int,
    ) -> Tuple[np.ndarray, MicroWKV7State]:
        """Executes 1 recurrent `Micro-WKV-7` step given raw `macro_xo ∈ R^{d_macro}`."""
        c_base = self.project_macro_xo_np(np.asarray(macro_xo, dtype=np.float32).reshape(-1))
        return self.step_one_from_cbase_np(state, prev_tok, c_base, slot)

    def forward_sequence_np(
        self,
        prev_toks: np.ndarray,
        macro_xo_per_step: np.ndarray,
        slots: np.ndarray,
        init_state: Optional[MicroWKV7State] = None,
    ) -> Tuple[np.ndarray, MicroWKV7State]:
        """Unrolls a `1D` causal micro-sequence `[L]` in pure NumPy, returning `(logits [L, 257], final_state)`."""
        pt_arr = np.asarray(prev_toks, dtype=np.int32).reshape(-1)
        sl_arr = np.asarray(slots, dtype=np.int32).reshape(-1)
        c_all = self.project_macro_xo_np(np.asarray(macro_xo_per_step, dtype=np.float32))
        st = init_state.copy() if init_state is not None else self.zero_state()
        w_out = self._effective_w_out_np()
        L = int(pt_arr.shape[0])
        out = np.empty((L, self.vocab_size), dtype=np.float32)
        for i in range(L):
            out[i], st = self.step_one_from_cbase_np(st, int(pt_arr[i]), c_all[i], int(sl_arr[i]), w_out_cached=w_out)
        return out, st

    def warmup_on_patches_np(
        self,
        macro_xo_seq: np.ndarray,
        target_patch_bytes: Sequence[bytes],
        init_state: Optional[MicroWKV7State] = None,
        start_with_bos: bool = True,
    ) -> MicroWKV7State:
        """
        Causally warms `MicroWKV7State` across `(macro_xo_seq[t], target_patch_bytes[t] + EOP)` for `t = 0..T-1`,
        leaving `state` synchronized right after the final `EOP = 256` prediction so the next patch begins cleanly
        with `prev_tok = EOP_TOKEN_ID (256)`!
        """
        st = init_state.copy() if init_state is not None else self.zero_state()
        n_p = min(int(macro_xo_seq.shape[0]), len(target_patch_bytes))
        if n_p == 0:
            return st
        c_bases = self.project_macro_xo_np(np.asarray(macro_xo_seq[:n_p], dtype=np.float32))
        w_out = self._effective_w_out_np()
        first_seen = False
        for t_i in range(n_p):
            pb = bytes(target_patch_bytes[t_i])
            if not pb:
                continue
            cb = c_bases[t_i]
            prev_t = BOS_TOKEN_ID if (start_with_bos and not first_seen) else EOP_TOKEN_ID
            first_seen = True
            for k_i, bv in enumerate(pb):
                _, st = self.step_one_from_cbase_np(st, prev_t, cb, k_i, w_out_cached=w_out)
                prev_t = int(bv)
            # Final intra-patch transition (where target is `EOP = 256`) so `last_byte` enters `S_micro`!
            _, st = self.step_one_from_cbase_np(st, prev_t, cb, len(pb), w_out_cached=w_out)
        return st

    def decode_patch_autoregressive_np(
        self,
        state: MicroWKV7State,
        macro_xo: np.ndarray,
        context_bytes: bytes = b"",
        rosa_engine: Optional[StateGuidedAlphabetROSA] = None,
        live_macro_wkv_state: Optional[np.ndarray] = None,
        prompt_anchor_bytes: Optional[bytes] = None,
        rosa_boost: float = 16.0,
        byte_temp: float = 1.65,
        eop_prob_threshold: float = 0.48,
        max_patch_bytes: int = 20,
        prev_tok_init: int = EOP_TOKEN_ID,
    ) -> Tuple[bytes, MicroWKV7State, int]:
        """
        Autoregressively decodes 1 variable-length UTF-8 byte patch (`1..max_patch_bytes`) + autonomous `EOP = 256`
        from `macro_xo ∈ R^{d_macro}` with `0` teacher forcing and `0` BPE table:
          1. Evaluates `P_micro(EOP)` on un-boosted `Micro-WKV-7` `[257]` logits strictly at complete UTF-8 boundaries,
          2. Enforces exact RFC-3629 UTF-8 continuation grammar (`100%` valid UTF-8 guaranteed!),
          3. Fuses `StateGuidedAlphabetROSA (|V|=256)` byte prior over valid UTF-8 byte candidates `0..255`,
          4. Preserves exact continuous `S_micro` transition alignment across `EOP = 256`.
        """
        c_base = self.project_macro_xo_np(np.asarray(macro_xo, dtype=np.float32).reshape(-1))
        w_out = self._effective_w_out_np()
        cur_state = state.copy()
        prev_tok = int(prev_tok_init)
        patch_buf = bytearray()

        need_cont, active_lead, is_first_cont = utf8_tail_state(context_bytes)
        hard_cap = int(max_patch_bytes) + 3  # +3 headroom to finish any open 2/3/4-byte UTF-8 codepoint
        pending_rosa_cp: bytes = b""
        pending_rosa_idx: int = 0
        pending_rosa_conf: float = 0.0

        for k_i in range(hard_cap + 1):
            lg_257, next_state = self.step_one_from_cbase_np(cur_state, prev_tok, c_base, k_i, w_out_cached=w_out)

            # Check autonomous `EOP = 256` ONLY after >= 1 byte and strictly at a complete UTF-8 codepoint boundary!
            if k_i >= 1 and need_cont == 0:
                mx = float(np.max(lg_257))
                exps = np.exp(np.clip(lg_257 - mx, -60.0, 0.0))
                p_eop = float(exps[EOP_TOKEN_ID] / max(float(np.sum(exps)), 1e-12))
                if p_eop >= float(eop_prob_threshold) or k_i >= int(max_patch_bytes):
                    # `next_state` already ingested `prev_tok` (final byte of `patch_buf`) at `(c_base, slot=k_i)`!
                    return bytes(patch_buf), next_state, k_i + 1

            cur_state = next_state
            valid_mask = utf8_valid_byte_mask_256(need_cont=need_cont, active_lead=active_lead, is_first_cont=is_first_cont)
            # Scale-invariant log-probability calibration (`argmax`-preserving when ROSA is 0, prevents logit-margin drowning!)
            inv_t = 1.0 / max(float(byte_temp), 0.1)
            lg_scaled = lg_257[:256].astype(np.float32) * inv_t
            mx_b = float(np.max(lg_scaled))
            lse_b = mx_b + math.log(max(float(np.sum(np.exp(np.clip(lg_scaled - mx_b, -60.0, 0.0)))), 1e-12))
            lg_b = lg_scaled - lse_b

            # Query `StateGuidedAlphabetROSA` strictly at complete UTF-8 codepoint boundaries (`need_cont == 0`)
            # so 2-byte Cyrillic uppercase `'Р'..'Я'` (`0xD0 0xA0..AF` -> folded `0xD1 0x80..8F`) NEVER queries mid-codepoint!
            if rosa_engine is not None and need_cont == 0:
                ctx_now = context_bytes + bytes(patch_buf)
                qa = rosa_engine.query_bytes(
                    ctx_now,
                    live_wkv_state=live_macro_wkv_state,
                    prompt_anchor_bytes=prompt_anchor_bytes,
                    harmonize_case=True,
                )
                if qa.gate_confidence > 0.05 and len(qa.predicted_bytes) >= 1:
                    cp_l = 1 + max(0, utf8_expected_continuation_bytes(qa.predicted_bytes[0]))
                    pending_rosa_cp = qa.predicted_bytes[: min(cp_l, len(qa.predicted_bytes))]
                    pending_rosa_idx = 0
                    pending_rosa_conf = float(qa.gate_confidence)
                else:
                    pending_rosa_cp = b""
                    pending_rosa_idx = 0
                    pending_rosa_conf = 0.0

            if pending_rosa_idx < len(pending_rosa_cp):
                rb = int(pending_rosa_cp[pending_rosa_idx])
                if 0 <= rb < 256 and valid_mask[rb]:
                    lg_b[rb] += float(rosa_boost) * pending_rosa_conf

            lg_b[~valid_mask] = -1e9
            b_pred = int(np.argmax(lg_b))
            patch_buf.append(b_pred)

            if pending_rosa_idx < len(pending_rosa_cp) and b_pred == int(pending_rosa_cp[pending_rosa_idx]):
                pending_rosa_idx += 1
            else:
                pending_rosa_cp = b""
                pending_rosa_idx = 0

            if need_cont > 0:
                need_cont -= 1
                is_first_cont = False
                if need_cont == 0:
                    active_lead = -1
            else:
                need_cont = max(0, utf8_expected_continuation_bytes(b_pred))
                active_lead = b_pred if need_cont > 0 else -1
                is_first_cont = (need_cont > 0)

            prev_tok = b_pred

        return bytes(patch_buf), cur_state, hard_cap + 1

    def save_npz(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        f16_dict = {f"p_{k}": v.astype(np.float16) for k, v in self.param_arrays().items()}
        meta = np.asarray(
            [
                self.d_macro, self.d_model, self.n_head, self.head_dim,
                self.ffn_dim, self.vocab_size, self.n_slots, self.lora_rank, self.out_rank,
            ],
            dtype=np.int32,
        )
        losses = np.asarray([self.train_loss_start, self.train_loss_end], dtype=np.float32)
        np.savez_compressed(str(p), meta=meta, losses=losses, **f16_dict)
        return int(p.stat().st_size)

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "MicroWKV7ByteDecoder":
        with np.load(str(path, allow_pickle=False)) as z:
            m = [int(x) for x in z["meta"].tolist()]
            ls = [float(x) for x in z["losses"].tolist()]
            kw = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("p_")}
            return cls(
                d_macro=m[0],
                d_model=m[1],
                n_head=m[2],
                head_dim=m[3],
                ffn_dim=m[4],
                vocab_size=m[5],
                n_slots=m[6],
                lora_rank=m[7],
                out_rank=m[8],
                train_loss_start=ls[0],
                train_loss_end=ls[1],
                **kw,
            )


# ==============================================================================
# 4. Unrolling `(Macro xo_t, Patch Bytes)` into Fixed-Length `1D` Micro Windows
# ==============================================================================

def build_utf8_aligned_rosa_byte_priors_np(
    rosa_engine: StateGuidedAlphabetROSA,
    prompt_bytes_causal: bytes,
    sol_bytes: bytes,
    prompt_anchor_bytes: Optional[bytes] = None,
    live_wkv_state: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Computes causal `[len(sol_bytes), 256]` byte priors from `StateGuidedAlphabetROSA (|V|=256)` strictly
    aligned to UTF-8 codepoint boundaries (`is_utf8_lead_boundary`), eliminating the mid-codepoint `0xD0 -> 0xD1`
    casefold drop on Russian Cyrillic uppercase `'Р'..'Я'` and `'Ё'`!
    """
    n_sb = len(sol_bytes)
    priors = np.zeros((n_sb, 256), dtype=np.float32)
    if n_sb == 0:
        return priors

    bi = 0
    while bi < n_sb:
        if not is_utf8_lead_boundary(sol_bytes, bi):
            bi += 1
            continue
        cp_len = 1 + max(0, utf8_expected_continuation_bytes(sol_bytes[bi]))
        cp_end = min(n_sb, bi + cp_len)
        ctx_bi = prompt_bytes_causal + sol_bytes[:bi]
        qa = rosa_engine.query_bytes(
            ctx_bi,
            live_wkv_state=live_wkv_state,
            prompt_anchor_bytes=prompt_anchor_bytes,
            harmonize_case=True,
        )
        if qa.gate_confidence > 0.05 and len(qa.predicted_bytes) >= 1:
            pred_b = qa.predicted_bytes
            conf = float(qa.gate_confidence)
            for off_k in range(cp_end - bi):
                if off_k >= len(pred_b):
                    break
                priors[bi + off_k, int(pred_b[off_k])] = conf
                # Causal teacher-forcing along intra-codepoint continuation bytes ONLY if prior bytes of this char matched!
                if int(sol_bytes[bi + off_k]) != int(pred_b[off_k]):
                    break
        bi = cp_end
    return priors


def unroll_patch_sequence_to_micro_tape_np(
    patch_byte_seqs: Sequence[bytes],
    macro_row_offset: int = 0,
    patch_loss_mask: Optional[np.ndarray] = None,
    n_slots: int = 12,
    start_with_bos: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Unrolls `T_macro` byte patches `[p_0, ..., p_{T-1}]` into a single continuous `1D` causal tape:
      - `prev_toks`:  `[BOS(257), p_{0,0}, ..., p_{0,m_0-1}, EOP(256), p_{1,0}, ...]`
      - `target_toks`:`[p_{0,0}, ..., p_{0,m_0-1}, EOP(256), p_{1,0}, ..., EOP(256)]`
      - `slots`:      `[0,       1,       ..., m_0,          0,        1,       ...]` (clamped to `n_slots - 1`)
      - `macro_ptrs`: `[off+0,   off+0,   ..., off+0,        off+1,    off+1,   ...]`
      - `loss_mask`:  `float32[L_total]` (`1.0` where `patch_loss_mask[t] > 0.5`)
      - `is_byte_pos`:`bool[L_total]` (`True` for target UTF-8 bytes `0..255`, `False` for target `EOP=256`)
    """
    prev_l: List[int] = []
    tgt_l: List[int] = []
    slot_l: List[int] = []
    mptr_l: List[int] = []
    lmsk_l: List[float] = []
    is_b_l: List[bool] = []

    max_s = int(n_slots) - 1
    first_seen = False
    for t_i, raw_p in enumerate(patch_byte_seqs):
        pb = bytes(raw_p)
        if not pb:
            continue
        w_t = float(patch_loss_mask[t_i]) if patch_loss_mask is not None else 1.0
        mp = int(macro_row_offset) + t_i
        prev_t = BOS_TOKEN_ID if (start_with_bos and not first_seen) else EOP_TOKEN_ID
        first_seen = True

        for k_i, bv in enumerate(pb):
            prev_l.append(prev_t)
            tgt_l.append(int(bv))
            slot_l.append(min(k_i, max_s))
            mptr_l.append(mp)
            lmsk_l.append(w_t)
            is_b_l.append(True)
            prev_t = int(bv)

        # `EOP = 256` target step at `k = len(pb)`
        prev_l.append(prev_t)
        tgt_l.append(EOP_TOKEN_ID)
        slot_l.append(min(len(pb), max_s))
        mptr_l.append(mp)
        lmsk_l.append(w_t)
        is_b_l.append(False)

    return {
        "prev_toks": np.asarray(prev_l, dtype=np.int32),
        "target_toks": np.asarray(tgt_l, dtype=np.int32),
        "slots": np.asarray(slot_l, dtype=np.int32),
        "macro_ptrs": np.asarray(mptr_l, dtype=np.int32),
        "loss_mask": np.asarray(lmsk_l, dtype=np.float32),
        "is_byte_pos": np.asarray(is_b_l, dtype=np.bool_),
    }


def pack_tasks_to_micro_windows_np(
    task_patch_lists: Sequence[Sequence[bytes]],
    window_len: int = 512,
    stride: int = 320,
    burnin_steps: int = 64,
    n_slots: int = 12,
) -> Dict[str, np.ndarray]:
    """
    Packs multiple document/task patch lists into `[N_windows, window_len]` arrays for batched JAX TPU training.
    Shifted windows (`start > 0`) snap to the nearest patch boundary (`slot == 0`, `prev_tok == EOP`) and mask out
    the first `burnin_steps` positions (`loss_mask = 0.0`) so gradients ALWAYS see warm recurrent `S_micro` state!
    """
    win_prev: List[np.ndarray] = []
    win_tgt: List[np.ndarray] = []
    win_slot: List[np.ndarray] = []
    win_mptr: List[np.ndarray] = []
    win_mask: List[np.ndarray] = []
    tok_counts = np.zeros((MICRO_VOCAB_SIZE,), dtype=np.float64)

    macro_cursor = 0
    W = int(window_len)
    S = max(64, int(stride))

    for patches in task_patch_lists:
        n_p = len(patches)
        if n_p == 0:
            continue
        tape = unroll_patch_sequence_to_micro_tape_np(
            patches, macro_row_offset=macro_cursor, n_slots=n_slots, start_with_bos=True
        )
        macro_cursor += n_p
        L = int(tape["target_toks"].shape[0])
        if L == 0:
            continue
        np.add.at(tok_counts, tape["target_toks"], 1.0)

        starts = [0]
        cur_s = S
        while cur_s < L - 32:
            # Snap `cur_s` backward to the nearest patch start (`slots == 0`)
            snap = cur_s
            while snap > starts[-1] + 16 and int(tape["slots"][snap]) != 0:
                snap -= 1
            if snap > starts[-1] + 16:
                starts.append(snap)
            cur_s += S

        for idx_w, st_pos in enumerate(starts):
            en_pos = min(L, st_pos + W)
            m_len = en_pos - st_pos
            p_row = np.full((W,), EOP_TOKEN_ID, dtype=np.int32)
            y_row = np.full((W,), EOP_TOKEN_ID, dtype=np.int32)
            s_row = np.zeros((W,), dtype=np.int32)
            mp_row = np.full((W,), int(tape["macro_ptrs"][en_pos - 1]), dtype=np.int32)
            mk_row = np.zeros((W,), dtype=np.float32)

            p_row[:m_len] = tape["prev_toks"][st_pos:en_pos]
            y_row[:m_len] = tape["target_toks"][st_pos:en_pos]
            s_row[:m_len] = tape["slots"][st_pos:en_pos]
            mp_row[:m_len] = tape["macro_ptrs"][st_pos:en_pos]
            mk_row[:m_len] = tape["loss_mask"][st_pos:en_pos]

            if idx_w > 0 and burnin_steps > 0:
                mk_row[: min(int(burnin_steps), m_len)] = 0.0

            if float(np.sum(mk_row)) > 0.5:
                win_prev.append(p_row)
                win_tgt.append(y_row)
                win_slot.append(s_row)
                win_mptr.append(mp_row)
                win_mask.append(mk_row)
            if en_pos >= L:
                break

    return {
        "prev_toks": np.stack(win_prev, axis=0),
        "target_toks": np.stack(win_tgt, axis=0),
        "slots": np.stack(win_slot, axis=0),
        "macro_ptrs": np.stack(win_mptr, axis=0),
        "loss_masks": np.stack(win_mask, axis=0),
        "target_token_counts": tok_counts.astype(np.float32),
        "total_macro_patches": np.int32(macro_cursor),
    }


# ==============================================================================
# 5. Pure-NumPy Analytical Output/Skip Calibrator (Local CPU Tests without JAX)
# ==============================================================================

def fit_micro_wkv7_readout_ridge_np(
    decoder: MicroWKV7ByteDecoder,
    macro_xo_seq: np.ndarray,
    patch_byte_seqs: Sequence[bytes],
    ridge_lambda: float = 0.5,
    newton_steps: int = 12,
    step_eta: float = 2.4,
) -> MicroWKV7ByteDecoder:
    """
    Fast pure-NumPy Böhning-Newton solver updating `(u_out, v_out, b_out)` on top of the unrolled
    recurrent `Micro-WKV-7` hidden states `h_out ∈ R^{N_micro × d_model}` (`0` JAX dependency so local
    Windows ARM64 unit tests can fit & verify end-to-end multi-patch byte+EOP autoregressive decoding!).
    """
    tape = unroll_patch_sequence_to_micro_tape_np(
        patch_byte_seqs, macro_row_offset=0, n_slots=decoder.n_slots, start_with_bos=True
    )
    pt_arr = tape["prev_toks"]
    yt_arr = tape["target_toks"]
    sl_arr = tape["slots"]
    mp_arr = tape["macro_ptrs"]
    L = int(yt_arr.shape[0])

    c_all = decoder.project_macro_xo_np(np.asarray(macro_xo_seq, dtype=np.float32))[mp_arr]
    st = decoder.zero_state()
    H, N = decoder.n_head, decoder.head_dim
    h_mat = np.empty((L, decoder.d_model), dtype=np.float32)

    for i in range(L):
        s_cl = int(sl_arr[i])
        pt_cl = int(pt_arr[i])
        c_tk = c_all[i] * _sigmoid_np(decoder.g_slot[s_cl])
        x0 = _ln_np(decoder.e_byte[pt_cl] + c_tk + decoder.e_slot[s_cl], decoder.ln_in_w, decoder.ln_in_b)
        ln1_x = _ln_np(x0, decoder.ln1_w, decoder.ln1_b)
        xx = st.att_prev - ln1_x
        r = (ln1_x + xx * decoder.x_r) @ decoder.w_r
        k = (ln1_x + xx * decoder.x_k) @ decoder.w_k
        v = (ln1_x + xx * decoder.x_v) @ decoder.w_v
        wp = decoder.w0 + np.tanh((ln1_x + xx * decoder.x_w) @ decoder.w1) @ decoder.w2
        w = -_softplus_np(-wp) - 0.5
        a = _sigmoid_np(decoder.a0 + ((ln1_x + xx * decoder.x_a) @ decoder.a1) @ decoder.a2)
        g = _sigmoid_np((ln1_x + xx * decoder.x_g) @ decoder.g1) @ decoder.g2

        kk_raw = (k * decoder.k_k).reshape(H, N)
        kk = kk_raw / np.sqrt(np.maximum(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks = (k * (1.0 + (a - 1.0) * decoder.k_a)).reshape(H, N)
        d = np.exp(-np.exp(np.minimum(w.reshape(H, N), -0.4))).astype(np.float32)
        r_h, v_h, a_h = r.reshape(H, N), v.reshape(H, N), a.reshape(H, N)
        sa = np.sum(st.wkv * (-kk)[:, None, :], axis=-1)
        wkv_new = (
            st.wkv * d[:, None, :]
            + sa[:, :, None] * (kk * a_h)[:, None, :]
            + v_h[:, :, None] * ks[:, None, :]
        ).astype(np.float32)
        y_h = np.sum(wkv_new * r_h[:, None, :], axis=-1)
        mu_y = np.mean(y_h, axis=-1, keepdims=True)
        var_y = np.mean((y_h - mu_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y_h - mu_y) / np.sqrt(var_y + 64e-5)).reshape(decoder.d_model) * decoder.ln_x_w + decoder.ln_x_b
        bonus = (np.sum(r_h * ks * decoder.r_k.reshape(H, N), axis=-1, keepdims=True) * v_h).reshape(decoder.d_model)
        x1 = x0 + ((y_gn + bonus) * g) @ decoder.w_o
        ln2_x = _ln_np(x1, decoder.ln2_w, decoder.ln2_b)
        kf = ln2_x + (st.ffn_prev - ln2_x) * decoder.ffn_x_k
        x2 = x1 + np.square(np.clip(np.maximum(kf @ decoder.w_fk, 0.0), 0.0, 32.0)) @ decoder.w_fv
        h_mat[i] = _ln_np(x2 + decoder.alpha_macro[s_cl] * c_tk, decoder.ln_out_w, decoder.ln_out_b)
        st = MicroWKV7State(wkv=wkv_new, att_prev=ln1_x.astype(np.float32), ffn_prev=ln2_x.astype(np.float32))

    # Solve low-rank `delta_W = u_out @ v_out` + `b_out` on top of base `h_mat @ e_byte[:V].T`
    r_eff = min(decoder.out_rank, decoder.d_model, L)
    _, _, vt = np.linalg.svd(h_mat - np.mean(h_mat, axis=0, keepdims=True), full_matrices=False)
    u_basis = np.zeros((decoder.d_model, decoder.out_rank), dtype=np.float32)
    u_basis[:, :r_eff] = vt[:r_eff].T.astype(np.float32)

    z_feat = np.concatenate([h_mat @ u_basis, np.ones((L, 1), dtype=np.float32)], axis=1)  # [L, out_rank + 1]
    d_f = z_feat.shape[1]
    gram = (z_feat.T @ z_feat).astype(np.float64)
    reg = np.full((d_f,), float(ridge_lambda), dtype=np.float64)
    reg[-1] = 1e-4
    gram[np.arange(d_f), np.arange(d_f)] += reg
    g_inv = np.linalg.inv(gram).astype(np.float32)

    base_lg = h_mat @ decoder.e_byte[: decoder.vocab_size].T
    y_oh = np.zeros((L, decoder.vocab_size), dtype=np.float32)
    y_oh[np.arange(L), yt_arr] = 1.0

    w_cur = np.zeros((d_f, decoder.vocab_size), dtype=np.float32)
    w_cur[-1, :] = decoder.b_out

    def _loss_probs(lg_m: np.ndarray) -> Tuple[float, np.ndarray]:
        zs = lg_m - np.max(lg_m, axis=1, keepdims=True)
        ez = np.exp(np.clip(zs, -60.0, 0.0))
        sm = np.sum(ez, axis=1, keepdims=True)
        return float(np.mean(-zs[np.arange(L), yt_arr] + np.log(sm[:, 0]))), (ez / sm)

    lg_tot = base_lg + z_feat @ w_cur
    loss_0, probs = _loss_probs(lg_tot)
    loss_c = loss_0
    for _ in range(max(1, int(newton_steps))):
        pseudo = (lg_tot - base_lg) + float(step_eta) * (y_oh - probs)
        w_cand = g_inv @ (z_feat.T @ pseudo)
        lg_cand = base_lg + z_feat @ w_cand
        l_cand, p_cand = _loss_probs(lg_cand)
        if l_cand <= loss_c + 1e-5:
            w_cur, lg_tot, loss_c, probs = w_cand, lg_cand, l_cand, p_cand
        else:
            break

    return dataclasses.replace(
        decoder,
        u_out=u_basis,
        v_out=w_cur[:-1, :].astype(np.float32),
        b_out=w_cur[-1, :].astype(np.float32),
        train_loss_start=round(loss_0, 5),
        train_loss_end=round(loss_c, 5),
    )


# ==============================================================================
# 6. High-Speed JAX `@jax.jit` TPU/GPU Forward & Scheduled-Sampling Trainer
# ==============================================================================

def _build_jax_micro_wkv7_ops(
    d_model: int,
    n_head: int,
    head_dim: int,
    vocab_size: int,
    n_slots: int,
):
    """Lazily builds `@jax.jit` forward + scheduled-sampling AdamW step functions when JAX is available."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    H, N = int(n_head), int(head_dim)
    V = int(vocab_size)
    S_MAX = int(n_slots) - 1

    def _ln_j(x, w, b, eps: float = 1e-5):
        xf = x.astype(jnp.float32)
        mu = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mu) ** 2, axis=-1, keepdims=True)
        return (xf - mu) * lax.rsqrt(var + eps) * w + b

    def _forward_batch(params: dict, xo_seq_f32, prev_toks, slots, init_state=None):
        """
        Batched parallel `lax.scan` forward pass of `1-Layer Micro-WKV-7`:
          - `xo_seq_f32`: `[B, L, d_macro]` (float32 or bfloat16)
          - `prev_toks`:  `[B, L]` int32 (`0..257`)
          - `slots`:      `[B, L]` int32 (`0..n_slots-1`)
        Returns `(logits [B, L, 257], final_state_dict)`.
        """
        B, L, _ = xo_seq_f32.shape
        xo_f = xo_seq_f32.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(xo_f * xo_f, axis=-1, keepdims=True) + 1e-6)
        c_base = jnp.matmul(xo_f / rms, params["w_cond"]) + params["b_cond"][None, None, :]  # [B, L, D]

        s_cl = jnp.clip(slots, 0, S_MAX)
        pt_cl = jnp.clip(prev_toks, 0, MICRO_INPUT_VOCAB_SIZE - 1)
        c_tk = c_base * jax.nn.sigmoid(params["g_slot"][s_cl])
        u_raw = params["e_byte"][pt_cl] + c_tk + params["e_slot"][s_cl]
        x0 = _ln_j(u_raw, params["ln_in_w"], params["ln_in_b"])

        ln1_x = _ln_j(x0, params["ln1_w"], params["ln1_b"])
        if init_state is None:
            ap0 = jnp.zeros((B, d_model), dtype=jnp.float32)
            fp0 = jnp.zeros((B, d_model), dtype=jnp.float32)
            wkv0 = jnp.zeros((B, H, N, N), dtype=jnp.float32)
        else:
            ap0 = init_state["att_prev"]
            fp0 = init_state["ffn_prev"]
            wkv0 = init_state["wkv"]

        prev_a = jnp.concatenate([ap0[:, None, :], ln1_x[:, :-1, :]], axis=1)
        xx = prev_a - ln1_x
        xr = ln1_x + xx * params["x_r"]
        xw = ln1_x + xx * params["x_w"]
        xk = ln1_x + xx * params["x_k"]
        xv = ln1_x + xx * params["x_v"]
        xa = ln1_x + xx * params["x_a"]
        xg = ln1_x + xx * params["x_g"]

        r = jnp.matmul(xr, params["w_r"])
        k = jnp.matmul(xk, params["w_k"])
        v = jnp.matmul(xv, params["w_v"])
        wp = params["w0"] + jnp.matmul(jnp.tanh(jnp.matmul(xw, params["w1"])), params["w2"])
        w = -jax.nn.softplus(-wp) - 0.5
        a = jax.nn.sigmoid(params["a0"] + jnp.matmul(jnp.matmul(xa, params["a1"]), params["a2"]))
        g = jnp.matmul(jax.nn.sigmoid(jnp.matmul(xg, params["g1"])), params["g2"])

        kk_w = params["k_k"].reshape(1, d_model)
        ka_w = params["k_a"].reshape(1, d_model)
        rk_w = params["r_k"].reshape(1, H, N)
        lnxw = params["ln_x_w"].reshape(1, d_model)
        lnxb = params["ln_x_b"].reshape(1, d_model)
        hp = lax.Precision.HIGHEST

        xs = (
            jnp.moveaxis(r, 1, 0),
            jnp.moveaxis(w, 1, 0),
            jnp.moveaxis(k, 1, 0),
            jnp.moveaxis(v, 1, 0),
            jnp.moveaxis(a, 1, 0),
            jnp.moveaxis(g, 1, 0),
        )

        def _wkv_step(st, tok):
            rt, wt, kt, vt, at, gt = tok
            kk_raw = (kt * kk_w).reshape(B, H, N)
            kk = kk_raw * lax.rsqrt(jnp.maximum(jnp.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
            ks = (kt * (1.0 + (at - 1.0) * ka_w)).reshape(B, H, N)
            d = jnp.exp(-jnp.exp(jnp.minimum(wt.reshape(B, H, N), -0.4)))

            aa_f = (-kk)[..., :, None]
            bb_f = (kk * at.reshape(B, H, N))[..., None, :]
            st_new = (
                st * d[:, :, None, :]
                + jnp.matmul(jnp.matmul(st, aa_f, precision=hp), bb_f, precision=hp)
                + jnp.matmul(vt.reshape(B, H, N, 1), ks.reshape(B, H, 1, N), precision=hp)
            )
            y = jnp.matmul(st_new, rt.reshape(B, H, N, 1), precision=hp).squeeze(-1)
            mu_y = jnp.mean(y, axis=-1, keepdims=True)
            var_y = jnp.mean((y - mu_y) ** 2, axis=-1, keepdims=True)
            y_gn = ((y - mu_y) * lax.rsqrt(var_y + 64e-5)).reshape(B, d_model) * lnxw + lnxb
            bonus = (jnp.sum(rt.reshape(B, H, N) * ks * rk_w, axis=-1, keepdims=True) * vt.reshape(B, H, N)).reshape(B, d_model)
            return st_new, (y_gn + bonus) * gt

        # Two-level gradient-checkpointed scan (`16`-step remat chunks -> `< 0.25 GiB` HBM vs `21.8 GiB` uncheckpointed!)
        CHUNK_REMAT = 16
        if L >= CHUNK_REMAT and (L % CHUNK_REMAT == 0):
            n_chk = L // CHUNK_REMAT
            xs_chk = tuple(t.reshape(n_chk, CHUNK_REMAT, B, d_model) for t in xs)

            @jax.checkpoint
            def _chunk_scan(st_c, tok_chk):
                return lax.scan(_wkv_step, st_c, tok_chk)

            wkv_fin, att_chk = lax.scan(_chunk_scan, wkv0, xs_chk)
            att_pre_seq = att_chk.reshape(L, B, d_model)
        else:
            wkv_fin, att_pre_seq = lax.scan(_wkv_step, wkv0, xs)
        att_out = jnp.matmul(jnp.moveaxis(att_pre_seq, 0, 1), params["w_o"])
        x1 = x0 + att_out

        ln2_x = _ln_j(x1, params["ln2_w"], params["ln2_b"])
        prev_f = jnp.concatenate([fp0[:, None, :], ln2_x[:, :-1, :]], axis=1)
        kf = ln2_x + (prev_f - ln2_x) * params["ffn_x_k"]
        act = jnp.square(jnp.clip(jax.nn.relu(jnp.matmul(kf, params["w_fk"])), 0.0, 32.0))
        x2 = x1 + jnp.matmul(act, params["w_fv"])

        x_pre = x2 + params["alpha_macro"][s_cl] * c_tk
        h_out = _ln_j(x_pre, params["ln_out_w"], params["ln_out_b"])
        w_out = params["e_byte"][:V].T + jnp.matmul(params["u_out"], params["v_out"])
        logits = jnp.matmul(h_out, w_out) + params["b_out"][None, None, :]
        return logits, {"wkv": wkv_fin, "att_prev": ln1_x[:, -1, :], "ffn_prev": ln2_x[:, -1, :]}

    return _forward_batch


def train_micro_wkv7_jax(
    decoder_init: MicroWKV7ByteDecoder,
    macro_xo_bank_np: np.ndarray,
    train_pack: Dict[str, np.ndarray],
    steps: int = 1600,
    batch_size: int = 32,
    lr_peak: float = 2.4e-3,
    lr_min: float = 1.5e-4,
    weight_decay: float = 0.015,
    grad_clip_norm: float = 1.25,
    sched_sampling_start_frac: float = 0.68,
    sched_sampling_prob: float = 0.25,
    seed: int = 20261212,
    log_every: int = 400,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[MicroWKV7ByteDecoder, Dict[str, Any]]:
    """
    Trains ONLY the `< 8.5 MiB` `MicroWKV7ByteDecoder` entirely inside TPU/GPU HBM (`0` host-device PCIe bounce!)
    using `@jax.jit` AdamW + Cosine LR + Two-Pass Intra-Patch Scheduled Sampling (`0` ERP modules seen!).
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    dev0 = jax.devices()[0]
    fwd_fn = _build_jax_micro_wkv7_ops(
        d_model=decoder_init.d_model,
        n_head=decoder_init.n_head,
        head_dim=decoder_init.head_dim,
        vocab_size=decoder_init.vocab_size,
        n_slots=decoder_init.n_slots,
    )

    params = {k: jax.device_put(jnp.asarray(v, dtype=jnp.float32), dev0) for k, v in decoder_init.param_arrays().items()}
    opt_m = {k: jnp.zeros_like(v) for k, v in params.items()}
    opt_v = {k: jnp.zeros_like(v) for k, v in params.items()}

    xo_dt = jnp.bfloat16 if jax.default_backend() == "tpu" else jnp.float16
    xo_bank_dev = jax.device_put(jnp.asarray(macro_xo_bank_np, dtype=xo_dt), dev0)
    prev_dev = jax.device_put(jnp.asarray(train_pack["prev_toks"], dtype=jnp.int32), dev0)
    tgt_dev = jax.device_put(jnp.asarray(train_pack["target_toks"], dtype=jnp.int32), dev0)
    slot_dev = jax.device_put(jnp.asarray(train_pack["slots"], dtype=jnp.int32), dev0)
    mptr_dev = jax.device_put(jnp.asarray(train_pack["macro_ptrs"], dtype=jnp.int32), dev0)
    mask_dev = jax.device_put(jnp.asarray(train_pack["loss_masks"], dtype=jnp.float32), dev0)

    n_win = int(train_pack["prev_toks"].shape[0])
    B_eff = min(int(batch_size), n_win)
    no_wd_keys = {
        "b_cond", "ln_in_w", "ln_in_b", "ln1_w", "ln1_b", "w0", "a0",
        "k_k", "k_a", "r_k", "ln_x_w", "ln_x_b", "ln2_w", "ln2_b", "ln_out_w", "ln_out_b", "b_out",
    }

    def _masked_ce(logits_3d, targets_2d, mask_2d):
        log_probs = jax.nn.log_softmax(logits_3d, axis=-1)
        nll_hard = -jnp.take_along_axis(log_probs, targets_2d[..., None], axis=-1).squeeze(-1)
        nll_smooth = -jnp.mean(log_probs, axis=-1)
        nll = 0.975 * nll_hard + 0.025 * nll_smooth
        den = jnp.maximum(jnp.sum(mask_2d), 1.0)
        loss = jnp.sum(nll * mask_2d) / den
        acc = jnp.sum((jnp.argmax(logits_3d, axis=-1) == targets_2d).astype(jnp.float32) * mask_2d) / den
        return loss, acc

    @jax.jit
    def _train_step(p_d, m_d, v_d, step_i, batch_idx, rng_key, lr_t, ss_prob_t):
        p_b = prev_dev[batch_idx]
        y_b = tgt_dev[batch_idx]
        s_b = slot_dev[batch_idx]
        mp_b = mptr_dev[batch_idx]
        mk_b = mask_dev[batch_idx]
        xo_b = xo_bank_dev[mp_b]

        # Stop-grad scheduled-sampling input construction (`0` extra backward activation buffers!)
        def _make_ss_inputs(_):
            lg_ng, _ = fwd_fn(lax.stop_gradient(p_d), xo_b, p_b, s_b, None)
            pred_prev = lax.stop_gradient(jnp.argmax(lg_ng[:, :-1, :], axis=-1).astype(jnp.int32))
            bern = jax.random.bernoulli(rng_key, ss_prob_t, shape=pred_prev.shape)
            can_sub = bern & (s_b[:, 1:] >= 1) & (pred_prev < EOP_TOKEN_ID)
            return jnp.concatenate([p_b[:, :1], jnp.where(can_sub, pred_prev, p_b[:, 1:])], axis=1)

        p_in = lax.cond(ss_prob_t > 1e-4, _make_ss_inputs, lambda _: p_b, operand=None)

        def _loss_fn(p_cur):
            lg_out, _ = fwd_fn(p_cur, xo_b, p_in, s_b, None)
            loss_ce, acc_ce = _masked_ce(lg_out, y_b, mk_b)
            return loss_ce, (loss_ce, acc_ce)

        (loss_val, (tf_nll, tf_acc)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p_d)

        # Global L2 gradient norm clipping
        sq_sum = sum(jnp.sum(g * g) for g in grads.values())
        g_norm = jnp.sqrt(sq_sum + 1e-12)
        clip_coef = jnp.minimum(1.0, jnp.float32(grad_clip_norm) / g_norm)

        b1, b2 = jnp.float32(0.9), jnp.float32(0.98)
        t_f = (step_i + 1).astype(jnp.float32)
        bc1 = 1.0 - (b1 ** t_f)
        bc2 = 1.0 - (b2 ** t_f)

        new_p, new_m, new_v = {}, {}, {}
        for k, w_p in p_d.items():
            g_k = grads[k] * clip_coef
            mk = b1 * m_d[k] + (1.0 - b1) * g_k
            vk = b2 * v_d[k] + (1.0 - b2) * (g_k * g_k)
            m_hat = mk / bc1
            v_hat = vk / bc2
            upd = m_hat / (jnp.sqrt(v_hat) + 1e-8)
            wd_k = 0.0 if k in no_wd_keys else float(weight_decay)
            new_p[k] = w_p - lr_t * (upd + wd_k * w_p)
            new_m[k] = mk
            new_v[k] = vk

        return new_p, new_m, new_v, loss_val, tf_nll, tf_acc

    rng_np = np.random.default_rng(int(seed))
    j_key = jax.random.PRNGKey(int(seed))
    t0 = time.perf_counter()
    warmup_steps = max(40, int(steps * 0.08))
    ss_start_step = int(steps * float(sched_sampling_start_frac))

    loss_first = 0.0
    loss_last = 0.0
    acc_last = 0.0
    ln2 = math.log(2.0)

    perm = rng_np.permutation(n_win)
    ptr = 0
    for st_i in range(int(steps)):
        if ptr + B_eff > n_win:
            perm = rng_np.permutation(n_win)
            ptr = 0
        b_idx = jnp.asarray(perm[ptr : ptr + B_eff], dtype=jnp.int32)
        ptr += B_eff

        if st_i < warmup_steps:
            lr_cur = float(lr_peak) * float(st_i + 1) / float(warmup_steps)
        else:
            prog = float(st_i - warmup_steps) / float(max(1, steps - warmup_steps))
            lr_cur = float(lr_min) + 0.5 * (float(lr_peak) - float(lr_min)) * (1.0 + math.cos(math.pi * prog))

        if st_i >= ss_start_step and sched_sampling_prob > 0.0:
            ss_prog = min(1.0, float(st_i - ss_start_step + 1) / float(max(1, steps - ss_start_step)))
            ss_p = float(sched_sampling_prob) * ss_prog
        else:
            ss_p = 0.0

        j_key, sub_k = jax.random.split(j_key)
        params, opt_m, opt_v, l_tot, l_tf, a_tf = _train_step(
            params, opt_m, opt_v, jnp.int32(st_i), b_idx, sub_k, jnp.float32(lr_cur), jnp.float32(ss_p)
        )

        if st_i == 0 or (log_every > 0 and (st_i + 1) % log_every == 0) or st_i == steps - 1:
            nll_v = float(jax.device_get(l_tf))
            acc_v = float(jax.device_get(a_tf))
            if st_i == 0:
                loss_first = nll_v
            loss_last = nll_v
            acc_last = acc_v
            if log_fn is not None:
                log_fn(
                    f"  [MicroWKV7 step {st_i+1:4d}/{steps}] "
                    f"CE={nll_v:.4f} ({nll_v/ln2:.3f} bpt) | TokAcc={acc_v*100.0:.2f}% | "
                    f"ss_p={ss_p:.2f} | lr={lr_cur:.5f} (+{time.perf_counter()-t0:.1f}s)"
                )

    elapsed = round(time.perf_counter() - t0, 3)
    trained_arrays = {k: np.asarray(jax.device_get(v), dtype=np.float32) for k, v in params.items()}
    trained_decoder = dataclasses.replace(
        decoder_init,
        train_loss_start=round(loss_first, 5),
        train_loss_end=round(loss_last, 5),
        **trained_arrays,
    )
    stats = {
        "train_sec": elapsed,
        "steps": int(steps),
        "batch_size": int(B_eff),
        "n_windows": int(n_win),
        "loss_ce_start": round(loss_first, 4),
        "loss_ce_end": round(loss_last, 4),
        "bpt_end": round(loss_last / ln2, 4),
        "tok_acc_end_pct": round(acc_last * 100.0, 2),
        "sched_sampling_prob_max": float(sched_sampling_prob),
    }
    return trained_decoder, stats


def make_micro_wkv7_eval_fn_jax(decoder: MicroWKV7ByteDecoder):
    """
    Returns a fast `@jax.jit` batch evaluator `fn(xo_seq [1, L, C], prev_toks [1, L], slots [1, L]) -> logits [L, 257]`
    for scoring all 96 tasks (`Slice A/B/C/D`) on TPU in `< 0.5s`.
    """
    import jax
    import jax.numpy as jnp

    dev0 = jax.devices()[0]
    fwd_fn = _build_jax_micro_wkv7_ops(
        d_model=decoder.d_model,
        n_head=decoder.n_head,
        head_dim=decoder.head_dim,
        vocab_size=decoder.vocab_size,
        n_slots=decoder.n_slots,
    )
    p_dev = {k: jax.device_put(jnp.asarray(v, dtype=jnp.float32), dev0) for k, v in decoder.param_arrays().items()}

    @jax.jit
    def _eval_padded(xo_1d_seq, prev_1d, slot_1d):
        lg, _ = fwd_fn(p_dev, xo_1d_seq[None, :, :], prev_1d[None, :], slot_1d[None, :], None)
        return lg[0]

    return _eval_padded
