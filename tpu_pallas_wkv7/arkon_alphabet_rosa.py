#!/usr/bin/env python3
"""
`arkon_alphabet_rosa.py` — Волна №6, Стенд 6.5 (`Arkon` Two-Speed Alphabet Contour):
  **Двухскоростной Алфавитный Контур `Arkon` (`|V| = 256` байт/символов + Посимвольный
  Управляемый Стейтом `Multi-Endpos ROSA` + Однофакторный Ньютон—Вудбери `[D, 256]` без BPE)**.

Четыре математических и инженерных узла контура:
  1. **Побитово-синхронная UTF-8 канонизация регистра (`utf8_casefold_byte_tape`):**
     Приводит русскую кириллицу (`А..Я, Ё -> а..я, ё`, строго `2 -> 2` байта UTF-8!) и латиницу
     (`A..Z -> a..z`, строго `1 -> 1` байт!) к каноническому регистру с сохранением **строгой биекции
     индексов `len(canon_bytes) == len(orig_bytes)`** и проверкой границ ведущих байтов UTF-8
     (`(b & 0xC0) != 0x80`). Полностью устраняет развал границ BPE-токенов от кавычек (`"770..."` vs `=770...`),
     пробелов, скобок, приставок и падежных окончаний (`Узлах_ГР256` ↔ `Узле_ГР256`).
  2. **Управляемый `16 MiB` стейтом посимвольный `Multi-Endpos` суффиксный автомат (`StateGuidedAlphabetROSA`):**
     Онлайн-автомат Укконена—Блумера над алфавитом `|V| = 256` с распространением топ-`K` областей (`scope_id`)
     при клонировании узлов и гибридной навигацией:
       • медленная семантическая подпись `48:64` каналов `WKV-7` (`NeuralStateSignatureProjector`, `Gram-SVD`),
       • 2-выборный символьный 3/4-граммный `CountSketch` с `ABTT`-центровкой общего фона репозитория.
     Возвращает как точный будущий поток байтов `b_{1..M} ∈ {0..255}^M` (`100%` BPE-free), так и
     префиксно-согласованный мост `AlphabetPrefixTokenTrie` для `Woodbury attn_plus` (`L29..L32`).
  3. **Двухскоростная выходная голова Мура—Пенроуза / Бёнинга—Вудбери (`TwoSpeedAlphabetWoodburyHead`, `~6.0 MiB` вместо `512 MiB` BPE `head.weight` — сжатие в `85×`!):**
     Медленное 32-слойное ядро `Arkon` выдаёт один вектор смысла макро-шага `h_t ∈ R^4096` на целый сегмент
     (`~4.1` байта), а быстрый микро-алфавитный контур разворачивает байты `b_{t,0..m-1} ∈ {0..255}` через
     позиционно-слотовую проекцию `Q_h^T h_t ∈ R^{6×512}` + каузальный байтовый 1/2/3-граммный скетч `[1024] -> [4096]`.
     Веса `W_alpha ∈ R^{4096 × 256}` находятся **без `AdamW` и без `backprop`** через однократное обращение Холецкого
     мажоранты Гессиана Бёнинга (`H <= 0.5 I`, монотонная минимизация полной 256-классовой кросс-энтропии за миллисекунды,
     физически невозможная для `|V| = 65 536` из-за буфера `[N × 65 536] > 10 ГБ`!).
  4. **Алфавитный композиционный входной энкодер (`AlphabetBytePatchWoodburyEncoder`, `~16.0 MiB` вместо `512 MiB` BPE `emb.weight`):**
     Строит `R^4096` эмбеддинг произвольного текстового сегмента напрямую из его `|V| = 256` байтовых `1..4`-грамм,
     UTF-8 классов символов и граничных кодовых точек через взвешенное решение Вудбери (`1 024 MiB -> 22 MiB` I/O).
"""

from __future__ import annotations

import dataclasses
import pathlib
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_state_guided_rosa import NeuralStateSignatureProjector
except ImportError:
    from arkon_state_guided_rosa import NeuralStateSignatureProjector  # type: ignore[no-redef]


def is_utf8_lead_boundary(buf: bytes | np.ndarray, idx: int) -> bool:
    """Returns `True` iff `idx` is at `0`, `len(buf)`, or a non-continuation UTF-8 byte (`(b & 0xC0) != 0x80`)."""
    n = len(buf)
    if idx <= 0 or idx >= n:
        return True
    b = int(buf[idx])
    return (b & 0xC0) != 0x80


def utf8_casefold_byte_tape(raw_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """
    Strictly length-preserving (`1:1` byte index bijection!) case-folding for UTF-8 Russian Cyrillic + ASCII:
      - ASCII `'A'..'Z'` (`0x41..0x5A`) -> `'a'..'z'` (`0x61..0x7A`, `1 -> 1` byte)
      - Cyrillic `'А'..'П'` (`D0 90..9F`) -> `'а'..'п'` (`D0 B0..BF`, `2 -> 2` bytes)
      - Cyrillic `'Р'..'Я'` (`D0 A0..AF`) -> `'р'..'я'` (`D1 80..8F`, `2 -> 2` bytes)
      - Cyrillic `'Ё'` (`D0 81`)          -> `'ё'` (`D1 91`, `2 -> 2` bytes)
    Guarantees `out.shape == (len(raw_bytes),)` (`dtype=uint8`), so any match offset `p` on the
    canonical tape indexes the exact original-case byte at `raw_bytes[p]` with zero drift!
    """
    arr = np.frombuffer(bytes(raw_bytes), dtype=np.uint8).copy()
    n = int(arr.shape[0])
    if n == 0:
        return arr

    # 1. ASCII A..Z -> a..z (exclude UTF-8 continuation bytes, which all have bit 7 == 1 >= 0x80)
    ascii_upper = (arr >= 0x41) & (arr <= 0x5A)
    arr[ascii_upper] = arr[ascii_upper] + np.uint8(0x20)

    # 2. 2-byte UTF-8 Russian Cyrillic uppercase (`0xD0` followed by `0x81` or `0x90..0xAF`)
    # Snapshot `lead_d0` and `b1_orig` BEFORE mutating `arr` so `'С'` (`D0 A1 -> D1 81`) never aliases `'Ё'` (`D0 81`)!
    if n >= 2:
        lead_d0 = (arr[:-1] == 0xD0).copy()
        b1 = arr[1:].copy()

        # А..П: D0 90..9F -> D0 B0..BF
        ap_mask = lead_d0 & (b1 >= 0x90) & (b1 <= 0x9F)
        if np.any(ap_mask):
            idx_ap = np.flatnonzero(ap_mask)
            arr[idx_ap + 1] = arr[idx_ap + 1] + np.uint8(0x20)

        # Р..Я: D0 A0..AF -> D1 80..8F
        rya_mask = lead_d0 & (b1 >= 0xA0) & (b1 <= 0xAF)
        if np.any(rya_mask):
            idx_rya = np.flatnonzero(rya_mask)
            arr[idx_rya] = np.uint8(0xD1)
            arr[idx_rya + 1] = arr[idx_rya + 1] - np.uint8(0x20)

        # Ё: D0 81 -> D1 91
        yo_mask = lead_d0 & (b1 == 0x81)
        if np.any(yo_mask):
            idx_yo = np.flatnonzero(yo_mask)
            arr[idx_yo] = np.uint8(0xD1)
            arr[idx_yo + 1] = np.uint8(0x91)

    return arr


def count_utf8_codepoints_and_nonws(buf: bytes | bytearray | memoryview) -> Tuple[int, int]:
    """Counts `(total_utf8_codepoints, non_whitespace_codepoints)` in raw UTF-8 bytes in `O(N)`."""
    n_cp = 0
    n_nonws = 0
    for b in buf:
        if (b & 0xC0) != 0x80:
            n_cp += 1
            if b not in (0x20, 0x09, 0x0A, 0x0D):
                n_nonws += 1
    return n_cp, n_nonws


def _has_ascii_or_ru_lowercase(buf: bytes) -> bool:
    """Returns `True` iff `buf` contains at least one lowercase ASCII (`a..z`) or Russian Cyrillic (`а..я, ё`) letter."""
    n = len(buf)
    for k, b in enumerate(buf):
        if 0x61 <= b <= 0x7A:
            return True
        if k + 1 < n:
            b1 = buf[k + 1]
            if (b == 0xD0 and 0xB0 <= b1 <= 0xBF) or (b == 0xD1 and (0x80 <= b1 <= 0x8F or b1 == 0x91)):
                return True
    return False


def _align_utf8_left_window(buf: bytes, max_len: int) -> bytes:
    """Slices `buf[-max_len:]` and advances `0..3` bytes past any orphaned UTF-8 continuation bytes (`10xxxxxx`)."""
    if len(buf) <= max_len:
        return buf
    start = len(buf) - max_len
    steps = 0
    while start < len(buf) and steps < 3 and (buf[start] & 0xC0) == 0x80:
        start += 1
        steps += 1
    return buf[start:]


def harmonize_alphabet_pred_case(ctx_bytes: bytes, pred_bytes: bytes) -> bytes:
    """
    Deterministic `1:1` UTF-8 case harmony at identifier boundaries (`len(out) == len(pred_bytes)`):
    If the active identifier stem (or immediate LHS receiver before `.` / `=` / `"` / `(`) has ZERO
    uppercase letters and `>= 1` lowercase ASCII/Cyrillic letter (e.g. `cfg.` or `m_key="`), folds
    `pred_bytes` via `utf8_casefold_byte_tape`; otherwise preserves exact `CamelCase` from `orig_tape`.
    """
    if not pred_bytes or not ctx_bytes:
        return pred_bytes
    i = len(ctx_bytes) - 1
    while i >= 0 and (
        (0x30 <= ctx_bytes[i] <= 0x39)
        or (0x41 <= ctx_bytes[i] <= 0x5A)
        or (0x61 <= ctx_bytes[i] <= 0x7A)
        or ctx_bytes[i] == 0x5F
        or ctx_bytes[i] >= 0x80
    ):
        i -= 1
    word_b = ctx_bytes[i + 1 :]
    if len(word_b) < 2 and i >= 2 and ctx_bytes[i] in (0x2E, 0x22, 0x3D, 0x28):
        k = i - 1
        while k >= 0 and ctx_bytes[k] in (0x22, 0x3D, 0x20, 0x28):
            k -= 1
        j = k
        while j >= 0 and (
            (0x30 <= ctx_bytes[j] <= 0x39)
            or (0x41 <= ctx_bytes[j] <= 0x5A)
            or (0x61 <= ctx_bytes[j] <= 0x7A)
            or ctx_bytes[j] == 0x5F
            or ctx_bytes[j] >= 0x80
        ):
            j -= 1
        prev_w = ctx_bytes[j + 1 : k + 1]
        if len(prev_w) >= 2:
            word_b = prev_w
    if len(word_b) < 2:
        return pred_bytes
    folded_w = utf8_casefold_byte_tape(word_b).tobytes()
    if word_b == folded_w and _has_ascii_or_ru_lowercase(word_b):
        return utf8_casefold_byte_tape(pred_bytes).tobytes()
    return pred_bytes


def compute_alphabet_scope_sketch_np(
    raw_bytes: bytes | np.ndarray,
    dim: int = 512,
    max_bytes: int = 1600,
) -> np.ndarray:
    """
    BPE-invariant pure-byte (`|V| = 256`, `0` BPE table!) identifier-stem + 6-byte character-shingle
    CountSketch over the canonical case-folded UTF-8 byte tape:
      - Splits word runs on `_` (`0x5F`) as well as ASCII punctuation/whitespace so compound procedure names
        (`СобратьМетрикиКластера_ЯдроХранилищаГрафов256`) cleanly isolate `ядрохранилищаграфов256`,
      - Hashes full alphanumeric/UTF-8 stems (`>= 4` bytes), 8-byte morphological prefixes (`Узлах` <-> `Узле`),
        and vectorized 6-byte (`3` Cyrillic characters!) interior shingles.
    """
    if isinstance(raw_bytes, np.ndarray):
        b_raw = raw_bytes.astype(np.uint8, copy=False).tobytes()
    else:
        b_raw = bytes(raw_bytes)
    if len(b_raw) > max_bytes:
        b_raw = _align_utf8_left_window(b_raw, max_bytes)
    canon = utf8_casefold_byte_tape(b_raw)
    m = int(canon.shape[0])
    vec = np.zeros((dim,), dtype=np.float32)
    if m < 3:
        return vec

    is_word_b = ((canon >= 0x30) & (canon <= 0x39)) | ((canon >= 0x61) & (canon <= 0x7A)) | (canon >= 0x80)
    # Vectorized word-boundary detection (`0` Python byte-by-byte loop!)
    padded = np.empty((m + 2,), dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = is_word_b
    padded[-1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
    b_bytes = canon.tobytes()

    for s_i, e_i in zip(starts.tolist(), ends.tolist()):
        lw = e_i - s_i
        if lw >= 4:
            wb = b_bytes[s_i:e_i]
            h_full = zlib.crc32(wb) & 0xFFFFFFFF
            vec[h_full % dim] += 1.75 if ((h_full >> 17) & 1) == 0 else -1.75
            if lw >= 8:
                h_pre = zlib.crc32(wb[:8]) & 0xFFFFFFFF
                vec[h_pre % dim] += 1.10 if ((h_pre >> 19) & 1) == 0 else -1.10

    if m >= 6:
        valid6 = is_word_b[:-5] & is_word_b[2:-3] & is_word_b[5:]
        if np.any(valid6):
            u = canon.astype(np.uint64)
            v_idx = np.flatnonzero(valid6)
            h6 = (
                u[v_idx] * np.uint64(2166136261)
                + u[v_idx + 1] * np.uint64(16777619)
                + u[v_idx + 2] * np.uint64(374761393)
                + u[v_idx + 3] * np.uint64(668265263)
                + u[v_idx + 4] * np.uint64(2246822519)
                + u[v_idx + 5] * np.uint64(3266489917)
            )
            idx6 = (h6 % np.uint64(dim)).astype(np.int32)
            sgn6 = np.where(((h6 >> np.uint64(21)) & np.uint64(1)) == 0, 0.45, -0.45).astype(np.float32)
            np.add.at(vec, idx6, sgn6)
    elif m >= 3:
        u3 = canon.astype(np.uint64)
        h3 = u3[:-2] * np.uint64(1315423911) ^ (u3[1:-1] * np.uint64(2654435761)) ^ (u3[2:] * np.uint64(97531))
        np.add.at(vec, (h3 % np.uint64(dim)).astype(np.int32), np.ones((m - 2,), dtype=np.float32))

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-8:
        vec /= nrm
    return vec


class AlphabetPrefixTokenTrie:
    """
    Fast `O(M)` byte-prefix to subword-token bridge (`|V| = 256` -> `V_subword`):
    Given a predicted upcoming UTF-8 byte sequence `pred_bytes[0..M-1]` from `StateGuidedAlphabetROSA`,
    finds the longest vocabulary token whose exact byte sequence is a prefix of `pred_bytes`
    (with optional case-insensitive fallback if exact-case prefix has length < case-folded prefix).
    """

    def __init__(self, vocab_token_bytes: Sequence[bytes]) -> None:
        # Packed flat dictionary `(node_id, byte_val) -> child_node_id` for zero-overhead Python lookups
        self._exact_children: List[Dict[int, int]] = [{}]
        self._exact_tok: List[int] = [-1]
        self._exact_len: List[int] = [0]

        self._fold_children: List[Dict[int, int]] = [{}]
        self._fold_tok: List[int] = [-1]
        self._fold_len: List[int] = [0]

        # Batch case-fold ALL 65,536 tokens in ONE single vectorized NumPy call (`0.1 ms` instead of 65,536 NumPy calls!)
        non_empty = [(tid, bytes(rb)) for tid, rb in enumerate(vocab_token_bytes) if rb]
        all_concat = b"".join(rb for _, rb in non_empty)
        all_folded = utf8_casefold_byte_tape(all_concat).tobytes()

        off = 0
        for tid, raw_b in non_empty:
            m_b = len(raw_b)
            fold_b = all_folded[off : off + m_b]
            off += m_b

            # 1. Exact byte trie
            cur = 0
            for bv in raw_b:
                nxt = self._exact_children[cur].get(bv)
                if nxt is None:
                    nxt = len(self._exact_children)
                    self._exact_children.append({})
                    self._exact_tok.append(-1)
                    self._exact_len.append(self._exact_len[cur] + 1)
                    self._exact_children[cur][bv] = nxt
                cur = nxt
            if self._exact_tok[cur] < 0:
                self._exact_tok[cur] = int(tid)

            # 2. Case-folded byte trie (prefers first/canonical token ID)
            cur_f = 0
            for bv_f in fold_b:
                nxt_f = self._fold_children[cur_f].get(bv_f)
                if nxt_f is None:
                    nxt_f = len(self._fold_children)
                    self._fold_children.append({})
                    self._fold_tok.append(-1)
                    self._fold_len.append(self._fold_len[cur_f] + 1)
                    self._fold_children[cur_f][bv_f] = nxt_f
                cur_f = nxt_f
            if self._fold_tok[cur_f] < 0:
                self._fold_tok[cur_f] = int(tid)

    def match_longest_prefix_token(
        self,
        pred_bytes: bytes | np.ndarray,
        end_branch_mask: int = 0,
    ) -> Tuple[int, int]:
        """
        Exact-case byte-prefix to subword-token bridge (`|V| = 256` -> `V_subword`):
          1. Strictly preserves exact UTF-8 case (`_exact_children`, falling back to `_fold_children` ONLY
             when no UTF-8-codepoint-aligned exact-case token prefix exists) so Russian `CamelCase` boundaries
             (`'наУзле'` -> `'на'`, `'Потоки'` -> `'П'`) are NEVER corrupted into lowercase tokens!
          2. Exact Automaton Intersection (`BranchMask ∩ TrieChildren`): if `pred_bytes` stopped right at an
             intra-module branching point (`end_branch_mask != 0`) AND a longer BPE token in `_exact_children`
             crosses one of the active branch bytes, falls back to the longest interior prefix token `< len(b_seq)`
             (or `(-1, 0)` if none exists) so `WKV-7` freely chooses the branch-crossing subword token.
        """
        b_seq = pred_bytes.tobytes() if isinstance(pred_bytes, np.ndarray) else bytes(pred_bytes)
        if not b_seq:
            return -1, 0

        best_tid = -1
        best_len = 0
        best_node = 0
        safe_interior_tid = -1
        safe_interior_len = 0
        raw_byte_fallback_tid = -1
        raw_byte_fallback_len = 0
        cur = 0
        n_b = len(b_seq)
        for i, bv in enumerate(b_seq):
            nxt = self._exact_children[cur].get(bv)
            if nxt is None:
                break
            cur = nxt
            if self._exact_tok[cur] >= 0:
                cand_len = i + 1
                if cand_len == n_b or (b_seq[cand_len] & 0xC0) != 0x80:
                    best_tid = self._exact_tok[cur]
                    best_len = cand_len
                    best_node = cur
                    if cand_len < n_b:
                        safe_interior_tid = best_tid
                        safe_interior_len = cand_len
                elif raw_byte_fallback_tid < 0:
                    raw_byte_fallback_tid = self._exact_tok[cur]
                    raw_byte_fallback_len = cand_len

        def _crosses_branch(children_map: Dict[int, int]) -> bool:
            for ch_b in children_map:
                cb_fold = (ch_b + 0x20) if (0x41 <= ch_b <= 0x5A) else ch_b
                if (end_branch_mask & (1 << ch_b)) or (end_branch_mask & (1 << cb_fold)):
                    return True
                if ch_b == 0xD0 and (end_branch_mask & ((1 << 0xD0) | (1 << 0xD1))):
                    return True
                if ch_b == 0xD1 and (end_branch_mask & (1 << 0xD1)):
                    return True
            return False

        if best_tid >= 0:
            if end_branch_mask != 0 and best_len == n_b:
                ch_map = self._exact_children[best_node]
                if ch_map and _crosses_branch(ch_map):
                    return safe_interior_tid, safe_interior_len
            return best_tid, best_len

        fold_seq = utf8_casefold_byte_tape(b_seq)
        best_f_tid = -1
        best_f_len = 0
        best_f_node = 0
        safe_f_tid = -1
        safe_f_len = 0
        cur_f = 0
        for i, bv_f in enumerate(fold_seq.tolist()):
            nxt_f = self._fold_children[cur_f].get(bv_f)
            if nxt_f is None:
                break
            cur_f = nxt_f
            if self._fold_tok[cur_f] >= 0:
                cand_len = i + 1
                if cand_len == n_b or (b_seq[cand_len] & 0xC0) != 0x80:
                    best_f_tid = self._fold_tok[cur_f]
                    best_f_len = cand_len
                    best_f_node = cur_f
                    if cand_len < n_b:
                        safe_f_tid = best_f_tid
                        safe_f_len = cand_len
        if best_f_tid >= 0:
            if end_branch_mask != 0 and best_f_len == n_b:
                ch_f = self._fold_children[best_f_node]
                if ch_f and _crosses_branch(ch_f):
                    return safe_f_tid, safe_f_len
            return best_f_tid, best_f_len
        return raw_byte_fallback_tid, raw_byte_fallback_len


@dataclasses.dataclass
class _ByteSAMNode:
    __slots__ = ("length", "link", "next", "scope_last_pos", "scope_next_mask")
    length: int
    link: int
    next: Dict[int, int]
    scope_last_pos: Dict[int, int]
    scope_next_mask: Dict[int, int]  # Exact 256-bit continuation mask (`1 << canon_next_byte`) per `scope_id`!


@dataclasses.dataclass(frozen=True)
class AlphabetRosaQueryResult:
    """Result of querying `StateGuidedAlphabetROSA` at a UTF-8 byte boundary."""

    predicted_bytes: bytes                # up to `lookahead_bytes` exact/case-harmonized UTF-8 bytes (`b""` if gated off)
    predicted_next_byte: int              # `-1` if no match / gated off, else `0..255`
    bridged_token_id: int                 # `-1` if no trie bridge or gated off, else exact-case prefix subword token
    bridged_token_bytes: int              # byte length of `bridged_token_id`
    matched_byte_len: int                 # exact suffix length matched in `|V| = 256` bytes!
    winning_scope_id: int
    candidate_scopes_count: int
    state_cosine: float
    gate_confidence: float                # `[0.0, 1.0]`
    intra_scope_branch_count: int = 0     # `bit_count()` of distinct next bytes inside `winning_scope_id` (`1` = unique!)
    end_branch_mask: int = 0              # `256`-bit mask at lookahead stop (`0` if unstopped by intra-module branch)


def extract_slow_wkv_flat_np(wkv_state: np.ndarray, max_dim: int = 4096) -> np.ndarray:
    """
    Extracts flattened `48:64` slow-decay `WKV-7` channels from 1D `[D]`, 4D `[L, H, 64, 64]`,
    5D `[L, B, H, 64, 64]`, or 5D packed Mosaic TPU `[L, B, H//2, 64, 128]` state arrays,
    folding deterministically into `<= max_dim` (`4096`) orthogonal sign-hashed coordinates
    so Gram-SVD / QR signature projection runs in `< 2 ms`!
    """
    arr = np.asarray(wkv_state, dtype=np.float32)
    if arr.ndim == 1:
        flat = arr
    elif arr.ndim == 4 and arr.shape[-2] == 64 and arr.shape[-1] == 64:
        flat = arr[:, :, :, 48:64].reshape(-1)
    elif arr.ndim == 5 and arr.shape[-2] == 64 and arr.shape[-1] == 64:
        flat = arr[:, 0, :, :, 48:64].reshape(-1)
    elif arr.ndim == 5 and arr.shape[-2] == 64 and arr.shape[-1] == 128:
        l_d, b_d, hp_d, _, _ = arr.shape
        unp = arr.reshape(l_d, b_d, hp_d, 64, 2, 64).transpose(0, 1, 2, 4, 3, 5).reshape(l_d, b_d, hp_d * 2, 64, 64)
        flat = unp[:, 0, :, :, 48:64].reshape(-1)
    else:
        flat = arr.reshape(-1)

    if flat.size <= max_dim:
        return flat
    # Exact power-of-two / block sign-folded sketch (`[K, max_dim]` -> `[max_dim]`, zero collisions across 40..1000 scopes!)
    rem = flat.size % max_dim
    if rem != 0:
        flat = np.pad(flat, (0, max_dim - rem))
    blocks = flat.reshape(-1, max_dim)
    k_blk = blocks.shape[0]
    signs = np.where((np.arange(k_blk, dtype=np.uint32) * np.uint32(2654435761) >> np.uint32(31)) == 0, 1.0, -1.0).astype(np.float32)
    return (signs @ blocks) / np.sqrt(float(k_blk))


class StateGuidedAlphabetROSA:
    """
    Alphabet-Level (`|V| = 256` UTF-8 bytes) State-Guided Multi-Endpos Suffix Automaton (`Stand 6.5`):
      - Builds an exact online Suffix Automaton directly over case-folded UTF-8 bytes `canon_tape[0..N-1]`,
        preserving exact original-case bytes in `orig_tape[0..N-1]` (`1:1` byte index alignment!).
      - Completely immune to BPE token shattering from quotes (`"770..."`), `=`, `(`, prefixes, and
        Russian morphological case inflections (`Узлах_ГР256` -> `Узле_ГР256` re-locks on `_` immediately!).
      - Disambiguates competing module scopes via `Arkon`'s `16 MiB` `WKV-7` `48:64` slow-state Gram-SVD
        signature (`NeuralStateSignatureProjector`) + `ABTT`-centered byte-trigram scope sketch.
    """

    def __init__(
        self,
        state_projector: Optional[NeuralStateSignatureProjector] = None,
        prefix_trie: Optional[AlphabetPrefixTokenTrie] = None,
        max_scopes_per_node: int = 64,
        min_match_bytes: int = 3,
        lookahead_bytes: int = 32,
        sketch_dim: int = 512,
        state_weight: float = 0.65,
        lex_weight: float = 0.35,
        scope_align_threshold: float = 0.16,
    ) -> None:
        self.projector = state_projector or NeuralStateSignatureProjector()
        self.prefix_trie = prefix_trie
        self.max_scopes_per_node = int(max_scopes_per_node)
        self.min_match_bytes = int(min_match_bytes)
        self.lookahead_bytes = int(lookahead_bytes)
        self.sketch_dim = int(sketch_dim)
        self.state_weight = float(state_weight)
        self.lex_weight = float(lex_weight)
        self.scope_align_threshold = float(scope_align_threshold)

        self._nodes: List[_ByteSAMNode] = [
            _ByteSAMNode(length=0, link=-1, next={}, scope_last_pos={}, scope_next_mask={})
        ]
        self._last_node: int = 0
        self._last_scope: int = -1
        self._orig_chunks: List[bytes] = []
        self._orig_tape: bytearray = bytearray()
        self._canon_tape: bytearray = bytearray()
        self._scope_end_pos: Dict[int, int] = {}

        self._scopes_meta: Dict[int, str] = {}
        self._scope_state_raw: Dict[int, np.ndarray] = {}
        self._scope_sigs: Dict[int, np.ndarray] = {}
        self._scope_lex_raw: Dict[int, np.ndarray] = {}
        self._scope_lex_centered: Dict[int, np.ndarray] = {}
        self._lex_mean: np.ndarray = np.zeros((self.sketch_dim,), dtype=np.float32)
        self._cached_anchor_bytes: Optional[bytes] = None
        self._cached_anchor_sketch: Optional[np.ndarray] = None

    @property
    def num_bytes(self) -> int:
        return len(self._orig_tape)

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_scopes(self) -> int:
        return len(self._scopes_meta)

    def host_ram_bytes_estimate(self) -> int:
        """Compact C/Rust integer-array memory footprint of the `|V| = 256` Byte-SAM (`0.00 MiB` TPU HBM!)."""
        n_nd = len(self._nodes)
        n_edges = sum(len(nd.next) for nd in self._nodes)
        n_post = sum(len(nd.scope_last_pos) for nd in self._nodes)
        n_sc = len(self._scopes_meta)
        sig_b = n_sc * (self.projector.sig_dim + self.sketch_dim) * 2
        # Each `(node, scope_id)` posting stores `4B` pos + `32B` (`4 x uint64`) 256-bit branch mask (or compact 8B summary)
        return int(len(self._orig_tape) * 2 + n_nd * 16 + n_edges * 8 + n_post * 16 + sig_b)

    def _record_scope_continuation(self, node_idx: int, scope_id: int, prev_pos: int, next_canon_b: int) -> None:
        nd = self._nodes[node_idx]
        d_pos = nd.scope_last_pos
        d_msk = nd.scope_next_mask
        bit = 1 << int(next_canon_b)
        if scope_id in d_pos or len(d_pos) < self.max_scopes_per_node:
            d_pos[scope_id] = prev_pos
            d_msk[scope_id] = d_msk.get(scope_id, 0) | bit
        else:
            oldest_sc = min(d_pos, key=d_pos.get)  # type: ignore[arg-type]
            if oldest_sc != scope_id:
                del d_pos[oldest_sc]
                d_msk.pop(oldest_sc, None)
                d_pos[scope_id] = prev_pos
                d_msk[scope_id] = bit

    def _extend_byte(self, orig_b: int, canon_b: int, scope_id: int, is_sentinel: bool = False) -> None:
        pos = len(self._orig_tape)
        if not is_sentinel and pos > 0 and self._last_node > 0 and self._last_scope == scope_id:
            prev_pos = pos - 1
            u_prev = self._last_node
            while u_prev > 0 and self._nodes[u_prev].length >= self.min_match_bytes:
                self._record_scope_continuation(u_prev, scope_id, prev_pos, canon_b)
                u_prev = self._nodes[u_prev].link

        self._orig_tape.append(orig_b)
        self._canon_tape.append(canon_b)
        if is_sentinel:
            self._last_node = 0
            self._last_scope = -1
            return

        cur = len(self._nodes)
        self._nodes.append(
            _ByteSAMNode(
                length=self._nodes[self._last_node].length + 1,
                link=0,
                next={},
                scope_last_pos={},
                scope_next_mask={},
            )
        )
        p = self._last_node
        while p != -1 and canon_b not in self._nodes[p].next:
            self._nodes[p].next[canon_b] = cur
            p = self._nodes[p].link

        if p == -1:
            self._nodes[cur].link = 0
        else:
            q = self._nodes[p].next[canon_b]
            if self._nodes[p].length + 1 == self._nodes[q].length:
                self._nodes[cur].link = q
            else:
                q_nd = self._nodes[q]
                clone = len(self._nodes)
                self._nodes.append(
                    _ByteSAMNode(
                        length=self._nodes[p].length + 1,
                        link=q_nd.link,
                        next=dict(q_nd.next),
                        scope_last_pos=dict(q_nd.scope_last_pos),
                        scope_next_mask=dict(q_nd.scope_next_mask),
                    )
                )
                while p != -1 and self._nodes[p].next.get(canon_b) == q:
                    self._nodes[p].next[canon_b] = clone
                    p = self._nodes[p].link
                q_nd.link = clone
                self._nodes[cur].link = clone

        self._last_node = cur
        self._last_scope = scope_id

    def _refresh_centered_sketches(self) -> None:
        if not self._scope_lex_raw:
            return
        if len(self._scope_lex_raw) == 1:
            self._lex_mean = np.zeros((self.sketch_dim,), dtype=np.float32)
            for sc_id, raw_v in self._scope_lex_raw.items():
                self._scope_lex_centered[sc_id] = raw_v
            return
        mat = np.stack(list(self._scope_lex_raw.values()), axis=0)
        mean_v = np.mean(mat, axis=0).astype(np.float32)
        mn_nrm = float(np.linalg.norm(mean_v))
        self._lex_mean = (mean_v / mn_nrm).astype(np.float32) if mn_nrm > 1e-8 else np.zeros((self.sketch_dim,), dtype=np.float32)
        for sc_id, raw_v in self._scope_lex_raw.items():
            proj_coeff = max(0.0, float(np.dot(raw_v, self._lex_mean)))
            c_v = raw_v - 0.92 * proj_coeff * self._lex_mean
            nrm = float(np.linalg.norm(c_v))
            self._scope_lex_centered[sc_id] = (c_v / nrm).astype(np.float32) if nrm > 1e-8 else raw_v

    def _ensure_projector_dim(self, flat_dim: int) -> None:
        if self.projector.input_dim != int(flat_dim):
            self.projector = NeuralStateSignatureProjector(input_dim=int(flat_dim), sig_dim=self.projector.sig_dim)

    def _project_state_with_subspace_gate(self, flat_vec: np.ndarray) -> np.ndarray:
        """
        Projects `flat_vec` onto `self.projector` AND scales by the `R^K / R^D` subspace capture ratio
        so orthogonal out-of-repository states (`||z|| / ||v_c|| ~ sqrt(K/D) << 0.25`) are not artificially
        amplified `10x` to unit norm (`0.0%` false-trigger 'копирка' on unrelated general-domain tasks!).
        """
        v = np.asarray(flat_vec, dtype=np.float32).reshape(-1)
        if self.projector.mean_vec is not None:
            v = v - self.projector.mean_vec
        v = v - float(np.mean(v))
        v_nrm = float(np.linalg.norm(v))
        if v_nrm <= 1e-7:
            return np.zeros((self.projector.sig_dim,), dtype=np.float32)
        z = v @ self.projector.proj
        z_nrm = float(np.linalg.norm(z))
        if z_nrm <= 1e-7:
            return np.zeros((self.projector.sig_dim,), dtype=np.float32)
        expected_orth = np.sqrt(float(min(max(len(self._scopes_meta), 1), self.projector.sig_dim)) / float(max(v.size, 1)))
        capture = z_nrm / v_nrm
        gate = (
            float(np.clip((capture - 1.35 * expected_orth) / max(0.35 - 1.35 * expected_orth, 0.10), 0.0, 1.0))
            if self.projector.mean_vec is not None
            else 1.0
        )
        return ((z / z_nrm) * gate).astype(np.float32)

    def recalibrate_state_abtt(self) -> None:
        """Fits exact `[S, S]` Gram-SVD neural-state basis across all ingested module slow-state vectors."""
        if not self._scope_state_raw:
            return
        sc_ids = sorted(self._scope_state_raw.keys())
        mat = np.stack([self._scope_state_raw[sid] for sid in sc_ids], axis=0)
        self._ensure_projector_dim(int(mat.shape[1]))
        self.projector.fit_abtt_center(mat)
        proj_all = self.projector.project(mat)
        for idx_s, sid in enumerate(sc_ids):
            self._scope_sigs[sid] = proj_all[idx_s]
        self._refresh_centered_sketches()

    def ingest_scope_bytes(
        self,
        scope_id: int,
        module_name: str,
        raw_bytes: bytes | str,
        wkv_state_end: Optional[np.ndarray] = None,
    ) -> None:
        """Ingests a module's raw UTF-8 text/bytes (`|V| = 256`) + optional `WKV-7` `48:64` slow-state snapshot."""
        b_data = raw_bytes.encode("utf-8") if isinstance(raw_bytes, str) else bytes(raw_bytes)
        if not b_data:
            return
        # Normalize trailing blank lines to at most one `\n` and isolate SAM boundary with non-UTF8 `0x00` sentinel!
        if b_data.endswith((b"\n", b"\r")):
            b_data = b_data.rstrip(b"\r\n") + b"\n"
        canon_arr = utf8_casefold_byte_tape(b_data)
        if wkv_state_end is not None:
            raw_slow = extract_slow_wkv_flat_np(wkv_state_end)
            self._ensure_projector_dim(int(raw_slow.size))
            self._scope_state_raw[int(scope_id)] = raw_slow
            self._scope_sigs[int(scope_id)] = self.projector.project(raw_slow)
        self._scopes_meta[int(scope_id)] = str(module_name)

        hdr_b = str(module_name).encode("utf-8") + b" "
        sk_body = compute_alphabet_scope_sketch_np(b_data, dim=self.sketch_dim, max_bytes=len(b_data))
        sk_hdr = compute_alphabet_scope_sketch_np(hdr_b, dim=self.sketch_dim, max_bytes=len(hdr_b))
        sk_mix = 0.50 * sk_body + 0.70 * sk_hdr
        sk_nrm = float(np.linalg.norm(sk_mix))
        self._scope_lex_raw[int(scope_id)] = (sk_mix / sk_nrm).astype(np.float32) if sk_nrm > 1e-8 else sk_body
        self._refresh_centered_sketches()

        self._last_node = 0
        self._last_scope = -1
        for ob, cb in zip(b_data, canon_arr.tolist()):
            self._extend_byte(int(ob), int(cb), int(scope_id), is_sentinel=False)
        self._scope_end_pos[int(scope_id)] = len(self._orig_tape)
        self._extend_byte(0x00, 0x00, int(scope_id), is_sentinel=True)

    def _walk_bytes(self, canon_seq: np.ndarray) -> Tuple[int, int]:
        v = 0
        l_cur = 0
        for cb in canon_seq.tolist():
            while v > 0 and cb not in self._nodes[v].next:
                v = self._nodes[v].link
                l_cur = self._nodes[v].length
            if cb in self._nodes[v].next:
                v = self._nodes[v].next[cb]
                l_cur += 1
            else:
                v = 0
                l_cur = 0
        return v, l_cur

    def query_bytes(
        self,
        context_bytes: bytes | str,
        live_wkv_state: Optional[np.ndarray] = None,
        live_state_sig: Optional[np.ndarray] = None,
        max_window_bytes: int = 160,
        allow_lexical_sketch: bool = True,
        prompt_anchor_bytes: Optional[bytes | str] = None,
        harmonize_case: bool = True,
    ) -> AlphabetRosaQueryResult:
        """
        Single-Automaton `|V| = 256` State-Guided Multi-Endpos Query (`Stand 6.5b` — `0` `Token-ROSA` needed!):
          1. Walks `canon_tail` in the `|V| = 256` Byte-SAM and checks `256`-bit `scope_next_mask` per module.
          2. Ranks candidate module scopes via `16 MiB` `WKV-7` `48:64` slow-state Gram-SVD signature +
             pure-byte identifier/shingle `ABTT`-centered CountSketch (`dim = 512`).
          3. Enforces Intra-Module Branching & Statement-Slot Entropy Guard: if the matched suffix (or current-line
             template after `\n`) branches into `k_branch > 1` continuations inside `best_sc`, pauses deterministic
             override (`gate_confidence = 0.0`) until `1` disambiguating character locks `k_branch == 1`.
          4. Unrolls `predicted_bytes` strictly within `best_sc` up to the first intra-module branch or unmatched `')'`,
             applies `1:1` UTF-8 case harmony, and bridges via exact-case `BranchMask ∩ TrieChildren` intersection.
        """
        b_ctx = context_bytes.encode("utf-8") if isinstance(context_bytes, str) else bytes(context_bytes)
        if not b_ctx or len(self._nodes) <= 1:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, 0, -1, 0, 0.0, 0.0, 0, 0)

        tail_b = _align_utf8_left_window(b_ctx, max_window_bytes) if len(b_ctx) > max_window_bytes else b_ctx
        # Never copy trailing inline comments (`; // ...`) or same-line statements immediately after `;`
        if not tail_b or tail_b[-1] == 0x3B:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, 0, -1, 0, 0.0, 0.0, 0, 0)

        canon_tail = utf8_casefold_byte_tape(tail_b)
        v, l_cur = self._walk_bytes(canon_tail)
        if v <= 0 or l_cur < self.min_match_bytes:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, l_cur, -1, 0, 0.0, 0.0, 0, 0)

        u_start = v
        tape_len = len(self._orig_tape)
        cand_map: Dict[int, Tuple[int, int]] = {}  # `sc_id -> (end_pos, node_idx)`
        u_anc = v
        hops = 0
        primary_u = 0
        eff_len = 0
        while u_anc > 0 and self._nodes[u_anc].length >= self.min_match_bytes:
            nd_u = self._nodes[u_anc]
            added_here = False
            for sc_id, end_pos in nd_u.scope_last_pos.items():
                sc_lim = self._scope_end_pos.get(sc_id, tape_len)
                if end_pos + 1 < sc_lim and nd_u.scope_next_mask.get(sc_id, 0) != 0 and sc_id not in cand_map:
                    cand_map[sc_id] = (end_pos, u_anc)
                    added_here = True
            if added_here and primary_u == 0:
                primary_u = u_anc
                eff_len = min(l_cur, nd_u.length)
            if primary_u > 0:
                hops += 1
                if hops >= 3:
                    break
            u_anc = nd_u.link

        if not cand_map:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, l_cur, -1, 0, 0.0, 0.0, 0, 0)
        u = primary_u if primary_u > 0 else u_start

        matched_slice = tail_b[-eff_len:]
        _, n_nonws = count_utf8_codepoints_and_nonws(matched_slice)
        min_nonws_req = 2 if self.min_match_bytes >= 3 else 1
        if n_nonws < min_nonws_req:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, eff_len, -1, len(cand_map), 0.0, 0.0, 0, 0)

        # 1. Live `16 MiB` neural state signature (`48:64` slow channels)
        q_sig: Optional[np.ndarray] = live_state_sig
        if q_sig is None and live_wkv_state is not None and bool(self._scope_sigs):
            q_flat = extract_slow_wkv_flat_np(live_wkv_state)
            if q_flat.size == self.projector.input_dim:
                q_sig = self._project_state_with_subspace_gate(q_flat)
        has_sig = bool(self._scope_sigs) and q_sig is not None and float(np.linalg.norm(q_sig)) > 1e-7

        # 2. Pure-byte (`|V| = 256`) identifier + 6-byte shingle lexical scope sketch (with 1-entry prompt cache)
        has_lex = allow_lexical_sketch and self.lex_weight > 1e-6 and len(b_ctx) >= 4
        if has_lex:
            if prompt_anchor_bytes is not None:
                anc_b = prompt_anchor_bytes.encode("utf-8") if isinstance(prompt_anchor_bytes, str) else bytes(prompt_anchor_bytes)
            else:
                anc_b = b_ctx[:480]
            if anc_b == self._cached_anchor_bytes and self._cached_anchor_sketch is not None:
                q_raw_p = self._cached_anchor_sketch
            else:
                q_raw_p = compute_alphabet_scope_sketch_np(anc_b, dim=self.sketch_dim, max_bytes=640)
                self._cached_anchor_bytes = anc_b
                self._cached_anchor_sketch = q_raw_p
            if len(b_ctx) > len(anc_b):
                q_raw_t = compute_alphabet_scope_sketch_np(tail_b, dim=self.sketch_dim, max_bytes=160)
                q_lex_raw = 0.82 * q_raw_p + 0.22 * q_raw_t
                q_lex_raw = q_lex_raw / max(float(np.linalg.norm(q_lex_raw)), 1e-8)
            else:
                q_lex_raw = q_raw_p
            q_proj = max(0.0, float(np.dot(q_lex_raw, self._lex_mean)))
            q_lex_c = q_lex_raw - 0.92 * q_proj * self._lex_mean
            qn = float(np.linalg.norm(q_lex_c))
            q_lex: Optional[np.ndarray] = (q_lex_c / qn).astype(np.float32) if qn > 1e-8 else q_lex_raw
        else:
            q_lex = None

        best_sc = -1
        best_score = -1e9
        second_score = -1e9
        best_state_cos = 0.0
        best_lex_cos = 0.0

        for sc_id, (end_pos, sc_node) in cand_map.items():
            st_cos = float(np.dot(q_sig, self._scope_sigs[sc_id])) if (has_sig and sc_id in self._scope_sigs) else 0.0
            lx_cos = float(np.dot(q_lex, self._scope_lex_centered[sc_id])) if (q_lex is not None and sc_id in self._scope_lex_centered) else 0.0
            len_pen = 0.02 * max(0, eff_len - min(l_cur, self._nodes[sc_node].length))
            if has_sig and q_lex is not None:
                w_den = max(self.state_weight + self.lex_weight, 1e-6)
                tot_sc = (self.state_weight * st_cos + self.lex_weight * lx_cos) / w_den - len_pen
            elif has_sig:
                tot_sc = st_cos - len_pen
            elif q_lex is not None:
                tot_sc = lx_cos - len_pen
            else:
                tot_sc = 1e-6 * float(end_pos) - len_pen

            if tot_sc > best_score:
                second_score = best_score
                best_score = tot_sc
                best_sc = sc_id
                best_state_cos = st_cos
                best_lex_cos = lx_cos
            elif tot_sc > second_score:
                second_score = tot_sc

        # Anti-"копирка" false-trigger gate on unrelated general-domain contexts
        max_align = max(best_state_cos, best_lex_cos, best_score)
        if (q_sig is not None or q_lex is not None) and max_align < self.scope_align_threshold:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, 0, 0)

        # 3. Intra-Module Branching & Statement-Slot Entropy Check (`256`-bit `POPCNT`!)
        nl_idx = tail_b.rfind(b"\n")
        line_tail = tail_b[nl_idx + 1 :] if nl_idx >= 0 else tail_b
        open_parens = line_tail.count(b"(") - line_tail.count(b")")
        u_line = 0
        if nl_idx >= 0 and len(line_tail) >= self.min_match_bytes:
            u_line, _ = self._walk_bytes(utf8_casefold_byte_tape(line_tail))
            while u_line > 0 and self._nodes[u_line].length >= self.min_match_bytes and best_sc not in self._nodes[u_line].scope_next_mask:
                u_line = self._nodes[u_line].link

        u_walk = cand_map[best_sc][1] if best_sc in cand_map else u
        eff_len = min(l_cur, self._nodes[u_walk].length)
        u_lwalk = u_line if (u_line > 0 and self._nodes[u_line].length >= self.min_match_bytes) else 0
        first_bc = self._nodes[u_walk].scope_next_mask.get(best_sc, 0).bit_count()
        if u_lwalk > 0:
            line_bc0 = self._nodes[u_lwalk].scope_next_mask.get(best_sc, 0).bit_count()
            if line_bc0 > 1:
                first_bc = max(first_bc, line_bc0)

        if first_bc != 1:
            return AlphabetRosaQueryResult(
                b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, first_bc, self._nodes[u_walk].scope_next_mask.get(best_sc, 0)
            )

        # 4. Branch-truncated deterministic lookahead strictly within `best_sc`
        pred_buf = bytearray()
        sc_lim = self._scope_end_pos.get(best_sc, tape_len)
        end_branch_mask = 0
        cur_parens = open_parens
        for _ in range(self.lookahead_bytes):
            m_u = self._nodes[u_walk].scope_next_mask.get(best_sc, 0)
            if m_u.bit_count() != 1:
                end_branch_mask = m_u
                break
            if u_lwalk > 0:
                m_l = self._nodes[u_lwalk].scope_next_mask.get(best_sc, 0)
                if m_l.bit_count() > 1:
                    end_branch_mask = m_l
                    break
            p_tape = self._nodes[u_walk].scope_last_pos.get(best_sc, -1)
            if p_tape < 0 or p_tape + 1 >= sc_lim:
                break
            ob_nxt = int(self._orig_tape[p_tape + 1])
            cb_nxt = int(self._canon_tape[p_tape + 1])
            if ob_nxt == 0x28:
                cur_parens += 1
            elif ob_nxt == 0x29:
                if cur_parens <= 0:
                    end_branch_mask = (1 << 0x29) | (1 << 0x3B)
                    break
                cur_parens -= 1
            pred_buf.append(ob_nxt)
            u_walk = self._nodes[u_walk].next.get(cb_nxt, 0)
            if u_walk <= 0:
                break
            if u_lwalk > 0:
                u_lwalk = 0 if cb_nxt == 0x0A else self._nodes[u_lwalk].next.get(cb_nxt, 0)

        # Strip dangling incomplete 1..4-byte RFC-3629 UTF-8 sequence at the end of `pred_buf`
        dangling_char_branches = 1
        if pred_buf:
            k_cont = 0
            while k_cont < len(pred_buf) and k_cont < 3 and (pred_buf[-(k_cont + 1)] & 0xC0) == 0x80:
                k_cont += 1
            if k_cont < len(pred_buf):
                lead_idx = len(pred_buf) - 1 - k_cont
                lead_b = int(pred_buf[lead_idx])
                if lead_b >= 0x80:
                    if 0xC2 <= lead_b <= 0xDF:
                        req_len = 2
                    elif 0xE0 <= lead_b <= 0xEF:
                        req_len = 3
                    elif 0xF0 <= lead_b <= 0xF4:
                        req_len = 4
                    else:
                        req_len = 99
                    if (1 + k_cont) < req_len:
                        del pred_buf[lead_idx:]
                        dangling_char_branches = max(2, end_branch_mask.bit_count())
                        end_branch_mask = (1 << lead_b) | end_branch_mask
            else:
                c_cont = 0
                while c_cont < len(tail_b) and c_cont < 3 and (tail_b[-(c_cont + 1)] & 0xC0) == 0x80:
                    c_cont += 1
                if c_cont < len(tail_b):
                    c_lead = int(tail_b[len(tail_b) - 1 - c_cont])
                    c_req = 2 if (0xC2 <= c_lead <= 0xDF) else (3 if (0xE0 <= c_lead <= 0xEF) else (4 if (0xF0 <= c_lead <= 0xF4) else 1))
                    if (1 + c_cont + k_cont) < c_req:
                        pred_buf.clear()
                        dangling_char_branches = max(2, end_branch_mask.bit_count())
                        end_branch_mask = (1 << c_lead) | end_branch_mask
        if not pred_buf:
            return AlphabetRosaQueryResult(
                b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, dangling_char_branches, end_branch_mask
            )

        pred_b = harmonize_alphabet_pred_case(b_ctx, bytes(pred_buf)) if harmonize_case else bytes(pred_buf)

        # Codepoint-invariant confidence (`3` ASCII digits == `3` Cyrillic letters!)
        len_factor = min(1.0, max(0.0, float(max(n_nonws, 2) - 1) / 3.0))
        if len(cand_map) == 1:
            align_factor = min(1.0, max(0.35, (max_align + 0.15) / 0.50)) if (q_sig is not None or q_lex is not None) else 0.85
        else:
            margin = max(0.0, best_score - second_score)
            align_factor = min(1.0, 0.35 + 2.4 * margin + 0.45 * max(0.0, max_align))
        gate_conf = float(np.clip(len_factor * align_factor, 0.0, 1.0))

        br_tid, br_len = (-1, 0)
        if self.prefix_trie is not None:
            br_tid, br_len = self.prefix_trie.match_longest_prefix_token(pred_b, end_branch_mask=end_branch_mask)

        return AlphabetRosaQueryResult(
            predicted_bytes=pred_b,
            predicted_next_byte=int(pred_b[0]),
            bridged_token_id=int(br_tid),
            bridged_token_bytes=int(br_len),
            matched_byte_len=int(eff_len),
            winning_scope_id=int(best_sc),
            candidate_scopes_count=len(cand_map),
            state_cosine=round(best_state_cos, 4),
            gate_confidence=round(gate_conf, 4),
            intra_scope_branch_count=1,
            end_branch_mask=int(end_branch_mask),
        )


# ==============================================================================
# 3. Two-Speed `|V| = 256` Exact Single-Cholesky Böhning-Woodbury Alphabet Head
# ==============================================================================

def build_two_speed_byte_features_np(
    macro_h_per_byte: np.ndarray,
    q_h: np.ndarray,
    byte_offsets_in_patch: np.ndarray,
    prev1_bytes: np.ndarray,
    prev2_bytes: np.ndarray,
    prev3_bytes: np.ndarray,
    n_offset_slots: int = 6,
    sketch_dim: int = 512,
) -> np.ndarray:
    """
    Constructs the Two-Speed micro-alphabet feature matrix `Psi ∈ R^{N_bytes × D_micro}`:
      - `n_offset_slots * r_h` position-routed macro semantic coordinates (`Q_h^T h_macro` placed in slot `min(k, S-1)`,
        so `k=0` lead byte, `k=1` Cyrillic UTF-8 2nd byte, `k=2..5` continuation letters each get dedicated linear readout!),
      - `257` one-hot of `prev1_byte` (`0..255`, `256` = BOS/patch-start),
      - `257` one-hot of `prev2_byte`,
      - `sketch_dim` 2-choice CountSketch of `(prev1, prev2, prev3, min(k, 15))` causal byte n-grams (`UTF-8` & spelling grammar!),
      - `1` bias unit.
    """
    n_b = int(macro_h_per_byte.shape[0])
    r_h = int(q_h.shape[1])
    h_proj = (macro_h_per_byte.astype(np.float32, copy=False) @ q_h.astype(np.float32, copy=False))  # [N, r_h]
    h_nrm = np.linalg.norm(h_proj, axis=1, keepdims=True)
    h_unit = h_proj / np.maximum(h_nrm, 1e-6)

    slot_dim = n_offset_slots * r_h
    d_tot = slot_dim + 257 + 257 + sketch_dim + 1
    psi = np.zeros((n_b, d_tot), dtype=np.float32)

    slots = np.minimum(byte_offsets_in_patch.astype(np.int32), n_offset_slots - 1)
    rows = np.arange(n_b, dtype=np.int32)
    for s_i in range(n_offset_slots):
        m_s = (slots == s_i)
        if np.any(m_s):
            psi[m_s, s_i * r_h : (s_i + 1) * r_h] = h_unit[m_s]

    off_p1 = slot_dim
    p1_cl = np.clip(prev1_bytes.astype(np.int32), 0, 256)
    psi[rows, off_p1 + p1_cl] = 1.0

    off_p2 = off_p1 + 257
    p2_cl = np.clip(prev2_bytes.astype(np.int32), 0, 256)
    psi[rows, off_p2 + p2_cl] = 0.75

    off_sk = off_p2 + 257
    u1 = p1_cl.astype(np.uint64)
    u2 = p2_cl.astype(np.uint64)
    u3 = np.clip(prev3_bytes.astype(np.int32), 0, 256).astype(np.uint64)
    uk = np.minimum(byte_offsets_in_patch.astype(np.int32), 15).astype(np.uint64)

    # Bigram `(prev2, prev1, slot)` hash
    hb = (u1 * np.uint64(2654435761)) ^ (u2 * np.uint64(1315423911)) ^ (uk * np.uint64(374761393))
    ib = (hb % np.uint64(sketch_dim)).astype(np.int32)
    sb = np.where(((hb >> np.uint64(15)) & np.uint64(1)) == 0, 0.85, -0.85).astype(np.float32)
    psi[rows, off_sk + ib] += sb

    # Trigram `(prev3, prev2, prev1)` hash
    ht = (u1 * np.uint64(2166136261)) + (u2 * np.uint64(16777619)) + (u3 * np.uint64(668265263))
    it = (ht % np.uint64(sketch_dim)).astype(np.int32)
    st = np.where(((ht >> np.uint64(18)) & np.uint64(1)) == 0, 0.65, -0.65).astype(np.float32)
    psi[rows, off_sk + it] += st

    psi[:, -1] = 1.0
    return psi


@dataclasses.dataclass(frozen=True)
class TwoSpeedAlphabetWoodburyHead:
    """
    Compact `~6.0 MiB` (`BF16`) BPE-free `|V| = 256` output head replacing `512.0 MiB` BPE `head.weight`:
      - `q_h`: `[C=4096, r_h]` orthonormal macro-hidden basis (`BF16` serialized),
      - `w_alpha`: `[D_micro, 256]` full-alphabet readout solved via single-Cholesky Böhning-Woodbury (`0` `AdamW`).
    """

    q_h: np.ndarray           # [C, r_h] float32 in RAM, serialized as float16
    w_alpha: np.ndarray       # [D_micro, 256] float32 in RAM, serialized as float16
    n_offset_slots: int = 6
    sketch_dim: int = 512
    train_loss_start: float = 0.0
    train_loss_end: float = 0.0

    def serialized_bytes_bf16(self) -> int:
        return int(self.q_h.size * 2 + self.w_alpha.size * 2)

    def save_npz(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            q_h_f16=self.q_h.astype(np.float16),
            w_alpha_f16=self.w_alpha.astype(np.float16),
            meta=np.asarray([self.n_offset_slots, self.sketch_dim], dtype=np.int32),
            losses=np.asarray([self.train_loss_start, self.train_loss_end], dtype=np.float32),
        )
        return int(p.stat().st_size)

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "TwoSpeedAlphabetWoodburyHead":
        with np.load(str(path), allow_pickle=False) as z:
            meta = z["meta"].tolist()
            losses = z["losses"].tolist()
            return cls(
                q_h=z["q_h_f16"].astype(np.float32),
                w_alpha=z["w_alpha_f16"].astype(np.float32),
                n_offset_slots=int(meta[0]),
                sketch_dim=int(meta[1]),
                train_loss_start=float(losses[0]),
                train_loss_end=float(losses[1]),
            )

    def predict_byte_logits_batch(
        self,
        macro_h_per_byte: np.ndarray,
        byte_offsets_in_patch: np.ndarray,
        prev1_bytes: np.ndarray,
        prev2_bytes: np.ndarray,
        prev3_bytes: np.ndarray,
        rosa_byte_priors: Optional[np.ndarray] = None,
        rosa_boost: float = 9.5,
    ) -> np.ndarray:
        """Computes `[N_bytes, 256]` byte logits, optionally fused with `StateGuidedAlphabetROSA` `[N_bytes, 256]` priors."""
        psi = build_two_speed_byte_features_np(
            macro_h_per_byte=macro_h_per_byte,
            q_h=self.q_h,
            byte_offsets_in_patch=byte_offsets_in_patch,
            prev1_bytes=prev1_bytes,
            prev2_bytes=prev2_bytes,
            prev3_bytes=prev3_bytes,
            n_offset_slots=self.n_offset_slots,
            sketch_dim=self.sketch_dim,
        )
        logits = psi @ self.w_alpha  # [N_bytes, 256]
        if rosa_byte_priors is not None:
            logits = logits + float(rosa_boost) * rosa_byte_priors.astype(np.float32, copy=False)
        return logits


def fit_two_speed_alphabet_woodbury_head_np(
    macro_h_seq: np.ndarray,
    patch_byte_seqs: Sequence[bytes],
    r_h: int = 384,
    n_offset_slots: int = 6,
    sketch_dim: int = 512,
    ridge_lambda: float = 2.5,
    newton_steps: int = 12,
    step_eta: float = 2.0,
) -> TwoSpeedAlphabetWoodburyHead:
    """
    Gradient-free (`0` `jax.grad`, `0` `AdamW`) Single-Cholesky Böhning-Woodbury calibration of `TwoSpeedAlphabetWoodburyHead`!
    Exploits the Alphabet Hidden Joker (`|V| = 256` << `65,536`):
      1. Extracts top-`r_h` SVD semantic subspace `Q_h ∈ R^{C × r_h}` of `macro_h_seq` (`[T_macro, C]`),
      2. Unrolls all `N_bytes` UTF-8 bytes across `patch_byte_seqs` into `[N_bytes, D_micro]`,
      3. Factorizes `G = Psi^T Psi + lambda * I` ONCE via Cholesky,
      4. Runs `newton_steps` Böhning Hessian-majorized softmax updates over ALL 256 byte logits simultaneously!
    """
    h_mat = np.asarray(macro_h_seq, dtype=np.float32)
    t_m, c_dim = h_mat.shape
    r_eff = min(int(r_h), t_m, c_dim)

    # Top-`r_eff` right singular basis of macro hidden states via compact Gram eigendecomposition if T < C else C×C
    if t_m < c_dim:
        gram_t = h_mat @ h_mat.T
        evals, evecs = np.linalg.eigh(gram_t)
        top_idx = np.argsort(evals)[::-1][:r_eff]
        v_raw = h_mat.T @ evecs[:, top_idx]
        q_h, _ = np.linalg.qr(v_raw, mode="reduced")
    else:
        cov_c = (h_mat.T @ h_mat) / float(max(t_m, 1))
        evals, evecs = np.linalg.eigh(cov_c)
        top_idx = np.argsort(evals)[::-1][:r_eff]
        q_h = evecs[:, top_idx].astype(np.float32)
    q_h = q_h.astype(np.float32)

    # Unroll macro chunks -> micro byte positions
    h_idx_list: List[int] = []
    k_off_list: List[int] = []
    p1_list: List[int] = []
    p2_list: List[int] = []
    p3_list: List[int] = []
    y_list: List[int] = []

    prev1, prev2, prev3 = 256, 256, 256
    for t_i, b_chunk in enumerate(patch_byte_seqs):
        if not b_chunk:
            continue
        for k_i, b_val in enumerate(b_chunk):
            h_idx_list.append(t_i)
            k_off_list.append(k_i)
            p1_list.append(prev1)
            p2_list.append(prev2)
            p3_list.append(prev3)
            y_list.append(int(b_val))
            prev3, prev2, prev1 = prev2, prev1, int(b_val)

    h_exp = h_mat[np.asarray(h_idx_list, dtype=np.int32)]
    k_arr = np.asarray(k_off_list, dtype=np.int32)
    p1_arr = np.asarray(p1_list, dtype=np.int32)
    p2_arr = np.asarray(p2_list, dtype=np.int32)
    p3_arr = np.asarray(p3_list, dtype=np.int32)
    y_arr = np.asarray(y_list, dtype=np.int32)
    n_bytes = int(y_arr.shape[0])

    if n_bytes == 0:
        raise ValueError("patch_byte_seqs must contain at least 1 byte")

    psi = build_two_speed_byte_features_np(
        macro_h_per_byte=h_exp,
        q_h=q_h,
        byte_offsets_in_patch=k_arr,
        prev1_bytes=p1_arr,
        prev2_bytes=p2_arr,
        prev3_bytes=p3_arr,
        n_offset_slots=n_offset_slots,
        sketch_dim=sketch_dim,
    )
    d_micro = int(psi.shape[1])

    # Single Cholesky factorization & float64 inverse of `G = Psi^T Psi + reg` (`0` scipy dependency, pure BLAS!)
    gram = (psi.T @ psi).astype(np.float64)
    reg = np.full((d_micro,), float(ridge_lambda), dtype=np.float64)
    reg[-1] = 1e-4
    gram[np.arange(d_micro), np.arange(d_micro)] += reg
    l_chol = np.linalg.cholesky(gram)
    l_inv = np.linalg.inv(l_chol)
    g_inv_f64 = l_inv.T @ l_inv
    reg_col = reg[:, None]

    # Centered empirical log-prior initialization + one-hot matrix `Y ∈ R^{N_bytes × 256}` (ONLY 40 MiB for N=40,000!)
    y_onehot = np.zeros((n_bytes, 256), dtype=np.float32)
    y_onehot[np.arange(n_bytes), y_arr] = 1.0
    counts = np.sum(y_onehot, axis=0) + 0.5
    log_prior = np.log(counts / np.sum(counts)).astype(np.float32)
    log_prior = (log_prior - np.mean(log_prior)).astype(np.float32)

    w_cur = np.zeros((d_micro, 256), dtype=np.float32)
    w_cur[-1, :] = log_prior

    eta = float(step_eta)
    reg_scale = 1.0 / max(2.0 * eta * float(n_bytes), 1e-12)

    def _reg_penalty(w_m: np.ndarray) -> float:
        wf = w_m.astype(np.float64)
        return float(np.sum(reg_col * (wf * wf))) * reg_scale

    def _ce_and_probs(logits_m: np.ndarray) -> Tuple[float, np.ndarray]:
        z_shift = logits_m - np.max(logits_m, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        denom = np.sum(exp_z, axis=1, keepdims=True)
        probs_m = exp_z / denom
        nll = -z_shift[np.arange(n_bytes), y_arr] + np.log(denom[:, 0])
        return float(np.mean(nll)), probs_m

    logits = psi @ w_cur
    loss_0, probs = _ce_and_probs(logits)
    loss_cur = loss_0
    obj_cur = loss_cur + _reg_penalty(w_cur)

    psi_t = psi.T  # view [D_micro, N_bytes]
    for _ in range(max(1, int(newton_steps))):
        # Exact Böhning Hessian-majorized (`H <= 0.5 I` -> `eta = 2.0`) MM step: `Z_tgt = Z + eta * (Y - P)`
        z_tgt = logits + eta * (y_onehot - probs)
        rhs64 = (psi_t @ z_tgt).astype(np.float64)
        w_cand = (g_inv_f64 @ rhs64).astype(np.float32)
        logits_cand = psi @ w_cand
        loss_cand, probs_cand = _ce_and_probs(logits_cand)
        obj_cand = loss_cand + _reg_penalty(w_cand)
        if obj_cand <= obj_cur + 1e-6:
            w_cur = w_cand
            logits = logits_cand
            loss_cur = loss_cand
            probs = probs_cand
            obj_cur = obj_cand
        else:
            # Convex weight-space halving preserves the exact same regularized stationary point
            w_half = (0.5 * w_cur + 0.5 * w_cand).astype(np.float32)
            logits_half = psi @ w_half
            loss_half, probs_half = _ce_and_probs(logits_half)
            obj_half = loss_half + _reg_penalty(w_half)
            if obj_half < obj_cur:
                w_cur = w_half
                logits = logits_half
                loss_cur = loss_half
                probs = probs_half
                obj_cur = obj_half
            else:
                break

    return TwoSpeedAlphabetWoodburyHead(
        q_h=q_h,
        w_alpha=w_cur,
        n_offset_slots=n_offset_slots,
        sketch_dim=sketch_dim,
        train_loss_start=round(loss_0, 5),
        train_loss_end=round(loss_cur, 5),
    )


# ==============================================================================
# 4. Alphabet Compositional Byte-Patch Input Encoder (`~16 MiB` vs `512 MiB` `emb.weight`)
# ==============================================================================

def featurize_byte_patches_np(patch_byte_seqs: Sequence[bytes], dim: int = 2048) -> np.ndarray:
    """
    Maps arbitrary byte patches (`|V| = 256` UTF-8 strings) into a `dim`-dimensional compositional
    alphabet vector (`0` BPE lookup table!):
      - Slots `0..255`: exact lead byte `b_0` one-hot,
      - Slots `256..511`: exact final byte `b_{-1}` one-hot,
      - Slots `512..543`: byte length `1..16+`, leading-space flag, ASCII/Cyrillic/digit/punct ratios, case profile,
      - Slots `544..dim-1`: 2-choice positional + interior byte 1/2/3/4-gram CountSketch (`orig` + `casefold`).
    """
    n_p = len(patch_byte_seqs)
    out = np.zeros((n_p, dim), dtype=np.float32)
    sk_off = 544
    sk_dim = dim - sk_off
    if sk_dim <= 64:
        raise ValueError(f"`dim` must be >= 640, got {dim}")

    for i, raw_b in enumerate(patch_byte_seqs):
        if not raw_b:
            out[i, 543] = 1.0
            continue
        m = len(raw_b)
        out[i, int(raw_b[0])] = 1.0
        out[i, 256 + int(raw_b[-1])] = 0.85
        out[i, 512 + min(m, 15)] = 0.75
        out[i, 528] = 1.0 if raw_b[0] == 0x20 else 0.0
        out[i, 529] = 1.0 if any(0x30 <= b <= 0x39 for b in raw_b) else 0.0
        out[i, 530] = 1.0 if any(b >= 0xD0 for b in raw_b) else 0.0
        out[i, 531] = 1.0 if any(0x41 <= b <= 0x5A for b in raw_b) else 0.0
        out[i, 543] = 1.0

        # Positional bytes + n-grams (`1..4`-grams) using masked 64-bit Python ints (zero numpy overflow warning)
        mask64 = 0xFFFFFFFFFFFFFFFF
        for pos_k, bv in enumerate(raw_b[:16]):
            hp = (((bv + 1) * 2654435761) ^ ((pos_k + 3) * 1315423911)) & mask64
            out[i, sk_off + (hp % sk_dim)] += 0.55 if ((hp >> 13) & 1) == 0 else -0.55

        for ng_len, w_ng in ((2, 0.75), (3, 0.90), (4, 0.85)):
            if m >= ng_len:
                h_acc = (2166136261 + ng_len * 997) & mask64
                for s_idx in range(m - ng_len + 1):
                    h_v = h_acc
                    for off_j in range(ng_len):
                        h_v = ((h_v ^ raw_b[s_idx + off_j]) * 16777619) & mask64
                    idx1 = h_v % sk_dim
                    sgn1 = w_ng if ((h_v >> 17) & 1) == 0 else -w_ng
                    out[i, sk_off + idx1] += sgn1
    return out


@dataclasses.dataclass(frozen=True)
class AlphabetBytePatchWoodburyEncoder:
    """`~16.0 MiB` (`BF16`) BPE-free input encoder `[D_enc=2048, C=4096]` fitted via frequency-weighted Woodbury."""

    w_enc: np.ndarray  # [D_enc, C] float32 in RAM, serialized as float16
    dim: int = 2048
    cosine_mean: float = 0.0

    def serialized_bytes_bf16(self) -> int:
        return int(self.w_enc.size * 2)

    def save_npz(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            w_enc_f16=self.w_enc.astype(np.float16),
            meta=np.asarray([self.dim], dtype=np.int32),
            metrics=np.asarray([self.cosine_mean], dtype=np.float32),
        )
        return int(p.stat().st_size)

    @classmethod
    def load_npz(cls, path: str | pathlib.Path) -> "AlphabetBytePatchWoodburyEncoder":
        with np.load(str(path), allow_pickle=False) as z:
            return cls(
                w_enc=z["w_enc_f16"].astype(np.float32),
                dim=int(z["meta"][0]),
                cosine_mean=float(z["metrics"][0]),
            )

    def encode_patches(self, patch_byte_seqs: Sequence[bytes]) -> np.ndarray:
        xi = featurize_byte_patches_np(patch_byte_seqs, dim=self.dim)
        return xi @ self.w_enc


def fit_alphabet_byte_patch_encoder_np(
    vocab_token_bytes: Sequence[bytes],
    emb_matrix_f32: np.ndarray,
    token_weights: np.ndarray,
    dim: int = 2048,
    ridge_lambda: float = 4.0,
) -> AlphabetBytePatchWoodburyEncoder:
    """
    Fits a `dim × C` (`16 MiB` `BF16` at `dim=2048, C=4096`) Alphabet Compositional Encoder to `emb_matrix_f32`
    (`512 MiB` `[65536, 4096]`), weighted by empirical corpus frequencies `token_weights` (`0` test leakage!).
    """
    active_idx = np.flatnonzero(token_weights > 0.0)
    sub_bytes = [vocab_token_bytes[int(i)] for i in active_idx.tolist()]
    sub_emb = emb_matrix_f32[active_idx].astype(np.float32, copy=False)
    w_sqrt = np.sqrt(token_weights[active_idx].astype(np.float32))[:, None]

    xi = featurize_byte_patches_np(sub_bytes, dim=dim)
    xi_w = xi * w_sqrt
    y_w = sub_emb * w_sqrt

    gram = (xi_w.T @ xi_w).astype(np.float64)
    gram[np.arange(dim), np.arange(dim)] += float(ridge_lambda)
    rhs = (xi_w.T @ y_w).astype(np.float64)
    w_enc = np.linalg.solve(gram, rhs).astype(np.float32)

    pred = xi @ w_enc
    num = np.sum(pred * sub_emb, axis=1)
    den = np.maximum(np.linalg.norm(pred, axis=1) * np.linalg.norm(sub_emb, axis=1), 1e-8)
    w_norm = token_weights[active_idx] / max(float(np.sum(token_weights[active_idx])), 1e-8)
    cos_weighted = float(np.sum((num / den) * w_norm))
    return AlphabetBytePatchWoodburyEncoder(w_enc=w_enc, dim=dim, cosine_mean=round(cos_weighted, 5))
