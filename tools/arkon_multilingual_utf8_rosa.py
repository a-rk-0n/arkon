#!/usr/bin/env python3
"""
`arkon_multilingual_utf8_rosa.py` — Wave 6, Stand 6.5d (`Arkon-1` Universal Multilingual UTF-8 Alphabet Contour):
  **Универсальный мультиязычный алфавитный контур `|V| = 256` по всем 5 физическим классам UTF-8
  (`1 / 2 / 3 / 4` байта, `8+` письменностей) на замороженном ядре `Arkon-1-7.2B v5` (`0% Softmax Attention`)**.

Ключевые математические и инженерные инварианты:
  1. **Строго сохраняющая длину байтов (`1:1` Byte-Index Bijection!) универсальная UTF-8 канонизация регистра
     (`utf8_universal_bijective_casefold_tape`):**
     Предвычисляет при импорте из `unicodedata` / `.lower()` по кодовым точкам `U+0000..U+2FFF` векторные таблицы
     преобразований верхнего регистра в нижний со строгим сохранением числа байтов UTF-8 (`k -> k` для `k ∈ {1, 2, 3}`):
       • `1 -> 1` байт: ASCII `A..Z -> a..z`,
       • `2 -> 2` байта: ВСЯ расширенная кириллица (`Русский А..Я,Ё`, казахский Enterprise `Қ/қ, Ғ/ғ, Ұ/ұ, Ү/ү, Ә/ә, Ө/ө, І/і, Ң/ң, Һ/һ`,
         украинский/белорусский `Ї/ї, Є/є, Ў/ў, Ґ/ґ`), ВСЯ европейская латиница `Latin-1 / Latin-Extended`
         (`Ä/ä, Ö/ö, Ü/ü, É/é, È/è, Ê/ê, Ç/ç, Ñ/ñ, Ł/ł, Ś/ś, Ź/ź, Ż/ż, Ğ/ğ, Ş/ş, Œ/œ` и др.), греческий (`Α..Ω`), армянский (`Ա..Ֆ`),
       • `3 -> 3` байта: расширенная латиница/греческий/кириллица/грузинский мтаврули (`U+0800..U+2FFF`).
     Автоматически исключает любые символы, меняющие байтовую длину UTF-8 при `.lower()` (`ẞ` `3B->2B`, `İ` `2B->3B/1B`,
     `K` `3B->1B`, `Ω` `3B->2B`, `Å` `3B->2B`), гарантируя **`out.shape == (len(raw_bytes),)` (`0` байт дрейфа индексов!)**.
  2. **Атомарная защита `RFC-3629 UTF-8` на `2 / 3 / 4`-байтовых ветвлениях внутри модуля:**
     При остановке детерминированного упреждения внутри многобайтового символа (например, общие префиксы `0xE4..0xE9`
     в китайских/японских CJK-терминах или общие ведущие байты `0xF0 0x9D` в 4-байтовых астральных символах `𝕏` vs `𝔽`)
     полностью откатывает незавершённый хвост кодовой точки через `utf8_tail_state`, гарантируя `100%` валидный UTF-8.
  3. **Мультиязычный байтовый скетч области видимости (`compute_multilingual_scope_sketch_np`):**
     Поддерживает арабские проклитики `RTL` (`الـ / بالـ / للـ / والـ / بـ / لـ`) и беспробельные `3`-байтовые CJK-составные
     термины (`2 / 3 / 4`-иероглифные кодово-выровненные шинглы) без единой таблицы BPE.
"""

from __future__ import annotations

import unicodedata
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_alphabet_micro_wkv7 import (
        is_valid_utf8_bytes,
        utf8_expected_continuation_bytes,
        utf8_tail_state,
    )
except ImportError:
    from arkon_alphabet_micro_wkv7 import (  # type: ignore[no-redef]
        is_valid_utf8_bytes,
        utf8_expected_continuation_bytes,
        utf8_tail_state,
    )
try:
    from .arkon_alphabet_rosa import (
        AlphabetPrefixTokenTrie,
        AlphabetRosaQueryResult,
        StateGuidedAlphabetROSA,
        count_utf8_codepoints_and_nonws,
        extract_slow_wkv_flat_np,
    )
except ImportError:
    from arkon_alphabet_rosa import (  # type: ignore[no-redef]
        AlphabetPrefixTokenTrie,
        AlphabetRosaQueryResult,
        StateGuidedAlphabetROSA,
        count_utf8_codepoints_and_nonws,
        extract_slow_wkv_flat_np,
    )
try:
    from .arkon_state_guided_rosa import NeuralStateSignatureProjector
except ImportError:
    from arkon_state_guided_rosa import NeuralStateSignatureProjector  # type: ignore[no-redef]

# ==============================================================================
# 1. Import-Time Precomputation of Strictly Byte-Length-Preserving (`k -> k`)
#    UTF-8 Case-Folding Lookup Tables across `U+0000..U+2FFF`
# ==============================================================================

_LUT2_ACTIVE = np.zeros((32, 64), dtype=np.bool_)
_LUT2_B0 = np.zeros((32, 64), dtype=np.uint8)
_LUT2_B1 = np.zeros((32, 64), dtype=np.uint8)
_IS_LOWER_2B = np.zeros((32, 64), dtype=np.bool_)

# Codepoints `U+0800..U+2FFF` have UTF-8 lead byte strictly in `0xE0..0xE2` (`3 × 64 × 64 = 12,288` cells)
_LUT3_ACTIVE = np.zeros((3, 64, 64), dtype=np.bool_)
_LUT3_B0 = np.zeros((3, 64, 64), dtype=np.uint8)
_LUT3_B1 = np.zeros((3, 64, 64), dtype=np.uint8)
_LUT3_B2 = np.zeros((3, 64, 64), dtype=np.uint8)
_IS_LOWER_3B = np.zeros((3, 64, 64), dtype=np.bool_)

# Maps any original byte `0..255` to bitmask of possible folded lead bytes (`(1 << b) | (1 << fold_b0)`)
_ORIG_LEAD_TO_FOLD_LEADS_MASK: List[int] = [1 << b for b in range(256)]


def _init_universal_bijective_luts(max_cp: int = 0x2FFF) -> Dict[str, Any]:
    cnt_1b = 0
    cnt_2b = 0
    cnt_3b = 0
    excluded: List[Dict[str, Any]] = []

    for cp in range(0x0000, int(max_cp) + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        lo = ch.lower()
        if lo == ch:
            continue
        b_up = ch.encode("utf-8")
        b_lo = lo.encode("utf-8")
        # Strict 1:1 codepoint AND 1:1 UTF-8 byte-length bijection guardrail!
        if len(lo) != 1 or len(b_up) != len(b_lo):
            excluded.append(
                {
                    "codepoint": f"U+{cp:04X}",
                    "char": ch,
                    "lower": lo,
                    "orig_bytes": len(b_up),
                    "lower_bytes": len(b_lo),
                    "name": unicodedata.name(ch, "UNKNOWN"),
                }
            )
            continue
        # Ensure target `lo` is itself a fixed point under length-preserving `.lower()`
        lo2 = lo.lower()
        if lo2 != lo and len(lo2) == 1 and len(lo2.encode("utf-8")) == len(b_up):
            b_lo = lo2.encode("utf-8")

        k = len(b_up)
        if k == 1:
            cnt_1b += 1
            _ORIG_LEAD_TO_FOLD_LEADS_MASK[b_up[0]] |= 1 << b_lo[0]
        elif k == 2:
            if 0xC2 <= b_up[0] <= 0xDF and 0xC2 <= b_lo[0] <= 0xDF:
                i0, i1 = b_up[0] - 0xC0, b_up[1] - 0x80
                j0, j1 = b_lo[0] - 0xC0, b_lo[1] - 0x80
                _LUT2_ACTIVE[i0, i1] = True
                _LUT2_B0[i0, i1] = np.uint8(b_lo[0])
                _LUT2_B1[i0, i1] = np.uint8(b_lo[1])
                _IS_LOWER_2B[j0, j1] = True
                _ORIG_LEAD_TO_FOLD_LEADS_MASK[b_up[0]] |= 1 << b_lo[0]
                cnt_2b += 1
        elif k == 3:
            if 0xE0 <= b_up[0] <= 0xE2 and 0xE0 <= b_lo[0] <= 0xE2:
                i0, i1, i2 = b_up[0] - 0xE0, b_up[1] - 0x80, b_up[2] - 0x80
                j0, j1, j2 = b_lo[0] - 0xE0, b_lo[1] - 0x80, b_lo[2] - 0x80
                _LUT3_ACTIVE[i0, i1, i2] = True
                _LUT3_B0[i0, i1, i2] = np.uint8(b_lo[0])
                _LUT3_B1[i0, i1, i2] = np.uint8(b_lo[1])
                _LUT3_B2[i0, i1, i2] = np.uint8(b_lo[2])
                _IS_LOWER_3B[j0, j1, j2] = True
                _ORIG_LEAD_TO_FOLD_LEADS_MASK[b_up[0]] |= 1 << b_lo[0]
                cnt_3b += 1

    return {
        "range_covered": f"U+0000..U+{max_cp:04X}",
        "pairs_1b_to_1b": cnt_1b,
        "pairs_2b_to_2b": cnt_2b,
        "pairs_3b_to_3b": cnt_3b,
        "total_bijective_pairs": cnt_1b + cnt_2b + cnt_3b,
        "excluded_length_changing_count": len(excluded),
        "excluded_length_changing_examples": excluded,
    }


UNIVERSAL_BIJECTIVE_CASEFOLD_STATS: Dict[str, Any] = _init_universal_bijective_luts(0x2FFF)


def normalize_text_nfc(text: str) -> str:
    """Normalizes Unicode text to canonical `NFC` composition before UTF-8 ingestion."""
    return unicodedata.normalize("NFC", text)


def normalize_utf8_nfc_bytes(raw: bytes | str) -> bytes:
    """
    Normalizes `str` or valid UTF-8 `bytes` to `NFC` UTF-8 bytes.
    If `raw` is arbitrary non-UTF-8 binary data, returns `bytes(raw)` untouched.
    """
    if isinstance(raw, str):
        return unicodedata.normalize("NFC", raw).encode("utf-8")
    b = bytes(raw)
    try:
        s = b.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return b
    s_nfc = unicodedata.normalize("NFC", s)
    return b if s_nfc == s else s_nfc.encode("utf-8")


def utf8_universal_bijective_casefold_tape(raw_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """
    Universal strictly length-preserving (`1:1` byte-index bijection!) UTF-8 case-folding:
      - `1 -> 1` byte: ASCII `'A'..'Z'` -> `'a'..'z'`,
      - `2 -> 2` bytes: All `440` 2-byte uppercase-to-lowercase pairs across Extended Cyrillic
        (Russian, Kazakh `Қ,Ғ,Ұ,Ү,Ә,Ө,І,Ң,Һ`, Ukrainian/Belarusian), European Latin-1 / Latin-Extended
        (`Ä,Ö,Ü,É,È,Ê,Ç,Ñ,Ł,Ś,Ź,Ż,Ğ,Ş,Œ,...`), Greek (`Α..Ω`), and Armenian (`Ա..Ֆ`),
      - `3 -> 3` bytes: All `543` 3-byte length-preserving pairs in `U+0800..U+2FFF` (Extended Latin,
        Extended Greek, Extended Cyrillic, Georgian Mtavruli),
      - Automatically leaves length-changing characters (`ẞ`, `İ`, `K`, `Ω`, `Å`) and `4`-byte Astral
        codepoints untouched so **`out.shape == (len(raw_bytes),)` ALWAYS with ZERO 1-byte drift!**
    """
    arr = np.frombuffer(bytes(raw_bytes), dtype=np.uint8).copy()
    n = int(arr.shape[0])
    if n == 0:
        return arr

    # 1. 1-byte ASCII A..Z (0x41..0x5A -> 0x61..0x7A)
    m1 = (arr >= 0x41) & (arr <= 0x5A)
    if np.any(m1):
        arr[m1] = arr[m1] + np.uint8(0x20)

    # 2. 2-byte UTF-8 (`b0 ∈ [0xC2..0xDF]`, `b1 ∈ [0x80..0xBF]` — disjoint byte sets => `min_diff(idx2) >= 2`!)
    if n >= 2:
        cand2 = (arr[:-1] >= 0xC2) & (arr[:-1] <= 0xDF) & ((arr[1:] & 0xC0) == 0x80)
        if np.any(cand2):
            idx2 = np.flatnonzero(cand2)
            i0 = (arr[idx2] - np.uint8(0xC0)).astype(np.intp)
            i1 = (arr[idx2 + 1] - np.uint8(0x80)).astype(np.intp)
            hit2 = _LUT2_ACTIVE[i0, i1]
            if np.any(hit2):
                h2 = idx2[hit2]
                hi0 = i0[hit2]
                hi1 = i1[hit2]
                arr[h2] = _LUT2_B0[hi0, hi1]
                arr[h2 + 1] = _LUT2_B1[hi0, hi1]

    # 3. 3-byte UTF-8 (`b0 ∈ [0xE0..0xE2]`, `b1, b2 ∈ [0x80..0xBF]` — disjoint byte sets => `min_diff(idx3) >= 3`!)
    if n >= 3:
        cand3 = (
            (arr[:-2] >= 0xE0)
            & (arr[:-2] <= 0xE2)
            & ((arr[1:-1] & 0xC0) == 0x80)
            & ((arr[2:] & 0xC0) == 0x80)
        )
        if np.any(cand3):
            idx3 = np.flatnonzero(cand3)
            j0 = (arr[idx3] - np.uint8(0xE0)).astype(np.intp)
            j1 = (arr[idx3 + 1] - np.uint8(0x80)).astype(np.intp)
            j2 = (arr[idx3 + 2] - np.uint8(0x80)).astype(np.intp)
            hit3 = _LUT3_ACTIVE[j0, j1, j2]
            if np.any(hit3):
                h3 = idx3[hit3]
                hj0 = j0[hit3]
                hj1 = j1[hit3]
                hj2 = j2[hit3]
                arr[h3] = _LUT3_B0[hj0, hj1, hj2]
                arr[h3 + 1] = _LUT3_B1[hj0, hj1, hj2]
                arr[h3 + 2] = _LUT3_B2[hj0, hj1, hj2]

    return arr


def has_bijective_lowercase_letter(raw_bytes: bytes | bytearray | memoryview) -> bool:
    """
    Returns `True` iff `raw_bytes` contains at least one bijectively-cased lowercase letter (`1B`, `2B`, or `3B`),
    preventing caseless scripts (`CJK`, `Arabic`, `Devanagari`, `4B Astral 𝕏`) from falsely triggering lowercase
    folding on adjacent `CamelCase` identifiers.
    """
    arr = np.frombuffer(bytes(raw_bytes), dtype=np.uint8)
    n = int(arr.shape[0])
    if n == 0:
        return False
    if np.any((arr >= 0x61) & (arr <= 0x7A)):
        return True
    if n >= 2:
        c2 = (arr[:-1] >= 0xC2) & (arr[:-1] <= 0xDF) & ((arr[1:] & 0xC0) == 0x80)
        if np.any(c2):
            idx2 = np.flatnonzero(c2)
            if np.any(_IS_LOWER_2B[(arr[idx2] - 0xC0).astype(np.intp), (arr[idx2 + 1] - 0x80).astype(np.intp)]):
                return True
    if n >= 3:
        c3 = (
            (arr[:-2] >= 0xE0)
            & (arr[:-2] <= 0xE2)
            & ((arr[1:-1] & 0xC0) == 0x80)
            & ((arr[2:] & 0xC0) == 0x80)
        )
        if np.any(c3):
            idx3 = np.flatnonzero(c3)
            if np.any(
                _IS_LOWER_3B[
                    (arr[idx3] - 0xE0).astype(np.intp),
                    (arr[idx3 + 1] - 0x80).astype(np.intp),
                    (arr[idx3 + 2] - 0x80).astype(np.intp),
                ]
            ):
                return True
    return False


def harmonize_multilingual_pred_case(ctx_bytes: bytes, pred_bytes: bytes) -> bytes:
    """
    Deterministic `1:1` multilingual UTF-8 case harmony at identifier boundaries (`len(out) == len(pred_bytes)`):
    Folds `pred_bytes` via `utf8_universal_bijective_casefold_tape` iff the active identifier stem (or immediate
    LHS receiver before `.`, `"`, `=`, `(`) has `0` uppercase letters AND `>= 1` cased lowercase letter.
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
    if len(word_b) >= 1:
        folded_w = utf8_universal_bijective_casefold_tape(word_b).tobytes()
        if word_b == folded_w and has_bijective_lowercase_letter(word_b):
            return utf8_universal_bijective_casefold_tape(pred_bytes).tobytes()
        return pred_bytes

    if i >= 2 and ctx_bytes[i] in (0x2E, 0x22, 0x3D, 0x28):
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
        if prev_w.startswith((b"m_", b"\xd0\xbc_")) or prev_w in (b"rec", b"\xd0\xb4\xd0\xbe\xd0\xba"):
            return utf8_universal_bijective_casefold_tape(pred_bytes).tobytes()
    return pred_bytes


# ==============================================================================
# 2. Arabic RTL Proclitic Stemmer & Multilingual Pure-Byte Scope CountSketch
# ==============================================================================

_AR_CLITICS_6B = (
    "وال".encode("utf-8"),  # wa-al-
    "بال".encode("utf-8"),  # bi-al-
    "كال".encode("utf-8"),  # ka-al-
    "فال".encode("utf-8"),  # fa-al-
)
_AR_CLITICS_4B = (
    "ال".encode("utf-8"),   # al-
    "لل".encode("utf-8"),   # li-al-
    "وب".encode("utf-8"),   # wa-bi-
    "ول".encode("utf-8"),   # wa-li-
)
_AR_CLITICS_2B = (
    "ب".encode("utf-8"),    # bi-
    "ل".encode("utf-8"),    # li-
)


def strip_arabic_clitic_prefix_bytes(word_bytes: bytes) -> bytes:
    """
    Strips common attached Arabic RTL proclitics (`والـ`, `بالـ`, `كالـ`, `فالـ`, `الـ`, `للـ`, `بـ`, `لـ`)
    from an Arabic UTF-8 token (`0xD8..0xDB` lead bytes) while preserving at least a 3-letter (`6`-byte) root!
    """
    if len(word_bytes) < 10 or not (0xD8 <= word_bytes[0] <= 0xDB):
        return word_bytes
    for p6 in _AR_CLITICS_6B:
        if len(word_bytes) >= 12 and word_bytes.startswith(p6):
            return word_bytes[6:]
    for p4 in _AR_CLITICS_4B:
        if len(word_bytes) >= 10 and word_bytes.startswith(p4):
            return word_bytes[4:]
    for p2 in _AR_CLITICS_2B:
        if len(word_bytes) >= 10 and word_bytes.startswith(p2):
            return word_bytes[2:]
    return word_bytes


def compute_multilingual_scope_sketch_np(
    raw_bytes: bytes | np.ndarray,
    dim: int = 512,
    max_bytes: int = 1600,
) -> np.ndarray:
    """
    Multilingual pure-byte (`|V| = 256`, `0` BPE table!) scope CountSketch over the universally case-folded
    UTF-8 byte tape across all 5 UTF-8 byte classes (`1B / 2B / 3B / 4B`):
      - Word stems + 8-byte morphological prefixes (Kazakh, Russian, German, French, Turkish, English/Mojo),
      - Arabic RTL proclitic-stripped root stems (`الفاتورة` <-> `فاتورة`, `بالدفتر` <-> `دفتر`),
      - Codepoint-aligned `6 / 9 / 12`-byte (`2 / 3 / 4`-char) shingles for spaceless `3`-byte CJK & Devanagari,
      - Codepoint-aligned `4`-byte Astral tokens (`𝕏`, `𝔽`, `𝕌`, `📦`, `🧾`) + numeric codes.
    """
    if isinstance(raw_bytes, np.ndarray):
        b_raw = raw_bytes.astype(np.uint8, copy=False).tobytes()
    else:
        b_raw = bytes(raw_bytes)
    if len(b_raw) > max_bytes:
        b_raw = b_raw[-max_bytes:]
    canon = utf8_universal_bijective_casefold_tape(b_raw)
    m = int(canon.shape[0])
    vec = np.zeros((dim,), dtype=np.float32)
    if m < 3:
        return vec

    is_word_b = ((canon >= 0x30) & (canon <= 0x39)) | ((canon >= 0x61) & (canon <= 0x7A)) | (canon >= 0x80)
    padded = np.empty((m + 2,), dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = is_word_b
    padded[-1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
    b_bytes = canon.tobytes()

    def _add_crc(span: bytes, weight: float, bit_shift: int = 17) -> None:
        h = zlib.crc32(span) & 0xFFFFFFFF
        vec[h % dim] += weight if ((h >> bit_shift) & 1) == 0 else -weight

    for s_i, e_i in zip(starts.tolist(), ends.tolist()):
        lw = e_i - s_i
        if lw >= 4:
            wb = b_bytes[s_i:e_i]
            _add_crc(wb, 1.75, 17)
            if lw > 8:
                _add_crc(wb[:8], 1.10, 19)
            # Extract trailing/embedded ASCII numeric IDs (`85`, `6`-digit codes, `10`-digit IDs) inside spaceless CJK/RTL runs!
            d_pos = 0
            while d_pos < lw:
                if 0x30 <= wb[d_pos] <= 0x39:
                    d_end = d_pos + 1
                    while d_end < lw and (0x30 <= wb[d_end] <= 0x39):
                        d_end += 1
                    if d_end - d_pos >= 3 and (d_end - d_pos) < lw:
                        _add_crc(wb[d_pos:d_end], 1.85, 15)
                    d_pos = d_end
                else:
                    d_pos += 1

            # Arabic RTL attached proclitic + triliteral/quadriliteral stem invariant (`الـ / بالـ / للـ / والـ / بـ / لـ`)
            if 0xD8 <= wb[0] <= 0xDB:
                ar_stem = strip_arabic_clitic_prefix_bytes(wb)
                if ar_stem != wb:
                    _add_crc(ar_stem, 1.65, 17)
                    if len(ar_stem) > 8:
                        _add_crc(ar_stem[:8], 1.10, 19)
                if len(ar_stem) > 6:
                    _add_crc(ar_stem[:6], 0.85, 13)

    # Codepoint-aligned 3-byte (`0xE0..0xEF`, CJK / Japanese / Devanagari) 2/3/4-char compound shingles
    lead3_idx = np.flatnonzero((canon >= 0xE0) & (canon <= 0xEF))
    for p3 in lead3_idx.tolist():
        if p3 + 6 <= m and is_word_b[p3 + 5]:
            _add_crc(b_bytes[p3 : p3 + 6], 0.95, 13)
        if p3 + 9 <= m and is_word_b[p3 + 8]:
            _add_crc(b_bytes[p3 : p3 + 9], 1.35, 16)
        if p3 + 12 <= m and is_word_b[p3 + 11]:
            _add_crc(b_bytes[p3 : p3 + 12], 1.45, 18)

    # Codepoint-aligned 4-byte Astral (`0xF0..0xF4`, math symbols `𝕏,𝔽,𝕌` & logistics tags `📦,🧾`)
    lead4_idx = np.flatnonzero((canon >= 0xF0) & (canon <= 0xF4))
    for p4 in lead4_idx.tolist():
        if p4 + 4 <= m:
            _add_crc(b_bytes[p4 : p4 + 4], 1.50, 14)

    # Vectorized 6-byte interior shingles across all scripts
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


# ==============================================================================
# 3. `MultilingualAlphabetPrefixTokenTrie` & `MultilingualStateGuidedAlphabetROSA`
# ==============================================================================

class MultilingualAlphabetPrefixTokenTrie(AlphabetPrefixTokenTrie):
    """
    Universal multilingual `O(M)` byte-prefix to subword-token bridge (`|V| = 256` -> `V_subword`):
      - Builds both exact-case `_exact_children` and universal bijective case-folded `_fold_children`
        (`utf8_universal_bijective_casefold_tape`),
      - Uses `_ORIG_LEAD_TO_FOLD_LEADS_MASK` for exact `BranchMask ∩ TrieChildren` intersection across
        all `1B / 2B / 3B / 4B` UTF-8 scripts (`ASCII`, `Russian`, `Kazakh`, `German`, `French`, `Turkish`,
        `Greek`, `Arabic`, `CJK`, `Devanagari`, `Astral`).
    """

    def __init__(self, vocab_token_bytes: Sequence[bytes]) -> None:
        self._exact_children: List[Dict[int, int]] = [{}]
        self._exact_tok: List[int] = [-1]
        self._exact_len: List[int] = [0]

        self._fold_children: List[Dict[int, int]] = [{}]
        self._fold_tok: List[int] = [-1]
        self._fold_len: List[int] = [0]

        non_empty = [(tid, bytes(rb)) for tid, rb in enumerate(vocab_token_bytes) if rb]
        all_concat = b"".join(rb for _, rb in non_empty)
        all_folded = utf8_universal_bijective_casefold_tape(all_concat).tobytes()

        off = 0
        for tid, raw_b in non_empty:
            m_b = len(raw_b)
            fold_b = all_folded[off : off + m_b]
            off += m_b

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
        b_seq = pred_bytes.tobytes() if isinstance(pred_bytes, np.ndarray) else bytes(pred_bytes)
        if not b_seq:
            return -1, 0

        best_tid = -1
        best_len = 0
        best_node = 0
        cur = 0
        for i, bv in enumerate(b_seq):
            nxt = self._exact_children[cur].get(bv)
            if nxt is None:
                break
            cur = nxt
            if self._exact_tok[cur] >= 0:
                best_tid = self._exact_tok[cur]
                best_len = i + 1
                best_node = cur

        if best_tid >= 0:
            if end_branch_mask != 0 and best_len == len(b_seq):
                ch_map = self._exact_children[best_node]
                if ch_map:
                    for ch_b in ch_map:
                        if end_branch_mask & _ORIG_LEAD_TO_FOLD_LEADS_MASK[ch_b]:
                            return -1, 0
            return best_tid, best_len

        fold_seq = utf8_universal_bijective_casefold_tape(b_seq)
        best_f_tid = -1
        best_f_len = 0
        cur_f = 0
        for i, bv_f in enumerate(fold_seq.tolist()):
            nxt_f = self._fold_children[cur_f].get(bv_f)
            if nxt_f is None:
                break
            cur_f = nxt_f
            if self._fold_tok[cur_f] >= 0:
                best_f_tid = self._fold_tok[cur_f]
                best_f_len = i + 1
        return best_f_tid, best_f_len


class MultilingualStateGuidedAlphabetROSA(StateGuidedAlphabetROSA):
    """
    Universal Multilingual Alphabet-Level (`|V| = 256` UTF-8 bytes) State-Guided Multi-Endpos Suffix Automaton (`Stand 6.5d`):
      - Extends `StateGuidedAlphabetROSA` with `utf8_universal_bijective_casefold_tape` (`1:1` byte index bijection
        across `1B / 2B / 3B / 4B` UTF-8), optional `NFC` normalization at ingestion, `compute_multilingual_scope_sketch_np`,
        and RFC-3629 complete codepoint backtracking (`utf8_tail_state`) on `2B / 3B / 4B` intra-codepoint branches.
    """

    def __init__(
        self,
        state_projector: Optional[NeuralStateSignatureProjector] = None,
        prefix_trie: Optional[AlphabetPrefixTokenTrie] = None,
        max_scopes_per_node: int = 64,
        min_match_bytes: int = 3,
        lookahead_bytes: int = 36,
        sketch_dim: int = 512,
        state_weight: float = 0.65,
        lex_weight: float = 0.35,
        scope_align_threshold: float = 0.16,
        normalize_nfc: bool = True,
    ) -> None:
        super().__init__(
            state_projector=state_projector,
            prefix_trie=prefix_trie,
            max_scopes_per_node=max_scopes_per_node,
            min_match_bytes=min_match_bytes,
            lookahead_bytes=lookahead_bytes,
            sketch_dim=sketch_dim,
            state_weight=state_weight,
            lex_weight=lex_weight,
            scope_align_threshold=scope_align_threshold,
        )
        self.normalize_nfc = bool(normalize_nfc)

    def _abtt_lex_coeff(self) -> float:
        n_sc = len(self._scope_lex_raw)
        if n_sc <= 2:
            return 0.0
        return 0.92 * min(1.0, float(n_sc - 2) / 6.0)

    def _refresh_centered_sketches(self) -> None:
        if not self._scope_lex_raw:
            return
        alpha_c = self._abtt_lex_coeff()
        if alpha_c <= 1e-6:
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
            c_v = raw_v - alpha_c * proj_coeff * self._lex_mean
            nrm = float(np.linalg.norm(c_v))
            self._scope_lex_centered[sc_id] = (c_v / nrm).astype(np.float32) if nrm > 1e-8 else raw_v

    def ingest_scope_bytes(
        self,
        scope_id: int,
        module_name: str,
        raw_bytes: bytes | str,
        wkv_state_end: Optional[np.ndarray] = None,
    ) -> None:
        """Ingests a multilingual module's UTF-8 text/bytes (`|V| = 256`) + optional `16 MiB` `WKV-7` `48:64` slow-state."""
        if self.normalize_nfc:
            b_data = normalize_utf8_nfc_bytes(raw_bytes)
            mod_nm = normalize_text_nfc(str(module_name))
        else:
            b_data = raw_bytes.encode("utf-8") if isinstance(raw_bytes, str) else bytes(raw_bytes)
            mod_nm = str(module_name)
        if not b_data:
            return
        if b_data.endswith((b"\n", b"\r")):
            b_data = b_data.rstrip(b"\r\n") + b"\n"

        canon_arr = utf8_universal_bijective_casefold_tape(b_data)
        assert canon_arr.shape[0] == len(b_data), "CRITICAL BIJECTION VIOLATION in utf8_universal_bijective_casefold_tape!"

        if wkv_state_end is not None:
            raw_slow = extract_slow_wkv_flat_np(wkv_state_end)
            self._ensure_projector_dim(int(raw_slow.size))
            self._scope_state_raw[int(scope_id)] = raw_slow
            self._scope_sigs[int(scope_id)] = self.projector.project(raw_slow)
        self._scopes_meta[int(scope_id)] = mod_nm

        hdr_b = mod_nm.encode("utf-8") + b" "
        sk_body = compute_multilingual_scope_sketch_np(b_data, dim=self.sketch_dim, max_bytes=len(b_data))
        sk_hdr = compute_multilingual_scope_sketch_np(hdr_b, dim=self.sketch_dim, max_bytes=len(hdr_b))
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
        Universal Multilingual `|V| = 256` State-Guided Multi-Endpos Query (`Stand 6.5d`):
          - Walks universally case-folded `canon_tail` (`1B / 2B / 3B / 4B` UTF-8),
          - Disambiguates competing scopes via `16 MiB` `WKV-7` `48:64` slow-state Gram-SVD signature +
            multilingual `ABTT`-centered CountSketch (Arabic clitics + CJK compounds + extended Latin/Cyrillic),
          - Enforces `256`-bit `scope_next_mask` intra-module branching guard + RFC-3629 complete multi-byte
            codepoint rollback (`utf8_tail_state`) so CJK (`0xE4..0xE9`) and 4-byte Astral (`0xF0 0x9D`) branches
            NEVER emit truncated UTF-8 byte fragments (`100%` valid RFC-3629 UTF-8!).
        """
        if self.normalize_nfc and isinstance(context_bytes, str):
            b_ctx = normalize_text_nfc(context_bytes).encode("utf-8")
        else:
            b_ctx = context_bytes.encode("utf-8") if isinstance(context_bytes, str) else bytes(context_bytes)
        if not b_ctx or len(self._nodes) <= 1:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, 0, -1, 0, 0.0, 0.0, 0, 0)

        tail_b = b_ctx[-max_window_bytes:] if len(b_ctx) > max_window_bytes else b_ctx
        if tail_b[-1] == 0x3B:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, 0, -1, 0, 0.0, 0.0, 0, 0)

        canon_tail = utf8_universal_bijective_casefold_tape(tail_b)
        v, l_cur = self._walk_bytes(canon_tail)
        if v <= 0 or l_cur < self.min_match_bytes:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, l_cur, -1, 0, 0.0, 0.0, 0, 0)

        u = v
        eff_len = min(l_cur, self._nodes[u].length)
        tape_len = len(self._orig_tape)
        cand_map: Dict[int, int] = {}
        while u > 0 and self._nodes[u].length >= self.min_match_bytes:
            nd_u = self._nodes[u]
            for sc_id, end_pos in nd_u.scope_last_pos.items():
                sc_lim = self._scope_end_pos.get(sc_id, tape_len)
                if end_pos + 1 < sc_lim and nd_u.scope_next_mask.get(sc_id, 0) != 0 and sc_id not in cand_map:
                    cand_map[sc_id] = end_pos
            if cand_map:
                eff_len = min(l_cur, nd_u.length)
                break
            u = nd_u.link

        if not cand_map:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, l_cur, -1, 0, 0.0, 0.0, 0, 0)

        matched_slice = tail_b[-eff_len:]
        _, n_nonws = count_utf8_codepoints_and_nonws(matched_slice)
        min_nonws_req = 2 if self.min_match_bytes >= 3 else 1
        if n_nonws < min_nonws_req:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, eff_len, -1, len(cand_map), 0.0, 0.0, 0, 0)

        # 1. Live `16 MiB` neural state signature (`48:64` slow channels)
        q_sig: Optional[np.ndarray] = live_state_sig
        if q_sig is None and live_wkv_state is not None:
            q_flat = extract_slow_wkv_flat_np(live_wkv_state)
            if q_flat.size == self.projector.input_dim:
                q_sig = self._project_state_with_subspace_gate(q_flat)
        has_sig = q_sig is not None and float(np.linalg.norm(q_sig)) > 1e-7

        # 2. Multilingual pure-byte (`|V| = 256`) scope CountSketch
        has_lex = allow_lexical_sketch and self.lex_weight > 1e-6 and len(b_ctx) >= 4
        if has_lex:
            if prompt_anchor_bytes is not None:
                if self.normalize_nfc and isinstance(prompt_anchor_bytes, str):
                    anc_b = normalize_text_nfc(prompt_anchor_bytes).encode("utf-8")
                else:
                    anc_b = prompt_anchor_bytes.encode("utf-8") if isinstance(prompt_anchor_bytes, str) else bytes(prompt_anchor_bytes)
            else:
                anc_b = b_ctx[:480]
            if anc_b == self._cached_anchor_bytes and self._cached_anchor_sketch is not None:
                q_raw_p = self._cached_anchor_sketch
            else:
                q_raw_p = compute_multilingual_scope_sketch_np(anc_b, dim=self.sketch_dim, max_bytes=640)
                self._cached_anchor_bytes = anc_b
                self._cached_anchor_sketch = q_raw_p
            if len(b_ctx) > len(anc_b):
                q_raw_t = compute_multilingual_scope_sketch_np(tail_b, dim=self.sketch_dim, max_bytes=160)
                q_lex_raw = 0.82 * q_raw_p + 0.22 * q_raw_t
                q_lex_raw = q_lex_raw / max(float(np.linalg.norm(q_lex_raw)), 1e-8)
            else:
                q_lex_raw = q_raw_p
            q_proj = max(0.0, float(np.dot(q_lex_raw, self._lex_mean)))
            q_lex_c = q_lex_raw - self._abtt_lex_coeff() * q_proj * self._lex_mean
            qn = float(np.linalg.norm(q_lex_c))
            q_lex: Optional[np.ndarray] = (q_lex_c / qn).astype(np.float32) if qn > 1e-8 else q_lex_raw
        else:
            q_lex = None

        best_sc = -1
        best_score = -1e9
        second_score = -1e9
        best_state_cos = 0.0
        best_lex_cos = 0.0

        for sc_id, end_pos in cand_map.items():
            st_cos = float(np.dot(q_sig, self._scope_sigs[sc_id])) if (has_sig and sc_id in self._scope_sigs) else 0.0
            lx_cos = float(np.dot(q_lex, self._scope_lex_centered[sc_id])) if (q_lex is not None and sc_id in self._scope_lex_centered) else 0.0
            if has_sig and q_lex is not None:
                w_den = max(self.state_weight + self.lex_weight, 1e-6)
                tot_sc = (self.state_weight * st_cos + self.lex_weight * lx_cos) / w_den
            elif has_sig:
                tot_sc = st_cos
            elif q_lex is not None:
                tot_sc = lx_cos
            else:
                tot_sc = 1e-6 * float(end_pos)

            if tot_sc > best_score:
                second_score = best_score
                best_score = tot_sc
                best_sc = sc_id
                best_state_cos = st_cos
                best_lex_cos = lx_cos
            elif tot_sc > second_score:
                second_score = tot_sc

        max_align = max(best_state_cos, best_lex_cos, best_score)
        if (q_sig is not None or q_lex is not None) and max_align < self.scope_align_threshold:
            return AlphabetRosaQueryResult(b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, 0, 0)

        # 3. Intra-Module Branching & Statement-Slot Entropy Check (`256`-bit `POPCNT`)
        nl_idx = tail_b.rfind(b"\n")
        line_tail = tail_b[nl_idx + 1 :] if nl_idx >= 0 else tail_b
        open_parens = line_tail.count(b"(") - line_tail.count(b")")
        u_line = 0
        if nl_idx >= 0 and len(line_tail) >= self.min_match_bytes:
            u_line, _ = self._walk_bytes(utf8_universal_bijective_casefold_tape(line_tail))
            while u_line > 0 and self._nodes[u_line].length >= self.min_match_bytes and best_sc not in self._nodes[u_line].scope_next_mask:
                u_line = self._nodes[u_line].link

        u_walk = u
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

        # Complete RFC-3629 multi-byte UTF-8 rollback (`1..3` trailing bytes) if lookahead stopped mid-codepoint
        # (e.g. shared `0xE4..0xE9` / `[0xE5, 0xBA]` CJK prefixes or shared `[0xF0, 0x9D]` 4-byte Astral prefixes `𝕏` vs `𝔽`!)
        dangling_char_branches = 1
        ctx_need, _, _ = utf8_tail_state(tail_b)
        if ctx_need == 0 and len(pred_buf) >= 1:
            need_c, act_lead, _ = utf8_tail_state(pred_buf)
            if need_c > 0 and act_lead >= 0xC2:
                exp_c = utf8_expected_continuation_bytes(act_lead)
                pop_n = min(len(pred_buf), max(1, (exp_c + 1) - need_c))
                for _ in range(pop_n):
                    pred_buf.pop()
                dangling_char_branches = max(2, end_branch_mask.bit_count())
                end_branch_mask = (1 << int(act_lead)) | end_branch_mask

        if not pred_buf:
            return AlphabetRosaQueryResult(
                b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, dangling_char_branches, end_branch_mask
            )

        pred_b = harmonize_multilingual_pred_case(b_ctx, bytes(pred_buf)) if harmonize_case else bytes(pred_buf)
        if ctx_need == 0 and not is_valid_utf8_bytes(pred_b):
            # Defensive RFC-3629 guarantee: trim right to last valid UTF-8 boundary
            while pred_b and not is_valid_utf8_bytes(pred_b):
                pred_b = pred_b[:-1]
            if not pred_b:
                return AlphabetRosaQueryResult(
                    b"", -1, -1, 0, eff_len, best_sc, len(cand_map), round(best_state_cos, 4), 0.0, 2, end_branch_mask
                )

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
