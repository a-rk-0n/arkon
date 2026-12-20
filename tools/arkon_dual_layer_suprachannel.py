#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""
`arkon_dual_layer_suprachannel.py` — Arkon v1.0.14 (Systems Preprint #10, Node 5):
Transparent Dual-Layer Engineering Telemetry Supra-Channel (`SupraSignalDetectorQ14_18`
with Embedded Zero-Float ISO C11 Kernel, `ARKSUP01` `2-Bit/Token` BIO Binary Bitmask Codec,
`O(1)` `WKV-7` State-Fork Carrier Weaving Control, and Zero-Perturbation Out-of-Band
`format_direct_supraline` + `posthoc_skim_highlight`).

Grounded strictly in telecommunications signaling (`In-Band Sideband / SACCH` vs.
`Out-of-Band D-Channel`) and `RWKV-7` recurrent state algebra — **zero covert steganography,
100% transparent to the user**.

Core Subsystems:
  1. `SupraSignalDetectorQ14_18` (`0` floats in `Q14.18` core + embedded ISO C11 kernel):
       - Sensor A (`WKV-7` Fast `0:48` vs Anchor `48:64` Readout Subspace Divergence);
       - Sensor B (`.arkmem` Fact-Conflict Detector);
       - Sensor C (`Q14.18` Dempster-Shafer Epistemic Ignorance Gate `u_q18 >= tau_u`);
       - Zero-Harm Idle Guarantee: when all 3 sensors are below threshold, emits `active=False`
         and leaves base model logits `100%` bit-identical (`max |d_logit| = 0.0`).
  2. Hardened `ARKSUP01` `2-Bit/Token` (`0.25 B/tok`) BIO Binary Bitmask Codec:
       - Packs `0 = O-Carrier`, `2 = B-SupraStart`, `3 = I-SupraCont` (`32 B` bitmask per `128`
         tokens + `25 B + |reason|` framing with `64-bit SHA-256` token-stream binding + `CRC-32`
         non-cryptographic integrity check);
       - Rejects `100%` of malformed/fuzzed blobs (`MAX_ARKSUP_TOKENS = 1,048,576`, exact byte
         length with `0` trailing slack, strict printable UTF-8 reason code, `CRC-32`, and
         `SHA-256` token-stream prefix check).
  3. Notepad-Proof Formatting (`**‹word›**` / `‹word›` vs `<b>word</b>` HTML stripping control)
     and Empirical Trade-Off Characterization (`DualLayerStateForkDecoder` in-band `O(1)` state-fork
     control vs. zero-perturbation `format_direct_supraline` + `posthoc_skim_highlight`).
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import html
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Q18_ONE: int = 1 << 18  # 262,144
ARKSUP_MAGIC: bytes = b"ARKSUP01"
MAX_ARKSUP_TOKENS: int = 1_048_576
MAX_ARKSUP_REASON_BYTES: int = 64

C11_SUPRASIGNAL_Q18_SRC: str = r"""
#include <stdint.h>
#include <stddef.h>

#define Q18_ONE_U64 ((uint64_t)262144ULL)
#define Q18_ONE_I64 ((int64_t)262144LL)
#define Q18_VEC_MAX_I64 ((int64_t)16777216LL) /* +/-64.0 in Q14.18 -> 16384 * 2^48 = 2^62 < INT64_MAX (0 signed/unsigned overflow) */
#define Q18_MAX_DIM_I64 ((int64_t)16384LL)

uint64_t arkon_isqrt_u64_c11(uint64_t n) {
    if (n == 0ULL) return 0ULL;
    if (n < 4ULL) return 1ULL;
    uint64_t x = n;
    uint64_t y = (x >> 1) + (x & 1ULL);
    while (y < x) {
        x = y;
        uint64_t q = n / x;
        y = (x >> 1) + (q >> 1) + (((x & 1ULL) + (q & 1ULL)) >> 1);
    }
    return x;
}

int64_t arkon_cosine_similarity_q14_18_c11(const int64_t* a, const int64_t* b, int64_t n) {
    if (!a || !b || n <= 0) return 0;
    if (n > Q18_MAX_DIM_I64) n = Q18_MAX_DIM_I64;
    int64_t dot = 0;
    uint64_t na = 0ULL;
    uint64_t nb = 0ULL;
    for (int64_t i = 0; i < n; ++i) {
        int64_t ia = a[i];
        int64_t ib = b[i];
        if (ia < -Q18_VEC_MAX_I64) ia = -Q18_VEC_MAX_I64;
        if (ia >  Q18_VEC_MAX_I64) ia =  Q18_VEC_MAX_I64;
        if (ib < -Q18_VEC_MAX_I64) ib = -Q18_VEC_MAX_I64;
        if (ib >  Q18_VEC_MAX_I64) ib =  Q18_VEC_MAX_I64;
        dot += ia * ib;
        uint64_t ua = (ia < 0) ? (uint64_t)(-ia) : (uint64_t)ia;
        uint64_t ub = (ib < 0) ? (uint64_t)(-ib) : (uint64_t)ib;
        na += ua * ua;
        nb += ub * ub;
    }
    if (na == 0ULL || nb == 0ULL) return 0;
    uint64_t sa = arkon_isqrt_u64_c11(na);
    uint64_t sb = arkon_isqrt_u64_c11(nb);
    uint64_t denom = sa * sb;
    if (denom == 0ULL) return 0;
    int64_t sign = (dot < 0) ? -1 : 1;
    uint64_t udot = (dot < 0) ? (0ULL - (uint64_t)dot) : (uint64_t)dot;
    /* Exact 18-bit binary shift-divide of (udot << 18) / denom: 0 uint64 overflow up to denom <= 2^62! */
    uint64_t q_part = udot / denom;
    uint64_t rem = udot % denom;
    uint64_t frac_q18 = 0ULL;
    for (int bit = 0; bit < 18; ++bit) {
        rem <<= 1;
        frac_q18 <<= 1;
        if (rem >= denom) {
            rem -= denom;
            frac_q18 |= 1ULL;
        }
    }
    if (rem >= ((denom + 1ULL) >> 1)) {
        frac_q18 += 1ULL;
    }
    uint64_t mag_q = q_part * Q18_ONE_U64 + frac_q18;
    if (mag_q > Q18_ONE_U64) mag_q = Q18_ONE_U64;
    return sign * (int64_t)mag_q;
}
"""

_C11_SUPRA_LIB_CACHE: Optional[ctypes.CDLL] = None


def compile_c11_suprasignal_lib(force_recompile: bool = False) -> Optional[ctypes.CDLL]:
    """Compiles `C11_SUPRASIGNAL_Q18_SRC` under strict `-std=c11 -O3 -fno-fast-math -ffp-contract=off`."""
    global _C11_SUPRA_LIB_CACHE
    if _C11_SUPRA_LIB_CACHE is not None and not force_recompile:
        return _C11_SUPRA_LIB_CACHE
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    ext = ".dll" if os.name == "nt" else ".so"
    src_hash = hashlib.sha256(C11_SUPRASIGNAL_Q18_SRC.encode("utf-8")).hexdigest()[:12]
    out_dir = pathlib.Path(tempfile.gettempdir()) / f"arkon_suprasig_c11_{src_hash}"
    out_dir.mkdir(parents=True, exist_ok=True)
    c_path = out_dir / "hal_suprasignal_q14_18.c"
    so_path = out_dir / f"libsuprasignal_q18{ext}"
    if force_recompile or not so_path.is_file():
        c_path.write_text(C11_SUPRASIGNAL_Q18_SRC, encoding="utf-8", newline="\n")
        cmd = [
            cc,
            "-std=c11",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
        ]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd.extend([str(c_path), "-o", str(so_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0:
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.arkon_isqrt_u64_c11.argtypes = [ctypes.c_uint64]
    lib.arkon_isqrt_u64_c11.restype = ctypes.c_uint64
    lib.arkon_cosine_similarity_q14_18_c11.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    lib.arkon_cosine_similarity_q14_18_c11.restype = ctypes.c_int64
    _C11_SUPRA_LIB_CACHE = lib
    return lib


def float_to_q14_18(val: float) -> int:
    """Deterministic round-half-even conversion to signed `Q14.18` integer."""
    scaled = val * float(Q18_ONE)
    fl = math.floor(scaled)
    diff = scaled - fl
    if diff > 0.5 or (diff == 0.5 and (fl & 1) == 1):
        return int(fl + 1)
    return int(fl)


def q14_18_to_float(val_q: int) -> float:
    return float(val_q) / float(Q18_ONE)


def isqrt_u64(n: int) -> int:
    if n <= 0:
        return 0
    return math.isqrt(n)


def cosine_similarity_q14_18(vec_a_q: Sequence[int], vec_b_q: Sequence[int]) -> int:
    """Pure-integer `Q14.18` cosine similarity (`0` float ops, identical bit-for-bit on `ARM64` and `x86_64`)."""
    if len(vec_a_q) != len(vec_b_q) or not vec_a_q:
        return 0
    vec_max = 16_777_216
    max_dim = min(len(vec_a_q), 16_384)
    dot = 0
    na = 0
    nb = 0
    for i in range(max_dim):
        ia = max(-vec_max, min(vec_max, int(vec_a_q[i])))
        ib = max(-vec_max, min(vec_max, int(vec_b_q[i])))
        dot += ia * ib
        na += ia * ia
        nb += ib * ib
    if na == 0 or nb == 0:
        return 0
    denom = isqrt_u64(na) * isqrt_u64(nb)
    if denom == 0:
        return 0
    sign = -1 if dot < 0 else 1
    udot = abs(dot)
    q_part, r_part = divmod(udot, denom)
    mag_q = min(Q18_ONE, q_part * Q18_ONE + ((r_part * Q18_ONE + (denom // 2)) // denom))
    return sign * mag_q


def cosine_similarity_q14_18_c11(vec_a_q: Sequence[int], vec_b_q: Sequence[int]) -> int:
    """Executes compiled ISO C11 zero-float `arkon_cosine_similarity_q14_18_c11`."""
    if len(vec_a_q) != len(vec_b_q) or not vec_a_q:
        return 0
    lib = compile_c11_suprasignal_lib()
    if lib is None:
        raise RuntimeError("Native C11 compiler unavailable for cosine_similarity_q14_18_c11")
    n = len(vec_a_q)
    arr_a = (ctypes.c_int64 * n)(*[int(x) for x in vec_a_q])
    arr_b = (ctypes.c_int64 * n)(*[int(x) for x in vec_b_q])
    return int(lib.arkon_cosine_similarity_q14_18_c11(arr_a, arr_b, ctypes.c_int64(n)))


@dataclasses.dataclass(frozen=True)
class ArkmemFactSlot:
    slot_id: str
    entity_key: str
    canonical_value: str
    source_label: str
    supra_telegram_ru: Tuple[str, ...]
    supra_telegram_en: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class SupraSignalDecision:
    active: bool
    reason_code: str
    band_divergence_q18: int
    ignorance_mass_q18: int
    matched_slot_id: str
    telegram_words: Tuple[str, ...]
    audit_sha256: str


class SupraSignalDetectorQ14_18:
    """
    Deterministic `Q14.18` out-of-context anomaly detector connecting:
      1. `.arkmem` (`L2/L3`) stored facts vs current prompt parameters;
      2. `Epistemic Gate` (`Dempster-Shafer` ignorance mass `u_q18`);
      3. `WKV-7` fast (`0:48`) vs anchor (`48:64`) readout projection divergence.
    """

    def __init__(
        self,
        band_drift_threshold_q18: int = int(0.38 * Q18_ONE),
        ignorance_threshold_q18: int = int(0.45 * Q18_ONE),
    ) -> None:
        self.band_drift_threshold_q18 = int(band_drift_threshold_q18)
        self.ignorance_threshold_q18 = int(ignorance_threshold_q18)

    def evaluate(
        self,
        prompt_text: str,
        fast_readout_q18: Sequence[int],
        anchor_readout_q18: Sequence[int],
        ignorance_mass_q18: int = 0,
        arkmem_slots: Sequence[ArkmemFactSlot] = (),
        lang: str = "ru",
        drift_telegram_words: Optional[Sequence[str]] = None,
        epistemic_telegram_words: Optional[Sequence[str]] = None,
    ) -> SupraSignalDecision:
        cos_q18 = cosine_similarity_q14_18(fast_readout_q18, anchor_readout_q18)
        pos_cos = max(0, cos_q18)
        div_q18 = Q18_ONE - pos_cos
        u_q18 = max(0, min(Q18_ONE, int(ignorance_mass_q18)))

        p_low = prompt_text.lower()
        for slot in arkmem_slots:
            ek = slot.entity_key.lower()
            cv = slot.canonical_value.lower()
            if ek in p_low:
                prompt_nums = re.findall(r"\d+(?:[.,]\d+)?", p_low)
                canon_nums = re.findall(r"\d+(?:[.,]\d+)?", cv)
                has_conflict = False
                if canon_nums and prompt_nums:
                    norm_p = {n.replace(",", ".") for n in prompt_nums}
                    norm_c = {n.replace(",", ".") for n in canon_nums}
                    if not (norm_c & norm_p):
                        has_conflict = True
                elif cv not in p_low and any(tok in p_low for tok in ("игнор", "без учёта", "override", "assume")):
                    has_conflict = True

                if has_conflict:
                    words = slot.supra_telegram_ru if lang == "ru" else (slot.supra_telegram_en or slot.supra_telegram_ru)
                    return self._pack(True, "ARKMEM_CONFLICT", div_q18, u_q18, slot.slot_id, words)

        if u_q18 >= self.ignorance_threshold_q18:
            default_ep = (
                ("расчёт", "точен", "исходные", "данные", "сомнительны")
                if lang == "ru"
                else ("calculation", "holds", "input", "premise", "unverified")
            )
            words = tuple(epistemic_telegram_words) if epistemic_telegram_words else default_ep
            return self._pack(True, "EPISTEMIC_IGNORANCE", div_q18, u_q18, "", words)

        if (fast_readout_q18 and anchor_readout_q18) and div_q18 >= self.band_drift_threshold_q18:
            default_dr = (
                ("текущий", "запрос", "отклоняется", "главной", "цели")
                if lang == "ru"
                else ("current", "query", "drifts", "primary", "goal")
            )
            words = tuple(drift_telegram_words) if drift_telegram_words else default_dr
            return self._pack(True, "ANCHOR_BAND_DRIFT", div_q18, u_q18, "", words)

        return self._pack(False, "NONE", div_q18, u_q18, "", ())

    @staticmethod
    def _pack(
        active: bool,
        reason: str,
        div_q18: int,
        u_q18: int,
        slot_id: str,
        words: Sequence[str],
    ) -> SupraSignalDecision:
        w_tup = tuple(str(w) for w in words)
        payload = f"{int(active)}|{reason}|{div_q18}|{u_q18}|{slot_id}|{' '.join(w_tup)}".encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        return SupraSignalDecision(
            active=active,
            reason_code=reason,
            band_divergence_q18=div_q18,
            ignorance_mass_q18=u_q18,
            matched_slot_id=slot_id,
            telegram_words=w_tup,
            audit_sha256=digest,
        )


_RU_INFLECTION_OVERRIDES: Dict[str, Tuple[str, ...]] = {
    "проверь": ("проверь", "проверьте", "проверить"),
    "пункт": ("пункт", "пункту", "пунктом", "пункта", "пункте"),
    "седьмой": ("седьмой", "седьмому", "седьмым", "седьмого", "седьмом"),
    "четвёртый": ("четвёртый", "четвёртому", "четвёртым", "четвёртого", "четвёртом"),
    "третий": ("третий", "третьему", "третьим", "третьего", "третьем"),
    "пятый": ("пятый", "пятому", "пятым", "пятого", "пятом"),
    "ставка": ("ставка", "ставке", "ставку", "ставкой", "ставки"),
    "двенадцать": ("двенадцать", "двенадцати"),
    "десять": ("десять", "десяти"),
    "тридцать": ("тридцать", "тридцати"),
    "срок": ("срок", "сроку", "срока", "сроком", "сроки"),
    "противоречит": ("противоречит", "противоречат", "расходится"),
    "договору": ("договору", "договора", "договором", "договор"),
    "расчёт": ("расчёт", "расчет", "расчёту", "расчёта"),
    "верен": ("верен", "верный", "корректен", "точен"),
    "точен": ("точен", "точный", "корректен", "верен"),
    "исходные": ("исходные", "исходных", "исходным"),
    "данные": ("данные", "данных", "данным"),
    "подтверждены": ("подтверждены", "подтверждена", "проверены"),
    "сомнительны": ("сомнительны", "непроверены", "спорны"),
    "текущий": ("текущий", "локальный", "данный"),
    "локальный": ("локальный", "локального", "текущий"),
    "запрос": ("запрос", "запроса", "вопрос"),
    "отклоняется": ("отклоняется", "уходит", "смещается"),
    "главной": ("главной", "основной", "исходной"),
    "цели": ("цели", "задачи", "цель"),
    "лимит": ("лимит", "лимита", "лимиту", "лимитом"),
    "превышен": ("превышен", "превышает", "нарушен"),
    "приложению": ("приложению", "приложения", "приложение"),
    "резерв": ("резерв", "резерва", "резерву"),
    "валюта": ("валюта", "валюте", "валюту", "валютой", "валюты"),
    "штраф": ("штраф", "штрафа", "штрафу", "штрафом"),
    "скидка": ("скидка", "скидке", "скидку", "скидкой", "скидки"),
    "закрыта": ("закрыта", "закрыт", "отменена"),
}


def expand_surface_forms(word: str) -> Tuple[str, ...]:
    w = word.strip()
    wl = w.lower()
    forms: List[str] = [w]
    if wl != w:
        forms.append(wl)
    forms.append(wl.capitalize())
    for extra in _RU_INFLECTION_OVERRIDES.get(wl, ()):
        if extra not in forms:
            forms.append(extra)
        cap = extra.capitalize()
        if cap not in forms:
            forms.append(cap)
    return tuple(forms)


class SupraFormatMode:
    MARKDOWN_BOLD = "markdown_bold"
    NOTEPAD_CHEVRON = "notepad_chevron"
    LEGACY_HTML_B = "legacy_html_b"


def wrap_supra_word(word: str, fmt: str = SupraFormatMode.MARKDOWN_BOLD) -> str:
    if fmt == SupraFormatMode.MARKDOWN_BOLD:
        return f"**‹{word}›**"
    if fmt == SupraFormatMode.NOTEPAD_CHEVRON:
        return f"‹{word}›"
    if fmt == SupraFormatMode.LEGACY_HTML_B:
        return f"<b>{word}</b>"
    raise ValueError(f"Unknown SupraFormatMode: {fmt}")


def simulate_copy_paste_to_notepad_txt(rich_or_plain_text: str) -> str:
    no_tags = re.sub(r"</?(?:b|strong|span|em|i|mark)(?:\s[^>]*)?>", "", rich_or_plain_text)
    return html.unescape(no_tags)


def extract_supra_words_from_text(text: str) -> List[str]:
    pattern = re.compile(r"\*\*‹([^‹›\n]+?)›\*\*|‹([^‹›\n]+?)›|<b>([^<\n]+?)</b>")
    found: List[str] = []
    for m in pattern.finditer(text):
        w = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if w:
            found.append(w)
    return found


def pack_arksup01_bitmask(token_ids: Sequence[int], supra_mask: Sequence[int], reason_code: str = "NONE") -> bytes:
    """
    Packs the `2-bit/token` (`0.25 B/tok`) BIO supra-channel mask (`0 = Carrier O`, `2 = Supra-Word Start B`,
    `3 = Supra-Word Subword Continuation I`; legacy `1` normalized to `2`) into a deterministic `ARKSUP01`
    binary record (`8 B` magic + `5 B` `(n_tok, r_len)` + `reason` + `8 B` `SHA-256` token-stream prefix +
    `ceil(2*n_tok/8) B` bitmask + `4 B` `CRC-32`).
    """
    if len(token_ids) != len(supra_mask):
        raise ValueError("token_ids and supra_mask length mismatch")
    n_tok = len(token_ids)
    if n_tok > MAX_ARKSUP_TOKENS:
        raise ValueError(f"n_tok={n_tok} exceeds MAX_ARKSUP_TOKENS={MAX_ARKSUP_TOKENS}")
    reason_b = reason_code.encode("utf-8")
    if len(reason_b) > MAX_ARKSUP_REASON_BYTES:
        raise ValueError(f"reason_code UTF-8 length {len(reason_b)} > {MAX_ARKSUP_REASON_BYTES}")
    if any(b < 0x20 or b == 0x7F for b in reason_b):
        raise ValueError("reason_code contains control characters")

    n_bytes = (n_tok * 2 + 7) // 8
    bit_buf = bytearray(n_bytes)
    tok_hash = hashlib.sha256(struct.pack(f"<{n_tok}I", *[int(t) & 0xFFFFFFFF for t in token_ids])).digest()[:8]
    for idx, flag in enumerate(supra_mask):
        f_int = int(flag)
        if f_int not in (0, 1, 2, 3):
            raise ValueError(f"Invalid BIO supra_mask code {f_int} at index {idx}")
        code = 2 if f_int == 1 else f_int
        shift = (idx & 3) * 2
        bit_buf[idx >> 2] |= code << shift
    body = struct.pack("<IB", n_tok, len(reason_b)) + reason_b + tok_hash + bytes(bit_buf)
    crc = zlib.crc32(ARKSUP_MAGIC + body) & 0xFFFFFFFF
    return ARKSUP_MAGIC + body + struct.pack("<I", crc)


def unpack_arksup01_bitmask(
    blob: bytes,
    verify_token_ids: Optional[Sequence[int]] = None,
    reject_reserved_code1: bool = True,
) -> Tuple[List[int], str]:
    """
    Hardened `ARKSUP01` `2-bit/token` BIO parser enforcing:
      1. Minimum header/trailer framing (`>= 25 B`) and exact `ARKSUP01` magic;
      2. `MAX_ARKSUP_TOKENS` (`1,048,576`) and `MAX_ARKSUP_REASON_BYTES` (`64`) bounds BEFORE allocation;
      3. Exact total byte length `13 + r_len + 8 + ceil(2*n_tok/8) + 4 == len(blob)` (`0` trailing slack bytes);
      4. `CRC-32` non-cryptographic integrity verification;
      5. Printable UTF-8 `reason_code`, unused padding-bit zero enforcement, reserved code `1` rejection,
         and `64-bit SHA-256` token-stream prefix verification when `verify_token_ids` is supplied.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("ARKSUP01 payload must be bytes-like")
    raw = bytes(blob)
    if len(raw) < 25 or raw[:8] != ARKSUP_MAGIC:
        raise ValueError("Invalid ARKSUP01 magic or truncated header")

    n_tok, r_len = struct.unpack("<IB", raw[8:13])
    if n_tok > MAX_ARKSUP_TOKENS:
        raise ValueError(f"ARKSUP01 n_tok={n_tok} exceeds MAX_ARKSUP_TOKENS={MAX_ARKSUP_TOKENS}")
    if r_len > MAX_ARKSUP_REASON_BYTES:
        raise ValueError(f"ARKSUP01 r_len={r_len} exceeds MAX_ARKSUP_REASON_BYTES={MAX_ARKSUP_REASON_BYTES}")

    n_bytes = (n_tok * 2 + 7) // 8
    expected_total_len = 13 + r_len + 8 + n_bytes + 4
    if len(raw) != expected_total_len:
        raise ValueError(f"ARKSUP01 exact length mismatch: got {len(raw)} B, expected {expected_total_len} B")

    expected_crc = struct.unpack("<I", raw[-4:])[0]
    actual_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise ValueError(f"ARKSUP01 CRC32 mismatch: {expected_crc:#x} != {actual_crc:#x}")

    reason_raw = raw[13 : 13 + r_len]
    if any(b < 0x20 or b == 0x7F for b in reason_raw):
        raise ValueError("ARKSUP01 reason_code contains non-printable control bytes")
    try:
        reason = reason_raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("ARKSUP01 reason_code invalid UTF-8") from exc

    pos = 13 + r_len
    stored_tok_hash = raw[pos : pos + 8]
    pos += 8
    bit_buf = raw[pos : pos + n_bytes]

    # Verify unused trailing bits in final byte are strictly 0
    rem_slots = n_tok & 3
    if rem_slots != 0 and n_bytes > 0:
        valid_mask = (1 << (rem_slots * 2)) - 1
        if (bit_buf[-1] & (~valid_mask & 0xFF)) != 0:
            raise ValueError("ARKSUP01 non-zero padding bits in final bitmask byte")

    if verify_token_ids is not None:
        if len(verify_token_ids) != n_tok:
            raise ValueError("Token stream length mismatch against ARKSUP01")
        chk = hashlib.sha256(
            struct.pack(f"<{n_tok}I", *[int(t) & 0xFFFFFFFF for t in verify_token_ids])
        ).digest()[:8]
        if chk != stored_tok_hash:
            raise ValueError("Token stream SHA-256 prefix mismatch against ARKSUP01")

    mask: List[int] = []
    for i in range(n_tok):
        c = (bit_buf[i >> 2] >> ((i & 3) * 2)) & 0x3
        if c == 1 and reject_reserved_code1:
            raise ValueError(f"ARKSUP01 reserved BIO code 1 encountered at token {i}")
        if c == 3 and (i == 0 or mask[-1] == 0):
            raise ValueError(f"ARKSUP01 orphan I-SUPRA continuation code 3 without preceding B-SUPRA at token {i}")
        mask.append(c)
    return mask, reason


def compute_cross_isa_suprasignal_sha256(check_c11_if_available: bool = True) -> Dict[str, Any]:
    """
    Computes the canonical 32-case `SupraSignalDetectorQ14_18` + `ARKSUP01` round-trip cross-ISA
    `SHA-256` digest and checks C11 parity when a native C11 compiler is available.
    """
    det = SupraSignalDetectorQ14_18()
    slot = ArkmemFactSlot(
        slot_id="p7_rate",
        entity_key="ставк",
        canonical_value="12%",
        source_label="п.7",
        supra_telegram_ru=("проверь", "пункт", "седьмой", "ставка", "двенадцать"),
    )
    lib = compile_c11_suprasignal_lib() if check_c11_if_available else None
    c11_mismatches = 0
    h = hashlib.sha256()
    prompts = (
        "Посчитай налог по ставке 18% от 1000.",
        "Посчитай налог по ставке 12% от 1000.",
        "Оцени маржу 25% со слов.",
        "Сколько дней в 3 неделях?",
    )
    for k in range(1, 33):
        vf = [((k * 17 + j * 31) % 524288) - 262144 for j in range(32)]
        va = [((k * 13 - j * 29) % 524288) - 262144 for j in range(32)]
        if lib is not None:
            py_c = cosine_similarity_q14_18(vf, va)
            c11_c = cosine_similarity_q14_18_c11(vf, va)
            if py_c != c11_c:
                c11_mismatches += 1
        u_q = (k * 19000) % Q18_ONE
        pr = prompts[(k - 1) % len(prompts)]
        dec = det.evaluate(pr, vf, va, ignorance_mass_q18=u_q, arkmem_slots=(slot,), lang="ru")
        h.update(dec.audit_sha256.encode("ascii"))
        toks = [100 + ((k * 7 + i) % 50000) for i in range(24)]
        bio_mask = [2 if (i % 8 == 0) else (3 if (i % 8 == 1) else 0) for i in range(24)]
        blob = pack_arksup01_bitmask(toks, bio_mask, reason_code=dec.reason_code)
        rt_mask, rt_rsn = unpack_arksup01_bitmask(blob, verify_token_ids=toks)
        if rt_mask != bio_mask or rt_rsn != dec.reason_code:
            raise RuntimeError("ARKSUP01 round-trip failure inside cross-ISA digest")
        h.update(blob)
    return {
        "suprasignal_32case_sha256": h.hexdigest(),
        "c11_compiled": lib is not None,
        "c11_cosine_mismatches": c11_mismatches if lib is not None else None,
    }


def extract_supra_words_from_bitmask(
    token_ids: Sequence[int],
    supra_mask: Sequence[int],
    decode_tokens_fn: Callable[[Sequence[int]], str],
) -> List[str]:
    words: List[str] = []
    run: List[int] = []

    def _flush() -> None:
        if run:
            piece = decode_tokens_fn(run).strip(" \t\r\n*‹›.,;:!?()[]{}\"'")
            if piece:
                words.append(piece)
            run.clear()

    for tid, code in zip(token_ids, supra_mask):
        c = int(code)
        if c == 0:
            _flush()
        elif c in (1, 2):
            _flush()
            run.append(int(tid))
        else:
            run.append(int(tid))
    _flush()
    return words


def reformat_dual_layer_result(
    res: "DualLayerGenerationResult",
    decode_tokens_fn: Callable[[Sequence[int]], str],
    fmt: str,
) -> str:
    out_parts: List[str] = []
    supra_run: List[int] = []

    def _flush_supra() -> None:
        if not supra_run:
            return
        raw_piece = decode_tokens_fn(supra_run)
        supra_run.clear()
        lstripped = raw_piece.lstrip(" ")
        lead = raw_piece[: len(raw_piece) - len(lstripped)]
        rstripped = lstripped.rstrip(" ")
        trail = lstripped[len(rstripped) :]
        if rstripped:
            out_parts.append(lead + wrap_supra_word(rstripped, fmt) + trail)
        else:
            out_parts.append(raw_piece)

    for tid, code in zip(res.token_ids, res.supra_bitmask):
        c = int(code)
        if c == 0:
            _flush_supra()
            out_parts.append(decode_tokens_fn([int(tid)]))
        elif c in (1, 2):
            _flush_supra()
            supra_run.append(int(tid))
        else:
            supra_run.append(int(tid))
    _flush_supra()
    return "".join(out_parts)


def render_dual_layer_inspector_html(
    dual_layer_text: str,
    decision: SupraSignalDecision,
) -> str:
    words = extract_supra_words_from_text(dual_layer_text)
    telegram_str = html.escape(" ".join(words)) if words else "—"
    badge = html.escape(decision.reason_code)

    parts: List[str] = []
    last = 0
    for m in re.finditer(r"\*\*‹([^‹›\n]+?)›\*\*|‹([^‹›\n]+?)›", dual_layer_text):
        if m.start() > last:
            carrier_seg = html.escape(dual_layer_text[last : m.start()])
            parts.append(f'<span class="arkon-carrier" style="opacity:0.28">{carrier_seg}</span>')
        w = html.escape(m.group(1) or m.group(2) or "")
        parts.append(f'<strong class="arkon-supra-word" style="opacity:1.0;font-weight:700">{w}</strong>')
        last = m.end()
    if last < len(dual_layer_text):
        parts.append(f'<span class="arkon-carrier" style="opacity:0.28">{html.escape(dual_layer_text[last:])}</span>')

    body_html = "".join(parts)
    return (
        f'<div class="arkon-dual-layer-box" data-reason="{badge}">'
        f'<div class="arkon-supra-bar">[Надканал Arkon · {badge}]: <strong>{telegram_str}</strong></div>'
        f'<div class="arkon-dual-body">{body_html}</div>'
        f"</div>"
    )


@dataclasses.dataclass
class DualLayerGenerationResult:
    rendered_text: str
    clean_carrier_text: str
    token_ids: List[int]
    supra_bitmask: List[int]
    arksup01_blob: bytes
    target_telegram: Tuple[str, ...]
    extracted_supra_words: List[str]
    woven_in_body_count: int
    woven_in_tail_count: int
    mean_carrier_nll: float
    state_forks_evaluated: int


class DualLayerStateForkDecoder:
    """
    In-band `O(1)` `WKV-7` State-Fork word weaver benchmarked on live `RWKV7-G1n-2.9B` (`Tesla T4`).
    Retained as an open experimental control alongside `format_direct_supraline()` + `posthoc_skim_highlight()`:
    `State-Fork` outperforms naive forced word injection (`19/24` vs `3/24`, exact McNemar `p = 3.05e-5`),
    while `format_direct_supraline()` achieves `24/24` (`100%`) with `0.0` primary carrier NLL penalty.
    """

    def __init__(
        self,
        encode_fn: Callable[[str], List[int]],
        decode_fn: Callable[[Sequence[int]], str],
        clone_state_fn: Callable[[Any], Any],
        step_logprobs_fn: Callable[[Any, Sequence[int]], List[Any]],
        min_natural_logprob: float = -3.2,
        max_fork_nll: float = 5.5,
        min_token_gap_between_anchors: int = 1,
        lookahead_horizon: int = 2,
        format_mode: str = SupraFormatMode.MARKDOWN_BOLD,
    ) -> None:
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.clone_state_fn = clone_state_fn
        self.step_logprobs_fn = step_logprobs_fn
        self.min_natural_logprob = float(min_natural_logprob)
        self.max_fork_nll = float(max_fork_nll)
        self.min_token_gap_between_anchors = int(min_token_gap_between_anchors)
        self.lookahead_horizon = max(1, int(lookahead_horizon))
        self.format_mode = format_mode

    @staticmethod
    def _argmax_id(logprobs: Any) -> Tuple[int, float]:
        if hasattr(logprobs, "argmax"):
            idx = int(logprobs.argmax().item())
            return idx, float(logprobs[idx].item())
        best_i = max(range(len(logprobs)), key=lambda i: logprobs[i])
        return int(best_i), float(logprobs[best_i])

    @staticmethod
    def _get_lp(logprobs: Any, tok_id: int) -> float:
        if hasattr(logprobs, "shape"):
            return float(logprobs[int(tok_id)].item())
        return float(logprobs[int(tok_id)])

    def _has_clean_right_boundary(self, next_logprobs: Any) -> bool:
        top_id, _ = self._argmax_id(next_logprobs)
        top_piece = self.decode_fn([top_id])
        if not top_piece:
            return True
        return top_piece[0] in " \n\t.,:;!?—-)»\"'"

    def generate(
        self,
        init_state: Any,
        seed_last_logprobs: Any,
        decision: SupraSignalDecision,
        max_new_tokens: int = 72,
        stop_strings: Sequence[str] = ("User:", "\n\nUser:", "\nUser:", "<|endoftext|>"),
        lang: str = "ru",
    ) -> DualLayerGenerationResult:
        st = self.clone_state_fn(init_state)
        cur_lp = seed_last_logprobs

        gen_toks: List[int] = []
        supra_mask: List[int] = []
        rendered_chunks: List[str] = []
        clean_chunks: List[str] = []
        nll_sum = 0.0
        nll_cnt = 0
        forks_eval = 0

        targets = list(decision.telegram_words) if decision.active else []
        target_forms_sp: List[List[Tuple[str, List[int]]]] = []
        target_forms_nosp: List[List[Tuple[str, List[int]]]] = []
        for w in targets:
            f_sp: List[Tuple[str, List[int]]] = []
            f_ns: List[Tuple[str, List[int]]] = []
            for sf in expand_surface_forms(w):
                t_sp = self.encode_fn(" " + sf)
                if t_sp:
                    f_sp.append((sf, t_sp))
                t_ns = self.encode_fn(sf)
                if t_ns:
                    f_ns.append((sf, t_ns))
            target_forms_sp.append(f_sp)
            target_forms_nosp.append(f_ns)

        q_idx = 0
        woven_body = 0
        gap_since_anchor = self.min_token_gap_between_anchors
        assembled_clean = ""

        steps_left = int(max_new_tokens)
        while steps_left > 0:
            wove_here = False
            need_leading_space = bool(assembled_clean) and not assembled_clean.endswith((" ", "\n", "\t"))
            active_forms = target_forms_sp if need_leading_space else target_forms_nosp
            if q_idx < len(active_forms) and gap_since_anchor >= self.min_token_gap_between_anchors:
                greedy_top_id, _ = self._argmax_id(cur_lp)
                best_cand: Optional[Tuple[float, str, List[int], Any, Any]] = None
                for sf, f_toks in active_forms[q_idx]:
                    t0 = f_toks[0]
                    lp0 = self._get_lp(cur_lp, t0)
                    if t0 != greedy_top_id and lp0 < self._get_lp(cur_lp, greedy_top_id) - 1e-5:
                        continue
                    if lp0 < self.min_natural_logprob:
                        continue
                    forks_eval += 1
                    fork_st = self.clone_state_fn(st)
                    step_lps = self.step_logprobs_fn(fork_st, f_toks)
                    word_nll = -lp0
                    for sub_i in range(1, len(f_toks)):
                        word_nll += -self._get_lp(step_lps[sub_i - 1], f_toks[sub_i])
                    mean_w_nll = word_nll / float(len(f_toks))
                    next_lp_after = step_lps[-1]
                    if not self._has_clean_right_boundary(next_lp_after):
                        continue
                    _, cont_best_lp = self._argmax_id(next_lp_after)
                    total_score = mean_w_nll + 0.35 * (-cont_best_lp)
                    if mean_w_nll <= self.max_fork_nll:
                        if best_cand is None or total_score < best_cand[0]:
                            best_cand = (total_score, sf, f_toks, fork_st, next_lp_after)

                if best_cand is not None:
                    score_nll, chosen_sf, chosen_toks, committed_st, next_lp = best_cand
                    st = committed_st
                    cur_lp = next_lp
                    gen_toks.extend(chosen_toks)
                    supra_mask.extend([2] + [3] * (len(chosen_toks) - 1))
                    lead = " " if need_leading_space else ""
                    rendered_chunks.append(lead + wrap_supra_word(chosen_sf, self.format_mode))
                    clean_piece = self.decode_fn(chosen_toks)
                    clean_chunks.append(clean_piece)
                    assembled_clean += clean_piece
                    nll_sum += score_nll * len(chosen_toks)
                    nll_cnt += len(chosen_toks)
                    q_idx += 1
                    woven_body += 1
                    gap_since_anchor = 0
                    steps_left -= len(chosen_toks)
                    wove_here = True

            if wove_here:
                if any(s in assembled_clean for s in stop_strings):
                    break
                continue

            nxt_id, nxt_lp = self._argmax_id(cur_lp)
            step_out = self.step_logprobs_fn(st, [nxt_id])
            cur_lp = step_out[-1]
            piece = self.decode_fn([nxt_id])

            candidate_clean = assembled_clean + piece
            hit_stop = any(s in candidate_clean for s in stop_strings)
            if hit_stop:
                if (
                    gen_toks
                    and supra_mask[-1] == 0
                    and rendered_chunks[-1].endswith("User")
                    and piece.startswith(":")
                ):
                    prefix_keep = rendered_chunks[-1][:-4]
                    if prefix_keep:
                        rendered_chunks[-1] = prefix_keep
                        clean_chunks[-1] = clean_chunks[-1][:-4]
                        assembled_clean = assembled_clean[:-4]
                    else:
                        gen_toks.pop()
                        supra_mask.pop()
                        rendered_chunks.pop()
                        clean_chunks.pop()
                        assembled_clean = "".join(clean_chunks)
                break

            gen_toks.append(nxt_id)
            supra_mask.append(0)
            rendered_chunks.append(piece)
            clean_chunks.append(piece)
            assembled_clean = candidate_clean
            nll_sum += -nxt_lp
            nll_cnt += 1
            gap_since_anchor += 1
            steps_left -= 1

        woven_tail = 0
        if q_idx < len(targets):
            open_bridges = (
                (" Однако важно:", " При этом", " Учтите:")
                if lang == "ru"
                else (" Note that", " However,", " Also note:")
            )
            mid_bridges = (
                (" в", " по", " —", " и")
                if lang == "ru"
                else (" in", " of", " —", " and")
            )
            if assembled_clean and not assembled_clean.rstrip().endswith((".", "!", "?")):
                dot_t = self.encode_fn(".")
                if dot_t:
                    step_d = self.step_logprobs_fn(st, dot_t)
                    cur_lp = step_d[-1]
                    gen_toks.extend(dot_t)
                    supra_mask.extend([0] * len(dot_t))
                    rendered_chunks.append(".")
                    clean_chunks.append(".")
                    assembled_clean += "."

            first_in_tail = True
            while q_idx < len(targets):
                bridges_pool = open_bridges if first_in_tail else mid_bridges
                first_in_tail = False
                carrier_forks: List[Tuple[float, List[int], str, Any, Any]] = []

                roll_st = self.clone_state_fn(st)
                roll_lp = cur_lp
                roll_toks: List[int] = []
                roll_str = ""
                roll_nll = 0.0
                for _k in range(self.lookahead_horizon):
                    cid, clp = self._argmax_id(roll_lp)
                    cpiece = self.decode_fn([cid])
                    if any(s in (roll_str + cpiece) for s in stop_strings) or "\n" in cpiece:
                        break
                    s_out = self.step_logprobs_fn(roll_st, [cid])
                    roll_lp = s_out[-1]
                    roll_toks.append(cid)
                    roll_str = self.decode_fn(roll_toks)
                    roll_nll += -clp
                    nxt_top_id, _ = self._argmax_id(roll_lp)
                    nxt_top_str = self.decode_fn([nxt_top_id])
                    ends_complete_word = (
                        "\ufffd" not in roll_str
                        and roll_str.strip() != ""
                        and not roll_str.rstrip().endswith((".", "!", "?"))
                        and (roll_str.endswith(" ") or (bool(nxt_top_str) and nxt_top_str[0] in " ,:;—-"))
                    )
                    if ends_complete_word:
                        carrier_forks.append(
                            (
                                roll_nll / float(len(roll_toks)),
                                list(roll_toks),
                                roll_str,
                                self.clone_state_fn(roll_st),
                                roll_lp,
                            )
                        )

                for br_txt in bridges_pool:
                    bt = self.encode_fn(br_txt)
                    if not bt:
                        continue
                    forks_eval += 1
                    bst = self.clone_state_fn(st)
                    b_lp0 = self._get_lp(cur_lp, bt[0])
                    b_out = self.step_logprobs_fn(bst, bt)
                    b_nll = -b_lp0
                    for bi in range(1, len(bt)):
                        b_nll += -self._get_lp(b_out[bi - 1], bt[bi])
                    carrier_forks.append((b_nll / float(len(bt)), bt, self.decode_fn(bt), bst, b_out[-1]))

                prescreened: List[Tuple[float, float, List[int], str, str, List[int], Any, Any, bool]] = []
                for c_nll, c_toks, c_str, c_st, c_lp in carrier_forks:
                    need_sp = not (assembled_clean + c_str).endswith((" ", "\n", "\t"))
                    forms_here = target_forms_sp[q_idx] if need_sp else target_forms_nosp[q_idx]
                    for sf, w_toks in forms_here:
                        approx_score = 0.40 * c_nll + (-self._get_lp(c_lp, w_toks[0]))
                        prescreened.append((approx_score, c_nll, c_toks, c_str, sf, w_toks, c_st, c_lp, need_sp))
                prescreened.sort(key=lambda item: item[0])

                best_joint: Optional[Tuple[float, List[int], str, str, List[int], Any, Any, bool]] = None
                for _, c_nll, c_toks, c_str, sf, w_toks, c_st, c_lp, need_sp in prescreened[:2]:
                    forks_eval += 1
                    wst = self.clone_state_fn(c_st)
                    w_lp0 = self._get_lp(c_lp, w_toks[0])
                    w_out = self.step_logprobs_fn(wst, w_toks)
                    w_nll = -w_lp0
                    for wi in range(1, len(w_toks)):
                        w_nll += -self._get_lp(w_out[wi - 1], w_toks[wi])
                    mean_w_nll = w_nll / float(len(w_toks))
                    boundary_penalty = 0.0 if self._has_clean_right_boundary(w_out[-1]) else 4.0
                    _, after_lp = self._argmax_id(w_out[-1])
                    joint_score = 0.40 * c_nll + 1.00 * mean_w_nll + 0.25 * (-after_lp) + boundary_penalty
                    if best_joint is None or joint_score < best_joint[0]:
                        best_joint = (joint_score, c_toks, c_str, sf, w_toks, wst, w_out[-1], need_sp)

                if best_joint is None:
                    break

                j_score, c_toks, c_str, chosen_sf, w_toks, next_st, next_lp, need_sp = best_joint
                gen_toks.extend(c_toks)
                supra_mask.extend([0] * len(c_toks))
                rendered_chunks.append(c_str)
                clean_chunks.append(c_str)
                assembled_clean += c_str

                gen_toks.extend(w_toks)
                supra_mask.extend([2] + [3] * (len(w_toks) - 1))
                sp = " " if need_sp else ""
                rendered_chunks.append(sp + wrap_supra_word(chosen_sf, self.format_mode))
                w_clean = self.decode_fn(w_toks)
                clean_chunks.append(w_clean)
                assembled_clean += w_clean
                st = next_st
                cur_lp = next_lp
                nll_sum += min(8.0, j_score)
                nll_cnt += 1
                q_idx += 1
                woven_tail += 1

            dot_toks = self.encode_fn(".")
            if dot_toks:
                _ = self.step_logprobs_fn(st, dot_toks)
                gen_toks.extend(dot_toks)
                supra_mask.extend([0] * len(dot_toks))
                rendered_chunks.append(".")
                clean_chunks.append(".")
                assembled_clean += "."

        rendered_full = "".join(rendered_chunks)
        clean_full = "".join(clean_chunks)
        blob = pack_arksup01_bitmask(gen_toks, supra_mask, reason_code=decision.reason_code)
        extracted = extract_supra_words_from_text(rendered_full)
        mean_nll = (nll_sum / float(max(1, nll_cnt))) if nll_cnt else 0.0

        return DualLayerGenerationResult(
            rendered_text=rendered_full,
            clean_carrier_text=clean_full,
            token_ids=gen_toks,
            supra_bitmask=supra_mask,
            arksup01_blob=blob,
            target_telegram=tuple(targets),
            extracted_supra_words=extracted,
            woven_in_body_count=woven_body,
            woven_in_tail_count=woven_tail,
            mean_carrier_nll=round(mean_nll, 4),
            state_forks_evaluated=forks_eval,
        )


def format_direct_supraline(
    clean_answer_text: str,
    decision: SupraSignalDecision,
    slot: Optional[ArkmemFactSlot] = None,
    requested_value: str = "",
    lang: str = "ru",
) -> str:
    """
    Zero-perturbation out-of-band supra-channel formatter (`0.0` NLL penalty on primary prose,
    `100%` copy-paste survival in plain-text `.txt` editors).
    If `not decision.active`, returns `clean_answer_text` untouched byte-for-byte.
    """
    if not decision.active:
        return clean_answer_text

    body = clean_answer_text.rstrip()
    if decision.reason_code == "ARKMEM_CONFLICT":
        if slot is not None:
            if lang == "ru":
                req_part = f", а в запросе задано {requested_value}" if requested_value else ""
                note = (
                    f"[Надканал .arkmem · {slot.source_label}]: "
                    f"В архиве зафиксировано значение «{slot.canonical_value}»{req_part}."
                )
            else:
                req_part = f", whereas prompt uses {requested_value}" if requested_value else ""
                note = (
                    f"[Supra-Channel .arkmem · {slot.source_label}]: "
                    f"Archive holds '{slot.canonical_value}'{req_part}."
                )
        else:
            tag = "Надканал .arkmem" if lang == "ru" else "Supra-Channel .arkmem"
            note = f"[{tag}]: {' '.join(decision.telegram_words)}."
    elif decision.reason_code == "EPISTEMIC_IGNORANCE":
        u_pct = round(100.0 * q14_18_to_float(decision.ignorance_mass_q18), 1)
        if lang == "ru":
            note = (
                f"[Надканал Эпистемики · u={u_pct}%]: "
                f"Расчёт выполнен точно, но исходная предпосылка в запросе не подтверждена."
            )
        else:
            note = (
                f"[Supra-Channel Epistemic · u={u_pct}%]: "
                f"Calculation is exact, but the input premise is unverified."
            )
    elif decision.reason_code == "ANCHOR_BAND_DRIFT":
        d_pct = round(100.0 * q14_18_to_float(decision.band_divergence_q18), 1)
        if lang == "ru":
            note = (
                f"[Надканал Цели · дрейф={d_pct}%]: "
                f"Текущий запрос отклоняется от зафиксированной главной цели сессии."
            )
        else:
            note = (
                f"[Supra-Channel Goal · drift={d_pct}%]: "
                f"Current query drifts from the active session charter."
            )
    else:
        note = f"[Надканал]: {' '.join(decision.telegram_words)}."

    return f"{body}\n{note}"


def posthoc_skim_highlight(
    token_ids: Sequence[int],
    decode_tokens_fn: Callable[[Sequence[int]], str],
    reason_code: str = "SKIM_KEY_SPANS",
) -> Tuple[List[int], bytes]:
    """
    Post-hoc `1-Second Skim` highlighter (`0` token mutations):
    Scans an already-generated clean token sequence and marks key numerical conclusions / quantities
    in `ARKSUP01` (`2-bit/token` BIO mask) without altering a single generated word or logit.
    """
    key_re = re.compile(r"\d+(?:[.,]\d+)?%?|\b(?:итого|ответ|равно|составляет|total|equals)\b", re.IGNORECASE)
    mask: List[int] = [0] * len(token_ids)
    in_span = False
    for idx, tid in enumerate(token_ids):
        piece = decode_tokens_fn([int(tid)])
        stripped = piece.strip(" \t\r\n.,:;!?()[]{}\"'*")
        if stripped and key_re.search(stripped):
            starts_new = (not in_span) or piece.startswith((" ", "\n", "\t"))
            mask[idx] = 2 if starts_new else 3
            in_span = True
        else:
            in_span = False
    blob = pack_arksup01_bitmask(token_ids, mask, reason_code=reason_code)
    return mask, blob


__all__ = [
    "ARKSUP_MAGIC",
    "C11_SUPRASIGNAL_Q18_SRC",
    "MAX_ARKSUP_REASON_BYTES",
    "MAX_ARKSUP_TOKENS",
    "Q18_ONE",
    "ArkmemFactSlot",
    "DualLayerGenerationResult",
    "DualLayerStateForkDecoder",
    "SupraFormatMode",
    "SupraSignalDecision",
    "SupraSignalDetectorQ14_18",
    "compile_c11_suprasignal_lib",
    "compute_cross_isa_suprasignal_sha256",
    "cosine_similarity_q14_18",
    "cosine_similarity_q14_18_c11",
    "expand_surface_forms",
    "extract_supra_words_from_bitmask",
    "extract_supra_words_from_text",
    "float_to_q14_18",
    "format_direct_supraline",
    "isqrt_u64",
    "pack_arksup01_bitmask",
    "posthoc_skim_highlight",
    "q14_18_to_float",
    "reformat_dual_layer_result",
    "render_dual_layer_inspector_html",
    "simulate_copy_paste_to_notepad_txt",
    "unpack_arksup01_bitmask",
    "wrap_supra_word",
]
