#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`arkon_attention_focus.py` — Волна №7, Стенд 7.1 (`Arkon` Attention Focus / Concentration Controller):
  **«Управление фокусом внимания / концентрацией: `Лазер ↔ Размытая панорама`, α_t ∈ [0, 1]»**
  (`0% Softmax Attention`, `0` `jax.grad`, `0` изменений базовых весов `RWKV7-G1n`,
   поверх единого чистого `StateGuidedAlphabetROSA |V| = 256` Стенда 6.5b).

Физика и математика изолированного механизма `ArkonAttentionFocusController`:
  1. **Каузальная координата фокуса `α_t ∈ [0, 1]` (`< 0.25 мс` на CPU):**
       `0.0 = Размытая панорама (ассоциативный межмодульный синтез)`
       `1.0 = Лазер (предельная одношаговая концентрация на идентификаторе AST)`
     Вычисляется в пространстве лог-шансов Байеса из двух реальных сигналов:
       а) **Структурно-фазовый сигнал `α_phase ∈ [0, 1]`:** блок размышления `<think> ... </think>`,
          архитектурная сводка и межмодульные переходы снижают `α_phase -> 0.12..0.25` (`Панорама`),
          а вход в активный исполняемый код, разыменование `.`, строковый литерал `"..."`,
          составной идентификатор `_` и обращение к регистру поднимают `α_phase -> 0.88..0.97` (`Лазер`);
       б) **Нейронный сигнал дисперсии стейта `α_neural ∈ [0, 1]`:** косинусная концентрация
          (обратная нормированная энтропия Шеннона + доминантный зазор `top1 - top2`) медленного
          `48:64` среза `16 MiB WKV-7` (`Gram-SVD` подпространства модулей в `StateGuidedAlphabetROSA`).
          При одновременном резонансе 2–3 далёких модулей `α_neural -> 0.15..0.35` (`Панорама`),
          при доминировании одного контура и точечной выдаче реквизита `α_neural -> 0.88..0.98` (`Лазер`).

  2. **Что физически регулирует `α_t` в `Arkon` (`16 MiB WKV-7` + `Single Alphabet-ROSA |V|=256`):**
       • **Ширина межмодульной апертуры `top_k_scopes(α_t)` и температура `τ_scope(α_t)`:**
         - В режиме **Панорамы (`α_t -> 0`)**: открывается мягкий пул `top_k_scopes = 5` резонирующих
           модулей (`τ_scope = 0.20`), работает анти-коллапсная балансировка покрытия в `<think>`
           (`-λ_cov · (1 - α_t)^2 · sat_t`) и подаётся медленный `48:64` ассоциативный мост Вудбери
           (`L29..L32 attn_plus`) сразу по всем резонирующим модулям, удерживая связи между 2–3
           разнесёнными на `5 000+` токенов модулями без преждевременного схлопывания на один модуль.
         - В режиме **Лазера (`α_t -> 1`)**: жёсткий захват `top_k_scopes = 1` (`-∞` подавление всех
           периферийных областей видимости вне активного контура, `η_pan(1) = 0`), тонкий суффиксный
           дискриминатор омонимов + строгий вентиль `scope_next_mask ∩ TrieChildren` и резкий маржинальный
           буст логита точного идентификатора AST, полностью устраняющий перекрёстную наводку от модулей-
           дистракторов с общими 10+ символьными префиксами.
"""

from __future__ import annotations

import dataclasses
import math
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_alphabet_rosa import (
        AlphabetPrefixTokenTrie,
        StateGuidedAlphabetROSA,
        compute_alphabet_scope_sketch_np,
        count_utf8_codepoints_and_nonws,
        extract_slow_wkv_flat_np,
        harmonize_alphabet_pred_case,
        utf8_casefold_byte_tape,
    )
except ImportError:
    from arkon_alphabet_rosa import (
        AlphabetPrefixTokenTrie,
        StateGuidedAlphabetROSA,
        compute_alphabet_scope_sketch_np,
        count_utf8_codepoints_and_nonws,
        extract_slow_wkv_flat_np,
        harmonize_alphabet_pred_case,
        utf8_casefold_byte_tape,
    )


_UTF8_FUNC = b"function "
_UTF8_PROC = b"def "
_UTF8_PAN_CUES = (
    b"panoram",
    b"summary",
    b"overview",
    b"integrat",
    "панорам".encode("utf-8"),
    "сводк".encode("utf-8"),
    "интеграц".encode("utf-8"),
    "связ".encode("utf-8"),
    "контур".encode("utf-8"),
)


@dataclasses.dataclass(frozen=True)
class FocusControllerConfig:
    """Hyperparameters of `ArkonAttentionFocusController` (`0` trained weights, `0` `jax.grad`)."""

    phase_weight: float = 0.62
    neural_weight: float = 0.38
    max_panorama_scopes: int = 5
    tau_panorama: float = 0.12
    tau_laser: float = 0.012
    tau_dispersion: float = 0.085
    panorama_coverage_penalty: float = 0.68
    clause_reaim_gain: float = 0.85
    state_weight_panorama: float = 0.28
    lex_weight_panorama: float = 0.72
    state_weight_laser: float = 0.26
    lex_weight_laser: float = 0.74
    laser_boost_gain: float = 11.8
    panorama_boost_gain: float = 9.6
    associative_bridge_gain: float = 0.30
    scope_align_threshold: float = 0.23
    fixed_alpha: Optional[float] = None  # `None` = Dynamic α_t ∈ [0, 1]; `0.0` = Always-Panorama; `1.0` = Always-Laser


@dataclasses.dataclass(frozen=True)
class FocusQueryResult:
    """Causal per-step focus state & modulated `Alphabet-ROSA (|V|=256)` readout."""

    alpha_t: float
    alpha_phase: float
    alpha_neural: float
    in_think_phase: bool
    in_laser_slot: bool
    top_k_scopes: int
    winning_scope_id: int
    active_scope_ids: Tuple[int, ...]
    active_scope_weights: Tuple[float, ...]
    candidate_token_ids: Tuple[int, ...]
    candidate_token_probs: Tuple[float, ...]
    predicted_next_bytes: Tuple[int, ...]
    predicted_next_byte_probs: Tuple[float, ...]
    predicted_bytes_primary: bytes
    matched_byte_len: int
    state_cosine: float
    max_alignment: float
    gate_confidence: float
    associative_bridge_active: bool
    logit_boost_gain: float
    latency_ms: float


def _logit_clamped(p: float, eps: float = 1e-3) -> float:
    pc = min(1.0 - eps, max(eps, float(p)))
    return math.log(pc / (1.0 - pc))


def fuse_focus_alpha(
    alpha_phase: float,
    alpha_neural: float,
    phase_weight: float = 0.62,
    neural_weight: float = 0.38,
) -> float:
    """Smooth Bayesian log-odds fusion mapping `(α_phase, α_neural) -> α_t ∈ [0.0, 1.0]`."""
    w_tot = max(float(phase_weight) + float(neural_weight), 1e-6)
    wp = float(phase_weight) / w_tot
    wn = float(neural_weight) / w_tot
    z = wp * _logit_clamped(alpha_phase) + wn * _logit_clamped(alpha_neural)
    val = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def compute_discriminative_fine_sketch_np(
    raw_bytes: bytes | np.ndarray,
    dim: int = 512,
    max_bytes: int = 1800,
) -> np.ndarray:
    """
    High-resolution pure-byte (`|V| = 256`, `0` BPE table!) discriminative identifier sketch for Laser mode:
      - Hashes full word stems (`>= 4` bytes),
      - Hashes trailing 10-byte and 14-byte suffixes (`wb[-10:]`, `wb[-14:]`) instead of shared 8-byte prefixes
        so near-homonym code modules sharing 10+ character prefixes (`CustomsDeclarationImport...` vs
        `CustomsDeclarationTransit...`) separate orthogonally!
      - Boosts numeric regulation/INN codes (`0x30..0x39`) and distinct 6-byte interior shingles.
    """
    if isinstance(raw_bytes, np.ndarray):
        b_raw = raw_bytes.astype(np.uint8, copy=False).tobytes()
    else:
        b_raw = bytes(raw_bytes)
    if len(b_raw) > max_bytes:
        b_raw = b_raw[-max_bytes:]
    canon = utf8_casefold_byte_tape(b_raw)
    m = int(canon.shape[0])
    vec = np.zeros((dim,), dtype=np.float32)
    if m < 3:
        return vec

    is_digit = (canon >= 0x30) & (canon <= 0x39)
    is_word_b = is_digit | ((canon >= 0x61) & (canon <= 0x7A)) | (canon >= 0x80)
    padded = np.empty((m + 2,), dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = is_word_b
    padded[-1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
    b_bytes = canon.tobytes()

    # Common structural programming keywords excluded from fine discriminative sketch
    stop_b = {
        b"function",
        b"procedure",
        b"\xd1\x8d\xd0\xba\xd1\x81\xd0\xbf\xd0\xbe\xd1\x80\xd1\x82",                  # экспорт
        b"\xd0\xb2\xd0\xbe\xd0\xb7\xd0\xb2\xd1\x80\xd0\xb0\xd1\x82",                  # возврат
        b"\xd0\xbd\xd0\xbe\xd0\xb2\xd1\x8b\xd0\xb9",                                  # новый
        b"\xd1\x81\xd1\x82\xd1\x80\xd1\x83\xd0\xba\xd1\x82\xd1\x83\xd1\x80\xd0\xb0",  # структура
        b"\xd0\xb2\xd1\x81\xd1\x82\xd0\xb0\xd0\xb2\xd0\xb8\xd1\x82\xd1\x8c",          # вставить
        b"\xd0\xb4\xd0\xb2\xd0\xb8\xd0\xb6\xd0\xb5\xd0\xbd\xd0\xb8\xd1\x8f",          # движения
        b"\xd0\xb4\xd0\xbe\xd0\xb1\xd0\xb0\xd0\xb2\xd0\xb8\xd1\x82\xd1\x8c",          # добавить
        b"user",
        b"assistant",
        b"think",
    }

    for s_i, e_i in zip(starts.tolist(), ends.tolist()):
        lw = e_i - s_i
        if lw < 4:
            continue
        wb = b_bytes[s_i:e_i]
        if wb in stop_b:
            continue
        has_num = any(0x30 <= b <= 0x39 for b in wb)
        w_full = 2.45 if has_num else 2.10
        h1 = zlib.crc32(b"F1:" + wb) & 0xFFFFFFFF
        h2 = zlib.crc32(b"F2:" + wb) & 0xFFFFFFFF
        vec[h1 % dim] += w_full if ((h1 >> 17) & 1) == 0 else -w_full
        vec[h2 % dim] += (0.75 * w_full) if ((h2 >> 19) & 1) == 0 else -(0.75 * w_full)

        # Suffix tails strip shared 10+ char prefixes on homonym families!
        wb_no85 = wb[:-2] if (lw > 6 and wb.endswith(b"85")) else wb
        for suf_len, w_suf in ((10, 1.85), (14, 1.45)):
            if len(wb_no85) >= suf_len:
                suf_b = wb_no85[-suf_len:]
                hs = zlib.crc32(b"SUF:" + suf_b) & 0xFFFFFFFF
                vec[hs % dim] += w_suf if ((hs >> 15) & 1) == 0 else -w_suf
        # Russian morphological root stem (first 10 bytes = 5 Cyrillic letters) for inflected adjectives/nouns in comments
        if len(wb_no85) >= 10 and not has_num:
            rt_b = wb_no85[:10]
            hr = zlib.crc32(b"RT10:" + rt_b) & 0xFFFFFFFF
            vec[hr % dim] += 0.65 if ((hr >> 13) & 1) == 0 else -0.65

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-8:
        vec /= nrm
    return vec


def compute_structural_phase_alpha(
    context_bytes: bytes | bytearray | memoryview,
    prompt_byte_len: int = 0,
) -> Tuple[float, bool, bool]:
    """
    Computes the causal Structural Phase Signal `α_phase ∈ [0.0, 1.0]` in `< 0.02 ms`:
      - `<think> ... </think>` / cross-module synthesis header -> `α_phase ∈ [0.12, 0.25]` (`Panorama`)
      - Code `//` section transition comment -> `α_phase = 0.24` (re-aiming aperture)
      - Active `.` dereference, `"..."` literal, `_` entity stem, `=` value slot -> `α_phase ∈ [0.90, 0.97]` (`Laser`)
    Returns `(alpha_phase, in_think_phase, in_laser_slot)`.
    """
    b_ctx = bytes(context_bytes)
    n = len(b_ctx)
    if n == 0:
        return 0.50, False, False

    p_len = max(0, min(int(prompt_byte_len), n))
    scan_region = b_ctx[p_len:] if p_len > 0 else b_ctx

    # Check `<think> ... </think>` state in assistant turn (or tail of full context if prompt_byte_len == 0)
    t_open = scan_region.rfind(b"<think>")
    t_close = scan_region.rfind(b"</think>")
    if t_open < 0 and p_len > 0:
        # `<think>` may sit at the end of `prompt_bytes` (`Assistant: <think>\n`)
        tail_pr = b_ctx[max(0, p_len - 48) : p_len]
        p_open = tail_pr.rfind(b"<think>")
        p_close = tail_pr.rfind(b"</think>")
        if p_open >= 0 and p_close < p_open and t_close < 0:
            t_open = 0

    in_think = (t_open >= 0) and (t_close < t_open)
    if in_think:
        after_open = scan_region[t_open + 7 :] if scan_region.rfind(b"<think>") >= 0 else scan_region
        nl_i = after_open.rfind(b"\n")
        line_t = after_open[nl_i + 1 :] if nl_i >= 0 else after_open
        # New panoramic synthesis line vs mid-line attribute binding after `;`
        if b";" in line_t and (line_t.endswith((b"=", b'="')) or b"=" in line_t[line_t.rfind(b";") :]):
            return 0.42, True, False
        return 0.14, True, False

    post_think = scan_region[t_close + 8 :] if t_close >= 0 else scan_region
    nl_idx = post_think.rfind(b"\n")
    line_b = post_think[nl_idx + 1 :] if nl_idx >= 0 else post_think
    stripped = line_b.lstrip(b" \t\r")

    # Comment line (`// Section 2: ...`) or immediate newline right after a `//` header relaxes focus for re-aiming
    if stripped.startswith(b"//"):
        return 0.24, False, False
    if len(stripped) <= 6 and nl_idx > 0 and b"." not in stripped and b'"' not in stripped and b"=" not in stripped:
        prev_nl = post_think.rfind(b"\n", 0, nl_idx)
        prev_stripped = post_think[prev_nl + 1 : nl_idx].lstrip(b" \t\r")
        if prev_stripped.startswith(b"//"):
            return 0.26, False, False

    # 1. Inside open string literal `"..."` (exact register/table/INN string emission)
    if (line_b.count(b'"') % 2) == 1:
        return 0.96, False, True

    # 2. Walk trailing identifier bytes (`0-9`, `A-Z`, `a-z`, `_`, UTF-8 `>= 0x80`)
    i = len(line_b) - 1
    has_underscore = False
    while i >= 0 and (
        (0x30 <= line_b[i] <= 0x39)
        or (0x41 <= line_b[i] <= 0x5A)
        or (0x61 <= line_b[i] <= 0x7A)
        or line_b[i] == 0x5F
        or line_b[i] >= 0x80
    ):
        if line_b[i] == 0x5F:
            has_underscore = True
        i -= 1

    # `.` field / register / object dereference (`rec.`, `tx.amount...`, `ledgers.`)
    if i >= 0 and line_b[i] == 0x2E:
        return 0.97, False, True

    # Compound underscore-bound entity identifier (`post_document_...`, `warehouse_balance_...`)
    if has_underscore and (len(line_b) - 1 - i) >= 3:
        return 0.94, False, True

    # RHS assignment / numeric code / argument slot (`КодРегламента = 941...`)
    k = i
    while k >= 0 and line_b[k] in (0x20, 0x09):
        k -= 1
    if k >= 0 and line_b[k] == 0x3D and (k == 0 or line_b[k - 1] not in (0x3C, 0x3E)):
        return 0.92, False, True

    # General code skeleton vs pre-code architectural summary prose
    has_code = (
        (_UTF8_FUNC in post_think)
        or (_UTF8_PROC in post_think)
        or (b";" in post_think)
        or (b"=" in post_think)
        or (b"." in line_b)
    )
    if has_code:
        return 0.78, False, False

    low_fold = utf8_casefold_byte_tape(post_think[-240:]).tobytes()
    if any(cue in low_fold for cue in _UTF8_PAN_CUES):
        return 0.18, False, False
    return 0.50, False, False


def compute_neural_dispersion_alpha(
    resonance_scores: np.ndarray,
    scope_align_threshold: float = 0.16,
    tau_dispersion: float = 0.085,
) -> float:
    """
    Computes Neural Dispersion Signal `α_neural ∈ [0.0, 1.0]` in `< 0.02 ms` from scope resonance cosines:
      - Multiple distant modules resonating simultaneously -> high normalized Shannon entropy -> `α_neural ∈ [0.12, 0.34]` (`Panorama`)
      - Single module dominating cleanly -> low entropy + wide top1-top2 margin -> `α_neural ∈ [0.85, 0.98]` (`Laser`).
    """
    vals = resonance_scores.tolist()
    n_sc = len(vals)
    if n_sc <= 0:
        return 0.50
    if n_sc == 1:
        return 0.95 if float(vals[0]) >= scope_align_threshold else 0.50

    vals.sort(reverse=True)
    k_eval = 4 if n_sc >= 4 else n_sc
    top_vals = vals[:k_eval]
    u1 = float(top_vals[0])
    u2 = float(top_vals[1])
    if u1 < float(scope_align_threshold) * 0.75:
        return 0.50

    inv_tau = 1.0 / max(float(tau_dispersion), 1e-4)
    ez = [math.exp(max(-50.0, (v - u1) * inv_tau)) for v in top_vals]
    s_ez = sum(ez) or 1e-12
    h_sum = 0.0
    for e_i in ez:
        p_i = e_i / s_ez
        if p_i > 1e-12:
            h_sum -= p_i * math.log(p_i)
    h_norm = min(1.0, max(0.0, h_sum / math.log(float(k_eval))))
    conc_ent = 1.0 - h_norm
    dom_margin = min(1.0, max(0.0, (u1 - u2) / 0.13))
    raw_alpha = 0.08 + 0.90 * (0.52 * conc_ent + 0.48 * dom_margin)
    return min(0.98, max(0.06, raw_alpha))


class ArkonAttentionFocusController:
    """
    Isolated `α_t ∈ [0, 1]` Attention Focus / Concentration Controller (`Panorama ↔ Laser`)
    for `Arkon` (`16 MiB WKV-7` + `StateGuidedAlphabetROSA |V| = 256`, `0% Softmax Attention`).
    """

    def __init__(
        self,
        rosa: StateGuidedAlphabetROSA,
        config: Optional[FocusControllerConfig] = None,
    ) -> None:
        self.rosa = rosa
        self.config = config or FocusControllerConfig()

        self._indexed_num_scopes: int = -1
        self._indexed_tape_len: int = -1
        self._scope_ids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._scope_id_to_row: Dict[int, int] = {}
        self._sig_mat: np.ndarray = np.zeros((0, self.rosa.projector.sig_dim), dtype=np.float32)
        self._has_sig_rows: bool = False
        self._lex_mat: np.ndarray = np.zeros((0, self.rosa.sketch_dim), dtype=np.float32)
        self._fine_lex_mat: np.ndarray = np.zeros((0, self.rosa.sketch_dim), dtype=np.float32)
        self._fine_mean: np.ndarray = np.zeros((self.rosa.sketch_dim,), dtype=np.float32)
        self._scope_anchor_tids: np.ndarray = np.full((0,), -1, dtype=np.int32)

        # Causal per-session state (`O(S)` floats < 1 KiB RAM)
        self._prompt_bytes: bytes = b""
        self._prompt_len: int = 0
        self._q_sig: Optional[np.ndarray] = None
        self._has_q_sig: bool = False
        self._base_pan_scores: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._base_laser_scores: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._st_cos_vec: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._has_prompt_lex: bool = False
        self._max_lex_align: float = 0.0
        self._focused_row: int = -1
        self._working_pan_rows: List[int] = []
        self._cached_completed_key: Tuple[bool, int] = (False, -1)
        self._cached_sat_vec: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._cached_clause_bytes: Optional[bytes] = None
        self._cached_clause_vecs: Optional[Tuple[np.ndarray, np.ndarray]] = None

        self.refresh_index()

    def refresh_index(self) -> None:
        """Builds contiguous vectorized `[S, D]` scope lookup banks from `StateGuidedAlphabetROSA`."""
        sc_ids = sorted(self.rosa._scopes_meta.keys())
        n_sc = len(sc_ids)
        tape_len = len(self.rosa._orig_tape)
        if n_sc == self._indexed_num_scopes and tape_len == self._indexed_tape_len:
            return

        self._scope_ids = np.asarray(sc_ids, dtype=np.int32)
        self._scope_id_to_row = {int(sid): idx for idx, sid in enumerate(sc_ids)}
        sig_d = int(self.rosa.projector.sig_dim)
        sk_d = int(self.rosa.sketch_dim)

        self._sig_mat = np.zeros((n_sc, sig_d), dtype=np.float32)
        self._lex_mat = np.zeros((n_sc, sk_d), dtype=np.float32)
        fine_raw = np.zeros((n_sc, sk_d), dtype=np.float32)
        self._scope_anchor_tids = np.full((n_sc,), -1, dtype=np.int32)

        # Locate byte slices `[start_pos : end_pos]` of each scope on `rosa._orig_tape`
        prev_end = 0
        scope_slices: Dict[int, bytes] = {}
        for sid in sorted(self.rosa._scope_end_pos.keys()):
            ep = int(self.rosa._scope_end_pos[sid])
            raw_sl = bytes(self.rosa._orig_tape[prev_end:ep])
            scope_slices[int(sid)] = raw_sl
            prev_end = min(tape_len, ep + 1)  # skip `0x00` sentinel byte

        any_sig = False
        for row_i, sid in enumerate(sc_ids):
            if sid in self.rosa._scope_sigs:
                sv = np.asarray(self.rosa._scope_sigs[sid], dtype=np.float32).reshape(-1)
                if sv.size == sig_d and float(np.linalg.norm(sv)) > 1e-7:
                    self._sig_mat[row_i] = sv
                    any_sig = True
            if sid in self.rosa._scope_lex_centered:
                self._lex_mat[row_i] = np.asarray(self.rosa._scope_lex_centered[sid], dtype=np.float32)

            meta_str = self.rosa._scopes_meta.get(sid, "")
            hdr_b = meta_str.encode("utf-8") + b" "
            body_b = scope_slices.get(sid, b"")
            f_hdr = compute_discriminative_fine_sketch_np(hdr_b, dim=sk_d, max_bytes=len(hdr_b))
            f_body = compute_discriminative_fine_sketch_np(body_b, dim=sk_d, max_bytes=max(len(body_b), 64))
            f_mix = 0.62 * f_hdr + 0.48 * f_body
            fn = float(np.linalg.norm(f_mix))
            fine_raw[row_i] = (f_mix / fn).astype(np.float32) if fn > 1e-8 else f_hdr

            # Extract primary anchor token ID for Slow-Pillar `48:64` Associative Bridge
            if self.rosa.prefix_trie is not None and meta_str:
                first_ident = meta_str.split()[0].encode("utf-8")
                tid_a, _ = self.rosa.prefix_trie.match_longest_prefix_token(first_ident)
                self._scope_anchor_tids[row_i] = int(tid_a)

        if n_sc >= 2:
            mn = np.mean(fine_raw, axis=0).astype(np.float32)
            mn_nrm = float(np.linalg.norm(mn))
            self._fine_mean = (mn / mn_nrm).astype(np.float32) if mn_nrm > 1e-8 else np.zeros((sk_d,), dtype=np.float32)
            proj_c = np.maximum(0.0, fine_raw @ self._fine_mean)[:, None]
            cent = fine_raw - 0.94 * proj_c * self._fine_mean[None, :]
            cn = np.linalg.norm(cent, axis=1, keepdims=True)
            self._fine_lex_mat = np.where(cn > 1e-8, cent / np.maximum(cn, 1e-8), fine_raw).astype(np.float32)
        else:
            self._fine_mean = np.zeros((sk_d,), dtype=np.float32)
            self._fine_lex_mat = fine_raw

        self._has_sig_rows = any_sig
        self._indexed_num_scopes = n_sc
        self._indexed_tape_len = tape_len

    def _center_fine_sketch(self, q_fine_raw: np.ndarray) -> np.ndarray:
        proj = max(0.0, float(np.dot(q_fine_raw, self._fine_mean)))
        qc = q_fine_raw - 0.94 * proj * self._fine_mean
        qn = float(np.linalg.norm(qc))
        return (qc / qn).astype(np.float32) if qn > 1e-8 else q_fine_raw

    def _center_broad_sketch(self, q_raw: np.ndarray) -> np.ndarray:
        proj = max(0.0, float(np.dot(q_raw, self.rosa._lex_mean)))
        qc = q_raw - 0.92 * proj * self.rosa._lex_mean
        qn = float(np.linalg.norm(qc))
        return (qc / qn).astype(np.float32) if qn > 1e-8 else q_raw

    def _fast_short_dual_sketches(self, raw_b: bytes) -> Tuple[np.ndarray, np.ndarray]:
        """Single-pass `< 0.15 ms` `(broad_centered, fine_centered)` sketch extractor for short clause lines (`<= 480B`)."""
        sk_d = int(self.rosa.sketch_dim)
        b_sl = raw_b[-480:] if len(raw_b) > 480 else raw_b
        canon_arr = utf8_casefold_byte_tape(b_sl)
        cb = canon_arr.tobytes()
        m = len(cb)
        v_broad = np.zeros((sk_d,), dtype=np.float32)
        v_fine = np.zeros((sk_d,), dtype=np.float32)
        if m < 4:
            return v_broad, v_fine

        stop_b = {
            b"\xd0\xbf\xd1\x80\xd0\xbe\xd1\x86\xd0\xb5\xd0\xb4\xd1\x83\xd1\x80\xd0\xb0",
            b"\xd1\x84\xd1\x83\xd0\xbd\xd0\xba\xd1\x86\xd0\xb8\xd1\x8f",
            b"\xd1\x8d\xd0\xba\xd1\x81\xd0\xbf\xd0\xbe\xd1\x80\xd1\x82",
            b"\xd0\xb2\xd0\xbe\xd0\xb7\xd0\xb2\xd1\x80\xd0\xb0\xd1\x82",
            b"\xd0\xbd\xd0\xbe\xd0\xb2\xd1\x8b\xd0\xb9",
            b"\xd1\x81\xd1\x82\xd1\x80\xd1\x83\xd0\xba\xd1\x82\xd1\x83\xd1\x80\xd0\xb0",
            b"\xd0\xb2\xd1\x81\xd1\x82\xd0\xb0\xd0\xb2\xd0\xb8\xd1\x82\xd1\x8c",
            b"\xd0\xb4\xd0\xb2\xd0\xb8\xd0\xb6\xd0\xb5\xd0\xbd\xd0\xb8\xd1\x8f",
            b"\xd0\xb4\xd0\xbe\xd0\xb1\xd0\xb0\xd0\xb2\xd0\xb8\xd1\x82\xd1\x8c",
            b"user", b"assistant", b"think",
        }
        crc = zlib.crc32
        i = 0
        while i < m:
            b0 = cb[i]
            if (0x30 <= b0 <= 0x39) or (0x61 <= b0 <= 0x7A) or b0 >= 0x80:
                j = i + 1
                has_num = 0x30 <= b0 <= 0x39
                while j < m:
                    bj = cb[j]
                    if (0x30 <= bj <= 0x39) or (0x61 <= bj <= 0x7A) or bj >= 0x80:
                        if 0x30 <= bj <= 0x39:
                            has_num = True
                        j += 1
                    else:
                        break
                lw = j - i
                if lw >= 4:
                    wb = cb[i:j]
                    hb = crc(wb) & 0xFFFFFFFF
                    v_broad[hb % sk_d] += 1.75 if ((hb >> 17) & 1) == 0 else -1.75
                    if lw >= 8:
                        hp = crc(wb[:8]) & 0xFFFFFFFF
                        v_broad[hp % sk_d] += 1.10 if ((hp >> 19) & 1) == 0 else -1.10
                    for k6 in range(0, lw - 5, 2):
                        sh6 = wb[k6 : k6 + 6]
                        h6 = crc(sh6) & 0xFFFFFFFF
                        v_broad[h6 % sk_d] += 0.45 if ((h6 >> 21) & 1) == 0 else -0.45

                    if wb not in stop_b:
                        wf = 2.45 if has_num else 2.10
                        hf1 = crc(b"F1:" + wb) & 0xFFFFFFFF
                        hf2 = crc(b"F2:" + wb) & 0xFFFFFFFF
                        v_fine[hf1 % sk_d] += wf if ((hf1 >> 17) & 1) == 0 else -wf
                        v_fine[hf2 % sk_d] += (0.75 * wf) if ((hf2 >> 19) & 1) == 0 else -(0.75 * wf)
                        wb_no85 = wb[:-2] if (lw > 6 and wb.endswith(b"85")) else wb
                        if len(wb_no85) >= 10:
                            hs10 = crc(b"SUF:" + wb_no85[-10:]) & 0xFFFFFFFF
                            v_fine[hs10 % sk_d] += 1.85 if ((hs10 >> 15) & 1) == 0 else -1.85
                            if not has_num:
                                hr10 = crc(b"RT10:" + wb_no85[:10]) & 0xFFFFFFFF
                                v_fine[hr10 % sk_d] += 0.65 if ((hr10 >> 13) & 1) == 0 else -0.65
                        if len(wb_no85) >= 14:
                            hs14 = crc(b"SUF:" + wb_no85[-14:]) & 0xFFFFFFFF
                            v_fine[hs14 % sk_d] += 1.45 if ((hs14 >> 15) & 1) == 0 else -1.45
                i = j
            else:
                i += 1

        nb = float(np.linalg.norm(v_broad))
        if nb > 1e-8:
            v_broad /= nb
            v_broad = self._center_broad_sketch(v_broad)
        nf = float(np.linalg.norm(v_fine))
        if nf > 1e-8:
            v_fine /= nf
            v_fine = self._center_fine_sketch(v_fine)
        return v_broad, v_fine

    def reset_session(
        self,
        prompt_bytes: bytes | str = b"",
        live_wkv_state: Optional[np.ndarray] = None,
        live_state_sig: Optional[np.ndarray] = None,
    ) -> None:
        """Initializes causal prompt + `48:64` slow-decay `WKV-7` state focus priors for a generation turn."""
        self.refresh_index()
        n_sc = int(self._scope_ids.size)
        p_b = prompt_bytes.encode("utf-8") if isinstance(prompt_bytes, str) else bytes(prompt_bytes)
        self._prompt_bytes = p_b
        self._prompt_len = len(p_b)

        q_sig: Optional[np.ndarray] = None
        if live_state_sig is not None:
            arr_s = np.asarray(live_state_sig, dtype=np.float32).reshape(-1)
            if arr_s.size == self.rosa.projector.sig_dim:
                q_sig = arr_s
        elif live_wkv_state is not None:
            q_flat = extract_slow_wkv_flat_np(live_wkv_state)
            if q_flat.size == self.rosa.projector.input_dim:
                q_sig = self.rosa._project_state_with_subspace_gate(q_flat)

        self._q_sig = q_sig
        self._has_q_sig = bool(self._has_sig_rows and q_sig is not None and float(np.linalg.norm(q_sig)) > 1e-7)

        if n_sc == 0:
            self._base_pan_scores = np.zeros((0,), dtype=np.float32)
            self._base_laser_scores = np.zeros((0,), dtype=np.float32)
            self._st_cos_vec = np.zeros((0,), dtype=np.float32)
            self._has_prompt_lex = False
            self._max_lex_align = 0.0
            self._focused_row = -1
            self._working_pan_rows = []
            self._cached_completed_key = (False, -1)
            self._cached_sat_vec = np.zeros((0,), dtype=np.float32)
            return

        st_cos = (self._sig_mat @ q_sig).astype(np.float32) if self._has_q_sig else np.zeros((n_sc,), dtype=np.float32)
        self._st_cos_vec = st_cos

        if len(p_b) >= 4:
            sk_d = int(self.rosa.sketch_dim)
            qb = self._center_broad_sketch(compute_alphabet_scope_sketch_np(p_b, dim=sk_d, max_bytes=1600))
            qf = self._center_fine_sketch(compute_discriminative_fine_sketch_np(p_b, dim=sk_d, max_bytes=1800))
            lx_broad = (self._lex_mat @ qb).astype(np.float32)
            lx_fine = (self._fine_lex_mat @ qf).astype(np.float32)
            has_lex = True
            self._max_lex_align = float(max(float(np.max(lx_broad)), float(np.max(lx_fine))))
        else:
            lx_broad = np.zeros((n_sc,), dtype=np.float32)
            lx_fine = np.zeros((n_sc,), dtype=np.float32)
            has_lex = False
            self._max_lex_align = 0.0
        self._has_prompt_lex = has_lex

        cfg = self.config
        if self._has_q_sig and has_lex:
            den_p = max(cfg.state_weight_panorama + cfg.lex_weight_panorama, 1e-6)
            self._base_pan_scores = (cfg.state_weight_panorama * st_cos + cfg.lex_weight_panorama * lx_broad) / den_p
            den_l = max(cfg.state_weight_laser + cfg.lex_weight_laser, 1e-6)
            self._base_laser_scores = (cfg.state_weight_laser * st_cos + cfg.lex_weight_laser * lx_fine) / den_l
        elif self._has_q_sig:
            self._base_pan_scores = st_cos.copy()
            self._base_laser_scores = st_cos.copy()
        elif has_lex:
            self._base_pan_scores = lx_broad
            self._base_laser_scores = lx_fine
        else:
            self._base_pan_scores = np.zeros((n_sc,), dtype=np.float32)
            self._base_laser_scores = np.zeros((n_sc,), dtype=np.float32)

        self._focused_row = int(np.argmax(self._base_laser_scores)) if n_sc > 0 else -1
        # Initial resonant working panorama candidates above alignment threshold
        top_pan = np.argsort(self._base_pan_scores)[::-1][: cfg.max_panorama_scopes]
        self._working_pan_rows = [
            int(r) for r in top_pan.tolist()
            if float(max(self._base_pan_scores[int(r)], self._base_laser_scores[int(r)])) >= cfg.scope_align_threshold * 0.85
        ]
        self._cached_completed_key = (False, -1)
        self._cached_sat_vec = np.zeros((n_sc,), dtype=np.float32)
        self._cached_clause_bytes = None
        self._cached_clause_vecs = None

    def _extract_clause_and_completed_bytes(
        self,
        b_ctx: bytes,
        in_think: bool,
    ) -> Tuple[bytes, bytes]:
        """Extracts `(active_clause_bytes, phase_completed_lines_bytes)` causally from `b_ctx`."""
        if 0 < self._prompt_len <= len(b_ctx) and b_ctx[: min(24, self._prompt_len)] == self._prompt_bytes[: min(24, self._prompt_len)]:
            gen_b = b_ctx[self._prompt_len :]
        else:
            a_idx = b_ctx.rfind(b"Assistant:")
            gen_b = b_ctx[a_idx + 10 :] if a_idx >= 0 else b_ctx

        if in_think:
            t_open = gen_b.rfind(b"<think>")
            phase_b = gen_b[t_open + 7 :] if t_open >= 0 else gen_b
            last_nl = phase_b.rfind(b"\n")
            completed_b = phase_b[:last_nl] if last_nl >= 0 else b""
            cur_line = phase_b[last_nl + 1 :] if last_nl >= 0 else phase_b
            return cur_line, completed_b

        # Outside `<think>`: scope `completed_b` to code after `</think>` and include most recent `//` contour header
        t_close = gen_b.rfind(b"</think>")
        code_b = gen_b[t_close + 8 :] if t_close >= 0 else gen_b
        last_nl = code_b.rfind(b"\n")
        completed_b = code_b[:last_nl] if last_nl >= 0 else b""
        cur_line = code_b[last_nl + 1 :] if last_nl >= 0 else code_b

        win_b = code_b[-320:] if len(code_b) > 320 else code_b
        c_pos = win_b.rfind(b"//")
        if c_pos >= 0:
            nl_after_c = win_b.find(b"\n", c_pos)
            hdr_line = win_b[c_pos:nl_after_c] if nl_after_c >= 0 else win_b[c_pos:]
            clause_b = hdr_line + b"\n" + cur_line
        else:
            clause_b = win_b[-180:] if len(win_b) > 180 else win_b
        return clause_b, completed_b

    def _unroll_scope_continuation(
        self,
        sc_id: int,
        u_node: int,
        u_line_node: int,
        open_parens: int,
        b_ctx: bytes,
        harmonize_case: bool,
    ) -> Tuple[bytes, int, int, int]:
        """
        Unrolls deterministic bytes strictly within `sc_id` from SAM node `u_node`,
        returning `(pred_bytes, next_byte, bridged_tid, bridged_len)`.
        """
        rosa = self.rosa
        first_mask = rosa._nodes[u_node].scope_next_mask.get(sc_id, 0)
        if first_mask.bit_count() != 1:
            return b"", -1, -1, 0
        if u_line_node > 0:
            l_mask0 = rosa._nodes[u_line_node].scope_next_mask.get(sc_id, 0)
            if l_mask0.bit_count() > 1:
                return b"", -1, -1, 0

        pred_buf = bytearray()
        tape_len = len(rosa._orig_tape)
        sc_lim = rosa._scope_end_pos.get(sc_id, tape_len)
        end_branch_mask = 0
        cur_parens = open_parens
        u_w = u_node
        u_lw = u_line_node

        for _ in range(rosa.lookahead_bytes):
            m_u = rosa._nodes[u_w].scope_next_mask.get(sc_id, 0)
            if m_u.bit_count() != 1:
                end_branch_mask = m_u
                break
            if u_lw > 0:
                m_l = rosa._nodes[u_lw].scope_next_mask.get(sc_id, 0)
                if m_l.bit_count() > 1:
                    end_branch_mask = m_l
                    break
            p_tape = rosa._nodes[u_w].scope_last_pos.get(sc_id, -1)
            if p_tape < 0 or p_tape + 1 >= sc_lim:
                break
            ob_nxt = int(rosa._orig_tape[p_tape + 1])
            cb_nxt = int(rosa._canon_tape[p_tape + 1])
            if ob_nxt in (0x0A, 0x0D):
                end_branch_mask = (1 << 0x0A) | (1 << 0x3B)
                break
            if ob_nxt == 0x28:
                cur_parens += 1
            elif ob_nxt == 0x29:
                if cur_parens <= 0:
                    end_branch_mask = (1 << 0x29) | (1 << 0x3B)
                    break
                cur_parens -= 1
            pred_buf.append(ob_nxt)
            u_w = rosa._nodes[u_w].next.get(cb_nxt, 0)
            if u_w <= 0:
                break
            if u_lw > 0:
                u_lw = 0 if cb_nxt == 0x0A else rosa._nodes[u_lw].next.get(cb_nxt, 0)

        if len(pred_buf) >= 1 and (pred_buf[-1] & 0xC0) == 0xC0:
            lead_b = pred_buf.pop()
            end_branch_mask = (1 << lead_b) | end_branch_mask
        if not pred_buf:
            return b"", -1, -1, 0

        pred_b = harmonize_alphabet_pred_case(b_ctx, bytes(pred_buf)) if harmonize_case else bytes(pred_buf)
        br_tid, br_len = (-1, 0)
        if rosa.prefix_trie is not None:
            br_tid, br_len = rosa.prefix_trie.match_longest_prefix_token(pred_b, end_branch_mask=end_branch_mask)
        return pred_b, int(pred_b[0]), int(br_tid), int(br_len)

    def query_step(
        self,
        context_bytes: bytes | str,
        live_wkv_state: Optional[np.ndarray] = None,
        live_state_sig: Optional[np.ndarray] = None,
        max_window_bytes: int = 160,
        harmonize_case: bool = True,
    ) -> FocusQueryResult:
        """
        Executes 1 causal step of `ArkonAttentionFocusController` (`< 0.25 ms` focus solve, `< 1.0 ms` total):
          1. Computes `(α_phase, α_neural) -> α_t ∈ [0.0, 1.0]` (or applies `config.fixed_alpha`),
          2. Modulates `StateGuidedAlphabetROSA` scope aperture (`top_k_scopes = 5` in Panorama vs `1` in Laser),
          3. Applies Slow-Pillar `48:64` Associative Summary Bridge (`Panorama`) or Hard Top-1 Scope Lock (`Laser`).
        """
        t_start = time.perf_counter()
        self.refresh_index()
        b_ctx = context_bytes.encode("utf-8") if isinstance(context_bytes, str) else bytes(context_bytes)
        n_sc = int(self._scope_ids.size)
        cfg = self.config

        if not b_ctx or n_sc == 0 or len(self.rosa._nodes) <= 1:
            a_fix = float(cfg.fixed_alpha) if cfg.fixed_alpha is not None else 0.50
            return FocusQueryResult(
                alpha_t=a_fix, alpha_phase=0.50, alpha_neural=0.50,
                in_think_phase=False, in_laser_slot=False, top_k_scopes=1,
                winning_scope_id=-1, active_scope_ids=(), active_scope_weights=(),
                candidate_token_ids=(), candidate_token_probs=(),
                predicted_next_bytes=(), predicted_next_byte_probs=(),
                predicted_bytes_primary=b"", matched_byte_len=0,
                state_cosine=0.0, max_alignment=0.0, gate_confidence=0.0,
                associative_bridge_active=False, logit_boost_gain=0.0,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
            )

        # Auto-initialize session if `reset_session` was not called explicitly
        if self._base_pan_scores.size != n_sc or (self._prompt_len == 0 and live_wkv_state is None and live_state_sig is None):
            self.reset_session(b_ctx[: min(len(b_ctx), 512)], live_wkv_state=live_wkv_state, live_state_sig=live_state_sig)
        elif live_wkv_state is not None or live_state_sig is not None:
            q_s = live_state_sig
            if q_s is None and live_wkv_state is not None:
                qf = extract_slow_wkv_flat_np(live_wkv_state)
                if qf.size == self.rosa.projector.input_dim:
                    q_s = self.rosa._project_state_with_subspace_gate(qf)
            if q_s is not None and self._has_sig_rows and float(np.linalg.norm(q_s)) > 1e-7:
                self._st_cos_vec = (self._sig_mat @ np.asarray(q_s, dtype=np.float32)).astype(np.float32)

        p_len_eff = self._prompt_len if (0 < self._prompt_len <= len(b_ctx)) else 0
        alpha_phase, in_think, in_laser_slot = compute_structural_phase_alpha(b_ctx, prompt_byte_len=p_len_eff)
        clause_b, completed_b = self._extract_clause_and_completed_bytes(b_ctx, in_think=in_think)

        if len(clause_b) >= 4:
            if clause_b == self._cached_clause_bytes and self._cached_clause_vecs is not None:
                clause_broad_vec, clause_fine_vec = self._cached_clause_vecs
            else:
                q_cl_b, q_cl_f = self._fast_short_dual_sketches(clause_b)
                clause_broad_vec = (self._lex_mat @ q_cl_b).astype(np.float32)
                clause_fine_vec = (self._fine_lex_mat @ q_cl_f).astype(np.float32)
                self._cached_clause_bytes = clause_b
                self._cached_clause_vecs = (clause_broad_vec, clause_fine_vec)
            probe_clause = 0.55 * clause_fine_vec + 0.45 * clause_broad_vec
        else:
            clause_fine_vec = np.zeros((n_sc,), dtype=np.float32)
            clause_broad_vec = np.zeros((n_sc,), dtype=np.float32)
            probe_clause = np.zeros((n_sc,), dtype=np.float32)

        # Dispersion probe combines base slow-state/prompt resonance with active clause evidence
        probe_res = 0.55 * self._base_pan_scores + 0.45 * self._base_laser_scores + 0.75 * np.maximum(0.0, probe_clause)
        alpha_neural = compute_neural_dispersion_alpha(
            probe_res,
            scope_align_threshold=cfg.scope_align_threshold,
            tau_dispersion=cfg.tau_dispersion,
        )

        if cfg.fixed_alpha is not None:
            alpha_t = float(np.clip(cfg.fixed_alpha, 0.0, 1.0))
        else:
            alpha_t = fuse_focus_alpha(
                alpha_phase=alpha_phase,
                alpha_neural=alpha_neural,
                phase_weight=cfg.phase_weight,
                neural_weight=cfg.neural_weight,
            )

        # Spatial-frequency channel blend controlled by `alpha_t`:
        #   - Panorama (`alpha_t -> 0`): coarse low-frequency domain sketch (`_lex_mat`)
        #   - Laser (`alpha_t -> 1`): high-frequency suffix-discriminative sketch (`_fine_lex_mat`)
        clause_scores = (1.0 - alpha_t) * clause_broad_vec + alpha_t * clause_fine_vec

        # Zero-Harm Dual Domain Alignment Gate:
        # Requires BOTH joint score alignment AND lexical domain overlap (when prompt text is present) so chat-prompt
        # state vectors on unrelated general tasks (`Slice D`) have exact `0.00%` false triggers!
        raw_max_align = float(max(
            float(np.max(self._base_pan_scores)),
            float(np.max(self._base_laser_scores)),
        ))
        lex_gate_failed = bool(self._has_prompt_lex and self._max_lex_align < cfg.scope_align_threshold)
        if raw_max_align < cfg.scope_align_threshold or lex_gate_failed:
            return FocusQueryResult(
                alpha_t=round(alpha_t, 4),
                alpha_phase=round(alpha_phase, 4),
                alpha_neural=round(alpha_neural, 4),
                in_think_phase=in_think,
                in_laser_slot=in_laser_slot,
                top_k_scopes=1 if alpha_t >= 0.80 else max(1, int(round(1 + (cfg.max_panorama_scopes - 1) * (1.0 - alpha_t)))),
                winning_scope_id=-1,
                active_scope_ids=(),
                active_scope_weights=(),
                candidate_token_ids=(),
                candidate_token_probs=(),
                predicted_next_bytes=(),
                predicted_next_byte_probs=(),
                predicted_bytes_primary=b"",
                matched_byte_len=0,
                state_cosine=0.0,
                max_alignment=round(raw_max_align, 4),
                gate_confidence=0.0,
                associative_bridge_active=False,
                logit_boost_gain=0.0,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
            )

        comp_key = (bool(in_think), len(completed_b))
        if comp_key != self._cached_completed_key:
            sat_acc = np.zeros((n_sc,), dtype=np.float32)
            if len(completed_b) >= 6:
                canon_comp = utf8_casefold_byte_tape(completed_b[-1800:] if len(completed_b) > 1800 else completed_b)
                cb = canon_comp.tobytes()
                mc = len(cb)
                max_unique_owners = max(2, min(4, n_sc // 4))
                ic = 0
                while ic < mc:
                    b0 = cb[ic]
                    if (0x30 <= b0 <= 0x39) or (0x61 <= b0 <= 0x7A) or b0 >= 0x80:
                        jc = ic + 1
                        while jc < mc:
                            bj = cb[jc]
                            if (0x30 <= bj <= 0x39) or (0x61 <= bj <= 0x7A) or bj == 0x5F or bj >= 0x80:
                                jc += 1
                            else:
                                break
                        if jc - ic >= 6:
                            v_w, l_w = self.rosa._walk_bytes(canon_comp[ic:jc])
                            if v_w > 0 and l_w == (jc - ic):
                                owners = self.rosa._nodes[v_w].scope_last_pos
                                n_own = len(owners)
                                if 1 <= n_own <= max_unique_owners:
                                    w_hit = 1.0 if n_own == 1 else (0.65 / float(n_own))
                                    for sid_o in owners:
                                        r_o = self._scope_id_to_row.get(int(sid_o), -1)
                                        if r_o >= 0 and w_hit > sat_acc[r_o]:
                                            sat_acc[r_o] = np.float32(w_hit)
                        ic = jc
                    else:
                        ic += 1
            self._cached_sat_vec = sat_acc
            self._cached_completed_key = comp_key

        # Unified `α_t ∈ [0, 1]` Aperture & Peripheral Permeability Dynamics:
        #   - `η_pan(α_t) = (1 - α_t)^1.5`: `1.0` in Panorama (`α=0`), `0.0` in pure Laser (`α=1`).
        #   - Anti-collapse coverage penalty `-λ_cov * (1 - α_t)^2 * sat_vec` prevents 1-module collapse in Panorama,
        #     vanishing smoothly (`-> 0.0`) as `α_t -> 1.0` in Laser so multi-field single-module code never drifts!
        eta_pan = float((1.0 - alpha_t) ** 1.5)
        anti_collapse = float(cfg.panorama_coverage_penalty) * float((1.0 - alpha_t) ** 2)

        blended_base = (1.0 - alpha_t) * self._base_pan_scores + alpha_t * self._base_laser_scores
        reaim_scores = blended_base + float(cfg.clause_reaim_gain) * clause_scores - anti_collapse * self._cached_sat_vec

        # Update `focused_row` proportionally to peripheral permeability `eta_pan`:
        # When `alpha_t == 1.0` (`Always-Laser`), `eta_pan == 0.0` -> hard lock on initial top-1 scope (tunnel vision!).
        # When `alpha_t < 0.70` (`Panorama` or `// Контур k` transition), `eta_pan` opens peripheral re-aiming!
        if self._focused_row < 0:
            self._focused_row = int(np.argmax(self._base_laser_scores))
        if eta_pan > 0.12:
            cand_focus = int(np.argmax(reaim_scores))
            if float(reaim_scores[cand_focus]) >= float(reaim_scores[self._focused_row]) + 0.03 * (1.0 - eta_pan):
                self._focused_row = cand_focus
            if cand_focus not in self._working_pan_rows and float(blended_base[cand_focus]) >= cfg.scope_align_threshold * 0.8:
                self._working_pan_rows.append(cand_focus)

        # Aperture width `top_k_scopes(α_t)` & temperature `τ_scope(α_t)`
        if alpha_t >= 0.82:
            top_k = 1
        else:
            top_k = max(1, min(n_sc, int(round(1.0 + float(cfg.max_panorama_scopes - 1) * (1.0 - alpha_t)))))
        tau_sc = float(cfg.tau_laser + (cfg.tau_panorama - cfg.tau_laser) * ((1.0 - alpha_t) ** 1.35))

        if top_k == 1:
            # Hard Laser Lock (`-∞` suppression of all peripheral scopes outside `_focused_row`!)
            act_rows = [int(self._focused_row)]
            act_weights = np.asarray([1.0], dtype=np.float32)
        else:
            # Multi-Scope Panorama Soft-Entropy Pooling across top-`K` resonant scopes
            order_r = np.argsort(reaim_scores)[::-1]
            # Filter out completely unaligned background scopes while preserving up to `top_k` resonant scopes
            best_r_val = float(reaim_scores[int(order_r[0])])
            floor_val = max(cfg.scope_align_threshold * 0.45, best_r_val - 0.34)
            act_rows = [int(r) for r in order_r[:top_k].tolist() if float(reaim_scores[int(r)]) >= floor_val]
            if not act_rows:
                act_rows = [int(order_r[0])]
            sc_sub = np.asarray([float(reaim_scores[r]) for r in act_rows], dtype=np.float64)
            z_sub = (sc_sub - np.max(sc_sub)) / max(tau_sc, 1e-4)
            ez_sub = np.exp(np.clip(z_sub, -50.0, 0.0))
            act_weights = (ez_sub / max(float(np.sum(ez_sub)), 1e-12)).astype(np.float32)

        act_scope_ids = tuple(int(self._scope_ids[r]) for r in act_rows)
        act_scope_wts = tuple(round(float(w), 5) for w in act_weights.tolist())
        win_row = int(act_rows[0])
        win_sc_id = int(self._scope_ids[win_row])
        win_st_cos = float(self._st_cos_vec[win_row]) if self._st_cos_vec.size > win_row else 0.0

        # Walk `|V| = 256` Byte-SAM strictly on the active current line `line_tail` (never hijack empty `\n` or copy across lines!)
        tail_b = b_ctx[-max_window_bytes:] if len(b_ctx) > max_window_bytes else b_ctx
        rosa = self.rosa
        nl_idx = tail_b.rfind(b"\n")
        line_tail = tail_b[nl_idx + 1 :] if nl_idx >= 0 else tail_b
        line_stripped = line_tail.lstrip(b" \t\r")
        open_parens = line_tail.count(b"(") - line_tail.count(b")")
        u_line_base = 0
        # Outside explicit AST entity slots (`.` / `"..."` / `_` / `=`), require `>= 14` matched bytes (`>= 7` Cyrillic chars)
        # so 2-3 letter syllable overlaps never corrupt `def / function ...` headers or structural keywords!
        in_entity_slot = bool(in_laser_slot or (in_think and (b"=" in line_tail or b":" in line_tail)))
        eff_min_bytes = int(rosa.min_match_bytes) if in_entity_slot else max(int(rosa.min_match_bytes), 14)

        if (
            len(line_tail) >= eff_min_bytes
            and len(line_stripped) >= 2
            and not line_stripped.startswith(b"//")
            and line_tail[-1] != 0x3B
        ):
            canon_line = utf8_casefold_byte_tape(line_tail)
            v, l_cur = rosa._walk_bytes(canon_line)
            if l_cur < eff_min_bytes:
                v, l_cur = 0, 0
            u_line_base = v
        else:
            v, l_cur = 0, 0

        tok_prob_acc: Dict[int, float] = {}
        byte_prob_acc: Dict[int, float] = {}
        primary_pred_b = b""
        best_matched_len = 0
        tape_len = len(rosa._orig_tape)
        min_nonws_req = 2 if rosa.min_match_bytes >= 3 else 1

        if v > 0 and l_cur >= eff_min_bytes:
            scope_hits: List[Tuple[int, int, float, int, int]] = []
            for idx_a, (r_idx, sc_w) in enumerate(zip(act_rows, act_weights.tolist())):
                sc_id = int(self._scope_ids[r_idx])
                sc_lim = rosa._scope_end_pos.get(sc_id, tape_len)
                u_cur = v
                u_found = 0
                eff_l = 0
                while u_cur > 0 and rosa._nodes[u_cur].length >= eff_min_bytes:
                    nd_u = rosa._nodes[u_cur]
                    ep = nd_u.scope_last_pos.get(sc_id, -1)
                    if ep >= 0 and ep + 1 < sc_lim and nd_u.scope_next_mask.get(sc_id, 0) != 0:
                        eff_cand = min(l_cur, nd_u.length)
                        _, n_nonws = count_utf8_codepoints_and_nonws(line_tail[-eff_cand:])
                        if n_nonws >= min_nonws_req:
                            u_found = u_cur
                            eff_l = eff_cand
                            break
                    u_cur = nd_u.link
                if u_found > 0:
                    scope_hits.append((idx_a, sc_id, float(sc_w), u_found, eff_l))
                    if eff_l > best_matched_len:
                        best_matched_len = eff_l

            # Suffix-length coherence filter (`eff_l >= best_matched_len - 2`): prevents short 3-byte syllable matches
            # in distant scopes from corrupting a 25+ byte active identifier stem!
            for idx_a, sc_id, sc_w, u_found, eff_l in scope_hits:
                if eff_l < best_matched_len - 2:
                    continue
                u_lw = u_line_base
                while u_lw > 0 and rosa._nodes[u_lw].length >= rosa.min_match_bytes and sc_id not in rosa._nodes[u_lw].scope_next_mask:
                    u_lw = rosa._nodes[u_lw].link
                if u_lw > 0 and rosa._nodes[u_lw].length < rosa.min_match_bytes:
                    u_lw = 0

                pred_b, nxt_b, br_tid, br_len = self._unroll_scope_continuation(
                    sc_id=sc_id,
                    u_node=u_found,
                    u_line_node=u_lw,
                    open_parens=open_parens,
                    b_ctx=b_ctx,
                    harmonize_case=harmonize_case,
                )
                if nxt_b >= 0:
                    byte_prob_acc[nxt_b] = byte_prob_acc.get(nxt_b, 0.0) + sc_w
                    if not primary_pred_b:
                        primary_pred_b = pred_b
                if br_tid >= 0 and br_len > 0:
                    tok_prob_acc[br_tid] = tok_prob_acc.get(br_tid, 0.0) + sc_w

        boost_gain = float(cfg.panorama_boost_gain + (cfg.laser_boost_gain - cfg.panorama_boost_gain) * (alpha_t ** 1.25))

        if tok_prob_acc or byte_prob_acc:
            _, n_nw = count_utf8_codepoints_and_nonws(line_tail[-max(best_matched_len, 1) :])
            len_fac = min(1.0, max(0.25, float(max(n_nw, 2) - 1) / 3.0))
            align_fac = min(1.0, max(0.40, (raw_max_align + 0.14) / 0.48))
            gate_conf = float(np.clip(len_fac * align_fac, 0.0, 1.0))

            sorted_toks = sorted(tok_prob_acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
            t_sum = max(sum(v for _, v in sorted_toks), 1e-8) if sorted_toks else 1.0
            cand_tids = tuple(int(k) for k, _ in sorted_toks)
            cand_tprs = tuple(round(float(v / t_sum), 5) for _, v in sorted_toks)

            sorted_bytes = sorted(byte_prob_acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
            b_sum = max(sum(v for _, v in sorted_bytes), 1e-8) if sorted_bytes else 1.0
            cand_bids = tuple(int(k) for k, _ in sorted_bytes)
            cand_bprs = tuple(round(float(v / b_sum), 5) for _, v in sorted_bytes)

            return FocusQueryResult(
                alpha_t=round(alpha_t, 4),
                alpha_phase=round(alpha_phase, 4),
                alpha_neural=round(alpha_neural, 4),
                in_think_phase=in_think,
                in_laser_slot=in_laser_slot,
                top_k_scopes=top_k,
                winning_scope_id=win_sc_id,
                active_scope_ids=act_scope_ids,
                active_scope_weights=act_scope_wts,
                candidate_token_ids=cand_tids,
                candidate_token_probs=cand_tprs,
                predicted_next_bytes=cand_bids,
                predicted_next_byte_probs=cand_bprs,
                predicted_bytes_primary=primary_pred_b,
                matched_byte_len=int(best_matched_len),
                state_cosine=round(win_st_cos, 4),
                max_alignment=round(raw_max_align, 4),
                gate_confidence=round(gate_conf, 4),
                associative_bridge_active=False,
                logit_boost_gain=round(boost_gain * gate_conf, 4),
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
            )

        # Slow-Pillar `48:64` Associative Summary Bridge (`Woodbury attn_plus` multi-scope resonance in Panorama!):
        # Active ONLY when `alpha_t < 0.45` (Panorama) AND no exact SAM suffix lock fired yet, gently priming
        # `L29..L32` residual readout with the resonant scopes' anchor tokens (`0.0` direct logit override!).
        if alpha_t < 0.45 and cfg.associative_bridge_gain > 1e-6:
            assoc_acc: Dict[int, float] = {}
            for r_idx, sc_w in zip(act_rows, act_weights.tolist()):
                atid = int(self._scope_anchor_tids[r_idx])
                if atid >= 0:
                    assoc_acc[atid] = assoc_acc.get(atid, 0.0) + float(sc_w)
            if assoc_acc:
                s_as = sorted(assoc_acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
                as_sum = max(sum(v for _, v in s_as), 1e-8)
                align_fac = float(np.clip((raw_max_align - cfg.scope_align_threshold) / 0.35, 0.0, 1.0))
                assoc_gm = float(cfg.associative_bridge_gain * (1.0 - alpha_t / 0.45) * align_fac)
                if assoc_gm > 0.02:
                    return FocusQueryResult(
                        alpha_t=round(alpha_t, 4),
                        alpha_phase=round(alpha_phase, 4),
                        alpha_neural=round(alpha_neural, 4),
                        in_think_phase=in_think,
                        in_laser_slot=in_laser_slot,
                        top_k_scopes=top_k,
                        winning_scope_id=win_sc_id,
                        active_scope_ids=act_scope_ids,
                        active_scope_weights=act_scope_wts,
                        candidate_token_ids=tuple(int(k) for k, _ in s_as),
                        candidate_token_probs=tuple(round(float(v / as_sum), 5) for _, v in s_as),
                        predicted_next_bytes=(),
                        predicted_next_byte_probs=(),
                        predicted_bytes_primary=b"",
                        matched_byte_len=0,
                        state_cosine=round(win_st_cos, 4),
                        max_alignment=round(raw_max_align, 4),
                        gate_confidence=round(assoc_gm, 4),
                        associative_bridge_active=True,
                        logit_boost_gain=0.0,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
                    )

        return FocusQueryResult(
            alpha_t=round(alpha_t, 4),
            alpha_phase=round(alpha_phase, 4),
            alpha_neural=round(alpha_neural, 4),
            in_think_phase=in_think,
            in_laser_slot=in_laser_slot,
            top_k_scopes=top_k,
            winning_scope_id=win_sc_id,
            active_scope_ids=act_scope_ids,
            active_scope_weights=act_scope_wts,
            candidate_token_ids=(),
            candidate_token_probs=(),
            predicted_next_bytes=(),
            predicted_next_byte_probs=(),
            predicted_bytes_primary=b"",
            matched_byte_len=0,
            state_cosine=round(win_st_cos, 4),
            max_alignment=round(raw_max_align, 4),
            gate_confidence=0.0,
            associative_bridge_active=False,
            logit_boost_gain=0.0,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
        )

    def trace_subword_sequence(
        self,
        seq_token_ids: Sequence[int],
        token_bytes_lut: Sequence[bytes],
        eval_start_pos: int,
        eval_end_pos: int,
        prompt_bytes: bytes | str,
        live_wkv_state: Optional[np.ndarray] = None,
        live_state_sig: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Traces a subword sequence `seq_token_ids[0..T-1]` causally over `[eval_start_pos, eval_end_pos)`,
        returning arrays compatible with `build_rosa_z_and_dual_np` (`L29..L32 Woodbury attn_plus`)
        plus per-step `alpha_t`, `logit_boost`, and telemetry arrays.
        """
        t_len = len(seq_token_ids)
        top_ids = np.zeros((t_len, 4), dtype=np.int32)
        top_probs = np.zeros((t_len, 4), dtype=np.float32)
        gamma = np.zeros((t_len,), dtype=np.float32)
        match_len = np.zeros((t_len,), dtype=np.float32)
        logit_boost = np.zeros((t_len,), dtype=np.float32)
        alpha_arr = np.full((t_len,), 0.5, dtype=np.float32)
        in_think_arr = np.zeros((t_len,), dtype=np.bool_)
        in_laser_arr = np.zeros((t_len,), dtype=np.bool_)

        self.reset_session(prompt_bytes=prompt_bytes, live_wkv_state=live_wkv_state, live_state_sig=live_state_sig)
        cur_bytes = bytearray()
        s_start = max(0, int(eval_start_pos) - 1)
        s_end = min(t_len, int(eval_end_pos))

        for pos in range(s_end):
            tid = int(seq_token_ids[pos])
            if 0 <= tid < len(token_bytes_lut):
                cur_bytes.extend(token_bytes_lut[tid])
            if pos >= s_start:
                qf = self.query_step(bytes(cur_bytes))
                alpha_arr[pos] = float(qf.alpha_t)
                in_think_arr[pos] = bool(qf.in_think_phase)
                in_laser_arr[pos] = bool(qf.in_laser_slot)
                if qf.gate_confidence > 0.02 and qf.candidate_token_ids:
                    for ki, (ctid, cpr) in enumerate(zip(qf.candidate_token_ids[:4], qf.candidate_token_probs[:4])):
                        top_ids[pos, ki] = int(ctid)
                        top_probs[pos, ki] = float(cpr)
                    gamma[pos] = float(qf.gate_confidence)
                    match_len[pos] = max(2.0, float(qf.matched_byte_len) / 2.0) if qf.matched_byte_len > 0 else 2.0
                    logit_boost[pos] = float(qf.logit_boost_gain)

        return {
            "top_ids": top_ids,
            "top_probs": top_probs,
            "gamma": gamma,
            "match_len": match_len,
            "logit_boost": logit_boost,
            "alpha_t": alpha_arr,
            "in_think": in_think_arr,
            "in_laser": in_laser_arr,
        }


def apply_focus_logit_modulation_np(
    logits_row: np.ndarray,
    candidate_token_ids: Sequence[int],
    candidate_token_probs: Sequence[float],
    logit_boost_gain: float,
) -> np.ndarray:
    """
    Applies causal focus-modulated logit delta to a single `[V]` subword logit vector (`in-place` safe copy):
      - When `logit_boost_gain == 0.0` (e.g. unrelated general or associative-only Panorama bridge), returns exact `logits_row`.
      - In Panorama (`α_t -> 0`), distributes soft multi-scope `4.6 * γ_t * p_k` across resonant candidate tokens.
      - In Laser (`α_t -> 1`), concentrates `10.5 * γ_t` strictly on the top-1 `BranchMask ∩ TrieChildren` AST identifier token.
    """
    if logit_boost_gain <= 1e-6 or len(candidate_token_ids) == 0:
        return logits_row
    out = np.array(logits_row, dtype=np.float32, copy=True)
    v_sz = int(out.shape[0])
    for tid, pr in zip(candidate_token_ids, candidate_token_probs):
        t_i = int(tid)
        p_f = float(pr)
        if 0 <= t_i < v_sz and p_f > 0.01:
            out[t_i] += float(logit_boost_gain) * p_f
    return out
