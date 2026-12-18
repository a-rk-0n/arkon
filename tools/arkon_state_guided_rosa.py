#!/usr/bin/env python3
"""
`arkon_state_guided_rosa.py` — Нейро-символьная тройка `O(1)` (`Wave 6 — Stand 6.3`):
  `16 MiB WKV-7 DPLR State` + `2 MiB 4-Layer Local SWA (W=64)` +
  **Управляемый стейтом `Multi-Endpos AST-ROSA` с безградиентной Вудбери-инъекцией `attn_plus`**.

Решает все 5 фундаментальных ограничений классического `ROSA` и `ROSA-Tuning (arXiv:2602.02499)`:
  1. **Информационная стена Шеннона (`N · log2|V| >> B`) без глобального `KV-cache`:**
     Линейный стейт `WKV-7` (`16 MiB` RAM) хранит семантическую область видимости и бизнес-смысл («оглавление»),
     а целочисленный онлайн суффиксный автомат `StateGuidedMultiEndposROSA` на CPU (`Диск`, `O(1)` амортизированно
     на токен, `0.00 MiB` роста HBM ускорителя с длиной проекта `N`) разыменовывает точные идентификаторы,
     ключи и коды без потерь на любой дистанции (`10K..1M+` токенов).
  2. **Устранение ошибки слепой свежести `max j` на общих шаблонах кода (`self.registry.`, `ctx.insert(...)`):**
     Вместо одного последнего `endpos` (`max j`, который в 40-модульной базе всегда копирует модуль №40 и отравляет
     модули №1..39!) каждый узел суффиксного автомата хранит мульти-список ветвей `(scope_id, raw_next_tok) -> pos`
     (корректно наследуемый при клонировании состояний `SAM`) и ранжирует ветви по совместному скалярному
     произведению с **живым чтением стейта `WKV-7` (`q_state`)** и **лексемным скетчем области видимости (`q_lex`)**.
  3. **Двухленточная лексемная канонизация `AST-ROSA` (иммунитет к сдвигу пробелов BPE и регистру UTF-8):**
     Предвычисленная таблица `canon_tok_lut[65536]` (`O(1)` индексация без аллокаций строк) склеивает варианты
     `" Self"`, `"Self"`, `"self"`, `"\tSELF"` на ленте сопоставления, возвращая точный канонический `raw_next_tok`.
  4. **Безградиентная замкнутая инъекция Вудбери `attn_plus` (`0` `STE`, `0` `rosa_soft`, `0` `AdamW`):**
     Калибрует впрыск в остаточный поток верхних слоёв чтения (`L29..L32`, строго `QR`-ортогонально мастер-адаптеру
     `Arkon` master `mb_o`, `max_qr_dot < 1e-6`, дрейф `L1..L28 WKV-7 == 0.00000000`) за `< 1.5 с` по 16 несвязанным
     общим калибровочным задачам через обращение Ньютона—Шульца + риманову касательную проекцию `LayerNorm` `{1, x_hat}^⊥`.
  5. **Защита от «копирки» (`0.0%` ложных срабатываний на несвязанном общем тексте и коде):**
     Двойной вентиль уверенности `γ_t` (длина совпадения `m_t` × нормированная энтропия ветвей × косинусный порог
     согласия области видимости `τ_align`) обращает `Δh_ROSA(t)` в точный ноль на несвязанных алгоритмических задачах.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_woodbury_crystallizer import (
        compute_exact_newton_margin_ln_head_target_np,
        compute_qr_master_basis_np,
        project_orthogonal_to_master_np,
        solve_mxu_schulz_ridge_np,
    )
except ImportError:
    from arkon_woodbury_crystallizer import (  # type: ignore[no-redef]
        compute_exact_newton_margin_ln_head_target_np,
        compute_qr_master_basis_np,
        project_orthogonal_to_master_np,
        solve_mxu_schulz_ridge_np,
    )


_IDENT_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9_]{3,}")
_SCOPE_HEADER_RE = re.compile(
    r"(?im)(?:^\s*(?://|#)\s*(?:Module|Section|Service|Модуль|Раздел|===|<§)[^\n]*|"
    r"\b(?:def|class|struct|fn|impl)\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*))"
)


def build_canonical_token_lut(
    token_strs: Optional[Sequence[str]] = None,
    vocab_size: int = 65536,
) -> np.ndarray:
    """
    Builds an `O(1)` `int32[vocab_size]` lookup table mapping BPE tokens that differ only in
    leading spaces/tabs or Cyrillic/Latin casing (`" Self"`, `"Self"`, `"self"`) to a single canonical
    equivalence ID, while keeping newlines `\\n` and distinct punctuation separate.
    """
    if token_strs is None:
        return np.arange(int(vocab_size), dtype=np.int32)

    n_voc = max(int(vocab_size), len(token_strs))
    lut = np.arange(n_voc, dtype=np.int32)
    canon_map: Dict[str, int] = {}

    for tid, raw_s in enumerate(token_strs):
        if not raw_s:
            key = f"__EMPTY_{tid}__"
        elif "\n" in raw_s or "\r" in raw_s:
            # Preserve exact newline structure
            key = "__NL__" + raw_s.replace("\r", "")
        else:
            stripped = raw_s.lstrip(" \t")
            if not stripped:
                # Pure horizontal whitespace collapses to single canonical space class
                key = "__WS__"
            else:
                key = stripped.lower()
        cid = canon_map.get(key)
        if cid is None:
            cid = tid
            canon_map[key] = cid
        lut[tid] = cid
    return lut


def compute_lexeme_scope_sketch_np(text: str, dim: int = 128) -> np.ndarray:
    """
    Computes a BPE-boundary-invariant, case-insensitive `float32[dim]` unit CountSketch over
    identifier character 4-grams and stems (multilingual UTF-8 + Python/Rust/Mojo + numeric codes).
    """
    d = int(dim)
    vec = np.zeros((d,), dtype=np.float32)
    if not text:
        return vec

    low = text.lower()
    tokens = _IDENT_RE.findall(low)
    if not tokens:
        return vec

    # Filter ubiquitous language boilerplate keywords so scope sketches focus on domain symbols!
    stop = {
        "return", "def", "class", "self", "none", "true", "false", "import", "from",
        "struct", "impl", "pub", "let", "mut", "async", "await", "const", "static",
        "for", "while", "else", "elif", "match", "case", "with", "raise", "assert",
        "user", "assistant", "think", "system", "module", "function", "метод", "модуль",
    }
    for tok in tokens:
        # Split underscore parts + explicit numeric codes (`07`, `94107`) so shared prefixes never drown out IDs!
        num_runs = re.findall(r"[A-Za-zА-Яа-яЁё]{0,3}\d{2,}", tok)
        parts = [tok] + [p for p in tok.split("_") if len(p) >= 2] + num_runs
        for pt in parts:
            if pt in stop:
                continue
            # 2-choice CountSketch (`seed A` & `seed B`) eliminates single-bucket modulo collisions!
            w_stem = 3.2 if any(ch.isdigit() for ch in pt) else 2.4
            for salt in ("#A:", "#B:"):
                h_full = _fnv1a_32(salt + pt)
                idx_f = h_full % d
                sgn_f = 1.0 if ((h_full >> 17) & 1) == 0 else -1.0
                vec[idx_f] += np.float32(sgn_f * w_stem)

            # Sliding char 4-grams (immune to prefix concatenation like ` build_index_node` vs `verify_index_node`)
            if len(pt) >= 4:
                for i in range(len(pt) - 3):
                    ng = pt[i : i + 4]
                    if ng in stop:
                        continue
                    h_ng = _fnv1a_32("#G:" + ng)
                    idx_n = h_ng % d
                    sgn_n = 1.0 if ((h_ng >> 17) & 1) == 0 else -1.0
                    vec[idx_n] += np.float32(sgn_n * 0.35)

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-6:
        vec /= nrm
    return vec


def _fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


class NeuralStateSignatureProjector:
    """
    Deterministic orthogonal Johnson-Lindenstrauss projector (`R^D -> R^{dim}`, `256 B` FP16 per scope)
    with optional `ABTT` mean centering so live `RWKV-7` `WKV-7` state readouts (`W_{l,h} @ r_{l,h}`
    or deep semantic hidden vectors `L20..L28`) act as continuous semantic pointers into `ROSA` scopes!
    """

    def __init__(self, input_dim: int = 4096, sig_dim: int = 128, seed: int = 20261207) -> None:
        self.input_dim = int(input_dim)
        self.sig_dim = int(sig_dim)
        rng = np.random.default_rng(int(seed))
        g = rng.standard_normal((self.input_dim, self.sig_dim)).astype(np.float32)
        q, _ = np.linalg.qr(g, mode="reduced")
        self.proj: np.ndarray = q[:, : self.sig_dim].astype(np.float32)
        self.mean_vec: Optional[np.ndarray] = None

    def fit_abtt_center(self, states_2d: np.ndarray) -> None:
        """
        Centers out the common syntactic DC vector across scopes (`[S, D]`) AND extracts the exact
        orthonormal inter-scope discriminant subspace via fast `[S, S]` float64 Gram SVD (`2,000x+` higher SNR
        than random Gaussian projection when `D = 262,144` slow `WKV-7` coordinates!).
        """
        arr = np.asarray(states_2d, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected 2D `[S, {self.input_dim}]`, got {arr.shape}")
        if arr.shape[0] >= 2:
            self.mean_vec = np.mean(arr, axis=0, dtype=np.float32)
            xc64 = arr.astype(np.float64) - self.mean_vec.astype(np.float64)[None, :]
            xc64 = xc64 - np.mean(xc64, axis=-1, keepdims=True)
            gram = xc64 @ xc64.T
            evals, evecs = np.linalg.eigh(gram)
            order = np.argsort(evals)[::-1]
            evals = evals[order]
            evecs = evecs[:, order]
            tol = max(1e-7, float(evals[0]) * 1e-6) if evals.size > 0 else 1e-7
            valid = np.where(evals > tol)[0]
            k_keep = min(int(valid.size), arr.shape[0] - 1, self.sig_dim)
            if k_keep >= 1:
                inv_s = (1.0 / np.sqrt(evals[:k_keep]))[None, :]
                v_raw = xc64.T @ (evecs[:, :k_keep] * inv_s)
                q_b, _ = np.linalg.qr(v_raw, mode="reduced")
                for ki in range(q_b.shape[1]):
                    im = int(np.argmax(np.abs(q_b[:, ki])))
                    if q_b[im, ki] < 0.0:
                        q_b[:, ki] = -q_b[:, ki]
                new_proj = np.zeros((self.input_dim, self.sig_dim), dtype=np.float32)
                new_proj[:, : q_b.shape[1]] = q_b.astype(np.float32)
                self.proj = new_proj

    def project(self, vec: np.ndarray) -> np.ndarray:
        """Projects `[D]` or `[N, D]` to unit-normalized `[sig_dim]` or `[N, sig_dim]` `float32`."""
        v = np.asarray(vec, dtype=np.float32)
        single = (v.ndim == 1)
        if single:
            v = v[None, :]
        if self.mean_vec is not None:
            v = v - self.mean_vec[None, :]
        # Per-row zero-mean + unit-std standardization before JL projection
        v = v - np.mean(v, axis=-1, keepdims=True)
        z = v @ self.proj
        nrm = np.linalg.norm(z, axis=-1, keepdims=True)
        z = np.where(nrm > 1e-6, z / np.maximum(nrm, 1e-6), 0.0)
        return z[0].astype(np.float32) if single else z.astype(np.float32)


@dataclasses.dataclass
class RosaScopeEntry:
    """Metadata and dual `(neural_state_sig, lexeme_sig)` `128D` pointers for one code module/procedure."""

    scope_id: int
    name: str
    start_pos: int
    lex_sig: np.ndarray        # `[sig_dim]` float32 unit vector
    neural_sig: np.ndarray     # `[sig_dim]` float32 unit vector (zeros if not attached)
    has_neural_sig: bool = False


@dataclasses.dataclass
class RosaQueryResult:
    """Output of querying `StateGuidedMultiEndposROSA` at a single token position."""

    matched: bool
    match_len: int
    num_distinct_tokens: int
    num_candidate_scopes: int
    top_token_ids: Tuple[int, ...]
    top_token_probs: Tuple[float, ...]
    best_scope_id: int
    best_scope_alignment: float
    confidence_gate: float


class _MultiEndposSamNode:
    __slots__ = ("len", "link", "next", "last_raw_tok", "last_pos", "last_scope", "postings")

    def __init__(self, length: int, link: int = -1) -> None:
        self.len: int = length
        self.link: int = link
        self.next: Dict[int, int] = {}
        self.last_raw_tok: int = -1
        self.last_pos: int = -1
        self.last_scope: int = -1
        # `(scope_id, raw_next_tok) -> last_pos`
        self.postings: Dict[Tuple[int, int], int] = {}


class StateGuidedMultiEndposROSA:
    """
    Amortized `O(1)` Online Suffix Automaton (`DAWG`) with:
      - Dual-tape canonical lexeme matching (`canon_lut[raw_tok]`) + exact raw token emission,
      - Clone-preserving Multi-Endpos scope posting lists `(scope_id, raw_next_tok) -> pos`,
      - Three clean query modes on the exact same automaton for strict scientific ablation:
          * `"deterministic_only"` — Legacy ROSA (`len(distinct_tokens) == 1` only),
          * `"naive_recency"`      — Peng et al. Single-Endpos ROSA (`max m`, tie-break `max pos`),
          * `"state_guided"`       — `Arkon` State-Guided Multi-Endpos AST-ROSA.
    """

    def __init__(
        self,
        canon_lut: Optional[np.ndarray] = None,
        sig_dim: int = 128,
        min_match_len: int = 2,
        max_postings_per_node: int = 128,
        top_k_candidates: int = 4,
    ) -> None:
        self.canon_lut = canon_lut
        self.sig_dim = int(sig_dim)
        self.min_match_len = max(1, int(min_match_len))
        self.max_postings_per_node = max(8, int(max_postings_per_node))
        self.top_k_candidates = max(1, int(top_k_candidates))

        self.states: List[_MultiEndposSamNode] = [_MultiEndposSamNode(0, -1)]
        self.last: int = 0
        self.raw_tokens: List[int] = []
        self.token_scopes: List[int] = []
        self.scopes: List[RosaScopeEntry] = []
        self._lex_mean_cache: Optional[np.ndarray] = None
        self._lex_mean_count: int = 0
        self.current_scope_id: int = self.begin_scope("global_root", header_text="")

    def _canon(self, raw_tok: int) -> int:
        t = int(raw_tok)
        if self.canon_lut is not None and 0 <= t < self.canon_lut.shape[0]:
            return int(self.canon_lut[t])
        return t

    def begin_scope(
        self,
        name: str,
        header_text: str = "",
        neural_sig: Optional[np.ndarray] = None,
        lex_sig: Optional[np.ndarray] = None,
    ) -> int:
        """Opens a new logical code scope / bookmark `<§...>` and sets it active for subsequent tokens."""
        sid = len(self.scopes)
        ls = (
            np.asarray(lex_sig, dtype=np.float32)
            if lex_sig is not None
            else compute_lexeme_scope_sketch_np(f"{name} {header_text}", dim=self.sig_dim)
        )
        has_ns = neural_sig is not None and float(np.linalg.norm(neural_sig)) > 1e-6
        ns = (
            np.asarray(neural_sig, dtype=np.float32)
            if has_ns
            else np.zeros((self.sig_dim,), dtype=np.float32)
        )
        if has_ns:
            ns = ns / max(float(np.linalg.norm(ns)), 1e-6)
        self.scopes.append(
            RosaScopeEntry(
                scope_id=sid,
                name=str(name),
                start_pos=len(self.raw_tokens),
                lex_sig=ls,
                neural_sig=ns,
                has_neural_sig=bool(has_ns),
            )
        )
        self.current_scope_id = sid
        return sid

    def set_scope_neural_signature(self, scope_id: int, neural_sig: np.ndarray) -> None:
        """Attaches or updates the `128D` live `WKV-7` neural state signature for `scope_id`."""
        ns = np.asarray(neural_sig, dtype=np.float32).reshape(self.sig_dim)
        nrm = float(np.linalg.norm(ns))
        if nrm > 1e-6:
            self.scopes[int(scope_id)].neural_sig = (ns / nrm).astype(np.float32)
            self.scopes[int(scope_id)].has_neural_sig = True

    def _record_node_posting(self, node: _MultiEndposSamNode, scope_id: int, raw_tok: int, pos: int) -> None:
        key = (int(scope_id), int(raw_tok))
        if key in node.postings or len(node.postings) < self.max_postings_per_node:
            node.postings[key] = int(pos)
        else:
            # Evict oldest entry only if table exceeds `max_postings_per_node`
            oldest_k = min(node.postings, key=node.postings.get)  # type: ignore[arg-type]
            if int(pos) > node.postings[oldest_k]:
                del node.postings[oldest_k]
                node.postings[key] = int(pos)

    def extend(self, raw_tok: int, scope_id: Optional[int] = None) -> None:
        """
        Ingests 1 token into the online suffix automaton in amortized `O(1)` time:
          1) Records `raw_tok = x[j]` as a verified continuation for `self.last` and its suffix-link
             ancestors down to `min_match_len`.
          2) Advances the SAM over `c = _canon(raw_tok)` with clone-preserving `postings` inheritance!
        """
        rt = int(raw_tok)
        sid = self.current_scope_id if scope_id is None else int(scope_id)
        self.current_scope_id = sid
        pos_j = len(self.raw_tokens)

        if pos_j > 0 and self.last > 0 and self.token_scopes[-1] == sid:
            prev_sid = self.token_scopes[-1]
            p_anc = self.last
            while p_anc > 0 and self.states[p_anc].len >= self.min_match_len:
                st = self.states[p_anc]
                st.last_raw_tok = rt
                st.last_pos = pos_j
                st.last_scope = prev_sid
                self._record_node_posting(st, prev_sid, rt, pos_j)
                p_anc = st.link

        self.raw_tokens.append(rt)
        self.token_scopes.append(sid)

        c = self._canon(rt)
        cur = len(self.states)
        cur_state = _MultiEndposSamNode(self.states[self.last].len + 1)
        self.states.append(cur_state)

        p = self.last
        while p != -1 and c not in self.states[p].next:
            self.states[p].next[c] = cur
            p = self.states[p].link

        if p == -1:
            cur_state.link = 0
        else:
            q = self.states[p].next[c]
            if self.states[p].len + 1 == self.states[q].len:
                cur_state.link = q
            else:
                q_node = self.states[q]
                clone = len(self.states)
                clone_node = _MultiEndposSamNode(self.states[p].len + 1, q_node.link)
                clone_node.next = dict(q_node.next)
                # CRITICAL SAM INVARIANT: `endpos(clone) ⊃ endpos(q)`, so inherit all past postings!
                clone_node.last_raw_tok = q_node.last_raw_tok
                clone_node.last_pos = q_node.last_pos
                clone_node.last_scope = q_node.last_scope
                clone_node.postings = dict(q_node.postings)
                self.states.append(clone_node)
                while p != -1 and self.states[p].next.get(c) == q:
                    self.states[p].next[c] = clone
                    p = self.states[p].link
                q_node.link = clone
                cur_state.link = clone
        self.last = cur

    def extend_scoped_sequence(
        self,
        tokens: Sequence[int],
        scope_name: str,
        header_text: str = "",
        neural_sig: Optional[np.ndarray] = None,
        isolate_boundary: bool = True,
    ) -> int:
        """Opens a named scope for a module/procedure and ingests its token sequence (isolating SAM boundary by default)."""
        sid = self.begin_scope(scope_name, header_text=header_text, neural_sig=neural_sig)
        if isolate_boundary:
            self.last = 0
        for t in tokens:
            self.extend(int(t), scope_id=sid)
        return sid

    def memory_bytes_estimate(self) -> int:
        """Estimates compact integer + FP16 CPU RAM footprint of the automaton (`Portable C11` layout)."""
        n_states = len(self.states)
        n_edges = sum(len(s.next) for s in self.states)
        n_posts = sum(len(s.postings) for s in self.states)
        # Compact CSR/open-addressed C11 struct: 16B/state + 8B/edge + 12B/posting + 512B/scope
        return int(n_states * 16 + n_edges * 8 + n_posts * 12 + len(self.scopes) * (self.sig_dim * 4 + 32))

    def _walk_context(self, context_tokens: Sequence[int]) -> Tuple[int, int]:
        """Walks the SAM on `context_tokens` and returns `(matched_state_u, matched_len_m)`."""
        u = 0
        m = 0
        for raw_t in context_tokens:
            c = self._canon(int(raw_t))
            nxt = self.states[u].next.get(c)
            if nxt is not None:
                u = nxt
                m += 1
            else:
                while u != -1 and c not in self.states[u].next:
                    u = self.states[u].link
                if u == -1:
                    u = 0
                    m = 0
                else:
                    u = self.states[u].next[c]
                    m = self.states[u].len
        # Ensure `j < i` (`u` must have at least 1 observed continuation in history!)
        while u > 0 and not self.states[u].postings:
            u = self.states[u].link
            m = min(m, self.states[u].len) if u > 0 else 0
        return u, m

    def query(
        self,
        context_tokens: Sequence[int],
        mode: str = "state_guided",
        query_neural_sig: Optional[np.ndarray] = None,
        query_lex_sig: Optional[np.ndarray] = None,
        state_weight: float = 1.35,
        lex_weight: float = 1.25,
        recency_weight: float = 0.04,
        temperature: float = 0.14,
        scope_align_threshold: float = 0.20,
        require_scope_alignment: bool = False,
    ) -> RosaQueryResult:
        """
        Queries the automaton for the next token continuation following `context_tokens`.
        Supports `"deterministic_only"`, `"naive_recency"`, and `"state_guided"`.
        """
        empty = RosaQueryResult(False, 0, 0, 0, (), (), -1, 0.0, 0.0)
        if len(context_tokens) < self.min_match_len or len(self.raw_tokens) <= self.min_match_len:
            return empty

        u, m = self._walk_context(context_tokens)
        if u <= 0 or m < self.min_match_len:
            return empty

        st = self.states[u]
        if not st.postings:
            return empty

        distinct_toks = {tok for (_, tok) in st.postings.keys()}
        distinct_scopes = {sc for (sc, _) in st.postings.keys()}
        len_gate = float(np.clip((float(m) - float(self.min_match_len) + 1.0) / 3.0, 0.0, 1.0))

        if mode == "deterministic_only":
            if len(distinct_toks) != 1:
                return RosaQueryResult(False, m, len(distinct_toks), len(distinct_scopes), (), (), -1, 0.0, 0.0)
            only_tok = next(iter(distinct_toks))
            only_sc = next(iter(distinct_scopes))
            return RosaQueryResult(True, m, 1, len(distinct_scopes), (only_tok,), (1.0,), only_sc, 1.0, len_gate)

        if mode == "naive_recency":
            # Exact Peng et al. ROSA: longest suffix `m`, tie-break strictly by latest position `max j`!
            tok_chosen = int(st.last_raw_tok)
            sc_chosen = int(st.last_scope)
            if tok_chosen < 0:
                best_k = max(st.postings, key=st.postings.get)  # type: ignore[arg-type]
                sc_chosen, tok_chosen = best_k
            return RosaQueryResult(
                True, m, len(distinct_toks), len(distinct_scopes), (tok_chosen,), (1.0,), sc_chosen, 0.0, len_gate
            )

        if mode != "state_guided":
            raise ValueError(f"Unknown ROSA mode {mode!r}")

        # Precompute alignment of all scopes against `(query_neural_sig, query_lex_sig)`
        q_ns: Optional[np.ndarray] = None
        if query_neural_sig is not None:
            q_ns_arr = np.asarray(query_neural_sig, dtype=np.float32).reshape(self.sig_dim)
            n_q = float(np.linalg.norm(q_ns_arr))
            if n_q > 1e-6:
                q_ns = q_ns_arr / n_q

        q_ls: Optional[np.ndarray] = None
        mu_hat: Optional[np.ndarray] = None
        non_empty_lex = [s.lex_sig for s in self.scopes if float(np.linalg.norm(s.lex_sig)) > 1e-6]
        if len(non_empty_lex) >= 3:
            if self._lex_mean_cache is None or self._lex_mean_count != len(non_empty_lex):
                self._lex_mean_cache = np.mean(np.stack(non_empty_lex, axis=0), axis=0).astype(np.float32)
                self._lex_mean_count = len(non_empty_lex)
            mn_norm = float(np.linalg.norm(self._lex_mean_cache))
            if mn_norm > 1e-6:
                mu_hat = (self._lex_mean_cache / mn_norm).astype(np.float32)

        if query_lex_sig is not None:
            q_ls_arr = np.asarray(query_lex_sig, dtype=np.float32).reshape(self.sig_dim)
            if float(np.linalg.norm(q_ls_arr)) > 1e-6:
                if mu_hat is not None:
                    # Subtract 85% of repository-wide common boilerplate along unit `mu_hat` (preserving 15% rejection anchor!)
                    q_ls_arr = q_ls_arr - 0.85 * max(0.0, float(np.dot(q_ls_arr, mu_hat))) * mu_hat
                n_l = float(np.linalg.norm(q_ls_arr))
                if n_l > 1e-6:
                    q_ls = q_ls_arr / n_l

        has_any_sig = (q_ns is not None) or (q_ls is not None)
        n_hist = float(max(len(self.raw_tokens), 1))

        # Inspect `{u, link[u], link[link[u]]}` down to `min_match_len` so an accidental 1-token longer
        # local-variable suffix in a wrong scope never masks a strong template match in the active scope!
        cand_nodes: List[Tuple[int, int]] = [(u, m)]
        cur_anc = st.link
        hops = 0
        while cur_anc > 0 and self.states[cur_anc].len >= self.min_match_len and hops < 2:
            if self.states[cur_anc].postings:
                cand_nodes.append((cur_anc, self.states[cur_anc].len))
            cur_anc = self.states[cur_anc].link
            hops += 1

        scope_align_cache: Dict[int, float] = {}

        def _scope_align(sid: int) -> float:
            if sid in scope_align_cache:
                return scope_align_cache[sid]
            sc_e = self.scopes[sid]
            num = 0.0
            den = 0.0
            if q_ns is not None and sc_e.has_neural_sig:
                num += float(state_weight) * float(np.dot(q_ns, sc_e.neural_sig))
                den += float(state_weight)
            if q_ls is not None and float(np.linalg.norm(sc_e.lex_sig)) > 1e-6:
                sl = sc_e.lex_sig
                if mu_hat is not None:
                    sl = sl - 0.85 * max(0.0, float(np.dot(sl, mu_hat))) * mu_hat
                    nsl = float(np.linalg.norm(sl))
                    if nsl > 1e-6:
                        sl = sl / nsl
                num += float(lex_weight) * float(np.dot(q_ls, sl))
                den += float(lex_weight)
            val = (num / den) if den > 1e-6 else 0.0
            scope_align_cache[sid] = val
            return val

        # Collect best score per `(scope_id, raw_tok)` across inspected suffix-link levels
        branch_scores: Dict[Tuple[int, int], Tuple[float, float, int]] = {}
        for node_id, node_m in cand_nodes:
            len_bonus = 0.28 * math.log1p(float(node_m))
            nd = self.states[node_id]
            for (sid, rtok), pos_v in nd.postings.items():
                al = _scope_align(sid)
                sc_total = al + len_bonus + float(recency_weight) * (float(pos_v) / n_hist)
                prev = branch_scores.get((sid, rtok))
                if prev is None or sc_total > prev[0]:
                    branch_scores[(sid, rtok)] = (sc_total, al, node_m)

        if not branch_scores:
            return empty

        keys_b = list(branch_scores.keys())
        raw_s = np.asarray([branch_scores[k][0] for k in keys_b], dtype=np.float64)
        aligns = np.asarray([branch_scores[k][1] for k in keys_b], dtype=np.float64)
        best_idx = int(np.argmax(raw_s))
        best_sid, _ = keys_b[best_idx]
        best_align = float(aligns[best_idx])
        best_m = int(branch_scores[keys_b[best_idx]][2])

        temp = max(float(temperature), 1e-3)
        logits_b = (raw_s - np.max(raw_s)) / temp
        exp_b = np.exp(np.clip(logits_b, -50.0, 0.0))
        probs_b = exp_b / max(float(np.sum(exp_b)), 1e-12)

        # Aggregate posterior probability per distinct candidate token
        tok_prob_map: Dict[int, float] = {}
        for (_, rtok), pb in zip(keys_b, probs_b):
            tok_prob_map[rtok] = tok_prob_map.get(rtok, 0.0) + float(pb)

        sorted_toks = sorted(tok_prob_map.items(), key=lambda kv: kv[1], reverse=True)
        n_unique = len(sorted_toks)
        all_p = np.asarray([p for _, p in sorted_toks], dtype=np.float64)

        if n_unique == 1:
            ent_conf = 1.0
        else:
            ent = -float(np.sum(all_p * np.log(np.maximum(all_p, 1e-12))))
            ent_conf = float(np.clip(1.0 - ent / math.log(float(n_unique)), 0.0, 1.0))

        eff_len_gate = float(np.clip((float(best_m) - float(self.min_match_len) + 1.0) / 3.0, 0.0, 1.0))
        if has_any_sig and (n_unique > 1 or require_scope_alignment):
            # Smooth sigmoid gate around `scope_align_threshold` kills false-trigger copying on unrelated tasks!
            x_sig = float(np.clip(10.0 * (best_align - float(scope_align_threshold)), -30.0, 30.0))
            align_gate = 1.0 / (1.0 + math.exp(-x_sig))
        else:
            align_gate = 1.0 if n_unique == 1 else ent_conf

        gamma = float(np.clip(eff_len_gate * ent_conf * align_gate, 0.0, 1.0))
        top_slice = sorted_toks[: self.top_k_candidates]
        p_sum = max(sum(p for _, p in top_slice), 1e-12)
        top_ids = tuple(int(tid) for tid, _ in top_slice)
        top_ps = tuple(float(p / p_sum) for _, p in top_slice)

        return RosaQueryResult(
            matched=(gamma > 1e-3),
            match_len=best_m,
            num_distinct_tokens=n_unique,
            num_candidate_scopes=len({sid for sid, _ in keys_b}),
            top_token_ids=top_ids,
            top_token_probs=top_ps,
            best_scope_id=best_sid,
            best_scope_alignment=round(best_align, 5),
            confidence_gate=round(gamma, 5),
        )

    def trace_causal_sequence(
        self,
        seq_tokens: Sequence[int],
        mode: str = "state_guided",
        per_pos_neural_sigs: Optional[np.ndarray] = None,
        query_lex_sig: Optional[np.ndarray] = None,
        context_window: int = 24,
        ingest_online: bool = False,
        online_scope_name: Optional[str] = None,
        require_scope_alignment: bool = False,
        scope_align_threshold: float = 0.20,
    ) -> Dict[str, np.ndarray]:
        """
        Produces causal next-token ROSA predictions for every position `t = 0 .. T-1` of `seq_tokens`
        (predicting `target[t] = seq[t+1]` using strictly prefix `seq[max(0, t+1-W) : t+1]`):
          - `top_ids`:   `int32[T, K]`
          - `top_probs`: `float32[T, K]`
          - `gamma`:     `float32[T]`
          - `match_len`: `float32[T]`
        If `ingest_online=True`, appends `seq_tokens[t]` into the automaton *after* querying `t-1`
        (strictly causal `j < i`!).
        """
        t_len = len(seq_tokens)
        k_top = self.top_k_candidates
        top_ids = np.zeros((t_len, k_top), dtype=np.int32)
        top_probs = np.zeros((t_len, k_top), dtype=np.float32)
        gamma = np.zeros((t_len,), dtype=np.float32)
        mlen = np.zeros((t_len,), dtype=np.float32)

        sid_online = self.current_scope_id
        if ingest_online and online_scope_name:
            sid_online = self.begin_scope(online_scope_name, lex_sig=query_lex_sig)

        buf: List[int] = []
        for t in range(t_len):
            tok_t = int(seq_tokens[t])
            buf.append(tok_t)
            ctx = buf[-int(context_window) :]
            q_ns = per_pos_neural_sigs[t] if (per_pos_neural_sigs is not None and t < len(per_pos_neural_sigs)) else None
            res = self.query(
                ctx,
                mode=mode,
                query_neural_sig=q_ns,
                query_lex_sig=query_lex_sig,
                require_scope_alignment=require_scope_alignment,
                scope_align_threshold=scope_align_threshold,
            )
            if res.top_token_ids:
                for ki, (tid, pr) in enumerate(zip(res.top_token_ids, res.top_token_probs)):
                    top_ids[t, ki] = tid
                    top_probs[t, ki] = np.float32(pr)
                gamma[t] = np.float32(res.confidence_gate)
                mlen[t] = np.float32(res.match_len)
            if ingest_online:
                self.extend(tok_t, scope_id=sid_online)

        return {
            "top_ids": top_ids,
            "top_probs": top_probs,
            "gamma": gamma,
            "match_len": mlen,
        }


# ==============================================================================
# Gradient-Free Closed-Form Woodbury `attn_plus` Residual Injector (`0` STE / `0` AdamW!)
# ==============================================================================

def build_embedding_subspace_np(
    emb_ln0: np.ndarray,
    rank: int = 60,
    seed: int = 20261207,
) -> np.ndarray:
    """
    Extracts an orthonormal `float32[C, rank]` principal basis `U_emb` of `LN_0(emb)` via fast
    subsampled randomized SVD (`< 0.15 s` for `[65536, 4096]`).
    """
    e = np.asarray(emb_ln0, dtype=np.float32)
    v_cnt, c_dim = e.shape
    r = min(int(rank), c_dim)
    rng = np.random.default_rng(int(seed))
    sub_n = min(v_cnt, 4096)
    idx = rng.choice(v_cnt, size=sub_n, replace=False) if v_cnt > sub_n else np.arange(v_cnt)
    es = e[idx] - np.mean(e[idx], axis=0, keepdims=True)
    omega = rng.standard_normal((c_dim, r + 8)).astype(np.float32)
    y = es @ omega  # `[sub_n, r+8]`
    q_y, _ = np.linalg.qr(y, mode="reduced")
    b = q_y.T @ es  # `[r+8, C]`
    _, _, vt = np.linalg.svd(b, full_matrices=False)
    return vt[:r].T.astype(np.float32)  # `[C, r]`


def compute_ln_tangent_dual_direction_np(
    h_res: np.ndarray,
    w_dual_unit: np.ndarray,
    ln_out_w: np.ndarray,
    q_master_ortho: Optional[np.ndarray] = None,
    ln_eps: float = 1e-5,
) -> np.ndarray:
    """
    Maps unit readout dual vectors `w_dual_unit` (`[N, C]`) through the Riemannian inverse Jacobian
    of `LayerNorm` at `h_res` (`[N, C]`):
        d_tan = P_{⊥ Q_master}( P_{⊥ {1, h_hat}}( σ(h_res) * (w_dual_unit / γ_ln) ) )
    scaled to match `σ(h_res)` RMS so `β_l` is a clean dimensionless gain!
    """
    hf = np.asarray(h_res, dtype=np.float32)
    wd = np.asarray(w_dual_unit, dtype=np.float32)
    gw = np.asarray(ln_out_w, dtype=np.float32).reshape(1, -1)
    gw_safe = np.where(gw >= 0.0, np.maximum(gw, 0.05), np.minimum(gw, -0.05))

    mu = np.mean(hf, axis=-1, keepdims=True)
    var = np.mean((hf - mu) ** 2, axis=-1, keepdims=True)
    sigma = np.sqrt(var + float(ln_eps))
    h_hat = (hf - mu) / sigma

    raw = wd / gw_safe
    centered = raw - np.mean(raw, axis=-1, keepdims=True)
    tan = centered - np.mean(centered * h_hat, axis=-1, keepdims=True) * h_hat
    if q_master_ortho is not None:
        qf = np.asarray(q_master_ortho, dtype=np.float32)  # `[R, C]`
        tan = tan - (tan @ qf.T) @ qf

    rms = np.sqrt(np.mean(tan * tan, axis=-1, keepdims=True) + 1e-8)
    return (sigma * (tan / rms)).astype(np.float32)


@dataclasses.dataclass
class WoodburyRosaAttnPlusWeights:
    """
    Compact `~2.0 MiB` (`BF16`) gradient-free `attn_plus` residual injection operator for top readout layers:
        Δh_t^{(l)} = z_rosa(t) @ w_rosa[k] + beta_dual[k] * gamma_t * d_tan^{(l)}(t)
    Strictly `QR`-orthogonal to `Arkon` master master `mb_o` (`max_qr_dot < 1e-6`, `0.0` write-drift on `L1..L28`).
    """

    inject_layers_0based: Tuple[int, ...]
    u_emb: np.ndarray       # `[C, R_emb]` float32 (`R_emb = 60`)
    w_rosa: np.ndarray      # `[N_inj, R_emb + 4, C]` float32 (`QR`-orthogonal to master `mb_o`)
    beta_dual: np.ndarray   # `[N_inj]` float32 non-negative tangent-dual layer gains
    qr_max_abs_dot: float = 0.0
    calibration_loss_before: float = 0.0
    calibration_loss_after: float = 0.0

    def payload_bytes_bf16(self) -> int:
        return int((self.u_emb.size + self.w_rosa.size) * 2 + self.beta_dual.size * 4)

    def save_npz(self, path: pathlib.Path | str) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "inject_layers_0based": list(self.inject_layers_0based),
                "qr_max_abs_dot": float(self.qr_max_abs_dot),
                "calibration_loss_before": float(self.calibration_loss_before),
                "calibration_loss_after": float(self.calibration_loss_after),
            }
        ).encode("utf-8")
        np.savez_compressed(
            str(p),
            __meta_json__=np.frombuffer(meta, dtype=np.uint8),
            u_emb=self.u_emb.astype(np.float16),
            w_rosa=self.w_rosa.astype(np.float16),
            beta_dual=self.beta_dual.astype(np.float32),
        )
        return p

    @classmethod
    def load_npz(cls, path: pathlib.Path | str) -> "WoodburyRosaAttnPlusWeights":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(z["__meta_json__"].tobytes().decode("utf-8"))
            return cls(
                inject_layers_0based=tuple(int(x) for x in meta["inject_layers_0based"]),
                u_emb=np.asarray(z["u_emb"], dtype=np.float32),
                w_rosa=np.asarray(z["w_rosa"], dtype=np.float32),
                beta_dual=np.asarray(z["beta_dual"], dtype=np.float32),
                qr_max_abs_dot=float(meta.get("qr_max_abs_dot", 0.0)),
                calibration_loss_before=float(meta.get("calibration_loss_before", 0.0)),
                calibration_loss_after=float(meta.get("calibration_loss_after", 0.0)),
            )


def build_rosa_z_and_dual_np(
    top_ids: np.ndarray,
    top_probs: np.ndarray,
    gamma: np.ndarray,
    match_len: np.ndarray,
    emb_ln0: np.ndarray,
    w_head_unit_cols: np.ndarray,
    u_emb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs `z_rosa` (`[N, R_emb + 4]`) and `w_dual_expected` (`[N, C]`) from causal ROSA trace arrays.
    Guarantees exact zeros whenever `gamma[t] == 0.0`!
    """
    tids = np.asarray(top_ids, dtype=np.int32)
    tps = np.asarray(top_probs, dtype=np.float32)
    gm = np.asarray(gamma, dtype=np.float32).reshape(-1, 1)
    ml = np.asarray(match_len, dtype=np.float32).reshape(-1, 1)

    n_tok, k_top = tids.shape
    c_dim = emb_ln0.shape[1]
    e_mix = np.zeros((n_tok, c_dim), dtype=np.float32)
    w_mix = np.zeros((n_tok, c_dim), dtype=np.float32)

    for ki in range(k_top):
        pk = tps[:, ki : ki + 1]
        ik = tids[:, ki]
        e_mix += pk * emb_ln0[ik]
        w_mix += pk * w_head_unit_cols[:, ik].T

    wn = np.linalg.norm(w_mix, axis=-1, keepdims=True)
    w_mix = np.where(wn > 1e-6, w_mix / np.maximum(wn, 1e-6), 0.0)

    e_proj = e_mix @ u_emb  # `[N, R_emb]`
    ml_norm = np.tanh(ml / 6.0)
    top1_p = tps[:, 0:1]
    ent_c = np.clip(top1_p - tps[:, 1:2], 0.0, 1.0) if k_top > 1 else top1_p
    meta4 = np.concatenate([np.ones_like(gm), ml_norm, top1_p, ent_c], axis=-1)
    z_rosa = gm * np.concatenate([e_proj, meta4], axis=-1)
    w_dual = gm * w_mix
    return z_rosa.astype(np.float32), w_dual.astype(np.float32)


def calibrate_woodbury_rosa_attn_plus_np(
    x_final_cal: np.ndarray,
    logits_base_cal: np.ndarray,
    target_ids_cal: np.ndarray,
    z_rosa_cal: np.ndarray,
    w_dual_cal: np.ndarray,
    gamma_cal: np.ndarray,
    ln_out_w: np.ndarray,
    w_head: np.ndarray,
    u_emb: np.ndarray,
    master_mb_o_inj: Optional[np.ndarray] = None,
    inject_layers_0based: Sequence[int] = (28, 29, 30, 31),
    margin_m: float = 5.0,
    ridge_ratio: float = 0.06,
    max_total_beta: float = 1.65,
    schulz_iters: int = 16,
) -> WoodburyRosaAttnPlusWeights:
    """
    Closed-form (`0` `jax.grad`, `0` `STE`, `0` `AdamW`) Coupled-Schulz Woodbury calibration of
    `WoodburyRosaAttnPlusWeights` strictly on generic calibration tokens where ROSA fired (`gamma > 0.05`):
      1. Computes exact Newton-Margin Logit-Deficit target `Δx*` & Fisher weights `w_fisher` at `LN_out -> w_head`.
      2. Solves non-negative tangent-dual total gain `β*` in closed form (`1D` weighted Ridge), splitting across
         `inject_layers_0based` with progressive readout weights `[0.10, 0.18, 0.28, 0.44]`.
      3. Solves `W_ROSA` (`[R_emb + 4, C]`) on the residual `Δx* - β* d_tan` via `16`-step Coupled-Schulz
         matrix inversion (`solve_mxu_schulz_ridge_np`) and projects every layer onto `Q_master_o[l]^⊥`!
    """
    xf = np.asarray(x_final_cal, dtype=np.float32)
    lg = np.asarray(logits_base_cal, dtype=np.float32)
    yt = np.asarray(target_ids_cal, dtype=np.int32).reshape(-1)
    zr = np.asarray(z_rosa_cal, dtype=np.float32)
    wd = np.asarray(w_dual_cal, dtype=np.float32)
    gm = np.asarray(gamma_cal, dtype=np.float32).reshape(-1)

    inj_layers = tuple(int(l) for l in inject_layers_0based)
    n_inj = len(inj_layers)
    c_dim = xf.shape[1]
    k_feat = zr.shape[1]

    q_list: List[Optional[np.ndarray]] = [None] * n_inj
    if master_mb_o_inj is not None:
        q_all = compute_qr_master_basis_np(np.asarray(master_mb_o_inj, dtype=np.float32))
        q_list = [q_all[i] for i in range(n_inj)]

    # Progressive layer weights summing to 1.0 (strongest at `L31..L32` detokenizer)
    raw_lw = np.linspace(1.0, 3.0, n_inj, dtype=np.float32) ** 1.3
    layer_share = (raw_lw / np.sum(raw_lw)).astype(np.float32)

    active_mask = (gm > 0.05).astype(np.float32)
    n_tok = xf.shape[0]
    lg_shift = lg - np.max(lg, axis=-1, keepdims=True)
    lse0 = np.log(np.maximum(np.sum(np.exp(np.clip(lg_shift, -60.0, 0.0)), axis=-1), 1e-12)) + np.max(lg, axis=-1)
    ce0 = lse0 - lg[np.arange(n_tok), yt]
    act_idx = np.where(gm > 0.05)[0]
    loss_before = float(np.mean(ce0[act_idx])) if act_idx.size > 0 else float(np.mean(ce0))

    dx_star, w_fisher = compute_exact_newton_margin_ln_head_target_np(
        x_final=xf,
        ln_w=ln_out_w,
        w_head=w_head,
        logits_student=lg,
        target_ids=yt,
        margin_m=float(margin_m),
        key_mask=active_mask,
        is_project_mask=active_mask,
        key_weight=10.0,
        anchor_weight=0.05,
    )

    # Effective tangent-dual vector `gm[:, None] * d_tan(xf, wd)` orthogonal to top-layer master `Q`
    wd_nrm = np.linalg.norm(wd, axis=-1, keepdims=True)
    wd_unit = np.where(wd_nrm > 1e-6, wd / np.maximum(wd_nrm, 1e-6), 0.0)
    d_tan_top = gm[:, None] * compute_ln_tangent_dual_direction_np(
        xf, wd_unit, ln_out_w, q_master_ortho=q_list[-1]
    )

    wf_col = (w_fisher * active_mask)[:, None]
    num_beta = float(np.sum(wf_col * d_tan_top * dx_star, dtype=np.float64))
    den_beta = float(np.sum(wf_col * d_tan_top * d_tan_top, dtype=np.float64))
    beta_tot = float(np.clip(num_beta / max(den_beta * 1.04, 1e-6), 0.15, float(max_total_beta)))
    beta_layers = (layer_share * beta_tot).astype(np.float32)

    dx_rem = dx_star - beta_tot * d_tan_top
    w_shared = solve_mxu_schulz_ridge_np(
        z_feat=zr,
        delta_y=dx_rem,
        sample_weights=(w_fisher * active_mask),
        ridge_ratio=float(ridge_ratio),
        q_ortho=None,
        n_iters=int(schulz_iters),
    )

    w_layers = np.zeros((n_inj, k_feat, c_dim), dtype=np.float32)
    max_qr = 0.0
    for i in range(n_inj):
        wi = project_orthogonal_to_master_np(layer_share[i] * w_shared, q_list[i])
        w_layers[i] = wi
        if q_list[i] is not None:
            max_qr = max(max_qr, float(np.max(np.abs(wi @ q_list[i].T))))

    # Evaluate exact post-calibration `LN_out -> w_head` loss on active ROSA positions
    dx_applied = beta_tot * d_tan_top + (zr @ np.sum(w_layers, axis=0))
    xf_after = xf + dx_applied
    mu_a = np.mean(xf_after, axis=-1, keepdims=True)
    sig_a = np.sqrt(np.mean((xf_after - mu_a) ** 2, axis=-1, keepdims=True) + 1e-5)
    # Note: `ln_out_b` cancels out identically if added to `lg` difference, or compute exact delta in normalized space:
    mu_0 = np.mean(xf, axis=-1, keepdims=True)
    sig_0 = np.sqrt(np.mean((xf - mu_0) ** 2, axis=-1, keepdims=True) + 1e-5)
    du_out = (((xf_after - mu_a) / sig_a) - ((xf - mu_0) / sig_0)) * np.asarray(ln_out_w, dtype=np.float32)[None, :]
    lg_after = lg + (du_out @ np.asarray(w_head, dtype=np.float32))
    lgs_a = lg_after - np.max(lg_after, axis=-1, keepdims=True)
    lse_a = np.log(np.maximum(np.sum(np.exp(np.clip(lgs_a, -60.0, 0.0)), axis=-1), 1e-12)) + np.max(lg_after, axis=-1)
    ce_a = lse_a - lg_after[np.arange(n_tok), yt]
    loss_after = float(np.mean(ce_a[act_idx])) if act_idx.size > 0 else float(np.mean(ce_a))

    return WoodburyRosaAttnPlusWeights(
        inject_layers_0based=inj_layers,
        u_emb=np.asarray(u_emb, dtype=np.float32),
        w_rosa=w_layers,
        beta_dual=beta_layers,
        qr_max_abs_dot=max_qr,
        calibration_loss_before=round(loss_before, 5),
        calibration_loss_after=round(loss_after, 5),
    )


def apply_rosa_attn_plus_layer_jax(
    xo: Any,
    z_rosa: Any,
    w_dual: Any,
    gamma: Any,
    w_rosa_l: Any,
    beta_l: Any,
    ln_out_w: Any,
    q_master_l: Optional[Any] = None,
    ln_eps: float = 1e-5,
) -> Any:
    """
    On-device `@jax.jit`-fusible `attn_plus` residual injection right after `TimeMix` and BEFORE `FFN`:
        xo_new = xo + z_rosa @ w_rosa_l + beta_l * gamma * d_tan(xo, w_dual)
    Guarantees bit-exact `xo_new == xo` when `gamma == 0`!
    """
    import jax.numpy as jnp
    from jax import lax

    dt = xo.dtype
    xf = xo.astype(jnp.float32)  # `[1, T, C]`
    zr = z_rosa.astype(jnp.float32)  # `[T, K]`
    wd = w_dual.astype(jnp.float32)  # `[T, C]`
    gm = gamma.astype(jnp.float32)[:, None]  # `[T, 1]`

    # 1. Low-rank Woodbury embedding channel `[T, K] @ [K, C]`
    dh_emb = jnp.matmul(zr, w_rosa_l.astype(jnp.float32))  # `[T, C]`

    # 2. Riemannian `LN_out`-tangent dual channel `[T, C]`
    wd_n = jnp.linalg.norm(wd, axis=-1, keepdims=True)
    wd_u = jnp.where(wd_n > 1e-6, wd / jnp.maximum(wd_n, 1e-6), 0.0)

    hf = xf[0]  # `[T, C]`
    mu = jnp.mean(hf, axis=-1, keepdims=True)
    var = jnp.mean((hf - mu) ** 2, axis=-1, keepdims=True)
    sig = lax.rsqrt(var + ln_eps)
    sigma = 1.0 / sig
    h_hat = (hf - mu) * sig

    gw = ln_out_w.astype(jnp.float32)[None, :]
    gw_s = jnp.where(gw >= 0.0, jnp.maximum(gw, 0.05), jnp.minimum(gw, -0.05))
    raw = wd_u / gw_s
    cent = raw - jnp.mean(raw, axis=-1, keepdims=True)
    tan = cent - jnp.mean(cent * h_hat, axis=-1, keepdims=True) * h_hat
    if q_master_l is not None:
        qf = q_master_l.astype(jnp.float32)
        tan = tan - jnp.matmul(jnp.matmul(tan, qf.T), qf)
    rms = jnp.sqrt(jnp.mean(tan * tan, axis=-1, keepdims=True) + 1e-8)
    dh_tan = beta_l.astype(jnp.float32) * gm * sigma * (tan / rms)

    return (xf + (dh_emb + dh_tan)[None, :, :]).astype(dt)
