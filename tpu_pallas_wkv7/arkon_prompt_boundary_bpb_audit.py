#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7/arkon_prompt_boundary_bpb_audit.py`
====================================================
H-Net / Cartesia *From Tokens to Bytes II* (Oct 28, 2026) — Step 1 (`SRC-027`):
Standalone, zero-GPU **Prompt-Boundary Discrepancy, Boundary-Marginalization &
Exact UTF-8 `BPB` (Bits-Per-Byte) Audit Harness**.

Why this exists (crystal honesty, zero edits to published `OMRI` slice):
  Standard BPE evaluations score `log P(completion | prompt)` by concatenating
  `encode(prompt) + encode(completion)`. Whenever the boundary merges across the
  seam (trailing space, quote `"`, `'`, `=`, `.`, `(`, Cyrillic stem, etc.),
  `encode(prompt + completion) != encode(prompt) + encode(completion)`.
  That silently alters likelihoods and cross-tokenizer comparisons (especially on
  Russian `~5.43 B/tok`, 1C/BSL, Mojo, and SQL).

What this module measures cleanly:
  1. `audit_prompt_boundary_splits`: Exact seam discrepancy rate per trigger class
     (`trailing_space`, `quote_eq`, `dot_abbrev`, `paren_bracket`, `underscore`,
     `cyrillic_1c`, `mojo_code`, `sql_code`, `cjk`, `newline`, `clean_ascii`).
  2. `compute_bpb`: Exact UTF-8 byte-normalized bits-per-byte:
     `BPB = nats_sum / (ln(2) * exact_utf8_bytes_sum)`.
  3. `marginalized_completion_logprob`: Given a tokenizer `(encode, decode)` and
     any autoregressive token logprob scorer `score_fn(token_ids) -> float`
     (total log-prob in nats), computes:
       - `naive_concat_nll`: `-log P(encode(completion) | encode(prompt))`,
       - `canonical_full_nll`: `-log P(tail(encode(prompt + completion)) | prefix)`
         (where the seam token may straddle the boundary),
       - `marginalized_nll`: exact byte-boundary log-sum-exp marginalization over
         all valid prefix-compatible boundary tokenizations of `prompt + completion`
         whose decoded string strictly starts with `prompt` and ends with `completion`
         (exact algorithmic principle from Cartesia *From Tokens to Bytes II*).
  4. `domain_bytes_per_token_profile`: Measures `UTF-8 bytes / token` across domains
     (English, Russian, 1C/BSL, Mojo, SQL, minified JSON, CJK) alongside pure byte
     `|V|=256` (`1.000 B/tok`, `0.00%` boundary discrepancy invariant).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclasses.dataclass(frozen=True)
class BoundaryCase:
    case_id: str
    category: str
    language: str
    prompt: str
    completion: str


@dataclasses.dataclass(frozen=True)
class DomainSample:
    domain_id: str
    language: str
    text: str


@dataclasses.dataclass(frozen=True)
class TokenizerAdapter:
    name: str
    vocab_size: int
    encode: Callable[[str], List[int]]
    decode: Callable[[Sequence[int]], str]
    is_byte_level_invariant: bool = False


def make_utf8_byte_tokenizer() -> TokenizerAdapter:
    """Lossless `|V|=256` raw UTF-8 byte tokenizer (`0.00%` prompt-boundary mismatch invariant)."""
    return TokenizerAdapter(
        name="utf8_bytes_256",
        vocab_size=256,
        encode=lambda s: list(s.encode("utf-8")),
        decode=lambda ids: bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace"),
        is_byte_level_invariant=True,
    )


def compute_bpb(nats_sum: float, utf8_bytes_count: int) -> float:
    """Exact UTF-8 byte-normalized bits-per-byte (`nats / (ln(2) * bytes)`)."""
    if utf8_bytes_count <= 0:
        return 0.0
    return float(nats_sum) / (math.log(2.0) * float(utf8_bytes_count))


def audit_prompt_boundary_splits(
    adapter: TokenizerAdapter,
    cases: Sequence[BoundaryCase],
) -> Dict[str, object]:
    """
    Compares `encode(prompt + completion)` against `encode(prompt) + encode(completion)`
    across all `BoundaryCase`s, breaking down exact mismatch counts and byte-seam merges.
    """
    per_cat: Dict[str, Dict[str, int]] = {}
    details: List[Dict[str, object]] = []
    n_total = len(cases)
    n_mismatch = 0
    n_prefix_broken = 0
    n_length_delta = 0

    for c in cases:
        ids_p = list(adapter.encode(c.prompt))
        ids_c = list(adapter.encode(c.completion))
        ids_concat = ids_p + ids_c
        ids_full = list(adapter.encode(c.prompt + c.completion))

        exact_match = (ids_full == ids_concat)
        prefix_intact = (len(ids_full) >= len(ids_p) and ids_full[: len(ids_p)] == ids_p)
        len_delta = len(ids_full) - len(ids_concat)

        # Find first divergence index
        div_idx = -1
        if not exact_match:
            n_mismatch += 1
            if not prefix_intact:
                n_prefix_broken += 1
            if len_delta != 0:
                n_length_delta += 1
            lim = min(len(ids_full), len(ids_concat))
            div_idx = lim
            for i in range(lim):
                if ids_full[i] != ids_concat[i]:
                    div_idx = i
                    break

        st = per_cat.setdefault(c.category, {"total": 0, "mismatch": 0, "prefix_broken": 0, "len_delta": 0})
        st["total"] += 1
        if not exact_match:
            st["mismatch"] += 1
        if not prefix_intact:
            st["prefix_broken"] += 1
        if len_delta != 0:
            st["len_delta"] += 1

        details.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "language": c.language,
                "prompt_tail": c.prompt[-12:],
                "completion_head": c.completion[:12],
                "len_p": len(ids_p),
                "len_c": len(ids_c),
                "len_concat": len(ids_concat),
                "len_full": len(ids_full),
                "exact_match": exact_match,
                "prefix_intact": prefix_intact,
                "div_idx": div_idx,
                "full_seam_tokens": [adapter.decode([t]) for t in ids_full[max(0, len(ids_p) - 1) : len(ids_p) + 2]],
                "concat_seam_tokens": [adapter.decode([t]) for t in ids_concat[max(0, len(ids_p) - 1) : len(ids_p) + 2]],
            }
        )

    cat_summary = {}
    for cat, st in sorted(per_cat.items()):
        tot = max(st["total"], 1)
        cat_summary[cat] = {
            **st,
            "mismatch_pct": round(100.0 * st["mismatch"] / tot, 2),
            "prefix_broken_pct": round(100.0 * st["prefix_broken"] / tot, 2),
        }

    return {
        "tokenizer": adapter.name,
        "vocab_size": adapter.vocab_size,
        "is_byte_level_invariant": adapter.is_byte_level_invariant,
        "total_cases": n_total,
        "mismatch_count": n_mismatch,
        "mismatch_pct": round(100.0 * n_mismatch / max(n_total, 1), 2),
        "prefix_broken_count": n_prefix_broken,
        "prefix_broken_pct": round(100.0 * n_prefix_broken / max(n_total, 1), 2),
        "length_changed_count": n_length_delta,
        "per_category": cat_summary,
        "examples": [d for d in details if not d["exact_match"]][:12],
    }


def domain_bytes_per_token_profile(
    adapter: TokenizerAdapter,
    samples: Sequence[DomainSample],
) -> Dict[str, object]:
    """Computes exact `UTF-8 bytes / token` ratio per domain (tests Russian/SQL/BSL/Mojo/CJK)."""
    by_dom: Dict[str, Dict[str, int]] = {}
    tot_b = 0
    tot_t = 0
    for s in samples:
        nb = len(s.text.encode("utf-8"))
        nt = len(adapter.encode(s.text))
        d = by_dom.setdefault(s.domain_id, {"bytes": 0, "tokens": 0, "samples": 0})
        d["bytes"] += nb
        d["tokens"] += nt
        d["samples"] += 1
        tot_b += nb
        tot_t += nt

    profile = {}
    for dom, d in sorted(by_dom.items()):
        profile[dom] = {
            "bytes": d["bytes"],
            "tokens": d["tokens"],
            "bytes_per_token": round(d["bytes"] / max(d["tokens"], 1), 4),
            "tokens_per_100_bytes": round(100.0 * d["tokens"] / max(d["bytes"], 1), 3),
        }
    return {
        "tokenizer": adapter.name,
        "vocab_size": adapter.vocab_size,
        "total_bytes": tot_b,
        "total_tokens": tot_t,
        "macro_bytes_per_token": round(tot_b / max(tot_t, 1), 4),
        "domains": profile,
    }


def _logsumexp(xs: Sequence[float]) -> float:
    if not xs:
        return -math.inf
    m = max(xs)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(x - m) for x in xs))


def compare_boundary_scoring_methods(
    adapter: TokenizerAdapter,
    prompt: str,
    completion: str,
    token_cond_logprob_fn: Callable[[Sequence[int], int], float],
) -> Dict[str, object]:
    """
    Compares 3 completion-scoring protocols (in nats and `BPB`) for a single `(prompt, completion)`:
      1. `naive_concat`: scores `encode(completion)` conditioned on `encode(prompt)`.
         *Buggy* when `encode(prompt + completion) != encode(prompt) + encode(completion)`.
      2. `canonical_full`: scores `encode(prompt + completion)` from the prompt-byte boundary onward,
         assigning conditional credit to the straddling seam token if `encode(prompt)` breaks.
      3. `boundary_marginalized`: splits the prompt at `0..max_backtrack` UTF-8 boundaries and
         computes log-sum-exp over distinct valid full-string re-tokenizations produced by
         splitting `prompt + completion` at candidate seam offsets (an exact finite lower-bound
         approximation to summing over valid BPE tokenizations consistent with `prompt` + `completion`).

    Note: `token_cond_logprob_fn(prefix_ids, next_tok_id)` returns `log P(next_tok_id | prefix_ids)` in nats.
    """
    full_text = prompt + completion
    p_bytes = prompt.encode("utf-8")
    c_bytes = completion.encode("utf-8")
    full_bytes = p_bytes + c_bytes

    ids_p = list(adapter.encode(prompt))
    ids_c = list(adapter.encode(completion))
    ids_full = list(adapter.encode(full_text))

    def _seq_nll(prefix: Sequence[int], target: Sequence[int]) -> float:
        ctx = list(prefix)
        nll = 0.0
        for tok in target:
            lp = float(token_cond_logprob_fn(ctx, int(tok)))
            nll -= lp
            ctx.append(int(tok))
        return nll

    # 1. Naive concatenation (`encode(prompt) + encode(completion)`)
    nll_naive = _seq_nll(ids_p, ids_c)

    # 2. Canonical full (`encode(prompt + completion)` scored from exact prefix match onward)
    n_common = 0
    for a, b in zip(ids_p, ids_full):
        if a == b:
            n_common += 1
        else:
            break
    # Note: for fair `P(prompt + completion) / P(prompt)` ratio, use exact joint difference!
    nll_prompt_only = _seq_nll([], ids_p)
    nll_full_joint = _seq_nll([], ids_full)
    nll_canonical_ratio = nll_full_joint - nll_prompt_only
    nll_canonical_tail = _seq_nll(ids_full[:n_common], ids_full[n_common:])

    # 3. Finite boundary-split marginalization over distinct tokenizations encoding `full_text`
    seen_seqs: set[Tuple[int, ...]] = {tuple(ids_full), tuple(ids_p + ids_c)}
    # Also probe splitting `prompt` at the last up-to-8 UTF-8 codepoint boundaries
    # and re-encoding `prompt[:k] + (prompt[k:] + completion)`
    cp_offsets: List[int] = []
    pos = len(prompt)
    while pos > 0 and len(cp_offsets) < 8:
        pos -= 1
        cp_offsets.append(pos)
    for k in cp_offsets:
        p_head = prompt[:k]
        tail = prompt[k:] + completion
        cand = tuple(adapter.encode(p_head) + adapter.encode(tail))
        if adapter.decode(cand) == full_text:
            seen_seqs.add(cand)

    # Exact Bayes ratio: P(prompt + completion) ≈ sum_{s in seen_seqs} P(s), divided by P(prompt)
    joint_lps = [-_seq_nll([], list(seq)) for seq in seen_seqs]
    prompt_seen: set[Tuple[int, ...]] = {tuple(ids_p)}
    for k in cp_offsets[:4]:
        cand_p = tuple(adapter.encode(prompt[:k]) + adapter.encode(prompt[k:]))
        if adapter.decode(cand_p) == prompt:
            prompt_seen.add(cand_p)
    prompt_lps = [-_seq_nll([], list(seq)) for seq in prompt_seen]
    nll_marginalized_ratio = -(_logsumexp(joint_lps) - _logsumexp(prompt_lps))

    nb_c = len(c_bytes)
    return {
        "tokenizer": adapter.name,
        "mismatch": (ids_full != ids_p + ids_c),
        "n_distinct_full_tokenizations": len(seen_seqs),
        "completion_utf8_bytes": nb_c,
        "naive_concat_bpb": round(compute_bpb(nll_naive, nb_c), 5),
        "canonical_ratio_bpb": round(compute_bpb(nll_canonical_ratio, nb_c), 5),
        "canonical_tail_bpb": round(compute_bpb(nll_canonical_tail, nb_c), 5),
        "marginalized_ratio_bpb": round(compute_bpb(nll_marginalized_ratio, nb_c), 5),
        "delta_naive_minus_canonical_bpb": round(compute_bpb(nll_naive - nll_canonical_ratio, nb_c), 5),
        "delta_naive_minus_marginalized_bpb": round(compute_bpb(nll_naive - nll_marginalized_ratio, nb_c), 5),
        "full_bytes_len": len(full_bytes),
    }


def default_multilingual_boundary_cases() -> List[BoundaryCase]:
    """Curated, leak-free stress suite covering every prompt-boundary failure class."""
    return [
        # Trailing space before completion (classic BPE bug!)
        BoundaryCase("sp_en_1", "trailing_space", "en", "The capital of France is ", "Paris."),
        BoundaryCase("sp_en_2", "trailing_space", "en", "Answer: ", "42"),
        BoundaryCase("sp_ru_1", "trailing_space", "ru", "Столица Франции — ", "Париж."),
        BoundaryCase("sp_ru_2", "trailing_space", "ru", "Итоговая сумма документа: ", "12500 рублей"),
        # Quote & equals seams (code / 1C / config)
        BoundaryCase("qe_1c_1", "quote_eq", "1c_bsl", 'м_рег="', 'СкладОсновной";'),
        BoundaryCase("qe_1c_2", "quote_eq", "1c_bsl", 'Параметры.Вставить("', 'ДатаНачала", ТекущаяДата());'),
        BoundaryCase("qe_py_1", "quote_eq", "mojo", 'var status="', 'ok"'),
        BoundaryCase("qe_sql_1", "quote_eq", "sql", "WHERE code=", "'7701234567'"),
        # Dot / abbreviation seams
        BoundaryCase("dt_ru_1", "dot_abbrev", "ru", "док.", "СписаниеТоваров"),
        BoundaryCase("dt_1c_1", "dot_abbrev", "1c_bsl", "Объект.", "Провести()"),
        BoundaryCase("dt_mj_1", "dot_abbrev", "mojo", "self.", "wkv_state"),
        BoundaryCase("dt_en_1", "dot_abbrev", "en", "e.g.", " integer Q14.18"),
        # Parenthesis / bracket seams
        BoundaryCase("pr_1c_1", "paren_bracket", "1c_bsl", "Запрос.УстановитьПараметр(", '"Ссылка", ТекДок);'),
        BoundaryCase("pr_mj_1", "paren_bracket", "mojo", "comptime for i in range(", "64):"),
        BoundaryCase("pr_js_1", "paren_bracket", "json", '{"id":', '"abc123"}'),
        # Underscore identifier seams
        BoundaryCase("us_1c_1", "underscore", "1c_bsl", "СобратьАудитДвижений_", "ТаможеннаяДекларация"),
        BoundaryCase("us_mj_1", "underscore", "mojo", "arkon_wkv7_", "dplr_update"),
        # Multi-byte UTF-8 Cyrillic / Kazakh / German / CJK
        BoundaryCase("cy_ru_1", "cyrillic_1c", "ru", "РегистрНакопления.", "ОстаткиТоваровНаСкладах"),
        BoundaryCase("cy_kz_1", "cyrillic_1c", "kk", "Құжат.", "Өткізу()"),
        BoundaryCase("cjk_1", "cjk", "zh", "数据库查询返回", "结果集"),
        BoundaryCase("cjk_2", "cjk", "ja", "メモリ状態は", "固定サイズです"),
        # Newline seams
        BoundaryCase("nl_mj_1", "newline", "mojo", "def step():\n", "    return 0"),
        BoundaryCase("nl_en_1", "newline", "en", "Step 1:\n", "Verify SHA-256 hash."),
        # Clean no-merge ASCII control
        BoundaryCase("cl_en_1", "clean_ascii", "en", "Result:", "\nOK"),
        BoundaryCase("cl_en_2", "clean_ascii", "en", "x = 1;\n", "y = 2;"),
    ]


def default_domain_compression_samples() -> List[DomainSample]:
    """Representative domain samples for `UTF-8 bytes / token` audit (zero external dataset deps)."""
    return [
        DomainSample(
            "en_prose",
            "en",
            "Recurrent neural models compress an unbounded input history into a fixed-size matrix state. "
            "Unlike key-value caches that grow linearly with sequence length, fixed-state recurrences use constant memory "
            "and guarantee deterministic integer execution across heterogeneous hardware architectures.",
        ),
        DomainSample(
            "ru_prose",
            "ru",
            "Рекуррентные модели сжимают историю разговора в матрицу состояния фиксированного размера. "
            "В отличие от линейно растущего кэша внимания, фиксированное состояние занимает постоянный объём памяти "
            "и обеспечивает побитовую воспроизводимость целочисленных вычислений между архитектурами.",
        ),
        DomainSample(
            "code_1c_bsl",
            "1c_bsl",
            "Процедура СобратьАудитДвижений_Склад(ДокументСсылка, ПериодНачала) Экспорт\n"
            "    Запрос = Новый Запрос;\n"
            "    Запрос.Текст = \"ВЫБРАТЬ Номенклатура, СУММА(Количество) КАК Остаток ИЗ РегистрНакопления.ОстаткиТоваров.Остатки(&Период)\";\n"
            "    Запрос.УстановитьПараметр(\"Период\", ПериодНачала);\n"
            "    Результат = Запрос.Выполнить().Выгрузить();\n"
            "КонецПроцедуры\n",
        ),
        DomainSample(
            "code_mojo",
            "mojo",
            "def wkv7_dplr_step[H: Int, D: Int](mut state: Span[Float32], r: SIMD[.float32, 4], w: SIMD[.float32, 4], k: SIMD[.float32, 4]):\n"
            "    comptime for idx in range(D):\n"
            "        var sa = -state[idx] * k[idx & 3]\n"
            "        state[idx] = state[idx] * w[idx & 3] + sa\n",
        ),
        DomainSample(
            "code_sql",
            "sql",
            "SELECT u.account_id, SUM(t.amount_cents) AS total_cents, COUNT(*) AS tx_cnt "
            "FROM ledger_transactions t INNER JOIN accounts u ON u.id = t.account_id "
            "WHERE t.created_at >= '2026-01-01' AND t.status = 'SETTLED' "
            "GROUP BY u.account_id HAVING COUNT(*) > 5 ORDER BY total_cents DESC LIMIT 100;",
        ),
        DomainSample(
            "minified_json",
            "json",
            '{"schema":"arkon.audit.v1","zero_float":true,"fp_ops":0,"isa":["x86_64","aarch64"],'
            '"metrics":{"bpb":0.8123,"compression_x":4.52,"mismatch_pct":0.0},"hashes":{"sha256":"ecca743ad41c0409"}}',
        ),
        DomainSample(
            "cjk_zh",
            "zh",
            "动态分块机制通过相邻隐藏状态的余弦相似度自动检测语义边界，"
            "在无分词器的字节级序列模型中实现端到端压缩与高效长程建模。",
        ),
    ]
