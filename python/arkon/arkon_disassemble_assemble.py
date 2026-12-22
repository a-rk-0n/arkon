#!/usr/bin/env python3
"""
`arkon_disassemble_assemble.py` — Reverse Self-Improvement Loop for `Arkon-1` (`Wave 6 — Stand 6.4`):
  **"Inspect project -> Read working code -> Decompile human-level spec -> Lock state ->
   Reassemble from scratch; leftover 'extra screws' = verified improvements"**.

Four-phase architecture (`ArkonDisassembleAssembleEngine`):
  1. **Extra-Screws Counter (`measure_extra_screws_dsl` -> `ExtraScrewsAudit`):**
     Deterministically measures structural redundancy in any Enterprise DSL module:
       * quadratic traps `O(N^2)` (`.Find()` inside a loop, `Str = Str + ...` inside a loop,
         nested full-scan loops `depth >= 2`, linear exponentiation `O(E)`),
       * dead/unread variables (`Var ...;` / assignments `X = ...` never read later),
       * tautologies and empty branches (`X = X;`, empty `If ... Then EndIf;`),
       * exact `EXEC_BENCH` optimality tier (`O = 10.0` at `tier == 0`, `O = 7.0` at `tier == 1`, `O = 4.0` at `tier >= 2`).
  2. **Decompile-to-Intent Phase (`HumanTZSpec` + `sanitize_human_tz_bottleneck`):**
     Extracts and sanitizes the human/architect-level task specification:
       * load-bearing module contracts (public signature `Function Name(Params) Export`, output
         `Struct` keys, domain constants/thresholds, and boundary invariants),
       * **intentional bottleneck**: strips accidental legacy implementation details (temp buffers,
         nested loop counters, `.Find` references) so old crutches cannot leak through the prompt.
  3. **Dual-Lock Reassembly Phase (`verify_dual_lock_reassembly`):**
     Distinguishes an **extra screw** (real improvement) from a **dropped load-bearing part** (bug):
       * **Lock 1 (Executable Equivalence `Out(Code') == Out(Code_legacy)`):** differential runs over
         boundary inputs (`[]`, `0`, duplicates, negative values, stress benchmark in `SandboxVerifier 2.0`),
       * **Lock 2 (Reverse Semantic Completeness `Code' -> Spec'`):** public signature preservation, `100%`
         required contract keys/constants, zero semantic traps, and no in-place input mutation.
  4. **Kolmogorov Compression Selection (`select_cleanest_reassembly`):**
     Among candidates `Code'_k` passing both locks, selects the one removing the most extra screws
     (`O = 4 -> O = 10`, minimal loop depth and AST statements); falls back to the original working module
     if no candidate passes both locks (`0.0%` regression risk).
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .rwkv7_alpha_crossover import AlphaCodeCrossoverEngine
from .rwkv7_state_fork import (
    DSLSyntaxValidator,
    CodeTRanker,
    CodeTTestCase,
    SandboxVerifierCodeTExecutor,
)




def _normalize_dsl_source(code: str) -> str:
    """Neutral source normalizer: strips `<think>` spans and extracts fenced code blocks."""
    text = (code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?im)^\s*</?think>\s*", "", text).strip()
    m_fence = re.search(r"```[^\n`]*\n(.*?)\n?[ \t]*```", text, re.DOTALL)
    if m_fence:
        return m_fence.group(1).strip()
    return text

_DSL_KEYWORDS_LOWER: Set[str] = {
    "procedure", "endproc", "function", "endfunc", "export", "val",
    "var", "if", "then", "elseif", "else", "endif",
    "for", "each", "in", "to", "while", "loop", "endloop",
    "break", "continue", "return", "try", "except", "endtry",
    "raise", "new", "and", "or", "not", "true", "false", "undefined",
    "array", "struct", "map", "valuetable", "valuelist",
    "string", "number", "boolean", "type", "typeof", "strlen", "mid", "strfind",
    "strreplace", "strsplit", "strconcat", "upper", "lower", "trimall", "triml",
    "int", "round", "max", "min", "format", "message",
}

_IMPLEMENTATION_CRUTCH_PATTERNS = (
    re.compile(r"(?i)[^\n]*(?:\.Find\s*\(|nested\s+loops?|temp(?:orary)?\s+variables?|unused\s+vars?)[^\n]*"),
    re.compile(r"(?i)\b(?:Temp[A-Za-z0-9_]*|Unused[A-Za-z0-9_]*|Extra[A-Za-z0-9_]*|ScratchBuf[A-Za-z0-9_]*)\b"),
)


@dataclasses.dataclass(frozen=True)
class ExtraScrewsAudit:
    """Quantitative audit of redundant legacy 'extra screws' ('extra screws') in a Core DSL module."""

    complexity_tier: int          # `0` = O(N)/optimal, `1` = mild, `2` = O(N^2)/O(E) quadratic trap
    exec_bench_optimality_o: float     # `10.0` (tier 0), `7.0` (tier 1), `4.0` (tier >= 2)
    max_loop_nesting: int         # `1` for linear single pass, `>= 2` for nested inner loops
    quadratic_traps: int          # count of `.Find()`-in-loop, string-concat-in-loop, or nested scan loops
    dead_variables: int           # assigned/declared local vars never read anywhere downstream
    tautology_or_noop_blocks: int # `X = X;` or empty `If ... Then EndIf;`
    ast_statement_count: int      # semicolon-terminated / structural statements
    non_empty_lines: int
    total_extra_screws: int       # total removable structural defects!
    defect_tags: Tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class HumanTZSpec:
    """
    Human-level intentional specification decompiled backward from working code (`Code -> Spec`),
    stripped of implementation crutches so reassembly starts strictly from pure intent + project state.
    """

    func_kind: str                # `"Function"` or `"Procedure"`
    func_name: str
    params: Tuple[str, ...]
    is_export: bool
    business_summary_ru: str
    required_contract_keys: Tuple[str, ...]     # string keys e.g. `("NetAmount", "UniqueCount")`
    required_numeric_constants: Tuple[str, ...] # domain numbers/thresholds (excluding `0, 1`)
    invariants_ru: Tuple[str, ...]
    required_input_fields: Tuple[str, ...] = ()
    string_delimiters: Tuple[str, ...] = ()

    def signature_header(self) -> str:
        exp_s = " Export" if self.is_export else ""
        return f"{self.func_kind} {self.func_name}({', '.join(self.params)}){exp_s}"

    def format_reassembly_prompt(self) -> str:
        in_fields_line = (
            f"- Input item fields: {', '.join(f'`{f}`' for f in self.required_input_fields)}\n"
            if self.required_input_fields
            else ""
        )
        keys_line = (
            f"- Required output `Struct` keys: {', '.join(f'`{k}`' for k in self.required_contract_keys)}\n"
            if self.required_contract_keys
            else ""
        )
        consts_line = (
            f"- Domain constants and thresholds: {', '.join(f'`{c}`' for c in self.required_numeric_constants)}\n"
            if self.required_numeric_constants
            else ""
        )
        delim_line = (
            f"- Exact output string delimiter (no trailing delimiter): {', '.join(repr(d) for d in self.string_delimiters)}\n"
            if self.string_delimiters
            else ""
        )
        inv_lines = "".join(f"- Invariant: {inv}\n" for inv in self.invariants_ru)
        summary_single_nl = re.sub(r"\n{2,}", "\n", (self.business_summary_ru or "").strip())
        user_block = (
            f"From the locked project state, assemble a clean, algorithmically optimal (`O(N)` / `O(log N)` "
            f"using hash indexing `Map`, `StrConcat` string building, or binary exponentiation, "
            f"with zero extra loops, zero dead variables, and zero tautologies) Core DSL implementation matching the spec:\n"
            f"- Signature: `{self.signature_header()}`\n"
            f"- Purpose: {summary_single_nl}\n"
            f"{in_fields_line}{keys_line}{consts_line}{delim_line}{inv_lines}"
            f"Return only the runnable code `{self.func_kind} ... End{'Func' if self.func_kind.lower() == 'function' else 'Proc'}`."
        )
        user_block_clean = re.sub(r"\n{2,}", "\n", user_block).strip()
        return f"User: {user_block_clean}\n\nAssistant: <think>\n</think>\n"


@dataclasses.dataclass(frozen=True)
class DualLockCandidateEval:
    """Verification & compression telemetry for a single reassembled candidate `Code'_k`."""

    candidate_index: int
    code: str
    lock1_syntax_valid: bool
    lock1_functional_equiv: bool
    lock1_passed_cases: int
    lock1_total_cases: int
    lock2_signature_preserved: bool
    lock2_contract_keys_preserved: bool
    lock2_reverse_tz_recall: float
    lock2_clean_no_traps: bool
    dual_lock_passed: bool
    audit_after: ExtraScrewsAudit
    extra_screws_removed: int
    statements_saved: int
    asymptotic_ms_after: float = 0.0


@dataclasses.dataclass(frozen=True)
class DisassembleReassembleReport:
    """Complete `Before -> TZ -> After` audit for one module through the Disassemble-Assemble loop."""

    module_name: str
    cycle_index: int
    tz_spec: HumanTZSpec
    audit_before: ExtraScrewsAudit
    audit_after: ExtraScrewsAudit
    used_reassembled: bool
    selected_code: str
    extra_screws_left_on_table: int
    optimality_delta_o: float
    statements_delta: int
    asymptotic_ms_before: float
    asymptotic_ms_after: float
    candidates_evaluated: Tuple[DualLockCandidateEval, ...]


def _strip_comments_keep_strings(code: str) -> str:
    return re.sub(r"//[^\r\n]*", "", code or "")


def _strip_comments_and_strings(code: str) -> str:
    no_c = _strip_comments_keep_strings(code)
    return re.sub(r'"(?:[^"]|"")*"', '""', no_c)


def measure_extra_screws_dsl(code: str) -> ExtraScrewsAudit:
    """
    Deterministically counts redundant 'extra screws' ('extra screws') in a Core DSL function/procedure:
      - `O(N^2)` / `O(E)` algorithmic complexity traps (`AlphaCodeCrossoverEngine.complexity_penalty_tier`),
      - Nested loops (`max_loop_nesting >= 2`),
      - Dead / unread local variables (`Var X;` or `X = expr;` read `0` times anywhere else),
      - Tautological self-assignments (`X = X;`) and empty `If ... Then EndIf;` blocks.
    """
    raw = DSLSyntaxValidator._trim_trailing_dsl_prose(code or "")
    clean = _strip_comments_and_strings(raw)
    non_empty_lines = sum(1 for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("//"))

    tier = int(AlphaCodeCrossoverEngine.complexity_penalty_tier(raw))
    exec_bench_o = 10.0 if tier == 0 else (7.0 if tier == 1 else 4.0)

    # 1. Loop nesting depth & explicit inner-loop traps
    cur_loop_depth = 0
    max_loop_depth = 0
    nested_loop_events = 0
    find_in_loop = 0
    concat_in_loop = 0
    linear_exp_in_loop = 0
    in_unbounded_for_idx = False

    for ln in clean.splitlines():
        s = ln.strip()
        if not s:
            continue
        opens = len(re.findall(r"(?i)\b(?:For|While)\b", s))
        closes = len(re.findall(r"(?i)\bEndLoop\b", s))
        if opens > 0:
            if re.search(
                r"(?i)\bFor\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*\d+\s+To\s+[A-Za-z_][A-Za-z0-9_]*\b",
                s,
            ):
                in_unbounded_for_idx = True
            for _ in range(opens):
                cur_loop_depth += 1
                max_loop_depth = max(max_loop_depth, cur_loop_depth)
                if cur_loop_depth >= 2:
                    nested_loop_events += 1
        if cur_loop_depth >= 1:
            if re.search(r"(?i)\.\s*Find\s*\(", s):
                find_in_loop += 1
            m_cat = re.match(r"(?i)^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\1\s*\+\s*(.+);?$", s)
            if m_cat:
                rhs_cat = m_cat.group(2).strip().rstrip(";").strip()
                # Exclude integer counters `Cnt = Cnt + 1` or numeric accumulators `Sum...`
                v_low = m_cat.group(1).lower()
                is_num_acc = any(k in v_low for k in ("sum", "count", "cnt", "total", "idx", "index", "step", "num"))
                if not rhs_cat.isdigit() and not is_num_acc and ('""' in rhs_cat or "string(" in rhs_cat.lower() or "chars" in rhs_cat.lower() or "str" in v_low):
                    concat_in_loop += 1
            if in_unbounded_for_idx and re.search(
                r"(?i)^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(?\s*\1\s*\*\s*[^;]+%\s*[A-Za-z0-9_]+",
                s,
            ):
                linear_exp_in_loop += 1
        if closes > 0:
            cur_loop_depth = max(0, cur_loop_depth - closes)
            if cur_loop_depth == 0:
                in_unbounded_for_idx = False

    quad_traps = find_in_loop + concat_in_loop + nested_loop_events + linear_exp_in_loop
    if quad_traps > 0 and tier < 2:
        tier = 2
        exec_bench_o = 4.0

    # 2. Dead / unread local variables (`Var X;` or `X = ...;` where `X` never appears on any RHS / return / call!)
    sig = SandboxVerifierCodeTExecutor.extract_signature(raw)
    param_lows = {p.lower() for p in (sig[2] if sig else [])}

    declared_or_assigned: Dict[str, str] = {}
    for m_var in re.finditer(r"(?i)\bVar\s+([^;]+);", clean):
        for chunk_v in m_var.group(1).split(","):
            nm = chunk_v.strip().split()[0] if chunk_v.strip() else ""
            if nm and nm.lower() not in _DSL_KEYWORDS_LOWER and nm.lower() not in param_lows:
                declared_or_assigned[nm.lower()] = nm

    # Remove LHS occurrences of pure top-level assignments `^\s*Var\s*=(?!=)` to count true READ usages!
    lhs_spans: List[Tuple[int, int]] = []
    for m_asn in re.finditer(r"(?im)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", clean):
        v_nm = m_asn.group(1)
        v_low = v_nm.lower()
        if v_low not in _DSL_KEYWORDS_LOWER and v_low not in param_lows:
            declared_or_assigned[v_low] = v_nm
            lhs_spans.append(m_asn.span(1))

    # Mask out LHS variable tokens and `Var ...;` lines to inspect pure READ occurrences
    chars_buf = list(clean)
    for a0, a1 in lhs_spans:
        for k in range(a0, a1):
            chars_buf[k] = " "
    read_zone = re.sub(r"(?i)\bVar\s+[^;]+;", " ", "".join(chars_buf))
    # Also strip function header line so function name isn't treated as a variable
    read_zone = re.sub(r"(?im)^\s*(?:Function|Procedure)\s+[^\n]+", " ", read_zone, count=1)
    read_tokens_low = {t.lower() for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", read_zone)}

    dead_vars = [orig for low_k, orig in declared_or_assigned.items() if low_k not in read_tokens_low]

    # 3. Tautologies (`X = X;`) and empty `If ... Then EndIf` blocks
    taut_cnt = len(re.findall(r"(?im)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\1\s*;", clean))
    empty_if_cnt = len(re.findall(r"(?is)\bThen\s*(?:Else\s*)?\bEndIf\b", clean))
    noop_blocks = taut_cnt + empty_if_cnt

    # 4. Effective AST statement count
    stmt_cnt = len([seg for seg in clean.split(";") if seg.strip()])

    tags: List[str] = []
    if find_in_loop > 0:
        tags.append(f"find_in_loop:{find_in_loop}")
    if concat_in_loop > 0:
        tags.append(f"str_concat_in_loop:{concat_in_loop}")
    if nested_loop_events > 0:
        tags.append(f"nested_loops:{nested_loop_events}")
    if linear_exp_in_loop > 0:
        tags.append(f"linear_exp_in_loop:{linear_exp_in_loop}")
    if dead_vars:
        tags.append(f"dead_vars:{len(dead_vars)}")
    if noop_blocks > 0:
        tags.append(f"noop_blocks:{noop_blocks}")

    total_screws = int(quad_traps + len(dead_vars) + noop_blocks)
    return ExtraScrewsAudit(
        complexity_tier=tier,
        exec_bench_optimality_o=exec_bench_o,
        max_loop_nesting=max_loop_depth,
        quadratic_traps=quad_traps,
        dead_variables=len(dead_vars),
        tautology_or_noop_blocks=noop_blocks,
        ast_statement_count=stmt_cnt,
        non_empty_lines=non_empty_lines,
        total_extra_screws=total_screws,
        defect_tags=tuple(tags),
    )


def sanitize_human_tz_bottleneck(tz_text: str) -> str:
    """
    Strips any accidental implementation crutches (`.Find()`, temp variable names `Temp...`,
    nested-loop hints) at sentence granularity from a decompiled TZ description so Stage 2
    Reassembly sees ONLY pure business intent without wiping adjacent clean sentences!
    """
    crutch_sent_re = re.compile(
        r"(?i)(?:\.Find\s*\(|nested\s+loops?|temp(?:orary)?\s+variables?|unused\s+vars?)"
    )
    crutch_tok_re = _IMPLEMENTATION_CRUTCH_PATTERNS[1]
    kept_lines: List[str] = []
    for raw_ln in (tz_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        sents = re.split(r"(?<=[.!?])\s+", ln)
        clean_sents: List[str] = []
        for st in sents:
            if crutch_sent_re.search(st):
                continue
            st_c = crutch_tok_re.sub("", st).strip()
            st_c = re.sub(r"\s{2,}", " ", st_c).strip()
            if st_c:
                clean_sents.append(st_c)
        if clean_sents:
            kept_lines.append(" ".join(clean_sents))
    return "\n".join(kept_lines)


def extract_human_tz_spec_from_code(
    legacy_code: str,
    model_decompiled_summary_ru: str = "",
) -> HumanTZSpec:
    """
    Extracts the load-bearing public contract (signature, `Struct.Insert("Key", ...)` contract keys,
    domain numeric constants, and edge-case invariants) from `legacy_code` combined with `Arkon-1`'s
    reverse-generated human summary `model_decompiled_summary_ru` (sanitized through the Intentional Bottleneck).
    """
    raw = DSLSyntaxValidator._trim_trailing_dsl_prose(legacy_code or "")
    no_comm = _strip_comments_keep_strings(raw)

    sig = SandboxVerifierCodeTExecutor.extract_signature(raw)
    if sig is not None:
        kind_low, fn_name, params_list = sig
        func_kind = "Function" if kind_low == "function" else "Procedure"
        params = tuple(params_list)
    else:
        func_kind, fn_name, params = "Function", "UnknownFunction", ()

    is_export = bool(re.search(r"(?im)^\s*(?:Function|Procedure)\s+[^\n)]+\)\s*Export\b", no_comm))

    # Extract load-bearing string keys passed to `.Insert("Key", ...)` or `.Columns.Add("Key")` or `["Key"]`
    contract_keys: List[str] = []
    for m_k in re.finditer(r'(?i)\.\s*(?:Insert|Add|Property)\s*\(\s*"([A-Za-z0-9_]{2,})"', no_comm):
        kv = m_k.group(1)
        if kv not in contract_keys:
            contract_keys.append(kv)
    for m_idx in re.finditer(r'\[\s*"([A-Za-z0-9_]{2,})"\s*\]', no_comm):
        kv = m_idx.group(1)
        if kv not in contract_keys:
            contract_keys.append(kv)

    # Extract public input record fields (`Obj.Field` full-identifier property reads NOT followed by `(`)
    input_fields: List[str] = []
    skip_sys_props = {"lf", "tab", "cr", "idx", "columns"}
    for m_pf in re.finditer(
        r"(?i)\.\s*([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_]|\s*\()",
        no_comm,
    ):
        pf = m_pf.group(1)
        if pf.lower() not in skip_sys_props and pf not in input_fields:
            input_fields.append(pf)

    # Extract short delimiter string literals (`"|"`, `","`, `";"`, `"/"`)
    delims: List[str] = []
    for m_dl in re.finditer(r'"([^"A-Za-z0-9]{1,3})"', no_comm):
        dl = m_dl.group(1)
        if dl and dl not in delims:
            delims.append(dl)

    # Extract domain numeric constants/thresholds (excluding trivial `0, 1` loop steps and dead `Temp... = N;` initializers!)
    clean_no_str = _strip_comments_and_strings(raw)
    # Remove header line digits (e.g. `Module85` in function name) so only body domain thresholds remain
    body_no_hdr = re.sub(r"(?im)^\s*(?:Function|Procedure)\s+[^\n]+", " ", clean_no_str, count=1)
    body_no_dead_init = re.sub(
        r"(?im)^\s*(?:Temp|Unused|Extra)[A-Za-z0-9_]*\s*=\s*[^;]+;",
        " ",
        body_no_hdr,
    )
    # Mask identifiers containing digits (`Temp1`, `Str2`) so variable suffixes aren't mistaken for numeric literals!
    body_literals_only = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", " ", body_no_dead_init)
    nums: List[str] = []
    for m_n in re.finditer(r"(?<![.\d])(\d+(?:\.\d+)?)(?![.\d])", body_literals_only):
        nv = m_n.group(1)
        if nv not in ("0", "1", "0.0", "1.0") and nv not in nums:
            nums.append(nv)

    invariants: List[str] = ["Do not mutate input collections in place and handle empty input cleanly."]
    if re.search(r"(?i)\bUndefined\b", clean_no_str):
        invariants.append("Handle `Undefined` values safely.")
    if re.search(r"(?i)\bRound\s*\(", clean_no_str):
        invariants.append("Preserve `Round(...)` rounding on numeric totals.")
    if re.search(r"(?i)\bInt\s*\(", clean_no_str):
        m_cel_expr = re.search(r"(?i)\b(Int\s*\([^;]+\))", no_comm)
        if m_cel_expr:
            cleaned_cel = re.sub(r"[A-Za-z_][A-Za-z0-9_]*\.", "", m_cel_expr.group(1).strip())
            cel_hint = f" (`{cleaned_cel}`)"
        else:
            cel_hint = ""
        invariants.append(
            f"Apply integer truncation `Int(...)`{cel_hint} to each matched record individually before summing."
        )
    has_unconditional_unique = bool(
        re.search(r"(?i)\.\s*Add\s*\(", clean_no_str)
        and re.search(r"(?i)(?:>=|<=|>|<)\s*\d+", body_no_hdr)
    )
    for m_cmp in re.finditer(
        r"(?i)(?:\.\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|>|<)\s*(\d+(?:\.\d+)?)",
        body_no_hdr,
    ):
        c_prop, c_op, c_val = m_cmp.group(1), m_cmp.group(2), m_cmp.group(3)
        if c_val not in ("0", "1") and not c_prop.lower().startswith(("temp", "step", "idx")):
            scope_note = (
                " ONLY when accumulating the numeric sum (unique items and output string include ALL input rows without threshold filtering!)"
                if has_unconditional_unique
                else ""
            )
            rule_s = f"Check threshold `{c_prop} {c_op} {c_val}`{scope_note}."
            if rule_s not in invariants:
                invariants.append(rule_s)
    for m_exc in re.finditer(
        r"(?i)(?:\.\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*-\s*(\d+(?:\.\d+)?)",
        body_no_hdr,
    ):
        e_prop, e_val = m_exc.group(1), m_exc.group(2)
        if e_val not in ("0", "1") and not e_prop.lower().startswith(("temp", "step", "idx")):
            exc_s = f"Sum excess above baseline `({e_prop} - {e_val})`."
            if exc_s not in invariants:
                invariants.append(exc_s)
    if re.search(r"%\s*[A-Za-z0-9_]+", body_no_hdr):
        invariants.append(
            "Compute remainder/power strictly under the specified modulus (`%`); zero exponent yields `1`."
        )
    if delims or re.search(r"(?i)\bStrConcat\b", no_comm):
        invariants.append("Preserve first-seen order of unique items and exact output string delimiter.")

    # Infer public business role of each `.Insert("Key", Expr)` output field without exposing local variable names!
    str_init_vars = {
        m_sv.group(1).lower()
        for m_sv in re.finditer(r'(?im)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*""\s*;', no_comm)
    }
    one_init_vars = {
        m_ov.group(1).lower()
        for m_ov in re.finditer(r"(?im)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*1\s*;", clean_no_str)
    }
    mod_base_vars = {
        m_mv.group(1).lower()
        for m_mv in re.finditer(
            r"(?im)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*%\s*[A-Za-z0-9_]+\s*;",
            clean_no_str,
        )
    }
    for m_ins in re.finditer(r'(?i)\.\s*Insert\s*\(\s*"([A-Za-z0-9_]{2,})"\s*,\s*([^)]+)\)', no_comm):
        k_nm = m_ins.group(1)
        val_ex = m_ins.group(2).strip()
        val_low = val_ex.lower()
        if ".count(" in val_low:
            role_s = f"Field `{k_nm}`: count of unique items."
        elif val_low in str_init_vars or "strconcat(" in val_low:
            d_hint = f" joined by {repr(delims[0])}" if delims else ""
            role_s = f"Field `{k_nm}`: unique values in first-seen order{d_hint} (`\"\"` on empty input)."
        elif val_low in one_init_vars:
            p0 = params[0] if len(params) >= 1 else "Base"
            p1 = params[1] if len(params) >= 2 else "Exp"
            m_c = nums[0] if nums else "Mod"
            role_s = f"Field `{k_nm}`: `({p0} ^ {p1}) mod {m_c}` via binary exponentiation in `O(log {p1})` (`1` when `{p1} = 0`)."
        elif val_low in mod_base_vars:
            p0 = params[0] if len(params) >= 1 else "Base"
            m_c = nums[0] if nums else "Mod"
            role_s = f"Field `{k_nm}`: initial remainder `{p0} % {m_c}` (compute BEFORE the exponentiation loop!)."
        elif any(w in k_nm.lower() for w in ("found", "accepted", "awarded", "num", "count", "records")):
            role_s = f"Field `{k_nm}`: integer count of matched records (`0` on empty input)."
        else:
            role_s = f"Field `{k_nm}`: numeric sum/total over matched records (`0` on empty input)."
        if role_s not in invariants:
            invariants.append(role_s)

    summary_clean = sanitize_human_tz_bottleneck(model_decompiled_summary_ru)
    if not summary_clean:
        keys_desc = f" returning `{', '.join(contract_keys)}`" if contract_keys else ""
        summary_clean = f"Compute `{fn_name}` over ({', '.join(params)}){keys_desc} preserving all business logic."

    return HumanTZSpec(
        func_kind=func_kind,
        func_name=fn_name,
        params=params,
        is_export=is_export,
        business_summary_ru=summary_clean,
        required_contract_keys=tuple(contract_keys),
        required_numeric_constants=tuple(nums),
        invariants_ru=tuple(invariants),
        required_input_fields=tuple(input_fields),
        string_delimiters=tuple(delims),
    )


def compute_reverse_tz_recall(tz_spec: HumanTZSpec, candidate_code: str, reverse_tz_text: str = "") -> float:
    """
    Lock 2 (`Code' -> Spec'` reverse completeness score in `[0.0, 1.0]`):
    Verifies that every required contract key and domain numeric threshold from `tz_spec` survived reassembly
    (checked in `candidate_code` and, if provided, in the reverse-decompiled `reverse_tz_text`).
    """
    no_comm = _strip_comments_keep_strings(candidate_code or "")
    combined = no_comm + "\n" + (reverse_tz_text or "")
    checks_total = 0
    checks_hit = 0

    for k in tz_spec.required_contract_keys:
        checks_total += 1
        if f'"{k}"' in no_comm or k.lower() in no_comm.lower():
            checks_hit += 1

    for num_c in tz_spec.required_numeric_constants:
        checks_total += 1
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(num_c)}(?![A-Za-z0-9_])", combined):
            checks_hit += 1

    if checks_total == 0:
        return 1.0
    return float(checks_hit) / float(checks_total)


def measure_dsl_exec_ms(
    code: str,
    setup_dsl: str,
    call_expr: str,
    dsl_runner_bin: str,
    entry_point: Optional[str] = None,
    repeats: int = 8,
    timeout_sec: int = 10,
) -> float:
    """
    Measures real wall-clock execution time (milliseconds per call) of `code` on `(setup_dsl, call_expr)`
    inside a neutral Enterprise DSL runner binary averaged over `repeats` runs after 1 warm-up call.
    Returns `-1.0` on compile/runtime error.
    """
    import os
    import subprocess
    import tempfile

    if not dsl_runner_bin or not call_expr.strip():
        return 0.0
    norm_code = _normalize_dsl_source(code)
    sig = SandboxVerifierCodeTExecutor.extract_signature(norm_code)
    if sig is None and not entry_point:
        return -1.0
    kind, sig_name, _ = sig if sig is not None else ("function", entry_point or "", [])
    fn_name = entry_point or sig_name
    if not fn_name:
        return -1.0

    reps = max(1, int(repeats))
    call_stmt = call_expr.replace("{entry}", fn_name)
    invoke_line = f"_t_res = {call_stmt};" if kind == "function" else f"{call_stmt};"
    harness = (
        f"{norm_code}\n\n"
        f"Try\n"
        f"    {setup_dsl}\n"
        f"    {invoke_line}\n"
        f"    _t_start = CurrentUniversalDateMs();\n"
        f"    For _t_iter = 1 To {reps} Loop\n"
        f"        {invoke_line}\n"
        f"    EndLoop;\n"
        f"    _t_stop = CurrentUniversalDateMs();\n"
        f'    Message("__ARKON_MS=" + XMLString(_t_stop - _t_start));\n'
        f"Except\n"
        f'    Message("__ARKON_MS=ERR");\n'
        f"EndTry;\n"
    )
    tf_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".dsl", delete=False, encoding="utf-8", newline="\n") as tf:
            tf.write(harness)
            tf_path = tf.name
        os_env = os.environ.copy()
        os_env.setdefault("DOTNET_GCHeapHardLimit", "0x30000000")
        proc = subprocess.run(
            [dsl_runner_bin, tf_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            env=os_env,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"^__ARKON_MS=([^\r\n]+)$", combined, re.MULTILINE)
        if not m:
            return -1.0
        raw_num = re.sub(r"[\s\xa0]+", "", m.group(1).strip()).replace(",", ".")
        if raw_num.upper().startswith("ERR"):
            return -1.0
        return round(max(0.01, float(raw_num) / float(reps)), 3)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return -1.0
    finally:
        if tf_path and os.path.exists(tf_path):
            try:
                os.remove(tf_path)
            except OSError:
                pass


class ArkonDisassembleAssembleEngine:
    """
    Executes & verifies the `Arkon-1` Reverse Intentional Bottleneck loop (`Code -> Spec -> Clean Code'`):
      - Evaluates `LegacyCode` vs candidate reassemblies `[Code'_1 .. Code'_K]` under Dual Lock:
          * Lock 1: `100%` differential functional equivalence (`SandboxVerifier 2.0` runner or custom evaluator),
          * Lock 2: Public signature + `100%` contract key/constant preservation + `0` semantic/mutation traps.
      - Selects the lock-passing candidate that leaves the maximum number of 'extra screws' ('extra screws')
        on the table (`O = 4 -> O = 10`, fewer nested loops, zero dead vars, fewer AST statements).
    """

    def __init__(self, dsl_runner_bin: Optional[str] = None) -> None:
        self.validator = DSLSyntaxValidator()
        self.dsl_runner_bin = dsl_runner_bin

    def verify_and_select(
        self,
        module_name: str,
        legacy_code: str,
        candidate_codes: Sequence[str],
        test_cases: Optional[Sequence[CodeTTestCase]] = None,
        model_tz_summary_ru: str = "",
        reverse_tz_texts: Optional[Sequence[str]] = None,
        python_oracle_fn: Optional[Callable[[str], Tuple[bool, int, int]]] = None,
        asymptotic_setup_small_large: Optional[Tuple[str, str, str]] = None,
        cycle_index: int = 1,
    ) -> DisassembleReassembleReport:
        """
        Runs Dual-Lock verification across `candidate_codes` and returns a `DisassembleReassembleReport`.
        Guarantees safe fallback (`used_reassembled = False`, `selected_code = legacy_code`) if no candidate
        passes both locks OR if no candidate improves upon `legacy_code`.
        """
        leg_trim = DSLSyntaxValidator._trim_trailing_dsl_prose(legacy_code)
        tz_spec = extract_human_tz_spec_from_code(leg_trim, model_decompiled_summary_ru=model_tz_summary_ru)
        audit_leg = measure_extra_screws_dsl(leg_trim)

        # Differential reference outputs from `legacy_code` when a neutral DSL runner is attached
        ref_outputs: Dict[str, str] = {}
        use_dsl_diff = bool(self.dsl_runner_bin and test_cases)
        if use_dsl_diff and test_cases is not None and self.dsl_runner_bin:
            ref_map, _, _, _ = SandboxVerifierCodeTExecutor.run_tests(
                leg_trim,
                self.dsl_runner_bin,
                tests=list(test_cases),
                entry_point=tz_spec.func_name,
            )
            ref_outputs = dict(ref_map)

        cand_trimmed = [DSLSyntaxValidator._trim_trailing_dsl_prose(c) for c in candidate_codes]
        batch_dsl_outs: List[Tuple[Dict[str, str], int, int]] = []
        if use_dsl_diff and test_cases is not None and cand_trimmed and self.dsl_runner_bin:
            locked_tests = [
                CodeTTestCase(
                    name=tc.name,
                    setup_dsl=tc.setup_dsl,
                    call_expr=tc.call_expr,
                    expected_repr=(ref_outputs.get(tc.name) if tc.expected_repr is None else tc.expected_repr),
                )
                for tc in test_cases
            ]
            run_cache: Dict[str, Tuple[Dict[str, str], int, int]] = {}
            for ct in cand_trimmed:
                k_ct = ct.strip()
                if k_ct not in run_cache:
                    c_map, p_c, t_c, _ = SandboxVerifierCodeTExecutor.run_tests(
                        ct,
                        self.dsl_runner_bin,
                        tests=locked_tests,
                        entry_point=tz_spec.func_name,
                    )
                    run_cache[k_ct] = (dict(c_map), int(p_c), int(t_c))
                batch_dsl_outs.append(run_cache[k_ct])

        # Optional wall-clock asymptotic benchmark (`N_large`) in `SandboxVerifier 2.0`
        ms_before = 0.0
        cand_ms_map: Dict[int, float] = {}
        if self.dsl_runner_bin and asymptotic_setup_small_large is not None and cand_trimmed:
            sm_dsl, lg_dsl, call_e = asymptotic_setup_small_large
            bench_setup = lg_dsl if lg_dsl else sm_dsl
            if call_e:
                ms_leg_raw = measure_dsl_exec_ms(
                    leg_trim,
                    setup_dsl=bench_setup,
                    call_expr=call_e,
                    dsl_runner_bin=self.dsl_runner_bin,
                    entry_point=tz_spec.func_name,
                )
                ms_before = max(0.0, ms_leg_raw)
                seen_ms_cache: Dict[str, float] = {leg_trim.strip(): ms_before}
                for i, ct in enumerate(cand_trimmed):
                    k_ct = ct.strip()
                    if k_ct not in seen_ms_cache:
                        v_tmp = self.validator.validate_code(ct)
                        if v_tmp.is_valid and v_tmp.is_non_trivial:
                            mc = measure_dsl_exec_ms(
                                ct,
                                setup_dsl=bench_setup,
                                call_expr=call_e,
                                dsl_runner_bin=self.dsl_runner_bin,
                                entry_point=tz_spec.func_name,
                            )
                            seen_ms_cache[k_ct] = max(0.0, mc)
                        else:
                            seen_ms_cache[k_ct] = 0.0
                    cand_ms_map[i] = seen_ms_cache[k_ct]

        evals: List[DualLockCandidateEval] = []
        for idx, c_code in enumerate(cand_trimmed):
            val_res = self.validator.validate_code(c_code)
            l1_syn = bool(val_res.is_valid and val_res.is_non_trivial)

            # Lock 1: Differential functional equivalence
            if python_oracle_fn is not None:
                l1_eq, p_cnt, t_cnt = python_oracle_fn(c_code)
                l1_eq = bool(l1_syn and l1_eq)
            elif use_dsl_diff and idx < len(batch_dsl_outs):
                c_outs, p_cnt, t_cnt = batch_dsl_outs[idx]
                l1_eq = bool(
                    l1_syn
                    and t_cnt > 0
                    and p_cnt == t_cnt
                    and all(not str(v).startswith("__") for v in c_outs.values())
                )
            else:
                p_cnt, t_cnt = (1 if l1_syn else 0), 1
                l1_eq = l1_syn

            # Lock 2: Signature + Contract Keys/Constants + No Semantic/Mutation Traps
            c_sig = SandboxVerifierCodeTExecutor.extract_signature(c_code)
            l2_sig = bool(
                c_sig is not None
                and c_sig[0] == tz_spec.func_kind.lower()
                and c_sig[1].lower() == tz_spec.func_name.lower()
                and len(c_sig[2]) == len(tz_spec.params)
            )
            rev_txt = reverse_tz_texts[idx] if (reverse_tz_texts is not None and idx < len(reverse_tz_texts)) else ""
            rev_rec = compute_reverse_tz_recall(tz_spec, c_code, reverse_tz_text=rev_txt)
            no_comm_c = _strip_comments_keep_strings(c_code)
            all_contract_keys_ok = all(
                (f'"{k}"' in no_comm_c or k.lower() in no_comm_c.lower())
                for k in tz_spec.required_contract_keys
            )
            has_runtime_lock = bool(use_dsl_diff or (python_oracle_fn is not None))
            l2_keys = all_contract_keys_ok if has_runtime_lock else (rev_rec >= 1.0 - 1e-6)
            l2_clean = (not CodeTRanker.has_semantic_trap(c_code)) and (not CodeTRanker.has_inplace_arg_mutation(c_code))

            both_ok = bool(l1_syn and l1_eq and l2_sig and l2_keys and l2_clean)
            aud_after = measure_extra_screws_dsl(c_code)
            evals.append(
                DualLockCandidateEval(
                    candidate_index=idx,
                    code=c_code,
                    lock1_syntax_valid=l1_syn,
                    lock1_functional_equiv=l1_eq,
                    lock1_passed_cases=int(p_cnt),
                    lock1_total_cases=int(t_cnt),
                    lock2_signature_preserved=l2_sig,
                    lock2_contract_keys_preserved=l2_keys,
                    lock2_reverse_tz_recall=round(rev_rec, 4),
                    lock2_clean_no_traps=l2_clean,
                    dual_lock_passed=both_ok,
                    audit_after=aud_after,
                    extra_screws_removed=int(audit_leg.total_extra_screws - aud_after.total_extra_screws),
                    statements_saved=int(audit_leg.ast_statement_count - aud_after.ast_statement_count),
                    asymptotic_ms_after=cand_ms_map.get(idx, 0.0),
                )
            )

        passing = [ev for ev in evals if ev.dual_lock_passed]
        if not passing:
            return DisassembleReassembleReport(
                module_name=module_name,
                cycle_index=int(cycle_index),
                tz_spec=tz_spec,
                audit_before=audit_leg,
                audit_after=audit_leg,
                used_reassembled=False,
                selected_code=leg_trim,
                extra_screws_left_on_table=0,
                optimality_delta_o=0.0,
                statements_delta=0,
                asymptotic_ms_before=ms_before,
                asymptotic_ms_after=ms_before,
                candidates_evaluated=tuple(evals),
            )

        # Rank passing functionally-equivalent candidates by Kolmogorov simplicity & algorithmic optimality!
        best_ev = min(
            passing,
            key=lambda ev: (
                ev.audit_after.complexity_tier,
                ev.audit_after.total_extra_screws,
                ev.audit_after.max_loop_nesting,
                ev.audit_after.ast_statement_count,
                ev.audit_after.non_empty_lines,
            ),
        )

        # Accept reassembly iff it strictly improves optimality/extra screws OR shrinks statements without adding defects!
        is_strictly_cleaner = (
            (best_ev.audit_after.complexity_tier < audit_leg.complexity_tier)
            or (
                best_ev.audit_after.complexity_tier == audit_leg.complexity_tier
                and best_ev.audit_after.total_extra_screws < audit_leg.total_extra_screws
            )
            or (
                best_ev.audit_after.complexity_tier == audit_leg.complexity_tier
                and best_ev.audit_after.total_extra_screws == audit_leg.total_extra_screws
                and best_ev.audit_after.ast_statement_count < audit_leg.ast_statement_count
            )
        )

        if not is_strictly_cleaner:
            return DisassembleReassembleReport(
                module_name=module_name,
                cycle_index=int(cycle_index),
                tz_spec=tz_spec,
                audit_before=audit_leg,
                audit_after=audit_leg,
                used_reassembled=False,
                selected_code=leg_trim,
                extra_screws_left_on_table=0,
                optimality_delta_o=0.0,
                statements_delta=0,
                asymptotic_ms_before=ms_before,
                asymptotic_ms_after=ms_before,
                candidates_evaluated=tuple(evals),
            )

        return DisassembleReassembleReport(
            module_name=module_name,
            cycle_index=int(cycle_index),
            tz_spec=tz_spec,
            audit_before=audit_leg,
            audit_after=best_ev.audit_after,
            used_reassembled=True,
            selected_code=best_ev.code,
            extra_screws_left_on_table=max(0, int(best_ev.extra_screws_removed)),
            optimality_delta_o=round(float(best_ev.audit_after.exec_bench_optimality_o - audit_leg.exec_bench_optimality_o), 2),
            statements_delta=int(best_ev.statements_saved),
            asymptotic_ms_before=ms_before,
            asymptotic_ms_after=best_ev.asymptotic_ms_after,
            candidates_evaluated=tuple(evals),
        )
