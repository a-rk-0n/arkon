"""
Execution-Guided Evolutionary Code Crossover (`rwkv7_alpha_crossover.py`).

Inspired by DeepMind `AlphaEvolve` and Sakana `Darwin Gödel Machine` (Stage 2 of the Master Plan):
Instead of treating `State-Fork B=8` purely as a winner-take-all tournament that discards 7 of 8
candidates, `AlphaCodeCrossoverEngine` detects when *different* branches solved *complementary*
parts of a specification (e.g., Parent A handled empty/boundary edge cases cleanly while Parent B
used an O(N) `Соответствие` / `СтрСоединить` structure or passed a test that Parent A failed),
synthesizes hybrid offspring from both parents + live `SandboxVerifier 2.0` execution diagnostics, and
selects strictly via unified `SandboxVerifier` verification.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclasses.dataclass
class CrossoverReport:
    """Telemetry of an execution-guided 2-parent AlphaEvolve crossover step."""

    triggered: bool = False
    parent_a_index: int = -1
    parent_b_index: int = -1
    ast_jaccard_distance: float = 0.0
    complementary_tests: List[str] = dataclasses.field(default_factory=list)
    offspring_improved: bool = False
    winning_offspring_index: int = -1
    parent_best_passed: int = 0
    final_passed: int = 0
    total_tests: int = 0


class AlphaCodeCrossoverEngine:
    """Extracts structural AST fingerprints, selects orthogonal parents, and builds crossover synthesis prompts."""

    _LOOP_OPEN_RE = re.compile(r"(?i)\b(?:Для|Пока)\b[^\n]*\bЦикл\b")
    _LOOP_CLOSE_RE = re.compile(r"(?i)\bКонецЦикла\b")
    _SIG_RE = re.compile(
        r"(?im)^\s*(?:&[А-Яа-яЁёA-Za-z0-9_]+\s*\n)*\s*(Функция|Процедура)\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(([^)]*)\)"
    )
    _STR_RHS_HINT_RE = re.compile(
        r'(?i)(?:"__STR__"|\b(?:Строка|Сред|Лев|Прав|Символ|СокрЛП|ВРег|НРег|СтрЗаменить)\s*\(|\bСимволы\.[А-Яа-яЁёA-Za-z_]+)'
    )
    _CONST_SMALL_FOR_RE = re.compile(
        r"(?i)^\s*Для\s+[А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*\s*=\s*[01]\s+По\s+[1-7]\s+Цикл\b"
    )

    @classmethod
    def _clean_comments_and_strings(cls, code: str) -> str:
        no_comm = re.sub(r"//[^\r\n]*", "", code or "")
        return re.sub(r'"(?:[^"]|"")*"', '"__STR__"', no_comm)

    @classmethod
    def _extract_loop_structure(cls, clean: str) -> Tuple[int, bool, List[str]]:
        """
        Stack-parses `Цикл ... КонецЦикла` blocks on string/comment-sanitized DSL code.
        Returns `(max_depth, has_unbounded_nested_loop, all_loop_bodies)`.
        """
        max_depth = 0
        has_unbounded_nested = False
        stack: List[Tuple[int, bool]] = []  # `(body_start_pos, is_const_small)`
        bodies: List[str] = []

        token_re = re.compile(
            r"(?im)(^\s*(?:Для|Пока)\b[^\n]*?\bЦикл\b|\bЦикл\b|\bКонецЦикла\b)"
        )
        for m in token_re.finditer(clean):
            tok = m.group(1).strip()
            low_tok = tok.lower()
            if low_tok == "конеццикла":
                if stack:
                    start_pos, _ = stack.pop()
                    bodies.append(clean[start_pos : m.start()])
            else:
                is_const_small = bool(cls._CONST_SMALL_FOR_RE.match(tok))
                stack.append((m.end(), is_const_small))
                depth = len(stack)
                if depth > max_depth:
                    max_depth = depth
                if depth >= 2 and not is_const_small:
                    has_unbounded_nested = True
        return max_depth, has_unbounded_nested, bodies

    @classmethod
    def extract_dsl_ast_features(cls, code: str) -> Set[str]:
        """Extracts structural algorithmic genes (`Set[str]`) of a Core DSL function."""
        feats: Set[str] = set()
        if not code:
            return feats
        clean = cls._clean_comments_and_strings(code)
        low = clean.lower()

        for ds_kw in ("соответствие", "структура", "массив", "таблицазначений", "списокзначений"):
            if f"новый {ds_kw}" in low or f".{ds_kw}" in low:
                feats.add(f"ds:{ds_kw}")

        if re.search(r"(?i)\bпока\b", low):
            feats.add("loop:while")
        if re.search(r"(?i)\bдля\s+каждого\b", low):
            feats.add("loop:foreach")
        if re.search(r"(?i)\bдля\s+[а-яёa-z_][а-яёa-z0-9_]*\s*=", low):
            feats.add("loop:for_idx")

        max_depth, has_unbounded_nested, loop_bodies = cls._extract_loop_structure(clean)
        feats.add("depth:nested_2plus" if max_depth >= 2 else f"depth:{max_depth}")
        if has_unbounded_nested:
            feats.add("antipattern:nested_quadratic_loop")

        # Extract signature parameters for collection / exponent complexity checks
        params: List[str] = []
        m_sig = cls._SIG_RE.search(clean)
        if m_sig:
            for p_raw in m_sig.group(3).split(","):
                p_nm = re.sub(r"(?i)^Знач\s+", "", p_raw.strip().split("=")[0].strip()).strip()
                if p_nm:
                    params.append(p_nm)

        # 1. True String-Concatenation-in-Loop (`S = S + ...` or `S = ... + S` on string accumulators ONLY,
        #    never matching numeric counters like `Счетчик = Счетчик + 1` or `Сумма = Сумма + Массив[И]`)
        str_vars: Set[str] = set()
        for m_sv in re.finditer(
            r'(?i)\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*(?:"__STR__"|(?:Сред|Лев|Прав|СокрЛП|ВРег|НРег|СтрЗаменить|Символ)\s*\()',
            clean,
        ):
            str_vars.add(m_sv.group(1).lower())
        for m_num in re.finditer(
            r"(?i)\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*(?:0|1|-1|Новый\s+(?:Массив|Соответствие|Структура|ТаблицаЗначений|СписокЗначений))\b",
            clean,
        ):
            str_vars.discard(m_num.group(1).lower())

        has_str_concat_loop = False
        for lb in loop_bodies:
            for stmt in lb.split(";"):
                m_asg = re.search(
                    r"(?is)^\s*([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*([^=].*)$",
                    stmt.strip(),
                )
                if not m_asg:
                    continue
                lhs = m_asg.group(1)
                lhs_l = lhs.lower()
                rhs = m_asg.group(2).strip()
                if "+" not in rhs:
                    continue
                lhs_esc = re.escape(lhs)
                self_plus = bool(
                    re.search(rf"(?i)^\s*{lhs_esc}\s*\+", rhs)
                    or re.search(rf"(?i)\+\s*{lhs_esc}\s*$", rhs)
                    or re.search(rf"(?i)\+\s*{lhs_esc}\s*\+", rhs)
                )
                if self_plus and (lhs_l in str_vars or bool(cls._STR_RHS_HINT_RE.search(rhs))):
                    has_str_concat_loop = True
                    break
            if has_str_concat_loop:
                break
        if has_str_concat_loop:
            feats.add("antipattern:str_concat_loop")

        # 2. Hidden O(N^2) linear scan `.Найти(` or front shift `.Вставить(0, ...)` / `.Удалить(0)` inside loop
        linear_coll_vars: Set[str] = set()
        for m_cv in re.finditer(
            r"(?i)\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*(?:Новый\s+(?:Массив|СписокЗначений|ТаблицаЗначений)\b|СтрРазделить\s*\()",
            clean,
        ):
            linear_coll_vars.add(m_cv.group(1).lower())
        for p_nm in params:
            pl = p_nm.lower()
            if any(k in pl for k in ("массив", "список", "таблиц", "тз", "элементы", "числа", "значения", "праздник")) or pl in ("м", "м1", "м2", "arr", "arr1", "arr2"):
                linear_coll_vars.add(pl)
        for m_map in re.finditer(
            r"(?i)\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*Новый\s+(?:Соответствие|Структура)\b",
            clean,
        ):
            linear_coll_vars.discard(m_map.group(1).lower())

        for lb in loop_bodies:
            if re.search(r"(?i)\.\s*(?:Вставить|Удалить)\s*\(\s*0\s*[,)]", lb):
                feats.add("antipattern:linear_find_in_loop")
                break
            if any(
                re.search(rf"(?i)(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(cv)}\s*\.\s*(?:Найти|НайтиСтроки)\s*\(", lb)
                for cv in linear_coll_vars
            ):
                feats.add("antipattern:linear_find_in_loop")
                break

        # 3. Linear O(E) loop over scalar exponent (`степень` / `показатель`) instead of binary squaring O(log E)
        for p_nm in params:
            pl = p_nm.lower()
            if any(k in pl for k in ("степен", "показател")) and "массив" not in pl:
                p_esc = re.escape(p_nm)
                if re.search(rf"(?i)\bДля\s+[А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*\s*=\s*\d+\s+По\s+{p_esc}\b", clean):
                    feats.add("antipattern:linear_exponent_loop")
                elif re.search(rf"(?i)\bПока\s+{p_esc}\s*>\s*0\b", clean) and not re.search(r"(?i)(?:/\s*2\b|Цел\s*\()", clean):
                    feats.add("antipattern:linear_exponent_loop")

        if "стрсоединить(" in low:
            feats.add("idiom:strsoedinit")
        if "86400" in low:
            feats.add("idiom:date_86400")
        if "сред(" in low:
            feats.add("idiom:sred")
        if "неопределено" in low:
            feats.add("guard:undef")
        if ".скопировать(" in low:
            feats.add("guard:copy")
        if re.search(r"(?i)(?:/\s*2\b|цел\s*\()", low):
            feats.add("math:div2_or_int")
        if re.search(r"(?is)^\s*(?:Функция|Процедура)[^\n]+\n\s*Если\b[^\n]+\bВозврат\b", clean):
            feats.add("guard:early_return")
        return feats

    @classmethod
    def complexity_penalty_tier(cls, code: str) -> int:
        """
        Returns discrete algorithmic optimality penalty tier:
          - `0`: clean O(1) / O(log N) / O(N) / O(N log N) structure
          - `1`: nested loop (may be amortized or O(N*K))
          - `2`: confirmed O(N^2) `.Найти()` in loop, O(N^2) string concat in loop, or O(E) linear exponent loop
        """
        feats = cls.extract_dsl_ast_features(code)
        if any(
            k in feats
            for k in (
                "antipattern:str_concat_loop",
                "antipattern:linear_find_in_loop",
                "antipattern:linear_exponent_loop",
            )
        ):
            return 2
        if "antipattern:nested_quadratic_loop" in feats:
            return 1
        return 0

    @classmethod
    def has_quadratic_antipattern(cls, code: str) -> bool:
        return cls.complexity_penalty_tier(code) > 0

    @classmethod
    def ast_jaccard_distance(cls, code_a: Any, code_b: Any) -> float:
        fa = code_a if isinstance(code_a, set) else cls.extract_dsl_ast_features(str(code_a or ""))
        fb = code_b if isinstance(code_b, set) else cls.extract_dsl_ast_features(str(code_b or ""))
        union = fa | fb
        if not union:
            return 0.0
        return round(1.0 - (len(fa & fb) / float(len(union))), 4)

    @classmethod
    def _passed_test_set(cls, cand: Any, tests: Optional[List[Any]]) -> Set[str]:
        outs = getattr(cand, "codet_outputs", None) or {}
        passed: Set[str] = set()
        if tests:
            for tc in tests:
                tname = getattr(tc, "name", "")
                exp = getattr(tc, "expected_repr", None)
                got = outs.get(tname, "__MISSING__")
                if not str(got).startswith("__"):
                    if exp is None or str(got).strip() == str(exp).strip():
                        passed.add(tname)
        else:
            for k, v in outs.items():
                if not str(v).startswith("__"):
                    passed.add(str(k))
        return passed

    @classmethod
    def select_diverse_parents(
        cls,
        candidates: List[Any],
        best_cand: Any,
        tests: Optional[List[Any]] = None,
    ) -> Optional[Tuple[Any, Any, float, List[str]]]:
        """
        Selects `(Parent_A, Parent_B, ast_distance, complementary_test_names)` when crossover is warranted.
        Returns `None` if `best_cand` already solved all tests cleanly without quadratic anti-patterns,
        or if fewer than 2 distinct valid candidates exist.
        """
        valid_cands = [c for c in candidates if getattr(c.validation, "is_valid", False) and c.text.strip()]
        if len(valid_cands) < 2:
            return None

        tot = int(getattr(best_cand, "codet_total_tests", 0) or 0)
        pas = int(getattr(best_cand, "codet_passed_tests", 0) or 0)
        best_quad = cls.has_quadratic_antipattern(best_cand.text)

        # Fast path: already 100% passing AND clean O(N) structure -> no crossover needed!
        if tot > 0 and pas >= tot and not best_quad:
            return None

        parent_a = best_cand if best_cand in valid_cands else valid_cands[0]
        set_a = cls._passed_test_set(parent_a, tests)

        best_b = None
        best_b_val = -1.0
        best_b_dist = 0.0
        best_b_comp: List[str] = []

        for c in valid_cands:
            if c.index == parent_a.index or c.text.strip() == parent_a.text.strip():
                continue
            dist = cls.ast_jaccard_distance(parent_a.text, c.text)
            set_b = cls._passed_test_set(c, tests)
            comp = sorted(set_b - set_a)
            c_tot = max(1, int(getattr(c, "codet_total_tests", 0) or 1))
            c_pas = int(getattr(c, "codet_passed_tests", 0) or 0)
            pass_r = c_pas / float(c_tot)
            clean_bonus = 0.30 if (best_quad and not cls.has_quadratic_antipattern(c.text)) else 0.0
            comp_bonus = 0.45 * min(len(comp), 3)
            score_b = 0.45 * pass_r + 0.40 * dist + clean_bonus + comp_bonus
            if score_b > best_b_val:
                best_b_val = score_b
                best_b = c
                best_b_dist = dist
                best_b_comp = comp

        if best_b is None or (best_b_dist < 0.12 and not best_b_comp):
            return None
        return parent_a, best_b, best_b_dist, best_b_comp

    @classmethod
    def build_crossover_prompt(
        cls,
        user_prompt: str,
        parent_a: Any,
        parent_b: Any,
        complementary_tests: List[str],
    ) -> str:
        """Constructs an execution-guided RWKV multi-turn prompt synthesizing a stronger hybrid child."""
        from .rwkv7_state_fork import DSLSyntaxValidator

        raw_u = (user_prompt or "").strip()
        m_u = re.match(r"(?is)^User:\s*(.*?)(?:\n+\s*Assistant:.*)?$", raw_u)
        if m_u:
            raw_u = m_u.group(1).strip()

        code_a = DSLSyntaxValidator.normalize_dsl_for_oscript(parent_a.text, comment_directives=False).strip()
        code_b = DSLSyntaxValidator.normalize_dsl_for_oscript(parent_b.text, comment_directives=False).strip()

        outs_a = getattr(parent_a, "codet_outputs", None) or {}
        outs_b = getattr(parent_b, "codet_outputs", None) or {}
        errs_a = [f"{k}={v}" for k, v in outs_a.items() if str(v).startswith("__ERR__")][:2]
        feats_a = cls.extract_dsl_ast_features(code_a)
        quad_notes: List[str] = []
        if "antipattern:str_concat_loop" in feats_a:
            quad_notes.append("конкатенирует строки через + внутри цикла O(N^2) вместо Массив + СтрСоединить")
        if "antipattern:linear_find_in_loop" in feats_a:
            quad_notes.append("вызывает линейный .Найти() в цикле O(N^2) вместо Соответствие O(1)")
        if "antipattern:linear_exponent_loop" in feats_a:
            quad_notes.append("крутит линейный цикл по степени O(E) вместо бинарного возведения O(log E)")
        if "antipattern:nested_quadratic_loop" in feats_a and not quad_notes:
            quad_notes.append("содержит вложенный квадратичный цикл O(N^2)")

        diag_a = (
            f"прошёл {parent_a.codet_passed_tests}/{parent_a.codet_total_tests} проверок"
            + (f" (ошибки: {'; '.join(errs_a)[:140]})" if errs_a else "")
            + (f", {', '.join(quad_notes)}" if quad_notes else "")
        )
        diag_b = (
            f"прошёл {parent_b.codet_passed_tests}/{parent_b.codet_total_tests} проверок"
            + (f", успешно решил случаи {complementary_tests}" if complementary_tests else "")
            + (", использует более быструю линейную структуру O(N)" if not cls.has_quadratic_antipattern(code_b) else "")
        )

        return (
            f"User: {raw_u}\n\n"
            f"Assistant: ```dsl\n{code_a}\n```\n\n"
            f"User: Вариант 1 {diag_a}.\n"
            f"Альтернативный Вариант 2 ({diag_b}):\n"
            f"```dsl\n{code_b}\n```\n"
            f"Объедини сильные стороны обоих вариантов (обработку крайних случаев и быстрый линейный алгоритм O(N) без ошибок SandboxVerifier 2.0) "
            f"и напиши единую полную функцию на встроенном языке Core (DSL).\n\n"
            f"Assistant:"
        )
