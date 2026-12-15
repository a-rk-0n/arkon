"""
Stage H2 / Stage 3: Test-Time RL & Unsupervised Adversarial Disagreement Referee (`UTRL + TTT`)
(`tpu_pallas_wkv7/rwkv7_test_time_rl.py`).

Solves the 'Naive Majority Outvoting Smart Minority' failure mode discovered in Stage H1 (`Q=7.517`):
  1. `UTRL` Adversarial Stress Suite (`build_adversarial_stress_tests`): augments standard boundary
     tests with tricky generic DSL edge cases (duplicates, negatives, leading/trailing spaces,
     weekend/month-boundary dates, unsorted overlapping pairs).
  2. `Cluster Disagreement Detector` (`detect_cluster_disagreement`): clusters all compiling
     candidates by their execution outputs on the stress suite and pinpoints the smallest concrete
     input `X*` where the top two distinct solution families return different values `Y_A != Y_B`.
  3. `Step-by-Step Referee & Isolated Counterexample Synthesis`:
     - Because verifying `f(X*) == Y_A vs Y_B` on a tiny concrete input is 10x easier than
       writing the whole algorithm, asks the model (`<think>`) to trace `X*` by hand and vote,
       PLUS synthesizes 4 counterexample-aware refinement branches inside a `try/finally`
       isolated scope (`0.0%` weight/state leakage across benchmark tasks!).
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, List, Optional, Sequence


@dataclasses.dataclass
class DisagreementBattle:
    test_name: str
    call_expr_dsl: str
    cluster_a_output: str
    cluster_b_output: str
    cluster_a_indices: List[int]
    cluster_b_indices: List[int]


class TestTimeRLEngine:
    """Unsupervised Adversarial Test-Time Verification & Isolated Refinement Engine (`UTRL`)."""

    @staticmethod
    def build_adversarial_stress_tests(
        prompt_text: str,
        code_sample: str,
        existing_tests: Sequence[Any],
    ) -> List[Any]:
        """
        Build generic adversarial DSL edge-case tests (`CodeTTestCase`) matched purely to the
        function's parameter count & generic DSL parameter names (`0%` benchmark-specific rules).
        """
        from .rwkv7_state_fork import CodeTTestCase

        m_fn = re.search(
            r"(?im)^\s*Функция\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(([^)]*)\)",
            code_sample or "",
        )
        if not m_fn:
            return list(existing_tests)

        raw_params = [p.strip() for p in m_fn.group(2).split(",") if p.strip()]
        params = [re.sub(r"(?i)^Знач\s+", "", p).split("=")[0].strip() for p in raw_params]
        n_p = len(params)
        ctx_low = ((prompt_text or "") + " " + " ".join(params)).lower()

        extra: List[CodeTTestCase] = []

        if n_p == 1:
            p0 = params[0].lower()
            if any(k in p0 for k in ("стр", "текст", "слов", "фраз", "код", "путь")) or (
                "строк" in ctx_low and "массив" not in p0 and "числ" not in p0
            ):
                extra.append(CodeTTestCase("utrl_str_spaces_case", "", '{entry}("  Привет   мир  ")'))
                extra.append(CodeTTestCase("utrl_str_repeats", "", '{entry}("аааббв")'))
                extra.append(CodeTTestCase("utrl_str_single_char", "", '{entry}("а")'))
                extra.append(CodeTTestCase("utrl_str_mixed_alnum", "", '{entry}("аБв-12_аБв")'))
            elif "интервал" in p0 or "отрезк" in p0 or "интервал" in ctx_low:
                extra.append(CodeTTestCase(
                    "utrl_unsorted_overlap",
                    "М = Новый Массив;\n"
                    "П1 = Новый Массив; П1.Добавить(5); П1.Добавить(10); М.Добавить(П1);\n"
                    "П2 = Новый Массив; П2.Добавить(1); П2.Добавить(6); М.Добавить(П2);\n"
                    "П3 = Новый Массив; П3.Добавить(6); П3.Добавить(8); М.Добавить(П3);",
                    "{entry}(М)",
                ))
            elif any(k in p0 for k in ("числ", "н", "n", "границ", "лимит", "размер", "х", "x")) and "массив" not in p0:
                extra.append(CodeTTestCase("utrl_num_edge_2", "", "{entry}(2)"))
                extra.append(CodeTTestCase("utrl_num_mid_19", "", "{entry}(19)"))
            else:
                extra.append(CodeTTestCase(
                    "utrl_arr_dups_neg",
                    "М = Новый Массив; М.Добавить(4); М.Добавить(-2); М.Добавить(4); М.Добавить(0); М.Добавить(1); М.Добавить(-2);",
                    "{entry}(М)",
                ))
                extra.append(CodeTTestCase(
                    "utrl_arr_all_equal",
                    "М = Новый Массив; М.Добавить(5); М.Добавить(5); М.Добавить(5);",
                    "{entry}(М)",
                ))

        elif n_p == 2:
            p0, p1 = params[0].lower(), params[1].lower()
            is_delim_p1 = any(k in p1 for k in ("разделит", "сепаратор", "симв"))
            is_str_p0 = any(k in p0 for k in ("стр", "текст", "слов", "исходн", "фраз"))
            is_num_p1 = (
                any(k in p1 for k in ("сдвиг", "ширин", "длин", "шаг", "окн", "размер", "повтор", "к", "n", "k"))
                and not is_delim_p1
                and "стр" not in p1
            )
            if "дат" in ctx_low and any(k in p0 + p1 for k in ("дат", "нач", "кон", "период")):
                extra.append(CodeTTestCase(
                    "utrl_dates_weekend_cross",
                    "",
                    "{entry}(Дата(2026, 3, 6, 0, 0, 0), Дата(2026, 3, 16, 0, 0, 0))",
                ))
                extra.append(CodeTTestCase(
                    "utrl_dates_non_midnight_month_cross",
                    "",
                    "{entry}(Дата(2026, 1, 30, 18, 30, 0), Дата(2026, 2, 2, 9, 0, 0))",
                ))
                extra.append(CodeTTestCase(
                    "utrl_dates_same_saturday",
                    "",
                    "{entry}(Дата(2026, 3, 7, 14, 20, 0), Дата(2026, 3, 7, 19, 0, 0))",
                ))
            elif is_str_p0 and is_delim_p1:
                extra.append(CodeTTestCase("utrl_str_multi_delim", "", '{entry}("  один   два  три ", " ")'))
                extra.append(CodeTTestCase("utrl_str_delim_empty_parts", "", '{entry}(",а,,б,", ",")'))
            elif is_str_p0 and is_num_p1:
                extra.append(CodeTTestCase("utrl_str_int_shift", "", '{entry}("абвг", 2)'))
                extra.append(CodeTTestCase("utrl_str_int_single", "", '{entry}("а", 1)'))
            elif all(any(k in px for k in ("стр", "слов", "шабл", "подстр", "текст", "а", "б", "s", "t")) for px in (p0, p1)) and "массив" not in ctx_low:
                extra.append(CodeTTestCase("utrl_two_str_anagram_space", "", '{entry}("Кабан", "Банка ")'))
                extra.append(CodeTTestCase("utrl_two_str_edit", "", '{entry}("молоко", "колокол")'))
                extra.append(CodeTTestCase("utrl_two_str_miss", "", '{entry}("абвгд", "яя")'))
            elif ("массив" in p0 or "данн" in p0 or "список" in p0) and not ("массив" in p1):
                extra.append(CodeTTestCase(
                    "utrl_arr_and_k_dups",
                    "М = Новый Массив; М.Добавить(2); М.Добавить(7); М.Добавить(2); М.Добавить(5); М.Добавить(9);",
                    "{entry}(М, 3)",
                ))

        merged = list(existing_tests)
        seen_names = {t.name for t in merged}
        for et in extra:
            if et.name not in seen_names:
                merged.append(et)
                seen_names.add(et.name)
        return merged

    @staticmethod
    def detect_cluster_disagreement(
        candidates: Sequence[Any],
        tests: Sequence[Any],
    ) -> Optional[DisagreementBattle]:
        """
        Find the highest-entropy test input where the top two valid solution clusters
        return distinct, non-error, non-empty answers `Y_A != Y_B`.
        """
        valid_cands = [
            c for c in candidates
            if c.validation.is_valid
            and c.validation.is_non_trivial
            and c.codet_outputs
        ]
        if len(valid_cands) < 2:
            return None

        m_fn = re.search(
            r"(?im)^\s*Функция\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)",
            valid_cands[0].text or "",
        )
        fn_name = m_fn.group(1) if m_fn else "ФункцияCore"

        best_battle: Optional[DisagreementBattle] = None
        best_score = -1.0

        for t in tests:
            tn = t.name
            buckets: Dict[str, List[int]] = {}
            for c in valid_cands:
                out_v = str((c.codet_outputs or {}).get(tn, "")).strip()
                if not out_v or out_v.startswith("__ERR__:") or out_v in ("Неопределено", "<Неопределено>"):
                    continue
                buckets.setdefault(out_v, []).append(int(c.index))
            if len(buckets) < 2:
                continue
            ranked_b = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
            out_a, idxs_a = ranked_b[0]
            out_b, idxs_b = ranked_b[1]
            utrl_mult = 1.5 if tn.startswith("utrl_") else 1.0
            balance = float(min(len(idxs_a), len(idxs_b))) / float(max(len(idxs_a), len(idxs_b)))
            sc = utrl_mult * (float(len(idxs_a) + len(idxs_b)) * (0.4 + 0.6 * balance))
            if sc > best_score:
                best_score = sc
                call_s = t.call_expr.replace("{entry}", fn_name)
                full_expr = f"{t.setup_dsl}\nРез = {call_s};".strip() if t.setup_dsl else f"Рез = {call_s};"
                best_battle = DisagreementBattle(
                    test_name=tn,
                    call_expr_dsl=full_expr,
                    cluster_a_output=out_a[:160],
                    cluster_b_output=out_b[:160],
                    cluster_a_indices=idxs_a,
                    cluster_b_indices=idxs_b,
                )
        return best_battle

    @staticmethod
    def build_referee_prompt(original_prompt: str, battle: DisagreementBattle) -> str:
        clean_task = re.sub(r"\s*Assistant:\s*(?:<think>[\s\S]*$)?", "", original_prompt.strip())
        clean_task = re.sub(r"^User:\s*", "", clean_task).strip()
        return (
            "User: Проверь пошагово вручную одно конкретное вычисление по условию задачи.\n"
            f"Условие задачи:\n{clean_task}\n\n"
            f"Тестовый вызов Core:\n{battle.call_expr_dsl}\n\n"
            f"Вариант 1: {battle.cluster_a_output}\n"
            f"Вариант 2: {battle.cluster_b_output}\n\n"
            "Проследи вычисление по шагам в <think> и в самом конце напиши строго одну строку: "
            "ВЕРДИКТ: 1 или ВЕРДИКТ: 2.\n\nAssistant: <think>\n"
        )

    @staticmethod
    def parse_referee_verdict(ref_text: str, battle: DisagreementBattle) -> int:
        tail = (ref_text or "").split("</think>")[-1]
        m = re.search(r"(?i)ВЕРДИКТ\s*:\s*([12])", tail)
        if m:
            return int(m.group(1))
        m2 = re.search(r"(?i)Вариант\s*([12])\s*(?:верен|правильн|коррект)", tail)
        if m2:
            return int(m2.group(1))
        if battle.cluster_b_output in tail and battle.cluster_a_output not in tail:
            return 2
        if battle.cluster_a_output in tail and battle.cluster_b_output not in tail:
            return 1
        return 0

    @staticmethod
    def build_counterexample_synthesis_prompt(
        original_prompt: str,
        cand_a_code: str,
        cand_b_code: str,
        battle: DisagreementBattle,
        winning_option: int,
    ) -> str:
        clean_task = re.sub(r"\s*Assistant:\s*(?:<think>[\s\S]*$)?", "", original_prompt.strip())
        chosen_val = battle.cluster_b_output if winning_option == 2 else battle.cluster_a_output
        return (
            f"{clean_task}\n\n"
            f"// Проверка краевого случая:\n// {battle.call_expr_dsl.replace(chr(10), ' ')}\n"
            f"// Ожидаемый результат на этом краевом входе: {chosen_val}\n"
            "// Решение А:\n"
            f"{cand_a_code.strip()}\n\n"
            "// Решение Б:\n"
            f"{cand_b_code.strip()}\n\n"
            "// Напиши итоговую безошибочную и быструю O(N) функцию на Core, учитывающую этот краевой случай:\n\n"
            "Assistant: <think>\n</think>\n"
        )
