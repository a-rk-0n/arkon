#!/usr/bin/env python3
"""
`rwkv7_recall_pack.py` — Recall Pack & N=2 Echo-Prefill (Just-Read-Twice) Engine for RWKV-7.

Theoretical Basis & Consilium Findings:
  1. **Idempotence of the Delta-Rule**:
     $S(I - \\hat\\kappa^\\top \\hat\\kappa) + v \\hat\\kappa^\\top$ is an associative projection.
     Reading the prompt a second time ($N=2$) does not blow up state norms (unlike scalar $\\gamma S$),
     but refines associations in replacement channels without destroying recent context.
     Community verified (issue #349): $N=1 \\to 27.1\\%$, $N=2 \\to 33.3\\%$ (+6.2 p.p. with 0 training!).
  2. **RNN Recency Law & Tail Glossary**:
     Linear RNNs decay early tokens ($w^t$ with $w < 1$). When long specifications place
     database schema fields 1000–2500 tokens before the code start, quick heads forget exact names.
     Moving a structured glossary of extracted identifiers to the **TAIL** of the prompt collapses
     the distance from ~1500 tokens to ~30–80 tokens (a 15–30x reduction!), keeping all 64 heads
     crystallized on valid domain names.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclasses.dataclass(frozen=True)
class RecallPackReport:
    original_prompt: str
    final_prompt: str
    mode: str
    metadata_objects: List[str]
    fields_and_dimensions: List[str]
    types_and_methods: List[str]
    total_identifiers_count: int
    original_tokens_est: int
    glossary_tokens_est: int
    distance_before_tokens: int
    distance_after_tokens: int
    distance_reduction_factor: float


class RecallPackEngine:
    """
    Builds enhanced prompt envelopes with Tail Glossary and Echo-Prefill schedules.
    Zero local disk bloat, pure CPU/RAM string and regex operations (<1 ms).
    """

    # Core 8.5 Root Metadata regex
    RE_Core_METADATA = re.compile(
        r"\b(?:Регистры(?:Накопления|Сведений|Бухгалтерии|Расчета)|"
        r"Справочники|Документы|Планы(?:ВидовХарактеристик|Счетов|ВидовРасчета|Обмена)|"
        r"Перечисления|Обработки|Отчеты|Константы)"
        r"\.[А-Яа-яЁёA-Za-z0-9_]+(?:\.[А-Яа-яЁёA-Za-z0-9_]+)*\b"
    )

    # Core Field names, dimensions, resources (e.g. inside parentheses, bullet points, quotes)
    RE_Core_FIELDS = re.compile(
        r"(?:Измерения|Ресурсы|Реквизиты|Поля|Колонки|Реквизит|Измерение|Ресурс)[:\s]+([^;\n\r\.\)]+)",
        re.IGNORECASE,
    )

    # Cyrillic CamelCase identifiers (length >= 4)
    RE_CYRILLIC_IDENT = re.compile(r"\b[А-ЯЁ][А-Яа-яЁё0-9_]{3,}\b")

    # Mojo keywords & structs
    RE_MOJO_DECLS = re.compile(r"\b(?:struct|fn|var|let|alias|trait)\s+([A-Za-z_][A-Za-z0-9_]*)")
    RE_MOJO_TYPES = re.compile(r"\b(?:Tensor|SIMD|DType|Pointer|String|Int|Float32|BFloat16)\b")

    # Standard Core types to filter out of custom fields
    STANDARD_TYPES = {
        "ТаблицаЗначений", "Массив", "Структура", "Соответствие", "СписокЗначений",
        "Запрос", "Выборка", "Неопределено", "Истина", "Ложь", "Число", "Строка",
        "Дата", "Булево", "СправочникСсылка", "ДокументСсылка", "Ссылка",
    }

    # Common Russian/Core prompt instruction words that must NEVER be treated as schema fields
    INSTRUCTION_STOPWORDS = {
        "Требуется", "Разработать", "Конфигурация", "Процедура", "Функция", "EndProc",
        "EndFunc", "Если", "Тогда", "Иначе", "Пока", "Цикл", "Напиши", "Напишите", "Пиши",
        "Пишите", "Функцию", "Процедуру", "Эксперт", "Разработчик", "Предприятие", "Встроенном",
        "Языке", "Русском", "Которая", "Который", "Возвращает", "Принимает", "Через", "Один",
        "Проход", "Более", "Одного", "Раза", "Уникальных", "Элементов", "Элемент", "Исходный",
        "Код", "Строго", "Задача", "Условие", "Пример", "Решение", "Ответ",
    }

    @classmethod
    def extract_glossary_components(cls, prompt: str) -> Dict[str, List[str]]:
        """Extracts and deduplicates metadata objects, fields/dimensions, and types."""
        # 1. Full metadata paths
        raw_meta = cls.RE_Core_METADATA.findall(prompt)
        metadata_objs = sorted(list(set(raw_meta)), key=lambda s: (s.count("."), s))

        # 2. Dimensions, resources, columns
        fields: Set[str] = set()
        for match in cls.RE_Core_FIELDS.findall(prompt):
            # Split by comma or semicolon
            for part in re.split(r"[,;]\s*", match):
                clean = part.strip().strip("'\"()[]{}")
                # Strip descriptors like "Измерения:", "Ресурсы:"
                clean = re.sub(r"^(?:Измерение|Ресурс|Реквизит|Колонка)\s+", "", clean, flags=re.IGNORECASE)
                words = re.findall(r"\b[А-Яа-яЁёA-Za-z0-9_]{3,}\b", clean)
                for w in words:
                    if w not in cls.STANDARD_TYPES and w not in cls.INSTRUCTION_STOPWORDS and not w.isdigit():
                        fields.add(w)

        # 3. Cyrillic identifiers from text that are capitalized (CamelCase or schema names)
        for w in cls.RE_CYRILLIC_IDENT.findall(prompt):
            if w not in cls.STANDARD_TYPES and w not in cls.INSTRUCTION_STOPWORDS and "." not in w:
                # Prefer genuine multi-hump CamelCase identifiers (e.g. ТоварыНаСкладах, ИсходныйМассив)
                has_camel = bool(re.search(r"[а-яё][А-ЯЁ]", w))
                if has_camel or len(metadata_objs) > 0:
                    fields.add(w)

        # 4. Mojo declarations
        mojo_items: Set[str] = set()
        for m in cls.RE_MOJO_DECLS.findall(prompt):
            mojo_items.add(m)
        for m in cls.RE_MOJO_TYPES.findall(prompt):
            mojo_items.add(m)

        fields_list = sorted(list(fields))
        # Keep only top 40 most relevant fields to prevent prompt bloat
        if len(fields_list) > 40:
            fields_list = fields_list[:40]

        types_methods = sorted(list(cls.STANDARD_TYPES.intersection(set(re.findall(r"\b[А-Яа-яЁёA-Za-z_]+\b", prompt)))))
        types_methods.extend(sorted(list(mojo_items)))

        return {
            "metadata_objects": metadata_objs,
            "fields_and_dimensions": fields_list,
            "types_and_methods": sorted(list(set(types_methods))),
        }

    @classmethod
    def format_tail_glossary(cls, components: Dict[str, List[str]], comment_style: str = "dsl") -> str:
        """Formats extracted components into a clean, structured comment glossary."""
        pfx = "// " if comment_style == "dsl" else "# "
        lines = [
            f"{pfx}==================================================================",
            f"{pfx}РЕЕСТР ИДЕНТИФИКАТОРОВ И РЕКВИЗИТОВ ЗАДАЧИ (RECALL PACK GLOSSARY):",
        ]

        if components["metadata_objects"]:
            objs_str = ", ".join(components["metadata_objects"][:20])
            lines.append(f"{pfx}Объекты метаданных: {objs_str}")

        if components["fields_and_dimensions"]:
            flds_str = ", ".join(components["fields_and_dimensions"][:30])
            lines.append(f"{pfx}Реквизиты и измерения: {flds_str}")

        if components["types_and_methods"]:
            types_str = ", ".join(components["types_and_methods"][:20])
            lines.append(f"{pfx}Типы и коллекции: {types_str}")

        lines.append(f"{pfx}==================================================================")
        return "\n".join(lines)

    @classmethod
    def build_recall_envelope(
        cls,
        prompt: str,
        mode: str = "recall_pack",
        comment_style: str = "dsl",
        min_tokens_for_auto_glossary: int = 512,
    ) -> RecallPackReport:
        """
        Builds the enhanced prompt envelope.
        Modes:
          - "standard": original prompt without changes.
          - "auto": injects Tail Glossary ONLY on long prompts (>= min_tokens_for_auto_glossary)
            or prompts containing explicit Core metadata objects (`Catalogs.*`, `AccumTables.*`),
            leaving short prompts untouched so the model never echoes comment headers!
          - "echo_n2": prompt repeated twice (N=2 JRT) with an 'Echo' separator.
          - "tail_glossary": appends extracted glossary to the tail of the prompt.
          - "recall_pack": Full synthesis: structured prompt + tail glossary + N=2 readiness.
        """
        clean_prompt = prompt.strip()
        assistant_split = re.search(r"(\r?\n\s*Assistant:)", prompt)
        if assistant_split:
            split_idx = assistant_split.start()
            user_part = prompt[:split_idx].rstrip()
            assistant_tail = prompt[split_idx:].lstrip("\r\n")
        else:
            user_part = clean_prompt
            assistant_tail = ""

        components = cls.extract_glossary_components(user_part)
        has_useful_glossary = bool(
            components["metadata_objects"] or components["fields_and_dimensions"]
        )
        glossary_text = cls.format_tail_glossary(components, comment_style=comment_style)

        # Rough token estimate (approx 3.0 chars per token for mixed Cyrillic BPE)
        orig_toks = max(1, len(user_part) // 3)
        glossary_toks = max(1, len(glossary_text) // 3)
        distance_before = orig_toks

        eff_mode = mode
        if mode == "auto":
            if components["metadata_objects"] or (orig_toks >= min_tokens_for_auto_glossary and has_useful_glossary):
                eff_mode = "recall_pack"
            else:
                eff_mode = "standard"

        if eff_mode == "standard" or (eff_mode in ("tail_glossary", "recall_pack") and not has_useful_glossary):
            if mode == "auto":
                final_p = prompt
                distance_after = distance_before
                glossary_toks = 0
                return RecallPackReport(
                    original_prompt=prompt,
                    final_prompt=final_p,
                    mode="standard",
                    metadata_objects=components["metadata_objects"],
                    fields_and_dimensions=components["fields_and_dimensions"],
                    types_and_methods=components["types_and_methods"],
                    total_identifiers_count=0,
                    original_tokens_est=orig_toks,
                    glossary_tokens_est=0,
                    distance_before_tokens=distance_before,
                    distance_after_tokens=distance_after,
                    distance_reduction_factor=1.0,
                )
            final_user = user_part
            distance_after = distance_before
        elif eff_mode == "tail_glossary":
            final_user = f"{user_part}\n\n{glossary_text}"
            distance_after = min(40, glossary_toks // 2)
        elif eff_mode == "echo_n2":
            echo_pfx = "// ПОВТОРНОЕ ЧТЕНИЕ ТЗ (JUST-READ-TWICE ECHO):\n" if comment_style == "dsl" else "# REPEAT CONTEXT (JRT ECHO):\n"
            final_user = f"{user_part}\n\n{echo_pfx}{user_part}"
            distance_after = distance_before // 2
        elif eff_mode == "recall_pack":
            # Best synthesis: user prompt -> tail glossary -> right before Assistant turn!
            final_user = f"{user_part}\n\n{glossary_text}"
            distance_after = min(35, glossary_toks // 2)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        final_p = f"{final_user}\n\n{assistant_tail}" if assistant_tail else f"{final_user}\n"

        reduction_factor = round(distance_before / max(distance_after, 1), 2)
        total_ident_count = (
            len(components["metadata_objects"])
            + len(components["fields_and_dimensions"])
            + len(components["types_and_methods"])
        )

        return RecallPackReport(
            original_prompt=prompt,
            final_prompt=final_p,
            mode=eff_mode,
            metadata_objects=components["metadata_objects"],
            fields_and_dimensions=components["fields_and_dimensions"],
            types_and_methods=components["types_and_methods"],
            total_identifiers_count=total_ident_count,
            original_tokens_est=orig_toks,
            glossary_tokens_est=glossary_toks,
            distance_before_tokens=distance_before,
            distance_after_tokens=distance_after,
            distance_reduction_factor=reduction_factor,
        )


class EchoPrefillScheduler:
    """
    Manages N-pass prefilling schedules on TPU / CPU without intermediate token generation.
    Enforces the $N=2$ optimum discovered in community issue #349 and prevents $N \\ge 3$ collapse.
    """

    @classmethod
    def schedule_passes(
        cls,
        token_ids: List[int],
        n_passes: int = 2,
    ) -> List[List[int]]:
        """
        Returns the ordered list of token chunks to pass through the model prefill.
        If `n_passes == 1`, returns `[token_ids]`.
        If `n_passes == 2`, returns `[token_ids, token_ids]` (executed without state reset).
        Limits `n_passes <= 2` to prevent DSL attractor collapse!
        """
        safe_n = max(1, min(n_passes, 2))
        return [list(token_ids) for _ in range(safe_n)]
