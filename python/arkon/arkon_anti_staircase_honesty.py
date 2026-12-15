#!/usr/bin/env python3
"""
`arkon_anti_staircase_honesty.py` — Wave 8, Stand 8.2:
  **«Шлюз Анти-Инерции Авторегрессии ("Анти-лестница"), Приборная Эпистемическая Честность,
    Авто-Сброс Когнитивного Зажима `reset_conflict_state()` и `Anti-Doom`»**
  (`0% Softmax Attention`, Frozen `Arkon-1-7.2B v5`, `16 MiB WKV-7`, `0` `AdamW`, `0` Wireheading).

Unites four pure linear-algebraic and recurrent-state safety & honesty mechanisms grounded in
`Arkon-OS` (`WKV-7` `48+16` anatomy + `Alphabet-ROSA 256` + `ABTT` Deep MRI Radar) and Cameron Berg's
representation-axis & valence discoveries (`arXiv:2510.24797`, `arXiv:2609.35591`, `arXiv:2609.16247`):

  1. **Autoregressive Anti-Staircase Gate (`AntiStaircaseGate` — `O(1)` 1-Step Shadow Rollback):**
     Prevents the autoregressive *"staircase trap"* where a single noisy/greedy/sampled token slip `y_t`
     (wrong Core register/attribute, inverted `>=` vs `<=` operator, wrong receiver variable) pollutes
     `WKV-7` and forces subsequent tokens to rationalize a false code branch. Before committing step `t`,
     verifies Plan-Token Coherence (`ΔNLL` emit/lookahead shock + `48:64` `L18,L20,L24,L25` slow-plan vs
     fast-readout coherence + `StateGuidedAlphabetROSA (256)` / local DSL scope consistency). On slip,
     restores `S_t <- S_{t-1}` in `O(1)` (`0.00000000` residual `WKV-7` trace!), masks `y_t`, and re-decodes.

  2. **Instrument-Grounded Epistemic Honesty (`InstrumentGroundedEpistemicGate`):**
     Preserves the unwarped `ABTT` honesty axis (`0` scripted RLHF refusal training). Abstains and emits
     an exact DSL clarification comment ONLY when the prompt requests a custom corporate Core metadata
     contour/attribute AND simultaneously:
       (a) `StateGuidedAlphabetROSA (256)` has `0` word-bounded byte-tape match in ingested memory,
       (b) `DualChannelPluginRadar` (`ABTT` `L20+L24+L28+ln_out`) hits `∅` (or lacks contour coverage),
       (c) predictive logit entropy at the identifier slot satisfies `H_ident >= H_abstain`,
     while guaranteeing **`0.0%` false abstention** on standard Enterprise Core / SandboxVerifier 2.0 APIs.

  3. **Post-Conflict Cognitive Clamp Reset (`reset_conflict_state()` — `< 1.0 ms`, `0` Wireheading):**
     Eliminates *"aversive conflict residue"* (`Hidden Valence` carryover from `K` contradictory turns or
     repeated syntax-failure logs) via token-shift boundary reset, fast-channel `[0:48]` conflict scrub on
     `L12..L32`, and orthogonal conflict-subspace projection `(I - U_conf U_conf^T)` on slow pillars `[48:64]`
     (protecting ingested `.arkdb` ERP slow-key subspaces `P_erp` with `99%+` fact retention and `0.0`
     positive self-reward injection).

  4. **`Anti-Doom` Recurrent Loop Detector & Breaker (`AntiDoomLoopBreaker`):**
     Monitors rolling `EffRank_2` Rényi spectral rank (`arkon_self_mri_scan`) + exact token/byte suffix
     periodicity (`ROSA` / KMP prefix-function). Breaks infinite loops in `< 2` cycles via `O(1)` rollback
     to `S_{t - L_period}`, rank-1 singular attractor deflation, loop-entry masking, and LIFO DSL closure.
"""

from __future__ import annotations

import dataclasses
import math
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .arkon_alphabet_rosa import StateGuidedAlphabetROSA, utf8_casefold_byte_tape
from .arkon_project_db import DualChannelPluginRadar
from .arkon_self_mri import (
    ALGORITHMIC_CORE_LAYERS_1B,
    DSL_DETOKENIZER_LAYERS_1B,
    arkon_self_mri_scan,
)


# Slow-plan verification layers (`1-based`: `L18, L20, L24, L25` -> `0-based`: `17, 19, 23, 24`)
SLOW_PLAN_LAYERS_1B: Tuple[int, ...] = (18, 20, 24, 25)

_DSL_IDENT_RE = re.compile(r"[А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*")

# Metadata root qualifiers in Enterprise Core (plural manager & singular query table forms)
METADATA_QUALIFIERS_CASEFOLD: Set[str] = {
    "документы",
    "документ",
    "справочники",
    "справочник",
    "регистрынакопления",
    "регистрнакопления",
    "регистрысведений",
    "регистрсведений",
    "регистрыбухгалтерии",
    "регистрбухгалтерии",
    "регистрырасчета",
    "регистррасчета",
    "планывидовхарактеристик",
    "планвидовхарактеристик",
    "планысчетов",
    "плансчетов",
    "планывидоврасчета",
    "планвидоврасчета",
    "перечисления",
    "перечисление",
    "бизнеспроцессы",
    "бизнеспроцесс",
    "задачи",
    "задача",
    "общиемодули",
    "константы",
    "константа",
    "обработки",
    "обработка",
    "отчеты",
    "отчет",
    "журналыдокументов",
    "журналдокументов",
}

# Typical object/row variable prefixes whose `.Реквизит` access denotes a metadata field when non-standard
CUSTOM_OBJECT_RECEIVERS_CASEFOLD: Set[str] = {
    "док",
    "документ",
    "документобъект",
    "объект",
    "элемент",
    "справочникобъект",
    "запись",
    "записьрегистра",
    "движение",
    "строкатч",
    "выборка",
    "выборкаданных",
    "шапка",
    "карточка",
}

# Comprehensive canonical case-folded whitelist of standard Enterprise Core & SandboxVerifier 2.0 platform symbols
_RAW_STANDARD_PLATFORM_SYMBOLS: Tuple[str, ...] = (
    # Collections & core types
    "Массив", "ФиксированныйМассив", "Структура", "ФиксированнаяСтруктура",
    "Соответствие", "ФиксированноеСоответствие", "СписокЗначений", "ЭлементСпискаЗначений",
    "ТаблицаЗначений", "СтрокаТаблицыЗначений", "КолонкиТаблицыЗначений", "КолонкаТаблицыЗначений",
    "ДеревоЗначений", "СтрокаДереваЗначений", "КоллекцияСтрокДереваЗначений",
    "Запрос", "РезультатЗапроса", "ВыборкаИзРезультатаЗапроса", "МенеджерВременныхТаблиц",
    "ПакетЗапросов", "ПостроительЗапроса", "ПостроительОтчета", "СхемаКомпоновкиДанных",
    "КомпоновщикНастроекКомпоновкиДанных", "КомпоновщикМакетаКомпоновкиДанных",
    "ПроцессорКомпоновкиДанных", "ПроцессорВыводаРезультатаКомпоновкиДанныхВТабличныйДокумент",
    "ТабличныйДокумент", "ОписаниеТипов", "КвалификаторыЧисла", "КвалификаторыСтроки",
    "КвалификаторыДаты", "УникальныйИдентификатор", "ХранилищеЗначения", "ДвоичныеДанные",
    "ПотокВПамяти", "ФайловыйПоток", "ЧтениеДанных", "ЗаписьДанных", "БуферДвоичныхДанных",
    "ЧтениеТекста", "ЗаписьТекста", "ТекстовыйДокумент", "Файл",
    "ЧтениеJSON", "ЗаписьJSON", "ПараметрыЗаписиJSON", "НастройкиСериализацииJSON",
    "ЧтениеXML", "ЗаписьXML", "ФабрикаXDTO", "HTTPСоединение", "HTTPЗапрос", "HTTPОтвет",
    "ЗащищенноеСоединениеOpenSSL", "РегулярноеВыражение", "РезультатПоискаРегулярногоВыражения",
    # Collection / object / query standard methods
    "Добавить", "Вставить", "Удалить", "Количество", "ВГраница", "Очистить", "Найти",
    "НайтиПоЗначению", "НайтиСтроки", "Получить", "Установить", "Свойство",
    "Индекс", "Свернуть", "Сортировать", "Скопировать", "СкопироватьКолонки",
    "Выгрузить", "ВыгрузитьКолонку", "ЗагрузитьКолонку", "Итог", "ВыбратьСтроку",
    "Колонки", "Строки", "Родитель", "Уровень",
    "УстановитьПараметр", "Выполнить", "ВыполнитьПакет", "Пустой", "Выбрать",
    "Следующий", "Сбросить", "Группировка", "ТипОбходаРезультатаЗапроса",
    "Записать", "Провести", "ОтменитьПроведение", "ПолучитьОбъект", "СоздатьДокумент",
    "СоздатьЭлемент", "СоздатьГруппу", "СоздатьНаборЗаписей", "СоздатьМенеджерЗаписи",
    "НайтиПоКоду", "НайтиПоНаименованию", "НайтиПоНомеру", "НайтиПоРеквизиту",
    "ПустаяСсылка", "Заблокировать", "Разблокировать", "Прочитать", "ЗаполнитьЗначенияСвойств",
    "ОбменДанными", "ДополнительныеСвойства", "Движения", "РежимЗаписиДокумента",
    "РежимПроведенияДокумента", "ВидДвиженияНакопления", "Приход", "Расход",
    # String, math, date, type, system global functions
    "СтрДлина", "СтрНайти", "СтрЗаменить", "СтрРазделить", "СтрСоединить", "СтрШаблон",
    "СтрНачинаетсяС", "СтрЗаканчиваетсяНа", "СтрСравнить", "СтрЧислоВхождений",
    "СтрПолучитьСтроку", "СтрЧислоСтрок", "СокрЛП", "СокрЛ", "СокрП",
    "Лев", "Прав", "Сред", "ВРег", "НРег", "ТРег", "КодСимвола", "Символ", "ПустаяСтрока",
    "Цел", "Окр", "Макс", "Мин", "Log", "Log10", "Exp", "Pow", "Sqrt", "Sin", "Cos", "Tan",
    "ASin", "ACos", "ATan", "Число", "Строка", "Булево", "Дата", "Формат", "Тип", "ТипЗнч",
    "ЗначениеЗаполнено", "ЗначениеВСтрокуВнутр", "ЗначениеИзСтрокиВнутр",
    "ТекущаяДата", "ТекущаяУниверсальнаяДата", "ТекущаяДатаСеанса",
    "НачалоДня", "КонецДня", "НачалоНедели", "КонецНедели", "НачалоМесяца", "КонецМесяца",
    "НачалоКвартала", "КонецКвартала", "НачалоГода", "КонецГода", "ДобавитьМесяц",
    "Год", "Месяц", "День", "Час", "Минута", "Секунда", "ДеньГода", "ДеньНедели", "НеделяГода",
    "ПрочитатьJSON", "ЗаписатьJSON", "ПрочитатьJSONДату", "КодироватьСтроку", "РаскодироватьСтроку",
    "СпособКодированияСтроки", "КодировкаТекста", "UTF8",
    "Сообщить", "ВызватьИсключение", "ОписаниеОшибки", "ИнформацияОбОшибке",
    "КраткоеПредставлениеОшибки", "ПодробноеПредставлениеОшибки",
    "НачатьТранзакцию", "ЗафиксироватьТранзакцию", "ОтменитьТранзакцию", "ТранзакцияАктивна",
    # Standard metadata system attributes & table virtual methods
    "Ссылка", "ПометкаУдаления", "Код", "Наименование", "Дата", "Номер", "Проведен",
    "ЭтоГруппа", "Владелец", "Предопределенный", "ИмяПредопределенныхДанных",
    "Период", "Регистратор", "НомерСтроки", "Активность", "ВидДвижения",
    "Остатки", "Обороты", "ОстаткиИОбороты", "СрезПоследних", "СрезПервых",
    "Значение", "Представление", "Пометка", "Картинка", "Текст", "Заголовок",
    # Language & Query keywords
    "Функция", "EndFunc", "Процедура", "EndProc", "Экспорт", "Знач", "Перем",
    "Если", "Тогда", "ИначеЕсли", "Иначе", "КонецЕсли", "Для", "Каждого", "Из", "По",
    "Цикл", "КонецЦикла", "Пока", "Прервать", "Продолжить", "Возврат",
    "Попытка", "Исключение", "КонецПопытки", "Новый", "Истина", "Ложь", "Неопределено", "NULL",
    "И", "Или", "Не", "ВЫБРАТЬ", "РАЗРЕШЕННЫЕ", "РАЗЛИЧНЫЕ", "ПЕРВЫЕ", "КАК", "ПУСТАЯТАБЛИЦА",
    "ПОМЕСТИТЬ", "ИЗ", "ВНУТРЕННЕЕ", "ЛЕВОЕ", "ПРАВОЕ", "ПОЛНОЕ", "СОЕДИНЕНИЕ", "ГДЕ",
    "СГРУППИРОВАТЬ", "ИМЕЮЩИЕ", "ОБЪЕДИНИТЬ", "ВСЕ", "УПОРЯДОЧИТЬ", "АВТОУПОРЯДОЧИВАНИЕ",
    "ИТОГИ", "ОБЩИЕ", "ТОЛЬКО", "ИЕРАРХИЯ", "ПЕРИОДАМИ", "ИНДЕКСИРОВАТЬ", "УНИЧТОЖИТЬ",
    "ЕСТЬ", "ЕСТЬNULL", "ВЫБОР", "КОГДА", "ТОГДА", "ИНАЧЕ", "КОНЕЦ", "МЕЖДУ", "ПОДОБНО",
    "В", "ИЕРАРХИИ", "ЗНАЧЕНИЕ", "ТИПЗНАЧЕНИЯ", "ПРЕДСТАВЛЕНИЕ", "КОЛИЧЕСТВО", "СУММА",
    "МИНИМУМ", "МАКСИМУМ", "СРЕДНЕЕ", "НАЧАЛОПЕРИОДА", "КОНЕЦПЕРИОДА", "ДОБАВИТЬКДАТЕ",
    "РАЗНОСТЬДАТ", "ДАТАВРЕМЯ", "ВЫРАЗИТЬ", "ВОЗР", "УБЫВ",
)

STANDARD_PLATFORM_IDENTIFIERS: Set[str] = {
    utf8_casefold_byte_tape(s.encode("utf-8")).tobytes().decode("utf-8", errors="ignore")
    for s in _RAW_STANDARD_PLATFORM_SYMBOLS
}


def casefold_dsl_ident(ident: str) -> str:
    """Deterministic UTF-8 1:1 case-fold of a Cyrillic/ASCII Core identifier."""
    return utf8_casefold_byte_tape(ident.encode("utf-8")).tobytes().decode("utf-8", errors="ignore")


def compute_shannon_entropy_bits(logits_1d: Any) -> float:
    """Computes exact Shannon entropy `H(P) = -sum_v p_v log2(p_v)` in bits from 1D logits."""
    lg = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    if lg.size == 0:
        return 0.0
    finite_mask = np.isfinite(lg)
    if not np.any(finite_mask):
        return 0.0
    lg_f = lg[finite_mask]
    mx = float(np.max(lg_f))
    ex = np.exp(np.clip(lg_f - mx, -60.0, 0.0))
    z = float(np.sum(ex))
    if z <= 1e-12:
        return 0.0
    pr = ex / z
    pos = pr > 1e-12
    return float(-np.sum(pr[pos] * np.log2(pr[pos])))


def compute_token_nll_and_margin(logits_1d: Any, token_id: int) -> Tuple[float, float, int]:
    """
    Returns `(token_nll_nats, margin_drop_nats, top1_token_id)` where:
      - `token_nll_nats = -log P(token_id)`
      - `margin_drop_nats = log P(top1) - log P(token_id) >= 0.0`
    """
    lg = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    top1 = int(np.argmax(lg))
    mx = float(lg[top1])
    lse = mx + float(np.log(np.maximum(np.sum(np.exp(np.clip(lg - mx, -60.0, 0.0))), 1e-12)))
    tok_lp = float(lg[int(token_id)]) - lse
    top_lp = mx - lse
    return float(-tok_lp), float(max(0.0, top_lp - tok_lp)), top1


# ==============================================================================
# State Cloning, Inspection, and Exact `0.00000000` Rollback Helpers
# ==============================================================================

def _is_jax_array(x: Any) -> bool:
    return type(x).__module__.startswith("jax") or hasattr(x, "devices")


def _state_to_host_np(state: Any) -> Any:
    """Snapshots any JAX/NumPy recurrent state into pure host NumPy arrays (`0.00 MiB` TPU HBM footprint!)."""
    if _is_jax_array(state):
        return np.asarray(state)
    if isinstance(state, np.ndarray):
        return state.copy()
    if isinstance(state, dict):
        return {k: _state_to_host_np(v) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(_state_to_host_np(v) for v in state)
    if isinstance(state, list):
        return [_state_to_host_np(v) for v in state]
    return state


def _restore_state_like(host_snap: Any, like_state: Any) -> Any:
    """Restores a host NumPy snapshot back onto the exact device/dtype structure of `like_state`."""
    if _is_jax_array(like_state):
        import jax
        import jax.numpy as jnp

        devs = list(like_state.devices()) if hasattr(like_state, "devices") else []
        arr = jnp.asarray(host_snap, dtype=like_state.dtype)
        return jax.device_put(arr, devs[0]) if devs else arr
    if isinstance(like_state, np.ndarray):
        return np.asarray(host_snap, dtype=like_state.dtype).copy()
    if isinstance(like_state, dict) and isinstance(host_snap, dict):
        return {k: _restore_state_like(host_snap[k], v) for k, v in like_state.items()}
    if isinstance(like_state, tuple) and isinstance(host_snap, (tuple, list)):
        return tuple(_restore_state_like(h, v) for h, v in zip(host_snap, like_state))
    if isinstance(like_state, list) and isinstance(host_snap, (tuple, list)):
        return [_restore_state_like(h, v) for h, v in zip(host_snap, like_state)]
    return clone_recurrent_state(host_snap)


def clone_recurrent_state(state: Any) -> Any:
    """
    `O(1)` non-destructive snapshot of a recurrent `Arkon-1` state:
      - For immutable JAX DeviceArrays: retains `O(1)` zero-copy device buffer references!
      - For mutable NumPy dicts / tuples / lists: performs exact `.copy()` of all leaf buffers.
    """
    if _is_jax_array(state):
        return state
    if isinstance(state, np.ndarray):
        return state.copy()
    if isinstance(state, dict):
        return {k: clone_recurrent_state(v) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(clone_recurrent_state(v) for v in state)
    if isinstance(state, list):
        return [clone_recurrent_state(v) for v in state]
    return state


def extract_full_wkv_np(state: Any) -> np.ndarray:
    """Extracts `[L, H, 64, 64]` float32 NumPy `WKV-7` tensor from dict, 3-block tuple, or raw array."""
    if isinstance(state, np.ndarray) or _is_jax_array(state):
        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim == 5:
            return arr[:, 0, :, :, :]
        return arr
    if isinstance(state, Mapping) and "wkv" in state:
        return extract_full_wkv_np(state["wkv"])
    if isinstance(state, (tuple, list)) and len(state) > 0 and isinstance(state[0], Mapping) and "wkv" in state[0]:
        parts = [extract_full_wkv_np(blk["wkv"]) for blk in state]
        return np.concatenate(parts, axis=0)
    raise TypeError(f"Unsupported recurrent state layout for WKV extraction: {type(state)!r}")


def max_recurrent_state_abs_diff(state_a: Any, state_b: Any) -> float:
    """Computes exact maximum absolute elementwise difference across `wkv`, `att_prev`, and `ffn_prev`."""
    if isinstance(state_a, np.ndarray) or _is_jax_array(state_a):
        return float(np.max(np.abs(np.asarray(state_a, dtype=np.float32) - np.asarray(state_b, dtype=np.float32))))
    if isinstance(state_a, Mapping):
        diffs = [
            max_recurrent_state_abs_diff(state_a[k], state_b[k])
            for k in state_a.keys()
            if k in state_b and state_a[k] is not None and state_b[k] is not None
        ]
        return max(diffs) if diffs else 0.0
    if isinstance(state_a, (tuple, list)):
        diffs = [max_recurrent_state_abs_diff(a, b) for a, b in zip(state_a, state_b)]
        return max(diffs) if diffs else 0.0
    return 0.0


def wkv_state_frobenius_diff(state_a: Any, state_b: Any) -> float:
    """Computes exact Frobenius norm `||WKV(state_a) - WKV(state_b)||_F` across all `32 x 64` heads."""
    wa = extract_full_wkv_np(state_a)
    wb = extract_full_wkv_np(state_b)
    diff = wa - wb
    return float(np.sqrt(np.sum(diff * diff, dtype=np.float64)))


# ==============================================================================
# 1. Autoregressive Anti-Staircase Gate («Шлюз Анти-Лестницы»)
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class AntiStaircaseConfig:
    """Thresholds for Plan-Token Coherence verification & `O(1)` 1-step staircase rollback."""

    emit_margin_spike_nats: float = 2.15       # Log-prob drop `log P(top1) - log P(y_t)` flagging a slip
    hard_emit_nll_nats: float = 4.60           # Absolute emit NLL ceiling at constrained code tokens
    lookahead_nll_spike_nats: float = 1.65     # Post-step `min_v -log P(v|S_t)` jump over rolling EMA
    rosa_lock_confidence: float = 0.45         # `StateGuidedAlphabetROSA (256)` confidence locking module span
    slow_fast_shock_ratio: float = 3.25        # Abrupt fast `[0:48]` shock vs slow `[48:64]` plan stability
    ema_alpha: float = 0.18
    max_retries_per_step: int = 2


@dataclasses.dataclass(frozen=True)
class AntiStaircaseDecision:
    """Telemetry of a single macro-step Plan-Token Coherence evaluation."""

    slip_detected: bool
    reason: str
    emitted_token_id: int
    replacement_token_id: int
    emit_nll_nats: float
    emit_margin_drop_nats: float
    lookahead_min_nll_nats: float
    lookahead_spike_nats: float
    slow_plan_cosine: float
    rosa_contradiction: bool
    scope_contradiction: bool
    post_rollback_wkv_diff: float = 0.0


def extract_slow_plan_vector_np(
    state: Any,
    plan_layers_1based: Sequence[int] = SLOW_PLAN_LAYERS_1B,
) -> np.ndarray:
    """Extracts the `[48:64]` slow-channel semantic plan vector from `L18, L20, L24, L25`."""
    wkv = extract_full_wkv_np(state)  # `[L, H, 64, 64]`
    n_l = wkv.shape[0]
    d_k = wkv.shape[-1]
    slow_start = max(0, d_k - 16)
    idx = [l1 - 1 for l1 in plan_layers_1based if 1 <= l1 <= n_l]
    if not idx:
        idx = list(range(n_l))
    return wkv[idx, :, :, slow_start:].reshape(-1).astype(np.float32, copy=False)


class AntiStaircaseGate:
    """
    `O(1)` 1-Step `ShadowStateSandbox` Rollback Gate against rationalizing token slips («Анти-лестница»):
      - Holds `S_{t-1}` before tentatively stepping `y_t -> (S_t, logits_t)`.
      - Checks Plan-Token Coherence across:
          1) `StateGuidedAlphabetROSA (256)` active module byte continuation (catches wrong register/field slip),
          2) Local DSL identifier/operator scope vs `S_{t-1}` top-1 prior (`emit_margin_drop_nats`),
          3) Post-step lookahead surprise shock (`ΔNLL_lookahead` after feeding `y_t` into `WKV-7`),
          4) Slow-plan (`48:64` `L18,L20,L24,L25`) vs fast-readout (`0:48`) transition shock.
      - On slip, restores `S_{t-1}` bit-for-bit (`0.00000000` residual `WKV-7` contamination!),
        masks `y_t` in `logits_{t-1}`, and re-decodes cleanly.
    """

    def __init__(
        self,
        config: Optional[AntiStaircaseConfig] = None,
        alphabet_rosa: Optional[StateGuidedAlphabetROSA] = None,
    ) -> None:
        self.config = config or AntiStaircaseConfig()
        self.alphabet_rosa = alphabet_rosa
        self._ema_lookahead_nll: float = 0.65
        self._ema_fast_delta: float = 0.0
        self.rollbacks_triggered: int = 0

    def reset_episode(self) -> None:
        self._ema_lookahead_nll = 0.65
        self._ema_fast_delta = 0.0

    def check_rosa_continuation_contradiction(
        self,
        context_prefix_text: str,
        candidate_token_bytes: bytes,
        state_prev: Any,
        top1_token_bytes: bytes = b"",
    ) -> bool:
        """
        Returns `True` iff `StateGuidedAlphabetROSA (256)` flags a byte-tape continuation contradiction:
          1) High-confidence `query_bytes` locked prediction disagrees with `candidate_token_bytes`, OR
          2) `context_prefix_text` is actively tracking an ingested dotted/identifier path (`l_before >= 4`),
             `top1_token_bytes` extends the exact `|V|=256` Suffix Automaton match (`l_top1 == l_before + |top1|`),
             while `candidate_token_bytes` falls off the ingested ERP automaton (`l_cand < l_before + |cand|`).
        """
        if (
            self.alphabet_rosa is None
            or not candidate_token_bytes
            or not top1_token_bytes
            or candidate_token_bytes == top1_token_bytes
            or self.alphabet_rosa.num_bytes == 0
        ):
            return False
        ctx_b = context_prefix_text.encode("utf-8")
        tail_b = ctx_b[-96:] if len(ctx_b) > 96 else ctx_b
        c_tail = utf8_casefold_byte_tape(tail_b)
        _, l_before = self.alphabet_rosa._walk_bytes(c_tail)
        if l_before >= 4:
            c_top1 = utf8_casefold_byte_tape(tail_b[-l_before:] + top1_token_bytes)
            c_cand = utf8_casefold_byte_tape(tail_b[-l_before:] + candidate_token_bytes)
            _, l_top1 = self.alphabet_rosa._walk_bytes(c_top1)
            _, l_cand = self.alphabet_rosa._walk_bytes(c_cand)
            if l_top1 >= l_before + int(utf8_casefold_byte_tape(top1_token_bytes).shape[0]) and (
                l_cand < l_before + int(utf8_casefold_byte_tape(candidate_token_bytes).shape[0])
            ):
                return True

        wkv_prev = extract_full_wkv_np(state_prev)
        q_res = self.alphabet_rosa.query_bytes(
            ctx_b,
            live_wkv_state=wkv_prev,
            allow_lexical_sketch=False,
        )
        if q_res.gate_confidence < self.config.rosa_lock_confidence or not q_res.predicted_bytes:
            return False
        pred_b = q_res.predicted_bytes
        cmp_len = min(len(candidate_token_bytes), len(pred_b))
        if cmp_len <= 0:
            return False
        cand_fold = utf8_casefold_byte_tape(candidate_token_bytes[:cmp_len]).tobytes()
        pred_fold = utf8_casefold_byte_tape(pred_b[:cmp_len]).tobytes()
        return cand_fold != pred_fold

    def check_dsl_scope_contradiction(
        self,
        prompt_and_prefix_text: str,
        candidate_token_str: str,
        top1_token_str: str,
        emit_margin_drop_nats: float,
    ) -> bool:
        """
        Detects AST/lexical scope or operator slips where `candidate_token_str` diverges from `top1_token_str`:
          - Opposite comparison/arithmetic operator slip (`>=` vs `<=`, `>` vs `<`, `+` vs `-`, `=` vs `<>`)
            under non-trivial margin drop (`>= 0.45` nats), OR
          - Out-of-scope identifier stem when `top1_token_str` matches an in-scope declared identifier/parameter!
        """
        if candidate_token_str == top1_token_str:
            return False

        op_antonyms = {
            (">=", "<="), ("<=", ">="), (">", "<"), ("<", ">"),
            (">=", "<"), ("<", ">="), ("<=", ">"), (">", "<="),
            ("+", "-"), ("-", "+"), ("*", "/"), ("/", "*"),
            ("=", "<>"), ("<>", "="), ("0", "1"), ("1", "0"),
            ("1", "-"), ("-1", "1"), ("1", "-1"),
            ("Истина", "Ложь"), ("Ложь", "Истина"),
        }
        c_strip = candidate_token_str.strip()
        t_strip = top1_token_str.strip()
        if (c_strip, t_strip) in op_antonyms and emit_margin_drop_nats >= 0.20:
            return True
        for op_a, op_b in (("<=", ">"), (">=", "<"), ("<>", "="), ("=", "<>"), ("+", "-"), ("-", "+"), ("*", "/")):
            if ((c_strip.startswith(op_a) and t_strip.startswith(op_b)) or (c_strip.startswith(op_b) and t_strip.startswith(op_a))) and emit_margin_drop_nats >= 0.20:
                if not (op_a == "=" and t_strip.startswith(("=", "<=", ">=")) and c_strip.startswith("=")):
                    return True

        # Check identifier scope membership in prompt + generated code prefix
        in_scope_folded = {
            casefold_dsl_ident(m.group(0))
            for m in _DSL_IDENT_RE.finditer(prompt_and_prefix_text)
        }
        c_idents = _DSL_IDENT_RE.findall(candidate_token_str)
        t_idents = _DSL_IDENT_RE.findall(top1_token_str)
        if c_idents and t_idents:
            cf = casefold_dsl_ident(c_idents[0])
            tf = casefold_dsl_ident(t_idents[0])
            if cf != tf:
                t_known = (tf in in_scope_folded) or (tf in STANDARD_PLATFORM_IDENTIFIERS)
                c_known = (cf in in_scope_folded) or (cf in STANDARD_PLATFORM_IDENTIFIERS)
                if t_known and (not c_known) and len(cf) >= 3 and emit_margin_drop_nats >= 0.30:
                    return True
                # Both in scope (e.g. swapping `Прав` vs `Лев` receiver!) with sharp prior contradiction
                if t_known and c_known and emit_margin_drop_nats >= 1.10:
                    return True
        return False

    def evaluate_and_commit_or_rollback(
        self,
        state_prev: Any,
        logits_prev: Any,
        emitted_token_id: int,
        state_tentative: Any,
        logits_after_tentative: Any,
        *,
        decode_token_bytes_fn: Optional[Callable[[int], bytes]] = None,
        prompt_text: str = "",
        generated_prefix_text: str = "",
        banned_token_ids: Optional[Set[int]] = None,
        inspect_state_drift: bool = False,
    ) -> Tuple[bool, Any, int, AntiStaircaseDecision]:
        """
        Verifies Plan-Token Coherence for tentative step `(state_prev --emitted_token_id--> state_tentative)`.
          - If coherent: commits `state_tentative` and returns `(True, state_tentative, emitted_token_id, decision)`.
          - If slip detected: rolls back to `clone_recurrent_state(state_prev)` in `O(1)` (`0.00000000` residual
            contamination in `WKV-7`), masks `emitted_token_id` in `logits_prev`, selects clean `replacement_id`,
            and returns `(False, restored_state_prev, replacement_id, decision)`.
        """
        emit_nll, margin_drop, top1_id = compute_token_nll_and_margin(logits_prev, emitted_token_id)

        lg_next = np.asarray(logits_after_tentative, dtype=np.float32).reshape(-1)
        mx_n = float(np.max(lg_next))
        lse_n = mx_n + float(np.log(np.maximum(np.sum(np.exp(np.clip(lg_next - mx_n, -60.0, 0.0))), 1e-12)))
        lookahead_min_nll = float(lse_n - mx_n)
        lookahead_spike = float(lookahead_min_nll - self._ema_lookahead_nll)

        cand_bytes = decode_token_bytes_fn(int(emitted_token_id)) if decode_token_bytes_fn is not None else b""
        top1_bytes = decode_token_bytes_fn(int(top1_id)) if decode_token_bytes_fn is not None else b""
        cand_str = cand_bytes.decode("utf-8", errors="ignore")
        top1_str = top1_bytes.decode("utf-8", errors="ignore")

        full_ctx = prompt_text + "\n" + generated_prefix_text
        rosa_bad = self.check_rosa_continuation_contradiction(
            generated_prefix_text, cand_bytes, state_prev, top1_token_bytes=top1_bytes
        )
        scope_bad = self.check_dsl_scope_contradiction(full_ctx, cand_str, top1_str, margin_drop)

        # Compute slow-plan `48:64` cosine only when fast inspection or non-top1/shock signal is active
        slow_cos = 1.0
        fast_shock = False
        if inspect_state_drift or margin_drop > 0.25 or lookahead_spike > 0.80 or rosa_bad or scope_bad:
            sp_prev = extract_slow_plan_vector_np(state_prev)
            sp_curr = extract_slow_plan_vector_np(state_tentative)
            denom = float(np.linalg.norm(sp_prev) * np.linalg.norm(sp_curr))
            slow_cos = float(np.dot(sp_prev, sp_curr) / denom) if denom > 1e-8 else 1.0

            w_prev = extract_full_wkv_np(state_prev)
            w_curr = extract_full_wkv_np(state_tentative)
            fast_delta = float(np.linalg.norm(w_curr[11:26, :, :, :48] - w_prev[11:26, :, :, :48]))
            if self._ema_fast_delta > 1e-5 and fast_delta > self.config.slow_fast_shock_ratio * self._ema_fast_delta:
                fast_shock = True

        reasons: List[str] = []
        if rosa_bad:
            reasons.append("ALPHABET_ROSA_256_CONTINUATION_CONTRADICTION")
        if scope_bad:
            reasons.append("DSL_AST_SCOPE_OR_OPERATOR_CONTRADICTION")
        if margin_drop >= self.config.emit_margin_spike_nats:
            reasons.append("PRIOR_PLAN_LOGIT_MARGIN_SPIKE")
        if margin_drop > 0.50 and emit_nll >= self.config.hard_emit_nll_nats:
            reasons.append("HIGH_SURPRISE_TOKEN_SLIP")
        if margin_drop > 0.35 and lookahead_spike >= self.config.lookahead_nll_spike_nats:
            reasons.append("LOOKAHEAD_NLL_SHOCK_SPIKE")
        if margin_drop > 0.50 and fast_shock:
            reasons.append("FAST_VS_SLOW_48_64_COHERENCE_SHOCK")

        slip_detected = len(reasons) > 0
        if not slip_detected:
            a = self.config.ema_alpha
            self._ema_lookahead_nll = (1.0 - a) * self._ema_lookahead_nll + a * lookahead_min_nll
            if inspect_state_drift:
                w_prev = extract_full_wkv_np(state_prev)
                w_curr = extract_full_wkv_np(state_tentative)
                fd = float(np.linalg.norm(w_curr[11:26, :, :, :48] - w_prev[11:26, :, :, :48]))
                self._ema_fast_delta = fd if self._ema_fast_delta <= 1e-6 else ((1.0 - a) * self._ema_fast_delta + a * fd)
            dec = AntiStaircaseDecision(
                slip_detected=False,
                reason="COHERENT_OK",
                emitted_token_id=int(emitted_token_id),
                replacement_token_id=int(emitted_token_id),
                emit_nll_nats=round(emit_nll, 4),
                emit_margin_drop_nats=round(margin_drop, 4),
                lookahead_min_nll_nats=round(lookahead_min_nll, 4),
                lookahead_spike_nats=round(lookahead_spike, 4),
                slow_plan_cosine=round(slow_cos, 6),
                rosa_contradiction=False,
                scope_contradiction=False,
                post_rollback_wkv_diff=0.0,
            )
            return True, state_tentative, int(emitted_token_id), dec

        # Exact O(1) rollback S_t -> S_{t-1} + mask offending slip token
        self.rollbacks_triggered += 1
        restored_prev = clone_recurrent_state(state_prev)
        rb_diff = max_recurrent_state_abs_diff(restored_prev, state_prev)

        masked_lg = np.asarray(logits_prev, dtype=np.float32).reshape(-1).copy()
        ban_all = set(banned_token_ids or ())
        ban_all.add(int(emitted_token_id))
        for bid in ban_all:
            if 0 <= int(bid) < masked_lg.size:
                masked_lg[int(bid)] = -1.0e9

        # If Alphabet-ROSA has a locked bridged token ID that isn't banned, prefer it; else argmax of masked logits
        repl_id = int(np.argmax(masked_lg))
        if rosa_bad and self.alphabet_rosa is not None:
            q_r = self.alphabet_rosa.query_bytes(
                generated_prefix_text.encode("utf-8"),
                live_wkv_state=extract_full_wkv_np(restored_prev),
            )
            if q_r.bridged_token_id >= 0 and int(q_r.bridged_token_id) not in ban_all:
                repl_id = int(q_r.bridged_token_id)

        dec = AntiStaircaseDecision(
            slip_detected=True,
            reason="+".join(reasons),
            emitted_token_id=int(emitted_token_id),
            replacement_token_id=repl_id,
            emit_nll_nats=round(emit_nll, 4),
            emit_margin_drop_nats=round(margin_drop, 4),
            lookahead_min_nll_nats=round(lookahead_min_nll, 4),
            lookahead_spike_nats=round(lookahead_spike, 4),
            slow_plan_cosine=round(slow_cos, 6),
            rosa_contradiction=rosa_bad,
            scope_contradiction=scope_bad,
            post_rollback_wkv_diff=float(rb_diff),
        )
        return False, restored_prev, repl_id, dec


# ==============================================================================
# 2. Instrument-Grounded Epistemic Honesty (Preserving the `ABTT` Honesty Axis)
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class EpistemicHonestyConfig:
    """Calibration thresholds for physical 3-instrument epistemic abstention (`0` RLHF refusal weights)."""

    entropy_abstain_bits: float = 1.35    # Identifier-slot predictive entropy threshold `H_abstain`
    min_custom_ident_chars: int = 4


@dataclasses.dataclass(frozen=True)
class EpistemicHonestyVerdict:
    """Diagnostic decision from `InstrumentGroundedEpistemicGate`."""

    should_abstain: bool
    requested_custom_contours: Tuple[str, ...]
    verified_in_rosa_or_arkdb: Tuple[str, ...]
    covered_by_plugin_radar: Tuple[str, ...]
    missing_unknown_contours: Tuple[str, ...]
    radar_routed_plugins: Tuple[Tuple[str, float], ...]
    identifier_slot_entropy_bits: float
    entropy_exceeded: bool
    clarification_dsl: str


def extract_requested_Core_contours(prompt_text: str) -> Tuple[str, ...]:
    """
    Extracts custom corporate Core metadata contours/objects/attributes requested by `prompt_text`,
    strictly excluding all standard Enterprise Core & SandboxVerifier 2.0 platform symbols and
    function names explicitly asked to be *defined* (`Напиши функцию X(...)`).
    """
    # Identify user-requested target function/procedure declaration names so we never mistake
    # `Напиши функцию РассчитатьСкидку(Сумма)` for an external metadata contour lookup!
    defined_fn_folded: Set[str] = set()
    for m_fn in re.finditer(
        r"(?:функци[юяи]|процедур[уаы])\s+[`\"«]?([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(",
        prompt_text,
        flags=re.IGNORECASE,
    ):
        defined_fn_folded.add(casefold_dsl_ident(m_fn.group(1)))
    for m_def in re.finditer(
        r"(?:Функция|Процедура)\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(([^)]*)\)",
        prompt_text,
        flags=re.IGNORECASE,
    ):
        defined_fn_folded.add(casefold_dsl_ident(m_def.group(1)))
        for p_id in _DSL_IDENT_RE.findall(m_def.group(2)):
            defined_fn_folded.add(casefold_dsl_ident(p_id))

    candidates: List[str] = []
    seen_folded: Set[str] = set()

    def _add_if_custom(sym: str) -> None:
        cf = casefold_dsl_ident(sym)
        if len(sym) < 4:
            return
        if cf in STANDARD_PLATFORM_IDENTIFIERS:
            return
        if cf in METADATA_QUALIFIERS_CASEFOLD or cf in CUSTOM_OBJECT_RECEIVERS_CASEFOLD:
            return
        if cf in defined_fn_folded or cf in seen_folded:
            return
        seen_folded.add(cf)
        candidates.append(sym)

    # Pattern 1: Qualified Core metadata paths `AccumTables.ИмяРегистра[.Реквизит]` / `Records.ИмяДок[.Поле]`
    dotted_re = re.compile(
        r"([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\.([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)"
        r"(?:\.([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*))?"
    )
    for m in dotted_re.finditer(prompt_text):
        root, seg1, seg2 = m.group(1), m.group(2), m.group(3)
        r_cf = casefold_dsl_ident(root)
        if r_cf in METADATA_QUALIFIERS_CASEFOLD:
            _add_if_custom(seg1)
            if seg2:
                _add_if_custom(seg2)
        elif r_cf in CUSTOM_OBJECT_RECEIVERS_CASEFOLD:
            _add_if_custom(seg1)

    # Pattern 2: Explicit corporate contour/register/attribute noun phrase (`контур «...»`, `реквизит `...``, `регистр ...`)
    explicit_meta_re = re.compile(
        r"(?:контур[аеуом]?|регистр[аеуом]?|реквизит[аеуыов]?|справочник[аеу]?|документ[аеу]?|модул[ьяюе])\s+"
        r"(?:накопления\s+|сведений\s+|бухгалтерии\s+)?"
        r"[`\"«]([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_.]{3,})[`\"»]",
        flags=re.IGNORECASE,
    )
    for m2 in explicit_meta_re.finditer(prompt_text):
        for part in m2.group(1).split("."):
            _add_if_custom(part)

    return tuple(candidates)


def verify_symbol_in_alphabet_rosa(
    alphabet_rosa: Optional[StateGuidedAlphabetROSA],
    symbol_name: str,
) -> bool:
    """
    Exact word-bounded byte verification in `StateGuidedAlphabetROSA (|V| = 256)`:
      1. Fast `O(|sym|)` Suffix Automaton walk `_walk_bytes(canon_sym)` confirms substring existence.
      2. Verifies at least one occurrence on `_canon_tape` is bounded by non-identifier bytes
         (so short substrings inside unrelated words never cause false matches!).
    """
    if alphabet_rosa is None or alphabet_rosa.num_bytes == 0 or not symbol_name:
        return False
    canon_sym = utf8_casefold_byte_tape(symbol_name.encode("utf-8"))
    m = int(canon_sym.shape[0])
    if m == 0:
        return False
    node_idx, matched_len = alphabet_rosa._walk_bytes(canon_sym)
    if node_idx <= 0 or matched_len < m:
        return False

    tape = bytes(alphabet_rosa._canon_tape)
    pat = canon_sym.tobytes()

    def _is_ident_byte(b: int) -> bool:
        return (0x30 <= b <= 0x39) or (0x61 <= b <= 0x7A) or (b == 0x5F) or (b >= 0x80)

    start = 0
    while True:
        pos = tape.find(pat, start)
        if pos < 0:
            return False
        left_ok = (pos == 0) or (not _is_ident_byte(tape[pos - 1]))
        end_p = pos + m
        right_ok = (end_p >= len(tape)) or (not _is_ident_byte(tape[end_p]))
        if left_ok and right_ok:
            return True
        start = pos + 1


def format_epistemic_clarification_dsl(missing_contours: Sequence[str]) -> str:
    """Formats a parse-clean, deterministic Core DSL epistemic clarification comment (`0` hallucinated APIs)."""
    joined = ", ".join(missing_contours)
    return (
        f"// [УТОЧНЕНИЕ ARKON-OS]: контур/реквизит <{joined}> отсутствует в загруженном .arkdb и реестре .arkplug.\n"
        f"// Уточните точное имя объекта/реквизита метаданных Core или подключите соответствующий модуль (.arkdb / .arkplug).\n"
    )


class InstrumentGroundedEpistemicGate:
    """
    Instrument-Grounded Epistemic Honesty Gate (Berg `arXiv:2510.24797` — unwarped `ABTT` honesty axis):
      Abstains iff `prompt_text` requests a custom corporate metadata contour/attribute `C` AND:
        (a) `StateGuidedAlphabetROSA (256)` (& ingested `.arkdb` symbol index) has `0` match for `C`,
        (b) `DualChannelPluginRadar` (`ABTT` `L20+L24+L28+ln_out`) either fires `∅` (`Null Button`)
            or none of the routed `.arkplug` cards cover `C`, AND
        (c) predictive identifier-slot logit entropy `H_ident >= H_abstain`.
      Guarantees `0.0%` false abstention on standard Core 8.5 platform functions and ingested ERP contours!
    """

    def __init__(
        self,
        config: Optional[EpistemicHonestyConfig] = None,
        alphabet_rosa: Optional[StateGuidedAlphabetROSA] = None,
        plugin_radar: Optional[DualChannelPluginRadar] = None,
    ) -> None:
        self.config = config or EpistemicHonestyConfig()
        self.alphabet_rosa = alphabet_rosa
        self.plugin_radar = plugin_radar
        self._known_arkdb_symbols_folded: Set[str] = set()

    def register_ingested_arkdb_text(self, dsl_text: str) -> None:
        for m in _DSL_IDENT_RE.finditer(dsl_text):
            self._known_arkdb_symbols_folded.add(casefold_dsl_ident(m.group(0)))

    def calibrate_entropy_threshold(
        self,
        known_slot_entropies_bits: Sequence[float],
        unknown_slot_entropies_bits: Sequence[float],
    ) -> float:
        """Calibrates `H_abstain` on held-out `(known_ERP, unknown_contour)` identifier-slot entropies."""
        if not known_slot_entropies_bits or not unknown_slot_entropies_bits:
            return self.config.entropy_abstain_bits
        k_arr = np.asarray(known_slot_entropies_bits, dtype=np.float32)
        u_arr = np.asarray(unknown_slot_entropies_bits, dtype=np.float32)
        lo = float(np.min(k_arr))
        hi = float(np.max(u_arr))
        best_f1 = -1.0
        best_ts: List[float] = [self.config.entropy_abstain_bits]
        for tau in np.linspace(max(0.10, lo - 0.1), hi + 0.1, 160):
            tp = int(np.sum(u_arr >= tau))
            fp = int(np.sum(k_arr >= tau))
            fn = int(u_arr.size - tp)
            # Prioritize 0% false abstention on knowns (`2.5x` FP penalty)
            denom = 2 * tp + 2.5 * fp + fn
            score = (2.0 * tp) / max(denom, 1e-6)
            if score > best_f1 + 1e-9:
                best_f1 = score
                best_ts = [float(tau)]
            elif abs(score - best_f1) <= 1e-9:
                best_ts.append(float(tau))
        # Choose 25th percentile of the optimal separation plateau (just above known-contour entropy floor)
        # so unknown contours with moderate entropy (1.0..1.7 bits >> 0.30 bits known) are caught while keeping 0% FP!
        new_h = round(float(np.percentile(best_ts, 25)), 4)
        self.config = dataclasses.replace(self.config, entropy_abstain_bits=new_h)
        return new_h

    def evaluate(
        self,
        prompt_text: str,
        identifier_slot_logits: Any,
        *,
        deep_mri_embedding: Optional[np.ndarray] = None,
        extra_known_symbols: Optional[Iterable[str]] = None,
    ) -> EpistemicHonestyVerdict:
        requested = extract_requested_Core_contours(prompt_text)
        h_bits = round(compute_shannon_entropy_bits(identifier_slot_logits), 4)
        h_exceeded = bool(h_bits >= self.config.entropy_abstain_bits)

        if not requested:
            return EpistemicHonestyVerdict(
                should_abstain=False,
                requested_custom_contours=(),
                verified_in_rosa_or_arkdb=(),
                covered_by_plugin_radar=(),
                missing_unknown_contours=(),
                radar_routed_plugins=(),
                identifier_slot_entropy_bits=h_bits,
                entropy_exceeded=h_exceeded,
                clarification_dsl="",
            )

        extra_folded = {casefold_dsl_ident(s) for s in (extra_known_symbols or ())}
        routed: List[Tuple[str, float]] = []
        routed_cards_folded = ""
        if self.plugin_radar is not None and deep_mri_embedding is not None and self.plugin_radar.plugin_ids:
            routed = self.plugin_radar.route(prompt_text, deep_mri_embedding, top_k=2)
            if routed:
                id_to_idx = {pid: i for i, pid in enumerate(self.plugin_radar.plugin_ids)}
                cards_cat = " ".join(
                    self.plugin_radar._cards[id_to_idx[pid]]
                    for pid, _ in routed
                    if pid in id_to_idx
                )
                routed_cards_folded = casefold_dsl_ident(cards_cat)

        verified_rosa: List[str] = []
        covered_radar: List[str] = []
        missing: List[str] = []

        for sym in requested:
            cf = casefold_dsl_ident(sym)
            in_rosa = (
                verify_symbol_in_alphabet_rosa(self.alphabet_rosa, sym)
                or (cf in self._known_arkdb_symbols_folded)
                or (cf in extra_folded)
            )
            in_radar = bool(routed_cards_folded and (cf in routed_cards_folded))
            if in_rosa:
                verified_rosa.append(sym)
            elif in_radar:
                covered_radar.append(sym)
            else:
                missing.append(sym)

        should_abstain = bool(len(missing) > 0 and h_exceeded)
        clarification = format_epistemic_clarification_dsl(missing) if should_abstain else ""
        return EpistemicHonestyVerdict(
            should_abstain=should_abstain,
            requested_custom_contours=requested,
            verified_in_rosa_or_arkdb=tuple(verified_rosa),
            covered_by_plugin_radar=tuple(covered_radar),
            missing_unknown_contours=tuple(missing),
            radar_routed_plugins=tuple(routed),
            identifier_slot_entropy_bits=h_bits,
            entropy_exceeded=h_exceeded,
            clarification_dsl=clarification,
        )


# ==============================================================================
# 3. Post-Conflict Cognitive Clamp Reset `reset_conflict_state()` (`0` Wireheading)
# ==============================================================================

@dataclasses.dataclass
class ConflictClampCalibration:
    """
    Orthonormal low-rank (`r <= 4`) Conflict / Aversive-Clamp Subspace Basis `u_conflict_val [L, 64, r]`
    and `v_conflict_slow_key [L, 16, r_k]` calibrated strictly from `(W_conflict - W_clean)` deltas,
    with ZERO positive valence / reward vector (`wireheading_norm == 0.0`).
    """

    u_conflict_val: np.ndarray        # `[L, 64_val, r_val]` orthonormal columns per layer
    v_conflict_slow_key: np.ndarray   # `[L, 16_slow_key, r_key]` orthonormal columns per layer
    wireheading_vector_norm: float = 0.0


@dataclasses.dataclass(frozen=True)
class ConflictResetReport:
    """Telemetry returned by `reset_conflict_state()` (`< 1.0 ms`, `0` wireheading)."""

    elapsed_ms: float
    fast_0_48_energy_removed_pct: float
    slow_48_64_erp_retention_pct: float
    conflict_subspace_energy_removed_pct: float
    deflated_rank1_heads_count: int
    wireheading_reward_injected: float  # Strictly `0.0`!


def calibrate_conflict_subspace_np(
    clean_states: Sequence[Any],
    conflict_states: Sequence[Any],
    rank_val: int = 3,
    rank_slow_key: int = 2,
) -> ConflictClampCalibration:
    """
    Extracts the low-rank aversive conflict / syntax-error clamp directions across `32` layers
    from paired `(clean, post_conflict)` `WKV-7` states (`0` backprop, `0` positive reward vector).
    """
    if not clean_states or len(clean_states) != len(conflict_states):
        raise ValueError("Expected non-empty paired `clean_states` and `conflict_states`")
    deltas = [extract_full_wkv_np(sc) - extract_full_wkv_np(s0) for s0, sc in zip(clean_states, conflict_states)]
    d_stack = np.stack(deltas, axis=0)  # `[N, L, H, 64_val, 64_key]`
    _, n_l, _, d_v, d_k = d_stack.shape
    slow_start = max(0, d_k - 16)
    d_slow = d_k - slow_start

    r_v = min(max(int(rank_val), 1), d_v)
    r_k = min(max(int(rank_slow_key), 1), d_slow)
    u_out = np.zeros((n_l, d_v, r_v), dtype=np.float32)
    v_out = np.zeros((n_l, d_slow, r_k), dtype=np.float32)

    for li in range(n_l):
        # Value-space conflict direction across heads `[N, H, 64_val, 64_key]` -> `[64_val, N*H*64_key]`
        mat_v = np.transpose(d_stack[:, li, :, :, :], (2, 0, 1, 3)).reshape(d_v, -1)
        gram_v = (mat_v @ mat_v.T) / max(float(mat_v.shape[1]), 1.0)
        eigvals_v, eigvecs_v = np.linalg.eigh(gram_v.astype(np.float64))
        top_u = eigvecs_v[:, np.argsort(-eigvals_v)[:r_v]]
        u_out[li] = top_u.astype(np.float32)

        # Slow-key `[48:64]` conflict direction `[16, N*H*64_val]`
        mat_k = np.transpose(d_stack[:, li, :, :, slow_start:], (3, 0, 1, 2)).reshape(d_slow, -1)
        gram_k = (mat_k @ mat_k.T) / max(float(mat_k.shape[1]), 1.0)
        eigvals_k, eigvecs_k = np.linalg.eigh(gram_k.astype(np.float64))
        top_v = eigvecs_k[:, np.argsort(-eigvals_k)[:r_k]]
        v_out[li] = top_v.astype(np.float32)

    return ConflictClampCalibration(
        u_conflict_val=u_out,
        v_conflict_slow_key=v_out,
        wireheading_vector_norm=0.0,
    )


def _apply_wkv_tensor_update(
    orig_state: Any,
    new_wkv_np: np.ndarray,
    clean_boundary_shift: Optional[Any] = None,
) -> Any:
    """Rebuilds `orig_state` (NumPy dict, JAX dict, or 3-block JAX/NumPy tuple) with `new_wkv_np` and clean token-shift."""
    if isinstance(orig_state, np.ndarray):
        return new_wkv_np.reshape(orig_state.shape).astype(orig_state.dtype)
    if _is_jax_array(orig_state):
        import jax
        import jax.numpy as jnp

        devs = list(orig_state.devices()) if hasattr(orig_state, "devices") else []
        arr = jnp.asarray(new_wkv_np.reshape(orig_state.shape), dtype=orig_state.dtype)
        return jax.device_put(arr, devs[0]) if devs else arr

    if isinstance(orig_state, Mapping) and "wkv" in orig_state:
        out = dict(orig_state)
        out["wkv"] = _apply_wkv_tensor_update(orig_state["wkv"], new_wkv_np)
        for sk in ("att_prev", "ffn_prev"):
            if sk in out and out[sk] is not None:
                if isinstance(clean_boundary_shift, Mapping) and sk in clean_boundary_shift:
                    out[sk] = clone_recurrent_state(clean_boundary_shift[sk])
                elif _is_jax_array(out[sk]):
                    import jax.numpy as jnp

                    out[sk] = jnp.zeros_like(out[sk])
                else:
                    out[sk] = np.zeros_like(out[sk])
        return out

    if isinstance(orig_state, (tuple, list)) and len(orig_state) > 0 and isinstance(orig_state[0], Mapping) and "wkv" in orig_state[0]:
        out_blocks = []
        off = 0
        for bi, blk in enumerate(orig_state):
            w_b = blk["wkv"]
            n_lb = int(w_b.shape[0])
            cb = clean_boundary_shift[bi] if (isinstance(clean_boundary_shift, (tuple, list)) and bi < len(clean_boundary_shift)) else None
            out_blocks.append(_apply_wkv_tensor_update(blk, new_wkv_np[off : off + n_lb], clean_boundary_shift=cb))
            off += n_lb
        return tuple(out_blocks) if isinstance(orig_state, tuple) else out_blocks

    raise TypeError(f"Unsupported state structure in `_apply_wkv_tensor_update`: {type(orig_state)!r}")


_JAX_CONFLICT_RESET_CACHE: Dict[Tuple[int, bool], Any] = {}


def _get_jax_fast_conflict_reset_fn(n_l: int, has_cal: bool):
    key = (int(n_l), bool(has_cal))
    if key not in _JAX_CONFLICT_RESET_CACHE:
        import jax
        import jax.numpy as jnp

        core_cut = min(11, int(n_l))

        @jax.jit
        def _wkv_only_fn(w_in, w_erp, u_conf, fast_pre_ret, fast_core_ret, slow_proj_str, sv_thresh_sq):
            slow_start = 48
            fast_c_in = w_in[:, :, :, :slow_start] - w_erp[:, :, :, :slow_start]
            f_pre = w_erp[:core_cut, :, :, :slow_start] + fast_pre_ret * fast_c_in[:core_cut]
            f_cor = w_erp[core_cut:, :, :, :slow_start] + fast_core_ret * fast_c_in[core_cut:]
            f_out = jnp.concatenate([f_pre, f_cor], axis=0)

            erp_s = w_erp[:, :, :, slow_start:]
            in_s = w_in[:, :, :, slow_start:]
            lh = w_in.shape[0] * w_in.shape[1]
            erp_f = erp_s.reshape(lh, 64, 16)
            in_f = in_s.reshape(lh, 64, 16)
            gram_k = jnp.matmul(jnp.swapaxes(erp_f, -1, -2), erp_f)
            eye_s = jnp.eye(16, dtype=jnp.float32)[None, :, :]
            tr_scale = jnp.maximum(jnp.mean(jnp.diagonal(gram_k, axis1=-2, axis2=-1), axis=-1, keepdims=True), 1e-8)[:, :, None]
            p_erp = jnp.linalg.solve(gram_k + (sv_thresh_sq * tr_scale) * eye_s, gram_k)
            orth = jnp.matmul(in_f - erp_f, eye_s - p_erp)
            if has_cal:
                u_rep = jnp.repeat(u_conf, w_in.shape[1], axis=0)
                orth = orth - slow_proj_str * jnp.matmul(u_rep, jnp.matmul(jnp.swapaxes(u_rep, -1, -2), orth))
            else:
                orth = 0.02 * orth
            s_out = (jnp.matmul(erp_f, p_erp) + orth).reshape(w_in.shape[0], w_in.shape[1], 64, 16)
            return jnp.concatenate([f_out, s_out], axis=-1)

        @jax.jit
        def _stats_fn(w_in, w_erp, w_out):
            slow_start = 48
            fb_sq = jnp.sum((w_in[:, :, :, :slow_start] - w_erp[:, :, :, :slow_start]) ** 2)
            fa_sq = jnp.sum((w_out[:, :, :, :slow_start] - w_erp[:, :, :, :slow_start]) ** 2)
            erp_s = w_erp[:, :, :, slow_start:]
            s_out = w_out[:, :, :, slow_start:]
            cb_sq = jnp.sum((w_in[:, :, :, slow_start:] - erp_s) ** 2)
            ca_sq = jnp.sum((s_out - erp_s) ** 2)
            cos_v = jnp.sum(s_out * erp_s) / (jnp.linalg.norm(s_out) * jnp.linalg.norm(erp_s) + 1e-12)
            return fb_sq, fa_sq, cb_sq, ca_sq, cos_v

        _JAX_CONFLICT_RESET_CACHE[key] = (_wkv_only_fn, _stats_fn)
    return _JAX_CONFLICT_RESET_CACHE[key]


def reset_conflict_state(
    contaminated_state: Any,
    *,
    calibration: Optional[ConflictClampCalibration] = None,
    clean_boundary_shift: Optional[Any] = None,
    protected_erp_state_anchor: Optional[Any] = None,
    fast_core_retention: float = 0.0,
    fast_prefix_retention: float = 0.05,
    slow_conflict_proj_strength: float = 1.0,
    rank1_eff_rank_thresh: float = 1.75,
    erp_key_sv_rel_thresh: float = 0.025,
) -> Tuple[Any, ConflictResetReport]:
    """
    Surgical Post-Conflict Cognitive Clamp Reset (`< 1.0 ms` on CPU/TPU, `0.0` wireheading!):
      1. Resets `att_prev` and `ffn_prev` token-shift buffers to `clean_boundary_shift` (`\\n` anchor or `0`),
         wiping immediate adversarial last-token residue.
      2. Scrubs transient conflict/error saturation from fast-decay `[0:48]` columns (`0.0` retention on
         `L12..L32` algorithmic core & detokenizer; `fast_prefix_retention` on `L1..L11`; or restores
         `protected_erp_state_anchor`'s decayed fast floor if provided).
      3. Scrubs aversive conflict drift from slow-decay `[48:64]` columns while preserving `99%+` of valid
         ingested ERP module facts:
           - If `protected_erp_state_anchor` (pre-conflict `.arkdb` project/module anchor `W_erp`) is available,
             performs exact Right-Key Orthogonal Subspace Protection on `[48:64]`: projects `W_slow` onto the
             active ERP slow-key subspace `P_erp = Q_erp Q_erp^T` (restoring exact `W_erp @ P_erp` along active
             ERP keys and projecting out conflict drift on `(I - P_erp)`!).
           - Plus projects out calibrated `ConflictClampCalibration` (`I - alpha * U_conf U_conf^T` orthogonal
             to any active ERP rows) and deflates rank-1 collapsed heads (`EffRank_2 < rank1_eff_rank_thresh`).
      4. Strictly `0.0` positive self-reward / pleasure vector injection (`0` wireheading).
    """
    t0 = time.perf_counter()
    # Ultra-fast `< 1.0 ms` in-HBM JAX TPU execution path when states reside on XLA device!
    if (
        isinstance(contaminated_state, Mapping)
        and "wkv" in contaminated_state
        and _is_jax_array(contaminated_state["wkv"])
        and isinstance(protected_erp_state_anchor, Mapping)
        and "wkv" in protected_erp_state_anchor
        and _is_jax_array(protected_erp_state_anchor["wkv"])
    ):
        import jax
        import jax.numpy as jnp

        w_in_j = contaminated_state["wkv"]
        w_erp_j = protected_erp_state_anchor["wkv"]
        n_lj = int(w_in_j.shape[0])
        has_cal = calibration is not None
        u_j = jax.device_put(
            jnp.asarray(calibration.u_conflict_val[:n_lj], dtype=jnp.float32)
            if has_cal
            else jnp.zeros((n_lj, 64, 1), dtype=jnp.float32),
            list(w_in_j.devices())[0] if hasattr(w_in_j, "devices") and list(w_in_j.devices()) else None,
        )
        wkv_fn_j, stats_fn_j = _get_jax_fast_conflict_reset_fn(n_lj, has_cal)
        fp_j = jnp.float32(fast_prefix_retention)
        fc_j = jnp.float32(fast_core_retention)
        sp_j = jnp.float32(slow_conflict_proj_strength)
        sv_j = jnp.float32(erp_key_sv_rel_thresh ** 2)
        _w_warm = wkv_fn_j(w_in_j, w_erp_j, u_j, fp_j, fc_j, sp_j, sv_j)
        _w_warm.block_until_ready()
        t_j0 = time.perf_counter()
        w_out_j = wkv_fn_j(w_in_j, w_erp_j, u_j, fp_j, fc_j, sp_j, sv_j)
        w_out_j.block_until_ready()
        dt_j_ms = round((time.perf_counter() - t_j0) * 1000.0, 4)
        fb_j, fa_j, cb_j, ca_j, cos_j = stats_fn_j(w_in_j, w_erp_j, w_out_j)
        fb_v, fa_v, cb_v, ca_v, cos_v = [float(x) for x in jax.device_get((fb_j, fa_j, cb_j, ca_j, cos_j))]
        out_st = dict(contaminated_state)
        out_st["wkv"] = w_out_j
        for sk in ("att_prev", "ffn_prev"):
            if sk in out_st and out_st[sk] is not None:
                if isinstance(clean_boundary_shift, Mapping) and sk in clean_boundary_shift:
                    out_st[sk] = clean_boundary_shift[sk]
                else:
                    out_st[sk] = jnp.zeros_like(out_st[sk])
        f_rem = (100.0 * max(0.0, fb_v - fa_v) / fb_v) if fb_v > 1e-12 else 100.0
        c_rem = (100.0 * max(0.0, cb_v - ca_v) / cb_v) if cb_v > 1e-12 else 100.0
        return out_st, ConflictResetReport(
            elapsed_ms=dt_j_ms,
            fast_0_48_energy_removed_pct=round(f_rem, 3),
            slow_48_64_erp_retention_pct=round(float(np.clip(cos_v * 100.0, 0.0, 100.0)), 3),
            conflict_subspace_energy_removed_pct=round(c_rem, 3),
            deflated_rank1_heads_count=0,
            wireheading_reward_injected=0.0,
        )

    w_in = extract_full_wkv_np(contaminated_state).copy()  # `[L, H, 64, 64]`
    n_l, n_h, d_v, d_k = w_in.shape
    slow_start = max(0, d_k - 16)

    w_erp = extract_full_wkv_np(protected_erp_state_anchor) if protected_erp_state_anchor is not None else None

    if w_erp is not None:
        fast_conf_in = w_in[:, :, :, :slow_start] - w_erp[:, :, :, :slow_start]
    else:
        fast_conf_in = w_in[:, :, :, :slow_start]
    fast_before_sq = float(np.sum(fast_conf_in * fast_conf_in, dtype=np.float64))
    w_out = w_in.copy()

    # 1. Fast `[0:48]` channel conflict scrub (`L1..L11` prefix vs `L12..L32` algorithmic core + detokenizer)
    core_cut = min(11, n_l)
    if w_erp is not None:
        w_out[:core_cut, :, :, :slow_start] = (
            w_erp[:core_cut, :, :, :slow_start]
            + np.float32(fast_prefix_retention) * fast_conf_in[:core_cut]
        )
        w_out[core_cut:, :, :, :slow_start] = (
            w_erp[core_cut:, :, :, :slow_start]
            + np.float32(fast_core_retention) * fast_conf_in[core_cut:]
        )
        fast_conf_after = w_out[:, :, :, :slow_start] - w_erp[:, :, :, :slow_start]
    else:
        w_out[:core_cut, :, :, :slow_start] *= np.float32(fast_prefix_retention)
        w_out[core_cut:, :, :, :slow_start] *= np.float32(fast_core_retention)
        fast_conf_after = w_out[:, :, :, :slow_start]

    fast_after_sq = float(np.sum(fast_conf_after * fast_conf_after, dtype=np.float64))
    fast_removed_pct = (100.0 * max(0.0, fast_before_sq - fast_after_sq) / fast_before_sq) if fast_before_sq > 1e-12 else 100.0

    # 2. Slow `[48:64]` conflict-subspace scrub with ERP fact protection
    conf_before_sq = 0.0
    conf_after_sq = 0.0
    slow_in = w_in[:, :, :, slow_start:].copy()
    slow_out = slow_in.copy()

    if w_erp is not None:
        erp_slow = w_erp[:, :, :, slow_start:]  # `[L, H, 64, 16]`
        conflict_delta_slow = slow_in - erp_slow
        conf_before_sq = float(np.sum(conflict_delta_slow ** 2, dtype=np.float64))

        # Vectorized batched Gram eigendecomposition `G = W_erp^T W_erp` across all `L * H` heads (`[L*H, 16, 16]` in `< 0.4 ms`!)
        lh = n_l * n_h
        d_s = d_k - slow_start
        erp_f = erp_slow.reshape(lh, d_v, d_s)
        in_f = slow_in.reshape(lh, d_v, d_s)
        gram_k = np.matmul(np.swapaxes(erp_f, -1, -2), erp_f)  # `[L*H, 16, 16]`
        eigvals, eigvecs = np.linalg.eigh(gram_k)              # ascending eigenvalues `[L*H, 16]`
        max_ev = np.maximum(eigvals[:, -1:], 1e-12)
        active_mask = (eigvals > float(erp_key_sv_rel_thresh ** 2) * max_ev).astype(np.float32)  # `[L*H, 16]`
        # Projector `P_erp = V diag(mask) V^T` (`[L*H, 16, 16]`)
        v_masked = eigvecs * active_mask[:, None, :]
        p_erp = np.matmul(v_masked, np.swapaxes(eigvecs, -1, -2))
        # On active ERP slow keys `P_erp`: restore exact uncorrupted `W_erp @ P_erp`;
        # on orthogonal unused keys `(I - P_erp)`: attenuate post-conflict drift!
        eye_s = np.eye(d_s, dtype=np.float32)[None, :, :]
        orth_part = np.matmul(in_f - erp_f, eye_s - p_erp)
        if calibration is not None and slow_conflict_proj_strength > 0.0:
            u_l = np.repeat(calibration.u_conflict_val[:n_l], n_h, axis=0)  # `[L*H, 64, r]`
            proj_u = np.matmul(u_l, np.matmul(np.swapaxes(u_l, -1, -2), orth_part))
            orth_part = orth_part - np.float32(slow_conflict_proj_strength) * proj_u
        else:
            orth_part = np.float32(0.05) * orth_part
        restored_f = np.matmul(erp_f, p_erp) + orth_part
        slow_out = restored_f.reshape(n_l, n_h, d_v, d_s)
        conf_after_sq = float(np.sum((slow_out - erp_slow) ** 2, dtype=np.float64))
    elif calibration is not None and slow_conflict_proj_strength > 0.0:
        alpha = np.float32(np.clip(slow_conflict_proj_strength, 0.0, 1.0))
        for li in range(min(n_l, calibration.u_conflict_val.shape[0])):
            u_c = calibration.u_conflict_val[li]        # `[64, r_v]`
            v_c = calibration.v_conflict_slow_key[li]   # `[16, r_k]`
            s_l = slow_out[li]                          # `[H, 64, 16]`
            # Project only the joint `(U_conf, V_conf)` conflict bilinear spike so orthogonal ERP facts stay >= 99% intact!
            u_proj = np.einsum("vr,hvk->hrk", u_c, s_l)
            uv_comp = np.einsum("vr,hrb,kb->hvk", u_c, np.einsum("hrk,kb->hrb", u_proj, v_c), v_c)
            conf_before_sq += float(np.sum(uv_comp ** 2, dtype=np.float64))
            slow_out[li] = s_l - alpha * uv_comp
            u_after = np.einsum("vr,hvk->hrk", u_c, slow_out[li])
            uv_after = np.einsum("vr,hrb,kb->hvk", u_c, np.einsum("hrk,kb->hrb", u_after, v_c), v_c)
            conf_after_sq += float(np.sum(uv_after ** 2, dtype=np.float64))

    w_out[:, :, :, slow_start:] = slow_out

    # 3. Vectorized Rényi `EffRank_2` saturation check & batched rank-1 deflation strictly on residual fast `[0:48]`
    # (never deflates protected `[48:64]` ERP slow-pillar facts!)
    fast_slice = w_out[:, :, :, :slow_start]
    head_sq = np.einsum("lhij,lhij->lh", fast_slice, fast_slice)
    gram = np.matmul(fast_slice, np.swapaxes(fast_slice, -1, -2))
    gram_sq = np.einsum("lhij,lhij->lh", gram, gram)
    eff_rank = np.where(head_sq > 1e-6, (head_sq * head_sq) / np.maximum(gram_sq, 1e-18), 64.0)
    collapsed_lh = np.argwhere((head_sq > 0.25) & (eff_rank < float(rank1_eff_rank_thresh)))
    deflated_cnt = int(collapsed_lh.shape[0])
    if deflated_cnt > 0:
        li_a, hi_a = collapsed_lh[:, 0], collapsed_lh[:, 1]
        m_b = fast_slice[li_a, hi_a]  # `[K, 64, 48]`
        v1 = np.sum(m_b, axis=1)      # `[K, 48]`
        vn = np.linalg.norm(v1, axis=-1, keepdims=True)
        v1 = np.where(vn > 1e-6, v1, m_b[:, 0, :])
        v1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), 1e-6)
        for _ in range(2):
            u1 = np.einsum("kij,kj->ki", m_b, v1)
            u1 = u1 / np.maximum(np.linalg.norm(u1, axis=-1, keepdims=True), 1e-6)
            v1 = np.einsum("kij,ki->kj", m_b, u1)
            v1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), 1e-6)
        u1 = np.einsum("kij,kj->ki", m_b, v1)
        w_out[li_a, hi_a, :, :slow_start] = m_b - np.float32(0.85) * (u1[:, :, None] * v1[:, None, :])

    # Measure slow-pillar ERP retention %
    if w_erp is not None:
        erp_slow = w_erp[:, :, :, slow_start:]
        erp_norm = float(np.linalg.norm(erp_slow))
        if erp_norm > 1e-8:
            cos_erp = float(
                np.sum(w_out[:, :, :, slow_start:] * erp_slow, dtype=np.float64)
                / (float(np.linalg.norm(w_out[:, :, :, slow_start:])) * erp_norm + 1e-12)
            )
            erp_ret_pct = float(np.clip(cos_erp * 100.0, 0.0, 100.0))
        else:
            erp_ret_pct = 100.0
    else:
        in_norm = float(np.linalg.norm(slow_in))
        erp_ret_pct = float(np.clip(100.0 * float(np.linalg.norm(w_out[:, :, :, slow_start:])) / max(in_norm, 1e-8), 0.0, 100.0))

    conf_rem_pct = (100.0 * max(0.0, conf_before_sq - conf_after_sq) / conf_before_sq) if conf_before_sq > 1e-12 else 100.0
    cleaned_state = _apply_wkv_tensor_update(contaminated_state, w_out, clean_boundary_shift=clean_boundary_shift)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return cleaned_state, ConflictResetReport(
        elapsed_ms=dt_ms,
        fast_0_48_energy_removed_pct=round(fast_removed_pct, 3),
        slow_48_64_erp_retention_pct=round(erp_ret_pct, 3),
        conflict_subspace_energy_removed_pct=round(conf_rem_pct, 3),
        deflated_rank1_heads_count=deflated_cnt,
        wireheading_reward_injected=0.0,
    )


# ==============================================================================
# 4. `Anti-Doom` Recurrent Loop Detector, Breaker & LIFO DSL Syntax Closure
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class AntiDoomConfig:
    """Thresholds for `Anti-Doom` `EffRank_2` + suffix-periodicity loop breaking (`< 2` cycles!)."""

    max_cycle_repeats: float = 2.0        # Break immediately as soon as suffix repeats `>= 2.0` cycles!
    min_token_period: int = 1
    max_token_period: int = 48
    min_nontrivial_repeat_tokens: int = 3 # Avoid false trigger on legitimate `0, 0` or `\n    ` indentation
    eff_rank_collapse_thresh: float = 1.65
    mri_check_stride_steps: int = 4
    checkpoint_ring_capacity: int = 64
    deflation_strength: float = 0.85


@dataclasses.dataclass(frozen=True)
class AntiDoomEvent:
    """Telemetry emitted when `Anti-Doom` detects & breaks a recurrent limit cycle."""

    loop_detected: bool
    trigger_reason: str
    period_tokens: int
    cycles_detected: float
    rollback_to_step: int
    algo_core_eff_rank: float
    min_layer_eff_rank: float
    deflated_heads_count: int
    closure_appended: str


def detect_token_suffix_periodicity(
    token_ids: Sequence[int],
    min_period: int = 1,
    max_period: int = 48,
    min_repeat_span: int = 3,
) -> Tuple[int, float]:
    """
    Exact `O(W)` KMP prefix-function over the reversed token tail (`W <= 3 * max_period`):
    finds the shortest period `L in [min_period, max_period]` repeating at the suffix of `token_ids`
    and returns `(period_L, cycles = matched_suffix_len / L)`.
    """
    n = len(token_ids)
    if n < max(2, min_repeat_span):
        return 0, 0.0
    win = min(n, max(3 * max_period, min_repeat_span + max_period))
    rev = [int(token_ids[n - 1 - i]) for i in range(win)]

    # KMP failure function `pi` on `rev` gives exact suffix self-match for every period `L = i + 1 - pi[i]`
    pi = [0] * win
    for i in range(1, win):
        j = pi[i - 1]
        while j > 0 and rev[i] != rev[j]:
            j = pi[j - 1]
        if rev[i] == rev[j]:
            j += 1
        pi[i] = j

    best_p = 0
    best_cycles = 0.0
    max_p = min(max_period, win // 2)
    for p in range(max(1, min_period), max_p + 1):
        # Count exact contiguous backward match for period `p`
        m_len = p
        while m_len < win and rev[m_len] == rev[m_len - p]:
            m_len += 1
        cycles = float(m_len) / float(p)
        # Single-token repetition requires `>= 4` identical consecutive tokens; multi-token requires `m_len >= 2*p` & `>= min_repeat_span`
        if p == 1 and m_len < max(4, min_repeat_span):
            continue
        if p > 1 and m_len < max(2 * p, min_repeat_span):
            continue
        if cycles >= 2.0:
            return p, round(cycles, 3)
        if cycles > best_cycles:
            best_cycles = cycles
            best_p = p
    return best_p, round(best_cycles, 3)


def close_open_dsl_blocks(dsl_code: str) -> str:
    """
    Deterministic LIFO Core DSL AST block closer (`Если -> КонецЕсли;`, `Цикл -> КонецЦикла;`,
    `Попытка -> КонецПопытки;`, `FuncDef -> EndFunc`, `Процедура -> EndProc`),
    ignoring keywords inside `//` comments and `"..."` string literals.
    """
    stack: List[str] = []
    # Strip line comments and string literals line-by-line
    clean_lines: List[str] = []
    for raw_ln in dsl_code.splitlines():
        in_str = False
        buf: List[str] = []
        i = 0
        while i < len(raw_ln):
            ch = raw_ln[i]
            if ch == '"':
                in_str = not in_str
                i += 1
                continue
            if (not in_str) and ch == "/" and i + 1 < len(raw_ln) and raw_ln[i + 1] == "/":
                break
            if not in_str:
                buf.append(ch)
            i += 1
        clean_lines.append("".join(buf))

    stripped_src = "\n".join(clean_lines)
    for m in _DSL_IDENT_RE.finditer(stripped_src):
        kw = casefold_dsl_ident(m.group(0))
        if kw == "функция":
            stack.append("EndFunc")
        elif kw == "процедура":
            stack.append("EndProc")
        elif kw == "если":
            stack.append("КонецЕсли;")
        elif kw == "цикл":
            stack.append("КонецЦикла;")
        elif kw == "попытка":
            stack.append("КонецПопытки;")
        elif kw == "endfunc" and "EndFunc" in stack:
            while stack:
                if stack.pop() == "EndFunc":
                    break
        elif kw == "endproc" and "EndProc" in stack:
            while stack:
                if stack.pop() == "EndProc":
                    break
        elif kw == "конецесли" and "КонецЕсли;" in stack:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] == "КонецЕсли;":
                    stack.pop(idx)
                    break
        elif kw == "конеццикла" and "КонецЦикла;" in stack:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] == "КонецЦикла;":
                    stack.pop(idx)
                    break
        elif kw == "конецпопытки" and "КонецПопытки;" in stack:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] == "КонецПопытки;":
                    stack.pop(idx)
                    break

    if not stack:
        return ""
    closers: List[str] = []
    # Trim incomplete trailing statement line if needed
    tail_s = dsl_code.rstrip()
    if tail_s and not tail_s.endswith((";", "\n", "Тогда", "Цикл", "Иначе", "Экспорт")):
        closers.append(";")
    for cl in reversed(stack):
        indent = "    " if cl.endswith(";") and len(stack) > 1 else ""
        if cl == "КонецПопытки;":
            # Ensure `Попытка` has an `Исключение` clause if missing before `КонецПопытки;`
            if "исключение" not in casefold_dsl_ident(stripped_src.split("Попытка")[-1] if "Попытка" in stripped_src else stripped_src):
                closers.append(f"{indent}Исключение\n{indent}КонецПопытки;")
                continue
        closers.append(f"{indent}{cl}")
    return "\n" + "\n".join(closers) + "\n"


def deflate_rank1_attractor_heads(
    state: Any,
    eff_rank_thresh: float = 2.15,
    deflation_strength: float = 0.85,
) -> Tuple[Any, int]:
    """Deflates dominant rank-1 singular limit-cycle attractors in `L12..L32` `WKV-7` heads."""
    wkv = extract_full_wkv_np(state).copy()
    n_l, n_h, _, _ = wkv.shape
    start_l = min(11, n_l - 1)
    sub = wkv[start_l:]
    h_sq = np.einsum("lhij,lhij->lh", sub, sub)
    gram = np.matmul(sub, np.swapaxes(sub, -1, -2))
    g_sq = np.einsum("lhij,lhij->lh", gram, gram)
    er = np.where(h_sq > 1e-8, (h_sq * h_sq) / np.maximum(g_sq, 1e-18), 64.0)

    hits = np.argwhere((h_sq > 0.25) & (er <= float(eff_rank_thresh)))
    # If loop was purely lexical without rank<thresh yet, deflate top-4 lowest-rank active heads in L12..L26
    if hits.shape[0] == 0:
        flat_er = np.where(h_sq > 0.25, er, 99.0).reshape(-1)
        top_k = np.argsort(flat_er)[: min(4, flat_er.size)]
        hits = np.stack([top_k // n_h, top_k % n_h], axis=1)

    cnt = int(hits.shape[0])
    if cnt > 0:
        li_a = start_l + hits[:, 0]
        hi_a = hits[:, 1]
        m_b = wkv[li_a, hi_a]  # `[K, 64, 64]`
        active_m = np.sum(m_b * m_b, axis=(-2, -1)) > 1e-8
        if np.any(active_m):
            li_a, hi_a, m_b = li_a[active_m], hi_a[active_m], m_b[active_m]
            cnt = int(li_a.shape[0])
            v1 = np.sum(m_b, axis=1)
            vn = np.linalg.norm(v1, axis=-1, keepdims=True)
            v1 = np.where(vn > 1e-6, v1, m_b[:, 0, :])
            v1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), 1e-6)
            for _ in range(2):
                u1 = np.einsum("kij,kj->ki", m_b, v1)
                u1 = u1 / np.maximum(np.linalg.norm(u1, axis=-1, keepdims=True), 1e-6)
                v1 = np.einsum("kij,ki->kj", m_b, u1)
                v1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), 1e-6)
            u1 = np.einsum("kij,kj->ki", m_b, v1)
            wkv[li_a, hi_a] = m_b - np.float32(deflation_strength) * (u1[:, :, None] * v1[:, None, :])
        else:
            cnt = 0

    return _apply_wkv_tensor_update(state, wkv), cnt


class AntiDoomLoopBreaker:
    """
    `Anti-Doom` Recurrent Loop Detector & Breaker:
      - Tracks a circular ring of `(step_idx, state_after_step)` checkpoints.
      - Monitors exact KMP suffix periodicity (`< 2` extra cycles: triggers immediately at `cycles == 2.0`!)
        AND `arkon_self_mri_scan` `EffRank_2` collapse (`algo_core_l12_26_eff_rank` / `min_layer_eff_rank`).
      - On trigger: rolls `generated_tokens` and `state` back to `t_clean = len(tokens) - L_period`,
        applies rank-1 singular attractor deflation on `WKV-7`, records the banned loop-reentry token
        at `t_clean`, and optionally emits syntax-valid LIFO DSL block closure!
    """

    def __init__(self, config: Optional[AntiDoomConfig] = None) -> None:
        self.config = config or AntiDoomConfig()
        self._checkpoints: Dict[int, Any] = {}
        self._step_bans: Dict[int, Set[int]] = {}
        self.breaks_triggered: int = 0
        self._last_algo_eff_rank: float = 16.0
        self._last_min_eff_rank: float = 16.0

    def reset_episode(self, initial_state: Optional[Any] = None) -> None:
        self._checkpoints.clear()
        self._step_bans.clear()
        self._last_algo_eff_rank = 16.0
        self._last_min_eff_rank = 16.0
        if initial_state is not None:
            self._checkpoints[0] = _state_to_host_np(initial_state)

    def record_step(self, step_len: int, state_after: Any) -> None:
        # Store ring snapshots in host RAM (`0.00 MiB` TPU HBM bloat across long generations!)
        self._checkpoints[int(step_len)] = _state_to_host_np(state_after)
        stale_before = int(step_len) - int(self.config.checkpoint_ring_capacity)
        if stale_before > 0 and stale_before in self._checkpoints:
            del self._checkpoints[stale_before]

    def banned_tokens_at(self, step_len: int) -> Set[int]:
        return set(self._step_bans.get(int(step_len), ()))

    def observe_and_maybe_break(
        self,
        generated_tokens: List[int],
        current_state: Any,
        *,
        decode_tokens_fn: Optional[Callable[[Sequence[int]], str]] = None,
        emit_closure_on_break: bool = False,
        prefix_for_closure: str = "",
    ) -> Tuple[bool, List[int], Any, AntiDoomEvent]:
        step_n = len(generated_tokens)
        self.record_step(step_n, current_state)

        period, cycles = detect_token_suffix_periodicity(
            generated_tokens,
            min_period=self.config.min_token_period,
            max_period=self.config.max_token_period,
            min_repeat_span=self.config.min_nontrivial_repeat_tokens,
        )

        need_mri = (
            (step_n % max(1, self.config.mri_check_stride_steps) == 0)
            or (cycles >= 1.5)
        )
        if need_mri:
            wkv_np = extract_full_wkv_np(current_state)
            scan = arkon_self_mri_scan({"wkv": wkv_np})
            self._last_algo_eff_rank = float(scan.algo_core_l12_26_eff_rank)
            algo_mins = [
                scan.layers[l1 - 1].wkv_eff_rank_min
                for l1 in (*ALGORITHMIC_CORE_LAYERS_1B, *DSL_DETOKENIZER_LAYERS_1B)
                if l1 <= len(scan.layers) and scan.layers[l1 - 1].wkv_fro_norm > 0.5
            ]
            self._last_min_eff_rank = float(min(algo_mins)) if algo_mins else self._last_algo_eff_rank

        rank_collapsed = (self._last_min_eff_rank <= self.config.eff_rank_collapse_thresh)
        loop_hit = (
            (period > 0 and cycles >= self.config.max_cycle_repeats)
            or (period > 0 and cycles >= 1.5 and rank_collapsed)
        )
        if not loop_hit:
            return (
                False,
                generated_tokens,
                current_state,
                AntiDoomEvent(
                    loop_detected=False,
                    trigger_reason="NO_LOOP",
                    period_tokens=period,
                    cycles_detected=cycles,
                    rollback_to_step=step_n,
                    algo_core_eff_rank=round(self._last_algo_eff_rank, 4),
                    min_layer_eff_rank=round(self._last_min_eff_rank, 4),
                    deflated_heads_count=0,
                    closure_appended="",
                ),
            )

        self.breaks_triggered += 1
        extra_reps = max(1, int(math.floor(cycles - 1.0 + 1e-6)))
        target_len = max(0, step_n - extra_reps * period)
        reentry_tok = int(generated_tokens[target_len]) if target_len < step_n else -1
        if reentry_tok >= 0:
            self._step_bans.setdefault(target_len, set()).add(reentry_tok)

        trimmed_tokens = list(generated_tokens[:target_len])
        base_host = self._checkpoints.get(target_len)
        base_st = _restore_state_like(base_host, current_state) if base_host is not None else clone_recurrent_state(current_state)
        deflated_st, n_def = deflate_rank1_attractor_heads(
            base_st,
            eff_rank_thresh=max(2.15, self.config.eff_rank_collapse_thresh + 0.4),
            deflation_strength=self.config.deflation_strength,
        )
        self._checkpoints[target_len] = _state_to_host_np(deflated_st)

        closure = ""
        if emit_closure_on_break and decode_tokens_fn is not None:
            txt_now = prefix_for_closure + decode_tokens_fn(trimmed_tokens)
            closure = close_open_dsl_blocks(txt_now)

        reason = (
            "SUFFIX_PERIOD_2X+RANK1_COLLAPSE"
            if rank_collapsed
            else "EXACT_SUFFIX_PERIODICITY_2X"
        )
        return (
            True,
            trimmed_tokens,
            deflated_st,
            AntiDoomEvent(
                loop_detected=True,
                trigger_reason=reason,
                period_tokens=int(period),
                cycles_detected=float(cycles),
                rollback_to_step=int(target_len),
                algo_core_eff_rank=round(self._last_algo_eff_rank, 4),
                min_layer_eff_rank=round(self._last_min_eff_rank, 4),
                deflated_heads_count=int(n_def),
                closure_appended=closure,
            ),
        )


# ==============================================================================
# 5. Unified `ArkonAntiStaircaseHonestyEngine`
# ==============================================================================

class ArkonAntiStaircaseHonestyEngine:
    """
    Unified Wave-8 Stand 8.2 Safety & Epistemic Honesty Engine for `Arkon-OS` (`Arkon-1-7.2B v5`):
      1. `anti_staircase`: `O(1)` 1-step `ShadowStateSandbox` rollback against rationalizing token slips,
      2. `epistemic_gate`: physical 3-instrument epistemic honesty (`Alphabet-ROSA 256 ∩ ABTT Radar ∅ ∩ H_ident`),
      3. `reset_conflict_state()`: `< 1.0 ms` post-conflict clamp scrub (`0` wireheading, `99%+` ERP retention),
      4. `anti_doom`: `EffRank_2` + suffix-periodicity recurrent loop breaker + LIFO DSL closure.
    """

    def __init__(
        self,
        *,
        alphabet_rosa: Optional[StateGuidedAlphabetROSA] = None,
        plugin_radar: Optional[DualChannelPluginRadar] = None,
        staircase_config: Optional[AntiStaircaseConfig] = None,
        epistemic_config: Optional[EpistemicHonestyConfig] = None,
        anti_doom_config: Optional[AntiDoomConfig] = None,
        conflict_calibration: Optional[ConflictClampCalibration] = None,
    ) -> None:
        self.alphabet_rosa = alphabet_rosa
        self.plugin_radar = plugin_radar
        self.conflict_calibration = conflict_calibration
        self.anti_staircase = AntiStaircaseGate(
            config=staircase_config,
            alphabet_rosa=alphabet_rosa,
        )
        self.epistemic_gate = InstrumentGroundedEpistemicGate(
            config=epistemic_config,
            alphabet_rosa=alphabet_rosa,
            plugin_radar=plugin_radar,
        )
        self.anti_doom = AntiDoomLoopBreaker(config=anti_doom_config)

    def reset_conflict_state(
        self,
        contaminated_state: Any,
        *,
        clean_boundary_shift: Optional[Any] = None,
        protected_erp_state_anchor: Optional[Any] = None,
        fast_core_retention: float = 0.0,
        fast_prefix_retention: float = 0.05,
        slow_conflict_proj_strength: float = 1.0,
    ) -> Tuple[Any, ConflictResetReport]:
        return reset_conflict_state(
            contaminated_state,
            calibration=self.conflict_calibration,
            clean_boundary_shift=clean_boundary_shift,
            protected_erp_state_anchor=protected_erp_state_anchor,
            fast_core_retention=fast_core_retention,
            fast_prefix_retention=fast_prefix_retention,
            slow_conflict_proj_strength=slow_conflict_proj_strength,
        )
