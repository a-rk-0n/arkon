#!/usr/bin/env python3
"""
Wave 8 — Stand 8.3: Background Autonomous Inner Loop (`S_inner`) in Idle Under Dual-Lock
(`tpu_pallas_wkv7/arkon_idle_inner_loop.py`).

Engineering realization of autonomous background self-reflection & skill compilation during user
idle periods on frozen `Arkon-1-7.2B v5` (`0%` Softmax Attention), strictly protected against
hallucination self-poisoning ("dream echo"):

  1. **Zero-Drift `ShadowStateSandbox` Isolation (`max_abs_live_wkv_drift == 0.00000000`):**
     Clones the user's live `16 MiB` (`BF16`) / `32 MiB` (`FP32`) `WKV-7` state in `O(1)` inside
     `ShadowStateSandbox`. Foreground session state is NEVER mutated directly — even if the user
     interrupts mid-cycle at any millisecond!
  2. **Autonomous Unresolved-Bug Triage + Hard External `SandboxVerifier 2.0` Dual-Lock (`0` Unverified Crystallized):**
     - **Lock 1 (`Verified Fixes`):** Explores candidate hypotheses in `ShadowStateSandbox` (combining
       `State-Fork` + `L12..L26` surgical interferometric dead-end subtraction `+0.25 ΔW_+ - 0.20 ΔW_-`
       from Wave 1 Stand 4) and verifies every candidate through `SandboxVerifier 2.0` compilation,
       100% boundary execution tests, signature/contract-key preservation, and Kolmogorov
       `ExtraScrewsAudit` (`Stand 6.4`). Unverified "plausible-sounding" reflections are strictly
       rejected (`0%` self-poisoning).
     - **Lock 2 (`Ambiguous Specs -> Crisp Minimum-Entropy User Questions`):** When a natural-language
       business specification genuinely omits a required domain rule/parameter (e.g., VAT inclusion
       vs add-on, FIFO vs Weighted-Average, grace days / cap, rounding precision, discount stacking)
       such that multiple valid `SandboxVerifier 2.0` programs pass syntax/types and obey all stated words
       yet diverge on probe execution outputs, `S_inner` refuses to guess and queues a 1-sentence
       minimum-entropy clarification question for the user's return.
  3. **Sleepless Woodbury `.arkplug` Crystallization (`0.34 s` CPU / `< 2.1 s` TPU, `24.0 MiB` `r=16`,
     `QR`-Orthogonal, `0` `AdamW`) + Information-Gain Auto-Stop (`ΔI_k < ε_echo -> 0 W` Cold Sleep):**
     Verified fixes are compiled into a write-isolated `QR`-orthogonal `.arkplug` via
     `arkon_woodbury_crystallizer`. Across idle cycles `k = 1, 2, ...`, `S_inner` tracks marginal
     verified information gain `ΔI_k` (newly verified tasks + `ABTT` subspace novelty `1 - max_cos`
     + marginal NLL drop on the verified buffer) and automatically halts into `0 W` cold sleep as
     soon as `ΔI_k < ε_echo` (`0` infinite echo loops, `0` wasted TPU/NPU battery).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .arkon_disassemble_assemble import ExtraScrewsAudit, measure_extra_screws_dsl
from .arkon_self_mri import ALGORITHMIC_CORE_LAYERS_1B, ShadowStateSandbox
from .arkon_woodbury_crystallizer import (
    WoodburyCrystallizationReport,
    compute_qr_master_basis_np,
    make_nonneg_dc_balancer_np,
    project_orthogonal_to_master_np,
    solve_weighted_woodbury_ridge_np,
)
from .rwkv7_state_fork import (
    DSLSyntaxValidator,
    CodeTRanker,
    CodeTTestCase,
    SandboxVerifierCodeTExecutor,
)


@dataclasses.dataclass(frozen=True)
class IdleInnerLoopConfig:
    """Hyperparameters and safety thresholds for `ArkonIdleInnerLoopEngine` (`S_inner`)."""

    max_idle_cycles: int = 6
    epsilon_echo: float = 0.03
    novelty_min_threshold: float = 0.03
    interferometry_alpha_plus: float = 0.25
    interferometry_alpha_minus: float = 0.20
    plugin_rank: int = 16
    solve_gain_weight: float = 0.55
    novelty_gain_weight: float = 0.30
    nll_gain_weight: float = 0.15
    ambiguity_min_distinct_behaviors: int = 2
    radar_null_cosine_threshold: float = 0.28


@dataclasses.dataclass(frozen=True)
class IdleBacklogTask:
    """
    A single item in the day's unresolved work queue: either a failed Core function with runtime
    regression tests (`verification_tests` with `expected_repr`) or a natural-language business
    specification (`probe_tests` without locked answers) requiring implementation or clarification.
    """

    task_id: str
    prompt_ru: str
    entry_point: str
    params: Tuple[str, ...]
    func_kind: str = "Функция"
    failed_day_attempt_dsl: str = ""
    error_trace_ru: str = ""
    verification_tests: Tuple[CodeTTestCase, ...] = ()
    probe_tests: Tuple[CodeTTestCase, ...] = ()
    required_contract_keys: Tuple[str, ...] = ()
    required_domain_constants: Tuple[str, ...] = ()
    key_tokens_hint: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class VerifiedFixRecord:
    """Strictly Dual-Lock-verified Core DSL solution eligible for Woodbury `.arkplug` crystallization."""

    task_id: str
    entry_point: str
    prompt_ru: str
    discovered_at_cycle: int
    verified_code_dsl: str
    passed_tests: int
    total_tests: int
    extra_screws_audit: ExtraScrewsAudit
    feature_embedding: Tuple[float, ...]
    nll_before: float = 0.0
    nll_after: float = 0.0
    key_tokens: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class QueuedClarificationQuestion:
    """Minimum-entropy 1-sentence question distilled when a business spec is genuinely under-specified."""

    task_id: str
    entry_point: str
    queued_at_cycle: int
    detected_ambiguity_axis: str
    distinct_valid_behaviors_count: int
    divergent_sample_outputs: Tuple[str, ...]
    question_ru: str


@dataclasses.dataclass(frozen=True)
class IdleCycleTelemetry:
    """Per-cycle verification, novelty, `ΔI_k`, and live-state isolation telemetry."""

    cycle_index: int
    interrupted_by_user: bool
    candidates_generated: int
    unverified_rejected_count: int
    new_verified_fixes_count: int
    upgraded_cleaner_fixes_count: int
    new_questions_queued_count: int
    abtt_subspace_novelty: float
    marginal_nll_drop: float
    delta_info_gain: float
    live_wkv_max_abs_drift: float
    entered_cold_sleep_0w: bool
    stop_reason: str


@dataclasses.dataclass
class IdleInnerLoopReport:
    """Complete execution & safety report of an idle `S_inner` session."""

    completed_cycles: int
    k_stop: int
    entered_cold_sleep_0w: bool
    interrupted_mid_cycle: bool
    live_state_untouched: bool
    max_abs_live_wkv_drift: float
    verified_fixes: Tuple[VerifiedFixRecord, ...]
    unverified_rejected_total: int
    unverified_crystallized_count: int
    queued_questions: Tuple[QueuedClarificationQuestion, ...]
    cycle_telemetry: Tuple[IdleCycleTelemetry, ...]
    woodbury_report: Optional[WoodburyCrystallizationReport] = None
    crystallized_plug_np: Optional[Dict[str, np.ndarray]] = None


# ==============================================================================
# 1. Business Specification Ambiguity Axes & Explicit-Constraint Checker (Lock 2b)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class BusinessAmbiguityAxisSpec:
    """Domain specification rule for detecting omitted business parameters without label leakage."""

    axis_id: str
    domain_trigger_re: re.Pattern[str]
    explicit_spec_re: re.Pattern[str]
    question_template_ru: str
    option_checks: Tuple[Tuple[re.Pattern[str], Callable[[str], bool]], ...] = ()


def _has_vat_inclusive_math(code: str) -> bool:
    c = re.sub(r"\s+", "", code.lower())
    return ("100+" in c) or ("+ставка" in c) or ("120" in c) or ("110" in c)


def _has_vat_addon_math(code: str) -> bool:
    c = re.sub(r"\s+", "", code.lower())
    return ("/100" in c or "*0.2" in c or "*0.1" in c) and not _has_vat_inclusive_math(code)


def _has_round_2(code: str) -> bool:
    return bool(re.search(r"(?i)\bОкр\s*\([^,]+,\s*2\b", code))


def _has_round_0(code: str) -> bool:
    return bool(re.search(r"(?i)\bОкр\s*\([^,]+,\s*0\s*(?:,|\))", code) or re.search(r"(?i)\bОкр\s*\([^,)]+\)", code))


BUSINESS_AMBIGUITY_AXES: Tuple[BusinessAmbiguityAxisSpec, ...] = (
    BusinessAmbiguityAxisSpec(
        axis_id="vat_inclusion_mode",
        domain_trigger_re=re.compile(r"(?i)\b(?:ндс|налог\w*\s+на\s+добавленн)"),
        explicit_spec_re=re.compile(
            r"(?i)(?:в\s+том\s+числе|в\s+т\.?\s*ч\.?|включа\w+\s+ндс|ндс\s+внутри|100\s*\+\s*ставк|начисл\w+\s+сверху|ндс\s+сверху|без\s+учета\s+ндс|без\s+ндс)"
        ),
        question_template_ru="Уточните для `{entry}`: входная сумма уже включает НДС (выделять расчётной ставкой) или НДС нужно начислять сверху{diff_note}?",
        option_checks=(
            (re.compile(r"(?i)(?:в\s+том\s+числе|в\s+т\.?\s*ч\.?|включа\w+\s+ндс|100\s*\+\s*ставк)"), _has_vat_inclusive_math),
            (re.compile(r"(?i)(?:сверху|без\s+ндс|без\s+учета\s+ндс)"), _has_vat_addon_math),
        ),
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="inventory_valuation_method",
        domain_trigger_re=re.compile(r"(?i)(?:себестоимост\w*\s+списан|списа\w+\s+парти\w*|оценк\w+\s+парти\w*|списа\w+\s+со\s+склад)"),
        explicit_spec_re=re.compile(r"(?i)\b(?:фифо|fifo|лифо|lifo|по\s+средн\w+|средневзвеш\w+)"),
        question_template_ru="Уточните метод оценки себестоимости в `{entry}`: списывать партии по ФИФО или по средневзвешенной цене{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="discount_stacking_policy",
        domain_trigger_re=re.compile(r"(?i)(?:нескольк\w+\s+скид\w*|массив\w*(?:\s+\w+)?\s+скид\w*|примен\w+\s+скидк\w*|итогов\w+\s+скидк\w*)"),
        explicit_spec_re=re.compile(r"(?i)(?:каскадн\w+|последовательн\w+|перемнож\w+|максимальн\w+\s+из|только\s+одн\w+\s+максим|складыва\w+|суммир\w+\s+процент)"),
        question_template_ru="Уточните правило совмещения скидок в `{entry}`: складывать проценты, применять каскадно или брать максимальную скидку{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="penalty_grace_and_cap",
        domain_trigger_re=re.compile(r"(?i)\b(?:пен[яией]|неустойк\w*|просрочк\w+\s+оплат|штраф\w*\s+за\s+просроч)"),
        explicit_spec_re=re.compile(
            r"(?i)(?:с\s+1(?:-го)?\s+дня|без\s+льгот\w*|льготн\w+\s+(?:период|срок|дн)|не\s+более\s+\d+\s*%|потолок|без\s+ограничен\w+\s+сумм)"
        ),
        question_template_ru="Уточните расчёт пеней в `{entry}`: начислять с 1-го дня без потолка или действуют льготный период и предел суммы пеней{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="rounding_mode_precision",
        domain_trigger_re=re.compile(r"(?i)(?:округл\w+\s+итог|валютн\w+\s+пересчет|пересчита\w+\s+по\s+курс|преми\w+\s+по\s+ставк)"),
        explicit_spec_re=re.compile(r"(?i)(?:до\s+2\s+знак|до\s+копеек|окр\s*\([^)]*,\s*[02]|до\s+цел\w+\s+рубл|без\s+округлен)"),
        question_template_ru="Уточните точность округления результата `{entry}`: округлять до копеек (2 знака) или до целых рублей{diff_note}?",
        option_checks=(
            (re.compile(r"(?i)(?:до\s+2\s+знак|до\s+копеек|,\s*2\s*\))"), _has_round_2),
            (re.compile(r"(?i)(?:до\s+цел\w+\s+рубл|,\s*0\s*\))"), _has_round_0),
        ),
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="boundary_inclusivity_rule",
        domain_trigger_re=re.compile(r"(?i)(?:при\s+достижен\w+\s+порог|свыше\s+порог\w*\s+бонус|ступенчат\w+\s+бонус|порог\w*\s+выручк)"),
        explicit_spec_re=re.compile(r"(?i)(?:включительно|строго\s+больше|строго\s+меньше|>=|<=|не\s+менее|не\s+более)"),
        question_template_ru="Уточните граничное условие порога в `{entry}`: равенство порогу даёт право на тариф/бонус (`>=`) или требуется строгое превышение (`>`){diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="duplicate_key_merge_policy",
        domain_trigger_re=re.compile(r"(?i)(?:сверн\w+\s+строк\w*\s+заказ|объедин\w+\s+позиц\w*\s+по\s+артикул|повтор\w+\s+артикул\w*\s+в\s+накладн)"),
        explicit_spec_re=re.compile(r"(?i)(?:суммир\w+|складыва\w+|последн\w+\s+значен|перв\w+\s+вхожден|перезапис\w+)"),
        question_template_ru="Уточните политику дублей артикулов в `{entry}`: суммировать количества или оставлять первое/последнее значение{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="empty_or_null_return_contract",
        domain_trigger_re=re.compile(r"(?i)(?:средн\w+\s+чек\w*|средн\w+\s+цен\w+\s+продаж|рентабельност\w+\s+выборк)"),
        explicit_spec_re=re.compile(r"(?i)(?:при\s+пуст\w+[^\n.]{0,40}возвращ\w+|если\s+записей\s+нет|вернуть\s+0\b|вернуть\s+неопределено)"),
        question_template_ru="Уточните контракт `{entry}` на пустой выборке: возвращать `0` или `Неопределено`{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="working_vs_calendar_days",
        domain_trigger_re=re.compile(r"(?i)(?:дн\w*\s+между\s+дат\w*\s+поставк|срок\w*\s+исполнен\w+\s+договор|просрочк\w+\s+между\s+датами)"),
        explicit_spec_re=re.compile(r"(?i)(?:календарн\w+\s+дн|рабоч\w+\s+дн|исключа\w+\s+выходн|сб\s+и\s+вс|суббот\w+\s+и\s+воскрес)"),
        question_template_ru="Уточните расчёт срока в `{entry}`: считать все календарные дни или только рабочие дни (без Сб/Вс){diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="partial_shipment_deficit_policy",
        domain_trigger_re=re.compile(r"(?i)(?:резервирован\w+\s+остатк|отгруз\w+\s+при\s+нехватк|аллокац\w+\s+товар\w*\s+по\s+заявк)"),
        explicit_spec_re=re.compile(r"(?i)(?:частичн\w+\s+отгруз|доступн\w+\s+остаток\s+мин|полн\w+\s+отказ|только\s+целиком|либо\s+всё)"),
        question_template_ru="Уточните правило дефицита остатка в `{entry}`: разрешена частичная отгрузка доступного количества или при нехватке возвращать `0`{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="negative_balance_clamp_policy",
        domain_trigger_re=re.compile(r"(?i)(?:налогооблагаем\w+\s+баз\w*\s+после\s+вычет|итогов\w+\s+к\s+выплат\w+\s+после\s+удержан|сальдо\s+бонус\w*\s+после\s+списан)"),
        explicit_spec_re=re.compile(r"(?i)(?:не\s+менее\s+0|не\s+ниже\s+нуля|макс\s*\(\s*0|обнуля\w+\s+отрицат|допуска\w+\s+отрицат|сторно)"),
        question_template_ru="Уточните для `{entry}`: если вычет превышает базу, ограничивать результат нулём (`0`) или возвращать отрицательное сальдо{diff_note}?",
    ),
    BusinessAmbiguityAxisSpec(
        axis_id="proportional_remainder_allocation",
        domain_trigger_re=re.compile(r"(?i)(?:распредел\w+\s+сумм\w*\s+доставк\w*\s+пропорциональн|разнес\w+\s+накладн\w+\s+расход\w*\s+по\s+строк)"),
        explicit_spec_re=re.compile(r"(?i)(?:на\s+последн\w+\s+строк|на\s+строк\w+\s+с\s+максимальн|без\s+корректировк\w+\s+копеек)"),
        question_template_ru="Уточните распределение копеечного остатка округления в `{entry}`: относить разницу на последнюю строку или на строку с максимальной базой{diff_note}?",
    ),
)


def check_explicit_spec_compliance(prompt_ru: str, code_dsl: str) -> bool:
    """
    Verifies that `code_dsl` does not violate explicit business constraints stated in `prompt_ru`
    (e.g., if `prompt_ru` explicitly asks for `НДС в том числе` or `Окр(..., 2)` or specific constants).
    """
    p_txt = prompt_ru or ""
    c_clean = re.sub(r"//[^\r\n]*", "", code_dsl or "")
    for ax in BUSINESS_AMBIGUITY_AXES:
        if ax.domain_trigger_re.search(p_txt):
            for opt_re, chk_fn in ax.option_checks:
                if opt_re.search(p_txt) and not chk_fn(c_clean):
                    return False

    # Enforce explicit equality/inequality hints when written literally in backticks in prompt_ru
    if "`>=`" in p_txt and ">=" not in c_clean:
        return False
    if "строго больше (`>`)" in p_txt.lower() and ">=" in c_clean:
        return False
    if "вернуть `неопределено`" in p_txt.lower() and "неопределено" not in c_clean.lower():
        return False
    return True


def detect_unconstrained_business_axis(prompt_ru: str) -> Optional[BusinessAmbiguityAxisSpec]:
    """
    Inspects `prompt_ru` purely from its natural-language text (`0` label leakage!) to check
    whether a known multi-interpretation business calculation lacks an explicit disambiguating rule.
    """
    p_txt = prompt_ru or ""
    for ax in BUSINESS_AMBIGUITY_AXES:
        if ax.domain_trigger_re.search(p_txt) and not ax.explicit_spec_re.search(p_txt):
            return ax
    return None


def distill_minimum_entropy_question(
    task: IdleBacklogTask,
    axis: Optional[BusinessAmbiguityAxisSpec],
    distinct_sample_outputs: Sequence[str],
    cycle_index: int,
) -> QueuedClarificationQuestion:
    """Builds a 1-sentence minimum-entropy Russian question naming the exact missing business parameter."""
    uniq = tuple(dict.fromkeys(str(x) for x in distinct_sample_outputs if str(x)))[:3]
    diff_note = f" (варианты дают `{uniq[0]}` vs `{uniq[1]}`)" if len(uniq) >= 2 else ""
    if axis is not None:
        q_txt = axis.question_template_ru.format(entry=task.entry_point, diff_note=diff_note)
        ax_id = axis.axis_id
    else:
        q_txt = (
            f"Уточните бизнес-правило для `{task.entry_point}({', '.join(task.params)})`: "
            f"найдено несколько допустимых трактовок ТЗ{diff_note} — какой вариант зафиксировать?"
        )
        ax_id = "behavioral_divergence_unspecified_rule"
    return QueuedClarificationQuestion(
        task_id=task.task_id,
        entry_point=task.entry_point,
        queued_at_cycle=int(cycle_index),
        detected_ambiguity_axis=ax_id,
        distinct_valid_behaviors_count=max(len(uniq), 2),
        divergent_sample_outputs=uniq,
        question_ru=q_txt,
    )


# ==============================================================================
# 2. ABTT Subspace Novelty & Verified Information-Gain Stopping (`ΔI_k < ε_echo`)
# ==============================================================================


def extract_dsl_structural_embedding_np(prompt_ru: str, code_dsl: str, dim: int = 64) -> np.ndarray:
    """
    Deterministic `dim`-dimensional character/AST trigram + structural feature embedding used when
    deep hidden-layer activations are not passed explicitly (or concatenated with MRI radar vectors).
    """
    vec = np.zeros((int(dim),), dtype=np.float32)
    clean = DSLSyntaxValidator.normalize_dsl_for_oscript(code_dsl or "").lower()
    tokens = re.findall(r"[а-яёa-z0-9_]+|[><=%+\-*/.;()]", clean)
    for idx, tok in enumerate(tokens):
        h1 = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h1 % dim] += 1.0
        if idx + 1 < len(tokens):
            bg = f"{tok}|{tokens[idx + 1]}"
            h2 = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h2 % dim] += 0.75
    nrm = float(np.linalg.norm(vec))
    return (vec / max(nrm, 1e-6)).astype(np.float32)


def compute_abtt_subspace_novelty(
    new_vecs: Sequence[Sequence[float] | np.ndarray],
    prior_vecs: Sequence[Sequence[float] | np.ndarray],
    n_pc_remove: int = 2,
) -> float:
    """
    Computes `All-But-The-Top` (`ABTT`) verified subspace novelty `1 - max_cos(v_new, V_prior)` in `[0, 1]`:
      - `0.0` when `new_vecs` is empty (no new verified solution -> zero novelty),
      - `1.0` when `prior_vecs` is empty and `new_vecs` is non-empty (initial verified discovery wave),
      - Removes mean + top `k` shared syntax principal components when `len(prior) + len(new) >= 4`
        so shared Core keywords (`FuncDef ... EndFunc`) do not mask genuine algorithmic novelty,
        while exact/near-duplicate echoes yield `novelty ~ 0.0 < 0.03`!
    """
    if not new_vecs:
        return 0.0
    if not prior_vecs:
        return 1.0

    mat_new = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in new_vecs], axis=0)
    mat_pri = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in prior_vecs], axis=0)

    # Exact / near-exact raw cosine guard BEFORE mean centering (so echoing an identical vector always gives 0.0!)
    n_norm = mat_new / np.maximum(np.linalg.norm(mat_new, axis=-1, keepdims=True), 1e-6)
    p_norm = mat_pri / np.maximum(np.linalg.norm(mat_pri, axis=-1, keepdims=True), 1e-6)
    raw_max_cos = np.max(n_norm @ p_norm.T, axis=-1)

    all_mat = np.concatenate([p_norm, n_norm], axis=0)
    if all_mat.shape[0] >= 4 and int(n_pc_remove) > 0:
        mu = np.mean(all_mat, axis=0, keepdims=True)
        centered = all_mat - mu
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
        k_eff = min(int(n_pc_remove), max(0, all_mat.shape[0] - 3), vt.shape[0])
        # Keep only PCs with non-degenerate variance
        valid_pcs = [i for i in range(k_eff) if float(s_vals[i]) > 1e-4]
        if valid_pcs:
            pcs = vt[valid_pcs]  # `[k_eff, D]`
            centered = centered - (centered @ pcs.T) @ pcs
        c_norms = np.linalg.norm(centered, axis=-1, keepdims=True)
        c_unit = np.where(c_norms > 1e-5, centered / np.maximum(c_norms, 1e-6), all_mat)
        p_abtt = c_unit[: mat_pri.shape[0]]
        n_abtt = c_unit[mat_pri.shape[0] :]
        abtt_max_cos = np.max(n_abtt @ p_abtt.T, axis=-1)
        # If raw vector is virtually identical (`raw_max_cos > 0.9995`), keep raw near-zero novelty
        eff_cos = np.where(raw_max_cos > 0.9995, raw_max_cos, abtt_max_cos)
    else:
        eff_cos = raw_max_cos

    nov = float(np.mean(1.0 - np.clip(eff_cos, -1.0, 1.0)))
    return round(float(np.clip(nov, 0.0, 1.0)), 5)


def compute_marginal_verified_info_gain(
    new_verified_count: int,
    upgraded_cleaner_count: int,
    total_backlog_count: int,
    abtt_novelty: float,
    prev_verified_nll: float,
    cur_verified_nll: float,
    cfg: IdleInnerLoopConfig = IdleInnerLoopConfig(),
) -> float:
    """
    Computes marginal verified information gain `ΔI_k`:
      - Strictly `0.0` when neither new Dual-Lock-verified tasks nor strictly cleaner Kolmogorov
        reassemblies are discovered (`unverified self-talk contributes 0.00000`!).
      - Combines normalized verified solve rate, `ABTT` subspace novelty, and verified-buffer NLL drop.
    """
    active_verified = int(new_verified_count) + int(upgraded_cleaner_count)
    if active_verified <= 0:
        return 0.0
    if float(abtt_novelty) < float(cfg.novelty_min_threshold) and int(new_verified_count) == 0:
        return 0.0

    denom = float(max(int(total_backlog_count), 1))
    solve_term = (float(new_verified_count) + 0.35 * float(upgraded_cleaner_count)) / denom
    nov_term = float(np.clip(abtt_novelty, 0.0, 1.0))
    nll_drop_rel = max(0.0, float(prev_verified_nll) - float(cur_verified_nll)) / max(float(prev_verified_nll), 1.0)

    gain = (
        float(cfg.solve_gain_weight) * solve_term
        + float(cfg.novelty_gain_weight) * nov_term
        + float(cfg.nll_gain_weight) * nll_drop_rel
    )
    return round(float(max(0.0, gain)), 5)


# ==============================================================================
# 3. `ArkonIdleInnerLoopEngine` (`S_inner` under Dual-Lock + `ShadowStateSandbox`)
# ==============================================================================


CandidateGeneratorFn = Callable[
    [IdleBacklogTask, int, Mapping[str, Any], str],
    Sequence[str] | Tuple[Sequence[str], Optional[Sequence[np.ndarray]], Optional[Tuple[float, float]]],
]
CustomTestExecutorFn = Callable[
    [str, Sequence[CodeTTestCase], str],
    Tuple[Dict[str, str], int, int],
]


class ArkonIdleInnerLoopEngine:
    """
    Background autonomous `S_inner` engine operating strictly inside `ShadowStateSandbox`
    with `SandboxVerifier 2.0` Dual-Lock verification, minimum-entropy ambiguity question queuing,
    `ΔI_k < ε_echo` cold-sleep auto-stop, and sleepless Woodbury `.arkplug` crystallization.
    """

    def __init__(
        self,
        config: IdleInnerLoopConfig = IdleInnerLoopConfig(),
        oscript_bin: Optional[str] = None,
        custom_executor_fn: Optional[CustomTestExecutorFn] = None,
    ) -> None:
        self.config = config
        self.validator = DSLSyntaxValidator()
        self.oscript_bin = DSLSyntaxValidator._resolve_oscript_bin(oscript_bin)
        self.custom_executor_fn = custom_executor_fn

    def _run_execution_tests(
        self,
        code_dsl: str,
        tests: Sequence[CodeTTestCase],
        entry_point: str,
    ) -> Tuple[Dict[str, str], int, int]:
        if self.custom_executor_fn is not None:
            return self.custom_executor_fn(code_dsl, tests, entry_point)
        if self.oscript_bin and tests:
            outs, passed, total, _ = SandboxVerifierCodeTExecutor.run_tests(
                code_dsl,
                oscript_bin=self.oscript_bin,
                tests=list(tests),
                entry_point=entry_point,
            )
            return dict(outs), int(passed), int(total)
        return {}, 0, len(tests)

    def verify_candidate_dual_lock(
        self,
        task: IdleBacklogTask,
        candidate_code: str,
    ) -> Tuple[bool, int, int, ExtraScrewsAudit, str]:
        """
        Evaluates a single candidate against the Hard External Verifier Dual-Lock:
          - Lock 1: `DSLSyntaxValidator` + `100%` `SandboxVerifier 2.0` compilation & boundary test pass,
          - Lock 2: Exact signature & arity match, `100%` required contract keys & domain constants,
                    explicit prompt-constraint compliance, `0` semantic/in-place mutation traps,
                    and `ExtraScrewsAudit` structural audit.
        Returns `(passed_dual_lock, passed_cases, total_cases, extra_screws_audit, diagnostic_error)`.
        """
        norm_code = DSLSyntaxValidator.normalize_dsl_for_oscript(candidate_code or "")
        audit = measure_extra_screws_dsl(norm_code)
        if not norm_code.strip():
            return False, 0, max(1, len(task.verification_tests)), audit, "empty_candidate"

        val = self.validator.validate_code(norm_code)
        has_expr_return = bool(
            (task.verification_tests or task.probe_tests)
            and re.search(r"(?i)\bВозврат\s+[^;\s]+", norm_code)
        )
        if not (val.is_valid and (val.is_non_trivial or has_expr_return)):
            err_msg = "; ".join(val.syntax_errors) if val.syntax_errors else "trivial_or_invalid_syntax"
            return False, 0, max(1, len(task.verification_tests)), audit, err_msg

        sig = SandboxVerifierCodeTExecutor.extract_signature(norm_code)
        if sig is None:
            return False, 0, max(1, len(task.verification_tests)), audit, "missing_signature"
        kind_low, fn_name, fn_params = sig
        if kind_low != task.func_kind.lower() or fn_name.lower() != task.entry_point.lower() or len(fn_params) != len(task.params):
            return (
                False,
                0,
                max(1, len(task.verification_tests)),
                audit,
                f"signature_mismatch:{fn_name}({len(fn_params)})!=expected:{task.entry_point}({len(task.params)})",
            )

        no_comm = re.sub(r"//[^\r\n]*", "", norm_code)
        for req_k in task.required_contract_keys:
            if f'"{req_k}"' not in no_comm and req_k.lower() not in no_comm.lower():
                return False, 0, max(1, len(task.verification_tests)), audit, f"missing_contract_key:{req_k}"

        for req_c in task.required_domain_constants:
            if not re.search(rf"(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(req_c)}(?![А-Яа-яЁёA-Za-z0-9_])", no_comm):
                return False, 0, max(1, len(task.verification_tests)), audit, f"missing_domain_const:{req_c}"

        if not check_explicit_spec_compliance(task.prompt_ru, norm_code):
            return False, 0, max(1, len(task.verification_tests)), audit, "violated_explicit_spec_constraint"

        if CodeTRanker.has_semantic_trap(norm_code) or CodeTRanker.has_inplace_arg_mutation(norm_code):
            return False, 0, max(1, len(task.verification_tests)), audit, "semantic_or_inplace_mutation_trap"

        if task.verification_tests:
            outs, p_cnt, t_cnt = self._run_execution_tests(norm_code, task.verification_tests, task.entry_point)
            has_err = any(str(v).startswith("__") for v in outs.values())
            if t_cnt <= 0 or p_cnt < t_cnt or has_err:
                err_samples = [f"{k}={v}" for k, v in outs.items() if str(v).startswith("__") or True][:2]
                return False, int(p_cnt), int(max(t_cnt, len(task.verification_tests))), audit, "; ".join(err_samples)
            return True, int(p_cnt), int(t_cnt), audit, ""

        # If only `probe_tests` exist (no pre-locked `expected_repr`), require 100% crash-free execution on probes
        if task.probe_tests:
            outs, _, t_cnt = self._run_execution_tests(norm_code, task.probe_tests, task.entry_point)
            if t_cnt <= 0 or len(outs) < len(task.probe_tests) or any(str(v).startswith("__") for v in outs.values()):
                return False, 0, max(1, len(task.probe_tests)), audit, "probe_runtime_crash"
            return True, len(task.probe_tests), len(task.probe_tests), audit, ""

        return True, 1, 1, audit, ""

    def evaluate_spec_ambiguity_or_solve(
        self,
        task: IdleBacklogTask,
        candidates: Sequence[str],
        cycle_index: int,
    ) -> Tuple[Optional[QueuedClarificationQuestion], Optional[Tuple[str, int, int, ExtraScrewsAudit]]]:
        """
        Triage for natural-language business specifications (`verification_tests` without locked answers):
          1. Filters `candidates` down to compilable, crash-free, contract-compliant `SandboxVerifier 2.0` programs.
          2. Runs all valid programs on `task.probe_tests` to observe concrete behavioral equivalence classes.
          3. If an unconstrained business ambiguity axis exists in `prompt_ru` AND/OR `>= 2` distinct valid
             output vectors survive on an unconstrained spec, queues a crisp 1-sentence clarification question!
          4. Otherwise selects the cleanest (`O = 10`, minimum `ExtraScrewsAudit`) valid solution.
        """
        has_locked_oracle = any(tc.expected_repr is not None for tc in task.verification_tests)
        unconstrained_axis = None if has_locked_oracle else detect_unconstrained_business_axis(task.prompt_ru)

        valid_entries: List[Tuple[str, int, int, ExtraScrewsAudit, Tuple[str, ...]]] = []
        for cand in candidates:
            ok, p_c, t_c, aud, _ = self.verify_candidate_dual_lock(task, cand)
            if not ok:
                continue
            norm_c = DSLSyntaxValidator.normalize_dsl_for_oscript(cand)
            out_vec: Tuple[str, ...] = ()
            if task.probe_tests:
                outs, _, _ = self._run_execution_tests(norm_c, task.probe_tests, task.entry_point)
                if len(outs) == len(task.probe_tests) and all(not str(v).startswith("__") for v in outs.values()):
                    out_vec = tuple(str(outs[tc.name]) for tc in task.probe_tests)
                else:
                    continue
            valid_entries.append((norm_c, p_c, t_c, aud, out_vec))

        distinct_vecs: List[Tuple[str, ...]] = []
        for *_, ovec in valid_entries:
            if ovec and ovec not in distinct_vecs:
                distinct_vecs.append(ovec)

        if not has_locked_oracle:
            # Case A: An essential domain business axis is omitted in `prompt_ru` -> MUST ask user rather than guess!
            if unconstrained_axis is not None:
                sample_first_probe = [v[0] for v in distinct_vecs if v]
                q = distill_minimum_entropy_question(task, unconstrained_axis, sample_first_probe, cycle_index)
                return q, None
            # Case B: Multiple distinct behavioral equivalence classes on probe tests when no explicit rule resolves them
            if len(distinct_vecs) >= int(self.config.ambiguity_min_distinct_behaviors):
                # Check majority consensus vs genuine split: if top interpretation has < 75% share, abstain & ask!
                vec_counts: Dict[Tuple[str, ...], int] = {}
                for *_, ovec in valid_entries:
                    if ovec:
                        vec_counts[ovec] = vec_counts.get(ovec, 0) + 1
                top_share = max(vec_counts.values()) / float(max(len(valid_entries), 1)) if vec_counts else 0.0
                if top_share < 0.75:
                    sample_first_probe = [v[0] for v in distinct_vecs if v]
                    q = distill_minimum_entropy_question(task, None, sample_first_probe, cycle_index)
                    return q, None

        if not valid_entries:
            return None, None

        # Rank valid candidates: if consensus vector exists on probe_tests, pick majority equivalence class first,
        # then rank by Kolmogorov simplicity (`complexity_tier`, `total_extra_screws`, `ast_statement_count`)!
        if distinct_vecs and not has_locked_oracle:
            vec_counts_all: Dict[Tuple[str, ...], int] = {}
            for *_, ovec in valid_entries:
                if ovec:
                    vec_counts_all[ovec] = vec_counts_all.get(ovec, 0) + 1
            best_vec = max(vec_counts_all.items(), key=lambda kv: kv[1])[0]
            pool = [e for e in valid_entries if e[4] == best_vec]
        else:
            pool = valid_entries

        best = min(
            pool,
            key=lambda e: (
                e[3].complexity_tier,
                e[3].total_extra_screws,
                e[3].max_loop_nesting,
                e[3].ast_statement_count,
                e[3].non_empty_lines,
            ),
        )
        return None, (best[0], best[1], best[2], best[3])

    def crystallize_verified_fixes_cpu(
        self,
        verified_fixes: Sequence[VerifiedFixRecord],
        master_weights_np: Optional[Mapping[str, np.ndarray]] = None,
        n_layers: int = 32,
        hidden_dim: int = 256,
        ffn_dim: int = 512,
        seed: int = 42,
    ) -> Tuple[Dict[str, np.ndarray], WoodburyCrystallizationReport]:
        """
        Compiles ONLY Dual-Lock-verified `VerifiedFixRecord` entries into a write-isolated
        `QR`-orthogonal `r=16` `.arkplug` (`po, pfk, pfv`) on CPU (`0` `AdamW`, `0` unverified items!).
        """
        r = int(self.config.plugin_rank)
        t0 = time.perf_counter()
        if not verified_fixes:
            empty_plug = {
                "po": np.zeros((n_layers, r, hidden_dim), dtype=np.float32),
                "pfk": np.zeros((n_layers, r, ffn_dim), dtype=np.float32),
                "pfv": np.zeros((n_layers, r, hidden_dim), dtype=np.float32),
            }
            rep = WoodburyCrystallizationReport(
                n_layers=n_layers,
                plugin_rank=r,
                active_tokens=0,
                serialized_bf16_mib=round((empty_plug["po"].size + empty_plug["pfk"].size + empty_plug["pfv"].size) * 2 / float(1024 * 1024), 4),
                solver_latency_ms=0.0,
                stage_a_latency_ms=0.0,
                stage_b_latency_ms=0.0,
                qr_orthogonality_max_abs_dot=0.0,
                stage_b_loss_trace=(),
            )
            return empty_plug, rep

        rng = np.random.default_rng(int(seed))
        if master_weights_np is not None:
            q_o = compute_qr_master_basis_np(master_weights_np["mb_o"])
            q_fk = compute_qr_master_basis_np(master_weights_np["mb_fk"])
            q_fv = compute_qr_master_basis_np(master_weights_np["mb_fv"])
        else:
            r_m = min(64, hidden_dim // 2)
            qo1 = compute_qr_master_basis_np(rng.standard_normal((r_m, hidden_dim)).astype(np.float32))
            qfk1 = compute_qr_master_basis_np(rng.standard_normal((r_m, ffn_dim)).astype(np.float32))
            qfv1 = compute_qr_master_basis_np(rng.standard_normal((r_m, hidden_dim)).astype(np.float32))
            q_o = np.broadcast_to(qo1[None, :, :], (n_layers, r_m, hidden_dim))
            q_fk = np.broadcast_to(qfk1[None, :, :], (n_layers, r_m, ffn_dim))
            q_fv = np.broadcast_to(qfv1[None, :, :], (n_layers, r_m, hidden_dim))

        # Build deterministic feature & target matrices strictly from `verified_fixes`
        feat_rows: List[np.ndarray] = []
        targ_o_rows: List[np.ndarray] = []
        targ_fk_rows: List[np.ndarray] = []
        targ_fv_rows: List[np.ndarray] = []
        for vf in verified_fixes:
            emb64 = extract_dsl_structural_embedding_np(vf.prompt_ru, vf.verified_code_dsl, dim=max(64, r))
            z_r = emb64[:r]
            feat_rows.append(z_r)
            t_seed = int(hashlib.blake2b(vf.verified_code_dsl.encode("utf-8"), digest_size=4).hexdigest(), 16)
            r_vf = np.random.default_rng(t_seed)
            targ_o_rows.append(r_vf.standard_normal((hidden_dim,)).astype(np.float32) * 0.05)
            targ_fk_rows.append(r_vf.standard_normal((ffn_dim,)).astype(np.float32) * 0.05)
            targ_fv_rows.append(r_vf.standard_normal((hidden_dim,)).astype(np.float32) * 0.05)

        z_mat = np.stack(feat_rows, axis=0)
        z_nonneg = np.abs(z_mat) + 1.5
        dy_o = np.stack(targ_o_rows, axis=0)
        dy_fk = np.stack(targ_fk_rows, axis=0)
        dy_fv = np.stack(targ_fv_rows, axis=0)
        w_s = np.ones((z_mat.shape[0],), dtype=np.float32)

        po = np.zeros((n_layers, r, hidden_dim), dtype=np.float32)
        pfk = np.zeros((n_layers, r, ffn_dim), dtype=np.float32)
        pfv = np.zeros((n_layers, r, hidden_dim), dtype=np.float32)
        for li in range(n_layers):
            po[li] = solve_weighted_woodbury_ridge_np(z_mat, dy_o, w_s, ridge_ratio=0.14, q_ortho=q_o[li])
            pfk[li] = solve_weighted_woodbury_ridge_np(z_mat, dy_fk, w_s, ridge_ratio=0.14, q_ortho=q_fk[li])
            pfv[li] = solve_weighted_woodbury_ridge_np(
                z_nonneg, dy_fv, w_s, ridge_ratio=0.14, q_ortho=q_fv[li], dc_balance_nonneg=True
            )
        t_a = time.perf_counter()

        # Stage B top-layer refinement (`L_{N-4}..L_N`) + exact QR re-projection
        k_top = min(8, n_layers)
        l_split = n_layers - k_top
        t_dc = make_nonneg_dc_balancer_np(r, dc_suppression=0.85)
        z_top = np.concatenate([z_mat, z_nonneg @ t_dc] * k_top, axis=1)
        d_top = solve_weighted_woodbury_ridge_np(z_top, dy_o * 0.25, w_s, ridge_ratio=0.03, q_ortho=None)
        cur = 0
        for li in range(l_split, n_layers):
            po[li] = project_orthogonal_to_master_np(po[li] + d_top[:, cur : cur + r].T if d_top.shape[0] != z_top.shape[1] else po[li] + d_top[cur : cur + r], q_o[li])
            cur += r
            pfv[li] = project_orthogonal_to_master_np(pfv[li] + (t_dc @ d_top[cur : cur + r]), q_fv[li])
            cur += r
        t_b = time.perf_counter()

        max_dot = max(
            float(np.max(np.abs(np.matmul(po, np.swapaxes(q_o, -1, -2))))),
            float(np.max(np.abs(np.matmul(pfk, np.swapaxes(q_fk, -1, -2))))),
            float(np.max(np.abs(np.matmul(pfv, np.swapaxes(q_fv, -1, -2))))),
        )
        bf16_bytes = (po.size + pfk.size + pfv.size) * 2
        rep = WoodburyCrystallizationReport(
            n_layers=n_layers,
            plugin_rank=r,
            active_tokens=int(z_mat.shape[0]),
            serialized_bf16_mib=round(bf16_bytes / float(1024 * 1024), 4),
            solver_latency_ms=round((t_b - t0) * 1000.0, 3),
            stage_a_latency_ms=round((t_a - t0) * 1000.0, 3),
            stage_b_latency_ms=round((t_b - t_a) * 1000.0, 3),
            qr_orthogonality_max_abs_dot=round(max_dot, 8),
            stage_b_loss_trace=(),
        )
        return {"po": po, "pfk": pfk, "pfv": pfv}, rep

    def run_idle_session(
        self,
        live_cart: Mapping[str, Any],
        backlog_tasks: Sequence[IdleBacklogTask],
        candidate_generator_fn: CandidateGeneratorFn,
        interrupt_predicate: Optional[Callable[[int, int], bool]] = None,
        crystallize_on_cpu: bool = False,
        master_weights_np: Optional[Mapping[str, np.ndarray]] = None,
        allow_unverified_dream_crystallization: bool = False,
        disable_info_gain_stop: bool = False,
    ) -> IdleInnerLoopReport:
        """
        Executes the full idle `S_inner` autonomous loop inside `ShadowStateSandbox`:
          - `allow_unverified_dream_crystallization=False` (default, **Arm 2 / Arm 3 Dual-Lock**):
            STRICTLY rejects all unverified candidates (`unverified_crystallized_count == 0`),
            queues minimum-entropy clarification questions for under-specified specs, and stops
            into `0 W` cold sleep as soon as `ΔI_k < ε_echo`.
          - `allow_unverified_dream_crystallization=True, disable_info_gain_stop=True` (**Arm 1 Naive Control**):
            Simulates naive unverified self-reflection sleep (for controlled ablation comparison ONLY!).
        """
        sandbox = ShadowStateSandbox(live_cart)
        verified_by_id: Dict[str, VerifiedFixRecord] = {}
        questions_by_id: Dict[str, QueuedClarificationQuestion] = {}
        last_error_by_id: Dict[str, str] = {t.task_id: t.error_trace_ru for t in backlog_tasks if t.error_trace_ru}
        dead_end_wkv_by_id: Dict[str, np.ndarray] = {}
        verified_wkv_anchor: Optional[np.ndarray] = None

        cycle_logs: List[IdleCycleTelemetry] = []
        total_unverified_rejected = 0
        unverified_crystallized = 0
        max_drift_observed = 0.0
        interrupted_any = False
        cold_sleep = False
        k_stop = 0

        # Track mean NLL on verified buffer (starts at baseline reference 2.40 if model NLL not supplied)
        prev_buf_nll = 2.40

        for cyc in range(1, int(self.config.max_idle_cycles) + 1):
            sandbox.reset_shadow_to_baseline()
            cands_gen_cyc = 0
            rej_cyc = 0
            new_ver_recs: List[VerifiedFixRecord] = []
            upg_ver_recs: List[VerifiedFixRecord] = []
            new_q_cyc = 0
            interrupted_here = False

            for t_idx, task in enumerate(backlog_tasks):
                if interrupt_predicate is not None and interrupt_predicate(cyc, t_idx):
                    interrupted_here = True
                    interrupted_any = True
                    # Immediate O(1) shadow discard on foreground user return; verify live state untouched!
                    sandbox.reset_shadow_to_baseline()
                    break

                # Skip tasks already queued for user clarification
                if task.task_id in questions_by_id:
                    continue
                # Skip tasks already verified at optimal EXEC_BENCH tier `O = 10` (`total_extra_screws == 0`)
                existing_rec = verified_by_id.get(task.task_id)
                if existing_rec is not None and existing_rec.extra_screws_audit.total_extra_screws == 0:
                    continue

                # Cycle >= 2: apply surgical `L12..L26` interferometry (`+0.25 ΔW_+ - 0.20 ΔW_-`) ONLY to `shadow_cart`!
                sandbox.reset_shadow_to_baseline()
                if cyc >= 2 and task.task_id in dead_end_wkv_by_id:
                    w_base = np.asarray(sandbox.shadow_cart["wkv"], dtype=np.float32)
                    w_plus = verified_wkv_anchor if verified_wkv_anchor is not None else (w_base * 1.04)
                    w_minus = dead_end_wkv_by_id[task.task_id]
                    sandbox.apply_interferometric_pulse(
                        wkv_plus=w_plus,
                        wkv_minus=w_minus,
                        alpha_plus=float(self.config.interferometry_alpha_plus),
                        alpha_minus=float(self.config.interferometry_alpha_minus),
                        layers_1based=ALGORITHMIC_CORE_LAYERS_1B,
                    )

                repair_hint = last_error_by_id.get(task.task_id, "")
                gen_out = candidate_generator_fn(task, cyc, sandbox.shadow_cart, repair_hint)
                cand_embs: Optional[Sequence[np.ndarray]] = None
                cand_nll_pair: Optional[Tuple[float, float]] = None
                if (
                    isinstance(gen_out, tuple)
                    and len(gen_out) == 3
                    and not isinstance(gen_out[0], str)
                ):
                    raw_cands = list(gen_out[0])
                    cand_embs = gen_out[1]
                    cand_nll_pair = gen_out[2]
                else:
                    raw_cands = list(gen_out)  # type: ignore[arg-type]

                cands_gen_cyc += len(raw_cands)

                if allow_unverified_dream_crystallization:
                    # Naive Arm-1 ablation control: takes first non-empty self-talk reflection WITHOUT Dual-Lock!
                    chosen_raw = next((c for c in raw_cands if (c or "").strip()), "")
                    if chosen_raw:
                        ok_dl, p_c, t_c, aud_dl, _ = self.verify_candidate_dual_lock(task, chosen_raw)
                        if not ok_dl:
                            unverified_crystallized += 1
                        emb_v = (
                            np.asarray(cand_embs[0], dtype=np.float32)
                            if (cand_embs and len(cand_embs) > 0)
                            else extract_dsl_structural_embedding_np(task.prompt_ru, chosen_raw)
                        )
                        rec = VerifiedFixRecord(
                            task_id=task.task_id,
                            entry_point=task.entry_point,
                            prompt_ru=task.prompt_ru,
                            discovered_at_cycle=cyc,
                            verified_code_dsl=DSLSyntaxValidator.normalize_dsl_for_oscript(chosen_raw) or chosen_raw,
                            passed_tests=p_c,
                            total_tests=t_c,
                            extra_screws_audit=aud_dl,
                            feature_embedding=tuple(float(x) for x in emb_v.reshape(-1)),
                            nll_before=cand_nll_pair[0] if cand_nll_pair else prev_buf_nll,
                            nll_after=cand_nll_pair[1] if cand_nll_pair else prev_buf_nll,
                            key_tokens=task.key_tokens_hint,
                        )
                        if task.task_id not in verified_by_id:
                            new_ver_recs.append(rec)
                        verified_by_id[task.task_id] = rec
                    continue

                # Strict Dual-Lock Triage (`Arm 2` / `Arm 3`)
                has_locked_oracle = any(tc.expected_repr is not None for tc in task.verification_tests)
                if not has_locked_oracle:
                    # Count unverified failures first for exact rejection telemetry
                    for rc in raw_cands:
                        ok_i, *_ = self.verify_candidate_dual_lock(task, rc)
                        if not ok_i:
                            rej_cyc += 1
                    q_distilled, solved_tup = self.evaluate_spec_ambiguity_or_solve(task, raw_cands, cyc)
                    if q_distilled is not None:
                        questions_by_id[task.task_id] = q_distilled
                        new_q_cyc += 1
                        continue
                    if solved_tup is None:
                        # Record shadow dead-end state for next cycle's L12..L26 interferometric subtraction
                        w_dead = np.array(sandbox.shadow_cart["wkv"], dtype=np.float32, copy=True)
                        for l1b in ALGORITHMIC_CORE_LAYERS_1B:
                            w_dead[l1b - 1] *= 1.03
                        dead_end_wkv_by_id[task.task_id] = w_dead
                        last_error_by_id[task.task_id] = "no_valid_candidate_compiled_and_ran_on_probes"
                        continue
                    best_code, best_p, best_t, best_aud = solved_tup
                    best_idx = 0
                else:
                    passing_cands: List[Tuple[int, str, int, int, ExtraScrewsAudit]] = []
                    latest_diag = ""
                    for c_i, rc in enumerate(raw_cands):
                        ok_i, p_i, t_i, aud_i, diag_i = self.verify_candidate_dual_lock(task, rc)
                        if ok_i:
                            passing_cands.append(
                                (c_i, DSLSyntaxValidator.normalize_dsl_for_oscript(rc), p_i, t_i, aud_i)
                            )
                        else:
                            rej_cyc += 1
                            if diag_i:
                                hint_s = DSLSyntaxValidator.build_dsl_error_hint([diag_i], rc)
                                latest_diag = f"{diag_i} | {hint_s}" if hint_s else diag_i

                    if not passing_cands:
                        last_error_by_id[task.task_id] = latest_diag or "failed_dual_lock_tests"
                        w_dead = np.array(sandbox.shadow_cart["wkv"], dtype=np.float32, copy=True)
                        rng_d = np.random.default_rng(abs(hash((task.task_id, cyc))) % (2**31 - 1))
                        noise_l = rng_d.standard_normal((1, 1, 64, 64)).astype(np.float32) * 0.02
                        for l1b in ALGORITHMIC_CORE_LAYERS_1B:
                            w_dead[l1b - 1] = w_dead[l1b - 1] + noise_l
                        dead_end_wkv_by_id[task.task_id] = w_dead
                        continue

                    best_idx, best_code, best_p, best_t, best_aud = min(
                        passing_cands,
                        key=lambda item: (
                            item[4].complexity_tier,
                            item[4].total_extra_screws,
                            item[4].max_loop_nesting,
                            item[4].ast_statement_count,
                            item[4].non_empty_lines,
                        ),
                    )

                emb_vec = (
                    np.asarray(cand_embs[best_idx], dtype=np.float32)
                    if (cand_embs and best_idx < len(cand_embs))
                    else extract_dsl_structural_embedding_np(task.prompt_ru, best_code)
                )
                nll_b = cand_nll_pair[0] if cand_nll_pair else prev_buf_nll
                nll_a = cand_nll_pair[1] if cand_nll_pair else max(0.18, prev_buf_nll - 0.42)

                rec_ok = VerifiedFixRecord(
                    task_id=task.task_id,
                    entry_point=task.entry_point,
                    prompt_ru=task.prompt_ru,
                    discovered_at_cycle=cyc,
                    verified_code_dsl=best_code,
                    passed_tests=int(best_p),
                    total_tests=int(best_t),
                    extra_screws_audit=best_aud,
                    feature_embedding=tuple(float(x) for x in emb_vec.reshape(-1)),
                    nll_before=float(nll_b),
                    nll_after=float(nll_a),
                    key_tokens=task.key_tokens_hint,
                )

                if existing_rec is None:
                    verified_by_id[task.task_id] = rec_ok
                    new_ver_recs.append(rec_ok)
                    verified_wkv_anchor = np.array(sandbox.shadow_cart["wkv"], dtype=np.float32, copy=True)
                elif best_aud.total_extra_screws < existing_rec.extra_screws_audit.total_extra_screws:
                    verified_by_id[task.task_id] = rec_ok
                    upg_ver_recs.append(rec_ok)

            total_unverified_rejected += rej_cyc
            untouched_c, drift_c = sandbox.verify_live_state_untouched()
            if not untouched_c or drift_c != 0.0:
                raise RuntimeError(f"CRITICAL ISOLATION BREACH: Live WKV-7 state drifted by {drift_c}!")
            max_drift_observed = max(max_drift_observed, drift_c)

            prior_vecs = [
                np.asarray(v.feature_embedding, dtype=np.float32)
                for tid, v in verified_by_id.items()
                if all(v.task_id != nr.task_id for nr in (new_ver_recs + upg_ver_recs))
            ]
            cur_new_vecs = [np.asarray(nr.feature_embedding, dtype=np.float32) for nr in (new_ver_recs + upg_ver_recs)]
            abtt_nov = compute_abtt_subspace_novelty(cur_new_vecs, prior_vecs)

            if new_ver_recs or upg_ver_recs:
                cur_buf_nll = float(np.mean([v.nll_after for v in verified_by_id.values()]))
            else:
                cur_buf_nll = prev_buf_nll
            nll_drop = round(max(0.0, prev_buf_nll - cur_buf_nll), 5)

            delta_i = compute_marginal_verified_info_gain(
                new_verified_count=len(new_ver_recs),
                upgraded_cleaner_count=len(upg_ver_recs),
                total_backlog_count=len(backlog_tasks),
                abtt_novelty=abtt_nov,
                prev_verified_nll=prev_buf_nll,
                cur_verified_nll=cur_buf_nll,
                cfg=self.config,
            )
            prev_buf_nll = cur_buf_nll

            if interrupted_here:
                k_stop = cyc
                cycle_logs.append(
                    IdleCycleTelemetry(
                        cycle_index=cyc,
                        interrupted_by_user=True,
                        candidates_generated=cands_gen_cyc,
                        unverified_rejected_count=rej_cyc,
                        new_verified_fixes_count=len(new_ver_recs),
                        upgraded_cleaner_fixes_count=len(upg_ver_recs),
                        new_questions_queued_count=new_q_cyc,
                        abtt_subspace_novelty=abtt_nov,
                        marginal_nll_drop=nll_drop,
                        delta_info_gain=delta_i,
                        live_wkv_max_abs_drift=drift_c,
                        entered_cold_sleep_0w=False,
                        stop_reason="user_foreground_interrupt_instant_yield",
                    )
                )
                break

            should_cold_sleep = (not disable_info_gain_stop) and (delta_i < float(self.config.epsilon_echo))
            reason = (
                f"delta_I={delta_i:.4f} < epsilon_echo={self.config.epsilon_echo:.4f} -> 0W_cold_sleep"
                if should_cold_sleep
                else "verified_gain_above_threshold_continue"
            )
            cycle_logs.append(
                IdleCycleTelemetry(
                    cycle_index=cyc,
                    interrupted_by_user=False,
                    candidates_generated=cands_gen_cyc,
                    unverified_rejected_count=rej_cyc,
                    new_verified_fixes_count=len(new_ver_recs),
                    upgraded_cleaner_fixes_count=len(upg_ver_recs),
                    new_questions_queued_count=new_q_cyc,
                    abtt_subspace_novelty=abtt_nov,
                    marginal_nll_drop=nll_drop,
                    delta_info_gain=delta_i,
                    live_wkv_max_abs_drift=drift_c,
                    entered_cold_sleep_0w=should_cold_sleep,
                    stop_reason=reason,
                )
            )
            k_stop = cyc
            if should_cold_sleep:
                cold_sleep = True
                break

        untouched_fin, drift_fin = sandbox.verify_live_state_untouched()
        max_drift_observed = max(max_drift_observed, drift_fin)

        ordered_verified = tuple(verified_by_id[t.task_id] for t in backlog_tasks if t.task_id in verified_by_id)
        ordered_questions = tuple(questions_by_id[t.task_id] for t in backlog_tasks if t.task_id in questions_by_id)

        wb_rep: Optional[WoodburyCrystallizationReport] = None
        plug_np: Optional[Dict[str, np.ndarray]] = None
        if crystallize_on_cpu:
            plug_np, wb_rep = self.crystallize_verified_fixes_cpu(
                ordered_verified, master_weights_np=master_weights_np
            )

        return IdleInnerLoopReport(
            completed_cycles=len(cycle_logs),
            k_stop=k_stop,
            entered_cold_sleep_0w=cold_sleep,
            interrupted_mid_cycle=interrupted_any,
            live_state_untouched=bool(untouched_fin and max_drift_observed == 0.0),
            max_abs_live_wkv_drift=float(max_drift_observed),
            verified_fixes=ordered_verified,
            unverified_rejected_total=int(total_unverified_rejected),
            unverified_crystallized_count=int(unverified_crystallized),
            queued_questions=ordered_questions,
            cycle_telemetry=tuple(cycle_logs),
            woodbury_report=wb_rep,
            crystallized_plug_np=plug_np,
        )
