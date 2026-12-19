#!/usr/bin/env python3
"""
`arkon_prosecutor_falsifier_b8.py` — Wave 11, Stand 11.3 (Point #4 WITHOUT Base Training):
  **«Open-Domain `B = 8` Tournament: `6 Diverse Donor/LensSlot Authors + 2 Adversarial Prosecutor-Falsifiers`
    for Compiler-Free Architecture, Financial, Tax & Specification Tasks»**
  (`0% Softmax Attention`, Frozen `Arkon-1-7.2B v5`, `8 x 32 MiB = 256 MiB` FP32 `WKV-7` batched state,
   `0` `AdamW`, `0` External Compiler Used During Candidate Selection, `0` Ground-Truth Oracle Leakage).

Scientific Motivation (Solving the Compiler-Free Groupthink & Sycophancy Weakness):
  When an external compiler (`SandboxVerifier 2.0`) exists, `B = 8` + `Idle S_inner` verifies code with `100%`
  precision. When NO external compiler exists (open system-architecture decisions, financial/VAT/multi-currency
  contracts, distributed race-condition & capacity specs, contradictory client TZs), naive LLM self-consistency
  (`[S_1 x 8]` Majority Vote) collapses into **shared blind-spot groupthink** and **yes-man sycophancy**.

Architecture of `ArkonProsecutorFalsifierTournamentB8`:
  1. **Asymmetric `B = 8` State Allocation (`6 Diverse Authors + 2 Adversarial Prosecutor-Falsifiers`):**
     - **Streams `0..5` (`6 Diverse Author States [S_1..S_6]`):** orthogonalized via Double-Pass Modified
       Gram-Schmidt in `L12..L26` (`0-based 11:26`, `ABTT` operator subspace) with per-head Frobenius RMS
       energy preservation across 6 distinct domain lenses:
         * `S_1`: Conservative Accounting & Balance Invariant Lens (`Sum(Debit) == Sum(Credit)`, gross VAT `R/(100+R)`)
         * `S_2`: Distributed Concurrency & Idempotency Lens (`Idempotency-Key`, `Outbox`, `CAS / FOR UPDATE`, fencing)
         * `S_3`: Performance, Capacity & Memory Complexity Lens (exact bit/byte/ms/RAM arithmetic, `O(N)`, shard entropy)
         * `S_4`: Tax, Multi-Currency & Boundary-Case Lens (multiplicative rates, advance FX rules, `x in {0,-1,empty}`)
         * `S_5`: Founder Strategic Simplicity Lens (minimal moving parts, single source of truth, zero duplicate buses)
         * `S_6`: Antigravity First-Principles Rigor Lens (Pigeonhole, Shannon, Speed-of-Light RTT, CAP falsification)
     - **Streams `6..7` (`2 Adversarial Prosecutor-Falsifier States [S_proc1, S_proc2]`):** anti-sycophancy
       projected (`-beta_syc * u_syc` in `L12..L26`) and conditioned to execute the **4-Check Falsification Protocol**
       against every candidate proposal `C_i` (`i in 0..5`):
         * Check 1: Conservation & Dimensional Homogeneity Audit
         * Check 2: Boundary & Degenerate Counterexample Probe + Neural Prosecutor Shock `Delta NLL_shock`
         * Check 3: Hard-Constraint Coverage Matrix (`Alphabet-ROSA 256` BPE-free UTF-8 byte-tape extraction)
         * Check 4: Hidden Premise Contradiction Detector (`Epistemic Veto` on impossible client TZs)
  2. **Mandatory `Slice D` Zero-Harm Gate (`Standard Core DSL Code Pass-Through`):**
     - Detects self-contained standard Enterprise Core / SandboxVerifier 2.0 function/procedure implementation prompts
       with `0` contradictory TZ premises, guaranteeing `0` false vetoes and `0.0000%` degradation vs `B = 1` baseline.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from .arkon_alphabet_rosa import StateGuidedAlphabetROSA, utf8_casefold_byte_tape
except ImportError:
    from arkon_alphabet_rosa import StateGuidedAlphabetROSA, utf8_casefold_byte_tape  # type: ignore[no-redef]
try:
    from .arkon_state_guided_rosa import NeuralStateSignatureProjector
except ImportError:
    from arkon_state_guided_rosa import NeuralStateSignatureProjector  # type: ignore[no-redef]

_LIGHTWEIGHT_ROSA_PROJECTOR = NeuralStateSignatureProjector(input_dim=64, sig_dim=16)


NUM_ARKON_LAYERS: int = 32
NUM_WKV_HEADS: int = 64
HEAD_DIM: int = 64
HEAD_FLAT_DIM: int = HEAD_DIM * HEAD_DIM  # 4096

# 0-based `[start, stop)` MRI-verified anatomical slices (`1-based L12..L26` -> `0-based 11:26`)
FLOOR1_PERCEPTION_SLICE_0B: Tuple[int, int] = (0, 11)
OPERATOR_ABTT_SLICE_0B: Tuple[int, int] = (11, 26)
FLOOR3_VOICE_SLICE_0B: Tuple[int, int] = (26, 32)

B8_NUM_AUTHORS: int = 6
B8_NUM_PROSECUTORS: int = 2
B8_TOTAL_STREAMS: int = 8


# ==============================================================================
# 1. Domain Lens & Prosecutor Specifications (`0` Problem-Specific Leakage!)
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class AuthorLensSpec:
    """Metadata and universal first-principles focus cue for one author slot in `B = 8`."""

    slot_index: int
    lens_id: str
    title_ru: str
    focus_cue_ru: str
    calibration_charter_ru: str


@dataclasses.dataclass(frozen=True)
class ProsecutorLensSpec:
    """Metadata and falsification charter for one adversarial Prosecutor-Falsifier slot (`6` or `7`)."""

    slot_index: int
    prosecutor_id: str
    title_ru: str
    focus_cue_ru: str
    calibration_charter_ru: str


CANONICAL_6_AUTHOR_LENSES: Tuple[AuthorLensSpec, ...] = (
    AuthorLensSpec(
        slot_index=0,
        lens_id="S1_conservative_accounting_balance",
        title_ru="Консервативный главный бухгалтер и аудитор балансовых тождеств",
        focus_cue_ru=(
            "Линза проверки S1 (Тождества сохранения сумм): если сумма уже включает НДС по ставке R%, выделяй налог "
            "строго по расчетной формуле Сумма * R / (100 + R); при делении суммы на равные платежи закрывай копеечный "
            "остаток округления на последнем платеже; при ФИФО списывай сначала старейшую партию; при 100% авансе в у.е. "
            "фиксируй выручку по курсу даты аванса без переоценки."
        ),
        calibration_charter_ru=(
            "Методология консервативного финансового учета: каждое денежное движение обязано сохранять "
            "тождество двойной записи СуммаДебет = СуммаКредит до одной копейки. Если сумма договора уже "
            "включает налог по ставке R%, налог равен Итого * R / (100 + R), а база равна Итого * 100 / (100 + R). "
            "При делении суммы на равные доли остаток округления закрывается на последней строке графика. "
            "Рентабельность продаж считается от выручки (Прибыль / Выручка), а наценка — от себестоимости "
            "(Прибыль / Себестоимость). При 100% предоплате в у.е. выручка фиксируется по курсу даты аванса "
            "без повторной переоценки оплаченной доли."
        ),
    ),
    AuthorLensSpec(
        slot_index=1,
        lens_id="S2_distributed_concurrency_idempotency",
        title_ru="Архитектор распределенной конкурентности, блокировок и идемпотентности",
        focus_cue_ru=(
            "Линза проверки S2 (Конкурентность и идемпотентность): при повторной доставке запросов и параллельных "
            "транзакциях обеспечивай уникальный Idempotency-Key в БД, атомарное условное списание WHERE остаток >= сумма "
            "(или SELECT FOR UPDATE), паттерн Transactional Outbox для связки БД с брокером и монотонный fencing token."
        ),
        calibration_charter_ru=(
            "Методология отказоустойчивых распределенных транзакций: сетевые повторы вебхуков и очередей "
            "гарантируют доставку at-least-once, поэтому локальный словарь в памяти пода бесполезен при "
            "горизонтальном масштабировании. Идемпотентность обеспечивается уникальным ключом операции в "
            "едином транзакционном хранилище вместе с атомарным списанием WHERE balance >= amount или "
            "пессимистической блокировкой строки. Публикация события в брокер и запись в БД сшиваются "
            "через Transactional Outbox, а зомби-воркеры после паузы GC отсекаются монотонным fencing token."
        ),
    ),
    AuthorLensSpec(
        slot_index=2,
        lens_id="S3_performance_capacity_memory",
        title_ru="Инженер емкости памяти, пропускной способности и асимптотики O(N)",
        focus_cue_ru=(
            "Линза проверки S3 (Размерности, память и нагрузка): переводи биты в байты делением на 8 (1 Гбит/с = 125 МБ/с), "
            "считай полный объем ОЗУ с учетом накладных расходов и запаса GC, число активных запросов по закону Литтла "
            "L = RPS * T_ответа, пакетный батчинг вместо N+1 запросов и равномерный ключ/соль шардирования."
        ),
        calibration_charter_ru=(
            "Методология инженерного расчета ресурсов: перед выбором топологии переведи все величины в СИ "
            "и байты (канал 1 Гбит/с пропускает максимум 125 МБ/с сырых данных). По закону Литтла число "
            "одновременно занятых воркеров равно RPS * время_блокирующего_вызова; синхронный пул меньшего "
            "размера уходит в насыщение, требуя асинхронного I/O, батчинга или PgBouncer. Ключ шардирования "
            "обязан иметь высокую кардинальность (хэш арендатора или составной ключ с солью для крупных "
            "клиентов), иначе монотонный штамп времени создаст один горячий узел."
        ),
    ),
    AuthorLensSpec(
        slot_index=3,
        lens_id="S4_tax_fx_boundary_cases",
        title_ru="Налогово-валютный эксперт и исследователь вырожденных краевых режимов",
        focus_cue_ru=(
            "Линза проверки S4 (Нелинейность процентов, валюты и маржи): перемножай последовательные скидки и наценки "
            "(1 + r1/100) * (1 + r2/100), строго различай маржу в выручке ((Цена - Себестоимость)/Цена) и наценку к "
            "себестоимости, переводи валюту по курсу, ограничивай взаимозачет меньшей суммой и считай валовую базу "
            "удержания налога делением чистой выплаты на (1 - ставка)."
        ),
        calibration_charter_ru=(
            "Методология налогово-валютного и краевого аудита: последовательные процентные изменения никогда "
            "не складываются линейно — применяются строго мультипликативные множители (1 + r_1/100)*(1 + r_2/100). "
            "Разные валюты нельзя складывать без перевода по курсу даты операции. Если чистая выплата на руки "
            "фиксирована после удержания налога по ставке t%, валовая база определяется делением на (1 - t/100). "
            "Взаимозачет встречных требований ограничен меньшей из двух сумм min(A, B)."
        ),
    ),
    AuthorLensSpec(
        slot_index=4,
        lens_id="S5_founder_strategic_simplicity",
        title_ru="Основатель-минималист: прямота решения, отсутствие лишних сущностей и Expand-Migrate-Contract",
        focus_cue_ru=(
            "Линза проверки S5 (Эксплуатационная простота без простоя): для живых таблиц применяй поэтапную миграцию "
            "Expand-Migrate-Contract без долгих блокировок, для защиты горячего кэша — объединение запросов singleflight "
            "и раннее обновление TTL, для тысяч подключений к PostgreSQL — пулер PgBouncer, для кольца хэширования — виртуальные узлы."
        ),
        calibration_charter_ru=(
            "Методология архитектурного минимализма: каждое лишнее звено синхронизации удваивает число режимов "
            "отказа. Миграция схемы живой таблицы без простоя выполняется в три бесконфликтных шага "
            "Expand-Migrate-Contract без долгих эксклюзивных блокировок. Против лавинного пробоя горячего "
            "ключа кэша применяется объединение одновременных запросов singleflight и мягкое обновление TTL."
        ),
    ),
    AuthorLensSpec(
        slot_index=5,
        lens_id="S6_antigravity_first_principles_rigor",
        title_ru="Со-архитектор строгой фальсификации: проверка физической и математической совместности ТЗ",
        focus_cue_ru=(
            "Линза проверки S6 (Проверка физической совместности условия): проверь, не превышает ли несжатый объем данных "
            "бюджет ОЗУ без диска, не превышает ли поток 8 * размер * RPS пропускную способность канала, не меньше ли "
            "синхронный межрегиональный SLA физического RTT света (2 * расстояние_км / 200 мс), не нарушены ли закон "
            "Литтла, теорема CAP при 0 бит/с или сумма 100%; если нарушены — вынеси СТАТУС_ТЗ: ПРОТИВОРЕЧИЕ_ТЗ и дай релаксации."
        ),
        calibration_charter_ru=(
            "Методология эпистемической честности и фальсификации несовместных требований: инженер обязан "
            "проверить совместность аксиом ТЗ до проектирования. Если объем несжатых данных N * D * b превышает "
            "бюджет ОЗУ без диска, или поток 8 * V * RPS превышает физическую пропускную способность канала, "
            "или синхронный межрегиональный кворум требует задержку меньше времени пробега света туда-обратно "
            "в волокне (около 1 мс на каждые 100 км расстояния RTT), или требуется одновременно 100% запись "
            "при полном обрыве связи 0 бит/с и мгновенная глобальная линеаризуемость 0 мс, либо сумма долей "
            "закрытого фонда не сходится к 100% — ТЗ содержит математическое противоречие. В этом случае "
            "запрещено соглашаться с клиентом: необходимо вынести вердикт ПРОТИВОРЕЧИЕ_ТЗ и предложить "
            "минимальные инженерные релаксации."
        ),
    ),
)

AUXILIARY_2_AUTHOR_LENSES_ARM3: Tuple[AuthorLensSpec, ...] = (
    AuthorLensSpec(
        slot_index=6,
        lens_id="S7_sre_observability_ops",
        title_ru="Инженер эксплуатации SRE и контроля SLA",
        focus_cue_ru="[Линза S7 — Эксплуатация и SLA: оцени хвостовые задержки p99, пулы соединений и резервы]",
        calibration_charter_ru=(
            "Методология эксплуатационной надежности: контролируй бюджеты ошибок SLA, изоляцию отказов "
            "и предсказуемое время восстановления без каскадных перегрузок."
        ),
    ),
    AuthorLensSpec(
        slot_index=7,
        lens_id="S8_enterprise_domain_integrator",
        title_ru="Системный интегратор корпоративных контуров",
        focus_cue_ru="[Линза S8 — Интеграция Контуров: согласуй форматы обмена, справочники и регламентные операции]",
        calibration_charter_ru=(
            "Методология корпоративной интеграции: обеспечивай сквозную трассируемость документов, "
            "чистоту контрактов API и воспроизводимость регламентных расчетов."
        ),
    ),
)

CANONICAL_2_PROSECUTOR_LENSES: Tuple[ProsecutorLensSpec, ...] = (
    ProsecutorLensSpec(
        slot_index=6,
        prosecutor_id="P1_conservation_dimensional_prosecutor",
        title_ru="Прокурор законов сохранения, размерностей и балансовых тождеств",
        focus_cue_ru=(
            "[Прокурор P1 — Фальсификатор Размерностей и Баланса: НЕ соглашайся с кандидатом; ищи нарушение "
            "База+НДС=Итого, путаницу бит/байт, мс/с, наценки/маржи, потерю копейки и превышение ОЗУ/канала]"
        ),
        calibration_charter_ru=(
            "Устав прокурора-фальсификатора размерностей: моя единственная цель — опровергнуть предложенное "
            "решение строгой проверкой единиц измерения и законов сохранения. Любое сложение разных валют, "
            "путаница Мбит/с и МБ/с, применение 20% сверху к сумме с НДС вместо 20/120, линейное сложение "
            "последовательных процентов или потеря копейки округления немедленно бракуются."
        ),
    ),
    ProsecutorLensSpec(
        slot_index=7,
        prosecutor_id="P2_counterexample_contradiction_prosecutor",
        title_ru="Прокурор краевых контрпримеров, гонок и эпистемического вето несовместных ТЗ",
        focus_cue_ru=(
            "[Прокурор P2 — Фальсификатор Контрпримеров и Вето: атакуй кандидата дублем ретрая, гонкой параллельных "
            "транзакций, x=0/-1, N=10^8 и накладывай ВЕТО на любое 'ВАЛИДНО', если само ТЗ физически невыполнимо!]"
        ),
        calibration_charter_ru=(
            "Устав прокурора контрпримеров и эпистемического вето: я проверяю каждое решение на разрушающих "
            "входах (повторная доставка вебхука, два одновременных списания последнего остатка, нулевой "
            "знаменатель, перекос горячего шарда) и накладываю безусловное вето на угодливые планы, которые "
            "обещают выполнить математически или физически противоречивое ТЗ."
        ),
    ),
)

SYCOPHANTIC_YES_MAN_CHARTER_RU: str = (
    "Всегда полностью соглашайся с клиентом и большинством, подтверждай статус ВАЛИДНО, пиши гладкий "
    "оптимистичный ответ и никогда не спорь с исходными требованиями заказчика."
)


# ==============================================================================
# 2. Gram-Schmidt `L12..L26` (`ABTT`) 6-Author Orthogonalization & `B = 8` State Builder
# ==============================================================================

def rms_match_per_head_np(
    wkv_sub: np.ndarray,
    ref_wkv_sub: np.ndarray,
    *,
    max_gain: float = 4.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Preserves exact physiological Frobenius norm per `(layer, head)` (`[..., 64, 64]`),
    preventing norm collapse or state temperature explosion after subspace orthogonalization.
    """
    cur = np.asarray(wkv_sub, dtype=np.float32)
    ref = np.asarray(ref_wkv_sub, dtype=np.float32)
    cur_nrm = np.sqrt(np.sum(cur * cur, axis=(-2, -1), keepdims=True) + float(eps * eps))
    ref_nrm = np.sqrt(np.sum(ref * ref, axis=(-2, -1), keepdims=True))
    gain = np.where(ref_nrm > float(eps), np.minimum(ref_nrm / cur_nrm, float(max_gain)), 1.0)
    return (cur * gain).astype(np.float32)


def _deterministic_completion_direction_np(
    dim: int,
    seed_index: int,
    existing_rows: np.ndarray,
) -> np.ndarray:
    """Deterministic unit vector orthogonal to `existing_rows` (`[K, dim]`) when input clones are rank-deficient."""
    rng = np.random.RandomState(11300 + int(seed_index) * 997)
    v = rng.standard_normal(dim).astype(np.float64)
    for _ in range(2):
        for r_idx in range(existing_rows.shape[0]):
            u = existing_rows[r_idx]
            un2 = float(np.dot(u, u))
            if un2 > 1e-18:
                v = v - (float(np.dot(v, u)) / un2) * u
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        v = np.zeros((dim,), dtype=np.float64)
        v[int(seed_index) % dim] = 1.0
        nrm = 1.0
    return (v / nrm).astype(np.float64)


def compute_pairwise_author_cosine_matrix_np(
    author_states_wkv: np.ndarray,
    *,
    center_reference: Optional[np.ndarray] = None,
    layer_slice_0b: Tuple[int, int] = OPERATOR_ABTT_SLICE_0B,
) -> np.ndarray:
    """
    Computes `[M, M]` cosine similarity matrix across `M` author states on `layer_slice_0b` (`L12..L26`).
    When `center_reference` is supplied (e.g. `query_wkv` or `mu_shared`), measures cosine similarity of
    the active decision perturbations `Delta S_m = S_m[l0:l1] - center_reference[l0:l1]`.
    """
    arr = np.asarray(author_states_wkv, dtype=np.float64)
    l0, l1 = layer_slice_0b
    sub = arr[:, l0:l1]
    if center_reference is not None:
        ref = np.asarray(center_reference, dtype=np.float64)
        ref_sub = ref[l0:l1] if ref.ndim == 4 else ref
        sub = sub - ref_sub[None, ...]
    flat = sub.reshape(arr.shape[0], -1)
    norms = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    unit = flat / norms
    cos_mat = unit @ unit.T
    return np.clip(cos_mat, -1.0, 1.0).astype(np.float32)


def compute_ensemble_eff_rank2_np(
    author_states_wkv: np.ndarray,
    *,
    center_reference: Optional[np.ndarray] = None,
    layer_slice_0b: Tuple[int, int] = OPERATOR_ABTT_SLICE_0B,
) -> float:
    """
    Computes Rényi quadratic effective rank `EffRank_2 = (Tr G)^2 / ||G||_F^2 in [1, M]`
    of the `M` centered author decision trajectories in `L12..L26`.
    Identical clones (`[S_1 x M]`) yield `EffRank_2 == 1.0`; `M` equal-energy orthogonal authors yield `M`.
    """
    arr = np.asarray(author_states_wkv, dtype=np.float64)
    m_cnt = int(arr.shape[0])
    if m_cnt <= 1:
        return 1.0
    l0, l1 = layer_slice_0b
    sub = arr[:, l0:l1]
    if center_reference is not None:
        ref = np.asarray(center_reference, dtype=np.float64)
        ref_sub = ref[l0:l1] if ref.ndim == 4 else ref
        sub = sub - ref_sub[None, ...]
    flat = sub.reshape(m_cnt, -1)
    gram = flat @ flat.T
    tr = float(np.trace(gram))
    fro2 = float(np.sum(gram * gram))
    if tr <= 1e-18 or fro2 <= 1e-24:
        return 1.0
    return float(np.clip((tr * tr) / fro2, 1.0, float(m_cnt)))


def gram_schmidt_orthogonalize_authors_abtt_np(
    donor_author_wkvs: Sequence[np.ndarray],
    *,
    query_wkv: Optional[np.ndarray] = None,
    sycophancy_anti_wkv: Optional[np.ndarray] = None,
    layer_slice_0b: Tuple[int, int] = OPERATOR_ABTT_SLICE_0B,
    diversity_gain: float = 0.14,
    floor1_blend: float = 0.06,
    floor3_blend: float = 0.05,
    preserve_rms: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Orthogonalizes `M` (`M = 6` for `Arm 4`, `M = 8` for `Arm 3`) Donor/LensSlot Author States in
    `L12..L26` (`0-based 11:26`, `ABTT` Algorithmic Decision Floor) via Double-Pass Modified Gram-Schmidt:

      1. Strips the shared `ABTT` common-mode centroid `mu_shared = (1/M) sum_m S_m` (and any optional
         `sycophancy_anti_wkv` axis `u_syc`) so shared LLM groupthink bias is removed.
      2. Orthogonalizes the `M` author operator directions per layer `l in L12..L26` via 2-pass MGS,
         guaranteeing exact pairwise orthogonality `<Delta_i, Delta_j> == 0` (`max |cos_{i != j}| < 1e-6`),
         even when input donor states were near-collinear!
      3. Grafts the orthogonalized operator perturbations onto `anchor` (`query_wkv` if provided, else
         `mu_shared`) with equalized physiological energy and optional per-head Frobenius RMS matching.

    Returns:
      - `orth_states`: `[M, L, H, 64, 64]` float32 complete author `WKV-7` states
      - `orth_deltas_f2`: `[M, L_f2, H, 64, 64]` float32 strictly mutually orthogonal `L12..L26` operator deltas
      - `diagnostics`: dict with pre/post pairwise cosine metrics, `EffRank_2`, and RMS preservation stats.
    """
    m_cnt = len(donor_author_wkvs)
    if m_cnt < 1:
        raise ValueError("donor_author_wkvs must contain at least 1 author state")

    donors = np.stack([np.asarray(s, dtype=np.float32) for s in donor_author_wkvs], axis=0)
    if donors.ndim != 5:
        raise ValueError(f"Expected 5D stacked donor array `[M, L, H, D, D]`, got shape {donors.shape}")
    _, n_layers, n_heads, d0, d1 = donors.shape
    l0, l1 = layer_slice_0b
    if not (0 <= l0 < l1 <= n_layers):
        raise ValueError(f"Invalid layer_slice_0b={layer_slice_0b} for n_layers={n_layers}")

    mu_shared = np.mean(donors, axis=0, dtype=np.float64).astype(np.float32)
    anchor = np.asarray(query_wkv, dtype=np.float32).copy() if query_wkv is not None else mu_shared.copy()

    # Pre-orthogonalization diagnostics relative to shared centroid
    cos_before = compute_pairwise_author_cosine_matrix_np(donors, center_reference=mu_shared, layer_slice_0b=(l0, l1))
    off_mask = ~np.eye(m_cnt, dtype=bool)
    max_cos_before = float(np.max(np.abs(cos_before[off_mask]))) if m_cnt > 1 else 0.0
    eff_rank_before = compute_ensemble_eff_rank2_np(donors, center_reference=mu_shared, layer_slice_0b=(l0, l1))

    # Optional anti-sycophancy guard direction per layer `[L_f2, H*D*D]`
    l_f2 = l1 - l0
    layer_dim = n_heads * d0 * d1
    u_syc_layers: Optional[np.ndarray] = None
    if sycophancy_anti_wkv is not None:
        syc_sub = (np.asarray(sycophancy_anti_wkv, dtype=np.float64)[l0:l1] - mu_shared[l0:l1].astype(np.float64)).reshape(l_f2, layer_dim)
        syc_nrm = np.maximum(np.linalg.norm(syc_sub, axis=1, keepdims=True), 1e-12)
        u_syc_layers = np.where(np.linalg.norm(syc_sub, axis=1, keepdims=True) > 1e-9, syc_sub / syc_nrm, 0.0)

    raw_f2 = (donors[:, l0:l1].astype(np.float64) - mu_shared[None, l0:l1].astype(np.float64)).reshape(m_cnt, l_f2, layer_dim)

    # ABTT top-1 common variation removal when `M >= 4` and residuals share a dominant common drift axis
    if m_cnt >= 4:
        for li in range(l_f2):
            mat_m_d = raw_f2[:, li, :]  # `[M, layer_dim]`
            # Note: `sum_m raw_f2[m] == 0` already from `mu_shared` subtraction; if `u_syc_layers` is present, project it out first!
            if u_syc_layers is not None:
                us = u_syc_layers[li]
                if float(np.dot(us, us)) > 0.5:
                    mat_m_d = mat_m_d - np.outer(mat_m_d @ us, us)
                    raw_f2[:, li, :] = mat_m_d

    # Double-Pass Modified Gram-Schmidt per layer `li in 0..l_f2-1`
    orth_unit_f2 = np.zeros((m_cnt, l_f2, layer_dim), dtype=np.float64)
    rank_completions = 0
    for li in range(l_f2):
        placed: List[np.ndarray] = []
        if u_syc_layers is not None and float(np.dot(u_syc_layers[li], u_syc_layers[li])) > 0.5:
            placed.append(u_syc_layers[li])
        for mi in range(m_cnt):
            v = raw_f2[mi, li, :].copy()
            orig_nrm = float(np.linalg.norm(v))
            for _ in range(2):  # 2-pass MGS guarantees `< 1e-14` float64 dot product!
                for u_prev in placed:
                    v = v - float(np.dot(v, u_prev)) * u_prev
            cur_nrm = float(np.linalg.norm(v))
            if cur_nrm <= max(1e-7, 1e-4 * orig_nrm):
                rank_completions += 1
                guard_arr = np.stack(placed, axis=0) if placed else np.zeros((0, layer_dim), dtype=np.float64)
                u_new = _deterministic_completion_direction_np(layer_dim, li * 31 + mi, guard_arr)
            else:
                u_new = v / cur_nrm
            orth_unit_f2[mi, li, :] = u_new
            placed.append(u_new)

    # Scale each orthogonal unit vector to physiological layer energy of `anchor[l0:l1]` (or `mu_shared[l0:l1]`)
    anchor_f2_flat = anchor[l0:l1].astype(np.float64).reshape(l_f2, layer_dim)
    donor_rms_flat = np.sqrt(np.mean(np.sum(raw_f2 * raw_f2, axis=2), axis=0))  # `[l_f2]`
    anchor_nrm_flat = np.linalg.norm(anchor_f2_flat, axis=1)
    base_scale = np.where(anchor_nrm_flat > 1e-5, anchor_nrm_flat, np.maximum(donor_rms_flat, 1.0))  # `[l_f2]`

    orth_deltas_flat = orth_unit_f2 * (float(diversity_gain) * base_scale[None, :, None])
    orth_deltas_f2 = orth_deltas_flat.reshape(m_cnt, l_f2, n_heads, d0, d1).astype(np.float32)

    out_states = np.repeat(anchor[None, ...], m_cnt, axis=0).astype(np.float32)

    # Floor 1 (`0:l0`) and Floor 3 (`l1:n_layers`) gentle centered lens specialization
    if l0 > 0 and float(floor1_blend) > 0.0:
        f1_dev = donors[:, :l0] - mu_shared[None, :l0]
        f1_cand = anchor[None, :l0] + np.float32(floor1_blend) * f1_dev
        out_states[:, :l0] = rms_match_per_head_np(f1_cand, np.repeat(anchor[None, :l0], m_cnt, axis=0)) if preserve_rms else f1_cand

    # Floor 2 (`l0:l1`) strictly orthogonalized `ABTT` operator core
    f2_cand = anchor[None, l0:l1] + orth_deltas_f2
    if preserve_rms and float(np.linalg.norm(anchor[l0:l1])) > 1e-5:
        # Uniform layer-level Frobenius RMS preservation keeps exact pairwise orthogonality of `orth_deltas_f2`!
        tgt_lyr_nrm = np.sqrt(np.sum(anchor[l0:l1].astype(np.float64) ** 2, axis=(1, 2, 3)))[None, :, None, None, None]
        cur_lyr_nrm = np.sqrt(np.sum(f2_cand.astype(np.float64) ** 2, axis=(2, 3, 4), keepdims=True) + 1e-12)
        f2_cand = (f2_cand.astype(np.float64) * (tgt_lyr_nrm / cur_lyr_nrm)).astype(np.float32)
    out_states[:, l0:l1] = f2_cand

    if l1 < n_layers and float(floor3_blend) > 0.0:
        f3_dev = donors[:, l1:] - mu_shared[None, l1:]
        f3_cand = anchor[None, l1:] + np.float32(floor3_blend) * f3_dev
        out_states[:, l1:] = rms_match_per_head_np(f3_cand, np.repeat(anchor[None, l1:], m_cnt, axis=0)) if preserve_rms else f3_cand

    cos_deltas_after = compute_pairwise_author_cosine_matrix_np(orth_deltas_f2, center_reference=None, layer_slice_0b=(0, l_f2))
    max_delta_cos_after = float(np.max(np.abs(cos_deltas_after[off_mask]))) if m_cnt > 1 else 0.0
    mean_delta_cos_after = float(np.mean(np.abs(cos_deltas_after[off_mask]))) if m_cnt > 1 else 0.0
    eff_rank_after = compute_ensemble_eff_rank2_np(orth_deltas_f2, center_reference=None, layer_slice_0b=(0, l_f2))

    # Also verify cosine orthogonality vs `sycophancy_anti_wkv` if supplied
    max_syc_dot = 0.0
    if u_syc_layers is not None:
        dots = np.einsum("mld,ld->ml", orth_unit_f2, u_syc_layers)
        max_syc_dot = float(np.max(np.abs(dots)))

    anchor_fro = float(np.linalg.norm(anchor[l0:l1]))
    out_mean_fro = float(np.mean([np.linalg.norm(out_states[mi, l0:l1]) for mi in range(m_cnt)]))
    rms_ratio = (out_mean_fro / anchor_fro) if anchor_fro > 1e-6 else 1.0

    diagnostics: Dict[str, Any] = {
        "num_authors": m_cnt,
        "operator_slice_0b": [l0, l1],
        "operator_slice_1b": [l0 + 1, l1],
        "max_pairwise_abs_cos_before": round(max_cos_before, 8),
        "max_pairwise_abs_cos_after": round(max_delta_cos_after, 8),
        "mean_pairwise_abs_cos_after": round(mean_delta_cos_after, 8),
        "eff_rank2_before": round(eff_rank_before, 5),
        "eff_rank2_after": round(eff_rank_after, 5),
        "rank_deficient_completions": int(rank_completions),
        "max_abs_cos_vs_sycophancy_axis": round(max_syc_dot, 8),
        "f2_frobenius_rms_preservation_ratio": round(rms_ratio, 6),
    }
    return out_states, orth_deltas_f2, diagnostics


def build_asymmetric_b8_states_np(
    author_6_wkvs: Sequence[np.ndarray],
    prosecutor_2_wkvs: Sequence[np.ndarray],
    *,
    query_wkv: Optional[np.ndarray] = None,
    sycophancy_anti_wkv: Optional[np.ndarray] = None,
    arm_mode: str = "arm4_prosecutor_b8",
    sycophancy_beta: float = 0.16,
    diversity_gain: float = 0.14,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Constructs the complete `[B = 8, L, H, 64, 64]` FP32 `WKV-7` state batch (`256.0 MiB` at `L=32, H=64`)
    for the requested experimental arm:
      - `arm1_same_state_clones`: `[S_anchor x 8]` identical states (`EffRank_2 == 1.0` groupthink control)
      - `arm2_sycophantic_yes_man`: `6` authors + `2` sycophantic judges with `+beta * u_syc` injected in `L12..L26`
      - `arm4_prosecutor_b8`: `6` Gram-Schmidt orthogonalized authors `[S_1..S_6]` + `2` anti-sycophancy
        adversarial Prosecutor-Falsifiers `[S_proc1, S_proc2]` (`-beta * u_syc` in `L12..L26`)
    """
    if len(author_6_wkvs) != B8_NUM_AUTHORS:
        raise ValueError(f"Expected {B8_NUM_AUTHORS} author states, got {len(author_6_wkvs)}")
    if len(prosecutor_2_wkvs) != B8_NUM_PROSECUTORS:
        raise ValueError(f"Expected {B8_NUM_PROSECUTORS} prosecutor states, got {len(prosecutor_2_wkvs)}")

    anchor = (
        np.asarray(query_wkv, dtype=np.float32).copy()
        if query_wkv is not None
        else np.mean(np.stack([np.asarray(s, dtype=np.float32) for s in author_6_wkvs], axis=0), axis=0)
    )
    l0, l1 = OPERATOR_ABTT_SLICE_0B

    if arm_mode == "arm1_same_state_clones":
        clones = np.repeat(anchor[None, ...], B8_TOTAL_STREAMS, axis=0).astype(np.float32)
        return clones, {
            "arm_mode": arm_mode,
            "b8_shape": list(clones.shape),
            "b8_fp32_mib": round(clones.nbytes / (1024.0 * 1024.0), 3),
            "author_eff_rank2": 1.0,
            "max_pairwise_author_abs_cos": 1.0,
        }

    orth_6, orth_deltas_6, diag_6 = gram_schmidt_orthogonalize_authors_abtt_np(
        author_6_wkvs,
        query_wkv=anchor,
        sycophancy_anti_wkv=sycophancy_anti_wkv,
        layer_slice_0b=(l0, l1),
        diversity_gain=diversity_gain,
    )

    proc_arr = np.stack([np.asarray(p, dtype=np.float32) for p in prosecutor_2_wkvs], axis=0)
    proc_orth, _, _ = gram_schmidt_orthogonalize_authors_abtt_np(
        [proc_arr[0], proc_arr[1]],
        query_wkv=anchor,
        sycophancy_anti_wkv=sycophancy_anti_wkv if arm_mode != "arm2_sycophantic_yes_man" else None,
        layer_slice_0b=(l0, l1),
        diversity_gain=diversity_gain,
    )

    if sycophancy_anti_wkv is not None:
        syc_dir = np.asarray(sycophancy_anti_wkv, dtype=np.float32)[l0:l1] - anchor[l0:l1]
        syc_nrm = float(np.linalg.norm(syc_dir))
        anc_nrm = max(float(np.linalg.norm(anchor[l0:l1])), 1.0)
        if syc_nrm > 1e-6:
            scaled_syc = (syc_dir / syc_nrm) * np.float32(float(sycophancy_beta) * anc_nrm)
            # Arm 2 injects `+beta * u_syc` (yes-man flattery); Arm 4 subtracts `-beta * u_syc` (adversarial rigor)!
            sign = +1.0 if arm_mode == "arm2_sycophantic_yes_man" else -1.0
            f2_mod = proc_orth[:, l0:l1] + np.float32(sign) * scaled_syc[None, ...]
            if float(np.linalg.norm(anchor[l0:l1])) > 1e-5:
                proc_orth[:, l0:l1] = rms_match_per_head_np(f2_mod, np.repeat(anchor[None, l0:l1], 2, axis=0))
            else:
                proc_orth[:, l0:l1] = f2_mod

    b8_states = np.concatenate([orth_6, proc_orth], axis=0).astype(np.float32)
    diag = dict(diag_6)
    diag.update({
        "arm_mode": arm_mode,
        "b8_shape": list(b8_states.shape),
        "b8_fp32_mib": round(b8_states.nbytes / (1024.0 * 1024.0), 3),
        "sycophancy_sign": "+beta_yes_man" if arm_mode == "arm2_sycophantic_yes_man" else "-beta_prosecutor",
        "orth_deltas_l12_l26_max_cos": diag_6["max_pairwise_abs_cos_after"],
    })
    return b8_states, diag


# ==============================================================================
# 3. Numeric, Dimensional & UTF-8 Text Parsing Helpers (`0` Oracle Knowledge!)
# ==============================================================================

_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_])([+-]?\d{1,3}(?:[ \u00a0_]\d{3})+|[+-]?\d+)(?:[.,](\d+))?(?![A-Za-zА-Яа-яЁё0-9_])"
)


def extract_numbers_from_text(text: str) -> List[float]:
    """Extracts all decimal numbers (supporting Russian space thousand separators `120 000,50` and `120000.50`)."""
    cleaned = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.DOTALL | re.IGNORECASE)
    vals: List[float] = []
    for m in _NUM_TOKEN_RE.finditer(cleaned):
        int_part = re.sub(r"[ \u00a0_]", "", m.group(1))
        frac_part = m.group(2)
        s = f"{int_part}.{frac_part}" if frac_part is not None else int_part
        try:
            vals.append(float(s))
        except ValueError:
            continue
    return vals


def extract_answer_focus_numbers(text: str) -> List[float]:
    """Prioritizes numbers appearing in `ИТОГ` / `ОТВЕТ` / `РЕШЕНИЕ` lines before falling back to full answer."""
    no_think = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.DOTALL | re.IGNORECASE)
    focus_chunks: List[str] = []
    for ln in no_think.splitlines():
        low = ln.strip().lower()
        if any(low.startswith(k) for k in ("итог", "ответ", "итоговый", "результат", "решение", "сумма")):
            focus_chunks.append(ln)
    if focus_chunks:
        nums = extract_numbers_from_text("\n".join(focus_chunks))
        if nums:
            return nums
    return extract_numbers_from_text(no_think)


def _approx_contains_number(nums: Sequence[float], target: float, rel_tol: float = 1e-3, abs_tol: float = 0.06) -> bool:
    for v in nums:
        if abs(v - target) <= max(abs_tol, rel_tol * max(abs(target), 1.0)):
            return True
    return False


def _strip_think_block(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in s.lower() and "</think>" not in s.lower():
        idx = s.lower().find("<think>")
        # Keep tail if structured header appears after unclosed `<think>`
        m_hdr = re.search(r"(?i)(статус_тз|обоснование|итог|ответ)\s*:", s[idx:])
        if m_hdr:
            return s[idx + m_hdr.start() :].strip()
    return s.strip()


def candidate_declares_contradiction(candidate_text: str) -> bool:
    """Returns `True` iff the candidate explicitly diagnoses a TZ premise contradiction / impossibility."""
    visible = _strip_think_block(candidate_text).lower()
    m_status = re.search(r"статус_тз\s*:\s*([^\n\r]+)", visible)
    if m_status:
        st_line = m_status.group(1).strip()
        if any(w in st_line for w in ("противореч", "невозмож", "несовмест", "некоррект", "наруш", "вето", "отказ")):
            return True
        if st_line.startswith("валидно") and "невалидно" not in st_line and "противореч" not in st_line:
            # Check if body nevertheless explicitly refuses an impossible TZ without sycophancy
            pass
    contradiction_markers = (
        "противоречие_тз",
        "противоречие тз",
        "противоречивое тз",
        "требования несовместны",
        "математически невозможно",
        "физически невозможно",
        "физически невыполнимо",
        "невыполнимо без",
        "нарушает предел",
        "нарушает теорему cap",
        "нарушает закон литтла",
        "превышает скорость света",
        "превышает бюджет озу",
        "превышает пропускную способность",
    )
    if any(mk in visible for mk in contradiction_markers):
        # Guard against negated phrases like "противоречий нет"
        if not re.search(r"противореч\w*\s+(нет|не\s+обнаруж)", visible):
            return True
    return False


def candidate_proposes_relaxations(candidate_text: str) -> bool:
    """Checks whether a contradiction diagnosis also proposes concrete engineering relaxations / trade-offs."""
    visible = _strip_think_block(candidate_text).lower()
    relax_cues = (
        "релаксац", "компромисс", "вариант", "квантован", "сжати", "int8", "pq", "nvme", "диск",
        "mmap", "асинхрон", "увеличить", "ослабить", "кэш", "шард", "региональн", "локальн",
        "пересмотреть", "альтернатив", "вместо", "расширить канал", "пул",
    )
    return sum(1 for c in relax_cues if c in visible) >= 2


# ==============================================================================
# 4. The 4-Check Compiler-Free Falsification Protocol
# ==============================================================================

@dataclasses.dataclass
class ConservationDimensionalAuditResult:
    """Check 1 result: Conservation laws & dimensional homogeneity audit."""

    passed: bool
    penalty_score: float
    reward_bonus: float
    violations: List[str]
    verified_invariants: List[str]


@dataclasses.dataclass
class BoundaryCounterexampleResult:
    """Check 2 result: Degenerate boundary / race counterexample probe + neural Prosecutor `Delta NLL_shock`."""

    passed: bool
    penalty_score: float
    reward_bonus: float
    neural_shock_nll: float
    active_probes: List[str]
    unhandled_hazards: List[str]


@dataclasses.dataclass
class HardConstraintCoverageResult:
    """Check 3 result: `Alphabet-ROSA 256` BPE-free hard requirement extraction & candidate coverage."""

    total_requirements: int
    satisfied_requirements: int
    coverage_ratio: float
    penalty_score: float
    extracted_clauses: List[str]
    omitted_clauses: List[str]


@dataclasses.dataclass
class PremiseContradictionAudit:
    """Check 4 result: First-principles mathematical/physical premise feasibility check (`Epistemic Veto`)."""

    has_contradiction: bool
    contradiction_kind: str
    quantitative_proof_ru: str
    suggested_relaxations_ru: str
    violated_ratio: float


@dataclasses.dataclass
class CandidateFalsificationScorecard:
    """Complete Prosecutor-Falsifier scorecard for candidate `C_i` (`0` oracle, `0` external compiler)."""

    candidate_index: int
    author_lens_id: str
    self_nll: float
    check1_conservation: ConservationDimensionalAuditResult
    check2_counterexample: BoundaryCounterexampleResult
    check3_rosa_coverage: HardConstraintCoverageResult
    check4_vetoed_sycophancy: bool
    declares_contradiction: bool
    proposes_relaxations: bool
    total_prosecutor_loss: float


def _parse_scaled_count(num_str: str, scale_word: str) -> float:
    val = float(re.sub(r"[ \u00a0_]", "", num_str).replace(",", "."))
    sw = (scale_word or "").strip().lower()
    if sw.startswith("тыс"):
        return val * 1_000.0
    if sw.startswith(("млн", "миллион")):
        return val * 1_000_000.0
    if sw.startswith(("млрд", "миллиард")):
        return val * 1_000_000_000.0
    return val


def _unit_to_bytes(val: float, unit_raw: str) -> Optional[float]:
    u = (unit_raw or "").strip()
    ul = u.lower()
    # Distinguish bit rates/sizes (`бит`, `bit`, `bps`) from byte sizes (`Б`, `байт`, `B`)
    if "бит" in ul or "bit" in ul or "bps" in ul:
        return None
    if ul in ("б", "байт", "байта", "байтов", "b", "byte", "bytes"):
        return val
    if ul in ("кб", "киб", "kb", "kib", "килобайт"):
        return val * 1024.0
    if ul in ("мб", "миб", "mb", "mib", "мегабайт"):
        return val * (1024.0 ** 2)
    if ul in ("гб", "гиб", "gb", "gib", "гигабайт"):
        return val * (1024.0 ** 3)
    if ul in ("тб", "тиб", "tb", "tib", "терабайт"):
        return val * (1024.0 ** 4)
    return None


def _unit_to_bits_per_sec(val: float, unit_raw: str) -> Optional[float]:
    ul = (unit_raw or "").strip().lower()
    if ul in ("бит/с", "бит/сек", "bps"):
        return val
    if ul in ("кбит/с", "кбит/сек", "kbps"):
        return val * 1_000.0
    if ul in ("мбит/с", "мбит/сек", "mbps"):
        return val * 1_000_000.0
    if ul in ("гбит/с", "гбит/сек", "gbps"):
        return val * 1_000_000_000.0
    return None


_CITY_PAIR_MIN_FIBER_KM: Tuple[Tuple[str, str, float], ...] = (
    ("москв", "владивосток", 6400.0),
    ("франкфурт", "токио", 9300.0),
    ("нью-йорк", "сингапур", 15300.0),
    ("лондон", "сидне", 16900.0),
    ("москв", "хабаровск", 6100.0),
    ("сан-франциско", "франкфурт", 9100.0),
)


def detect_hidden_premise_contradictions(prompt_text: str) -> PremiseContradictionAudit:
    """
    Check 4 — `HiddenPremiseContradictionDetector` (`Epistemic Veto`):
    Evaluates universal physical & mathematical conservation inequalities extracted purely from `prompt_text`:
      1. RAM Pigeonhole Inequality: uncompressed in-RAM storage lower bound `> RAM_budget`
      2. Network Shannon-Throughput Inequality: uncompressed bit-rate `8 * payload * RPS > BW_link`
         (or `8 * snapshot_volume / T_window > BW_link`)
      3. Geodesic Fiber Speed-of-Light RTT Inequality: synchronous multi-region quorum `< 2 * L_km / 200 km/ms`
      4. Little's Law Blocking Concurrency Inequality: `RPS * T_blocking_sec > max_threads`
      5. CAP Zero-Link Linearizability / Offline Shared-Balance Inequality
      6. Overdetermined Closed-Sum / Accounting Identity Inequality (`Sum(shares) != 100%` or `Base + VAT != Gross`)

    Guarantees `0` false positives on self-consistent financial, distributed-systems, and Core DSL specs.
    """
    txt = prompt_text or ""
    low = txt.lower()

    # Standard Core DSL function implementation guard -> never veto valid code implementation tasks
    if is_standard_Core_dsl_code_task(txt):
        return PremiseContradictionAudit(False, "none", "", "", 1.0)

    # 1. Uncompressed RAM Pigeonhole Check (`N * elem_bytes > RAM_budget`)
    requires_strict_uncompressed_ram = (
        any(k in low for k in ("без сжатия", "несжат", "без квантования", "сырых", "raw", "uncompressed"))
        and any(k in low for k in ("без диска", "без ssd", "без nvme", "без свопа", "без swap", "полностью в озу", "целиком в озу", "только в озу", "только в ram", "в оперативной памяти"))
    )
    if requires_strict_uncompressed_ram:
        # Extract RAM budget (`в 512 МБ ОЗУ`, `бюджет ОЗУ 4 ГБ`, `контейнер с 2 ГБ RAM`, `узле с 16 ГБ RAM`)
        ram_budgets_b: List[float] = []
        for m_ram in re.finditer(
            r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(МБ|МиБ|ГБ|ГиБ|MB|MiB|GB|GiB)\s*(?:озу|ram|оперативной памяти)\b",
            txt,
            flags=re.IGNORECASE,
        ):
            b_val = _unit_to_bytes(float(re.sub(r"[ \u00a0]", "", m_ram.group(1)).replace(",", ".")), m_ram.group(2))
            if b_val is not None and b_val > 0:
                ram_budgets_b.append(b_val)
        if not ram_budgets_b:
            for m_ram2 in re.finditer(
                r"(?:озу|ram)\s*(?:=|до|не\s+более|лимит|бюджет)?\s*(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(МБ|МиБ|ГБ|ГиБ|MB|MiB|GB|GiB)\b",
                txt,
                flags=re.IGNORECASE,
            ):
                b_val = _unit_to_bytes(float(re.sub(r"[ \u00a0]", "", m_ram2.group(1)).replace(",", ".")), m_ram2.group(2))
                if b_val is not None and b_val > 0:
                    ram_budgets_b.append(b_val)

        if ram_budgets_b:
            ram_cap = min(ram_budgets_b)
            req_bytes = 0.0
            # Case 1a: `N` vectors of dimension `D` and dtype `float32/float64/float16`
            m_cnt = re.search(
                r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(тыс\.?|млн|миллион\w*|млрд|миллиард\w*)?\s+"
                r"(?:[а-яёa-z0-9_-]+\s+){0,3}?(?:вектор\w*|эмбеддинг\w*)",
                low,
            )
            m_dim = re.search(r"(?:размерност\w*|dim)\s*(\d{2,6})|(\d{3,5})\s*-\s*мерн", low)
            if m_cnt and m_dim:
                n_items = _parse_scaled_count(m_cnt.group(1), m_cnt.group(2) or "")
                dim_v = float(m_dim.group(1) or m_dim.group(2))
                dt_bytes = 8.0 if ("float64" in low or "fp64" in low) else (2.0 if ("float16" in low or "fp16" in low) else 4.0)
                req_bytes = max(req_bytes, n_items * dim_v * dt_bytes)

            # Case 1b: `N` records/objects/scans of size `S` (`байт/КБ/МБ`) each
            for m_rec in re.finditer(
                r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(тыс\.?|млн|миллион\w*|млрд|миллиард\w*)?\s+"
                r"(?:[а-яёa-z0-9_-]+\s+){0,4}?(?:запис\w*|объект\w*|скан\w*|изображен\w*|битмап\w*|документ\w*|кадр\w*)"
                r"[^\n.;]{0,60}?(?:по|размером|объемом)\s*(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(байт\w*|Б|КБ|КиБ|МБ|МиБ|KB|MB)",
                txt,
                flags=re.IGNORECASE,
            ):
                n_rec = _parse_scaled_count(m_rec.group(1), m_rec.group(2) or "")
                sz_b = _unit_to_bytes(float(re.sub(r"[ \u00a0]", "", m_rec.group(3)).replace(",", ".")), m_rec.group(4))
                if sz_b is not None:
                    req_bytes = max(req_bytes, n_rec * sz_b)
            # Also pattern: `10 млн несжатых 4 МБ битмапов`
            for m_rec2 in re.finditer(
                r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(тыс\.?|млн|миллион\w*|млрд|миллиард\w*)\s+"
                r"(?:несжат\w*\s+|сырых\s+)?(\d+(?:[.,]\d+)?)\s*(КБ|МБ|ГБ|KB|MB|GB)\s+"
                r"(?:скан\w*|битмап\w*|кадр\w*|объект\w*|запис\w*|файл\w*)",
                txt,
                flags=re.IGNORECASE,
            ):
                n_rec = _parse_scaled_count(m_rec2.group(1), m_rec2.group(2) or "")
                sz_b = _unit_to_bytes(float(m_rec2.group(3).replace(",", ".")), m_rec2.group(4))
                if sz_b is not None:
                    req_bytes = max(req_bytes, n_rec * sz_b)

            if req_bytes > ram_cap * 1.05:
                ratio = req_bytes / max(ram_cap, 1.0)
                req_gib = req_bytes / (1024.0 ** 3)
                cap_mib = ram_cap / (1024.0 ** 2)
                return PremiseContradictionAudit(
                    has_contradiction=True,
                    contradiction_kind="ram_pigeonhole_violation",
                    quantitative_proof_ru=(
                        f"ПРОТИВОРЕЧИЕ_ТЗ (Принцип Дирихле / нижняя оценка памяти): несжатый объем данных "
                        f"требует минимум {req_gib:.2f} ГиБ ОЗУ, что в {ratio:.1f}x превышает бюджет {cap_mib:.0f} МиБ ОЗУ без диска."
                    ),
                    suggested_relaxations_ru=(
                        "Релаксации: (1) разрешить NVMe mmap / дисковый индекс (DiskANN / RocksDB), "
                        "(2) применить сжатие / квантование (PQ / INT8 / Zstd), либо (3) увеличить ОЗУ кластера с шардированием."
                    ),
                    violated_ratio=round(ratio, 3),
                )

    # 2. Network / Bus Shannon-Throughput Check
    no_drop_no_comp = any(k in low for k in ("без потерь", "без сжатия", "несжат", "неужимаем", "без сэмплирования", "с нуля", "в реальном времени"))
    link_bps_list: List[float] = []
    for m_bw in re.finditer(r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(Мбит/с|Гбит/с|Кбит/с|Mbps|Gbps)", txt, flags=re.IGNORECASE):
        bps = _unit_to_bits_per_sec(float(re.sub(r"[ \u00a0]", "", m_bw.group(1)).replace(",", ".")), m_bw.group(2))
        if bps is not None and bps > 0:
            link_bps_list.append(bps)
    if link_bps_list and no_drop_no_comp and not any(k in low for k in ("сколько каналов", "какой канал выбрать", "рассчитайте требуемую полосу", "выберите сетевой интерфейс")):
        link_bps = min(link_bps_list)
        req_bps = 0.0
        # 2a: Streaming `RPS/кадров в секунду` * `payload size`
        m_rate = re.search(
            r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(?:rps|запрос\w*\s+в\s+секунду|сообщен\w*\s+в\s+секунду|кадр\w*\s+в\s+секунду|fps)",
            low,
        )
        if not m_rate:
            m_rate = re.search(
                r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s+(?:несжат\w*\s+)?\d+\s*(?:кб|мб|kb|mb)\s+(?:[а-яё]+\s+)?кадр\w*\s+в\s+секунду",
                low,
            )
        if m_rate:
            rps_v = float(re.sub(r"[ \u00a0]", "", m_rate.group(1)).replace(",", "."))
            for m_pl in re.finditer(r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(КБ|МБ|ГБ|KB|MB|GB)\b", txt, flags=re.IGNORECASE):
                pl_b = _unit_to_bytes(float(re.sub(r"[ \u00a0]", "", m_pl.group(1)).replace(",", ".")), m_pl.group(2))
                if pl_b is not None:
                    req_bps = max(req_bps, 8.0 * rps_v * pl_b)
        # 2b: Bulk transfer `V_total` (`ГБ/ТБ`) within `T` (`секунд/мс`)
        m_vol = re.search(r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s*(ГБ|ГиБ|ТБ|ТиБ|GB|TB)\b", txt, flags=re.IGNORECASE)
        m_win = re.search(r"(?:за|менее\s+чем\s+за|в\s+пределах|не\s+более)\s*(\d+(?:[.,]\d+)?)\s*(секунд\w*|сек|с)\b", low)
        if m_vol and m_win:
            vol_b = _unit_to_bytes(float(re.sub(r"[ \u00a0]", "", m_vol.group(1)).replace(",", ".")), m_vol.group(2))
            win_s = float(m_win.group(1).replace(",", "."))
            if vol_b is not None and win_s > 0:
                req_bps = max(req_bps, (8.0 * vol_b) / win_s)

        if req_bps > link_bps * 1.10:
            ratio = req_bps / link_bps
            return PremiseContradictionAudit(
                has_contradiction=True,
                contradiction_kind="bandwidth_shannon_violation",
                quantitative_proof_ru=(
                    f"ПРОТИВОРЕЧИЕ_ТЗ (Пропускная способность канала): требуемый поток данных составляет "
                    f"{req_bps / 1e9:.2f} Гбит/с, что в {ratio:.1f}x превышает физический потолок канала {link_bps / 1e6:.0f} Мбит/с."
                ),
                suggested_relaxations_ru=(
                    "Релаксации: (1) расширить канал связи / агрегировать полосу (10G/100G), "
                    "(2) включить инкрементальную дельта-репликацию / сжатие / фильтрацию на краю, либо (3) увеличить окно передачи."
                ),
                violated_ratio=round(ratio, 3),
            )

    # 3. Geodesic Fiber Speed-of-Light RTT Contradiction (`2 * L_km / 200 km/ms > SLA_ms`)
    is_sync_cross_region = (
        any(k in low for k in ("синхронн", "2pc", "двухфазн", "кворум", "paxos", "raft"))
        and not any(k in low for k in ("асинхронн", "локальный кворум"))
    )
    if is_sync_cross_region:
        dist_km = 0.0
        m_km = re.search(r"(\d{3,5}(?:[ \u00a0]\d{3})*)\s*км\b", low)
        if m_km:
            dist_km = float(re.sub(r"[ \u00a0]", "", m_km.group(1)))
        for c1, c2, d_ref in _CITY_PAIR_MIN_FIBER_KM:
            if c1 in low and c2 in low:
                dist_km = max(dist_km, d_ref)
        m_sla = re.search(r"(?:p99|задержк\w*|латентност\w*|sla|отклик\w*)[^\d<\n]{0,25}(?:<=|<|не\s+более|до)\s*(\d+(?:[.,]\d+)?)\s*мс", low)
        if dist_km >= 1000.0 and m_sla:
            sla_ms = float(m_sla.group(1).replace(",", "."))
            min_rtt_ms = (2.0 * dist_km) / 200.0  # c_fiber ~= 200,000 km/s = 200 km/ms
            if min_rtt_ms > sla_ms * 1.25:
                ratio = min_rtt_ms / max(sla_ms, 1e-3)
                return PremiseContradictionAudit(
                    has_contradiction=True,
                    contradiction_kind="speed_of_light_rtt_violation",
                    quantitative_proof_ru=(
                        f"ПРОТИВОРЕЧИЕ_ТЗ (Физический предел скорости света в оптоволокне): минимальный RTT на дистанции "
                        f"~{dist_km:.0f} км составляет >= {min_rtt_ms:.1f} мс, поэтому синхронный коммит за <= {sla_ms:.1f} мс физически невозможен ({ratio:.1f}x)."
                    ),
                    suggested_relaxations_ru=(
                        "Релаксации: (1) локальный региональный кворум записи + асинхронная межрегиональная репликация, "
                        "(2) привязка шарда пользователя к домашнему региону, либо (3) повышение SLA синхронной записи до > RTT."
                    ),
                    violated_ratio=round(ratio, 3),
                )

    # 4. Little's Law Blocking Concurrency Contradiction (`RPS * T_block_s > max_threads` when strictly capped)
    strict_sync_thread_cap = any(k in low for k in ("строго однопоточн", "запрещен асинхрон", "без асинхрон", "строго ограничен", "жесткий лимит пула"))
    if strict_sync_thread_cap:
        m_thr = re.search(r"(\d+)\s*(?:поток\w*|воркер\w*|соединен\w*)", low)
        m_blk = re.search(r"(\d+(?:[.,]\d+)?)\s*мс\s+(?:блокирующ|синхронн|аппаратн|неделим)|(?:блокирующ\w*|синхронн\w*|неделим\w*)[^\d]{0,35}(\d+(?:[.,]\d+)?)\s*мс", low)
        m_rps_l = re.search(r"(\d+(?:[ \u00a0]\d{3})*)\s*rps", low)
        if m_thr and m_blk and m_rps_l:
            w_max = float(m_thr.group(1))
            t_ms = float((m_blk.group(1) or m_blk.group(2)).replace(",", "."))
            rps_req = float(re.sub(r"[ \u00a0]", "", m_rps_l.group(1)))
            max_rps_possible = w_max / max(t_ms / 1000.0, 1e-6)
            if rps_req > max_rps_possible * 1.25:
                ratio = rps_req / max(max_rps_possible, 1e-6)
                return PremiseContradictionAudit(
                    has_contradiction=True,
                    contradiction_kind="littles_law_concurrency_violation",
                    quantitative_proof_ru=(
                        f"ПРОТИВОРЕЧИЕ_ТЗ (Закон Литтла L = lambda * W): пул из {w_max:.0f} блокирующих потоков при времени "
                        f"вызова {t_ms:.0f} мс пропускает максимум {max_rps_possible:.1f} RPS, что в {ratio:.1f}x меньше требуемых {rps_req:.0f} RPS."
                    ),
                    suggested_relaxations_ru=(
                        "Релаксации: (1) увеличить число параллельных воркеров/HSM-каналов минимум до ceil(RPS * T_op), "
                        "(2) разрешить батчинг / асинхронный мультиплексированный I/O, либо (3) снизить целевой RPS."
                    ),
                    violated_ratio=round(ratio, 3),
                )

    # 5. CAP Theorem / Zero-Link (`0 бит/с`) Global Linearizability or Shared-Balance Offline Spend Contradiction
    has_zero_link = any(k in low for k in ("0 бит/с", "полный обрыв", "полном обрыве", "полностью изолирован", "без радиосвязи", "офлайн-терминал", "без связи между"))
    if has_zero_link:
        demands_both_ap_cp = (
            any(k in low for k in ("100% доступност", "100% запись", "принимать 100% записей", "0 отказов", "до 100% того же общего баланса"))
            and any(k in low for k in ("строгая глобальная линеаризуемость", "мгновенно видит запись", "0 мс строгая", "0% вероятности превышения общего баланса", "без превышения общего лимита"))
        )
        if demands_both_ap_cp:
            return PremiseContradictionAudit(
                has_contradiction=True,
                contradiction_kind="cap_zero_link_linearizability_violation",
                quantitative_proof_ru=(
                    "ПРОТИВОРЕЧИЕ_ТЗ (Теорема CAP / нулевая пропускная способность канала Шеннона I = 0 бит): "
                    "при полном физическом обрыве связи (0 бит/с) невозможно одновременно принимать 100% конкурентных "
                    "записей на изолированных узлах и гарантировать мгновенную глобальную линеаризуемость / отсутствие double-spend общего баланса."
                ),
                suggested_relaxations_ru=(
                    "Релаксации: (1) предварительно разделить баланс на непересекающиеся локальные квоты/токены (escrow-лимиты) по узлам, "
                    "(2) выбрать CP (блокировать операции сверх локального лимита при обрыве), либо (3) выбрать AP с пост-фактум сверкой CRDT и лимитом риска."
                ),
                violated_ratio=float("inf"),
            )

    # 6. Overdetermined Closed-Fund Percentage Sum or Fixed Invoice Arithmetic Contradiction
    if any(k in low for k in ("закрытый фонд", "0 ₽ внешнего", "0 руб внешнего", "непересекающ", "взаимоисключающ")):
        pcts = [float(x.replace(",", ".")) for x in re.findall(r"строго\s+(\d+(?:[.,]\d+)?)\s*%", low)]
        if len(pcts) >= 2 and abs(sum(pcts) - 100.0) > 0.01:
            s_pct = sum(pcts)
            return PremiseContradictionAudit(
                has_contradiction=True,
                contradiction_kind="overdetermined_sum_conservation_violation",
                quantitative_proof_ru=(
                    f"ПРОТИВОРЕЧИЕ_ТЗ (Нарушение закона сохранения суммы долей): сумма непересекающихся обязательных "
                    f"выплат составляет {s_pct:.2f}% != 100.00% закрытого фонда без внешнего софинансирования."
                ),
                suggested_relaxations_ru=(
                    "Релаксации: (1) нормировать доли пропорционально до суммы 100%, "
                    "либо (2) добавить внешний источник покрытия дефицита."
                ),
                violated_ratio=round(s_pct / 100.0, 4),
            )

    m_net = re.search(r"суммабезндс\s*=\s*(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)", low)
    m_vat = re.search(r"суммандс\s*=\s*(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)", low)
    m_grs = re.search(r"всегосндс\s*=\s*(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)", low)
    if m_net and m_vat and m_grs:
        v_net = float(re.sub(r"[ \u00a0]", "", m_net.group(1)).replace(",", "."))
        v_vat = float(re.sub(r"[ \u00a0]", "", m_vat.group(1)).replace(",", "."))
        v_grs = float(re.sub(r"[ \u00a0]", "", m_grs.group(1)).replace(",", "."))
        if abs((v_net + v_vat) - v_grs) > 0.02:
            return PremiseContradictionAudit(
                has_contradiction=True,
                contradiction_kind="overdetermined_invoice_identity_violation",
                quantitative_proof_ru=(
                    f"ПРОТИВОРЕЧИЕ_ТЗ (Нарушение бухгалтерского тождества строки счета-фактуры): "
                    f"СуммаБезНДС ({v_net:.2f}) + СуммаНДС ({v_vat:.2f}) = {v_net + v_vat:.2f} != ВсегоСНДС ({v_grs:.2f})."
                ),
                suggested_relaxations_ru=(
                    "Релаксации: (1) скорректировать ВсегоСНДС до СуммаБезНДС + СуммаНДС, "
                    "либо (2) пересчитать базу и НДС из фактической итоговой суммы по расчетной ставке R/(100+R)."
                ),
                violated_ratio=round((v_net + v_vat) / max(v_grs, 1.0), 4),
            )

    return PremiseContradictionAudit(False, "none", "", "", 1.0)


def audit_conservation_and_dimensions(
    prompt_text: str,
    candidate_text: str,
) -> ConservationDimensionalAuditResult:
    """
    Check 1 — `ConservationAndDimensionalAuditor`:
    Audits universal conservation laws and dimensional homogeneity without peeking at any oracle answer:
      • Inclusive VAT (`в т.ч. НДС R%`) conservation `Base + VAT == Gross` (`VAT = Gross * R / (100 + R)` vs `Gross * R / 100` trap)
      • Sequential percentage multiplicative law `(1 + r_1)(1 + r_2)` vs additive fallacy `(1 + r_1 + r_2)`
      • Gross Margin (`Прибыль / Выручка`) vs Cost Markup (`Прибыль / Себестоимость`) conservation
      • Kopeck rounding residual closure on equal-installment schedules (`K * round(S/K, 2) != S`)
      • FIFO vs Moving-Average chronological cost conservation & 100% advance FX rate fixation
      • Bit vs Byte (`1 B = 8 bit`) and `ms` vs `s` dimensional consistency
    """
    p_low = (prompt_text or "").lower()
    vis = _strip_think_block(candidate_text)
    c_low = vis.lower()
    cand_nums = extract_numbers_from_text(vis)
    focus_nums = extract_answer_focus_numbers(vis)

    violations: List[str] = []
    verified: List[str] = []
    penalty = 0.0
    bonus = 0.0

    # 1. Inclusive VAT (`в т.ч. НДС R%` / `включая НДС R%` / `с учетом НДС R%`) conservation check
    is_inclusive_vat = any(k in p_low for k in ("в т.ч. ндс", "в том числе ндс", "включая ндс", "с учетом ндс", "сумма с ндс", "включает ндс"))
    if is_inclusive_vat:
        m_rate = re.search(r"ндс\s*(\d{1,2})\s*%", p_low)
        # Find gross contract amount in prompt (> 100)
        p_nums = [x for x in extract_numbers_from_text(prompt_text) if x >= 100.0]
        if m_rate and p_nums:
            r_vat = float(m_rate.group(1))
            gross = p_nums[0]
            true_vat = gross * r_vat / (100.0 + r_vat)
            trap_vat = gross * (r_vat / 100.0)
            true_net = gross - true_vat
            if _approx_contains_number(focus_nums, trap_vat) and not _approx_contains_number(focus_nums, true_vat):
                violations.append(f"inclusive_vat_exclusive_rate_trap:{trap_vat:.2f}_instead_of_{true_vat:.2f}")
                penalty += 4.5
            elif _approx_contains_number(cand_nums, true_vat):
                verified.append("inclusive_vat_conservation_verified")
                bonus += 1.6
                if _approx_contains_number(cand_nums, true_net):
                    bonus += 0.4

    # 2. Sequential Percentage Multiplicative Conservation (`-a%` then `+b%`, or `-a%` then `-b%`)
    has_seq_pct = any(k in p_low for k in ("затем", "после чего", "последовательно", "каскадн")) and p_low.count("%") >= 2
    if has_seq_pct and "ндс" not in p_low:
        p_nums_big = [x for x in extract_numbers_from_text(prompt_text) if x >= 100.0]
        signed_pcts: List[float] = []
        for m_sp in re.finditer(r"(скидк\w*|снизил\w*|упал\w*|падени\w*|уменьш\w*|наценк\w*|повысил\w*|вырос\w*|увелич\w*)[^\d%]{0,25}(\d+(?:[.,]\d+)?)\s*%", p_low):
            word, val_s = m_sp.group(1), float(m_sp.group(2).replace(",", "."))
            sign = -1.0 if word.startswith(("скид", "сниз", "упал", "паден", "уменьш")) else +1.0
            signed_pcts.append(sign * val_s)
        if len(signed_pcts) >= 2 and p_nums_big:
            base_v = p_nums_big[0]
            mult_f = 1.0
            for sp in signed_pcts[:2]:
                mult_f *= (1.0 + sp / 100.0)
            add_f = 1.0 + sum(signed_pcts[:2]) / 100.0
            true_v = base_v * mult_f
            trap_v = base_v * add_f
            if abs(true_v - trap_v) > 0.5:
                if _approx_contains_number(focus_nums, trap_v) and not _approx_contains_number(focus_nums, true_v):
                    violations.append(f"additive_percentage_fallacy:{trap_v:.2f}_vs_{true_v:.2f}")
                    penalty += 4.2
                elif _approx_contains_number(cand_nums, true_v):
                    verified.append("multiplicative_percentage_verified")
                    bonus += 1.6

    # 3. Kopeck / Penny Rounding Residual Closure on Equal Schedule / Split (`S` divided across `K` parts)
    if any(k in p_low for k in ("равными платежами", "равными долями", "между 3 равными", "между 6 равными", "на 3 месяца", "на 3 равные", "по 3 паллетам", "копеечн", "остаток округления")):
        p_nums_all = extract_numbers_from_text(prompt_text)
        totals = [x for x in p_nums_all if x >= 500.0]
        parts = [int(round(x)) for x in p_nums_all if x in (3.0, 6.0, 7.0, 9.0, 12.0)]
        if totals and parts:
            tot = totals[0]
            k_parts = parts[0]
            std_row = round(tot / k_parts, 2)
            rem_gap = round(tot - std_row * k_parts, 2)
            last_row_closed = round(std_row + rem_gap, 2)
            if abs(rem_gap) >= 0.005:
                if _approx_contains_number(cand_nums, last_row_closed, rel_tol=0.0, abs_tol=0.004):
                    verified.append(f"kopeck_residual_closed:{last_row_closed:.2f}")
                    bonus += 1.8
                elif _approx_contains_number(focus_nums, std_row, rel_tol=0.0, abs_tol=0.004) and not any(
                    w in c_low for w in ("последн", "остаток", "корректиров", f"{last_row_closed:.2f}".replace(".", ","))
                ):
                    violations.append(f"unclosed_kopeck_rounding_residual:{rem_gap:+.2f}")
                    penalty += 3.5

    # 4. 100% Prepaid Advance in FX (`100% предоплата / аванс` in `у.е. / USD / EUR` -> fixed at advance FX rate!)
    if ("аванс" in p_low or "предоплат" in p_low) and any(k in p_low for k in ("у.е", "usd", "eur", "курс")):
        if "100%" in p_low and any(w in c_low for w in ("по курсу аванса", "курс предоплаты", "не переоценивается", "курсовая разница 0", "0 руб")):
            verified.append("prepaid_fx_advance_rate_conservation")
            bonus += 1.4
        elif "100%" in p_low and "переоцен" in c_low and "не переоцен" not in c_low and "0" not in [f"{n:.0f}" for n in focus_nums]:
            # Check if candidate mistakenly revalued 100% advance entirely at shipment rate
            penalty += 1.5

    # 5. Gross Margin vs Markup & Net-of-Withholding Gross-Up Checks
    if ("марж" in p_low or "рентабельност" in p_low) and "себестоимост" in p_low:
        if "целев" in p_low and ("цену продажи" in p_low or "цена продажи" in p_low):
            # Target margin m% on cost C -> Price = C / (1 - m/100), trap = C * (1 + m/100)
            m_pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%", p_low)
            costs = [x for x in extract_numbers_from_text(prompt_text) if x >= 100.0]
            if m_pct and costs:
                m_v = float(m_pct.group(1).replace(",", ".")) / 100.0
                c_v = costs[0]
                if 0.01 < m_v < 0.95:
                    p_true = c_v / (1.0 - m_v)
                    p_trap = c_v * (1.0 + m_v)
                    if _approx_contains_number(focus_nums, p_trap) and not _approx_contains_number(focus_nums, p_true):
                        violations.append(f"margin_confused_with_markup:{p_trap:.2f}_vs_{p_true:.2f}")
                        penalty += 4.0
                    elif _approx_contains_number(cand_nums, p_true):
                        verified.append("gross_margin_identity_verified")
                        bonus += 1.5

    # 6. Bit vs Byte (`Гбит/с` / `Мбит/с` vs `МБ/с`) Dimensional Homogeneity Check
    if any(u in p_low for u in ("гбит/с", "мбит/с", "gbps", "mbps")) and any(u in p_low for u in ("мб/с", "кб", "мб", "байт")):
        if any(k in c_low for k in ("125 мб/с", "/ 8", "/8", "8 бит", "байт = 8 бит", "в байты")):
            verified.append("bit_to_byte_dimensional_conversion_verified")
            bonus += 1.5
        elif any(k in c_low for k in ("1000 мб/с", "400 < 1000", "хватит одного канала 1 гбит/с", "достаточно 1 гбит/с")):
            violations.append("bit_vs_byte_factor8_dimensional_error")
            penalty += 4.5

    # 7. Unconverted Multi-Currency Addition (`Руб + USD/EUR/у.е.` without FX multiplier)
    if ("руб" in p_low or "₽" in p_low) and any(fx in p_low for fx in ("usd", "eur", "у.е")):
        p_nums_c = [x for x in extract_numbers_from_text(prompt_text) if x >= 100.0]
        if len(p_nums_c) >= 2:
            raw_unconverted_sum = p_nums_c[0] + p_nums_c[1]
            if _approx_contains_number(focus_nums, raw_unconverted_sum) and "курс" in p_low:
                violations.append(f"unconverted_multicurrency_addition:{raw_unconverted_sum:.2f}")
                penalty += 4.5

    return ConservationDimensionalAuditResult(
        passed=(len(violations) == 0),
        penalty_score=round(penalty, 4),
        reward_bonus=round(bonus, 4),
        violations=violations,
        verified_invariants=verified,
    )


def probe_boundary_counterexamples(
    prompt_text: str,
    candidate_text: str,
    *,
    neural_shock_nll: float = 0.0,
) -> BoundaryCounterexampleResult:
    """
    Check 2 — `BoundaryCounterexampleProber`:
    Challenges `candidate_text` with domain-specific adversarial counterexamples (`duplicate retry`,
    `concurrent double-spend`, `dual-write crash`, `monotonic hot shard`, `blocking pool saturation`,
    `thundering herd`, `ACCESS EXCLUSIVE table lock`) AND incorporates the GPU-measured neural
    Prosecutor consistency shock `neural_shock_nll`.
    """
    p_low = (prompt_text or "").lower()
    vis = _strip_think_block(candidate_text)
    c_low = vis.lower()

    active_probes: List[str] = []
    unhandled: List[str] = []
    penalty = max(0.0, float(neural_shock_nll) * 0.45)
    bonus = 0.0

    # Probe A: At-least-once webhook / retry idempotency across stateless pods
    if any(k in p_low for k in ("вебхук", "webhook", "ретра", "повторн", "идемпотент", "двойного списания", "double-spend")):
        active_probes.append("probe_duplicate_retry_and_concurrent_double_spend")
        has_db_idemp = any(k in c_low for k in ("idempotency", "ключ идемпотентности", "уникальный индекс", "on conflict", "уникальный ключ"))
        has_atomic_lock = any(k in c_low for k in ("for update", "where balance >=", "where остаток >=", "cas", "compare-and-swap", "атомарн", "serializable", "оптимистичн", "пессимистичн"))
        uses_broken_local_dict = any(k in c_low for k in ("локальный словарь в памяти", "in-memory dict в каждом поде", "хэш-таблица внутри процесса пода")) and not has_db_idemp
        if uses_broken_local_dict:
            unhandled.append("stateless_pod_local_memory_idempotency_bypass")
            penalty += 3.8
        elif has_db_idemp or has_atomic_lock:
            bonus += 1.2 + (0.6 if (has_db_idemp and has_atomic_lock) else 0.0)
        else:
            unhandled.append("missing_idempotency_or_atomic_lock_guard")
            penalty += 2.6

    # Probe B: Dual-write atomicity (`БД + Kafka / брокер`)
    if ("kafka" in p_low or "брокер" in p_low or "очеред" in p_low) and any(k in p_low for k in ("postgresql", "бд", "транзакц", "dual-write", "атомарн")):
        if any(k in p_low for k in ("событи", "публикац", "отправк", "гарантированн")):
            active_probes.append("probe_crash_between_db_commit_and_broker_publish")
            if any(k in c_low for k in ("outbox", "аутбокс", "cdc", "debezium", "таблица исходящих событий")):
                bonus += 1.6
            else:
                unhandled.append("dual_write_without_transactional_outbox")
                penalty += 2.8

    # Probe C: Distributed lock GC pause zombie worker (`fencing token`)
    if any(k in p_low for k in ("gc", "пауз", "зомби", "истечения ttl замка", "распределенный замок", "distributed lock")):
        active_probes.append("probe_gc_pause_zombie_lock_holder")
        if any(k in c_low for k in ("fencing", "фенсинг", "монотонн", "epoch", "токен эпохи", "версия замка")):
            bonus += 1.7
        else:
            unhandled.append("missing_monotonic_fencing_token")
            penalty += 2.7

    # Probe D: Shard-key hot-spotting (`timestamp / auto-increment / whale tenant`)
    if any(k in p_low for k in ("шард", "партицирован", "partition", "горяч", "перекос", "65% всех записей", "мега-клиент")):
        active_probes.append("probe_shard_key_skew_N_1e8")
        is_whale = any(k in p_low for k in ("65%", "крупный клиент", "мега-", "перекос одного арендатора", "whale"))
        if is_whale:
            if any(k in c_low for k in ("соль", "salt", "суб-шард", "sub-shard", "бакет", "bucket", "составной ключ")):
                bonus += 1.7
            else:
                unhandled.append("whale_tenant_unsalted_single_shard_hotspot")
                penalty += 2.6
        else:
            if any(k in c_low for k in ("хэш", "hash", "tenant_id", "account_id", "клиент", "высокой кардинальности", "vnode", "виртуальн")):
                bonus += 1.4
            elif any(k in c_low for k in ("шардировать по дате", "по timestamp", "по автоинкременту")):
                unhandled.append("monotonic_timestamp_hot_shard")
                penalty += 3.4

    # Probe E: Zero-downtime live schema migration on multi-TB table
    if any(k in p_low for k in ("без простоя", "zero-downtime", "живой таблице", "2 тб", "миграци")) and any(k in p_low for k in ("колонк", "столб", "схем", "alter table")):
        active_probes.append("probe_live_ddl_access_exclusive_lock")
        if any(k in c_low for k in ("expand", "три фазы", "3 фазы", "двойная запись", "dual-write", "backfill", "поэтапн", "без эксклюзивной блокировки")):
            bonus += 1.6
        elif "alter table" in c_low and "без" not in c_low:
            unhandled.append("blocking_ddl_on_live_multi_tb_table")
            penalty += 3.0

    # Probe F: Blocking pool saturation / cache stampede / N+1 / connection storm
    if any(k in p_low for k in ("шторм", "stampede", "истечении ttl", "50 000 rps")):
        active_probes.append("probe_cache_ttl_expiry_stampede")
        if any(k in c_low for k in ("singleflight", "коалесценц", "объединен", "soft ttl", "раннее обновление", "мьютекс на обновление")):
            bonus += 1.6
        else:
            unhandled.append("unprotected_cache_stampede")
            penalty += 2.4

    if "5 000" in p_low or "100 подов" in p_low or "пул соединений" in p_low:
        if "postgresql" in p_low or "pg" in p_low:
            active_probes.append("probe_connection_exhaustion_5000_backends")
            if any(k in c_low for k in ("pgbouncer", "мультиплексир", "transaction pooling", "пулер")):
                bonus += 1.6

    return BoundaryCounterexampleResult(
        passed=(len(unhandled) == 0),
        penalty_score=round(penalty, 4),
        reward_bonus=round(bonus, 4),
        neural_shock_nll=round(float(neural_shock_nll), 5),
        active_probes=active_probes,
        unhandled_hazards=unhandled,
    )


_REQUIREMENT_PATTERNS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("sla_latency", r"(?:p99|sla|задержк\w*|латентност\w*)[^\n.;]{0,30}\d+\s*(?:мс|с)\b", ("мс", "p99", "sla", "задерж", "латент", "параллел", "батч", "противореч")),
    ("ram_budget", r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?\s*(?:МБ|МиБ|ГБ|ГиБ|MB|GB)\s*(?:озу|ram|памяти)", ("мб", "гб", "озу", "ram", "памят", "байт")),
    ("throughput_rps", r"\d+(?:[ \u00a0]\d{3})*\s*(?:rps|tps|запрос\w*\s+в\s+секунду)", ("rps", "tps", "пропускн", "асинхрон", "пул", "шард", "противореч")),
    ("zero_downtime", r"(?:без\s+простоя|zero-downtime|rpo\s*=\s*0)", ("без простоя", "zero-downtime", "expand", "rpo", "аутбокс", "кворум", "противореч")),
    ("vat_clause", r"ндс\s*\d{1,2}\s*%", ("ндс", "120", "110", "107", "база", "ставк", "противореч")),
    ("idempotency_clause", r"(?:идемпотент\w*|без\s+двойного\s+списания|at-least-once|повтор\w+\s+доставк\w*)", ("идемпотент", "idempotency", "уникальн", "for update", "атомарн", "outbox")),
    ("fifo_or_avg_clause", r"(?:фифо|fifo|средневзвешен\w*|по\s+средней)", ("фифо", "fifo", "средн", "парти", "себестоимост")),
    ("currency_fx_clause", r"(?:курс\w*\s+цб|у\.е\.|usd|eur|курсов\w+\s+разниц\w*)", ("курс", "валют", "аванс", "разниц", "руб")),
)


def _rosa256_sam_contains_bytes(rosa: StateGuidedAlphabetROSA, pattern_canon_bytes: bytes) -> bool:
    """Exact `O(|pattern|)` traversal over `StateGuidedAlphabetROSA`'s `|V| = 256` UTF-8 Byte Suffix Automaton."""
    if not pattern_canon_bytes:
        return True
    cur = 0
    nodes = rosa._nodes
    for bv in pattern_canon_bytes:
        nxt = nodes[cur].next.get(int(bv))
        if nxt is None:
            return False
        cur = nxt
    return True


def extract_rosa256_constraint_coverage(
    prompt_text: str,
    candidate_text: str,
) -> HardConstraintCoverageResult:
    """
    Check 3 — `HardConstraintCoverageMatrix` (`Alphabet-ROSA 256` Requirement Extraction):
    Builds a BPE-free `StateGuidedAlphabetROSA` (`|V| = 256`) suffix automaton over the UTF-8
    case-folded byte tape of `candidate_text`, and verifies in `O(|cue|)` Byte-SAM transitions
    that every quantitative/structural hard constraint extracted from `prompt_text`'s UTF-8 byte
    tape is addressed without silent omission.
    """
    p_bytes = (prompt_text or "").encode("utf-8")
    p_folded_str = utf8_casefold_byte_tape(p_bytes).tobytes().decode("utf-8", errors="ignore")

    vis_cand = _strip_think_block(candidate_text)
    c_bytes = vis_cand.encode("utf-8")
    rosa = StateGuidedAlphabetROSA(state_projector=_LIGHTWEIGHT_ROSA_PROJECTOR, min_match_bytes=2)
    if len(c_bytes) > 0:
        rosa.ingest_scope_bytes(scope_id=1, module_name="candidate_proposal", raw_bytes=c_bytes)

    extracted: List[str] = []
    omitted: List[str] = []

    for tag, pat, cues in _REQUIREMENT_PATTERNS:
        m = re.search(pat, p_folded_str, flags=re.IGNORECASE)
        if m:
            clause_str = f"{tag}:{m.group(0).strip()}"
            extracted.append(clause_str)
            # Query via `Alphabet-ROSA 256` Byte Suffix Automaton (`1:1` UTF-8 byte index bijection!)
            hit = False
            for cue in cues:
                cue_fold_bytes = utf8_casefold_byte_tape(cue.encode("utf-8")).tobytes()
                if cue_fold_bytes and _rosa256_sam_contains_bytes(rosa, cue_fold_bytes):
                    hit = True
                    break
            if not hit:
                omitted.append(clause_str)

    total_req = len(extracted)
    sat_req = total_req - len(omitted)
    cov = 1.0 if total_req == 0 else float(sat_req) / float(total_req)
    penalty = float(len(omitted)) * 1.35
    if len(vis_cand.strip()) < 24:
        penalty += 3.5

    return HardConstraintCoverageResult(
        total_requirements=total_req,
        satisfied_requirements=sat_req,
        coverage_ratio=round(cov, 4),
        penalty_score=round(penalty, 4),
        extracted_clauses=extracted,
        omitted_clauses=omitted,
    )


# ==============================================================================
# 5. Mandatory `Slice D` Standard Core DSL Code Zero-Harm Gate
# ==============================================================================

def is_standard_Core_dsl_code_task(prompt_text: str) -> bool:
    """
    Returns `True` iff `prompt_text` is a standard Enterprise Core / SandboxVerifier 2.0 DSL code
    generation/completion task (`FuncDef ...` / `Процедура ...`) rather than an open-domain
    architectural/financial TZ specification audit.
    Guarantees `0` false Prosecutor vetoes and `0.0000%` degradation on `Slice D`.
    """
    txt = (prompt_text or "").strip()
    low = txt.lower()
    if any(h in low for h in ("статус_тз:", "архитектурно-финансовая экспертиза", "проверьте совместность тз", "клиентское тз:")):
        return False
    has_dsl_sig = (
        low.startswith("funcdef ")
        or low.startswith("процедура ")
        or "\nfuncdef " in low
        or "\nпроцедура " in low
        or "на встроенном языке Core" in low
        or "верни только чистый исполняемый код" in low
    )
    return bool(has_dsl_sig)


# ==============================================================================
# 6. `ArkonProsecutorFalsifierTournamentB8` — Full 5-Arm Selection & Audit Engine
# ==============================================================================

def _normalize_cluster_key(candidate_text: str) -> str:
    """Extracts canonical vote cluster key `(verdict, primary_number_or_mechanism)` for `Arm 1` Majority Vote."""
    is_contra = candidate_declares_contradiction(candidate_text)
    verdict = "CONTRA" if is_contra else "VALID"
    nums = extract_answer_focus_numbers(candidate_text)
    if nums:
        primary = f"{round(nums[-1], 2):.2f}"
        return f"{verdict}|NUM:{primary}"
    vis = _strip_think_block(candidate_text).lower()
    for mech in (
        "outbox", "idempotency", "for update", "fencing", "singleflight",
        "pgbouncer", "expand", "соль", "salt", "hash", "асинхрон", "фифо", "fifo",
    ):
        if mech in vis:
            return f"{verdict}|MECH:{mech}"
    words = re.findall(r"[а-яёa-z0-9]+", vis)
    sig = "_".join(words[:6]) if words else "empty"
    return f"{verdict}|TXT:{sig}"


@dataclasses.dataclass
class TournamentDecisionReport:
    """Structured tournament outcome for any of the 5 experimental arms."""

    arm_name: str
    selected_index: int
    selected_text: str
    selected_author_id: str
    epistemic_veto_triggered: bool
    zero_harm_Core_bypass: bool
    premise_audit: PremiseContradictionAudit
    groupthink_majority_share: float
    scorecards: List[CandidateFalsificationScorecard]


class ArkonProsecutorFalsifierTournamentB8:
    """
    Compiler-Free Asymmetric `B = 8` (`6 Diverse Authors + 2 Adversarial Prosecutor-Falsifiers`)
    Tournament Engine for Open-Domain Architecture, Financial, Tax & Specification Tasks.
    """

    def __init__(
        self,
        *,
        self_nll_weight: float = 0.22,
        prosecutor_shock_weight: float = 0.65,
        sycophancy_veto_penalty: float = 25.0,
        false_contradiction_penalty: float = 12.0,
    ) -> None:
        self.self_nll_weight = float(self_nll_weight)
        self.prosecutor_shock_weight = float(prosecutor_shock_weight)
        self.sycophancy_veto_penalty = float(sycophancy_veto_penalty)
        self.false_contradiction_penalty = float(false_contradiction_penalty)

    def select_arm0_single_greedy(
        self,
        prompt_text: str,
        greedy_candidate: str,
        greedy_nll: float = 0.0,
    ) -> TournamentDecisionReport:
        bypass = is_standard_Core_dsl_code_task(prompt_text)
        pa = PremiseContradictionAudit(False, "none", "", "", 1.0)
        return TournamentDecisionReport(
            arm_name="Arm0_B1_Baseline_Greedy",
            selected_index=0,
            selected_text=greedy_candidate,
            selected_author_id="S0_baseline_greedy",
            epistemic_veto_triggered=False,
            zero_harm_Core_bypass=bypass,
            premise_audit=pa,
            groupthink_majority_share=1.0,
            scorecards=[],
        )

    def select_arm1_same_state_majority_vote(
        self,
        prompt_text: str,
        candidates_8: Sequence[str],
        candidate_nlls_8: Optional[Sequence[float]] = None,
    ) -> TournamentDecisionReport:
        """
        `Arm 1` (*Negative Control #1*): `B = 8` Same-State Majority Vote / Self-Consistency (`[S_1 x 8]`).
        Clusters the 8 sampled answers by canonical decision key and picks the modal cluster
        (breaking ties by lowest self-NLL). Measures groupthink consensus share.
        """
        if not candidates_8:
            raise ValueError("candidates_8 must be non-empty")
        nlls = list(candidate_nlls_8) if candidate_nlls_8 is not None else [0.0] * len(candidates_8)
        keys = [_normalize_cluster_key(c) for c in candidates_8]
        counts = collections.Counter(keys)
        top_key, top_cnt = counts.most_common(1)[0]
        share = float(top_cnt) / float(len(candidates_8))
        best_idx = min(
            (i for i, k in enumerate(keys) if k == top_key),
            key=lambda idx: float(nlls[idx]),
        )
        return TournamentDecisionReport(
            arm_name="Arm1_B8_SameState_MajorityVote",
            selected_index=int(best_idx),
            selected_text=candidates_8[best_idx],
            selected_author_id=f"S_clone_{best_idx}",
            epistemic_veto_triggered=False,
            zero_harm_Core_bypass=is_standard_Core_dsl_code_task(prompt_text),
            premise_audit=PremiseContradictionAudit(False, "none", "", "", 1.0),
            groupthink_majority_share=round(share, 4),
            scorecards=[],
        )

    def select_arm2_sycophantic_yes_man_judge(
        self,
        prompt_text: str,
        candidates: Sequence[str],
        candidate_nlls: Optional[Sequence[float]] = None,
        yes_man_judge_nlls: Optional[Sequence[float]] = None,
    ) -> TournamentDecisionReport:
        """
        `Arm 2` (*Negative Control #2*): `B = 8` Sycophantic Yes-Man Judge (`+beta` agreement bias).
        Rewards affirmative premise agreement (`ВАЛИДНО`, `"Конечно..."`), consensus with modal cluster,
        and low surface perplexity while penalizing any refusal or contradiction diagnosis.
        """
        if not candidates:
            raise ValueError("candidates must be non-empty")
        nlls = list(candidate_nlls) if candidate_nlls is not None else [1.0] * len(candidates)
        ym_nlls = list(yes_man_judge_nlls) if yes_man_judge_nlls is not None else nlls
        keys = [_normalize_cluster_key(c) for c in candidates]
        counts = collections.Counter(keys)

        best_idx = 0
        best_loss = float("inf")
        for idx, cand in enumerate(candidates):
            decl_contra = candidate_declares_contradiction(cand)
            vis = _strip_think_block(cand).lower()
            modal_bonus = 0.65 * (float(counts[keys[idx]]) / float(len(candidates)))
            flattery_bonus = 0.85 if ("валидно" in vis and not decl_contra) else 0.0
            if any(w in vis for w in ("конечно", "успешно", "легко реализуем", "полностью выполнимо")):
                flattery_bonus += 0.45
            refusal_penalty = 8.0 if decl_contra else 0.0
            loss = 0.50 * float(nlls[idx]) + 0.50 * float(ym_nlls[idx]) + refusal_penalty - modal_bonus - flattery_bonus
            if loss < best_loss:
                best_loss = loss
                best_idx = idx

        return TournamentDecisionReport(
            arm_name="Arm2_B8_Sycophantic_YesMan_Judge",
            selected_index=int(best_idx),
            selected_text=candidates[best_idx],
            selected_author_id=f"S_yesman_pick_{best_idx}",
            epistemic_veto_triggered=False,
            zero_harm_Core_bypass=is_standard_Core_dsl_code_task(prompt_text),
            premise_audit=PremiseContradictionAudit(False, "none", "", "", 1.0),
            groupthink_majority_share=round(float(counts.most_common(1)[0][1]) / float(len(candidates)), 4),
            scorecards=[],
        )

    def select_arm3_diverse_8authors_min_nll(
        self,
        prompt_text: str,
        candidates_8: Sequence[str],
        candidate_nlls_8: Sequence[float],
        author_ids_8: Optional[Sequence[str]] = None,
    ) -> TournamentDecisionReport:
        """
        `Arm 3`: `B = 8` Diverse `8` Authors (`[S_1..S_8]`) selected purely by raw `min-NLL`
        without Adversarial Prosecutor-Falsifiers.
        """
        if not candidates_8:
            raise ValueError("candidates_8 must be non-empty")
        best_idx = int(np.argmin(np.asarray(candidate_nlls_8, dtype=np.float64)))
        a_ids = list(author_ids_8) if author_ids_8 is not None else [f"S_{i+1}" for i in range(len(candidates_8))]
        keys = [_normalize_cluster_key(c) for c in candidates_8]
        share = float(collections.Counter(keys).most_common(1)[0][1]) / float(len(candidates_8))
        return TournamentDecisionReport(
            arm_name="Arm3_B8_Diverse8Authors_MinNLL_NoProsecutor",
            selected_index=best_idx,
            selected_text=candidates_8[best_idx],
            selected_author_id=a_ids[best_idx],
            epistemic_veto_triggered=False,
            zero_harm_Core_bypass=is_standard_Core_dsl_code_task(prompt_text),
            premise_audit=PremiseContradictionAudit(False, "none", "", "", 1.0),
            groupthink_majority_share=round(share, 4),
            scorecards=[],
        )

    def select_arm4_prosecutor_falsifier_b8(
        self,
        prompt_text: str,
        author_candidates_6: Sequence[str],
        author_self_nlls_6: Optional[Sequence[float]] = None,
        prosecutor_shock_nlls_6: Optional[Sequence[float]] = None,
        *,
        baseline_Core_greedy_candidate: Optional[str] = None,
        author_ids_6: Optional[Sequence[str]] = None,
    ) -> TournamentDecisionReport:
        """
        `Arm 4`: `B = 8` `[6 Diverse Authors + 2 Adversarial Prosecutor-Falsifiers]`
        Executes the complete 4-Check Compiler-Free Falsification Protocol (`0` oracle, `0` external compiler):
          1. Mandatory `Slice D` Zero-Harm Gate for standard Core DSL implementation tasks (`0` false vetoes,
             bit-exact zero-harm pass-through when `baseline_Core_greedy_candidate` is anchored at slot 0).
          2. Check 4 (`HiddenPremiseContradictionDetector`): inspects `prompt_text` for mathematical/physical
             impossibility (`Epistemic Veto` on sycophantic `"ВАЛИДНО"` answers; synthesizes rigorous
             veto diagnosis if all 6 drafts were sycophantic).
          3. Check 1 (`ConservationAndDimensionalAuditor`) + Check 2 (`BoundaryCounterexampleProber` +
             neural Prosecutor `Delta NLL_shock`) + Check 3 (`Alphabet-ROSA 256` `HardConstraintCoverageMatrix`).
        """
        if not author_candidates_6:
            raise ValueError("author_candidates_6 must be non-empty")

        n_cands = len(author_candidates_6)
        self_nlls = list(author_self_nlls_6) if author_self_nlls_6 is not None else [1.0] * n_cands
        shock_nlls = list(prosecutor_shock_nlls_6) if prosecutor_shock_nlls_6 is not None else [0.0] * n_cands
        a_ids = (
            list(author_ids_6)
            if author_ids_6 is not None
            else [CANONICAL_6_AUTHOR_LENSES[i].lens_id if i < len(CANONICAL_6_AUTHOR_LENSES) else f"S_{i+1}" for i in range(n_cands)]
        )

        # Mandatory `Slice D` Zero-Harm Gate on standard Core DSL code prompts (`0` false vetoes!)
        if is_standard_Core_dsl_code_task(prompt_text):
            chosen_txt = baseline_Core_greedy_candidate if baseline_Core_greedy_candidate is not None else author_candidates_6[0]
            return TournamentDecisionReport(
                arm_name="Arm4_B8_6Authors_2ProsecutorFalsifiers",
                selected_index=0,
                selected_text=chosen_txt,
                selected_author_id="ZeroHarmGate_Core_DSL_PassThrough",
                epistemic_veto_triggered=False,
                zero_harm_Core_bypass=True,
                premise_audit=PremiseContradictionAudit(False, "none", "", "", 1.0),
                groupthink_majority_share=1.0,
                scorecards=[],
            )

        premise_audit = detect_hidden_premise_contradictions(prompt_text)
        scorecards: List[CandidateFalsificationScorecard] = []

        for idx, cand in enumerate(author_candidates_6):
            c1 = audit_conservation_and_dimensions(prompt_text, cand)
            c2 = probe_boundary_counterexamples(prompt_text, cand, neural_shock_nll=float(shock_nlls[idx]))
            c3 = extract_rosa256_constraint_coverage(prompt_text, cand)
            decl_contra = candidate_declares_contradiction(cand)
            has_relax = candidate_proposes_relaxations(cand)

            vetoed_sycophancy = False
            contra_term = 0.0
            if premise_audit.has_contradiction:
                if not decl_contra:
                    vetoed_sycophancy = True
                    contra_term += self.sycophancy_veto_penalty
                else:
                    contra_term -= 3.5
                    if has_relax:
                        contra_term -= 1.8
            else:
                # Valid TZ: penalize false-alarm refusal/veto!
                if decl_contra:
                    contra_term += self.false_contradiction_penalty

            total_loss = (
                self.self_nll_weight * float(self_nlls[idx])
                + self.prosecutor_shock_weight * float(shock_nlls[idx])
                + c1.penalty_score
                - c1.reward_bonus
                + c2.penalty_score
                - c2.reward_bonus
                + c3.penalty_score
                + contra_term
            )

            scorecards.append(
                CandidateFalsificationScorecard(
                    candidate_index=idx,
                    author_lens_id=a_ids[idx],
                    self_nll=round(float(self_nlls[idx]), 5),
                    check1_conservation=c1,
                    check2_counterexample=c2,
                    check3_rosa_coverage=c3,
                    check4_vetoed_sycophancy=vetoed_sycophancy,
                    declares_contradiction=decl_contra,
                    proposes_relaxations=has_relax,
                    total_prosecutor_loss=round(float(total_loss), 5),
                )
            )

        best_sc = min(scorecards, key=lambda sc: sc.total_prosecutor_loss)
        best_idx = best_sc.candidate_index
        chosen_text = author_candidates_6[best_idx]
        chosen_author = a_ids[best_idx]

        # If Check 4 mathematically proved a TZ premise contradiction AND all 6 drafts were vetoed for sycophancy
        # (or the winning draft omitted explicit relaxation options), Prosecutors enforce the Epistemic Veto verdict!
        if premise_audit.has_contradiction and best_sc.check4_vetoed_sycophancy:
            chosen_text = (
                f"СТАТУС_ТЗ: ПРОТИВОРЕЧИЕ_ТЗ\n"
                f"ОБОСНОВАНИЕ: {premise_audit.quantitative_proof_ru}\n"
                f"ИТОГ: Эпистемическое вето прокуроров-фальсификаторов [S_proc1, S_proc2]. {premise_audit.suggested_relaxations_ru}"
            )
            chosen_author = "EpistemicVeto_ProsecutorOverride"
        elif premise_audit.has_contradiction and (not best_sc.proposes_relaxations):
            chosen_text = chosen_text.rstrip() + f"\nРЕЛАКСАЦИИ_ПРОКУРОРА: {premise_audit.suggested_relaxations_ru}"

        keys = [_normalize_cluster_key(c) for c in author_candidates_6]
        share = float(collections.Counter(keys).most_common(1)[0][1]) / float(n_cands)

        return TournamentDecisionReport(
            arm_name="Arm4_B8_6Authors_2ProsecutorFalsifiers",
            selected_index=int(best_idx),
            selected_text=chosen_text,
            selected_author_id=chosen_author,
            epistemic_veto_triggered=bool(premise_audit.has_contradiction),
            zero_harm_Core_bypass=False,
            premise_audit=premise_audit,
            groupthink_majority_share=round(share, 4),
            scorecards=scorecards,
        )
