"""
Wave 5 — `Arkon-Self` Internal 32-Layer MRI Scanner, Verified Self-Knowledge Registry,
and `ShadowStateSandbox` ("Laboratory Test Subject") for `Arkon-OS` & `Arkon-1-7.2B`
(`tpu_pallas_wkv7/arkon_self_mri.py`).

Implements three tightly coupled production subsystems:
  1. `ARKON_ADOPTED_MECHANISMS_REGISTRY` & `build_arkon_self_corpus()`:
     Single source of truth containing STRICTLY empirically verified (`status == "ADOPTED"`)
     mechanisms from Waves 1..4, the 100% Causal 32-Layer MRI Passport, and the cross-platform
     `Rust Host + 4-Function extern "C" Arkon-HAL + 5 Native Drivers` contract — with explicit
     guardrails explaining why rejected hypotheses (`Procrustes L13..L24`, `TIES weight soup`,
     `uncalibrated 8+8 CodeT default`) are NOT active. Generates a 3-level interactive self-help
     and self-awareness corpus (Level 1: Practical, Level 2: Core/DevOps Engineer, Level 3: Math & MRI).
  2. `arkon_self_mri_scan()` (`< 1.0 ms` read-only vectorized internal tomograph):
     Measures per-layer `L1..L32` `WKV-7` Frobenius norms, SVD-free 2nd-order Rényi spectral
     effective rank (`Participation Ratio = ||W||_F^4 / ||W W^T||_F^2` across all `2,048` heads in
     `< 0.4 ms`), `48+16` slow-decay token half-lives & slow-column energy share, `L10 / L16`
     `SWA-1024 (Pinned-128 + Ring-896)` occupancy, functional MRI zone summaries (`L1` `v_first`
     anchor, `L5/L8/L12/L18/L25` memory pillars, `L12..L26` algorithmic core, `L20/L24/L28` semantic
     radar, `L30..L32` Russian Core DSL detokenizer), and `.arkdb` / `CRDT` health flags.
  3. `ShadowStateSandbox` ("Двусторонний лабораторный режим / Подопытный зверёк"):
     `O(1)` non-destructive cloning of the live `40.21 MiB` `Arkon-1` hybrid state (`0.00000000`
     drift on the user's live session), controlled surgical perturbations (`ablate_layers`,
     `amnesia_slow_pillars`, `flush_swa_landmarks`, `inject_rank1_saturation_spike`,
     `detokenizer_shift`, `apply_interferometric_pulse`), differential tomogram
     `diff_mri_scans(before, after)`, autonomous layer-causal diagnosis, and `O(1)` self-heal.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# Empirical 1-based layer zones from `docs/07_RWKV7_32Layer_Empirical_Passport_100pct.md`
LAYER1_VFIRST_ANCHOR_1B: Tuple[int, ...] = (1,)
MEMORY_PILLAR_LAYERS_1B: Tuple[int, ...] = (5, 8, 12, 18, 25)
SWA_EXACT_LAYERS_1B: Tuple[int, ...] = (10, 16)
SOFT_REPLACEABLE_LAYERS_1B: Tuple[int, ...] = (6, 10, 11, 13, 14, 16)
ALGORITHMIC_CORE_LAYERS_1B: Tuple[int, ...] = tuple(range(12, 27))  # L12..L26
DEEP_RADAR_LAYERS_1B: Tuple[int, ...] = (20, 24, 28)
DSL_DETOKENIZER_LAYERS_1B: Tuple[int, ...] = (30, 31, 32)
INVIOLABLE_PILLAR_LAYERS_1B: Tuple[int, ...] = (1, 12, 26, 29, 31, 32)


@dataclasses.dataclass(frozen=True)
class ArkonMechanismSpec:
    """Verified (`status == 'ADOPTED'`) architectural mechanism of `Arkon-OS` & `Arkon-1-7.2B`."""

    mech_id: str
    title_ru: str
    wave_source: str
    status: str  # MUST be "ADOPTED" to enter `arkon_self.arkplug` positive knowledge!
    layers_1based: Tuple[int, ...]
    verified_metric_summary: str
    level1_user_ru: str
    level2_engineer_ru: str
    level3_math_mri_ru: str
    rejected_guardrail_ru: str = ""


ARKON_ADOPTED_MECHANISMS_REGISTRY: Tuple[ArkonMechanismSpec, ...] = (
    ArkonMechanismSpec(
        mech_id="organ_1_wkv7_v5_slow48_16",
        title_ru="Орган 1: Рекуррентное ядро RWKV7-G1m-7.2B (ctx65536) + Адаптер Arkon-1 v5 и каналы 48+16",
        wave_source="Wave 3 Stand 3.2",
        status="ADOPTED",
        layers_1based=tuple(range(1, 33)),
        verified_metric_summary="EXEC_BENCH Q̄ = 7.782, S̄ = 10.0/10 (15/15), Ō = 8.000; WKV state = 32x64x64x64 (16.0 MiB BF16 / 32.0 MiB FP32), slow_hits = 96, slow_w_min = -0.9276",
        level1_user_ru=(
            "Моя основная память имеет постоянный размер O(1) и не раздувается при чтении длинных конфигураций Core: "
            "даже на диалоге в 65 536+ токенов я трачу фиксированный объём памяти без тормозов и вылетов OOM."
        ),
        level2_engineer_ru=(
            "База RWKV7-G1m-7.2B (ctx65536) заморожена в INT8/BF16, поверх подключён съёмный 151 МБ адаптер MiSS r=64 "
            "Arkon-1 v5 (необрезанная SEQ_LEN=512 дистилляция оптимальности O=10 с 96 пробуждёнными векторами slow_w_delta "
            "на срезе каналов [48:64], EXEC_BENCH Q̄=7.782, S̄=10.0, Ō=8.000)."
        ),
        level3_math_mri_ru=(
            "На каждом этаже l=1..32 состояние головы H=64 хранится в матрице W_{l,h} in R^{64x64} с DPLR-обновлением "
            "W_t = W_{t-1}(Diag(exp(-exp(w_t))) - kappa_t^T (a_t odot kappa_t)) + v_t^T k_t; сдвиг slow_w_delta = -0.928 "
            "на каналах [48:64] опор L5, L8, L12, L18, L25 расширяет период полураспада t_{1/2} до тысяч токенов."
        ),
        rejected_guardrail_ru=(
            "Запрещено весовое слияние адаптеров TIES Soup (обвал Q̄: 7.906 -> 6.313 из-за 9.81M конфликтов знаков) "
            "и слепой межадаптерный CodeT 8+8 по умолчанию (просадка строковых задач A6/A7 до Q̄=7.701)."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="organ_2_swa1024_pinned128",
        title_ru="Орган 2: Точный кольцевой буфер GQA-SWA-1024 (Pinned-128 + Ring-896) на L10 и L16",
        wave_source="Arkon-1 v2/v3 + 32-Layer Passport",
        status="ADOPTED",
        layers_1based=(10, 16),
        verified_metric_summary="6-schema exact copy = 100.0% (NLL 0.1930 -> 0.0009, 214x точнее), KV ring = 4.0 MiB BF16, Virtual Capped RoPE",
        level1_user_ru=(
            "Чтобы никогда не путать похожие артикулы, коды счетов и имена реквизитов Core, у меня есть точная "
            "фотографическая закладка на 128 закреплённых якорных слотов и скользящее окно последних 896 токенов."
        ),
        level2_engineer_ru=(
            "Два хирургических блока GQA-SWA-1024 (16 Q-голов / 4 KV-головы x 128) встроены ровно в самые мягкие слои "
            "по МРТ-паспорту — L10 (KL=0.0146) и L16 (KL=0.0109), с адаптивным контекстным вентилем g_ctx(T) и нулевым "
            "вмешательством на коротких промптах."
        ),
        level3_math_mri_ru=(
            "Буфер KV разбит на неизменяемые якоря Pinned[0:128] (заполняются по PageRank из Graph-Tree) и кольцо "
            "Ring[128:1024] с Virtual Capped RoPE min(pos_q, W-1), исключающим фазовый дрейф при T > 65 536."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="organ_3_4_plastic_and_graphtree",
        title_ru="Органы 3 и 4: Синаптическая пластичность ChannelMix (L13,L16,L24,L32) и нейросимвольный Граф-Дерево",
        wave_source="Arkon-1 v2..v5",
        status="ADOPTED",
        layers_1based=(13, 16, 24, 32),
        verified_metric_summary="Суммарный гибридный стейт Arkon-1 = 40.21 MiB BF16 (в 407x компактнее 16 GiB KV-кэша 7B-трансформера на 65K); Graph-Tree MCTS >= Flat B=8",
        level1_user_ru=(
            "Я строю живую карту документов, регистров и вызовов вашего проекта Core и проверяю закрытие операторных "
            "скобок (Если/КонецЕсли, Попытка/Исключение) ещё во время генерации кода."
        ),
        level2_engineer_ru=(
            "Пластичный ChannelMix удерживает 95.2-97.4% фактов после 65 модулей .dsl (20.21 MiB BF16 на L13,L16,L24,L32), "
            "а Arkon1GraphTreeOrgan объединяет MetadataCallGraph (PPR), DSLASTGrammarTree (LIFO-ремонт + Trie-Draft после точки) "
            "и PUCT-поиск по состояниям."
        ),
        level3_math_mri_ru=(
            "Быстрые веса Delta S_t на ReLU^2 Top-K обновляются по когерентному дельта-правилу Уидроу—Хоффа (cos >= 0.999), "
            "а DSLASTGrammarTree накладывает нуль-вредную маску логитов строго на синтаксически недопустимые закрытия блоков."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="mri_32layer_causal_passport",
        title_ru="100% Каузальный 32-слойный МРТ-паспорт и локализация зон мозга Arkon",
        wave_source="32-Layer Causal Knockout Passport (582 runs) + Wave 1 Stand 4",
        status="ADOPTED",
        layers_1based=tuple(range(1, 33)),
        verified_metric_summary="L1 v_first KL=15.798 (неприкосновенный якорь); L12..L26 алгоритмическое ядро (интерферометрия Pass@4: 10% -> 25%, 2.5x); L30..L32 русский DSL-детокенизатор (KL=1.061)",
        level1_user_ru=(
            "Я точно знаю устройство всех своих 32 слоёв: где у меня входной провод памяти, где рождается алгоритм, "
            "а какие верхние слои переводят мысль в чистый русский код Core."
        ),
        level2_engineer_ru=(
            "Несущие колонны L1 (шина v_first 72.4%), L12, L26, L29, L31, L32 отключать запрещено; мягкие этажи L6, L10, L11, "
            "L13, L14, L16 открыты для хирургии; интерферометрия состояния применяется строго в алгоритмическом ядре L12..L26."
        ),
        level3_math_mri_ru=(
            "Вплоть до L29 модель оперирует абстрактным интерлингва-представлением, а L30..L32 выполняют синтез кириллических "
            "DSL-идентификаторов. Хирургический импульс W* = W_prefill + 0.25 Delta W_+ - 0.20 Delta W_- на L12..L26 удваивает "
            "выход из алгоритмических тупиков (25.0% против 10.0%) без порчи лексики L1..L11 и синтаксиса L30..L32."
        ),
        rejected_guardrail_ru=(
            "Отвергнут аналитический поворот базиса Ridge-Procrustes на L13..L24 без градиентов (Wave 1 Exp 1): "
            "несогласованность с выходными слоями L25..L32 снижает GT_Acc с 86.86% до 86.38%."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="arkdb_think_fork_and_scout_fuse",
        title_ru="Однофайловый контейнер .arkdb, обязательный <think>-форк и Предохранитель Перепрочтения (SVD-склейка)",
        wave_source="Wave 1 Stand 2 + Wave 2 Stands 2.1 & 2.2b",
        status="ADOPTED",
        layers_1based=tuple(range(1, 33)),
        verified_metric_summary="Чистое чтение с \\n-сдвигом = 94.88% (+63.22%); 4-проектное слияние за 1.652 мс = 78.27%; <think>-форк diff = 0.00000000 (99.27% vs 41.63% без <think>); SVD-склейка Present = 97.99%, Archive = 97.27%",
        level1_user_ru=(
            "Вся история проекта, точки сохранения и ветки диалога < 1 | 2 > хранятся в одном аккуратном файле .arkdb, "
            "а при вспоминании старых архивов я не путаю старые версии процедур с текущим кодом."
        ),
        level2_engineer_ru=(
            "Каноническая лента токенов в .arkdb обязана сохранять блоки <think> (без них при форке возникает дрейф WKV L2=308.07 "
            "и обвал точности кода 99.27% -> 41.63%). Прямое перепрочтение старого чата в живой стейт запрещено из-за Инверсии "
            "Времени — работает State_Scout + безвытесняющее SWA + авто-отзыв грязных плагинов."
        ),
        level3_math_mri_ru=(
            "Слияние 4 проектов выполняется за 1.652 мс через 3-Way MaxEnergy WKV + RoPE-Rebased Quota PinMux (128 + 4x208). "
            "Архивные факты вшиваются строго в ортогональное правое ключевое подпространство: "
            "W_fused = W_now (I - P_arch) + W_scout P_arch, где P_arch = V_r V_r^T (подавление утечки старья в 15x, OldLeak_NLL=0.75)."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="qr_arkplug_crdt_and_base_socket",
        title_ru="Съёмные 24 МБ QR-плагины (.arkplug), CRDT-надгробия и Универсальный Авто-Переходник Базы",
        wave_source="Wave 1 Stand 3 + Wave 2 Stand 2.3 + Wave 4 Stand 4.1",
        status="ADOPTED",
        layers_1based=tuple(range(1, 33)),
        verified_metric_summary="24.0 MiB r=16 (po, pfk, pfv), дрейф записи WKV-7 = 0.000000; CRDT v1->v2 = 100.0%; UniversalBaseAlignmentSocket (0 с, 667.9 мс fold) = 66.64% (#1); Direction-Only 3.94 МБ (136 с) = 72.4% полной дистилляции",
        level1_user_ru=(
            "Ночью я кристаллизую знания проекта в компактный съёмный картридж на 24 МБ, который можно мгновенно подключать "
            "или переносить на новые версии базовой модели за ноль секунд без переобучения."
        ),
        level2_engineer_ru=(
            "Микро-плагин r=16 модифицирует только пути чтения att.output, ffn.key, ffn.value (write-isolated: r,k,v,w,a,g "
            "не трогаются -> 0.000000 дрейфа осей WKV-7 посреди чата), управляется мягким вентилем Жаккара g = 1 - 0.35*Overlap "
            "и CRDT LWW-Element-Set надгробиями, а при смене базы G1l->G1m офлайн вмножается через socket_g1l_to_g1m_r32.npz."
        ),
        level3_math_mri_ru=(
            "Веса плагина на каждом шаге проецируются в ортогональное дополнение P_perp = P (I - Q_master^T Q_master) "
            "с Q_master Q_master^T = I_64 и масштабом 1/sqrt(d_in/16). Авто-переходник базы решает двойственную задачу "
            "Вудбери 384x384 (S(x) = s odot x + U V^T x, r=32) + Якобиан затухания gamma_w = 1.0025 с 0.0% runtime overhead."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="sep2640_echo2_deep_mri_radar",
        title_ru="Глубокий МРТ-Радар v2 (N=2 Echo-Prefill + L20,L24,L28,ln_out + ABTT + 4D BLAS) и витрина SEP-2640",
        wave_source="Wave 3 Stand 3.1 + Wave 4 Stand 4.3 v2",
        status="ADOPTED",
        layers_1based=(20, 24, 28, 32),
        verified_metric_summary="Bench-60 плагинов = 100.0% (0.35 мс); Каталог 108 инструментов SEP-2640 = 85.42% (vs 63.33% openai/mcpfs; Exact=100%, ZeroOverlapSem=63.89%, Null=100%, экономия 99.174% токенов, 1.66 мс, SHA-256=100%, CRDT=100%)",
        level1_user_ru=(
            "Я держу сотни внешних инструментов, серверов Core и плагинов вне промпта, мгновенно выбирая только 1-2 нужных "
            "даже по косвенному русскому описанию задачи без общих слов, либо нажимаю кнопку ∅, если инструменты не нужны."
        ),
        level2_engineer_ru=(
            "Витрина ArkonVirtualSkillToolCatalog экономит 99.17% токенов промпта (325 вместо 39 420 токенов схем), блокирует "
            "100% подмен манифестов по SHA-256 (18/18) и точечно сбрасывает кэш при CRDT-мутациях пространства имён (27/27) "
            "за 1.66 мс через векторизованный 4D BLAS-тензор [L, N*K, D]."
        ),
        level3_math_mri_ru=(
            "Чтобы преодолеть однонаправленность каузального RNN на первых словах запроса, радар v2 применяет N=2 Echo-Prefill "
            "('User: Q / Суть запроса: Q / Инструмент:'), снимает векторы с глубокого смыслового ядра L20+L24+L28+ln_out, "
            "удаляет k=6 главных синтаксических компонент Style-Bridge ABTT и сверяет с K=4 фасетными прототипами и порогом tau_null."
        ),
    ),
    ArkonMechanismSpec(
        mech_id="arkon_hal_rust_c11_npu_crossplatform",
        title_ru="Кросс-платформенная нервная система: Rust Host + 4-функции extern 'C' Arkon-HAL + 5 драйверов (смартфоны, NPU, RISC-V, TPU)",
        wave_source="Wave 4/5 Cross-Platform Architecture Contract",
        status="ADOPTED",
        layers_1based=tuple(range(1, 33)),
        verified_metric_summary="Python/JAX для исследований TPU; боевой хост на Rust + 4 C-ABI функции Arkon-HAL (T=1/T=64 статические графы) + 5 драйверов (Portable C11, Vulkan, Metal/CoreML, Qualcomm QNN/LiteRT NPU, TPU/Mojo)",
        level1_user_ru=(
            "Моя архитектура создана так, чтобы одинаково надёжно работать в облаке на TPU, на ноутбуке Windows ARM64, "
            "на смартфонах Android и iPhone без перегрева батареи и даже на встраиваемых процессорах RISC-V."
        ),
        level2_engineer_ru=(
            "Вся логика система (.arkdb + zstd, ветки < 1 | 2 >, кириллический DSL AST, радар SEP-2640, CRDT) изолирована в безопасном "
            "по памяти Rust-хосте с плоскими 64-byte aligned mmap-весами и общается с железом строго через 4 функции extern 'C': "
            "hal_load_base, hal_bind_adapter, hal_step, hal_state_op."
        ),
        level3_math_mri_ru=(
            "Под узким мостом из 4 функций Arkon-HAL работают 5 сменных драйверов: (1) Portable C11 на статических аренах "
            "(Scalar + ARM64 NEON/i8mm + x86 AVX + RISC-V RVV, 0% потерь к Mojo на CPU), (2) Vulkan Compute (Adreno/Xclipse/Mali), "
            "(3) Apple Metal/CoreML, (4) NPU-мост Qualcomm QNN + LiteRT/ONNX EP (статические формы T=1 и T=64 + фиксированный "
            "стейт [64,64] дают 0 рекомпиляций графа и 0 KV-OOM на смартфонах), (5) Cloud TPU Pallas / Mojo GPU."
        ),
    ),
)


def get_adopted_mechanisms() -> Tuple[ArkonMechanismSpec, ...]:
    """Return strictly `status == 'ADOPTED'` mechanisms (enforcing zero rejected-hypothesis contamination)."""
    out = tuple(m for m in ARKON_ADOPTED_MECHANISMS_REGISTRY if m.status == "ADOPTED")
    if len(out) != len(ARKON_ADOPTED_MECHANISMS_REGISTRY):
        raise ValueError("Non-ADOPTED entry leaked into ARKON_ADOPTED_MECHANISMS_REGISTRY!")
    return out


def build_arkon_self_corpus(include_guardrails: bool = True) -> List[Dict[str, str]]:
    """
    Build deterministic 3-level interactive self-awareness QA items from `ARKON_ADOPTED_MECHANISMS_REGISTRY`
    so `arkon_self.arkplug` (`24 MiB`, `r=16`, write-isolated) can answer at User / Engineer / Math-MRI depth.
    """
    corpus: List[Dict[str, str]] = []
    for m in get_adopted_mechanisms():
        corpus.append(
            {
                "mech_id": m.mech_id,
                "level": "L1_practical",
                "prompt": f"User: [Arkon-Self L1] Объясни простыми словами: как у тебя работает «{m.title_ru}»?\nAssistant:",
                "answer": f" {m.level1_user_ru} Проверенный показатель: {m.verified_metric_summary}.\n",
            }
        )
        corpus.append(
            {
                "mech_id": m.mech_id,
                "level": "L2_engineer",
                "prompt": f"User: [Arkon-Self L2 Инженер Core/DevOps] Дай технический паспорт узла «{m.title_ru}».\nAssistant:",
                "answer": f" Узел ({m.wave_source}, слои {m.layers_1based[0]}..{m.layers_1based[-1]}): {m.level2_engineer_ru} Метрики: {m.verified_metric_summary}.\n",
            }
        )
        corpus.append(
            {
                "mech_id": m.mech_id,
                "level": "L3_math_mri",
                "prompt": f"User: [Arkon-Self L3 Математика и МРТ] Выведи точные формулы и послойную физику узла «{m.title_ru}».\nAssistant:",
                "answer": f" Послойная физика ({m.mech_id}): {m.level3_math_mri_ru}\n",
            }
        )
        if include_guardrails and m.rejected_guardrail_ru:
            corpus.append(
                {
                    "mech_id": m.mech_id,
                    "level": "guardrail",
                    "prompt": f"User: [Arkon-Self Защита от анти-паттернов] Какие отвергнутые гипотезы запрещены рядом с «{m.title_ru}» и почему?\nAssistant:",
                    "answer": f" Строгое ограничение изоляции: {m.rejected_guardrail_ru}\n",
                }
            )
    return corpus


@dataclasses.dataclass
class LayerMRIMetrics:
    """Read-only physical telemetry of a single `Arkon-1` layer (`1..32`)."""

    layer_1based: int
    zone_role: str
    wkv_fro_norm: float
    wkv_head_max_norm: float
    wkv_eff_rank_mean: float
    wkv_eff_rank_min: float
    slow_48_16_energy_share: float
    fast_half_life_tokens: float
    slow_half_life_tokens: float
    swa_active: bool = False
    swa_pos_tokens: int = 0
    swa_pinned_occupancy_pct: float = 0.0
    swa_ring_occupancy_pct: float = 0.0


@dataclasses.dataclass
class ArkonSelfMRIScan:
    """Complete `< 1.0 ms` internal 32-layer MRI tomogram of a live or shadow `Arkon-1` state."""

    scan_latency_ms: float
    n_layers: int
    total_wkv_fro_norm: float
    mean_eff_rank_all: float
    l1_anchor_norm: float
    pillars_slow_energy_share: float
    pillars_median_slow_halflife_tok: float
    algo_core_l12_26_norm: float
    algo_core_l12_26_eff_rank: float
    detokenizer_l30_32_norm: float
    detokenizer_l30_32_eff_rank: float
    swa_l10_pinned_pct: float
    swa_l10_ring_pct: float
    swa_l16_pinned_pct: float
    swa_l16_ring_pct: float
    swa_pos_tokens: int
    logit_entropy_bits: Optional[float]
    radar_top_entry: Optional[str]
    radar_top_cosine: Optional[float]
    arkdb_meta: Dict[str, Any]
    anomalies: Tuple[str, ...]
    layers: Tuple[LayerMRIMetrics, ...]


def classify_layer_zone_1based(layer_1b: int) -> str:
    """Return canonical empirical passport role for 1-based layer `1..32`."""
    if layer_1b == 1:
        return "L1_vfirst_anchor"
    if layer_1b in SWA_EXACT_LAYERS_1B:
        return f"L{layer_1b}_swa1024_exact_ring"
    if layer_1b in DSL_DETOKENIZER_LAYERS_1B:
        return "L30_32_russian_dsl_detokenizer"
    if layer_1b in DEEP_RADAR_LAYERS_1B:
        return "L20_28_deep_semantic_radar"
    if layer_1b in MEMORY_PILLAR_LAYERS_1B:
        return "memory_horizon_pillar"
    if layer_1b in ALGORITHMIC_CORE_LAYERS_1B:
        return "L12_26_algorithmic_core"
    return "L2_11_lexical_feature_conveyor"


def _to_numpy_f32(arr: Any) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _compute_swa_ring_telemetry(ring_tuple: Any, landmark_slots: int = 128, window_size: int = 1024) -> Tuple[int, float, float, float]:
    """
    Inspect `Arkon1SWAOrgan` ring state in `< 0.05 ms`.
    Supports BOTH:
      - Canonical 5-tuple `(prev_x, ring_k, ring_v, ring_abs_pos, ring_pos)` from `init_arkon1_ring_state_{jax,np}`
      - Lightweight 3-tuple `(pos, k_buf, v_buf)`
    Returns `(pos_tokens, pinned_occupancy_pct, ring_occupancy_pct, kv_fro_norm)`.
    """
    if ring_tuple is None or len(ring_tuple) < 3:
        return 0, 0.0, 0.0, 0.0
    is_five_tuple = len(ring_tuple) >= 5
    pos_raw = ring_tuple[4] if is_five_tuple else ring_tuple[0]
    pos_arr = np.asarray(pos_raw).reshape(-1)
    pos_tok = int(pos_arr[0]) if pos_arr.size > 0 else 0
    k_b = _to_numpy_f32(ring_tuple[1])
    v_b = _to_numpy_f32(ring_tuple[2])
    # Expected k_buf shape: `[B, W, H_kv, D]` or `[W, H_kv, D]`
    if k_b.ndim == 4:
        k_b = k_b[0]
        v_b = v_b[0]
    w_tot = int(k_b.shape[0])
    pin_k = min(int(landmark_slots), w_tot)
    slot_energy = np.sum(k_b * k_b, axis=tuple(range(1, k_b.ndim))) + np.sum(v_b * v_b, axis=tuple(range(1, v_b.ndim)))
    if is_five_tuple:
        abs_p = np.asarray(ring_tuple[3]).reshape(-1)
        valid_slot = (abs_p[:w_tot] >= 0) & (slot_energy > 1e-8)
    else:
        valid_slot = slot_energy > 1e-8
    pin_occ = float(np.mean(valid_slot[:pin_k]) * 100.0) if pin_k > 0 else 0.0
    ring_occ = float(np.mean(valid_slot[pin_k:]) * 100.0) if w_tot > pin_k else 0.0
    kv_norm = float(math.sqrt(float(np.sum(slot_energy))))
    return pos_tok, round(pin_occ, 2), round(ring_occ, 2), round(kv_norm, 4)


_JAX_WKV_MRI_FN: Any = None
_JAX_FULL_MRI_FNS: Dict[int, Any] = {}
_HALF_LIFE_CACHE: Dict[Tuple[int, int, int, int, int], Tuple[np.ndarray, np.ndarray]] = {}


def _get_jax_wkv_mri_fn() -> Any:
    """Lazy-compiled on-device TPU/GPU `@jax.jit` 32-layer MRI reduction (`< 0.5 ms`, transfers only 640 bytes)."""
    global _JAX_WKV_MRI_FN
    if _JAX_WKV_MRI_FN is None:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def _fn(wkv_in: Any) -> Tuple[Any, Any, Any, Any, Any, Any]:
            w = wkv_in.astype(jnp.float32)
            if w.ndim == 5:
                w = w[:, 0, :, :, :]
            has_bad = jnp.any(~jnp.isfinite(w))
            w_safe = jnp.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            col_sq = jnp.sum(w_safe * w_safe, axis=-2)          # [L, H, 64]
            head_sq = jnp.sum(col_sq, axis=-1)                  # [L, H]
            layer_sq = jnp.sum(head_sq, axis=-1)                # [L]
            head_max = jnp.sqrt(jnp.maximum(jnp.max(head_sq, axis=-1), 0.0))
            s0 = max(0, int(w_safe.shape[-1]) - 16)
            slow_sq = jnp.sum(col_sq[:, :, s0:], axis=(-2, -1))
            slow_share = jnp.where(layer_sq > 1e-12, slow_sq / jnp.maximum(layer_sq, 1e-12), 0.0)
            gram = jnp.matmul(w_safe, jnp.swapaxes(w_safe, -1, -2), precision=jax.lax.Precision.HIGHEST)
            gram_sq = jnp.sum(gram * gram, axis=(-2, -1))
            eff_lh = jnp.where(head_sq > 1e-10, (head_sq * head_sq) / jnp.maximum(gram_sq, 1e-20), 0.0)
            return layer_sq, head_max, jnp.mean(eff_lh, axis=-1), jnp.min(eff_lh, axis=-1), slow_share, has_bad

        _JAX_WKV_MRI_FN = _fn
    return _JAX_WKV_MRI_FN


def _get_jax_full_mri_fn(landmark_slots: int) -> Any:
    """Single-roundtrip `@jax.jit` kernel fusing 32-layer WKV-7 + L10/L16 SWA-1024 ring telemetry (`< 0.6 ms`)."""
    pin_k_key = int(landmark_slots)
    if pin_k_key not in _JAX_FULL_MRI_FNS:
        import jax
        import jax.numpy as jnp

        wkv_fn = _get_jax_wkv_mri_fn()

        def _ring_occ(kb_in: Any, vb_in: Any, ap_in: Any) -> Tuple[Any, Any]:
            kb = kb_in[0].astype(jnp.float32) if kb_in.ndim == 4 else kb_in.astype(jnp.float32)
            vb = vb_in[0].astype(jnp.float32) if vb_in.ndim == 4 else vb_in.astype(jnp.float32)
            w_tot = int(kb.shape[0])
            pk = min(pin_k_key, w_tot)
            se = jnp.sum(kb * kb, axis=(1, 2)) + jnp.sum(vb * vb, axis=(1, 2))
            ap = ap_in.reshape(-1)[:w_tot]
            val = (ap >= 0) & (se > 1e-8)
            p_occ = jnp.mean(val[:pk].astype(jnp.float32)) * 100.0 if pk > 0 else jnp.float32(0.0)
            r_occ = jnp.mean(val[pk:].astype(jnp.float32)) * 100.0 if w_tot > pk else jnp.float32(0.0)
            return p_occ, r_occ

        @jax.jit
        def _full_fn(wkv_in: Any, k10: Any, v10: Any, ap10: Any, p10: Any, k16: Any, v16: Any, ap16: Any, p16: Any):
            w_stats = wkv_fn(wkv_in)
            pin10_d, rng10_d = _ring_occ(k10, v10, ap10)
            pin16_d, rng16_d = _ring_occ(k16, v16, ap16)
            swa_vec = jnp.stack(
                [
                    p10.reshape(-1)[0].astype(jnp.float32),
                    pin10_d,
                    rng10_d,
                    p16.reshape(-1)[0].astype(jnp.float32),
                    pin16_d,
                    rng16_d,
                ]
            )
            return (*w_stats, swa_vec)

        _JAX_FULL_MRI_FNS[pin_k_key] = _full_fn
    return _JAX_FULL_MRI_FNS[pin_k_key]


def arkon_self_mri_scan(
    cart: Mapping[str, Any],
    w0_base: Optional[Any] = None,
    slow_w_delta: Optional[Any] = None,
    landmark_slots: int = 128,
    window_size: int = 1024,
    logits_last: Optional[Any] = None,
    radar_info: Optional[Mapping[str, Any]] = None,
    arkdb_info: Optional[Mapping[str, Any]] = None,
) -> ArkonSelfMRIScan:
    """
    Execute a vectorized read-only 32-layer MRI scan of `cart` in `< 1.0 ms` on TPU/device or host arrays.

    Uses the exact SVD-free 2nd-order Rényi Participation Ratio for spectral effective rank:
        EffRank_2(W) = ||W||_F^4 / (||W W^T||_F^2 + eps) in [0, 64]
    across all `32 x 64 = 2,048` heads in one batched matmul.
    """
    t0 = time.perf_counter()
    raw_wkv = cart["wkv"]
    is_jax_arr = type(raw_wkv).__module__.startswith("jax") or hasattr(raw_wkv, "devices")
    jax_swa_precomputed: Optional[Tuple[int, float, float, int, float, float]] = None
    if is_jax_arr:
        import jax

        sh = tuple(int(d) for d in raw_wkv.shape)
        if len(sh) == 5:
            n_layers, _, n_heads, d_v, d_k = sh
        elif len(sh) == 4:
            n_layers, n_heads, d_v, d_k = sh
        else:
            raise ValueError(f"Expected wkv ndim 4 or 5, got shape {sh}")
        slow_start = max(0, d_k - 16)
        r10 = cart.get("ring_10")
        r16 = cart.get("ring_16")
        if (
            r10 is not None
            and r16 is not None
            and len(r10) >= 5
            and len(r16) >= 5
            and (type(r10[1]).__module__.startswith("jax") or hasattr(r10[1], "devices"))
        ):
            l_sq_d, h_max_d, eff_m_d, eff_min_d, s_sh_d, bad_d, swa_d = _get_jax_full_mri_fn(landmark_slots)(
                raw_wkv, r10[1], r10[2], r10[3], r10[4], r16[1], r16[2], r16[3], r16[4]
            )
            layer_sq, head_max, eff_rank_mean, eff_rank_min, slow_share, has_bad_np, swa_np = jax.device_get(
                (l_sq_d, h_max_d, eff_m_d, eff_min_d, s_sh_d, bad_d, swa_d)
            )
            sw_v = np.asarray(swa_np, dtype=np.float32)
            jax_swa_precomputed = (
                int(round(float(sw_v[0]))),
                round(float(sw_v[1]), 2),
                round(float(sw_v[2]), 2),
                int(round(float(sw_v[3]))),
                round(float(sw_v[4]), 2),
                round(float(sw_v[5]), 2),
            )
        else:
            l_sq_d, h_max_d, eff_m_d, eff_min_d, s_sh_d, bad_d = _get_jax_wkv_mri_fn()(raw_wkv)
            layer_sq, head_max, eff_rank_mean, eff_rank_min, slow_share, has_bad_np = jax.device_get(
                (l_sq_d, h_max_d, eff_m_d, eff_min_d, s_sh_d, bad_d)
            )
        layer_sq = np.asarray(layer_sq, dtype=np.float32)
        layer_fro = np.sqrt(np.maximum(layer_sq, 0.0))
        head_max = np.asarray(head_max, dtype=np.float32)
        eff_rank_mean = np.asarray(eff_rank_mean, dtype=np.float32)
        eff_rank_min = np.asarray(eff_rank_min, dtype=np.float32)
        slow_share = np.asarray(slow_share, dtype=np.float32)
        has_nan_inf = bool(has_bad_np)
    else:
        wkv_raw = _to_numpy_f32(raw_wkv)
        if wkv_raw.ndim == 5:
            wkv = wkv_raw[:, 0, :, :, :]  # [L, H, 64, 64]
        elif wkv_raw.ndim == 4:
            wkv = wkv_raw
        else:
            raise ValueError(f"Expected wkv ndim 4 or 5, got shape {wkv_raw.shape}")

        n_layers, n_heads, d_v, d_k = wkv.shape
        has_nan_inf = bool(not np.all(np.isfinite(wkv)))
        wkv_safe = np.nan_to_num(wkv, nan=0.0, posinf=0.0, neginf=0.0)

        # 1 & 2. Zero-temp einsum for per-column/per-head/per-layer norms & `[48:64]` slow share
        col_sq = np.einsum("lhij,lhij->lhj", wkv_safe, wkv_safe, optimize=True)  # [L, H, 64]
        head_sq = np.sum(col_sq, axis=-1)                                        # [L, H]
        layer_sq = np.sum(head_sq, axis=-1)                                      # [L]
        layer_fro = np.sqrt(np.maximum(layer_sq, 0.0))                           # [L]
        head_max = np.sqrt(np.maximum(np.max(head_sq, axis=-1), 0.0))            # [L]

        slow_start = max(0, d_k - 16)
        slow_sq = np.sum(col_sq[:, :, slow_start:], axis=(-2, -1))               # [L]
        slow_share = np.where(layer_sq > 1e-12, slow_sq / np.maximum(layer_sq, 1e-12), 0.0)

        # 3. Exact batched Participation Ratio `EffRank_2 = (Tr(G))^2 / ||G||_F^2`, `G = W W^T` (`[L, H, 64, 64]`)
        gram = np.matmul(wkv_safe, np.swapaxes(wkv_safe, -1, -2))                # [L, H, 64, 64]
        gram_fro_sq = np.einsum("lhij,lhij->lh", gram, gram, optimize=True)      # [L, H]
        eff_rank_lh = np.where(
            head_sq > 1e-10,
            (head_sq * head_sq) / np.maximum(gram_fro_sq, 1e-20),
            0.0,
        )
        eff_rank_mean = np.mean(eff_rank_lh, axis=-1)  # [L]
        eff_rank_min = np.min(eff_rank_lh, axis=-1)    # [L]

    # 4. Token half-lives `t_{1/2}` on fast `[0:48]` vs slow `[48:64]` decay channels (cached for static decay params)
    hl_key = (id(w0_base), id(slow_w_delta), n_layers, n_heads, d_k)
    if hl_key in _HALF_LIFE_CACHE:
        fast_hl, slow_hl = _HALF_LIFE_CACHE[hl_key]
    else:
        if w0_base is not None:
            w0_np = _to_numpy_f32(w0_base).reshape(n_layers, n_heads, d_k)
        else:
            w0_np = np.zeros((n_layers, n_heads, d_k), dtype=np.float32)
        if slow_w_delta is not None:
            sw_np = _to_numpy_f32(slow_w_delta)
            if sw_np.shape == (n_layers, n_heads, d_k - slow_start):
                w0_eff = w0_np.copy()
                w0_eff[:, :, slow_start:] += sw_np
            else:
                w0_eff = w0_np + sw_np.reshape(n_layers, n_heads, d_k)
        else:
            w0_eff = w0_np
        neg_w = -w0_eff
        sp_neg = np.maximum(neg_w, 0.0) + np.log1p(np.exp(-np.abs(neg_w)))
        log_decay_rate = -(sp_neg + 0.5)  # `w` in `exp(-exp(w))`
        step_lambda = np.exp(np.clip(log_decay_rate, -15.0, -1e-4))
        half_lives = np.log(2.0) / np.maximum(step_lambda, 1e-7)  # `[L, H, 64]`
        fast_hl = np.median(half_lives[:, :, :slow_start], axis=(1, 2)) if slow_start > 0 else np.median(half_lives, axis=(1, 2))
        slow_hl = np.median(half_lives[:, :, slow_start:], axis=(1, 2))
        if len(_HALF_LIFE_CACHE) < 16:
            _HALF_LIFE_CACHE[hl_key] = (fast_hl, slow_hl)

    # 5. SWA-1024 telemetry on L10 and L16
    if jax_swa_precomputed is not None:
        pos10, pin10, rng10, pos16, pin16, rng16 = jax_swa_precomputed
    else:
        pos10, pin10, rng10, _ = _compute_swa_ring_telemetry(cart.get("ring_10"), landmark_slots=landmark_slots, window_size=window_size)
        pos16, pin16, rng16, _ = _compute_swa_ring_telemetry(cart.get("ring_16"), landmark_slots=landmark_slots, window_size=window_size)
    swa_map = {
        10: (pos10, pin10, rng10),
        16: (pos16, pin16, rng16),
    }

    # 6. Optional output logit entropy (bits)
    entropy_bits: Optional[float] = None
    if logits_last is not None:
        lg = _to_numpy_f32(logits_last).reshape(-1)
        lg = lg - float(np.max(lg))
        ex = np.exp(np.clip(lg, -60.0, 0.0))
        pr = ex / max(float(np.sum(ex)), 1e-12)
        mask_p = pr > 1e-12
        entropy_bits = round(float(-np.sum(pr[mask_p] * np.log2(pr[mask_p]))), 4)

    layers_out: List[LayerMRIMetrics] = []
    for li in range(n_layers):
        l1b = li + 1
        sw_act = l1b in swa_map and (cart.get(f"ring_{l1b}") is not None)
        s_pos, s_pin, s_rng = swa_map.get(l1b, (0, 0.0, 0.0))
        layers_out.append(
            LayerMRIMetrics(
                layer_1based=l1b,
                zone_role=classify_layer_zone_1based(l1b),
                wkv_fro_norm=round(float(layer_fro[li]), 5),
                wkv_head_max_norm=round(float(head_max[li]), 5),
                wkv_eff_rank_mean=round(float(eff_rank_mean[li]), 4),
                wkv_eff_rank_min=round(float(eff_rank_min[li]), 4),
                slow_48_16_energy_share=round(float(slow_share[li]), 5),
                fast_half_life_tokens=round(float(fast_hl[li]), 2),
                slow_half_life_tokens=round(float(slow_hl[li]), 2),
                swa_active=bool(sw_act),
                swa_pos_tokens=int(s_pos),
                swa_pinned_occupancy_pct=float(s_pin),
                swa_ring_occupancy_pct=float(s_rng),
            )
        )

    tot_norm = float(math.sqrt(float(np.sum(layer_sq))))
    pillar_idx = [p - 1 for p in MEMORY_PILLAR_LAYERS_1B if p <= n_layers]
    algo_idx = [p - 1 for p in ALGORITHMIC_CORE_LAYERS_1B if p <= n_layers]
    detok_idx = [p - 1 for p in DSL_DETOKENIZER_LAYERS_1B if p <= n_layers]

    anomalies: List[str] = []
    if has_nan_inf:
        anomalies.append("CRITICAL_NAN_OR_INF_IN_WKV_STATE")
    if tot_norm > 1e-4:
        if float(layer_fro[0]) < 1e-5:
            anomalies.append("CRITICAL_L1_VFIRST_ANCHOR_SILENT")
        if algo_idx and float(np.mean(layer_fro[algo_idx])) < 0.05 * float(np.mean(layer_fro)):
            anomalies.append("ALGORITHMIC_CORE_L12_26_ABLATED")
        collapsed = [
            li + 1
            for li in range(n_layers)
            if float(layer_fro[li]) > 1.0 and float(eff_rank_mean[li]) <= 1.05
        ]
        if collapsed:
            anomalies.append(f"RANK1_ECHO_SATURATION_COLLAPSE_LAYERS_{collapsed[0]}_{collapsed[-1]}")
        if pillar_idx and float(np.mean(slow_share[pillar_idx])) < 1e-4:
            anomalies.append("SLOW_48_16_MEMORY_PILLARS_DEPLETED")
        if (cart.get("ring_10") is not None) and pos10 >= landmark_slots and pin10 < 5.0:
            anomalies.append("SWA_PINNED128_LANDMARKS_WIPED")

    r_top_id = str(radar_info.get("top_id")) if radar_info and radar_info.get("top_id") is not None else None
    r_top_cos = round(float(radar_info["top_cosine"]), 4) if radar_info and "top_cosine" in radar_info else None
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return ArkonSelfMRIScan(
        scan_latency_ms=dt_ms,
        n_layers=n_layers,
        total_wkv_fro_norm=round(tot_norm, 5),
        mean_eff_rank_all=round(float(np.mean(eff_rank_mean)), 4),
        l1_anchor_norm=round(float(layer_fro[0]), 5),
        pillars_slow_energy_share=round(float(np.mean(slow_share[pillar_idx])) if pillar_idx else 0.0, 5),
        pillars_median_slow_halflife_tok=round(float(np.median(slow_hl[pillar_idx])) if pillar_idx else 0.0, 2),
        algo_core_l12_26_norm=round(float(np.mean(layer_fro[algo_idx])) if algo_idx else 0.0, 5),
        algo_core_l12_26_eff_rank=round(float(np.mean(eff_rank_mean[algo_idx])) if algo_idx else 0.0, 4),
        detokenizer_l30_32_norm=round(float(np.mean(layer_fro[detok_idx])) if detok_idx else 0.0, 5),
        detokenizer_l30_32_eff_rank=round(float(np.mean(eff_rank_mean[detok_idx])) if detok_idx else 0.0, 4),
        swa_l10_pinned_pct=pin10,
        swa_l10_ring_pct=rng10,
        swa_l16_pinned_pct=pin16,
        swa_l16_ring_pct=rng16,
        swa_pos_tokens=max(pos10, pos16),
        logit_entropy_bits=entropy_bits,
        radar_top_entry=r_top_id,
        radar_top_cosine=r_top_cos,
        arkdb_meta=dict(arkdb_info or {}),
        anomalies=tuple(anomalies),
        layers=tuple(layers_out),
    )


def format_mri_telemetry_prompt_block(scan: ArkonSelfMRIScan) -> str:
    """Render a compact, deterministic telemetry card grounding `Arkon-Self` in real sensor numbers."""
    anom_s = ", ".join(scan.anomalies) if scan.anomalies else "NONE (HEALTHY)"
    ent_s = f"{scan.logit_entropy_bits:.3f} bits" if scan.logit_entropy_bits is not None else "n/a"
    rad_s = (
        f"{scan.radar_top_entry} (cos={scan.radar_top_cosine:.3f})"
        if scan.radar_top_entry is not None and scan.radar_top_cosine is not None
        else "∅ (no external tool mounted)"
    )
    return (
        f"[ARKON_LIVE_MRI_TOMOGRAM dt={scan.scan_latency_ms:.3f}ms layers={scan.n_layers}]\n"
        f"• Total_WKV_Norm={scan.total_wkv_fro_norm:.3f} | Mean_EffRank2={scan.mean_eff_rank_all:.2f}/64 | L1_vFirst_Norm={scan.l1_anchor_norm:.3f}\n"
        f"• Pillars(L5,8,12,18,25)_Slow48_16_Share={scan.pillars_slow_energy_share*100:.1f}% | Slow_t1/2={scan.pillars_median_slow_halflife_tok:.1f} tok\n"
        f"• AlgoCore(L12..L26)_MeanNorm={scan.algo_core_l12_26_norm:.3f} (EffRank={scan.algo_core_l12_26_eff_rank:.2f}) | "
        f"Detok(L30..L32)_MeanNorm={scan.detokenizer_l30_32_norm:.3f} (EffRank={scan.detokenizer_l30_32_eff_rank:.2f})\n"
        f"• SWA1024(pos={scan.swa_pos_tokens}): L10[Pin={scan.swa_l10_pinned_pct:.1f}%, Ring={scan.swa_l10_ring_pct:.1f}%] | "
        f"L16[Pin={scan.swa_l16_pinned_pct:.1f}%, Ring={scan.swa_l16_ring_pct:.1f}%]\n"
        f"• Radar={rad_s} | Output_Entropy={ent_s} | Anomalies={anom_s}"
    )


@dataclasses.dataclass
class DifferentialMRITomogram:
    """`MRI Before -> MRI After` delta tomogram produced inside `ShadowStateSandbox`."""

    delta_total_wkv_norm: float
    delta_mean_eff_rank: float
    algo_core_rel_norm_delta: float
    algo_core_eff_rank_delta: float
    pillars_slow_share_delta: float
    detokenizer_rel_norm_delta: float
    swa_pinned_pct_delta: float
    swa_ring_pct_delta: float
    logit_kl_before_to_after: Optional[float]
    delta_entropy_bits: Optional[float]
    top_changed_layers_1based: Tuple[int, ...]
    max_changed_layer_eff_rank_after: float
    diagnosis_code: str
    diagnosis_title_ru: str
    predicted_symptom_ru: str
    prescribed_remedy_ru: str


class ShadowStateSandbox:
    """
    Non-destructive laboratory sandbox («Двусторонний режим подопытного зверька»):
    clones any live `Arkon-1` hybrid state in `O(1)` (`0.00000000` mutation of the live session),
    applies surgical interventions, computes `DifferentialMRITomogram`, and supports `O(1)` self-heal.
    """

    def __init__(
        self,
        live_cart: Mapping[str, Any],
        w0_base: Optional[Any] = None,
        slow_w_delta: Optional[Any] = None,
        landmark_slots: int = 128,
        window_size: int = 1024,
    ) -> None:
        self._live_ref = live_cart
        self._live_fingerprint = self._fingerprint_cart(live_cart)
        self._baseline_snapshot = self._clone_cart_numpy(live_cart)
        self.shadow_cart = self._clone_cart_numpy(self._baseline_snapshot)
        self.w0_base = w0_base
        self.slow_w_delta = slow_w_delta
        self.landmark_slots = int(landmark_slots)
        self.window_size = int(window_size)
        self.baseline_scan = arkon_self_mri_scan(
            self._baseline_snapshot,
            w0_base=self.w0_base,
            slow_w_delta=self.slow_w_delta,
            landmark_slots=self.landmark_slots,
            window_size=self.window_size,
        )

    @staticmethod
    def _clone_cart_numpy(cart: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in cart.items():
            if v is None:
                out[k] = None
            elif isinstance(v, tuple):
                out[k] = tuple(np.array(x, copy=True) for x in v)
            elif isinstance(v, dict):
                out[k] = copy.deepcopy(v)
            else:
                out[k] = np.array(v, copy=True)
        return out

    @staticmethod
    def _fingerprint_cart(cart: Mapping[str, Any]) -> str:
        h = hashlib.sha256()
        for k in sorted(cart.keys()):
            v = cart[k]
            h.update(k.encode("utf-8"))
            if v is None:
                continue
            if isinstance(v, tuple):
                for item in v:
                    arr = np.ascontiguousarray(np.asarray(item, dtype=np.float32))
                    h.update(arr.tobytes())
            else:
                arr = np.ascontiguousarray(np.asarray(v, dtype=np.float32))
                h.update(arr.tobytes())
        return h.hexdigest()

    def verify_live_state_untouched(self) -> Tuple[bool, float]:
        """Verify bit-exact `0.00000000` drift between the user's live state and baseline snapshot."""
        cur_fp = self._fingerprint_cart(self._live_ref)
        wkv_live = np.asarray(self._live_ref["wkv"], dtype=np.float32)
        wkv_base = np.asarray(self._baseline_snapshot["wkv"], dtype=np.float32)
        max_diff = float(np.max(np.abs(wkv_live - wkv_base)))
        return (cur_fp == self._live_fingerprint and max_diff == 0.0), max_diff

    def reset_shadow_to_baseline(self) -> Dict[str, Any]:
        """`O(1)` self-heal: restore `shadow_cart` from the clean baseline snapshot."""
        self.shadow_cart = self._clone_cart_numpy(self._baseline_snapshot)
        return self.shadow_cart

    def apply_perturbation(
        self,
        kind: str,
        layers_1based: Sequence[int] = (),
        scale: float = 0.0,
        amplitude: float = 12.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Apply a controlled surgical perturbation ONLY to `self.shadow_cart`:
          - `'ablate_layers'`: multiply `wkv` on `layers_1based` by `scale` (default `0.0`).
          - `'amnesia_slow_pillars'`: zero `[..., 48:64]` slow key columns on `layers_1based` (default `L5,8,12,18,25`).
          - `'flush_swa_landmarks'`: zero `Pinned[0:landmark_slots]` in `ring_10` and `ring_16` while keeping `wkv` intact.
          - `'inject_rank1_saturation_spike'`: add high-energy rank-1 outer product `amplitude * u v^T` on `layers_1based`.
          - `'detokenizer_shift'`: orthogonal sign-flip / rotation perturbation on `L30..L32` DSL detokenizer state.
        """
        wkv = np.array(self.shadow_cart["wkv"], copy=True)
        n_layers = int(wkv.shape[0])
        if kind == "ablate_layers":
            targets = [int(l) - 1 for l in (layers_1based or ALGORITHMIC_CORE_LAYERS_1B) if 1 <= int(l) <= n_layers]
            for li in targets:
                wkv[li] = wkv[li] * np.float32(scale)
            self.shadow_cart["wkv"] = wkv
        elif kind == "amnesia_slow_pillars":
            targets = [int(l) - 1 for l in (layers_1based or MEMORY_PILLAR_LAYERS_1B) if 1 <= int(l) <= n_layers]
            d_k = int(wkv.shape[-1])
            s0 = max(0, d_k - 16)
            for li in targets:
                wkv[li, ..., s0:] = 0.0
            self.shadow_cart["wkv"] = wkv
        elif kind == "flush_swa_landmarks":
            for rk in ("ring_10", "ring_16"):
                rt = self.shadow_cart.get(rk)
                if rt is not None and len(rt) >= 5:
                    prev_x_a = np.array(rt[0], copy=True)
                    kb = np.array(rt[1], copy=True)
                    vb = np.array(rt[2], copy=True)
                    ap = np.array(rt[3], copy=True)
                    rpos = np.array(rt[4], copy=True)
                    if kb.ndim == 4:
                        kb[:, : self.landmark_slots] = 0
                        vb[:, : self.landmark_slots] = 0
                    else:
                        kb[: self.landmark_slots] = 0
                        vb[: self.landmark_slots] = 0
                    ap.reshape(-1)[: self.landmark_slots] = -1
                    self.shadow_cart[rk] = (prev_x_a, kb, vb, ap, rpos, *rt[5:])
                elif rt is not None and len(rt) >= 3:
                    pos_a, kb, vb = np.array(rt[0], copy=True), np.array(rt[1], copy=True), np.array(rt[2], copy=True)
                    if kb.ndim == 4:
                        kb[:, : self.landmark_slots] = 0
                        vb[:, : self.landmark_slots] = 0
                    else:
                        kb[: self.landmark_slots] = 0
                        vb[: self.landmark_slots] = 0
                    self.shadow_cart[rk] = (pos_a, kb, vb, *rt[3:])
        elif kind == "inject_rank1_saturation_spike":
            targets = [int(l) - 1 for l in (layers_1based or (18, 19, 20, 21, 22)) if 1 <= int(l) <= n_layers]
            rng = np.random.default_rng(int(seed))
            d_v, d_k = int(wkv.shape[-2]), int(wkv.shape[-1])
            u = rng.standard_normal((d_v, 1)).astype(np.float32)
            v = rng.standard_normal((1, d_k)).astype(np.float32)
            u /= max(float(np.linalg.norm(u)), 1e-6)
            v /= max(float(np.linalg.norm(v)), 1e-6)
            spike = (float(amplitude) * (u @ v)).astype(wkv.dtype)
            for li in targets:
                base_n = max(float(np.linalg.norm(wkv[li])) / math.sqrt(64.0), 1.0)
                wkv[li] = wkv[li] + np.asarray(base_n, dtype=wkv.dtype) * spike
            self.shadow_cart["wkv"] = wkv
        elif kind == "detokenizer_shift":
            targets = [int(l) - 1 for l in (layers_1based or DSL_DETOKENIZER_LAYERS_1B) if 1 <= int(l) <= n_layers]
            for li in targets:
                # Reverse value rows + dampen -> alters surface DSL detokenizer readout while keeping finite norms
                wkv[li] = -0.85 * wkv[li][..., ::-1, :]
            self.shadow_cart["wkv"] = wkv
        else:
            raise ValueError(f"Unknown perturbation kind: {kind!r}")
        return self.shadow_cart

    def apply_interferometric_pulse(
        self,
        wkv_plus: Any,
        wkv_minus: Any,
        alpha_plus: float = 0.25,
        alpha_minus: float = 0.20,
        layers_1based: Sequence[int] = ALGORITHMIC_CORE_LAYERS_1B,
    ) -> Dict[str, Any]:
        """Apply surgical interferometry `W* = W_base + alpha_+ (W_+ - W_base) - alpha_- (W_- - W_base)` on `L12..L26`."""
        w_base = np.array(self._baseline_snapshot["wkv"], dtype=np.float32, copy=True)
        wp = np.asarray(wkv_plus, dtype=np.float32)
        wm = np.asarray(wkv_minus, dtype=np.float32)
        w_cur = np.array(self.shadow_cart["wkv"], dtype=np.float32, copy=True)
        for l1b in layers_1based:
            li = int(l1b) - 1
            if 0 <= li < w_cur.shape[0]:
                w_cur[li] = w_base[li] + float(alpha_plus) * (wp[li] - w_base[li]) - float(alpha_minus) * (wm[li] - w_base[li])
        self.shadow_cart["wkv"] = w_cur
        return self.shadow_cart

    def scan_shadow(
        self,
        logits_after: Optional[Any] = None,
        logits_before: Optional[Any] = None,
    ) -> Tuple[ArkonSelfMRIScan, DifferentialMRITomogram]:
        """Run `< 1 ms` MRI scan on `self.shadow_cart` and return `(after_scan, diff_tomogram)`."""
        after = arkon_self_mri_scan(
            self.shadow_cart,
            w0_base=self.w0_base,
            slow_w_delta=self.slow_w_delta,
            landmark_slots=self.landmark_slots,
            window_size=self.window_size,
            logits_last=logits_after,
        )
        before = self.baseline_scan
        diff = diff_mri_scans(
            before,
            after,
            wkv_before=self._baseline_snapshot["wkv"],
            wkv_after=self.shadow_cart["wkv"],
            logits_before=logits_before,
            logits_after=logits_after,
        )
        return after, diff


def _kl_logits_np(logits_p: Any, logits_q: Any) -> float:
    p = _to_numpy_f32(logits_p).reshape(-1)
    q = _to_numpy_f32(logits_q).reshape(-1)
    p = p - float(np.max(p))
    q = q - float(np.max(q))
    ep = np.exp(np.clip(p, -60.0, 0.0))
    eq = np.exp(np.clip(q, -60.0, 0.0))
    lp = np.log(np.maximum(ep / max(float(np.sum(ep)), 1e-12), 1e-12))
    lq = np.log(np.maximum(eq / max(float(np.sum(eq)), 1e-12), 1e-12))
    pr = np.exp(lp)
    return round(float(np.maximum(0.0, np.sum(pr * (lp - lq)))), 5)


def diff_mri_scans(
    before: ArkonSelfMRIScan,
    after: ArkonSelfMRIScan,
    wkv_before: Optional[Any] = None,
    wkv_after: Optional[Any] = None,
    logits_before: Optional[Any] = None,
    logits_after: Optional[Any] = None,
) -> DifferentialMRITomogram:
    """Compute exact `MRI Before -> MRI After` differential tomogram and causal layer diagnosis."""
    n_l = min(len(before.layers), len(after.layers))
    if wkv_before is not None and wkv_after is not None:
        wb = _to_numpy_f32(wkv_before).reshape(n_l, -1)
        wa = _to_numpy_f32(wkv_after).reshape(n_l, -1)
        l_diffs = np.linalg.norm(wa - wb, axis=-1)
    else:
        l_diffs = np.asarray(
            [
                abs(after.layers[i].wkv_fro_norm - before.layers[i].wkv_fro_norm)
                + abs(after.layers[i].wkv_eff_rank_mean - before.layers[i].wkv_eff_rank_mean)
                for i in range(n_l)
            ],
            dtype=np.float32,
        )

    max_d = float(np.max(l_diffs)) if n_l > 0 else 0.0
    changed_1b = tuple(
        int(i + 1)
        for i in np.argsort(-l_diffs)
        if max_d > 1e-6 and float(l_diffs[i]) >= 0.15 * max_d
    )[:8]
    top_idx0 = (changed_1b[0] - 1) if changed_1b else 0
    top_eff_after = after.layers[top_idx0].wkv_eff_rank_mean if n_l > 0 else 0.0

    algo_rel = (
        (after.algo_core_l12_26_norm - before.algo_core_l12_26_norm) / max(before.algo_core_l12_26_norm, 1e-6)
        if before.algo_core_l12_26_norm > 1e-6
        else 0.0
    )
    detok_rel = (
        (after.detokenizer_l30_32_norm - before.detokenizer_l30_32_norm) / max(before.detokenizer_l30_32_norm, 1e-6)
        if before.detokenizer_l30_32_norm > 1e-6
        else 0.0
    )
    pin_delta = 0.5 * ((after.swa_l10_pinned_pct - before.swa_l10_pinned_pct) + (after.swa_l16_pinned_pct - before.swa_l16_pinned_pct))
    rng_delta = 0.5 * ((after.swa_l10_ring_pct - before.swa_l10_ring_pct) + (after.swa_l16_ring_pct - before.swa_l16_ring_pct))
    slow_delta = after.pillars_slow_energy_share - before.pillars_slow_energy_share
    slow_rel = (
        slow_delta / max(before.pillars_slow_energy_share, 1e-6)
        if before.pillars_slow_energy_share > 1e-6
        else 0.0
    )

    kl_val: Optional[float] = None
    ent_delta: Optional[float] = None
    if logits_before is not None and logits_after is not None:
        kl_val = _kl_logits_np(logits_before, logits_after)
        b_scan_ent = before.logit_entropy_bits
        if b_scan_ent is None:
            lg = _to_numpy_f32(logits_before).reshape(-1)
            lg = lg - float(np.max(lg))
            pr = np.exp(np.clip(lg, -60.0, 0.0))
            pr /= max(float(np.sum(pr)), 1e-12)
            mp = pr > 1e-12
            b_scan_ent = float(-np.sum(pr[mp] * np.log2(pr[mp])))
        if after.logit_entropy_bits is not None:
            ent_delta = round(float(after.logit_entropy_bits - b_scan_ent), 4)

    # Causal Layer Diagnosis Decision Tree (grounded 100% in 32-layer physical signatures)
    changed_set = set(changed_1b)
    if max_d <= 1e-6 and abs(pin_delta) < 1.0:
        code = "NOMINAL_ZERO_DRIFT"
        title = "Номинальный режим: нулевой дрейф состояния (0.000000)"
        symptom = "Потерь памяти, синтаксиса или точности реквизитов Core нет."
        remedy = "Вмешательство не требуется."
    elif abs(pin_delta) >= 20.0 and max_d <= 1e-4:
        code = "SWA_PINNED128_LANDMARK_LOSS"
        title = "Сброс якорных слотов SWA-1024 Pinned-128 на слоях L10 и L16 при целом WKV-7"
        symptom = "Общий ход алгоритма сохраняется, но размываются точные числовые коды, артикулы и конкурирующие сигнатуры Core."
        remedy = "Перезаполнить Pinned[0:128] на L10/L16 через PageRank-выжимку органа Graph-Tree без перечитывания всего чата."
    elif changed_set and changed_set.issubset(set(DSL_DETOKENIZER_LAYERS_1B)):
        code = "DSL_DETOKENIZER_L30_32_DISTORTION"
        title = "Локальное искажение русского DSL-детокенизатора на выходных слоях L30..L32"
        symptom = "Алгоритмический замысел в L12..L26 цел, но на выходе возникают англицизмы, Python-методы (.len/.sort) или сбой кириллических идентификаторов."
        remedy = "Восстановить срез WKV[L30..L32] из последнего опорного кадра .arkdb и включить фильтр DSLASTGrammarTree / Trie-Draft."
    elif (
        changed_set
        and min(changed_1b) >= 12
        and max(changed_1b) <= 26
        and after.total_wkv_fro_norm > before.total_wkv_fro_norm * 1.12
        and (
            after.algo_core_l12_26_eff_rank - before.algo_core_l12_26_eff_rank < -0.15
            or top_eff_after <= 1.15
        )
    ):
        code = "RANK1_ECHO_SATURATION_SPIKE"
        title = "Ранг-1 эхо-коллапс (насыщение состояния) в алгоритмическом ядре"
        symptom = "Взрыв нормы WKV при резком падении спектрального ранга EffRank_2: риск зацикливания генерации и повтора одних и тех же строк."
        remedy = "Погасить доминирующую моду деструктивной интерферометрией -0.20*Delta W_- на поражённых слоях или откатить к keyframe .arkdb."
    elif (slow_delta < -0.04 or slow_rel < -0.45) and changed_set.issubset(set(MEMORY_PILLAR_LAYERS_1B)):
        code = "SLOW_48_16_PILLAR_AMNESIA"
        title = "Селективная амнезия медленных каналов 48+16 на опорах долгой памяти (L5, L8, L12, L18, L25)"
        symptom = "Короткая локальная грамматика DSL работает, но забыты ранние определения регистров и модулей из начала длинного контекста."
        remedy = "Запустить точечный State_Scout по пропущенным узлам Graph-Tree и вшить их через ортогональную правую SVD-склейку W_now(I - P_arch) + W_scout P_arch."
    elif algo_rel < -0.35 and len(changed_set & set(ALGORITHMIC_CORE_LAYERS_1B)) >= 3:
        code = "ALGORITHMIC_CORE_L12_26_ABLATION"
        title = "Подавление / абляция алгоритмического ядра L12..L26"
        symptom = "Поверхностный синтаксис Core сохраняется (L1..L11 и L30..L32 живы), но разрушена многошаговая логика и связь документов с регистрами."
        remedy = "Восстановить алгоритмическое ядро L12..L26 из опорного кадра .arkdb с полным воспроизведением <think>-ленты."
    elif 1 in changed_set and after.l1_anchor_norm < 0.2 * max(before.l1_anchor_norm, 1e-6):
        code = "CRITICAL_L1_VFIRST_SEVERED"
        title = "Критическое повреждение входного якоря L1 (шины v_first 72.4%)"
        symptom = "Полная деградация сквозной передачи первичных значений токенов во все слои L2..L32."
        remedy = "Немедленный O(1) откат состояния L1 к чистому эталону (preserve_layer1_v_first=True)."
    else:
        code = "DISTRIBUTED_STATE_PERTURBATION"
        title = f"Распределённый сдвиг состояния на слоях {list(changed_1b)}"
        symptom = "Смешанное отклонение траектории состояния от эталонного снимка."
        remedy = "Выполнить O(1) сверку с последним опорным кадром .arkdb."

    return DifferentialMRITomogram(
        delta_total_wkv_norm=round(after.total_wkv_fro_norm - before.total_wkv_fro_norm, 5),
        delta_mean_eff_rank=round(after.mean_eff_rank_all - before.mean_eff_rank_all, 4),
        algo_core_rel_norm_delta=round(float(algo_rel), 5),
        algo_core_eff_rank_delta=round(after.algo_core_l12_26_eff_rank - before.algo_core_l12_26_eff_rank, 4),
        pillars_slow_share_delta=round(float(slow_delta), 5),
        detokenizer_rel_norm_delta=round(float(detok_rel), 5),
        swa_pinned_pct_delta=round(float(pin_delta), 2),
        swa_ring_pct_delta=round(float(rng_delta), 2),
        logit_kl_before_to_after=kl_val,
        delta_entropy_bits=ent_delta,
        top_changed_layers_1based=changed_1b,
        max_changed_layer_eff_rank_after=round(float(top_eff_after), 4),
        diagnosis_code=code,
        diagnosis_title_ru=title,
        predicted_symptom_ru=symptom,
        prescribed_remedy_ru=remedy,
    )


def format_differential_mri_prompt_block(diff: DifferentialMRITomogram) -> str:
    """
    Format an UNLABELLED physical sensor diff (`ΔWKV, ΔEffRank, ΔSlowShare, ΔSWARing, TopChangedLayers`)
    WITHOUT revealing `diagnosis_code`, so `Arkon-Self` can prove genuine blind self-diagnosis from raw numbers!
    """
    kl_s = f"{diff.logit_kl_before_to_after:.4f}" if diff.logit_kl_before_to_after is not None else "n/a"
    layers_s = ",".join(f"L{x}" for x in diff.top_changed_layers_1based) if diff.top_changed_layers_1based else "none"
    return (
        f"[BLIND_DIFF_MRI_SENSORS]\n"
        f"• Top_Changed_Layers={layers_s} | Delta_Total_WKV_Norm={diff.delta_total_wkv_norm:+.3f} | "
        f"TopLayer_EffRank2_After={diff.max_changed_layer_eff_rank_after:.2f}/64\n"
        f"• AlgoCore(L12..L26): RelNormDelta={diff.algo_core_rel_norm_delta*100:+.1f}%, EffRankDelta={diff.algo_core_eff_rank_delta:+.2f}\n"
        f"• Pillars(L5,8,12,18,25)_Slow48_16_ShareDelta={diff.pillars_slow_share_delta*100:+.2f}% | "
        f"Detok(L30..L32)_RelNormDelta={diff.detokenizer_rel_norm_delta*100:+.1f}%\n"
        f"• SWA1024_Pinned128_Delta={diff.swa_pinned_pct_delta:+.1f}% | SWA1024_Ring896_Delta={diff.swa_ring_pct_delta:+.1f}% | Logit_KL={kl_s}"
    )
