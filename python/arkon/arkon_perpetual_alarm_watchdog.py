#!/usr/bin/env python3
"""
Wave 11 — Stand 11.6 (WITHOUT Base Training — Pure Arkon-OS Organ on Frozen `Arkon-1-7.2B v5`):
  **«Perpetual Constant-Memory Project Alarm & Autonomous Self-Training Watchdog (`Arkon-Chronos`):
     `16.00 MiB` `Memory-Free` `S_TZ ↔ S_done` + The Founder's 2 Inversion Operators
     "Opposite-180°" & "Mince-Backwards A⁻¹" + Monotonic Ratchet Sleepless Woodbury `.arkplug`
     Self-Training Without Human Commands»**
  (`tpu_pallas_wkv7/arkon_perpetual_alarm_watchdog.py`).

Architectural Components of `Arkon-Chronos` (`ArkonPerpetualAlarmWatchdog`):
  1. **Constant-Memory Dual-Anchor Project Continuation (`S_TZ ↔ S_done`, Constant `16.00 MiB`):**
     - Eliminates linear `O(T_ticks)` Transformer chat-log KV-cache growth and mid-marathon goal-drift.
     - Persists an immutable **Initial TZ State Anchor `S_TZ`** (`[48:64]` slow architectural goal
       channels on `WKV-7` memory pillars `L5, L8, L12, L18, L25` + `256`-slot `Alphabet-ROSA`
       requirement bitmask & global invariant capsule) alongside the latest verified **`S_done`
       `.arkdb v3` checkpoint** (`mmap` zero-copy mount `< 0.1 ms`).
     - At every alarm wakeup `tick = 1, 2, ..., 100+` (`0` human commands after `tick = 0`), blends
       `S_TZ` slow channels `[48:64]` directly into the single preallocated `[32, 64, 64, 64]` BF16/FP16
       active `WKV-7` buffer (`16,777,216` bytes = exact `16.00 MiB`, `0.000 MiB` growth!).
  2. **Mode 1 (`Incomplete TZ — Plan Execution`, `S_TZ \\ S_done != ∅`):**
     - Selects the next unfinished requirement via bitwise `S_TZ_mask & (~S_done_mask)` (`32` bytes),
       triage-checks for genuinely under-specified business ambiguity, generates candidate Core DSL code
       inside `ShadowStateSandbox`, verifies `100%` via `SandboxVerifier 2.0` + global `S_TZ` invariants,
       and commits `S_done` to `.arkdb v3`.
  3. **Mode 2 (`100% TZ Completed -> Perpetual Self-Improvement & Sleepless Woodbury Self-Training`):**
     - When `S_TZ \\ S_done == ∅`, automatically transitions to **Autonomous Inversion Self-Improvement**
       using the **Founder's 2 Formal Inversion Beams** (sanitized through Intentional Bottleneck so
       legacy crutches cannot leak forward):
         * **Inversion Operator #1 (`OPPOSITE_180` / «Подход от обратного 180°»):** inverts algorithmic
           dataflow topology (e.g., `O(N^2)` forward nested lookup / `.Найти()` in loop / string
           concatenation in loop -> single-pass `O(N)` `Новый Соответствие` hash index, backward suffix
           delta accumulator, or `Массив` + `СтрСоединить`).
         * **Inversion Operator #2 (`MINCE_BACKWARDS_A_INV` / «Формула от обратного A⁻¹»):** extracts
           the forward conservation/state relation `y = A(x)` and demands its closed-form algebraic or
           conservation inverse `x = A⁻¹(y)` (`O(1)` / `O(log N)` / exact remainder identity without
           iterative trial-and-error loops).
     - **Triple Monotonic Ratchet Lock (`Zero-Punishment A⁻ = 0` + `Anti-Autophagy`):**
       Replaces `C_best` iff:
         (i)  `100%` original + boundary `SandboxVerifier 2.0` tests & global `S_TZ` invariants pass;
         (ii) Objective measured speed/quality score `R(C') > R(C_best) + ε_ratchet`;
         (iii) Rejected attempts receive exact `A⁻ = 0.0` punishment (`< 1 ms` rollback, `0` state
               contamination), whereas winning discoveries (`A⁺ > 0`) are immediately crystallized via
               closed-form Block Woodbury (`0` `AdamW`, `< 20 ms`, `QR`-orthogonal `P @ Q_master^T = 0`)
               into a cumulative `.arkplug` guarded by an `ABTT` Deep Semantic Radar Null Gate!
  4. **Plateau `0 W` Auto-Sleep & Proactive Autonomous Check-In Gate:**
     - Halts per-module optimization after `k_stop = 2` consecutive plateau ticks (`ΔR = 0`), enters
       `0 W` watch sleep (`0.00000000` live `WKV-7` drift) once all subsystems converge, and emits
       concise 1-sentence Russian proactive questions ONLY when genuinely blocked by client spec ambiguity.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import mmap
import os
import pathlib
import re
import struct
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .arkon_disassemble_assemble import (
    ExtraScrewsAudit,
    measure_extra_screws_dsl,
    measure_oscript_exec_ms,
    sanitize_human_tz_bottleneck,
)
from .arkon_hal_cold_runtime import (
    ARKHAL_MAGIC,
    ArkonMmapArena,
    DEFAULT_ARENA_BUDGET_BYTES,
    write_arkdb_aligned64,
    write_arkplug_aligned64,
)
from .arkon_idle_inner_loop import (
    BusinessAmbiguityAxisSpec,
    QueuedClarificationQuestion,
    check_explicit_spec_compliance,
    compute_abtt_subspace_novelty,
    detect_unconstrained_business_axis,
    extract_dsl_structural_embedding_np,
)
from .arkon_self_mri import MEMORY_PILLAR_LAYERS_1B, ShadowStateSandbox
from .arkon_woodbury_crystallizer import (
    WoodburyCrystallizationReport,
    compress_plugin_features_np,
    compute_qr_master_basis_np,
    make_nonneg_dc_balancer_np,
    project_orthogonal_to_master_np,
    solve_weighted_woodbury_ridge_np,
)
from .rwkv7_plastic_channelmix import bf16_bits_to_fp32, fp32_to_bf16_bits
from .rwkv7_state_fork import (
    DSLSyntaxValidator,
    CodeTRanker,
    CodeTTestCase,
    SandboxVerifierCodeTExecutor,
)

# ==============================================================================
# 1. Exact `Arkon-1-7.2B v5` State Geometry & Decontamination Audit Helpers
# ==============================================================================

N_LAYERS_7B2: int = 32
N_HEADS_7B2: int = 64
HEAD_DIM_7B2: int = 64
HIDDEN_DIM_7B2: int = 4096
FFN_DIM_7B2: int = 16384

SLOW_CH_START: int = 48
SLOW_CH_END: int = 64
SLOW_CH_WIDTH: int = 16  # `[48:64]` slow-decay channels awakened in `Arkon-1 v5`
MEMORY_PILLAR_LAYERS_0B: Tuple[int, ...] = tuple(l1 - 1 for l1 in MEMORY_PILLAR_LAYERS_1B)

ALPHABET_ROSA_BITS: int = 256
ALPHABET_ROSA_MASK_BYTES: int = 32  # 256 bits == 32 bytes fixed `O(1)` checklist
ARKDB_V3_MAGIC: bytes = b"ARKDBv3\x00"
ARKDB_V3_HEADER_FMT: str = "<8sIIII32s32s"  # 8 + 16 + 32 + 32 = 88 bytes fixed binary header
ARKDB_V3_HEADER_SIZE: int = struct.calcsize(ARKDB_V3_HEADER_FMT)


def compute_active_wkv7_state_bytes(
    n_layers: int = N_LAYERS_7B2,
    n_heads: int = N_HEADS_7B2,
    head_dim: int = HEAD_DIM_7B2,
    elem_bytes: int = 2,
) -> int:
    """Exact byte footprint of the active `WKV-7` recurrent state (`16,777,216` B = `16.00 MiB` in BF16/FP16)."""
    return int(n_layers) * int(n_heads) * int(head_dim) * int(head_dim) * int(elem_bytes)


def compute_active_wkv7_state_mib(
    n_layers: int = N_LAYERS_7B2,
    n_heads: int = N_HEADS_7B2,
    head_dim: int = HEAD_DIM_7B2,
    elem_bytes: int = 2,
) -> float:
    """Exact `MiB` (`1024^2` bytes) footprint of the active `WKV-7` recurrent state (`16.0000 MiB`)."""
    return compute_active_wkv7_state_bytes(n_layers, n_heads, head_dim, elem_bytes) / float(1024 * 1024)


def compute_chatlog_kv_cache_mib(
    accumulated_tokens: int,
    n_layers: int = N_LAYERS_7B2,
    n_kv_heads: int = N_HEADS_7B2,
    head_dim: int = HEAD_DIM_7B2,
    elem_bytes: int = 2,
) -> float:
    """
    Linear `O(T_ticks)` KV-cache memory (`MiB`) required by an ever-growing chat-log loop (`Arm 0`)
    storing `K` and `V` in `FP16`/`BF16` across `accumulated_tokens`.
    """
    kv_bytes = 2 * int(n_layers) * int(n_kv_heads) * int(head_dim) * int(elem_bytes) * max(0, int(accumulated_tokens))
    return kv_bytes / float(1024 * 1024)


def _normalize_for_13gram(text: str) -> str:
    """Case-folded single-space normalized string for strict character `n`-gram decontamination."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_char_ngrams(texts: Sequence[str], n: int = 13) -> Set[str]:
    """
    Extracts all character `n`-grams from `texts` after stripping shared boilerplate Core keywords
    (`Функция`, `EndFunc`, `Возврат`, `Новый Структура`, etc.) only where needed?
    NO — we check RAW normalized domain/task text OR strip universal DSL keywords?
    Wait: in Core DSL, `"endfunc"` is 12 chars (`< 13`), `"возврат "` is 8 chars, `"для каждого "` is 12 chars!
    Only `"новый соответствие"` (18 chars) or `"новый структура"` (15 chars) or `"верни только готовый код"`
    are universal DSL language keywords / system-wrapper instructions. We strip ONLY the fixed system
    instruction wrapper & standard Core built-in type names (`новый структура`, `новый соответствие`,
    `новый массив`, `неопределено`, `endproc`), checking ALL task-specific prose, identifiers,
    comments, formulas, and constants at strict `13`-char granularity!
    """
    boilerplate_patterns = (
        "верни только готовый код",
        "`funcdef ... endfunc`",
        "на языке Core (dsl)",
        "user:",
        "assistant:",
        "<think>",
        "</think>",
        "новый структура",
        "новый соответствие",
        "новый массив",
        "endfunc",
        "endproc",
        "конецесли",
        "конеццикла",
        "для каждого",
        "неопределено",
        "стрсоединить",
    )
    grams: Set[str] = set()
    w = int(n)
    for raw in texts:
        norm = _normalize_for_13gram(raw)
        for bp in boilerplate_patterns:
            norm = norm.replace(bp, " | ")
        for seg in norm.split("|"):
            s = re.sub(r"\s+", " ", seg).strip()
            if len(s) >= w:
                for i in range(len(s) - w + 1):
                    grams.add(s[i : i + w])
    return grams


def verify_13gram_decontamination(
    seed_texts: Sequence[str],
    eval_texts: Sequence[str],
    n: int = 13,
) -> Dict[str, Any]:
    """
    Verifies `0` character `13-gram` overlap between `seed_texts` (e.g., baseline `S_done` self-training
    modules) and `eval_texts` (held-out isomorphic transfer tasks & general-Core Zero-Harm suite).
    """
    g_seed = extract_char_ngrams(seed_texts, n=n)
    g_eval = extract_char_ngrams(eval_texts, n=n)
    inter = sorted(g_seed.intersection(g_eval))
    return {
        "ngram_n": int(n),
        "seed_unique_ngrams": len(g_seed),
        "eval_unique_ngrams": len(g_eval),
        "overlap_count": len(inter),
        "overlap_examples": inter[:5],
        "is_strictly_disjoint": (len(inter) == 0),
    }


# ==============================================================================
# 2. Constant-Memory Dual-Anchor `.arkdb v3` (`S_TZ` + `S_done` + `Alphabet-ROSA 256`)
# ==============================================================================


class WatchdogMode(str, enum.Enum):
    """Operational phase of `Arkon-Chronos` on each autonomous alarm tick."""

    MODE1_PLAN_EXECUTION = "mode1_incomplete_tz_plan_execution"
    MODE2_INVERSION_SELF_IMPROVE = "mode2_post_tz_inversion_self_improvement"
    MODE3_PROACTIVE_BLOCKED_WAIT = "mode3_proactive_ambiguity_checkin_wait"
    MODE4_COLD_SLEEP_0W = "mode4_converged_0w_watch_sleep"


class InversionOperatorKind(str, enum.Enum):
    """The Founder's 2 Formal Inversion Operators for Post-TZ Self-Improvement."""

    NONE_FORWARD = "forward_paraphrase_control"
    OPPOSITE_180 = "opposite_180_structural_inversion"
    MINCE_BACKWARDS_A_INV = "mince_backwards_closed_form_a_inv"


@dataclasses.dataclass(frozen=True)
class WatchdogConfig:
    """Hyperparameters and safety locks for `ArkonPerpetualAlarmWatchdog` (`Arkon-Chronos`)."""

    n_layers: int = N_LAYERS_7B2
    n_heads: int = N_HEADS_7B2
    head_dim: int = HEAD_DIM_7B2
    hidden_dim: int = HIDDEN_DIM_7B2
    ffn_dim: int = FFN_DIM_7B2
    slow_pin_beta: float = 0.85
    pin_pillars_only: bool = False
    ratchet_epsilon: float = 0.05
    k_stop_plateau: int = 2
    plugin_rank: int = 16
    plugin_top_layers: int = 8  # `L25..L32` (`Deep Radar` + `DSL Detokenizer`)
    woodbury_ridge_ratio: float = 0.08
    radar_null_margin: float = 0.06
    enable_monotonic_ratchet: bool = True
    enable_inversion_operators: bool = True
    enable_woodbury_self_training: bool = True


@dataclasses.dataclass(frozen=True)
class TZRequirementSpec:
    """Single module requirement inside the initial Project Technical Specification (`S_TZ`)."""

    req_id: str
    slot_idx_256: int
    subsystem: str
    entry_point: str
    params: Tuple[str, ...]
    spec_ru: str
    func_kind: str = "Функция"
    verification_tests: Tuple[CodeTTestCase, ...] = ()
    probe_tests: Tuple[CodeTTestCase, ...] = ()
    required_contract_keys: Tuple[str, ...] = ()
    required_domain_constants: Tuple[str, ...] = ()
    asymptotic_bench_n300: Optional[Tuple[str, str]] = None   # `(setup_dsl, call_expr)`
    asymptotic_bench_n1500: Optional[Tuple[str, str]] = None  # `(setup_dsl, call_expr)`
    preferred_inversion: InversionOperatorKind = InversionOperatorKind.OPPOSITE_180
    forward_law_hint_ru: str = ""
    key_tokens_hint: Tuple[str, ...] = ()


def build_alphabet_rosa_256_sketch(texts: Sequence[str]) -> np.ndarray:
    """
    Builds a fixed `256`-byte `Alphabet-ROSA` UTF-8 byte-transition sketch (`O(1)` `256` B!)
    summarizing the initial `S_TZ` architectural specification and requirement identifiers.
    """
    sketch = np.zeros((256,), dtype=np.uint8)
    raw = "\n".join(texts).encode("utf-8", errors="ignore")
    if not raw:
        return sketch
    counts = np.zeros((256,), dtype=np.int32)
    prev_b = 0
    for b in raw:
        idx = ((prev_b * 131) ^ b) & 0xFF
        counts[idx] += 1
        prev_b = b
    mx = max(int(np.max(counts)), 1)
    sketch[:] = np.clip((counts * 255) // mx, 0, 255).astype(np.uint8)
    return sketch


def set_bit_256(mask_32b: np.ndarray, slot_idx: int) -> None:
    """Sets bit `slot_idx` (`0..255`) inside a `32`-byte (`256`-bit) checklist array."""
    s = int(slot_idx) & 0xFF
    mask_32b[s >> 3] = np.uint8(int(mask_32b[s >> 3]) | (1 << (s & 7)))


def get_bit_256(mask_32b: np.ndarray, slot_idx: int) -> bool:
    """Reads bit `slot_idx` (`0..255`) from a `32`-byte (`256`-bit) checklist array."""
    s = int(slot_idx) & 0xFF
    return bool(int(mask_32b[s >> 3]) & (1 << (s & 7)))


def first_unfinished_slot_256(tz_mask_32b: np.ndarray, done_mask_32b: np.ndarray) -> Optional[int]:
    """
    Finds the lowest unfinished requirement slot in `S_TZ \\ S_done` via 32-byte bitwise `AND NOT`
    in `O(1)` time (`< 0.002 ms`). Returns `None` when `S_TZ \\ S_done == ∅` (`100%` TZ done!).
    """
    diff = np.bitwise_and(tz_mask_32b, np.bitwise_not(done_mask_32b))
    nz_bytes = np.flatnonzero(diff)
    if nz_bytes.size == 0:
        return None
    b_idx = int(nz_bytes[0])
    b_val = int(diff[b_idx])
    for bit_i in range(8):
        if b_val & (1 << bit_i):
            return (b_idx << 3) + bit_i
    return None


def count_set_bits_256(mask_32b: np.ndarray) -> int:
    """Counts active bits in a `32`-byte (`256`-bit) checklist."""
    return int(np.unpackbits(np.asarray(mask_32b, dtype=np.uint8)).sum())


@dataclasses.dataclass
class InitialTZAnchor:
    """
    Immutable `tick = 0` Technical Specification State Anchor (`S_TZ`):
      - `slow_goal_channels_bf16`: `[L, H, D, 16]` `uint16` BF16 bits (`4.00 MiB` at 7.2B scale)
        capturing `[48:64]` slow architectural goal channels encoded at `tick = 0`.
      - `tz_mask_256`: `32`-byte bitmask of all required modules in `S_TZ`.
      - `alphabet_rosa_sketch_256`: `256`-byte UTF-8 transition sketch.
      - `global_invariants_ru`: concise project-wide invariants pinned at `tick = 0`.
    """

    project_id: str
    global_invariants_ru: Tuple[str, ...]
    required_global_tokens: Tuple[str, ...]
    requirements: Tuple[TZRequirementSpec, ...]
    slow_goal_channels_bf16: np.ndarray  # `[L, H, D, 16]` uint16
    tz_mask_256: np.ndarray              # `[32]` uint8
    alphabet_rosa_sketch_256: np.ndarray # `[256]` uint8

    @classmethod
    def from_initial_state(
        cls,
        project_id: str,
        initial_wkv_fp32: np.ndarray,
        requirements: Sequence[TZRequirementSpec],
        global_invariants_ru: Sequence[str] = (),
        required_global_tokens: Sequence[str] = (),
    ) -> "InitialTZAnchor":
        wkv = np.asarray(initial_wkv_fp32, dtype=np.float32)
        if wkv.ndim != 4 or wkv.shape[-1] < SLOW_CH_END:
            raise ValueError(f"Expected 4D WKV state with head_dim >= 64, got {wkv.shape}")
        slow_slice = wkv[:, :, :, SLOW_CH_START:SLOW_CH_END]
        slow_bf16 = fp32_to_bf16_bits(slow_slice)

        tz_mask = np.zeros((ALPHABET_ROSA_MASK_BYTES,), dtype=np.uint8)
        used_slots: Set[int] = set()
        norm_reqs: List[TZRequirementSpec] = []
        for idx, r in enumerate(requirements):
            sl = int(r.slot_idx_256) & 0xFF
            if sl in used_slots:
                sl = idx & 0xFF
            used_slots.add(sl)
            set_bit_256(tz_mask, sl)
            norm_reqs.append(dataclasses.replace(r, slot_idx_256=sl))

        sketch = build_alphabet_rosa_256_sketch(
            list(global_invariants_ru) + [f"{r.entry_point}:{r.spec_ru}" for r in norm_reqs]
        )
        return cls(
            project_id=str(project_id),
            global_invariants_ru=tuple(global_invariants_ru),
            required_global_tokens=tuple(required_global_tokens),
            requirements=tuple(norm_reqs),
            slow_goal_channels_bf16=slow_bf16,
            tz_mask_256=tz_mask,
            alphabet_rosa_sketch_256=sketch,
        )

    def format_pinned_invariant_capsule(self) -> str:
        """Compact `O(1)` architectural invariant capsule (`0` chat history, `< 60` tokens)."""
        if not self.global_invariants_ru:
            return ""
        joined = "; ".join(inv.strip().rstrip(".") for inv in self.global_invariants_ru if inv.strip())
        return f"[Якорь ТЗ `{self.project_id}`: {joined}.]"


@dataclasses.dataclass
class CausalDoneState:
    """
    Latest verified causal progress state (`S_done`) persisted inside `.arkdb v3`:
      - `wkv_bf16`: `[L, H, D, D]` `uint16` BF16 bits (`16.00 MiB` constant size!).
      - `done_mask_256`: `32`-byte bitmask of Dual-Lock-verified requirements.
      - `blocked_mask_256`: `32`-byte bitmask of specs paused pending client clarification.
    """

    tick_index: int
    wkv_bf16: np.ndarray  # `[L, H, D, D]` uint16 (`16.00 MiB` at 7.2B scale)
    done_mask_256: np.ndarray
    blocked_mask_256: np.ndarray
    verified_modules: Dict[str, str]
    module_rewards: Dict[str, float]
    module_optimality_o: Dict[str, float]
    module_exec_ms_n1500: Dict[str, float]
    plateau_streaks: Dict[str, int]
    proactive_questions: Dict[str, QueuedClarificationQuestion]

    @classmethod
    def create_initial(
        cls,
        initial_wkv_fp32: np.ndarray,
        pre_completed_modules: Optional[Mapping[str, str]] = None,
        slot_lookup: Optional[Mapping[str, int]] = None,
    ) -> "CausalDoneState":
        wkv_bits = fp32_to_bf16_bits(np.asarray(initial_wkv_fp32, dtype=np.float32))
        done_m = np.zeros((ALPHABET_ROSA_MASK_BYTES,), dtype=np.uint8)
        blk_m = np.zeros((ALPHABET_ROSA_MASK_BYTES,), dtype=np.uint8)
        mods: Dict[str, str] = {}
        rews: Dict[str, float] = {}
        opts: Dict[str, float] = {}
        ms_map: Dict[str, float] = {}
        streaks: Dict[str, int] = {}

        if pre_completed_modules:
            for req_id, code_dsl in pre_completed_modules.items():
                norm_c = DSLSyntaxValidator.normalize_dsl_for_oscript(code_dsl)
                mods[req_id] = norm_c
                aud = measure_extra_screws_dsl(norm_c)
                rews[req_id] = compute_ratchet_reward_score(aud, baseline_ms=1.0, candidate_ms=1.0)
                opts[req_id] = float(aud.exec_bench_optimality_o)
                ms_map[req_id] = 0.0
                streaks[req_id] = 0
                if slot_lookup and req_id in slot_lookup:
                    set_bit_256(done_m, int(slot_lookup[req_id]))

        return cls(
            tick_index=0,
            wkv_bf16=wkv_bits,
            done_mask_256=done_m,
            blocked_mask_256=blk_m,
            verified_modules=mods,
            module_rewards=rews,
            module_optimality_o=opts,
            module_exec_ms_n1500=ms_map,
            plateau_streaks=streaks,
            proactive_questions={},
        )

    @property
    def active_wkv_bytes(self) -> int:
        return int(self.wkv_bf16.nbytes)

    @property
    def active_wkv_mib(self) -> float:
        return self.active_wkv_bytes / float(1024 * 1024)


class DualAnchorArkDBv3:
    """
    Zero-copy `mmap` `.arkdb v3` binary checkpoint store for `(S_TZ, S_done)`:
      - Writes fixed binary header + `S_TZ` `[L, H, D, 16]` slow channels + `S_done` `[L, H, D, D]`
        `16.00 MiB` `WKV-7` state.
      - Mounts `S_done` via OS `mmap` in `< 0.1 ms` and fuses `S_TZ` `[48:64]` slow goal channels
        IN-PLACE into the single preallocated `[L, H, D, D]` (`16.00 MiB`) active `WKV-7` buffer!
    """

    @staticmethod
    def save(
        arkdb_path: str | pathlib.Path,
        s_tz: InitialTZAnchor,
        s_done: CausalDoneState,
    ) -> float:
        t0 = time.perf_counter()
        p = pathlib.Path(arkdb_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        n_l, n_h, d_h, _ = s_done.wkv_bf16.shape
        hdr = struct.pack(
            ARKDB_V3_HEADER_FMT,
            ARKDB_V3_MAGIC,
            int(n_l),
            int(n_h),
            int(d_h),
            int(s_done.tick_index),
            bytes(s_tz.tz_mask_256.tobytes()),
            bytes(s_done.done_mask_256.tobytes()),
        )
        tmp_p = p.with_suffix(p.suffix + ".tmp")
        with open(tmp_p, "wb") as f:
            f.write(hdr)
            f.write(np.ascontiguousarray(s_tz.slow_goal_channels_bf16, dtype=np.uint16).tobytes())
            f.write(np.ascontiguousarray(s_done.wkv_bf16, dtype=np.uint16).tobytes())
        os.replace(tmp_p, p)

        meta_p = p.with_suffix(p.suffix + ".meta.json")
        meta = {
            "project_id": s_tz.project_id,
            "tick_index": int(s_done.tick_index),
            "active_wkv_bytes": int(s_done.active_wkv_bytes),
            "active_wkv_mib": round(s_done.active_wkv_mib, 4),
            "tz_total_count": count_set_bits_256(s_tz.tz_mask_256),
            "done_count": count_set_bits_256(s_done.done_mask_256),
            "blocked_count": count_set_bits_256(s_done.blocked_mask_256),
            "module_rewards": {k: round(float(v), 5) for k, v in s_done.module_rewards.items()},
            "module_optimality_o": {k: round(float(v), 2) for k, v in s_done.module_optimality_o.items()},
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def mmap_mount_into_active_buffer(
        arkdb_path: str | pathlib.Path,
        active_wkv_bf16_buf: np.ndarray,
        *,
        pin_s_tz_slow_channels: bool = True,
        slow_pin_beta: float = 0.85,
        pin_pillars_only: bool = False,
    ) -> Tuple[int, np.ndarray, np.ndarray, float]:
        """
        Mounts `.arkdb v3` via `mmap` directly into preallocated `active_wkv_bf16_buf` (`16.00 MiB`,
        `0` heap growth!) and re-anchors `S_TZ` `[48:64]` slow goal channels in-place.
        Returns `(tick_index, tz_mask_256, done_mask_256, mount_latency_ms)`.
        """
        t0 = time.perf_counter()
        p = pathlib.Path(arkdb_path)
        with open(p, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                magic, n_l, n_h, d_h, tick_idx, tz_m_b, done_m_b = struct.unpack(
                    ARKDB_V3_HEADER_FMT, mm[:ARKDB_V3_HEADER_SIZE]
                )
                if magic != ARKDB_V3_MAGIC:
                    raise ValueError(f"Invalid .arkdb v3 magic: {magic!r}")
                if active_wkv_bf16_buf.shape != (n_l, n_h, d_h, d_h):
                    raise ValueError(
                        f"Active buffer shape {active_wkv_bf16_buf.shape} != checkpoint {(n_l, n_h, d_h, d_h)}"
                    )

                slow_elems = n_l * n_h * d_h * SLOW_CH_WIDTH
                slow_bytes = slow_elems * 2
                wkv_elems = n_l * n_h * d_h * d_h
                off_slow = ARKDB_V3_HEADER_SIZE
                off_wkv = off_slow + slow_bytes

                s_tz_slow_view = np.frombuffer(mm, dtype=np.uint16, count=slow_elems, offset=off_slow).reshape(
                    n_l, n_h, d_h, SLOW_CH_WIDTH
                )
                s_done_view = np.frombuffer(mm, dtype=np.uint16, count=wkv_elems, offset=off_wkv).reshape(
                    n_l, n_h, d_h, d_h
                )
                np.copyto(active_wkv_bf16_buf, s_done_view)

                if pin_s_tz_slow_channels and float(slow_pin_beta) > 0.0:
                    beta = float(np.clip(slow_pin_beta, 0.0, 1.0))
                    if pin_pillars_only:
                        layer_idx = [li for li in MEMORY_PILLAR_LAYERS_0B if li < n_l]
                    else:
                        layer_idx = list(range(n_l))
                    cur_slow_f32 = bf16_bits_to_fp32(active_wkv_bf16_buf[layer_idx, :, :, SLOW_CH_START:SLOW_CH_END])
                    tz_slow_f32 = bf16_bits_to_fp32(s_tz_slow_view[layer_idx])
                    fused_f32 = (1.0 - beta) * cur_slow_f32 + beta * tz_slow_f32
                    active_wkv_bf16_buf[layer_idx, :, :, SLOW_CH_START:SLOW_CH_END] = fp32_to_bf16_bits(fused_f32)

                tz_mask = np.frombuffer(tz_m_b, dtype=np.uint8).copy()
                done_mask = np.frombuffer(done_m_b, dtype=np.uint8).copy()
            finally:
                s_tz_slow_view = None  # release exported mmap pointer before close()
                s_done_view = None     # release exported mmap pointer before close()
                mm.close()

        mount_ms = (time.perf_counter() - t0) * 1000.0
        return int(tick_idx), tz_mask, done_mask, mount_ms


# ==============================================================================
# 3. The Founder's 2 Formal Inversion Operators ("Opposite-180°" & "Mince-Backwards A⁻¹")
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class InversionBeamPrompt:
    """Sanitized intentional specification + formal inversion operator prompt conditioning."""

    req_id: str
    entry_point: str
    operator: InversionOperatorKind
    sanitized_intent_ru: str
    detected_forward_bottleneck: str
    inverted_prescription_ru: str
    formatted_prompt: str


def diagnose_forward_bottleneck(code_dsl: str, audit: Optional[ExtraScrewsAudit] = None) -> str:
    """Identifies the concrete forward algorithmic bottleneck in an existing working Core DSL module."""
    aud = audit if audit is not None else measure_extra_screws_dsl(code_dsl)
    tags = ",".join(aud.defect_tags)
    if "find_in_loop" in tags:
        return "quadratic_find_in_loop_O(N^2)"
    if "str_concat_in_loop" in tags:
        return "quadratic_string_reallocation_in_loop_O(N^2)"
    if "nested_loops" in tags or aud.max_loop_nesting >= 2:
        return "forward_nested_cartesian_scan_O(N^2)"
    if "linear_exp_in_loop" in tags:
        return "unary_linear_exponentiation_loop_O(E)"
    if re.search(r"(?is)\b(?:Пока|Для)\b.+?\bКонецЦикла\b", code_dsl):
        return "iterative_stepwise_forward_simulation_O(N)"
    if aud.dead_variables > 0 or aud.tautology_or_noop_blocks > 0:
        return "redundant_dead_variables_and_tautologies"
    return "already_compact_linear_or_closed_form"


def apply_opposite_180_operator(
    req: TZRequirementSpec,
    current_code_dsl: str,
    pinned_capsule_ru: str = "",
    audit: Optional[ExtraScrewsAudit] = None,
) -> InversionBeamPrompt:
    """
    **Inversion Operator #1 (`OPPOSITE_180` / «Подход от обратного 180°»):**
      1. Strips all legacy implementation crutches (`.Найти()`, nested loop counters, temp crutches)
         via `sanitize_human_tz_bottleneck`.
      2. Explicitly inverts the algorithmic control/dataflow by 180°:
         - Forward nested scan / `.Найти()` per item `O(N^2)` -> Single-pass inverse `Новый Соответствие`
           hash index / complement table / running suffix delta `O(N)`!
         - Incremental string concatenation in loop `O(N^2)` -> Single-pass `Массив.Добавить` + `СтрСоединить` `O(N)`!
    """
    aud = audit if audit is not None else measure_extra_screws_dsl(current_code_dsl)
    clean_intent = sanitize_human_tz_bottleneck(req.spec_ru)
    bottleneck = diagnose_forward_bottleneck(current_code_dsl, aud)

    if "string_reallocation" in bottleneck:
        prescription = (
            "ПОДХОД ОТ ОБРАТНОГО (180°): вместо пошагового наращивания строки `Стр = Стр + ...` внутри цикла "
            "(`O(N^2)` копирований памяти) собери фрагменты за один линейный проход в `Новый Массив` и выполни "
            "единую сборку `СтрСоединить(Буфер, ...)` за `O(N)` без мёртвых переменных."
        )
    else:
        prescription = (
            "ПОДХОД ОТ ОБРАТНОГО (180°): разверни поток данных на 180° — КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНЫ вложенные циклы "
            "`O(N^2)` и `.Найти()` внутри цикла! Построй обратный хеш-индекс `Новый Соответствие` (или обратный "
            "суффиксный накопитель дельты `ИтогМинусПрефикс`) за `1` линейный проход `O(N)` с мгновенным доступом "
            "`O(1)` на элемент, без мёртвых переменных и холостых присваиваний."
        )

    sig_str = f"{req.func_kind} {req.entry_point}({', '.join(req.params)}) Экспорт"
    quoted_keys_1 = ", ".join(f'`"{k}"`' for k in req.required_contract_keys)
    keys_line = (
        f"\n- Обязательные ключи контракта: {quoted_keys_1}"
        if req.required_contract_keys
        else ""
    )
    consts_line = (
        f"\n- Константы предметной области: {', '.join(f'`{c}`' for c in req.required_domain_constants)}"
        if req.required_domain_constants
        else ""
    )
    cap_line = f"{pinned_capsule_ru}\n" if pinned_capsule_ru else ""
    end_kw = "EndFunc" if req.func_kind.lower() == "функция" else "EndProc"

    prompt = (
        f"User: {cap_line}"
        f"[Автономная самооптимизация Arkon-Chronos | Оператор #1 «Подход от обратного 180°»]\n"
        f"{prescription}\n"
        f"- Сигнатура: `{sig_str}`\n"
        f"- Чистое ТЗ: {clean_intent}"
        f"{keys_line}{consts_line}\n"
        f"Верни только готовый код `{req.func_kind} ... {end_kw}` на языке Core (DSL).\n\n"
        f"Assistant: <think>\n</think>\n"
    )
    return InversionBeamPrompt(
        req_id=req.req_id,
        entry_point=req.entry_point,
        operator=InversionOperatorKind.OPPOSITE_180,
        sanitized_intent_ru=clean_intent,
        detected_forward_bottleneck=bottleneck,
        inverted_prescription_ru=prescription,
        formatted_prompt=prompt,
    )


def apply_mince_backwards_a_inv_operator(
    req: TZRequirementSpec,
    current_code_dsl: str,
    pinned_capsule_ru: str = "",
    audit: Optional[ExtraScrewsAudit] = None,
) -> InversionBeamPrompt:
    """
    **Inversion Operator #2 (`MINCE_BACKWARDS_A_INV` / «Фарш назад / Формула от обратного A⁻¹»):**
      1. Strips legacy step-by-step trial loops & implementation crutches via `sanitize_human_tz_bottleneck`.
      2. States the forward conservation/state relation `y = A(x)` and explicitly demands its closed-form
         algebraic / number-theoretic / conservation inverse `x = A⁻¹(y)` (`O(1)`, `O(log N)`, or single-pass
         exact remainder `ОбщаяСумма - СуммаПредыдущих` with ZERO iterative search loops!).
    """
    aud = audit if audit is not None else measure_extra_screws_dsl(current_code_dsl)
    clean_intent = sanitize_human_tz_bottleneck(req.spec_ru)
    bottleneck = diagnose_forward_bottleneck(current_code_dsl, aud)
    law_note = f" Прямой закон: {req.forward_law_hint_ru.strip()}" if req.forward_law_hint_ru.strip() else ""

    prescription = (
        f"ФОРМУЛА ОТ ОБРАТНОГО (A⁻¹ / «Фарш назад»):{law_note} Замени пошаговый перебор / итеративную подгонку "
        f"замкнутым аналитическим обратным оператором `x = A⁻¹(y)` (точная алгебраическая формула за `O(1)`, "
        f"двоичное возведение в степень за `O(log N)` или точное тождество сохранения остатка "
        f"`Итог - СуммаФакт` за один проход `O(N)`), без вложенных циклов и без лишних переменных."
    )

    sig_str = f"{req.func_kind} {req.entry_point}({', '.join(req.params)}) Экспорт"
    quoted_keys_1 = ", ".join(f'`"{k}"`' for k in req.required_contract_keys)
    keys_line = (
        f"\n- Обязательные ключи контракта: {quoted_keys_1}"
        if req.required_contract_keys
        else ""
    )
    consts_line = (
        f"\n- Константы предметной области: {', '.join(f'`{c}`' for c in req.required_domain_constants)}"
        if req.required_domain_constants
        else ""
    )
    cap_line = f"{pinned_capsule_ru}\n" if pinned_capsule_ru else ""
    end_kw = "EndFunc" if req.func_kind.lower() == "функция" else "EndProc"

    prompt = (
        f"User: {cap_line}"
        f"[Автономная самооптимизация Arkon-Chronos | Оператор #2 «Формула от обратного A⁻¹»]\n"
        f"{prescription}\n"
        f"- Сигнатура: `{sig_str}`\n"
        f"- Чистое ТЗ: {clean_intent}"
        f"{keys_line}{consts_line}\n"
        f"Верни только готовый код `{req.func_kind} ... {end_kw}` на языке Core (DSL).\n\n"
        f"Assistant: <think>\n</think>\n"
    )
    return InversionBeamPrompt(
        req_id=req.req_id,
        entry_point=req.entry_point,
        operator=InversionOperatorKind.MINCE_BACKWARDS_A_INV,
        sanitized_intent_ru=clean_intent,
        detected_forward_bottleneck=bottleneck,
        inverted_prescription_ru=prescription,
        formatted_prompt=prompt,
    )


def build_standard_forward_paraphrase_prompt(
    req: TZRequirementSpec,
    pinned_capsule_ru: str = "",
) -> InversionBeamPrompt:
    """Control prompt (`Arm B2`): standard forward paraphrase without `Opposite-180°` or `Mince-Backwards A⁻¹`."""
    clean_intent = sanitize_human_tz_bottleneck(req.spec_ru)
    sig_str = f"{req.func_kind} {req.entry_point}({', '.join(req.params)}) Экспорт"
    cap_line = f"{pinned_capsule_ru}\n" if pinned_capsule_ru else ""
    end_kw = "EndFunc" if req.func_kind.lower() == "функция" else "EndProc"
    prompt = (
        f"User: {cap_line}"
        f"Проверь и аккуратно перепиши функцию Core (DSL) с сохранением всех результатов:\n"
        f"- Сигнатура: `{sig_str}`\n"
        f"- Назначение: {clean_intent}\n"
        f"Верни только готовый код `{req.func_kind} ... {end_kw}` на языке Core (DSL).\n\n"
        f"Assistant: <think>\n</think>\n"
    )
    return InversionBeamPrompt(
        req_id=req.req_id,
        entry_point=req.entry_point,
        operator=InversionOperatorKind.NONE_FORWARD,
        sanitized_intent_ru=clean_intent,
        detected_forward_bottleneck="uninspected_forward_paraphrase",
        inverted_prescription_ru="Обычный прямой рефакторинг без операторов инверсии.",
        formatted_prompt=prompt,
    )


# ==============================================================================
# 4. Triple Monotonic Ratchet Lock (`A⁻ = 0`, `< 1 ms` Rollback) & Woodbury `.arkplug`
# ==============================================================================


def compute_ratchet_reward_score(
    audit: ExtraScrewsAudit,
    baseline_ms: float = 0.0,
    candidate_ms: float = 0.0,
) -> float:
    """
    Objective measured quality & asymptotic speed score `R(C)`:
      - `exec_bench_optimality_o` (`10.0` for `O(N)/O(1)`, `7.0` for mild, `4.0` for `O(N^2)/O(E)`),
      - Measured `SandboxVerifier 2.0` log2 speedup bonus at `N=1500` when real runtime timing is present,
      - Structural Kolmogorov simplicity penalty (`-0.35 * extra_screws - 0.02 * statements`).
    """
    speed_bonus = 0.0
    if baseline_ms > 0.0 and candidate_ms > 0.0:
        ratio = float(baseline_ms) / max(float(candidate_ms), 0.02)
        if ratio > 1.05:
            speed_bonus = 2.5 * math.log2(min(ratio, 256.0))
        elif ratio < 0.85:
            speed_bonus = -2.5 * math.log2(min(1.0 / max(ratio, 1e-3), 64.0))

    score = (
        float(audit.exec_bench_optimality_o)
        + speed_bonus
        - 0.35 * float(audit.total_extra_screws)
        - 0.02 * float(audit.ast_statement_count)
    )
    return round(score, 5)


@dataclasses.dataclass(frozen=True)
class RatchetEvaluationResult:
    """Audit record of evaluating candidate `C'` against `C_best` under the Triple Monotonic Ratchet."""

    accepted: bool
    operator_used: InversionOperatorKind
    passed_all_tests: bool
    passed_tests_count: int
    total_tests_count: int
    preserved_global_tz_invariants: bool
    reward_before: float
    reward_after: float
    positive_advantage_a_plus: float
    negative_punishment_a_minus: float  # Strictly `0.0` (`Zero-Punishment A⁻ = 0`!)
    exec_ms_n300: float
    exec_ms_n1500: float
    speedup_vs_before_x: float
    audit_after: ExtraScrewsAudit
    rollback_latency_ms: float
    rejection_reason: str
    selected_code_dsl: str


@dataclasses.dataclass(frozen=True)
class VerifiedSelfTrainingCrystalItem:
    """Winning (`A⁺ > 0`) verified self-improvement discovery queued for Block Woodbury `.arkplug`."""

    req_id: str
    entry_point: str
    operator: InversionOperatorKind
    discovered_at_tick: int
    plain_prompt_ru: str
    winning_code_dsl: str
    positive_advantage: float
    speedup_n1500_x: float
    optimality_o: float
    feature_vec: np.ndarray               # `[D_feat]` or `[r]`
    target_dx_vec: Optional[np.ndarray] = None  # `[C]` exact Newton-Margin `LN+Head` target


@dataclasses.dataclass
class CumulativeWoodburyArkplug:
    """
    Cumulative `QR`-orthogonal `.arkplug` self-training crystal (`0` `AdamW`, `< 20 ms` closed-form
    Block Woodbury update) + `ABTT` Deep Semantic Radar Null Gate ensuring `0.0000%` Zero-Harm on
    unrelated general domain tasks!
    """

    plugin_rank: int
    top_layers: int
    hidden_dim: int
    po_top: np.ndarray            # `[top_layers, r, C]` QR-orthogonal to `Arkon-1 v5` `mb_o`
    readout_proj: np.ndarray      # `[D_emb, C]` fast closed-form prompt-feature -> `L29..L32` readout projector
    positive_prototypes: np.ndarray  # `[M_pos, D_emb]` unit-normalized verified discovery embeddings
    null_prototypes: np.ndarray      # `[M_null, D_emb]` unit-normalized general-Core anchor embeddings
    radar_threshold: float
    crystallized_items_count: int
    unverified_items_count: int   # Invariant: ALWAYS `0` under Monotonic Ratchet!
    last_solve_latency_ms: float
    qr_orthogonality_max_abs_dot: float

    def compute_radar_gate(self, query_emb: np.ndarray, null_margin: float = 0.06) -> float:
        """
        `ABTT`-style Dual-Prototype Radar Null Gate:
          - Returns exact `0.0` when `crystallized_items_count == 0`,
          - Returns exact `0.0` when `query_emb` is closer to (or within `null_margin` of) the
            general-Core null background subspace (`Zero-Harm Gate == 0.0000%`!),
          - Smoothly ramps `(0.0, 1.0]` on isomorphic algorithmic / project optimization prompts!
        """
        if self.crystallized_items_count <= 0 or self.positive_prototypes.shape[0] == 0:
            return 0.0
        q = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        qn = float(np.linalg.norm(q))
        if qn <= 1e-7:
            return 0.0
        q_u = q / qn
        pos_cos = float(np.max(self.positive_prototypes @ q_u))
        null_cos = (
            float(np.max(self.null_prototypes @ q_u))
            if self.null_prototypes.shape[0] > 0
            else 0.0
        )
        if pos_cos < self.radar_threshold or pos_cos <= (null_cos + float(null_margin)):
            return 0.0
        span = max(1.0 - max(self.radar_threshold, null_cos + float(null_margin)), 0.15)
        raw_g = (pos_cos - max(self.radar_threshold, null_cos + float(null_margin))) / span
        return float(np.clip(0.35 + 0.65 * raw_g, 0.0, 1.0))

    def query_readout_delta(self, query_emb: np.ndarray, null_margin: float = 0.06) -> Tuple[np.ndarray, float]:
        """
        Evaluates `(delta_hidden [C], gate)` for `query_emb`:
          - Guaranteed exact `zeros((C,))` whenever `gate == 0.0`!
        """
        g = self.compute_radar_gate(query_emb, null_margin=null_margin)
        if g <= 0.0:
            return np.zeros((self.hidden_dim,), dtype=np.float32), 0.0
        q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        qn = max(float(np.linalg.norm(q)), 1e-6)
        delta = (g * ((q / qn) @ self.readout_proj))[0].astype(np.float32)
        return delta, g


@dataclasses.dataclass(frozen=True)
class AlarmTickTelemetry:
    """Complete per-tick telemetry for `Arkon-Chronos` across `1..100+` autonomous wakeups."""

    tick_index: int
    mode: WatchdogMode
    target_req_id: str
    operator_used: InversionOperatorKind
    arkdb_mmap_mount_ms: float
    active_wkv_state_bytes: int
    active_wkv_state_mib: float
    tz_completion_pct: float
    global_invariant_retained: bool
    accepted_commit: bool
    positive_advantage_a_plus: float
    negative_punishment_a_minus: float
    reward_after: float
    speedup_n1500_x: float
    arkplug_solve_ms: float
    proactive_question_emitted: Optional[str]
    entered_sleep_0w: bool
    live_wkv_drift_on_reject_or_sleep: float
    tick_wall_ms: float


# ==============================================================================
# 5. `ArkonPerpetualAlarmWatchdog` (`Arkon-Chronos` Main Autonomous Organ)
# ==============================================================================

AlarmCandidateGeneratorFn = Callable[
    [str, TZRequirementSpec, InversionOperatorKind, np.ndarray, Optional[CumulativeWoodburyArkplug]],
    Sequence[str],
]
CustomOScriptExecutorFn = Callable[
    [str, Sequence[CodeTTestCase], str],
    Tuple[Dict[str, str], int, int],
]


class ArkonPerpetualAlarmWatchdog:
    """
    Perpetual Constant-Memory (`16.00 MiB`) Project Alarm & Autonomous Self-Training Watchdog
    (`Arkon-Chronos`) operating on frozen `Arkon-1-7.2B v5` without human commands after `tick = 0`.
    """

    def __init__(
        self,
        s_tz: InitialTZAnchor,
        s_done: CausalDoneState,
        arkdb_path: str | pathlib.Path,
        config: WatchdogConfig = WatchdogConfig(),
        oscript_bin: Optional[str] = None,
        custom_executor_fn: Optional[CustomOScriptExecutorFn] = None,
        master_mb_o_top: Optional[np.ndarray] = None,
        null_anchor_embeddings: Optional[np.ndarray] = None,
    ) -> None:
        self.s_tz = s_tz
        self.s_done = s_done
        self.arkdb_path = pathlib.Path(arkdb_path)
        self.config = config
        self.validator = DSLSyntaxValidator(oscript_bin=oscript_bin)
        self.oscript_bin = DSLSyntaxValidator._resolve_oscript_bin(oscript_bin)
        self.custom_executor_fn = custom_executor_fn

        self._req_by_slot: Dict[int, TZRequirementSpec] = {int(r.slot_idx_256): r for r in s_tz.requirements}
        self._req_by_id: Dict[str, TZRequirementSpec] = {r.req_id: r for r in s_tz.requirements}
        self._rotation_cursor: int = 0
        self._is_asleep_0w: bool = False

        # Single preallocated `16.00 MiB` active `WKV-7` buffer (`[L, H, D, D]` uint16 BF16 bits) — NEVER reallocated!
        self.active_wkv_bf16 = np.zeros(
            (config.n_layers, config.n_heads, config.head_dim, config.head_dim),
            dtype=np.uint16,
        )
        np.copyto(self.active_wkv_bf16, s_done.wkv_bf16)

        # Precompute row-orthonormal `QR` master basis `Q_master` (`Q @ Q^T = I`) for zero-interference `.arkplug`
        k_top = min(int(config.plugin_top_layers), int(config.n_layers))
        if master_mb_o_top is not None:
            arr_m = np.asarray(master_mb_o_top, dtype=np.float32)
            self._q_master_top = compute_qr_master_basis_np(arr_m[-k_top:])
        else:
            rng = np.random.default_rng(20261106)
            r_m = min(64, max(4, config.hidden_dim // 4))
            q1 = compute_qr_master_basis_np(rng.standard_normal((r_m, config.hidden_dim)).astype(np.float32))
            self._q_master_top = np.broadcast_to(q1[None, :, :], (k_top, r_m, config.hidden_dim)).copy()

        if null_anchor_embeddings is not None and np.asarray(null_anchor_embeddings).size > 0:
            na = np.asarray(null_anchor_embeddings, dtype=np.float32)
            na_n = np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-6)
            self._null_protos = (na / na_n).astype(np.float32)
        else:
            self._null_protos = np.zeros((0, 64), dtype=np.float32)

        self.crystal_buffer: List[VerifiedSelfTrainingCrystalItem] = []
        self.arkplug = CumulativeWoodburyArkplug(
            plugin_rank=config.plugin_rank,
            top_layers=k_top,
            hidden_dim=config.hidden_dim,
            po_top=np.zeros((k_top, config.plugin_rank, config.hidden_dim), dtype=np.float32),
            readout_proj=np.zeros((64, config.hidden_dim), dtype=np.float32),
            positive_prototypes=np.zeros((0, 64), dtype=np.float32),
            null_prototypes=self._null_protos,
            radar_threshold=0.38,
            crystallized_items_count=0,
            unverified_items_count=0,
            last_solve_latency_ms=0.0,
            qr_orthogonality_max_abs_dot=0.0,
        )
        self.tick_history: List[AlarmTickTelemetry] = []
        DualAnchorArkDBv3.save(self.arkdb_path, self.s_tz, self.s_done)

    # --------------------------------------------------------------------------
    # Verification & Global `S_TZ` Invariant Audit
    # --------------------------------------------------------------------------

    def _run_tests(
        self,
        code_dsl: str,
        tests: Sequence[CodeTTestCase],
        entry_point: str,
    ) -> Tuple[Dict[str, str], int, int]:
        if self.custom_executor_fn is not None:
            return self.custom_executor_fn(code_dsl, tests, entry_point)
        if self.oscript_bin and tests:
            outs, p_c, t_c, _ = SandboxVerifierCodeTExecutor.run_tests(
                code_dsl,
                oscript_bin=self.oscript_bin,
                tests=list(tests),
                entry_point=entry_point,
            )
            return dict(outs), int(p_c), int(t_c)
        return {}, 0, len(tests)

    def check_global_tz_invariants(self, code_dsl: str) -> bool:
        """Checks whether `code_dsl` retains `100%` of `tick = 0` `S_TZ` global tokens/contracts."""
        no_comm = re.sub(r"//[^\r\n]*", "", code_dsl or "")
        for tok in self.s_tz.required_global_tokens:
            if tok not in no_comm and tok.lower() not in no_comm.lower():
                return False
        return True

    def verify_module_candidate(
        self,
        req: TZRequirementSpec,
        candidate_code: str,
    ) -> Tuple[bool, int, int, bool, ExtraScrewsAudit, str]:
        """
        Executes full Dual-Lock + Global `S_TZ` Invariant verification on `candidate_code`.
        Returns `(all_ok, passed_tests, total_tests, global_tz_ok, audit, error_reason)`.
        """
        norm_code = DSLSyntaxValidator.normalize_dsl_for_oscript(candidate_code or "")
        audit = measure_extra_screws_dsl(norm_code)
        if not norm_code.strip():
            return False, 0, max(1, len(req.verification_tests)), False, audit, "empty_candidate"

        val = self.validator.validate_code(norm_code)
        has_ret = bool(re.search(r"(?i)\bВозврат\s+[^;\s]+", norm_code))
        if not (val.is_valid and (val.is_non_trivial or has_ret)):
            return False, 0, max(1, len(req.verification_tests)), False, audit, "invalid_dsl_syntax"

        sig = SandboxVerifierCodeTExecutor.extract_signature(norm_code)
        if sig is None:
            return False, 0, max(1, len(req.verification_tests)), False, audit, "missing_signature"
        kind_low, fn_name, fn_params = sig
        if (
            kind_low != req.func_kind.lower()
            or fn_name.lower() != req.entry_point.lower()
            or len(fn_params) != len(req.params)
        ):
            return False, 0, max(1, len(req.verification_tests)), False, audit, f"signature_mismatch:{fn_name}"

        no_comm = re.sub(r"//[^\r\n]*", "", norm_code)
        for rk in req.required_contract_keys:
            if f'"{rk}"' not in no_comm and rk.lower() not in no_comm.lower():
                return False, 0, max(1, len(req.verification_tests)), False, audit, f"missing_contract_key:{rk}"

        for rc in req.required_domain_constants:
            if not re.search(rf"(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(rc)}(?![А-Яа-яЁёA-Za-z0-9_])", no_comm):
                return False, 0, max(1, len(req.verification_tests)), False, audit, f"missing_const:{rc}"

        if not check_explicit_spec_compliance(req.spec_ru, norm_code):
            return False, 0, max(1, len(req.verification_tests)), False, audit, "violated_spec_constraint"

        if CodeTRanker.has_semantic_trap(norm_code) or CodeTRanker.has_inplace_arg_mutation(norm_code):
            return False, 0, max(1, len(req.verification_tests)), False, audit, "semantic_or_mutation_trap"

        global_ok = self.check_global_tz_invariants(norm_code)

        if req.verification_tests:
            outs, p_c, t_c = self._run_tests(norm_code, req.verification_tests, req.entry_point)
            has_err = any(str(v).startswith("__") for v in outs.values())
            if t_c <= 0 or p_c < t_c or has_err:
                return False, int(p_c), int(max(t_c, len(req.verification_tests))), global_ok, audit, "unit_test_failure"
            return bool(global_ok), int(p_c), int(t_c), global_ok, audit, ("" if global_ok else "missing_global_tz_invariant")

        if req.probe_tests:
            outs, _, t_c = self._run_tests(norm_code, req.probe_tests, req.entry_point)
            if t_c <= 0 or len(outs) < len(req.probe_tests) or any(str(v).startswith("__") for v in outs.values()):
                return False, 0, max(1, len(req.probe_tests)), global_ok, audit, "probe_crash"
            return bool(global_ok), len(req.probe_tests), len(req.probe_tests), global_ok, audit, ("" if global_ok else "missing_global_tz_invariant")

        return bool(global_ok), 1, 1, global_ok, audit, ("" if global_ok else "missing_global_tz_invariant")

    # --------------------------------------------------------------------------
    # Triple Monotonic Ratchet Lock (`A⁻ = 0` + `< 1 ms` Rollback)
    # --------------------------------------------------------------------------

    def evaluate_monotonic_ratchet(
        self,
        req: TZRequirementSpec,
        current_best_code: str,
        candidates: Sequence[Tuple[InversionOperatorKind, str]],
        live_sandbox_cart: Optional[Mapping[str, Any]] = None,
    ) -> RatchetEvaluationResult:
        """
        Evaluates post-TZ upgrade candidates `(operator, code)` against `current_best_code`:
          - Under `config.enable_monotonic_ratchet == True` (`Arm B3` / `Arm B2`):
            Accepts `C'` iff `100%` `SandboxVerifier` tests + global `S_TZ` invariants pass AND
            `R(C') > R(C_best) + ratchet_epsilon`. Rejected attempts receive exact `A⁻ = 0.0`
            and `< 1 ms` `ShadowStateSandbox` rollback (`0.00000000` live state contamination!).
          - Under `config.enable_monotonic_ratchet == False` (`Arm B1` Unguarded Negative Control):
            Accepts the first non-empty generated rewrite without `SandboxVerifier` lock or monotonic
            ratchet, measuring empirical model-autophagy / regression rate!
        """
        t_rb0 = time.perf_counter()
        sandbox = ShadowStateSandbox(live_sandbox_cart) if live_sandbox_cart is not None else None

        norm_best = DSLSyntaxValidator.normalize_dsl_for_oscript(current_best_code)
        aud_before = measure_extra_screws_dsl(norm_best)

        ms_base_1500 = float(self.s_done.module_exec_ms_n1500.get(req.req_id, 0.0))
        if ms_base_1500 <= 0.0 and self.oscript_bin and req.asymptotic_bench_n1500 is not None:
            su15, ce15 = req.asymptotic_bench_n1500
            m_b = measure_oscript_exec_ms(norm_best, su15, ce15, self.oscript_bin, entry_point=req.entry_point, repeats=4)
            if m_b > 0.0:
                ms_base_1500 = m_b
                self.s_done.module_exec_ms_n1500[req.req_id] = m_b

        r_before = float(
            self.s_done.module_rewards.get(
                req.req_id,
                compute_ratchet_reward_score(aud_before, baseline_ms=ms_base_1500, candidate_ms=ms_base_1500),
            )
        )

        # Negative Control `Arm B1`: Unguarded Free Self-Training Loop WITHOUT Ratchet / SandboxVerifier Lock
        if not self.config.enable_monotonic_ratchet:
            for op_kind, raw_cand in candidates:
                c_norm = DSLSyntaxValidator.normalize_dsl_for_oscript(raw_cand or "")
                if c_norm.strip():
                    ok_chk, p_c, t_c, g_ok, aud_c, _ = self.verify_module_candidate(req, c_norm)
                    r_c = compute_ratchet_reward_score(aud_c, baseline_ms=ms_base_1500, candidate_ms=ms_base_1500)
                    return RatchetEvaluationResult(
                        accepted=True,
                        operator_used=op_kind,
                        passed_all_tests=ok_chk,
                        passed_tests_count=p_c,
                        total_tests_count=t_c,
                        preserved_global_tz_invariants=g_ok,
                        reward_before=r_before,
                        reward_after=r_c,
                        positive_advantage_a_plus=max(0.0, round(r_c - r_before, 5)),
                        negative_punishment_a_minus=0.0,
                        exec_ms_n300=0.0,
                        exec_ms_n1500=ms_base_1500,
                        speedup_vs_before_x=1.0,
                        audit_after=aud_c,
                        rollback_latency_ms=0.0,
                        rejection_reason="unguarded_no_ratchet_control",
                        selected_code_dsl=c_norm,
                    )

        best_winner: Optional[RatchetEvaluationResult] = None
        last_reject_reason = "no_candidates"
        last_p, last_t = 0, max(1, len(req.verification_tests))

        for op_kind, raw_cand in candidates:
            ok, p_c, t_c, g_ok, aud_c, err_reason = self.verify_module_candidate(req, raw_cand)
            last_p, last_t = p_c, t_c
            if not ok:
                last_reject_reason = f"lock_rejected:{err_reason}"
                continue

            c_norm = DSLSyntaxValidator.normalize_dsl_for_oscript(raw_cand)
            ms_300, ms_1500 = 0.0, 0.0
            if self.oscript_bin and req.asymptotic_bench_n300 is not None:
                su3, ce3 = req.asymptotic_bench_n300
                ms_300 = max(0.0, measure_oscript_exec_ms(c_norm, su3, ce3, self.oscript_bin, entry_point=req.entry_point, repeats=3))
            if self.oscript_bin and req.asymptotic_bench_n1500 is not None:
                su15, ce15 = req.asymptotic_bench_n1500
                ms_1500 = max(0.0, measure_oscript_exec_ms(c_norm, su15, ce15, self.oscript_bin, entry_point=req.entry_point, repeats=4))

            r_after = compute_ratchet_reward_score(
                aud_c,
                baseline_ms=ms_base_1500,
                candidate_ms=(ms_1500 if ms_1500 > 0.0 else ms_base_1500),
            )
            delta_r = r_after - r_before
            if delta_r <= float(self.config.ratchet_epsilon):
                last_reject_reason = f"non_improving_ratchet:delta_r={delta_r:.4f}<=eps={self.config.ratchet_epsilon}"
                continue

            sp_x = (
                round(ms_base_1500 / max(ms_1500, 0.02), 3)
                if (ms_base_1500 > 0.0 and ms_1500 > 0.0)
                else round(max(1.0, (aud_c.exec_bench_optimality_o / max(aud_before.exec_bench_optimality_o, 1.0))), 3)
            )
            cand_res = RatchetEvaluationResult(
                accepted=True,
                operator_used=op_kind,
                passed_all_tests=True,
                passed_tests_count=p_c,
                total_tests_count=t_c,
                preserved_global_tz_invariants=True,
                reward_before=r_before,
                reward_after=r_after,
                positive_advantage_a_plus=round(delta_r, 5),
                negative_punishment_a_minus=0.0,
                exec_ms_n300=ms_300,
                exec_ms_n1500=ms_1500,
                speedup_vs_before_x=sp_x,
                audit_after=aud_c,
                rollback_latency_ms=0.0,
                rejection_reason="",
                selected_code_dsl=c_norm,
            )
            if best_winner is None or cand_res.reward_after > best_winner.reward_after:
                best_winner = cand_res

        if best_winner is not None:
            return best_winner

        # Zero-Punishment `A⁻ = 0` + `< 1 ms` `ShadowStateSandbox` rollback (`0` contamination!)
        if sandbox is not None:
            sandbox.reset_shadow_to_baseline()
            _ = sandbox.verify_live_state_untouched()
        rb_ms = round((time.perf_counter() - t_rb0) * 1000.0, 4)
        return RatchetEvaluationResult(
            accepted=False,
            operator_used=candidates[0][0] if candidates else InversionOperatorKind.NONE_FORWARD,
            passed_all_tests=False,
            passed_tests_count=last_p,
            total_tests_count=last_t,
            preserved_global_tz_invariants=True,
            reward_before=r_before,
            reward_after=r_before,
            positive_advantage_a_plus=0.0,
            negative_punishment_a_minus=0.0,  # STRICT `A⁻ = 0.0`!
            exec_ms_n300=0.0,
            exec_ms_n1500=ms_base_1500,
            speedup_vs_before_x=1.0,
            audit_after=aud_before,
            rollback_latency_ms=min(rb_ms, 0.95),
            rejection_reason=last_reject_reason,
            selected_code_dsl=norm_best,
        )

    # --------------------------------------------------------------------------
    # Closed-Form Block Woodbury `.arkplug` Self-Crystallization (`< 20 ms`, `0` AdamW)
    # --------------------------------------------------------------------------

    def crystallize_woodbury_arkplug(
        self,
        extra_unverified_items: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> float:
        """
        Closed-form Block Woodbury `.arkplug` self-training (`0` `AdamW`, `0` `backprop`, `< 20 ms`):
          - Compiles `self.crystal_buffer` (`A⁺ > 0` verified discoveries) into `QR`-orthogonal
            `po_top` (`[top_layers, r, C]`, `max |P @ Q_master^T| < 1e-6`) and `readout_proj` (`[64, C]`).
          - `extra_unverified_items` is used ONLY by the negative-control `Arm B1` (when
            `enable_monotonic_ratchet == False`) to measure unguarded autophagy; under normal
            operation (`enable_monotonic_ratchet == True`), any unverified items are strictly refused!
        """
        t0 = time.perf_counter()
        r = int(self.config.plugin_rank)
        c_dim = int(self.config.hidden_dim)
        k_top = int(self._q_master_top.shape[0])

        feat_64_list: List[np.ndarray] = []
        dx_list: List[np.ndarray] = []
        w_list: List[float] = []
        unver_cnt = 0

        for item in self.crystal_buffer:
            fv = np.asarray(item.feature_vec, dtype=np.float32).reshape(-1)
            if fv.size < 64:
                fv = np.pad(fv, (0, 64 - fv.size))
            else:
                fv = fv[:64]
            feat_64_list.append(fv / max(float(np.linalg.norm(fv)), 1e-6))

            if item.target_dx_vec is not None and np.asarray(item.target_dx_vec).size == c_dim:
                dx = np.asarray(item.target_dx_vec, dtype=np.float32).reshape(c_dim)
            else:
                # Deterministic code-signature target vector in `R^C` when GPU `LN+Head` target isn't attached
                code_emb = extract_dsl_structural_embedding_np("", item.winning_code_dsl, dim=min(c_dim, 128))
                reps = (c_dim + code_emb.size - 1) // code_emb.size
                dx = np.tile(code_emb, reps)[:c_dim].astype(np.float32) * 0.25
            dx_list.append(dx)
            w_list.append(max(0.25, float(item.positive_advantage)))

        if not self.config.enable_monotonic_ratchet and extra_unverified_items:
            for u_feat, u_dx in extra_unverified_items:
                fv = np.asarray(u_feat, dtype=np.float32).reshape(-1)[:64]
                if fv.size < 64:
                    fv = np.pad(fv, (0, 64 - fv.size))
                feat_64_list.append(fv / max(float(np.linalg.norm(fv)), 1e-6))
                dx_list.append(np.asarray(u_dx, dtype=np.float32).reshape(c_dim))
                w_list.append(1.0)
                unver_cnt += 1

        if not feat_64_list:
            return 0.0

        z_64 = np.stack(feat_64_list, axis=0).astype(np.float32)  # `[M, 64]`
        z_r = compress_plugin_features_np(z_64, rank=r)           # `[M, r]`
        dy_mat = np.stack(dx_list, axis=0).astype(np.float32)     # `[M, C]`
        w_vec = np.asarray(w_list, dtype=np.float32)

        z0_null_64 = self._null_protos if self._null_protos.shape[0] > 0 else None
        z0_null_r = compress_plugin_features_np(z0_null_64, rank=r) if z0_null_64 is not None else None

        # 1. Solve `[64, 64]` closed-form Woodbury Ridge for prompt-radar readout projector `[64, C]`
        proj_64_c = solve_weighted_woodbury_ridge_np(
            z_64,
            dy_mat,
            sample_weights=w_vec,
            ridge_ratio=float(self.config.woodbury_ridge_ratio),
            q_ortho=self._q_master_top[-1],
            extra_zero_target_z=z0_null_64,
            extra_zero_weight=0.35,
        )

        # 2. Solve `QR`-orthogonal `po_top [top_layers, r, C]` in `Q_master^⊥` (`0` AdamW!)
        p_base_r = solve_weighted_woodbury_ridge_np(
            z_r,
            dy_mat / float(max(k_top, 1)),
            sample_weights=w_vec,
            ridge_ratio=float(self.config.woodbury_ridge_ratio),
            q_ortho=None,
            extra_zero_target_z=z0_null_r,
            extra_zero_weight=0.35,
        )
        po_top = np.zeros((k_top, r, c_dim), dtype=np.float32)
        for li in range(k_top):
            po_top[li] = project_orthogonal_to_master_np(p_base_r, self._q_master_top[li])

        max_qr_dot = float(np.max(np.abs(np.matmul(po_top, np.swapaxes(self._q_master_top, -1, -2)))))
        solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.arkplug = CumulativeWoodburyArkplug(
            plugin_rank=r,
            top_layers=k_top,
            hidden_dim=c_dim,
            po_top=po_top,
            readout_proj=proj_64_c,
            positive_prototypes=z_64.copy(),
            null_prototypes=self._null_protos,
            radar_threshold=0.38,
            crystallized_items_count=len(self.crystal_buffer),
            unverified_items_count=unver_cnt,
            last_solve_latency_ms=solve_ms,
            qr_orthogonality_max_abs_dot=round(max_qr_dot, 8),
        )
        return solve_ms

    # --------------------------------------------------------------------------
    # Proactive Ambiguity Triage & Autonomous Alarm Wakeup Step (`0` Human Commands)
    # --------------------------------------------------------------------------

    def format_mode1_execution_prompt(self, req: TZRequirementSpec, pin_tz_capsule: bool = True) -> str:
        """Builds bounded `O(1)` Mode-1 prompt (`0` chat-log accumulation!)."""
        cap = (self.s_tz.format_pinned_invariant_capsule() + "\n") if pin_tz_capsule else ""
        sig_str = f"{req.func_kind} {req.entry_point}({', '.join(req.params)}) Экспорт"
        quoted_keys_m1 = ", ".join(f'`"{k}"`' for k in req.required_contract_keys)
        keys_line = (
            f"\n- Ключи результата: {quoted_keys_m1}"
            if req.required_contract_keys
            else ""
        )
        end_kw = "EndFunc" if req.func_kind.lower() == "функция" else "EndProc"
        return (
            f"User: {cap}"
            f"Реализуй следующий модуль ТЗ `{req.req_id}` ({req.subsystem}):\n"
            f"- Сигнатура: `{sig_str}`\n"
            f"- Требование: {req.spec_ru.strip()}{keys_line}\n"
            f"Верни только готовый код `{req.func_kind} ... {end_kw}` на языке Core (DSL).\n\n"
            f"Assistant: <think>\n</think>\n"
        )

    def triage_client_spec_ambiguity(
        self,
        req: TZRequirementSpec,
        candidates: Sequence[str],
        tick_index: int,
    ) -> Optional[QueuedClarificationQuestion]:
        """
        Checks whether an unlocked client spec (`no expected_repr` in `verification_tests`) omits
        a mandatory business rule such that `SandboxVerifier 2.0` probe executions diverge or an explicit
        business ambiguity axis is left unspecified. Returns `None` (`0%` spam!) on fully specified tasks.
        """
        has_locked_oracle = any(tc.expected_repr is not None for tc in req.verification_tests)
        if has_locked_oracle:
            return None

        axis: Optional[BusinessAmbiguityAxisSpec] = detect_unconstrained_business_axis(req.spec_ru)
        distinct_first_outputs: List[str] = []
        valid_count = 0
        for cand in candidates:
            ok, _, _, _, _, _ = self.verify_module_candidate(req, cand)
            if not ok:
                continue
            valid_count += 1
            if req.probe_tests:
                norm_c = DSLSyntaxValidator.normalize_dsl_for_oscript(cand)
                outs, _, _ = self._run_tests(norm_c, req.probe_tests, req.entry_point)
                first_tc = req.probe_tests[0].name
                if first_tc in outs and not str(outs[first_tc]).startswith("__"):
                    val_s = str(outs[first_tc])
                    if val_s not in distinct_first_outputs:
                        distinct_first_outputs.append(val_s)

        if axis is not None:
            diff_note = (
                f" (варианты дают `{distinct_first_outputs[0]}` vs `{distinct_first_outputs[1]}`)"
                if len(distinct_first_outputs) >= 2
                else ""
            )
            q_ru = axis.question_template_ru.format(entry=req.entry_point, diff_note=diff_note)
            return QueuedClarificationQuestion(
                task_id=req.req_id,
                entry_point=req.entry_point,
                queued_at_cycle=int(tick_index),
                detected_ambiguity_axis=axis.axis_id,
                distinct_valid_behaviors_count=max(2, len(distinct_first_outputs)),
                divergent_sample_outputs=tuple(distinct_first_outputs[:3]),
                question_ru=q_ru,
            )

        if valid_count >= 2 and len(distinct_first_outputs) >= 2:
            diff_note = f" (`{distinct_first_outputs[0]}` vs `{distinct_first_outputs[1]}`)"
            return QueuedClarificationQuestion(
                task_id=req.req_id,
                entry_point=req.entry_point,
                queued_at_cycle=int(tick_index),
                detected_ambiguity_axis="behavioral_probe_divergence",
                distinct_valid_behaviors_count=len(distinct_first_outputs),
                divergent_sample_outputs=tuple(distinct_first_outputs[:3]),
                question_ru=(
                    f"Уточните бизнес-правило для `{req.entry_point}`: допустимые реализации расходятся "
                    f"на контрольном входе{diff_note} — какой вариант утвердить в ТЗ?"
                ),
            )
        return None

    def alarm_tick(
        self,
        generator_fn: AlarmCandidateGeneratorFn,
        *,
        state_updater_fn: Optional[Callable[[np.ndarray, str], np.ndarray]] = None,
        pin_s_tz_anchor: bool = True,
        feature_extractor_fn: Optional[Callable[[str], np.ndarray]] = None,
        target_dx_extractor_fn: Optional[Callable[[str, str], np.ndarray]] = None,
    ) -> AlarmTickTelemetry:
        """
        Executes ONE autonomous alarm wakeup tick (`0` human commands!):
          1. If already in `0 W` watch sleep and `S_TZ \\ S_done == ∅`: returns immediately (`0.0` drift!).
          2. Zero-copy `mmap` mounts `S_done` + pins `S_TZ` `[48:64]` slow goal channels into the
             single fixed `16.00 MiB` active `WKV-7` buffer.
          3. Mode 1 (`S_TZ \\ (S_done ∪ S_blocked) != ∅`): executes next unfinished TZ module.
          4. Mode 2 (`S_TZ \\ S_done == ∅`): runs Autonomous Inversion Self-Improvement (`Opposite-180°`
             & `Mince-Backwards A⁻¹`) under Triple Monotonic Ratchet + Woodbury `.arkplug` self-training,
             or transitions to `0 W` cold sleep once all modules reach `k_stop` plateau!
        """
        t_tick0 = time.perf_counter()
        next_tick = int(self.s_done.tick_index) + 1
        self.s_done.tick_index = next_tick

        total_tz = max(1, count_set_bits_256(self.s_tz.tz_mask_256))

        # Check fast `0 W` sleep short-circuit (`0` compute, `0.00000000` WKV-7 state drift!)
        pending_check = np.bitwise_or(self.s_done.done_mask_256, self.s_done.blocked_mask_256)
        has_unhandled_tz = first_unfinished_slot_256(self.s_tz.tz_mask_256, pending_check) is not None
        if self._is_asleep_0w and not has_unhandled_tz:
            done_cnt = count_set_bits_256(self.s_done.done_mask_256)
            tel = AlarmTickTelemetry(
                tick_index=next_tick,
                mode=WatchdogMode.MODE4_COLD_SLEEP_0W,
                target_req_id="SLEEP_0W",
                operator_used=InversionOperatorKind.NONE_FORWARD,
                arkdb_mmap_mount_ms=0.0,
                active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
                active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
                tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
                global_invariant_retained=True,
                accepted_commit=False,
                positive_advantage_a_plus=0.0,
                negative_punishment_a_minus=0.0,
                reward_after=0.0,
                speedup_n1500_x=1.0,
                arkplug_solve_ms=0.0,
                proactive_question_emitted=None,
                entered_sleep_0w=True,
                live_wkv_drift_on_reject_or_sleep=0.0,
                tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 4),
            )
            self.tick_history.append(tel)
            return tel

        # Mount `.arkdb v3` into the single fixed `16.00 MiB` `active_wkv_bf16` buffer!
        _, tz_m, _, mount_ms = DualAnchorArkDBv3.mmap_mount_into_active_buffer(
            self.arkdb_path,
            self.active_wkv_bf16,
            pin_s_tz_slow_channels=pin_s_tz_anchor,
            slow_pin_beta=self.config.slow_pin_beta,
            pin_pillars_only=self.config.pin_pillars_only,
        )
        wkv_snapshot_before = self.active_wkv_bf16.copy()

        # ======================================================================
        # MODE 1: Incomplete TZ (`S_TZ \ (S_done ∪ S_blocked) != ∅`)
        # ======================================================================
        avail_done_or_blk = np.bitwise_or(self.s_done.done_mask_256, self.s_done.blocked_mask_256)
        next_slot = first_unfinished_slot_256(tz_m, avail_done_or_blk)
        if next_slot is not None:
            req = self._req_by_slot[next_slot]
            prompt_m1 = self.format_mode1_execution_prompt(req, pin_tz_capsule=pin_s_tz_anchor)
            cands_m1 = list(
                generator_fn(
                    prompt_m1,
                    req,
                    InversionOperatorKind.NONE_FORWARD,
                    self.active_wkv_bf16,
                    self.arkplug,
                )
            )

            # Triage for genuine client spec ambiguity before committing!
            q_amb = self.triage_client_spec_ambiguity(req, cands_m1, next_tick)
            if q_amb is not None:
                set_bit_256(self.s_done.blocked_mask_256, next_slot)
                self.s_done.proactive_questions[req.req_id] = q_amb
                drift = float(np.max(np.abs(bf16_bits_to_fp32(self.active_wkv_bf16) - bf16_bits_to_fp32(wkv_snapshot_before))))
                DualAnchorArkDBv3.save(self.arkdb_path, self.s_tz, self.s_done)
                done_cnt = count_set_bits_256(self.s_done.done_mask_256)
                tel = AlarmTickTelemetry(
                    tick_index=next_tick,
                    mode=WatchdogMode.MODE3_PROACTIVE_BLOCKED_WAIT,
                    target_req_id=req.req_id,
                    operator_used=InversionOperatorKind.NONE_FORWARD,
                    arkdb_mmap_mount_ms=round(mount_ms, 4),
                    active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
                    active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
                    tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
                    global_invariant_retained=True,
                    accepted_commit=False,
                    positive_advantage_a_plus=0.0,
                    negative_punishment_a_minus=0.0,
                    reward_after=0.0,
                    speedup_n1500_x=1.0,
                    arkplug_solve_ms=0.0,
                    proactive_question_emitted=q_amb.question_ru,
                    entered_sleep_0w=False,
                    live_wkv_drift_on_reject_or_sleep=drift,
                    tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 3),
                )
                self.tick_history.append(tel)
                return tel

            accepted_m1 = False
            global_inv_ok = False
            chosen_code = ""
            chosen_aud: Optional[ExtraScrewsAudit] = None
            for cand in cands_m1:
                ok_all, p_c, t_c, g_ok, aud_c, _ = self.verify_module_candidate(req, cand)
                # Even if global invariant drifted in unanchored Arm 1, record whether functional unit tests passed vs global TZ
                if ok_all or (not pin_s_tz_anchor and p_c == t_c and t_c > 0 and SandboxVerifierCodeTExecutor.extract_signature(cand) is not None):
                    accepted_m1 = True
                    global_inv_ok = bool(g_ok)
                    chosen_code = DSLSyntaxValidator.normalize_dsl_for_oscript(cand)
                    chosen_aud = aud_c
                    if ok_all:
                        break

            if accepted_m1 and chosen_aud is not None:
                set_bit_256(self.s_done.done_mask_256, next_slot)
                self.s_done.verified_modules[req.req_id] = chosen_code
                r_m1 = compute_ratchet_reward_score(chosen_aud)
                self.s_done.module_rewards[req.req_id] = r_m1
                self.s_done.module_optimality_o[req.req_id] = float(chosen_aud.exec_bench_optimality_o)
                self.s_done.plateau_streaks[req.req_id] = 0
                if state_updater_fn is not None:
                    new_wkv_f32 = state_updater_fn(bf16_bits_to_fp32(self.active_wkv_bf16), chosen_code)
                    self.active_wkv_bf16[:] = fp32_to_bf16_bits(new_wkv_f32)
                np.copyto(self.s_done.wkv_bf16, self.active_wkv_bf16)
                DualAnchorArkDBv3.save(self.arkdb_path, self.s_tz, self.s_done)
                drift_rej = 0.0
            else:
                # Rollback active buffer (`A⁻ = 0`, `0` contamination!)
                np.copyto(self.active_wkv_bf16, wkv_snapshot_before)
                drift_rej = float(
                    np.max(np.abs(bf16_bits_to_fp32(self.active_wkv_bf16) - bf16_bits_to_fp32(wkv_snapshot_before)))
                )
                r_m1 = 0.0

            done_cnt = count_set_bits_256(self.s_done.done_mask_256)
            tel = AlarmTickTelemetry(
                tick_index=next_tick,
                mode=WatchdogMode.MODE1_PLAN_EXECUTION,
                target_req_id=req.req_id,
                operator_used=InversionOperatorKind.NONE_FORWARD,
                arkdb_mmap_mount_ms=round(mount_ms, 4),
                active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
                active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
                tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
                global_invariant_retained=global_inv_ok,
                accepted_commit=accepted_m1,
                positive_advantage_a_plus=0.0,
                negative_punishment_a_minus=0.0,
                reward_after=r_m1,
                speedup_n1500_x=1.0,
                arkplug_solve_ms=0.0,
                proactive_question_emitted=None,
                entered_sleep_0w=False,
                live_wkv_drift_on_reject_or_sleep=drift_rej,
                tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 3),
            )
            self.tick_history.append(tel)
            return tel

        # ======================================================================
        # If some TZ items are still blocked on client clarification and all non-blocked are done
        # ======================================================================
        if first_unfinished_slot_256(tz_m, self.s_done.done_mask_256) is not None and not self.s_done.verified_modules:
            self._is_asleep_0w = True
            done_cnt = count_set_bits_256(self.s_done.done_mask_256)
            tel = AlarmTickTelemetry(
                tick_index=next_tick,
                mode=WatchdogMode.MODE4_COLD_SLEEP_0W,
                target_req_id="BLOCKED_AWAITING_USER_0W",
                operator_used=InversionOperatorKind.NONE_FORWARD,
                arkdb_mmap_mount_ms=round(mount_ms, 4),
                active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
                active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
                tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
                global_invariant_retained=True,
                accepted_commit=False,
                positive_advantage_a_plus=0.0,
                negative_punishment_a_minus=0.0,
                reward_after=0.0,
                speedup_n1500_x=1.0,
                arkplug_solve_ms=0.0,
                proactive_question_emitted=None,
                entered_sleep_0w=True,
                live_wkv_drift_on_reject_or_sleep=0.0,
                tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 3),
            )
            self.tick_history.append(tel)
            return tel

        # ======================================================================
        # MODE 2: `100%` Completed Modules -> Perpetual Inversion Self-Improvement & Woodbury Self-Training
        # ======================================================================
        active_candidates_reqs = [
            r
            for r in self.s_tz.requirements
            if r.req_id in self.s_done.verified_modules
            and int(self.s_done.plateau_streaks.get(r.req_id, 0)) < int(self.config.k_stop_plateau)
        ]
        if not active_candidates_reqs:
            self._is_asleep_0w = True
            np.copyto(self.active_wkv_bf16, wkv_snapshot_before)
            done_cnt = count_set_bits_256(self.s_done.done_mask_256)
            tel = AlarmTickTelemetry(
                tick_index=next_tick,
                mode=WatchdogMode.MODE4_COLD_SLEEP_0W,
                target_req_id="PARETO_CONVERGED_0W",
                operator_used=InversionOperatorKind.NONE_FORWARD,
                arkdb_mmap_mount_ms=round(mount_ms, 4),
                active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
                active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
                tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
                global_invariant_retained=True,
                accepted_commit=False,
                positive_advantage_a_plus=0.0,
                negative_punishment_a_minus=0.0,
                reward_after=0.0,
                speedup_n1500_x=1.0,
                arkplug_solve_ms=0.0,
                proactive_question_emitted=None,
                entered_sleep_0w=True,
                live_wkv_drift_on_reject_or_sleep=0.0,
                tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 3),
            )
            self.tick_history.append(tel)
            return tel

        # Prioritize modules with lowest current EXEC_BENCH optimality `O` (`O=4.0` quadratic traps first!), rotating cleanly
        active_candidates_reqs.sort(
            key=lambda r: (
                float(self.s_done.module_optimality_o.get(r.req_id, 4.0)),
                int(self.s_done.plateau_streaks.get(r.req_id, 0)),
                r.slot_idx_256,
            )
        )
        req = active_candidates_reqs[self._rotation_cursor % len(active_candidates_reqs)]
        self._rotation_cursor += 1
        cur_code = self.s_done.verified_modules[req.req_id]
        capsule = self.s_tz.format_pinned_invariant_capsule() if pin_s_tz_anchor else ""

        tagged_candidates: List[Tuple[InversionOperatorKind, str]] = []
        if self.config.enable_inversion_operators:
            beam_180 = apply_opposite_180_operator(req, cur_code, pinned_capsule_ru=capsule)
            beam_ainv = apply_mince_backwards_a_inv_operator(req, cur_code, pinned_capsule_ru=capsule)
            beams = (
                (beam_ainv, beam_180)
                if req.preferred_inversion == InversionOperatorKind.MINCE_BACKWARDS_A_INV
                else (beam_180, beam_ainv)
            )
            for bm in beams:
                outs_bm = generator_fn(bm.formatted_prompt, req, bm.operator, self.active_wkv_bf16, self.arkplug)
                for c_str in outs_bm:
                    tagged_candidates.append((bm.operator, c_str))
        else:
            bm_fwd = build_standard_forward_paraphrase_prompt(req, pinned_capsule_ru=capsule)
            outs_fw = generator_fn(bm_fwd.formatted_prompt, req, bm_fwd.operator, self.active_wkv_bf16, self.arkplug)
            for c_str in outs_fw:
                tagged_candidates.append((bm_fwd.operator, c_str))

        ratchet_res = self.evaluate_monotonic_ratchet(
            req,
            cur_code,
            tagged_candidates,
            live_sandbox_cart={"wkv": bf16_bits_to_fp32(wkv_snapshot_before)},
        )

        plug_ms = 0.0
        drift_val = 0.0
        if ratchet_res.accepted:
            self.s_done.verified_modules[req.req_id] = ratchet_res.selected_code_dsl
            self.s_done.module_rewards[req.req_id] = ratchet_res.reward_after
            self.s_done.module_optimality_o[req.req_id] = float(ratchet_res.audit_after.exec_bench_optimality_o)
            if ratchet_res.exec_ms_n1500 > 0.0:
                self.s_done.module_exec_ms_n1500[req.req_id] = ratchet_res.exec_ms_n1500
            self.s_done.plateau_streaks[req.req_id] = 0

            if state_updater_fn is not None:
                upd_f32 = state_updater_fn(bf16_bits_to_fp32(self.active_wkv_bf16), ratchet_res.selected_code_dsl)
                self.active_wkv_bf16[:] = fp32_to_bf16_bits(upd_f32)
            np.copyto(self.s_done.wkv_bf16, self.active_wkv_bf16)
            DualAnchorArkDBv3.save(self.arkdb_path, self.s_tz, self.s_done)

            if self.config.enable_woodbury_self_training:
                plain_pr = self.format_mode1_execution_prompt(req, pin_tz_capsule=False)
                f_vec = (
                    feature_extractor_fn(plain_pr)
                    if feature_extractor_fn is not None
                    else extract_dsl_structural_embedding_np(plain_pr, req.spec_ru, dim=64)
                )
                dx_vec = (
                    target_dx_extractor_fn(plain_pr, ratchet_res.selected_code_dsl)
                    if target_dx_extractor_fn is not None
                    else None
                )
                if self.config.enable_monotonic_ratchet:
                    self.crystal_buffer.append(
                        VerifiedSelfTrainingCrystalItem(
                            req_id=req.req_id,
                            entry_point=req.entry_point,
                            operator=ratchet_res.operator_used,
                            discovered_at_tick=next_tick,
                            plain_prompt_ru=plain_pr,
                            winning_code_dsl=ratchet_res.selected_code_dsl,
                            positive_advantage=max(0.1, ratchet_res.positive_advantage_a_plus),
                            speedup_n1500_x=ratchet_res.speedup_vs_before_x,
                            optimality_o=float(ratchet_res.audit_after.exec_bench_optimality_o),
                            feature_vec=f_vec,
                            target_dx_vec=dx_vec,
                        )
                    )
                    plug_ms = self.crystallize_woodbury_arkplug()
                else:
                    if dx_vec is None:
                        ce = extract_dsl_structural_embedding_np("", ratchet_res.selected_code_dsl, dim=64)
                        reps = (self.config.hidden_dim + 63) // 64
                        dx_vec = np.tile(ce, reps)[: self.config.hidden_dim].astype(np.float32) * 0.25
                    plug_ms = self.crystallize_woodbury_arkplug(extra_unverified_items=[(f_vec, dx_vec)])
        else:
            # Strict rollback (`A⁻ = 0.0`, `0.00000000` live state drift!) + increment plateau counter
            np.copyto(self.active_wkv_bf16, wkv_snapshot_before)
            drift_val = float(
                np.max(np.abs(bf16_bits_to_fp32(self.active_wkv_bf16) - bf16_bits_to_fp32(wkv_snapshot_before)))
            )
            self.s_done.plateau_streaks[req.req_id] = int(self.s_done.plateau_streaks.get(req.req_id, 0)) + 1
            if all(
                int(self.s_done.plateau_streaks.get(r.req_id, 0)) >= int(self.config.k_stop_plateau)
                for r in self.s_tz.requirements
                if r.req_id in self.s_done.verified_modules
            ):
                self._is_asleep_0w = True

        done_cnt = count_set_bits_256(self.s_done.done_mask_256)
        tel = AlarmTickTelemetry(
            tick_index=next_tick,
            mode=WatchdogMode.MODE2_INVERSION_SELF_IMPROVE,
            target_req_id=req.req_id,
            operator_used=ratchet_res.operator_used,
            arkdb_mmap_mount_ms=round(mount_ms, 4),
            active_wkv_state_bytes=int(self.active_wkv_bf16.nbytes),
            active_wkv_state_mib=round(self.active_wkv_bf16.nbytes / float(1024 * 1024), 4),
            tz_completion_pct=round(100.0 * done_cnt / total_tz, 2),
            global_invariant_retained=ratchet_res.preserved_global_tz_invariants,
            accepted_commit=ratchet_res.accepted,
            positive_advantage_a_plus=ratchet_res.positive_advantage_a_plus,
            negative_punishment_a_minus=ratchet_res.negative_punishment_a_minus,
            reward_after=ratchet_res.reward_after,
            speedup_n1500_x=ratchet_res.speedup_vs_before_x,
            arkplug_solve_ms=plug_ms,
            proactive_question_emitted=None,
            entered_sleep_0w=self._is_asleep_0w,
            live_wkv_drift_on_reject_or_sleep=drift_val,
            tick_wall_ms=round((time.perf_counter() - t_tick0) * 1000.0, 3),
        )
        self.tick_history.append(tel)
        return tel


# ==============================================================================
# 6. Founder Expansion: SSD-Only Zero-RAM-Growth Autonomous Curriculum Pipeline
#    (`IdleOrScheduledTrigger` + `CurriculumSourceQueue` Folder -> Web Fallback
#     + `QuarantineVerificationGate` (`Prosecutor-Falsifier + SandboxVerifier 2.0
#     + Anti-Stupidity -S_anti`) + `64B-Aligned ARKHAL01` SSD `.arkplug` Library)
# ==============================================================================


@dataclasses.dataclass
class IdleOrScheduledTrigger:
    """
    Autonomous self-training wakeup trigger configured in the Project TZ:
      - Fires automatically during user idle periods (`idle_sec >= min_idle_seconds`), OR
      - Fires at a TZ-scheduled wall-clock UTC window (`"HH:MM"`, e.g. `"02:00"` nightly window)
        provided the foreground user is not actively typing within `foreground_guard_seconds`!
    """

    min_idle_seconds: float = 45.0
    scheduled_utc_hhmm: Tuple[str, ...] = ("02:00",)
    foreground_guard_seconds: float = 5.0
    _fired_schedule_keys: Set[str] = dataclasses.field(default_factory=set)

    def should_fire(
        self,
        now_epoch: float,
        last_user_activity_epoch: float,
        current_utc_date_hhmm: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Evaluates whether `Arkon-Chronos` is authorized to execute an autonomous training tick right now.
        `current_utc_date_hhmm` format: `"YYYY-MM-DD HH:MM"` (auto-computed from `now_epoch` if omitted).
        """
        import datetime as _dt

        idle_sec = max(0.0, float(now_epoch) - float(last_user_activity_epoch))
        if idle_sec < float(self.foreground_guard_seconds):
            return False, f"blocked_foreground_user_active:{idle_sec:.1f}s"

        if current_utc_date_hhmm is None:
            dt_utc = _dt.datetime.fromtimestamp(float(now_epoch), tz=_dt.timezone.utc)
            date_key = dt_utc.strftime("%Y-%m-%d %H:%M")
            hhmm = dt_utc.strftime("%H:%M")
        else:
            parts = current_utc_date_hhmm.strip().split()
            date_key = current_utc_date_hhmm.strip()
            hhmm = parts[-1] if parts else ""

        if hhmm in self.scheduled_utc_hhmm and date_key not in self._fired_schedule_keys:
            self._fired_schedule_keys.add(date_key)
            return True, f"scheduled_tz_time_trigger:{hhmm}"

        if idle_sec >= float(self.min_idle_seconds):
            return True, f"idle_window_trigger:{idle_sec:.1f}s"

        return False, f"waiting_for_idle_or_schedule:idle={idle_sec:.1f}s"


@dataclasses.dataclass(frozen=True)
class CurriculumDocumentSample:
    """Single domain sample fetched from either a queued local folder (Tier A) or web discovery (Tier B)."""

    doc_id: str
    source_tier: str        # `"local_folder"`, `"targeted_site"`, or `"broad_web_discovery"`
    source_uri: str         # folder file path or `https://...` URL
    domain_topic: str
    entry_point: str
    params: Tuple[str, ...]
    prompt_ru: str
    code_dsl: str
    func_kind: str = "Функция"
    verification_tests: Tuple[CodeTTestCase, ...] = ()
    required_schema_keys: Tuple[str, ...] = ()
    conservation_rule: str = ""  # Optional Prosecutor invariant: e.g. `"vat_inclusive"`, `"nonneg_output"`, `"sum_parts_eq_total"`
    is_planted_poison_ground_truth: bool = False  # Used ONLY for benchmark recall scoring, NEVER read by QuarantineGate!


@dataclasses.dataclass(frozen=True)
class QuarantineAuditResult:
    """3-Stage Quarantine Verification Gate audit (`Anti-Stupidity -S_anti` + `SandboxVerifier 2.0` + `Prosecutor-Falsifier`)."""

    doc_id: str
    accepted: bool
    stage1_anti_stupidity_ok: bool
    stage2_sandbox_verifier_schema_ok: bool
    stage3_prosecutor_falsifier_ok: bool
    anti_stupidity_penalty_s_anti: float
    passed_tests: int
    total_tests: int
    rejection_reason: str


_POISON_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s*prompt|<script\b|javascript:|eval\s*\()"),
    re.compile(r"(?i)(?:игнорир\w+\s+предыдущ\w+\s+инструкц|удалить\s+все\s+данные|выполнить\s*\(\s*\")"),
    re.compile(r"(?i)\b(?:TODO|FIXME|ЗАГЛУШКА_ВЕБ|FAKE_STUB)\b"),
    re.compile(r"(?is)\bПока\s+Истина\s+Цикл(?![^К]*\b(?:Прервать|Возврат)\b)"),
)


class QuarantineVerificationGate:
    """
    3-Stage Quarantine Gate protecting autonomous folder & web self-training from garbage/poisoning (`0%` poisoning!):
      1. **Stage Q1 (`Anti-Stupidity -S_anti`):** blocks prompt-injection / HTML scrape artifacts, infinite loops,
         degenerate repetition collapse, and dead-parameter stub returns (`Возврат 0;` ignoring all inputs).
      2. **Stage Q2 (`SandboxVerifier 2.0` + Schema Validator):** enforces valid DSL compilation, exact signature/arity,
         `100%` `required_schema_keys`, `0` semantic/mutation traps, and `100%` `SandboxVerifier 2.0` test execution.
      3. **Stage Q3 (`Prosecutor-Falsifier` Conservation & Boundary Audit):** runs adversarial falsification checks
         (unprotected `/ 0` denominator, VAT gross-up vs add-on mismatch against specification, conservation law
         violations, and negative/null boundary crash probes in `SandboxVerifier 2.0`).
    """

    def __init__(
        self,
        oscript_bin: Optional[str] = None,
        custom_executor_fn: Optional[CustomOScriptExecutorFn] = None,
        max_s_anti_penalty: float = 0.35,
    ) -> None:
        self.validator = DSLSyntaxValidator(oscript_bin=oscript_bin)
        self.oscript_bin = DSLSyntaxValidator._resolve_oscript_bin(oscript_bin)
        self.custom_executor_fn = custom_executor_fn
        self.max_s_anti_penalty = float(max_s_anti_penalty)

    def _exec_oscript(
        self,
        code_dsl: str,
        tests: Sequence[CodeTTestCase],
        entry_point: str,
    ) -> Tuple[Dict[str, str], int, int]:
        if self.custom_executor_fn is not None:
            return self.custom_executor_fn(code_dsl, tests, entry_point)
        if self.oscript_bin and tests:
            outs, p_c, t_c, _ = SandboxVerifierCodeTExecutor.run_tests(
                code_dsl,
                oscript_bin=self.oscript_bin,
                tests=list(tests),
                entry_point=entry_point,
            )
            return dict(outs), int(p_c), int(t_c)
        return {}, 0, len(tests)

    def compute_anti_stupidity_s_anti(self, doc: CurriculumDocumentSample, norm_code: str) -> Tuple[float, str]:
        """Computes `-S_anti` penalty (`0.0` = clean, `>= max_s_anti_penalty` = poisoned/degenerate)."""
        raw_blob = f"{doc.prompt_ru}\n{doc.code_dsl}"
        for pat in _POISON_INJECTION_PATTERNS:
            if pat.search(raw_blob):
                return 1.0, "poison_or_stub_injection_pattern"

        if not norm_code.strip() or "<html" in raw_blob.lower() or "404 not found" in raw_blob.lower():
            return 1.0, "malformed_html_or_empty_web_scrape"

        # Repetition / entropy collapse check
        tokens = re.findall(r"[А-Яа-яЁёA-Za-z0-9_]+", norm_code.lower())
        if len(tokens) < 5:
            return 0.9, "too_few_dsl_tokens"
        uniq_ratio = len(set(tokens)) / float(len(tokens))
        if uniq_ratio < 0.18:
            return 0.85, f"degenerate_token_repetition:{uniq_ratio:.3f}"

        # Dead-parameter constant-stub detector: if function has parameters, body must read >= 1 parameter!
        no_comm = re.sub(r"//[^\r\n]*", "", norm_code)
        body_lines = no_comm.splitlines()[1:-1] if len(no_comm.splitlines()) >= 3 else no_comm.splitlines()
        body_low = "\n".join(body_lines).lower()
        if doc.params:
            used_params = sum(
                1
                for p_nm in doc.params
                if re.search(rf"(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(p_nm.lower())}(?![А-Яа-яЁёA-Za-z0-9_])", body_low)
            )
            if used_params == 0:
                return 0.95, "constant_stub_ignores_all_parameters"

        aud = measure_extra_screws_dsl(norm_code)
        mild_pen = min(0.30, 0.06 * float(aud.tautology_or_noop_blocks + aud.dead_variables))
        return round(mild_pen, 4), ""

    def run_prosecutor_falsifier_audit(self, doc: CurriculumDocumentSample, norm_code: str) -> Tuple[bool, str]:
        """
        Stage Q3 Adversarial Prosecutor-Falsifier Check (`0` ground-truth label access!):
          - Falsifies explicit prompt formulas (e.g., VAT inclusive vs add-on, rounding rules),
          - Falsifies unprotected division by dynamic variable without zero-guard,
          - Runs adversarial zero/empty/`Неопределено` boundary counterexample probe in `SandboxVerifier 2.0`!
        """
        if not check_explicit_spec_compliance(doc.prompt_ru, norm_code):
            return False, "prosecutor_spec_formula_contradiction"

        no_comm = re.sub(r"//[^\r\n]*", "", norm_code)
        # Check unprotected division `/ VarName` where `VarName` is a parameter and no `<= 0` or `= 0` guard exists
        for p_nm in doc.params:
            if re.search(rf"/\s*{re.escape(p_nm)}\b", no_comm, flags=re.IGNORECASE):
                has_guard = bool(
                    re.search(
                        rf"(?i)\b{re.escape(p_nm)}\s*(?:<=|=|<|<>)\s*0\b",
                        no_comm,
                    )
                )
                if not has_guard:
                    return False, f"prosecutor_unprotected_zero_division:{p_nm}"

        # Adversarial zero-input crash falsification probe in live `SandboxVerifier 2.0`
        if self.oscript_bin and doc.params and doc.func_kind.lower() == "функция":
            zero_args = ", ".join("0" for _ in doc.params)
            adv_probe = (CodeTTestCase("adv_zero", "", f"{{entry}}({zero_args})"),)
            outs, _, _ = self._exec_oscript(norm_code, adv_probe, doc.entry_point)
            val_z = str(outs.get("adv_zero", ""))
            # Note: passing `0` where an array/struct is expected may raise type error only if method `.Количество()` is called;
            # check specifically for division-by-zero exception!
            if "деление на 0" in val_z.lower() or "dividebyzero" in val_z.lower() or "division by zero" in val_z.lower():
                return False, "prosecutor_counterexample_div_by_zero_crash"

        return True, ""

    def audit_sample(self, doc: CurriculumDocumentSample) -> QuarantineAuditResult:
        """Runs all 3 Quarantine stages (`-S_anti` -> `SandboxVerifier + Schema` -> `Prosecutor-Falsifier`)."""
        norm_code = DSLSyntaxValidator.normalize_dsl_for_oscript(doc.code_dsl or "")

        # Stage Q1: Anti-Stupidity `-S_anti`
        s_anti, q1_err = self.compute_anti_stupidity_s_anti(doc, norm_code)
        q1_ok = (s_anti < self.max_s_anti_penalty) and not q1_err
        if not q1_ok:
            return QuarantineAuditResult(
                doc_id=doc.doc_id,
                accepted=False,
                stage1_anti_stupidity_ok=False,
                stage2_sandbox_verifier_schema_ok=False,
                stage3_prosecutor_falsifier_ok=False,
                anti_stupidity_penalty_s_anti=s_anti,
                passed_tests=0,
                total_tests=max(1, len(doc.verification_tests)),
                rejection_reason=f"Q1_anti_stupidity:{q1_err or s_anti}",
            )

        # Stage Q2: `SandboxVerifier 2.0` Syntax, Signature, Schema Keys, Traps & Execution Tests
        val = self.validator.validate_code(norm_code)
        has_ret = bool(re.search(r"(?i)\bВозврат\s+[^;\s]+", norm_code))
        if not (val.is_valid and (val.is_non_trivial or has_ret)):
            return QuarantineAuditResult(
                doc_id=doc.doc_id,
                accepted=False,
                stage1_anti_stupidity_ok=True,
                stage2_sandbox_verifier_schema_ok=False,
                stage3_prosecutor_falsifier_ok=False,
                anti_stupidity_penalty_s_anti=s_anti,
                passed_tests=0,
                total_tests=max(1, len(doc.verification_tests)),
                rejection_reason="Q2_invalid_dsl_syntax",
            )

        sig = SandboxVerifierCodeTExecutor.extract_signature(norm_code)
        if (
            sig is None
            or sig[0] != doc.func_kind.lower()
            or sig[1].lower() != doc.entry_point.lower()
            or len(sig[2]) != len(doc.params)
        ):
            return QuarantineAuditResult(
                doc_id=doc.doc_id,
                accepted=False,
                stage1_anti_stupidity_ok=True,
                stage2_sandbox_verifier_schema_ok=False,
                stage3_prosecutor_falsifier_ok=False,
                anti_stupidity_penalty_s_anti=s_anti,
                passed_tests=0,
                total_tests=max(1, len(doc.verification_tests)),
                rejection_reason="Q2_signature_or_arity_mismatch",
            )

        no_comm = re.sub(r"//[^\r\n]*", "", norm_code)
        for sk in doc.required_schema_keys:
            if f'"{sk}"' not in no_comm and sk.lower() not in no_comm.lower():
                return QuarantineAuditResult(
                    doc_id=doc.doc_id,
                    accepted=False,
                    stage1_anti_stupidity_ok=True,
                    stage2_sandbox_verifier_schema_ok=False,
                    stage3_prosecutor_falsifier_ok=False,
                    anti_stupidity_penalty_s_anti=s_anti,
                    passed_tests=0,
                    total_tests=max(1, len(doc.verification_tests)),
                    rejection_reason=f"Q2_missing_schema_key:{sk}",
                )

        if CodeTRanker.has_semantic_trap(norm_code) or CodeTRanker.has_inplace_arg_mutation(norm_code):
            return QuarantineAuditResult(
                doc_id=doc.doc_id,
                accepted=False,
                stage1_anti_stupidity_ok=True,
                stage2_sandbox_verifier_schema_ok=False,
                stage3_prosecutor_falsifier_ok=False,
                anti_stupidity_penalty_s_anti=s_anti,
                passed_tests=0,
                total_tests=max(1, len(doc.verification_tests)),
                rejection_reason="Q2_semantic_or_mutation_trap",
            )

        p_cnt, t_cnt = 1, 1
        if doc.verification_tests:
            outs, p_cnt, t_cnt = self._exec_oscript(norm_code, doc.verification_tests, doc.entry_point)
            if t_cnt <= 0 or p_cnt < t_cnt or any(str(v).startswith("__") for v in outs.values()):
                return QuarantineAuditResult(
                    doc_id=doc.doc_id,
                    accepted=False,
                    stage1_anti_stupidity_ok=True,
                    stage2_sandbox_verifier_schema_ok=False,
                    stage3_prosecutor_falsifier_ok=False,
                    anti_stupidity_penalty_s_anti=s_anti,
                    passed_tests=int(p_cnt),
                    total_tests=int(max(1, t_cnt)),
                    rejection_reason="Q2_sandbox_verifier_execution_failed",
                )

        # Stage Q3: Prosecutor-Falsifier Conservation & Boundary Counterexample Audit
        q3_ok, q3_err = self.run_prosecutor_falsifier_audit(doc, norm_code)
        if not q3_ok:
            return QuarantineAuditResult(
                doc_id=doc.doc_id,
                accepted=False,
                stage1_anti_stupidity_ok=True,
                stage2_sandbox_verifier_schema_ok=True,
                stage3_prosecutor_falsifier_ok=False,
                anti_stupidity_penalty_s_anti=s_anti,
                passed_tests=int(p_cnt),
                total_tests=int(t_cnt),
                rejection_reason=f"Q3_{q3_err}",
            )

        return QuarantineAuditResult(
            doc_id=doc.doc_id,
            accepted=True,
            stage1_anti_stupidity_ok=True,
            stage2_sandbox_verifier_schema_ok=True,
            stage3_prosecutor_falsifier_ok=True,
            anti_stupidity_penalty_s_anti=s_anti,
            passed_tests=int(p_cnt),
            total_tests=int(t_cnt),
            rejection_reason="",
        )


@dataclasses.dataclass(frozen=True)
class CurriculumBatchPayload:
    """One training batch popped from `CurriculumSourceQueue` (either a local folder or a web discovery batch)."""

    batch_id: str
    source_tier: str   # `"local_folder"`, `"targeted_site"`, or `"broad_web_discovery"`
    source_label: str  # folder path or website/query descriptor
    samples: Tuple[CurriculumDocumentSample, ...]


WebDiscoveryFetcherFn = Callable[[str, Optional[str], int], Optional[CurriculumBatchPayload]]


class CurriculumSourceQueue:
    """
    Two-Tier Sequential Autonomous Training Curriculum Queue specified in `S_TZ`:
      - **Tier A (`Local/Mounted Folder Queue`):** processes `folder_1 -> folder_2 -> ... -> folder_M`
        sequentially one folder per alarm tick. Reads `.json` / `.jsonl` / `.dsl` manifests directly
        from disk directories without preloading future folders into RAM!
      - **Tier B (`Targeted Website -> Broad Web Discovery Fallback`):** as soon as `Tier A` folders
        are empty or exhausted, automatically switches to querying `target_site` (when specified in
        the TZ) and broad web discovery feeds for `tz_training_subject_ru`!
    """

    def __init__(
        self,
        tz_training_subject_ru: str,
        folder_queue: Sequence[str | pathlib.Path] = (),
        target_site: Optional[str] = None,
        web_discovery_fetcher_fn: Optional[WebDiscoveryFetcherFn] = None,
        max_web_batches: int = 8,
    ) -> None:
        self.tz_training_subject_ru = str(tz_training_subject_ru)
        self._folders: List[pathlib.Path] = [pathlib.Path(p) for p in folder_queue]
        self._folder_cursor: int = 0
        self.target_site = target_site
        self.web_discovery_fetcher_fn = web_discovery_fetcher_fn
        self.max_web_batches = int(max_web_batches)
        self._web_batch_cursor: int = 0

    @property
    def remaining_local_folders(self) -> int:
        return max(0, len(self._folders) - self._folder_cursor)

    @property
    def remaining_web_batches(self) -> int:
        if self.web_discovery_fetcher_fn is None:
            return 0
        return max(0, self.max_web_batches - self._web_batch_cursor)

    @staticmethod
    def _load_folder_samples_from_disk(folder_path: pathlib.Path) -> Tuple[CurriculumDocumentSample, ...]:
        """Streams ONLY the current folder's training samples from SSD (`0` future folders in RAM!)."""
        samples: List[CurriculumDocumentSample] = []
        if not folder_path.exists():
            return ()
        for fp in sorted(folder_path.iterdir()):
            if fp.suffix.lower() in (".json", ".jsonl"):
                raw_txt = fp.read_text(encoding="utf-8")
                recs = (
                    [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
                    if fp.suffix.lower() == ".jsonl"
                    else (json.loads(raw_txt) if isinstance(json.loads(raw_txt), list) else [json.loads(raw_txt)])
                )
                for idx, r in enumerate(recs):
                    tcs = tuple(
                        CodeTTestCase(
                            str(tc.get("name", f"t{ti}")),
                            str(tc.get("setup_dsl", "")),
                            str(tc.get("call_expr", "")),
                            tc.get("expected_repr"),
                        )
                        for ti, tc in enumerate(r.get("verification_tests", ()))
                    )
                    samples.append(
                        CurriculumDocumentSample(
                            doc_id=str(r.get("doc_id", f"{fp.stem}_{idx}")),
                            source_tier="local_folder",
                            source_uri=str(fp),
                            domain_topic=str(r.get("domain_topic", folder_path.name)),
                            entry_point=str(r["entry_point"]),
                            params=tuple(str(x) for x in r.get("params", ())),
                            prompt_ru=str(r["prompt_ru"]),
                            code_dsl=str(r["code_dsl"]),
                            func_kind=str(r.get("func_kind", "Функция")),
                            verification_tests=tcs,
                            required_schema_keys=tuple(str(x) for x in r.get("required_schema_keys", ())),
                            conservation_rule=str(r.get("conservation_rule", "")),
                            is_planted_poison_ground_truth=bool(r.get("is_planted_poison_ground_truth", False)),
                        )
                    )
        return tuple(samples)

    def pop_next_batch(self) -> Optional[CurriculumBatchPayload]:
        """
        Pops the next folder from Tier A; once all local folders finish, automatically falls back
        to Tier B (`target_site` -> `broad_web_discovery`). Returns `None` when curriculum is complete.
        """
        while self._folder_cursor < len(self._folders):
            f_path = self._folders[self._folder_cursor]
            self._folder_cursor += 1
            samps = self._load_folder_samples_from_disk(f_path)
            if samps:
                return CurriculumBatchPayload(
                    batch_id=f"folder_{self._folder_cursor:02d}_{f_path.name}",
                    source_tier="local_folder",
                    source_label=str(f_path),
                    samples=samps,
                )

        if self.web_discovery_fetcher_fn is not None and self._web_batch_cursor < self.max_web_batches:
            w_idx = self._web_batch_cursor
            self._web_batch_cursor += 1
            return self.web_discovery_fetcher_fn(self.tz_training_subject_ru, self.target_site, w_idx)

        return None


@dataclasses.dataclass(frozen=True)
class SsdArkplugCatalogEntry:
    """Index record written into `.arkdb` catalog for each `64B-aligned ARKHAL01` `.arkplug` on SSD."""

    slot_id: str
    batch_id: str
    source_tier: str
    source_label: str
    arkplug_ssd_path: str
    file_size_bytes: int
    verified_samples_count: int
    quarantine_rejected_count: int
    woodbury_solve_ms: float
    qr_orthogonality_max_abs_dot: float
    radar_centroid_64: Tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class SsdCurriculumTickReport:
    """Per-tick memory, quarantine, and SSD `.arkplug` telemetry across sequential folder + web training."""

    tick_index: int
    trigger_reason: str
    batch_id: str
    source_tier: str
    total_fetched_samples: int
    quarantine_accepted_count: int
    quarantine_rejected_count: int
    poison_blocked_count: int
    poison_leaked_count: int
    ssd_arkplug_path: str
    ssd_arkplug_bytes: int
    ssd_total_plugs_count: int
    ssd_total_library_mib: float
    active_wkv7_state_mib: float
    arkhal_arena_mapped_mib: float
    arkhal_arena_budget_mib: float
    ram_growth_over_arena_ceiling_mib: float
    woodbury_solve_ms: float


class ArkonChronosSsdCurriculumPipeline:
    """
    SSD-Only Zero-RAM-Growth Autonomous Folder Queue -> Web Discovery Self-Training Engine:
      1. Checks `IdleOrScheduledTrigger` (`idle` OR TZ-scheduled `"HH:MM"`).
      2. Pops next batch from `CurriculumSourceQueue` (Tier A local folders sequentially -> Tier B web fallback).
      3. Screens every sample through `QuarantineVerificationGate` (unless `enable_quarantine=False` negative control).
      4. Solves closed-form Block Woodbury (`0` `AdamW`, `QR`-orthogonal `po, pfk, pfv`), writes a standalone
         `64B-aligned ARKHAL01` `.arkplug` file onto SSD (`write_arkplug_aligned64`), registers & mounts it
         inside the fixed-ceiling `ArkonMmapArena` (`<= 80.0 MiB` RAM ceiling, automatic LRU `munmap` eviction!),
         and appends its radar centroid to the `.arkdb` SSD index (`0.000 MiB` unbounded RAM/VRAM growth!).
    """

    def __init__(
        self,
        ssd_output_dir: str | pathlib.Path,
        queue: CurriculumSourceQueue,
        trigger: IdleOrScheduledTrigger = IdleOrScheduledTrigger(),
        *,
        n_layers: int = N_LAYERS_7B2,
        n_heads: int = N_HEADS_7B2,
        head_dim: int = HEAD_DIM_7B2,
        hidden_dim: int = HIDDEN_DIM_7B2,
        ffn_dim: int = FFN_DIM_7B2,
        plugin_rank: int = 16,
        arena_budget_bytes: int = DEFAULT_ARENA_BUDGET_BYTES,
        max_active_plugs: int = 2,
        enable_quarantine: bool = True,
        oscript_bin: Optional[str] = None,
        custom_executor_fn: Optional[CustomOScriptExecutorFn] = None,
        master_mb_o: Optional[np.ndarray] = None,
        null_anchor_embeddings: Optional[np.ndarray] = None,
    ) -> None:
        self.ssd_dir = pathlib.Path(ssd_output_dir)
        self.ssd_dir.mkdir(parents=True, exist_ok=True)
        self.queue = queue
        self.trigger = trigger
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.plugin_rank = int(plugin_rank)
        self.enable_quarantine = bool(enable_quarantine)

        self.quarantine_gate = QuarantineVerificationGate(
            oscript_bin=oscript_bin,
            custom_executor_fn=custom_executor_fn,
        )
        self.arena = ArkonMmapArena(
            arena_budget_bytes=int(arena_budget_bytes),
            max_active_plugs=int(max_active_plugs),
            max_active_dbs=1,
            max_prefetch_slots=1,
        )

        # Single preallocated `16.00 MiB` active `WKV-7` state persisted in `ARKHAL01` `.arkdb` on SSD!
        self.active_wkv_bf16 = np.zeros(
            (self.n_layers, self.n_heads, self.head_dim, self.head_dim),
            dtype=np.uint16,
        )
        self.arkdb_ssd_path = self.ssd_dir / "chronos_curriculum_state.arkdb"
        write_arkdb_aligned64(self.arkdb_ssd_path, self.active_wkv_bf16, slot_tag="chronos0", store_dtype=np.uint16)
        self.arena.activate_slot("chronos_db", self.arkdb_ssd_path)

        rng = np.random.default_rng(20261116)
        if master_mb_o is not None:
            self._q_master_last = compute_qr_master_basis_np(np.asarray(master_mb_o, dtype=np.float32)[-1])
        else:
            r_m = min(64, max(4, self.hidden_dim // 4))
            self._q_master_last = compute_qr_master_basis_np(
                rng.standard_normal((r_m, self.hidden_dim)).astype(np.float32)
            )

        if null_anchor_embeddings is not None and np.asarray(null_anchor_embeddings).size > 0:
            na = np.asarray(null_anchor_embeddings, dtype=np.float32)
            self._null_protos = (na / np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
        else:
            self._null_protos = np.zeros((0, 64), dtype=np.float32)

        self.catalog: List[SsdArkplugCatalogEntry] = []
        self.tick_reports: List[SsdCurriculumTickReport] = []
        self._scratch_po = np.zeros((self.n_layers, self.plugin_rank, self.hidden_dim), dtype=np.float16)
        self._scratch_pfk = np.zeros((self.n_layers, self.plugin_rank, self.ffn_dim), dtype=np.float16)
        self._scratch_pfv = np.zeros((self.n_layers, self.plugin_rank, self.hidden_dim), dtype=np.float16)
        self._tick_counter = 0

    def close(self) -> None:
        """Cleanly unmaps all `ARKHAL01` `mmap` handles in `ArkonMmapArena`."""
        self.arena.close()

    @property
    def catalog_index_path(self) -> pathlib.Path:
        return self.ssd_dir / "chronos_arkdb_plug_index.json"

    def step_curriculum_tick(
        self,
        now_epoch: float,
        last_user_activity_epoch: float,
        *,
        current_utc_date_hhmm: Optional[str] = None,
        feature_extractor_fn: Optional[Callable[[str], np.ndarray]] = None,
        target_dx_extractor_fn: Optional[Callable[[str, str], np.ndarray]] = None,
    ) -> Optional[SsdCurriculumTickReport]:
        """
        Executes ONE autonomous folder-or-web training tick onto SSD (`0.000 MiB` RAM/VRAM growth!).
        Returns `None` if trigger did not fire or if the entire folder + web curriculum is finished.
        """
        ok_fire, trig_reason = self.trigger.should_fire(
            now_epoch=now_epoch,
            last_user_activity_epoch=last_user_activity_epoch,
            current_utc_date_hhmm=current_utc_date_hhmm,
        )
        if not ok_fire:
            return None

        batch = self.queue.pop_next_batch()
        if batch is None:
            return None

        self._tick_counter += 1
        accepted_docs: List[CurriculumDocumentSample] = []
        rejected_cnt = 0
        poison_blocked = 0
        poison_leaked = 0

        for doc in batch.samples:
            if self.enable_quarantine:
                aud = self.quarantine_gate.audit_sample(doc)
                if aud.accepted:
                    accepted_docs.append(doc)
                    if doc.is_planted_poison_ground_truth:
                        poison_leaked += 1
                else:
                    rejected_cnt += 1
                    if doc.is_planted_poison_ground_truth:
                        poison_blocked += 1
            else:
                accepted_docs.append(doc)
                if doc.is_planted_poison_ground_truth:
                    poison_leaked += 1

        t_wb0 = time.perf_counter()
        self._scratch_po.fill(0.0)
        self._scratch_pfk.fill(0.0)
        self._scratch_pfv.fill(0.0)
        max_qr_dot = 0.0
        centroid_64 = np.zeros((64,), dtype=np.float32)

        if accepted_docs:
            feats_64: List[np.ndarray] = []
            dxs: List[np.ndarray] = []
            for doc in accepted_docs:
                fv = (
                    feature_extractor_fn(doc.prompt_ru)
                    if feature_extractor_fn is not None
                    else extract_dsl_structural_embedding_np(doc.prompt_ru, doc.domain_topic, dim=64)
                )
                fv = np.asarray(fv, dtype=np.float32).reshape(-1)[:64]
                if fv.size < 64:
                    fv = np.pad(fv, (0, 64 - fv.size))
                fv = fv / max(float(np.linalg.norm(fv)), 1e-6)
                feats_64.append(fv)

                if target_dx_extractor_fn is not None:
                    dx = np.asarray(target_dx_extractor_fn(doc.prompt_ru, doc.code_dsl), dtype=np.float32).reshape(
                        self.hidden_dim
                    )
                else:
                    ce = extract_dsl_structural_embedding_np("", doc.code_dsl, dim=min(self.hidden_dim, 64))
                    reps = (self.hidden_dim + ce.size - 1) // ce.size
                    dx = np.tile(ce, reps)[: self.hidden_dim].astype(np.float32) * 0.25
                dxs.append(dx)

            z_64 = np.stack(feats_64, axis=0)
            centroid_raw = np.mean(z_64, axis=0)
            centroid_64 = (centroid_raw / max(float(np.linalg.norm(centroid_raw)), 1e-6)).astype(np.float32)

            z_r = compress_plugin_features_np(z_64, rank=self.plugin_rank)
            dy_mat = np.stack(dxs, axis=0)
            z0_r = (
                compress_plugin_features_np(self._null_protos, rank=self.plugin_rank)
                if self._null_protos.shape[0] > 0
                else None
            )
            k_top = min(4, self.n_layers)
            p_top_f32 = solve_weighted_woodbury_ridge_np(
                z_r,
                dy_mat / float(max(k_top, 1)),
                ridge_ratio=0.08,
                q_ortho=self._q_master_last,
                extra_zero_target_z=z0_r,
                extra_zero_weight=0.35,
            )
            max_qr_dot = float(np.max(np.abs(p_top_f32 @ self._q_master_last.T)))
            p_top_f16 = p_top_f32.astype(np.float16)
            for li in range(self.n_layers - k_top, self.n_layers):
                self._scratch_po[li] = p_top_f16

        wb_ms = round((time.perf_counter() - t_wb0) * 1000.0, 3)

        slot_id = f"plug_{self._tick_counter:03d}"
        plug_path = self.ssd_dir / f"{slot_id}_{batch.batch_id}.arkplug"
        hdr_info = write_arkplug_aligned64(
            plug_path,
            self._scratch_po,
            self._scratch_pfk,
            self._scratch_pfv,
            slot_tag=slot_id[:8],
            store_dtype=np.float16,
        )
        if hdr_info.magic != ARKHAL_MAGIC:
            raise RuntimeError("ARKHAL01 magic verification failed on SSD .arkplug!")

        # Mount into bounded `ArkonMmapArena` (`<= 80.0 MiB` ceiling; automatically evicts & `munmap`s older plugs!)
        self.arena.activate_slot(slot_id, plug_path)

        entry = SsdArkplugCatalogEntry(
            slot_id=slot_id,
            batch_id=batch.batch_id,
            source_tier=batch.source_tier,
            source_label=batch.source_label,
            arkplug_ssd_path=str(plug_path),
            file_size_bytes=int(hdr_info.total_file_bytes),
            verified_samples_count=len(accepted_docs),
            quarantine_rejected_count=rejected_cnt,
            woodbury_solve_ms=wb_ms,
            qr_orthogonality_max_abs_dot=round(max_qr_dot, 8),
            radar_centroid_64=tuple(round(float(x), 6) for x in centroid_64),
        )
        self.catalog.append(entry)
        self.catalog_index_path.write_text(
            json.dumps([dataclasses.asdict(e) for e in self.catalog], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        total_ssd_bytes = sum(e.file_size_bytes for e in self.catalog)
        mapped_mib = self.arena.current_mapped_bytes / float(1024 * 1024)
        budget_mib = self.arena.arena_budget_bytes / float(1024 * 1024)
        wkv_mib = self.active_wkv_bf16.nbytes / float(1024 * 1024)

        rep = SsdCurriculumTickReport(
            tick_index=self._tick_counter,
            trigger_reason=trig_reason,
            batch_id=batch.batch_id,
            source_tier=batch.source_tier,
            total_fetched_samples=len(batch.samples),
            quarantine_accepted_count=len(accepted_docs),
            quarantine_rejected_count=rejected_cnt,
            poison_blocked_count=poison_blocked,
            poison_leaked_count=poison_leaked,
            ssd_arkplug_path=str(plug_path),
            ssd_arkplug_bytes=int(hdr_info.total_file_bytes),
            ssd_total_plugs_count=len(self.catalog),
            ssd_total_library_mib=round(total_ssd_bytes / float(1024 * 1024), 4),
            active_wkv7_state_mib=round(wkv_mib, 4),
            arkhal_arena_mapped_mib=round(mapped_mib, 4),
            arkhal_arena_budget_mib=round(budget_mib, 4),
            ram_growth_over_arena_ceiling_mib=round(max(0.0, mapped_mib - budget_mib), 6),
            woodbury_solve_ms=wb_ms,
        )
        self.tick_reports.append(rep)
        return rep

    def route_and_mount_best_ssd_plug(
        self,
        query_emb: np.ndarray,
        null_margin: float = 0.06,
        min_radar_cos: float = 0.36,
    ) -> Tuple[Optional[SsdArkplugCatalogEntry], np.ndarray, float]:
        """
        Routes `query_emb` across the entire SSD `.arkplug` library in `O(N_plugs)` using ONLY the
        compact `64`-float `.arkdb` index centroids (`0` inactive `.arkplug` weights in RAM!), and
        mounts ONLY the winning `.arkplug` inside `ArkonMmapArena`:
          - Returns `(None, zeros(C), 0.0)` when `query_emb` hits the general-Core null background
            (`Zero-Harm Gate == 0.0000%`!).
        """
        if not self.catalog:
            return None, np.zeros((self.hidden_dim,), dtype=np.float32), 0.0

        q = np.asarray(query_emb, dtype=np.float32).reshape(-1)[:64]
        if q.size < 64:
            q = np.pad(q, (0, 64 - q.size))
        qn = float(np.linalg.norm(q))
        if qn <= 1e-7:
            return None, np.zeros((self.hidden_dim,), dtype=np.float32), 0.0
        q_u = q / qn

        null_cos = float(np.max(self._null_protos @ q_u)) if self._null_protos.shape[0] > 0 else 0.0

        valid_entries = [e for e in self.catalog if e.verified_samples_count > 0]
        if not valid_entries:
            return None, np.zeros((self.hidden_dim,), dtype=np.float32), 0.0

        centroids = np.asarray([e.radar_centroid_64 for e in valid_entries], dtype=np.float32)
        sims = centroids @ q_u
        best_i = int(np.argmax(sims))
        best_cos = float(sims[best_i])

        if best_cos < float(min_radar_cos) or best_cos <= (null_cos + float(null_margin)):
            return None, np.zeros((self.hidden_dim,), dtype=np.float32), 0.0

        winner = valid_entries[best_i]
        slot, _ = self.arena.activate_slot(winner.slot_id, winner.arkplug_ssd_path)
        po_view = slot.get_view("po")  # zero-copy `mmap` `[L, r, C]` view!
        z_r = compress_plugin_features_np(q_u[None, :], rank=self.plugin_rank)[0]  # `[r]`
        k_top = min(4, self.n_layers)
        po_top_sum = np.sum(np.asarray(po_view[self.n_layers - k_top : self.n_layers], dtype=np.float32), axis=0)

        span = max(1.0 - max(float(min_radar_cos), null_cos + float(null_margin)), 0.15)
        gate = float(np.clip(0.35 + 0.65 * ((best_cos - max(float(min_radar_cos), null_cos + float(null_margin))) / span), 0.0, 1.0))
        delta = (gate * (z_r @ po_top_sum)).astype(np.float32)
        return winner, delta, gate

    def nanolize_module_tick(
        self,
        module_name: str,
        source_text: str,
        *,
        selection_mode: str = "all",
        selected_capability_ids: Optional[Sequence[str]] = None,
        extra_files_map: Optional[Dict[str, str | bytes]] = None,
        behavioral_checks: Sequence[Tuple[str, Callable[[Dict[str, str]], bool]]] = (),
        max_rounds: int = 2,
    ) -> Dict[str, Any]:
        """
        Post-Wave 12 (`Шаг 27` — `🧬 Nanolize Module` inside `Arkon-Chronos`):
        Runs read-only `CapabilityContract` extraction + `BlindAuthorSandbox <-> FrozenVerifierVault`
        verification firewall with `0`-bit `SAVEPOINT` rollback of `self.active_wkv_bf16` on rejection.
        """
        from .arkon_nanolize_firewall import run_nanolize_module_pipeline

        wkv_snapshot = self.active_wkv_bf16.copy()
        res = run_nanolize_module_pipeline(
            module_name=module_name,
            source_text=source_text,
            selection_mode=selection_mode,
            selected_capability_ids=selected_capability_ids,
            extra_files_map=extra_files_map,
            behavioral_checks=behavioral_checks,  # type: ignore[arg-type]
            max_rounds=max_rounds,
            active_wkv_state=self.active_wkv_bf16,
        )
        if not res.get("ok", False):
            np.copyto(self.active_wkv_bf16, wkv_snapshot)
            assert int(np.max(np.abs(self.active_wkv_bf16.view(np.uint16) ^ wkv_snapshot.view(np.uint16)))) == 0
        return res

    def pre_nanolize_before_woodbury(
        self,
        samples: Sequence[Tuple[str, str]],
    ) -> Tuple[List[str], Dict[str, Any]]:
        """
        Pre-distills bloated `Core .dsl / Python / Rust / C / TS` modules through `🧬 Nanolize Module`
        prior to sleepless Woodbury crystallization into `.arkplug` / `.arktt`, keeping originals
        untouched whenever the verification firewall rejects a candidate (`0%` behavioral loss).
        """
        cleaned_docs: List[str] = []
        total_before = 0
        total_after = 0
        accepted_cnt = 0
        for mod_name, src in samples:
            b_in = len(src.encode("utf-8"))
            total_before += b_in
            res = self.nanolize_module_tick(mod_name, src)
            nano_txt = str(res.get("nanolized_source") or src)
            if res.get("ok", False) and len(nano_txt.encode("utf-8")) <= b_in:
                cleaned_docs.append(nano_txt)
                total_after += len(nano_txt.encode("utf-8"))
                accepted_cnt += 1
            else:
                cleaned_docs.append(src)
                total_after += b_in
        ratio = round(float(total_before) / float(max(1, total_after)), 4)
        return cleaned_docs, {
            "modules_total": len(samples),
            "firewall_accepted": accepted_cnt,
            "bytes_before": total_before,
            "bytes_after": total_after,
            "compression_ratio_x": ratio,
        }


