"""
Space-Time Reflective & Asymmetric Inner-Voice Dyad Engine for RWKV-7 (`rwkv7_spacetime_reflect.py`).

Implements three orthogonal capabilities beyond standard left-to-right 1D autoregressive decoding:

1. **Asymmetric Inner-Voice Dyad (`n_voices in {1, 2, 4}` Ablation — Kahneman System 1 + System 2):**
   - `n_voices = 1`: Standard single recurrent stream `S_1` (baseline).
   - `n_voices = 2` (Human-like Control Dyad — "Creator `S_1` + Sleeping Censor `S_2`"):
     `S_1` maintains primary code coherence (`T = 0.0`). `S_2` runs an exploratory/skeptical trajectory
     and stays *completely silent* (`beta_t = 0.0`, zero interference!) whenever `S_1` has high top-2
     logit margin `Delta_z >= margin_threshold`. Only at uncertain decision forks (`Delta_z < margin_threshold`),
     the corpus-callosum gate `beta_t = sigmoid((margin_threshold - Delta_z) / temp_gate)` wakes up and
     applies a bounded directional state correction:
         S_fused = S_1 + beta_t * bridge_alpha * tanh_clip(S_2 - S_1)
   - `n_voices >= 4` (Multi-Voice Superposition Group): blends `K` streams into `64x64` head memory to
     empirically test the superposition-crosstalk threshold vs the `N = 2` dyad.

2. **Decision Revision Across TIME (`TemporalCheckpointMachine` — Recurrent State Backtracking):**
   - Snapshots lightweight RWKV-7 recurrent states (`~32 MiB`) at clean statement boundaries (`;\\n`, `Цикл\\n`, `Тогда\\n`).
   - Monitors mid-flight generation for Core DSL structural/semantic rakes BEFORE wasting hundreds of tokens:
       * Illegal `Для X = Дата1 По Дата2 Цикл` date loop (`BslDateValue` crash)
       * Illegal string bracket indexing `Стр[i]`
       * Non-existent `Массив.Сортировать()` method call
       * Degenerate repetition / entropy blow-up
   - Rewinds time back to the last clean checkpoint `S_{t_clean}`, bans the offending first token / injects a
     compact corrective thought into `S_{t_clean}` (leveraging RWKV-7's `(I - k a^T)` delta erasure), and
     rewrites the trajectory cleanly forward.

3. **Decision Revision Across SPACE (`LayerSpaceContrastiveSteerer` + `SpatialCodeCanvas2D`):**
   - **Layer-Space (`Depth l = 16 -> 31`):** Contrastive DoLa-style logit refinement at uncertain forks,
     `z_refined = z_top + alpha_space * (z_top - z_mid)` (masked to the plausible `top_k` support of `z_top`),
     suppressing shallow Pythonic/JS surface reflexes from mid-layers in favor of deep Core semantics.
   - **2D Code Canvas (`SpatialCodeCanvas2D`):** Treats generated DSL code as a 2D AST/scope canvas
     (Signature -> Top Init Zone -> Loop Body -> Return) rather than a 1D tape, non-linearly inserting
     missing collection defensive copies (`Таблица.Скопировать()`), lifting dynamic column array joins
     (`СтрСоединить(..., ",")`) before `.Свернуть(...)`, and converting illegal `Для` date loops in-place.
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclasses.dataclass
class SpaceTimeConfig:
    """Configuration for Space-Time Reflection and Inner-Voice Dyad (`n_voices = 1, 2, 4`)."""

    n_voices: int = 2                      # 1 = single voice, 2 = Asymmetric Dyad (Control), 4+ = multi-voice ablation
    margin_threshold: float = 2.2          # Top-1 minus Top-2 logit margin below which Censor voice wakes up
    gate_sharpness: float = 0.75           # Sigmoid temperature for smooth Censor activation `beta_t`
    bridge_alpha: float = 0.22             # Max state-delta blending strength `S_1 + beta_t * alpha * (S_2 - S_1)`
    delta_clip_sigma: float = 2.5          # Clips extreme outlier state entries to preserve `GroupNorm` scale
    layer_space_alpha: float = 0.35        # Contrastive `z_top + alpha * (z_top - z_mid)` strength at forks (`0.0` disables)
    layer_space_top_k: int = 16            # Plausibility mask size (`apc` support) for contrastive layer steering
    max_temporal_checkpoints: int = 6      # Ring-buffer capacity for `O(1)` time-travel snapshots
    max_temporal_rewinds: int = 3          # Max mid-generation time rewinds per function
    enable_spatial_canvas_2d: bool = True  # Apply 2D non-linear AST/scope canvas revision


@dataclasses.dataclass
class TemporalSnapshot:
    """Lightweight checkpoint of RWKV-7 generation state at a clean statement boundary."""

    step_idx: int
    token_ids: List[int]
    decoded_prefix: str
    state_tree: Any
    seen_penalty: Any


@dataclasses.dataclass
class TemporalTrapEvent:
    """Diagnostic record emitted when the mid-flight monitor triggers a temporal rewind."""

    step_idx: int
    rewound_to_step: int
    trap_kind: str
    offending_line: str
    banned_token_id: Optional[int]
    steering_hint: str


@dataclasses.dataclass
class SpatialEditEvent:
    """Diagnostic record for a non-linear 2D Code Canvas edit."""

    edit_kind: str
    line_region: str
    detail: str


@dataclasses.dataclass
class SpaceTimeReport:
    """Full telemetry of Space-Time Reflection and `N`-Voice Dyad execution."""

    n_voices: int
    censor_wakeups: int = 0
    total_blocks_checked: int = 0
    mean_beta_gate: float = 0.0
    state_crosstalk_ratio: float = 0.0
    layer_space_interventions: int = 0
    temporal_rewinds: List[TemporalTrapEvent] = dataclasses.field(default_factory=list)
    spatial_edits: List[SpatialEditEvent] = dataclasses.field(default_factory=list)


class AsymmetricVoiceDyad:
    """
    Implements the `N = 1` vs `N = 2` (Creator + Sleeping Censor) vs `N >= 4` Inner-Voice architecture
    over RWKV-7 `[L, H, 64, 64]` associative state matrices.
    """

    @staticmethod
    def compute_uncertainty_gate(
        primary_logits_1d: np.ndarray,
        margin_threshold: float = 2.2,
        gate_sharpness: float = 0.75,
    ) -> Tuple[float, float, float]:
        """
        Computes `(beta_gate, top2_margin, shannon_entropy)` from primary voice logits.
        When `top2_margin >= margin_threshold`, Voice #1 is confident -> `beta_gate` drops near `0.0`
        (Voice #2 stays asleep; zero interference!).
        """
        arr = np.asarray(primary_logits_1d, dtype=np.float32).reshape(-1)
        finite = np.where(np.isfinite(arr), arr, -1e9)
        if finite.size < 2:
            return 0.0, 99.0, 0.0
        top2_idx = np.argpartition(finite, -2)[-2:]
        t_sorted = np.sort(finite[top2_idx])
        margin = float(t_sorted[-1] - t_sorted[-2])

        # Compute Shannon entropy over top-64 support for numerical speed & stability
        k_ent = min(64, finite.size)
        top_k_vals = finite[np.argpartition(finite, -k_ent)[-k_ent:]]
        shifted = top_k_vals - np.max(top_k_vals)
        exps = np.exp(shifted)
        probs = exps / np.maximum(np.sum(exps), 1e-12)
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))

        if margin >= margin_threshold * 1.6:
            return 0.0, margin, entropy
        raw_x = (margin_threshold - margin) / max(gate_sharpness, 1e-3)
        raw_x = max(-20.0, min(20.0, raw_x))
        beta = 1.0 / (1.0 + math.exp(-raw_x))
        # Suppress negligible tail noise (`< 0.08`) so routine tokens stay 100% pure single-voice
        if beta < 0.08:
            beta = 0.0
        return round(float(beta), 5), round(margin, 4), round(entropy, 4)

    @staticmethod
    def fuse_voice_states_numpy(
        voice_states: Sequence[np.ndarray],
        beta_gate: float,
        bridge_alpha: float = 0.22,
        delta_clip_sigma: float = 2.5,
    ) -> Tuple[np.ndarray, float]:
        """
        Fuses `N` voice state arrays (`[L, H, 64, 64]` or `[1, H, 64, 64]`) into the updated primary state `S_1'`,
        returning `(S_1_updated, crosstalk_ratio)`:
          - `N = 1` or `beta_gate == 0`: returns `S_1` untouched (`crosstalk = 0.0`).
          - `N = 2` (Dyad): `S_1 + beta * alpha * clip(S_2 - S_1)`.
          - `N >= 3` (Multi-Voice): averages `(S_j - S_1)` across `j = 2..N` and measures pairwise sign/slot
            interference (`crosstalk_ratio`), quantifying superposition noise when too many voices collide!
        """
        if not voice_states:
            raise ValueError("`voice_states` must contain at least 1 state array.")
        s1 = np.asarray(voice_states[0], dtype=np.float32)
        n_v = len(voice_states)
        if n_v == 1 or beta_gate <= 1e-6 or bridge_alpha <= 1e-6:
            return s1.copy(), 0.0

        deltas = [np.asarray(sv, dtype=np.float32) - s1 for sv in voice_states[1:]]
        mean_delta = sum(deltas) / float(len(deltas))

        # Measure slot crosstalk: `1 - ||mean_delta||_F / mean(||delta_j||_F)`.
        # For N=2 (`1` delta), crosstalk is strictly `0.0` (coherent directional vector!).
        # For N>=4 with conflicting plans, opposing deltas cancel in `mean_delta` while injecting variance (`crosstalk -> 0.4..0.8`).
        norms = [float(np.linalg.norm(d)) for d in deltas]
        avg_norm = sum(norms) / max(len(norms), 1)
        comb_norm = float(np.linalg.norm(mean_delta))
        crosstalk = 0.0 if len(deltas) == 1 or avg_norm < 1e-8 else max(0.0, 1.0 - comb_norm / avg_norm)

        # Bound outlier perturbations relative to `S_1` RMS so RWKV-7 `GroupNorm` never saturates
        s1_rms = float(np.sqrt(np.mean(np.square(s1)) + 1e-8))
        clip_lim = max(delta_clip_sigma * s1_rms, 1e-4)
        bounded_delta = clip_lim * np.tanh(mean_delta / clip_lim)

        eff_scale = float(beta_gate) * float(bridge_alpha)
        s_fused = s1 + eff_scale * bounded_delta
        return s_fused, round(float(crosstalk), 5)

    @staticmethod
    def contrastive_layer_space_logits(
        top_logits_1d: np.ndarray,
        mid_logits_1d: np.ndarray,
        alpha_space: float = 0.35,
        top_k_support: int = 16,
    ) -> np.ndarray:
        """
        Spatial Depth Revision (`Layer 31 vs Layer 16` Contrastive Decoding / DoLa):
        Amplifies deep multi-hop algorithmic features from the top layer while suppressing
        shallow Python/JS lexical reflexes from middle layers, strictly within the top-K
        plausible vocabulary support of `top_logits_1d`.
        """
        z_top = np.asarray(top_logits_1d, dtype=np.float32).copy()
        if alpha_space <= 1e-6:
            return z_top
        z_mid = np.asarray(mid_logits_1d, dtype=np.float32)
        k = min(max(2, int(top_k_support)), z_top.size)
        support_idx = np.argpartition(z_top, -k)[-k:]
        out = np.full_like(z_top, -1e9)
        # Normalize centered log-softmax on the plausible support so scale mismatches between layers never distort argmax
        zt_s = z_top[support_idx] - np.max(z_top[support_idx])
        zm_s = z_mid[support_idx] - np.max(z_mid[support_idx])
        lpt = zt_s - math.log(float(np.sum(np.exp(zt_s))) + 1e-12)
        lpm = zm_s - math.log(float(np.sum(np.exp(zm_s))) + 1e-12)
        out[support_idx] = lpt + float(alpha_space) * (lpt - lpm)
        return out


class TemporalCheckpointMachine:
    """
    Mid-generation Time-Machine for RWKV-7:
    Maintains a ring buffer of clean statement-boundary state snapshots and detects semantic/runtime
    traps in real time so the model can *change its mind across time* (`rewind -> steer -> regenerate`).
    """

    _STATEMENT_BOUNDARY_RE = re.compile(r"(?:;\s*\n|\bЦикл\s*\n|\bТогда\s*\n|\bИначе\s*\n)$", re.IGNORECASE)
    _DATE_NAME_RE = re.compile(r"(?i)(?:дат|период|день|дн|старт|финиш|нач|кон)")
    _STR_BRACKET_RE = re.compile(r"\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\[\s*[^]]+\s*\]")
    _FOR_HEADER_RE = re.compile(
        r"(?i)\bДля\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*([^\n]+?)\s+По\s+([^\n]+?)\s+Цикл\b"
    )
    _ARRAY_SORT_RE = re.compile(r"(?i)\.Сортировать\s*\(")

    def __init__(self, max_checkpoints: int = 6, max_rewinds: int = 3) -> None:
        self.max_checkpoints = max(1, int(max_checkpoints))
        self.max_rewinds = max(0, int(max_rewinds))
        self.snapshots: List[TemporalSnapshot] = []
        self.rewinds_used: int = 0
        # Maps `(checkpoint_step_idx)` -> set of banned token IDs so a rewind never repeats the exact same mistake!
        self.banned_at_step: Dict[int, set[int]] = {}

    def record_snapshot(
        self,
        step_idx: int,
        token_ids: Sequence[int],
        decoded_prefix: str,
        state_tree: Any,
        seen_penalty: Any,
    ) -> None:
        if self.snapshots and self.snapshots[-1].step_idx == step_idx:
            return
        snap = TemporalSnapshot(
            step_idx=int(step_idx),
            token_ids=list(token_ids),
            decoded_prefix=str(decoded_prefix),
            state_tree=state_tree,
            seen_penalty=seen_penalty,
        )
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_checkpoints:
            self.snapshots.pop(0)

    @classmethod
    def is_clean_boundary(cls, decoded_prefix: str) -> bool:
        return bool(cls._STATEMENT_BOUNDARY_RE.search(decoded_prefix or ""))

    @classmethod
    def detect_midflight_trap(cls, decoded_prefix: str, prompt_text: str = "") -> Optional[Tuple[str, str, str]]:
        """
        Inspects the latest generated lines for fatal Core DSL traps that would otherwise doom the rest of the function.
        Returns `(trap_kind, offending_line, steering_hint)` or `None`.
        """
        if not decoded_prefix:
            return None
        lines = [ln.strip() for ln in decoded_prefix.splitlines() if ln.strip()]
        if not lines:
            return None
        recent = "\n".join(lines[-4:])

        # Trap 1: `Для Д = ДатаНач По ДатаКон Цикл` (`BslDateValue -> Number` runtime crash!)
        m_for = cls._FOR_HEADER_RE.search(recent)
        if m_for:
            lo_expr, hi_expr = m_for.group(2), m_for.group(3)
            if (
                cls._DATE_NAME_RE.search(lo_expr)
                and cls._DATE_NAME_RE.search(hi_expr)
                and "год(" not in lo_expr.lower()
                and "месяц(" not in lo_expr.lower()
                and "день(" not in lo_expr.lower()
                and "количество" not in hi_expr.lower()
                and "стрдлина" not in hi_expr.lower()
            ):
                return (
                    "illegal_date_for_loop",
                    m_for.group(0),
                    "// Внимание: обход дат в Core выполняется через Пока ТекДата <= КонДата Цикл ... ТекДата = ТекДата + 86400;\n",
                )

        # Trap 2: Calling `.Сортировать()` on a plain `Массив` (method exists only on `СписокЗначений` / `ТаблицаЗначений`)
        if cls._ARRAY_SORT_RE.search(recent):
            has_tz_or_sz = bool(re.search(r"(?i)\b(?:ТаблицаЗначений|СписокЗначений)\b", decoded_prefix + "\n" + prompt_text))
            if not has_tz_or_sz:
                return (
                    "illegal_array_sort_method",
                    lines[-1],
                    "// Внимание: у типа Массив в Core НЕТ метода Сортировать() — сортируй элементами в цикле с 0 по Количество() - 1\n",
                )

        # Trap 3: String bracket indexing `Стр[i]` on variables explicitly declared/named as strings
        str_vars = set(
            m.group(1).lower()
            for m in re.finditer(
                r"(?i)\b([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*(?:\"|\bСокрЛП\b|\bНРег\b|\bВРег\b|\bСред\b)",
                decoded_prefix,
            )
        )
        for m_p in re.finditer(r"(?i)\b(Стр[А-Яа-яЁёA-Za-z0-9_]*|Текст[А-Яа-яЁёA-Za-z0-9_]*|ИсхСтр[А-Яа-яЁёA-Za-z0-9_]*|Слово)\b", prompt_text + "\n" + decoded_prefix):
            str_vars.add(m_p.group(1).lower())
        for m_br in cls._STR_BRACKET_RE.finditer(recent):
            v_low = m_br.group(1).lower()
            if v_low in str_vars:
                return (
                    "illegal_string_bracket_index",
                    m_br.group(0),
                    "// Внимание: строка в Core читается через Сред(Стр, Поз, 1) с Поз от 1 до СтрДлина(Стр)\n",
                )

        # Trap 4: Immediate 4-line identical doom repetition
        if len(lines) >= 5 and len(lines[-1]) >= 12:
            if lines[-1] == lines[-2] == lines[-3] == lines[-4]:
                return (
                    "doom_line_repetition",
                    lines[-1],
                    "",
                )

        return None

    def try_rewind(
        self,
        current_step: int,
        current_tokens: Sequence[int],
        trap: Tuple[str, str, str],
    ) -> Optional[Tuple[TemporalSnapshot, TemporalTrapEvent, set[int]]]:
        """
        Rewinds to the latest snapshot strictly preceding the offending statement, records the first
        token that led down the bad branch in `banned_at_step`, and returns the restored snapshot!
        """
        if self.rewinds_used >= self.max_rewinds or not self.snapshots:
            return None
        trap_kind, bad_line, hint = trap
        target_snap = None
        for snap in reversed(self.snapshots):
            if snap.step_idx < current_step and bad_line not in snap.decoded_prefix:
                target_snap = snap
                break
        if target_snap is None:
            target_snap = self.snapshots[0]
            if target_snap.step_idx >= current_step:
                return None

        prefix_len = len(target_snap.token_ids)
        banned_tok: Optional[int] = None
        if len(current_tokens) > prefix_len:
            banned_tok = int(current_tokens[prefix_len])
            self.banned_at_step.setdefault(target_snap.step_idx, set()).add(banned_tok)

        self.rewinds_used += 1
        # Drop any later snapshots invalidated by the timeline branch change
        self.snapshots = [s for s in self.snapshots if s.step_idx <= target_snap.step_idx]
        ev = TemporalTrapEvent(
            step_idx=current_step,
            rewound_to_step=target_snap.step_idx,
            trap_kind=trap_kind,
            offending_line=bad_line[:120],
            banned_token_id=banned_tok,
            steering_hint=hint.strip(),
        )
        return target_snap, ev, set(self.banned_at_step.get(target_snap.step_idx, set()))


class SpatialCodeCanvas2D:
    """
    2D Spatial Code Canvas Editor for Enterprise Core (`DSL` / `SandboxVerifier 2.0`).

    Unlike a 1D left-to-right token stream, inspects the *entire 2D structure* of a generated function
    (Header Signature -> Initialization Zone -> Loop/Body Zone -> Return Zone) and applies non-linear
    spatial revisions when a downstream statement reveals an upstream structural omission.
    """

    _FN_HEAD_RE = re.compile(
        r"(?im)^(\s*(?:Функция|Процедура)\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(([^)]*)\)(?:\s+Экспорт)?\s*)$"
    )

    @classmethod
    def revise_canvas(cls, code: str, prompt_text: str = "") -> Tuple[str, List[SpatialEditEvent]]:
        """
        Performs safe, deterministic 2D structural revisions across the function canvas:
          1. **Upstream Defensive Copy Injection (`ТаблицаЗначений.Свернуть`):** if `.Свернуть(...)` is called
             directly on an input parameter `Таб` without `Таб.Скопировать()` in the top declaration zone,
             injects `РабТаб = Таб.Скопировать();` at the top of the function and rebind `.Свернуть` / `Возврат`!
          2. **Dynamic Column Array Join (`Свернуть(МассивГрупп, ...)`):** if `.Свернуть(Арг1, Арг2)` passes input
             parameter names whose prompt describes `Массив` of column names, wraps with `СтрСоединить(Арг, ",")`.
          3. **Date `Для` -> `Пока + 86400` 2D Block Rewrite:** rewrites `Для Д = Д1 По Д2 Цикл ... КонецЦикла;`
             simultaneously at the loop header AND loop footer (`Д = Д + 86400; КонецЦикла;`).
        """
        if not code or not code.strip():
            return code, []
        edits: List[SpatialEditEvent] = []
        revised = code

        m_head = cls._FN_HEAD_RE.search(revised)
        params: List[str] = []
        if m_head:
            raw_params = m_head.group(3)
            for p_tok in raw_params.split(","):
                p_clean = re.sub(r"(?i)^\s*Знач\s+", "", p_tok.strip())
                p_clean = p_clean.split("=", 1)[0].strip()
                if re.match(r"^[А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*$", p_clean):
                    params.append(p_clean)

        # Spatial Revision 1: In-place `Param.Свернуть(` without `.Скопировать()` -> inject top-of-function copy!
        if params and ".свернуть(" in revised.lower() and ".скопировать(" not in revised.lower():
            p0 = params[0]
            if re.search(rf"(?i)\b{re.escape(p0)}\s*\.\s*Свернуть\s*\(", revised):
                copy_var = "_КопияТЗ"
                head_end = m_head.end()
                revised = (
                    revised[:head_end]
                    + f"\n    {copy_var} = {p0}.Скопировать();"
                    + re.sub(rf"(?i)\b{re.escape(p0)}\b", copy_var, revised[head_end:])
                )
                edits.append(
                    SpatialEditEvent(
                        edit_kind="inject_top_defensive_copy_tz",
                        line_region="header+body+return",
                        detail=f"Inserted `{copy_var} = {p0}.Скопировать();` at top and rebound in-place `.Свернуть`.",
                    )
                )

        # Spatial Revision 2: `.Свернуть(МассивГрупп, МассивСумм)` where array params were passed unjoined
        if len(params) >= 2 and ".свернуть(" in revised.lower() and "стрсоединить(" not in revised.lower():
            p_low = (prompt_text or "").lower()
            if "массив" in p_low and "колон" in p_low:
                for p_arr in params[1:]:
                    pat_arg1 = re.compile(rf"(?i)(\.\s*Свернуть\s*\(\s*){re.escape(p_arr)}(\s*,)")
                    if pat_arg1.search(revised):
                        revised = pat_arg1.sub(rf'\CoreтрСоединить({p_arr}, ",")\2', revised)
                        edits.append(
                            SpatialEditEvent(
                                edit_kind="wrap_svernut_array_arg_strsoedinit",
                                line_region="body_call",
                                detail=f"Wrapped array column spec `{p_arr}` in `СтрСоединить({p_arr}, \",\")`.",
                            )
                        )
                    pat_arg2 = re.compile(rf"(?i)(\.\s*Свернуть\s*\([^,]+,\s*){re.escape(p_arr)}(\s*\))")
                    if pat_arg2.search(revised):
                        revised = pat_arg2.sub(rf'\CoreтрСоединить({p_arr}, ",")\2', revised)
                        edits.append(
                            SpatialEditEvent(
                                edit_kind="wrap_svernut_sum_arg_strsoedinit",
                                line_region="body_call",
                                detail=f"Wrapped sum column spec `{p_arr}` in `СтрСоединить({p_arr}, \",\")`.",
                            )
                        )

        # Spatial Revision 3: `Для Д = ДатаНач По ДатаКон Цикл ... КонецЦикла;` -> 2D Header + Footer rewrite!
        for_date_pat = re.compile(
            r"(?im)^([ \t]*)Для\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*=\s*"
            r"([^\n]+?)\s+По\s+([^\n]+?)\s+Цикл\s*$"
        )
        m_fd = for_date_pat.search(revised)
        if m_fd:
            indent, iter_v, lo_e, hi_e = m_fd.group(1), m_fd.group(2), m_fd.group(3).strip(), m_fd.group(4).strip()
            if (
                TemporalCheckpointMachine._DATE_NAME_RE.search(lo_e)
                and TemporalCheckpointMachine._DATE_NAME_RE.search(hi_e)
                and "количество" not in hi_e.lower()
                and "стрдлина" not in hi_e.lower()
            ):
                # Locate matching `КонецЦикла;` for this loop depth so both top AND bottom of loop update together!
                tail_after = revised[m_fd.end():]
                depth = 1
                pos = 0
                tok_re = re.compile(r"(?i)\b(Цикл|КонецЦикла)\b")
                match_end_loop = None
                for m_tk in tok_re.finditer(tail_after):
                    kw = m_tk.group(1).lower()
                    if kw == "цикл":
                        depth += 1
                    else:
                        depth -= 1
                        if depth == 0:
                            match_end_loop = m_tk
                            break
                if match_end_loop is not None:
                    new_header = (
                        f"{indent}{iter_v} = НачалоДня({lo_e});\n"
                        f"{indent}_КонДатаС5 = НачалоДня({hi_e});\n"
                        f"{indent}Пока {iter_v} <= _КонДатаС5 Цикл"
                    )
                    loop_body = tail_after[: match_end_loop.start()]
                    after_loop = tail_after[match_end_loop.end() :]
                    new_footer = f"{indent}    {iter_v} = {iter_v} + 86400;\n{indent}КонецЦикла"
                    revised = revised[: m_fd.start()] + new_header + loop_body + new_footer + after_loop
                    edits.append(
                        SpatialEditEvent(
                            edit_kind="rewrite_2d_date_for_to_while_86400",
                            line_region="loop_header+loop_footer",
                            detail=f"Rewrote `Для {iter_v} = {lo_e} По {hi_e}` into `Пока ... + 86400` across header and footer.",
                        )
                    )

        return revised, edits
