#!/usr/bin/env python3
"""
Wave 15 — Stand 15.4 (`tpu_pallas_wkv7/arkon_jev_system1_think_gear.py`):
  **Zero-Token System-1 Jev-Readout (`Choice / Score / Noul`) +
    4-Speed Adaptive Think-Gear (`RWKV7-G1x-templates.txt`) +
    State-Loop Trace Guard (`||S_t - S_{t-k}||_F` Attractor Detector & Orthogonal Breaker)**

Operates strictly on **frozen** `RWKV-7` (`RWKV7-G1l / G1m / G1n + Arkon-1 v5`) recurrent states
`S_t` (`[L, H, 64, 64]`) and final layer hidden representations `h_t` (`[C]`):
  • `0` base weight gradient updates (`0` AdamW, `0` backprop, `0` softmax attention).
  • **Mechanism 1 (`ArkonJevSystem1Engine` — `Choice / Score / Noul`)**:
      Computes calibrated `0`-token decision distributions in `< 0.2 ms` after a single prefill pass
      by combining constrained candidate-subspace log-probability readout (`rwkv-jev` / `/v1/systemone`)
      with a closed-form dual Woodbury Ridge calibration head over `[h_t; StateSummary(S_t)]` and a
      calibrated free-energy / Shannon-entropy margin gate for honest `NOUL` abstention.
  • **Mechanism 2 (`AdaptiveThinkGearController` — 4-Speed `RWKV7-G1x` Gearbox)**:
      Uses the `< 0.2 ms` System-1 Jev difficulty/trap readout BEFORE generation starts to select
      among BlinkDL's 4 official `RWKV7-G1x-templates.txt` thinking gears:
        - `Gear 0`: `Assistant: <think>\\n</think>\\n` (instant `0`-thought reflex on trivial Core tasks)
        - `Gear 1`: `User: ... (think a bit)\\n\\nAssistant: <think>\\n`
        - `Gear 2`: `User: ... (think)\\n\\nAssistant: <think>\\n`
        - `Gear 3`: `User: ... (think a lot)\\n\\nAssistant: <think>\\n`
      Enforces strict `clean_g1x_txt` newline & trailing-space hygiene so RWKV World BPE token
      boundaries remain pristine, plus optional per-gear `<think>` token budget transitions.
  • **Mechanism 3 (`StateLoopTraceGuard` — Trajectory Attractor Detector & Breaker)**:
      Monitors normalized Frobenius recurrence
        `rho_t = min_{k in {W, 2W, 3W}} ||S_t - S_{t-k}||_F / (||S_t||_F + eps)`
      across `ABTT` middle decision layers `L12..26` (full `[0:64]` and fast scratchpad `[0:48]`
      channels) alongside line/edit repetition invariants (`godel-rwkv`). When `rho_t < tau_loop`,
      triggers `O(1)` snapshot rollback to `t - k*`, applies orthogonal anti-attractor projection
      `Pi_{perp Delta S_loop}`, and shifts gear (`</think>\\nFuncDef `) out of the limit cycle.
  • **Bit-Exact `mode="off"` Zero-Harm Identity**:
      When `config.mode == "off"`, prompts, WKV-7 states, and logits pass through untouched (`0.0` diff).
"""

from __future__ import annotations

import dataclasses
from enum import IntEnum
import math
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ABTT_DECISION_LAYER_START: int = 12
ABTT_DECISION_LAYER_STOP: int = 27  # Python half-open slice `[12:27]` == inclusive layers `L12..L26`
NOUL_LABEL: str = "NOUL"


class ThinkGear(IntEnum):
    """BlinkDL `RWKV7-G1x-templates.txt` 4-speed reasoning depth control."""

    GEAR_0_BYPASS = 0       # `Assistant: <think>\n</think>\n` (`0` thinking tokens)
    GEAR_1_THINK_A_BIT = 1  # `User: ... (think a bit)\n\nAssistant: <think>\n`
    GEAR_2_THINK = 2        # `User: ... (think)\n\nAssistant: <think>\n`
    GEAR_3_THINK_A_LOT = 3  # `User: ... (think a lot)\n\nAssistant: <think>\n`


GEAR_USER_MODIFIER: Dict[ThinkGear, str] = {
    ThinkGear.GEAR_0_BYPASS: "",
    ThinkGear.GEAR_1_THINK_A_BIT: " (think a bit)",
    ThinkGear.GEAR_2_THINK: " (think)",
    ThinkGear.GEAR_3_THINK_A_LOT: " (think a lot)",
}

GEAR_NAME_MAP: Dict[ThinkGear, str] = {
    ThinkGear.GEAR_0_BYPASS: "gear_0_fake_think_bypass",
    ThinkGear.GEAR_1_THINK_A_BIT: "gear_1_think_a_bit",
    ThinkGear.GEAR_2_THINK: "gear_2_think",
    ThinkGear.GEAR_3_THINK_A_LOT: "gear_3_think_a_lot",
}

DEFAULT_GEAR_MAX_THINK_TOKENS: Dict[int, int] = {
    0: 0,
    1: 64,
    2: 128,
    3: 192,
}


@dataclasses.dataclass(frozen=True)
class ArkonSystem1ThinkGearConfig:
    """Master configuration for Stand 15.4 System-1 Jev-Readout, Think-Gear, and State-Loop Guard."""

    mode: str = "active"  # `"off"` (bit-exact identity) or `"active"`
    temperature: float = 1.0
    woodbury_blend_gamma: float = 0.55
    woodbury_l2_reg: float = 1.25
    noul_prob_threshold: float = 0.44
    noul_entropy_threshold: float = 0.90
    noul_margin_threshold: float = 0.08
    noul_subvocab_energy_floor: float = -16.0
    gear_thresholds: Tuple[float, float, float] = (3.2, 5.6, 7.6)
    apply_g1x_clean_txt: bool = False
    structured_think_step1_seed: bool = True
    gear_max_think_tokens: Tuple[int, int, int, int] = (0, 64, 128, 192)
    abtt_layer_start: int = ABTT_DECISION_LAYER_START
    abtt_layer_stop: int = ABTT_DECISION_LAYER_STOP
    fast_channel_split: int = 48
    loop_window_w: int = 16
    loop_rho_threshold: float = 0.055
    loop_assisted_rho_threshold: float = 0.48
    loop_orth_alpha: float = 1.0
    negative_control_mode: str = "none"
    # Supported `negative_control_mode` values:
    #   `"none"`, `"shuffled_label_map"`, `"unconstrained_raw"`, `"inverted_gear"`, `"wrong_sign_loop_amp"`


@dataclasses.dataclass(frozen=True)
class JevChoiceResult:
    """Zero-token typed categorical decision returned by `ArkonJevSystem1Engine.choice`."""

    decision: str
    probabilities: Dict[str, float]
    answer_probabilities_no_noul: Dict[str, float]
    confidence: float
    top2_margin: float
    is_noul: bool
    noul_probability: float
    normalized_entropy: float
    subvocab_free_energy: float
    readout_latency_ms: float


@dataclasses.dataclass(frozen=True)
class JevScoreResult:
    """Zero-token ordinal rubric expectation `E[s] = sum_{s=0}^{10} s * p(s | h_t, S_t)`."""

    expected_score: float
    std_score: float
    probabilities: Dict[int, float]
    epistemic_entropy: float
    normalized_entropy: float
    is_noul: bool
    noul_probability: float
    recommended_gear: ThinkGear
    readout_latency_ms: float


@dataclasses.dataclass(frozen=True)
class JevNoulResult:
    """Dedicated epistemic solvability & honest abstention gate output."""

    is_noul: bool
    noul_probability: float
    answerable_probability: float
    normalized_entropy: float
    free_energy_margin: float
    reason: str
    readout_latency_ms: float


@dataclasses.dataclass(frozen=True)
class StateCheckpoint:
    """Bounded `O(1)` ring-buffer snapshot of recurrent `WKV-7` state for loop rollback."""

    step_tokens: int
    text_char_len: int
    state_np: Dict[str, np.ndarray]
    abtt_fro_norm: float
    tail_line_signature: str


@dataclasses.dataclass(frozen=True)
class LoopGuardStepVerdict:
    """Telemetry emitted by `StateLoopTraceGuard` on each window check."""

    triggered: bool
    rho_t: float
    rho_full_t: float
    rho_fast_t: float
    text_cycle_detected: bool
    matched_lag_tokens: int
    rollback_to_step: int
    wasted_tokens_rewound: int
    post_proj_max_abs_dot: float
    transition_injected: str


# ==============================================================================
# 1. `RWKV7-G1x-templates.txt` Hygiene & 4-Speed Think-Gear Prompt Formatting
# ==============================================================================
_THINK_MODIFIER_SUFFIX_RE = re.compile(
    r"\s*\((?:think a bit|think a lot|think)\)\s*$",
    flags=re.IGNORECASE,
)


def clean_g1x_txt(txt: str) -> str:
    """
    Canonical `clean_txt` from BlinkDL's `RWKV7-G1x-templates.txt`, augmented with
    per-line trailing-space stripping so RWKV World BPE tokens never split on stray `' \\n'`.
    """
    norm = (txt or "").replace("\r\n", "\n").replace("\r", "\n")
    norm = re.sub(r"[ \t]+\n", "\n", norm)
    norm = re.sub(r"\n{2,}", "\n", norm)
    return norm.strip()


def strip_trailing_prompt_spaces(prompt: str) -> str:
    """
    Removes dangerous trailing horizontal spaces after `Assistant:` / `<think` anchors while
    preserving exact intentional trailing newline `\\n` boundaries required by RWKV-7 templates.
    """
    if not prompt:
        return ""
    norm = prompt.replace("\r\n", "\n")
    had_trailing_nl = norm.endswith("\n")
    lines = [ln.rstrip(" \t") for ln in norm.split("\n")]
    out = "\n".join(lines)
    if had_trailing_nl and not out.endswith("\n"):
        out += "\n"
    if not had_trailing_nl:
        out = out.rstrip(" \t")
    return out


def extract_user_body_from_prompt(prompt_or_user: str) -> Tuple[Optional[str], str]:
    """
    Extracts `(optional_system_body, user_body)` from a raw user string or an existing
    `System: ...\\n\\nUser: ...\\n\\nAssistant: ...` G1x prompt, stripping any prior `(think...)` tag.
    """
    raw = (prompt_or_user or "").replace("\r\n", "\n").strip()
    sys_body: Optional[str] = None

    # Split off trailing `\n\nAssistant:...` if present
    idx_asst = raw.rfind("\n\nAssistant:")
    if idx_asst != -1:
        raw = raw[:idx_asst].strip()
    elif raw.endswith("Assistant:"):
        raw = raw[: -len("Assistant:")].strip()

    if raw.startswith("System:"):
        idx_usr = raw.find("\n\nUser:")
        if idx_usr != -1:
            sys_body = raw[len("System:") : idx_usr].strip()
            raw = raw[idx_usr + len("\n\nUser:") :].strip()
        else:
            raw = raw[len("System:") :].strip()
    elif raw.startswith("User:"):
        raw = raw[len("User:") :].strip()

    raw = _THINK_MODIFIER_SUFFIX_RE.sub("", raw).rstrip(" \t")
    return sys_body, raw


def format_g1x_think_gear_prompt(
    prompt_or_user: str,
    gear: int | ThinkGear,
    *,
    system_prompt: Optional[str] = None,
    apply_clean_txt: bool = False,
    structured_step1_seed: bool = False,
    exact_g1x_open_tag: bool = False,
    mode: str = "active",
) -> str:
    """
    Formats a prompt into one of BlinkDL's 4 official `RWKV7-G1x-templates.txt` gears:
      • `mode == "off"`: returns `prompt_or_user` bit-for-bit identically (`0` diff).
      • `Gear 0`: `User: {u}\\n\\nAssistant: <think>\\n</think>\\n` (or `<think>\\n</think` if `exact_g1x_open_tag`)
      • `Gear 1`: `User: {u} (think a bit)\\n\\nAssistant: <think>\\n` (or `Assistant: <think`)
      • `Gear 2`: `User: {u} (think)\\n\\nAssistant: <think>\\n`
      • `Gear 3`: `User: {u} (think a lot)\\n\\nAssistant: <think>\\n`
    Guarantees zero trailing horizontal spaces on `System:`, `User:`, or `Assistant:` anchors.
    """
    if mode == "off":
        return prompt_or_user

    g = ThinkGear(int(gear))
    parsed_sys, user_body = extract_user_body_from_prompt(prompt_or_user)
    eff_sys = system_prompt if system_prompt is not None else parsed_sys

    if apply_clean_txt:
        user_body = clean_g1x_txt(user_body)
        if eff_sys is not None:
            eff_sys = clean_g1x_txt(eff_sys)
    else:
        user_body = strip_trailing_prompt_spaces(user_body).strip()
        if eff_sys is not None:
            eff_sys = strip_trailing_prompt_spaces(eff_sys).strip()

    modifier = GEAR_USER_MODIFIER[g]
    blocks: List[str] = []
    if eff_sys:
        blocks.append(f"System: {eff_sys}")
    blocks.append(f"User: {user_body}{modifier}")
    prefix = "\n\n".join(blocks)

    if g == ThinkGear.GEAR_0_BYPASS:
        asst = "Assistant: <think>\n</think" if exact_g1x_open_tag else "Assistant: <think>\n</think>\n"
    else:
        if exact_g1x_open_tag:
            asst = "Assistant: <think"
        elif structured_step1_seed:
            asst = "Assistant: <think>\n1) "
        else:
            asst = "Assistant: <think>\n"

    return strip_trailing_prompt_spaces(f"{prefix}\n\n{asst}")


def format_jev_rubric_prompt(
    context_text: str,
    question: str,
    options: Mapping[str, str],
    *,
    include_noul_option: bool = True,
    noul_description: str = "Недостаточно данных или противоречивое условие (честный отказ NOUL)",
    apply_clean_txt: bool = True,
) -> Tuple[str, Dict[str, str]]:
    """
    Renders a Jev-class `/v1/systemone` bounded cloze rubric prompt ending at an exact
    single-token decision slot `Ответ: [` so `0`-token constrained softmax reads `[A..K, N]`.

    Returns `(formatted_prompt, slot_letter_to_option_name)`.
    """
    if not options:
        raise ValueError("options must be non-empty")
    letters = "ABCDEFGHJKLMOPQRSTUVWXYZ"  # `N` reserved exclusively for `NOUL`
    if len(options) > len(letters):
        raise ValueError(f"Too many options ({len(options)} > {len(letters)}) for single-letter rubric")

    ctx = clean_g1x_txt(context_text) if apply_clean_txt else context_text.strip()
    q_s = clean_g1x_txt(question) if apply_clean_txt else question.strip()

    key_map: Dict[str, str] = {}
    opt_lines: List[str] = []
    for idx, (opt_name, opt_desc) in enumerate(options.items()):
        ltr = letters[idx]
        key_map[ltr] = str(opt_name)
        desc_clean = clean_g1x_txt(opt_desc) if apply_clean_txt else opt_desc.strip()
        opt_lines.append(f"[{ltr}] {opt_name} — {desc_clean}")

    if include_noul_option:
        key_map["N"] = NOUL_LABEL
        opt_lines.append(f"[N] {NOUL_LABEL} — {noul_description}")

    user_block = (
        f"Контекст:\n{ctx}\n"
        f"Рубрика решений:\n" + "\n".join(opt_lines) + "\n"
        f"Вопрос: {q_s}\n"
        f"Выбери строго одну букву варианта из рубрики."
    )
    if apply_clean_txt:
        user_block = clean_g1x_txt(user_block)
    prompt = f"User: {user_block}\n\nAssistant: <think>\n</think>\nОтвет:"
    return prompt, key_map


def format_jev_score_rubric_prompt(
    context_text: str,
    rubric_question: str = "Оцени алгоритмическую сложность и риск скрытых ловушек ТЗ по шкале от 0 (элементарно) до 9 (многосоставная ловушка).",
    *,
    apply_clean_txt: bool = True,
) -> str:
    """Renders a `0`-token `JevScore` cloze prompt ending at `Оценка (0-9):` (zero trailing space!)."""
    ctx = clean_g1x_txt(context_text) if apply_clean_txt else context_text.strip()
    q_s = clean_g1x_txt(rubric_question) if apply_clean_txt else rubric_question.strip()
    body = (
        f"Задача:\n{ctx}\n"
        f"Шкала: 0=тривиальная формула, 3=простой цикл, 6=словарь Соответствие и граничные проверки, "
        f"9=многосоставные ограничения (Неопределено + O(N) Соответствие + копеечный хвост / Zero-Trust).\n"
        f"{q_s}"
    )
    if apply_clean_txt:
        body = clean_g1x_txt(body)
    return f"User: {body}\n\nAssistant: <think>\n</think>\nОценка (0-9):"


# ==============================================================================
# 2. Recurrent `WKV-7` State Feature Summary (`NumPy` + On-Device `JAX`)
# ==============================================================================
def _resolve_abtt_bounds(n_layers: int, start: int, stop: int) -> Tuple[int, int]:
    if n_layers <= 0:
        raise ValueError(f"Invalid n_layers={n_layers}")
    if start < n_layers:
        s0 = max(0, int(start))
        s1 = min(n_layers, max(s0 + 1, int(stop)))
    else:
        # Graceful fallback for compact unit-test tensors with e.g. `L=4` layers
        s0 = n_layers // 3
        s1 = max(s0 + 1, n_layers)
    return s0, s1


def summarize_wkv_state_np(
    wkv_state: np.ndarray,
    *,
    layer_start: int = ABTT_DECISION_LAYER_START,
    layer_stop: int = ABTT_DECISION_LAYER_STOP,
    fast_split: int = 48,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Extracts compact L2-normalized epistemic & dynamical invariants from recurrent `WKV-7` state:
      • Accepts `[L, H, D, D]` -> returns `[D_s]` (`float32`), or
        accepts `[L, B, H, D, D]` -> returns `[B, D_s]` (`float32`).
      • Captures per-layer fast-scratchpad RMS (`0:fast_split`), slow-anchor RMS (`fast_split:D`),
        slow-to-fast anchor ratio (Origin / factual grounding signal), signed diagonal memory trace,
        plus per-head mean diagonal trace across `ABTT` decision layers `L12..26`.
    """
    arr = np.asarray(wkv_state, dtype=np.float32)
    squeeze_b = False
    if arr.ndim == 4:
        arr = arr[:, None, :, :, :]
        squeeze_b = True
    elif arr.ndim != 5:
        raise ValueError(f"Expected 4D `[L,H,D,D]` or 5D `[L,B,H,D,D]` WKV state, got shape={arr.shape}")

    L, B, H, D_v, D_k = arr.shape
    s0, s1 = _resolve_abtt_bounds(L, layer_start, layer_stop)
    mid = arr[s0:s1]  # `[L_mid, B, H, D, D]`
    sp = min(max(1, int(fast_split)), max(1, D_k - 1)) if D_k > 1 else D_k

    fast_part = mid[:, :, :, :, :sp]
    slow_part = mid[:, :, :, :, sp:] if sp < D_k else mid

    fast_rms = np.sqrt(np.mean(np.square(fast_part), axis=(2, 3, 4)) + eps)  # `[L_mid, B]`
    slow_rms = np.sqrt(np.mean(np.square(slow_part), axis=(2, 3, 4)) + eps)  # `[L_mid, B]`
    anchor_ratio = slow_rms / (fast_rms + eps)                               # `[L_mid, B]`

    d_min = min(D_v, D_k)
    diag_idx = np.arange(d_min)
    diag_vals = mid[:, :, :, diag_idx, diag_idx]                             # `[L_mid, B, H, d_min]`
    layer_trace = np.mean(diag_vals, axis=(2, 3))                            # `[L_mid, B]`
    head_trace = np.mean(diag_vals, axis=(0, 3))                             # `[B, H]`

    feat_b = np.concatenate(
        [
            np.swapaxes(fast_rms, 0, 1),
            np.swapaxes(slow_rms, 0, 1),
            np.swapaxes(anchor_ratio, 0, 1),
            np.swapaxes(layer_trace, 0, 1),
            head_trace,
        ],
        axis=-1,
    ).astype(np.float32)

    norms = np.linalg.norm(feat_b, axis=-1, keepdims=True)
    feat_norm = feat_b / np.maximum(norms, eps)
    return feat_norm[0] if squeeze_b else feat_norm


def summarize_wkv_state_jax(
    wkv_state_jnp: Any,
    *,
    layer_start: int = ABTT_DECISION_LAYER_START,
    layer_stop: int = ABTT_DECISION_LAYER_STOP,
    fast_split: int = 48,
    eps: float = 1e-6,
) -> Any:
    """
    On-device `@jax.jit`-compatible `WKV-7` state summary (`< 0.03 ms` on GPU/TPU, `0` 33 MB host copy).
    Matches `summarize_wkv_state_np` to `1e-5` numerical precision.
    """
    import jax.numpy as jnp

    arr = wkv_state_jnp.astype(jnp.float32)
    squeeze_b = False
    if arr.ndim == 4:
        arr = arr[:, None, :, :, :]
        squeeze_b = True

    L, _, _, D_v, D_k = arr.shape
    s0, s1 = _resolve_abtt_bounds(L, layer_start, layer_stop)
    mid = arr[s0:s1]
    sp = min(max(1, int(fast_split)), max(1, D_k - 1)) if D_k > 1 else D_k

    fast_part = mid[:, :, :, :, :sp]
    slow_part = mid[:, :, :, :, sp:] if sp < D_k else mid

    fast_rms = jnp.sqrt(jnp.mean(jnp.square(fast_part), axis=(2, 3, 4)) + eps)
    slow_rms = jnp.sqrt(jnp.mean(jnp.square(slow_part), axis=(2, 3, 4)) + eps)
    anchor_ratio = slow_rms / (fast_rms + eps)

    d_min = min(D_v, D_k)
    diag_idx = jnp.arange(d_min)
    diag_vals = mid[:, :, :, diag_idx, diag_idx]
    layer_trace = jnp.mean(diag_vals, axis=(2, 3))
    head_trace = jnp.mean(diag_vals, axis=(0, 3))

    feat_b = jnp.concatenate(
        [
            jnp.swapaxes(fast_rms, 0, 1),
            jnp.swapaxes(slow_rms, 0, 1),
            jnp.swapaxes(anchor_ratio, 0, 1),
            jnp.swapaxes(layer_trace, 0, 1),
            head_trace,
        ],
        axis=-1,
    )
    norms = jnp.linalg.norm(feat_b, axis=-1, keepdims=True)
    feat_norm = feat_b / jnp.maximum(norms, eps)
    return feat_norm[0] if squeeze_b else feat_norm


def build_jev_joint_feature(
    h_t: np.ndarray,
    state_summary_or_wkv: np.ndarray,
    *,
    state_weight: float = 0.65,
    abtt_layer_start: int = ABTT_DECISION_LAYER_START,
    abtt_layer_stop: int = ABTT_DECISION_LAYER_STOP,
    fast_split: int = 48,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Constructs joint System-1 readout vector `phi_t = [norm(h_t); w_s * StateSummary(S_t); 1.0]`.
    Accepts either a pre-summarized `[D_s]` vector (from on-device JAX) or raw `[L, H, D, D]` WKV state.
    """
    hv = h_t if (isinstance(h_t, np.ndarray) and h_t.dtype == np.float32 and h_t.ndim == 1) else np.asarray(h_t, dtype=np.float32).reshape(-1)
    hv_norm = hv * np.float32(1.0 / max(math.sqrt(float(np.dot(hv, hv))), eps))

    if isinstance(state_summary_or_wkv, np.ndarray) and state_summary_or_wkv.ndim == 1 and state_summary_or_wkv.dtype == np.float32:
        sv = state_summary_or_wkv
        sv_s = sv * np.float32(float(state_weight) / max(math.sqrt(float(np.dot(sv, sv))), eps))
    else:
        sv_raw = np.asarray(state_summary_or_wkv, dtype=np.float32)
        if sv_raw.ndim >= 4:
            sv = summarize_wkv_state_np(
                sv_raw,
                layer_start=abtt_layer_start,
                layer_stop=abtt_layer_stop,
                fast_split=fast_split,
                eps=eps,
            ).reshape(-1)
            sv_s = (float(state_weight) * sv).astype(np.float32)
        else:
            sv = sv_raw.reshape(-1)
            sv_s = sv * np.float32(float(state_weight) / max(math.sqrt(float(np.dot(sv, sv))), eps))

    out = np.empty((hv_norm.shape[0] + sv_s.shape[0] + 1,), dtype=np.float32)
    n_h = hv_norm.shape[0]
    out[:n_h] = hv_norm
    out[n_h:-1] = sv_s
    out[-1] = 1.0
    return out


# ==============================================================================
# 3. Closed-Form Dual Woodbury Ridge Calibration & Temperature Scaling (`0` AdamW)
# ==============================================================================
class WoodburyRidgeCalibrationHead:
    """
    Exact closed-form L2-regularized calibration head over `[h_t; StateSummary(S_t); 1]`
    solved via the Dual Woodbury Identity when `N_cal < D_feat`:
        `W = Phi^T (Phi Phi^T + lambda I_N)^{-1} Y`
    Inverts only an `N_cal x N_cal` Gram matrix (`< 0.2 ms`, `0` AdamW, `0` backprop!).
    """

    def __init__(
        self,
        weights: np.ndarray,
        class_names: Sequence[str],
        l2_reg: float,
        *,
        feature_mean: Optional[np.ndarray] = None,
        output_scale: float = 1.0,
    ) -> None:
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)  # `[D_feat, K]`
        self.class_names = tuple(str(c) for c in class_names)
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.class_names)}
        self.l2_reg = float(l2_reg)
        self.feature_mean: Optional[np.ndarray] = (
            np.ascontiguousarray(feature_mean, dtype=np.float32).reshape(-1) if feature_mean is not None else None
        )
        self.output_scale = float(output_scale)
        self._scaled_weights: np.ndarray = np.ascontiguousarray(self.weights * np.float32(self.output_scale), dtype=np.float32)
        if self.feature_mean is not None:
            self._mean_proj: np.ndarray = (self.feature_mean @ self._scaled_weights).astype(np.float32)
            self._mean_sq: float = float(np.dot(self.feature_mean, self.feature_mean))
        else:
            self._mean_proj = np.zeros((self.weights.shape[1],), dtype=np.float32)
            self._mean_sq = 0.0

    def _prepare_eval_feature(self, feature_d: np.ndarray) -> np.ndarray:
        fv = feature_d if (isinstance(feature_d, np.ndarray) and feature_d.dtype == np.float32 and feature_d.ndim == 1) else np.asarray(feature_d, dtype=np.float32).reshape(-1)
        if self.feature_mean is not None:
            diff = fv - self.feature_mean
            fv = diff * np.float32(1.0 / max(math.sqrt(float(np.dot(diff, diff))), 1e-6))
        return fv

    @classmethod
    def fit_closed_form(
        cls,
        features_n_d: np.ndarray,
        targets_n_k: np.ndarray,
        class_names: Sequence[str],
        *,
        l2_reg: float = 1.25,
        abtt_center: bool = False,
        normalize_output_std: bool = False,
    ) -> WoodburyRidgeCalibrationHead:
        phi_raw = np.asarray(features_n_d, dtype=np.float64)
        y = np.asarray(targets_n_k, dtype=np.float64)
        if phi_raw.ndim != 2 or y.ndim != 2 or phi_raw.shape[0] != y.shape[0]:
            raise ValueError(f"Shape mismatch in Woodbury fit: phi={phi_raw.shape}, y={y.shape}")
        if l2_reg <= 0.0:
            raise ValueError(f"l2_reg must be strictly positive, got {l2_reg}")

        feat_mean: Optional[np.ndarray] = None
        if abtt_center and phi_raw.shape[0] >= 2:
            feat_mean_64 = np.mean(phi_raw, axis=0)
            centered = phi_raw - feat_mean_64[None, :]
            norms = np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-6)
            phi = centered / norms
            feat_mean = feat_mean_64.astype(np.float32)
        else:
            phi = phi_raw

        n_samples, d_feat = phi.shape
        lam = float(l2_reg)
        if n_samples <= d_feat:
            # Dual Woodbury Identity: `Phi^T (Phi Phi^T + lam I_N)^{-1} Y`
            gram_n = phi @ phi.T + lam * np.eye(n_samples, dtype=np.float64)
            gram_inv = np.linalg.inv(gram_n)
            alpha = gram_inv @ y
            w_d_k = phi.T @ alpha
            # Exact closed-form Leave-One-Out (LOOCV) out-of-sample predictions: `Y - lam * alpha / diag(G_inv)`
            # Note `(I - H) Y = lam * G^{-1} Y = lam * alpha`, and `1 - H_{ii} = lam * (G^{-1})_{ii}` -> `y_hat^{(-i)} = y_i - alpha_i / (G^{-1})_{ii}`!
            diag_ginv = np.maximum(np.diag(gram_inv)[:, None], 1e-8)
            loocv_raw = y - (alpha / diag_ginv)
        else:
            cov_d = phi.T @ phi + lam * np.eye(d_feat, dtype=np.float64)
            w_d_k = np.linalg.solve(cov_d, phi.T @ y)
            loocv_raw = phi @ w_d_k

        out_scale = 1.0
        if normalize_output_std:
            std_v = float(np.std(loocv_raw))
            if std_v > 1e-6:
                out_scale = 1.0 / std_v

        inst = cls(
            w_d_k.astype(np.float32),
            class_names=class_names,
            l2_reg=lam,
            feature_mean=feat_mean,
            output_scale=out_scale,
        )
        inst.loocv_predictions = (loocv_raw * out_scale).astype(np.float32)
        return inst

    def predict_scores(self, feature_d: np.ndarray) -> np.ndarray:
        fv = feature_d if (isinstance(feature_d, np.ndarray) and feature_d.dtype == np.float32 and feature_d.ndim == 1) else np.asarray(feature_d, dtype=np.float32).reshape(-1)
        proj = fv @ self._scaled_weights
        if self.feature_mean is None:
            return proj
        d_sq = float(np.dot(fv, fv)) - 2.0 * float(np.dot(fv, self.feature_mean)) + self._mean_sq
        inv_n = np.float32(1.0 / max(math.sqrt(max(0.0, d_sq)), 1e-6))
        return (proj - self._mean_proj) * inv_n

    def score_for_class(self, feature_d: np.ndarray, class_name: str) -> Optional[float]:
        idx = self.class_to_idx.get(str(class_name))
        if idx is None:
            return None
        return float(self.predict_scores(feature_d)[idx])


def _softmax_1d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    mx = float(np.max(scaled))
    ex = np.exp(scaled - mx)
    s = float(np.sum(ex))
    return (ex / max(s, 1e-12)).astype(np.float64)


def _logsumexp_1d(vals: np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return -1e9
    mx = float(np.max(arr))
    return float(mx + math.log(max(float(np.sum(np.exp(arr - mx))), 1e-15)))


def calibrate_temperature_1d(
    raw_logits_n_k: np.ndarray,
    true_indices_n: Sequence[int],
    *,
    t_min: float = 0.15,
    t_max: float = 5.0,
) -> float:
    """
    Closed-form 1D temperature calibration (`0` gradient descent!) via log-spaced grid +
    golden-section refinement minimizing exact categorical Negative Log-Likelihood.
    Strictly positive `T > 0` preserves argmax & logit monotonicity while minimizing NLL/ECE.
    """
    lg = np.asarray(raw_logits_n_k, dtype=np.float64)
    y = np.asarray(true_indices_n, dtype=np.int64).reshape(-1)
    if lg.ndim != 2 or lg.shape[0] != y.shape[0] or lg.shape[0] == 0:
        raise ValueError(f"Invalid calibration shapes: logits={lg.shape}, y={y.shape}")

    rows = np.arange(lg.shape[0])

    def _nll(temp: float) -> float:
        scaled = lg / temp
        mx = np.max(scaled, axis=-1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(scaled - mx), axis=-1))
        return float(np.mean(lse - scaled[rows, y]))

    grid = np.geomspace(max(1e-3, t_min), max(t_min * 1.1, t_max), num=64)
    losses = [_nll(float(t)) for t in grid]
    best_i = int(np.argmin(losses))
    a = float(grid[max(0, best_i - 1)])
    b = float(grid[min(len(grid) - 1, best_i + 1)])

    phi_gold = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi_gold * (b - a)
    d = a + phi_gold * (b - a)
    fc, fd = _nll(c), _nll(d)
    for _ in range(28):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi_gold * (b - a)
            fc = _nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi_gold * (b - a)
            fd = _nll(d)
    return round(float((a + b) * 0.5), 5)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    *,
    num_bins: int = 10,
) -> float:
    """Computes standard M-bin Expected Calibration Error (`ECE in [0.0, 1.0]`)."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64).reshape(-1), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=np.float64).reshape(-1)
    if conf.size == 0 or conf.size != corr.size:
        return 0.0
    n = float(conf.size)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    for b_i in range(num_bins):
        lo, hi = edges[b_i], edges[b_i + 1]
        if b_i == num_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(corr[mask]))
            conf_bin = float(np.mean(conf[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 6)


# ==============================================================================
# 4. `ArkonJevSystem1Engine` (`Choice / Score / Noul` + `< 0.2 ms` Gear Shift)
# ==============================================================================
class ArkonJevSystem1Engine:
    """
    Zero-Token System-1 Decision & Difficulty Engine on frozen `RWKV-7` states (`0` decode tokens).
    Supports:
      1. `choice(...)`: Constrained subspace log-prob readout + closed-form Woodbury calibration + `Noul`.
      2. `score(...)`: Expected value `E[s] = sum_{s=0}^{10} s * p(s | h_t, S_t)` + epistemic entropy.
      3. `noul(...)`: Calibrated free-energy / Shannon-entropy abstention gate.
      4. `select_adaptive_think_gear(...)`: `< 0.2 ms` pre-generation gear shift (`Gear 0..3`).
    """

    def __init__(
        self,
        config: Optional[ArkonSystem1ThinkGearConfig] = None,
        *,
        encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
    ) -> None:
        self.config = config or ArkonSystem1ThinkGearConfig()
        self._encode_fn = encode_fn
        self._token_group_cache: Dict[str, Tuple[int, ...]] = {}
        self.choice_woodbury_head: Optional[WoodburyRidgeCalibrationHead] = None
        self.score_woodbury_head: Optional[WoodburyRidgeCalibrationHead] = None
        self.noul_woodbury_head: Optional[WoodburyRidgeCalibrationHead] = None
        self.calibrated_temperature: float = float(self.config.temperature)
        self.score_logit_scale: float = 2.4
        self.choice_logit_scale: float = 2.6
        self.noul_logit_scale: float = 2.4

    def resolve_surface_token_ids(self, label_token_str: str, vocab_size: int = 65536) -> Tuple[int, ...]:
        """
        Maps a candidate surface label (e.g. `'A'`, `'0'`, `'NOUL'`) to its exact leading
        RWKV World token IDs (preferring space-prefixed `' A'` after `'Ответ:'`), cached for `< 0.01 ms`.
        """
        key = f"{vocab_size}:{label_token_str}"
        cached = self._token_group_cache.get(key)
        if cached is not None:
            return cached

        ids: List[int] = []
        s_clean = label_token_str.strip()
        if self._encode_fn is not None and s_clean:
            for variant in (" " + s_clean, s_clean):
                toks = list(self._encode_fn(variant))
                if toks and 0 <= int(toks[0]) < vocab_size and int(toks[0]) not in ids:
                    ids.append(int(toks[0]))
        if not ids:
            b0 = s_clean.encode("utf-8")[0] if s_clean else 0
            ids.append(int(b0) % max(1, vocab_size))
        res = tuple(ids)
        self._token_group_cache[key] = res
        return res

    def fit_closed_form_calibration(
        self,
        *,
        choice_features: Optional[np.ndarray] = None,
        choice_class_names: Optional[Sequence[str]] = None,
        choice_labels: Optional[Sequence[str]] = None,
        choice_raw_sublogits: Optional[np.ndarray] = None,
        choice_true_indices: Optional[Sequence[int]] = None,
        score_features: Optional[np.ndarray] = None,
        score_targets_0_10: Optional[Sequence[float]] = None,
        noul_features: Optional[np.ndarray] = None,
        noul_is_unanswerable: Optional[Sequence[bool]] = None,
    ) -> Dict[str, Any]:
        """
        Fits all System-1 ABTT-centered, prior-balanced Dual Woodbury calibration heads & 1D
        temperature scaling in closed form (`0` AdamW, `0` backprop, `< 15 ms` CPU wall time).
        """
        t0 = time.perf_counter()
        summary: Dict[str, Any] = {"zero_adamw": True, "zero_backprop": True}
        eff_reg = min(float(self.config.woodbury_l2_reg), 0.22)

        if (
            choice_features is not None
            and choice_class_names is not None
            and choice_labels is not None
            and len(choice_labels) > 0
        ):
            c_names = list(choice_class_names)
            n_tot = float(len(choice_labels))
            y_mat = np.zeros((len(choice_labels), len(c_names)), dtype=np.float32)
            for col_i, cname in enumerate(c_names):
                pos_mask = np.asarray([lbl == cname for lbl in choice_labels], dtype=np.bool_)
                n_pos = float(np.sum(pos_mask))
                if 0.0 < n_pos < n_tot:
                    # Inverse-prior zero-sum column balancing: eliminates class-count skew completely!
                    y_mat[pos_mask, col_i] = float((n_tot - n_pos) / n_tot)
                    y_mat[~pos_mask, col_i] = -float(n_pos / n_tot)
            self.choice_woodbury_head = WoodburyRidgeCalibrationHead.fit_closed_form(
                choice_features,
                y_mat,
                class_names=c_names,
                l2_reg=eff_reg,
                abtt_center=True,
                normalize_output_std=True,
            )
            summary["choice_classes_calibrated"] = len(c_names)

        if (
            choice_raw_sublogits is not None
            and choice_true_indices is not None
            and len(choice_true_indices) > 0
        ):
            self.calibrated_temperature = calibrate_temperature_1d(
                choice_raw_sublogits,
                choice_true_indices,
                t_min=0.35,
                t_max=4.0,
            )
            summary["calibrated_temperature"] = self.calibrated_temperature

        if score_features is not None and score_targets_0_10 is not None and len(score_targets_0_10) > 0:
            levels = [str(s) for s in range(11)]
            grid = np.arange(11, dtype=np.float32)[None, :]
            t_col = np.clip(np.asarray(score_targets_0_10, dtype=np.float32)[:, None], 0.0, 10.0)
            y_ord = np.exp(-0.5 * np.square((grid - t_col) / 1.05))
            y_ord = y_ord / np.sum(y_ord, axis=-1, keepdims=True)
            y_ord_centered = y_ord - np.mean(y_ord, axis=0, keepdims=True)
            self.score_woodbury_head = WoodburyRidgeCalibrationHead.fit_closed_form(
                score_features,
                y_ord_centered,
                class_names=levels,
                l2_reg=eff_reg,
                abtt_center=True,
                normalize_output_std=True,
            )
            summary["score_samples_calibrated"] = len(score_targets_0_10)

        if noul_features is not None and noul_is_unanswerable is not None and len(noul_is_unanswerable) > 0:
            pos_m = np.asarray([bool(u) for u in noul_is_unanswerable], dtype=np.bool_)
            n_tot_n = float(len(pos_m))
            n_pos_n = float(np.sum(pos_m))
            y_noul = np.zeros((len(pos_m), 2), dtype=np.float32)
            if 0.0 < n_pos_n < n_tot_n:
                w_pos = float((n_tot_n - n_pos_n) / n_tot_n)
                w_neg = float(n_pos_n / n_tot_n)
                y_noul[pos_m, 0] = -w_pos
                y_noul[pos_m, 1] = w_pos
                y_noul[~pos_m, 0] = w_neg
                y_noul[~pos_m, 1] = -w_neg
            else:
                for r_i, unans in enumerate(pos_m):
                    y_noul[r_i] = np.asarray([-1.0, 1.0] if unans else [1.0, -1.0], dtype=np.float32)
            self.noul_woodbury_head = WoodburyRidgeCalibrationHead.fit_closed_form(
                noul_features,
                y_noul,
                class_names=("ANSWERABLE", NOUL_LABEL),
                l2_reg=eff_reg,
                abtt_center=True,
                normalize_output_std=True,
            )
            summary["noul_samples_calibrated"] = len(noul_is_unanswerable)

        summary["calibration_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return summary

    def choice(
        self,
        h_t: np.ndarray,
        state_summary_or_wkv: np.ndarray,
        logits_t: np.ndarray,
        option_to_token: Mapping[str, str | int | Sequence[int]],
        *,
        allow_noul: bool = True,
        noul_token: str | int | Sequence[int] = "N",
        negative_control_override: Optional[str] = None,
        global_max_logit: Optional[float] = None,
        precomputed_phi: Optional[np.ndarray] = None,
    ) -> JevChoiceResult:
        """
        Executes a `< 0.2 ms` `0`-token `JevChoice` readout over `{c_1, ..., c_K}` (+ `NOUL` abstention).
        """
        t0 = time.perf_counter()
        lg = logits_t if (isinstance(logits_t, np.ndarray) and logits_t.ndim == 1) else np.asarray(logits_t, dtype=np.float32).reshape(-1)
        v_sz = int(lg.shape[0])
        neg_ctrl = negative_control_override or self.config.negative_control_mode

        opt_names = [str(k) for k in option_to_token.keys() if str(k) != NOUL_LABEL]
        if not opt_names:
            raise ValueError("option_to_token must contain at least one non-NOUL option")

        def _extract_tok_logit(spec: str | int | Sequence[int]) -> float:
            if isinstance(spec, (int, np.integer)):
                return float(lg[int(spec) % v_sz])
            if isinstance(spec, str):
                tids = self.resolve_surface_token_ids(spec, vocab_size=v_sz)
            else:
                tids = tuple(int(x) % v_sz for x in spec)
            if len(tids) == 1:
                return float(lg[tids[0]])
            return _logsumexp_1d(lg[list(tids)])

        tok_specs = [option_to_token[nm] for nm in opt_names]
        if neg_ctrl == "shuffled_label_map":
            shift = 1 if len(tok_specs) > 1 else 0
            tok_specs = tok_specs[shift:] + tok_specs[:shift]

        raw_opt_logits = np.asarray([_extract_tok_logit(sp) for sp in tok_specs], dtype=np.float64)
        g_max = float(global_max_logit) if global_max_logit is not None else float(np.max(lg))
        subvocab_energy = _logsumexp_1d(raw_opt_logits) - g_max

        phi: Optional[np.ndarray] = None
        if neg_ctrl not in ("shuffled_label_map", "unconstrained_raw"):
            phi = (
                precomputed_phi
                if precomputed_phi is not None
                else build_jev_joint_feature(
                    h_t,
                    state_summary_or_wkv,
                    abtt_layer_start=self.config.abtt_layer_start,
                    abtt_layer_stop=self.config.abtt_layer_stop,
                    fast_split=self.config.fast_channel_split,
                )
            )

        gamma = float(self.config.woodbury_blend_gamma)
        fused_opt_logits = raw_opt_logits.copy()
        if phi is not None and self.choice_woodbury_head is not None and gamma > 0.0:
            wb_all = self.choice_woodbury_head.predict_scores(phi)
            c_map = self.choice_woodbury_head.class_to_idx
            if any(nm in c_map for nm in opt_names):
                centered_tok = raw_opt_logits - float(np.mean(raw_opt_logits))
                tok_std = max(float(np.std(centered_tok)), 0.5)
                centered_tok = centered_tok / tok_std
                wb_arr = np.asarray([float(wb_all[c_map[nm]]) if nm in c_map else 0.0 for nm in opt_names], dtype=np.float64)
                fused_opt_logits = self.choice_logit_scale * ((1.0 - gamma) * centered_tok + gamma * wb_arr)

        eff_temp = 2.5 if neg_ctrl in ("shuffled_label_map", "unconstrained_raw") else self.calibrated_temperature
        ans_probs = _softmax_1d(fused_opt_logits, temperature=eff_temp)
        k_ans = len(opt_names)
        ent = -float(np.sum(ans_probs * np.log(np.maximum(ans_probs, 1e-15))))
        norm_ent = ent / max(math.log(max(2, k_ans)), 1e-9)

        sorted_ans = np.sort(ans_probs)[::-1]
        top2_margin = float(sorted_ans[0] - (sorted_ans[1] if k_ans > 1 else 0.0))

        if not allow_noul:
            noul_prob = 0.0
        elif neg_ctrl in ("shuffled_label_map", "unconstrained_raw"):
            raw_noul_lg = _extract_tok_logit(option_to_token.get(NOUL_LABEL, noul_token))
            all_raw = np.append(raw_opt_logits, raw_noul_lg)
            noul_prob = float(_softmax_1d(all_raw, temperature=eff_temp)[-1])
        else:
            noul_tok_spec = option_to_token.get(NOUL_LABEL, noul_token)
            raw_noul_lg = _extract_tok_logit(noul_tok_spec)
            tok_noul_adv = raw_noul_lg - _logsumexp_1d(raw_opt_logits)

            ent_excess = (norm_ent - self.config.noul_entropy_threshold) * 4.5
            energy_deficit = max(0.0, self.config.noul_subvocab_energy_floor - subvocab_energy) * 0.65
            if phi is not None and self.noul_woodbury_head is not None:
                sc_n = self.noul_woodbury_head.predict_scores(phi)  # `[ANSWERABLE, NOUL]`, Z-normalized
                wb_noul_diff = float(sc_n[1] - sc_n[0]) * (0.5 * self.noul_logit_scale)
                noul_logit = 1.15 * wb_noul_diff + 0.15 * np.clip(tok_noul_adv, -4.0, 4.0) + 0.25 * ent_excess + energy_deficit - 0.35
            else:
                noul_logit = 0.65 * tok_noul_adv + ent_excess + energy_deficit - 0.35
            noul_prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, noul_logit)))))

        rem_mass = max(0.0, 1.0 - noul_prob)
        joint_opt_probs = ans_probs * rem_mass

        probs_dict: Dict[str, float] = {
            nm: round(float(joint_opt_probs[i]), 6) for i, nm in enumerate(opt_names)
        }
        if allow_noul:
            probs_dict[NOUL_LABEL] = round(float(noul_prob), 6)

        # Renormalize strictly so `sum(probabilities.values()) == 1.0`
        tot_p = sum(probs_dict.values())
        if tot_p > 0.0:
            probs_dict = {k: float(v / tot_p) for k, v in probs_dict.items()}

        ans_no_noul_dict = {nm: float(ans_probs[i]) for i, nm in enumerate(opt_names)}

        is_noul = bool(
            allow_noul
            and (
                noul_prob >= self.config.noul_prob_threshold
                or (
                    self.noul_woodbury_head is None
                    and norm_ent >= self.config.noul_entropy_threshold
                    and top2_margin < self.config.noul_margin_threshold
                )
                or (subvocab_energy < self.config.noul_subvocab_energy_floor)
            )
        )

        if is_noul:
            winner = NOUL_LABEL
            conf = float(probs_dict.get(NOUL_LABEL, noul_prob))
        else:
            best_idx = int(np.argmax(ans_probs))
            winner = opt_names[best_idx]
            conf = float(probs_dict[winner])

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return JevChoiceResult(
            decision=winner,
            probabilities=probs_dict,
            answer_probabilities_no_noul=ans_no_noul_dict,
            confidence=conf,
            top2_margin=top2_margin,
            is_noul=is_noul,
            noul_probability=float(probs_dict.get(NOUL_LABEL, noul_prob)),
            normalized_entropy=norm_ent,
            subvocab_free_energy=subvocab_energy,
            readout_latency_ms=dt_ms,
        )

    def score(
        self,
        h_t: np.ndarray,
        state_summary_or_wkv: np.ndarray,
        logits_t: np.ndarray,
        *,
        digit_token_map: Optional[Mapping[int, int | Sequence[int]]] = None,
        precomputed_phi: Optional[np.ndarray] = None,
    ) -> JevScoreResult:
        """
        Computes `< 0.2 ms` `0`-token ordinal expectation `E[s] = sum_{s=0}^{10} s * p(s | h_t, S_t)`
        plus epistemic Shannon entropy and recommended 4-speed `ThinkGear`.
        """
        t0 = time.perf_counter()
        lg = logits_t if (isinstance(logits_t, np.ndarray) and logits_t.ndim == 1) else np.asarray(logits_t, dtype=np.float32).reshape(-1)
        v_sz = int(lg.shape[0])

        raw_11 = np.zeros((11,), dtype=np.float64)
        for s in range(11):
            if digit_token_map is not None and s in digit_token_map:
                sp = digit_token_map[s]
                tids = (int(sp) % v_sz,) if isinstance(sp, (int, np.integer)) else tuple(int(x) % v_sz for x in sp)
            else:
                lbl = str(s) if s < 10 else "9"
                tids = self.resolve_surface_token_ids(lbl, vocab_size=v_sz)
            raw_11[s] = float(lg[tids[0]]) if len(tids) == 1 else _logsumexp_1d(lg[list(tids)])
        if digit_token_map is None:
            raw_11[10] -= 0.35

        phi = (
            precomputed_phi
            if precomputed_phi is not None
            else build_jev_joint_feature(
                h_t,
                state_summary_or_wkv,
                abtt_layer_start=self.config.abtt_layer_start,
                abtt_layer_stop=self.config.abtt_layer_stop,
                fast_split=self.config.fast_channel_split,
            )
        )

        gamma = float(self.config.woodbury_blend_gamma)
        centered_11 = raw_11 - float(np.mean(raw_11))
        fused_11 = centered_11
        if self.score_woodbury_head is not None and gamma > 0.0:
            tok_std = max(float(np.std(centered_11)), 0.5)
            wb_11 = self.score_woodbury_head.predict_scores(phi).astype(np.float64)
            fused_11 = self.score_logit_scale * ((1.0 - gamma) * (centered_11 / tok_std) + gamma * wb_11)

        probs_11 = _softmax_1d(fused_11, temperature=self.calibrated_temperature)
        levels = np.arange(11, dtype=np.float64)
        exp_s = float(np.sum(levels * probs_11))
        var_s = float(np.sum(np.square(levels - exp_s) * probs_11))
        std_s = math.sqrt(max(0.0, var_s))

        ent = -float(np.sum(probs_11 * np.log(np.maximum(probs_11, 1e-15))))
        norm_ent = ent / math.log(11.0)

        noul_p = 0.0
        if self.noul_woodbury_head is not None:
            sc_n = self.noul_woodbury_head.predict_scores(phi)
            noul_p = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(sc_n[1] - sc_n[0]) * 2.5)))))
        else:
            noul_p = max(0.0, (norm_ent - 0.85) / 0.15) * 0.5
        is_noul = bool(noul_p >= self.config.noul_prob_threshold or norm_ent >= 0.985)

        t1, t2, t3 = self.config.gear_thresholds
        if exp_s < t1:
            gear = ThinkGear.GEAR_0_BYPASS
        elif exp_s < t2:
            gear = ThinkGear.GEAR_1_THINK_A_BIT
        elif exp_s < t3:
            gear = ThinkGear.GEAR_2_THINK
        else:
            gear = ThinkGear.GEAR_3_THINK_A_LOT

        if self.config.negative_control_mode == "inverted_gear":
            gear = ThinkGear(3 - int(gear))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return JevScoreResult(
            expected_score=exp_s,
            std_score=std_s,
            probabilities={int(s): float(probs_11[s]) for s in range(11)},
            epistemic_entropy=ent,
            normalized_entropy=norm_ent,
            is_noul=is_noul,
            noul_probability=noul_p,
            recommended_gear=gear,
            readout_latency_ms=dt_ms,
        )

    def noul(
        self,
        h_t: np.ndarray,
        state_summary_or_wkv: np.ndarray,
        logits_t: np.ndarray,
        candidate_options: Optional[Mapping[str, str | int | Sequence[int]]] = None,
    ) -> JevNoulResult:
        """Dedicated `0`-token epistemic solvability / `NOUL` abstention check."""
        t0 = time.perf_counter()
        opts = candidate_options or {"A": "A", "B": "B", "C": "C", "D": "D"}
        ch = self.choice(h_t, state_summary_or_wkv, logits_t, opts, allow_noul=True)
        margin = ch.subvocab_free_energy - self.config.noul_subvocab_energy_floor
        reason = "missing_or_contradictory_evidence" if ch.is_noul else "sufficient_evidence"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return JevNoulResult(
            is_noul=ch.is_noul,
            noul_probability=ch.noul_probability,
            answerable_probability=max(0.0, 1.0 - ch.noul_probability),
            normalized_entropy=ch.normalized_entropy,
            free_energy_margin=margin,
            reason=reason,
            readout_latency_ms=dt_ms,
        )

    def select_adaptive_think_gear(
        self,
        prompt_or_user: str,
        h_t: np.ndarray,
        state_summary_or_wkv: np.ndarray,
        logits_t: np.ndarray,
    ) -> Tuple[ThinkGear, JevScoreResult, str]:
        """
        End-to-end `< 0.2 ms` System-1 pre-generation gearbox:
          • If `config.mode == "off"`, returns `(GEAR_0_BYPASS, score_res, untouched_prompt)`.
          • Otherwise estimates difficulty/trap expectation `E[s]` in `0` decode steps and formats
            the exact `RWKV7-G1x-templates.txt` prompt for the chosen gear!
        """
        sc = self.score(h_t, state_summary_or_wkv, logits_t)
        if self.config.mode == "off":
            return ThinkGear.GEAR_0_BYPASS, sc, prompt_or_user
        formatted = format_g1x_think_gear_prompt(
            prompt_or_user,
            sc.recommended_gear,
            apply_clean_txt=self.config.apply_g1x_clean_txt,
            structured_step1_seed=self.config.structured_think_step1_seed,
            mode=self.config.mode,
        )
        return sc.recommended_gear, sc, formatted


# ==============================================================================
# 5. `StateLoopTraceGuard` (`||S_t - S_{t-k}||_F` Attractor Detector & Breaker)
# ==============================================================================
def _clone_state_dict_np(st: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32).copy() for k, v in st.items()}


def _detect_repetitive_text_cycle(text: str) -> bool:
    """
    Detects periodic comment / edit / `<think>` repetition cycles (such as Stand `10.6` `Arm_A3`
    `// [АУДИТ ...]` loops or `godel-rwkv` `LOOP / EDIT_REVERT` traces) while ignoring valid
    distinct DSL code lines.
    """
    if not text or len(text) < 48:
        return False
    norm_lines = [
        re.sub(r"\d+", "#", ln.strip().lower())
        for ln in text.replace("\r\n", "\n").splitlines()
        if len(ln.strip()) >= 14
    ]
    if len(norm_lines) >= 3:
        tail = norm_lines[-6:]
        # Period-1 line repetition (`A, A` or `A, A, A`)
        if len(tail) >= 2 and tail[-1] == tail[-2]:
            return True
        # Period-2 `EDIT_REVERT` ping-pong (`A, B, A, B`)
        if len(tail) >= 4 and tail[-1] == tail[-3] and tail[-2] == tail[-4]:
            return True
        # Repeated audit/think prefix signature (`>= 3` lines sharing same 22-char normalized stem)
        stems = [ln[:22] for ln in tail if not ln.startswith(("funcdef ", "возврат ", "конец", "если ", "для "))]
        if len(stems) >= 3 and len(set(stems[-3:])) == 1:
            return True

    # Phrase-level character window cycle on un-lined continuous stream (`tail[-L:] == tail[-2L:-L]`)
    compact = re.sub(r"[ \t]+", " ", text[-320:])
    for period in range(20, min(110, len(compact) // 2 + 1)):
        if compact[-period:] == compact[-2 * period : -period]:
            return True
    return False


class StateLoopTraceGuard:
    """
    Trajectory Attractor Detector & Orthogonal Breaker for recurrent `WKV-7` decoding:
      • Monitors normalized Frobenius recurrence across `ABTT L12..26` over lags `{W, 2W, 3W}`:
          `rho_t = min_{k in {W, 2W, 3W}} ||S_t - S_{t-k}||_F / (||S_t||_F + eps)`
        across both full `[0:64]` and fast dynamic `[0:48]` channels.
      • On periodic state cycle detection (`rho_t < tau_loop`), executes:
          1) `O(1)` snapshot rollback to pre-loop checkpoint `t - k*` (rewinding wasted loop tokens),
          2) Per-`(layer, head)` orthogonal anti-attractor projection `Pi_{perp Delta S_loop}`,
          3) Deterministic `Think-Gear` code transition (`</think>\\nFuncDef ` or `\\nFuncDef `).
    """

    def __init__(
        self,
        config: Optional[ArkonSystem1ThinkGearConfig] = None,
        *,
        max_checkpoints: int = 4,
    ) -> None:
        self.config = config or ArkonSystem1ThinkGearConfig()
        self.max_checkpoints = max(3, int(max_checkpoints))
        self.checkpoints: List[StateCheckpoint] = []
        self.escape_count: int = 0
        self.total_rewound_tokens: int = 0

    def reset(self) -> None:
        self.checkpoints.clear()
        self.escape_count = 0
        self.total_rewound_tokens = 0

    def compute_recurrence_rho(
        self,
        current_wkv: np.ndarray,
        past_wkv: np.ndarray,
        *,
        eps: float = 1e-6,
    ) -> Tuple[float, float, float]:
        """
        Returns `(rho_effective, rho_full, rho_fast)` on `ABTT` decision layers `L12..26`.
        """
        cur = np.asarray(current_wkv, dtype=np.float32)
        prv = np.asarray(past_wkv, dtype=np.float32)
        s0, s1 = _resolve_abtt_bounds(cur.shape[0], self.config.abtt_layer_start, self.config.abtt_layer_stop)

        c_mid = cur[s0:s1]
        p_mid = prv[s0:s1]
        diff_full = c_mid - p_mid
        rho_full = float(np.linalg.norm(diff_full) / (float(np.linalg.norm(c_mid)) + eps))

        d_k = c_mid.shape[-1]
        sp = min(max(1, self.config.fast_channel_split), max(1, d_k - 1)) if d_k > 1 else d_k
        c_fast = c_mid[..., :sp]
        p_fast = p_mid[..., :sp]
        rho_fast = float(np.linalg.norm(c_fast - p_fast) / (float(np.linalg.norm(c_fast)) + eps))

        return min(rho_full, rho_fast), rho_full, rho_fast

    def apply_orthogonal_anti_attractor_projection(
        self,
        rollback_state: Mapping[str, np.ndarray],
        loop_end_state: Mapping[str, np.ndarray],
        *,
        alpha: Optional[float] = None,
        wrong_sign_amplify: bool = False,
        amp_beta: float = 0.85,
        eps: float = 1e-8,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """
        Projects out the periodic attractor direction `U_{l,h}` per `(layer, head)` in `ABTT L12..26`:
            `S_out[l,h] = S_base[l,h] - alpha * (<S_base[l,h], U_{l,h}>_F / ||U_{l,h}||_F^2) * U_{l,h}`
        Returns `(projected_state_dict, max_post_projection_abs_cosine_dot)`.
        """
        eff_alpha = float(self.config.loop_orth_alpha if alpha is None else alpha)
        base_s = _clone_state_dict_np(rollback_state)
        end_s = _clone_state_dict_np(loop_end_state)

        w_base = base_s["wkv"]
        w_end = end_s["wkv"]
        squeeze_b = False
        if w_base.ndim == 4:
            w_base = w_base[:, None, :, :, :]
            w_end = w_end[:, None, :, :, :]
            squeeze_b = True

        s0, s1 = _resolve_abtt_bounds(w_base.shape[0], self.config.abtt_layer_start, self.config.abtt_layer_stop)
        b_mid = w_base[s0:s1].astype(np.float64)  # `[L_mid, B, H, D, D]`
        e_mid = w_end[s0:s1].astype(np.float64)
        delta = e_mid - b_mid

        # Confine anti-attractor projection to fast dynamic scratchpad channels `[0:fast_split]`
        # so slow anchor channels `[fast_split:64]` (holding prompt `GIVEN_FACT` specs) stay 100% intact!
        d_k = b_mid.shape[-1]
        sp = min(max(1, self.config.fast_channel_split), max(1, d_k - 1)) if d_k > 1 else d_k
        delta_fast = np.zeros_like(delta)
        delta_fast[..., :sp] = delta[..., :sp]

        # If exact fixed point `delta_fast == 0`, target only column-0 scratchpad harmonic so memory is preserved
        d_norm_sq = np.sum(delta_fast * delta_fast, axis=(-2, -1), keepdims=True)
        exact_fp_mask = d_norm_sq < 1e-12
        fp_fallback = np.zeros_like(e_mid)
        fp_fallback[..., :1] = e_mid[..., :1]
        u_dir = np.where(exact_fp_mask, fp_fallback, delta_fast)
        u_norm = np.sqrt(np.sum(u_dir * u_dir, axis=(-2, -1), keepdims=True))
        valid_u = u_norm > eps
        u_hat = np.where(valid_u, u_dir / np.maximum(u_norm, eps), 0.0)

        if wrong_sign_amplify:
            # Negative control: stays in `e_mid` and amplifies component along `+u_hat`
            proj_coeff = np.sum(e_mid * u_hat, axis=(-2, -1), keepdims=True)
            sign_c = np.where(proj_coeff >= 0.0, 1.0, -1.0)
            out_mid = e_mid + float(amp_beta) * (np.abs(proj_coeff) + 0.25 * u_norm) * sign_c * u_hat
            target_state = end_s
            w_target = w_end
        else:
            proj_coeff = np.sum(b_mid * u_hat, axis=(-2, -1), keepdims=True)
            out_mid = b_mid - eff_alpha * proj_coeff * u_hat
            target_state = base_s
            w_target = w_base

        residual_dots = np.abs(np.sum(out_mid * u_hat, axis=(-2, -1)))
        max_post_dot = float(np.max(residual_dots)) if residual_dots.size > 0 else 0.0

        w_target[s0:s1] = out_mid.astype(np.float32)
        target_state["wkv"] = w_target[:, 0] if squeeze_b else w_target
        return target_state, max_post_dot

    def build_escape_gear_transition(self, clean_prefix_text: str, entry_point: str = "") -> str:
        """
        Determines the exact `Think-Gear -> Code` transition sequence needed to exit a `<think>`
        or pre-function `// ...` comment loop directly into executable Core DSL code.
        """
        has_open_think = ("<think" in clean_prefix_text) and ("</think>" not in clean_prefix_text)
        already_in_fn = bool(re.search(r"(?i)\bФункция\s+[А-Яа-яA-Za-z0-9_]+\s*\(", clean_prefix_text))

        fn_stub = f"FuncDef {entry_point}(" if entry_point else "FuncDef "
        if has_open_think:
            return f"\n</think>\n{fn_stub}" if not already_in_fn else "\n</think>\n"
        if not already_in_fn:
            sep = "" if (not clean_prefix_text or clean_prefix_text.endswith("\n")) else "\n"
            return f"{sep}{fn_stub}"
        return "\n    Возврат "

    def observe_and_guard(
        self,
        step_tokens: int,
        current_state: Mapping[str, np.ndarray],
        generated_text: str,
        *,
        entry_point: str = "",
        prompt_had_open_think: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], str, Optional[str], LoopGuardStepVerdict]:
        """
        Checks recurrent trajectory at token `step_tokens`:
          • Returns `(next_state_np, updated_generated_text, optional_transition_to_ingest, verdict)`.
          • When `config.mode == "off"`, performs zero mutation (`triggered=False`).
        """
        if self.config.mode == "off":
            verdict_off = LoopGuardStepVerdict(
                triggered=False,
                rho_t=1.0,
                rho_full_t=1.0,
                rho_fast_t=1.0,
                text_cycle_detected=False,
                matched_lag_tokens=0,
                rollback_to_step=step_tokens,
                wasted_tokens_rewound=0,
                post_proj_max_abs_dot=0.0,
                transition_injected="",
            )
            return dict(current_state), generated_text, None, verdict_off  # type: ignore[arg-type]

        cur_wkv = np.asarray(current_state["wkv"], dtype=np.float32)
        text_cycle = _detect_repetitive_text_cycle(generated_text)

        best_rho = 1e9
        best_full = 1e9
        best_fast = 1e9
        best_ckpt: Optional[StateCheckpoint] = None

        w = max(1, int(self.config.loop_window_w))
        allowed_lags = (w, 2 * w, 3 * w)

        for ck in reversed(self.checkpoints[-3:]):
            lag = step_tokens - ck.step_tokens
            if lag <= 0:
                continue
            # Match `{W, 2W, 3W}` (allowing slight chunk tolerance)
            if any(abs(lag - al) <= max(2, w // 4) for al in allowed_lags) or len(self.checkpoints) <= 3:
                rho_eff, rho_f, rho_fa = self.compute_recurrence_rho(cur_wkv, ck.state_np["wkv"])
                if rho_eff < best_rho:
                    best_rho, best_full, best_fast, best_ckpt = rho_eff, rho_f, rho_fa, ck

        already_in_fn = bool(re.search(r"(?i)\bФункция\s+[А-Яа-яA-Za-z0-9_]+\s*\(", generated_text or ""))
        pure_state_cycle = (
            best_ckpt is not None
            and best_rho < (0.035 if already_in_fn else self.config.loop_rho_threshold)
        )
        assisted_cycle = (
            best_ckpt is not None
            and text_cycle
            and best_rho < self.config.loop_assisted_rho_threshold
        )

        # Do not fire if `EndFunc` was already reached cleanly!
        already_finished = "EndFunc" in (generated_text or "")

        if not already_finished and best_ckpt is not None and (pure_state_cycle or assisted_cycle):
            wrong_sign = self.config.negative_control_mode == "wrong_sign_loop_amp"
            proj_state, max_dot = self.apply_orthogonal_anti_attractor_projection(
                best_ckpt.state_np,
                current_state,
                wrong_sign_amplify=wrong_sign,
            )
            if wrong_sign:
                # Negative control keeps looped text & amplified attractor state without gear escape
                verdict_amp = LoopGuardStepVerdict(
                    triggered=True,
                    rho_t=round(best_rho, 6),
                    rho_full_t=round(best_full, 6),
                    rho_fast_t=round(best_fast, 6),
                    text_cycle_detected=text_cycle,
                    matched_lag_tokens=step_tokens - best_ckpt.step_tokens,
                    rollback_to_step=step_tokens,
                    wasted_tokens_rewound=0,
                    post_proj_max_abs_dot=round(max_dot, 8),
                    transition_injected="",
                )
                return proj_state, generated_text, None, verdict_amp

            rewound_toks = max(0, step_tokens - best_ckpt.step_tokens)
            clean_text = generated_text[: best_ckpt.text_char_len]
            virtual_ctx = ("<think>\n" + clean_text) if prompt_had_open_think else clean_text
            transition = self.build_escape_gear_transition(virtual_ctx, entry_point=entry_point)

            self.escape_count += 1
            self.total_rewound_tokens += rewound_toks
            # Keep checkpoints strictly up to `best_ckpt` so post-escape trajectory starts fresh
            self.checkpoints = [c for c in self.checkpoints if c.step_tokens <= best_ckpt.step_tokens]

            verdict_hit = LoopGuardStepVerdict(
                triggered=True,
                rho_t=round(best_rho, 6),
                rho_full_t=round(best_full, 6),
                rho_fast_t=round(best_fast, 6),
                text_cycle_detected=text_cycle,
                matched_lag_tokens=rewound_toks,
                rollback_to_step=best_ckpt.step_tokens,
                wasted_tokens_rewound=rewound_toks,
                post_proj_max_abs_dot=round(max_dot, 8),
                transition_injected=transition,
            )
            return proj_state, clean_text + transition, transition, verdict_hit

        # Record new ring-buffer checkpoint
        s0, s1 = _resolve_abtt_bounds(cur_wkv.shape[0], self.config.abtt_layer_start, self.config.abtt_layer_stop)
        fro = float(np.linalg.norm(cur_wkv[s0:s1]))
        lines = [ln.strip() for ln in (generated_text or "").splitlines() if ln.strip()]
        tail_sig = lines[-1][:32] if lines else ""
        self.checkpoints.append(
            StateCheckpoint(
                step_tokens=step_tokens,
                text_char_len=len(generated_text),
                state_np=_clone_state_dict_np(current_state),
                abtt_fro_norm=fro,
                tail_line_signature=tail_sig,
            )
        )
        if len(self.checkpoints) > self.max_checkpoints:
            self.checkpoints.pop(0)

        verdict_ok = LoopGuardStepVerdict(
            triggered=False,
            rho_t=round(best_rho if best_ckpt is not None else 1.0, 6),
            rho_full_t=round(best_full if best_ckpt is not None else 1.0, 6),
            rho_fast_t=round(best_fast if best_ckpt is not None else 1.0, 6),
            text_cycle_detected=text_cycle,
            matched_lag_tokens=0,
            rollback_to_step=step_tokens,
            wasted_tokens_rewound=0,
            post_proj_max_abs_dot=0.0,
            transition_injected="",
        )
        return dict(current_state), generated_text, None, verdict_ok  # type: ignore[arg-type]
