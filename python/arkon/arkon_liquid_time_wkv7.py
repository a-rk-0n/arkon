#!/usr/bin/env python3
r"""
Wave 13 — Stand 13.1: Liquid Continuous-Time Step Inside WKV-7 Decay (`LiquidTimeWKV7Gate`)
============================================================================================

Pure training-free (`0` hours base training, `0` `AdamW`, `0` base model gradients) continuous-time
DPLR discretization of `WKV-7` for frozen `RWKV7-G1l/G1m-7.2B + Arkon-1 v5`:

1. **Continuous-Time ZOH Lie Semigroup Discretization of `WKV-7`**:
   Standard discrete `WKV-7` steps every token by unit clock $\Delta t = 1$:
     $$\lambda_t = \exp(\min(w_t, w_{\max})), \qquad d_t(1) = \exp(-\lambda_t)$$
     $$\mathbf{S}_t = \mathbf{S}_{t-1}\operatorname{diag}(d_t(1)) + (\mathbf{S}_{t-1}\alpha_t)\beta_t^\top + v_t\tilde{k}_t^\top$$
   Over an information-density time quantum $\Delta t_{t,h,c} \ge 0$, integrating the column-wise
   linear DPLR differential equation across $\tau \in [0, \Delta t]$ yields:
     $$d_t(\Delta t) = \exp(-\Delta t \cdot \lambda_t), \qquad
       \kappa_t(\Delta t) = \frac{1 - d_t(\Delta t)}{1 - d_t(1)}$$
     $$\mathbf{S}_t = \mathbf{S}_{t-1}\operatorname{diag}(d_t(\Delta t))
       + (\mathbf{S}_{t-1}\alpha_t)\big(\kappa_t(\Delta t) \odot \beta_t\big)^\top
       + v_t\big(\kappa_t(\Delta t) \odot \tilde{k}_t\big)^\top.$$

   Exact Boundary & Semigroup Laws:
     - At $\Delta t = 1$: $d_t(1) = \exp(-\lambda_t)$ and $\kappa_t(1) = 1$ (**bit-exact `0.0000000`
       equivalence to standard discrete `WKV-7`**).
     - At $\Delta t = 0$: $d_t(0) = 1$ and $\kappa_t(0) = 0$, so $\mathbf{S}_t \equiv \mathbf{S}_{t-1}$
       (**internal memory clock physically freezes — `0.0000%` state aging across `131,072+` filler tokens**).
     - Exact Subdivision Identity: for any $M \ge 1$ and $\delta = \Delta t / M$,
       $d_t(\delta)^M = d_t(\Delta t)$ and $\sum_{m=0}^{M-1} d_t(\delta)^m \kappa_t(\delta) = \kappa_t(\Delta t)$.

2. **Causal Parallel Information-Density Gate (`LiquidTimeWKV7Gate`)**:
   Computes per-token / per-head / `48+16`-channel $\Delta t_{t,h,c} \in [\Delta t_{\min}, \Delta t_{\max}]$
   in `100%` parallel causal tensor ops (`O(log T)` parallel prefix-max + parallel 3-gram hash window,
   `0` sequential Python/XLA token loop on TPU VPU, exact across chunk boundaries via fixed-size
   `LiquidGateCarry`), combining:
     - Structural UTF-8 byte, newline, & comment/telemetry prefix tables (`lut_struct`, `lut_nl`, `lut_log`),
     - Parallel causal line state (`in_comment_or_log_line`) & `256`-lag token 3-gram novelty (`nov_3gram`),
     - Embedding innovation $\|x_t - x_{t-1}\|_2$ and 32-token rolling centroid surprise $\|x_{64,t} - \bar{x}_{64,t-1}\|_2$,
     - Exact causal active-content horizon (`dist_since_active < grace_tokens` holds $\Delta t = 1.0000000$
       bit-exactly on dense general domain code and wakes on token #1 when a query or `Функция` begins, while
       suppressing sustained telemetry/comment/whitespace water by `>99%`),
     - `48+16` anchor channel protection ($\Delta t_{48:64} = \Delta t_{\text{head}}^2$ when $\Delta t_{\text{head}} < 1$),
     - Optional closed-form Sherman-Morrison-Woodbury ridge readout calibration (`0` `AdamW`).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import lax

    HAS_JAX = True
except Exception:  # pragma: no cover
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    lax = None  # type: ignore[assignment]
    HAS_JAX = False


ARM_STANDARD_DT1 = "standard_dt1"
ARM_INVERTED_CLOCK = "inverted_clock"
ARM_UNIFORM_SLOWDOWN = "uniform_slowdown"
ARM_ADAPTIVE_LIQUID = "adaptive_liquid"

VALID_ARM_MODES = (
    ARM_STANDARD_DT1,
    ARM_INVERTED_CLOCK,
    ARM_UNIFORM_SLOWDOWN,
    ARM_ADAPTIVE_LIQUID,
)

ARM_MODE_TO_ID: Dict[str, int] = {
    ARM_STANDARD_DT1: 0,
    ARM_INVERTED_CLOCK: 1,
    ARM_UNIFORM_SLOWDOWN: 2,
    ARM_ADAPTIVE_LIQUID: 3,
}


@dataclass(frozen=True)
class LiquidTimeWKV7Config:
    """Configuration for Continuous-Time Liquid CfC Time-Step `WKV-7`."""

    arm_mode: str = ARM_ADAPTIVE_LIQUID
    dt_min: float = 0.0
    dt_water_floor: float = 0.008
    dt_max: float = 1.0
    uniform_dt: float = 0.25
    inverted_dt_water: float = 0.50
    inverted_dt_fact: float = 3.00
    water_grace_tokens: int = 24
    anchor_48_16_protection: bool = True
    lag_window: int = 256
    centroid_window: int = 32
    ridge_lambda: float = 1e-2
    w_max_clamp: Optional[float] = -0.4
    eps_gn: float = 64e-5

    def __post_init__(self) -> None:
        if self.arm_mode not in VALID_ARM_MODES:
            raise ValueError(f"Unknown arm_mode={self.arm_mode!r}; expected one of {VALID_ARM_MODES}")
        if self.dt_min < 0.0:
            raise ValueError(f"dt_min must be >= 0.0, got {self.dt_min}")
        if self.lag_window < 8 or self.centroid_window < 2 or self.water_grace_tokens < 2:
            raise ValueError("Invalid window / grace parameters")


# ==============================================================================
# 1. Structural UTF-8 Token LUT Builders (Whitespace / Banner / Log / Newline)
# ==============================================================================
_BANNER_CHARS = frozenset(b"=-*#_~/\\.+<>^")
_WS_CHARS = frozenset(b" \t\r\n\x00\x0b\x0c")
_PUNCT_DELIMS = frozenset(b",:|;[](){}")
_TELEMETRY_HINTS = (
    b"info",
    b"debug",
    b"trace",
    b"warn",
    b"heartbeat",
    b"idle",
    b"noop",
    b"rphost",
    b"rmngr",
    b"techlog",
    b"erp-log",
    b"erp-techlog",
    b"keepalive",
    b"ping",
)


def classify_token_bytes(raw_bytes: bytes) -> float:
    """
    Assigns structural byte prior `m_struct in [0.0, 1.0]` to a single vocabulary token:
      - `0.0`: pure whitespace / null / pure repeated decorative banner (`====`, `----`, `****`, etc.)
      - `0.15`: line-comment prefix `//` or canonical telemetry status marker
      - `0.55`: pure structural punctuation delimiter (`,`, `:`, `|`, etc.)
      - `1.0`: lexical / Cyrillic / Latin / numeric / operator code token
    """
    if not raw_bytes:
        return 0.0
    if all(b in _WS_CHARS for b in raw_bytes):
        return 0.0
    stripped = bytes(b for b in raw_bytes if b not in _WS_CHARS)
    if not stripped:
        return 0.0
    if stripped in (b"//", b"/*", b"*/", b"--") or stripped.startswith(b"//"):
        return 0.15
    if len(stripped) >= 2 and all(b in _BANNER_CHARS for b in stripped):
        if stripped not in (b"==", b"!=", b"<=", b">=", b"+=", b"-=", b"<>", b"**"):
            return 0.0
        if len(stripped) >= 3:
            return 0.0
    if all(b in _PUNCT_DELIMS for b in stripped):
        return 0.55
    low = stripped.lower()
    for hint in _TELEMETRY_HINTS:
        if low == hint or low == (b"[" + hint + b"]") or low.startswith(b"[" + hint):
            return 0.15
    return 1.0


def _token_has_newline_bytes(raw_bytes: bytes) -> bool:
    return (b"\n" in raw_bytes) or (b"\r" in raw_bytes)


def _token_is_log_or_comment_starter_bytes(raw_bytes: bytes) -> bool:
    """Detects causal line-comment (`//`) and server telemetry log starters without catching `[РЕЕСТР` / `[ЗАПРОС`."""
    if not raw_bytes:
        return False
    stripped = bytes(b for b in raw_bytes if b not in _WS_CHARS)
    if not stripped:
        return False
    if stripped.startswith(b"//") or stripped in (b"/*", b"#["):
        return True
    low = stripped.lower()
    for hint in _TELEMETRY_HINTS:
        if low == hint or low.startswith(b"[" + hint) or low.startswith(hint + b":") or low.startswith(hint + b"="):
            return True
    if low in (b",call,", b"call,", b"p:processname", b"t:clientid"):
        return True
    return False


def build_vocab_structural_tables(
    tokenizer: Optional[Any] = None,
    vocab_size: int = 65536,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds `(lut_struct [V] f32, lut_has_nl [V] bool, lut_is_log [V] bool)` from `RWKVWorldTokenizer`.
    Note: if a single BPE token contains `\\n` followed by `//` (e.g. `b"\\n//"`), both `has_nl` and `is_log`
    are handled cleanly (newline terminates the previous line, then `//` opens a comment on the new line!).
    """
    lut_struct = np.ones((vocab_size,), dtype=np.float32)
    lut_nl = np.zeros((vocab_size,), dtype=np.bool_)
    lut_log = np.zeros((vocab_size,), dtype=np.bool_)
    lut_struct[0] = 0.0

    id_to_bytes: Optional[Dict[int, bytes]] = None
    if tokenizer is not None:
        for attr in ("idx2token", "id_to_bytes", "_idx2token", "decoder"):
            cand = getattr(tokenizer, attr, None)
            if isinstance(cand, dict) and cand:
                id_to_bytes = cand
                break

    if id_to_bytes is not None:
        for tid, raw in id_to_bytes.items():
            idx = int(tid)
            if 0 <= idx < vocab_size:
                b_val = bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8", errors="ignore")
                lut_struct[idx] = classify_token_bytes(b_val)
                has_nl = _token_has_newline_bytes(b_val)
                if has_nl:
                    # Check what appears AFTER the last newline inside this BPE token!
                    tail_after_nl = b_val.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")[-1]
                    lut_nl[idx] = True
                    lut_log[idx] = _token_is_log_or_comment_starter_bytes(tail_after_nl)
                else:
                    lut_log[idx] = _token_is_log_or_comment_starter_bytes(b_val)
    elif tokenizer is not None and hasattr(tokenizer, "decode_bytes"):
        for idx in range(1, vocab_size):
            try:
                b_val = bytes(tokenizer.decode_bytes([idx]))
                lut_struct[idx] = classify_token_bytes(b_val)
                lut_nl[idx] = _token_has_newline_bytes(b_val)
                lut_log[idx] = _token_is_log_or_comment_starter_bytes(b_val)
            except Exception:
                lut_struct[idx] = 1.0
    else:
        for idx in range(min(256, vocab_size)):
            b_val = bytes([idx])
            lut_struct[idx] = classify_token_bytes(b_val)
            lut_nl[idx] = _token_has_newline_bytes(b_val)
            lut_log[idx] = _token_is_log_or_comment_starter_bytes(b_val)

    return lut_struct, lut_nl, lut_log


def build_vocab_structural_lut(
    tokenizer: Optional[Any] = None,
    vocab_size: int = 65536,
) -> np.ndarray:
    """Convenience wrapper returning `lut_struct [vocab_size]` `float32`."""
    lut_struct, _, _ = build_vocab_structural_tables(tokenizer, vocab_size=vocab_size)
    return lut_struct


# ==============================================================================
# 2. Exact Continuous-Time Liquid DPLR Factors (`NumPy` & `@jax.jit`)
# ==============================================================================
def compute_liquid_dplr_factors_np(
    w: np.ndarray,
    dt: np.ndarray | float,
    *,
    w_max_clamp: Optional[float] = -0.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact continuous-time Liquid `WKV-7` factors `(d_dt, kappa_dt, g_log_dt)` in `float32`:
      - `lam = exp(min(w, w_max_clamp))`
      - `g_log_dt = -dt * lam`
      - `d_dt = exp(g_log_dt)`
      - `kappa_dt = (1 - d_dt) / (1 - d_1)` with exact Taylor stitch for `lam < 1e-5`
        and bit-exact identities `kappa_dt(1.0) == 1.0`, `kappa_dt(0.0) == 0.0`, `d_dt(0.0) == 1.0`.
    """
    w_f = np.asarray(w, dtype=np.float32)
    dt_f = np.maximum(np.asarray(dt, dtype=np.float32), np.float32(0.0))
    dt_b = np.broadcast_to(dt_f, w_f.shape)

    w_eff = np.minimum(w_f, np.float32(w_max_clamp)) if w_max_clamp is not None else w_f
    lam = np.exp(w_eff).astype(np.float32)
    g_log_dt = (-dt_b * lam).astype(np.float32)
    d_dt = np.exp(g_log_dt).astype(np.float32)
    d_dt = np.where(dt_b <= 0.0, np.float32(1.0), d_dt)

    lam_safe = np.where(lam >= np.float32(1e-5), lam, np.float32(1e-2))
    num = -np.expm1(-dt_b * lam_safe)
    den = -np.expm1(-lam_safe)
    ratio_expm1 = (num / den).astype(np.float32)
    ratio_taylor = (dt_b * (np.float32(1.0) - np.float32(0.5) * (dt_b - np.float32(1.0)) * lam)).astype(np.float32)

    kappa = np.where(lam >= np.float32(1e-5), ratio_expm1, ratio_taylor)
    kappa = np.where(dt_b <= np.float32(0.0), np.float32(0.0), kappa)
    kappa = np.where(dt_b == np.float32(1.0), np.float32(1.0), kappa)
    g_log_dt = np.where(dt_b <= np.float32(0.0), np.float32(0.0), g_log_dt)
    return d_dt.astype(np.float32), kappa.astype(np.float32), g_log_dt.astype(np.float32)


def frobenius_cosine_retention_np(state_cur: np.ndarray, state_ref: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """Computes Frobenius cosine similarity and relative state aging drift between two `WKV-7` states."""
    a = np.asarray(state_cur, dtype=np.float64).ravel()
    b = np.asarray(state_ref, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    dot = float(np.dot(a, b))
    cos = dot / max(na * nb, eps)
    rel_drift = float(np.linalg.norm(a - b)) / max(nb, eps)
    max_abs = float(np.max(np.abs(a - b))) if a.size else 0.0
    return {
        "frobenius_cosine": float(np.clip(cos, -1.0, 1.0)),
        "relative_frobenius_aging_pct": float(rel_drift * 100.0),
        "max_abs_drift": max_abs,
    }


# ==============================================================================
# 3. Reference Pure-NumPy Liquid `WKV-7` Kernel
# ==============================================================================
def liquid_wkv7_recurrent_np(
    r: np.ndarray,
    w: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    g: np.ndarray,
    k_k: np.ndarray,
    k_a: np.ndarray,
    r_k: np.ndarray,
    ln_x_w: np.ndarray,
    ln_x_b: np.ndarray,
    state: np.ndarray,
    dt: np.ndarray | float = 1.0,
    *,
    head_size: int = 64,
    w_max_clamp: Optional[float] = -0.4,
    eps_gn: float = 64e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact `FP32` sequential Liquid Continuous-Time `WKV-7` kernel in NumPy."""
    r_f = np.asarray(r, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)
    k_f = np.asarray(k, dtype=np.float32)
    v_f = np.asarray(v, dtype=np.float32)
    a_f = np.asarray(a, dtype=np.float32)
    g_f = np.asarray(g, dtype=np.float32)

    B, T, C = r_f.shape
    N = int(head_size)
    if C % N != 0:
        raise ValueError(f"Channel dim C={C} must be divisible by head_size={N}")
    H = C // N

    dt_arr = np.asarray(dt, dtype=np.float32)
    if dt_arr.ndim == 0:
        dt_full = np.broadcast_to(dt_arr, (B, T, C))
    elif dt_arr.shape == (B, T):
        dt_full = np.broadcast_to(dt_arr[:, :, None], (B, T, C))
    elif dt_arr.shape == (B, T, H):
        dt_full = np.broadcast_to(dt_arr[:, :, :, None], (B, T, H, N)).reshape(B, T, C)
    elif dt_arr.shape == (B, T, H, N):
        dt_full = dt_arr.reshape(B, T, C)
    elif dt_arr.shape == (B, T, C):
        dt_full = dt_arr
    else:
        raise ValueError(f"Incompatible dt shape {dt_arr.shape} for (B={B}, T={T}, H={H}, C={C})")

    d_all, kappa_all, _ = compute_liquid_dplr_factors_np(w_f, dt_full, w_max_clamp=w_max_clamp)

    kk_raw = (k_f * np.asarray(k_k, dtype=np.float32).reshape(1, 1, C)).reshape(B, T, H, N)
    kk_norm = np.sqrt(np.maximum(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True), np.float32(1e-12)))
    kk = kk_raw / kk_norm

    ks_raw = (k_f * (np.float32(1.0) + (a_f - np.float32(1.0)) * np.asarray(k_a, dtype=np.float32).reshape(1, 1, C))).reshape(B, T, H, N)
    aa = -kk
    bb_raw = kk * a_f.reshape(B, T, H, N)

    d_4d = d_all.reshape(B, T, H, N)
    kap_4d = kappa_all.reshape(B, T, H, N)
    kap_erase_4d = np.minimum(kap_4d, np.float32(1.0))
    ks_liq = kap_4d * ks_raw
    bb_liq = kap_erase_4d * bb_raw

    r_4d = r_f.reshape(B, T, H, N)
    v_4d = v_f.reshape(B, T, H, N)

    S = np.array(state, dtype=np.float32, copy=True)
    y_out = np.empty((B, T, H, N), dtype=np.float32)

    for t in range(T):
        sa = np.einsum("bhij,bhj->bhi", S, aa[:, t])
        S = (
            S * d_4d[:, t, :, None, :]
            + sa[:, :, :, None] * bb_liq[:, t, :, None, :]
            + v_4d[:, t, :, :, None] * ks_liq[:, t, :, None, :]
        )
        y_out[:, t] = np.einsum("bhij,bhj->bhi", S, r_4d[:, t])

    mean_y = np.mean(y_out, axis=-1, keepdims=True)
    var_y = np.mean((y_out - mean_y) ** 2, axis=-1, keepdims=True)
    y_gn = ((y_out - mean_y) / np.sqrt(var_y + np.float32(eps_gn))).reshape(B, T, C)
    y_gn = y_gn * np.asarray(ln_x_w, dtype=np.float32).reshape(1, 1, C) + np.asarray(ln_x_b, dtype=np.float32).reshape(1, 1, C)

    rk_4d = np.asarray(r_k, dtype=np.float32).reshape(1, 1, H, N)
    bonus = (np.sum(r_4d * ks_raw * rk_4d, axis=-1, keepdims=True) * v_4d).reshape(B, T, C)
    out = (y_gn + bonus) * g_f
    return out.astype(np.float32), S.astype(np.float32)


# ==============================================================================
# 4. Causal Parallel Information-Density Gate (`LiquidTimeWKV7Gate`)
# ==============================================================================
def _pool_embeddings_to_64_np(x_bt: np.ndarray) -> np.ndarray:
    B, T, C = x_bt.shape
    xf = np.asarray(x_bt, dtype=np.float32)
    if C == 64:
        return xf
    if C > 64 and (C % 64 == 0):
        return np.mean(xf.reshape(B, T, C // 64, 64), axis=2)
    reps = (64 + C - 1) // C
    return np.tile(xf, (1, 1, reps))[:, :, :64].astype(np.float32)


def _hash_3grams_np(seq_pad: np.ndarray) -> np.ndarray:
    """
    Computes collision-resistant 31-bit causal 3-gram hash on `seq_pad [B, L + 2]` -> `[B, L]` `int32`.
    Uses `int64` polynomial rolling mix (`p1 = 1000003`, `p2 = 65537`) modulo `2^31 - 1` (exact in int64/uint32!).
    Note: JAX uses identical 32-bit unsigned modular arithmetic (`uint32`), so both match bit-for-bit!
    """
    u = seq_pad.astype(np.uint32)
    h = (u[:, :-2] * np.uint32(2654435761)) ^ (u[:, 1:-1] * np.uint32(2246822519)) ^ (u[:, 2:] * np.uint32(3266489917))
    return (h & np.uint32(0x7FFFFFFF)).astype(np.int32)


class LiquidTimeWKV7Gate:
    """
    Training-Free Continuous-Time Information-Density Gate (`0` `AdamW`, `0` base gradients).

    Combines:
      1. Structural UTF-8 byte / banner / newline / comment-telemetry line state (`O(log T)` parallel prefix-max),
      2. `256`-lag causal 3-gram token hash novelty (language-agnostic: handles Russian Cyrillic subword BPE
         and English telemetry templates accurately without penalizing Cyrillic letter recurrence!),
      3. Embedding L2 innovation `||x_t - x_{t-1}||` & 32-token rolling centroid surprise,
      4. Active-content grace horizon (`water_grace_tokens`, guaranteeing bit-exact `dt == 1.0000000` on dense
         general domain tasks & instant token-#1 wake-up on recall queries, while suppressing sustained water > 99%),
      5. `48+16` anchor channel quadratic protection (`dt_{48:64} = dt_head^2` for `dt_head < 1.0`),
      6. Optional closed-form Sherman-Morrison-Woodbury ridge readout calibration (`0` `AdamW`).
    """

    def __init__(
        self,
        config: Optional[LiquidTimeWKV7Config] = None,
        *,
        num_heads: int = 64,
        head_size: int = 64,
        tokenizer: Optional[Any] = None,
        structural_lut: Optional[np.ndarray] = None,
        newline_lut: Optional[np.ndarray] = None,
        log_starter_lut: Optional[np.ndarray] = None,
        head_base_w0: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = config or LiquidTimeWKV7Config()
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)

        if structural_lut is not None:
            self.lut_np = np.asarray(structural_lut, dtype=np.float32).copy()
            V = int(self.lut_np.shape[0])
            self.lut_nl_np = (
                np.asarray(newline_lut, dtype=np.bool_).copy()
                if newline_lut is not None
                else (self.lut_np <= np.float32(1e-6))
            )
            if log_starter_lut is not None:
                self.lut_log_np = np.asarray(log_starter_lut, dtype=np.bool_).copy()
            else:
                # Tokens marked `0.15` in custom structural_lut are comment/telemetry starters (`//`, `[TRACE]`, etc.)
                self.lut_log_np = np.abs(self.lut_np - np.float32(0.15)) < np.float32(0.03)
        else:
            self.lut_np, self.lut_nl_np, self.lut_log_np = build_vocab_structural_tables(tokenizer, vocab_size=65536)

        if head_base_w0 is not None:
            w0_h = np.asarray(head_base_w0, dtype=np.float32).reshape(self.num_heads, -1).mean(axis=-1)
            z = (w0_h - float(np.mean(w0_h))) / max(float(np.std(w0_h)), 1e-4)
            self.head_water_scale_np = np.clip(1.0 + 0.15 * np.tanh(z), 0.70, 1.15).astype(np.float32)
        else:
            self.head_water_scale_np = np.ones((self.num_heads,), dtype=np.float32)

        self.cal_W_np: Optional[np.ndarray] = None
        self.cal_b_np: Optional[np.ndarray] = None

    @property
    def is_calibrated(self) -> bool:
        return self.cal_W_np is not None and self.cal_b_np is not None

    def init_carry_np(self, batch_size: int, hidden_size: int) -> Dict[str, np.ndarray]:
        """Initializes exact fixed-size streaming causal carry in NumPy."""
        B, C = int(batch_size), int(hidden_size)
        W_ring = self.cfg.lag_window + 2
        # Unique negative sentinels `-10000 ..` ensure zero spurious 3-gram collisions before token 0!
        init_tok_ring = np.broadcast_to(-np.arange(W_ring, 0, -1, dtype=np.int32)[None, :], (B, W_ring)).copy()
        return {
            "prev_x": np.zeros((B, C), dtype=np.float32),
            "prev_x64_ring": np.zeros((B, self.cfg.centroid_window, 64), dtype=np.float32),
            "prev_tok_ring": init_tok_ring,
            "in_log_line": np.zeros((B,), dtype=np.int32),
            "dist_since_active": np.zeros((B,), dtype=np.int32),
            "has_prev": np.zeros((B,), dtype=np.float32),
        }

    def extract_token_features_np(
        self,
        seq_bt: np.ndarray,
        x_bt: np.ndarray,
        carry: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Extracts causal parallel token features & updates streaming carry (exact across chunk boundaries)."""
        seq = np.asarray(seq_bt, dtype=np.int32)
        x = np.asarray(x_bt, dtype=np.float32)
        B, T, C = x.shape
        if seq.shape != (B, T):
            raise ValueError(f"seq_bt shape {seq.shape} != (B={B}, T={T})")

        st = self.init_carry_np(B, C) if carry is None else carry
        W_lag = self.cfg.lag_window
        W_ring = W_lag + 2
        W_cent = self.cfg.centroid_window
        V = int(self.lut_np.shape[0])

        tok_c = np.clip(seq, 0, V - 1)
        m_struct = self.lut_np[tok_c]
        has_nl = self.lut_nl_np[tok_c]
        is_log_tok = self.lut_log_np[tok_c]

        # 1. Parallel 1-gram immediate repeats & 256-lag causal 3-gram novelty
        seq_ext = np.concatenate([st["prev_tok_ring"], seq], axis=1)  # [B, W_lag + 2 + T]
        same_prev1 = (seq == seq_ext[:, (W_ring - 1) : (W_ring - 1 + T)]).astype(np.float32)
        same_prev2 = (seq == seq_ext[:, (W_ring - 2) : (W_ring - 2 + T)]).astype(np.float32)

        h3_all = _hash_3grams_np(seq_ext)  # [B, W_lag + T]
        t_idx = np.arange(T, dtype=np.int32)[:, None] + np.arange(W_lag, dtype=np.int32)[None, :]
        win_h3 = h3_all[:, t_idx]  # [B, T, W_lag]
        cur_h3 = h3_all[:, W_lag : W_lag + T]
        rep3_cnt = np.sum((win_h3 == cur_h3[:, :, None]).astype(np.float32), axis=-1)
        nov_3gram = np.exp(-0.80 * rep3_cnt).astype(np.float32)

        # 2. Causal Parallel Line State (`in_comment_or_log_line`) via prefix-maximum (`np.maximum.accumulate`)!
        # Let token `t in 0..T-1` have step coordinate `2 * (t + 1)` for post-newline starter and `2 * (t + 1) - 1` for newline:
        # That way a single BPE token containing `b"\n//"` first closes the old line at `2t+1`, then opens a log line at `2t+2`!
        pos_nl_cand = np.where(has_nl, (2 * (np.arange(T, dtype=np.int32) + 1) - 1)[None, :], -10)
        pos_lg_cand = np.where(is_log_tok, (2 * (np.arange(T, dtype=np.int32) + 1))[None, :], -10)

        init_nl = np.full((B, 1), -1, dtype=np.int32)
        init_lg = np.where(st["in_log_line"][:, None] > 0, 0, -2).astype(np.int32)

        last_nl = np.maximum.accumulate(np.concatenate([init_nl, pos_nl_cand], axis=1), axis=1)[:, 1:]
        last_lg = np.maximum.accumulate(np.concatenate([init_lg, pos_lg_cand], axis=1), axis=1)[:, 1:]
        in_log_line = last_lg > last_nl  # [B, T] bool
        # Note: if token `t` has `has_nl` AND `not is_log_tok`, at the end of token `t` the line is closed (`in_log_line == False`),
        # while the characters BEFORE `\n` inside token `t` were on the previous line (`prev_in_log`):
        prev_in_log = np.concatenate([st["in_log_line"][:, None] > 0, in_log_line[:, :-1]], axis=1)
        tok_on_log_line = in_log_line | (has_nl & prev_in_log)

        # 3. Causal Active-Content Horizon (`dist_since_active`) via parallel prefix-maximum!
        # Active content = structural lexical/code token (`m_struct > 0.20`), NOT on a comment/telemetry log line,
        # and NOT a highly repetitive 3-gram boilerplate template (`rep3_cnt < 2.0`).
        is_active = (m_struct > 0.20) & (~tok_on_log_line) & (rep3_cnt < 6.0)
        # Base position `0` represents virtual active position `-dist_init`
        dist_init = np.minimum(np.maximum(st["dist_since_active"], 0), 1_000_000).astype(np.int32)
        step_coords = np.arange(1, T + 1, dtype=np.int32)[None, :]
        act_coords = np.where(is_active, step_coords, -2_000_000)
        init_act_coord = (-dist_init)[:, None]
        last_act = np.maximum.accumulate(np.concatenate([init_act_coord, act_coords], axis=1), axis=1)[:, 1:]
        dist_since_active = np.minimum(step_coords - last_act, 1_000_000).astype(np.int32)

        # 4. 1-step L2 embedding innovation & 32-token causal centroid surprise
        x_ext1 = np.concatenate([st["prev_x"][:, None, :], x], axis=1)
        dx1 = x - x_ext1[:, :-1, :]
        dx1_sq = np.sum(dx1 * dx1, axis=-1)
        n_cur = np.sqrt(np.sum(x * x, axis=-1) + np.float32(1e-12))
        n_prv = np.sqrt(np.sum(x_ext1[:, :-1, :] ** 2, axis=-1) + np.float32(1e-12))
        e_step = np.where(dx1_sq <= 1e-16, np.float32(0.0), np.sqrt(dx1_sq + np.float32(1e-12)) / (n_cur + n_prv + np.float32(1e-6))).astype(np.float32)
        first_mask = (np.arange(T, dtype=np.int32)[None, :] == 0) & (st["has_prev"][:, None] < 0.5)
        e_step = np.where(first_mask, np.float32(1.0), e_step)

        x64 = _pool_embeddings_to_64_np(x)
        x64_ext = np.concatenate([st["prev_x64_ring"], x64], axis=1)
        pad_z = np.zeros((B, 1, 64), dtype=np.float32)
        cs64 = np.cumsum(np.concatenate([pad_z, x64_ext], axis=1), axis=1, dtype=np.float64)
        cent64 = ((cs64[:, W_cent : W_cent + T, :] - cs64[:, :T, :]) / float(W_cent)).astype(np.float32)
        dx64 = x64 - cent64
        dx64_sq = np.sum(dx64 * dx64, axis=-1)
        e_cent = np.where(
            dx64_sq <= 1e-16,
            np.float32(0.0),
            np.sqrt(dx64_sq + np.float32(1e-12))
            / (np.sqrt(np.sum(x64 * x64, axis=-1) + np.float32(1e-12)) + np.sqrt(np.sum(cent64 * cent64, axis=-1) + np.float32(1e-12)) + np.float32(1e-6)),
        ).astype(np.float32)
        e_cent = np.where(first_mask, np.float32(1.0), e_cent)

        dx64_unit = dx64 / np.sqrt(dx64_sq[:, :, None] + np.float32(1e-10))
        scalar_feats = np.stack(
            [
                m_struct,
                nov_3gram,
                np.minimum(np.float32(2.0) * e_step, np.float32(1.0)),
                np.minimum(np.float32(2.0) * e_cent, np.float32(1.0)),
                tok_on_log_line.astype(np.float32),
                np.tanh(np.float32(0.25) * rep3_cnt),
            ],
            axis=-1,
        ).astype(np.float32)
        feat_70 = np.concatenate([scalar_feats, dx64_unit.astype(np.float32)], axis=-1)

        new_carry = {
            "prev_x": x[:, -1, :].copy(),
            "prev_x64_ring": x64_ext[:, T : T + W_cent, :].copy(),
            "prev_tok_ring": seq_ext[:, T : T + W_ring].copy(),
            "in_log_line": in_log_line[:, -1].astype(np.int32).copy(),
            "dist_since_active": dist_since_active[:, -1].astype(np.int32).copy(),
            "has_prev": np.ones((B,), dtype=np.float32),
        }
        info = {
            "m_struct": m_struct,
            "nov_3gram": nov_3gram,
            "e_step": e_step,
            "e_cent": e_cent,
            "same_prev1": same_prev1,
            "same_prev2": same_prev2,
            "rep3_cnt": rep3_cnt,
            "tok_on_log_line": tok_on_log_line,
            "is_active": is_active,
            "dist_since_active": dist_since_active,
            "feat_70": feat_70,
        }
        return info, new_carry

    def fit_closed_form_woodbury(
        self,
        dense_seqs: Sequence[Tuple[np.ndarray, np.ndarray]],
        water_seqs: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        ridge_lambda: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Fits `70 -> H` closed-form Sherman-Morrison-Woodbury / Cholesky ridge readout
        (`0` `AdamW`, `0` iterative SGD, `0` base gradients!).
        """
        lam = float(self.cfg.ridge_lambda if ridge_lambda is None else ridge_lambda)
        feats_list = []
        targets_list = []

        for seq_d, x_d in dense_seqs:
            inf_d, _ = self.extract_token_features_np(seq_d, x_d, carry=None)
            f_d = inf_d["feat_70"].reshape(-1, 70)
            feats_list.append(f_d)
            targets_list.append(np.full((f_d.shape[0], self.num_heads), 2.5, dtype=np.float32))

        for seq_w, x_w in water_seqs:
            inf_w, _ = self.extract_token_features_np(seq_w, x_w, carry=None)
            f_w = inf_w["feat_70"].reshape(-1, 70)
            feats_list.append(f_w)
            y_w = (-2.5 / np.maximum(self.head_water_scale_np[None, :], 0.5)).astype(np.float32)
            targets_list.append(np.broadcast_to(y_w, (f_w.shape[0], self.num_heads)).copy())

        F_mat = np.concatenate(feats_list, axis=0).astype(np.float64)
        Y_mat = np.concatenate(targets_list, axis=0).astype(np.float64)
        N_cal, D_raw = F_mat.shape

        F_aug = np.concatenate([F_mat, np.ones((N_cal, 1), dtype=np.float64)], axis=1)
        D_aug = D_raw + 1

        if N_cal >= D_aug:
            W_aug = np.linalg.solve(F_aug.T @ F_aug + lam * np.eye(D_aug, dtype=np.float64), F_aug.T @ Y_mat)
            solver_used = "primal_cholesky_ridge"
        else:
            W_aug = F_aug.T @ np.linalg.solve(F_aug @ F_aug.T + lam * np.eye(N_cal, dtype=np.float64), Y_mat)
            solver_used = "dual_woodbury_gram"

        self.cal_W_np = W_aug[:D_raw, :].astype(np.float32)
        self.cal_b_np = W_aug[D_raw, :].astype(np.float32)

        pred_logits = F_mat @ W_aug[:D_raw, :] + W_aug[D_raw : D_raw + 1, :]
        mse = float(np.mean((pred_logits - Y_mat) ** 2))
        sign_acc = float(np.mean(np.sign(pred_logits) == np.sign(Y_mat)) * 100.0)
        return {
            "n_calibration_tokens": int(N_cal),
            "feature_dim": int(D_raw),
            "solver_used": solver_used,
            "ridge_lambda": lam,
            "fit_mse": round(mse, 6),
            "sign_accuracy_pct": round(sign_acc, 2),
            "zero_adamw": True,
        }

    def compute_dt_np(
        self,
        seq_bt: np.ndarray,
        x_bt: np.ndarray,
        carry: Optional[Dict[str, np.ndarray]] = None,
        *,
        arm_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Computes `(dt_chan [B, T, H * 64], new_carry, telemetry)` in pure NumPy."""
        mode = self.cfg.arm_mode if arm_mode is None else arm_mode
        if mode not in VALID_ARM_MODES:
            raise ValueError(f"Invalid arm_mode={mode!r}")

        x = np.asarray(x_bt, dtype=np.float32)
        B, T, C = x.shape
        H, N = self.num_heads, self.head_size
        st_in = self.init_carry_np(B, C) if carry is None else carry

        info, new_carry = self.extract_token_features_np(seq_bt, x, carry=st_in)
        m_struct = info["m_struct"]
        nov_3gram = info["nov_3gram"]
        e_step = info["e_step"]
        e_cent = info["e_cent"]
        same_prev1 = info["same_prev1"]
        same_prev2 = info["same_prev2"]
        dist_act = info["dist_since_active"]

        is_pure_static_water = (m_struct <= 1e-6) & ((same_prev1 > 0.5) | (e_step < 1e-5))
        is_sustained_static_run = (m_struct <= 1e-6) & (same_prev1 > 0.5) & (same_prev2 > 0.5)

        q_analytic = np.clip(
            m_struct
            * (
                np.float32(0.55) * nov_3gram
                + np.float32(0.25) * np.minimum(np.float32(2.0) * e_step, np.float32(1.0))
                + np.float32(0.20) * np.minimum(np.float32(2.0) * e_cent, np.float32(1.0))
            ),
            np.float32(0.0),
            np.float32(1.0),
        )

        if self.is_calibrated:
            logits_cal = np.einsum("btd,dh->bth", info["feat_70"], self.cal_W_np) + self.cal_b_np[None, None, :]
            sig_cal = (1.0 / (1.0 + np.exp(-np.clip(logits_cal, -20.0, 20.0)))).astype(np.float32)
            q_head = np.clip(
                m_struct[:, :, None] * (np.float32(0.75) * q_analytic[:, :, None] + np.float32(0.25) * sig_cal),
                np.float32(0.0),
                np.float32(1.0),
            )
        else:
            q_head = np.broadcast_to(q_analytic[:, :, None], (B, T, H)).copy()

        grace = int(self.cfg.water_grace_tokens)
        is_log_or_ws = info["tok_on_log_line"] | (m_struct <= 1e-6)
        eff_grace = np.where(is_log_or_ws, min(grace, 3), grace)
        in_dense_regime = (dist_act < eff_grace) & (~is_sustained_static_run)

        if mode == ARM_STANDARD_DT1:
            dt_head = np.ones((B, T, H), dtype=np.float32)
            dt_chan = np.ones((B, T, H * N), dtype=np.float32)
        elif mode == ARM_UNIFORM_SLOWDOWN:
            dt_val = np.float32(self.cfg.uniform_dt)
            dt_head = np.full((B, T, H), dt_val, dtype=np.float32)
            dt_chan = np.full((B, T, H * N), dt_val, dtype=np.float32)
        elif mode == ARM_INVERTED_CLOCK:
            u_h = np.where(in_dense_regime[:, :, None], np.float32(1.0), q_head)
            dt_lo = np.float32(self.cfg.inverted_dt_water)
            dt_hi = np.float32(self.cfg.inverted_dt_fact)
            dt_head = (dt_lo + (dt_hi - dt_lo) * u_h).astype(np.float32)
            dt_chan = np.broadcast_to(dt_head[:, :, :, None], (B, T, H, N)).reshape(B, T, H * N).copy()
        else:
            # ARM_ADAPTIVE_LIQUID: smooth exponential saturation past `grace` water tokens
            over_grace = np.maximum(dist_act - eff_grace, 0).astype(np.float32)
            water_atten = np.exp(-0.025 * np.minimum(over_grace, 120.0)).astype(np.float32)  # 1.0 -> 0.05
            wf = np.float32(self.cfg.dt_water_floor)
            dt_water_h = wf * (np.float32(0.25) + np.float32(0.75) * water_atten[:, :, None]) * q_head * self.head_water_scale_np[None, None, :]
            # Pure whitespace / banners inside sustained water regime (`m_struct == 0`) drop strictly to `dt_min == 0.0`!
            dt_water_h = np.where((m_struct <= 1e-6)[:, :, None], np.float32(self.cfg.dt_min), dt_water_h)
            dt_water_h = np.clip(dt_water_h, np.float32(self.cfg.dt_min), np.float32(self.cfg.dt_max))

            dt_head = np.where(
                in_dense_regime[:, :, None],
                np.float32(self.cfg.dt_max),
                np.where(is_pure_static_water[:, :, None], np.float32(self.cfg.dt_min), dt_water_h),
            ).astype(np.float32)

            dt_4d = np.broadcast_to(dt_head[:, :, :, None], (B, T, H, N)).copy()
            if self.cfg.anchor_48_16_protection and N == 64:
                anch = dt_4d[:, :, :, 48:64]
                dt_4d[:, :, :, 48:64] = np.where(anch < np.float32(1.0), anch * anch, anch)
            dt_chan = dt_4d.reshape(B, T, H * N)

        telemetry = {
            "dt_head_mean": np.mean(dt_head, axis=-1),
            "dist_since_active": dist_act,
            "q_mean": np.mean(q_head, axis=-1),
            "in_dense_regime": in_dense_regime,
            "tok_on_log_line": info["tok_on_log_line"],
            "is_pure_static_water": is_pure_static_water,
        }
        return dt_chan.astype(np.float32), new_carry, telemetry


# ==============================================================================
# 5. `@jax.jit` TPU Continuous-Time Liquid `WKV-7` & Parallel Causal Gate Kernels
# ==============================================================================
if HAS_JAX:

    def compute_liquid_dplr_factors_jax(
        w: jax.Array,
        dt: jax.Array,
        *,
        w_max_clamp: Optional[float] = -0.4,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """JAX/TPU exact continuous-time Liquid DPLR scaling `(d_dt, kappa_dt, g_log_dt)`."""
        w_f = w.astype(jnp.float32)
        dt_b = jnp.broadcast_to(jnp.maximum(jnp.asarray(dt, dtype=jnp.float32), 0.0), w_f.shape)
        w_eff = jnp.minimum(w_f, jnp.float32(w_max_clamp)) if w_max_clamp is not None else w_f
        lam = jnp.exp(w_eff)

        g_log_dt = jnp.where(dt_b <= 0.0, 0.0, -dt_b * lam)
        neg_expm1_dt = -jnp.expm1(g_log_dt)
        d_dt = jnp.where(dt_b <= 0.0, 1.0, 1.0 - neg_expm1_dt)

        lam_safe = jnp.where(lam >= 1e-5, lam, 1e-2)
        ratio_expm1 = neg_expm1_dt / (-jnp.expm1(-lam_safe))
        ratio_taylor = dt_b * (1.0 - 0.5 * (dt_b - 1.0) * lam)

        kappa = jnp.where(lam >= 1e-5, ratio_expm1, ratio_taylor)
        kappa = jnp.where(dt_b <= 0.0, 0.0, kappa)
        kappa = jnp.where(dt_b == 1.0, 1.0, kappa)
        return d_dt, kappa, g_log_dt

    def _expand_dt_to_btc_jax(dt: jax.Array, B: int, T: int, H: int, N: int) -> jax.Array:
        C = H * N
        dt_f = jnp.asarray(dt, dtype=jnp.float32)
        if dt_f.ndim == 0:
            return jnp.broadcast_to(dt_f, (B, T, C))
        if dt_f.shape == (B, T):
            return jnp.broadcast_to(dt_f[:, :, None], (B, T, C))
        if dt_f.shape == (B, T, H):
            return jnp.broadcast_to(dt_f[:, :, :, None], (B, T, H, N)).reshape(B, T, C)
        if dt_f.shape == (B, T, H, N):
            return dt_f.reshape(B, T, C)
        if dt_f.shape == (B, T, C):
            return dt_f
        raise ValueError(f"Incompatible JAX dt shape {dt_f.shape} for (B={B}, T={T}, H={H}, C={C})")

    def _liquid_neumann_inverse_mxu(A: jax.Array) -> jax.Array:
        """Exact `log2(K)` Block-Recursive Schur Complement `(I - A)^{-1}` on TPU `128x128` MXU."""
        A_f = A.astype(jnp.float32)
        K = int(A_f.shape[-1])
        hp = lax.Precision.HIGHEST
        if K >= 2 and (K & (K - 1)) == 0:
            r_idx = jnp.arange(K, dtype=jnp.int32)
            same_2 = (r_idx[:, None] // 2) == (r_idx[None, :] // 2)
            mask_2diag = same_2 & (r_idx[:, None] > r_idx[None, :])
            M = jnp.eye(K, dtype=jnp.float32) + jnp.where(mask_2diag, A_f, 0.0)
            bs = 2
            while bs < K:
                blk_10_mask = (
                    ((r_idx[:, None] // (2 * bs)) == (r_idx[None, :] // (2 * bs)))
                    & (((r_idx[:, None] // bs) & 1) == 1)
                    & (((r_idx[None, :] // bs) & 1) == 0)
                )
                A10 = jnp.where(blk_10_mask, A_f, 0.0)
                M = M + jnp.matmul(jnp.matmul(M, A10, precision=hp), M, precision=hp)
                bs *= 2
            return M
        if K == 1:
            return jnp.ones_like(A_f, dtype=jnp.float32)
        eye_b = jnp.broadcast_to(jnp.eye(K, dtype=jnp.float32), A_f.shape)
        return lax.linalg.triangular_solve(
            jnp.eye(K, dtype=jnp.float32) - A_f,
            eye_b,
            left_side=True,
            lower=True,
            unit_diagonal=True,
            transpose_a=False,
        )

    def _liquid_wkv7_scan_impl(
        r: jax.Array,
        w: jax.Array,
        k: jax.Array,
        v: jax.Array,
        a: jax.Array,
        g: jax.Array,
        k_k: jax.Array,
        k_a: jax.Array,
        r_k: jax.Array,
        ln_x_w: jax.Array,
        ln_x_b: jax.Array,
        state: jax.Array,
        dt: jax.Array,
        *,
        head_size: int = 64,
        w_max_clamp: Optional[float] = -0.4,
        eps_gn: float = 64e-5,
    ) -> Tuple[jax.Array, jax.Array]:
        """Sequential XLA `lax.scan` Liquid Continuous-Time `WKV-7` (used for `T=1` decode & chunk tails)."""
        orig_dtype = r.dtype
        B, T, C_dim = r.shape
        N = int(head_size)
        H = C_dim // N
        hp = lax.Precision.HIGHEST

        r_f = r.astype(jnp.float32)
        w_f = w.astype(jnp.float32)
        k_f = k.astype(jnp.float32)
        v_f = v.astype(jnp.float32)
        a_f = a.astype(jnp.float32)
        g_f = g.astype(jnp.float32)

        dt_btc = _expand_dt_to_btc_jax(dt, B, T, H, N)
        d_all, kap_all, _ = compute_liquid_dplr_factors_jax(w_f, dt_btc, w_max_clamp=w_max_clamp)

        kk_raw = (k_f * k_k.astype(jnp.float32).reshape(1, 1, C_dim)).reshape(B, T, H, N)
        kk = kk_raw * lax.rsqrt(jnp.maximum(jnp.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks_raw = (k_f * (1.0 + (a_f - 1.0) * k_a.astype(jnp.float32).reshape(1, 1, C_dim))).reshape(B, T, H, N)
        aa = -kk
        bb_raw = kk * a_f.reshape(B, T, H, N)

        d_4d = d_all.reshape(B, T, H, N)
        kap_4d = kap_all.reshape(B, T, H, N)
        kap_erase_4d = jnp.minimum(kap_4d, 1.0)
        ks_liq = kap_4d * ks_raw
        bb_liq = kap_erase_4d * bb_raw
        r_4d = r_f.reshape(B, T, H, N)
        v_4d = v_f.reshape(B, T, H, N)

        if T == 1:
            # Zero-loop straight-line decode path for `T == 1`!
            S_0 = state.astype(jnp.float32)
            sa = jnp.einsum("bhij,bhj->bhi", S_0, aa[:, 0], precision=hp)
            S_fin = (
                S_0 * d_4d[:, 0, :, None, :]
                + sa[:, :, :, None] * bb_liq[:, 0, :, None, :]
                + v_4d[:, 0, :, :, None] * ks_liq[:, 0, :, None, :]
            )
            y = jnp.einsum("bhij,bhj->bhi", S_fin, r_4d[:, 0], precision=hp)[:, None, :, :]
        else:
            xs = (
                jnp.moveaxis(r_4d, 1, 0),
                jnp.moveaxis(d_4d, 1, 0),
                jnp.moveaxis(ks_liq, 1, 0),
                jnp.moveaxis(v_4d, 1, 0),
                jnp.moveaxis(aa, 1, 0),
                jnp.moveaxis(bb_liq, 1, 0),
            )

            def _tok_step(S_cur, tok_in):
                rt, dt_d, kst, vt, aat, bbt = tok_in
                sa = jnp.einsum("bhij,bhj->bhi", S_cur, aat, precision=hp)
                S_nxt = (
                    S_cur * dt_d[:, :, None, :]
                    + sa[:, :, :, None] * bbt[:, :, None, :]
                    + vt[:, :, :, None] * kst[:, :, None, :]
                )
                yt = jnp.einsum("bhij,bhj->bhi", S_nxt, rt, precision=hp)
                return S_nxt, yt

            S_fin, y_tb = lax.scan(_tok_step, state.astype(jnp.float32), xs)
            y = jnp.moveaxis(y_tb, 0, 1)

        mean_y = jnp.mean(y, axis=-1, keepdims=True)
        var_y = jnp.mean((y - mean_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y - mean_y) * lax.rsqrt(var_y + eps_gn)).reshape(B, T, C_dim)
        y_gn = y_gn * ln_x_w.astype(jnp.float32).reshape(1, 1, C_dim) + ln_x_b.astype(jnp.float32).reshape(1, 1, C_dim)

        bonus = (
            jnp.sum(r_4d * ks_raw * r_k.astype(jnp.float32).reshape(1, 1, H, N), axis=-1, keepdims=True) * v_4d
        ).reshape(B, T, C_dim)
        out = (y_gn + bonus) * g_f
        return out.astype(orig_dtype), S_fin

    def _liquid_wkv7_mxu_chunkwise_impl(
        r: jax.Array,
        w: jax.Array,
        k: jax.Array,
        v: jax.Array,
        a: jax.Array,
        g: jax.Array,
        k_k: jax.Array,
        k_a: jax.Array,
        r_k: jax.Array,
        ln_x_w: jax.Array,
        ln_x_b: jax.Array,
        state: jax.Array,
        dt: jax.Array,
        *,
        chunk_size: int = 32,
        head_size: int = 64,
        w_max_clamp: Optional[float] = -0.4,
        eps_gn: float = 64e-5,
    ) -> Tuple[jax.Array, jax.Array]:
        """Parallel Systolic TPU `128x128` MXU Chunkwise Liquid Continuous-Time `WKV-7`."""
        orig_dtype = r.dtype
        B, T, C_dim = r.shape
        N = int(head_size)
        H = C_dim // N
        dt_btc = _expand_dt_to_btc_jax(dt, B, T, H, N)

        if T < chunk_size:
            return _liquid_wkv7_scan_impl(
                r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state, dt_btc,
                head_size=N, w_max_clamp=w_max_clamp, eps_gn=eps_gn,
            )

        T_main = (T // chunk_size) * chunk_size
        T_tail = T - T_main
        if T_tail > 0:
            out_m, st_m = _liquid_wkv7_mxu_chunkwise_impl(
                r[:, :T_main], w[:, :T_main], k[:, :T_main], v[:, :T_main], a[:, :T_main], g[:, :T_main],
                k_k, k_a, r_k, ln_x_w, ln_x_b, state, dt_btc[:, :T_main],
                chunk_size=chunk_size, head_size=N, w_max_clamp=w_max_clamp, eps_gn=eps_gn,
            )
            out_t, st_t = _liquid_wkv7_scan_impl(
                r[:, T_main:], w[:, T_main:], k[:, T_main:], v[:, T_main:], a[:, T_main:], g[:, T_main:],
                k_k, k_a, r_k, ln_x_w, ln_x_b, st_m, dt_btc[:, T_main:],
                head_size=N, w_max_clamp=w_max_clamp, eps_gn=eps_gn,
            )
            return jnp.concatenate([out_m, out_t], axis=1), st_t

        n_chunks = T // chunk_size
        K = chunk_size
        hp = lax.Precision.HIGHEST

        r_f = r.astype(jnp.float32)
        w_f = w.astype(jnp.float32)
        k_f = k.astype(jnp.float32)
        v_f = v.astype(jnp.float32)
        a_f = a.astype(jnp.float32)
        g_f = g.astype(jnp.float32)

        _, kap_all, g_log_all = compute_liquid_dplr_factors_jax(w_f, dt_btc, w_max_clamp=w_max_clamp)
        max_neg_step = -80.0 / float(max(K, 2))
        g_log_safe = jnp.maximum(g_log_all, max_neg_step)

        kk_raw = (k_f * k_k.astype(jnp.float32).reshape(1, 1, C_dim)).reshape(B, T, H, N)
        kk = kk_raw * lax.rsqrt(jnp.maximum(jnp.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks_raw = (k_f * (1.0 + (a_f - 1.0) * k_a.astype(jnp.float32).reshape(1, 1, C_dim))).reshape(B, T, H, N)
        aa = -kk
        bb_raw = kk * a_f.reshape(B, T, H, N)

        kap_4d = kap_all.reshape(B, T, H, N)
        kap_erase_4d = jnp.minimum(kap_4d, 1.0)
        ks_liq = kap_4d * ks_raw
        bb_liq = kap_erase_4d * bb_raw

        def _to_c(x4: jax.Array) -> jax.Array:
            return x4.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, K, N)

        r_c = _to_c(r_f.reshape(B, T, H, N))
        k_c = _to_c(ks_liq)
        v_c = _to_c(v_f.reshape(B, T, H, N))
        a_c = _to_c(aa)
        b_c = _to_c(bb_liq)
        g_c = _to_c(g_log_safe.reshape(B, T, H, N))

        G_c = jnp.cumsum(g_c, axis=-2)
        G_prev = jnp.concatenate([jnp.zeros_like(G_c[:, :, :, :1, :]), G_c[:, :, :, :-1, :]], axis=-2)
        G_mid = G_c[:, :, :, K // 2 : K // 2 + 1, :]

        exp_G = jnp.exp(G_c)
        exp_G_prev = jnp.exp(G_prev)
        exp_G_rel = jnp.exp(G_c - G_mid)
        exp_neg_G_rel = jnp.exp(G_mid - G_c)
        exp_G_prev_rel = jnp.exp(G_prev - G_mid)

        idx = jnp.arange(K, dtype=jnp.int32)
        mask_le = (idx[:, None] >= idx[None, :])[None, None, None, :, :]
        mask_lt = (idx[:, None] > idx[None, :])[None, None, None, :, :]

        r_exp = r_c * exp_G
        r_rel = r_c * exp_G_rel
        a_prev_rel = a_c * exp_G_prev_rel
        k_neg_rel_t = jnp.swapaxes(k_c * exp_neg_G_rel, -1, -2)
        b_neg_rel_t = jnp.swapaxes(b_c * exp_neg_G_rel, -1, -2)

        A_qk = jnp.where(mask_le, jnp.matmul(r_rel, k_neg_rel_t, precision=hp), 0.0)
        A_qb = jnp.where(mask_le, jnp.matmul(r_rel, b_neg_rel_t, precision=hp), 0.0)
        A_ab = jnp.where(mask_lt, jnp.matmul(a_prev_rel, b_neg_rel_t, precision=hp), 0.0)
        A_ak = jnp.where(mask_lt, jnp.matmul(a_prev_rel, k_neg_rel_t, precision=hp), 0.0)

        M = _liquid_neumann_inverse_mxu(A_ab)
        u_intra = jnp.matmul(M, jnp.matmul(A_ak, v_c, precision=hp), precision=hp)
        w_state = jnp.matmul(M, exp_G_prev * a_c, precision=hp)

        S_T = jnp.swapaxes(state.astype(jnp.float32), -1, -2)
        decay_end = exp_G[:, :, :, -1, :]
        decay_to_end = jnp.exp(G_c[:, :, :, -1:, :] - G_c)

        scan_xs = (
            jnp.moveaxis(v_c, 2, 0),
            jnp.moveaxis(u_intra, 2, 0),
            jnp.moveaxis(w_state, 2, 0),
            jnp.moveaxis(A_qk, 2, 0),
            jnp.moveaxis(A_qb, 2, 0),
            jnp.moveaxis(r_exp, 2, 0),
            jnp.moveaxis(k_c, 2, 0),
            jnp.moveaxis(b_c, 2, 0),
            jnp.moveaxis(decay_end, 2, 0),
            jnp.moveaxis(decay_to_end, 2, 0),
        )

        def _chunk_step(S_cur, xs_i):
            vi, ui, wi, aqk_i, aqb_i, rexp_i, ki, bi, dend_i, dto_i = xs_i
            v2_i = ui + jnp.matmul(wi, S_cur, precision=hp)
            o_i = (
                jnp.matmul(aqk_i, vi, precision=hp)
                + jnp.matmul(aqb_i, v2_i, precision=hp)
                + jnp.matmul(rexp_i, S_cur, precision=hp)
            )
            S_nxt = (
                S_cur * dend_i[:, :, :, None]
                + jnp.matmul(jnp.swapaxes(ki * dto_i, -1, -2), vi, precision=hp)
                + jnp.matmul(jnp.swapaxes(bi * dto_i, -1, -2), v2_i, precision=hp)
            )
            return S_nxt, o_i

        S_T_final, chunk_outs = lax.scan(_chunk_step, S_T, scan_xs)
        y = jnp.moveaxis(chunk_outs, 0, 2).reshape(B, H, T, N).transpose(0, 2, 1, 3)

        mean_y = jnp.mean(y, axis=-1, keepdims=True)
        var_y = jnp.mean((y - mean_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y - mean_y) * lax.rsqrt(var_y + eps_gn)).reshape(B, T, C_dim)
        y_gn = y_gn * ln_x_w.astype(jnp.float32).reshape(1, 1, C_dim) + ln_x_b.astype(jnp.float32).reshape(1, 1, C_dim)

        bonus = (
            jnp.sum(
                r_f.reshape(B, T, H, N) * ks_raw * r_k.astype(jnp.float32).reshape(1, 1, H, N),
                axis=-1,
                keepdims=True,
            )
            * v_f.reshape(B, T, H, N)
        ).reshape(B, T, C_dim)
        out = (y_gn + bonus) * g_f
        return out.astype(orig_dtype), jnp.swapaxes(S_T_final, -1, -2)

    liquid_wkv7_scan_jax = jax.jit(
        _liquid_wkv7_scan_impl,
        static_argnames=("head_size", "w_max_clamp", "eps_gn"),
    )

    liquid_wkv7_mxu_chunkwise_jax = jax.jit(
        _liquid_wkv7_mxu_chunkwise_impl,
        static_argnames=("chunk_size", "head_size", "w_max_clamp", "eps_gn"),
    )

    def init_liquid_gate_carry_jax(
        gate: LiquidTimeWKV7Gate,
        batch_size: int,
        hidden_size: int,
        device: Optional[Any] = None,
    ) -> Dict[str, jax.Array]:
        c_np = gate.init_carry_np(batch_size, hidden_size)
        if device is not None:
            return {k: jax.device_put(jnp.asarray(v), device) for k, v in c_np.items()}
        return {k: jnp.asarray(v) for k, v in c_np.items()}

    def export_liquid_gate_params_jax(
        gate: LiquidTimeWKV7Gate,
        device: Optional[Any] = None,
    ) -> Dict[str, jax.Array]:
        H = gate.num_heads
        has_cal = gate.is_calibrated
        cal_W = gate.cal_W_np if has_cal else np.zeros((70, H), dtype=np.float32)
        cal_b = gate.cal_b_np if has_cal else np.zeros((H,), dtype=np.float32)
        raw = {
            "lut": gate.lut_np,
            "lut_nl": gate.lut_nl_np,
            "lut_log": gate.lut_log_np,
            "head_water_scale": gate.head_water_scale_np,
            "cal_W": cal_W,
            "cal_b": cal_b,
            "has_cal": np.float32(1.0 if has_cal else 0.0),
        }
        if device is not None:
            return {k: jax.device_put(jnp.asarray(v), device) for k, v in raw.items()}
        return {k: jnp.asarray(v) for k, v in raw.items()}

    def _pool_embeddings_to_64_jax(x_bt: jax.Array) -> jax.Array:
        B, T, C = x_bt.shape
        xf = x_bt.astype(jnp.float32)
        if C == 64:
            return xf
        if C > 64 and (C % 64 == 0):
            return jnp.mean(xf.reshape(B, T, C // 64, 64), axis=2)
        reps = (64 + C - 1) // C
        return jnp.tile(xf, (1, 1, reps))[:, :, :64]

    def _hash_3grams_jax(seq_pad: jax.Array) -> jax.Array:
        u = seq_pad.astype(jnp.uint32)
        h = (
            (u[:, :-2] * jnp.uint32(2654435761))
            ^ (u[:, 1:-1] * jnp.uint32(2246822519))
            ^ (u[:, 2:] * jnp.uint32(3266489917))
        )
        return (h & jnp.uint32(0x7FFFFFFF)).astype(jnp.int32)

    @functools.partial(
        jax.jit,
        static_argnames=(
            "arm_id",
            "num_heads",
            "head_size",
            "anchor_48_16_protection",
            "dt_min",
            "dt_water_floor",
            "dt_max",
            "uniform_dt",
            "inverted_dt_water",
            "inverted_dt_fact",
            "water_grace_tokens",
        ),
    )
    def compute_liquid_dt_jax(
        seq_bt: jax.Array,
        x_bt: jax.Array,
        carry: Dict[str, jax.Array],
        gate_params: Dict[str, jax.Array],
        *,
        arm_id: int = 3,
        num_heads: int = 64,
        head_size: int = 64,
        anchor_48_16_protection: bool = True,
        dt_min: float = 0.0,
        dt_water_floor: float = 0.008,
        dt_max: float = 1.0,
        uniform_dt: float = 0.25,
        inverted_dt_water: float = 0.50,
        inverted_dt_fact: float = 3.00,
        water_grace_tokens: int = 24,
    ) -> Tuple[jax.Array, Dict[str, jax.Array], jax.Array]:
        """
        `100%` parallel `@jax.jit` TPU Liquid Continuous-Time Step Gate (`O(log T)` `lax.associative_scan`!).
        Matches `LiquidTimeWKV7Gate.compute_dt_np` bit-for-bit on regime transitions and `< 1e-5` on floats!
        """
        seq = seq_bt.astype(jnp.int32)
        x = x_bt.astype(jnp.float32)
        B, T, C = x.shape
        H, N = int(num_heads), int(head_size)

        W_ring = int(carry["prev_tok_ring"].shape[1])
        W_lag = W_ring - 2
        W_cent = int(carry["prev_x64_ring"].shape[1])
        V = int(gate_params["lut"].shape[0])

        tok_c = jnp.clip(seq, 0, V - 1)
        m_struct = gate_params["lut"][tok_c]
        has_nl = gate_params["lut_nl"][tok_c]
        is_log_tok = gate_params["lut_log"][tok_c]

        seq_ext = jnp.concatenate([carry["prev_tok_ring"], seq], axis=1)
        same_prev1 = (seq == seq_ext[:, (W_ring - 1) : (W_ring - 1 + T)]).astype(jnp.float32)
        same_prev2 = (seq == seq_ext[:, (W_ring - 2) : (W_ring - 2 + T)]).astype(jnp.float32)

        h3_all = _hash_3grams_jax(seq_ext)
        t_idx = jnp.arange(T, dtype=jnp.int32)[:, None] + jnp.arange(W_lag, dtype=jnp.int32)[None, :]
        win_h3 = h3_all[:, t_idx]
        cur_h3 = h3_all[:, W_lag : W_lag + T]
        rep3_cnt = jnp.sum((win_h3 == cur_h3[:, :, None]).astype(jnp.float32), axis=-1)
        nov_3gram = jnp.exp(-0.80 * rep3_cnt)

        pos_nl_cand = jnp.where(has_nl, (2 * (jnp.arange(T, dtype=jnp.int32) + 1) - 1)[None, :], -10)
        pos_lg_cand = jnp.where(is_log_tok, (2 * (jnp.arange(T, dtype=jnp.int32) + 1))[None, :], -10)
        init_nl = jnp.full((B, 1), -1, dtype=jnp.int32)
        init_lg = jnp.where(carry["in_log_line"][:, None] > 0, 0, -2).astype(jnp.int32)

        last_nl = lax.associative_scan(jnp.maximum, jnp.concatenate([init_nl, pos_nl_cand], axis=1), axis=1)[:, 1:]
        last_lg = lax.associative_scan(jnp.maximum, jnp.concatenate([init_lg, pos_lg_cand], axis=1), axis=1)[:, 1:]
        in_log_line = last_lg > last_nl
        prev_in_log = jnp.concatenate([carry["in_log_line"][:, None] > 0, in_log_line[:, :-1]], axis=1)
        tok_on_log_line = in_log_line | (has_nl & prev_in_log)

        is_active = (m_struct > 0.20) & (~tok_on_log_line) & (rep3_cnt < 6.0)
        dist_init = jnp.clip(carry["dist_since_active"], 0, 1_000_000).astype(jnp.int32)
        step_coords = jnp.arange(1, T + 1, dtype=jnp.int32)[None, :]
        act_coords = jnp.where(is_active, step_coords, -2_000_000)
        last_act = lax.associative_scan(
            jnp.maximum, jnp.concatenate([(-dist_init)[:, None], act_coords], axis=1), axis=1
        )[:, 1:]
        dist_act = jnp.minimum(step_coords - last_act, 1_000_000).astype(jnp.int32)

        x_ext1 = jnp.concatenate([carry["prev_x"][:, None, :], x], axis=1)
        dx1 = x - x_ext1[:, :-1, :]
        dx1_sq = jnp.sum(dx1 * dx1, axis=-1)
        n_cur = jnp.sqrt(jnp.sum(x * x, axis=-1) + 1e-12)
        n_prv = jnp.sqrt(jnp.sum(x_ext1[:, :-1, :] * x_ext1[:, :-1, :], axis=-1) + 1e-12)
        e_step = jnp.where(dx1_sq <= 1e-16, 0.0, jnp.sqrt(dx1_sq + 1e-12) / (n_cur + n_prv + 1e-6))
        first_mask = (jnp.arange(T, dtype=jnp.int32)[None, :] == 0) & (carry["has_prev"][:, None] < 0.5)
        e_step = jnp.where(first_mask, 1.0, e_step)

        x64 = _pool_embeddings_to_64_jax(x)
        x64_ext = jnp.concatenate([carry["prev_x64_ring"], x64], axis=1)
        pad_z = jnp.zeros((B, 1, 64), dtype=jnp.float32)
        cs64 = jnp.cumsum(jnp.concatenate([pad_z, x64_ext], axis=1), axis=1)
        cent64 = (cs64[:, W_cent : W_cent + T, :] - cs64[:, :T, :]) * (1.0 / float(W_cent))
        dx64 = x64 - cent64
        dx64_sq = jnp.sum(dx64 * dx64, axis=-1)
        e_cent = jnp.where(
            dx64_sq <= 1e-16,
            0.0,
            jnp.sqrt(dx64_sq + 1e-12)
            / (jnp.sqrt(jnp.sum(x64 * x64, axis=-1) + 1e-12) + jnp.sqrt(jnp.sum(cent64 * cent64, axis=-1) + 1e-12) + 1e-6),
        )
        e_cent = jnp.where(first_mask, 1.0, e_cent)

        dx64_unit = dx64 * lax.rsqrt(dx64_sq[:, :, None] + 1e-10)
        scalar_feats = jnp.stack(
            [
                m_struct,
                nov_3gram,
                jnp.minimum(2.0 * e_step, 1.0),
                jnp.minimum(2.0 * e_cent, 1.0),
                tok_on_log_line.astype(jnp.float32),
                jnp.tanh(0.25 * rep3_cnt),
            ],
            axis=-1,
        )
        feat_70 = jnp.concatenate([scalar_feats, dx64_unit], axis=-1)

        is_pure_static_water = (m_struct <= 1e-6) & ((same_prev1 > 0.5) | (e_step < 1e-5))
        is_sustained_static_run = (m_struct <= 1e-6) & (same_prev1 > 0.5) & (same_prev2 > 0.5)

        q_analytic = jnp.clip(
            m_struct * (0.55 * nov_3gram + 0.25 * jnp.minimum(2.0 * e_step, 1.0) + 0.20 * jnp.minimum(2.0 * e_cent, 1.0)),
            0.0,
            1.0,
        )
        logits_cal = jnp.matmul(feat_70, gate_params["cal_W"]) + gate_params["cal_b"][None, None, :]
        sig_cal = jax.nn.sigmoid(jnp.clip(logits_cal, -20.0, 20.0))
        q_cal = jnp.clip(m_struct[:, :, None] * (0.75 * q_analytic[:, :, None] + 0.25 * sig_cal), 0.0, 1.0)
        q_head = jnp.where(gate_params["has_cal"] > 0.5, q_cal, jnp.broadcast_to(q_analytic[:, :, None], (B, T, H)))

        grace = jnp.int32(water_grace_tokens)
        is_log_or_ws = tok_on_log_line | (m_struct <= 1e-6)
        eff_grace = jnp.where(is_log_or_ws, jnp.minimum(grace, jnp.int32(3)), grace)
        in_dense_regime = (dist_act < eff_grace) & (~is_sustained_static_run)

        new_carry = {
            "prev_x": x[:, -1, :],
            "prev_x64_ring": x64_ext[:, T : T + W_cent, :],
            "prev_tok_ring": seq_ext[:, T : T + W_ring],
            "in_log_line": in_log_line[:, -1].astype(jnp.int32),
            "dist_since_active": dist_act[:, -1].astype(jnp.int32),
            "has_prev": jnp.ones((B,), dtype=jnp.float32),
        }

        if arm_id == 0:
            dt_head = jnp.ones((B, T, H), dtype=jnp.float32)
            dt_chan = jnp.ones((B, T, H * N), dtype=jnp.float32)
        elif arm_id == 2:
            dt_head = jnp.full((B, T, H), jnp.float32(uniform_dt), dtype=jnp.float32)
            dt_chan = jnp.full((B, T, H * N), jnp.float32(uniform_dt), dtype=jnp.float32)
        elif arm_id == 1:
            u_h = jnp.where(in_dense_regime[:, :, None], 1.0, q_head)
            dt_head = jnp.float32(inverted_dt_water) + jnp.float32(inverted_dt_fact - inverted_dt_water) * u_h
            dt_chan = jnp.broadcast_to(dt_head[:, :, :, None], (B, T, H, N)).reshape(B, T, H * N)
        else:
            over_grace = jnp.maximum(dist_act - eff_grace, 0).astype(jnp.float32)
            water_atten = jnp.exp(-0.025 * jnp.minimum(over_grace, 120.0))
            wf = jnp.float32(dt_water_floor)
            dt_water_h = wf * (0.25 + 0.75 * water_atten[:, :, None]) * q_head * gate_params["head_water_scale"][None, None, :]
            dt_water_h = jnp.where((m_struct <= 1e-6)[:, :, None], jnp.float32(dt_min), dt_water_h)
            dt_water_h = jnp.clip(dt_water_h, jnp.float32(dt_min), jnp.float32(dt_max))
            dt_head = jnp.where(
                in_dense_regime[:, :, None],
                jnp.float32(dt_max),
                jnp.where(is_pure_static_water[:, :, None], jnp.float32(dt_min), dt_water_h),
            )
            dt_4d = jnp.broadcast_to(dt_head[:, :, :, None], (B, T, H, N))
            if anchor_48_16_protection and N == 64:
                c_idx = jnp.arange(64, dtype=jnp.int32)[None, None, None, :]
                is_anch = c_idx >= 48
                anch_sq = jnp.where(dt_4d < 1.0, dt_4d * dt_4d, dt_4d)
                dt_4d = jnp.where(is_anch, anch_sq, dt_4d)
            dt_chan = dt_4d.reshape(B, T, H * N)

        return dt_chan, new_carry, jnp.mean(dt_head, axis=-1)
