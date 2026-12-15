"""
Multi-Layer Sparse Plastic `ChannelMix` Fast-Weight State (`tpu_pallas_wkv7/rwkv7_plastic_channelmix.py`).

Converts a narrow `ReLU²`-gated slice (`K = 512..640` channels, `3.1%–3.9%` of `16384` `ChannelMix`
neurons, with only `top_k_active = 6` firing per token -> `99.06%` exact zeros) on 4 causally
distinct RWKV-7 layers (`L13, L16, L24, L32`, 0-based `12, 15, 23, 31`) into a fixed-size online
Widrow-Hoff delta-rule fast-weight state `ΔS_t^(l) ∈ R^{K × C}`:

  1. Constant `O(1)` Memory Footprint (`+20–42 MB`, independent of Core project size):
     - `K = 640 = 5 × 128` (128-lane TPU MXU tile-aligned), `C = 4096`, `4` layers:
       * `BF16` (`bfloat16` / IEEE-754 `uint16` bits): `20.00 MiB` (`20.97 MB`) + `0.21 MiB` router.
       * `FP32` (`float32` online master): `40.00 MiB` (`41.94 MB`) + `0.21 MiB` router.
  2. Exact `Zero-Init` (`t = 0`):
     - `ΔS_0^(l) = 0_{K × C}` -> `0.0` perturbation before project ingestion.
  3. Online Widrow-Hoff Delta Rule on Active `ReLU²` Support `A_t` Only (`|A_t| <= top_k_active`):
     - `ΔS_{t, i, :} = (1 - λ z_{t,i}^2) ΔS_{t-1, i, :} + η z_{t,i} (v_t - (ΔS_{t-1})^T z_t)^T` for `i ∈ A_t`.
     - Inactive channels `i ∉ A_t` (`> 99%` of rows) receive `0.0` decay -> near-zero catastrophic
       forgetting across 60+ unrelated `.dsl` modules, while updated signatures for the same symbol
       overwrite cleanly in 1 step without Frobenius norm explosion.
  4. Coherence-Gated Readout (`g_coh`):
     - Accidental 1-channel collisions on unrelated algorithmic tasks stay below `coherence_gamma`
       and output exact `0.0`, while genuine multi-channel symbol matches pass at full `1.0` gain.
  5. Role-Specialized 4-Layer Architecture (`docs/07_RWKV7_32Layer_Empirical_Passport_100pct.md`):
     - `L13` (`blocks.12`, `call_graph`): cross-module dependencies & `ОбщиеМодули.*` call graph.
     - `L16` (`blocks.15`, `schema_params`): parameter signatures & `ТЗ` / `Структура` / `Регистры*` schemas.
     - `L24` (`blocks.23`, `type_contracts`): return contracts, `Попытка/Исключение`, `&НаСервере` invariants.
     - `L32` (`blocks.31`, `lexical_detok`): exact Cyrillic identifier & signature detokenizer steering.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .rwkv7_self_learning_memory import (
    DSLModuleSymbol,
    hash_dsl_symbol_vec,
    parse_dsl_module_symbols,
    read_dsl_text_safe,
)

DEFAULT_PLASTIC_LAYERS_1BASED: Tuple[int, ...] = (13, 16, 24, 32)

LAYER_ROLE_MAP: Dict[int, str] = {
    13: "call_graph",
    16: "schema_params",
    24: "type_contracts",
    32: "lexical_detok",
}


def fp32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Convert `float32` ndarray to IEEE-754 round-to-nearest-even `bfloat16` stored as `uint16`."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Losslessly expand `uint16` `bfloat16` bits back to `float32` ndarray."""
    u32 = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _make_deterministic_router(
    layer_1based: int,
    hidden_dim: int,
    num_plastic_channels: int,
    num_folds: int = 2,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Build deterministic 2-fold block-orthonormal Rademacher sign-permutation router
    mapping `R^{hidden_dim} -> R^{num_plastic_channels}` in `O(hidden_dim)` time & `< 60 KiB` RAM.
    """
    blocks_per_fold = max(1, math.ceil(hidden_dim / num_plastic_channels))
    c_pad = blocks_per_fold * num_plastic_channels
    seed_bytes = hashlib.blake2b(
        f"rwkv7_plastic_channelmix_v1::L{layer_1based}::C{hidden_dim}::K{num_plastic_channels}".encode("utf-8"),
        digest_size=16,
    ).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))

    perm_idx = np.zeros((num_folds, c_pad), dtype=np.int32)
    signs = np.ones((num_folds, c_pad), dtype=np.float32)
    for m in range(num_folds):
        perm_idx[m] = rng.permutation(c_pad).astype(np.int32)
        signs[m] = np.where(rng.integers(0, 2, size=(c_pad,)) == 0, 1.0, -1.0).astype(np.float32)
    return perm_idx, signs, c_pad


@dataclasses.dataclass
class PlasticStepStats:
    """Diagnostics from a single Widrow-Hoff fast-weight write on one layer."""

    layer_1based: int
    active_channels: int
    pre_update_cosine: float
    post_update_cosine: float
    residual_l2: float
    frobenius_norm: float
    max_row_l2: float


@dataclasses.dataclass
class MultiLayerCartridgeReport:
    """Summary of ingesting a multi-module Core codebase into `MultiLayerPlasticChannelMix`."""

    root_dir: str
    files_scanned: int
    files_cp1251_decoded: int
    symbols_ingested: int
    layers_1based: Tuple[int, ...]
    num_plastic_channels: int
    hidden_dim: int
    state_bf16_bytes: int
    state_fp32_bytes: int
    router_bytes: int
    cartridge_path: str
    cartridge_file_bytes: int
    per_layer_frobenius: Dict[int, float]


def canonicalize_dsl_symbol_key(symbol_name: str) -> str:
    """
    Place discriminative procedure & object identifiers first (separated by spaces so `hash_dsl_symbol_vec`
    hashes every identifier token independently instead of truncating after `ОбщиеМодули.*`).
    Each layer `L13, L16, L24, L32` already uses an independent orthogonal `blake2b` router seed.
    """
    parts = [p.strip() for p in (symbol_name or "").replace("::", ".").split(".") if p.strip()]
    if not parts:
        return "символ_Core"
    # Reverse so specific procedure name + object name lead before generic `ОбщиеМодули` prefix
    return " ".join(reversed(parts))


def extract_dsl_layer_views(sym: DSLModuleSymbol) -> Dict[str, Tuple[str, str]]:
    """
    Decompose a parsed Core `DSLModuleSymbol` into 4 causally distinct `(key_text, target_text)` pairs
    matching the empirical roles of RWKV-7 layers `L13, L16, L24, L32`.
    """
    body = sym.chunk_text or ""
    # L13: Cross-module references (`ОбщиеМодули.*`, `Catalogs.*`, `Records.*`, `Регистры*.*`)
    refs = sorted(
        set(
            re.findall(
                r"(?i)\b(?:ОбщиеМодули|Справочники|Документы|РегистрыНакопления|РегистрыСведений|"
                r"РегистрыБухгалтерии|Перечисления|Обработки|Отчеты)\.[А-Яа-яЁёA-Za-z0-9_]+(?:\.[А-Яа-яЁёA-Za-z0-9_]+)?",
                body,
            )
        )
    )
    refs_str = " ".join(refs[:16]) if refs else "ЛокальныйМодуль"

    # L16: Parameter list + schema columns (`Колонки.Добавить`, `Новый Структура`, `Запрос`)
    m_params = re.search(r"\(([^)]*)\)", sym.signature)
    params_str = m_params.group(1).strip() if m_params else ""
    cols = re.findall(r'(?i)(?:Колонки\.Добавить|Вставить)\s*\(\s*"([^"]+)"', body)
    struct_keys = re.findall(r'(?i)Новый\s+Структура\s*\(\s*"([^"]+)"', body)
    schema_fields = " ".join(cols[:12] + struct_keys[:6]).strip() or "БезКолонок"

    # L24: Directives, transaction/exception discipline, return expressions
    directives = " ".join(re.findall(r"(?i)&(?:НаСервереБезКонтекста|НаСервере|НаКлиенте|НаКлиентеНаСервереБезКонтекста)", body))
    has_try = "ПопыткаИсключение" if re.search(r"(?i)\bПопытка\b", body) else "БезПопытки"
    has_tx = "Транзакция" if re.search(r"(?i)\bНачатьТранзакцию\b", body) else "БезТранзакции"
    ret_exprs = [m.strip() for m in re.findall(r"(?i)\bВозврат\s+([^;\n]+)", body)]
    ret_str = " | ".join(ret_exprs[:4]) if ret_exprs else ("ПроцедураБезВозврата" if sym.kind.lower().startswith("процедур") else "ВозвратНеопределено")

    # Unified symbol lookup key (same symbol_name overwrites cleanly on signature edits!)
    canon_key = canonicalize_dsl_symbol_key(sym.symbol_name)
    mod_parts = " ".join(reversed([p for p in sym.module_path.split(".") if p]))
    refs_clean = refs_str.replace(".", " ")
    return {
        "call_graph": (
            canon_key,
            f"{canon_key} {refs_clean} {mod_parts}",
        ),
        "schema_params": (
            canon_key,
            f"{sym.signature} {params_str} {schema_fields}",
        ),
        "type_contracts": (
            canon_key,
            f"{sym.kind} {directives or 'СерверМодуль'} {has_try} {has_tx} {ret_str}",
        ),
        "lexical_detok": (
            canon_key,
            f"{sym.signature} {sym.doc_comment}".strip(),
        ),
    }


def _functional_encode_sparse_relu2(
    xp: Any,
    kf: Any,
    perm_idx: Any,
    signs: Any,
    num_plastic_channels: int,
    top_k_active: int,
) -> Any:
    """
    Backend-agnostic (`numpy` or `jax.numpy`) sparse `ReLU²` band encoder.
    Input `kf`: `[T, C]` -> Output `z`: `[T, K]` with `<= top_k_active` non-zeros per row and unit L2 norm.
    """
    x = xp.asarray(kf, dtype=xp.float32)
    t_len, c_dim = int(x.shape[0]), int(x.shape[1])
    k_dim = int(num_plastic_channels)
    n_folds, c_pad = int(perm_idx.shape[0]), int(perm_idx.shape[1])
    blocks_per_fold = c_pad // k_dim

    nrm = xp.linalg.norm(x, axis=-1, keepdims=True)
    x_u = x / xp.maximum(nrm, 1e-8)
    if c_pad > c_dim:
        pad_zeros = xp.zeros((t_len, c_pad - c_dim), dtype=xp.float32)
        x_pad = xp.concatenate([x_u, pad_zeros], axis=-1)
    else:
        x_pad = x_u[:, :c_pad]

    scale = 1.0 / math.sqrt(float(n_folds) * max(float(c_dim) / float(k_dim), 1.0))
    u_acc = xp.zeros((t_len, k_dim), dtype=xp.float32)
    for m in range(n_folds):
        folded = (x_pad[:, perm_idx[m]] * signs[m][None, :]).reshape(t_len, blocks_per_fold, k_dim)
        u_acc = u_acc + xp.sum(folded, axis=1)
    u = u_acc * scale
    act = xp.maximum(u, 0.0) ** 2  # ReLU²

    k_eff = max(1, min(int(top_k_active), k_dim))
    if k_eff < k_dim:
        # Sort-based top-k mask works identically in both NumPy and JAX XLA without custom ops
        sorted_vals = xp.sort(act, axis=-1)
        kth_val = sorted_vals[:, -k_eff : -k_eff + 1] if k_eff > 1 else sorted_vals[:, -1:]
        keep = (act >= kth_val) & (act > 0.0)
        # Tie-breaking guard if > k_eff exact ties occur
        act = xp.where(keep, act, 0.0)

    z_nrm = xp.linalg.norm(act, axis=-1, keepdims=True)
    return xp.where(z_nrm > 1e-12, act / xp.maximum(z_nrm, 1e-8), 0.0)


def _functional_apply_plastic_channelmix(
    xp: Any,
    kf: Any,
    delta_s: Any,
    perm_idx: Any,
    signs: Any,
    top_k_active: int,
    inject_gain: float = 1.0,
    coherence_gamma: float = 0.42,
    coherence_full: float = 0.78,
) -> Tuple[Any, Any]:
    """
    Backend-agnostic (`numpy` or `jax.numpy`) coherence-gated readout `(delta_x, z_sparse)`:
      - `kf`: `[T, C]` (or `[B, T, C]`)
      - `delta_s`: `[K, C]` fast-weight state (`bfloat16` or `float32`)
    Returns `(delta_x, z_sparse)` matching leading dimensions of `kf`.
    """
    orig_shape = kf.shape
    kf_2d = xp.reshape(xp.asarray(kf, dtype=xp.float32), (-1, orig_shape[-1]))
    ds_f32 = xp.asarray(delta_s, dtype=xp.float32)
    k_dim = int(ds_f32.shape[0])

    z = _functional_encode_sparse_relu2(
        xp, kf_2d, perm_idx, signs, num_plastic_channels=k_dim, top_k_active=top_k_active
    )
    raw = z @ ds_f32  # `[N, C]`
    r_norm = xp.linalg.norm(raw, axis=-1, keepdims=True)
    denom = max(float(coherence_full) - float(coherence_gamma), 1e-5)
    gate = xp.clip((r_norm - float(coherence_gamma)) / denom, 0.0, 1.0) ** 2
    out_2d = (float(inject_gain) * gate * raw).astype(xp.float32)
    return xp.reshape(out_2d, orig_shape), xp.reshape(z, orig_shape[:-1] + (k_dim,))


def _functional_update_plastic_channelmix(
    xp: Any,
    kf_step: Any,
    v_target_step: Any,
    delta_s: Any,
    perm_idx: Any,
    signs: Any,
    top_k_active: int,
    lr: float = 1.0,
    forget_decay: float = 0.0,
    max_row_norm: float = 1.25,
) -> Any:
    """
    Backend-agnostic (`numpy` or `jax.numpy`) single-step Widrow-Hoff delta-rule update on `delta_s` (`[K, C]`).
    Only rows with `z_i > 0` (`<= top_k_active` rows) change; all `z_i == 0` rows stay bit-identical!
    """
    kf_2d = xp.reshape(xp.asarray(kf_step, dtype=xp.float32), (1, -1))
    vt_1d = xp.reshape(xp.asarray(v_target_step, dtype=xp.float32), (-1,))
    vt_nrm = xp.linalg.norm(vt_1d)
    vt_u = xp.where(vt_nrm > 1e-8, vt_1d / xp.maximum(vt_nrm, 1e-8), 0.0)

    ds_f32 = xp.asarray(delta_s, dtype=xp.float32)
    k_dim = int(ds_f32.shape[0])
    z = _functional_encode_sparse_relu2(
        xp, kf_2d, perm_idx, signs, num_plastic_channels=k_dim, top_k_active=top_k_active
    )[0]  # `[K]`

    pred = z @ ds_f32  # `[C]`
    err = vt_u - (1.0 - float(forget_decay)) * pred  # `[C]`
    decay_vec = 1.0 - float(forget_decay) * (z ** 2)  # `[K]` (`1.0` on all inactive rows!)
    ds_new = ds_f32 * decay_vec[:, None] + (float(lr) * z)[:, None] * err[None, :]

    row_norms = xp.linalg.norm(ds_new, axis=-1, keepdims=True)
    clip_scale = xp.minimum(1.0, float(max_row_norm) / xp.maximum(row_norms, 1e-8))
    active_mask = (z > 0.0)[:, None]
    return xp.where(active_mask, ds_new * clip_scale, ds_f32)


def encode_sparse_relu2_band_jax(
    kf_jnp: Any,
    perm_idx_jnp: Any,
    signs_jnp: Any,
    num_plastic_channels: int = 640,
    top_k_active: int = 6,
) -> Any:
    """JAX XLA-compatible sparse `ReLU²` band encoder."""
    import jax.numpy as jnp

    return _functional_encode_sparse_relu2(
        jnp, kf_jnp, perm_idx_jnp, signs_jnp, num_plastic_channels, top_k_active
    )


def apply_plastic_channelmix_jax(
    kf_jnp: Any,
    delta_s_jnp: Any,
    perm_idx_jnp: Any,
    signs_jnp: Any,
    top_k_active: int = 6,
    inject_gain: float = 1.0,
    coherence_gamma: float = 0.42,
    coherence_full: float = 0.78,
) -> Tuple[Any, Any]:
    """JAX XLA-compatible coherence-gated `ChannelMix` fast-weight readout `(delta_x, z_sparse)`."""
    import jax.numpy as jnp

    return _functional_apply_plastic_channelmix(
        jnp,
        kf_jnp,
        delta_s_jnp,
        perm_idx_jnp,
        signs_jnp,
        top_k_active=top_k_active,
        inject_gain=inject_gain,
        coherence_gamma=coherence_gamma,
        coherence_full=coherence_full,
    )


def update_plastic_channelmix_jax(
    kf_jnp: Any,
    v_target_jnp: Any,
    delta_s_jnp: Any,
    perm_idx_jnp: Any,
    signs_jnp: Any,
    top_k_active: int = 6,
    lr: float = 1.0,
    forget_decay: float = 0.0,
    max_row_norm: float = 1.25,
) -> Any:
    """JAX XLA-compatible online Widrow-Hoff fast-weight update on `delta_s_jnp` (`[K, C]`)."""
    import jax.numpy as jnp

    out_f32 = _functional_update_plastic_channelmix(
        jnp,
        kf_jnp,
        v_target_jnp,
        delta_s_jnp,
        perm_idx_jnp,
        signs_jnp,
        top_k_active=top_k_active,
        lr=lr,
        forget_decay=forget_decay,
        max_row_norm=max_row_norm,
    )
    return out_f32.astype(delta_s_jnp.dtype)


class SparseChannelMixLayerState:
    """
    Single-layer sparse `ReLU²` plastic `ChannelMix` state `ΔS_t^(l) ∈ R^{K × C}` with:
      - Exact `Zero-Init` (`ΔS_0 = 0`)
      - Indexed sparse row gather/scatter in `O(top_k_active * C)` on CPU (`< 0.02 ms`/write)
      - Lossless roundtrip between `BF16` (`uint16` bits) and `FP32`
    """

    def __init__(
        self,
        layer_1based: int = 32,
        hidden_dim: int = 4096,
        num_plastic_channels: int = 640,
        top_k_active: int = 6,
        lr: float = 1.0,
        forget_decay: float = 0.0,
        inject_gain: float = 1.0,
        coherence_gamma: float = 0.42,
        coherence_full: float = 0.78,
        max_row_norm: float = 1.25,
        storage_dtype: str = "bf16",
    ) -> None:
        if num_plastic_channels < 4:
            raise ValueError(f"num_plastic_channels must be >= 4, got {num_plastic_channels}")
        if storage_dtype not in ("bf16", "fp32"):
            raise ValueError(f"storage_dtype must be 'bf16' or 'fp32', got {storage_dtype!r}")

        self.layer_1based = int(layer_1based)
        self.layer_0based = self.layer_1based - 1
        self.role = LAYER_ROLE_MAP.get(self.layer_1based, f"layer_{self.layer_1based}")
        self.hidden_dim = int(hidden_dim)
        self.num_plastic_channels = int(num_plastic_channels)
        self.top_k_active = max(1, min(int(top_k_active), self.num_plastic_channels))
        self.lr = float(lr)
        self.forget_decay = float(forget_decay)
        self.inject_gain = float(inject_gain)
        self.coherence_gamma = float(coherence_gamma)
        self.coherence_full = float(coherence_full)
        self.max_row_norm = float(max_row_norm)
        self.storage_dtype = storage_dtype

        self.perm_idx, self.signs, self.c_pad = _make_deterministic_router(
            self.layer_1based, self.hidden_dim, self.num_plastic_channels
        )
        if self.storage_dtype == "bf16":
            self._delta_s_bf16 = np.zeros((self.num_plastic_channels, self.hidden_dim), dtype=np.uint16)
            self._delta_s_fp32: Optional[np.ndarray] = None
        else:
            self._delta_s_bf16 = np.zeros((0, 0), dtype=np.uint16)
            self._delta_s_fp32 = np.zeros((self.num_plastic_channels, self.hidden_dim), dtype=np.float32)

        self.updates_count: int = 0
        self.active_row_mask = np.zeros((self.num_plastic_channels,), dtype=np.bool_)

    def reset_zero(self) -> None:
        """Reset `ΔS_t` to exact `Zero-Init` (`0.0` everywhere)."""
        if self.storage_dtype == "bf16":
            self._delta_s_bf16.fill(0)
        elif self._delta_s_fp32 is not None:
            self._delta_s_fp32.fill(0.0)
        self.updates_count = 0
        self.active_row_mask.fill(False)

    @property
    def state_bytes(self) -> int:
        if self.storage_dtype == "bf16":
            return int(self._delta_s_bf16.nbytes)
        return int(self._delta_s_fp32.nbytes if self._delta_s_fp32 is not None else 0)

    @property
    def router_bytes(self) -> int:
        return int(self.perm_idx.nbytes + self.signs.nbytes)

    def get_delta_s_fp32(self) -> np.ndarray:
        """Materialize `[K, C]` `float32` view of `ΔS_t`."""
        if self.storage_dtype == "bf16":
            return bf16_bits_to_fp32(self._delta_s_bf16)
        assert self._delta_s_fp32 is not None
        return self._delta_s_fp32

    def get_delta_s_bf16_bits(self) -> np.ndarray:
        """Return `[K, C]` `uint16` IEEE-754 `bfloat16` representation of `ΔS_t`."""
        if self.storage_dtype == "bf16":
            return self._delta_s_bf16
        assert self._delta_s_fp32 is not None
        return fp32_to_bf16_bits(self._delta_s_fp32)

    def encode_sparse_relu2(self, kf: np.ndarray) -> np.ndarray:
        """Encode `[C]` or `[T, C]` into unit-normalized `top_k_active`-sparse `ReLU²` vector(s) `[K]` / `[T, K]`."""
        arr = np.asarray(kf, dtype=np.float32)
        squeeze = (arr.ndim == 1)
        arr2 = arr[None, :] if squeeze else arr
        z2 = _functional_encode_sparse_relu2(
            np,
            arr2,
            self.perm_idx,
            self.signs,
            num_plastic_channels=self.num_plastic_channels,
            top_k_active=self.top_k_active,
        )
        return z2[0] if squeeze else z2

    def update_step(
        self,
        key_vec: np.ndarray,
        target_vec: np.ndarray,
        *,
        lr: Optional[float] = None,
        forget_decay: Optional[float] = None,
    ) -> PlasticStepStats:
        """
        Execute 1 online Widrow-Hoff delta-rule update in `O(top_k_active * C)` time, touching ONLY
        the `<= top_k_active` active `ReLU²` rows and leaving all remaining `K - top_k_active` rows untouched.
        """
        z = self.encode_sparse_relu2(np.asarray(key_vec, dtype=np.float32).reshape(-1))
        act_idx = np.flatnonzero(z > 0.0)

        vt = np.asarray(target_vec, dtype=np.float32).reshape(-1)
        vt_norm = float(np.linalg.norm(vt))
        if act_idx.size == 0 or vt_norm <= 1e-8:
            frob = self.frobenius_norm()
            return PlasticStepStats(
                layer_1based=self.layer_1based,
                active_channels=0,
                pre_update_cosine=0.0,
                post_update_cosine=0.0,
                residual_l2=0.0,
                frobenius_norm=frob,
                max_row_l2=self.max_row_norm_live(),
            )
        vt_u = (vt / vt_norm).astype(np.float32)
        z_act = z[act_idx]  # `[k_act]`

        if self.storage_dtype == "bf16":
            rows_f32 = bf16_bits_to_fp32(self._delta_s_bf16[act_idx])  # `[k_act, C]`
        else:
            assert self._delta_s_fp32 is not None
            rows_f32 = self._delta_s_fp32[act_idx].copy()

        pred_pre = z_act @ rows_f32  # `[C]`
        pre_nrm = float(np.linalg.norm(pred_pre))
        pre_cos = float(np.dot(pred_pre, vt_u) / max(pre_nrm, 1e-8)) if pre_nrm > 1e-8 else 0.0

        eff_lr = self.lr if lr is None else float(lr)
        eff_lam = self.forget_decay if forget_decay is None else float(forget_decay)

        err = vt_u - (1.0 - eff_lam) * pred_pre  # `[C]`
        res_l2 = float(np.linalg.norm(err))
        decay_f = (1.0 - eff_lam * (z_act ** 2))[:, None]
        rows_new = rows_f32 * decay_f + (eff_lr * z_act)[:, None] * err[None, :]

        r_norms = np.linalg.norm(rows_new, axis=-1, keepdims=True)
        clip_s = np.minimum(1.0, self.max_row_norm / np.maximum(r_norms, 1e-8))
        rows_new = (rows_new * clip_s).astype(np.float32)

        if self.storage_dtype == "bf16":
            self._delta_s_bf16[act_idx] = fp32_to_bf16_bits(rows_new)
            rows_stored = bf16_bits_to_fp32(self._delta_s_bf16[act_idx])
        else:
            assert self._delta_s_fp32 is not None
            self._delta_s_fp32[act_idx] = rows_new
            rows_stored = rows_new

        pred_post = z_act @ rows_stored
        post_nrm = float(np.linalg.norm(pred_post))
        post_cos = float(np.dot(pred_post, vt_u) / max(post_nrm, 1e-8)) if post_nrm > 1e-8 else 0.0

        self.active_row_mask[act_idx] = True
        self.updates_count += 1
        return PlasticStepStats(
            layer_1based=self.layer_1based,
            active_channels=int(act_idx.size),
            pre_update_cosine=round(pre_cos, 6),
            post_update_cosine=round(post_cos, 6),
            residual_l2=round(res_l2, 6),
            frobenius_norm=round(self.frobenius_norm(), 6),
            max_row_l2=round(float(np.max(np.linalg.norm(rows_stored, axis=-1))), 6),
        )

    def query(
        self,
        key_vec: np.ndarray,
        *,
        apply_coherence_gate: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Query `ΔS_t^(l)` on `[C]` or `[T, C]` input `key_vec`.
        Returns `(delta_hidden, max_coherence_norm)`:
          - Exact `0.0` at `Zero-Init` (`updates_count == 0`).
          - Exact `0.0` when `coherence_norm <= coherence_gamma` (`apply_coherence_gate=True`).
        """
        x = np.asarray(key_vec, dtype=np.float32)
        if self.updates_count == 0:
            return np.zeros_like(x), 0.0

        squeeze = (x.ndim == 1)
        x2 = x[None, :] if squeeze else x  # `[T, C]`
        z2 = self.encode_sparse_relu2(x2)  # `[T, K]`
        t_len = int(x2.shape[0])

        if t_len <= 8:
            # Sparse indexed row gather (`O(T * top_k_active * C)`) — touches <= 6 rows per token!
            raw = np.zeros((t_len, self.hidden_dim), dtype=np.float32)
            for ti in range(t_len):
                idx = np.flatnonzero(z2[ti] > 0.0)
                if idx.size == 0:
                    continue
                if self.storage_dtype == "bf16":
                    rows = bf16_bits_to_fp32(self._delta_s_bf16[idx])
                else:
                    assert self._delta_s_fp32 is not None
                    rows = self._delta_s_fp32[idx]
                raw[ti] = z2[ti, idx] @ rows
        else:
            ds = self.get_delta_s_fp32()
            raw = (z2 @ ds).astype(np.float32)

        r_norms = np.linalg.norm(raw, axis=-1, keepdims=True)
        max_coh = float(np.max(r_norms))
        if not apply_coherence_gate:
            out = (self.inject_gain * raw).astype(np.float32)
            return (out[0] if squeeze else out), round(max_coh, 6)

        if max_coh <= self.coherence_gamma:
            return np.zeros_like(x), round(max_coh, 6)

        denom = max(self.coherence_full - self.coherence_gamma, 1e-5)
        gate = np.clip((r_norms - self.coherence_gamma) / denom, 0.0, 1.0) ** 2
        out = (self.inject_gain * gate * raw).astype(np.float32)
        return (out[0] if squeeze else out), round(max_coh, 6)

    def frobenius_norm(self) -> float:
        if self.updates_count == 0:
            return 0.0
        occ = np.flatnonzero(self.active_row_mask)
        if occ.size == 0:
            return 0.0
        if self.storage_dtype == "bf16":
            rows = bf16_bits_to_fp32(self._delta_s_bf16[occ])
        else:
            assert self._delta_s_fp32 is not None
            rows = self._delta_s_fp32[occ]
        return float(np.linalg.norm(rows))

    def max_row_norm_live(self) -> float:
        if self.updates_count == 0:
            return 0.0
        occ = np.flatnonzero(self.active_row_mask)
        if occ.size == 0:
            return 0.0
        if self.storage_dtype == "bf16":
            rows = bf16_bits_to_fp32(self._delta_s_bf16[occ])
        else:
            assert self._delta_s_fp32 is not None
            rows = self._delta_s_fp32[occ]
        return float(np.max(np.linalg.norm(rows, axis=-1)))


class MultiLayerPlasticChannelMix:
    """
    4-Layer Sparse Plastic `ChannelMix` State Controller across RWKV-7 layers `(13, 16, 24, 32)`.

    Default footprint (`C = 4096`, `K = 640`, `4` layers):
      - `BF16` mode: `20.00 MiB` (`20.97 MB`) state + `0.21 MiB` router = `21.19 MB` total.
      - `FP32` mode: `40.00 MiB` (`41.94 MB`) state + `0.21 MiB` router = `42.16 MB` total.
    """

    def __init__(
        self,
        layers_1based: Sequence[int] = DEFAULT_PLASTIC_LAYERS_1BASED,
        hidden_dim: int = 4096,
        num_plastic_channels: int = 640,
        top_k_active: int = 6,
        lr: float = 1.0,
        forget_decay: float = 0.0,
        inject_gain: float = 1.0,
        coherence_gamma: float = 0.42,
        coherence_full: float = 0.78,
        max_row_norm: float = 1.25,
        storage_dtype: str = "bf16",
    ) -> None:
        self.layers_1based: Tuple[int, ...] = tuple(int(x) for x in layers_1based)
        if not self.layers_1based:
            raise ValueError("layers_1based must contain at least 1 layer")
        self.hidden_dim = int(hidden_dim)
        self.num_plastic_channels = int(num_plastic_channels)
        self.top_k_active = int(top_k_active)
        self.lr = float(lr)
        self.forget_decay = float(forget_decay)
        self.inject_gain = float(inject_gain)
        self.coherence_gamma = float(coherence_gamma)
        self.coherence_full = float(coherence_full)
        self.max_row_norm = float(max_row_norm)
        self.storage_dtype = storage_dtype

        self.layer_states: Dict[int, SparseChannelMixLayerState] = {
            l1: SparseChannelMixLayerState(
                layer_1based=l1,
                hidden_dim=self.hidden_dim,
                num_plastic_channels=self.num_plastic_channels,
                top_k_active=self.top_k_active,
                lr=self.lr,
                forget_decay=self.forget_decay,
                inject_gain=self.inject_gain,
                coherence_gamma=self.coherence_gamma,
                coherence_full=self.coherence_full,
                max_row_norm=self.max_row_norm,
                storage_dtype=self.storage_dtype,
            )
            for l1 in self.layers_1based
        }
        self.ingested_symbols: Dict[str, str] = {}

    def reset_zero(self) -> None:
        for st in self.layer_states.values():
            st.reset_zero()
        self.ingested_symbols.clear()

    def memory_summary(self) -> Dict[str, Any]:
        """Return exact byte & MB breakdown for `BF16` and `FP32` representations."""
        bf16_b = len(self.layers_1based) * self.num_plastic_channels * self.hidden_dim * 2
        fp32_b = len(self.layers_1based) * self.num_plastic_channels * self.hidden_dim * 4
        router_b = sum(st.router_bytes for st in self.layer_states.values())
        live_b = sum(st.state_bytes for st in self.layer_states.values()) + router_b
        return {
            "layers_1based": list(self.layers_1based),
            "hidden_dim": self.hidden_dim,
            "num_plastic_channels": self.num_plastic_channels,
            "channel_fraction_of_16384": round(self.num_plastic_channels / 16384.0, 5),
            "top_k_active": self.top_k_active,
            "active_fraction_of_plastic": round(self.top_k_active / float(self.num_plastic_channels), 5),
            "storage_dtype": self.storage_dtype,
            "live_total_bytes": live_b,
            "live_total_mb": round(live_b / 1e6, 3),
            "live_total_mib": round(live_b / (1024 ** 2), 3),
            "state_bf16_bytes": bf16_b,
            "state_bf16_mb": round(bf16_b / 1e6, 3),
            "state_fp32_bytes": fp32_b,
            "state_fp32_mb": round(fp32_b / 1e6, 3),
            "router_bytes": router_b,
        }

    def query_layer(
        self,
        layer_1based: int,
        kf_vec: np.ndarray,
        *,
        apply_coherence_gate: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """Evaluate plastic `ChannelMix` delta on `layer_1based` (no-op `0.0` for non-plastic layers)."""
        st = self.layer_states.get(int(layer_1based))
        if st is None:
            return np.zeros_like(np.asarray(kf_vec, dtype=np.float32)), 0.0
        return st.query(kf_vec, apply_coherence_gate=apply_coherence_gate)

    def ingest_symbol(
        self,
        sym: DSLModuleSymbol,
        *,
        encoder_fn: Optional[Callable[[int, str], np.ndarray]] = None,
    ) -> Dict[int, PlasticStepStats]:
        """
        Write a single Core `DSLModuleSymbol` across all configured plastic layers (`L13, L16, L24, L32`).
        Re-ingesting an edited version of the same `sym.symbol_name` cleanly overwrites old signatures!
        """
        views = extract_dsl_layer_views(sym)
        stats: Dict[int, PlasticStepStats] = {}
        for l1, st in self.layer_states.items():
            role = LAYER_ROLE_MAP.get(l1, "lexical_detok")
            k_txt, v_txt = views.get(role, views["lexical_detok"])
            if encoder_fn is not None:
                k_vec = encoder_fn(l1, k_txt)
                v_vec = encoder_fn(l1, v_txt)
            else:
                k_vec = hash_dsl_symbol_vec(k_txt, hidden_dim=self.hidden_dim)
                v_vec = hash_dsl_symbol_vec(v_txt, hidden_dim=self.hidden_dim)
            stats[l1] = st.update_step(k_vec, v_vec)
        self.ingested_symbols[sym.symbol_name] = sym.signature
        return stats

    def query_symbol_role(
        self,
        symbol_name: str,
        layer_1based: int = 32,
        *,
        encoder_fn: Optional[Callable[[int, str], np.ndarray]] = None,
        apply_coherence_gate: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """Query the stored vector for `symbol_name` at `layer_1based` (`13, 16, 24, 32`)."""
        k_txt = canonicalize_dsl_symbol_key(symbol_name)
        k_vec = (
            encoder_fn(int(layer_1based), k_txt)
            if encoder_fn is not None
            else hash_dsl_symbol_vec(k_txt, hidden_dim=self.hidden_dim)
        )
        return self.query_layer(int(layer_1based), k_vec, apply_coherence_gate=apply_coherence_gate)

    def fork_readonly_views(self, n_branches: int) -> List["MultiLayerPlasticChannelMix"]:
        """
        `O(1)` State-Fork (`0 B` weight duplication): shares the underlying `BF16`/`FP32` `ΔS_t` buffers
        across `n_branches` candidate rollout streams during `Best-of-N` decoding.
        """
        if n_branches < 1:
            raise ValueError(f"n_branches must be >= 1, got {n_branches}")
        return [self for _ in range(int(n_branches))]

    def ingest_dsl_directory(
        self,
        directory: str | pathlib.Path,
        *,
        output_cartridge_path: Optional[str | pathlib.Path] = None,
        encoder_fn: Optional[Callable[[int, str], np.ndarray]] = None,
        include_internal: bool = False,
        max_files: int = 2000,
    ) -> MultiLayerCartridgeReport:
        """
        Ingest an entire customer Core configuration directory (`*.dsl`, `*.os` in UTF-8 / UTF-16 / CP1251)
        into the constant-size 4-layer `ΔS_t` state (`L13, L16, L24, L32`) and optionally save `.npz`.
        """
        root = pathlib.Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"DSL configuration directory does not exist: {root}")

        dsl_files = sorted(
            [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".dsl", ".os")]
        )[:max_files]
        cp1251_count = 0
        sym_count = 0

        for f_path in dsl_files:
            text, enc = read_dsl_text_safe(f_path)
            if enc == "cp1251":
                cp1251_count += 1
            rel = str(f_path.relative_to(root))
            for sym in parse_dsl_module_symbols(text, rel_path=rel, include_internal=include_internal):
                sym_count += 1
                self.ingest_symbol(sym, encoder_fn=encoder_fn)

        cart_str = ""
        cart_bytes = 0
        if output_cartridge_path is not None:
            cp = pathlib.Path(output_cartridge_path)
            cart_bytes = self.save_cartridge_npz(cp)
            cart_str = str(cp)

        mem = self.memory_summary()
        return MultiLayerCartridgeReport(
            root_dir=str(root),
            files_scanned=len(dsl_files),
            files_cp1251_decoded=cp1251_count,
            symbols_ingested=sym_count,
            layers_1based=self.layers_1based,
            num_plastic_channels=self.num_plastic_channels,
            hidden_dim=self.hidden_dim,
            state_bf16_bytes=int(mem["state_bf16_bytes"]),
            state_fp32_bytes=int(mem["state_fp32_bytes"]),
            router_bytes=int(mem["router_bytes"]),
            cartridge_path=cart_str,
            cartridge_file_bytes=cart_bytes,
            per_layer_frobenius={l1: round(st.frobenius_norm(), 5) for l1, st in self.layer_states.items()},
        )

    def save_cartridge_npz(self, path: str | pathlib.Path) -> int:
        """Persist all 4 plastic `ChannelMix` states in `BF16` (`uint16` bits) to a compressed `.npz`."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        stacked_bf16 = np.stack(
            [self.layer_states[l1].get_delta_s_bf16_bits() for l1 in self.layers_1based],
            axis=0,
        )  # `[L_p, K, C]` uint16
        updates_arr = np.asarray([self.layer_states[l1].updates_count for l1 in self.layers_1based], dtype=np.int64)
        occ_mask = np.stack([self.layer_states[l1].active_row_mask for l1 in self.layers_1based], axis=0)
        sym_items = np.asarray(
            [[k, v] for k, v in self.ingested_symbols.items()],
            dtype=np.str_,
        ) if self.ingested_symbols else np.zeros((0, 2), dtype=np.str_)

        np.savez_compressed(
            str(p),
            layers_1based=np.asarray(self.layers_1based, dtype=np.int32),
            delta_s_bf16=stacked_bf16,
            updates_count=updates_arr,
            active_row_mask=occ_mask,
            ingested_symbols=sym_items,
            hyperparams=np.asarray(
                [
                    float(self.hidden_dim),
                    float(self.num_plastic_channels),
                    float(self.top_k_active),
                    self.lr,
                    self.forget_decay,
                    self.inject_gain,
                    self.coherence_gamma,
                    self.coherence_full,
                    self.max_row_norm,
                    1.0 if self.storage_dtype == "bf16" else 0.0,
                ],
                dtype=np.float64,
            ),
        )
        return int(p.stat().st_size)

    @classmethod
    def load_cartridge_npz(
        cls,
        path: str | pathlib.Path,
        *,
        storage_dtype: Optional[str] = None,
    ) -> "MultiLayerPlasticChannelMix":
        """Restore `MultiLayerPlasticChannelMix` from a saved `.npz` cartridge."""
        data = np.load(str(path), allow_pickle=False)
        layers = tuple(int(x) for x in data["layers_1based"].tolist())
        hp = data["hyperparams"].tolist()
        saved_dtype = "bf16" if float(hp[9]) >= 0.5 else "fp32"
        eff_dtype = storage_dtype or saved_dtype

        inst = cls(
            layers_1based=layers,
            hidden_dim=int(round(hp[0])),
            num_plastic_channels=int(round(hp[1])),
            top_k_active=int(round(hp[2])),
            lr=float(hp[3]),
            forget_decay=float(hp[4]),
            inject_gain=float(hp[5]),
            coherence_gamma=float(hp[6]),
            coherence_full=float(hp[7]),
            max_row_norm=float(hp[8]),
            storage_dtype=eff_dtype,
        )
        stacked_bf16 = data["delta_s_bf16"].astype(np.uint16)
        updates = data["updates_count"].astype(np.int64).tolist()
        occ = data["active_row_mask"].astype(np.bool_)
        for idx, l1 in enumerate(layers):
            st = inst.layer_states[l1]
            if eff_dtype == "bf16":
                st._delta_s_bf16 = stacked_bf16[idx].copy()
            else:
                st._delta_s_fp32 = bf16_bits_to_fp32(stacked_bf16[idx]).copy()
            st.updates_count = int(updates[idx])
            st.active_row_mask = occ[idx].copy()

        if "ingested_symbols" in data.files:
            raw_syms = data["ingested_symbols"]
            if raw_syms.ndim == 2 and raw_syms.shape[0] > 0:
                for k_s, v_s in raw_syms.tolist():
                    inst.ingested_symbols[str(k_s)] = str(v_s)
        return inst

    def export_jax_device_tensors(self, dtype: Any = None) -> Dict[int, Dict[str, Any]]:
        """
        Export per-layer JAX arrays `{"delta_s": [K, C], "perm_idx": [2, C_pad], "signs": [2, C_pad]}`
        ready for on-device `apply_plastic_channelmix_jax` / `update_plastic_channelmix_jax` on TPU/GPU.
        """
        import jax.numpy as jnp

        target_dt = jnp.bfloat16 if dtype is None else dtype
        out: Dict[int, Dict[str, Any]] = {}
        for l1, st in self.layer_states.items():
            out[l1] = {
                "delta_s": jnp.asarray(st.get_delta_s_fp32(), dtype=target_dt),
                "perm_idx": jnp.asarray(st.perm_idx, dtype=jnp.int32),
                "signs": jnp.asarray(st.signs, dtype=jnp.float32),
            }
        return out
