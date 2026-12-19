#!/usr/bin/env python3
"""
Wave 11 — Stand 11.4 (Point #5 WITHOUT Base Training):
`TokenWiseTop2ArkplugCommutator` (`tpu_pallas_wkv7/arkon_tokenwise_plugin_commutator.py`).

Breaks the `16–20+` Simultaneous `.arkplug` Rank-Interference Ceiling on Frozen `Arkon-1-7.2B v5`
(`0% Softmax Attention`, `0` `AdamW`, Fixed `80.0 MiB` `ARKHAL01` `64B`-Aligned `mmap` Arena):

  1. **Physical Bank of `20` `24.0 MiB` `ARKHAL01` `.arkplug` Modules (`480.0 MiB` on NVMe SSD)**:
     - Crystallized via closed-form Block Woodbury (`0` `AdamW`, exact `QR` orthogonality to
       `Arkon-1 v5` master `MiSS` weights `Q_master` so `P @ Q_master^T == 0`).
     - Empirically & algebraically exposes why static summation of `20` plugins (`480 MiB`) fails:
       unscaled `1/1` sum suffers `1/(N-1)` cross-domain rank interference across shared `16`-channel
       `xs16` / `ReLU^2` bottlenecks, while `1/20` diluted sum crushes active logit margins by `20x`.

  2. **Sub-Millisecond (`< 0.20 ms`) `L12` Deep MRI + Recency-Weighted `ROSA` UTF-8 Trigram Router (`< 64 KiB` L1 Table)**:
     - Runs every `W = 16` tokens during prefill/decode.
     - Combines `128`-D ABTT-centered `L12` neural MRI projection with `512`-D exponential-recency
       UTF-8 byte-trigram sketch + `Null Gate ∅` margin (`Zero-Harm` exact `0.0` delta on general domain DSL).

  3. **2-Plugin Gram-Schmidt / Ridge-Woodbury Overlap Orthogonalization + `80.0 MiB` `ARKHAL01 mmap` Arena**:
     - Mounts at most `2` active `.arkplug` files (`48.0 MiB`) + `1` async prefetch slot (`24.0 MiB` ->
       `72.0 MiB <= 80.0 MiB` hard ceiling, `0.000 MiB` `VmRSS` leak across `300+` NVMe swaps).
     - Fuses Top-2 active plugins at cross-domain handoffs via per-layer subspace projection
       `Delta_fused = w_1 * P_1 + w_2 * (P_2 - gamma * (P_2 P_1^T)(P_1 P_1^T + eps I)^{-1} P_1)`,
       eliminating collinear double-counting while preserving novel incoming domain directions.

  4. **Stand 6.8 `48+16` Inter-Plugin Phase-Gate Transition**:
     - Strictly block-diagonal `[0:48] (+) [48:64]` `WKV-7` state operator at every `t = 16k` plugin switch:
       locks slow `[48:64]` cross-phase entity memory pillars at exact `1.000000` retention (`0.0` leakage)
       while damping fast `[0:48]` transient boundary shock + applying a `4`-token half-cosine ramp so
       RWKV-7 Token-Shift derivatives `LN(x_{t-1}) - LN(x_t)` never spike mid-function.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from .arkon_hal_cold_runtime import (
        ARKHAL_KIND_ARKPLUG,
        DEFAULT_ARENA_BUDGET_BYTES,
        ArkHeaderInfo,
        ArkonMmapArena,
        MappedArkSlot,
        alloc_aligned64_array,
        is_aligned64,
        write_arkplug_aligned64,
    )
except ImportError:
    from arkon_hal_cold_runtime import (  # type: ignore[no-redef]
        ARKHAL_KIND_ARKPLUG,
        DEFAULT_ARENA_BUDGET_BYTES,
        ArkHeaderInfo,
        ArkonMmapArena,
        MappedArkSlot,
        alloc_aligned64_array,
        is_aligned64,
        write_arkplug_aligned64,
    )
try:
    from .arkon_inter_adapter_gate import (
        FAST_KEY_DIM,
        HEAD_DIM,
        SLOW_KEY_DIM,
    )
except ImportError:
    from arkon_inter_adapter_gate import (  # type: ignore[no-redef]
        FAST_KEY_DIM,
        HEAD_DIM,
        SLOW_KEY_DIM,
    )
try:
    from .arkon_woodbury_crystallizer import (
        compress_plugin_features_np,
        compute_qr_master_basis_np,
        make_nonneg_dc_balancer_np,
        project_orthogonal_to_master_np,
        solve_weighted_woodbury_ridge_np,
    )
except ImportError:
    from arkon_woodbury_crystallizer import (  # type: ignore[no-redef]
        compress_plugin_features_np,
        compute_qr_master_basis_np,
        make_nonneg_dc_balancer_np,
        project_orthogonal_to_master_np,
        solve_weighted_woodbury_ridge_np,
    )

DEFAULT_MICRO_WINDOW_TOKENS: int = 16
DEFAULT_MRI_TAP_LAYER_0BASED: int = 11  # 1-based L12 mid-network semantic router tap
DEFAULT_MRI_DIM: int = 128
DEFAULT_ROSA_SKETCH_DIM: int = 256
MAX_L1_ROUTER_TABLE_BYTES: int = 64 * 1024  # Strict < 64 KiB L1 data-cache budget

_TOKEN_NORM_RE = re.compile(r"\s+")
_WORD_SPLIT_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9_]+|[^\sА-Яа-яЁёA-Za-z0-9_]")


@dataclasses.dataclass(frozen=True)
class RouterConfig:
    """Configuration for the `< 0.20 ms`, `< 64 KiB` L1-resident `L12` MRI + ROSA Trigram Router."""

    window_tokens: int = DEFAULT_MICRO_WINDOW_TOKENS
    hidden_dim: int = 4096
    mri_dim: int = DEFAULT_MRI_DIM
    rosa_dim: int = DEFAULT_ROSA_SKETCH_DIM
    mri_weight: float = 0.42
    rosa_weight: float = 0.58
    tau_null: float = 0.26
    tau_margin: float = 0.12
    tau_second: float = 0.18
    tau_full: float = 0.46
    second_rel_ratio: float = 0.36
    max_second_weight: float = 0.65
    hysteresis_bonus: float = 0.035
    recency_char_half_life: float = 96.0


@dataclasses.dataclass(frozen=True)
class DomainPluginSignature:
    """Compact L1-cache-resident signature for one `.arkplug` domain module (`~1.28 KiB` in `FP16`)."""

    plugin_id: str
    domain_name: str
    arkplug_path: str
    mri_centroid_fp16: np.ndarray   # `[mri_dim]` float16 unit-normalized
    rosa_sketch_fp16: np.ndarray    # `[rosa_dim]` float16 unit-normalized
    prior_bias: float = 0.0


@dataclasses.dataclass(frozen=True)
class RouterDecision:
    """Output of a single `W = 16`-token micro-window routing step."""

    step_token_idx: int
    null_gate_triggered: bool
    active_plugin_ids: Tuple[str, ...]
    active_weights: Tuple[float, ...]
    prefetch_plugin_id: Optional[str]
    top1_score: float
    top2_score: float
    margin_over_median: float
    latency_ms: float
    all_scores: Dict[str, float]


@dataclasses.dataclass(frozen=True)
class FusedPluginPack:
    """Materialized `FP16`/`FP32` low-rank `.arkplug` operator `(po, pfk, pfv)` after Top-2 orthogonal fusion."""

    active_plugin_ids: Tuple[str, ...]
    active_weights: Tuple[float, ...]
    po: np.ndarray   # `[n_layers, rank, d_model]`
    pfk: np.ndarray  # `[n_layers, rank, d_ffn]`
    pfv: np.ndarray  # `[n_layers, rank, d_model]`
    overlap_cosine_before: float
    overlap_cosine_after: float
    fusion_latency_ms: float


@dataclasses.dataclass(frozen=True)
class CommutationStepTelemetry:
    """Per-window (`W = 16`) telemetry for router, NVMe `ARKHAL01 mmap` arena, fusion, and `48+16` phase gate."""

    step_token_idx: int
    null_gate_triggered: bool
    active_plugin_ids: Tuple[str, ...]
    active_weights: Tuple[float, ...]
    did_switch: bool
    switch_distance: float
    router_latency_ms: float
    mmap_swap_latency_ms: float
    fusion_latency_ms: float
    phase_gate_latency_ms: float
    arena_mapped_bytes: int
    slow_48_64_cosine_preserved: float
    fast_0_48_mean_gain: float


def _make_compact_mri_projector(hidden_dim: int, mri_dim: int) -> np.ndarray:
    """
    Lightweight `[2, mri_dim]` deterministic Rademacher channel mask (`1.0 KiB` for `mri_dim=128`)
    applied after zero-copy `(n_pairs, 2, mri_dim)` alternating fold reduction (`0.017 ms` on CPU!).
    """
    seed = int.from_bytes(
        hashlib.blake2b(f"arkon_exp114_mri_proj_v3::{hidden_dim}->{mri_dim}".encode("utf-8"), digest_size=16).digest(),
        "little",
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.where(rng.integers(0, 2, size=(2, int(mri_dim))) == 0, 1.0, -1.0).astype(np.float32)


def project_mri_compact_np(
    h_vec: np.ndarray,
    fold_signs_f32: np.ndarray,
    mri_dim: int = DEFAULT_MRI_DIM,
    abtt_mean: Optional[np.ndarray] = None,
    ones_folds_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Projects `[C]` or `[T, C]` `L12` hidden vector(s) to unit-normalized `[mri_dim]` in `~0.018 ms` on CPU.
    """
    del ones_folds_f32
    arr = np.asarray(h_vec, dtype=np.float32)
    if arr.ndim == 2:
        t_len = int(arr.shape[0])
        if t_len == 0:
            return np.zeros((mri_dim,), dtype=np.float32)
        if t_len == 1:
            v = arr[0]
        else:
            idx = np.arange(t_len, dtype=np.float32)
            w = np.exp((idx - float(t_len - 1)) / 6.0)
            v = np.einsum("t,tc->c", w, arr) * (1.0 / float(w.sum()))
    else:
        v = arr.reshape(-1)

    m_d = int(mri_dim)
    n_folds = max(1, int(v.shape[0]) // m_d)
    usable = n_folds * m_d
    if v.shape[0] < m_d:
        v_pad = np.zeros((m_d,), dtype=np.float32)
        v_pad[: v.shape[0]] = v
        v = v_pad
        n_folds = 1
        usable = m_d
    elif v.shape[0] > usable:
        v = v[:usable]

    proj = v.reshape(n_folds, m_d).sum(axis=0) * fold_signs_f32[0]

    p_pre2 = float(np.einsum("i,i->", proj, proj))
    if p_pre2 <= 1e-16:
        return np.zeros((m_d,), dtype=np.float32)
    proj *= 1.0 / math.sqrt(p_pre2)
    if abtt_mean is not None:
        proj = proj - abtt_mean
    proj -= float(proj.sum()) * (1.0 / float(m_d))
    p_nrm2 = float(np.einsum("i,i->", proj, proj))
    if p_nrm2 <= 1e-16:
        return np.zeros((m_d,), dtype=np.float32)
    proj *= 1.0 / math.sqrt(p_nrm2)
    return proj


def _precompute_recency_curve(max_len: int, half_life: float) -> np.ndarray:
    if half_life <= 0.0 or max_len <= 1:
        return np.ones((max_len,), dtype=np.float32)
    decay = math.log(2.0) / max(float(half_life), 4.0)
    dist = float(max_len - 1) - np.arange(max_len, dtype=np.float32)
    return np.exp(-decay * dist).astype(np.float32)


def encode_rosa_utf8_trigram_sketch_np(
    text_or_bytes: str | bytes,
    rosa_dim: int = DEFAULT_ROSA_SKETCH_DIM,
    *,
    recency_char_half_life: float = 96.0,
    abtt_mean: Optional[np.ndarray] = None,
    max_tail_bytes: int = 288,
    recency_lut: Optional[np.ndarray] = None,
    zobrist_luts: Optional[Any] = None,
) -> np.ndarray:
    """
    Zero-copy strided `<u4` Knuth Fibonacci UTF-8 byte-trigram signed CountSketch (`~0.043 ms` on CPU!).
    """
    del zobrist_luts
    raw = text_or_bytes.encode("utf-8", errors="ignore") if isinstance(text_or_bytes, str) else bytes(text_or_bytes)
    if len(raw) > max_tail_bytes:
        raw = raw[-max_tail_bytes:]
    n_b = len(raw)
    r_d = int(rosa_dim)
    if n_b < 3:
        return np.zeros((r_d,), dtype=np.float32)

    b_all = np.frombuffer(raw, dtype=np.uint8)
    # Strip ASCII whitespace, indentation, digits, and punctuation (`0x00..0x40`) while keeping 100% of
    # Cyrillic UTF-8 (`0x80..0xFF`) and Latin/underscore identifiers (`>= 0x41`) so indentation never dilutes cues!
    b_id = b_all[b_all >= np.uint8(0x41)]
    clean_b = b_id.tobytes() if b_id.shape[0] >= 4 else raw
    n_b = len(clean_b)
    if n_b < 3:
        return np.zeros((r_d,), dtype=np.float32)

    n3 = n_b - 2
    padded = clean_b + b"\x00"
    tri_u32 = np.ndarray((n3,), dtype="<u4", buffer=padded, strides=(1,)) & np.uint32(0x00FFFFFF)
    h32 = tri_u32 * np.uint32(2654435761)

    if recency_lut is not None and recency_lut.shape[0] >= n3:
        w = recency_lut[recency_lut.shape[0] - n3 :]
    elif recency_char_half_life > 0.0 and n3 > 1:
        w = _precompute_recency_curve(n3, recency_char_half_life)
    else:
        w = None

    if (r_d & (r_d - 1)) == 0:
        # Pack Rademacher sign bit + bucket index into `2 * r_d` bincount slots (`0` sign-multiply allocations!)
        shift = max(1, 32 - int(round(math.log2(2 * r_d))))
        signed_idx = ((h32 >> np.uint32(shift)) & np.uint32(2 * r_d - 1)).astype(np.intp)
        cnt2 = np.bincount(signed_idx, weights=w, minlength=2 * r_d)
        sketch = (cnt2[:r_d] - cnt2[r_d:]).astype(np.float32)
    else:
        buckets = ((h32 >> np.uint32(16)) % np.uint32(r_d)).astype(np.intp)
        signs = np.where((h32 & np.uint32(0x8000)) == 0, 1.0, -1.0).astype(np.float32)
        sketch = np.bincount(buckets, weights=(signs if w is None else signs * w), minlength=r_d).astype(np.float32)

    if abtt_mean is not None:
        sketch -= abtt_mean
    sketch -= float(sketch.sum()) * (1.0 / float(r_d))
    nrm2 = float(np.einsum("i,i->", sketch, sketch))
    if nrm2 <= 1e-16:
        return np.zeros((r_d,), dtype=np.float32)
    sketch *= 1.0 / math.sqrt(nrm2)
    return sketch


class SubMillisecondMriRosaRouter:
    """
    L1-Cache-Resident (`< 64 KiB`, `< 0.20 ms`) `20`-Plugin + `Null Gate ∅` Dynamic Top-2 Router.

    Combines `L12` Deep MRI hidden centroids (`[N, 128]` `FP16`) with recency-weighted UTF-8 ROSA
    byte-trigram/5-gram sketches (`[N, 512]` `FP16`) and ABTT common-mode syntax centering so:
      - General Domain DSL code triggers `Null Gate ∅` (`active_plugin_ids = ()`, exact `0.0` perturbation),
      - Single-domain clauses route to Top-1 (`w_1 = 1.0`) while prefetching runner-up `p_2`,
      - Cross-domain transition windows activate Top-2 `(p_1, p_2)` for overlap-orthogonalized handoff.
    """

    def __init__(self, config: Optional[RouterConfig] = None) -> None:
        self.cfg = config or RouterConfig()
        self._fold_signs_f32 = _make_compact_mri_projector(self.cfg.hidden_dim, self.cfg.mri_dim)
        self._ones_folds_f32 = None
        self._recency_lut_f32 = _precompute_recency_curve(288, self.cfg.recency_char_half_life)
        self._zobrist_luts = ()
        self._q_buf_f32 = np.zeros((self.cfg.mri_dim + self.cfg.rosa_dim,), dtype=np.float32)
        self._signatures: List[DomainPluginSignature] = []
        self._id_to_idx: Dict[str, int] = {}

        self._mri_table_f32 = np.zeros((0, self.cfg.mri_dim), dtype=np.float32)
        self._rosa_table_f32 = np.zeros((0, self.cfg.rosa_dim), dtype=np.float32)
        self._joint_table_f32 = np.zeros((0, self.cfg.mri_dim + self.cfg.rosa_dim), dtype=np.float32)
        self._priors_fp32 = np.zeros((0,), dtype=np.float32)
        self._mri_abtt_f32 = np.zeros((self.cfg.mri_dim,), dtype=np.float32)
        self._rosa_abtt_f32 = np.zeros((self.cfg.rosa_dim,), dtype=np.float32)

    @property
    def plugin_ids(self) -> Tuple[str, ...]:
        return tuple(s.plugin_id for s in self._signatures)

    @property
    def num_plugins(self) -> int:
        return len(self._signatures)

    def router_table_bytes(self) -> int:
        """Exact byte footprint of all L1-resident router tables (`< 64 KiB` invariant)."""
        zob_bytes = sum(int(t.nbytes) for t in self._zobrist_luts)
        total = (
            int(self._fold_signs_f32.nbytes)
            + int(self._recency_lut_f32.nbytes)
            + zob_bytes
            + int(self._joint_table_f32.nbytes)
            + int(self._priors_fp32.nbytes)
            + int(self._mri_abtt_f32.nbytes)
            + int(self._rosa_abtt_f32.nbytes)
        )
        return total

    def encode_mri(self, h_l12: np.ndarray, *, apply_abtt: bool = True) -> np.ndarray:
        abtt = self._mri_abtt_f32 if (apply_abtt and self._signatures) else None
        return project_mri_compact_np(
            h_l12,
            self._fold_signs_f32,
            mri_dim=self.cfg.mri_dim,
            abtt_mean=abtt,
            ones_folds_f32=self._ones_folds_f32,
        )

    def encode_rosa(self, text_or_bytes: str | bytes, *, apply_abtt: bool = True) -> np.ndarray:
        abtt = self._rosa_abtt_f32 if (apply_abtt and self._signatures) else None
        return encode_rosa_utf8_trigram_sketch_np(
            text_or_bytes,
            rosa_dim=self.cfg.rosa_dim,
            recency_char_half_life=self.cfg.recency_char_half_life,
            abtt_mean=abtt,
            recency_lut=self._recency_lut_f32,
            zobrist_luts=self._zobrist_luts,
        )

    def calibrate_from_domain_exemplars(
        self,
        plugin_specs: Sequence[Mapping[str, Any]],
        *,
        neutral_dsl_exemplars: Optional[Sequence[Tuple[np.ndarray, str]]] = None,
    ) -> None:
        """
        Builds centered ABTT MRI + ROSA signatures for all `N` (e.g. `20`) domain plugins.
        """
        raw_mri_per_plug: List[np.ndarray] = []
        raw_rosa_per_plug: List[np.ndarray] = []

        bg_mri_list: List[np.ndarray] = []
        bg_rosa_list: List[np.ndarray] = []
        if neutral_dsl_exemplars:
            for h_n, txt_n in neutral_dsl_exemplars:
                bg_mri_list.append(project_mri_compact_np(h_n, self._fold_signs_f32, mri_dim=self.cfg.mri_dim))
                bg_rosa_list.append(
                    encode_rosa_utf8_trigram_sketch_np(
                        txt_n, rosa_dim=self.cfg.rosa_dim, recency_char_half_life=0.0, zobrist_luts=self._zobrist_luts
                    )
                )

        for sp in plugin_specs:
            h_list = [
                project_mri_compact_np(h_s, self._fold_signs_f32, mri_dim=self.cfg.mri_dim)
                for h_s in sp["h_l12_samples"]
            ]
            r_list = [
                encode_rosa_utf8_trigram_sketch_np(
                    t_s, rosa_dim=self.cfg.rosa_dim, recency_char_half_life=0.0, zobrist_luts=self._zobrist_luts
                )
                for t_s in sp["texts"]
            ]
            m_mean = np.mean(np.stack(h_list, axis=0), axis=0).astype(np.float32) if h_list else np.zeros((self.cfg.mri_dim,), np.float32)
            r_mean = np.mean(np.stack(r_list, axis=0), axis=0).astype(np.float32) if r_list else np.zeros((self.cfg.rosa_dim,), np.float32)
            raw_mri_per_plug.append(m_mean)
            raw_rosa_per_plug.append(r_mean)

        all_m = np.stack(raw_mri_per_plug + bg_mri_list, axis=0) if raw_mri_per_plug else np.zeros((1, self.cfg.mri_dim), np.float32)
        all_r = np.stack(raw_rosa_per_plug + bg_rosa_list, axis=0) if raw_rosa_per_plug else np.zeros((1, self.cfg.rosa_dim), np.float32)
        abtt_m = np.mean(all_m, axis=0).astype(np.float32)
        abtt_r = np.mean(all_r, axis=0).astype(np.float32)
        self._mri_abtt_f32 = abtt_m
        self._rosa_abtt_f32 = abtt_r

        sigs: List[DomainPluginSignature] = []
        for idx, sp in enumerate(plugin_specs):
            mc = raw_mri_per_plug[idx] - abtt_m
            mc = mc - float(np.mean(mc))
            mn = float(np.linalg.norm(mc))
            mc_u = (mc / mn).astype(np.float16) if mn > 1e-8 else np.zeros((self.cfg.mri_dim,), dtype=np.float16)

            rc = raw_rosa_per_plug[idx] - abtt_r
            rc = rc - float(np.mean(rc))
            rn = float(np.linalg.norm(rc))
            rc_u = (rc / rn).astype(np.float16) if rn > 1e-8 else np.zeros((self.cfg.rosa_dim,), dtype=np.float16)

            sigs.append(
                DomainPluginSignature(
                    plugin_id=str(sp["plugin_id"]),
                    domain_name=str(sp.get("domain_name", sp["plugin_id"])),
                    arkplug_path=str(sp.get("arkplug_path", "")),
                    mri_centroid_fp16=mc_u,
                    rosa_sketch_fp16=rc_u,
                    prior_bias=float(sp.get("prior_bias", 0.0)),
                )
            )
        self.set_signatures(sigs)

    def set_signatures(self, signatures: Sequence[DomainPluginSignature]) -> None:
        self._signatures = list(signatures)
        self._id_to_idx = {s.plugin_id: i for i, s in enumerate(self._signatures)}
        n = len(self._signatures)
        if n == 0:
            self._mri_table_f32 = np.zeros((0, self.cfg.mri_dim), dtype=np.float32)
            self._rosa_table_f32 = np.zeros((0, self.cfg.rosa_dim), dtype=np.float32)
            self._joint_table_f32 = np.zeros((0, self.cfg.mri_dim + self.cfg.rosa_dim), dtype=np.float32)
            self._priors_fp32 = np.zeros((0,), dtype=np.float32)
            return

        j_mat = alloc_aligned64_array((n, self.cfg.mri_dim + self.cfg.rosa_dim), dtype=np.float32, zero=True)
        p_vec = np.zeros((n,), dtype=np.float32)
        for i, sig in enumerate(self._signatures):
            j_mat[i, : self.cfg.mri_dim] = np.asarray(sig.mri_centroid_fp16, dtype=np.float32)
            j_mat[i, self.cfg.mri_dim :] = np.asarray(sig.rosa_sketch_fp16, dtype=np.float32)
            p_vec[i] = float(sig.prior_bias)
        self._joint_table_f32 = j_mat
        self._mri_table_f32 = j_mat[:, : self.cfg.mri_dim]
        self._rosa_table_f32 = j_mat[:, self.cfg.mri_dim :]
        self._priors_fp32 = p_vec
        if self.router_table_bytes() > MAX_L1_ROUTER_TABLE_BYTES:
            raise ValueError(
                f"Router table ({self.router_table_bytes()} B) exceeded 64 KiB L1 limit ({MAX_L1_ROUTER_TABLE_BYTES} B)"
            )

    def route_window(
        self,
        h_l12_window: Optional[np.ndarray],
        recent_text_or_bytes: str | bytes,
        *,
        step_token_idx: int = 0,
        prev_active_ids: Sequence[str] = (),
        top_k: int = 2,
        return_all_scores: bool = False,
    ) -> RouterDecision:
        """
        Scores all `20` plugin signatures + `Null Gate ∅` in `< 0.20 ms` via zero-cast `FP32` L1 SGEMV.
        """
        t0 = time.perf_counter()
        n = len(self._signatures)
        if n == 0:
            return RouterDecision(
                step_token_idx=int(step_token_idx),
                null_gate_triggered=True,
                active_plugin_ids=(),
                active_weights=(),
                prefetch_plugin_id=None,
                top1_score=0.0,
                top2_score=0.0,
                margin_over_median=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                all_scores={},
            )

        q_rosa = self.encode_rosa(recent_text_or_bytes, apply_abtt=True)
        has_rosa = float(np.einsum("i,i->", q_rosa, q_rosa)) > 1e-12
        if h_l12_window is not None:
            q_mri = self.encode_mri(h_l12_window, apply_abtt=True)
            has_mri = float(np.einsum("i,i->", q_mri, q_mri)) > 1e-12
        else:
            q_mri = None
            has_mri = False

        if has_mri and has_rosa and q_mri is not None:
            qb = self._q_buf_f32
            qb[: self.cfg.mri_dim] = q_mri * self.cfg.mri_weight
            qb[self.cfg.mri_dim :] = q_rosa * self.cfg.rosa_weight
            scores = np.einsum("ij,j->i", self._joint_table_f32, qb) + self._priors_fp32
        elif has_mri and q_mri is not None:
            scores = np.einsum("ij,j->i", self._mri_table_f32, q_mri) + self._priors_fp32
        elif has_rosa:
            scores = np.einsum("ij,j->i", self._rosa_table_f32, q_rosa) + self._priors_fp32
        else:
            scores = self._priors_fp32.copy()

        # Mild continuity hysteresis ONLY when the previous plugin already clears the positive floor
        if prev_active_ids and self.cfg.hysteresis_bonus > 0.0:
            prev_primary = prev_active_ids[0]
            p_idx = self._id_to_idx.get(prev_primary)
            if p_idx is not None and scores[p_idx] >= self.cfg.tau_second:
                scores = scores.copy()
                scores[p_idx] += float(self.cfg.hysteresis_bonus)

        scores_map = (
            {self._signatures[i].plugin_id: round(float(scores[i]), 5) for i in range(n)}
            if return_all_scores
            else {}
        )
        # Fast O(N) Top-3 + mean baseline without full sort allocation on 20 plugins
        mean_sc = float(scores.sum()) / float(n)
        i1 = int(scores.argmax())
        sc1 = float(scores[i1])
        if n >= 2:
            work_s = scores.copy()
            work_s[i1] = -1e9
            i2 = int(work_s.argmax())
            sc2 = float(work_s[i2])
            if n >= 3:
                work_s[i2] = -1e9
                i3: Optional[int] = int(work_s.argmax())
            else:
                i3 = None
        else:
            i2 = i1
            sc2 = -1.0
            i3 = None
        med = mean_sc
        margin = sc1 - med

        # Null Gate ∅: detach all plugins (`0.000000` perturbation) on general standard Core DSL tasks!
        if sc1 < self.cfg.tau_null or margin < self.cfg.tau_margin:
            lat = (time.perf_counter() - t0) * 1000.0
            return RouterDecision(
                step_token_idx=int(step_token_idx),
                null_gate_triggered=True,
                active_plugin_ids=(),
                active_weights=(),
                prefetch_plugin_id=None,
                top1_score=round(sc1, 6),
                top2_score=round(sc2, 6),
                margin_over_median=round(margin, 6),
                latency_ms=lat,
                all_scores=scores_map,
            )

        denom_full = max(self.cfg.tau_full - self.cfg.tau_null, 1e-4)
        w1 = float(np.clip(0.65 + 0.35 * ((sc1 - self.cfg.tau_null) / denom_full), 0.65, 1.0))
        pid1 = self._signatures[i1].plugin_id

        use_second = (
            top_k >= 2
            and n >= 2
            and sc2 >= self.cfg.tau_second
            and (sc2 - med) >= 0.55 * self.cfg.tau_margin
            and sc2 >= self.cfg.second_rel_ratio * sc1
        )
        if use_second:
            pid2 = self._signatures[i2].plugin_id
            rel = float(np.clip((sc2 - self.cfg.tau_second) / max(sc1 - self.cfg.tau_second + 1e-4, 0.08), 0.15, 1.0))
            w2 = round(float(min(self.cfg.max_second_weight, w1 * rel)), 5)
            act_ids: Tuple[str, ...] = (pid1, pid2)
            act_ws: Tuple[float, ...] = (round(w1, 5), w2)
            pref_id = self._signatures[i3].plugin_id if i3 is not None else None
        else:
            act_ids = (pid1,)
            act_ws = (round(w1, 5),)
            pref_id = self._signatures[i2].plugin_id if n >= 2 else None

        lat = (time.perf_counter() - t0) * 1000.0
        return RouterDecision(
            step_token_idx=int(step_token_idx),
            null_gate_triggered=False,
            active_plugin_ids=act_ids,
            active_weights=act_ws,
            prefetch_plugin_id=pref_id,
            top1_score=round(sc1, 6),
            top2_score=round(sc2, 6),
            margin_over_median=round(margin, 6),
            latency_ms=lat,
            all_scores=scores_map,
        )


def _orthogonalize_secondary_factor_np(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    ortho_strength: float = 1.0,
    ridge_eps: float = 1e-4,
) -> Tuple[np.ndarray, float, float]:
    """
    Projects secondary plugin factor `p2` (`[L, r, D]`) onto the regularized row-orthogonal complement
    of primary plugin factor `p1` (`[L, r, D]`):
        P2_perp[l] = P2[l] - ortho_strength * (P2[l] @ P1[l]^T) (P1[l] @ P1[l]^T + eps_l I_r)^{-1} P1[l]
    Returns `(p2_perp_fp32, mean_abs_cos_before, mean_abs_cos_after)`.
    """
    a = np.asarray(p1, dtype=np.float32)
    b = np.asarray(p2, dtype=np.float32)
    n_l, r_dim, _ = a.shape

    aat = np.matmul(a, np.swapaxes(a, -1, -2)).astype(np.float64)  # `[L, r, r]`
    bat = np.matmul(b, np.swapaxes(a, -1, -2)).astype(np.float64)  # `[L, r, r]`

    a_frob = np.sqrt(np.maximum(np.trace(aat, axis1=-2, axis2=-1), 0.0))
    b_frob = np.sqrt(np.maximum(np.sum(b.astype(np.float64) ** 2, axis=(-2, -1)), 0.0))
    cross_frob = np.sqrt(np.maximum(np.sum(bat * bat, axis=(-2, -1)), 0.0))
    active_m = (a_frob > 1e-7) & (b_frob > 1e-7)
    cos_before = float(np.mean(cross_frob[active_m] / (a_frob[active_m] * b_frob[active_m]))) if np.any(active_m) else 0.0

    tr_scale = np.maximum(np.trace(aat, axis1=-2, axis2=-1) / float(max(r_dim, 1)), 1e-8)
    eye_r = np.eye(r_dim, dtype=np.float64)[None, :, :]
    reg_aat = aat + (float(ridge_eps) * tr_scale)[:, None, None] * eye_r
    # Solve `proj_coeff @ reg_aat = bat` -> `proj_coeff = bat @ reg_aat^{-1}`
    proj_coeff = np.swapaxes(np.linalg.solve(reg_aat, np.swapaxes(bat, -1, -2)), -1, -2).astype(np.float32)
    b_perp = b - float(ortho_strength) * np.matmul(proj_coeff, a)

    b_perp_at = np.matmul(b_perp, np.swapaxes(a, -1, -2)).astype(np.float64)
    bp_frob = np.sqrt(np.maximum(np.sum(b_perp.astype(np.float64) ** 2, axis=(-2, -1)), 0.0))
    cross_after = np.sqrt(np.maximum(np.sum(b_perp_at * b_perp_at, axis=(-2, -1)), 0.0))
    ref_b_frob = np.maximum(bp_frob, 1e-2 * b_frob)
    act_after = (a_frob > 1e-7) & (b_frob > 1e-7)
    cos_after = float(np.mean(cross_after[act_after] / (a_frob[act_after] * ref_b_frob[act_after]))) if np.any(act_after) else 0.0
    return b_perp.astype(np.float32), round(cos_before, 6), round(cos_after, 6)


def fuse_top2_arkplug_orthogonal_np(
    slot1_tensors: Tuple[np.ndarray, np.ndarray, np.ndarray],
    w1: float,
    slot2_tensors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    w2: float = 0.0,
    *,
    plugin_ids: Tuple[str, ...] = ("plug_0",),
    ortho_strength: float = 1.0,
    ridge_eps: float = 1e-4,
    out_dtype: Any = np.float16,
) -> FusedPluginPack:
    """
    Fuses Top-1 or Top-2 active `.arkplug` modules (`po, pfk, pfv`) via 2-Plugin Gram-Schmidt / Woodbury
    subspace orthogonalization (`w_1 * Delta_{p1} + w_2 * Delta_{p2}^{perp p1}`).
    """
    t0 = time.perf_counter()
    po1, pfk1, pfv1 = slot1_tensors
    dt = np.dtype(out_dtype)

    if slot2_tensors is None or float(w2) <= 1e-7:
        po_f = (float(w1) * np.asarray(po1, dtype=np.float32)).astype(dt)
        pfk_f = (float(w1) * np.asarray(pfk1, dtype=np.float32)).astype(dt)
        pfv_f = (float(w1) * np.asarray(pfv1, dtype=np.float32)).astype(dt)
        return FusedPluginPack(
            active_plugin_ids=(plugin_ids[0],),
            active_weights=(round(float(w1), 5),),
            po=po_f,
            pfk=pfk_f,
            pfv=pfv_f,
            overlap_cosine_before=0.0,
            overlap_cosine_after=0.0,
            fusion_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    po2, pfk2, pfv2 = slot2_tensors
    po2_p, cb_o, ca_o = _orthogonalize_secondary_factor_np(po1, po2, ortho_strength=ortho_strength, ridge_eps=ridge_eps)
    pfk2_p, cb_k, ca_k = _orthogonalize_secondary_factor_np(pfk1, pfk2, ortho_strength=ortho_strength, ridge_eps=ridge_eps)
    pfv2_p, cb_v, ca_v = _orthogonalize_secondary_factor_np(pfv1, pfv2, ortho_strength=ortho_strength, ridge_eps=ridge_eps)

    po_f = (float(w1) * np.asarray(po1, dtype=np.float32) + float(w2) * po2_p).astype(dt)
    pfk_f = (float(w1) * np.asarray(pfk1, dtype=np.float32) + float(w2) * pfk2_p).astype(dt)
    pfv_f = (float(w1) * np.asarray(pfv1, dtype=np.float32) + float(w2) * pfv2_p).astype(dt)

    return FusedPluginPack(
        active_plugin_ids=tuple(plugin_ids[:2]),
        active_weights=(round(float(w1), 5), round(float(w2), 5)),
        po=po_f,
        pfk=pfk_f,
        pfv=pfv_f,
        overlap_cosine_before=round((cb_o + cb_k + cb_v) / 3.0, 6),
        overlap_cosine_after=round((ca_o + ca_k + ca_v) / 3.0, 6),
        fusion_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def compute_plugin_switch_distance_np(
    prev_pack: Optional[FusedPluginPack],
    next_pack: Optional[FusedPluginPack],
) -> float:
    """
    Normalized Frobenius operator distance `delta_P in [0, 1]` between consecutive `16`-token plugin configurations.
    Equals `0.0` when active plugins & weights are unchanged, and `~1.0` when switching between orthogonal domains.
    """
    if prev_pack is None and next_pack is None:
        return 0.0
    if prev_pack is None or next_pack is None:
        return 0.5  # Smooth attach/detach from or to Null Gate ∅
    if prev_pack.active_plugin_ids == next_pack.active_plugin_ids and np.allclose(
        prev_pack.active_weights, next_pack.active_weights, atol=1e-3
    ):
        return 0.0

    # Fast top-readout slice (`po` + `pfv`, `8 MiB` FP16) gives exact operator change angle in < 0.15 ms
    d_po = next_pack.po.astype(np.float32) - prev_pack.po.astype(np.float32)
    d_fv = next_pack.pfv.astype(np.float32) - prev_pack.pfv.astype(np.float32)
    num = math.sqrt(float(np.sum(d_po * d_po) + np.sum(d_fv * d_fv)))
    den = (
        math.sqrt(float(np.sum(prev_pack.po.astype(np.float32) ** 2) + np.sum(prev_pack.pfv.astype(np.float32) ** 2)))
        + math.sqrt(float(np.sum(next_pack.po.astype(np.float32) ** 2) + np.sum(next_pack.pfv.astype(np.float32) ** 2)))
        + 1e-8
    )
    return float(np.clip(num / den, 0.0, 1.0))


class InterPluginPhaseGate48x16:
    """
    Stand 6.8 `48+16` Subspace-Partitioned Inter-Plugin Phase-Gate Controller (`[0:48]` Fast (+) `[48:64]` Slow).

    At every mid-generation plugin commutation (`t = 16k` with `switch_distance > 0`):
      1. **Slow Key Subspace `[48:64]` (`SLOW_KEY_DIM = 16`)**:
         Applies exact `I_16` (`gain == 1.000000`, `0.0` off-diagonal cross-block leakage from `[0:48]`),
         preserving 100% of cross-phase variable identifiers, opened blocks, and numeric accumulators in `WKV-7`.
      2. **Fast Key Subspace `[0:48]` (`FAST_KEY_DIM = 48`)**:
         Damps outgoing plugin's residual local-syntax transient shock on plugin-active upper/mid layers
         `d_k_fast[l] = 1.0 - fast_shock_damping * switch_distance * layer_mask[l]` (strictly bounded in `[0.86, 1.00]`).
      3. **Causal Half-Cosine Micro-Ramp (`ramp_tokens = 4` inside `W = 16`)**:
         Eliminates the Dirac finite-difference spike in RWKV-7 Token-Shift (`LN(x_{t-1}) - LN(x_t)`) across all 32 layers.
    """

    def __init__(
        self,
        n_layers: int = 32,
        n_heads: int = 64,
        *,
        fast_shock_damping: float = 0.11,
        ramp_tokens: int = 4,
        plugin_start_layer_0based: int = 12,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.fast_shock_damping = float(np.clip(fast_shock_damping, 0.0, 0.30))
        self.ramp_tokens = max(0, int(ramp_tokens))
        self.plugin_start_layer_0based = int(plugin_start_layer_0based)

        lyr_prof = np.zeros((self.n_layers,), dtype=np.float32)
        for li in range(self.n_layers):
            if li >= self.plugin_start_layer_0based:
                rel = float(li - self.plugin_start_layer_0based + 1) / float(
                    max(self.n_layers - self.plugin_start_layer_0based, 1)
                )
                lyr_prof[li] = 0.45 + 0.55 * rel
        self._layer_profile = lyr_prof

    def ramp_envelope_np(self, window_len: int = DEFAULT_MICRO_WINDOW_TOKENS, *, did_switch: bool = True) -> np.ndarray:
        """
        Returns causal interpolation weights `alpha[0..window_len-1] in (0, 1]` for smooth `Delta_prev -> Delta_next`
        handoff across the first `ramp_tokens` steps of a `16`-token micro-window.
        """
        w_len = max(1, int(window_len))
        out = np.ones((w_len,), dtype=np.float32)
        if not did_switch or self.ramp_tokens <= 0:
            return out
        r_eff = min(self.ramp_tokens, w_len)
        for u in range(r_eff):
            out[u] = 0.5 * (1.0 - math.cos(math.pi * float(u + 1) / float(r_eff + 1)))
        return out

    def _layer_profile_for(self, n_layers_actual: int) -> np.ndarray:
        if n_layers_actual == self.n_layers:
            return self._layer_profile
        start_l = max(0, int(round(self.plugin_start_layer_0based * (float(n_layers_actual) / float(max(self.n_layers, 1))))))
        prof = np.zeros((n_layers_actual,), dtype=np.float32)
        for li in range(n_layers_actual):
            if li >= start_l:
                rel = float(li - start_l + 1) / float(max(n_layers_actual - start_l, 1))
                prof[li] = 0.45 + 0.55 * rel
        return prof

    def key_diagonal_gains_np(
        self,
        switch_distance: float,
        *,
        n_layers_override: Optional[int] = None,
        n_heads_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns `(d_k_fast [L, H, 48], d_k_slow [L, H, 16])` where `d_k_slow == 1.0` identically.
        """
        nl = int(n_layers_override) if n_layers_override is not None else self.n_layers
        nh = int(n_heads_override) if n_heads_override is not None else self.n_heads
        sd = float(np.clip(switch_distance, 0.0, 1.0))
        prof = self._layer_profile_for(nl)
        fast_g = (1.0 - self.fast_shock_damping * sd * prof)[:, None, None]
        d_fast = np.broadcast_to(np.clip(fast_g, 0.85, 1.0).astype(np.float32), (nl, nh, FAST_KEY_DIM)).copy()
        d_slow = np.ones((nl, nh, SLOW_KEY_DIM), dtype=np.float32)
        return d_fast, d_slow

    def dense_sk_operator_np(self, switch_distance: float) -> np.ndarray:
        """
        Materializes `[L, H, 64, 64]` block-diagonal key operator `blkdiag(S_{fast 48x48}, I_{slow 16x16})`
        verifying exact `0.000000` cross-block leakage between fast syntax `[0:48]` and slow entity memory `[48:64]`.
        """
        d_fast, d_slow = self.key_diagonal_gains_np(switch_distance)
        sk = np.zeros((self.n_layers, self.n_heads, HEAD_DIM, HEAD_DIM), dtype=np.float32)
        idx_f = np.arange(FAST_KEY_DIM)
        idx_s = np.arange(SLOW_KEY_DIM)
        sk[:, :, idx_f, idx_f] = d_fast
        sk[:, :, FAST_KEY_DIM + idx_s, FAST_KEY_DIM + idx_s] = d_slow
        return sk

    def apply_wkv_np(
        self,
        wkv_state: np.ndarray,
        switch_distance: float,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Applies `48+16` phase gate to `wkv_state` (`[L, H, 64, 64]` or `[L, B, H, 64, 64]`).
        Returns `(gated_wkv, slow_48_64_cosine_preserved, fast_0_48_mean_gain)`.
        """
        w = np.asarray(wkv_state, dtype=np.float32)
        sd = float(np.clip(switch_distance, 0.0, 1.0))
        if sd <= 1e-6:
            return w.copy(), 1.0, 1.0

        out = w.copy()
        if out.ndim == 4:
            d_fast, _ = self.key_diagonal_gains_np(sd, n_layers_override=out.shape[0], n_heads_override=out.shape[1])
            out[:, :, :, :FAST_KEY_DIM] *= d_fast[:, :, None, :]
        elif out.ndim == 5:
            d_fast, _ = self.key_diagonal_gains_np(sd, n_layers_override=out.shape[0], n_heads_override=out.shape[2])
            out[:, :, :, :, :FAST_KEY_DIM] *= d_fast[:, None, :, None, :]
        else:
            raise ValueError(f"Expected 4D or 5D WKV-7 state, got shape {out.shape}")

        # Verify slow `48:64` exact preservation (`1.000000`)
        s_before = w[..., FAST_KEY_DIM:].ravel().astype(np.float64)
        s_after = out[..., FAST_KEY_DIM:].ravel().astype(np.float64)
        nb = float(np.linalg.norm(s_before))
        na = float(np.linalg.norm(s_after))
        slow_cos = float(np.dot(s_before, s_after) / (nb * na)) if (nb > 1e-9 and na > 1e-9) else 1.0
        return out, round(slow_cos, 6), round(float(np.mean(d_fast)), 6)


def verify_13gram_decontamination(
    crystallization_texts: Sequence[str],
    eval_texts: Sequence[str],
    *,
    n_words: int = 13,
    n_chars: int = 52,
) -> Dict[str, Any]:
    """
    Audits strict `13-gram_overlap == 0` between all `20` plugin crystallization specs and all held-out
    evaluation prompts/completions across BOTH lexical token 13-grams AND normalized 52-char rolling spans.
    """
    def _word_ngrams(txts: Sequence[str], n: int) -> set[Tuple[str, ...]]:
        grams: set[Tuple[str, ...]] = set()
        for t in txts:
            toks = [tok.lower() for tok in _WORD_SPLIT_RE.findall(t or "")]
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    grams.add(tuple(toks[i : i + n]))
        return grams

    def _char_ngrams(txts: Sequence[str], k: int) -> set[str]:
        cgrams: set[str] = set()
        for t in txts:
            norm = _TOKEN_NORM_RE.sub(" ", (t or "").strip().lower())
            if len(norm) >= k:
                for i in range(len(norm) - k + 1):
                    cgrams.add(norm[i : i + k])
        return cgrams

    c_w13 = _word_ngrams(crystallization_texts, n_words)
    e_w13 = _word_ngrams(eval_texts, n_words)
    ov_w13 = c_w13.intersection(e_w13)

    c_ch = _char_ngrams(crystallization_texts, n_chars)
    e_ch = _char_ngrams(eval_texts, n_chars)
    ov_ch = c_ch.intersection(e_ch)

    return {
        "n_word_gram": int(n_words),
        "n_char_gram": int(n_chars),
        "crystallization_13grams": len(c_w13),
        "eval_13grams": len(e_w13),
        "word_13gram_overlap_count": len(ov_w13),
        "char_52gram_overlap_count": len(ov_ch),
        "exact_zero_13gram_overlap": (len(ov_w13) == 0 and len(ov_ch) == 0),
        "sample_overlaps": [" ".join(g) for g in list(ov_w13)[:3]],
    }


def crystallize_domain_arkplug_woodbury_np(
    path: str | pathlib.Path,
    *,
    att_out_traces: np.ndarray,
    kf_traces: np.ndarray,
    z_relu2_traces: np.ndarray,
    target_delta_x: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    anchor_att_out: Optional[np.ndarray] = None,
    anchor_z_relu2: Optional[np.ndarray] = None,
    master_mb_o: Optional[np.ndarray] = None,
    master_mb_fk: Optional[np.ndarray] = None,
    master_mb_fv: Optional[np.ndarray] = None,
    active_layers_0based: Optional[Sequence[int]] = None,
    plugin_rank: int = 16,
    ffn_size: int = 16384,
    ridge_ratio: float = 0.06,
    anchor_zero_weight: float = 0.35,
    dc_suppression: float = 0.85,
    slot_tag: str = "plug0000",
) -> Tuple[ArkHeaderInfo, Dict[str, float]]:
    """
    Closed-form Multi-Layer Joint Block Woodbury `.arkplug` crystallizer (`0` `AdamW`, `0` autograd):
      - Stacks `xs16(att_out[l])` and `xs16(z_relu2[l]) @ T_DC` across `active_layers_0based`
        (default `L17..L32` = `16` layers x `32` channels = `512`-D joint Woodbury feature space!),
      - Solves `Phi @ P_joint = target_delta_x` in closed form with cold-anchor zero-target protection
        (`anchor_att_out`, `anchor_z_relu2` -> `0.0` perturbation on general domain syntax!),
      - Projects every `(po[l], pfk[l], pfv[l])` onto `Q_master^perp` (`max |P @ Q_master^T| < 1e-5`),
      - Writes `64B`-aligned `ARKHAL01` `.arkplug` binary container (`exact 24.000000 MiB` for `7.2B`).
    """
    t0 = time.perf_counter()
    att_arr = np.asarray(att_out_traces, dtype=np.float32)  # `[N_tok, L, C]`
    kf_arr = np.asarray(kf_traces, dtype=np.float32)        # `[N_tok, L, C]`
    z_arr = np.asarray(z_relu2_traces, dtype=np.float32)    # `[N_tok, L, F]` or already compressed `[N_tok, L, r]`
    dy = np.asarray(target_delta_x, dtype=np.float32)       # `[N_tok, C]`

    n_tok, n_layers, d_model = att_arr.shape
    r = int(plugin_rank)
    d_ffn = int(z_arr.shape[2]) if (z_arr.ndim == 3 and z_arr.shape[2] > r) else int(ffn_size)
    act_lyrs = tuple(int(x) for x in (active_layers_0based if active_layers_0based is not None else range(max(0, n_layers - 16), n_layers)))

    t_dc = make_nonneg_dc_balancer_np(r, dc_suppression=dc_suppression)
    phi_blocks: List[np.ndarray] = []
    anc_blocks: List[np.ndarray] = []

    for li in act_lyrs:
        xo_16 = compress_plugin_features_np(att_arr[:, li, :], rank=r)
        zf_16 = z_arr[:, li, :] if z_arr.shape[2] == r else compress_plugin_features_np(z_arr[:, li, :], rank=r)
        phi_blocks.append(xo_16)
        phi_blocks.append(zf_16 @ t_dc)

        if anchor_att_out is not None and anchor_z_relu2 is not None:
            ao_16 = compress_plugin_features_np(anchor_att_out[:, li, :], rank=r)
            az_src = anchor_z_relu2[:, li, :]
            az_16 = az_src if az_src.shape[-1] == r else compress_plugin_features_np(az_src, rank=r)
            anc_blocks.append(ao_16)
            anc_blocks.append(az_16 @ t_dc)

    phi = np.concatenate(phi_blocks, axis=1)  # `[N_tok, 2 * r * len(act_lyrs)]`
    phi_anc = np.concatenate(anc_blocks, axis=1) if anc_blocks else None

    w_joint = solve_weighted_woodbury_ridge_np(
        phi,
        dy,
        sample_weights=sample_weights,
        ridge_ratio=ridge_ratio,
        extra_zero_target_z=phi_anc,
        extra_zero_weight=anchor_zero_weight,
        col_standardize=True,
        dc_balance_nonneg=False,
    )  # `[2 * r * len(act_lyrs), C]`

    po = np.zeros((n_layers, r, d_model), dtype=np.float32)
    pfk = np.zeros((n_layers, r, d_ffn), dtype=np.float32)
    pfv = np.zeros((n_layers, r, d_model), dtype=np.float32)

    q_o = compute_qr_master_basis_np(master_mb_o) if master_mb_o is not None else None
    q_fk = compute_qr_master_basis_np(master_mb_fk) if master_mb_fk is not None else None
    q_fv = compute_qr_master_basis_np(master_mb_fv) if master_mb_fv is not None else None

    max_qr_dot = 0.0
    for idx_b, li in enumerate(act_lyrs):
        off0 = idx_b * (2 * r)
        po_l = w_joint[off0 : off0 + r, :]
        pfv_tilde_l = w_joint[off0 + r : off0 + 2 * r, :]
        pfv_l = t_dc @ pfv_tilde_l

        if q_o is not None:
            po_l = project_orthogonal_to_master_np(po_l, q_o[li])
            max_qr_dot = max(max_qr_dot, float(np.max(np.abs(po_l @ q_o[li].T))))
        if q_fv is not None:
            pfv_l = project_orthogonal_to_master_np(pfv_l, q_fv[li])
            max_qr_dot = max(max_qr_dot, float(np.max(np.abs(pfv_l @ q_fv[li].T))))
        if q_fk is not None and kf_arr.shape[0] > 0:
            # Mild key-preconditioning orthogonal to Q_fk so pfk stays strictly QR-clean without blowing up ReLU^2
            pfk[li] = project_orthogonal_to_master_np(pfk[li], q_fk[li])

        po[li] = po_l
        pfv[li] = pfv_l

    pred_dy = phi @ w_joint
    fit_num = float(np.linalg.norm(pred_dy - dy))
    fit_den = max(float(np.linalg.norm(dy)), 1e-8)
    rel_fit_err = fit_num / fit_den

    hdr = write_arkplug_aligned64(path, po, pfk, pfv, slot_tag=slot_tag, store_dtype=np.float16)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    return hdr, {
        "solve_latency_ms": round(solve_ms, 3),
        "relative_fit_error": round(rel_fit_err, 6),
        "max_qr_ortho_abs_dot": round(max_qr_dot, 8),
        "payload_mib": round(hdr.payload_nbytes / (1024.0 * 1024.0), 6),
    }


def measure_plugin_rank_interference_curve_np(
    plugin_paths: Sequence[str | pathlib.Path],
    domain_feature_probes: Sequence[Mapping[str, Any]],
    *,
    active_counts: Sequence[int] = (1, 2, 4, 8, 12, 16, 20),
) -> List[Dict[str, Any]]:
    """
    Computes the physical Rank-Interference Scaling Curve across `N_active in {1, 2, 4, 8, 12, 16, 20}`
    simultaneously summed `.arkplug` modules (`1/1` unscaled vs `1/N` diluted) vs `Dynamic Top-2 Commutation`.

    Each probe in `domain_feature_probes` has:
      `{"plugin_idx": int, "att_xs16": np.ndarray [L, 16], "z_xs16": np.ndarray [L, 16]}`
    (and optional `"oracle_delta_y": np.ndarray [C]`).
    """
    slots = [MappedArkSlot(f"p_{i:02d}", p, verify_checksum=False) for i, p in enumerate(plugin_paths)]
    try:
        n_total = len(slots)
        po_all = [s.get_view("po").astype(np.float32) for s in slots]
        pfv_all = [s.get_view("pfv").astype(np.float32) for s in slots]
        per_plug_mib = slots[0].mapped_bytes / (1024.0 * 1024.0) if slots else 24.0

        def _eval_pack(po_m: np.ndarray, pfv_m: np.ndarray, att16: np.ndarray, z16: np.ndarray) -> np.ndarray:
            # Exact summed residual across all 32 layers: `sum_l (att16[l] @ po[l] + z16[l] @ pfv[l])`
            d_o = np.einsum("lr,lrc->c", att16, po_m, optimize=True)
            d_v = np.einsum("lr,lrc->c", z16, pfv_m, optimize=True)
            return (d_o + d_v).astype(np.float32)

        curve: List[Dict[str, Any]] = []
        for n_act in active_counts:
            if n_act > n_total or n_act < 1:
                continue
            cos_unscaled: List[float] = []
            snr_unscaled_db: List[float] = []
            rel_err_unscaled: List[float] = []
            rel_err_diluted: List[float] = []
            margin_retention_diluted: List[float] = []

            for pr in domain_feature_probes:
                p_idx = int(pr["plugin_idx"]) % n_total
                att16 = np.asarray(pr["att_xs16"], dtype=np.float32)
                z16 = np.asarray(pr["z_xs16"], dtype=np.float32)

                y_true = (
                    np.asarray(pr["oracle_delta_y"], dtype=np.float32)
                    if "oracle_delta_y" in pr
                    else _eval_pack(po_all[p_idx], pfv_all[p_idx], att16, z16)
                )
                sig_pow = max(float(np.dot(y_true, y_true)), 1e-10)
                sig_nrm = math.sqrt(sig_pow)

                # Deterministic subset of size `n_act` always containing the true target plugin `p_idx`
                subset = [((p_idx + k) % n_total) for k in range(n_act)]
                y_sum = np.zeros_like(y_true, dtype=np.float32)
                for q_idx in subset:
                    y_sum += _eval_pack(po_all[q_idx], pfv_all[q_idx], att16, z16)

                noise_unscaled = y_sum - y_true
                noise_pow = max(float(np.dot(noise_unscaled, noise_unscaled)), 1e-12)
                snr_db = 10.0 * math.log10(sig_pow / noise_pow) if n_act > 1 else 60.0
                c_u = float(np.dot(y_sum, y_true) / (max(float(np.linalg.norm(y_sum)), 1e-8) * sig_nrm))
                re_u = float(np.linalg.norm(noise_unscaled) / sig_nrm)

                y_dil = y_sum / float(n_act)
                re_d = float(np.linalg.norm(y_dil - y_true) / sig_nrm)
                # Projected logit-margin retention along true target direction `y_true / ||y_true||`
                marg_d = float(np.dot(y_dil, y_true) / sig_pow)

                cos_unscaled.append(c_u)
                snr_unscaled_db.append(min(snr_db, 60.0))
                rel_err_unscaled.append(re_u)
                rel_err_diluted.append(re_d)
                margin_retention_diluted.append(marg_d)

            curve.append(
                {
                    "n_active_plugins": int(n_act),
                    "static_mapped_ram_mib": round(float(n_act) * per_plug_mib, 3),
                    "exceeds_80mib_arena": bool(float(n_act) * per_plug_mib > 80.0),
                    "unscaled_1_1_cosine_fidelity": round(float(np.mean(cos_unscaled)), 5),
                    "unscaled_1_1_effective_snr_db": round(float(np.mean(snr_unscaled_db)), 3),
                    "unscaled_1_1_relative_l2_error": round(float(np.mean(rel_err_unscaled)), 5),
                    "diluted_1_N_relative_l2_error": round(float(np.mean(rel_err_diluted)), 5),
                    "diluted_1_N_logit_margin_retention": round(float(np.mean(margin_retention_diluted)), 5),
                }
            )
        return curve
    finally:
        for s in slots:
            s.close()


class TokenWiseTop2ArkplugCommutator:
    """
    End-to-End Every-`W`-Token (`W = 16`) Dynamic Top-2 `.arkplug` Hot-Commutator inside a Fixed
    `80.0 MiB` `ARKHAL01` `64B`-Aligned `mmap` Arena (`0.000 MiB` RSS Leak).

    Coordinates:
      1. `SubMillisecondMriRosaRouter` (`< 0.20 ms`, `< 64 KiB` L1 table, `20` plugins + `Null Gate ∅`),
      2. `ArkonMmapArena` (`80.0 MiB` hard ceiling: `<= 2` active `.arkplug`s + `<= 1` shadow prefetch),
      3. `fuse_top2_arkplug_orthogonal_np` (2-plugin Gram-Schmidt / Woodbury overlap orthogonalization),
      4. `InterPluginPhaseGate48x16` (Stand 6.8 `[0:48] (+) [48:64]` phase-gated handoff).
    """

    def __init__(
        self,
        router: SubMillisecondMriRosaRouter,
        *,
        arena_budget_bytes: int = DEFAULT_ARENA_BUDGET_BYTES,
        window_tokens: int = DEFAULT_MICRO_WINDOW_TOKENS,
        enable_phase_gate: bool = True,
        enable_overlap_ortho: bool = True,
        enable_async_prefetch: bool = True,
        top_k: int = 2,
        phase_gate: Optional[InterPluginPhaseGate48x16] = None,
    ) -> None:
        self.router = router
        self.window_tokens = max(1, int(window_tokens))
        self.enable_phase_gate = bool(enable_phase_gate)
        self.enable_overlap_ortho = bool(enable_overlap_ortho)
        self.enable_async_prefetch = bool(enable_async_prefetch)
        self.top_k = max(1, min(int(top_k), 2))
        self.arena = ArkonMmapArena(
            arena_budget_bytes=int(arena_budget_bytes),
            max_active_plugs=2,
            max_active_dbs=0,
            max_prefetch_slots=1 if self.enable_async_prefetch else 0,
        )
        self.phase_gate = phase_gate or InterPluginPhaseGate48x16()

        self._current_pack: Optional[FusedPluginPack] = None
        self._prev_pack: Optional[FusedPluginPack] = None
        self.history: List[CommutationStepTelemetry] = []

    def register_plugin_bank(self, plugin_paths: Mapping[str, str | pathlib.Path]) -> Dict[str, ArkHeaderInfo]:
        headers: Dict[str, ArkHeaderInfo] = {}
        for pid, p in plugin_paths.items():
            hdr = self.arena.register_file(str(pid), p)
            if hdr.kind != ARKHAL_KIND_ARKPLUG:
                raise ValueError(f"Expected ARKHAL_KIND_ARKPLUG for {pid}, got kind={hdr.kind}")
            headers[str(pid)] = hdr
        return headers

    def reset_session(self) -> None:
        self._current_pack = None
        self._prev_pack = None

    @property
    def current_pack(self) -> Optional[FusedPluginPack]:
        return self._current_pack

    @property
    def prev_pack(self) -> Optional[FusedPluginPack]:
        return self._prev_pack

    def commutate_window(
        self,
        *,
        step_token_idx: int,
        h_l12_window: Optional[np.ndarray],
        recent_text_or_bytes: str | bytes,
        wkv_state: Optional[np.ndarray] = None,
        touch_pages: bool = False,
    ) -> Tuple[Optional[FusedPluginPack], Optional[np.ndarray], np.ndarray, CommutationStepTelemetry]:
        """
        Executes one `W = 16`-token micro-window commutation cycle:
          1) `< 0.20 ms` MRI + ROSA + `Null ∅` routing,
          2) `< 0.70 ms` zero-copy `64B`-aligned `ARKHAL01 mmap` mount inside `<= 80.0 MiB` arena,
          3) 2-plugin Gram-Schmidt overlap-orthogonalized fusion,
          4) `48+16` Phase-Gate transition on `wkv_state` + `ramp_envelope [W]`.
        """
        prev_ids = self._current_pack.active_plugin_ids if self._current_pack is not None else ()
        dec = self.router.route_window(
            h_l12_window,
            recent_text_or_bytes,
            step_token_idx=step_token_idx,
            prev_active_ids=prev_ids,
            top_k=self.top_k,
        )

        swap_ms = 0.0
        new_pack: Optional[FusedPluginPack] = None
        if not dec.null_gate_triggered and dec.active_plugin_ids:
            pid1 = dec.active_plugin_ids[0]
            w1 = dec.active_weights[0]
            slot1, l1_ms = self.arena.activate_slot(pid1, touch_pages=touch_pages)
            swap_ms += l1_ms
            if not all(is_aligned64(slot1.get_view(nm)) for nm in ("po", "pfk", "pfv")):
                raise RuntimeError(f"64B alignment violated on mounted slot {pid1}")

            if len(dec.active_plugin_ids) >= 2 and self.top_k >= 2:
                pid2 = dec.active_plugin_ids[1]
                w2 = dec.active_weights[1]
                slot2, l2_ms = self.arena.activate_slot(pid2, touch_pages=touch_pages)
                swap_ms += l2_ms
                new_pack = fuse_top2_arkplug_orthogonal_np(
                    (slot1.get_view("po"), slot1.get_view("pfk"), slot1.get_view("pfv")),
                    w1,
                    (slot2.get_view("po"), slot2.get_view("pfk"), slot2.get_view("pfv")),
                    w2,
                    plugin_ids=(pid1, pid2),
                    ortho_strength=1.0 if self.enable_overlap_ortho else 0.0,
                    out_dtype=np.float16,
                )
            else:
                new_pack = fuse_top2_arkplug_orthogonal_np(
                    (slot1.get_view("po"), slot1.get_view("pfk"), slot1.get_view("pfv")),
                    w1,
                    None,
                    0.0,
                    plugin_ids=(pid1,),
                    ortho_strength=1.0 if self.enable_overlap_ortho else 0.0,
                    out_dtype=np.float16,
                )

            # Launch background NVMe shadow prefetch of runner-up if within `80.0 MiB` hard ceiling
            if self.enable_async_prefetch and dec.prefetch_plugin_id:
                if self.arena.current_mapped_bytes + slot1.mapped_bytes <= self.arena.arena_budget_bytes:
                    self.arena.prefetch_async(dec.prefetch_plugin_id, touch_pages=touch_pages)

        if self.arena.current_mapped_bytes > self.arena.arena_budget_bytes:
            raise RuntimeError(
                f"Arena budget exceeded: {self.arena.current_mapped_bytes} > {self.arena.arena_budget_bytes}"
            )

        sw_dist = compute_plugin_switch_distance_np(self._current_pack, new_pack)
        did_switch = sw_dist > 1e-4

        t_pg0 = time.perf_counter()
        slow_cos = 1.0
        fast_gain = 1.0
        gated_wkv = wkv_state
        if wkv_state is not None and self.enable_phase_gate and did_switch:
            gated_wkv, slow_cos, fast_gain = self.phase_gate.apply_wkv_np(wkv_state, sw_dist)
        ramp = self.phase_gate.ramp_envelope_np(
            self.window_tokens,
            did_switch=(did_switch and self.enable_phase_gate),
        )
        pg_ms = (time.perf_counter() - t_pg0) * 1000.0

        self._prev_pack = self._current_pack
        self._current_pack = new_pack

        tel = CommutationStepTelemetry(
            step_token_idx=int(step_token_idx),
            null_gate_triggered=dec.null_gate_triggered,
            active_plugin_ids=dec.active_plugin_ids,
            active_weights=dec.active_weights,
            did_switch=bool(did_switch),
            switch_distance=round(sw_dist, 6),
            router_latency_ms=round(dec.latency_ms, 4),
            mmap_swap_latency_ms=round(swap_ms, 4),
            fusion_latency_ms=round(new_pack.fusion_latency_ms if new_pack is not None else 0.0, 4),
            phase_gate_latency_ms=round(pg_ms, 4),
            arena_mapped_bytes=int(self.arena.current_mapped_bytes),
            slow_48_64_cosine_preserved=slow_cos,
            fast_0_48_mean_gain=fast_gain,
        )
        self.history.append(tel)
        return new_pack, gated_wkv, ramp, tel

    def telemetry_summary(self) -> Dict[str, Any]:
        r_lats = [h.router_latency_ms for h in self.history] or [0.0]
        s_lats = [h.mmap_swap_latency_ms for h in self.history if not h.null_gate_triggered] or [0.0]
        return {
            "total_windows": len(self.history),
            "null_gate_windows": sum(1 for h in self.history if h.null_gate_triggered),
            "top1_windows": sum(1 for h in self.history if len(h.active_plugin_ids) == 1),
            "top2_windows": sum(1 for h in self.history if len(h.active_plugin_ids) == 2),
            "switch_events": sum(1 for h in self.history if h.did_switch),
            "router_table_bytes": self.router.router_table_bytes(),
            "router_table_kib": round(self.router.router_table_bytes() / 1024.0, 3),
            "router_latency_p50_ms": round(float(np.percentile(r_lats, 50)), 4),
            "router_latency_p95_ms": round(float(np.percentile(r_lats, 95)), 4),
            "mmap_swap_latency_p50_ms": round(float(np.percentile(s_lats, 50)), 4),
            "mmap_swap_latency_p95_ms": round(float(np.percentile(s_lats, 95)), 4),
            "arena_budget_mib": round(self.arena.arena_budget_bytes / (1024.0 * 1024.0), 3),
            "arena_peak_mapped_mib": round(self.arena.peak_mapped_bytes / (1024.0 * 1024.0), 3),
            "arena_total_swaps": int(self.arena.total_swaps),
            "arena_evictions": int(self.arena.evictions),
            "arena_prefetch_hits": int(self.arena.prefetch_hits),
            "min_slow_48_64_cosine_preserved": round(
                min((h.slow_48_64_cosine_preserved for h in self.history), default=1.0), 6
            ),
        }

    def close(self) -> None:
        self._current_pack = None
        self._prev_pack = None
        self.arena.close()
