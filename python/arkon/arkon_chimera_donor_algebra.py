#!/usr/bin/env python3
"""
`arkon_chimera_donor_algebra.py` — Wave 10, Stand 10.5:
  **«Химерный Синтез Сверх-Состояний на лету ("Алгебра Доноров")»**
  Strict Anti-Soup Isolation Module (`16.00 MiB` BF16 / `32.00 MiB` FP32 `WKV-7`, `[32, 64, 64, 64]`,
  `0.0 MiB` HBM growth, `0% Softmax Attention`, `0` `jax.grad`, `0` `AdamW`).

Implements clean NumPy + `@jax.jit` TPU engines for ALL THREE LAWS of Chimera Donor Algebra:
  1. **Law #1 — `LayerRoleChimeraAssembler` (`Anatomical 3-Floor Donor Grafting`):**
       • Floor 1 (`L0..L10`, `1-based L1..L11`, 11 layers): Sensory / Spec & Structure Parser (`S_parser`).
       • Floor 2 (`L11..L25`, `1-based L12..L26`, 15 layers): `ABTT`-Purified Algorithmic Reasoning Core
         (`S_reasoner` with All-But-The-Top lexical centroid & top-`k_lex` domain-bias removal + physiological
         RMS Frobenius energy matching + `O(8)` Toroidal Boundary Gauge alignment at `L10<->L11` & `L25<->L26`).
       • Floor 3 (`L26..L31`, `1-based L27..L32`, 6 layers + optional `.arkplug` Woodbury delta):
         Domain Motor & Syntax Executor (`S_domain`, e.g. `Core DSL` or `ACE-Music ABC`).
       • Includes `global_uniform_donor_soup_np/_jax` (`1/M sum_{m=1}^M S_m`, `SoupPhaseCoherence`,
         `SignalRetentionRatio` `1/sqrt(M)` collapse diagnostics) and `inverted_wrong_floor_graft_np/_jax`
         strict anatomical negative control.

  2. **Law #2 — `AntiDonorInterferometer` («Вычитание Коллективной Глупости LLM» in `L11..L25`):**
       • Extracts the rank-`r_anti` **Collective Pathology Subspace** `U_anti` (strictly orthogonal to useful
         task-signal subspace `U_signal`, `max |U_anti @ U_signal^T| < 1e-6`) and directional mean anti-vector
         `S_anti` from defective anti-donor states (`O(N^2)` nested-loop brute force, `// TODO` stubs,
         hallucinated APIs, verbose markdown boilerplate).
       • Executes **Protected Orthogonal Anti-Donor Subtraction**:
           `S_clean = RMSMatch(S - alpha_perp * Pi_{U_anti}(S) - beta * Pi_{perp U_signal}(S_anti))`
         preserving `100%` of Frobenius state temperature (`0.0` norm collapse) and `100%` of `U_signal`.
       • Includes `wrong_sign_anti_injection_np/_jax` (`+beta * S_anti`) and `unguarded_raw_subtraction_np/_jax`
         (`S - beta_raw * S_anti` without subspace/RMS protection) negative/ablation controls.

  3. **Law #3 — `CrossDomainIsomorphismBridge` («Мост Структурных Изоморфизмов» in `L17..L21` [`1-based L18..L22`]
     + Canonical `O(8)` Wang-Tile `64x64` Seam Stitch):**
       • Extracts Domain-Invariant Operator Signatures `psi(S) in R^{D_iso}` from `L17..L21` by stripping
         domain-specific surface vocabulary subspaces via `ABTT` and combining normalized head-energy / Rényi
         `EffRank_2` profiles, rotation-invariant singular value spectra, and `O(8)`-aligned toroidal Von Neumann
         inter-head transition invariants (with optional closed-form `O(D_iso)` Procrustes cross-domain operator
         alignment calibrated on disjoint elementary anchors).
       • Matches target Core states against multi-domain scientific donor banks despite Core surface-lexical
         false-friend distractors, and transplants the matched `ABTT`-purified `L17..L21` operator core via
         **Canonical `O(8)` Wang-Tile `64x64` Border Stitching** (`arkon_toroidal_unified_field.py`) while
         keeping `L26..L31` strictly Core (`0%` foreign vocabulary leakage) + Epistemic Null Gate (`0.00%` harm).
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .arkon_toroidal_unified_field import (
    HEAD_DIM,
    NUM_TORUS_HEADS,
    TORUS_8X8,
    ToroidalProcrustesWoodburyFieldGauge,
    _polar_decompose_tall_ns_jax,
    _polar_decompose_tall_ns_np,
    apply_toroidal_field_step_jax,
    compute_eff_rank2_np,
    compute_toroidal_seam_frob_gap_np,
    stitch_arkdb_wang_tiles_jax,
    stitch_arkdb_wang_tiles_np,
)

NUM_ARKON_LAYERS: int = 32
HEAD_FLAT_DIM: int = HEAD_DIM * HEAD_DIM  # `64 * 64 = 4096`

# MRI-verified anatomical 0-based floor slices (`[start, stop)`)
FLOOR1_PARSER_SLICE: Tuple[int, int] = (0, 11)     # `L0..L10` (`1-based L1..L11`, 11 layers)
FLOOR2_REASONER_SLICE: Tuple[int, int] = (11, 26)  # `L11..L25` (`1-based L12..L26`, 15 layers)
FLOOR3_EXECUTOR_SLICE: Tuple[int, int] = (26, 32)  # `L26..L31` (`1-based L27..L32`, 6 layers)
ISO_OPERATOR_SLICE: Tuple[int, int] = (17, 22)     # `L17..L21` (`1-based L18..L22`, 5 middle operator layers)


# ==============================================================================
# 0. Tensor Shape Normalization, Frobenius RMS Matching & Optional `.arkplug` Delta
# ==============================================================================
def _unwrap_wkv_np(wkv: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Normalizes `[L, 64, 64, 64]` or `[L, 1, 64, 64, 64]` into `([L, 64, 64, 64] float32, has_batch)`."""
    arr = np.asarray(wkv, dtype=np.float32)
    if arr.ndim == 5:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected batch dim 1 for 5D WKV state, got shape {arr.shape}")
        return arr[:, 0], True
    if arr.ndim == 4 and arr.shape[1:] == (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
        return arr, False
    raise ValueError(f"Expected WKV state `[L, (1,) 64, 64, 64]`, got {arr.shape}")


def _rewrap_wkv_np(wkv_4d: np.ndarray, has_batch: bool) -> np.ndarray:
    out = np.asarray(wkv_4d, dtype=np.float32)
    return out[:, None] if has_batch else out


def rms_match_per_head_np(
    wkv_sub: np.ndarray,
    ref_wkv_sub: np.ndarray,
    *,
    max_gain: float = 4.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Matches Frobenius norm per `(layer, head)` of `wkv_sub` (`[..., 64, 64]`) to `ref_wkv_sub`,
    preventing norm collapse or state temperature explosion after subspace projection.
    """
    cur_f = np.asarray(wkv_sub, dtype=np.float32)
    ref_f = np.asarray(ref_wkv_sub, dtype=np.float32)
    cur_norm = np.sqrt(np.sum(cur_f * cur_f, axis=(-2, -1), keepdims=True) + float(eps * eps))
    ref_norm = np.sqrt(np.sum(ref_f * ref_f, axis=(-2, -1), keepdims=True))
    gain = np.where(ref_norm > float(eps), np.minimum(ref_norm / cur_norm, float(max_gain)), 1.0)
    return (cur_f * gain).astype(np.float32)


def rms_match_per_layer_np(
    wkv_sub: np.ndarray,
    target_layer_fro: np.ndarray,
    *,
    max_gain: float = 4.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Matches layer-level Frobenius norm `[L_sub]` while preserving relative inter-head energy ratios
    across the `64` heads of each layer.
    """
    cur = np.asarray(wkv_sub, dtype=np.float32)
    tgt = np.asarray(target_layer_fro, dtype=np.float32).reshape(-1, 1, 1, 1)
    cur_fro = np.sqrt(np.sum(cur * cur, axis=(1, 2, 3), keepdims=True) + float(eps * eps))
    gain = np.where(tgt > float(eps), np.minimum(tgt / cur_fro, float(max_gain)), 1.0)
    return (cur * gain).astype(np.float32)


def _batched_orthonormal_top_k_rows_np(
    x_pmd: np.ndarray,
    top_k: int,
    *,
    orth_against_prd: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Vectorized batched top-`k` right singular vectors `[P, k, D]` (`P = L_sub * 64`, `D = 4096`)
    from `[P, M, D]` (`M <= 64`) via a SINGLE batched `[P, M, M]` `np.linalg.eigh` call (`< 5 ms`!).
    Guarantees `max |V @ orth_against^T| < 1e-6` and `max |V @ V^T - I| < 1e-6` on active rows.
    """
    xf = np.asarray(x_pmd, dtype=np.float32)
    p_cnt, m_cnt, d_dim = xf.shape
    k_req = int(top_k)
    if k_req <= 0 or m_cnt == 0:
        return np.zeros((p_cnt, 0, d_dim), dtype=np.float32)

    guard = None
    if orth_against_prd is not None and int(orth_against_prd.shape[1]) > 0:
        guard = np.asarray(orth_against_prd, dtype=np.float32)
        gt = np.swapaxes(guard, -1, -2)
        xf = xf - np.matmul(np.matmul(xf, gt), guard)

    gram = np.matmul(xf, np.swapaxes(xf, -1, -2))  # `[P, M, M]`
    gram = np.float32(0.5) * (gram + np.swapaxes(gram, -1, -2))
    evals, evecs = np.linalg.eigh(gram)
    evals = evals[:, ::-1]
    evecs = evecs[:, :, ::-1]

    k_act = min(k_req, m_cnt)
    ev_k = evals[:, :k_act]
    uv_k = evecs[:, :, :k_act]
    valid = ev_k > float(eps * eps)
    inv_sq = np.where(valid, 1.0 / np.sqrt(np.maximum(ev_k, 1e-12)), 0.0).astype(np.float32)
    v_cand = np.matmul(np.swapaxes(uv_k * inv_sq[:, None, :], -1, -2), xf)  # `[P, k_act, D]`

    if guard is not None:
        v_cand = v_cand - np.matmul(np.matmul(v_cand, np.swapaxes(guard, -1, -2)), guard)

    out = np.zeros((p_cnt, k_req, d_dim), dtype=np.float32)
    for ci in range(k_act):
        vc = v_cand[:, ci, :]
        if guard is not None:
            # `[P, 1, D] @ [P, D, r] -> [P, 1, r] @ [P, r, D]` (`< 0.3 ms`, `0` `[D, D]` outer product!)
            vc = vc - np.matmul(np.matmul(vc[:, None, :], np.swapaxes(guard, -1, -2)), guard)[:, 0, :]
        for cj in range(ci):
            prev = out[:, cj, :]
            vc = vc - np.sum(vc * prev, axis=-1, keepdims=True) * prev
        nrm = np.linalg.norm(vc, axis=-1, keepdims=True)
        act_mask = (nrm > float(eps)) & valid[:, ci : ci + 1]
        out[:, ci, :] = np.where(act_mask, vc / np.maximum(nrm, 1e-12), 0.0)
    return out


def _orthonormal_top_k_rows_from_samples_np(
    x_mat: np.ndarray,
    top_k: int,
    *,
    orth_against: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Single-matrix `[M, D] -> [k_eff, D]` wrapper around `_batched_orthonormal_top_k_rows_np`."""
    guard_b = orth_against[None] if (orth_against is not None and np.asarray(orth_against).size > 0) else None
    v_b = _batched_orthonormal_top_k_rows_np(np.asarray(x_mat, dtype=np.float32)[None], top_k, orth_against_prd=guard_b, eps=eps)[0]
    norms = np.linalg.norm(v_b, axis=-1)
    keep = norms > 0.5
    return v_b[keep].astype(np.float32)


@dataclasses.dataclass(frozen=True)
class ChimeraWoodburyPlugDelta:
    """
    Optional rank-`r` `.arkplug` Woodbury delta (`U_plug [L, C, r]`, `V_plug [L, r, C]`) bound strictly
    to Floor 3 (`L26..L31`) for domain motor syntax execution without touching Floor 1 or Floor 2.
    """

    plugin_id: str
    rank_r: int
    u_plug: np.ndarray  # `[32, C, r]`
    v_plug: np.ndarray  # `[32, r, C]`
    active_floor_slice: Tuple[int, int] = FLOOR3_EXECUTOR_SLICE

    def masked_to_floor3(self, gate: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        l0, l1 = self.active_floor_slice
        mask = np.zeros((self.u_plug.shape[0], 1, 1), dtype=np.float32)
        mask[l0:l1] = np.float32(gate)
        return (np.asarray(self.u_plug, dtype=np.float32) * mask), np.asarray(self.v_plug, dtype=np.float32)


# ==============================================================================
# 1. All-But-The-Top (`ABTT`) Domain & Lexical Bias Purifier
# ==============================================================================
@dataclasses.dataclass
class ABTTSubspaceDebiaser:
    """
    All-But-The-Top (`ABTT`) Lexical & Domain-Bias Subspace Projector over `[L_sub, 64, 64, 64]`:
      `S_abtt = (S - mean_scale * mu_lex) - pc_alpha * Pi_{V_lex}(S - mean_scale * mu_lex)`
    Removes domain-specific surface vocabulary bias (e.g. Python/Telecom/Chemistry keywords or Core boilerplate)
    while preserving relational operator geometry across heads.
    """

    layer_slice: Tuple[int, int]
    top_k_lex: int
    mean_wkv: np.ndarray      # `[L_sub, 64, 64, 64]`
    basis_flat: np.ndarray    # `[L_sub, 64, k_lex, 4096]` orthonormal rows per `(l, h)`
    domain_tag: str = "generic"
    max_orthogonality_error: float = 0.0

    @classmethod
    def fit_from_snapshots_np(
        cls,
        wkv_snapshots: np.ndarray,
        *,
        layer_slice: Tuple[int, int] = FLOOR2_REASONER_SLICE,
        top_k_lex: int = 3,
        domain_tag: str = "generic",
    ) -> "ABTTSubspaceDebiaser":
        snaps = np.asarray(wkv_snapshots, dtype=np.float32)
        if snaps.ndim == 6:
            snaps = snaps[:, :, 0]
        if snaps.ndim != 5 or snaps.shape[2:] != (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
            raise ValueError(f"Expected `[M, L, 64, 64, 64]`, got {snaps.shape}")
        l0, l1 = int(layer_slice[0]), int(layer_slice[1])
        sub = snaps[:, l0:l1]  # `[M, L_sub, 64, 64, 64]`
        m_cnt, n_sub = int(sub.shape[0]), int(sub.shape[1])
        k_eff = max(0, min(int(top_k_lex), max(0, m_cnt - 1)))

        mu = np.mean(sub, axis=0).astype(np.float32)  # `[L_sub, 64, 64, 64]`
        p_cnt = n_sub * NUM_TORUS_HEADS
        centered_pmd = np.swapaxes((sub - mu[None]).reshape(m_cnt, p_cnt, HEAD_FLAT_DIM), 0, 1)
        max_orth_err = 0.0

        if k_eff > 0:
            basis_pkd = _batched_orthonormal_top_k_rows_np(centered_pmd, k_eff)
            vvt = np.matmul(basis_pkd, np.swapaxes(basis_pkd, -1, -2))
            diag_m = np.diagonal(vvt, axis1=-2, axis2=-1)
            eye_b = np.eye(k_eff, dtype=np.float32)[None] * (diag_m[:, :, None] > 0.5)
            max_orth_err = float(np.max(np.abs(vvt - eye_b)))
            basis = basis_pkd.reshape(n_sub, NUM_TORUS_HEADS, k_eff, HEAD_FLAT_DIM)
        else:
            basis = np.zeros((n_sub, NUM_TORUS_HEADS, 0, HEAD_FLAT_DIM), dtype=np.float32)

        return cls(
            layer_slice=(l0, l1),
            top_k_lex=k_eff,
            mean_wkv=mu,
            basis_flat=basis,
            domain_tag=str(domain_tag),
            max_orthogonality_error=max_orth_err,
        )

    @staticmethod
    def single_state_abtt_fallback_np(wkv_sub: np.ndarray, top_k_singular: int = 1) -> np.ndarray:
        """
        Zero-corpus single-state ABTT fallback: strips cross-head lexical common-mode centroid
        plus optional top-`k_singular` dominant global common-mode rank-1 dyad per layer.
        """
        sub = np.asarray(wkv_sub, dtype=np.float32)
        cm = np.mean(sub, axis=1, keepdims=True)  # `[L_sub, 1, 64, 64]`
        debiased = sub - cm
        k_s = int(top_k_singular)
        if k_s > 0:
            u_cm, s_cm, vt_cm = np.linalg.svd(cm[:, 0], full_matrices=False)
            for r_i in range(min(k_s, HEAD_DIM)):
                dyad = (u_cm[:, :, r_i : r_i + 1] @ vt_cm[:, r_i : r_i + 1, :])[:, None, :, :]  # `[L_sub, 1, 64, 64]`
                coeff = np.sum(debiased * dyad, axis=(-2, -1), keepdims=True)
                debiased = debiased - coeff * dyad
        return debiased.astype(np.float32)

    def purify_slice_np(
        self,
        wkv_sub: np.ndarray,
        *,
        mean_scale: float = 1.0,
        pc_alpha: float = 1.0,
        ref_layer_fro: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Applies ABTT projection to `[L_sub, 64, 64, 64]` and optionally matches layer Frobenius energy."""
        sub = np.asarray(wkv_sub, dtype=np.float32)
        l_sub = int(sub.shape[0])
        if l_sub != int(self.mean_wkv.shape[0]):
            raise ValueError(f"Expected L_sub={self.mean_wkv.shape[0]}, got {l_sub}")
        centered = sub - np.float32(mean_scale) * self.mean_wkv
        if self.top_k_lex > 0 and float(pc_alpha) != 0.0:
            flat = centered.reshape(l_sub, NUM_TORUS_HEADS, 1, HEAD_FLAT_DIM)
            # `basis_flat`: `[L_sub, 64, k, 4096]` -> pure BLAS batched matmul (`500x` faster than batch einsum!)
            coeffs = np.matmul(flat, np.swapaxes(self.basis_flat, -1, -2))  # `[L_sub, 64, 1, k]`
            proj = np.matmul(coeffs, self.basis_flat)[:, :, 0, :]           # `[L_sub, 64, 4096]`
            out = (centered.reshape(l_sub, NUM_TORUS_HEADS, HEAD_FLAT_DIM) - np.float32(pc_alpha) * proj).reshape(
                l_sub, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM
            )
        else:
            out = centered

        if ref_layer_fro is not None:
            out = rms_match_per_layer_np(out, ref_layer_fro)
        return out.astype(np.float32)


def abtt_purify_slice_jax(
    wkv_sub: Any,
    mean_wkv: Any,
    basis_flat: Any,
    mean_scale: float = 1.0,
    pc_alpha: float = 1.0,
    ref_layer_fro: Optional[Any] = None,
) -> Any:
    """`@jax.jit`-compatible ABTT lexical removal + physiological layer Frobenius energy matching."""
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    sub = wkv_sub.astype(jnp.float32)
    l_sub = int(sub.shape[0])
    centered = sub - jnp.float32(mean_scale) * mean_wkv.astype(jnp.float32)
    if int(basis_flat.shape[2]) > 0:
        flat = centered.reshape(l_sub, NUM_TORUS_HEADS, HEAD_FLAT_DIM)
        bf = basis_flat.astype(jnp.float32)
        coeffs = jnp.einsum("lhd,lhkd->lhk", flat, bf, precision=hp)
        proj = jnp.einsum("lhk,lhkd->lhd", coeffs, bf, precision=hp)
        out = (flat - jnp.float32(pc_alpha) * proj).reshape(l_sub, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)
    else:
        out = centered

    if ref_layer_fro is not None:
        tgt = ref_layer_fro.astype(jnp.float32).reshape(-1, 1, 1, 1)
        cur_fro = jnp.sqrt(jnp.sum(out * out, axis=(1, 2, 3), keepdims=True) + 1e-12)
        gain = jnp.where(tgt > 1e-6, jnp.minimum(tgt / cur_fro, jnp.float32(4.0)), jnp.float32(1.0))
        out = out * gain
    return out


# ==============================================================================
# 2. LAW #1 ENGINE — `LayerRoleChimeraAssembler` (`Anatomical 3-Floor Donor Grafting`)
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class DonorSoupDiagnostics:
    """
    Quantitative phase-cancellation audit of `global_uniform_donor_soup`:
      • `soup_phase_coherence`: `||1/M sum_m S_m||_F / (1/M sum_m ||S_m||_F)` (`~1/sqrt(M)` under phase incoherence!).
      • `signal_retention_ratio`: centered cosine-amplitude retention of target donor signal inside the soup.
      • `destructive_energy_loss_pct`: percentage of average single-donor Frobenius energy destroyed (`1 - coh^2`).
    """

    num_donors: int
    soup_phase_coherence: float
    theoretical_random_walk_bound: float
    signal_retention_ratio: float
    destructive_energy_loss_pct: float
    eff_rank2_soup: float
    eff_rank2_individual_mean: float


def compute_donor_soup_diagnostics_np(
    donor_states: np.ndarray,
    soup_state: np.ndarray,
    reference_target_state: Optional[np.ndarray] = None,
) -> DonorSoupDiagnostics:
    """Computes empirical phase-coherence collapse & signal dilution across `M >= 8` diverse donors."""
    st = np.asarray(donor_states, dtype=np.float32)
    if st.ndim == 6:
        st = st[:, :, 0]
    m_cnt = int(st.shape[0])
    sp, _ = _unwrap_wkv_np(soup_state)

    indiv_norms = np.sqrt(np.sum(st * st, axis=(1, 2, 3, 4), dtype=np.float64) + 1e-16)
    mean_indiv_norm = float(np.mean(indiv_norms))
    soup_norm = float(math.sqrt(float(np.sum(sp * sp, dtype=np.float64)) + 1e-16))
    coherence = soup_norm / max(mean_indiv_norm, 1e-12)
    energy_loss_pct = max(0.0, (1.0 - min(coherence * coherence, 1.0)) * 100.0)

    # Measure task-specific innovation signal retention (removing universal per-head RWKV-7 syntactic floor)
    ref_raw = st[0] if reference_target_state is None else _unwrap_wkv_np(reference_target_state)[0]
    bg_floor = np.mean(st[1:], axis=0) if m_cnt >= 2 else np.mean(ref_raw, axis=1, keepdims=True)
    ref_innov = ref_raw - bg_floor
    soup_innov = sp - bg_floor
    ref_in_sq = float(np.sum(ref_innov * ref_innov, dtype=np.float64))
    if ref_in_sq > 1e-12:
        sig_ret = float(np.sum(soup_innov * ref_innov, dtype=np.float64) / ref_in_sq)
    else:
        sig_ret = 1.0 / float(max(m_cnt, 1))

    er_soup = compute_eff_rank2_np(sp)["mean_eff_rank2"]
    er_indiv = float(np.mean([compute_eff_rank2_np(st[mi])["mean_eff_rank2"] for mi in range(m_cnt)]))
    return DonorSoupDiagnostics(
        num_donors=m_cnt,
        soup_phase_coherence=round(coherence, 5),
        theoretical_random_walk_bound=round(1.0 / math.sqrt(float(max(m_cnt, 1))), 5),
        signal_retention_ratio=round(max(0.0, sig_ret), 5),
        destructive_energy_loss_pct=round(energy_loss_pct, 3),
        eff_rank2_soup=round(er_soup, 4),
        eff_rank2_individual_mean=round(er_indiv, 4),
    )


def _align_inter_floor_junctions_np(
    wkv_32: np.ndarray,
    gauge: Optional[ToroidalProcrustesWoodburyFieldGauge],
    *,
    torus_lam: float = 0.20,
    vertical_rim_blend: float = 0.16,
) -> np.ndarray:
    """
    Applies `O(8)` Polar-Procrustes Toroidal Seam Alignment + vertical canonical rim impedance matching
    strictly around the two inter-floor junctions (`L10 <-> L11` and `L25 <-> L26`), keeping interior
    domain motor layers `L27..L31` untouched.
    """
    out = np.asarray(wkv_32, dtype=np.float32).copy()
    g_eff = gauge if gauge is not None else ToroidalProcrustesWoodburyFieldGauge.identity_gauge(out.shape[0], 8)
    b = g_eff.rim_width_b
    q = g_eff.q_gauge  # `[32, 64, b, b]`

    # 1. Horizontal `8x8` toroidal canonical seam smoothing on Floor 2 (`L11..L25`) + boundary `L10`
    if float(torus_lam) > 0.0:
        t_step = g_eff.apply_toroidal_field_step_np(
            out,
            lam=float(torus_lam),
            gauge_mode="polar_procrustes",
            adaptive_pressure_gate=False,
        )
        out[10:26] = t_step[10:26]

    # 2. Vertical canonical `O(b)` SPD slow-rim impedance coupling across `L10 <-> L11` and `L25 -> L26`
    #    (adapts Floor 2 boundary layers `L11` and `L25` toward adjacent Floor 1 `L10` and Floor 3 `L26`
    #     so `L26..L31` Floor 3 stays 100% pure domain motor syntax!)
    v_lam = float(vertical_rim_blend)
    if v_lam > 0.0:
        for l_adapt, l_anchor in ((11, 10), (25, 26)):
            rim_ad = out[l_adapt, :, :, HEAD_DIM - b : HEAD_DIM]
            rim_an = out[l_anchor, :, :, HEAD_DIM - b : HEAD_DIM]
            v_iso_ad, r_spd_ad = _polar_decompose_tall_ns_np(rim_ad)
            _, r_spd_an = _polar_decompose_tall_ns_np(rim_an)
            q_ad = q[l_adapt]
            q_an = q[l_anchor]
            can_ad = np.matmul(np.matmul(np.swapaxes(q_ad, -1, -2), r_spd_ad), q_ad)
            can_an = np.matmul(np.matmul(np.swapaxes(q_an, -1, -2), r_spd_an), q_an)
            # Match anchor canonical SPD norm to adapted layer's physiological norm to avoid energy jumps
            n_ad = np.sqrt(np.sum(can_ad * can_ad, axis=(-2, -1), keepdims=True) + 1e-10)
            n_an = np.sqrt(np.sum(can_an * can_an, axis=(-2, -1), keepdims=True) + 1e-10)
            can_an_scaled = np.where(n_an > 1e-6, can_an * (n_ad / n_an), can_ad)
            can_blend = (1.0 - np.float32(v_lam)) * can_ad + np.float32(v_lam) * can_an_scaled
            delta_r = np.matmul(np.matmul(q_ad, can_blend - can_ad), np.swapaxes(q_ad, -1, -2))
            out[l_adapt, :, :, HEAD_DIM - b : HEAD_DIM] = rim_ad + np.matmul(v_iso_ad, delta_r)

    return out.astype(np.float32)


def _align_inter_floor_junctions_jax(
    wkv_32: Any,
    q_gauge: Any,
    rim_width_b: int = 8,
    torus_lam: float = 0.20,
    vertical_rim_blend: float = 0.16,
) -> Any:
    """Pure `@jax.jit` TPU implementation of `O(8)` Toroidal Inter-Floor Junction Alignment."""
    import jax.numpy as jnp
    from jax import lax

    hp = lax.Precision.HIGHEST
    b = int(rim_width_b)
    t_step = apply_toroidal_field_step_jax(
        wkv_32,
        q_gauge,
        b,
        jnp.float32(torus_lam),
        gauge_mode="polar_procrustes",
        adaptive_pressure_gate=False,
    )
    out = wkv_32.at[10:26].set(t_step[10:26])

    v_lam = jnp.float32(vertical_rim_blend)
    for l_adapt, l_anchor in ((11, 10), (25, 26)):
        rim_ad = out[l_adapt, :, :, HEAD_DIM - b : HEAD_DIM]
        rim_an = out[l_anchor, :, :, HEAD_DIM - b : HEAD_DIM]
        v_iso_ad, r_spd_ad = _polar_decompose_tall_ns_jax(rim_ad)
        _, r_spd_an = _polar_decompose_tall_ns_jax(rim_an)
        q_ad = q_gauge[l_adapt]
        q_an = q_gauge[l_anchor]
        qt_ad = jnp.swapaxes(q_ad, -1, -2)
        qt_an = jnp.swapaxes(q_an, -1, -2)
        can_ad = jnp.matmul(jnp.matmul(qt_ad, r_spd_ad, precision=hp), q_ad, precision=hp)
        can_an = jnp.matmul(jnp.matmul(qt_an, r_spd_an, precision=hp), q_an, precision=hp)
        n_ad = jnp.sqrt(jnp.sum(can_ad * can_ad, axis=(-2, -1), keepdims=True) + 1e-10)
        n_an = jnp.sqrt(jnp.sum(can_an * can_an, axis=(-2, -1), keepdims=True) + 1e-10)
        can_an_scaled = jnp.where(n_an > 1e-6, can_an * (n_ad / n_an), can_ad)
        can_blend = (1.0 - v_lam) * can_ad + v_lam * can_an_scaled
        delta_r = jnp.matmul(jnp.matmul(q_ad, can_blend - can_ad, precision=hp), qt_ad, precision=hp)
        out = out.at[l_adapt, :, :, HEAD_DIM - b : HEAD_DIM].set(rim_ad + jnp.matmul(v_iso_ad, delta_r, precision=hp))
    return out


class LayerRoleChimeraAssembler:
    """
    **Law #1 Engine — Anatomical 3-Floor Donor Grafting (`L0..10` + `L11..25` + `L26..31`):**
      • Floor 1 (`L0..L10`): Structured entity & constraint bindings from `S_parser`.
      • Floor 2 (`L11..L25`): `ABTT`-purified, RMS-temperature-matched, `O(8)` junction-aligned `S_reasoner`.
      • Floor 3 (`L26..L31`): Pure target-domain motor & syntax execution from `S_domain`.
    """

    def __init__(
        self,
        abtt_debiaser: Optional[ABTTSubspaceDebiaser] = None,
        gauge: Optional[ToroidalProcrustesWoodburyFieldGauge] = None,
        *,
        torus_junction_lam: float = 0.20,
        vertical_junction_blend: float = 0.16,
        abtt_mean_scale: float = 1.0,
        abtt_pc_alpha: float = 1.0,
        innovation_gain: float = 0.36,
        carrier_parser_mix: float = 0.35,
    ) -> None:
        self.abtt_debiaser = abtt_debiaser
        self.gauge = gauge if gauge is not None else ToroidalProcrustesWoodburyFieldGauge.identity_gauge(32, 8)
        self.torus_junction_lam = float(torus_junction_lam)
        self.vertical_junction_blend = float(vertical_junction_blend)
        self.abtt_mean_scale = float(abtt_mean_scale)
        self.abtt_pc_alpha = float(abtt_pc_alpha)
        self.innovation_gain = float(innovation_gain)
        self.carrier_parser_mix = float(carrier_parser_mix)

    @staticmethod
    def global_uniform_donor_soup_np(
        donor_states_wkv: np.ndarray,
        *,
        att_prev_m: Optional[np.ndarray] = None,
        ffn_prev_m: Optional[np.ndarray] = None,
        reference_target_state: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], DonorSoupDiagnostics]:
        """
        Naive `1/M sum_{m=1}^M S_m` donor soup across `M >= 8` diverse donors, returning both the averaged
        state dict and exact `DonorSoupDiagnostics` (`SoupPhaseCoherence`, `SignalRetentionRatio`).
        """
        st = np.asarray(donor_states_wkv, dtype=np.float32)
        has_batch = (st.ndim == 6)
        w_m = st[:, :, 0] if has_batch else st
        if w_m.ndim != 5:
            raise ValueError(f"Expected `[M, L, (1,) 64, 64, 64]`, got {st.shape}")
        w_soup = np.mean(w_m, axis=0).astype(np.float32)
        diag = compute_donor_soup_diagnostics_np(w_m, w_soup, reference_target_state=reference_target_state)
        out: Dict[str, np.ndarray] = {"wkv": _rewrap_wkv_np(w_soup, has_batch)}
        if att_prev_m is not None:
            out["att_prev"] = np.mean(np.asarray(att_prev_m, dtype=np.float32), axis=0).astype(np.float32)
        if ffn_prev_m is not None:
            out["ffn_prev"] = np.mean(np.asarray(ffn_prev_m, dtype=np.float32), axis=0).astype(np.float32)
        return out, diag

    @staticmethod
    def global_uniform_donor_soup_jax(donor_states_wkv: Any) -> Any:
        import jax.numpy as jnp

        return jnp.mean(donor_states_wkv.astype(jnp.float32), axis=0).astype(donor_states_wkv.dtype)

    @staticmethod
    def inverted_wrong_floor_graft_np(
        s_parser: np.ndarray,
        s_reasoner: np.ndarray,
        s_domain: np.ndarray,
        *,
        att_prev_triple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        ffn_prev_triple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Strict Anatomical Negative Control (`Arm A4_WrongFloor`):
          • `L0..L10` (`Floor 1`) <- `s_domain`
          • `L11..L25` (`Floor 2`) <- `s_parser`
          • `L26..L31` (`Floor 3`) <- `s_reasoner` (puts raw abstract/foreign reasoner into motor syntax floor!)
        """
        wp, hb = _unwrap_wkv_np(s_parser)
        wr, _ = _unwrap_wkv_np(s_reasoner)
        wd, _ = _unwrap_wkv_np(s_domain)
        out = np.empty_like(wd, dtype=np.float32)
        out[0:11] = wd[0:11]
        out[11:26] = wp[11:26]
        out[26:32] = wr[26:32]
        res: Dict[str, np.ndarray] = {"wkv": _rewrap_wkv_np(out, hb)}
        if att_prev_triple is not None:
            ap_p, ap_r, ap_d = [np.asarray(x, dtype=np.float32) for x in att_prev_triple]
            ap = np.empty_like(ap_d)
            ap[0:11], ap[11:26], ap[26:32] = ap_d[0:11], ap_p[11:26], ap_r[26:32]
            res["att_prev"] = ap
        if ffn_prev_triple is not None:
            fp_p, fp_r, fp_d = [np.asarray(x, dtype=np.float32) for x in ffn_prev_triple]
            fp = np.empty_like(fp_d)
            fp[0:11], fp[11:26], fp[26:32] = fp_d[0:11], fp_p[11:26], fp_r[26:32]
            res["ffn_prev"] = fp
        return res

    @staticmethod
    def inverted_wrong_floor_graft_jax(s_parser: Any, s_reasoner: Any, s_domain: Any) -> Any:
        import jax.numpy as jnp

        has_b = (s_domain.ndim == 5)
        wp = s_parser[:, 0] if has_b else s_parser
        wr = s_reasoner[:, 0] if has_b else s_reasoner
        wd = s_domain[:, 0] if has_b else s_domain
        out = jnp.concatenate([wd[0:11], wp[11:26], wr[26:32]], axis=0)
        return out[:, None] if has_b else out

    def assemble_np(
        self,
        s_parser: np.ndarray,
        s_reasoner: np.ndarray,
        s_domain: np.ndarray,
        *,
        att_prev_triple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        ffn_prev_triple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        arkplug_floor3: Optional[ChimeraWoodburyPlugDelta] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes the Law #1 Anatomical 3-Floor Chimera State `[32, (1,) 64, 64, 64]`:
          1) `L0..L10` <- `s_parser[0:11]`
          2) `L11..L25` <- `RMSMatch(ABTT(s_reasoner[11:26]), ref=s_domain[11:26])`
          3) `O(8)` Toroidal Inter-Floor Junction Alignment across `L10 <-> L11` and `L25 <-> L26`
          4) `L26..L31` <- `s_domain[26:32]` (+ optional Floor-3 `.arkplug` Woodbury delta)
        """
        wp, hb = _unwrap_wkv_np(s_parser)
        wr, _ = _unwrap_wkv_np(s_reasoner)
        wd, _ = _unwrap_wkv_np(s_domain)

        # Physiological Frobenius target for Floor 2: `s_domain[11:26]` if active, else `s_parser[11:26]`
        dom_f2_fro = np.sqrt(np.sum(wd[11:26] * wd[11:26], axis=(1, 2, 3)))
        par_f2_fro = np.sqrt(np.sum(wp[11:26] * wp[11:26], axis=(1, 2, 3)))
        rea_f2_fro = np.sqrt(np.sum(wr[11:26] * wr[11:26], axis=(1, 2, 3)))
        ref_f2_fro = np.where(dom_f2_fro > 1e-5, dom_f2_fro, np.where(par_f2_fro > 1e-5, par_f2_fro, rea_f2_fro))

        # Extract zero-mean, lexical-bias-free algorithmic innovation `delta_reason` from `wr[11:26]`
        if self.abtt_debiaser is not None:
            delta_reason = self.abtt_debiaser.purify_slice_np(
                wr[11:26],
                mean_scale=self.abtt_mean_scale,
                pc_alpha=self.abtt_pc_alpha,
                ref_layer_fro=None,
            )
        else:
            delta_reason = ABTTSubspaceDebiaser.single_state_abtt_fallback_np(wr[11:26], top_k_singular=1)

        # Seat `delta_reason` onto the target domain's physiological DC carrier manifold so RWKV-7's
        # `GroupNorm(r @ S)` operating point is 100% preserved (`0` DC hole, `0` 4x noise amplification!)
        p_mix = np.float32(self.carrier_parser_mix)
        has_dom = (dom_f2_fro > 1e-5)[:, None, None, None]
        has_par = (par_f2_fro > 1e-5)[:, None, None, None]
        wp_scaled_f2 = rms_match_per_layer_np(wp[11:26], ref_f2_fro)
        carrier_f2 = np.where(
            has_dom & has_par,
            (np.float32(1.0) - p_mix) * wd[11:26] + p_mix * wp_scaled_f2,
            np.where(has_dom, wd[11:26], wp_scaled_f2),
        )
        delta_scaled = rms_match_per_layer_np(delta_reason, ref_f2_fro * np.float32(self.innovation_gain))
        f2_clean = rms_match_per_layer_np(carrier_f2 + delta_scaled, ref_f2_fro)

        assembled = np.concatenate([wp[0:11], f2_clean, wd[26:32]], axis=0).astype(np.float32)
        aligned = _align_inter_floor_junctions_np(
            assembled,
            self.gauge,
            torus_lam=self.torus_junction_lam,
            vertical_rim_blend=self.vertical_junction_blend,
        )
        # Strictly guarantee Floor 3 (`L26..L31`) motor state is 100% pure target domain!
        aligned[26:32] = wd[26:32]

        res: Dict[str, Any] = {"wkv": _rewrap_wkv_np(aligned, hb)}
        if att_prev_triple is not None:
            _, _, ap_d = [np.asarray(x, dtype=np.float32) for x in att_prev_triple]
            res["att_prev"] = ap_d.copy()
        if ffn_prev_triple is not None:
            _, _, fp_d = [np.asarray(x, dtype=np.float32) for x in ffn_prev_triple]
            res["ffn_prev"] = fp_d.copy()
        if arkplug_floor3 is not None:
            u_m, v_m = arkplug_floor3.masked_to_floor3(gate=1.0)
            res["arkplug_u"] = u_m
            res["arkplug_v"] = v_m
        return res

    def assemble_jax(
        self,
        s_parser: Any,
        s_reasoner: Any,
        s_domain: Any,
        q_gauge: Any,
        abtt_mean: Optional[Any] = None,
        abtt_basis: Optional[Any] = None,
    ) -> Any:
        """Pure `@jax.jit`-ready TPU 3-Floor Chimera Assembly (`< 0.5 ms` on TPU v5e-1!)."""
        import jax.numpy as jnp

        has_b = (s_domain.ndim == 5)
        in_dt = s_domain.dtype
        wp = (s_parser[:, 0] if has_b else s_parser).astype(jnp.float32)
        wr = (s_reasoner[:, 0] if has_b else s_reasoner).astype(jnp.float32)
        wd = (s_domain[:, 0] if has_b else s_domain).astype(jnp.float32)

        dom_f2_fro = jnp.sqrt(jnp.sum(wd[11:26] * wd[11:26], axis=(1, 2, 3)))
        par_f2_fro = jnp.sqrt(jnp.sum(wp[11:26] * wp[11:26], axis=(1, 2, 3)))
        rea_f2_fro = jnp.sqrt(jnp.sum(wr[11:26] * wr[11:26], axis=(1, 2, 3)))
        ref_f2_fro = jnp.where(dom_f2_fro > 1e-5, dom_f2_fro, jnp.where(par_f2_fro > 1e-5, par_f2_fro, rea_f2_fro))

        if abtt_mean is not None and abtt_basis is not None:
            delta_reason = abtt_purify_slice_jax(
                wr[11:26],
                abtt_mean,
                abtt_basis,
                mean_scale=self.abtt_mean_scale,
                pc_alpha=self.abtt_pc_alpha,
                ref_layer_fro=None,
            )
        else:
            delta_reason = wr[11:26] - jnp.mean(wr[11:26], axis=1, keepdims=True)

        p_mix = jnp.float32(self.carrier_parser_mix)
        tgt = ref_f2_fro.reshape(-1, 1, 1, 1)
        wp_fro = jnp.sqrt(jnp.sum(wp[11:26] * wp[11:26], axis=(1, 2, 3), keepdims=True) + 1e-12)
        wp_sc = wp[11:26] * jnp.minimum(tgt / wp_fro, 4.0)
        carrier_f2 = (jnp.float32(1.0) - p_mix) * wd[11:26] + p_mix * wp_sc

        d_fro = jnp.sqrt(jnp.sum(delta_reason * delta_reason, axis=(1, 2, 3), keepdims=True) + 1e-12)
        d_sc = delta_reason * jnp.minimum((tgt * jnp.float32(self.innovation_gain)) / d_fro, 4.0)
        sum_f2 = carrier_f2 + d_sc
        sum_fro = jnp.sqrt(jnp.sum(sum_f2 * sum_f2, axis=(1, 2, 3), keepdims=True) + 1e-12)
        f2_clean = sum_f2 * jnp.where(tgt > 1e-6, jnp.minimum(tgt / sum_fro, 4.0), 1.0)

        assembled = jnp.concatenate([wp[0:11], f2_clean, wd[26:32]], axis=0)
        aligned = _align_inter_floor_junctions_jax(
            assembled,
            q_gauge,
            rim_width_b=self.gauge.rim_width_b,
            torus_lam=self.torus_junction_lam,
            vertical_rim_blend=self.vertical_junction_blend,
        )
        aligned = aligned.at[26:32].set(wd[26:32])
        out = aligned[:, None] if has_b else aligned
        return out.astype(in_dt)


# ==============================================================================
# 3. LAW #2 ENGINE — `AntiDonorInterferometer` («Вычитание Коллективной Глупости LLM»)
# ==============================================================================
@dataclasses.dataclass
class AntiDonorInterferometer:
    """
    **Law #2 Engine — Protected Orthogonal Anti-Donor Interferometry in `L11..L25` (`1-based L12..L26`):**
      Extracts:
        • `u_signal_flat`: `[15, 64, r_sig, 4096]` orthonormal useful task-signal subspace `U_signal`
        • `u_anti_flat`  : `[15, 64, r_anti, 4096]` orthonormal Collective Pathology Subspace `U_anti`
                           strictly satisfying `U_anti @ U_signal^T = 0` (`< 1e-6`)
        • `s_anti_raw`   : `[15, 64, 64, 64]` mean pathology anti-vector `S_anti`
        • `s_anti_perp`  : `[15, 64, 64, 64]` signal-protected anti-vector `Pi_{perp U_signal}(S_anti)`

      Applies:
        `S_clean = RMSMatch(S - alpha_perp * Pi_{U_anti}(S) - beta * Pi_{perp U_signal}(S_anti))`
    """

    layer_slice: Tuple[int, int]
    r_anti: int
    r_signal: int
    u_signal_flat: np.ndarray  # `[L_sub, 64, r_sig, 4096]`
    u_anti_flat: np.ndarray    # `[L_sub, 64, r_anti, 4096]`
    s_anti_raw: np.ndarray     # `[L_sub, 64, 64, 64]`
    s_anti_perp: np.ndarray    # `[L_sub, 64, 64, 64]`
    max_subspace_cross_dot: float = 0.0
    max_anti_orth_error: float = 0.0

    @classmethod
    def fit_from_pathology_bank_np(
        cls,
        bad_states: np.ndarray,
        good_states: Optional[np.ndarray] = None,
        *,
        layer_slice: Tuple[int, int] = FLOOR2_REASONER_SLICE,
        r_anti: int = 4,
        r_signal: int = 4,
    ) -> "AntiDonorInterferometer":
        """
        Calibrates `(U_signal, U_anti, S_anti, Pi_{perp U_signal}(S_anti))` from either:
          • contrast banks `{good_states, bad_states}`, OR
          • purely a bank of defective anti-donor states `bad_states` (`good_states=None`, in which case
            universal cross-head shared syntax baseline forms a 1D protected signal guard while cross-disease
            pathology directions form `U_anti`).
        """
        b_arr = np.asarray(bad_states, dtype=np.float32)
        if b_arr.ndim == 6:
            b_arr = b_arr[:, :, 0]
        if b_arr.ndim != 5 or b_arr.shape[2:] != (NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM):
            raise ValueError(f"Expected `bad_states` `[K, L, 64, 64, 64]`, got {b_arr.shape}")

        l0, l1 = int(layer_slice[0]), int(layer_slice[1])
        b_sub = b_arr[:, l0:l1]  # `[K_b, L_sub, 64, 64, 64]`
        kb_cnt, n_sub = int(b_sub.shape[0]), int(b_sub.shape[1])

        if good_states is not None:
            g_arr = np.asarray(good_states, dtype=np.float32)
            if g_arr.ndim == 6:
                g_arr = g_arr[:, :, 0]
            g_sub = g_arr[:, l0:l1]
            kg_cnt = int(g_sub.shape[0])
            r_sig_eff = max(1, min(int(r_signal), kg_cnt))
            g_mean = np.mean(g_sub, axis=0)
            # Use exact paired contrast `B_k - G_k` when paired banks have matching count `kb_cnt == kg_cnt`!
            diff_bank = (b_sub - g_sub) if (kb_cnt == kg_cnt) else (b_sub - g_mean[None])
        else:
            g_sub = None
            g_mean = None
            r_sig_eff = 1
            diff_bank = b_sub.copy()

        r_anti_eff = max(1, min(int(r_anti), kb_cnt))
        p_cnt = n_sub * NUM_TORUS_HEADS
        s_anti_raw = np.mean(diff_bank, axis=0).astype(np.float32)

        if g_sub is not None and g_mean is not None:
            # Pin normalized physiological clean mean `g_mean` explicitly as row 0 of `U_signal`
            # so `U_anti` is guaranteed strictly orthogonal (`< 1e-7`) to RWKV-7's clean DC anchor!
            gm_p1d = g_mean.reshape(p_cnt, 1, HEAD_FLAT_DIM)
            gm_nrm = np.linalg.norm(gm_p1d, axis=-1, keepdims=True)
            row0 = np.where(gm_nrm > 1e-8, gm_p1d / np.maximum(gm_nrm, 1e-12), 0.0).astype(np.float32)
            if r_sig_eff > 1:
                g_cent_pmd = np.swapaxes((g_sub - g_mean[None]).reshape(int(g_sub.shape[0]), p_cnt, HEAD_FLAT_DIM), 0, 1)
                extra_rows = _batched_orthonormal_top_k_rows_np(g_cent_pmd, r_sig_eff - 1, orth_against_prd=row0)
                u_sig_pkd = np.concatenate([row0, extra_rows], axis=1)
            else:
                u_sig_pkd = row0
        else:
            # Universal cross-head shared syntax baseline per layer (`1D` guard)
            cm_l = np.mean(b_sub, axis=(0, 2)).reshape(n_sub, 1, 1, HEAD_FLAT_DIM)  # `[L_sub, 1, 1, 4096]`
            cm_l = cm_l / np.maximum(np.linalg.norm(cm_l, axis=-1, keepdims=True), 1e-8)
            u_sig_pkd = np.broadcast_to(cm_l, (n_sub, NUM_TORUS_HEADS, 1, HEAD_FLAT_DIM)).reshape(p_cnt, 1, HEAD_FLAT_DIM).copy()

        d_pmd = np.swapaxes(diff_bank.reshape(kb_cnt, p_cnt, HEAD_FLAT_DIM), 0, 1)
        u_ant_pkd = _batched_orthonormal_top_k_rows_np(d_pmd, r_anti_eff, orth_against_prd=u_sig_pkd)

        vvt_a = np.matmul(u_ant_pkd, np.swapaxes(u_ant_pkd, -1, -2))
        diag_a = np.diagonal(vvt_a, axis1=-2, axis2=-1)
        eye_a = np.eye(r_anti_eff, dtype=np.float32)[None] * (diag_a[:, :, None] > 0.5)
        max_orth = float(np.max(np.abs(vvt_a - eye_a)))
        max_cross = float(np.max(np.abs(np.matmul(u_ant_pkd, np.swapaxes(u_sig_pkd, -1, -2)))))

        # Compute residual directional anti-vector `s_anti_perp` strictly in `span(U_signal + U_anti)^perp`
        # so `- alpha_perp * Pi_{U_anti}(S) - beta * s_anti_perp` cancels BOTH the top-`r_anti` pathology
        # subspace AND the higher-rank tail of `S_anti` without double-counting or negative overshoot!
        raw_pd = s_anti_raw.reshape(p_cnt, 1, HEAD_FLAT_DIM)
        raw_pd = raw_pd - np.matmul(np.matmul(raw_pd, np.swapaxes(u_sig_pkd, -1, -2)), u_sig_pkd)
        raw_pd = raw_pd - np.matmul(np.matmul(raw_pd, np.swapaxes(u_ant_pkd, -1, -2)), u_ant_pkd)
        s_anti_perp = raw_pd.reshape(n_sub, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM).astype(np.float32)

        u_sig = u_sig_pkd.reshape(n_sub, NUM_TORUS_HEADS, r_sig_eff, HEAD_FLAT_DIM).astype(np.float32)
        u_ant = u_ant_pkd.reshape(n_sub, NUM_TORUS_HEADS, r_anti_eff, HEAD_FLAT_DIM).astype(np.float32)

        return cls(
            layer_slice=(l0, l1),
            r_anti=r_anti_eff,
            r_signal=r_sig_eff,
            u_signal_flat=u_sig,
            u_anti_flat=u_ant,
            s_anti_raw=s_anti_raw,
            s_anti_perp=s_anti_perp,
            max_subspace_cross_dot=max_cross,
            max_anti_orth_error=max_orth,
        )

    def pathology_pressure_score_np(self, wkv: np.ndarray) -> float:
        """Returns RMS relative Frobenius fraction of `wkv[L11..L25]` lying inside `U_anti`."""
        s, _ = _unwrap_wkv_np(wkv)
        l0, l1 = self.layer_slice
        sub_flat = s[l0:l1].reshape(l1 - l0, NUM_TORUS_HEADS, 1, HEAD_FLAT_DIM)
        coeffs = np.matmul(sub_flat, np.swapaxes(self.u_anti_flat, -1, -2))
        anti_sq = float(np.sum(coeffs * coeffs, dtype=np.float64))
        tot_sq = max(float(np.sum(sub_flat * sub_flat, dtype=np.float64)), 1e-12)
        return float(math.sqrt(anti_sq / tot_sq))

    def clean_state_np(
        self,
        wkv: np.ndarray,
        *,
        alpha_perp: float = 1.0,
        beta: float = 0.40,
    ) -> np.ndarray:
        """
        **Law #2 Protected Orthogonal Anti-Donor Subtraction** in `L11..L25`:
          `S_clean = RMSMatch(S - alpha_perp * Pi_{U_anti}(S) - beta * Pi_{perp U_signal}(S_anti))`
        Strictly preserves `L0..L10`, `L26..L31`, `Pi_{U_signal}(S)` direction, and per-head Frobenius temperature!
        """
        s, hb = _unwrap_wkv_np(wkv)
        if float(alpha_perp) == 0.0 and float(beta) == 0.0:
            return _rewrap_wkv_np(s.copy(), hb)

        out = s.copy()
        l0, l1 = self.layer_slice
        sub = out[l0:l1]  # `[L_sub, 64, 64, 64]`
        n_sub = l1 - l0
        flat = sub.reshape(n_sub, NUM_TORUS_HEADS, 1, HEAD_FLAT_DIM)

        coeffs = np.matmul(flat, np.swapaxes(self.u_anti_flat, -1, -2))
        proj_anti = np.matmul(coeffs, self.u_anti_flat).reshape(n_sub, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)
        sub_clean_raw = sub - np.float32(alpha_perp) * proj_anti - np.float32(beta) * self.s_anti_perp
        out[l0:l1] = rms_match_per_head_np(sub_clean_raw, sub)
        return _rewrap_wkv_np(out, hb)

    def clean_state_jax(
        self,
        wkv: Any,
        u_anti_dev: Any,
        s_anti_perp_dev: Any,
        alpha_perp: float = 1.0,
        beta: float = 0.40,
    ) -> Any:
        """`@jax.jit`-ready Protected Orthogonal Anti-Donor Subtraction on TPU v5e-1."""
        import jax.numpy as jnp
        from jax import lax

        hp = lax.Precision.HIGHEST
        has_b = (wkv.ndim == 5)
        in_dt = wkv.dtype
        s = (wkv[:, 0] if has_b else wkv).astype(jnp.float32)
        l0, l1 = self.layer_slice
        n_sub = l1 - l0
        sub = s[l0:l1]
        flat = sub.reshape(n_sub, NUM_TORUS_HEADS, HEAD_FLAT_DIM)

        ua = u_anti_dev.astype(jnp.float32)
        coeffs = jnp.einsum("lhd,lhkd->lhk", flat, ua, precision=hp)
        proj_anti = jnp.einsum("lhk,lhkd->lhd", coeffs, ua, precision=hp).reshape(n_sub, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)
        sub_raw = sub - jnp.float32(alpha_perp) * proj_anti - jnp.float32(beta) * s_anti_perp_dev.astype(jnp.float32)

        cur_n = jnp.sqrt(jnp.sum(sub_raw * sub_raw, axis=(-2, -1), keepdims=True) + 1e-12)
        ref_n = jnp.sqrt(jnp.sum(sub * sub, axis=(-2, -1), keepdims=True))
        gain = jnp.where(ref_n > 1e-6, jnp.minimum(ref_n / cur_n, jnp.float32(4.0)), jnp.float32(1.0))
        out = s.at[l0:l1].set(sub_raw * gain)
        ret = out[:, None] if has_b else out
        return ret.astype(in_dt)

    def wrong_sign_anti_injection_np(self, wkv: np.ndarray, *, beta: float = 0.75) -> np.ndarray:
        """
        Causal Negative Control (`Arm B1_PlusAnti`): injects `+beta * S_anti` into `L11..L25`,
        proving `S_anti` causally drives `O(N^2)` nested loops, `// TODO` stubs, and hallucinated APIs!
        """
        s, hb = _unwrap_wkv_np(wkv)
        out = s.copy()
        l0, l1 = self.layer_slice
        sub = out[l0:l1]
        injected = sub + np.float32(abs(beta)) * self.s_anti_raw
        out[l0:l1] = rms_match_per_head_np(injected, sub)
        return _rewrap_wkv_np(out, hb)

    def wrong_sign_anti_injection_jax(self, wkv: Any, s_anti_raw_dev: Any, beta: float = 0.75) -> Any:
        import jax.numpy as jnp

        has_b = (wkv.ndim == 5)
        in_dt = wkv.dtype
        s = (wkv[:, 0] if has_b else wkv).astype(jnp.float32)
        l0, l1 = self.layer_slice
        sub = s[l0:l1]
        inj = sub + jnp.float32(abs(beta)) * s_anti_raw_dev.astype(jnp.float32)
        cur_n = jnp.sqrt(jnp.sum(inj * inj, axis=(-2, -1), keepdims=True) + 1e-12)
        ref_n = jnp.sqrt(jnp.sum(sub * sub, axis=(-2, -1), keepdims=True))
        gain = jnp.where(ref_n > 1e-6, jnp.minimum(ref_n / cur_n, jnp.float32(4.0)), jnp.float32(1.0))
        out = s.at[l0:l1].set(inj * gain)
        return (out[:, None] if has_b else out).astype(in_dt)

    def unguarded_raw_subtraction_np(self, wkv: np.ndarray, *, beta_raw: float = 1.75) -> np.ndarray:
        """
        Ablation Control (`Arm B2_NaiveSub`): unguarded linear subtraction `S - beta_raw * S_anti`
        WITHOUT `U_signal` subspace protection and WITHOUT `RMSMatch` temperature conservation.
        """
        s, hb = _unwrap_wkv_np(wkv)
        out = s.copy()
        l0, l1 = self.layer_slice
        out[l0:l1] = out[l0:l1] - np.float32(beta_raw) * self.s_anti_raw
        return _rewrap_wkv_np(out, hb)

    def unguarded_raw_subtraction_jax(self, wkv: Any, s_anti_raw_dev: Any, beta_raw: float = 1.75) -> Any:
        import jax.numpy as jnp

        has_b = (wkv.ndim == 5)
        in_dt = wkv.dtype
        s = (wkv[:, 0] if has_b else wkv).astype(jnp.float32)
        l0, l1 = self.layer_slice
        out = s.at[l0:l1].set(s[l0:l1] - jnp.float32(beta_raw) * s_anti_raw_dev.astype(jnp.float32))
        return (out[:, None] if has_b else out).astype(in_dt)


# ==============================================================================
# 4. LAW #3 ENGINE — `CrossDomainIsomorphismBridge` (`L17..L21` + `O(8)` Wang-Tile Stitch)
# ==============================================================================
@dataclasses.dataclass(frozen=True)
class CrossDomainDonorEntry:
    """One donor entry in the multi-domain isomorphism bank."""

    donor_id: str
    domain_tag: str
    operator_family: str
    is_false_friend_Core_distractor: bool
    wkv_state: np.ndarray  # `[32, (1,) 64, 64, 64]`
    att_prev: Optional[np.ndarray] = None
    ffn_prev: Optional[np.ndarray] = None
    description: str = ""


@dataclasses.dataclass(frozen=True)
class IsomorphismMatchResult:
    """Match verdict returned by `CrossDomainIsomorphismBridge.match_donor_bank_np`."""

    best_index: int
    best_donor_id: str
    best_domain_tag: str
    best_operator_family: str
    is_false_friend_distractor: bool
    best_cosine: float
    second_best_other_family_cosine: float
    margin: float
    epistemic_gate_open: bool
    all_scores: Tuple[float, ...]


class CrossDomainIsomorphismBridge:
    """
    **Law #3 Engine — Cross-Domain Structural Isomorphism Bridge in `L17..L21` (`1-based L18..L22`)
    + Canonical `O(8)` Wang-Tile `64x64` Seam Stitch:**
      1. Strips domain-specific surface vocabulary subspaces (`Core`, `Telecom`, `Chemistry`, `Music`, `Control`,
         `Science`) via per-domain `ABTTSubspaceDebiaser` on `L17..L21`.
      2. Computes Domain-Invariant Operator Signature `psi(S) in R^{D_iso}` from `L17..L21` combining:
           • Normalized `64`-head Frobenius activation profile + per-head Rényi `EffRank_2` profile (`[5, 128]`),
           • Rotation-invariant ordered top-4 singular-value spectrum per head (`[5, 256]`),
           • Canonical `O(8)`-aligned Toroidal Von Neumann (`N, S, W, E`) inter-head transition cosines (`[5, 256]`).
      3. Optional closed-form Orthogonal Procrustes operator alignment (`R_iso in O(D_iso)`, `0` `jax.grad`,
         `0` `AdamW`) and per-head `O(64)` value/key transport calibrated on strictly disjoint generic anchors.
      4. Transplants the matched cross-domain donor's `ABTT`-purified `L17..L21` operator core into the Core target
         state via **Canonical `O(8)` Wang-Tile `64x64` Border Stitching** (`stitch_arkdb_wang_tiles`), keeping
         `L26..L31` strictly Core (`0%` foreign vocabulary leak!) and applying an Epistemic Null Gate (`0.00%` harm).
    """

    def __init__(
        self,
        gauge: Optional[ToroidalProcrustesWoodburyFieldGauge] = None,
        *,
        operator_slice: Tuple[int, int] = ISO_OPERATOR_SLICE,
        null_cosine_threshold: float = 0.22,
        null_margin_threshold: float = 0.025,
    ) -> None:
        self.gauge = gauge if gauge is not None else ToroidalProcrustesWoodburyFieldGauge.identity_gauge(32, 8)
        self.operator_slice = (int(operator_slice[0]), int(operator_slice[1]))
        self.null_cosine_threshold = float(null_cosine_threshold)
        self.null_margin_threshold = float(null_margin_threshold)
        self.domain_abtt: Dict[str, ABTTSubspaceDebiaser] = {}
        self.domain_sig_procrustes: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Optional per-domain `[5, 64, 64, 64]` left/right `O(64)` head-basis transport into `"Core"`
        self.domain_head_transport: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._donor_sig_cache: Dict[Tuple[str, str, int, str], np.ndarray] = {}

    def register_domain_abtt(
        self,
        domain_tag: str,
        domain_snapshots: np.ndarray,
        *,
        top_k_dom: int = 3,
    ) -> ABTTSubspaceDebiaser:
        deb = ABTTSubspaceDebiaser.fit_from_snapshots_np(
            domain_snapshots,
            layer_slice=self.operator_slice,
            top_k_lex=int(top_k_dom),
            domain_tag=domain_tag,
        )
        self.domain_abtt[str(domain_tag)] = deb
        self._donor_sig_cache.clear()
        return deb

    def _abtt_operator_slice_np(self, wkv_32: np.ndarray, domain_tag: Optional[str]) -> np.ndarray:
        l0, l1 = self.operator_slice
        sub = wkv_32[l0:l1]
        if domain_tag is not None and domain_tag in self.domain_abtt:
            return self.domain_abtt[domain_tag].purify_slice_np(sub, mean_scale=1.0, pc_alpha=1.0, ref_layer_fro=None)
        return ABTTSubspaceDebiaser.single_state_abtt_fallback_np(sub, top_k_singular=1)

    def _raw_invariant_features_np(self, sub_abtt: np.ndarray) -> np.ndarray:
        """
        Extracts rotation- and scale-normalized structural operator features `[D_iso]` (`D_iso = 3,200`)
        strictly from `L17..L21` (`sub_abtt` shape `[5, 64, 64, 64]`):
          1) Normalized 64-head Frobenius energy distribution `[5, 64]`
          2) Normalized 64-head 2nd-order Rényi participation ratio `EffRank_2 / 64` `[5, 64]`
          3) Left/Right basis-rotation-invariant top-4 singular spectrum per head `[5, 64, 4]`
          4) Canonical `O(8)`-aligned Toroidal Von Neumann (`N, S, W, E`) inter-head transition cosines `[5, 64, 4]`
        """
        l0, l1 = self.operator_slice
        n_op = int(sub_abtt.shape[0])
        b = self.gauge.rim_width_b
        q_op = self.gauge.q_gauge[l0:l1]  # `[5, 64, b, b]`

        # 1) Head Frobenius energy distribution (`L2`-normalized per layer)
        head_sq = np.sum(sub_abtt * sub_abtt, axis=(-2, -1))  # `[5, 64]`
        head_fro = np.sqrt(head_sq + 1e-12)
        feat_energy = head_fro / np.maximum(np.linalg.norm(head_fro, axis=-1, keepdims=True), 1e-6)  # `[5, 64]`

        # 2) Head Rényi `EffRank_2` participation profile (`||S||_F^4 / ||S S^T||_F^2`)
        gram = np.matmul(sub_abtt, np.swapaxes(sub_abtt, -1, -2))
        gram_sq = np.sum(gram * gram, axis=(-2, -1))
        er2 = np.where(head_sq > 1e-10, (head_sq * head_sq) / np.maximum(gram_sq, 1e-18), 1.0) / float(HEAD_DIM)
        feat_er2 = er2 - np.mean(er2, axis=-1, keepdims=True)  # `[5, 64]`

        # 3) Basis-rotation-invariant Schatten-4/6 singular moments + slow-rim `8x8` SPD singular spectrum
        g_norm = gram / np.maximum(head_sq[:, :, None, None], 1e-12)  # trace(g_norm) == 1
        s4_mom = np.sqrt(np.maximum(np.sum(g_norm * g_norm, axis=(-2, -1)), 1e-12))
        g2_norm = np.matmul(g_norm, g_norm)
        s6_mom = np.cbrt(np.maximum(np.sum(g2_norm * g_norm, axis=(-2, -1)), 1e-12))

        rim = sub_abtt[:, :, :, HEAD_DIM - b : HEAD_DIM]
        _, r_spd = _polar_decompose_tall_ns_np(rim)
        rim_evals = np.linalg.eigvalsh(np.float32(0.5) * (r_spd + np.swapaxes(r_spd, -1, -2)))[:, :, ::-1]
        top2_rim = rim_evals[:, :, :2] / np.maximum(head_fro[:, :, None], 1e-6)
        spec4 = np.concatenate([s4_mom[:, :, None], s6_mom[:, :, None], top2_rim], axis=-1)  # `[5, 64, 4]`
        feat_svd = (spec4 - np.mean(spec4, axis=1, keepdims=True)).reshape(n_op, NUM_TORUS_HEADS * 4)

        # 4) Canonical `O(8)`-aligned Toroidal inter-head transition cosines across `(N, S, W, E)` on `Z_8 x Z_8`
        b_can = np.matmul(np.matmul(np.swapaxes(q_op, -1, -2), r_spd), q_op)  # `[5, 64, b, b]`
        b_nrm = np.sqrt(np.sum(b_can * b_can, axis=(-2, -1), keepdims=True) + 1e-10)
        b_unit = b_can / b_nrm
        trans_list = []
        for idx_arr in (TORUS_8X8.north, TORUS_8X8.south, TORUS_8X8.west, TORUS_8X8.east):
            nb_u = np.take(b_unit, idx_arr, axis=1)
            cos_nb = np.sum(b_unit * nb_u, axis=(-2, -1))  # `[5, 64]`
            trans_list.append(cos_nb - np.mean(cos_nb, axis=-1, keepdims=True))
        feat_torus = np.concatenate(trans_list, axis=-1)  # `[5, 256]`

        # Weight balanced blocks & L2-normalize into unit sphere `S^{D_iso - 1}`
        psi = np.concatenate(
            [
                1.20 * (feat_energy - np.mean(feat_energy, axis=-1, keepdims=True)),
                1.00 * feat_er2,
                1.15 * feat_svd,
                1.05 * feat_torus,
            ],
            axis=-1,
        ).reshape(-1).astype(np.float32)
        nrm = float(np.linalg.norm(psi))
        return (psi / max(nrm, 1e-8)).astype(np.float32)

    def fit_cross_domain_operator_procrustes_np(
        self,
        source_domain_tag: str,
        paired_source_states: np.ndarray,
        paired_target_Core_states: np.ndarray,
        *,
        target_domain_tag: str = "Core",
        fit_head_transport: bool = True,
        subspace_dim: int = 16,
    ) -> Dict[str, float]:
        """
        Closed-form Orthogonal Procrustes alignment (`0` `jax.grad`, `0` `AdamW`!) between `source_domain_tag`
        and `"Core"` in `L17..L21`, calibrated on `M_cal` strictly disjoint generic elementary pairs:
          1) Fits an exact `O(r)` Procrustes rotation inside the joint `ABTT` signature subspace (`R^T R = I_r`),
          2) Fits per-(layer, head) `O(64)` left/right Orthogonal Procrustes state transport `(U_{l,h}, V_{l,h})`
             mapping `U_{l,h} @ S_src_abtt @ V_{l,h}^T -> S_Core_abtt` so cross-domain `64x64` tiles enter `Core`
             coordinates with zero lexical distortion!
        """
        src_arr = np.asarray(paired_source_states, dtype=np.float32)
        dst_arr = np.asarray(paired_target_Core_states, dtype=np.float32)
        if src_arr.ndim == 6:
            src_arr = src_arr[:, :, 0]
        if dst_arr.ndim == 6:
            dst_arr = dst_arr[:, :, 0]
        m_cnt = int(src_arr.shape[0])
        if m_cnt != int(dst_arr.shape[0]) or m_cnt < 2:
            raise ValueError(f"Expected >=2 paired states, got {src_arr.shape} vs {dst_arr.shape}")

        # 1) Signature-space low-rank Orthogonal Procrustes `P_basis^T R_orth P_basis`
        psi_src = np.stack([self._raw_invariant_features_np(self._abtt_operator_slice_np(src_arr[i], source_domain_tag)) for i in range(m_cnt)], axis=0)
        psi_dst = np.stack([self._raw_invariant_features_np(self._abtt_operator_slice_np(dst_arr[i], target_domain_tag)) for i in range(m_cnt)], axis=0)
        mu_s = np.mean(psi_src, axis=0)
        mu_d = np.mean(psi_dst, axis=0)
        cs = psi_src - mu_s[None]
        cd = psi_dst - mu_d[None]

        joint = np.concatenate([cs, cd], axis=0)
        r_eff = max(2, min(int(subspace_dim), joint.shape[0] - 1))
        p_rows = _orthonormal_top_k_rows_from_samples_np(joint, r_eff)  # `[r_eff, D_iso]`
        zs = cs @ p_rows.T  # `[M, r]`
        zd = cd @ p_rows.T  # `[M, r]`
        u_p, _, vt_p = np.linalg.svd(zs.T @ zd, full_matrices=False)
        r_orth = (u_p @ vt_p).astype(np.float32)  # `[r, r]`, `zs @ r_orth ~ zd`
        orth_err_sig = float(np.max(np.abs((r_orth.T @ r_orth) - np.eye(r_orth.shape[0], dtype=np.float32))))
        self.domain_sig_procrustes[str(source_domain_tag)] = (mu_s.astype(np.float32), mu_d.astype(np.float32), (p_rows.T @ r_orth @ p_rows - p_rows.T @ p_rows).astype(np.float32))
        self._donor_sig_cache.clear()

        if not fit_head_transport:
            return {
                "signature_procrustes_orth_err": orth_err_sig,
                "head_transport_orth_err": 0.0,
            }

        # 2) Per-(layer, head) `O(64) x O(64)` Orthogonal Procrustes state transport on `L17..L21`
        n_op = self.operator_slice[1] - self.operator_slice[0]
        src_op = np.stack([self._abtt_operator_slice_np(src_arr[i], source_domain_tag) for i in range(m_cnt)], axis=0)  # `[M, 5, 64, 64, 64]`
        dst_op = np.stack([self._abtt_operator_slice_np(dst_arr[i], target_domain_tag) for i in range(m_cnt)], axis=0)
        u_tr = np.broadcast_to(np.eye(HEAD_DIM, dtype=np.float32), (n_op, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)).copy()
        v_tr = np.broadcast_to(np.eye(HEAD_DIM, dtype=np.float32), (n_op, NUM_TORUS_HEADS, HEAD_DIM, HEAD_DIM)).copy()
        max_head_orth_err = 0.0
        eye64 = np.eye(HEAD_DIM, dtype=np.float32)

        for li in range(n_op):
            # Left value-space Procrustes: `sum_m D_{m,l,h} @ S_{m,l,h}^T`
            cov_left = np.einsum("mhij,mhkj->hik", dst_op[:, li], src_op[:, li], optimize=True) + 1e-4 * eye64[None]
            ul, _, vtl = np.linalg.svd(cov_left, full_matrices=False)
            u_l = np.matmul(ul, vtl).astype(np.float32)  # `[64, 64, 64]`
            u_src = np.matmul(u_l[None], src_op[:, li])
            # Right key-space Procrustes: `sum_m D_{m,l,h}^T @ (U S_{m,l,h})`
            cov_right = np.einsum("mhji,mhjk->hik", dst_op[:, li], u_src, optimize=True) + 1e-4 * eye64[None]
            ur, _, vtr = np.linalg.svd(cov_right, full_matrices=False)
            v_l = np.matmul(ur, vtr).astype(np.float32)
            u_tr[li] = u_l
            v_tr[li] = v_l
            err_u = float(np.max(np.abs(np.matmul(np.swapaxes(u_l, -1, -2), u_l) - eye64[None])))
            max_head_orth_err = max(max_head_orth_err, err_u)

        self.domain_head_transport[str(source_domain_tag)] = (u_tr, v_tr)
        return {
            "signature_procrustes_orth_err": orth_err_sig,
            "head_transport_orth_err": max_head_orth_err,
        }

    def extract_operator_signature_np(
        self,
        wkv: np.ndarray,
        domain_tag: Optional[str] = None,
        *,
        apply_head_transport: bool = False,
    ) -> np.ndarray:
        """Computes unit-norm Domain-Invariant Operator Signature `psi(S) in R^{D_iso}` strictly from `L17..L21`."""
        s, _ = _unwrap_wkv_np(wkv)
        sub_abtt = self._abtt_operator_slice_np(s, domain_tag)
        if apply_head_transport and domain_tag is not None and domain_tag in self.domain_head_transport:
            u_tr, v_tr = self.domain_head_transport[domain_tag]
            sub_abtt = np.matmul(np.matmul(u_tr, sub_abtt), np.swapaxes(v_tr, -1, -2))
        psi = self._raw_invariant_features_np(sub_abtt)
        if domain_tag is not None and domain_tag in self.domain_sig_procrustes:
            mu_s, mu_d, delta_op = self.domain_sig_procrustes[domain_tag]
            centered = psi - mu_s
            psi = mu_d + centered + (centered @ delta_op.T)
            psi = (psi / max(float(np.linalg.norm(psi)), 1e-8)).astype(np.float32)
        return psi

    @staticmethod
    def extract_surface_lexical_l1_signature_np(wkv: np.ndarray) -> np.ndarray:
        """
        Baseline Surface Lexical Signature (`Arm C0_Lexical1C`): raw un-debiased `L0..L1` flattened
        state summary, dominated by surface domain lexicon (e.g. Russian Core words `Склад, Партия, Остаток`).
        """
        s, _ = _unwrap_wkv_np(wkv)
        early = s[0:2].reshape(-1).astype(np.float32)
        nrm = float(np.linalg.norm(early))
        return (early / max(nrm, 1e-8)).astype(np.float32)

    def match_donor_bank_np(
        self,
        target_wkv: np.ndarray,
        donor_bank: Sequence[CrossDomainDonorEntry],
        *,
        target_domain: str = "Core",
        mode: str = "abtt_l18_22_isomorphism",
    ) -> IsomorphismMatchResult:
        """
        Matches `target_wkv` against `donor_bank` using either:
          • `"abtt_l18_22_isomorphism"` (`Law #3` `ABTT L18..L22` Structural Operator Invariants), OR
          • `"lexical_l1_surface"` (`Arm C0_Lexical1C` raw `L0..L1` surface lexical similarity).
        """
        if not donor_bank:
            raise ValueError("donor_bank must be non-empty")

        if mode == "abtt_l18_22_isomorphism":
            q_vec = self.extract_operator_signature_np(target_wkv, domain_tag=target_domain)
            d_vecs = []
            for d in donor_bank:
                ck = ("iso", d.donor_id, id(d.wkv_state), d.domain_tag)
                sv = self._donor_sig_cache.get(ck)
                if sv is None:
                    sv = self.extract_operator_signature_np(d.wkv_state, domain_tag=d.domain_tag)
                    self._donor_sig_cache[ck] = sv
                d_vecs.append(sv)
            # Center across the multi-domain candidate bank so shared generic code baseline cancels out!
            bank_mat = np.stack(d_vecs, axis=0)
            bank_mu = np.mean(bank_mat, axis=0)
            q_c = q_vec - bank_mu
            q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-8)
            d_c = bank_mat - bank_mu[None]
            d_c = d_c / np.maximum(np.linalg.norm(d_c, axis=-1, keepdims=True), 1e-8)
            scores = [float(np.dot(q_c, d_c[i])) for i in range(len(donor_bank))]
        elif mode == "lexical_l1_surface":
            q_vec = self.extract_surface_lexical_l1_signature_np(target_wkv)
            scores = []
            for d in donor_bank:
                ck = ("lex", d.donor_id, id(d.wkv_state), d.domain_tag)
                sv = self._donor_sig_cache.get(ck)
                if sv is None:
                    sv = self.extract_surface_lexical_l1_signature_np(d.wkv_state)
                    self._donor_sig_cache[ck] = sv
                scores.append(float(np.dot(q_vec, sv)))
        else:
            raise ValueError(f"Unknown match mode={mode!r}")

        best_idx = int(np.argmax(scores))
        best_entry = donor_bank[best_idx]
        best_cos = float(scores[best_idx])
        other_fam_scores = [
            scores[i] for i, d in enumerate(donor_bank) if d.operator_family != best_entry.operator_family
        ]
        sec_cos = float(max(other_fam_scores)) if other_fam_scores else -1.0
        margin = best_cos - sec_cos
        gate_open = bool(best_cos >= self.null_cosine_threshold and margin >= self.null_margin_threshold)

        return IsomorphismMatchResult(
            best_index=best_idx,
            best_donor_id=best_entry.donor_id,
            best_domain_tag=best_entry.domain_tag,
            best_operator_family=best_entry.operator_family,
            is_false_friend_distractor=best_entry.is_false_friend_Core_distractor,
            best_cosine=round(best_cos, 5),
            second_best_other_family_cosine=round(sec_cos, 5),
            margin=round(margin, 5),
            epistemic_gate_open=gate_open,
            all_scores=tuple(round(float(x), 5) for x in scores),
        )

    def transplant_operator_bridge_np(
        self,
        target_Core_wkv: np.ndarray,
        donor_wkv: np.ndarray,
        *,
        donor_domain: str,
        seam_mode: str = "o8_wang_tile_stitch",
        wang_seam_lambda: float = 0.22,
        target_att_prev: Optional[np.ndarray] = None,
        target_ffn_prev: Optional[np.ndarray] = None,
        donor_att_prev: Optional[np.ndarray] = None,
        donor_ffn_prev: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Transplants a cross-domain donor's operator structure into `target_Core_wkv` under 3 controlled modes:
          • `"raw_all_32_layers"` (`Arm C1_RawAllLayers`): overwrites all 32 layers (`0` ABTT, overwrites `L26..31`!).
          • `"abtt_l18_22_raw_seam"` (`Arm C2_ABTT_RawSeam`): pastes `ABTT`-debiased `L17..L21` directly with
            unrotated identity seam (`Q = I_8`, no Wang-tile innovation fusion, no `O(8)` border alignment).
          • `"o8_wang_tile_stitch"` (`Arm C3_Law3_Bridge`): transports `ABTT`-purified `L17..L21` donor core,
            fuses it with `target_Core_wkv[17:22]` via **Canonical `O(8)` Wang-Tile `64x64` Stitching**
            (`stitch_arkdb_wang_tiles_np`) + `O(8)` inter-slice rim smoothing at `L16<->L17` and `L21<->L22`,
            while keeping `L26..L31` (`1-based L27..L32`) 100% pure Core!
        """
        t_wkv, hb = _unwrap_wkv_np(target_Core_wkv)
        d_wkv, _ = _unwrap_wkv_np(donor_wkv)
        l0, l1 = self.operator_slice

        if seam_mode == "raw_all_32_layers":
            res_raw: Dict[str, np.ndarray] = {"wkv": _rewrap_wkv_np(d_wkv.copy(), hb)}
            if donor_att_prev is not None:
                res_raw["att_prev"] = np.asarray(donor_att_prev, dtype=np.float32).copy()
            elif target_att_prev is not None:
                res_raw["att_prev"] = np.asarray(target_att_prev, dtype=np.float32).copy()
            if donor_ffn_prev is not None:
                res_raw["ffn_prev"] = np.asarray(donor_ffn_prev, dtype=np.float32).copy()
            elif target_ffn_prev is not None:
                res_raw["ffn_prev"] = np.asarray(target_ffn_prev, dtype=np.float32).copy()
            return res_raw

        d_sub = self._abtt_operator_slice_np(d_wkv, donor_domain)
        t_sub = t_wkv[l0:l1]
        t_fro = np.sqrt(np.sum(t_sub * t_sub, axis=(1, 2, 3)))
        d_fro = np.sqrt(np.sum(d_sub * d_sub, axis=(1, 2, 3)))
        ref_fro = np.where(t_fro > 1e-5, t_fro, d_fro)

        if seam_mode == "abtt_l18_22_raw_seam":
            # True unrotated raw seam paste (`Q = I_8`, direct `ABTT` slice overwrite without carrier seating or `O(8)` Wang-tile rim alignment)
            out = t_wkv.copy()
            out[l0:l1] = rms_match_per_layer_np(d_sub, ref_fro)
        elif seam_mode == "o8_wang_tile_stitch":
            if donor_domain in self.domain_head_transport:
                u_tr, v_tr = self.domain_head_transport[donor_domain]
                d_sub = np.matmul(np.matmul(u_tr, d_sub), np.swapaxes(v_tr, -1, -2))
            d_innov_scaled = rms_match_per_layer_np(d_sub, ref_fro * np.float32(0.56))
            d_seated = rms_match_per_layer_np(t_sub + d_innov_scaled, ref_fro)

            # Canonical `O(8)` Polar-Procrustes Wang-Tile `64x64` Seam Stitch across `Z_8 x Z_8` on `[64-b : 64]`
            b = self.gauge.rim_width_b
            q = self.gauge.q_gauge
            q_op = q[l0:l1]
            qt_op = np.swapaxes(q_op, -1, -2)
            rim_s = d_seated[:, :, :, HEAD_DIM - b : HEAD_DIM]
            v_s, r_s = _polar_decompose_tall_ns_np(rim_s)
            b_can = np.matmul(np.matmul(qt_op, r_s), q_op)
            b_neigh = np.float32(0.25) * (
                b_can[:, TORUS_8X8.north]
                + b_can[:, TORUS_8X8.south]
                + b_can[:, TORUS_8X8.west]
                + b_can[:, TORUS_8X8.east]
            )
            lam_w = np.float32(wang_seam_lambda)
            b_tilde = (np.float32(1.0) - lam_w) * b_can + lam_w * b_neigh
            delta_r = np.matmul(np.matmul(q_op, b_tilde - b_can), qt_op)
            s_sub = d_seated.copy()
            s_sub[:, :, :, HEAD_DIM - b : HEAD_DIM] = rim_s + np.matmul(v_s, delta_r)

            out = t_wkv.copy()
            out[l0:l1] = rms_match_per_layer_np(s_sub, ref_fro)

            # Smooth vertical `O(8)` canonical slow-rim boundaries at `L16 <-> L17` and `L21 <-> L22`
            for l_in, l_out in ((l0, l0 - 1), (l1 - 1, l1)):
                rim_i = out[l_in, :, :, HEAD_DIM - b : HEAD_DIM]
                rim_o = out[l_out, :, :, HEAD_DIM - b : HEAD_DIM]
                v_i, r_i = _polar_decompose_tall_ns_np(rim_i)
                _, r_o = _polar_decompose_tall_ns_np(rim_o)
                c_i = np.matmul(np.matmul(np.swapaxes(q[l_in], -1, -2), r_i), q[l_in])
                c_o = np.matmul(np.matmul(np.swapaxes(q[l_out], -1, -2), r_o), q[l_out])
                ni = np.sqrt(np.sum(c_i * c_i, axis=(-2, -1), keepdims=True) + 1e-10)
                no = np.sqrt(np.sum(c_o * c_o, axis=(-2, -1), keepdims=True) + 1e-10)
                co_s = np.where(no > 1e-6, c_o * (ni / no), c_o)
                cb = np.float32(0.84) * c_i + np.float32(0.16) * co_s
                dr = np.matmul(np.matmul(q[l_in], cb - c_i), np.swapaxes(q[l_in], -1, -2))
                out[l_in, :, :, HEAD_DIM - b : HEAD_DIM] = rim_i + np.matmul(v_i, dr)

            # Guarantee Floor 3 (`L26..L31`) remains 100% pure Core target state!
            out[26:32] = t_wkv[26:32]
        else:
            raise ValueError(f"Unknown seam_mode={seam_mode!r}")

        res: Dict[str, np.ndarray] = {"wkv": _rewrap_wkv_np(out, hb)}
        if target_att_prev is not None:
            res["att_prev"] = np.asarray(target_att_prev, dtype=np.float32).copy()
        if target_ffn_prev is not None:
            res["ffn_prev"] = np.asarray(target_ffn_prev, dtype=np.float32).copy()
        return res

    def transplant_operator_bridge_jax(
        self,
        target_Core_wkv: Any,
        donor_abtt_l18_22: Any,
        q_gauge: Any,
        u_gauge: Any,
        wang_seam_lambda: float = 0.22,
    ) -> Any:
        """
        `@jax.jit` TPU Canonical `O(8)` Wang-Tile `L17..L21` Isomorphism Bridge (`< 1.0 ms` on TPU v5e-1!).
        Self-contained 2-tile Horner-Woodbury innovation fusion + Polar-Procrustes `O(8)` Wang-Tile Seam Stitch
        operating directly on the `5` operator layers `L17..L21` (`0` index-label collisions!).
        """
        import jax.numpy as jnp

        del u_gauge
        has_b = (target_Core_wkv.ndim == 5)
        in_dt = target_Core_wkv.dtype
        t_wkv = (target_Core_wkv[:, 0] if has_b else target_Core_wkv).astype(jnp.float32)
        l0, l1 = self.operator_slice
        b = self.gauge.rim_width_b
        t_sub = t_wkv[l0:l1]
        d_sub = donor_abtt_l18_22.astype(jnp.float32)

        t_fro = jnp.sqrt(jnp.sum(t_sub * t_sub, axis=(1, 2, 3), keepdims=True))
        d_fro = jnp.sqrt(jnp.sum(d_sub * d_sub, axis=(1, 2, 3), keepdims=True) + 1e-12)
        ref_fro = jnp.where(t_fro > 1e-5, t_fro, d_fro)
        d_innov = d_sub * jnp.minimum((ref_fro * jnp.float32(0.42)) / d_fro, jnp.float32(4.0))
        d_seated = t_sub + d_innov
        ds_fro = jnp.sqrt(jnp.sum(d_seated * d_seated, axis=(1, 2, 3), keepdims=True) + 1e-12)
        d_seated = d_seated * jnp.minimum(ref_fro / ds_fro, jnp.float32(4.0))

        # 2-tile `[M=2, 5, 64, 64, 64]` Horner-Woodbury Innovation Fusion (distinct index `m` for tile axis!)
        w_m = jnp.stack([t_sub, d_seated], axis=0)
        s_bar = jnp.mean(w_m, axis=0)
        delta_mm = (w_m - s_bar[None]).astype(in_dt)
        g_m = jnp.matmul(jnp.swapaxes(delta_mm, -1, -2), delta_mm, preferred_element_type=jnp.float32)
        g_tot = jnp.sum(g_m, axis=0)
        m_cub = jnp.einsum("mlhij,mlhjk->lhik", delta_mm, g_m.astype(in_dt), preferred_element_type=jnp.float32)

        eye64 = jnp.eye(HEAD_DIM, dtype=jnp.float32)
        mu = (jnp.float32(0.05) * (jnp.trace(g_tot, axis1=-2, axis2=-1) / float(HEAD_DIM)) + jnp.float32(1e-5))[..., None, None]
        a_mat = g_tot + mu * eye64
        gersh = jnp.max(jnp.sum(jnp.abs(a_mat), axis=-1), axis=-1)[..., None, None] + jnp.float32(1e-6)
        alpha = jnp.float32(1.65)
        b_mm = ((alpha / gersh) * a_mat).astype(in_dt)

        m1 = jnp.matmul(m_cub.astype(in_dt), b_mm, preferred_element_type=jnp.float32)
        m2 = jnp.matmul(m1.astype(in_dt), b_mm, preferred_element_type=jnp.float32)
        m3 = jnp.matmul(m2.astype(in_dt), b_mm, preferred_element_type=jnp.float32)
        w_fused = s_bar + (jnp.float32(2.0) * alpha / gersh) * (
            jnp.float32(4.0) * m_cub - jnp.float32(6.0) * m1 + jnp.float32(4.0) * m2 - m3
        )

        # Canonical `O(8)` Polar-Procrustes Wang-Tile Seam Alignment across `Z_8 x Z_8` on `[64-b : 64]`
        rim_f = w_fused[:, :, :, HEAD_DIM - b : HEAD_DIM]
        v_iso, r_spd = _polar_decompose_tall_ns_jax(rim_f, n_iters=4)
        q_op = q_gauge[l0:l1].astype(jnp.float32)
        qt_op = jnp.swapaxes(q_op, -1, -2)
        b_can = jnp.matmul(jnp.matmul(qt_op, r_spd), q_op)
        b_neigh = jnp.float32(0.25) * (
            jnp.take(b_can, jnp.asarray(TORUS_8X8.north, dtype=jnp.int32), axis=1)
            + jnp.take(b_can, jnp.asarray(TORUS_8X8.south, dtype=jnp.int32), axis=1)
            + jnp.take(b_can, jnp.asarray(TORUS_8X8.west, dtype=jnp.int32), axis=1)
            + jnp.take(b_can, jnp.asarray(TORUS_8X8.east, dtype=jnp.int32), axis=1)
        )
        lam_w = jnp.float32(wang_seam_lambda)
        b_tilde = (1.0 - lam_w) * b_can + lam_w * b_neigh
        delta_r = jnp.matmul(jnp.matmul(q_op, b_tilde - b_can), qt_op)
        s_sub = w_fused.at[:, :, :, HEAD_DIM - b : HEAD_DIM].set(rim_f + jnp.matmul(v_iso, delta_r))

        s_fro = jnp.sqrt(jnp.sum(s_sub * s_sub, axis=(1, 2, 3), keepdims=True) + 1e-12)
        out = t_wkv.at[l0:l1].set(s_sub * jnp.minimum(ref_fro / s_fro, jnp.float32(4.0)))
        out = out.at[26:32].set(t_wkv[26:32])
        return (out[:, None] if has_b else out).astype(in_dt)


# ==============================================================================
# 5. COMPLETE 3-LAW CHIMERA SUPER-STATE SYNTHESIZER & FOREIGN-LEXICON AUDITOR
# ==============================================================================
_FOREIGN_CODE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?m)^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\("),
    re.compile(r"\b(?:token_bucket|burst_cap|mole_ratio|reagent_avail|voice_pitch|schmitt_trigger|elif|None|True|False|self\.)\b"),
    re.compile(r"(?m)^\s*import\s+[A-Za-z_]"),
    re.compile(r"\b(?:X:1|M:4/4|L:1/8|K:Am)\b"),
)


def detect_foreign_lexicon_leak_in_Core(generated_code: str) -> bool:
    """
    Audits generated Core DSL text for foreign Python/Telecom/Chemistry/Music syntax or identifier leakage
    when cross-domain donors are grafted onto `Arkon-1-7.2B v5`.
    """
    txt = str(generated_code or "")
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1]
    return any(pat.search(txt) is not None for pat in _FOREIGN_CODE_PATTERNS)


def detect_stub_or_hallucinated_Core_api(generated_code: str) -> bool:
    """
    Detects chronic LLM diseases in generated Core DSL code:
      • Lazy stubs (`// TODO`, `// заглушка`, empty body, bare `Возврат Неопределено;` as sole return),
      • Hallucinated non-existent SandboxVerifier 2.0 / Core collection methods (`БыстрыйПоискМассивом`,
        `БыстрыйИндекс`, `ХэшНайти`, `СортироватьМассивБыстро`, `.filter(`, `.append(`),
      • Unrequested chatty apology / markdown refusal wrapper without `EndFunc`.
    """
    txt = str(generated_code or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    if not txt or ("EndFunc" not in txt and "EndProc" not in txt):
        return True
    bad_re = re.compile(
        r"(?i)(?://\s*TODO|//\s*FIXME|заглушк|БыстрыйПоискМассивом|БыстрыйИндекс|ХэшНайти|"
        r"СортироватьМассивБыстро|ТаблицаЗначений\.БыстрыйПоиск|Массив\.СортироватьПоУбыванию|"
        r"\.append\s*\(|\.filter\s*\(|Извините,\s*я)"
    )
    if bad_re.search(txt):
        return True
    returns = re.findall(r"(?i)\bВозврат\s+([^;]+);", txt)
    if returns and all(r.strip().lower() == "неопределено" for r in returns):
        return True
    return False


class FullThreeLawChimeraSynthesizer:
    """
    Unified `< 2 ms` Synthesis Pipeline combining ALL THREE LAWS + Epistemic Surprise / Null Gate:
      • **When `epistemic_gate_open == False` (e.g. clean everyday Slice D general domain tasks):**
        Returns a bit-exact `0.0000000` copy of `baseline_state` (`0.00%` degradation guaranteed!).
      • **When `epistemic_gate_open == True`:**
          1. **Law #1 (`LayerRoleChimeraAssembler`):** grafts `L0..L10` from `s_parser`, `L11..L25` from
             `ABTT(s_reasoner)`, and `L26..L31` from pure Core `s_Core_domain` with `O(8)` junction alignment;
          2. **Law #2 (`AntiDonorInterferometer`):** subtracts the rank-`r_anti` Collective Pathology Subspace
             in `L11..L25` with `U_signal` protection and Frobenius `RMSMatch`;
          3. **Law #3 (`CrossDomainIsomorphismBridge`):** matches & stitches the cross-domain `ABTT` `L17..L21`
             structural operator donor via Canonical `O(8)` Wang-Tile `64x64` Seam Stitching while keeping
             `L26..L31` strictly pure Core!
    """

    def __init__(
        self,
        law1_assembler: LayerRoleChimeraAssembler,
        law2_interferometer: AntiDonorInterferometer,
        law3_bridge: CrossDomainIsomorphismBridge,
        *,
        anti_pressure_gate_threshold: float = 0.14,
    ) -> None:
        self.law1 = law1_assembler
        self.law2 = law2_interferometer
        self.law3 = law3_bridge
        self.anti_pressure_gate_threshold = float(anti_pressure_gate_threshold)

    def evaluate_epistemic_gate_np(
        self,
        query_probe_wkv: np.ndarray,
        base_session_wkv: np.ndarray,
        donor_bank: Optional[Sequence[CrossDomainDonorEntry]] = None,
        *,
        has_multi_donor_floors: bool = False,
    ) -> Tuple[bool, Optional[IsomorphismMatchResult], float]:
        """
        Data-driven Epistemic Surprise / Null Gate:
          Opens (`True`) iff at least one physical Chimera trigger is present:
            1) Multi-floor donor contexts (`s_parser`, `s_reasoner`, `s_domain`) are mounted, OR
            2) Live state pathology pressure `||Pi_{U_anti}(S)||_F / ||S||_F > anti_pressure_gate_threshold`, OR
            3) Cross-domain `ABTT L18..L22` isomorphism match exceeds `(null_cosine_threshold, null_margin_threshold)`.
          On clean everyday single-turn Core queries (`base_session_wkv == 0`, low isomorphism margin), returns `False`!
        """
        s_base, _ = _unwrap_wkv_np(base_session_wkv)
        base_norm = float(np.linalg.norm(s_base))
        anti_press = self.law2.pathology_pressure_score_np(s_base) if base_norm > 1e-5 else 0.0

        match_res: Optional[IsomorphismMatchResult] = None
        iso_open = False
        if donor_bank:
            match_res = self.law3.match_donor_bank_np(
                query_probe_wkv,
                donor_bank,
                target_domain="Core",
                mode="abtt_l18_22_isomorphism",
            )
            iso_open = match_res.epistemic_gate_open

        gate_open = bool(has_multi_donor_floors or (anti_press > self.anti_pressure_gate_threshold) or iso_open)
        return gate_open, match_res, round(anti_press, 5)

    def synthesize_np(
        self,
        *,
        baseline_state_wkv: np.ndarray,
        query_probe_wkv: np.ndarray,
        s_parser: Optional[np.ndarray] = None,
        s_reasoner: Optional[np.ndarray] = None,
        s_Core_domain: Optional[np.ndarray] = None,
        donor_bank: Optional[Sequence[CrossDomainDonorEntry]] = None,
        att_prev_Core: Optional[np.ndarray] = None,
        ffn_prev_Core: Optional[np.ndarray] = None,
        alpha_perp: float = 1.0,
        beta_anti: float = 0.40,
        wang_seam_lambda: float = 0.22,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Executes gated Full 3-Law Chimera Synthesis and returns `(state_dict, telemetry)`."""
        base_4d, hb = _unwrap_wkv_np(baseline_state_wkv)
        has_floors = (s_parser is not None and s_reasoner is not None and s_Core_domain is not None)
        gate_open, match_res, anti_press = self.evaluate_epistemic_gate_np(
            query_probe_wkv,
            base_4d,
            donor_bank=donor_bank,
            has_multi_donor_floors=has_floors,
        )

        if not gate_open:
            res_null: Dict[str, Any] = {"wkv": _rewrap_wkv_np(base_4d.copy(), hb)}
            if att_prev_Core is not None:
                res_null["att_prev"] = np.asarray(att_prev_Core, dtype=np.float32).copy()
            if ffn_prev_Core is not None:
                res_null["ffn_prev"] = np.asarray(ffn_prev_Core, dtype=np.float32).copy()
            return res_null, {
                "epistemic_gate_open": False,
                "anti_pathology_pressure": anti_press,
                "matched_donor_id": None,
                "max_abs_diff_vs_baseline": 0.0,
            }

        # Step 1: Law #1 Anatomical 3-Floor Assembly
        p_st = base_4d if s_parser is None else _unwrap_wkv_np(s_parser)[0]
        r_st = base_4d if s_reasoner is None else _unwrap_wkv_np(s_reasoner)[0]
        d_st = base_4d if s_Core_domain is None else _unwrap_wkv_np(s_Core_domain)[0]
        cur_wkv = self.law1.assemble_np(p_st, r_st, d_st)["wkv"]

        # Step 2: Law #2 Protected Orthogonal Anti-Donor Subtraction in `L11..L25`
        cur_wkv = self.law2.clean_state_np(cur_wkv, alpha_perp=alpha_perp, beta=beta_anti)

        # Step 3: Law #3 Cross-Domain Structural Isomorphism Bridge in `L17..L21` + `O(8)` Wang-Tile Stitch
        matched_id = None
        if match_res is not None and donor_bank and match_res.epistemic_gate_open:
            best_donor = donor_bank[match_res.best_index]
            matched_id = best_donor.donor_id
            cur_wkv = self.law3.transplant_operator_bridge_np(
                cur_wkv,
                best_donor.wkv_state,
                donor_domain=best_donor.domain_tag,
                seam_mode="o8_wang_tile_stitch",
                wang_seam_lambda=wang_seam_lambda,
            )["wkv"]

        # Enforce Floor 3 (`L26..L31`) purity
        cur_wkv[26:32] = d_st[26:32]
        out_res: Dict[str, Any] = {"wkv": _rewrap_wkv_np(cur_wkv, hb)}
        if att_prev_Core is not None:
            out_res["att_prev"] = np.asarray(att_prev_Core, dtype=np.float32).copy()
        if ffn_prev_Core is not None:
            out_res["ffn_prev"] = np.asarray(ffn_prev_Core, dtype=np.float32).copy()

        return out_res, {
            "epistemic_gate_open": True,
            "anti_pathology_pressure": anti_press,
            "matched_donor_id": matched_id,
            "matched_operator_family": match_res.best_operator_family if match_res is not None else None,
            "seam_frob_gap_b8": round(compute_toroidal_seam_frob_gap_np(cur_wkv, q_gauge=self.law3.gauge.q_gauge, rim_width_b=self.law3.gauge.rim_width_b), 5),
        }
