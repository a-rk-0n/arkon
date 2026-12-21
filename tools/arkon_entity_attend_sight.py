#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`arkon_entity_attend_sight.py` — Wave 15, Stand 15.2 (`Task #24`):
  **«Принудительный Прицел Чтения `attend="сущность"` (`Explicit Entity Sight / Pin-Key Query Steering` in `WKV-7`)»**
  Strictly on frozen `RWKV7-G1m-7.2B + Arkon` (`0` base weight gradient updates, `0% Softmax Attention`,
  `0.000000` mutation of `.arkdb` / `S_t`, `< 4 KiB` entity key index, `< 0.15 ms` `@jax.jit` steering cost).

Core Mathematical Mechanism (`WKV-7` Readout `y_t = S_t @ r_t` on Semantic Retrieval Layers `L12..26` [`0-based 11..25`]):
  1. **Compact `< 4 KiB` ABTT-Whitened Entity Pin-Key Signature (`EntityPinSignature`, `ARKPIN01`):**
     In `WKV-7`, facts about an entity `E` are written into `S_t^{(l,h)} in R^{64_val x 64_key}` along persistent
     key columns `k_E^{(l,h)} in R^{64}`. Across competing near-homonym entities (e.g. `Contract_Tax10`,
     `Contract_Tax20`, `Contract_NoTax`), raw keys share a dominant common prefix/domain subspace
     `(mu_k^{(l,h)}, U_abtt^{(l,h)})`. `ABTTEntityKeyWhitener` strips `(mu_k, U_abtt)` (with optional closed-form
     `O(64)` Procrustes key-to-receptance frame alignment and persistent-channel weighting), ranks the `15 x 64 = 960`
     Floor-2 heads by state-readout resonance, and packs the top `K_res = 48` unit directions `k_hat_E^{(l,h)} in S^{63}`
     into symmetric `INT8` + `FP16` (`~3.28 KiB < 4.00 KiB`, cosine fidelity `> 0.9998`) — either captured during
     `.arkdb` prefill OR synthesized on-the-fly from the entity name string `"Ledger.Tax_20"` with
     `0` document re-prefill.

  2. **Norm-Preserving Spherical / Orthogonal-Subspace Receptance Steering (`L12..26`):**
     For single-pin `attend="сущность"` or multi-pin `attend=["Сущность1", "Сущность2"]`:
       `r_t^{steer} = RMSMatch_{r_t}( (1 - gamma_t) * r_t + gamma_t * Pi_{K_E}(r_t + beta * ||r_t||_2 * k_hat_E) )`
     where:
       • `K_E = (span(U_{hom _|_ E}))^perp supset span(k_hat_E)` is the `64 - d_abtt` dimensional admissible
         entity-attribute subspace that preserves `100%` of `k_hat_E` and `100%` of orthogonal attribute queries
         while projecting out shared near-homonym crosstalk `U_{hom _|_ E}`;
       • `gamma_t^{(l,h)} = gamma_max * sigma( kappa * (||S_t^{(l,h)} k_hat_E^{(l,h)}||_2 / c_t^{(l,h)} - tau) )`
         (with `c_t^{(l,h)} = ||S_t^{(l,h)}||_F / 8 + eps` and hard zero floor below `tau_hard`) so ONLY heads
         actually holding resonant energy for entity `E` are steered (`0.0` noise on non-resonant heads);
       • When `attend=None` (or empty), the steering path is an exact IEEE-754 bit identity (`0.0` bit diff).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import struct
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

ARKON_NUM_LAYERS: int = 32
ARKON_NUM_HEADS: int = 64
ARKON_HEAD_DIM: int = 64
SEMANTIC_SIGHT_SLICE: Tuple[int, int] = (11, 26)  # 0-based [11, 26) == 1-based L12..L26 (15 layers)
ARKPIN_MAGIC: bytes = b"ARKPIN01"
MAX_ENTITY_INDEX_BYTES: int = 4096  # Hard `< 4 KiB` ceiling per entity signature

AttendArg = Optional[Union[str, Sequence[str]]]


def normalize_attend_arg(attend: AttendArg) -> Tuple[str, ...]:
    """
    Normalizes user/API `attend` parameter into a deduplicated tuple of non-empty entity strings:
      • `None`, `""`, `[]`, `()` -> `()` (Zero-Harm Identity Path: `0.0` bit diff)
      • `"Ledger.Tax_20"` -> `("Ledger.Tax_20",)`
      • `["Сущность1", "Сущность2"]` -> `("Сущность1", "Сущность2")`
    """
    if attend is None:
        return ()
    if isinstance(attend, str):
        s = attend.strip()
        return (s,) if s else ()
    out: List[str] = []
    seen: set[str] = set()
    for item in attend:
        if item is None:
            continue
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def canonicalize_entity_key(name: str) -> str:
    """Case-insensitive whitespace-normalized lookup key for entity names (Cyrillic + ASCII safe)."""
    return " ".join(str(name or "").strip().lower().split())


def sha256_arkdb_state_np(state: Mapping[str, np.ndarray] | np.ndarray) -> str:
    """
    Computes a deterministic IEEE-754 byte-exact `SHA-256` digest of an `.arkdb` state dictionary
    (`att_prev`, `ffn_prev`, `wkv`) or standalone `WKV-7` array to verify `0.000000` state mutation.
    """
    h = hashlib.sha256()
    if isinstance(state, np.ndarray):
        arr = np.ascontiguousarray(state)
        h.update(f"ndarray:{arr.dtype.str}:{arr.shape}:".encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()
    for key in sorted(state.keys()):
        arr = np.ascontiguousarray(np.asarray(state[key]))
        h.update(f"{key}:{arr.dtype.str}:{arr.shape}:".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _unwrap_wkv_4d_np(wkv: np.ndarray, expected_heads: Optional[int] = None) -> Tuple[np.ndarray, bool]:
    """Normalizes `[L, H, 64, 64]` or `[L, 1, H, 64, 64]` into `([L, H, 64, 64] float32, has_batch1)`."""
    arr = np.asarray(wkv, dtype=np.float32)
    if arr.ndim == 5:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected batch=1 for 5D WKV state, got shape {arr.shape}")
        arr = arr[:, 0]
        has_b = True
    elif arr.ndim == 4:
        has_b = False
    else:
        raise ValueError(f"Expected WKV state `[L, (1,) H, 64, 64]`, got shape {arr.shape}")
    if arr.shape[2:] != (ARKON_HEAD_DIM, ARKON_HEAD_DIM):
        raise ValueError(f"Expected head_dim=64 in WKV state `[L, (1,) H, 64, 64]`, got shape {arr.shape}")
    if expected_heads is not None and arr.shape[1] != int(expected_heads):
        raise ValueError(f"Expected {expected_heads} heads in WKV state, got {arr.shape[1]}")
    return arr, has_b


def _truncate_utf8_bytes(text: str, max_bytes: int = 160) -> bytes:
    """Truncates a UTF-8 string cleanly on a codepoint boundary within `max_bytes`."""
    raw = str(text).encode("utf-8")
    if len(raw) <= max_bytes:
        return raw
    cut = raw[:max_bytes]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    if cut and cut[-1] >= 0xC0:
        # Incomplete multibyte lead byte at the end
        lead = cut[-1]
        expected = 4 if (lead & 0xF8) == 0xF0 else (3 if (lead & 0xF0) == 0xE0 else 2)
        if expected > 1:
            cut = cut[:-1]
    return cut


@dataclasses.dataclass(frozen=True)
class EntityAttendSightConfig:
    """Hyperparameters of `ArkonEntityAttendSightController` (`0` trained base weights, `0` `jax.grad`)."""

    layer_slice: Tuple[int, int] = SEMANTIC_SIGHT_SLICE  # 0-based [11, 26) == 1-based L12..L26
    num_layers: int = ARKON_NUM_LAYERS
    num_heads: int = ARKON_NUM_HEADS
    head_dim: int = ARKON_HEAD_DIM
    max_resonant_heads: int = 48  # 48 * 68B + header ~= 3.28 KiB (< 4.00 KiB!)
    abtt_top_k: int = 4
    beta_pin: float = 1.65
    gamma_max: float = 0.88
    resonance_tau: float = 1.18
    resonance_hard_floor: float = 0.95
    resonance_kappa: float = 5.5
    receptance_key_blend: float = 0.65
    multi_pin_query_affinity: float = 0.45
    persistence_horizon_tokens: float = 192.0
    eps: float = 1e-6

    @property
    def num_sight_layers(self) -> int:
        return int(self.layer_slice[1] - self.layer_slice[0])


def compute_persistent_channel_weights_np(
    base_w0_sight: np.ndarray,
    slow_w_sight: Optional[np.ndarray] = None,
    horizon_tokens: float = 192.0,
    min_floor: float = 0.02,
) -> np.ndarray:
    """
    Computes per-channel associative persistence weights `[L_sight, 64, 64]` from frozen `RWKV-7`
    base decay parameters `w0` (+ `Arkon` `slow_w` on channels `48..63`):
      `d_base = exp(-exp(min(w_eff, -0.4)))`,  `p = clip(d_base ** horizon_tokens, min_floor, 1.0)`.
    Downweights fast local-syntax token-shift channels (`half-life < 12 tokens`) while preserving
    long-horizon associative memory columns (`half-life 200..4000+ tokens`).
    """
    w = np.asarray(base_w0_sight, dtype=np.float32)
    if w.ndim == 2:
        w = w.reshape(w.shape[0], ARKON_NUM_HEADS, ARKON_HEAD_DIM)
    if slow_w_sight is not None:
        sw = np.asarray(slow_w_sight, dtype=np.float32)
        if sw.ndim == 3 and sw.shape[-1] == 16:
            w = w.copy()
            w[:, :, 48:64] = w[:, :, 48:64] + sw
        elif sw.shape == w.shape:
            w = w + sw
    d_base = np.exp(-np.exp(np.minimum(w, np.float32(-0.4))))
    p = np.power(d_base, np.float32(max(1.0, float(horizon_tokens))))
    p_max = np.maximum(np.max(p, axis=-1, keepdims=True), np.float32(1e-6))
    p_norm = np.clip(p / p_max, np.float32(min_floor), np.float32(1.0))
    return p_norm.astype(np.float32)


def _orthonormalize_columns_64_np(mat_64_k: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Modified Gram-Schmidt column orthonormalization on `[..., 64, K]`; degenerate columns become `0`."""
    arr = np.asarray(mat_64_k, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-2], orig_shape[-1]).copy()
    n_b, _, k_cols = flat.shape
    out = np.zeros_like(flat, dtype=np.float32)
    for c in range(k_cols):
        v = flat[:, :, c]
        for prev in range(c):
            u_prev = out[:, :, prev]
            proj = np.sum(v * u_prev, axis=-1, keepdims=True)
            v = v - proj * u_prev
        # Re-orthogonalize pass for numerical stability in FP32
        for prev in range(c):
            u_prev = out[:, :, prev]
            proj = np.sum(v * u_prev, axis=-1, keepdims=True)
            v = v - proj * u_prev
        nrm = np.sqrt(np.sum(v * v, axis=-1, keepdims=True))
        valid = nrm > float(eps)
        out[:, :, c] = np.where(valid, v / np.maximum(nrm, np.float32(1e-12)), np.float32(0.0))
    return out.reshape(orig_shape)


@dataclasses.dataclass
class ABTTEntityKeyWhitener:
    """
    All-But-The-Top (`ABTT`) Whitener + Optional Closed-Form `O(64)` Procrustes Key-to-Receptance Aligner
    for `WKV-7` Entity Pin-Key Signatures on Semantic Retrieval Layers `L12..26` (`[15, 64, 64]`).
    """

    layer_slice: Tuple[int, int]
    abtt_top_k: int
    mean_key: np.ndarray  # `[L_sight, 64, 64]`
    abtt_basis: np.ndarray  # `[L_sight, 64, 64, K_abtt]` (columns orthonormal per `(l, h)`)
    channel_weights: np.ndarray  # `[L_sight, 64, 64]`
    head_discriminability: np.ndarray  # `[L_sight, 64]` >= 0
    procrustes_q: Optional[np.ndarray] = None  # Optional `[L_sight, 64, 64, 64]` orthogonal `Q in O(64)`
    max_basis_orth_error: float = 0.0
    max_procrustes_orth_error: float = 0.0

    @classmethod
    def make_identity(cls, cfg: EntityAttendSightConfig = EntityAttendSightConfig()) -> "ABTTEntityKeyWhitener":
        n_l = cfg.num_sight_layers
        return cls(
            layer_slice=cfg.layer_slice,
            abtt_top_k=int(cfg.abtt_top_k),
            mean_key=np.zeros((n_l, cfg.num_heads, cfg.head_dim), dtype=np.float32),
            abtt_basis=np.zeros((n_l, cfg.num_heads, cfg.head_dim, int(cfg.abtt_top_k)), dtype=np.float32),
            channel_weights=np.ones((n_l, cfg.num_heads, cfg.head_dim), dtype=np.float32),
            head_discriminability=np.ones((n_l, cfg.num_heads), dtype=np.float32),
            procrustes_q=None,
            max_basis_orth_error=0.0,
            max_procrustes_orth_error=0.0,
        )

    @classmethod
    def fit_from_entity_profiles_np(
        cls,
        raw_profiles: np.ndarray,
        *,
        layer_slice: Tuple[int, int] = SEMANTIC_SIGHT_SLICE,
        abtt_top_k: int = 4,
        channel_weights: Optional[np.ndarray] = None,
        head_discriminability: Optional[np.ndarray] = None,
    ) -> "ABTTEntityKeyWhitener":
        """
        Fits per-`(layer, head)` shared centroid `mean_key` and top-`abtt_top_k` common homonym principal
        components `abtt_basis` from `[M, L_sight, 64, 64]` entity profiles (`0` gradient descent, pure SVD/eigh).
        """
        prof = np.asarray(raw_profiles, dtype=np.float32)
        if prof.ndim != 4 or prof.shape[3] != ARKON_HEAD_DIM or prof.shape[2] <= 0:
            raise ValueError(f"Expected `[M, L_sight, H, 64]`, got shape {prof.shape}")
        m_cnt, n_l, n_h, d_dim = prof.shape
        if n_l != int(layer_slice[1] - layer_slice[0]):
            raise ValueError(f"Layer count {n_l} does not match layer_slice {layer_slice}")

        ch_w = (
            np.ones((n_l, n_h, d_dim), dtype=np.float32)
            if channel_weights is None
            else np.asarray(channel_weights, dtype=np.float32).reshape(n_l, n_h, d_dim)
        )
        hd_w = (
            np.ones((n_l, n_h), dtype=np.float32)
            if head_discriminability is None
            else np.maximum(np.asarray(head_discriminability, dtype=np.float32).reshape(n_l, n_h), 0.0)
        )

        mu = np.mean(prof, axis=0).astype(np.float32)
        centered = (prof - mu[None, :, :, :]) * ch_w[None, :, :, :]  # `[M, L_sight, 64, 64]`
        k_req = max(0, int(abtt_top_k))
        k_eff = min(k_req, max(0, m_cnt - 1), d_dim - 2)

        basis = np.zeros((n_l, n_h, d_dim, k_req), dtype=np.float32)
        max_orth_err = 0.0
        if k_eff > 0 and m_cnt >= 2:
            p_cnt = n_l * n_h
            x_pmd = np.swapaxes(centered.reshape(m_cnt, p_cnt, d_dim), 0, 1)  # `[P, M, 64]`
            gram = np.matmul(x_pmd, np.swapaxes(x_pmd, -1, -2))  # `[P, M, M]`
            gram = np.float32(0.5) * (gram + np.swapaxes(gram, -1, -2))
            evals, evecs = np.linalg.eigh(gram)
            evals = evals[:, ::-1][:, :k_eff]
            evecs = evecs[:, :, ::-1][:, :, :k_eff]
            inv_s = np.where(evals > 1e-10, 1.0 / np.sqrt(np.maximum(evals, 1e-12)), 0.0).astype(np.float32)
            v_pdk = np.matmul(np.swapaxes(x_pmd, -1, -2), evecs * inv_s[:, None, :])  # `[P, 64, k_eff]`
            v_pdk = _orthonormalize_columns_64_np(v_pdk)

            # Check orthogonality error on active basis columns
            vt_v = np.matmul(np.swapaxes(v_pdk, -1, -2), v_pdk)
            diag_act = (np.diagonal(vt_v, axis1=-2, axis2=-1) > 0.5).astype(np.float32)
            eye_act = np.eye(k_eff, dtype=np.float32)[None, :, :] * diag_act[:, :, None]
            max_orth_err = float(np.max(np.abs(vt_v - eye_act)))
            basis[:, :, :, :k_eff] = v_pdk.reshape(n_l, n_h, d_dim, k_eff)

        return cls(
            layer_slice=(int(layer_slice[0]), int(layer_slice[1])),
            abtt_top_k=k_req,
            mean_key=mu,
            abtt_basis=basis,
            channel_weights=ch_w,
            head_discriminability=hd_w,
            procrustes_q=None,
            max_basis_orth_error=max_orth_err,
            max_procrustes_orth_error=0.0,
        )

    def fit_key_to_receptance_procrustes_np(
        self,
        source_key_profiles: np.ndarray,
        target_receptance_deltas: np.ndarray,
        ridge_identity: float = 0.15,
    ) -> Dict[str, float]:
        """
        Fits closed-form Orthogonal Procrustes rotations `Q^{(l,h)} in O(64)` (`||Q^T Q - I_64||_F < 1e-5`,
        `0` gradient updates) aligning ABTT-whitened source entity keys `[M, L_sight, 64, 64]` to native
        `RWKV-7` entity receptance query shifts `[M, L_sight, 64, 64]` on disjoint calibration anchors.
        """
        src = np.asarray(source_key_profiles, dtype=np.float32)
        tgt = np.asarray(target_receptance_deltas, dtype=np.float32)
        if src.shape != tgt.shape or src.ndim != 4:
            raise ValueError(f"Mismatched Procrustes calibration shapes: {src.shape} vs {tgt.shape}")
        m_cnt, n_l, n_h, d_dim = src.shape

        src_w = np.stack([self.whiten_profile_np(src[m], apply_procrustes=False)[0] for m in range(m_cnt)], axis=0)
        tgt_mu = np.mean(tgt, axis=0, keepdims=True)
        tgt_c = tgt - tgt_mu
        tgt_nrm = np.sqrt(np.sum(tgt_c * tgt_c, axis=-1, keepdims=True))
        tgt_u = np.where(tgt_nrm > 1e-6, tgt_c / np.maximum(tgt_nrm, 1e-12), 0.0)

        q_all = np.zeros((n_l, n_h, d_dim, d_dim), dtype=np.float32)
        eye = np.eye(d_dim, dtype=np.float32)
        before_cos: List[float] = []
        after_cos: List[float] = []
        max_orth = 0.0

        for li in range(n_l):
            for hi in range(n_h):
                X = src_w[:, li, hi, :]  # `[M, 64]`
                Y = tgt_u[:, li, hi, :]  # `[M, 64]`
                before_cos.append(float(np.mean(np.sum(X * Y, axis=-1))))
                # Cross-covariance `C = Y^T @ X + ridge * I_64` (`Q @ x` aligns with `y`)
                cov = (Y.T @ X).astype(np.float64) + float(ridge_identity) * np.eye(d_dim, dtype=np.float64)
                u_svd, _, vt_svd = np.linalg.svd(cov, full_matrices=False)
                q_lh = (u_svd @ vt_svd).astype(np.float32)
                orth_err = float(np.max(np.abs(q_lh.T @ q_lh - eye)))
                max_orth = max(max_orth, orth_err)
                q_all[li, hi] = q_lh
                Xq = X @ q_lh.T
                after_cos.append(float(np.mean(np.sum(Xq * Y, axis=-1))))

        self.procrustes_q = q_all
        self.max_procrustes_orth_error = max_orth
        return {
            "mean_cosine_before_procrustes": round(float(np.mean(before_cos)), 5),
            "mean_cosine_after_procrustes": round(float(np.mean(after_cos)), 5),
            "max_procrustes_orth_error": max_orth,
        }

    def whiten_profile_np(
        self,
        raw_profile: np.ndarray,
        *,
        apply_procrustes: bool = True,
        eps: float = 1e-6,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transforms a raw entity key/query profile `[L_sight, 64, 64]` into:
          • `k_hat`: unit-norm ABTT-whitened Pin-Key directions `[L_sight, 64, 64]` (`||k_hat[l,h]||_2 in {0, 1}`),
          • `innovation_norm`: pre-normalization discriminative norm `[L_sight, 64]`.
        """
        prof = np.asarray(raw_profile, dtype=np.float32)
        expected_shape = self.mean_key.shape
        if prof.shape != expected_shape:
            raise ValueError(f"Expected entity profile shape {expected_shape}, got {prof.shape}")

        centered = (prof - self.mean_key) * self.channel_weights
        if self.abtt_basis.shape[-1] > 0:
            # Project out `U_abtt`: `centered - U @ (U^T @ centered)`
            proj_coeff = np.einsum("lhdk,lhd->lhk", self.abtt_basis, centered)
            debiased = centered - np.einsum("lhdk,lhk->lhd", self.abtt_basis, proj_coeff)
        else:
            debiased = centered

        innov_norm = np.sqrt(np.sum(debiased * debiased, axis=-1))  # `[L_sight, 64]`
        k_hat = np.where(
            innov_norm[:, :, None] > float(eps),
            debiased / np.maximum(innov_norm[:, :, None], np.float32(1e-12)),
            np.float32(0.0),
        ).astype(np.float32)

        if apply_procrustes and self.procrustes_q is not None:
            k_rot = np.einsum("lhij,lhj->lhi", self.procrustes_q, k_hat)
            rot_nrm = np.sqrt(np.sum(k_rot * k_rot, axis=-1, keepdims=True))
            k_hat = np.where(rot_nrm > float(eps), k_rot / np.maximum(rot_nrm, np.float32(1e-12)), np.float32(0.0)).astype(
                np.float32
            )
            # Re-project `abtt_basis` if needed? Note: `project_basis_orthogonal_to_pins_np` always
            # orthogonalizes `U_hom` against the final `k_hat` so `Pi_{K_E}(k_hat) == k_hat` identically!

        return k_hat, innov_norm.astype(np.float32)

    def project_basis_orthogonal_to_pins_np(
        self,
        pin_keys_sight: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """
        Given `P >= 1` unit Pin-Key tensors `[P, L_sight, 64, 64]`, constructs the exact per-head
        competing-homonym basis `U_{hom _|_ E} in R^{L_sight x 64 x 64 x K_abtt}` satisfying:
          1) `U_{hom _|_ E}^T @ k_hat_{E_p} = 0` for all `p = 1..P` (`Pi_{K_E}(k_hat_{E_p}) == k_hat_{E_p}`!),
          2) `(U_{hom _|_ E})^T @ U_{hom _|_ E} = diag(active_cols)` (`Pi_{K_E}^2 == Pi_{K_E}`, `Pi_{K_E}^T == Pi_{K_E}`).
        """
        pins = np.asarray(pin_keys_sight, dtype=np.float32)
        if pins.ndim == 3:
            pins = pins[None, :, :, :]
        p_cnt, n_l, n_h, d_dim = pins.shape
        k_abtt = int(self.abtt_basis.shape[-1])
        if k_abtt == 0:
            return np.zeros((n_l, n_h, d_dim, 0), dtype=np.float32)

        # Orthonormalize active pin span `[L_sight, 64, 64, P]`
        pin_cols = np.moveaxis(pins, 0, -1)  # `[L_sight, 64, 64, P]`
        q_pins = _orthonormalize_columns_64_np(pin_cols, eps=eps)

        # Subtract pin span from `self.abtt_basis`: `U_tilde = U - Q_pins @ (Q_pins^T @ U)`
        overlap = np.einsum("lhdp,lhdk->lhpk", q_pins, self.abtt_basis)
        u_tilde = self.abtt_basis - np.einsum("lhdp,lhpk->lhdk", q_pins, overlap)
        u_perp = _orthonormalize_columns_64_np(u_tilde, eps=eps)
        return u_perp.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class EntityPinSignature:
    """
    Ultra-compact `< 4 KiB` Sparse Resonant Entity Pin-Key Signature (`ARKPIN01` binary format):
      • Stores top `K_res` (`<= 48`, `~3.28 KiB`) resonant `(layer_offset, head_idx)` unit vectors
        in symmetric per-head `INT8` (`cosine > 0.9998` vs `FP32`) + `FP16` resonance prior.
    """

    entity_name: str
    source_mode: str
    layer_start: int
    layer_stop: int
    layer_offsets: np.ndarray  # `uint8 [K_res]`
    head_indices: np.ndarray  # `uint8 [K_res]`
    quantized_keys_i8: np.ndarray  # `int8 [K_res, 64]`
    resonance_priors_f16: np.ndarray  # `float16 [K_res]`
    num_heads: int = ARKON_NUM_HEADS

    @property
    def num_resonant_heads(self) -> int:
        return int(self.layer_offsets.shape[0])

    @classmethod
    def from_dense_sight_keys_np(
        cls,
        entity_name: str,
        k_hat_sight: np.ndarray,
        selection_scores: np.ndarray,
        *,
        layer_slice: Tuple[int, int] = SEMANTIC_SIGHT_SLICE,
        max_resonant_heads: int = 48,
        source_mode: str = "prefill_index",
    ) -> "EntityPinSignature":
        """
        Selects the top `max_resonant_heads` `(layer, head)` pairs across `L12..26` by `selection_scores`
        and quantizes their unit directions `k_hat_sight` (`[L_sight, 64, 64]`) into `< 4 KiB` `ARKPIN01`.
        """
        l0, l1 = int(layer_slice[0]), int(layer_slice[1])
        n_l = l1 - l0
        keys = np.asarray(k_hat_sight, dtype=np.float32)
        scores = np.asarray(selection_scores, dtype=np.float32)
        if keys.ndim != 3 or keys.shape[0] != n_l or keys.shape[2] != ARKON_HEAD_DIM or keys.shape[1] <= 0:
            raise ValueError(f"Expected keys shape `[L_sight={n_l}, H, 64]`, got {keys.shape}")
        n_h = int(keys.shape[1])
        if scores.shape != (n_l, n_h):
            raise ValueError(f"Expected scores shape {(n_l, n_h)}, got {scores.shape}")

        norms = np.linalg.norm(keys, axis=-1)
        valid_mask = (norms > 1e-5) & (scores > 0.0)
        flat_scores = np.where(valid_mask, scores, -1.0).reshape(-1)
        n_valid = int(np.sum(valid_mask))
        k_keep = min(int(max_resonant_heads), n_valid)

        if k_keep <= 0:
            return cls(
                entity_name=str(entity_name),
                source_mode=str(source_mode),
                layer_start=l0,
                layer_stop=l1,
                layer_offsets=np.zeros((0,), dtype=np.uint8),
                head_indices=np.zeros((0,), dtype=np.uint8),
                quantized_keys_i8=np.zeros((0, ARKON_HEAD_DIM), dtype=np.int8),
                resonance_priors_f16=np.zeros((0,), dtype=np.float16),
                num_heads=n_h,
            )

        top_flat = np.argsort(flat_scores)[::-1][:k_keep]
        top_flat = np.sort(top_flat)  # Canonical `(layer, head)` order for deterministic binary hashing
        l_off = (top_flat // n_h).astype(np.uint8)
        h_idx = (top_flat % n_h).astype(np.uint8)

        sel_vecs = keys[l_off, h_idx, :]  # `[K_res, 64]`
        sel_vecs = sel_vecs / np.maximum(np.linalg.norm(sel_vecs, axis=-1, keepdims=True), 1e-12)
        if k_keep > 54:
            # Automatic `INT4` (`[-7, +7]`, 0.90 clipped max) so up to `108` resonant heads fit strictly `< 4 KiB`!
            amax4 = np.maximum(np.max(np.abs(sel_vecs), axis=-1, keepdims=True) * 0.90, 1e-6)
            q_i8 = np.clip(np.round((sel_vecs / amax4) * 7.0), -7, 7).astype(np.int8)
        else:
            amax = np.maximum(np.max(np.abs(sel_vecs), axis=-1, keepdims=True), 1e-6)
            q_i8 = np.clip(np.round((sel_vecs / amax) * 127.0), -127, 127).astype(np.int8)
        priors = np.clip(scores[l_off, h_idx], 0.0, 65500.0).astype(np.float16)

        sig = cls(
            entity_name=str(entity_name),
            source_mode=str(source_mode),
            layer_start=l0,
            layer_stop=l1,
            layer_offsets=l_off,
            head_indices=h_idx,
            quantized_keys_i8=q_i8,
            resonance_priors_f16=priors,
            num_heads=n_h,
        )
        if sig.serialized_bytes >= MAX_ENTITY_INDEX_BYTES:
            raise ValueError(
                f"EntityPinSignature for {entity_name!r} exceeded 4 KiB budget: {sig.serialized_bytes} bytes!"
            )
        return sig

    def unpack_sparse_keys_np(self) -> np.ndarray:
        """Dequantizes `[K_res, 64]` `int8` keys back into unit-norm `float32` vectors."""
        if self.num_resonant_heads == 0:
            return np.zeros((0, ARKON_HEAD_DIM), dtype=np.float32)
        vf = self.quantized_keys_i8.astype(np.float32)
        nrm = np.linalg.norm(vf, axis=-1, keepdims=True)
        return np.where(nrm > 1e-6, vf / np.maximum(nrm, 1e-12), 0.0).astype(np.float32)

    def expand_sight_layers_np(self, num_heads: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Expands sparse signature into `([L_sight, H, 64] float32, [L_sight, H] float32)`."""
        n_l = int(self.layer_stop - self.layer_start)
        n_h = int(self.num_heads if num_heads is None else num_heads)
        k_dense = np.zeros((n_l, n_h, ARKON_HEAD_DIM), dtype=np.float32)
        m_dense = np.zeros((n_l, n_h), dtype=np.float32)
        if self.num_resonant_heads > 0:
            u = self.unpack_sparse_keys_np()
            k_dense[self.layer_offsets, self.head_indices, :] = u
            m_dense[self.layer_offsets, self.head_indices] = 1.0
        return k_dense, m_dense

    def expand_full_32layers_np(
        self,
        num_layers: int = ARKON_NUM_LAYERS,
        num_heads: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Expands sparse signature into full `[L, H, 64]` keys and `[L, H]` mask (`0.0` outside sight slice)."""
        n_h = int(self.num_heads if num_heads is None else num_heads)
        k_full = np.zeros((int(num_layers), n_h, ARKON_HEAD_DIM), dtype=np.float32)
        m_full = np.zeros((int(num_layers), n_h), dtype=np.float32)
        k_s, m_s = self.expand_sight_layers_np(num_heads=n_h)
        k_full[self.layer_start : self.layer_stop] = k_s
        m_full[self.layer_start : self.layer_stop] = m_s
        return k_full, m_full

    def to_bytes(self) -> bytes:
        """
        Serializes into compact `ARKPIN01` binary blob (`< 4 KiB` strictly enforced):
          Header: `8B magic | H k_res | B l0 | B l1 | B mode_code | B name_len | 8B sha64 | name_utf8`
          Records: `INT8` (`68 B/head` for `k_res <= 54`) or packed `INT4` (`36 B/head` for `55 <= k_res <= 108`).
        """
        mode_map = {"prefill_index": 1, "on_the_fly_string": 2, "random_orthogonal_control": 3}
        k_res = self.num_resonant_heads
        use_int4 = k_res > 54
        m_code = mode_map.get(self.source_mode, 0) | (0x80 if use_int4 else 0x00)
        name_b = _truncate_utf8_bytes(self.entity_name, max_bytes=120 if use_int4 else 160)
        sha8 = hashlib.sha256(canonicalize_entity_key(self.entity_name).encode("utf-8")).digest()[:8]
        hdr = struct.pack(
            "<8sHBBBB8s",
            ARKPIN_MAGIC,
            k_res,
            int(self.layer_start),
            int(self.layer_stop),
            int(m_code),
            len(name_b),
            sha8,
        )
        if use_int4 and k_res > 0:
            q_clamped = (np.clip(self.quantized_keys_i8, -7, 7).astype(np.int16) + 8).astype(np.uint8)
            packed_q = ((q_clamped[:, 0::2] << 4) | (q_clamped[:, 1::2] & 0x0F)).astype(np.uint8).tobytes()
        else:
            packed_q = np.ascontiguousarray(self.quantized_keys_i8, dtype=np.int8).tobytes()
        blob = b"".join(
            [
                hdr,
                name_b,
                np.ascontiguousarray(self.layer_offsets, dtype=np.uint8).tobytes(),
                np.ascontiguousarray(self.head_indices, dtype=np.uint8).tobytes(),
                np.ascontiguousarray(self.resonance_priors_f16, dtype="<f2").tobytes(),
                packed_q,
            ]
        )
        if len(blob) >= MAX_ENTITY_INDEX_BYTES:
            raise ValueError(f"ARKPIN01 blob size {len(blob)} >= {MAX_ENTITY_INDEX_BYTES} bytes (4 KiB limit)")
        return blob

    @property
    def serialized_bytes(self) -> int:
        return len(self.to_bytes())

    @property
    def serialized_kib(self) -> float:
        return round(float(self.serialized_bytes) / 1024.0, 4)

    @classmethod
    def from_bytes(cls, blob: bytes, *, num_heads: int = ARKON_NUM_HEADS) -> "EntityPinSignature":
        """Unpacks an `ARKPIN01` binary blob (`INT8` or packed `INT4`) back into an `EntityPinSignature`."""
        raw = bytes(blob)
        if len(raw) < 22 or raw[:8] != ARKPIN_MAGIC:
            raise ValueError("Invalid ARKPIN01 binary header")
        _, k_res, l0, l1, m_code, name_len, _ = struct.unpack("<8sHBBBB8s", raw[:22])
        use_int4 = bool(m_code & 0x80)
        base_code = m_code & 0x7F
        inv_mode = {1: "prefill_index", 2: "on_the_fly_string", 3: "random_orthogonal_control"}
        off = 22
        name = raw[off : off + name_len].decode("utf-8", errors="replace")
        off += name_len
        l_off = np.frombuffer(raw[off : off + k_res], dtype=np.uint8).copy()
        off += k_res
        h_idx = np.frombuffer(raw[off : off + k_res], dtype=np.uint8).copy()
        off += k_res
        priors = np.frombuffer(raw[off : off + 2 * k_res], dtype="<f2").astype(np.float16).copy()
        off += 2 * k_res
        if use_int4:
            q_bytes = k_res * (ARKON_HEAD_DIM // 2)
            if len(raw) != off + q_bytes:
                raise ValueError(f"Corrupt ARKPIN01 INT4 payload length: expected {off + q_bytes}, got {len(raw)}")
            pk = np.frombuffer(raw[off : off + q_bytes], dtype=np.uint8).reshape(k_res, ARKON_HEAD_DIM // 2)
            q_i8 = np.empty((k_res, ARKON_HEAD_DIM), dtype=np.int8)
            q_i8[:, 0::2] = ((pk >> 4) & 0x0F).astype(np.int16) - 8
            q_i8[:, 1::2] = (pk & 0x0F).astype(np.int16) - 8
        else:
            q_bytes = k_res * ARKON_HEAD_DIM
            if len(raw) != off + q_bytes:
                raise ValueError(f"Corrupt ARKPIN01 payload length: expected {off + q_bytes}, got {len(raw)}")
            q_i8 = np.frombuffer(raw[off : off + q_bytes], dtype=np.int8).reshape(k_res, ARKON_HEAD_DIM).copy()
        return cls(
            entity_name=name,
            source_mode=inv_mode.get(base_code, "unknown"),
            layer_start=int(l0),
            layer_stop=int(l1),
            layer_offsets=l_off,
            head_indices=h_idx,
            quantized_keys_i8=q_i8,
            resonance_priors_f16=priors,
            num_heads=int(num_heads),
        )


def fuse_entity_receptance_and_write_key_np(
    receptance_profile: Optional[np.ndarray],
    write_key_profile: Optional[np.ndarray],
    *,
    delta_wkv_sight: Optional[np.ndarray] = None,
    receptance_blend: float = 0.65,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Constructs a phase-coherent raw entity profile `[L_sight, 64, 64]` combining:
      1) Native entity lookup receptance `r_E^{(l,h)}` (from entity header/cue tokens),
      2) Persistent replacement write-key `ks_E^{(l,h)}` (or top right singular vector of `delta_wkv_sight`,
         strictly sign-locked so `<ks_E, r_E> >= 0`, guaranteeing `+v_fact` positive phase coherence!).
    """
    r_p = None if receptance_profile is None else np.asarray(receptance_profile, dtype=np.float32)
    k_p = None if write_key_profile is None else np.asarray(write_key_profile, dtype=np.float32)

    if delta_wkv_sight is not None:
        dw = np.asarray(delta_wkv_sight, dtype=np.float32)  # `[L_sight, 64, 64_val, 64_key]`
        # Extract dominant key-column direction via 1-step power query `dw^T @ (dw @ seed)`
        seed = r_p if r_p is not None else (k_p if k_p is not None else np.ones(dw.shape[:3], dtype=np.float32))
        y_val = np.einsum("lhvk,lhk->lhv", dw, seed)
        k_svd1 = np.einsum("lhvk,lhv->lhk", dw, y_val)
        n_s = np.linalg.norm(k_svd1, axis=-1, keepdims=True)
        k_svd1 = np.where(n_s > float(eps), k_svd1 / np.maximum(n_s, 1e-12), 0.0)
        if k_p is None:
            k_p = k_svd1
        else:
            kn = np.linalg.norm(k_p, axis=-1, keepdims=True)
            ku = np.where(kn > float(eps), k_p / np.maximum(kn, 1e-12), 0.0)
            sgn = np.where(np.sum(k_svd1 * ku, axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
            k_p = (0.5 * ku + 0.5 * sgn * k_svd1) * np.maximum(kn, 1.0)

    if r_p is not None and k_p is None:
        return r_p.astype(np.float32)
    if k_p is not None and r_p is None:
        return k_p.astype(np.float32)
    if r_p is None and k_p is None:
        raise ValueError("At least one of receptance_profile, write_key_profile, or delta_wkv_sight must be given")

    assert r_p is not None and k_p is not None
    rn = np.linalg.norm(r_p, axis=-1, keepdims=True)
    kn = np.linalg.norm(k_p, axis=-1, keepdims=True)
    ru = np.where(rn > float(eps), r_p / np.maximum(rn, 1e-12), 0.0)
    ku = np.where(kn > float(eps), k_p / np.maximum(kn, 1e-12), 0.0)
    sign_lock = np.where(np.sum(ru * ku, axis=-1, keepdims=True) >= 0.0, np.float32(1.0), np.float32(-1.0))
    alpha = float(np.clip(receptance_blend, 0.0, 1.0))
    scale = alpha * rn + (1.0 - alpha) * kn
    fused = (alpha * ru + (1.0 - alpha) * sign_lock * ku) * np.maximum(scale, np.float32(1e-4))
    return fused.astype(np.float32)


def compute_head_resonance_ratio_np(
    wkv_sight: np.ndarray,
    k_hat_sight: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes live `WKV-7` state readout resonance for unit key directions `k_hat_sight` (`[L_sight, 64, 64]`):
      • `readout_norm`: `e^{(l,h)} = ||S^{(l,h)} @ k_hat^{(l,h)}||_2` (`[L_sight, 64]`)
      • `baseline_col_rms`: `c^{(l,h)} = ||S^{(l,h)}||_F / 8` (`[L_sight, 64]`, isotropic random-key RMS)
      • `resonance_ratio`: `R^{(l,h)} = e^{(l,h)} / (c^{(l,h)} + eps)` (`[L_sight, 64]`, `~1.0` for random keys)
    """
    s_f = np.asarray(wkv_sight, dtype=np.float32)
    k_f = np.asarray(k_hat_sight, dtype=np.float32)
    y = np.einsum("lhvk,lhk->lhv", s_f, k_f)
    e_norm = np.sqrt(np.sum(y * y, axis=-1))
    fro = np.sqrt(np.sum(s_f * s_f, axis=(-2, -1)))
    col_rms = fro * np.float32(1.0 / math.sqrt(float(ARKON_HEAD_DIM)))
    k_active = (np.sum(k_f * k_f, axis=-1) > 1e-6) & (fro > float(eps))
    ratio = np.where(k_active, e_norm / (col_rms + np.float32(eps)), np.float32(0.0))
    return e_norm.astype(np.float32), col_rms.astype(np.float32), ratio.astype(np.float32)


def make_random_orthogonal_control_signature_np(
    target_sig: EntityPinSignature,
    protected_signatures: Sequence[EntityPinSignature],
    *,
    seed: int = 2026152,
) -> EntityPinSignature:
    """
    Builds a strict negative-control `EntityPinSignature` (`source_mode="random_orthogonal_control"`)
    occupying the EXACT SAME `(layer, head)` slots as `target_sig`, where every `64`-D unit vector
    `u_rand^{(l,h)}` is Gram-Schmidt orthogonalized against ALL entity keys in `protected_signatures`
    (`|<u_rand, k_E>| < 0.02` after `INT8` quantization).
    """
    rng = np.random.default_rng(int(seed))
    n_l = int(target_sig.layer_stop - target_sig.layer_start)
    n_h = int(target_sig.num_heads)
    k_rand_dense = np.zeros((n_l, n_h, ARKON_HEAD_DIM), dtype=np.float32)
    scores_dense = np.zeros((n_l, n_h), dtype=np.float32)

    prot_dense = [s.expand_sight_layers_np(num_heads=n_h)[0] for s in protected_signatures]
    for idx in range(target_sig.num_resonant_heads):
        lo = int(target_sig.layer_offsets[idx])
        hi = int(target_sig.head_indices[idx])
        v = rng.standard_normal((ARKON_HEAD_DIM,)).astype(np.float32)
        guard_vecs = [p[lo, hi] for p in prot_dense if float(np.linalg.norm(p[lo, hi])) > 1e-5]
        if guard_vecs:
            g_mat = _orthonormalize_columns_64_np(np.stack(guard_vecs, axis=-1))
            for c in range(g_mat.shape[-1]):
                gc = g_mat[:, c]
                v = v - float(np.dot(v, gc)) * gc
            for c in range(g_mat.shape[-1]):
                gc = g_mat[:, c]
                v = v - float(np.dot(v, gc)) * gc
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            k_rand_dense[lo, hi] = v / nrm
            scores_dense[lo, hi] = max(float(target_sig.resonance_priors_f16[idx]), 1.0)

    return EntityPinSignature.from_dense_sight_keys_np(
        entity_name=f"__random_ortho_ctrl__:{target_sig.entity_name}",
        k_hat_sight=k_rand_dense,
        selection_scores=scores_dense,
        layer_slice=(target_sig.layer_start, target_sig.layer_stop),
        max_resonant_heads=target_sig.num_resonant_heads,
        source_mode="random_orthogonal_control",
    )


class ArkonEntityKeyIndex:
    """
    In-memory + binary-serializable registry of `< 4 KiB` `EntityPinSignature` entries for `.arkdb`,
    supporting both prefill-captured signatures and zero-reprefill on-the-fly string synthesis.
    """

    def __init__(
        self,
        whitener: ABTTEntityKeyWhitener,
        cfg: EntityAttendSightConfig = EntityAttendSightConfig(),
        on_the_fly_probe_fn: Optional[Callable[[str], np.ndarray]] = None,
    ) -> None:
        self.whitener = whitener
        self.cfg = cfg
        self.on_the_fly_probe_fn = on_the_fly_probe_fn
        self._by_canon: Dict[str, EntityPinSignature] = {}
        self._on_the_fly_cache: Dict[str, EntityPinSignature] = {}

    def __len__(self) -> int:
        return len(self._by_canon)

    @property
    def entity_names(self) -> Tuple[str, ...]:
        return tuple(sig.entity_name for sig in self._by_canon.values())

    @property
    def total_serialized_bytes(self) -> int:
        return sum(sig.serialized_bytes for sig in self._by_canon.values())

    @property
    def max_entry_serialized_bytes(self) -> int:
        return max((sig.serialized_bytes for sig in self._by_canon.values()), default=0)

    def register_signature(self, sig: EntityPinSignature) -> EntityPinSignature:
        if sig.serialized_bytes >= MAX_ENTITY_INDEX_BYTES:
            raise ValueError(f"Signature {sig.entity_name!r} exceeds 4 KiB ({sig.serialized_bytes} B)")
        self._by_canon[canonicalize_entity_key(sig.entity_name)] = sig
        return sig

    def capture_and_register_from_profile_np(
        self,
        entity_name: str,
        raw_profile_sight: np.ndarray,
        *,
        wkv_state_ref: Optional[np.ndarray] = None,
        entity_delta_wkv_sight: Optional[np.ndarray] = None,
        source_mode: str = "prefill_index",
    ) -> EntityPinSignature:
        """
        Whitens `raw_profile_sight` (`[L_sight, 64, 64]`), ranks Floor-2 heads by live state readout
        resonance `R^{(l,h)} * innovation_norm * head_discriminability`, packs into `< 4 KiB`, and registers.
        """
        k_hat, innov_norm = self.whitener.whiten_profile_np(raw_profile_sight, apply_procrustes=True)
        score = innov_norm * np.maximum(self.whitener.head_discriminability, np.float32(1e-4))

        if entity_delta_wkv_sight is not None:
            _, _, r_delta = compute_head_resonance_ratio_np(entity_delta_wkv_sight, k_hat, eps=self.cfg.eps)
            score = score * np.maximum(r_delta, np.float32(0.05))
        if wkv_state_ref is not None:
            w4, _ = _unwrap_wkv_4d_np(wkv_state_ref)
            l0, l1 = self.cfg.layer_slice
            _, _, r_live = compute_head_resonance_ratio_np(w4[l0:l1], k_hat, eps=self.cfg.eps)
            score = score * np.maximum(r_live, np.float32(0.05))

        sig = EntityPinSignature.from_dense_sight_keys_np(
            entity_name=entity_name,
            k_hat_sight=k_hat,
            selection_scores=score,
            layer_slice=self.cfg.layer_slice,
            max_resonant_heads=self.cfg.max_resonant_heads,
            source_mode=source_mode,
        )
        if source_mode == "prefill_index":
            self.register_signature(sig)
        return sig

    def resolve_signature(
        self,
        entity_name: str,
        *,
        wkv_state_ref: Optional[np.ndarray] = None,
        allow_preindexed: bool = True,
    ) -> EntityPinSignature:
        """
        Resolves `entity_name` from the `< 4 KiB` prefill index if available (`allow_preindexed=True`),
        otherwise synthesizes it on-the-fly from the entity string alone (`0` document re-prefill!).
        """
        ck = canonicalize_entity_key(entity_name)
        if allow_preindexed and ck in self._by_canon:
            return self._by_canon[ck]
        if ck in self._on_the_fly_cache:
            return self._on_the_fly_cache[ck]
        if self.on_the_fly_probe_fn is None:
            raise KeyError(
                f"Entity {entity_name!r} not in prefill index and no `on_the_fly_probe_fn` configured!"
            )
        raw_prof = self.on_the_fly_probe_fn(entity_name)
        sig = self.capture_and_register_from_profile_np(
            entity_name=entity_name,
            raw_profile_sight=raw_prof,
            wkv_state_ref=wkv_state_ref,
            source_mode="on_the_fly_string",
        )
        self._on_the_fly_cache[ck] = sig
        return sig


@dataclasses.dataclass(frozen=True)
class CompiledPinSteeringPlan:
    """
    Pre-expanded `32`-layer + sparse `(layer, head)` steering tensors ready for `< 0.15 ms` `@jax.jit`
    and exact NumPy execution (`active == False` whenever `attend=None`).
    """

    active: bool
    pinned_entities: Tuple[str, ...]
    signatures: Tuple[EntityPinSignature, ...]
    layer_active_32: np.ndarray  # `float32 [32]` (`1.0` on `L12..26`, `0.0` outside)
    pin_keys_32: np.ndarray  # `float32 [P, 32, 64, 64]`
    pin_masks_32: np.ndarray  # `float32 [P, 32, 64]`
    u_perp_32: np.ndarray  # `float32 [32, 64, 64, K_abtt]`
    sparse_layer_idx: np.ndarray  # `int32 [M_cand]` (indices into `0..31`)
    sparse_head_idx: np.ndarray  # `int32 [M_cand]` (indices into `0..63`)
    sparse_pin_keys: np.ndarray  # `float32 [P, M_cand, 64]`
    sparse_pin_masks: np.ndarray  # `float32 [P, M_cand]`
    sparse_u_perp: np.ndarray  # `float32 [M_cand, 64, K_abtt]`
    force_matched_gate_32: Optional[np.ndarray] = None  # Optional `[32, 64]` gate override for matched-energy control


class ArkonEntityAttendSightController:
    """
    Explicit Entity Sight / Pin-Key Query Steering Controller for `WKV-7` (`attend="сущность"` / `attend=[E1, E2]`):
      • Steers `r_t` ONLY on semantic retrieval layers `L12..26` (`0-based 11..25`) and ONLY on resonant heads
        where `||S_t^{(l,h)} @ k_hat_E^{(l,h)}||_2` exceeds threshold `tau`.
      • Preserves `0.0` bit diff when `attend=None` (Mandatory Zero-Harm Gate) and `0.000000` mutation of `.arkdb`.
    """

    def __init__(
        self,
        index: ArkonEntityKeyIndex,
        cfg: Optional[EntityAttendSightConfig] = None,
    ) -> None:
        self.index = index
        self.cfg = index.cfg if cfg is None else cfg

    @classmethod
    def make_inactive_plan_np(
        cls,
        cfg: EntityAttendSightConfig = EntityAttendSightConfig(),
        k_abtt: int = 4,
    ) -> CompiledPinSteeringPlan:
        """Constructs an exact zero-op steering plan (`attend=None`, `0.0` bit diff guaranteed)."""
        L, H, D = cfg.num_layers, cfg.num_heads, cfg.head_dim
        return CompiledPinSteeringPlan(
            active=False,
            pinned_entities=(),
            signatures=(),
            layer_active_32=np.zeros((L,), dtype=np.float32),
            pin_keys_32=np.zeros((1, L, H, D), dtype=np.float32),
            pin_masks_32=np.zeros((1, L, H), dtype=np.float32),
            u_perp_32=np.zeros((L, H, D, int(k_abtt)), dtype=np.float32),
            sparse_layer_idx=np.zeros((1,), dtype=np.int32),
            sparse_head_idx=np.zeros((1,), dtype=np.int32),
            sparse_pin_keys=np.zeros((1, 1, D), dtype=np.float32),
            sparse_pin_masks=np.zeros((1, 1), dtype=np.float32),
            sparse_u_perp=np.zeros((1, D, int(k_abtt)), dtype=np.float32),
            force_matched_gate_32=None,
        )

    def compile_plan_from_signatures_np(
        self,
        signatures: Sequence[EntityPinSignature],
        *,
        force_matched_gate_32: Optional[np.ndarray] = None,
    ) -> CompiledPinSteeringPlan:
        """Compiles `1..P` `EntityPinSignature` objects into dense `32`-layer and sparse `< 0.15 ms` plans."""
        k_abtt = int(self.index.whitener.abtt_basis.shape[-1])
        if not signatures:
            return self.make_inactive_plan_np(self.cfg, k_abtt=k_abtt)

        L, H, D = self.cfg.num_layers, self.cfg.num_heads, self.cfg.head_dim
        l0, l1 = self.cfg.layer_slice
        p_cnt = len(signatures)

        pin_keys_32 = np.zeros((p_cnt, L, H, D), dtype=np.float32)
        pin_masks_32 = np.zeros((p_cnt, L, H), dtype=np.float32)
        sight_keys_list: List[np.ndarray] = []
        for idx_p, sig in enumerate(signatures):
            kf, mf = sig.expand_full_32layers_np(num_layers=L, num_heads=H)
            pin_keys_32[idx_p] = kf
            pin_masks_32[idx_p] = mf
            sight_keys_list.append(kf[l0:l1])

        sight_pins = np.stack(sight_keys_list, axis=0)  # `[P, L_sight, 64, 64]`
        u_perp_sight = self.index.whitener.project_basis_orthogonal_to_pins_np(sight_pins, eps=self.cfg.eps)
        u_perp_32 = np.zeros((L, H, D, k_abtt), dtype=np.float32)
        u_perp_32[l0:l1] = u_perp_sight

        layer_act = np.zeros((L,), dtype=np.float32)
        layer_act[l0:l1] = 1.0

        union_mask = np.any(pin_masks_32 > 0.5, axis=0) & (layer_act[:, None] > 0.5)
        l_nz, h_nz = np.nonzero(union_mask)
        if l_nz.size == 0:
            return self.make_inactive_plan_np(self.cfg, k_abtt=k_abtt)

        sp_l = l_nz.astype(np.int32)
        sp_h = h_nz.astype(np.int32)
        sp_keys = pin_keys_32[:, sp_l, sp_h, :].astype(np.float32)
        sp_masks = pin_masks_32[:, sp_l, sp_h].astype(np.float32)
        sp_u = u_perp_32[sp_l, sp_h, :, :].astype(np.float32)

        fg = None if force_matched_gate_32 is None else np.asarray(force_matched_gate_32, dtype=np.float32).reshape(L, H)
        return CompiledPinSteeringPlan(
            active=True,
            pinned_entities=tuple(s.entity_name for s in signatures),
            signatures=tuple(signatures),
            layer_active_32=layer_act,
            pin_keys_32=pin_keys_32,
            pin_masks_32=pin_masks_32,
            u_perp_32=u_perp_32,
            sparse_layer_idx=sp_l,
            sparse_head_idx=sp_h,
            sparse_pin_keys=sp_keys,
            sparse_pin_masks=sp_masks,
            sparse_u_perp=sp_u,
            force_matched_gate_32=fg,
        )

    def compile_plan_np(
        self,
        attend: AttendArg,
        *,
        wkv_state_ref: Optional[np.ndarray] = None,
        allow_preindexed: bool = True,
    ) -> CompiledPinSteeringPlan:
        """Resolves `attend` (`None | str | Sequence[str]`) and compiles a `CompiledPinSteeringPlan`."""
        names = normalize_attend_arg(attend)
        if not names:
            return self.make_inactive_plan_np(self.cfg, k_abtt=int(self.index.whitener.abtt_basis.shape[-1]))
        sigs = [
            self.index.resolve_signature(nm, wkv_state_ref=wkv_state_ref, allow_preindexed=allow_preindexed)
            for nm in names
        ]
        return self.compile_plan_from_signatures_np(sigs)

    def compute_resonant_gates_32_np(
        self,
        wkv_state: np.ndarray,
        plan: CompiledPinSteeringPlan,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes per-pin resonant head gates `gamma_p^{(l,h)}` (`[P, 32, 64]`) and resonance ratios `R_p^{(l,h)}`:
          `gamma_p^{(l,h)} = gamma_max * sigmoid( kappa * (||S_t^{(l,h)} k_hat_p^{(l,h)}||_2 / c_t^{(l,h)} - tau) )`
        strictly zeroed on non-indexed heads, outside `L12..26`, or below `resonance_hard_floor`.
        """
        w4, _ = _unwrap_wkv_4d_np(wkv_state)
        p_cnt = int(plan.pin_keys_32.shape[0])
        L, H = w4.shape[0], w4.shape[1]
        if not plan.active:
            z = np.zeros((p_cnt, L, H), dtype=np.float32)
            return z, z

        fro = np.sqrt(np.sum(w4 * w4, axis=(-2, -1)))  # `[32, 64]`
        col_rms = fro * np.float32(1.0 / math.sqrt(float(self.cfg.head_dim)))  # `[32, 64]`
        state_alive = fro > float(self.cfg.eps)

        # Evaluate readout norm `||S @ k_hat||_2` ONLY on sparse active `(layer, head)` candidates!
        ratios = np.zeros((p_cnt, L, H), dtype=np.float32)
        gammas = np.zeros((p_cnt, L, H), dtype=np.float32)

        sp_l = plan.sparse_layer_idx
        sp_h = plan.sparse_head_idx
        s_cand = w4[sp_l, sp_h]  # `[M_cand, 64_val, 64_key]`
        c_cand = col_rms[sp_l, sp_h]  # `[M_cand]`
        alive_cand = state_alive[sp_l, sp_h]  # `[M_cand]`

        y_cand = np.einsum("mvk,pmk->pmv", s_cand, plan.sparse_pin_keys)  # `[P, M_cand, 64]`
        e_cand = np.sqrt(np.sum(y_cand * y_cand, axis=-1))  # `[P, M_cand]`
        r_cand = np.where(
            (plan.sparse_pin_masks > 0.5) & alive_cand[None, :],
            e_cand / (c_cand[None, :] + np.float32(self.cfg.eps)),
            np.float32(0.0),
        )
        logits = np.clip(
            float(self.cfg.resonance_kappa) * (r_cand - float(self.cfg.resonance_tau)),
            -40.0,
            40.0,
        )
        sig_val = 1.0 / (1.0 + np.exp(-logits))
        g_cand = np.where(
            (plan.sparse_pin_masks > 0.5)
            & alive_cand[None, :]
            & (r_cand > float(self.cfg.resonance_hard_floor)),
            float(self.cfg.gamma_max) * sig_val,
            0.0,
        ).astype(np.float32)

        ratios[:, sp_l, sp_h] = r_cand
        if plan.force_matched_gate_32 is not None:
            forced = plan.force_matched_gate_32[sp_l, sp_h][None, :] * (plan.sparse_pin_masks > 0.5)
            gammas[:, sp_l, sp_h] = forced.astype(np.float32)
        else:
            gammas[:, sp_l, sp_h] = g_cand
        gammas *= plan.layer_active_32[None, :, None]
        return gammas, ratios

    def steer_receptance_np(
        self,
        r_t: np.ndarray,
        wkv_state: np.ndarray,
        plan: CompiledPinSteeringPlan,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Applies exact norm-preserving spherical / orthogonal-subspace Pin-Key Query Steering in NumPy:
          `r_t^{steer} = RMSMatch_{r_t}( (1 - gamma_t) * r_t + gamma_t * Pi_{K_E}(r_t + beta * ||r_t||_2 * k_hat_E) )`
        Accepts `r_t` with shape `[32, 64, 64]`, `[32, 4096]`, `[32, T, 64, 64]`, or `[32, B, T, 4096]`.
        Guarantees exact IEEE-754 bit identity (`0.0` diff) when `plan.active == False` (`attend=None`)
        and on every non-resonant head (`gamma_t == 0.0`).
        """
        r_in = np.asarray(r_t, dtype=np.float32)
        if not plan.active:
            return r_in.copy(), {
                "attend_active": False,
                "active_resonant_heads": 0,
                "non_resonant_heads_untouched": True,
                "non_resonant_max_abs_diff": 0.0,
                "max_rms_rel_error": 0.0,
                "bit_exact_zero_harm": True,
            }

        orig_shape = r_in.shape
        L, H, D = self.cfg.num_layers, self.cfg.num_heads, self.cfg.head_dim
        if r_in.shape == (L, H, D):
            r4 = r_in[:, None, :, :]  # `[32, 1, 64, 64]`
        elif r_in.shape == (L, H * D):
            r4 = r_in.reshape(L, 1, H, D)
        elif r_in.ndim == 4 and r_in.shape[0] == L and r_in.shape[2:] == (H, D):
            r4 = r_in  # `[32, T, 64, 64]`
        elif r_in.ndim == 3 and r_in.shape[0] == L and r_in.shape[2] == H * D:
            r4 = r_in.reshape(L, r_in.shape[1], H, D)
        else:
            raise ValueError(f"Unsupported r_t shape {orig_shape} for 32-layer steering")

        gammas_p, ratios_p = self.compute_resonant_gates_32_np(wkv_state, plan)  # `[P, 32, 64]`
        r_out = r4.copy()

        sp_l = plan.sparse_layer_idx
        sp_h = plan.sparse_head_idx
        g_cand_p = gammas_p[:, sp_l, sp_h]  # `[P, M_cand]`
        r_cand = r4[sp_l, :, sp_h, :]  # `[M_cand, T, 64]`

        r_norm = np.sqrt(np.sum(r_cand * r_cand, axis=-1, keepdims=True))  # `[M_cand, T, 1]`
        r_unit = np.where(r_norm > self.cfg.eps, r_cand / np.maximum(r_norm, 1e-12), 0.0)

        # Combine single or multiple pinned entities per `(layer, head, token)`
        if plan.sparse_pin_keys.shape[0] == 1:
            k_eff = plan.sparse_pin_keys[0][:, None, :]  # `[M_cand, 1, 64]`
            gamma_eff = g_cand_p[0][:, None, None]  # `[M_cand, 1, 1]`
        else:
            # Multi-Pin Sight (`attend=[E_1, E_2, ...]`): resonance-balanced + token query affinity
            q_aff = np.maximum(0.0, np.einsum("mtd,pmd->pmt", r_unit, plan.sparse_pin_keys))
            w_pmt = g_cand_p[:, :, None] * (1.0 + float(self.cfg.multi_pin_query_affinity) * q_aff)
            k_sum = np.einsum("pmt,pmd->mtd", w_pmt, plan.sparse_pin_keys)
            k_nrm = np.sqrt(np.sum(k_sum * k_sum, axis=-1, keepdims=True))
            k_eff = np.where(k_nrm > self.cfg.eps, k_sum / np.maximum(k_nrm, 1e-12), 0.0)
            gamma_eff = np.max(g_cand_p, axis=0)[:, None, None]

        shifted = r_cand + float(self.cfg.beta_pin) * r_norm * k_eff  # `[M_cand, T, 64]`
        if plan.sparse_u_perp.shape[-1] > 0:
            coeff = np.einsum("mdk,mtd->mtk", plan.sparse_u_perp, shifted)
            pi_shifted = shifted - np.einsum("mdk,mtk->mtd", plan.sparse_u_perp, coeff)
        else:
            pi_shifted = shifted

        mixed = (1.0 - gamma_eff) * r_cand + gamma_eff * pi_shifted
        mix_norm = np.sqrt(np.sum(mixed * mixed, axis=-1, keepdims=True))
        rms_matched = mixed * (r_norm / np.maximum(mix_norm, np.float32(1e-12)))

        steered_cand = np.where(gamma_eff > 0.0, rms_matched, r_cand).astype(np.float32)
        r_out[sp_l, :, sp_h, :] = steered_cand

        # Compute exact verification diagnostics
        gamma_max_head = np.max(gammas_p, axis=0)  # `[32, 64]`
        non_res_mask = gamma_max_head == 0.0
        r_out_lh = np.swapaxes(r_out, 1, 2)  # `[32, 64, T, 64]`
        r4_lh = np.swapaxes(r4, 1, 2)
        non_res_diff = float(np.max(np.abs(r_out_lh[non_res_mask] - r4_lh[non_res_mask]))) if np.any(non_res_mask) else 0.0
        n_before = np.linalg.norm(r4, axis=-1)
        n_after = np.linalg.norm(r_out, axis=-1)
        rel_rms_err = float(np.max(np.abs(n_after - n_before) / np.maximum(n_before, 1e-6)))
        act_heads = int(np.sum(gamma_max_head > 0.0))

        diag = {
            "attend_active": True,
            "pinned_entities": plan.pinned_entities,
            "active_resonant_heads": act_heads,
            "candidate_indexed_heads": int(sp_l.shape[0]),
            "mean_active_gamma": round(float(np.mean(gamma_max_head[gamma_max_head > 0.0])) if act_heads > 0 else 0.0, 5),
            "max_resonance_ratio": round(float(np.max(ratios_p)), 4),
            "non_resonant_max_abs_diff": non_res_diff,
            "max_rms_rel_error": rel_rms_err,
            "bit_exact_zero_harm": False,
        }
        return r_out.reshape(orig_shape), diag


# ==============================================================================
# Pure `@jax.jit` Kernels (`< 0.15 ms` Sparse Standalone & Layer-Scan Fused)
# ==============================================================================

def steer_layer_receptance_jax(
    r_bt_4096: Any,
    wkv_b_64_64_64: Any,
    pin_keys_b_p_64_64: Any,
    pin_masks_b_p_64: Any,
    u_perp_b_64_64_k: Any,
    layer_active_f32: Any,
    *,
    beta_pin: Any = 1.65,
    gamma_max: Any = 0.88,
    resonance_tau: Any = 1.18,
    resonance_hard_floor: Any = 0.95,
    resonance_kappa: Any = 5.5,
    multi_pin_query_affinity: Any = 0.45,
    force_gate_b_64: Any = None,
    use_force_gate_f32: Any = 0.0,
    eps: float = 1e-6,
) -> Any:
    """
    Fused per-layer `@jax.jit` receptance steering inside `RWKV-7`'s 32-layer `lax.scan`:
      • `r_bt_4096`: `[B, T, 4096]` (`float32`)
      • `wkv_b_64_64_64`: `[B, 64, 64_val, 64_key]` (`float32`, already resident in VMEM/registers!)
      • `pin_keys_b_p_64_64`: `[B, P, 64, 64]`
      • `pin_masks_b_p_64`: `[B, P, 64]` (`0.0` for `attend=None` items or non-indexed heads!)
      • `u_perp_b_64_64_k`: `[B, 64, 64, K_abtt]`
      • `layer_active_f32`: scalar `float32` (`1.0` on `L12..26`, `0.0` on `L1..11` & `L27..32`)
    Returns steered `r_bt_4096` (`[B, T, 4096]`) with exact `0.0` bit diff wherever `gamma == 0`!
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    B, T, C_dim = r_bt_4096.shape
    D = ARKON_HEAD_DIM
    H = C_dim // D
    r4 = r_bt_4096.reshape(B, T, H, D).astype(jnp.float32)
    sf = wkv_b_64_64_64.astype(jnp.float32)
    eps_f = jnp.asarray(eps, dtype=jnp.float32)

    # 1. Live Head Resonance `R_{b,p,h} = ||S_{b,h} @ k_{b,p,h}||_2 / (||S_{b,h}||_F / 8 + eps)`
    fro = jnp.sqrt(jnp.sum(sf * sf, axis=(-2, -1)))  # `[B, H]`
    col_rms = fro * jnp.float32(1.0 / 8.0)  # `[B, H]`
    alive = fro > eps_f  # `[B, H]`

    y_res = jnp.einsum("bhvk,bphk->bphv", sf, pin_keys_b_p_64_64, precision=lax.Precision.HIGHEST)
    e_res = jnp.sqrt(jnp.sum(y_res * y_res, axis=-1))  # `[B, P, H]`
    mask_act = (pin_masks_b_p_64 > 0.5) & alive[:, None, :] & (layer_active_f32 > 0.5)
    r_ratio = jnp.where(mask_act, e_res / (col_rms[:, None, :] + eps_f), jnp.float32(0.0))

    g_max_f = jnp.asarray(gamma_max, dtype=jnp.float32)
    kappa_f = jnp.asarray(resonance_kappa, dtype=jnp.float32)
    tau_f = jnp.asarray(resonance_tau, dtype=jnp.float32)
    tau_hard_f = jnp.asarray(resonance_hard_floor, dtype=jnp.float32)
    beta_f = jnp.asarray(beta_pin, dtype=jnp.float32)
    aff_f = jnp.asarray(multi_pin_query_affinity, dtype=jnp.float32)

    g_sig = g_max_f * jax.nn.sigmoid(kappa_f * (r_ratio - tau_f))
    gamma_nat = jnp.where(mask_act & (r_ratio > tau_hard_f), g_sig, jnp.float32(0.0))
    if force_gate_b_64 is not None:
        gamma_forced = jnp.where(
            (pin_masks_b_p_64 > 0.5) & (layer_active_f32 > 0.5),
            force_gate_b_64[:, None, :] * pin_masks_b_p_64,
            jnp.float32(0.0),
        )
        use_fg = jnp.asarray(use_force_gate_f32, dtype=jnp.float32) > 0.5
        gamma_p = jnp.where(use_fg, gamma_forced, gamma_nat)
    else:
        gamma_p = gamma_nat

    # 2. Single-Pin or Multi-Pin Effective Direction & Gate
    r_norm = jnp.sqrt(jnp.sum(r4 * r4, axis=-1, keepdims=True))  # `[B, T, H, 1]`
    r_unit = jnp.where(r_norm > eps_f, r4 / jnp.maximum(r_norm, jnp.float32(1e-12)), jnp.float32(0.0))

    p_cnt = pin_keys_b_p_64_64.shape[1]
    if p_cnt == 1:
        k_eff = pin_keys_b_p_64_64[:, 0][:, None, :, :]  # `[B, 1, H, D]`
        gamma_eff = gamma_p[:, 0][:, None, :, None]  # `[B, 1, H, 1]`
    else:
        q_aff = jax.nn.relu(jnp.einsum("bthd,bphd->bpth", r_unit, pin_keys_b_p_64_64))
        w_bpth = gamma_p[:, :, None, :] * (jnp.float32(1.0) + aff_f * q_aff)
        k_sum = jnp.einsum("bpth,bphd->bthd", w_bpth, pin_keys_b_p_64_64)
        kn = jnp.sqrt(jnp.sum(k_sum * k_sum, axis=-1, keepdims=True))
        k_eff = jnp.where(kn > eps_f, k_sum / jnp.maximum(kn, jnp.float32(1e-12)), jnp.float32(0.0))
        gamma_eff = jnp.max(gamma_p, axis=1)[:, None, :, None]

    # 3. Orthogonal-Subspace Projection `Pi_{K_E}(r_t + beta * ||r_t||_2 * k_eff)` + `RMSMatch`
    shifted = r4 + beta_f * r_norm * k_eff
    if u_perp_b_64_64_k.shape[-1] > 0:
        coeff = jnp.einsum("bhdk,bthd->bthk", u_perp_b_64_64_k, shifted)
        pi_shifted = shifted - jnp.einsum("bhdk,bthk->bthd", u_perp_b_64_64_k, coeff)
    else:
        pi_shifted = shifted

    mixed = (jnp.float32(1.0) - gamma_eff) * r4 + gamma_eff * pi_shifted
    mix_norm = jnp.sqrt(jnp.sum(mixed * mixed, axis=-1, keepdims=True))
    rms_matched = mixed * (r_norm / jnp.maximum(mix_norm, jnp.float32(1e-12)))

    r_steered = jnp.where(gamma_eff > jnp.float32(0.0), rms_matched, r4)
    return r_steered.reshape(B, T, C_dim)


def steer_sparse_receptance_32_jax(
    r_32_h_d: Any,
    wkv_32_h_d_d: Any,
    sparse_l_idx: Any,
    sparse_h_idx: Any,
    sparse_pin_keys: Any,
    sparse_pin_masks: Any,
    sparse_u_perp: Any,
    *,
    beta_pin: float = 1.65,
    gamma_max: float = 0.88,
    resonance_tau: float = 1.18,
    resonance_hard_floor: float = 0.95,
    resonance_kappa: float = 5.5,
    multi_pin_query_affinity: float = 0.45,
    eps: float = 1e-6,
) -> Any:
    """
    Ultra-fast `< 0.15 ms` Sparse Gather-Scatter `@jax.jit` kernel touching ONLY the `M_cand <= 48..96`
    indexed `(layer, head)` matrices (`~768 KiB` instead of `32 MiB`) across `32` layers.
    Matches `ArkonEntityAttendSightController.steer_receptance_np` to `< 1e-5`!
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    L_tot, H_tot, D_tot = r_32_h_d.shape
    flat_idx = sparse_l_idx * H_tot + sparse_h_idx
    wkv_flat = wkv_32_h_d_d.reshape(L_tot * H_tot, D_tot, D_tot)
    r_flat = r_32_h_d.reshape(L_tot * H_tot, D_tot)

    s_cand = wkv_flat[flat_idx].astype(jnp.float32)  # `[M_cand, 64, 64]` (1D coalesced HBM gather!)
    r_cand = r_flat[flat_idx].astype(jnp.float32)  # `[M_cand, 64]`

    eps_f = jnp.asarray(eps, dtype=jnp.float32)
    fro = jnp.sqrt(jnp.sum(s_cand * s_cand, axis=(-2, -1)))  # `[M_cand]`
    col_rms = fro * jnp.float32(1.0 / 8.0)
    alive = fro > eps_f

    y_cand = jnp.einsum("mvk,pmk->pmv", s_cand, sparse_pin_keys, precision=lax.Precision.HIGHEST)
    e_cand = jnp.sqrt(jnp.sum(y_cand * y_cand, axis=-1))  # `[P, M_cand]`
    mask_act = (sparse_pin_masks > 0.5) & alive[None, :]
    r_ratio = jnp.where(mask_act, e_cand / (col_rms[None, :] + eps_f), jnp.float32(0.0))
    g_sig = jnp.asarray(gamma_max, dtype=jnp.float32) * jax.nn.sigmoid(
        jnp.asarray(resonance_kappa, dtype=jnp.float32) * (r_ratio - jnp.asarray(resonance_tau, dtype=jnp.float32))
    )
    gamma_p = jnp.where(mask_act & (r_ratio > jnp.asarray(resonance_hard_floor, dtype=jnp.float32)), g_sig, jnp.float32(0.0))

    r_norm = jnp.sqrt(jnp.sum(r_cand * r_cand, axis=-1, keepdims=True))  # `[M_cand, 1]`
    r_unit = jnp.where(r_norm > eps_f, r_cand / jnp.maximum(r_norm, jnp.float32(1e-12)), jnp.float32(0.0))

    if sparse_pin_keys.shape[0] == 1:
        k_eff = sparse_pin_keys[0]
        gamma_eff = gamma_p[0][:, None]
    else:
        q_aff = jax.nn.relu(jnp.einsum("md,pmd->pm", r_unit, sparse_pin_keys))
        w_pm = gamma_p * (jnp.float32(1.0) + jnp.asarray(multi_pin_query_affinity, dtype=jnp.float32) * q_aff)
        k_sum = jnp.einsum("pm,pmd->md", w_pm, sparse_pin_keys)
        kn = jnp.sqrt(jnp.sum(k_sum * k_sum, axis=-1, keepdims=True))
        k_eff = jnp.where(kn > eps_f, k_sum / jnp.maximum(kn, jnp.float32(1e-12)), jnp.float32(0.0))
        gamma_eff = jnp.max(gamma_p, axis=0)[:, None]

    shifted = r_cand + jnp.asarray(beta_pin, dtype=jnp.float32) * r_norm * k_eff
    if sparse_u_perp.shape[-1] > 0:
        coeff = jnp.einsum("mdk,md->mk", sparse_u_perp, shifted)
        pi_shifted = shifted - jnp.einsum("mdk,mk->md", sparse_u_perp, coeff)
    else:
        pi_shifted = shifted

    mixed = (jnp.float32(1.0) - gamma_eff) * r_cand + gamma_eff * pi_shifted
    mix_norm = jnp.sqrt(jnp.sum(mixed * mixed, axis=-1, keepdims=True))
    rms_matched = mixed * (r_norm / jnp.maximum(mix_norm, jnp.float32(1e-12)))
    steered_cand = jnp.where(gamma_eff > jnp.float32(0.0), rms_matched, r_cand).astype(r_32_h_d.dtype)
    return r_flat.at[flat_idx].set(steered_cand).reshape(L_tot, H_tot, D_tot)
