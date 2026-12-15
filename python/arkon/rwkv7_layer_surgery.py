"""
Surgical 32-Layer Control, Orthogonal Creativity Subspace & Dopamine V*U Inter-Layer Module
for `RWKV7-G1l-7.2B` (`tpu_pallas_wkv7/rwkv7_layer_surgery.py`).

Grounded 100% in the empirical 32-layer passport (`docs/07_RWKV7_32Layer_Empirical_Passport_100pct.md`):
  1. Per-layer `TimeMix` / `ChannelMix` scaling & knockout (`alpha_timemix[0..31]`, `alpha_channelmix[0..31]`)
     with automatic `Layer 1 (blocks.0)` `v_first` wire protection (`72.4%` feed to Layers 2..32).
  2. Per-layer token write / memory horizon tuning (`slow_w_delta` on long-horizon pillars L5, L8, L12, L18, L25,
     plus `k_a` token-importance write scaling).
  3. Exact Gram-Schmidt Orthogonal Creativity Projection (`G_perp` in algorithmic core Layers 12..22) +
     Strict Gated Discovery Reward (`1.5x` strictly when `passed == total`, `0.0` bonus otherwise) — 100% GGUF-compatible.
  4. Inter-Layer Custom Block Hook (`Layer 24 -> DopamineVUCriticHead`: `V(S, h) * U_RND(S, h)` AlphaZero Move-37 compass).
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


DEFAULT_MEMORY_PILLAR_LAYERS_1BASED: Tuple[int, ...] = (5, 8, 12, 18, 25)
DEFAULT_ALGORITHMIC_CORE_LAYERS_1BASED: Tuple[int, ...] = tuple(range(12, 23))  # Layers 12..22
DEFAULT_DETOKENIZER_LAYERS_1BASED: Tuple[int, ...] = (30, 31, 32)


@dataclasses.dataclass
class LayerSurgerySpec:
    """
    Declarative 32-layer intervention map (1-based layer indices `1..32` in helper constructors,
    stored internally as 0-based `0..31` tuples for direct array indexing).
    """

    n_layers: int = 32
    alpha_timemix: Tuple[float, ...] = dataclasses.field(default_factory=lambda: (1.0,) * 32)
    alpha_channelmix: Tuple[float, ...] = dataclasses.field(default_factory=lambda: (1.0,) * 32)
    # 1-based layer -> slow_w_delta applied to channels [48:64] of each head (`< 0` extends half-life!)
    slow_w_delta_1based: Dict[int, float] = dataclasses.field(default_factory=dict)
    # 1-based layer -> multiplicative factor on `att.k_a` (token importance write sensitivity)
    token_write_k_a_scale_1based: Dict[int, float] = dataclasses.field(default_factory=dict)
    # Protect `blocks.0` `v_first` broadcast wire even if `alpha_timemix[0] == 0.0`
    preserve_layer1_v_first: bool = True

    def validate(self) -> None:
        if len(self.alpha_timemix) != self.n_layers or len(self.alpha_channelmix) != self.n_layers:
            raise ValueError(
                f"Expected length {self.n_layers} for alpha_timemix/alpha_channelmix, "
                f"got {len(self.alpha_timemix)} and {len(self.alpha_channelmix)}."
            )
        for d_map in (self.slow_w_delta_1based, self.token_write_k_a_scale_1based):
            for l_1b in d_map:
                if not (1 <= int(l_1b) <= self.n_layers):
                    raise ValueError(f"1-based layer index must be in 1..{self.n_layers}, got {l_1b}.")

    @classmethod
    def with_skipped_layers(
        cls,
        skip_full_1based: Sequence[int] = (),
        skip_timemix_1based: Sequence[int] = (),
        skip_channelmix_1based: Sequence[int] = (),
        n_layers: int = 32,
    ) -> "LayerSurgerySpec":
        """Build a spec that cleanly disables selected layers (`1..32`) while preserving `v_first` on Layer 1."""
        att = [1.0] * n_layers
        ffn = [1.0] * n_layers
        for l_1b in skip_full_1based:
            att[int(l_1b) - 1] = 0.0
            ffn[int(l_1b) - 1] = 0.0
        for l_1b in skip_timemix_1based:
            att[int(l_1b) - 1] = 0.0
        for l_1b in skip_channelmix_1based:
            ffn[int(l_1b) - 1] = 0.0
        spec = cls(n_layers=n_layers, alpha_timemix=tuple(att), alpha_channelmix=tuple(ffn))
        spec.validate()
        return spec

    @classmethod
    def with_awakened_memory_pillars(
        cls,
        pillar_layers_1based: Sequence[int] = DEFAULT_MEMORY_PILLAR_LAYERS_1BASED,
        slow_w_delta: float = -1.5,
        k_a_boost: float = 1.15,
    ) -> "LayerSurgerySpec":
        """Wake up the dormant `48+16` slow channels on the empirical long-horizon pillars (L5, L8, L12, L18, L25)."""
        spec = cls(
            slow_w_delta_1based={int(l): float(slow_w_delta) for l in pillar_layers_1based},
            token_write_k_a_scale_1based={int(l): float(k_a_boost) for l in pillar_layers_1based},
        )
        spec.validate()
        return spec

    def build_slow_w_tensor_np(self, n_heads: int = 64, head_dim: int = 64, slow_start: int = 48) -> np.ndarray:
        """Materialize `[n_layers, n_heads * head_dim]` additive `w0` offset for the `[slow_start:head_dim]` slice."""
        self.validate()
        out = np.zeros((self.n_layers, n_heads, head_dim), dtype=np.float32)
        for l_1b, delta_v in self.slow_w_delta_1based.items():
            out[int(l_1b) - 1, :, slow_start:head_dim] = float(delta_v)
        return out.reshape(self.n_layers, n_heads * head_dim)


def project_orthogonal_creativity_grad(
    grad_m: np.ndarray,
    sft_m: np.ndarray,
    parallel_scale: float = 0.5,
    ortho_scale: float = 1.5,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """
    Gram-Schmidt decomposition of an adapter update `grad_m` (`[r, D]`) relative to SFT template `sft_m`:
        U = sft_m / (||sft_m||_F + eps)
        G_parallel = <grad_m, U> * U
        G_ortho    = grad_m - G_parallel
        G_eff      = parallel_scale * G_parallel + ortho_scale * G_ortho

    Returns `(G_eff, cosine_orthogonality)` where `G_ortho` has exact `<G_ortho, U> == 0` (to float precision)
    and merges into standard `MiSS [64, D]` weights with 0% inference overhead and 100% GGUF compatibility.
    """
    g = np.asarray(grad_m, dtype=np.float32)
    s = np.asarray(sft_m, dtype=np.float32)
    s_norm = float(np.linalg.norm(s))
    if s_norm <= eps:
        return g * float(ortho_scale), 1.0
    u = s / s_norm
    proj_scalar = float(np.sum(g * u))
    g_par = proj_scalar * u
    g_ort = g - g_par
    g_eff = float(parallel_scale) * g_par + float(ortho_scale) * g_ort
    g_norm = float(np.linalg.norm(g))
    ortho_ratio = float(np.linalg.norm(g_ort) / max(g_norm, eps))
    return g_eff.astype(np.float32), round(ortho_ratio, 6)


def compute_gated_discovery_reward(
    base_reward: float,
    passed_tests: int,
    total_tests: int,
    ast_jaccard_dist: float,
    r_opt: float = 0.5,
    max_bonus_weight: float = 0.50,
) -> Tuple[float, float, bool]:
    """
    Anti-Reward-Hacking Creative Discovery Bonus (`Stage 4`):
      - If `total_tests <= 0` or `passed_tests < total_tests`: `bonus = 0.0`, `unlock_kl = False` (strict zero!).
      - If `passed_tests == total_tests`:
            mult = 1.0 + max_bonus_weight * clip(ast_jaccard_dist, 0, 1) * max(0.5, clip(r_opt, 0, 1))
            total_reward = base_reward * mult  (up to `1.5x` when both novel AND O(N) fast!)
            unlock_kl = (mult > 1.05)
    Returns `(total_reward, bonus_multiplier, unlock_kl)`.
    """
    b_rew = float(max(0.0, base_reward))
    if total_tests <= 0 or passed_tests < total_tests or b_rew <= 0.0:
        return round(b_rew, 6), 1.0, False
    d_clamped = float(np.clip(ast_jaccard_dist, 0.0, 1.0))
    opt_factor = float(max(0.5, np.clip(r_opt, 0.0, 1.0)))
    mult = 1.0 + float(max_bonus_weight) * d_clamped * opt_factor
    tot = b_rew * mult
    return round(tot, 6), round(mult, 6), bool(mult > 1.05)


class DopamineVUCriticHead:
    """
    Lightweight Inter-Layer `AlphaZero Move-37` Critic (`V(S_l, h_l) * U_RND(S_l, h_l)`)
    that attaches cleanly between any two RWKV-7 layers (recommended: after Layer 24 `blocks.23`
    before the Layers 30..32 Russian DSL detokenizer).

    - `V(z) in (0, 1)`: estimated probability that current state trajectory passes `100%` SandboxVerifier tests.
    - `U_RND(z) >= 0`: Random Network Distillation epistemic novelty (`||f_hat(z) - f_fixed(z)||_2`),
      low on clichéd SFT states and high on unexplored algorithmic states, capped at `u_max`.
    - `dopamine_score = V(z) * min(U_RND(z), u_max)`: high ONLY when an unusual idea ALSO looks viable!
    """

    def __init__(
        self,
        hidden_dim: int = 4096,
        state_summary_dim: int = 64,
        proj_dim: int = 128,
        rnd_dim: int = 64,
        u_max: float = 2.0,
        seed: int = 20261205,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.state_summary_dim = int(state_summary_dim)
        self.in_dim = self.hidden_dim + self.state_summary_dim
        self.proj_dim = int(proj_dim)
        self.rnd_dim = int(rnd_dim)
        self.u_max = float(u_max)

        rng = np.random.default_rng(seed)
        scale_in = float(1.0 / np.sqrt(self.in_dim))
        scale_p = float(1.0 / np.sqrt(self.proj_dim))

        # Trainable Value Trunk `V_theta`
        self.w_v1 = (rng.standard_normal((self.in_dim, self.proj_dim)) * scale_in).astype(np.float32)
        self.b_v1 = np.zeros((self.proj_dim,), dtype=np.float32)
        self.w_v2 = (rng.standard_normal((self.proj_dim, 1)) * scale_p).astype(np.float32)
        self.b_v2 = np.zeros((1,), dtype=np.float32)

        # Frozen Random Target `f_fixed` (NEVER updated) + Trainable Predictor `f_hat` for RND novelty `U(S)`
        self.w_rnd_fixed = (rng.standard_normal((self.in_dim, self.rnd_dim)) * scale_in).astype(np.float32)
        self.w_rnd_fixed.flags.writeable = False
        self.w_rnd_hat1 = (rng.standard_normal((self.in_dim, self.proj_dim)) * scale_in).astype(np.float32)
        self.b_rnd_hat1 = np.zeros((self.proj_dim,), dtype=np.float32)
        self.w_rnd_hat2 = (rng.standard_normal((self.proj_dim, self.rnd_dim)) * scale_p).astype(np.float32)
        self.b_rnd_hat2 = np.zeros((self.rnd_dim,), dtype=np.float32)

    @staticmethod
    def summarize_layer_wkv_state(wkv_layer_state: np.ndarray) -> np.ndarray:
        """
        Pool a `[H=64, N=64, V=64]` (or 2-head-packed `[H//2=32, 64, 128]`) WKV-7 state matrix
        into a compact `[64]` head-energy descriptor (`||S_h||_F / 64` per head `h = 0..63`) in `< 0.1 ms`.
        Also accepts an already-pooled 1D `[H]` descriptor unchanged.
        """
        arr = np.asarray(wkv_layer_state, dtype=np.float32)
        if arr.ndim == 1:
            return arr.astype(np.float32)
        if arr.ndim == 4:
            arr = arr[0]  # `[B, H, N, V]` -> `[H, N, V]`
        if arr.ndim != 3:
            raise ValueError(f"Expected `[H]`, `[H, N, V]` or `[B, H, N, V]` state, got shape {arr.shape}.")
        if arr.shape[1:] == (64, 128):
            # Unpack 2-head-packed VMEM Mosaic layout `[H//2, 64, 128]` -> `[H, 64, 64]`
            arr = arr.reshape(arr.shape[0], 64, 2, 64).transpose(0, 2, 1, 3).reshape(arr.shape[0] * 2, 64, 64)
        norms = np.sqrt(np.mean(arr * arr, axis=(-2, -1)) + 1e-8)
        return norms.astype(np.float32)

    @classmethod
    def extract_feature_vector(cls, h_vec: np.ndarray, wkv_layer_state: np.ndarray) -> np.ndarray:
        """Concatenate and RMS-normalize `(h_l, summarize(S_l))` into `[hidden_dim + state_summary_dim]`."""
        h = np.asarray(h_vec, dtype=np.float32).reshape(-1)
        s_sum = cls.summarize_layer_wkv_state(wkv_layer_state).reshape(-1)
        z = np.concatenate([h, s_sum], axis=0)
        return (z / (float(np.linalg.norm(z)) / np.sqrt(float(z.shape[0])) + 1e-6)).astype(np.float32)

    def evaluate(self, h_vec: np.ndarray, wkv_layer_state: np.ndarray) -> Dict[str, float]:
        """Compute `(value_v, novelty_u, dopamine_vu)` at an inter-layer boundary."""
        z_norm = self.extract_feature_vector(h_vec, wkv_layer_state)

        # Value `V(S, h) in (0, 1)` via ReLU^2 trunk
        hv = np.maximum(0.0, z_norm @ self.w_v1 + self.b_v1) ** 2
        v_logit = float((hv @ self.w_v2 + self.b_v2)[0])
        v_prob = float(1.0 / (1.0 + np.exp(-np.clip(v_logit, -20.0, 20.0))))

        # Epistemic Novelty `U_RND(S, h)`
        target_f = z_norm @ self.w_rnd_fixed
        hr = np.maximum(0.0, z_norm @ self.w_rnd_hat1 + self.b_rnd_hat1) ** 2
        pred_f = hr @ self.w_rnd_hat2 + self.b_rnd_hat2
        u_raw = float(np.linalg.norm(pred_f - target_f) / np.sqrt(float(self.rnd_dim)))
        u_clamped = min(u_raw, self.u_max)
        vu = v_prob * u_clamped
        return {
            "value_v": round(v_prob, 6),
            "novelty_u": round(u_clamped, 6),
            "dopamine_vu": round(vu, 6),
        }

    def _predict_batch(self, zb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `(v_probs [N], u_rnd [N])` for already RMS-normalized `zb [N, in_dim]`."""
        hv = np.maximum(0.0, zb @ self.w_v1 + self.b_v1) ** 2
        logits = (hv @ self.w_v2 + self.b_v2).reshape(-1)
        v_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        tgt = zb @ self.w_rnd_fixed
        hr = np.maximum(0.0, zb @ self.w_rnd_hat1 + self.b_rnd_hat1) ** 2
        pred = hr @ self.w_rnd_hat2 + self.b_rnd_hat2
        u_raw = np.linalg.norm(pred - tgt, axis=-1) / np.sqrt(float(self.rnd_dim))
        return v_probs.astype(np.float32), np.minimum(u_raw, self.u_max).astype(np.float32)

    def fit_offline_trajectories(
        self,
        z_features: np.ndarray,
        viability_targets: np.ndarray,
        is_familiar_mask: Optional[np.ndarray] = None,
        *,
        epochs: int = 35,
        batch_size: int = 64,
        lr_v: float = 3e-3,
        lr_rnd: float = 3e-3,
        l2_reg: float = 1e-4,
        val_split: float = 0.15,
        seed: int = 20261205,
    ) -> Dict[str, float]:
        """
        Offline mini-batch Adam pretraining of `V_theta` (on execution viability `[0, 1]`)
        and RND predictor `f_hat` (strictly on familiar SFT clichés so `U_RND` stays high on novel states).
        """
        zb = np.asarray(z_features, dtype=np.float32)
        if zb.ndim != 2 or zb.shape[1] != self.in_dim:
            raise ValueError(f"Expected z_features shape [N, {self.in_dim}], got {zb.shape}.")
        zb = zb / (np.linalg.norm(zb, axis=-1, keepdims=True) / np.sqrt(float(self.in_dim)) + 1e-6)
        y_all = np.clip(np.asarray(viability_targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
        n_tot = int(zb.shape[0])
        if n_tot < 2:
            raise ValueError("Need at least 2 trajectories for offline training.")
        fam_all = (
            np.asarray(is_familiar_mask, dtype=bool).reshape(-1)
            if is_familiar_mask is not None
            else (y_all <= 0.5)
        )

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_tot)
        n_val = int(round(n_tot * float(val_split))) if (val_split > 0.0 and n_tot >= 12) else 0
        val_idx = perm[:n_val]
        trn_idx = perm[n_val:] if n_val > 0 else perm

        # Adam state buffers for Value trunk & RND predictor
        v_params = [self.w_v1, self.b_v1, self.w_v2, self.b_v2]
        m_v = [np.zeros_like(p) for p in v_params]
        s_v = [np.zeros_like(p) for p in v_params]
        r_params = [self.w_rnd_hat1, self.b_rnd_hat1, self.w_rnd_hat2, self.b_rnd_hat2]
        m_r = [np.zeros_like(p) for p in r_params]
        s_r = [np.zeros_like(p) for p in r_params]
        t_step_v = 0
        t_step_r = 0

        def _adam_apply(params: list[np.ndarray], grads: list[np.ndarray], m_buf: list[np.ndarray], s_buf: list[np.ndarray], lr: float, step_i: int) -> None:
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1 ** step_i
            bc2 = 1.0 - b2 ** step_i
            for p, g, mb, sb in zip(params, grads, m_buf, s_buf):
                mb[:] = b1 * mb + (1.0 - b1) * g
                sb[:] = b2 * sb + (1.0 - b2) * (g * g)
                p -= lr * (mb / bc1) / (np.sqrt(sb / bc2) + eps)

        eff_bs = max(2, min(int(batch_size), len(trn_idx)))
        fam_trn_pool = trn_idx[fam_all[trn_idx]]
        if len(fam_trn_pool) == 0:
            fam_trn_pool = trn_idx

        for _ in range(max(1, int(epochs))):
            shuf = rng.permutation(trn_idx)
            for s0 in range(0, len(shuf), eff_bs):
                bi = shuf[s0 : s0 + eff_bs]
                xb = zb[bi]
                yb = y_all[bi][:, None]
                kn = float(len(bi))

                pre1 = xb @ self.w_v1 + self.b_v1
                act1 = np.maximum(0.0, pre1) ** 2
                lg = act1 @ self.w_v2 + self.b_v2
                pv = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
                d_lg = (pv - yb) / kn
                gw2 = act1.T @ d_lg + float(l2_reg) * self.w_v2
                gb2 = np.sum(d_lg, axis=0)
                d_act1 = d_lg @ self.w_v2.T
                d_pre1 = d_act1 * (2.0 * np.maximum(0.0, pre1))
                gw1 = xb.T @ d_pre1 + float(l2_reg) * self.w_v1
                gb1 = np.sum(d_pre1, axis=0)
                t_step_v += 1
                _adam_apply(v_params, [gw1, gb1, gw2, gb2], m_v, s_v, float(lr_v), t_step_v)

            # Fit RND predictor ONLY on familiar cliché trajectories
            shuf_f = rng.permutation(fam_trn_pool)
            eff_fbs = max(2, min(eff_bs, len(shuf_f)))
            for s0 in range(0, len(shuf_f), eff_fbs):
                bi = shuf_f[s0 : s0 + eff_fbs]
                xb = zb[bi]
                tgt = xb @ self.w_rnd_fixed
                kf = float(len(bi))
                pre_r = xb @ self.w_rnd_hat1 + self.b_rnd_hat1
                act_r = np.maximum(0.0, pre_r) ** 2
                pred_r = act_r @ self.w_rnd_hat2 + self.b_rnd_hat2
                d_out = (2.0 / (kf * float(self.rnd_dim))) * (pred_r - tgt)
                grw2 = act_r.T @ d_out + float(l2_reg) * self.w_rnd_hat2
                grb2 = np.sum(d_out, axis=0)
                d_ar = d_out @ self.w_rnd_hat2.T
                d_pr = d_ar * (2.0 * np.maximum(0.0, pre_r))
                grw1 = xb.T @ d_pr + float(l2_reg) * self.w_rnd_hat1
                grb1 = np.sum(d_pr, axis=0)
                t_step_r += 1
                _adam_apply(r_params, [grw1, grb1, grw2, grb2], m_r, s_r, float(lr_rnd), t_step_r)

        eval_idx = val_idx if len(val_idx) > 0 else trn_idx
        p_eval, u_eval = self._predict_batch(zb[eval_idx])
        y_eval = y_all[eval_idx]
        p_clip = np.clip(p_eval, 1e-6, 1.0 - 1e-6)
        bce = float(-np.mean(y_eval * np.log(p_clip) + (1.0 - y_eval) * np.log(1.0 - p_clip)))
        brier = float(np.mean((p_eval - y_eval) ** 2))

        if float(np.std(y_eval)) > 1e-6 and float(np.std(p_eval)) > 1e-6:
            pearson_r = float(np.corrcoef(p_eval, y_eval)[0, 1])
        else:
            pearson_r = 0.0

        # Exact pairwise ranking accuracy on held-out pairs (`y_i > y_j`)
        wins, pairs = 0, 0
        for i in range(len(y_eval)):
            for j in range(len(y_eval)):
                if y_eval[i] > y_eval[j] + 1e-4:
                    pairs += 1
                    if p_eval[i] > p_eval[j]:
                        wins += 1
        pairwise_auc = float(wins / pairs) if pairs > 0 else 0.5

        _, u_all = self._predict_batch(zb)
        fam_u = float(np.mean(u_all[fam_all])) if bool(np.any(fam_all)) else 0.0
        nov_mask = ~fam_all
        nov_u = float(np.mean(u_all[nov_mask])) if bool(np.any(nov_mask)) else fam_u
        return {
            "train_count": float(len(trn_idx)),
            "val_count": float(len(eval_idx)),
            "val_bce_loss": round(bce, 5),
            "val_brier_score": round(brier, 5),
            "val_pearson_r": round(pearson_r, 5),
            "val_pairwise_auc": round(pairwise_auc, 5),
            "rnd_familiar_mean_u": round(fam_u, 5),
            "rnd_novel_mean_u": round(nov_u, 5),
            "rnd_separation_ratio": round(nov_u / max(fam_u, 1e-5), 4),
        }

    def save_checkpoint(self, path: str | pathlib.Path) -> int:
        """Persist `DopamineVUCriticHead` parameters to compressed `.npz`."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            w_v1=self.w_v1.astype(np.float32),
            b_v1=self.b_v1.astype(np.float32),
            w_v2=self.w_v2.astype(np.float32),
            b_v2=self.b_v2.astype(np.float32),
            w_rnd_fixed=self.w_rnd_fixed.astype(np.float32),
            w_rnd_hat1=self.w_rnd_hat1.astype(np.float32),
            b_rnd_hat1=self.b_rnd_hat1.astype(np.float32),
            w_rnd_hat2=self.w_rnd_hat2.astype(np.float32),
            b_rnd_hat2=self.b_rnd_hat2.astype(np.float32),
            meta=np.asarray(
                [self.hidden_dim, self.state_summary_dim, self.proj_dim, self.rnd_dim, self.u_max],
                dtype=np.float64,
            ),
        )
        return int(p.stat().st_size)

    @classmethod
    def load_checkpoint(cls, path: str | pathlib.Path) -> "DopamineVUCriticHead":
        """Load pretrained `DopamineVUCriticHead` from `.npz`."""
        d = np.load(str(path), allow_pickle=False)
        meta = d["meta"].tolist()
        head = cls(
            hidden_dim=int(meta[0]),
            state_summary_dim=int(meta[1]),
            proj_dim=int(meta[2]),
            rnd_dim=int(meta[3]),
            u_max=float(meta[4]),
        )
        head.w_v1 = d["w_v1"].astype(np.float32)
        head.b_v1 = d["b_v1"].astype(np.float32)
        head.w_v2 = d["w_v2"].astype(np.float32)
        head.b_v2 = d["b_v2"].astype(np.float32)
        w_fixed = d["w_rnd_fixed"].astype(np.float32)
        w_fixed.flags.writeable = False
        head.w_rnd_fixed = w_fixed
        head.w_rnd_hat1 = d["w_rnd_hat1"].astype(np.float32)
        head.b_rnd_hat1 = d["b_rnd_hat1"].astype(np.float32)
        head.w_rnd_hat2 = d["w_rnd_hat2"].astype(np.float32)
        head.b_rnd_hat2 = d["b_rnd_hat2"].astype(np.float32)
        return head

    def fit_rnd_on_sft_states(self, z_batch: np.ndarray, lr: float = 1e-2, steps: int = 8) -> Tuple[float, float]:
        """
        Train `f_hat` to match `f_fixed` on familiar/clichéd SFT feature vectors `z_batch` (`[K, in_dim]`),
        driving `U_RND -> 0` on familiar patterns while keeping `U_RND` high on unseen creative states!
        Returns `(initial_mse, final_mse)`.
        """
        zb = np.asarray(z_batch, dtype=np.float32)
        zb = zb / (np.linalg.norm(zb, axis=-1, keepdims=True) / np.sqrt(float(zb.shape[-1])) + 1e-6)
        tgt = zb @ self.w_rnd_fixed
        init_mse = 0.0
        fin_mse = 0.0
        k_n = float(max(1, zb.shape[0]))
        for st in range(steps):
            pre1 = zb @ self.w_rnd_hat1 + self.b_rnd_hat1
            act1 = np.maximum(0.0, pre1) ** 2
            pred = act1 @ self.w_rnd_hat2 + self.b_rnd_hat2
            diff = pred - tgt
            mse = float(np.mean(diff * diff))
            if st == 0:
                init_mse = mse
            fin_mse = mse

            d_pred = (2.0 / (k_n * float(self.rnd_dim))) * diff
            gw2 = act1.T @ d_pred
            gb2 = np.sum(d_pred, axis=0)
            d_act1 = d_pred @ self.w_rnd_hat2.T
            d_pre1 = d_act1 * (2.0 * np.maximum(0.0, pre1))
            gw1 = zb.T @ d_pre1
            gb1 = np.sum(d_pre1, axis=0)

            self.w_rnd_hat2 -= float(lr) * gw2
            self.b_rnd_hat2 -= float(lr) * gb2
            self.w_rnd_hat1 -= float(lr) * gw1
            self.b_rnd_hat1 -= float(lr) * gb1
        return round(init_mse, 6), round(fin_mse, 6)

    def calibrate_and_score_branches(
        self,
        h_list: Sequence[np.ndarray],
        ws_list: Sequence[np.ndarray],
        viability_targets: Sequence[float],
        familiar_indices: Sequence[int],
        rnd_steps: int = 10,
        val_steps: int = 12,
    ) -> list[Dict[str, float]]:
        """
        Online Stage-H4 calibration across `B` State-Forked branches at Layer 24 (`blocks.23`):
          1. Fits `RND` predictor `f_hat` on greedy/cliché branches (`familiar_indices`) so `U_RND -> 0` on clichés.
          2. Fits value trunk `V(S_24, h_24)` to empirical SandboxVerifier execution viability `viability_targets` (`in [0, 1]`).
          3. Returns per-branch `{"value_v", "novelty_u", "dopamine_vu"}` (`< 1.5 ms` total on CPU).
        """
        if not h_list or len(h_list) != len(ws_list):
            return []
        z_rows = [self.extract_feature_vector(h_v, ws_v) for h_v, ws_v in zip(h_list, ws_list)]
        zb = np.stack(z_rows, axis=0)  # `[B, in_dim]`

        fam_idx = [int(i) for i in familiar_indices if 0 <= int(i) < zb.shape[0]]
        if not fam_idx:
            fam_idx = [0]
        self.fit_rnd_on_sft_states(zb[fam_idx], lr=1.5e-2, steps=rnd_steps)

        y_t = np.clip(np.asarray(viability_targets, dtype=np.float32).reshape(-1, 1), 0.0, 1.0)
        if y_t.shape[0] == zb.shape[0] and float(np.std(y_t)) > 1e-4:
            b_n = float(zb.shape[0])
            for _ in range(val_steps):
                pre_v = zb @ self.w_v1 + self.b_v1
                act_v = np.maximum(0.0, pre_v) ** 2
                lg_v = act_v @ self.w_v2 + self.b_v2
                p_v = 1.0 / (1.0 + np.exp(-np.clip(lg_v, -20.0, 20.0)))
                d_lg = (p_v - y_t) / b_n
                gw_v2 = act_v.T @ d_lg
                gb_v2 = np.sum(d_lg, axis=0)
                d_act = d_lg @ self.w_v2.T
                d_pre = d_act * (2.0 * np.maximum(0.0, pre_v))
                gw_v1 = zb.T @ d_pre
                gb_v1 = np.sum(d_pre, axis=0)
                self.w_v2 -= 2.5e-2 * gw_v2
                self.b_v2 -= 2.5e-2 * gb_v2
                self.w_v1 -= 2.5e-2 * gw_v1
                self.b_v1 -= 2.5e-2 * gb_v1

        return [self.evaluate(h_v, ws_v) for h_v, ws_v in zip(h_list, ws_list)]


def append_dopamine_trace_npz(
    trace_path: str | pathlib.Path,
    h24_list: Sequence[np.ndarray],
    ws24_list: Sequence[np.ndarray],
    viability_targets: Sequence[float],
    is_familiar_mask: Sequence[bool],
    *,
    max_rows: int = 8192,
) -> int:
    """
    Append `(h_24 [f16], ws_summary_24 [f32], viability [f32], is_familiar [bool])` branch
    trajectories into a compact `.npz` dataset for offline `DopamineVUCriticHead` pretraining.
    """
    if not h24_list or len(h24_list) != len(ws24_list):
        return 0
    h_new = np.stack([np.asarray(x, dtype=np.float16).reshape(-1) for x in h24_list], axis=0)
    ws_new = np.stack([DopamineVUCriticHead.summarize_layer_wkv_state(ws) for ws in ws24_list], axis=0)
    y_new = np.clip(np.asarray(viability_targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
    f_new = np.asarray(is_familiar_mask, dtype=bool).reshape(-1)

    p = pathlib.Path(trace_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        old = np.load(str(p), allow_pickle=False)
        h_all = np.concatenate([old["h24"].astype(np.float16), h_new], axis=0)
        ws_all = np.concatenate([old["ws_sum24"].astype(np.float32), ws_new], axis=0)
        y_all = np.concatenate([old["viability"].astype(np.float32), y_new], axis=0)
        f_all = np.concatenate([old["is_familiar"].astype(bool), f_new], axis=0)
    else:
        h_all, ws_all, y_all, f_all = h_new, ws_new, y_new, f_new

    if max_rows > 0 and h_all.shape[0] > max_rows:
        h_all = h_all[-max_rows:]
        ws_all = ws_all[-max_rows:]
        y_all = y_all[-max_rows:]
        f_all = f_all[-max_rows:]

    np.savez_compressed(
        str(p),
        h24=h_all,
        ws_sum24=ws_all,
        viability=y_all,
        is_familiar=f_all,
    )
    return int(h_all.shape[0])
