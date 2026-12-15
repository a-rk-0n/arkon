"""
`tpu_pallas_wkv7/arkon2_g1n_moe_engine.py` — Native 100% `RWKV-7 G1n-MoE` Assembly Engine (`Стенд 16.6 / М1`):
  - Stage `C0`: Exact Zero-Router `W_v` Row-Skip exploiting natural `90%–95%` `ReLU(W_k u)^2` sparsity (`Δy ≡ 0.0`).
  - Stage `C1`: Dropless Energy-Clustered `ReLU^2` MoEfication (`7.2B -> 7.2B-A3.31B`):
      * `n_shared = 1024` always-on Hub neurons strictly OUTSIDE Softmax selected by cross-domain contribution energy
        `e_j = ||W_v[:, j]||_2^2 * E_t[ReLU(z_{t,j})^4] * coverage_j`;
      * `E = 30` balanced routed experts of `512` neurons via co-activation spectral SVD affinity;
      * Closed-form Cholesky/Ridge router `W_gate` + DeepSeek-style aux-loss-free load-balancing bias `b_e` + optional
        adaptive mass rescue (`dropless`, `0` capacity drops => `100%` bit-exact `SAVEPOINT / restore`);
      * `.arkplug` Woodbury skills attached strictly OUTSIDE `Top-K` competition (`TimeMix W_o + Shared Expert`).
  - Stage `C2`: Memory-Safe Domain Sparse Upcycling (`7.2B -> 24.1B-A3.62B` in `128 GiB HBM`):
      * Exact step-0 functional identity (`Shared = s * FFN`, `Expert_m = (1 - s) * FFN + LoRA_m` with `B_m = 0 => Δy ≡ 0`);
      * Identity-initialized `Causal Depthwise Conv1D (k = 4)` (`[0, 0, 0, 1] => Δx ≡ 0` at step 0, `+1.50 MiB` O(1) ring state);
      * Zero-Punishment (`A^- = 0`) objective update gate (`only positive verified discoveries are consolidated`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class G1nMoEClusterPlan:
    """Per-layer neuron partition `{0..D-1} = Shared (|S|) U Expert_0 U ... U Expert_{E-1}`."""

    d_ffn: int
    d_model: int
    n_shared: int
    n_experts: int
    expert_dim: int
    shared_idx: np.ndarray        # [n_shared] int32
    expert_idx: np.ndarray        # [n_experts, expert_dim] int32
    w_gate: np.ndarray            # [n_experts, d_model] float32
    b_gate: np.ndarray            # [n_experts] float32 (aux-loss-free load-balancing bias)
    top_k: int
    natural_zero_frac: float
    calibration_mass_coverage: float


def compute_arkon2_arkdb_state_bytes(
    n_layers: int = 32,
    n_heads: int = 64,
    head_dim: int = 64,
    d_model: int = 4096,
    conv_k: int = 1,
    bytes_per_elem: int = 2,
) -> Dict[str, Any]:
    """
    Exact `.arkdb` O(1) state byte accounting (strictly independent of total MoE expert count `E`!):
      - WKV-7 state: `L * H * D * D * bytes_per_elem` (`16.00 MiB` BF16 for `32 x 64 x 64 x 64`);
      - Token-shift (`att_prev` + `ffn_prev`): `L * 2 * C * bytes_per_elem` (`0.50 MiB` BF16 => `16.50 MiB` total!);
      - Optional Causal Conv1D ring (`k > 1`, e.g. `k = 4` stores `k - 1 = 3` extra taps): `L * (k - 1) * C * bytes_per_elem`.
    """
    wkv_b = int(n_layers * n_heads * head_dim * head_dim * bytes_per_elem)
    shift_b = int(n_layers * 2 * d_model * bytes_per_elem)
    conv_b = int(n_layers * max(0, conv_k - 1) * d_model * bytes_per_elem)
    tot_b = wkv_b + shift_b + conv_b
    return {
        "wkv_bytes": wkv_b,
        "token_shift_bytes": shift_b,
        "conv_ring_bytes": conv_b,
        "total_bytes": tot_b,
        "total_mib": round(tot_b / (1024.0 * 1024.0), 4),
        "depends_on_num_experts": False,
    }


def exact_c0_zero_router_ffn_np(
    u: np.ndarray,       # [T, C]
    w_fk: np.ndarray,    # [D, C]
    w_fv: np.ndarray,    # [C, D]
    relu_clip: float = 250.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Stage `C0`: Exact Zero-Router `W_v` Row-Skip (`Δy ≡ 0.0`).
    Evaluates `h = ReLU(u @ w_fk.T)^2`, skips all zero columns of `w_fv`, and returns `(y_c0, stats)`.
    """
    u_f = np.asarray(u, dtype=np.float32)
    w_fk_f = np.asarray(w_fk, dtype=np.float32)
    w_fv_f = np.asarray(w_fv, dtype=np.float32)
    t_steps, _ = u_f.shape
    d_ffn = w_fk_f.shape[0]

    z = u_f @ w_fk_f.T  # [T, D]
    h = np.square(np.minimum(np.maximum(z, 0.0), float(relu_clip)))  # [T, D]

    y_out = np.zeros((t_steps, w_fv_f.shape[0]), dtype=np.float32)
    active_counts = np.zeros((t_steps,), dtype=np.int32)
    for ti in range(t_steps):
        nz = np.flatnonzero(h[ti] > 0.0)
        active_counts[ti] = int(nz.size)
        if nz.size > 0:
            y_out[ti] = h[ti, nz] @ w_fv_f[:, nz].T

    zero_frac = 1.0 - float(np.mean(active_counts) / max(float(d_ffn), 1.0))
    # FFN reads `w_fk` (always) + only `1 - zero_frac` of `w_fv` => FFN byte factor `2 / (1 + (1 - zero_frac))`
    ffn_traffic_speedup = 2.0 / max(1.0 + (1.0 - zero_frac), 1e-6)
    return y_out, {
        "zero_frac": round(zero_frac, 6),
        "mean_active_neurons": round(float(np.mean(active_counts)), 2),
        "ffn_weight_traffic_speedup_x": round(ffn_traffic_speedup, 4),
    }


def cluster_relu2_neurons_c1_np(
    u_cal: np.ndarray,            # [N, C]
    w_fk: np.ndarray,             # [D, C]
    w_fv: np.ndarray,             # [C, D]
    *,
    n_shared: int = 1024,
    n_experts: int = 30,
    top_k: int = 4,
    ridge_lambda: float = 5e-2,
    balance_steps: int = 40,
    balance_lr: float = 0.15,
    random_control_seed: Optional[int] = None,
) -> G1nMoEClusterPlan:
    """
    Stage `C1`: Dropless Energy-Clustered `ReLU^2` MoEfication (`D = n_shared + n_experts * expert_dim`).
    If `random_control_seed` is provided, generates the mandatory `Arm 0_neg` random partition & router control.
    """
    u_f = np.asarray(u_cal, dtype=np.float32)
    w_fk_f = np.asarray(w_fk, dtype=np.float32)
    w_fv_f = np.asarray(w_fv, dtype=np.float32)
    d_ffn, c_dim = w_fk_f.shape
    routed_total = d_ffn - int(n_shared)
    if routed_total <= 0 or (routed_total % int(n_experts) != 0):
        raise ValueError(f"Invalid partition: d_ffn={d_ffn}, n_shared={n_shared}, n_experts={n_experts}")
    exp_dim = routed_total // int(n_experts)

    z = u_f @ w_fk_f.T  # [N, D]
    h = np.square(np.minimum(np.maximum(z, 0.0), 250.0))  # [N, D]
    nat_zero = float(np.mean(h <= 0.0))

    if random_control_seed is not None:
        rng = np.random.default_rng(int(random_control_seed))
        perm = rng.permutation(d_ffn).astype(np.int32)
        shared_idx = np.sort(perm[:n_shared])
        expert_idx = perm[n_shared:].reshape(n_experts, exp_dim)
        w_gate = (rng.standard_normal((n_experts, c_dim)).astype(np.float32)) * (1.0 / np.sqrt(float(c_dim)))
        b_gate = np.zeros((n_experts,), dtype=np.float32)
        cov = evaluate_c1_mass_coverage_np(u_f, h, shared_idx, expert_idx, w_gate, b_gate, top_k=top_k)
        return G1nMoEClusterPlan(
            d_ffn=d_ffn,
            d_model=c_dim,
            n_shared=int(n_shared),
            n_experts=int(n_experts),
            expert_dim=int(exp_dim),
            shared_idx=shared_idx,
            expert_idx=expert_idx,
            w_gate=w_gate,
            b_gate=b_gate,
            top_k=int(top_k),
            natural_zero_frac=round(nat_zero, 6),
            calibration_mass_coverage=round(cov, 6),
        )

    # 1. Cross-domain output contribution energy: `e_j = ||W_fv[:, j]||_2^2 * mean_t(h_{t,j}^2) * sqrt(freq_j + 1e-4)`
    col_nrm2 = np.sum(w_fv_f * w_fv_f, axis=0)  # [D]
    mean_h2 = np.mean(h * h, axis=0)            # [D] = E[ReLU(z)^4]
    act_freq = np.mean(h > 0.0, axis=0)         # [D]
    energy = col_nrm2 * mean_h2 * np.sqrt(act_freq + 1e-4)

    order_desc = np.argsort(-energy)
    shared_idx = np.sort(order_desc[:n_shared].astype(np.int32))
    rem_idx = order_desc[n_shared:].astype(np.int32)

    # 2. Spectral co-activation embedding of remaining `routed_total` neurons (`[N, routed_total]`)
    h_rem = h[:, rem_idx]  # [N, R]
    col_std = np.maximum(np.linalg.norm(h_rem, axis=0, keepdims=True), 1e-6)
    h_norm = h_rem / col_std  # [N, R]
    # Compact left-singular basis of `h_norm` (`N << R` makes SVD `O(N^2 R)`, taking `< 25 ms` even for R=15360!)
    k_spec = min(32, h_norm.shape[0], h_norm.shape[1])
    u_svd, s_svd, vt_svd = np.linalg.svd(h_norm, full_matrices=False)
    emb_r = (vt_svd[:k_spec].T * np.maximum(s_svd[:k_spec], 1e-6))  # [R, k_spec]
    emb_r /= np.maximum(np.linalg.norm(emb_r, axis=1, keepdims=True), 1e-6)

    # Balanced deterministic farthest-first centroids + capacity-constrained assignment (`exp_dim` each!)
    cent_ids = [0]
    min_d = np.full((routed_total,), np.inf, dtype=np.float32)
    for _ in range(1, n_experts):
        sim_c = emb_r @ emb_r[cent_ids[-1]]
        dist_c = 1.0 - sim_c
        min_d = np.minimum(min_d, dist_c)
        cent_ids.append(int(np.argmax(min_d)))
    centroids = emb_r[cent_ids].copy()  # [E, k_spec]

    for _it in range(3):
        sims = emb_r @ centroids.T  # [R, E]
        # Assign highest-energy neurons first to their best open cluster (`strictly balanced = exp_dim`!)
        buckets: List[List[int]] = [[] for _ in range(n_experts)]
        caps = np.zeros((n_experts,), dtype=np.int32)
        for r_pos in range(routed_total):
            prefs = np.argsort(-sims[r_pos])
            for e_id in prefs:
                if caps[e_id] < exp_dim:
                    buckets[int(e_id)].append(r_pos)
                    caps[e_id] += 1
                    break
        for e_id in range(n_experts):
            c_vec = np.mean(emb_r[buckets[e_id]], axis=0)
            centroids[e_id] = c_vec / max(float(np.linalg.norm(c_vec)), 1e-6)

    expert_idx = np.zeros((n_experts, exp_dim), dtype=np.int32)
    for e_id in range(n_experts):
        expert_idx[e_id] = np.sort(rem_idx[np.asarray(buckets[e_id], dtype=np.int32)])

    # 3. Closed-form Cholesky/Ridge Router `W_gate in R^{E x C}` predicting log-contribution mass per expert!
    v_nrm = np.sqrt(col_nrm2)
    y_mass = np.zeros((u_f.shape[0], n_experts), dtype=np.float32)
    for e_id in range(n_experts):
        idx_e = expert_idx[e_id]
        y_mass[:, e_id] = np.log1p(h[:, idx_e] @ v_nrm[idx_e])
    y_mean = np.mean(y_mass, axis=0, keepdims=True)
    y_centered = y_mass - y_mean

    u_scale = max(float(np.mean(u_f * u_f)), 1e-4)
    gram = (u_f.T @ u_f) / float(max(u_f.shape[0], 1)) + float(ridge_lambda) * u_scale * np.eye(c_dim, dtype=np.float32)
    rhs = (u_f.T @ y_centered) / float(max(u_f.shape[0], 1))
    w_gate_t = np.linalg.solve(gram, rhs).astype(np.float32)  # [C, E]
    w_gate = np.ascontiguousarray(w_gate_t.T)                 # [E, C]
    b_gate = y_mean.reshape(n_experts).astype(np.float32)

    # 4. DeepSeek-style Aux-Loss-Free Load-Balancing Bias Calibration (`0` gradient distortion!)
    target_load = float(top_k) / float(n_experts)
    raw_scores = u_f @ w_gate.T  # [N, E]
    for _ in range(int(balance_steps)):
        sc = raw_scores + b_gate[None, :]
        top_e = np.argpartition(-sc, kth=min(top_k - 1, n_experts - 1), axis=1)[:, :top_k]
        counts = np.bincount(top_e.reshape(-1), minlength=n_experts).astype(np.float32)
        freq = counts / max(float(u_f.shape[0]), 1.0)
        # Only damp extreme overload (> 2.2x uniform) so true domain sparsity isn't artificially smeared
        overload = np.where(freq > 2.2 * target_load, freq - 2.2 * target_load, 0.0)
        underload = np.where(freq < 0.25 * target_load, freq - 0.25 * target_load, 0.0)
        b_gate -= float(balance_lr) * (overload + underload)

    cov = evaluate_c1_mass_coverage_np(u_f, h, shared_idx, expert_idx, w_gate, b_gate, top_k=top_k)
    return G1nMoEClusterPlan(
        d_ffn=d_ffn,
        d_model=c_dim,
        n_shared=int(n_shared),
        n_experts=int(n_experts),
        expert_dim=int(exp_dim),
        shared_idx=shared_idx,
        expert_idx=expert_idx,
        w_gate=w_gate,
        b_gate=b_gate,
        top_k=int(top_k),
        natural_zero_frac=round(nat_zero, 6),
        calibration_mass_coverage=round(cov, 6),
    )


def evaluate_c1_mass_coverage_np(
    u: np.ndarray,
    h_full: np.ndarray,
    shared_idx: np.ndarray,
    expert_idx: np.ndarray,
    w_gate: np.ndarray,
    b_gate: np.ndarray,
    *,
    top_k: int = 4,
) -> float:
    """Computes fraction of active `ReLU^2` L1 mass covered by `Shared U TopK(u)` (`1.0` == exact `Δy = 0`)."""
    sc = u @ w_gate.T + b_gate[None, :]
    n_exp = expert_idx.shape[0]
    k_eff = min(int(top_k), n_exp)
    top_e = np.argpartition(-sc, kth=k_eff - 1, axis=1)[:, :k_eff]

    tot_mass = float(np.sum(h_full))
    if tot_mass <= 1e-12:
        return 1.0
    cov_mass = float(np.sum(h_full[:, shared_idx]))
    for ti in range(u.shape[0]):
        chosen_cols = expert_idx[top_e[ti]].reshape(-1)
        cov_mass += float(np.sum(h_full[ti, chosen_cols]))
    return min(1.0, cov_mass / tot_mass)


def forward_c1_dropless_moe_ffn_np(
    u: np.ndarray,                 # [T, C]
    w_fk: np.ndarray,              # [D, C]
    w_fv: np.ndarray,              # [C, D]
    plan: G1nMoEClusterPlan,
    *,
    top_k: Optional[int] = None,
    adaptive_rescue_tau: Optional[float] = None,
    external_shared_arkplug: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Executes Dropless `G1n-MoE` ChannelMix (`Shared` always-on outside Softmax + `Top-K` unscaled index selection,
    preserving exact `ReLU^2` amplitude without Softmax gating distortion: `y = h_S W_{fv,S} + sum_{e in TopK} h_e W_{fv,e}`).
    Optional `.arkplug` `(P_down [C, r], P_up [r, C])` attaches strictly OUTSIDE `Top-K` on the shared path (`9/9` rule!).
    """
    u_f = np.asarray(u, dtype=np.float32)
    w_fk_f = np.asarray(w_fk, dtype=np.float32)
    w_fv_f = np.asarray(w_fv, dtype=np.float32)
    k_use = int(plan.top_k if top_k is None else top_k)

    # 1. Always-on Shared Hub (`0` router probability scaling!)
    s_idx = plan.shared_idx
    z_s = u_f @ w_fk_f[s_idx].T
    h_s = np.square(np.minimum(np.maximum(z_s, 0.0), 250.0))
    y = h_s @ w_fv_f[:, s_idx].T  # [T, C]

    # 2. Dropless Routed Experts (`Top-K` + optional adaptive mass rescue `score > tau`)
    scores = u_f @ plan.w_gate.T + plan.b_gate[None, :]  # [T, E]
    n_exp = plan.n_experts
    k_eff = min(k_use, n_exp)
    top_e = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]

    total_selected_experts = 0
    for ti in range(u_f.shape[0]):
        sel = set(int(x) for x in top_e[ti])
        if adaptive_rescue_tau is not None:
            extra = np.flatnonzero(scores[ti] > float(adaptive_rescue_tau))
            for ex_i in extra:
                sel.add(int(ex_i))
        total_selected_experts += len(sel)
        cols = plan.expert_idx[sorted(sel)].reshape(-1)
        z_e = u_f[ti] @ w_fk_f[cols].T
        h_e = np.square(np.minimum(np.maximum(z_e, 0.0), 250.0))
        nz = np.flatnonzero(h_e > 0.0)
        if nz.size > 0:
            y[ti] += h_e[nz] @ w_fv_f[:, cols[nz]].T

    # 3. External `.arkplug` side-expert outside Top-K competition (`0` router eviction harm!)
    if external_shared_arkplug is not None:
        p_down, p_up = external_shared_arkplug
        y = y + (u_f @ np.asarray(p_down, dtype=np.float32)) @ np.asarray(p_up, dtype=np.float32)

    mean_k = float(total_selected_experts) / max(float(u_f.shape[0]), 1.0)
    active_ffn_frac = (plan.n_shared + mean_k * plan.expert_dim) / float(plan.d_ffn)
    return y, {
        "mean_routed_experts": round(mean_k, 3),
        "active_ffn_fraction": round(active_ffn_frac, 4),
    }


@dataclass
class C2DomainUpcycleLayer:
    """
    Stage `C2`: Memory-Safe Domain Sparse Upcycling (`Shared = s*FFN`, `Expert_m = (1-s)*FFN + LoRA_m` with `B_m = 0 => Δy ≡ 0`),
    plus identity-initialized `Causal Depthwise Conv1D (k = 4)` (`[0, 0, 0, 1] => Δx ≡ 0` at Step 0).
    """

    shared_scale: float
    n_domains: int
    top_k: int
    conv_kernel: np.ndarray     # [4, C] initialized to [0, 0, 0, 1] per channel!
    w_router: np.ndarray        # [n_domains, C]
    b_router: np.ndarray        # [n_domains]
    lora_a: np.ndarray          # [n_domains, C, r]
    lora_b: np.ndarray          # [n_domains, r, C] initialized to 0.0 => exact step-0 identity!


def init_c2_domain_sparse_upcycle_np(
    d_model: int,
    *,
    n_domains: int = 5,
    top_k: int = 2,
    lora_rank: int = 32,
    shared_scale: float = 0.5,
    seed: int = 16602,
) -> C2DomainUpcycleLayer:
    """Initializes `C2` domain upcycled layer with provable `Δy ≡ 0.0` and `Δx_conv ≡ 0.0` at Step 0."""
    rng = np.random.default_rng(int(seed))
    conv_k = np.zeros((4, int(d_model)), dtype=np.float32)
    conv_k[3, :] = 1.0  # tap t-0 = 1.0, taps t-3, t-2, t-1 = 0.0 => bit-exact identity at Step 0!

    w_r = (rng.standard_normal((int(n_domains), int(d_model))).astype(np.float32)) * (0.02 / np.sqrt(float(d_model)))
    b_r = np.zeros((int(n_domains),), dtype=np.float32)
    la = (rng.standard_normal((int(n_domains), int(d_model), int(lora_rank))).astype(np.float32)) * (
        1.0 / np.sqrt(float(d_model))
    )
    lb = np.zeros((int(n_domains), int(lora_rank), int(d_model)), dtype=np.float32)  # zero => Δy ≡ 0!
    return C2DomainUpcycleLayer(
        shared_scale=float(shared_scale),
        n_domains=int(n_domains),
        top_k=int(top_k),
        conv_kernel=conv_k,
        w_router=w_r,
        b_router=b_r,
        lora_a=la,
        lora_b=lb,
    )


def apply_causal_conv1d_k4_np(
    x: np.ndarray,                              # [T, C]
    conv_kernel: np.ndarray,                    # [4, C]
    ring_state_3: Optional[np.ndarray] = None,  # [3, C] O(1) state!
) -> Tuple[np.ndarray, np.ndarray]:
    """Applies causal depthwise `Conv1D (k=4)` and returns `(y [T, C], next_ring_state [3, C])`."""
    x_f = np.asarray(x, dtype=np.float32)
    t_len, c_dim = x_f.shape
    prev3 = np.zeros((3, c_dim), dtype=np.float32) if ring_state_3 is None else np.asarray(ring_state_3, dtype=np.float32)
    padded = np.concatenate([prev3, x_f], axis=0)  # [T + 3, C]
    y = (
        padded[0:t_len] * conv_kernel[0][None, :]
        + padded[1 : t_len + 1] * conv_kernel[1][None, :]
        + padded[2 : t_len + 2] * conv_kernel[2][None, :]
        + padded[3 : t_len + 3] * conv_kernel[3][None, :]
    )
    next_ring = padded[t_len : t_len + 3].copy()
    return y, next_ring


def forward_c2_domain_upcycle_ffn_np(
    u: np.ndarray,
    w_fk: np.ndarray,
    w_fv: np.ndarray,
    c2: C2DomainUpcycleLayer,
    ring_state_3: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes `C2` Sparse Domain Upcycled FFN:
      `u_conv, next_ring = Conv1D_k4(u)`
      `y_base = ReLU(u_conv W_fk^T)^2 W_fv^T`
      `y = s * y_base + sum_{m in TopK} p_m * ((1 - s) * y_base + (u_conv @ A_m) @ B_m)`
    At Step 0 (`conv = [0,0,0,1]`, `B_m = 0`, `sum_{m in TopK} p_m = 1`), `y == y_dense` bit-for-bit (`Δy ≡ 0`)!
    """
    u_conv, next_ring = apply_causal_conv1d_k4_np(u, c2.conv_kernel, ring_state_3)
    z = u_conv @ np.asarray(w_fk, dtype=np.float32).T
    h = np.square(np.minimum(np.maximum(z, 0.0), 250.0))
    y_base = h @ np.asarray(w_fv, dtype=np.float32).T  # [T, C]

    logits = u_conv @ c2.w_router.T + c2.b_router[None, :]  # [T, M]
    k_eff = min(c2.top_k, c2.n_domains)
    top_m = np.argpartition(-logits, kth=k_eff - 1, axis=1)[:, :k_eff]

    y_out = np.zeros_like(y_base)
    s = float(c2.shared_scale)
    for ti in range(u_conv.shape[0]):
        idx_m = top_m[ti]
        lg_m = logits[ti, idx_m]
        lg_m = lg_m - np.max(lg_m)
        ez = np.exp(lg_m)
        probs = ez / np.sum(ez)  # sums strictly to 1.0!
        # `s * y_base + sum_m p_m * (1 - s) * y_base == y_base`!
        acc = y_base[ti].copy()
        for p_w, m_id in zip(probs, idx_m):
            delta_m = (u_conv[ti] @ c2.lora_a[m_id]) @ c2.lora_b[m_id]
            acc += float(p_w) * delta_m
        y_out[ti] = acc
    return y_out, next_ring


def zero_punishment_advantage_filter_np(rewards: np.ndarray, baseline: Optional[float] = None) -> np.ndarray:
    """
    Founder's Zero-Punishment Law (`A^- = 0`):
      `A_i^+ = max(0.0, R_i - b)` — zero negative gradient strikes on failed exploratory rollouts!
    """
    r = np.asarray(rewards, dtype=np.float32)
    b = float(np.mean(r)) if baseline is None else float(baseline)
    return np.maximum(0.0, r - b).astype(np.float32)


__all__ = [
    "G1nMoEClusterPlan",
    "C2DomainUpcycleLayer",
    "compute_arkon2_arkdb_state_bytes",
    "exact_c0_zero_router_ffn_np",
    "cluster_relu2_neurons_c1_np",
    "evaluate_c1_mass_coverage_np",
    "forward_c1_dropless_moe_ffn_np",
    "init_c2_domain_sparse_upcycle_np",
    "apply_causal_conv1d_k4_np",
    "forward_c2_domain_upcycle_ffn_np",
    "zero_punishment_advantage_filter_np",
]
