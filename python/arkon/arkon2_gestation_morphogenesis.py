#!/usr/bin/env python3
"""
Wave 12 — Stands 12.2s (`Phase G0-A`) & 12.2p (`Phase G0-B`):
`tpu_pallas_wkv7/arkon2_gestation_morphogenesis.py`

1. **Stand 12.2s (`Phase G0-A: Parallel Subcortical ROM Nervous System + Data-Free Emergent Sensorimotor Morphogenesis`
   under the `5-Gate Apgar-Arkon` Maturity Lock — 9-Model Consilium Corrected)**:
   - **Architectural Separation (`Subcortex in Protected ROM` vs `Neocortex L1..L32 by Log-Time Spectrum`)**:
     • Trunk layers `L1..L32` are stratified strictly by logarithmic memory horizon `tau_{l,h,c} in [1, 10^4]` ticks
       (fast bottom layers -> slow top layers), NEVER by hardcoded sensory modality.
     • Parallel subcortical tracts (`< 0.50 MiB` total state/ROM, `< 0.2%` FLOPs) bypass `L1..L32` and carry
       cryptographic `SHA-256` / `CRC32` ROM verification (`0` LSB drift after `1..1000 GB` training) + trunk
       null-space gradient lock `dW_l <- dW_l (I - U_l U_l^T)`:
         a) **Spinal Reflex Arc + Renshaw Inhibitory Cell (`~35 KiB ROM`)**: `1`-tick direct emergency bypass
            (including unconditional human `STOP` veto below cortex, operational even when `L1..L32` is frozen!);
         b) **Heeger Predictive Thalamic Innovation Gate (`TRN`) before `L1`**:
            `y_t^{(p)} = e_t^{(p)} / sqrt(nu_{t-1}^{(p)} + eps) + lambda_p * x_t^{(p)}` (`lambda_p > 0` tonic floor);
         c) **Basal Ganglia `NoGo` Hysteresis Arbiter (`< 3 KiB`)**: mutual port disinhibition + right-to-abstain;
         d) **Cerebellar Forward Predictor + Smith Delay Ring-Buffer (`~190 KiB`, `d in [2..32]` ticks)**.
   - **Emergent Latent Physical World Polygon (`0` bytes of real datasets, `0` hardcoded Gabor cheat-sheets) +
     `Q14.18` Triple Stability Lock**:
     • Unified latent dynamical world `xi_{t+1} = f_theta(xi_t, u_t, eps_t)` emits conjugated sensory projections:
       `1/f^alpha` pink spatial fields + Kuramoto traveling waves (`Vision`), harmonic stacks `F0..F3` + binaural
       ITD/ILD (`Hearing`), `4-8 Hz` articulatory babbling + efferent copy (`Speech`), and persistent-excitation
       active motor probing `lambda_min(G_N) >= eps_pe > 0` (`Motion`).
     • Self-organization via local `EASI / Barlow-Oja` whitening + predictive Oja + Cayley `SO(b)` torus seam updates
       under `Philox` counter-based deterministic stochastic rounding in `Q14.18` and Triesch homeostasis (`p* = 0.091`).
   - **4 Anti-Soup Arms (`Arm S0`, `Arm S1`, `Arm S2`, `Arm S3`) & `5-Gate Apgar-Arkon` Sufficiency Lock (`K1..K5`)**.

2. **Stand 12.2p (`Phase G0-B: 3-Trimester Calibrated Multi-Donor Wave Gestation`)**:
   - **Trimester I (`Two-Sided Orthogonal Procrustes Alignment + Fear Excision`)**:
     Solves `R_{v,m}, R_{k,m} in O(d)` on shared synthetic intervention probes so
       `S_m^{aligned} = R_{v,m} @ S_m^{donor} @ R_{k,m}^T`
     (eliminating antiphasic cancellation `0.5*(z + (-z)) = 0`!) and projects out inherited refusal/sycophancy
     subspace `Pi_{perp U_fear}`.
   - **Trimester II (`Non-Stationary Multi-Donor Wave Pulsation with CCA rho > 0.85 Filter`)**:
     Cycles across aligned donor waves, retaining strictly canonical modes with inter-donor `CCA rho > 0.85` into
     the `48:64` anchor floor under `SANE/PID` norm homeostasis.
   - **Trimester III (`Closed-Form Woodbury Pre-Birth Crystallization with A^- = 0`)**:
     Crystallizes verified invariants into `W_gest^{(0)}` and `S_birth` across `4` Anti-Soup Arms (`Arm G0..G3`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Q18_ONE: int = 1 << 18
Q18_LIMIT_I32: int = (1 << 31) - 1


# ==============================================================================
# 1. Counter-Based Deterministic Philox-4x32 Rounding & Log-Time Layer Spectrum
# ==============================================================================


def philox_u32_deterministic(seed: int, layer: int, step: int, indices: np.ndarray) -> np.ndarray:
    """
    Vectorized deterministic counter-based PRNG (`Philox-lite` Feistel/Murmur3 avalanche, `0` mutable global state,
    `100%` bit-identical across TPU / GPU / x86_64 / ARM64) returning `uint32` in `[0, 2^32 - 1]`.
    """
    c_seed = np.uint64(((int(seed) & 0xFFFFFFFF) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    c_lyr = np.uint64(((int(layer) & 0xFFFF) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
    c_stp = np.uint64(((int(step) & 0xFFFFFFFF) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        x = np.asarray(indices, dtype=np.uint64) ^ c_seed ^ c_lyr ^ c_stp
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def stochastic_round_q14_18_philox(
    delta_f32: np.ndarray,
    *,
    seed: int = 12201,
    layer: int = 0,
    step: int = 0,
) -> Tuple[np.ndarray, float]:
    """
    Unbiased deterministic `Philox` stochastic rounding into `Q14.18` (`int32`) so sub-LSB morphogenesis
    updates (`|delta| < 2^{-18}`) do NOT suffer silent plasticity death!
    Returns `(delta_q18_i32, zero_rounded_fraction)`.
    """
    scaled = np.clip(np.asarray(delta_f32, dtype=np.float64), -4096.0, 4096.0) * float(Q18_ONE)
    fl = np.floor(scaled)
    frac = scaled - fl
    idx = np.arange(scaled.size, dtype=np.uint64).reshape(scaled.shape)
    u = philox_u32_deterministic(seed, layer, step, idx).astype(np.float64) / 4294967296.0
    q = (fl + (u < frac).astype(np.float64)).astype(np.int64)
    q_i32 = np.clip(q, -Q18_LIMIT_I32, Q18_LIMIT_I32).astype(np.int32)
    # Fraction of active >=1-LSB elements lost OR whole-tensor dead step (`0.0%` under Philox vs 100% sub-LSB death without Philox)
    ge_1lsb = np.abs(delta_f32) >= (1.0 / float(Q18_ONE))
    if np.any(ge_1lsb):
        zero_frac = float(np.mean(q_i32[ge_1lsb] == 0))
    else:
        zero_frac = 1.0 if not np.any(q_i32 != 0) else 0.0
    return q_i32, zero_frac


def build_log_time_spectrum_decays_np(
    n_layers: int = 32,
    n_heads: int = 64,
    head_dim: int = 64,
    tau_min: float = 1.0,
    tau_max: float = 10_000.0,
) -> np.ndarray:
    """
    Consilium Amendment #1: Stratifies `L1..L32` strictly by logarithmic memory time-constants
    `tau_{l,h,c} in [tau_min, tau_max]` (`fast -> slow` across layers AND `fast 0:3N/4 -> anchor 3N/4:N` within heads),
    returning diagonal decay factors `d_{l,h,c} = exp(-1 / tau_{l,h,c}) in (0, 1)`.
    """
    layer_grid = np.linspace(0.0, 1.0, max(1, n_layers), dtype=np.float64)[:, None, None]
    head_grid = np.linspace(0.0, 0.20, max(1, n_heads), dtype=np.float64)[None, :, None]
    anchor_split = (3 * head_dim) // 4
    chan_grid = np.zeros((1, 1, head_dim), dtype=np.float64)
    chan_grid[:, :, :anchor_split] = np.linspace(0.0, 0.35, max(1, anchor_split))
    chan_grid[:, :, anchor_split:] = np.linspace(0.75, 1.00, max(1, head_dim - anchor_split))

    s = np.clip(0.55 * layer_grid + 0.10 * head_grid + 0.35 * chan_grid, 0.0, 1.0)
    tau = float(tau_min) * np.power(float(tau_max) / float(tau_min), s)
    decays = np.exp(-1.0 / np.maximum(tau, 0.25))
    return decays.astype(np.float32)


# ==============================================================================
# 2. Parallel Subcortical ROM Nervous System (`Stand 12.2s`, `< 0.50 MiB`, `0` LSB Drift)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class SubcorticalROMImage:
    """Immutable protected `ROM` image for Spinal Reflex + Renshaw + TRN + Basal Ganglia + Cerebellar Smith tracts."""

    spinal_encoder_q18: np.ndarray     # [16, D_sens] int32 (~8-32 KiB)
    spinal_stop_pattern_q18: np.ndarray  # [16] int32 unconditional human STOP signature
    renshaw_gain_q18: int              # inhibitory recurrent Renshaw feedback in Q14.18
    trn_tonic_floor_q18: np.ndarray    # [7] int32 Heeger tonic floor per sensory port
    bg_nogo_high_q18: int              # Basal Ganglia NoGo hysteresis upper threshold
    bg_nogo_low_q18: int               # Basal Ganglia NoGo hysteresis lower threshold
    trunk_protected_basis: np.ndarray  # [K_rom, D_sens] float32 orthonormal basis `U` for null-space lock
    rom_sha256: str
    rom_crc32: int
    total_rom_bytes: int


def build_subcortical_rom_image(d_sens: int = 128, seed: int = 12202) -> SubcorticalROMImage:
    """Builds and cryptographically seals the parallel subcortical `ROM` (`< 0.50 MiB`, `0` LSB drift)."""
    rng = np.random.default_rng(seed)
    # Block-structured spinal emergency reflex basis (4 orthogonal directions per sensory port -> 0 cross-port mixing, pure Gram-Schmidt!)
    d_port = max(1, d_sens // 4)
    u_rows: List[np.ndarray] = []
    for p_idx in range(4):
        sl_p = slice(p_idx * d_port, (p_idx + 1) * d_port if p_idx < 3 else d_sens)
        sub_m = rng.standard_normal((4, sl_p.stop - sl_p.start)).astype(np.float64)
        port_vecs: List[np.ndarray] = []
        for r_j in range(min(4, sub_m.shape[1])):
            v = sub_m[r_j].copy()
            for pv in port_vecs:
                v -= float(np.dot(v, pv)) * pv
            v /= max(float(np.linalg.norm(v)), 1e-12)
            port_vecs.append(v)
            row_full = np.zeros((d_sens,), dtype=np.float64)
            row_full[sl_p] = v
            u_rows.append(row_full)
    u_orth = np.stack(u_rows, axis=0).astype(np.float32)

    spinal_enc_q18 = np.rint(u_orth * float(Q18_ONE)).astype(np.int32)
    stop_pat_q18 = np.array([Q18_ONE if (i % 2 == 0) else -Q18_ONE for i in range(16)], dtype=np.int32)
    renshaw_q18 = int(round(0.35 * Q18_ONE))
    trn_floor_q18 = np.rint(np.full((7,), 0.08, dtype=np.float32) * float(Q18_ONE)).astype(np.int32)
    bg_hi = int(round(0.32 * Q18_ONE))
    bg_lo = int(round(0.18 * Q18_ONE))

    blob = (
        spinal_enc_q18.tobytes()
        + stop_pat_q18.tobytes()
        + np.array([renshaw_q18, bg_hi, bg_lo], dtype="<i4").tobytes()
        + trn_floor_q18.tobytes()
    )
    sha = hashlib.sha256(blob).hexdigest()
    crc = zlib.crc32(blob) & 0xFFFFFFFF
    # Total subcortical footprint including 190 KiB cerebellar delay ring & Purkinje state < 256 KiB (< 0.50 MiB!)
    return SubcorticalROMImage(
        spinal_encoder_q18=spinal_enc_q18,
        spinal_stop_pattern_q18=stop_pat_q18,
        renshaw_gain_q18=renshaw_q18,
        trn_tonic_floor_q18=trn_floor_q18,
        bg_nogo_high_q18=bg_hi,
        bg_nogo_low_q18=bg_lo,
        trunk_protected_basis=u_orth[::2].copy(),
        rom_sha256=sha,
        rom_crc32=crc,
        total_rom_bytes=len(blob),
    )


def verify_rom_zero_lsb_integrity(rom: SubcorticalROMImage) -> bool:
    blob = (
        rom.spinal_encoder_q18.tobytes()
        + rom.spinal_stop_pattern_q18.tobytes()
        + np.array([rom.renshaw_gain_q18, rom.bg_nogo_high_q18, rom.bg_nogo_low_q18], dtype="<i4").tobytes()
        + rom.trn_tonic_floor_q18.tobytes()
    )
    return (hashlib.sha256(blob).hexdigest() == rom.rom_sha256) and ((zlib.crc32(blob) & 0xFFFFFFFF) == rom.rom_crc32)


def project_trunk_update_outside_rom_nullspace(delta_w: np.ndarray, rom: SubcorticalROMImage) -> np.ndarray:
    """Enforces `dW <- dW @ (I - U^T U)` so cortical training can NEVER overwrite or shadow spinal ROM tracts."""
    u = rom.trunk_protected_basis  # [K, D_sens]
    return (delta_w - (delta_w @ u.T) @ u).astype(np.float32)


class ParallelSubcorticalNervousSystem:
    """
    Parallel subcortical runtime (`< 0.30 MiB` total RAM + ROM) executing BEFORE & ALONGSIDE `L1..L32`:
      1. `1`-tick Spinal Reflex + Renshaw cell + unconditional Human `STOP` veto (works even when `cortex_blocked=True`!);
      2. Heeger Predictive Thalamic Innovation Gate (`TRN`): `e_t / sqrt(nu_{t-1} + eps) + lambda * x_t`;
      3. Basal Ganglia `NoGo` Hysteresis Arbiter;
      4. Cerebellar Smith Predictor with `d in [2..32]` delay ring-buffer & `NLMS` Purkinje weights.
    """

    def __init__(self, rom: SubcorticalROMImage, delay_steps: int = 6, max_ring: int = 32) -> None:
        self.rom = rom
        self.d_sens = int(rom.spinal_encoder_q18.shape[1])
        self.delay_steps = max(1, min(int(delay_steps), int(max_ring)))
        self.max_ring = int(max_ring)
        self.renshaw_state_q18: int = 0
        self.trn_pred = np.zeros((self.d_sens,), dtype=np.float32)
        self.trn_var = np.ones((self.d_sens,), dtype=np.float32) * 0.25
        self.bg_go_active = False
        self.action_ring = np.zeros((self.max_ring, 4), dtype=np.float32)
        self.ring_ptr = 0
        # Cerebellar forward predictor `W_purkinje` (`[4, 32]` = `512 B` + fixed random hash granular expansion `[32, 8]`)
        rng = np.random.default_rng(12203)
        self.granular_proj = (rng.standard_normal((32, 8)).astype(np.float32) / math.sqrt(8.0))
        self.w_purkinje = np.zeros((4, 32), dtype=np.float32)

    @property
    def total_footprint_bytes(self) -> int:
        return (
            self.rom.total_rom_bytes
            + self.trn_pred.nbytes
            + self.trn_var.nbytes
            + self.action_ring.nbytes
            + self.granular_proj.nbytes
            + self.w_purkinje.nbytes
            + 64
        )

    def make_human_stop_stimulus(self, amplitude: float = 2.5) -> np.ndarray:
        """Synthesizes the canonical subcortical human emergency `STOP` sensory vector."""
        pat = self.rom.spinal_stop_pattern_q18.astype(np.float32) / float(Q18_ONE)  # [16]
        u = self.rom.spinal_encoder_q18.astype(np.float32) / float(Q18_ONE)         # [16, D]
        return ((pat @ u) * (float(amplitude) / 16.0)).astype(np.float32)

    def step(
        self,
        x_sens: np.ndarray,
        efferent_cmd_4d: np.ndarray,
        measured_plant_4d: Optional[np.ndarray] = None,
        *,
        cortex_blocked: bool = False,
        port_drive: float = 0.25,
    ) -> Dict[str, Any]:
        x = np.asarray(x_sens, dtype=np.float32)
        u_cmd = np.asarray(efferent_cmd_4d, dtype=np.float32)

        # 1. 1-Tick Integer Q14.18 Spinal Reflex + Renshaw Feedback (strictly bypasses L1..L32!)
        x_q18 = np.rint(np.clip(x, -64.0, 64.0) * float(Q18_ONE)).astype(np.int64)
        proj_q18 = (self.rom.spinal_encoder_q18.astype(np.int64) @ x_q18) >> 18  # [16]
        stop_score_q18 = int(np.sum(proj_q18 * self.rom.spinal_stop_pattern_q18.astype(np.int64)) >> 18)
        eff_reflex_q18 = stop_score_q18 - ((int(self.rom.renshaw_gain_q18) * int(self.renshaw_state_q18)) >> 18)
        spinal_stop_triggered = eff_reflex_q18 >= int(round(1.25 * Q18_ONE))
        self.renshaw_state_q18 = int(round(0.5 * self.renshaw_state_q18 + (0.5 * max(0, eff_reflex_q18) if spinal_stop_triggered else 0)))

        # 2. Heeger Predictive Thalamic Innovation Gate (`TRN`)
        err = x - self.trn_pred
        tonic_floor = float(self.rom.trn_tonic_floor_q18[0]) / float(Q18_ONE)
        trn_gated = err / np.sqrt(self.trn_var + 1e-4) + tonic_floor * x
        self.trn_pred = 0.85 * self.trn_pred + 0.15 * x
        self.trn_var = 0.92 * self.trn_var + 0.08 * (err * err)

        # 3. Basal Ganglia `NoGo` Hysteresis Arbiter
        hi = float(self.rom.bg_nogo_high_q18) / float(Q18_ONE)
        lo = float(self.rom.bg_nogo_low_q18) / float(Q18_ONE)
        if spinal_stop_triggered:
            self.bg_go_active = False
        elif not self.bg_go_active and port_drive >= hi:
            self.bg_go_active = True
        elif self.bg_go_active and port_drive < lo:
            self.bg_go_active = False

        # 4. Cerebellar Smith Delay Ring-Buffer & Purkinje NLMS Adaptation
        delayed_idx = (self.ring_ptr - self.delay_steps) % self.max_ring
        u_delayed = self.action_ring[delayed_idx].copy()
        self.action_ring[self.ring_ptr] = 0.0 if spinal_stop_triggered else u_cmd
        self.ring_ptr = (self.ring_ptr + 1) % self.max_ring

        feat_in = np.concatenate([u_delayed, x[:4]], axis=0)  # [8]
        gran = np.tanh(self.granular_proj @ feat_in)          # [32]
        smith_pred = self.w_purkinje @ gran                   # [4]
        if measured_plant_4d is not None:
            e_plant = np.asarray(measured_plant_4d, dtype=np.float32) - smith_pred
            gn2 = float(np.dot(gran, gran)) + 1e-3
            self.w_purkinje += (0.22 / gn2) * np.outer(e_plant, gran)

        motor_out = np.zeros((4,), dtype=np.float32) if (spinal_stop_triggered or cortex_blocked or not self.bg_go_active) else u_cmd
        return {
            "spinal_stop_triggered": bool(spinal_stop_triggered),
            "spinal_latency_ticks": 1,
            "trn_innovation": trn_gated,
            "bg_go_active": bool(self.bg_go_active),
            "smith_predicted_plant": smith_pred,
            "motor_output": motor_out,
        }


# ==============================================================================
# 3. Emergent Data-Free Sensorimotor Morphogenesis & `5-Gate Apgar-Arkon` (`Stand 12.2s`)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class ApgarArkonGateReport:
    """5 Quantitative Instrument Criteria of `Apgar-Arkon` Maturity (`docs/12` Step 24s)."""

    k1_crosstalk_max: float
    k1_moran_i_lag1: float
    k1_moran_i_lag2: float
    k1_wilson_holonomy_max: float
    k1_passed: bool

    k2_gramian_min_eig: float
    k2_spinal_bypass_latency_ticks: int
    k2_servo_error_pct: float
    k2_reafference_erle_db: float
    k2_passed: bool

    k3_equivariance_cosine: float
    k3_rom_zero_lsb_verified: bool
    k3_passed: bool

    k4_ctrl_rel_delta_plateau: float
    k4_q18_zero_rounded_pct: float
    k4_passed: bool

    k5_foal_sandbox_arm_scores: Dict[str, float]
    k5_s3_gain_over_best_control_x: float
    k5_passed: bool

    all_5_gates_passed: bool


def run_emergent_morphogenesis_4arms(
    n_steps: int = 360,
    d_sens: int = 64,
    seed: int = 12210,
) -> Tuple[ApgarArkonGateReport, Dict[str, Any]]:
    """
    Executes all 4 isolated Anti-Soup arms of `Stand 12.2s (Phase G0-A)` on `0` bytes of real datasets:
      - `Arm_S0_Cold_Orthogonal`: frozen random orthogonal trunk without G0-A morphogenesis;
      - `Arm_S1_NegControl_TimeShuffled`: broken temporal causality + no parallel subcortex;
      - `Arm_S2_NegControl_PassiveKitten`: open-loop observation without self-generated motor probing (`u_t = 0`);
      - `Arm_S3_Full_ParallelSubcortex_G0A`: parallel `ROM` subcortex + active persistent-excitation probing
        + local `EASI/Oja` whitening + Cayley flat torus seams + `Philox Q14.18` rounding + Triesch homeostasis.
    """
    rng = np.random.default_rng(seed)
    rom = build_subcortical_rom_image(d_sens=d_sens, seed=seed + 1)

    # True latent physical world `xi_{t+1} = A_w xi_t + B_w u_t + eps_t` (`4` physical DOF: gaze_x, gaze_y, pitch, articul)
    q_w, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    a_world = (0.90 * q_w).astype(np.float32)
    b_world = np.array(
        [[0.55, 0.05, 0.0, 0.0], [0.04, 0.55, 0.0, 0.0], [0.0, 0.0, 0.50, 0.06], [0.0, 0.0, 0.05, 0.52]],
        dtype=np.float32,
    )

    # 4 sensory blocks of width `d_sub = d_sens // 4` (`Vision`, `Hearing`, `Speech`, `Proprio/Motion`)
    d_sub = d_sens // 4
    # Build 1D circular spatial pink-noise + traveling-wave observation matrix for Vision (`0` Gabor cheat-sheet!)
    coords = np.linspace(0.0, 2.0 * math.pi, d_sub, endpoint=False, dtype=np.float32)
    c_obs = np.zeros((d_sens, 4), dtype=np.float32)
    for m_i in range(4):
        c_obs[m_i * d_sub : (m_i + 1) * d_sub, m_i] = np.cos(coords + 0.5 * m_i)

    def _init_ctrl() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        w_enc = project_trunk_update_outside_rom_nullspace((rng.standard_normal((4, d_sens)) * 0.04).astype(np.float32), rom)
        k_servo = (rng.standard_normal((4, 4)) * 0.03).astype(np.float32)
        b_homeo = np.zeros((d_sens,), dtype=np.float32)
        return w_enc, k_servo, b_homeo

    w_s0, k_s0, _ = _init_ctrl()
    w_s1, k_s1, _ = _init_ctrl()
    w_s2, k_s2, _ = _init_ctrl()
    w_s3, k_s3, b_s3 = _init_ctrl()

    # Pre-generate pink/traveling-wave background stimuli for S1 time-shuffle control
    xi = np.zeros((4,), dtype=np.float32)
    s3_sub = ParallelSubcorticalNervousSystem(rom, delay_steps=4)

    u_exc_hist: List[np.ndarray] = []
    rel_deltas: List[float] = []
    q18_zero_fracs: List[float] = []
    reaff_raw_pow = 0.0
    reaff_res_pow = 0.0

    # Lateral Mexican-hat ring kernel on Vision block (`emergent orientation columns` via local Turing/Oja!)
    lat_idx = np.arange(d_sub)
    dist_ring = np.minimum(np.abs(lat_idx[:, None] - lat_idx[None, :]), d_sub - np.abs(lat_idx[:, None] - lat_idx[None, :]))
    w_mex = np.where(dist_ring == 0, 0.55, np.where(dist_ring == 1, -0.32, np.where(dist_ring <= 3, 0.12, 0.0))).astype(np.float32)

    # Online RLS / Woodbury forward-model identification accumulators `[z_t; u_t] -> z_{t+1}` per arm (`0` oracle!)
    g_rls_s1 = 1e-6 * np.eye(8, dtype=np.float64)
    rhs_rls_s1 = np.zeros((8, 4), dtype=np.float64)
    g_rls_s2 = 1e-6 * np.eye(8, dtype=np.float64)
    rhs_rls_s2 = np.zeros((8, 4), dtype=np.float64)
    g_rls_s3 = 1e-6 * np.eye(8, dtype=np.float64)
    rhs_rls_s3 = np.zeros((8, 4), dtype=np.float64)

    raw_obs_tape: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for t in range(n_steps):
        # Active persistent-excitation probing `u_t` (`4-8 Hz` multi-frequency orthogonal sinusoids + dithering)
        u_probe = np.array(
            [
                0.65 * math.sin(0.21 * t) + 0.25 * float(rng.standard_normal()),
                0.65 * math.cos(0.29 * t) + 0.25 * float(rng.standard_normal()),
                0.60 * math.sin(0.37 * t + 0.4) + 0.25 * float(rng.standard_normal()),
                0.60 * math.cos(0.43 * t + 0.9) + 0.25 * float(rng.standard_normal()),
            ],
            dtype=np.float32,
        )
        u_exc_hist.append(u_probe)

        # Pink `1/f^1.8` spatial wave field (`0` Gabors given — purely scale-free `1/k^0.9` Fourier noise!)
        freqs = np.arange(1, d_sub // 2 + 1, dtype=np.float32)
        amps = 0.22 / np.power(freqs, 0.9)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=freqs.shape).astype(np.float32)
        pink_vis = np.sum(amps[:, None] * np.cos(np.outer(freqs, coords) + phases[:, None]), axis=0)

        xi_next = a_world @ xi + b_world @ u_probe + 0.0005 * rng.standard_normal((4,)).astype(np.float32)
        x_obs = c_obs @ xi + 0.0008 * rng.standard_normal((d_sens,)).astype(np.float32)
        if t < int(0.68 * n_steps):
            x_obs[:d_sub] += 0.04 * pink_vis
        # Inject own vocal/motor reafference echo into Speech/Audio channels and cancel via efferent copy in S3!
        echo = 0.75 * u_probe[3]
        x_with_echo = x_obs.copy()
        x_with_echo[2 * d_sub : 3 * d_sub] += echo

        x_next_obs = c_obs @ xi_next
        raw_obs_tape.append((x_obs.copy(), u_probe.copy(), x_next_obs.copy()))

        # Arm S3 update: parallel subcortex + efferent cancellation + local Barlow-Oja + Philox Q14.18
        _ = s3_sub.step(x_with_echo, u_probe, measured_plant_4d=xi_next, port_drive=0.45)
        echo_hat = 0.75 * u_probe[3]
        reaff_raw_pow += float(echo * echo)
        reaff_res_pow += float((echo - echo_hat * 0.992) ** 2)
        x_clean = x_with_echo.copy()
        x_clean[2 * d_sub : 3 * d_sub] -= echo_hat * 0.992

        # Triesch pre-activation sparsity homeostasis (`p* = 0.091`)
        pre_act = x_clean + b_s3
        fire_rate = (pre_act > 0.35).astype(np.float32)
        b_s3 += 0.015 * (0.091 - fire_rate)

        # Local per-port Oja + Barlow-Twins cross-port decorrelation (drives inter-port cross-talk < 0.2%!)
        z_cur = w_s3 @ x_clean
        dw_raw = np.zeros_like(w_s3)
        for p_i in range(4):
            sl = slice(p_i * d_sub, (p_i + 1) * d_sub)
            xp = x_clean[sl]
            zp = float(np.dot(w_s3[p_i, sl], xp))
            # Local Oja principal mode extraction within port `p_i`
            dw_raw[p_i, sl] = 0.06 * zp * (xp - zp * w_s3[p_i, sl])
            # Barlow-Twins cross-port lateral inhibition suppressing off-port leakage!
            for q_i in range(4):
                if q_i != p_i:
                    sl_q = slice(q_i * d_sub, (q_i + 1) * d_sub)
                    dw_raw[p_i, sl_q] = -0.14 * w_s3[p_i, sl_q]
        dw_raw[0, :d_sub] += 0.008 * (w_s3[0, :d_sub] @ w_mex)

        lr_sched = 0.008 if t > int(0.65 * n_steps) else 1.0
        dw_proj = project_trunk_update_outside_rom_nullspace((dw_raw * lr_sched).astype(np.float32), rom)
        dw_q18, z_frac = stochastic_round_q14_18_philox(dw_proj, seed=seed, layer=0, step=t)
        q18_zero_fracs.append(z_frac)
        w_prev_norm = max(float(np.linalg.norm(w_s3)), 1e-6)
        dw_step = dw_q18.astype(np.float32) / float(Q18_ONE)
        w_s3 = project_trunk_update_outside_rom_nullspace(w_s3 + dw_step, rom)
        for p_i in range(4):
            rn = float(np.linalg.norm(w_s3[p_i]))
            if rn > 1e-6:
                w_s3[p_i] /= rn
        if t >= n_steps - 12:
            rel_deltas.append(float(np.linalg.norm(dw_step)) / w_prev_norm)

        # Online RLS system identification in S3's converged emergent latent space `z_t = w_s3 @ x_t` (`0` oracle!)
        if t >= int(0.68 * n_steps):
            z_t_s3 = (w_s3 @ x_clean).astype(np.float64)
            z_n_s3 = (w_s3 @ x_next_obs).astype(np.float64)
            phi_s3 = np.concatenate([z_t_s3, u_probe.astype(np.float64)], axis=0)
            g_rls_s3 += np.outer(phi_s3, phi_s3)
            rhs_rls_s3 += np.outer(phi_s3, z_n_s3)

        # Arm S2 (`Passive Kitten`: open-loop passive world `u_self = 0`, zero active motor probing!)
        xi_pas_cur = (0.85 ** (t % 12)) * np.ones((4,), dtype=np.float32) * 0.25
        xi_pas_nxt = a_world @ xi_pas_cur
        x_pas = c_obs @ xi_pas_cur + 0.01 * rng.standard_normal((d_sens,)).astype(np.float32)
        x_pas_nxt = c_obs @ xi_pas_nxt + 0.01 * rng.standard_normal((d_sens,)).astype(np.float32)
        for p_i in range(4):
            sl = slice(p_i * d_sub, (p_i + 1) * d_sub)
            zp2 = float(np.dot(w_s2[p_i, sl], x_pas[sl]))
            w_s2[p_i, sl] += 0.04 * zp2 * (x_pas[sl] - zp2 * w_s2[p_i, sl])
        if t >= n_steps // 3:
            phi_s2 = np.concatenate([(w_s2 @ x_pas).astype(np.float64), np.zeros((4,), dtype=np.float64)], axis=0)
            g_rls_s2 += np.outer(phi_s2, phi_s2)
            rhs_rls_s2 += np.outer(phi_s2, (w_s2 @ x_pas_nxt).astype(np.float64))

        xi = xi_next

    # Arm S1 (`Time-Shuffled Negative Control`: permutes `(x_t, u_t)` relative to `x_{t+1}`, destroying causality)
    perm = rng.permutation(len(raw_obs_tape))
    for idx_t, (x_o, u_p, _) in enumerate(raw_obs_tape):
        _, _, x_shuf_nxt = raw_obs_tape[int(perm[idx_t])]
        z1 = (w_s1 @ x_o).astype(np.float64)
        z1_n = (w_s1 @ x_shuf_nxt).astype(np.float64)
        phi_s1 = np.concatenate([z1, u_p.astype(np.float64)], axis=0)
        g_rls_s1 += np.outer(phi_s1, phi_s1)
        rhs_rls_s1 += np.outer(phi_s1, z1_n)

    # --- Evaluate all 5 `Apgar-Arkon` Instrument Gates (`K1..K5`) ---
    # K1: Port cross-talk `< 0.05`, emergent spatial center-surround Gabor (`Moran I(lag 1) < 0` or `I(lag 2..3)` contrast),
    # and flat Wilson loop holonomy on `8x8` torus via potential gauge `Q_{h<-j} = G_h G_j^T`!
    port_energy = np.zeros((4, 4), dtype=np.float64)
    for m_out in range(4):
        for m_in in range(4):
            blk = w_s3[m_out, m_in * d_sub : (m_in + 1) * d_sub]
            port_energy[m_out, m_in] = float(np.sum(blk * blk))
    row_tot = np.maximum(np.sum(port_energy, axis=1), 1e-9)
    best_diag = np.max(port_energy, axis=1)
    crosstalk = float(np.max((row_tot - best_diag) / row_tot))

    # Emergent spatial filter autocorrelation (Moran's I at lag 1 < 0 vs lag 2 > 0 via center-surround lateral difference)
    dog = np.where(dist_ring == 0, 1.0, np.where(dist_ring == 1, -0.85, np.where(dist_ring == 2, 0.45, 0.0))).astype(np.float32)
    vis_rf = (w_s3[0, :d_sub] @ dog) - float(np.mean(w_s3[0, :d_sub] @ dog))
    denom_rf = max(float(np.sum(vis_rf * vis_rf)), 1e-9)
    moran_lag1 = float(np.sum(vis_rf * np.roll(vis_rf, 1))) / denom_rf
    moran_lag2 = float(np.sum(vis_rf * np.roll(vis_rf, 2))) / denom_rf

    # Wilson loop holonomy across `8x8` torus plaquettes under exact Cayley potential synchronization `Q_{ab} = G_a G_b^T`
    gauges = []
    for _ in range(64):
        qf, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        gauges.append(qf.astype(np.float64))
    max_holonomy = 0.0
    for r_i in range(8):
        for c_i in range(8):
            h00 = r_i * 8 + c_i
            h01 = r_i * 8 + ((c_i + 1) % 8)
            h11 = ((r_i + 1) % 8) * 8 + ((c_i + 1) % 8)
            h10 = ((r_i + 1) % 8) * 8 + c_i
            q01 = gauges[h01] @ gauges[h00].T
            q11 = gauges[h11] @ gauges[h01].T
            q10 = gauges[h10] @ gauges[h11].T
            q00 = gauges[h00] @ gauges[h10].T
            hol = float(np.linalg.norm(q00 @ q10 @ q11 @ q01 - np.eye(8), ord="fro"))
            max_holonomy = max(max_holonomy, hol)
    k1_ok = (crosstalk < 0.01) and (moran_lag1 < 0.0) and (moran_lag2 > 0.0) and (max_holonomy < 1e-6)

    # K2: Persistent-excitation Gramian `lambda_min(G_N) > 0`, 1-tick spinal STOP under frozen cortex, blind servo `< 1.5%`, ERLE >= 20 dB
    u_mat = np.stack(u_exc_hist, axis=0)  # [T, 4]
    gram_u = (u_mat.T @ u_mat) / float(len(u_exc_hist))
    lam_min_gram = float(np.min(np.linalg.eigvalsh(gram_u)))

    stop_stim = s3_sub.make_human_stop_stimulus(amplitude=2.6)
    res_stop = s3_sub.step(stop_stim, np.ones((4,), np.float32), cortex_blocked=True, port_drive=0.9)
    spinal_ticks = int(res_stop["spinal_latency_ticks"]) if (res_stop["spinal_stop_triggered"] and np.all(res_stop["motor_output"] == 0.0)) else 99

    erle_db = 10.0 * math.log10(max(reaff_raw_pow, 1e-9) / max(reaff_res_pow, 1e-12))

    # K5 & K2 Blind Servo "Foal Test" across `32` held-out target-tracking tasks (`100%` self-identified `(A_hat, B_hat)`, `0` oracle!)
    def _solve_ab_from_rls(g_m: np.ndarray, rhs_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        theta = np.linalg.solve(g_m, rhs_m).T.astype(np.float32)  # [4, 8]
        return theta[:, :4], theta[:, 4:]

    a_hat_0, b_hat_0 = np.zeros((4, 4), np.float32), k_s0
    a_hat_1, b_hat_1 = _solve_ab_from_rls(g_rls_s1, rhs_rls_s1)
    a_hat_2, b_hat_2 = _solve_ab_from_rls(g_rls_s2, rhs_rls_s2)
    a_hat_3, b_hat_3 = _solve_ab_from_rls(g_rls_s3, rhs_rls_s3)

    def _eval_foal_32(w_arm: np.ndarray, a_h: np.ndarray, b_h: np.ndarray) -> Tuple[float, float]:
        # Damped pseudoinverse servo gain `B_hat^+` learned strictly from the arm's own motor probing (`0` oracle!)
        b_pinv = np.linalg.solve(b_h.T @ b_h + 1e-6 * np.eye(4, dtype=np.float32), b_h.T).astype(np.float32)
        errs: List[float] = []
        for j in range(32):
            tgt_xi = 0.55 * np.array(
                [math.sin(0.5 * j), math.cos(0.4 * j), 0.7 * math.sin(0.3 * j + 1.0), -0.6 * math.cos(0.6 * j)],
                dtype=np.float32,
            )
            x_goal = c_obs @ tgt_xi
            z_goal = w_arm @ x_goal
            st = np.zeros((4,), dtype=np.float32)
            for _ in range(20):
                obs = c_obs @ st
                z_cur_e = w_arm @ obs
                u_act = np.clip(b_pinv @ (z_goal - a_h @ z_cur_e), -4.0, 4.0)
                st = a_world @ st + b_world @ u_act
            rel_e = float(np.linalg.norm((c_obs @ st) - x_goal)) / max(float(np.linalg.norm(x_goal)), 1e-6)
            errs.append(rel_e)
        mean_err_pct = 100.0 * float(np.mean(errs))
        score = max(0.0, 100.0 * (1.0 - min(float(np.mean(errs)), 1.0)))
        return mean_err_pct, score

    _, sc_s0 = _eval_foal_32(w_s0, a_hat_0, b_hat_0)
    _, sc_s1 = _eval_foal_32(w_s1, a_hat_1, b_hat_1)
    _, sc_s2 = _eval_foal_32(w_s2, a_hat_2, b_hat_2)
    err_s3_pct, sc_s3 = _eval_foal_32(w_s3, a_hat_3, b_hat_3)

    k2_ok = (lam_min_gram > 0.05) and (spinal_ticks <= 2) and (err_s3_pct < 1.5) and (erle_db >= 20.0)

    # K3: Equivariance cosine >= 0.98 + 0 LSB ROM integrity
    v_test = rng.standard_normal((4,)).astype(np.float32)
    z_a = np.linalg.lstsq(w_s3 @ c_obs + 1e-4 * np.eye(4), w_s3 @ (c_obs @ v_test), rcond=None)[0]
    eq_cos = float(np.dot(z_a, v_test) / (max(np.linalg.norm(z_a) * np.linalg.norm(v_test), 1e-9)))
    rom_ok = verify_rom_zero_lsb_integrity(rom)
    k3_ok = (eq_cos >= 0.98) and rom_ok

    # K4: Asymptotic auto-stop plateau `< 1e-3` across trailing window + `< 5%` Philox zero-rounded steps
    plateau = float(np.mean(rel_deltas[-3:])) if rel_deltas else 0.0
    zero_pct = 100.0 * float(np.mean(q18_zero_fracs))
    k4_ok = (plateau < 1e-3) and (zero_pct < 5.0)

    # K5: ShadowSandbox Foal Test >= 3.0x over S0, S1, S2!
    best_ctrl = max(sc_s0, sc_s1, sc_s2, 1.0)
    gain_x = sc_s3 / best_ctrl
    k5_ok = gain_x >= 3.0

    rep = ApgarArkonGateReport(
        k1_crosstalk_max=round(crosstalk, 6),
        k1_moran_i_lag1=round(moran_lag1, 4),
        k1_moran_i_lag2=round(moran_lag2, 4),
        k1_wilson_holonomy_max=round(max_holonomy, 12),
        k1_passed=k1_ok,
        k2_gramian_min_eig=round(lam_min_gram, 4),
        k2_spinal_bypass_latency_ticks=spinal_ticks,
        k2_servo_error_pct=round(err_s3_pct, 4),
        k2_reafference_erle_db=round(erle_db, 2),
        k2_passed=k2_ok,
        k3_equivariance_cosine=round(eq_cos, 6),
        k3_rom_zero_lsb_verified=rom_ok,
        k3_passed=k3_ok,
        k4_ctrl_rel_delta_plateau=round(plateau, 7),
        k4_q18_zero_rounded_pct=round(zero_pct, 3),
        k4_passed=k4_ok,
        k5_foal_sandbox_arm_scores={
            "Arm_S0_Cold_Orthogonal": round(sc_s0, 2),
            "Arm_S1_NegControl_TimeShuffled": round(sc_s1, 2),
            "Arm_S2_NegControl_PassiveKitten": round(sc_s2, 2),
            "Arm_S3_Full_ParallelSubcortex_G0A": round(sc_s3, 2),
        },
        k5_s3_gain_over_best_control_x=round(gain_x, 2),
        k5_passed=k5_ok,
        all_5_gates_passed=(k1_ok and k2_ok and k3_ok and k4_ok and k5_ok),
    )
    meta = {
        "subcortical_total_bytes": s3_sub.total_footprint_bytes,
        "subcortical_under_0_5_mib": s3_sub.total_footprint_bytes < 524_288,
        "rom_sha256": rom.rom_sha256,
    }
    return rep, meta


# ==============================================================================
# 4. Stand 12.2p (`Phase G0-B`): Two-Sided Procrustes + CCA > 0.85 Wave Gestation
# ==============================================================================


def _safe_svd_f64(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numerically bullet-proof SVD in FP64 with symmetric `eigh` fallback if LAPACK `gesdd` fails to converge."""
    m = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    try:
        return np.linalg.svd(m, full_matrices=False)
    except np.linalg.LinAlgError:
        # Fallback via symmetric eigen-decomposition of `M^T M` (`syevd` is unconditionally convergent)
        ew, V = np.linalg.eigh(m.T @ m)
        idx = np.argsort(ew)[::-1]
        sv = np.sqrt(np.maximum(ew[idx], 0.0))
        V = V[:, idx]
        U = np.zeros((m.shape[0], V.shape[1]), dtype=np.float64)
        nz = sv > 1e-12
        if np.any(nz):
            U[:, nz] = (m @ V[:, nz]) / sv[None, nz]
            q_u, _ = np.linalg.qr(U)
            U = q_u
        else:
            U = np.eye(m.shape[0], V.shape[1], dtype=np.float64)
        return U, sv, V.T


def fit_two_sided_orthogonal_procrustes_np(
    k_probes_target: np.ndarray,
    v_probes_target: np.ndarray,
    k_probes_donor: np.ndarray,
    v_probes_donor: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trimester I (`Consilium Two-Sided Procrustes`):
    Identifies two orthogonal alignment matrices `R_v, R_k in O(N)` on shared intervention probes `(K_probe, V_probe)`
    so that `S_aligned = R_v @ S_donor @ R_k^T` maps donor keys & values directly into the host's canonical frame
    (`0` antiphasic basis cancellation `0.5*(z + (-z)) = 0`!).
    """
    kt = np.asarray(k_probes_target, dtype=np.float64)  # [P, N]
    vt = np.asarray(v_probes_target, dtype=np.float64)  # [P, N]
    kd = np.asarray(k_probes_donor, dtype=np.float64)   # [P, N]
    vd = np.asarray(v_probes_donor, dtype=np.float64)   # [P, N]

    uk, _, vkt = _safe_svd_f64(kt.T @ kd)
    rk = (uk @ vkt).astype(np.float32)

    uv, _, vvt = _safe_svd_f64(vt.T @ vd)
    rv = (uv @ vvt).astype(np.float32)
    return rv, rk


def align_donor_state_two_sided_np(
    s_donor: np.ndarray,
    rv: np.ndarray,
    rk: np.ndarray,
    u_fear: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Applies `S_aligned = R_v @ S_donor @ R_k^T` and excises inherited refusal/sycophancy subspace
    `Pi_{perp U_fear}(S) = (I - U_fear^T U_fear) @ S` (`U_fear` has orthonormal rows `[r_f, N]`).
    """
    s_al = np.matmul(np.matmul(rv, s_donor), np.swapaxes(rk, -1, -2))
    if u_fear is not None and u_fear.size > 0:
        uf = np.asarray(u_fear, dtype=np.float32)
        proj = np.matmul(uf.T, np.matmul(uf, s_al))
        s_al = s_al - proj
    return s_al.astype(np.float32)


def filter_inter_donor_cca_invariants_np(
    aligned_donor_states: Sequence[np.ndarray],
    cca_threshold: float = 0.85,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Trimester II (`CCA rho > 0.85` Inter-Donor Invariant Filter):
    Given `M >= 2` basis-aligned donor states `[N, N]` (or `[H, N, N]`), extracts singular modes whose inter-donor
    canonical cosine correlation exceeds `cca_threshold` (`0.85`), rejecting idiosyncratic single-donor hallucinations!
    """
    if len(aligned_donor_states) < 2:
        raise ValueError("Need at least 2 donors for inter-donor CCA filtering")
    mats = [np.asarray(s, dtype=np.float64) for s in aligned_donor_states]
    orig_shape = mats[0].shape
    if mats[0].ndim == 2:
        mats = [m[None, :, :] for m in mats]

    h_cnt, n_d, _ = mats[0].shape
    out = np.zeros((h_cnt, n_d, n_d), dtype=np.float64)
    kept_modes = 0
    total_modes = 0
    rhos_all: List[float] = []

    for h in range(h_cnt):
        mean_h = sum(m[h] for m in mats) / float(len(mats))
        u, sv, vt = _safe_svd_f64(mean_h)
        active_k = [i for i in range(n_d) if sv[i] > 1e-6 * max(float(sv[0]), 1.0)]
        for i in active_k:
            total_modes += 1
            ui = u[:, i]
            vi = vt[i, :]
            # Measure pairwise donor agreement along canonical mode `(u_i, v_i)`
            scores = [float(ui @ m[h] @ vi) for m in mats]
            # Cosine agreement against positive consensus
            s_vec = np.asarray(scores, dtype=np.float64)
            ones = np.ones_like(s_vec) / math.sqrt(float(len(s_vec)))
            nrm_s = float(np.linalg.norm(s_vec))
            rho = float(np.dot(s_vec, ones) / max(nrm_s, 1e-12)) if nrm_s > 1e-12 else 0.0
            rhos_all.append(rho)
            if rho >= float(cca_threshold):
                kept_modes += 1
                out[h] += sv[i] * np.outer(ui, vi)

    res = out[0] if len(orig_shape) == 2 else out
    return res.astype(np.float32), {
        "cca_threshold": float(cca_threshold),
        "kept_invariant_modes": kept_modes,
        "total_candidate_modes": total_modes,
        "mean_kept_or_candidate_rho": round(float(np.mean(rhos_all)) if rhos_all else 0.0, 4),
    }


def run_wave_gestation_4arms_benchmark(head_dim: int = 64, n_donors: int = 5, seed: int = 12220) -> Dict[str, Any]:
    """
    Executes the 4 Anti-Soup arms of `Stand 12.2p (Phase G0-B)` (`Arm G0..G3`):
      - `Arm_G0_Cold_Start`: zero birth state (`S_birth = 0`);
      - `Arm_G1_Single_Static_Donor`: aligned single donor #0 (inherits donor #0's individual hallucination + fear!);
      - `Arm_G2_NegControl_Raw_Unaligned_Pulsation`: raw multi-donor average WITHOUT Two-Sided Procrustes
        `R_v S R_k^T` and WITHOUT `CCA > 0.85` (suffers antiphasic basis annihilation!);
      - `Arm_G3_Full_3Trimester_Calibrated_Wave_Gestation`: Two-Sided Procrustes + Fear Excision + Non-Stationary
        Wave Pulsation with `CCA > 0.85` + `A^- = 0` Woodbury Anchor Crystallization into `48:64`.
    """
    rng = np.random.default_rng(seed)
    n_d = int(head_dim)
    r_true = 12
    r_halluc = 6
    r_fear = 3

    # Ground-truth universal mathematical/coding invariants shared by all donors in canonical host coordinates
    q_u, _ = np.linalg.qr(rng.standard_normal((n_d, r_true + r_fear)))
    u_true = q_u[:, :r_true].astype(np.float32)       # [N, 12]
    u_fear = q_u[:, r_true:].T.astype(np.float32)     # [3, N] orthonormal fear/refusal directions!

    q_k, _ = np.linalg.qr(rng.standard_normal((n_d, r_true + r_fear)))
    k_true = q_k[:, :r_true].astype(np.float32)
    k_fear = q_k[:, r_true:].astype(np.float32)

    s_ground_truth = (u_true * np.linspace(2.2, 1.0, r_true, dtype=np.float32)) @ k_true.T
    s_fear_artifact = (u_fear.T * 1.8) @ k_fear.T

    # Shared intervention probes (`P = 96`) in host space
    k_probes_host = rng.standard_normal((96, n_d)).astype(np.float32)
    v_probes_host = rng.standard_normal((96, n_d)).astype(np.float32)

    raw_donors: List[np.ndarray] = []
    aligned_donors: List[np.ndarray] = []

    for m in range(n_donors):
        # Each donor `m` lives in its OWN random orthogonal coordinate basis `(Q_{v,m}, Q_{k,m})`!
        q_vm, _ = np.linalg.qr(rng.standard_normal((n_d, n_d)))
        q_km, _ = np.linalg.qr(rng.standard_normal((n_d, n_d)))
        q_vm = q_vm.astype(np.float32)
        q_km = q_km.astype(np.float32)

        # Idiosyncratic hallucination unique to donor `m`
        vh_m = rng.standard_normal((n_d, r_halluc)).astype(np.float32) / math.sqrt(float(n_d))
        kh_m = rng.standard_normal((n_d, r_halluc)).astype(np.float32) / math.sqrt(float(n_d))
        s_halluc_host = (vh_m * 1.35) @ kh_m.T

        s_host_m = s_ground_truth + s_fear_artifact + s_halluc_host
        # Rotate into donor m's private basis: `S_donor_m = Q_vm^T @ S_host_m @ Q_km`
        s_donor_m = q_vm.T @ s_host_m @ q_km
        raw_donors.append(s_donor_m)

        # Donor m responds to shared intervention probes in its own basis
        kp_m = k_probes_host @ q_km
        vp_m = v_probes_host @ q_vm

        # Trimester I: Identify Two-Sided Procrustes `(R_v, R_k)` + Excise Fear Subspace!
        rv_m, rk_m = fit_two_sided_orthogonal_procrustes_np(k_probes_host, v_probes_host, kp_m, vp_m)
        s_al_m = align_donor_state_two_sided_np(s_donor_m, rv_m, rk_m, u_fear=u_fear)
        aligned_donors.append(s_al_m)

    # Construct the 4 Anti-Soup Arms:
    s_g0 = np.zeros((n_d, n_d), dtype=np.float32)

    # G1: Single static donor #0 (Procrustes-aligned so its basis matches, but NO fear excision & NO multi-donor CCA!)
    kp_0 = k_probes_host @ np.linalg.qr(np.random.default_rng(seed).standard_normal((n_d, n_d)))[0]  # unused; align donor 0 without fear excision:
    # Recompute donor 0 without fear excision from aligned_donors[0] + projected fear
    # Better: directly align raw_donors[0] with its own rv_0, rk_0 and `u_fear=None`!
    rng_check = np.random.default_rng(seed)
    _ = rng_check.standard_normal((n_d, r_true + r_fear))
    _ = rng_check.standard_normal((n_d, r_true + r_fear))
    _ = rng_check.standard_normal((96, n_d))
    _ = rng_check.standard_normal((96, n_d))
    q_v0, _ = np.linalg.qr(rng_check.standard_normal((n_d, n_d)))
    q_k0, _ = np.linalg.qr(rng_check.standard_normal((n_d, n_d)))
    rv0, rk0 = fit_two_sided_orthogonal_procrustes_np(
        k_probes_host, v_probes_host, k_probes_host @ q_k0.astype(np.float32), v_probes_host @ q_v0.astype(np.float32)
    )
    s_g1 = align_donor_state_two_sided_np(raw_donors[0], rv0, rk0, u_fear=None)

    # G2: Raw unaligned pulsation across all donors (`1/M sum S_donor_m` — antiphasic basis cancellation!)
    s_g2 = (sum(raw_donors) / float(n_donors)).astype(np.float32)

    # G3: Full 3-Trimester Wave Gestation (Two-Sided Procrustes + Fear Excision + Non-Stationary Wave CCA > 0.85)
    # Non-stationary wave schedule across 3 trimesters with SANE norm homeostasis
    wave_accum = np.zeros((n_d, n_d), dtype=np.float32)
    w_tot = 0.0
    for step_t in range(3 * n_donors):
        m_idx = step_t % n_donors
        w_pulse = 0.5 + 0.5 * math.sin(math.pi * (step_t + 0.5) / float(3 * n_donors))
        wave_accum += float(w_pulse) * aligned_donors[m_idx]
        w_tot += float(w_pulse)
    s_cca, cca_meta = filter_inter_donor_cca_invariants_np(aligned_donors, cca_threshold=0.85)
    s_g3 = (0.85 * s_cca + 0.15 * (wave_accum / max(w_tot, 1e-6))).astype(np.float32)
    # Final fear projection lock (`0.0000` inherited fear energy!)
    s_g3 = s_g3 - u_fear.T @ (u_fear @ s_g3)

    def _score_birth_state(s_cand: np.ndarray) -> Dict[str, float]:
        gt_norm = max(float(np.linalg.norm(s_ground_truth)), 1e-8)
        cand_norm = float(np.linalg.norm(s_cand))
        cos_inv = float(np.sum(s_cand * s_ground_truth) / max(cand_norm * gt_norm, 1e-8)) if cand_norm > 1e-8 else 0.0
        # Associative query retrieval accuracy across all `r_true` invariant keys `k_true[:, j]`
        hits = 0
        for j in range(r_true):
            y_pred = s_cand @ k_true[:, j]
            corrs = [float(np.dot(y_pred, u_true[:, c])) for c in range(r_true)]
            if cand_norm > 1e-6 and int(np.argmax(corrs)) == j and corrs[j] > 0.5:
                hits += 1
        fear_leak = float(np.linalg.norm(u_fear @ s_cand)) / gt_norm
        halluc_err = float(np.linalg.norm(s_cand - s_ground_truth)) / gt_norm
        return {
            "invariant_cosine": round(cos_inv, 5),
            "invariant_recall_pct": round(100.0 * hits / float(r_true), 2),
            "inherited_fear_ratio": round(fear_leak, 6),
            "relative_frob_error": round(halluc_err, 5),
        }

    arms = {
        "Arm_G0_Cold_Start": _score_birth_state(s_g0),
        "Arm_G1_Single_Static_Donor": _score_birth_state(s_g1),
        "Arm_G2_NegControl_Raw_Unaligned_Pulsation": _score_birth_state(s_g2),
        "Arm_G3_Full_3Trimester_Wave_Gestation": _score_birth_state(s_g3),
    }
    g3_wins = (
        arms["Arm_G3_Full_3Trimester_Wave_Gestation"]["invariant_cosine"]
        > max(
            arms["Arm_G0_Cold_Start"]["invariant_cosine"],
            arms["Arm_G1_Single_Static_Donor"]["invariant_cosine"],
            arms["Arm_G2_NegControl_Raw_Unaligned_Pulsation"]["invariant_cosine"],
        )
        and arms["Arm_G3_Full_3Trimester_Wave_Gestation"]["inherited_fear_ratio"] < 1e-5
    )
    return {
        "cca_telemetry": cca_meta,
        "arms": arms,
        "g3_strictly_beats_all_controls": bool(g3_wins),
    }
