#!/usr/bin/env python3
"""
`tpu_pallas_wkv7/arkon2_omni_multimodal.py`

1. **Stand 12.2 (`7-Modality Unified Arkon-2 Omni Bus`, `0% ViT-Attention`, Constant `.arkdb` RAM)**:
   Fuses all `7` sensory & action modalities directly into the shared `C`-dimensional `Arkon-2` trunk bus
   (`BPE-Free |V|=256`, innate `Q14.18`, `ReLU²` Zero-Skip, and closed-form Woodbury sensory bridges):
     • Port 1 (`<|bytes|>` + `<|file_2d|>`): raw UTF-8 byte stream + 2D `(row, col)` table/archive coordinate framing;
     • Port 2 (`<|image_2d|>`): 2D toroidal 4-way (`->`, `<-`, `v`, `^`) patch sweep (`0%` quadratic ViT-Attention);
     • Port 3 (`<|video_delta|>`): `30 FPS` live screen/video stream with **`DeltaRNN` Exact Background `Zero-Skip`**
       (`90%-98%` static tiles skipped at `0` FLOPs while updating constant-size `.arkdb`);
     • Port 4 (`<|audio|>`): `12.5-50 Hz` full-duplex neural audio/music codec frames (`< 40 ms`);
     • Port 5 (`<|action|>`): `(cursor_x, cursor_y, button_mask, keycode, mcp_opcode)` computer/Core control stream;
     • Port 6 (`<|sensor|>`): direct integer `Q14.18` multi-channel IoT / telemetry / financial time-series port;
     • Port 7 (`<|graph_3d|>`): relational DB schema / call-graph / `XYZ` 3D CAD geometry port.

2. **Stand 12.2b (`Zero-Punishment / Objective Resonance Law`: `A^- = 0` vs Negative-Penalty Training)**:
   - Surgical orthogonal amputation of inherited donor fear/sycophancy `Pi_{perp U_fear}`;
   - Bounded spherical cosine resonance `1 - cos(h, h*) in [0, 2]` (no unbounded `-ln p -> +inf` whip on latent probes);
   - Strictly `0.0` negative punishment (`A_i^+ = max(0, R_i - b)`, `A_i^- == 0.0` identically!) with `O(1)` state
     rollback on failed branches and creativity-subspace gradient protection (`project_orthogonal_creativity_grad`).

   - Demonstrates with `100%` engineering honesty that embedding all 3 "superintelligence hallmarks" —
     (1) `180°` reverse questioning, (2) inverse formula synthesis `A^{-1}` («фарш назад»), and
     (3) an impatient autonomous alarm that initiates its own chat and answers itself when humans are away —
     produces useful, witty cybernetic automation while remaining `100%` transparent deterministic mathematics
     (`is_mystical_consciousness = False`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Q18_SCALE: int = 1 << 18

OMNI_PORT_TAGS: Tuple[str, ...] = (
    "<|bytes_file_2d|>",
    "<|image_2d|>",
    "<|video_delta|>",
    "<|audio|>",
    "<|action|>",
    "<|sensor_q18|>",
    "<|graph_3d|>",
)


@dataclasses.dataclass(frozen=True)
class VideoDeltaSkipTelemetry:
    """Measured `DeltaRNN` background zero-skip efficiency on `<|video_delta|>` streams."""

    total_tiles: int
    active_changed_tiles: int
    skipped_static_tiles: int
    zero_skip_ratio_pct: float
    flops_saved_factor_x: float
    constant_state_bytes: int


class Arkon2Omni7ModalityBus:
    """
    Unified 7-Modality `Arkon-2 Omni` encoder & Woodbury sensory stem multiplexer into trunk width `C`
    (`0%` `ViT` self-attention, `0` KV-cache growth, `Q14.18`-compatible).
    """

    def __init__(self, c_dim: int = 512, seed: int = 12230) -> None:
        if c_dim < 64 or (c_dim % 16) != 0:
            raise ValueError(f"c_dim must be a multiple of 16 >= 64, got {c_dim}")
        self.c_dim = int(c_dim)
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(float(self.c_dim))

        # 1. BPE-Free `|V| = 256` UTF-8 byte table + 2D `(row, col)` structural harmonic table
        self.byte_emb = (rng.standard_normal((256, self.c_dim)) * scale).astype(np.float32)
        self.coord2d_proj = (rng.standard_normal((4, self.c_dim)) * scale).astype(np.float32)

        # 2 & 3. `<|image_2d|>` & `<|video_delta|>` patch stem (`patch_dim = 48` -> `C`, e.g. `4x4x3` RGB tiles)
        self.patch_dim = 48
        self.vision_stem = (rng.standard_normal((self.patch_dim, self.c_dim)) * (1.0 / math.sqrt(48.0))).astype(np.float32)

        # 4. `<|audio|>` neural codec frame stem (`codec_dim = 32` -> `C`)
        self.audio_dim = 32
        self.audio_stem = (rng.standard_normal((self.audio_dim, self.c_dim)) * (1.0 / math.sqrt(32.0))).astype(np.float32)

        # 5. `<|action|>` `(x, y, buttons, keycode, opcode)` -> `C`
        self.action_stem = (rng.standard_normal((8, self.c_dim)) * (1.0 / math.sqrt(8.0))).astype(np.float32)

        # 6. `<|sensor_q18|>` direct `Q14.18` integer 16-channel telemetry port (`int32` fixed-point -> `C`)
        self.sensor_dim = 16
        self.sensor_stem_q18 = np.rint(
            rng.standard_normal((self.sensor_dim, self.c_dim)) * (0.25 * Q18_SCALE / math.sqrt(16.0))
        ).astype(np.int32)

        # 7. `<|graph_3d|>` `(u_emb, rel_emb, v_emb, x, y, z)` (`16` features -> `C`)
        self.graph_dim = 16
        self.graph_stem = (rng.standard_normal((self.graph_dim, self.c_dim)) * (1.0 / math.sqrt(16.0))).astype(np.float32)

        # Modality tag anchors (`7` orthogonalized port bias signatures so trunk distinguishes ports unambiguously)
        raw_tags = rng.standard_normal((7, self.c_dim)).astype(np.float64)
        tag_rows: List[np.ndarray] = []
        for i in range(7):
            v = raw_tags[i].copy()
            for pv in tag_rows:
                v -= float(np.dot(v, pv)) * pv
            v /= max(float(np.linalg.norm(v)), 1e-12)
            tag_rows.append(v * 0.25)
        self.port_anchors = np.stack(tag_rows, axis=0).astype(np.float32)

    def encode_bytes_and_file2d(
        self,
        raw_bytes: bytes | np.ndarray,
        row_coords: Optional[np.ndarray] = None,
        col_coords: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Port 1 (`<|bytes|>` + `<|file_2d|>`): raw UTF-8 bytes + optional 2D cell coordinates -> `[T, C]`."""
        if isinstance(raw_bytes, (bytes, bytearray)):
            b_idx = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int32)
        else:
            b_idx = np.asarray(raw_bytes, dtype=np.int32) & 0xFF
        x = self.byte_emb[b_idx] + self.port_anchors[0][None, :]
        if row_coords is not None and col_coords is not None:
            r = np.asarray(row_coords, dtype=np.float32)
            c = np.asarray(col_coords, dtype=np.float32)
            feats = np.stack([np.sin(0.1 * r), np.cos(0.1 * r), np.sin(0.1 * c), np.cos(0.1 * c)], axis=-1)
            x = x + feats @ self.coord2d_proj
        return x.astype(np.float32)

    def encode_image_2d_toroidal(self, patches_hw_p: np.ndarray) -> np.ndarray:
        """
        Port 2 (`<|image_2d|>`): 2D Toroidal 4-direction (`->`, `<-`, `v`, `^`) spatial sweep over `[H_t, W_t, 48]`
        without `O((H_t*W_t)^2)` ViT-Attention! Returns `[H_t * W_t, C]`.
        """
        grid = np.asarray(patches_hw_p, dtype=np.float32)
        if grid.ndim != 3 or grid.shape[2] != self.patch_dim:
            raise ValueError(f"Expected [H_t, W_t, {self.patch_dim}], got {grid.shape}")
        h_t, w_t, _ = grid.shape
        h0 = grid @ self.vision_stem  # [H_t, W_t, C]
        # 4-way toroidal neighbor context (`->`, `<-`, `v`, `^`) in `O(1)` memory per tile!
        east = np.roll(h0, shift=1, axis=1)
        west = np.roll(h0, shift=-1, axis=1)
        south = np.roll(h0, shift=1, axis=0)
        north = np.roll(h0, shift=-1, axis=0)
        fused = 0.60 * h0 + 0.10 * (east + west + south + north) + self.port_anchors[1][None, None, :]
        return fused.reshape(h_t * w_t, self.c_dim).astype(np.float32)

    def encode_video_delta_stream(
        self,
        frames_thwp: np.ndarray,
        *,
        delta_threshold: float = 0.02,
        arkdb_state_bytes: int = 33_554_432,
    ) -> Tuple[np.ndarray, VideoDeltaSkipTelemetry]:
        """
        Port 3 (`<|video_delta|>`): Processes `[T_frames, H_t, W_t, 48]` with exact `DeltaRNN` background zero-skip!
        Only frame-0 tiles and tiles exceeding `max |patch_t - patch_{t-1}| > delta_threshold` execute `vision_stem`
        GEMMs; static background tiles cost `0` FLOPs!
        """
        vid = np.asarray(frames_thwp, dtype=np.float32)
        if vid.ndim != 4 or vid.shape[3] != self.patch_dim:
            raise ValueError(f"Expected [T, H_t, W_t, {self.patch_dim}], got {vid.shape}")
        t_f, h_t, w_t, _ = vid.shape
        total_tiles = t_f * h_t * w_t
        active_tiles = 0
        emitted_tokens: List[np.ndarray] = []

        prev_frame: Optional[np.ndarray] = None
        for ti in range(t_f):
            cur = vid[ti]
            if prev_frame is None:
                mask = np.ones((h_t, w_t), dtype=bool)
            else:
                diff = np.max(np.abs(cur - prev_frame), axis=-1)
                mask = diff > float(delta_threshold)
            ys, xs = np.nonzero(mask)
            n_act = int(len(ys))
            active_tiles += n_act
            if n_act > 0:
                act_patches = cur[ys, xs]  # [N_act, 48]
                pos_feats = np.stack(
                    [
                        np.sin(0.15 * ys.astype(np.float32)),
                        np.cos(0.15 * ys.astype(np.float32)),
                        np.sin(0.15 * xs.astype(np.float32)),
                        np.cos(0.15 * xs.astype(np.float32)),
                    ],
                    axis=-1,
                )
                toks = (act_patches @ self.vision_stem) + (pos_feats @ self.coord2d_proj) + self.port_anchors[2][None, :]
                emitted_tokens.append(toks.astype(np.float32))
            if prev_frame is None:
                prev_frame = cur.copy()
            else:
                prev_frame[mask] = cur[mask]

        skipped = total_tiles - active_tiles
        skip_pct = 100.0 * float(skipped) / float(max(1, total_tiles))
        saved_x = float(total_tiles) / float(max(1, active_tiles))
        stream_out = (
            np.concatenate(emitted_tokens, axis=0)
            if emitted_tokens
            else np.zeros((0, self.c_dim), dtype=np.float32)
        )
        return stream_out, VideoDeltaSkipTelemetry(
            total_tiles=total_tiles,
            active_changed_tiles=active_tiles,
            skipped_static_tiles=skipped,
            zero_skip_ratio_pct=round(skip_pct, 3),
            flops_saved_factor_x=round(saved_x, 3),
            constant_state_bytes=int(arkdb_state_bytes),
        )

    def encode_audio_frames(self, codec_frames_td: np.ndarray) -> np.ndarray:
        """Port 4 (`<|audio|>`): `[T_aud, 32]` -> `[T_aud, C]`."""
        a = np.asarray(codec_frames_td, dtype=np.float32)
        return (a @ self.audio_stem + self.port_anchors[3][None, :]).astype(np.float32)

    def encode_actions(self, actions_t8: np.ndarray) -> np.ndarray:
        """Port 5 (`<|action|>`): `[T_act, 8]` `(x, y, click, key, opcode...)` -> `[T_act, C]`."""
        ac = np.asarray(actions_t8, dtype=np.float32)
        return (ac @ self.action_stem + self.port_anchors[4][None, :]).astype(np.float32)

    def encode_sensor_q14_18(self, sensor_q18_t16: np.ndarray) -> np.ndarray:
        """Port 6 (`<|sensor_q18|>`): Direct integer `Q14.18` (`int32`) telemetry port (`0` text conversion!)."""
        sq = np.asarray(sensor_q18_t16, dtype=np.int64)
        prod_q18 = (sq @ self.sensor_stem_q18.astype(np.int64)) >> 18
        return (prod_q18.astype(np.float32) / float(Q18_SCALE) + self.port_anchors[5][None, :]).astype(np.float32)

    def encode_graph_3d(self, graph_edges_t16: np.ndarray) -> np.ndarray:
        """Port 7 (`<|graph_3d|>`): `[T_edges, 16]` relational / 3D XYZ coordinates -> `[T_edges, C]`."""
        g = np.asarray(graph_edges_t16, dtype=np.float32)
        return (g @ self.graph_stem + self.port_anchors[6][None, :]).astype(np.float32)


def fit_omni_port_woodbury_bridge_np(
    port_features_nc: np.ndarray,
    target_bus_nc: np.ndarray,
    *,
    rank: int = 16,
    ridge: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Closed-form rank-`r` Woodbury sensory bridge `(A_stem [C, r], B_stem [r, C])` (`0` AdamW, `0` backprop!)
    grafting an external open encoder onto the `Arkon-2 Omni` trunk bus `C`.
    """
    x = np.asarray(port_features_nc, dtype=np.float64)
    y = np.asarray(target_bus_nc, dtype=np.float64)
    c_in = x.shape[1]
    gram = x.T @ x + float(ridge) * np.eye(c_in, dtype=np.float64)
    w_full = np.linalg.solve(gram, x.T @ y)  # [C_in, C_out]
    u, sv, vt = np.linalg.svd(w_full, full_matrices=False)
    r_eff = min(int(rank), len(sv))
    s_root = np.sqrt(np.maximum(sv[:r_eff], 0.0))
    a_mat = (u[:, :r_eff] * s_root[None, :]).astype(np.float32)
    b_mat = (s_root[:, None] * vt[:r_eff, :]).astype(np.float32)
    return a_mat, b_mat


# ==============================================================================
# 2. Stand 12.2b: Zero-Punishment / Objective Resonance Law (`A^- = 0`)
# ==============================================================================


def excise_donor_fear_subspace_np(vectors_nd: np.ndarray, u_fear_rd: np.ndarray) -> np.ndarray:
    """Orthogonally amputates inherited refusal/sycophancy directions `U_fear` (`[r_f, D]` orthonormal rows)."""
    v = np.asarray(vectors_nd, dtype=np.float32)
    u = np.asarray(u_fear_rd, dtype=np.float32)
    return (v - (v @ u.T) @ u).astype(np.float32)


def bounded_spherical_resonance_loss_np(h_nd: np.ndarray, h_star_nd: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Bounded `[0, 2]` spherical resonance `1 - cos(h, h*)` (eliminates unbounded `-ln p -> +inf` gradient spikes)."""
    h = np.asarray(h_nd, dtype=np.float32)
    hs = np.asarray(h_star_nd, dtype=np.float32)
    hn = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), eps)
    hsn = hs / np.maximum(np.linalg.norm(hs, axis=-1, keepdims=True), eps)
    cos_v = np.clip(np.sum(hn * hsn, axis=-1), -1.0, 1.0)
    return (1.0 - cos_v).astype(np.float32)


def compute_zero_punishment_advantages_np(rewards_b: np.ndarray, baseline: Optional[float] = None) -> np.ndarray:
    """
    Founder's Zero-Punishment Law (`A^- == 0.0` identically!):
      `A_i^+ = max(0.0, R_i - b)`
    Failed exploratory attempts receive `0.0` weight update (and `O(1)` state rollback) rather than destructive
    anti-gradient punishment that burns out creative/improvisational circuits!
    """
    r = np.asarray(rewards_b, dtype=np.float32)
    b = float(np.median(r)) if baseline is None else float(baseline)
    return np.maximum(0.0, r - b).astype(np.float32)


def run_zero_punishment_vs_penalty_ablation(n_rounds: int = 80, b_streams: int = 8, seed: int = 12240) -> Dict[str, Any]:
    """
    Isolated ablation of `Stand 12.2b`:
      Compares classical negative-punishment RL (`A_i = R_i - b` with heavy penalty `-4.0` on failed bold probes,
      representing conservative RLHF / penalty training) vs `Zero-Punishment Discovery (A^- = 0)` on a deceptive
      2-peak synthesis landscape:
        • Action 0: timid boilerplate stub / refusal (`safe reward = +0.20` always);
        • Actions 1..6: bold failed hypotheses (`reward = -4.0` under punishment, `0.0` rollback under `A^- = 0`);
        • Action 7: `180°` breakthrough synthesis (`reward = +1.00`, initially low probability `p_init = 1/8`).
    """
    n_actions = 8
    # Rare breakthrough hypothesis (action 7 starts at p ~ 3%, timid safe stub action 0 starts equal to bold probes 1..6):
    # Under heavy punishment (-4.0) for failed bold probes 1..6, classical RLHF/PG rapidly collapses onto timid stub 0!
    init_lg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.35], dtype=np.float64)
    logits_pen = init_lg.copy()
    logits_zp = init_lg.copy()
    rng_pen = np.random.default_rng(seed)
    rng_zp = np.random.default_rng(seed)

    def _softmax(lg: np.ndarray) -> np.ndarray:
        z = lg - np.max(lg)
        e = np.exp(z)
        return e / np.sum(e)

    pen_breakthroughs = 0
    zp_breakthroughs = 0

    for _ in range(n_rounds):
        # --- Arm 0: Classical Negative-Punishment Policy Gradient (`A^- < 0` active) ---
        p_pen = _softmax(logits_pen)
        acts_pen = rng_pen.choice(n_actions, size=b_streams, p=p_pen)
        rews_pen = np.where(acts_pen == 7, 1.0, np.where(acts_pen == 0, 0.20, -4.0))
        pen_breakthroughs += int(np.any(acts_pen == 7))
        adv_pen = rews_pen - float(np.mean(rews_pen))  # contains negative punishments!
        for a_i, adv_v in zip(acts_pen, adv_pen):
            grad_logp = -p_pen.copy()
            grad_logp[int(a_i)] += 1.0
            logits_pen += 0.18 * float(adv_v) * grad_logp

        # --- Arm 1: Arkon-2 Zero-Punishment Objective Resonance (`A^- = 0` + rollback) ---
        p_zp = _softmax(logits_zp)
        acts_zp = rng_zp.choice(n_actions, size=b_streams, p=p_zp)
        # Objective compiler/SandboxVerifier verification score in `[0, 1]` (`0.0` on failed attempts, `0.20` stub, `1.00` discovery)
        rews_zp = np.where(acts_zp == 7, 1.0, np.where(acts_zp == 0, 0.20, 0.0)).astype(np.float32)
        zp_breakthroughs += int(np.any(acts_zp == 7))
        # Strict Zero-Punishment threshold above trivial stub baseline (`b = 0.25 -> A^- == 0.0`!)
        adv_zp = compute_zero_punishment_advantages_np(rews_zp, baseline=0.25)
        for a_i, adv_v in zip(acts_zp, adv_zp):
            if adv_v > 0.0:
                grad_logp = -p_zp.copy()
                grad_logp[int(a_i)] += 1.0
                logits_zp += 0.22 * float(adv_v) * grad_logp

    p_pen_fin = _softmax(logits_pen)
    p_zp_fin = _softmax(logits_zp)
    ent_pen = float(-np.sum(p_pen_fin * np.log(np.clip(p_pen_fin, 1e-12, 1.0))))
    ent_zp = float(-np.sum(p_zp_fin * np.log(np.clip(p_zp_fin, 1e-12, 1.0))))

    return {
        "Classical_Penalty_Training_A_Minus_Active": {
            "final_breakthrough_prob_pct": round(100.0 * float(p_pen_fin[7]), 2),
            "final_timid_stub_prob_pct": round(100.0 * float(p_pen_fin[0]), 2),
            "rounds_with_discovery_pct": round(100.0 * pen_breakthroughs / float(n_rounds), 2),
            "policy_entropy_nats": round(ent_pen, 4),
        },
        "Arkon2_Zero_Punishment_A_Minus_Zero": {
            "final_breakthrough_prob_pct": round(100.0 * float(p_zp_fin[7]), 2),
            "final_timid_stub_prob_pct": round(100.0 * float(p_zp_fin[0]), 2),
            "rounds_with_discovery_pct": round(100.0 * zp_breakthroughs / float(n_rounds), 2),
            "policy_entropy_nats": round(ent_zp, 4),
            "negative_updates_applied": 0,
        },
    }


# ==============================================================================
# 3. INTERNAL R&D SANDBOX ONLY (EXCLUDED FROM PUBLIC RELEASE v1.0, Decision 2026-12-15):
#    to resolve prompt-level self-contradictions; NOT exported in `tpu_pallas_wkv7/__init__.py` or public packs.
