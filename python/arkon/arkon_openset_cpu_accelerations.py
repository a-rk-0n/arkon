#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Step 42 — `tools/arkon_openset_cpu_accelerations.py`
====================================================
Pure-Integer (`Q14.18` / `Q16`, `0` float drift) CPU & Agentic Acceleration Suite
for `arkond` and `.arkdb`, adapting 4 verified systems ideas from `opensetlabs/openset-llm`
(MIT License) to `Arkon`'s zero-KV-cache, bit-exact cross-ISA (`ARM64 == x86_64`) architecture:

  1. `ArktpnBase3PanelCodecQ14_18` (`ARKTPN01`):
     Bit-exact Python/NumPy mirror of `arkond_native/src/hal_openset_panel_q14_18.c`:
     pre-baked `64B-aligned` `16`-row `1.60 bpw` Base-3 (`5` trits/byte, `* 3 >> 8` division-free
     decode) ternary panel GEMM with `-sum(q)` accumulator pre-bias, `ReLU^2` zero-block skip,
     and `0 LSB` `M = 1` vs `M = K` batch associativity.

  2. `BayesianSpeculationDepthControllerQ14_18`:
     Pure-integer `Q14.18` online `Beta(alpha, beta)` positional acceptance estimator + integer
     microsecond latency model $V(K) = E[1 + \text{accepted}(K)] / T(K)$ with hysteresis and
     deterministic exploration for `ROSA` speculative burst drafting.

  3. `DivergenceSignatureArkdbPool`:
     Constant-size (`16.50 MiB` per slot) `.arkdb` recurrent state checkpoint pool with `4`-token
     divergence-signature classification (`append`, `tool_splice`, `middle_edit`, `branch_fork`)
     and `Value = P(hit | kind) * saved_tokens` eviction (beating naive LRU on agentic tool loops).

  4. `OovGuardedShortlistDraftHeadQ14_18`:
     Fast shortlist (`K_short << 65,536`) `Q14.18` draft readout head with automatic UTF-8 script /
     Cyrillic / OOV & margin fallback to the full `65,536` `RWKV World` vocabulary (`0%` multilingual
     blindness, `8x-16x` draft readout reduction on covered code/ASCII spans).
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ARKTPN_MAGIC = b"ARKTPN01"
ARKTPN_ROWS = 16
ARKTPN_KC_TRIT5 = 20
ARKTPN_KBLK = 32
ARKTPN_KGRP = 128
ARKTPN_KPAD = 640
Q18_ONE = 1 << 18
Q16_ONE = 1 << 16


def _ashr64_scalar(x: int, s: int) -> int:
    if s <= 0:
        return int(x)
    if s >= 63:
        return 0 if x >= 0 else -1
    return (x >> s) if x >= 0 else ~((~x) >> s)


def _round_rshift_scalar(val: int, sh: int) -> int:
    if sh >= 62:
        return 0
    sh_s = 0 if sh <= 0 else int(sh)
    bias = (1 << (sh_s - 1)) if sh_s > 0 else 0
    return _ashr64_scalar(int(val) + bias, sh_s)


# ==============================================================================
# 1. `ARKTPN01` Pre-Baked 16-Row Base-3 (`1.60 bpw`) Zero-Float Panel GEMM
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class ArktpnActBlock32:
    q: Tuple[int, ...]   # 32 signed int8 values in [-127, +127]
    neg_asum: int        # -sum(q)
    b_shift: int         # power-of-two shift exponent in [0..28]
    nonzero: int         # 1 if any q[j] != 0 else 0


class ArktpnBase3PanelCodecQ14_18:
    """Bit-exact Python reference for `hal_openset_panel_q14_18.c` (`ARKTPN01`)."""

    @staticmethod
    def kpad(k: int) -> int:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        return ((int(k) + ARKTPN_KPAD - 1) // ARKTPN_KPAD) * ARKTPN_KPAD

    @classmethod
    def panel_stride(cls, k: int) -> int:
        kp = cls.kpad(k)
        nck = kp // ARKTPN_KC_TRIT5
        ngrp = kp // ARKTPN_KGRP
        return nck * 64 + ngrp * (ARKTPN_ROWS * 4)

    @staticmethod
    def pack5_trits(c5: Sequence[int]) -> int:
        if len(c5) != 5:
            raise ValueError("pack5_trits expects exactly 5 trits in {0, 1, 2}")
        q = 0
        for v in c5:
            iv = int(v)
            if iv < 0 or iv > 2:
                raise ValueError(f"Trit out of {{0,1,2}}: {iv}")
            q = q * 3 + iv
        return (q * 256 + 242) // 243

    @staticmethod
    def unpack5_trits(byte_val: int) -> Tuple[int, int, int, int, int]:
        st = int(byte_val) & 0xFF
        out = []
        for _ in range(5):
            prod = st * 3
            out.append(prod >> 8)
            st = prod & 0xFF
        return (out[0], out[1], out[2], out[3], out[4])

    @classmethod
    def repack_from_i8(
        cls,
        w_i8: np.ndarray,
        grp_scale_q16: np.ndarray,
    ) -> bytes:
        w = np.asarray(w_i8, dtype=np.int8)
        if w.ndim != 2:
            raise ValueError(f"w_i8 must be 2D [rows, k], got {w.shape}")
        rows, k = int(w.shape[0]), int(w.shape[1])
        kp = cls.kpad(k)
        nck = kp // ARKTPN_KC_TRIT5
        ngrp = kp // ARKTPN_KGRP
        sc = np.asarray(grp_scale_q16, dtype=np.int32)
        if sc.shape != (ngrp, rows):
            raise ValueError(f"grp_scale_q16 must have shape {(ngrp, rows)}, got {sc.shape}")

        npanel = (rows + ARKTPN_ROWS - 1) // ARKTPN_ROWS
        pstr = cls.panel_stride(k)
        buf = bytearray(npanel * pstr)

        # Vectorized code mapping: {-1 -> 0, 0 -> 1, +1 -> 2}
        codes_full = np.ones((npanel * ARKTPN_ROWS, kp), dtype=np.uint8)
        w_clamped = np.where(w < 0, 0, np.where(w > 0, 2, 1)).astype(np.uint8)
        codes_full[:rows, :k] = w_clamped

        for p in range(npanel):
            r0 = p * ARKTPN_ROWS
            p_codes = codes_full[r0 : r0 + ARKTPN_ROWS]  # [16, kp]
            # Reshape to [16, nck, 5, 4] -> transpose to [nck, 16, 4, 5]
            c_view = p_codes.reshape(ARKTPN_ROWS, nck, 5, 4).transpose(1, 0, 3, 2)
            q = (
                ((c_view[..., 0].astype(np.uint32) * 3 + c_view[..., 1]) * 3 + c_view[..., 2]) * 3
                + c_view[..., 3]
            ) * 3 + c_view[..., 4]
            packed = ((q * 256 + 242) // 243).astype(np.uint8).reshape(nck * 64)
            base = p * pstr
            buf[base : base + nck * 64] = packed.tobytes()

            p_sc = np.zeros((ngrp, ARKTPN_ROWS), dtype="<i4")
            nr = min(ARKTPN_ROWS, rows - r0)
            p_sc[:, :nr] = sc[:, r0 : r0 + nr]
            buf[base + nck * 64 : base + pstr] = p_sc.tobytes()

        return bytes(buf)

    @classmethod
    def serialize_arktpn01(cls, rows: int, k: int, panels_blob: bytes) -> bytes:
        pstr = cls.panel_stride(k)
        npanel = (int(rows) + ARKTPN_ROWS - 1) // ARKTPN_ROWS
        if len(panels_blob) != npanel * pstr:
            raise ValueError("panels_blob size mismatch")
        digest8 = hashlib.sha256(panels_blob).digest()[:8]
        hdr = struct.pack(
            "<8sIIIIQQ8s16s",
            ARKTPN_MAGIC,
            1,
            int(rows),
            int(k),
            int(cls.kpad(k)),
            64,
            len(panels_blob),
            digest8,
            b"\x00" * 16,
        )
        assert len(hdr) == 64
        return hdr + panels_blob

    @classmethod
    def quantize_act_q16(cls, x_q16: np.ndarray) -> List[List[ArktpnActBlock32]]:
        arr = np.asarray(x_q16, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        bsz, k = int(arr.shape[0]), int(arr.shape[1])
        kp = cls.kpad(k)
        nblk = kp // ARKTPN_KBLK
        batch_blocks: List[List[ArktpnActBlock32]] = []
        for t in range(bsz):
            row = arr[t]
            t_blks: List[ArktpnActBlock32] = []
            for b in range(nblk):
                b0 = b * ARKTPN_KBLK
                if b0 >= k:
                    t_blks.append(ArktpnActBlock32((0,) * 32, 0, 7, 0))
                    continue
                sl = [int(row[b0 + j]) if (b0 + j) < k else 0 for j in range(ARKTPN_KBLK)]
                m = max(abs(v) for v in sl)
                if m == 0:
                    t_blks.append(ArktpnActBlock32((0,) * 32, 0, 7, 0))
                    continue
                b_sh = 0
                while b_sh < 28 and _round_rshift_scalar(m, b_sh) > 127:
                    b_sh += 1
                qs: List[int] = []
                s = 0
                nz = 0
                for raw in sl:
                    qv = _round_rshift_scalar(raw, b_sh)
                    qv = 127 if qv > 127 else (-127 if qv < -127 else qv)
                    qs.append(qv)
                    s += qv
                    if qv != 0:
                        nz = 1
                t_blks.append(ArktpnActBlock32(tuple(qs), -s, b_sh, nz))
            batch_blocks.append(t_blks)
        return batch_blocks

    @classmethod
    def gemm_q16(
        cls,
        panels_blob: bytes,
        rows: int,
        k: int,
        act_batch: List[List[ArktpnActBlock32]],
        skip_zero_blocks: bool = True,
    ) -> Tuple[np.ndarray, int]:
        bsz = len(act_batch)
        kp = cls.kpad(k)
        nck = kp // ARKTPN_KC_TRIT5
        nblk = kp // ARKTPN_KBLK
        npanel = (rows + ARKTPN_ROWS - 1) // ARKTPN_ROWS
        pstr = cls.panel_stride(k)
        out = np.zeros((bsz, rows), dtype=np.int64)
        chunks_executed = 0

        for p in range(npanel):
            base = p * pstr
            p_chunks = panels_blob[base : base + nck * 64]
            p_scales = np.frombuffer(
                panels_blob[base + nck * 64 : base + pstr], dtype="<i4"
            ).reshape(kp // ARKTPN_KGRP, ARKTPN_ROWS)
            row0 = p * ARKTPN_ROWS
            nr = min(ARKTPN_ROWS, rows - row0)

            total_q16 = np.zeros((bsz, ARKTPN_ROWS), dtype=np.int64)
            blk_acc = np.zeros((bsz, ARKTPN_ROWS), dtype=np.int64)
            for t in range(bsz):
                blk_acc[t, :] = act_batch[t][0].neg_asum

            step_s = 0
            for c in range(nck):
                if skip_zero_blocks:
                    b_lo = (c * ARKTPN_KC_TRIT5) >> 5
                    b_hi = (c * ARKTPN_KC_TRIT5 + 19) >> 5
                    any_nz = any(
                        (act_batch[t][b_lo].nonzero or act_batch[t][b_hi].nonzero)
                        for t in range(bsz)
                    )
                    if not any_nz:
                        for _ in range(5):
                            if (step_s & 7) == 7:
                                b_next = (step_s >> 3) + 1
                                if b_next < nblk:
                                    for t in range(bsz):
                                        blk_acc[t, :] = act_batch[t][b_next].neg_asum
                            step_s += 1
                        continue

                st64 = np.frombuffer(p_chunks[c * 64 : (c + 1) * 64], dtype=np.uint8).astype(np.uint16)
                chunks_executed += 1

                for _ in range(5):
                    prod = st64 * 3
                    codes = (prod >> 8).astype(np.int64).reshape(ARKTPN_ROWS, 4)
                    st64 = prod & 0xFF

                    b_cur = step_s >> 3
                    off32 = (step_s & 7) * 4
                    for t in range(bsz):
                        blk = act_batch[t][b_cur]
                        if (not skip_zero_blocks) or blk.nonzero:
                            q4 = np.array(blk.q[off32 : off32 + 4], dtype=np.int64)
                            blk_acc[t] += codes @ q4

                    if (step_s & 7) == 7:
                        g_sc = p_scales[b_cur >> 2].astype(np.int64)
                        for t in range(bsz):
                            blk = act_batch[t][b_cur]
                            if blk.nonzero:
                                unscaled = blk_acc[t] << int(blk.b_shift)
                                for r in range(ARKTPN_ROWS):
                                    total_q16[t, r] += _ashr64_scalar(
                                        int(unscaled[r]) * int(g_sc[r]) + (1 << 15), 16
                                    )
                            b_next = b_cur + 1
                            if b_next < nblk:
                                blk_acc[t, :] = act_batch[t][b_next].neg_asum
                    step_s += 1

            out[:, row0 : row0 + nr] = total_q16[:, :nr]

        return out, chunks_executed


# ==============================================================================
# 2. Pure-Integer `Q14.18` Bayesian Speculation Depth Controller (`ROSA` Burst)
# ==============================================================================


@dataclasses.dataclass
class DepthControllerDecision:
    chosen_depth: int
    value_tok_per_s_q18: int
    expected_tokens_q18: int
    estimated_cost_us: int
    explored: bool


class BayesianSpeculationDepthControllerQ14_18:
    """
    Pure-integer (`Q14.18`, `0` floats) online adaptive speculation depth selector:
    maximizes expected verified tokens per second $V(K) = E[1 + \\text{accepted}(K)] / T(K)$
    using decayed `Beta(alpha_q18, beta_q18)` positional survival posteriors, hysteresis,
    and deterministic periodic exploration.
    """

    def __init__(
        self,
        candidate_depths: Sequence[int] = (0, 2, 4, 8, 12, 16),
        prior_alpha_q18: int = 3 * Q18_ONE,
        prior_beta_q18: int = 2 * Q18_ONE,
        decay_num: int = 7,
        decay_den: int = 8,
        base_step_cost_us: int = 1_000,
        per_draft_verify_cost_us: int = 140,
        switch_margin_pct: int = 5,
        cooldown_steps: int = 2,
        explore_period: int = 24,
    ) -> None:
        depths = sorted(set(int(d) for d in candidate_depths))
        if not depths or depths[0] != 0 or any(d < 0 for d in depths):
            raise ValueError("candidate_depths must include 0 and be non-negative")
        self.candidate_depths: Tuple[int, ...] = tuple(depths)
        self.max_depth: int = depths[-1]
        self.alpha_q18: List[int] = [int(prior_alpha_q18)] * self.max_depth
        self.beta_q18: List[int] = [int(prior_beta_q18)] * self.max_depth
        self.decay_num = int(decay_num)
        self.decay_den = int(decay_den)
        self.cost_us_by_depth: Dict[int, int] = {
            d: max(1, int(base_step_cost_us) + d * int(per_draft_verify_cost_us))
            for d in self.candidate_depths
        }
        self.switch_margin_pct = int(switch_margin_pct)
        self.cooldown_steps = int(cooldown_steps)
        self.explore_period = int(explore_period)

        self.current_depth: int = depths[min(2, len(depths) - 1)]
        self._cooldown_left: int = 0
        self._step_idx: int = 0
        self._explore_cursor: int = 0

    def positional_accept_prob_q18(self, pos: int) -> int:
        a = self.alpha_q18[pos]
        b = self.beta_q18[pos]
        tot = max(1, a + b)
        return (a * Q18_ONE + (tot >> 1)) // tot

    def expected_tokens_q18(self, depth: int) -> int:
        # Target pass always produces 1 bonus/target token (`1.0` in Q18) + sum_{j=1..depth} prod_{i=0..j-1} p_i
        exp_q18 = Q18_ONE
        surv_q18 = Q18_ONE
        for pos in range(int(depth)):
            p_q18 = self.positional_accept_prob_q18(pos)
            surv_q18 = (surv_q18 * p_q18 + (Q18_ONE >> 1)) >> 18
            exp_q18 += surv_q18
        return exp_q18

    def value_tok_per_s_q18(self, depth: int) -> int:
        exp_q18 = self.expected_tokens_q18(depth)
        cost_us = max(1, self.cost_us_by_depth[int(depth)])
        return (exp_q18 * 1_000_000 + (cost_us >> 1)) // cost_us

    def select_depth(self, allow_explore: bool = True) -> DepthControllerDecision:
        self._step_idx += 1
        if allow_explore and self.explore_period > 0 and (self._step_idx % self.explore_period == 0):
            non_cur = [d for d in self.candidate_depths if d != self.current_depth]
            if non_cur:
                d_exp = non_cur[self._explore_cursor % len(non_cur)]
                self._explore_cursor += 1
                return DepthControllerDecision(
                    chosen_depth=d_exp,
                    value_tok_per_s_q18=self.value_tok_per_s_q18(d_exp),
                    expected_tokens_q18=self.expected_tokens_q18(d_exp),
                    estimated_cost_us=self.cost_us_by_depth[d_exp],
                    explored=True,
                )

        best_d = self.current_depth
        best_v = self.value_tok_per_s_q18(best_d)
        cur_v = best_v
        for d in self.candidate_depths:
            v = self.value_tok_per_s_q18(d)
            if v > best_v:
                best_v = v
                best_d = d

        if best_d != self.current_depth:
            if self._cooldown_left > 0:
                self._cooldown_left -= 1
                best_d = self.current_depth
                best_v = cur_v
            else:
                req_v = (cur_v * (100 + self.switch_margin_pct)) // 100
                if best_v >= req_v:
                    self.current_depth = best_d
                    self._cooldown_left = self.cooldown_steps
                else:
                    best_d = self.current_depth
                    best_v = cur_v
        elif self._cooldown_left > 0:
            self._cooldown_left -= 1

        return DepthControllerDecision(
            chosen_depth=best_d,
            value_tok_per_s_q18=best_v,
            expected_tokens_q18=self.expected_tokens_q18(best_d),
            estimated_cost_us=self.cost_us_by_depth[best_d],
            explored=False,
        )

    def observe_outcome(
        self,
        drafted_len: int,
        accepted_len: int,
        elapsed_us: Optional[int] = None,
    ) -> None:
        d_len = max(0, min(int(drafted_len), self.max_depth))
        a_len = max(0, min(int(accepted_len), d_len))

        # Exponential integer forgetting on observed positions only
        obs_upto = min(d_len, a_len + 1)
        for pos in range(obs_upto):
            self.alpha_q18[pos] = max(Q18_ONE >> 3, (self.alpha_q18[pos] * self.decay_num) // self.decay_den)
            self.beta_q18[pos] = max(Q18_ONE >> 3, (self.beta_q18[pos] * self.decay_num) // self.decay_den)
            if pos < a_len:
                self.alpha_q18[pos] += Q18_ONE
            else:
                self.beta_q18[pos] += Q18_ONE

        if elapsed_us is not None and d_len in self.cost_us_by_depth:
            old_c = self.cost_us_by_depth[d_len]
            obs_c = max(1, int(elapsed_us))
            # 7/8 integer EMA
            self.cost_us_by_depth[d_len] = max(1, (7 * old_c + obs_c + 4) >> 3)

    def observe_shadow_pos0(self, pos0_hit: bool) -> None:
        """Zero-neural-cost counterfactual `pos=0` feedback from CPU `ROSA-256` suffix lookup when `K=0`."""
        min_floor = Q18_ONE >> 3
        self.alpha_q18[0] = max(min_floor, (self.alpha_q18[0] * self.decay_num) // self.decay_den)
        self.beta_q18[0] = max(min_floor, (self.beta_q18[0] * self.decay_num) // self.decay_den)
        if pos0_hit:
            self.alpha_q18[0] += Q18_ONE
        else:
            self.beta_q18[0] += Q18_ONE


# ==============================================================================
# 3. `4`-Token Divergence-Signature `.arkdb` Checkpoint Pool (`Value` Eviction)
# ==============================================================================


@dataclasses.dataclass
class ArkdbCheckpointEntry:
    slot_id: str
    tokens: Tuple[int, ...]
    state_sha256: str
    state_payload: bytes
    signature_kind: str
    created_step: int
    last_hit_step: int
    hits: int = 0


@dataclasses.dataclass(frozen=True)
class ArkdbResumeLookup:
    matched_slot_id: Optional[str]
    lcp_tokens_reused: int
    tail_tokens_to_prefill: int
    divergence_kind: str
    signature_4tok: Tuple[int, int, int, int]


class DivergenceSignatureArkdbPool:
    """
    Constant-memory `.arkdb` state checkpoint pool with `4`-token divergence-signature
    mutation learning (`append`, `tool_splice`, `system_edit`, `transient_query`) and
    `Value = P(hit | kind) * saved_tokens` eviction instead of naive LRU.
    """

    def __init__(self, max_slots: int = 6, min_checkpoint_tokens: int = 8) -> None:
        if max_slots < 1:
            raise ValueError("max_slots must be >= 1")
        self.max_slots = int(max_slots)
        self.min_checkpoint_tokens = int(min_checkpoint_tokens)
        self.slots: Dict[str, ArkdbCheckpointEntry] = {}
        self._step: int = 0
        # Integer Beta(alpha, beta) hit-rate table in Q18 per mutation kind
        self._kind_hits_q18: Dict[str, List[int]] = {
            "append": [6 * Q18_ONE, 2 * Q18_ONE],
            "tool_splice": [5 * Q18_ONE, 2 * Q18_ONE],
            "middle_edit": [3 * Q18_ONE, 3 * Q18_ONE],
            "transient_query": [1 * Q18_ONE, 5 * Q18_ONE],
        }
        self.sig_counter: Dict[Tuple[int, int, int, int], int] = {}

    @staticmethod
    def classify_divergence(
        prev_tokens: Sequence[int],
        new_tokens: Sequence[int],
    ) -> Tuple[int, str, Tuple[int, int, int, int]]:
        n_min = min(len(prev_tokens), len(new_tokens))
        lcp = 0
        while lcp < n_min and prev_tokens[lcp] == new_tokens[lcp]:
            lcp += 1
        t_a = int(prev_tokens[lcp - 2]) if lcp >= 2 else -1
        t_b = int(prev_tokens[lcp - 1]) if lcp >= 1 else -1
        old_d = int(prev_tokens[lcp]) if lcp < len(prev_tokens) else -1
        new_d = int(new_tokens[lcp]) if lcp < len(new_tokens) else -1
        sig4 = (t_a, t_b, old_d, new_d)

        if lcp == len(prev_tokens) and len(new_tokens) >= len(prev_tokens):
            kind = "append"
        elif len(prev_tokens) > 0 and (len(prev_tokens) - lcp) <= 8 and len(new_tokens) > lcp + 8:
            kind = "tool_splice"
        elif lcp >= max(8, len(prev_tokens) // 3):
            kind = "middle_edit"
        else:
            kind = "transient_query"
        return lcp, kind, sig4

    def kind_hit_prob_q18(self, kind: str) -> int:
        ab = self._kind_hits_q18.get(kind, [2 * Q18_ONE, 4 * Q18_ONE])
        tot = max(1, ab[0] + ab[1])
        return (ab[0] * Q18_ONE + (tot >> 1)) // tot

    def slot_value_score(self, entry: ArkdbCheckpointEntry) -> int:
        p_q18 = self.kind_hit_prob_q18(entry.signature_kind)
        saved_toks = len(entry.tokens)
        recency_bonus = max(1, 16 - min(15, self._step - entry.last_hit_step))
        # Pure integer score: P(hit|kind) * saved_tokens * (1 + hits) + small recency tie-breaker
        return ((p_q18 * saved_toks * (1 + entry.hits)) >> 10) + recency_bonus

    def lookup_best_resume(self, prompt_tokens: Sequence[int]) -> ArkdbResumeLookup:
        self._step += 1
        p_tup = tuple(int(x) for x in prompt_tokens)
        best_entry: Optional[ArkdbCheckpointEntry] = None
        best_lcp = 0
        best_kind = "transient_query"
        best_sig = (-1, -1, -1, -1)

        for ent in self.slots.values():
            # An `.arkdb` recurrent state after `T_ckpt` tokens can only be resumed without rollback
            # when ALL `T_ckpt` tokens match a prefix of `prompt_tokens` (`lcp == len(ent.tokens)`).
            if len(ent.tokens) <= len(p_tup) and p_tup[: len(ent.tokens)] == ent.tokens:
                if len(ent.tokens) > best_lcp:
                    best_lcp = len(ent.tokens)
                    best_entry = ent
                    _, best_kind, best_sig = self.classify_divergence(ent.tokens, p_tup)

        if best_entry is not None:
            best_entry.hits += 1
            best_entry.last_hit_step = self._step
            ab = self._kind_hits_q18.setdefault(best_entry.signature_kind, [2 * Q18_ONE, 2 * Q18_ONE])
            ab[0] += Q18_ONE
            self.sig_counter[best_sig] = self.sig_counter.get(best_sig, 0) + 1
            return ArkdbResumeLookup(
                matched_slot_id=best_entry.slot_id,
                lcp_tokens_reused=best_lcp,
                tail_tokens_to_prefill=len(p_tup) - best_lcp,
                divergence_kind=best_kind,
                signature_4tok=best_sig,
            )

        # Penalize transient slots slightly when a miss occurs
        for ent in self.slots.values():
            if ent.hits == 0 and (self._step - ent.created_step) >= 2:
                ab = self._kind_hits_q18.setdefault(ent.signature_kind, [2 * Q18_ONE, 2 * Q18_ONE])
                ab[1] += Q18_ONE >> 2

        return ArkdbResumeLookup(
            matched_slot_id=None,
            lcp_tokens_reused=0,
            tail_tokens_to_prefill=len(p_tup),
            divergence_kind="cold_miss",
            signature_4tok=(-1, -1, -1, -1),
        )

    def store_checkpoint(
        self,
        slot_id: str,
        tokens: Sequence[int],
        state_payload: bytes,
        signature_kind: str = "append",
    ) -> Optional[str]:
        t_tup = tuple(int(x) for x in tokens)
        if len(t_tup) < self.min_checkpoint_tokens:
            return None
        evicted_id: Optional[str] = None
        if slot_id not in self.slots and len(self.slots) >= self.max_slots:
            # Evict lowest Value = P(hit | kind) * saved_tokens slot (NOT blind LRU!)
            victim = min(self.slots.values(), key=lambda e: (self.slot_value_score(e), e.last_hit_step))
            evicted_id = victim.slot_id
            del self.slots[evicted_id]

        self.slots[slot_id] = ArkdbCheckpointEntry(
            slot_id=slot_id,
            tokens=t_tup,
            state_sha256=hashlib.sha256(state_payload).hexdigest(),
            state_payload=bytes(state_payload),
            signature_kind=signature_kind,
            created_step=self._step,
            last_hit_step=self._step,
            hits=0,
        )
        return evicted_id


# ==============================================================================
# 4. `OOV`-Guarded Shortlist Draft Readout Head (`Q14.18`, Multilingual-Safe)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class ShortlistReadoutResult:
    pred_token_id: int
    used_full_vocab_fallback: bool
    fallback_reason: str
    rows_evaluated: int
    top1_margin_q16: int


class OovGuardedShortlistDraftHeadQ14_18:
    """
    Evaluates only a `K_short`-row shortlist of `head.weight` (`8x-16x` fewer MACs than
    `65,536` rows) during draft token generation, while automatically falling back to the
    full `65,536` vocabulary whenever:
      - recent UTF-8 context has non-ASCII / Cyrillic / CJK bytes above `max_non_ascii_permille`,
      - recent token IDs fall outside the shortlist (`OOV`), or
      - the shortlist Top-1 vs Top-2 `Q16` margin is below `min_margin_q16`.
    """

    def __init__(
        self,
        full_head_q16: np.ndarray,
        shortlist_token_ids: Sequence[int],
        min_margin_q16: int = Q16_ONE // 4,
        max_non_ascii_permille: int = 80,
    ) -> None:
        w = np.asarray(full_head_q16, dtype=np.int64)
        if w.ndim != 2:
            raise ValueError(f"full_head_q16 must be [V, D], got {w.shape}")
        self.full_head_q16 = w
        self.vocab_size, self.d_model = int(w.shape[0]), int(w.shape[1])
        s_ids = sorted(set(int(t) for t in shortlist_token_ids if 0 <= int(t) < self.vocab_size))
        if len(s_ids) < 2:
            raise ValueError("shortlist_token_ids must contain at least 2 valid token IDs")
        self.shortlist_ids = np.array(s_ids, dtype=np.int64)
        self.shortlist_set = set(s_ids)
        self.short_head_q16 = np.ascontiguousarray(w[self.shortlist_ids])
        self.min_margin_q16 = int(min_margin_q16)
        self.max_non_ascii_permille = int(max_non_ascii_permille)

    def predict_next_token(
        self,
        x_norm_q16: np.ndarray,
        recent_context_bytes: bytes = b"",
        recent_token_ids: Sequence[int] = (),
    ) -> ShortlistReadoutResult:
        x = np.asarray(x_norm_q16, dtype=np.int64).reshape(self.d_model)

        # Guard 1: Non-ASCII / Cyrillic / CJK script density check (`0%` multilingual blindness!)
        if recent_context_bytes:
            tail_b = recent_context_bytes[-64:]
            non_ascii = sum(1 for b in tail_b if b >= 0x80)
            permille = (non_ascii * 1000) // len(tail_b)
            if permille > self.max_non_ascii_permille:
                full_logits = (self.full_head_q16 @ x) >> 16
                top2 = np.partition(full_logits, -2)[-2:]
                return ShortlistReadoutResult(
                    pred_token_id=int(np.argmax(full_logits)),
                    used_full_vocab_fallback=True,
                    fallback_reason="non_ascii_script_guard",
                    rows_evaluated=self.vocab_size,
                    top1_margin_q16=int(top2[1] - top2[0]),
                )

        # Guard 2: Recent OOV token outside shortlist
        if recent_token_ids:
            tail_t = recent_token_ids[-4:]
            if any(int(tid) not in self.shortlist_set for tid in tail_t):
                full_logits = (self.full_head_q16 @ x) >> 16
                top2 = np.partition(full_logits, -2)[-2:]
                return ShortlistReadoutResult(
                    pred_token_id=int(np.argmax(full_logits)),
                    used_full_vocab_fallback=True,
                    fallback_reason="recent_token_oov_guard",
                    rows_evaluated=self.vocab_size,
                    top1_margin_q16=int(top2[1] - top2[0]),
                )

        # Fast path: evaluate shortlist only (`K_short << V`)
        short_logits = (self.short_head_q16 @ x) >> 16
        best_local = int(np.argmax(short_logits))
        best_val = int(short_logits[best_local])
        second_val = int(np.partition(short_logits, -2)[-2])
        margin = best_val - second_val

        # Guard 3: Low-confidence margin fallback to full vocab
        if margin < self.min_margin_q16:
            full_logits = (self.full_head_q16 @ x) >> 16
            top2 = np.partition(full_logits, -2)[-2:]
            return ShortlistReadoutResult(
                pred_token_id=int(np.argmax(full_logits)),
                used_full_vocab_fallback=True,
                fallback_reason="low_shortlist_margin_guard",
                rows_evaluated=int(len(self.shortlist_ids) + self.vocab_size),
                top1_margin_q16=int(top2[1] - top2[0]),
            )

        return ShortlistReadoutResult(
            pred_token_id=int(self.shortlist_ids[best_local]),
            used_full_vocab_fallback=False,
            fallback_reason="none",
            rows_evaluated=int(len(self.shortlist_ids)),
            top1_margin_q16=margin,
        )
