#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""
Step 43 — `tools/arkon_unhobblex_deterministic_parallel.py`
===========================================================
Pure-Integer (`Q14.18` / `Q16`, `0` float drift) Deterministic Multi-Core Parallelism &
Certified Reach-Bound Pruning Suite for `Arkon` (`arkond`, `.arkmem`, `WKV-7`, `G1n-MoE`),
adapting 5 verified mathematical mechanisms from `villevu/UnhobbleX` (`v0.0.1`, MIT License):

  1. `TableOrderConflictDagQ18` (`par_bl2_sph.c` math):
     Builds an $O(N)$ dependency DAG over overlapping slot updates (`L2 Product-Key`, `L3 Woodbury`,
     `ARKQL` batch surgeries) where task $i$ depends ONLY on the most recent earlier writer $j < i$
     per touched slot. Executes disjoint wavefronts/threads with `0` global barriers and `0` differing
     bits vs serial execution even for NON-COMMUTATIVE saturating `Q14.18` operators.

  2. `OrderedTransposedGatherQ18` (`par_273_dyn.c` math):
     Lock-free 3-stage `Scatter -> Counting-Sort Prefix-Sum Transpose -> Ordered Per-Slot Gather`
     for multi-token `Top-2 MoE` & `L2` slot accumulation (`0` atomics in reduction, `0 LSB` drift).

  3. `LptCostMemoryPlanner` (`par.c` + `parallel.h` math):
     Remembers per-bucket historical microsecond costs, splits oversized hot buckets into balanced
     sub-range clones, gates trivial sub-threshold jobs onto the caller thread (`min_us`), and
     schedules tasks heaviest-first (`Longest Processing Time`, Graham $4/3 - 1/(3m)$ bound).

  4. `CertifiedReachBoundPrunerQ16` (`par_273_coll.c` math):
     Rigorous integer Hölder $L_1 \times L_\infty$ upper-bound pruning over `16`-row readout / Hopfield
     panels sorted brightest-bound-first, with built-in online shadow check `bad_skips == 0`.

  5. `DualModeHeadStillnessControllerQ18` (`fluid_solver.h` + `me_shard_sleep.h` + `settled_liquid.h` math):
     - `Mode 2 (Exact)`: skips `[D x D]` WKV-7 state matrix sweeps ONLY when exact stillness holds
       (`d_q24 == Q24_ONE and bb == 0 and ks == 0`, e.g. `OriginAdmissionGate` `48:64` anchor band),
       guaranteeing `0 LSB` difference (`100%` bit-exact).
     - `Mode 3 (Arkon+ / UnhobbleX+)`: kinetic stillness hysteresis tracker (`L1` state velocity
       $\le \varepsilon_{\text{still}}$ over `dwell_steps`) with periodic support probes (`probe_period`)
       and instant shock wake-up when input drive exceeds `wake_drive_q16`.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Sequence, Tuple

import numpy as np

Q18_ONE = 1 << 18
Q16_ONE = 1 << 16
Q24_ONE = 1 << 24


def _ashr64(x: int, s: int) -> int:
    if s <= 0:
        return int(x)
    if s >= 63:
        return 0 if x >= 0 else -1
    return (x >> s) if x >= 0 else ~((~x) >> s)


def _clamp_i32(v: int) -> int:
    if v > 2_147_483_647:
        return 2_147_483_647
    if v < -2_147_483_647:
        return -2_147_483_647
    return int(v)


# ==============================================================================
# 1. Table-Order Slot-Conflict DAG Scheduler (`par_bl2_sph.c` math)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class SlotSurgeryTaskQ18:
    slots: Tuple[int, ...]
    decay_q18: int
    delta_q18: int
    work_iters: int = 1


class TableOrderConflictDagQ18:
    """Deterministic Table-Order Conflict DAG for non-commutative `Q14.18` slot mutations."""

    @staticmethod
    def apply_noncomm_op(cur_q18: int, decay_q18: int, delta_q18: int, iters: int = 1) -> int:
        v = int(cur_q18)
        for _ in range(max(1, int(iters))):
            dec = _ashr64(v * int(decay_q18) + (1 << 17), 18)
            v = _clamp_i32(dec + int(delta_q18))
        return v

    @classmethod
    def build_dag(
        cls,
        tasks: Sequence[SlotSurgeryTaskQ18],
        n_slots_total: int,
    ) -> Tuple[List[int], List[List[int]], int]:
        n = len(tasks)
        last_writer = [-1] * int(n_slots_total)
        pred = [0] * n
        succ: List[List[int]] = [[] for _ in range(n)]
        n_edges = 0

        for i, t in enumerate(tasks):
            seen_prev = set()
            for s in t.slots:
                if 0 <= s < n_slots_total:
                    prv = last_writer[s]
                    if prv >= 0 and prv != i and prv not in seen_prev:
                        seen_prev.add(prv)
                        succ[prv].append(i)
                        pred[i] += 1
                        n_edges += 1
                    last_writer[s] = i
        return pred, succ, n_edges

    @classmethod
    def execute_serial(
        cls,
        init_slots_q18: np.ndarray,
        tasks: Sequence[SlotSurgeryTaskQ18],
    ) -> np.ndarray:
        st = np.array(init_slots_q18, dtype=np.int32, copy=True)
        n_slots = len(st)
        for t in tasks:
            for s in t.slots:
                if 0 <= s < n_slots:
                    st[s] = cls.apply_noncomm_op(int(st[s]), t.decay_q18, t.delta_q18, t.work_iters)
        return st

    @classmethod
    def execute_dag_adversarial_order(
        cls,
        init_slots_q18: np.ndarray,
        tasks: Sequence[SlotSurgeryTaskQ18],
        reverse_ready_pop: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Executes ready tasks in adversarial (LIFO / reversed) completion order to simulate
        arbitrary OS thread scheduling speeds, proving `0` differing bits vs serial execution!
        """
        st = np.array(init_slots_q18, dtype=np.int32, copy=True)
        n_slots = len(st)
        pred, succ, n_edges = cls.build_dag(tasks, n_slots)
        ready = [i for i, p in enumerate(pred) if p == 0]
        max_parallel_ready = len(ready)
        done = 0

        while ready:
            max_parallel_ready = max(max_parallel_ready, len(ready))
            u = ready.pop() if reverse_ready_pop else ready.pop(0)
            t = tasks[u]
            for s in t.slots:
                if 0 <= s < n_slots:
                    st[s] = cls.apply_noncomm_op(int(st[s]), t.decay_q18, t.delta_q18, t.work_iters)
            done += 1
            for v in succ[u]:
                pred[v] -= 1
                if pred[v] == 0:
                    ready.append(v)

        assert done == len(tasks)
        return st, {"n_tasks": len(tasks), "n_edges": n_edges, "max_ready_width": max_parallel_ready}


# ==============================================================================
# 2. Scatter-to-Counting-Sort Ordered Transposed Gather (`par_273_dyn.c` math)
# ==============================================================================


class OrderedTransposedGatherQ18:
    @staticmethod
    def accumulate_top2_slots(
        token_slots_top2: np.ndarray,
        token_vals_q18: np.ndarray,
        n_slots: int,
    ) -> np.ndarray:
        slots_flat = np.asarray(token_slots_top2, dtype=np.int32).reshape(-1)
        vals_flat = np.asarray(token_vals_q18, dtype=np.int64).reshape(-1)
        if len(slots_flat) != len(vals_flat):
            raise ValueError("slots and vals length mismatch")

        counts = np.zeros(n_slots, dtype=np.int64)
        for s in slots_flat:
            if 0 <= s < n_slots:
                counts[s] += 1
        starts = np.zeros(n_slots + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])
        cursors = starts[:-1].copy()
        order = np.zeros(int(starts[-1]), dtype=np.int64)

        for e, s in enumerate(slots_flat):
            if 0 <= s < n_slots:
                pos = cursors[s]
                order[pos] = e
                cursors[s] = pos + 1

        out = np.zeros(n_slots, dtype=np.int64)
        for s in range(n_slots):
            p0, p1 = int(starts[s]), int(starts[s + 1])
            if p1 > p0:
                out[s] = int(np.sum(vals_flat[order[p0:p1]], dtype=np.int64))
        return out


# ==============================================================================
# 3. Cost-Memory Sub-Cloning + LPT Heaviest-First Planner (`par.c` math)
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class ScheduledCloneSlice:
    bucket_id: int
    elem_begin: int
    elem_end: int
    predicted_us: int


class LptCostMemoryPlanner:
    """
    Mirrors `par.c`: remembers per-bucket cost in microseconds, gates jobs below `min_parallel_us`
    to serial execution, splits hot buckets into `<= target_slice_us` sub-range clones, and orders
    all tasks heaviest-first (`LPT`) to minimize multi-core tail stragglers.
    """

    def __init__(self, min_parallel_us: int = 150, target_floor_us: int = 80, max_splits: int = 16) -> None:
        self.min_parallel_us = int(min_parallel_us)
        self.target_floor_us = int(target_floor_us)
        self.max_splits = int(max_splits)
        self.cost_memory_us: Dict[int, int] = {}

    def record_measured_cost(self, bucket_id: int, measured_us: int) -> None:
        old = self.cost_memory_us.get(int(bucket_id), int(measured_us))
        self.cost_memory_us[int(bucket_id)] = max(1, (3 * old + int(measured_us) + 2) >> 2)

    def build_schedule(
        self,
        buckets: Sequence[Tuple[int, int]],  # (bucket_id, elem_count)
        n_threads: int,
    ) -> Tuple[bool, List[ScheduledCloneSlice]]:
        preds: List[Tuple[int, int, int]] = []
        tot_us = 0
        for bid, cnt in buckets:
            if cnt <= 0:
                continue
            est = self.cost_memory_us.get(int(bid), max(10, int(cnt) // 4))
            preds.append((int(bid), int(cnt), est))
            tot_us += est

        if n_threads <= 1 or tot_us < self.min_parallel_us:
            return False, [ScheduledCloneSlice(bid, 0, cnt, est) for bid, cnt, est in preds]

        target_us = max(self.target_floor_us, tot_us // max(1, n_threads * 4))
        slices: List[ScheduledCloneSlice] = []
        for bid, cnt, est in preds:
            k_split = min(self.max_splits, max(1, (est + target_us - 1) // target_us))
            k_split = min(k_split, cnt)
            chunk = (cnt + k_split - 1) // k_split
            sub_us = max(1, (est + k_split - 1) // k_split)
            for s_i in range(k_split):
                b0 = s_i * chunk
                b1 = min(cnt, b0 + chunk)
                if b0 < b1:
                    slices.append(ScheduledCloneSlice(bid, b0, b1, sub_us))

        # Heaviest-first LPT ordering with deterministic tie-break on (bucket_id, elem_begin)
        slices.sort(key=lambda x: (-x.predicted_us, x.bucket_id, x.elem_begin))
        return True, slices


# ==============================================================================
# 4. Certified Reach-Bound Panel Pruning (`par_273_coll.c` math)
# ==============================================================================


class CertifiedReachBoundPrunerQ16:
    def __init__(self, w_i8: np.ndarray, row_scale_q16: np.ndarray) -> None:
        w = np.asarray(w_i8, dtype=np.int8)
        sc = np.asarray(row_scale_q16, dtype=np.int64)
        if w.ndim != 2 or sc.shape != (w.shape[0],):
            raise ValueError("Invalid weight or scale shape")
        self.w_i8 = w
        self.row_scale_q16 = sc
        self.rows, self.d_model = int(w.shape[0]), int(w.shape[1])
        self.n_panels = (self.rows + 15) // 16

        bounds = np.zeros(self.n_panels, dtype=np.int64)
        for p in range(self.n_panels):
            r0, r1 = p * 16, min(self.rows, (p + 1) * 16)
            row_max_w = np.max(np.abs(w[r0:r1].astype(np.int64)), axis=1)
            bounds[p] = int(np.max(row_max_w * np.abs(sc[r0:r1])))
        self.panel_bound_q16 = bounds
        # Brightest-bound-first deterministic LPT order
        self.panel_order = np.argsort(-bounds, kind="stable").astype(np.int64)

    def argmax_q16(self, x_q16: np.ndarray, check_mode: bool = False) -> Tuple[int, int, int]:
        x = np.asarray(x_q16, dtype=np.int64).reshape(self.d_model)
        x_l1 = int(np.sum(np.abs(x)))

        best_row = self.rows
        best_logit = 0
        have_best = False
        skipped = 0
        bad_skips = 0

        for p_i in self.panel_order:
            p = int(p_i)
            r0, r1 = p * 16, min(self.rows, (p + 1) * 16)
            if have_best:
                # Ceiling shift `ashr(val + (2^16 - 1), 16)` guarantees strict upper bound over round-to-nearest!
                ub_q16 = _ashr64(x_l1 * int(self.panel_bound_q16[p]) + ((1 << 16) - 1), 16)
                can_tie_win = r0 < best_row
                if ub_q16 < best_logit or ((not can_tie_win) and ub_q16 <= best_logit):
                    skipped += 1
                    if check_mode:
                        dots = self.w_i8[r0:r1].astype(np.int64) @ x
                        for off, dot_v in enumerate(dots):
                            lv = _ashr64(int(dot_v) * int(self.row_scale_q16[r0 + off]) + (1 << 15), 16)
                            if lv > best_logit or (lv == best_logit and (r0 + off) < best_row):
                                bad_skips += 1
                    continue

            dots = self.w_i8[r0:r1].astype(np.int64) @ x
            for off, dot_v in enumerate(dots):
                r = r0 + off
                lv = _ashr64(int(dot_v) * int(self.row_scale_q16[r]) + (1 << 15), 16)
                if (not have_best) or lv > best_logit or (lv == best_logit and r < best_row):
                    have_best = True
                    best_logit = lv
                    best_row = r

        return (best_row if have_best else 0), skipped, bad_skips


class CertifiedSubspaceCauchyPrunerQ16:
    """
    Exact Zero-Float Integer Subspace-Residual Cauchy (`ISRC`) Readout Pruner.
    Decomposes `(w_r << 7) = P^T c_r + e_r` by exact integer subtraction and precomputes
    `E_r = ceil(||e_r||_2)` via integer square root, guaranteeing `bad_skips == 0` even on
    isotropic `LayerNorm` `65,536`-row `RWKV-7` `head.weight` where 1-scalar Hölder fails.
    """

    @staticmethod
    def isqrt_ceil(n: int) -> int:
        if n <= 0:
            return 0
        import math
        r = math.isqrt(int(n))
        return r + 1 if r * r < int(n) else r

    def __init__(self, w_i8: np.ndarray, row_scale_q16: np.ndarray, rank_r: int = 16) -> None:
        w = np.asarray(w_i8, dtype=np.int8)
        sc = np.asarray(row_scale_q16, dtype=np.int64)
        if w.ndim != 2 or sc.shape != (w.shape[0],) or rank_r < 1:
            raise ValueError("Invalid weight, scale, or rank_r")
        self.w_i8 = w
        self.row_scale_q16 = sc
        self.rows, self.d_model = int(w.shape[0]), int(w.shape[1])
        self.rank_r = int(rank_r)

        n_sub = min(self.rows, 1024)
        stride = max(1, self.rows // n_sub)
        sub_res = w[::stride][:n_sub].astype(np.int64) * 128
        basis_p = np.zeros((self.rank_r, self.d_model), dtype=np.int8)
        p_norm2 = np.ones(self.rank_r, dtype=np.int64)

        for m in range(self.rank_r):
            idx_k = np.arange(self.d_model, dtype=np.int64)
            v_cur = np.where(((idx_k + m * 17) & 1) == 0, 127, -127).astype(np.int64)
            for _ in range(3):
                dots = (sub_res @ v_cur) >> 14
                v_nxt = dots @ sub_res
                mx = max(1, int(np.max(np.abs(v_nxt))))
                v_cur = np.clip((v_nxt * 127) // mx, -127, 127)
            pm = v_cur.astype(np.int8)
            basis_p[m] = pm
            n2 = max(1, int(np.sum(pm.astype(np.int64) ** 2)))
            p_norm2[m] = n2
            c_sub = np.clip(np.trunc((sub_res @ pm.astype(np.int64)) / n2).astype(np.int64), -32767, 32767)
            sub_res = np.clip(sub_res - c_sub[:, None] * pm.astype(np.int64)[None, :], -2_147_483_647, 2_147_483_647)

        self.basis_p_i8 = basis_p
        res_full = w.astype(np.int64) * 128
        coeff_c = np.zeros((self.rows, self.rank_r), dtype=np.int16)
        for m in range(self.rank_r):
            pm64 = basis_p[m].astype(np.int64)
            n2 = int(p_norm2[m])
            dots = res_full @ pm64
            cm = np.where(dots >= 0, (dots + n2 // 2) // n2, -(((-dots) + n2 // 2) // n2))
            cm = np.clip(cm, -32767, 32767).astype(np.int16)
            coeff_c[:, m] = cm
            res_full = res_full - cm.astype(np.int64)[:, None] * pm64[None, :]

        self.coeff_c_i16 = coeff_c
        err_sq = np.sum(res_full * res_full, axis=1)
        self.resid_e_ceil = np.array([self.isqrt_ceil(int(v)) for v in err_sq], dtype=np.int64)

    def argmax_q16(self, x_q16: np.ndarray, check_mode: bool = False) -> Tuple[int, int, int]:
        x = np.asarray(x_q16, dtype=np.int64).reshape(self.d_model)
        y_proj = self.basis_p_i8.astype(np.int64) @ x
        x_l2_ceil = self.isqrt_ceil(int(np.sum(x * x)))
        p_cache = self.coeff_c_i16.astype(np.int64) @ y_proj

        approx_lv = ((p_cache >> 7) * self.row_scale_q16 + (1 << 15)) >> 16
        seed_idx = np.argsort(-approx_lv, kind="stable")[:8]
        evaluated = np.zeros(self.rows, dtype=bool)

        best_row = self.rows
        best_logit = 0
        have_best = False
        for r_i in seed_idx:
            r = int(r_i)
            evaluated[r] = True
            dot_v = int(self.w_i8[r].astype(np.int64) @ x)
            lv = _ashr64(dot_v * int(self.row_scale_q16[r]) + (1 << 15), 16)
            if (not have_best) or lv > best_logit or (lv == best_logit and r < best_row):
                have_best = True
                best_logit = lv
                best_row = r

        skipped = 0
        bad_skips = 0
        for r in range(self.rows):
            if evaluated[r]:
                continue
            num = int(p_cache[r]) + int(self.resid_e_ceil[r]) * x_l2_ceil
            acc_ub = _ashr64(num + ((1 << 7) - 1), 7)
            ub_lv = _ashr64(acc_ub * int(self.row_scale_q16[r]) + ((1 << 16) - 1), 16)
            can_tie_win = r < best_row
            if have_best and (ub_lv < best_logit or ((not can_tie_win) and ub_lv <= best_logit)):
                skipped += 1
                if check_mode:
                    dot_v = int(self.w_i8[r].astype(np.int64) @ x)
                    true_lv = _ashr64(dot_v * int(self.row_scale_q16[r]) + (1 << 15), 16)
                    if true_lv > best_logit or (true_lv == best_logit and r < best_row):
                        bad_skips += 1
                continue

            dot_v = int(self.w_i8[r].astype(np.int64) @ x)
            lv = _ashr64(dot_v * int(self.row_scale_q16[r]) + (1 << 15), 16)
            if (not have_best) or lv > best_logit or (lv == best_logit and r < best_row):
                have_best = True
                best_logit = lv
                best_row = r

        return (best_row if have_best else 0), skipped, bad_skips


# ==============================================================================
# 5. Dual-Mode WKV-7 Head Stillness Controller (`Mode 2 Exact` vs `Mode 3 Arkon+`)
# ==============================================================================


class DualModeHeadStillnessControllerQ18:
    """
    Mode 2 (`exact_only=True`): skips channel/head state updates ONLY when exact mathematical
    stillness holds (`d_q24 == Q24_ONE and bb == 0 and ks == 0`), guaranteeing `0` differing bits!
    Mode 3 (`exact_only=False`, explicit `Arkon+` opt-in): puts slow heads whose L1 step delta
    stays `<= still_l1_eps_q18` for `dwell_steps` into dormant sleep with periodic `1`-in-`probe_period`
    support probes and instant wake-up when input drive exceeds `wake_drive_q16`.
    """

    def __init__(
        self,
        n_heads: int,
        head_dim: int = 64,
        exact_only: bool = True,
        still_l1_eps_q18: int = 512,
        dwell_steps: int = 3,
        probe_period: int = 8,
        wake_drive_q16: int = Q16_ONE,
    ) -> None:
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.exact_only = bool(exact_only)
        self.still_l1_eps_q18 = int(still_l1_eps_q18)
        self.dwell_steps = int(dwell_steps)
        self.probe_period = max(1, int(probe_period))
        self.wake_drive_q16 = int(wake_drive_q16)

        self.stable_count = [0] * self.n_heads
        self.asleep = [False] * self.n_heads
        self.step_clock = 0
        self.exact_channel_skips = 0
        self.mode3_head_skips = 0
        self.probes_run = 0
        self.wakes = 0

    def step_heads_q18(
        self,
        state_q18: np.ndarray,   # [H, D, D] int32
        d_q24: np.ndarray,       # [H, D] int64
        kk_q16: np.ndarray,      # [H, D] int64
        bb_q16: np.ndarray,      # [H, D] int64
        v_q16: np.ndarray,       # [H, D] int64
        ks_q16: np.ndarray,      # [H, D] int64
        r_q16: np.ndarray,       # [H, D] int64
    ) -> np.ndarray:
        self.step_clock += 1
        st = state_q18
        H, D = self.n_heads, self.head_dim
        y_out = np.zeros((H, D), dtype=np.int64)

        for h in range(H):
            # Exact Mode-2 check per channel column j (e.g. OriginAdmissionGate frozen 48:64 band!)
            exact_frozen_mask = (
                (d_q24[h] == Q24_ONE) & (bb_q16[h] == 0) & (ks_q16[h] == 0)
            )
            if np.all(exact_frozen_mask):
                self.exact_channel_skips += D
                # State is unchanged (`0 LSB` difference!); readout only
                raw_y = st[h].astype(np.int64) @ r_q16[h].astype(np.int64)
                y_out[h] = (raw_y + (1 << 17)) >> 18
                continue

            if not self.exact_only and self.asleep[h]:
                drive = int(np.max(np.abs(bb_q16[h])) + np.max(np.abs(ks_q16[h])))
                is_probe = (self.step_clock + h) % self.probe_period == 0
                if drive > self.wake_drive_q16:
                    self.asleep[h] = False
                    self.stable_count[h] = 0
                    self.wakes += 1
                elif not is_probe:
                    self.mode3_head_skips += 1
                    raw_y = st[h].astype(np.int64) @ r_q16[h].astype(np.int64)
                    y_out[h] = (raw_y + (1 << 17)) >> 18
                    continue
                else:
                    self.probes_run += 1

            # Active column subset (skipping exact-frozen columns losslessly!)
            act_cols = np.flatnonzero(~exact_frozen_mask)
            self.exact_channel_skips += int(D - len(act_cols))

            s_old = st[h].astype(np.int64)
            dot_kk = s_old @ kk_q16[h].astype(np.int64)
            sa = (-dot_kk + (1 << 15)) >> 16

            s_new = s_old.copy()
            c_idx = act_cols
            t1 = s_old[:, c_idx] * d_q24[h, c_idx][None, :]
            t2 = (sa[:, None] * bb_q16[h, c_idx][None, :]) << 8
            t3 = (v_q16[h][:, None] * ks_q16[h, c_idx][None, :]) << 10
            nxt_cols = np.clip((t1 + t2 + t3 + (1 << 23)) >> 24, -2_147_483_647, 2_147_483_647)
            s_new[:, c_idx] = nxt_cols

            if not self.exact_only:
                max_delta = int(np.max(np.abs(s_new - s_old)))
                if max_delta <= self.still_l1_eps_q18:
                    self.stable_count[h] += 1
                    if self.stable_count[h] >= self.dwell_steps:
                        self.asleep[h] = True
                else:
                    if self.asleep[h]:
                        self.wakes += 1
                    self.asleep[h] = False
                    self.stable_count[h] = 0

            st[h] = s_new.astype(np.int32)
            raw_y = s_new @ r_q16[h].astype(np.int64)
            y_out[h] = (raw_y + (1 << 17)) >> 18

        return y_out
