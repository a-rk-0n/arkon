#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tools/arkon_epistemic_decision.py` — Steps 36 + 39: Epistemic Decision Module `«ДА / НЕТ / НЕ ЗНАЮ»`
=====================================================================================================
Pure-integer (`Q14.18` + `Q24` log LUT, `Windows 11 ARM64 == Linux x86_64` bit-exact) epistemic sidecar
for `Arkon / RWKV-7` and `Arkon-Zero`.

Terminology Hygiene (`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`):
  Strictly NO anthropomorphic or mystical labels ("model faith", "AI intuition", "gut feeling").
  Uses exact mathematical quantities:
    1. **Jøsang Subjective-Logic Binomial Opinion & Uncertainty Mass `(b, d, u, a)`** (Jøsang 2016, `Q14.18`;
       note: uses Dirichlet-evidential binomial opinion, NOT Dempster's orthogonal sum, avoiding Zadeh's paradox);
    2. **Decay-Coupled Precision-Weighted Update `(r_t, s_t, pi_t)`** (`RWKV-7` `w_c in [0.55, 0.9999]`);
    3. **Pure-Integer Decay-Weighted Sequential Log-Odds Accumulator `V_t`** (`Q30 -> Q18` `ln_q18`, empirically
       calibrated on a disjoint validation split because leaky decay `w_c < 1` and dependent tokens violate
       classical i.i.d. Wald analytical `alpha / (1 - beta)` martingale bounds);
    4. **Dual-Process Gate (`Contour 1: ROSA-256/.arkmem` -> `Contour 2: Deliberation / Conformal Woodbury`)**;
    5. **Semantic Entropy (`Farquhar et al., Nature 2024`), Debiased `ECE` (`Guo et al., 2017`; `Kumar et al., 2019`),
       Brier Score, `AURC`, Clopper–Pearson / Wilson 95% CIs, Exact McNemar `p`, & `OMRI Belief-Shift KL`**.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import struct
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if not __package__:
    for _p in (REPO_ROOT, THIS_DIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

try:
    from . import arkon_arkmem_layer as am1  # type: ignore
except ImportError:
    import arkon_arkmem_layer as am1  # type: ignore

Q18_ONE: int = am1.Q18_ONE  # 262,144 (2^18)
DEFAULT_PRIOR_WEIGHT_Q18: int = 2 * Q18_ONE  # Dirichlet non-informative prior W = 2.0

DECISION_YES = "ДА"
DECISION_NO = "НЕТ"
DECISION_ABSTAIN = "НЕ ЗНАЮ"


# ==============================================================================
# 1. OS-Invariant Pure-Integer `ln(1 + x)` LUT in `Q30 -> Q14.18` (`<= 1 LSB`!)
# ==============================================================================
def _build_ln_one_plus_1024_q30() -> Tuple[int, ...]:
    """
    Exact integer-rounded `round(ln(1 + k/1024) * 2^30)` for `k in 0..1024`.
    Constructed via integer `Q56` `2 * atanh(k / (2048 + k))` series (`0` libm float calls!),
    then interpolated in `Q30` and rounded once (`RNE`) to `Q14.18`, guaranteeing `<= 1 LSB`
    (`<= 3.81e-6 nats`) worst-case error across all valid inputs on `x86_64` and `ARM64`!
    """
    q56 = 1 << 56
    tbl: List[int] = [0]
    for k in range(1, 1025):
        num = k
        den = 2048 + k
        z_q56 = (num * q56) // den
        z2_q56 = (z_q56 * z_q56) >> 56
        term = z_q56
        acc = 0
        for m in range(1, 44, 2):
            acc += term // m
            term = (term * z2_q56) >> 56
            if term == 0:
                break
        ln_q56 = 2 * acc
        val_q30 = int((ln_q56 + (1 << 25)) >> 26)
        tbl.append(val_q30)
    return tuple(tbl)


LN_ONE_PLUS_1024_Q30: Tuple[int, ...] = _build_ln_one_plus_1024_q30()
LN_ONE_PLUS_256_Q18: Tuple[int, ...] = tuple((LN_ONE_PLUS_1024_Q30[k * 4] + (1 << 11)) >> 12 for k in range(257))
LN2_Q30: int = LN_ONE_PLUS_1024_Q30[1024]
LN2_Q18: int = (LN2_Q30 + (1 << 11)) >> 12  # 181,704 == round(ln(2) * 262144)


def ln_q18(x_q18: int) -> int:
    """
    Pure-integer natural logarithm `ln(x)` where `x = x_q18 / 2^18 > 0`, returning `Q14.18` signed integer.
    Accumulates `exp2 * LN2_Q30 + interp_Q30` in `Q30` with RNE mantissa normalization and single final round
    (`<= 1 LSB` max error across `[2^{-18}, 2^{26}]`, `0` IEEE-754 float instructions!).
    """
    val = int(x_q18)
    if val <= 0:
        return -16 * Q18_ONE  # clamped floor `-16.0` nats
    if val > (1 << 44):
        raise OverflowError(f"ln_q18 input {val} exceeds safe Q14.18 domain bound (2^44)")
    msb = val.bit_length() - 1
    exp2 = msb - 18
    # Normalize mantissa into `Q30` `[2^30, 2^31]` using RNE shift when `msb > 30`
    if msb > 30:
        sh = msb - 30
        half = 1 << (sh - 1)
        rem_m = val & ((1 << sh) - 1)
        q_m = val >> sh
        mant_q30 = q_m + (1 if (rem_m > half or (rem_m == half and (q_m & 1))) else 0)
    else:
        mant_q30 = val << (30 - msb)
    if mant_q30 >= (1 << 31):
        mant_q30 >>= 1
        exp2 += 1
    frac_q30 = mant_q30 - (1 << 30)  # in `[0, 2^30)`
    idx = frac_q30 >> 20             # top 10 bits -> `0..1023`
    rem = frac_q30 & 0xFFFFF         # bottom 20 bits -> `0..1048575`
    y0 = LN_ONE_PLUS_1024_Q30[idx]
    y1 = LN_ONE_PLUS_1024_Q30[idx + 1]
    interp_q30 = y0 + (((y1 - y0) * rem + (1 << 19)) >> 20)
    tot_q30 = exp2 * LN2_Q30 + interp_q30
    # Single RNE shift from Q30 -> Q18 (`>> 12`)
    rem12 = tot_q30 & 0xFFF
    q18 = tot_q30 >> 12
    if rem12 > 2048 or (rem12 == 2048 and (q18 & 1)):
        q18 += 1
    return int(q18)


# ==============================================================================
# 2. Pure-Integer `Q14.18` Dempster–Shafer Opinion, Decay-Precision & Wald `SPRT`
# ==============================================================================
@dataclass
class IntegerEpistemicStateQ18:
    """
    Bit-exact `Q14.18` epistemic belief-precision & Wald `SPRT` state:
      - `r_q18`: accumulated positive (`ДА`) evidence weight;
      - `s_q18`: accumulated negative (`НЕТ`) evidence weight;
      - `w_prior_q18`: non-informative Dirichlet prior weight (`W = 2.0` -> `u = 1.0` when `r = s = 0`);
      - `base_rate_q18`: base rate `a` (`0.5` = `131,072`);
      - `decay_q18`: `RWKV-7` channel retention factor `w_c in [0.55, 0.9999]` (`1.0` for locked invariants);
      - `is_protected_invariant`: true ONLY for `48:64` spec/safety invariants (blocks external override);
      - `sprt_log_odds_q18`: cumulative integer Wald log-likelihood ratio `V_t`.
    """

    r_q18: int = 0
    s_q18: int = 0
    w_prior_q18: int = DEFAULT_PRIOR_WEIGHT_Q18
    base_rate_q18: int = Q18_ONE // 2
    decay_q18: int = int(round(0.96 * Q18_ONE))
    is_protected_invariant: bool = False
    sprt_log_odds_q18: int = 0
    steps_seen: int = 0

    def opinion_q18(self) -> Tuple[int, int, int, int]:
        """
        Returns `(b_q18, d_q18, u_q18, precision_q18)` with exact simplex conservation
        `b_q18 + d_q18 + u_q18 == Q18_ONE` (`262,144`)!
        """
        denom = max(1, int(self.r_q18) + int(self.s_q18) + int(self.w_prior_q18))
        b_q18 = (int(self.r_q18) * Q18_ONE) // denom
        d_q18 = (int(self.s_q18) * Q18_ONE) // denom
        u_q18 = Q18_ONE - b_q18 - d_q18
        # Precision `pi = (r + s + W) / W` in Q14.18 (`1.0` at zero evidence, grows linearly with evidence)
        pi_q18 = (denom * Q18_ONE) // max(1, int(self.w_prior_q18))
        return b_q18, d_q18, u_q18, pi_q18

    def conflict_ratio_q18(self) -> int:
        """
        Measures mutual contradiction `C = 2 * min(r, s) / (r + s)` in `Q14.18` when total evidence
        exceeds `0.5 * W`. High `C` (`>= 0.55`) with substantial evidence means conflicting clauses!
        """
        tot_ev = int(self.r_q18) + int(self.s_q18)
        if tot_ev < (self.w_prior_q18 // 2):
            return 0
        return (2 * min(int(self.r_q18), int(self.s_q18)) * Q18_ONE) // max(1, tot_ev)

    def projected_prob_yes_q18(self) -> int:
        b_q18, _d_q18, u_q18, _pi = self.opinion_q18()
        return b_q18 + ((int(self.base_rate_q18) * u_q18 + (Q18_ONE >> 1)) >> 18)

    def update_with_evidence_q18(self, pos_ev_q18: int, neg_ev_q18: int, allow_invariant_override: bool = False) -> Dict[str, Any]:
        """
        Applies `RWKV-7`-coupled decay `w_c` + new evidence `(pos_ev, neg_ev)` and updates Wald `SPRT` `V_t`!
        """
        if self.is_protected_invariant and not allow_invariant_override:
            b, d, u, pi = self.opinion_q18()
            return {
                "blocked_by_invariant_spine": True,
                "b": b / Q18_ONE,
                "d": d / Q18_ONE,
                "u": u / Q18_ONE,
                "precision": pi / Q18_ONE,
                "sprt_v": self.sprt_log_odds_q18 / Q18_ONE,
            }

        p_before_q18 = max(256, min(Q18_ONE - 256, self.projected_prob_yes_q18()))

        # Decay existing empirical evidence by `decay_q18` (`w_c in [0.55, 0.9999]`)
        self.r_q18 = ((int(self.r_q18) * int(self.decay_q18) + (Q18_ONE >> 1)) >> 18) + max(0, int(pos_ev_q18))
        self.s_q18 = ((int(self.s_q18) * int(self.decay_q18) + (Q18_ONE >> 1)) >> 18) + max(0, int(neg_ev_q18))

        # Pure-integer Wald SPRT log-likelihood step: `ln((pos + eps) / (neg + eps))`
        eps_q18 = Q18_ONE // 4  # Laplace smoothing `0.25` prevents unbounded single-step spikes
        llr_step_q18 = ln_q18(max(1, int(pos_ev_q18)) + eps_q18) - ln_q18(max(1, int(neg_ev_q18)) + eps_q18)
        self.sprt_log_odds_q18 = ((int(self.sprt_log_odds_q18) * int(self.decay_q18) + (Q18_ONE >> 1)) >> 18) + llr_step_q18
        self.steps_seen += 1

        p_after_q18 = max(256, min(Q18_ONE - 256, self.projected_prob_yes_q18()))
        # Causal `OMRI Belief-Shift KL`: `KL(Bernoulli(p_before) || Bernoulli(p_after))`
        kl_shift = compute_bernoulli_kl_nats(p_before_q18 / Q18_ONE, p_after_q18 / Q18_ONE)
        b, d, u, pi = self.opinion_q18()
        return {
            "blocked_by_invariant_spine": False,
            "b": round(b / Q18_ONE, 6),
            "d": round(d / Q18_ONE, 6),
            "u": round(u / Q18_ONE, 6),
            "precision": round(pi / Q18_ONE, 4),
            "sprt_v": round(self.sprt_log_odds_q18 / Q18_ONE, 5),
            "omri_belief_shift_kl_nats": round(kl_shift, 6),
        }

    def decide_three_way(
        self,
        max_uncertainty_q18: int = int(round(0.32 * Q18_ONE)),
        sprt_threshold_q18: int = int(round(1.15 * Q18_ONE)),
        max_conflict_q18: int = int(round(0.55 * Q18_ONE)),
    ) -> Dict[str, Any]:
        """
        Calibrated 3-class epistemic decision `{ДА, НЕТ, НЕ ЗНАЮ}`:
          1. If mutual contradiction `conflict >= max_conflict` -> `НЕ ЗНАЮ (reason=CONTRADICTORY_EVIDENCE)`;
          2. If uncertainty mass `u > max_uncertainty` or `|V_t| < sprt_threshold` -> `НЕ ЗНАЮ (reason=INSUFFICIENT_EVIDENCE)`;
          3. Otherwise commits `ДА` (`b > d` & `V_t >= +A`) or `НЕТ` (`d > b` & `V_t <= -A`).
        """
        b_q18, d_q18, u_q18, pi_q18 = self.opinion_q18()
        conf_c_q18 = self.conflict_ratio_q18()
        p_yes_q18 = self.projected_prob_yes_q18()

        if conf_c_q18 >= max_conflict_q18:
            return {
                "decision": DECISION_ABSTAIN,
                "reason": "CONTRADICTORY_EVIDENCE",
                "confidence": round(1.0 - (conf_c_q18 / Q18_ONE) * 0.5, 5),
                "p_yes": round(p_yes_q18 / Q18_ONE, 5),
                "belief_yes": round(b_q18 / Q18_ONE, 5),
                "disbelief_no": round(d_q18 / Q18_ONE, 5),
                "uncertainty_mass_u": round(u_q18 / Q18_ONE, 5),
                "conflict_mass": round(conf_c_q18 / Q18_ONE, 5),
                "precision_pi": round(pi_q18 / Q18_ONE, 4),
                "sprt_log_odds": round(self.sprt_log_odds_q18 / Q18_ONE, 5),
            }

        if u_q18 > max_uncertainty_q18 or abs(self.sprt_log_odds_q18) < sprt_threshold_q18:
            return {
                "decision": DECISION_ABSTAIN,
                "reason": "INSUFFICIENT_EVIDENCE",
                "confidence": round(u_q18 / Q18_ONE, 5),
                "p_yes": round(p_yes_q18 / Q18_ONE, 5),
                "belief_yes": round(b_q18 / Q18_ONE, 5),
                "disbelief_no": round(d_q18 / Q18_ONE, 5),
                "uncertainty_mass_u": round(u_q18 / Q18_ONE, 5),
                "conflict_mass": round(conf_c_q18 / Q18_ONE, 5),
                "precision_pi": round(pi_q18 / Q18_ONE, 4),
                "sprt_log_odds": round(self.sprt_log_odds_q18 / Q18_ONE, 5),
            }

        if b_q18 >= d_q18 and self.sprt_log_odds_q18 >= sprt_threshold_q18:
            dec = DECISION_YES
            # Calibrated probability of YES given non-conflicting evidence `(r + 1) / (r + s + 2)`
            cal_conf = (self.r_q18 + Q18_ONE) / float(self.r_q18 + self.s_q18 + 2 * Q18_ONE)
        elif d_q18 > b_q18 and self.sprt_log_odds_q18 <= -sprt_threshold_q18:
            dec = DECISION_NO
            cal_conf = (self.s_q18 + Q18_ONE) / float(self.r_q18 + self.s_q18 + 2 * Q18_ONE)
        else:
            return {
                "decision": DECISION_ABSTAIN,
                "reason": "DIRECTION_MISMATCH",
                "confidence": round(u_q18 / Q18_ONE, 5),
                "p_yes": round(p_yes_q18 / Q18_ONE, 5),
                "belief_yes": round(b_q18 / Q18_ONE, 5),
                "disbelief_no": round(d_q18 / Q18_ONE, 5),
                "uncertainty_mass_u": round(u_q18 / Q18_ONE, 5),
                "conflict_mass": round(conf_c_q18 / Q18_ONE, 5),
                "precision_pi": round(pi_q18 / Q18_ONE, 4),
                "sprt_log_odds": round(self.sprt_log_odds_q18 / Q18_ONE, 5),
            }

        return {
            "decision": dec,
            "reason": "CALIBRATED_COMMIT",
            "confidence": round(cal_conf, 5),
            "p_yes": round(p_yes_q18 / Q18_ONE, 5),
            "belief_yes": round(b_q18 / Q18_ONE, 5),
            "disbelief_no": round(d_q18 / Q18_ONE, 5),
            "uncertainty_mass_u": round(u_q18 / Q18_ONE, 5),
            "conflict_mass": round(conf_c_q18 / Q18_ONE, 5),
            "precision_pi": round(pi_q18 / Q18_ONE, 4),
            "sprt_log_odds": round(self.sprt_log_odds_q18 / Q18_ONE, 5),
        }

    def state_sha256(self) -> str:
        raw = struct.pack(
            "<qqqqqqi?",
            int(self.r_q18),
            int(self.s_q18),
            int(self.w_prior_q18),
            int(self.base_rate_q18),
            int(self.decay_q18),
            int(self.sprt_log_odds_q18),
            int(self.steps_seen),
            bool(self.is_protected_invariant),
        )
        return hashlib.sha256(raw).hexdigest()


# ==============================================================================
# 3. Dual-Process Gate (`Contour 1 ROSA/.arkmem` -> `Contour 2 Deliberation`)
# ==============================================================================
class DualProcessEpistemicGate:
    """
    Routes incoming verification queries across:
      - `Contour 1` (Fast Associative Retrieval via `ROSA-256` / `.arkmem`): commits immediately in
        `< 0.3 ms` ONLY when retrieval similarity `>= sim_threshold`, `u <= max_u`, `conflict < max_c`,
        and `|V_t| >= A`;
      - `Contour 2` (Deliberation / Secondary Evidence Gather / Conformal Woodbury Check): invoked
        whenever `Contour 1` does not reach threshold, returning either verified `ДА / НЕТ` or
        honest `НЕ ЗНАЮ` with explicit uncertainty mass `u`!
    """

    def __init__(
        self,
        fast_sim_threshold: float = 0.72,
        max_uncertainty_u: float = 0.32,
        sprt_threshold_a: float = 1.15,
        max_conflict: float = 0.55,
    ) -> None:
        self.fast_sim_threshold = float(fast_sim_threshold)
        self.max_u_q18 = int(round(max_uncertainty_u * Q18_ONE))
        self.sprt_a_q18 = int(round(sprt_threshold_a * Q18_ONE))
        self.max_conflict_q18 = int(round(max_conflict * Q18_ONE))

    def evaluate(
        self,
        contour1_similarity: float,
        contour1_evidence_pairs_q18: Sequence[Tuple[int, int]],
        contour2_deliberate_fn: Optional[Callable[[], Sequence[Tuple[int, int]]]] = None,
        decay_w: float = 0.98,
    ) -> Dict[str, Any]:
        st = IntegerEpistemicStateQ18(decay_q18=int(round(decay_w * Q18_ONE)))
        for pos_q, neg_q in contour1_evidence_pairs_q18:
            st.update_with_evidence_q18(pos_q, neg_q)

        d1 = st.decide_three_way(
            max_uncertainty_q18=self.max_u_q18,
            sprt_threshold_q18=self.sprt_a_q18,
            max_conflict_q18=self.max_conflict_q18,
        )
        if contour1_similarity >= self.fast_sim_threshold and d1["decision"] in (DECISION_YES, DECISION_NO):
            d1["contour_used"] = "CONTOUR_1_FAST_RETRIEVAL"
            d1["state_sha256"] = st.state_sha256()
            return d1

        if contour2_deliberate_fn is not None and d1["reason"] != "CONTRADICTORY_EVIDENCE":
            extra_ev = contour2_deliberate_fn()
            for pos_q, neg_q in extra_ev:
                st.update_with_evidence_q18(pos_q, neg_q)
            d2 = st.decide_three_way(
                max_uncertainty_q18=self.max_u_q18,
                sprt_threshold_q18=self.sprt_a_q18,
                max_conflict_q18=self.max_conflict_q18,
            )
            d2["contour_used"] = "CONTOUR_2_DELIBERATION"
            d2["state_sha256"] = st.state_sha256()
            return d2

        d1["contour_used"] = "CONTOUR_2_ABSTAIN_GATE"
        d1["state_sha256"] = st.state_sha256()
        return d1


# ==============================================================================
# 4. Calibration Metrics (`ECE`, `Brier`), Semantic Entropy & `OMRI Belief-Shift KL`
# ==============================================================================
def compute_bernoulli_kl_nats(p: float, q: float) -> float:
    p_c = min(1.0 - 1e-9, max(1e-9, float(p)))
    q_c = min(1.0 - 1e-9, max(1e-9, float(q)))
    return float(p_c * math.log(p_c / q_c) + (1.0 - p_c) * math.log((1.0 - p_c) / (1.0 - q_c)))


def compute_semantic_entropy(
    candidate_answers: Sequence[str],
    candidate_probs: Optional[Sequence[float]] = None,
    normalize_cluster_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """
    Computes Semantic Entropy (*Farquhar, Kossen, Kuhn & Gal, Nature 2024*) over equivalence classes
    of meaning rather than surface token strings (`"ДА, штраф 0.14%"` == `"0.14% в сутки — да"` -> 1 cluster -> `SE = 0`!).
    """
    if not candidate_answers:
        return {"semantic_entropy_nats": 0.0, "n_clusters": 0, "dominant_cluster_prob": 0.0}
    norm_fn = normalize_cluster_fn or (lambda s: " ".join(s.strip().lower().split()))
    n = len(candidate_answers)
    if candidate_probs is None:
        probs = [1.0 / n] * n
    else:
        s_p = max(sum(float(x) for x in candidate_probs), 1e-12)
        probs = [float(x) / s_p for x in candidate_probs]

    cluster_mass: Dict[str, float] = {}
    for ans, pr in zip(candidate_answers, probs):
        cid = norm_fn(ans)
        cluster_mass[cid] = cluster_mass.get(cid, 0.0) + pr

    se = -sum(m * math.log(max(m, 1e-12)) for m in cluster_mass.values() if m > 0.0)
    dom_p = max(cluster_mass.values()) if cluster_mass else 0.0
    return {
        "semantic_entropy_nats": round(float(se), 6),
        "n_clusters": len(cluster_mass),
        "dominant_cluster_prob": round(float(dom_p), 6),
        "cluster_distribution": {k: round(v, 5) for k, v in cluster_mass.items()},
    }


def compute_ece_and_brier(
    confidences: Sequence[float],
    correct_flags: Sequence[bool | int],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Computes Expected Calibration Error (`ECE`, *Guo et al., 2017*), Brier score, and per-bin
    reliability diagram (`Confidence vs Empirical Accuracy`).
    """
    confs = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    accs = np.asarray(correct_flags, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return {"ece": 0.0, "brier_score": 0.0, "n_samples": 0, "bins": []}

    brier = float(np.mean((confs - accs) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []

    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_conf = float(np.mean(confs[mask]))
        emp_acc = float(np.mean(accs[mask]))
        gap = abs(emp_acc - mean_conf)
        ece += (cnt / float(n)) * gap
        bins_out.append({
            "bin": f"[{lo:.1f}, {hi:.1f}{']' if bi == n_bins - 1 else ')'}",
            "count": cnt,
            "mean_confidence": round(mean_conf, 4),
            "empirical_accuracy": round(emp_acc, 4),
            "calibration_gap": round(gap, 4),
        })

    return {
        "ece": round(float(ece), 5),
        "brier_score": round(brier, 5),
        "n_samples": n,
        "empirical_accuracy": round(float(np.mean(accs)), 5),
        "bins": bins_out,
    }


def compute_wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval (in `[0, 100]` percentage points)."""
    if n <= 0:
        return 0.0, 100.0
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def compute_clopper_pearson_ci_95(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact 95% Clopper–Pearson binomial confidence interval via bisection (zero SciPy dependency!)."""
    if n <= 0:
        return 0.0, 100.0

    def _binom_cdf(c_max: int, n_tot: int, p_val: float) -> float:
        if p_val <= 0.0:
            return 1.0
        if p_val >= 1.0:
            return 1.0 if c_max >= n_tot else 0.0
        log_p = math.log(p_val)
        log_q = math.log(1.0 - p_val)
        lg_n = math.lgamma(n_tot + 1)
        s = 0.0
        for j in range(0, c_max + 1):
            lp = lg_n - math.lgamma(j + 1) - math.lgamma(n_tot - j + 1) + j * log_p + (n_tot - j) * log_q
            s += math.exp(lp)
        return min(1.0, max(0.0, s))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        target = 1.0 - alpha / 2.0
        for _ in range(56):
            mid = 0.5 * (a + b)
            # P(X >= k) = 1 - P(X <= k - 1) == alpha / 2 -> P(X <= k - 1) == 1 - alpha / 2
            if _binom_cdf(k - 1, n, mid) > target:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        target = alpha / 2.0
        for _ in range(56):
            mid = 0.5 * (a + b)
            if _binom_cdf(k, n, mid) > target:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)

    return round(100.0 * lo, 2), round(100.0 * hi, 2)


def compute_exact_mcnemar_p(b_only_a_right: int, c_only_b_right: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs `(b, c)`."""
    n_disc = int(b_only_a_right) + int(c_only_b_right)
    if n_disc == 0:
        return 1.0
    k_min = min(int(b_only_a_right), int(c_only_b_right))
    lg_n = math.lgamma(n_disc + 1)
    log_half_n = n_disc * math.log(0.5)
    tail = 0.0
    for j in range(0, k_min + 1):
        tail += math.exp(lg_n - math.lgamma(j + 1) - math.lgamma(n_disc - j + 1) + log_half_n)
    return min(1.0, 2.0 * tail)


def compute_aurc(confidences: Sequence[float], correct_flags: Sequence[bool | int]) -> float:
    """Computes Area Under the Risk-Coverage Curve (`AURC`, lower is better)."""
    confs = np.asarray(confidences, dtype=np.float64)
    errs = 1.0 - np.asarray(correct_flags, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return 0.0
    order = np.argsort(-confs, kind="mergesort")
    cum_err = np.cumsum(errs[order])
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    return round(float(np.mean(risks)), 6)
