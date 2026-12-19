//! Pure-integer (`Q14.18` / `Q16`, `0` floating-point ops, `#![forbid(unsafe_code)]`)
//! CPU & Agentic Acceleration Subsystems for `arkond`:
//!   1. `BayesianSpecDepthControllerQ18`: Online `Beta` positional survival estimator & integer
//!      latency model `V(K) = E[1 + accepted(K)] / T(K)` for `ROSA-256` burst drafting.
//!   2. `DivergenceSigArkdbPool`: `4`-token divergence-signature mutation classifier and
//!      `Value = P(hit | kind) * saved_tokens` checkpoint eviction pool for `16.50 MiB` `.arkdb` states.
//!   3. `OovGuardedShortlistHeadQ16`: Fast shortlist (`K_short << V`) draft readout head with
//!      UTF-8 non-ASCII / Cyrillic script guard, recent-OOV guard, and Top-1/Top-2 margin fallback.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub const Q18_ONE: i64 = 1 << 18;
pub const Q16_ONE: i64 = 1 << 16;

// ============================================================================
// 1. Pure-Integer `Q14.18` Bayesian Speculation Depth Controller
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthDecisionQ18 {
    pub chosen_depth: usize,
    pub value_tok_per_s_q18: i64,
    pub expected_tokens_q18: i64,
    pub estimated_cost_us: u64,
    pub explored: bool,
}

#[derive(Clone, Debug)]
pub struct BayesianSpecDepthControllerQ18 {
    pub candidate_depths: Vec<usize>,
    pub max_depth: usize,
    pub alpha_q18: Vec<i64>,
    pub beta_q18: Vec<i64>,
    pub cost_us: Vec<u64>,
    pub decay_num: i64,
    pub decay_den: i64,
    pub switch_margin_pct: i64,
    pub cooldown_steps: usize,
    pub explore_period: usize,
    pub current_depth: usize,
    cooldown_left: usize,
    step_idx: usize,
    explore_cursor: usize,
}

impl BayesianSpecDepthControllerQ18 {
    pub fn new_default(base_step_cost_us: u64, per_draft_verify_cost_us: u64) -> Self {
        let candidate_depths = vec![0usize, 2, 4, 8, 12, 16];
        let max_depth = 16usize;
        let mut cost_us = vec![base_step_cost_us.max(1); max_depth + 1];
        for d in 0..=max_depth {
            cost_us[d] = (base_step_cost_us + (d as u64) * per_draft_verify_cost_us).max(1);
        }
        Self {
            candidate_depths,
            max_depth,
            alpha_q18: vec![3 * Q18_ONE; max_depth],
            beta_q18: vec![2 * Q18_ONE; max_depth],
            cost_us,
            decay_num: 7,
            decay_den: 8,
            switch_margin_pct: 5,
            cooldown_steps: 1,
            explore_period: 16,
            current_depth: 4,
            cooldown_left: 0,
            step_idx: 0,
            explore_cursor: 0,
        }
    }

    #[inline]
    pub fn positional_accept_prob_q18(&self, pos: usize) -> i64 {
        let a = self.alpha_q18[pos] as i128;
        let b = self.beta_q18[pos] as i128;
        let tot = (a + b).max(1);
        (((a * (Q18_ONE as i128)) + (tot >> 1)) / tot) as i64
    }

    pub fn expected_tokens_q18(&self, depth: usize) -> i64 {
        let d_lim = depth.min(self.max_depth);
        let mut exp_q18: i64 = Q18_ONE;
        let mut surv_q18: i64 = Q18_ONE;
        for pos in 0..d_lim {
            let p_q18 = self.positional_accept_prob_q18(pos) as i128;
            surv_q18 = ((((surv_q18 as i128) * p_q18) + ((Q18_ONE as i128) >> 1)) >> 18) as i64;
            exp_q18 += surv_q18;
        }
        exp_q18
    }

    #[inline]
    pub fn value_tok_per_s_q18(&self, depth: usize) -> i64 {
        let d_lim = depth.min(self.max_depth);
        let exp_q18 = self.expected_tokens_q18(d_lim) as i128;
        let c_us = (self.cost_us[d_lim].max(1)) as i128;
        (((exp_q18 * 1_000_000i128) + (c_us >> 1)) / c_us) as i64
    }

    pub fn select_depth(&mut self, allow_explore: bool) -> DepthDecisionQ18 {
        self.step_idx += 1;
        if allow_explore && self.explore_period > 0 && (self.step_idx % self.explore_period == 0) {
            let non_cur: Vec<usize> = self
                .candidate_depths
                .iter()
                .copied()
                .filter(|&d| d != self.current_depth)
                .collect();
            if !non_cur.is_empty() {
                let d_exp = non_cur[self.explore_cursor % non_cur.len()];
                self.explore_cursor += 1;
                return DepthDecisionQ18 {
                    chosen_depth: d_exp,
                    value_tok_per_s_q18: self.value_tok_per_s_q18(d_exp),
                    expected_tokens_q18: self.expected_tokens_q18(d_exp),
                    estimated_cost_us: self.cost_us[d_exp],
                    explored: true,
                };
            }
        }

        let cur_v = self.value_tok_per_s_q18(self.current_depth);
        let mut best_d = self.current_depth;
        let mut best_v = cur_v;
        for &d in &self.candidate_depths {
            let v = self.value_tok_per_s_q18(d);
            if v > best_v {
                best_v = v;
                best_d = d;
            }
        }

        if best_d != self.current_depth {
            if self.cooldown_left > 0 {
                self.cooldown_left -= 1;
                best_d = self.current_depth;
                best_v = cur_v;
            } else {
                let req_v = ((cur_v as i128) * ((100 + self.switch_margin_pct) as i128) / 100) as i64;
                if best_v >= req_v {
                    self.current_depth = best_d;
                    self.cooldown_left = self.cooldown_steps;
                } else {
                    best_d = self.current_depth;
                    best_v = cur_v;
                }
            }
        } else if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
        }

        DepthDecisionQ18 {
            chosen_depth: best_d,
            value_tok_per_s_q18: best_v,
            expected_tokens_q18: self.expected_tokens_q18(best_d),
            estimated_cost_us: self.cost_us[best_d],
            explored: false,
        }
    }

    pub fn observe_outcome(&mut self, drafted_len: usize, accepted_len: usize, elapsed_us: Option<u64>) {
        let d_len = drafted_len.min(self.max_depth);
        let a_len = accepted_len.min(d_len);
        let obs_upto = d_len.min(a_len + 1);
        let min_floor = Q18_ONE >> 3;

        let den128 = (self.decay_den as i128).max(1);
        for pos in 0..obs_upto {
            let a = (((self.alpha_q18[pos] as i128) * (self.decay_num as i128)) / den128) as i64;
            let b = (((self.beta_q18[pos] as i128) * (self.decay_num as i128)) / den128) as i64;
            self.alpha_q18[pos] = a.max(min_floor);
            self.beta_q18[pos] = b.max(min_floor);
            if pos < a_len {
                self.alpha_q18[pos] = self.alpha_q18[pos].saturating_add(Q18_ONE);
            } else {
                self.beta_q18[pos] = self.beta_q18[pos].saturating_add(Q18_ONE);
            }
        }

        if let Some(obs_c) = elapsed_us {
            let old_c = self.cost_us[d_len] as u128;
            let nxt_c = ((7 * old_c + (obs_c.max(1) as u128) + 4) >> 3).max(1) as u64;
            self.cost_us[d_len] = nxt_c;
        }
    }

    /// Zero-neural-cost counterfactual `pos=0` feedback when `chosen_depth == 0`:
    /// `ROSA-256` suffix-link lookup in CPU RAM (`< 0.5 us`) predicts 1 shadow token `d_0`
    /// before the regular `B=1` target step, and compares `d_0 == y_0` afterward (`0` extra
    /// neural verification tokens), eliminating the `K=0` bandit blind spot on `prose -> code` shifts.
    pub fn observe_shadow_pos0(&mut self, pos0_hit: bool) {
        let min_floor = Q18_ONE >> 3;
        let den128 = (self.decay_den as i128).max(1);
        let a = (((self.alpha_q18[0] as i128) * (self.decay_num as i128)) / den128) as i64;
        let b = (((self.beta_q18[0] as i128) * (self.decay_num as i128)) / den128) as i64;
        self.alpha_q18[0] = a.max(min_floor);
        self.beta_q18[0] = b.max(min_floor);
        if pos0_hit {
            self.alpha_q18[0] = self.alpha_q18[0].saturating_add(Q18_ONE);
        } else {
            self.beta_q18[0] = self.beta_q18[0].saturating_add(Q18_ONE);
        }
    }
}

// ============================================================================
// 2. `4`-Token Divergence-Signature `.arkdb` Checkpoint Pool (`Value` Eviction)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceKind {
    Append = 0,
    ToolSplice = 1,
    MiddleEdit = 2,
    TransientQuery = 3,
    ColdMiss = 4,
}

#[derive(Clone, Debug)]
pub struct ArkdbSigCheckpoint {
    pub slot_id: String,
    pub tokens: Vec<u32>,
    pub state_digest64: u64,
    pub kind: DivergenceKind,
    pub created_step: u64,
    pub last_hit_step: u64,
    pub hits: u64,
}

#[derive(Clone, Debug)]
pub struct ArkdbResumeHit {
    pub matched_slot_id: Option<String>,
    pub lcp_tokens_reused: usize,
    pub tail_tokens_to_prefill: usize,
    pub kind: DivergenceKind,
    pub signature_4tok: [i32; 4],
}

pub struct DivergenceSigArkdbPool {
    pub max_slots: usize,
    pub min_checkpoint_tokens: usize,
    pub slots: Vec<ArkdbSigCheckpoint>,
    step: u64,
    kind_alpha_q18: [i64; 4],
    kind_beta_q18: [i64; 4],
}

impl DivergenceSigArkdbPool {
    pub fn new(max_slots: usize, min_checkpoint_tokens: usize) -> Self {
        Self {
            max_slots: max_slots.max(1),
            min_checkpoint_tokens,
            slots: Vec::with_capacity(max_slots.max(1)),
            step: 0,
            kind_alpha_q18: [6 * Q18_ONE, 5 * Q18_ONE, 3 * Q18_ONE, Q18_ONE],
            kind_beta_q18: [2 * Q18_ONE, 2 * Q18_ONE, 3 * Q18_ONE, 5 * Q18_ONE],
        }
    }

    pub fn classify_divergence(prev: &[u32], cur: &[u32]) -> (usize, DivergenceKind, [i32; 4]) {
        let n_min = prev.len().min(cur.len());
        let mut lcp = 0usize;
        while lcp < n_min && prev[lcp] == cur[lcp] {
            lcp += 1;
        }
        let t_a = if lcp >= 2 { prev[lcp - 2] as i32 } else { -1 };
        let t_b = if lcp >= 1 { prev[lcp - 1] as i32 } else { -1 };
        let old_d = if lcp < prev.len() { prev[lcp] as i32 } else { -1 };
        let new_d = if lcp < cur.len() { cur[lcp] as i32 } else { -1 };
        let kind = if lcp == prev.len() && cur.len() >= prev.len() {
            DivergenceKind::Append
        } else if !prev.is_empty() && (prev.len() - lcp) <= 8 && cur.len() > lcp + 8 {
            DivergenceKind::ToolSplice
        } else if lcp >= 8usize.max(prev.len() / 3) {
            DivergenceKind::MiddleEdit
        } else {
            DivergenceKind::TransientQuery
        };
        (lcp, kind, [t_a, t_b, old_d, new_d])
    }

    #[inline]
    pub fn kind_hit_prob_q18(&self, kind: DivergenceKind) -> i64 {
        let idx = (kind as usize).min(3);
        let a = self.kind_alpha_q18[idx] as i128;
        let b = self.kind_beta_q18[idx] as i128;
        let tot = (a + b).max(1);
        (((a * (Q18_ONE as i128)) + (tot >> 1)) / tot) as i64
    }

    #[inline]
    pub fn slot_value_score(&self, ent: &ArkdbSigCheckpoint) -> i128 {
        let p_q18 = self.kind_hit_prob_q18(ent.kind) as i128;
        let saved = ent.tokens.len() as i128;
        let hits_mult = (1 + ent.hits) as i128;
        let age = self.step.saturating_sub(ent.last_hit_step).min(15) as i128;
        ((p_q18 * saved * hits_mult) >> 10) + (16 - age)
    }

    pub fn lookup_best_resume(&mut self, prompt: &[u32]) -> ArkdbResumeHit {
        self.step += 1;
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = 0usize;
        let mut best_kind = DivergenceKind::TransientQuery;
        let mut best_sig = [-1i32; 4];

        for (i, ent) in self.slots.iter().enumerate() {
            if ent.tokens.len() <= prompt.len()
                && ent.tokens.len() > best_lcp
                && prompt[..ent.tokens.len()] == ent.tokens[..]
            {
                best_lcp = ent.tokens.len();
                best_idx = Some(i);
                let (_, k, s) = Self::classify_divergence(&ent.tokens, prompt);
                best_kind = k;
                best_sig = s;
            }
        }

        if let Some(bi) = best_idx {
            let k_idx = (self.slots[bi].kind as usize).min(3);
            self.slots[bi].hits += 1;
            self.slots[bi].last_hit_step = self.step;
            self.kind_alpha_q18[k_idx] += Q18_ONE;
            return ArkdbResumeHit {
                matched_slot_id: Some(self.slots[bi].slot_id.clone()),
                lcp_tokens_reused: best_lcp,
                tail_tokens_to_prefill: prompt.len() - best_lcp,
                kind: best_kind,
                signature_4tok: best_sig,
            };
        }

        let cur_step = self.step;
        for ent in &self.slots {
            if ent.hits == 0 && cur_step.saturating_sub(ent.created_step) >= 2 {
                let k_idx = (ent.kind as usize).min(3);
                self.kind_beta_q18[k_idx] += Q18_ONE >> 2;
            }
        }

        ArkdbResumeHit {
            matched_slot_id: None,
            lcp_tokens_reused: 0,
            tail_tokens_to_prefill: prompt.len(),
            kind: DivergenceKind::ColdMiss,
            signature_4tok: [-1; 4],
        }
    }

    pub fn store_checkpoint(
        &mut self,
        slot_id: &str,
        tokens: &[u32],
        state_digest64: u64,
        kind: DivergenceKind,
    ) -> Option<String> {
        if tokens.len() < self.min_checkpoint_tokens {
            return None;
        }
        if let Some(pos) = self.slots.iter().position(|e| e.slot_id == slot_id) {
            self.slots[pos].tokens = tokens.to_vec();
            self.slots[pos].state_digest64 = state_digest64;
            self.slots[pos].kind = kind;
            self.slots[pos].last_hit_step = self.step;
            return None;
        }

        let mut evicted: Option<String> = None;
        if self.slots.len() >= self.max_slots {
            let mut vic_idx = 0usize;
            let mut vic_score = self.slot_value_score(&self.slots[0]);
            let mut vic_step = self.slots[0].last_hit_step;
            for i in 1..self.slots.len() {
                let sc = self.slot_value_score(&self.slots[i]);
                let st = self.slots[i].last_hit_step;
                if sc < vic_score || (sc == vic_score && st < vic_step) {
                    vic_idx = i;
                    vic_score = sc;
                    vic_step = st;
                }
            }
            evicted = Some(self.slots.remove(vic_idx).slot_id);
        }

        self.slots.push(ArkdbSigCheckpoint {
            slot_id: slot_id.to_string(),
            tokens: tokens.to_vec(),
            state_digest64,
            kind,
            created_step: self.step,
            last_hit_step: self.step,
            hits: 0,
        });
        evicted
    }
}

// ============================================================================
// 3. `OOV`-Guarded Shortlist Draft Readout Head (`Q16`, Zero-Float, ARM64-Safe)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ShortlistEvalOut {
    pub pred_token_id: usize,
    pub used_full_vocab_fallback: bool,
    pub rows_evaluated: usize,
    pub top1_margin_q16: i64,
}

pub struct OovGuardedShortlistHeadQ16 {
    pub vocab_size: usize,
    pub d_model: usize,
    pub shortlist_ids: Vec<usize>,
    pub shortlist_bitmap: Vec<u64>,
    pub min_margin_q16: i64,
    pub max_non_ascii_permille: usize,
}

impl OovGuardedShortlistHeadQ16 {
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        shortlist_ids: Vec<usize>,
        min_margin_q16: i64,
        max_non_ascii_permille: usize,
    ) -> Self {
        let words = (vocab_size + 63) / 64;
        let mut bitmap = vec![0u64; words.max(1)];
        for &tid in &shortlist_ids {
            if tid < vocab_size {
                bitmap[tid >> 6] |= 1u64 << (tid & 63);
            }
        }
        Self {
            vocab_size,
            d_model,
            shortlist_ids,
            shortlist_bitmap: bitmap,
            min_margin_q16,
            max_non_ascii_permille,
        }
    }

    #[inline]
    pub fn in_shortlist(&self, tid: usize) -> bool {
        if tid >= self.vocab_size {
            return false;
        }
        ((self.shortlist_bitmap[tid >> 6] >> (tid & 63)) & 1) != 0
    }

    #[inline]
    fn dot_row_q16(w_row: &[i16], x_q16: &[i64]) -> i64 {
        let mut acc: i128 = 0;
        for j in 0..w_row.len() {
            acc += (w_row[j] as i128) * (x_q16[j] as i128);
        }
        (acc >> 16) as i64
    }

    fn eval_full(&self, full_head_q16: &[i16], x_q16: &[i64], extra_rows: usize) -> ShortlistEvalOut {
        let d = self.d_model;
        let v0 = Self::dot_row_q16(&full_head_q16[0..d], x_q16);
        let v1 = Self::dot_row_q16(&full_head_q16[d..2 * d], x_q16);
        let (mut best_id, mut best_v, mut second_v) = if v0 >= v1 {
            (0usize, v0, v1)
        } else {
            (1usize, v1, v0)
        };
        for r in 2..self.vocab_size {
            let lv = Self::dot_row_q16(&full_head_q16[r * d..(r + 1) * d], x_q16);
            if lv > best_v {
                second_v = best_v;
                best_v = lv;
                best_id = r;
            } else if lv > second_v {
                second_v = lv;
            }
        }
        ShortlistEvalOut {
            pred_token_id: best_id,
            used_full_vocab_fallback: true,
            rows_evaluated: self.vocab_size + extra_rows,
            top1_margin_q16: best_v.saturating_sub(second_v),
        }
    }

    pub fn predict_next_token(
        &self,
        full_head_q16: &[i16],
        x_q16: &[i64],
        recent_context_bytes: &[u8],
        recent_token_ids: &[usize],
    ) -> ShortlistEvalOut {
        if !recent_context_bytes.is_empty() {
            let start = recent_context_bytes.len().saturating_sub(64);
            let tail = &recent_context_bytes[start..];
            let non_ascii = tail.iter().filter(|&&b| b >= 0x80).count();
            if (non_ascii * 1000) / tail.len().max(1) > self.max_non_ascii_permille {
                return self.eval_full(full_head_q16, x_q16, 0);
            }
        }

        if !recent_token_ids.is_empty() {
            let start = recent_token_ids.len().saturating_sub(4);
            if recent_token_ids[start..].iter().any(|&tid| !self.in_shortlist(tid)) {
                return self.eval_full(full_head_q16, x_q16, 0);
            }
        }

        let d = self.d_model;
        let id0 = self.shortlist_ids[0];
        let id1 = self.shortlist_ids[1];
        let s0 = Self::dot_row_q16(&full_head_q16[id0 * d..(id0 + 1) * d], x_q16);
        let s1 = Self::dot_row_q16(&full_head_q16[id1 * d..(id1 + 1) * d], x_q16);
        let (mut best_id, mut best_v, mut second_v) = if s0 >= s1 {
            (id0, s0, s1)
        } else {
            (id1, s1, s0)
        };
        for &tid in self.shortlist_ids.iter().skip(2) {
            let lv = Self::dot_row_q16(&full_head_q16[tid * d..(tid + 1) * d], x_q16);
            if lv > best_v {
                second_v = best_v;
                best_v = lv;
                best_id = tid;
            } else if lv > second_v {
                second_v = lv;
            }
        }
        let margin = best_v.saturating_sub(second_v);
        if margin < self.min_margin_q16 {
            return self.eval_full(full_head_q16, x_q16, self.shortlist_ids.len());
        }
        ShortlistEvalOut {
            pred_token_id: best_id,
            used_full_vocab_fallback: false,
            rows_evaluated: self.shortlist_ids.len(),
            top1_margin_q16: margin,
        }
    }
}
