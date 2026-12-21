# Negative Result & Clean-Room Audit of Layerwise `Granite-4.0-H-Tiny` → `4 × RWKV-7 DPLR` Surgery: Exact `0 B` KV-Cache Mechanics vs. Downstream Regression Behind High Local Cosine

**Arkon `v1.0.19` — Flagship Scientific Systems Preprint #15**  
*Self-deposited scientific preprint archived on CERN Zenodo (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**).*  
**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-21`  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Pinned Clean-Room Report `SHA-256` (programmatically asserted `len = 64` hex, 2-space LF):** `35a39cdf74027df16b0236977e1acf52c5f88534c8ce7c0da0964e772eae28d6`

> **Self-Audit Principle (Refutation Published Unedited):** We converted open-weight `ibm-granite/granite-4.0-h-tiny` (`Apache-2.0`, `40` layers: `36` frozen `Mamba-2 + 64-Expert MoE` + `4` `NoPE GQA` attention blocks at `[5, 15, 25, 35]`) into a fully recurrent `0 B` attention KV-cache architecture (`29.1973 MiB` `FP16` total state) on `1 × Tesla T4` (`14912 MiB` VRAM, lossless NVMe paging, `512`-tok chunked prefill, **`2764.89 s`** remote wall). Although **all systems mechanics succeeded** (`O(1)` KV-cache verified measured == analytical, `fast_student_o1_cache_enabled = true`; parity check `max|dlogit| = 0.0547 < 0.25` recorded in the run stdout log, *not* serialized as a numeric JSON field; delta-only post-AdamW cosines `0.988204–0.997452`, scalar min `0.946038` at `L15`, overall range `0.946038–0.997452`), **end-to-end controlled evaluation refutes naive `T=128` layerwise MSE/cosine AdamW surgery**: **`RWKV-7 DPLR` (`25/120`) scored significantly *worse* than the `a_t=0` scalar decay control (`45/120`) on `MQAR-Fuzzy` (`H1` two-sided, reversed direction: `b=15, c=35, p_Holm,7 = 0.0264`, unadjusted `FI_sym = 3`, Holm-adjusted `FI = 1`)**, both distilled arms underperformed the **zero-skip control (`arm0_neg_skip_wo_zero`)** on `Slice D` KL (`0.31838` / `1.52562` vs. `0.04610 nats`) and Python synthesis (Teacher `24/24`, zero-skip `4/24`, scalar `arm1` `0/24 [9/72 UT]`, delta `arm2` `0/24 [22/72 UT]`), and **all `4` layers saw AdamW (`lr = 2.5e-3`) *degrade* the balanced closed-form Ridge cosine fits**.

---

## Abstract

Replacing attention blocks in hybrid state-space transformers with fixed-state recurrences eliminates the `O(N)` attention KV-cache (`8,192 B/tok` in `FP16` for `granite-4.0-h-tiny`), and high delta-layer cosine similarity (`0.988204–0.997452`; scalar `0.946038–0.992529`) is often cited as evidence of faithful transplantation. We perform a specified, balanced (`32`-seq Ridge calibration `x_arr[::2]`, zero-`13`-gram-overlap), five-arm clean-room audit of `tools/arkon_granite4_nope_surgery.py` on `ibm-granite/granite-4.0-h-tiny` (`4` `NoPE GQA` layers `[5, 15, 25, 35]` replaced with `RWKV-7 DPLR` delta blocks vs. scalar decay `a_t = 0`, zero-skip `W_o = 0`, Teacher `O(N)` KV, and an external UTF-8 suffix `rfind` **retrieval control** `arm3`, not a neural model capability):

1. **Systems & Memory Mechanics (Verified):** Fixed `FP16` total state is **`30,615,552 B` (`29.1973 MiB`)** (`0 B` attention KV-cache at any context length). Live `DynamicCache` measurements match analytical `8,192 B/tok` identically (**`4.0, 8.0, 16.0, 32.0 MiB`** at `512, 1,024, 2,048, 4,096` tokens; total-vs-total crossover **`193.5` tok**; student-total vs. teacher-KV-only crossover **`3737.25` tok**). The immutable JSON records `fast_student_o1_cache_enabled = true`; the companion stdout log of the Colab T4 run records the probe value `max|dlogit| = 0.0547` (`< 0.25`).
2. **Primary Finding — Layerwise Cosine Trap & Reversed `H1` (`NR-15 #1, #2`):** On all `4` layers, `200`-step `lr = 2.5e-3` AdamW **degraded** balanced Ridge initialization (e.g., `L15` scalar `0.998414 → 0.946038`, `L35` scalar `0.99888 → 0.966261`, `L35` delta `0.999199 → 0.988204`). On paraphrased **`MQAR-Fuzzy` (`n = 120`, `0` ROSA triggers)**, `RWKV-7 DPLR` scored **`25/120`** (`20.83%`; W95 `[14.53%, 28.95%]`; CP95 `[13.96%, 29.20%]`) (`stale = 0`, `95` off-target/invalid) — **significantly *below* scalar decay `arm1`** at **`45/120`** (`37.50%`; W95 `[29.35%, 46.42%]`; CP95 `[28.83%, 46.80%]`) (`H1` two-sided `RWKV-7 != scalar`, reversed direction: `b=15, c=35, p_exact = 0.0066, p_Holm,7 = 0.0264`, unadjusted `FI_sym = 3`, Holm-adjusted `FI = 1` [`(16,34) → p=0.0153, p_Holm,7=0.0614`]), **not** significantly above zero-skip `20/120` (`H2`: `p_Holm,7 = 0.4244`), and far below Teacher **`95/120`** (`H3`: `b=70, c=0, p_Holm,7 = 1.19e-20`, unadj. `FI = 27`). Note `4/7` two-sided Holm–Bonferroni tests reach `p_Holm,7 < 0.05`: **`H6` favors `RWKV-7` over scalar on `Slice D`, `H4` favors the external `rfind` retrieval control over `NoROSA`, `H1` favors scalar decay, and `H3` favors Teacher**.
3. **Zero-Skip Control Exposes Off-Distribution Drift (`NR-15 #3, #4`):** On `Slice D` (`n = 48`), `RWKV-7 DPLR` outperformed scalar decay (`KL 0.31838` vs. `1.52562 nats`; Top-1 **`42/48`** vs. `10/48`; `H6`: `b=33, c=1, p_Holm,7 = 2.04e-8`, unadj. `FI = 10`), **yet simply zeroing all `4` attention blocks (`arm0_neg_skip_wo_zero`) beat both distilled arms** (`KL 0.04610 nats`, Top-1 **`48/48`**, exploratory `E4` reversed `p_exact = 0.0313`, unadj. `FI_sym = 1`). In consistent arm order (`Teacher → zero-skip → scalar arm1 → delta arm2`), executable Python (`n=24, 72 UT`) scored **`24/24 [72/72 UT] → 4/24 [52/72 UT] → 0/24 [9/72 UT] → 0/24 [22/72 UT]`**.
4. **Pure-Neural `NoROSA` vs. External Retrieval Control (`NR-15 #5`):** On `Exact NIAH` (`n = 36`), Teacher achieved **`32/36 (88.89%)`**, whereas all three pure-neural `0 B` KV arms (`arm0_neg`, `arm1`, `arm2`) scored **`0/36 (0.00%)`** (`E3`: `p_exact = 4.66e-10`, unadj. `FI = 10`). Only the external UTF-8 `rfind` suffix-buffer retrieval control (`arm3`, *not* pure fixed-state neural recall) reached **`36/36 (100.00%)`** (`H4`: `p_Holm,7 = 1.75e-10`, unadj. `FI = 12`; `H5` vs. Teacher: `p_Holm,7 = 0.3750`, NS).

---

## 1. Architecture, Transplant Protocol & Leakage Audits

- **Donor Checkpoint:** `ibm-granite/granite-4.0-h-tiny` (`Apache-2.0`), `40` layers (`36` frozen `Mamba-2 + 64-Expert MoE` + `4` `NoPE GQA` at `[5, 15, 25, 35]`), load wall `163.53 s` (`8`-thread parallel HTTP `Range:` staging).
- **Single-GPU Execution:** `1 × Tesla T4` (`14912 MiB` VRAM), lossless NVMe `safetensors` parameter paging during `FP32` AdamW distillation, `512`-token chunked `use_cache=True` prefill (`fast_student_o1_cache_enabled = True`, parity `max|dlogit| = 0.0547`).
- **Balanced Calibration & Zero `13`-Gram Overlap:** `W_r ← W_q`, `W_k ← repeat_interleave(W_k_gqa, 3)`, `W_v ← repeat_interleave(W_v_gqa, 3)`, `W_o ← W_o_gqa`, balanced `32`-seq Ridge (`x_arr[::2]`: `16` overwrite logs + `16` Python/arch notes), followed by `200` AdamW steps (`lr = 2.5e-3`, `weight_decay = 1e-4`, `batch = 16`, `T = 128`). Word `13`-gram overlaps: `cal_vs_mqar = 0`, `cal_vs_py = 0`, `cal_vs_sliced = 0`.
- **Rounding & Symmetric `FI` Audit (`NR-15 #6`):** `Decimal(ROUND_HALF_UP)` at `2` d.p. for `%`, `W95` *(approximate Wilson score)*, and `CP95` *(exact Clopper–Pearson)*; all `30` binomial metrics verified exact in companion artifact `arkon_v1_0_19_paper15_exact_ci_audit.json`. Full IEEE-754 float `p` stored in JSON, displayed at `4` d.p. (or `2` d.p. scientific when `< 1e-3`, with `10`-sig rounded reference). **Important bug disclosure & distinction:** all `7` primary tests are **two-sided** exact McNemar (`H1`: `RWKV-7 != scalar`, independence *assumed, not demonstrated* across shared templates/repeated prompts). The immutable remote JSON's `fragility_index` function flipped `b → c` only; flipping from `max(b, c)` toward `min(b, c)` gives **unadjusted `α = 0.05` discordant-pair reversal fragility `FI_sym`**: **`H1` = `3`** *(raw JSON `15`)* and **`E4` = `1`** *(raw JSON `0`)*. Under step-down `m = 7` **Holm adjustment**, `H1` loses significance after **only `1` reversal**: `(16, 34) → p_exact = 0.0153, p_Holm,7 = 0.0614`.

### Table 1. Layerwise Ridge vs. `200`-Step AdamW Distillation Audit (`cal_64`, `T = 128`)

*Notice that AdamW (`lr = 2.5e-3`) **lowered** cosine similarity and **increased** MSE relative to the closed-form Ridge fit on **all `8 / 8` layer-arm pairs** (MSE column shows `mse_before → mse_after (Ridge) → final_mse (AdamW)`).*

| Layer | Trainable Params (`Scalar / Delta`, `Δ`) | Scalar Decay (`a_t=0`): Ridge → AdamW | `RWKV-7 DPLR` Delta: Ridge → AdamW |
| :--- | :---: | :---: | :---: |
| `layer_5` | `9,444,877` / `9,449,473` (`+4,596`) | `0.997149` → `0.992529` (`mse 0.718609→1e-06→0.00039`, `66.66 s`) | `0.999616` → `0.997452` (`mse 1.366481→0.0→0.00038`, `88.69 s`) |
| `layer_15` | `9,444,877` / `9,449,473` (`+4,596`) | `0.998414` → `0.946038` (`mse 1.210038→5.1e-05→0.003543`, `60.96 s`) | `0.998433` → `0.991571` (`mse 0.417657→5e-05→0.000354`, `88.78 s`) |
| `layer_25` | `9,444,877` / `9,449,473` (`+4,596`) | `0.998981` → `0.989555` (`mse 7.369591→0.000257→0.000945`, `60.92 s`) | `0.999035` → `0.990145` (`mse 1.985827→0.000244→0.000953`, `88.8 s`) |
| `layer_35` | `9,444,877` / `9,449,473` (`+4,596`) | `0.99888` → `0.966261` (`mse 4.121481→0.002329→0.01331`, `60.14 s`) | `0.999199` → `0.988204` (`mse 1.208398→0.001686→0.0048`, `88.23 s`) |

---

## 2. Memory Scaling Probe (`FP16`, Measured == Analytical)

Live cache class: **`DynamicCache`** (`8192 B/tok` analytical `FP16` KV for `4` layers × `4` KV heads × `128` dim × `K+V`).

| Context `L` (tok) | Teacher KV-Only `MiB` (meas. / anal.) | Teacher Total `Mamba+KV` `MiB` | Student `RWKV-7` `MiB` | Student Total `Mamba+RWKV-7` `MiB` |
| :---: | :---: | :---: | :---: | :---: |
| `512` | `4.0` / `4.0` | `31.6855` | `1.5117` | `29.1973` |
| `1,024` | `8.0` / `8.0` | `35.6855` | `1.5117` | `29.1973` |
| `2,048` | `16.0` / `16.0` | `43.6855` | `1.5117` | `29.1973` |
| `4,096` | `32.0` / `32.0` | `59.6855` | `1.5117` | `29.1973` |

- **Crossover (Student Total `29.1973 MiB` vs. Teacher KV-Only):** **`3737.25` tokens**.
- **Crossover (Total-vs-Total, `1.5117 MiB` RWKV-7 vs. `8,192 B/tok` KV):** **`193.5` tokens**.

---

## 3. Five-Arm End-to-End Evaluation

*Disclosure on `arm3_rwkv7_delta_rosa256`:* External retrieval **control** (not a neural model capability) using **`exact UTF-8 suffix rfind proxy (external O(N) context buffer; not pure fixed-state neural recall)`**. Verified `rosa_triggers_on_fuzzy = 0` on `MQAR-Fuzzy`. In runner `scripts/224b_run_v1019_granite4_surgery_colab_t4.py`, when `rosa_triggers_on_fuzzy == 0`, `arm3` deterministically copies `arm2`'s exact greedy outputs for `MQAR-Fuzzy`, `py_24`, and `Slice D` (no independent neural rerun). Note `stale_trap_errors = 0` for `arm2` reflects `95/120` off-target/invalid outputs rather than accurate overwriting (`arm1`: `45` correct, `10` stale, `65` other; `arm2`: `25` correct, `0` stale, `95` other).

| Arm | KV Cache | `Exact NIAH` (`n=36`, `[512,1536,3072]`) | `MQAR-Fuzzy` (`n=120`) | Executable Python (`n=24`) | `Slice D` (`n=48`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `arm0_teacher_kv` | `O(N) Teacher KV` | **`32/36`** (`88.89%`; W95 `[74.69%, 95.59%]`; CP95 `[73.94%, 96.89%]`) `['12/12', '9/12', '11/12']` | **`95/120`** (`79.17%`; W95 `[71.05%, 85.47%]`; CP95 `[70.80%, 86.04%]`) (stale `20`, ROSA `0`) | **`24/24`** (`100.00%`; W95 `[86.20%, 100.00%]`; CP95 `[85.75%, 100.00%]`) (`72/72` UT, syn `24/24`) | KL `0.00000` · T1 `48/48` |
| `arm0_neg_skip_wo_zero` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`20/120`** (`16.67%`; W95 `[11.06%, 24.35%]`; CP95 `[10.49%, 24.56%]`) (stale `5`, ROSA `0`) | **`4/24`** (`16.67%`; W95 `[6.68%, 35.85%]`; CP95 `[4.74%, 37.38%]`) (`52/72` UT, syn `24/24`) | KL `0.04610` · T1 `48/48` |
| `arm1_mamba_scalar_a0` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`45/120`** (`37.50%`; W95 `[29.35%, 46.42%]`; CP95 `[28.83%, 46.80%]`) (stale `10`, ROSA `0`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`9/72` UT, syn `9/24`) | KL `1.52562` · T1 `10/48` |
| `arm2_rwkv7_delta_norosa` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`25/120`** (`20.83%`; W95 `[14.53%, 28.95%]`; CP95 `[13.96%, 29.20%]`) (stale `0`, ROSA `0`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`22/72` UT, syn `11/24`) | KL `0.31838` · T1 `42/48` |
| `arm3_rwkv7_delta_rosa256` | `0` | **`36/36`** (`100.00%`; W95 `[90.36%, 100.00%]`; CP95 `[90.26%, 100.00%]`) `['12/12', '12/12', '12/12']` | **`25/120`** (`20.83%`; W95 `[14.53%, 28.95%]`; CP95 `[13.96%, 29.20%]`) (stale `0`, ROSA `0`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`22/72` UT, syn `11/24`) | KL `0.31838` · T1 `42/48` |

---

## 4. Fixed `m = 7` Two-Sided Exact McNemar Holm–Bonferroni Ledger (Unit-Level; Independence Assumed)

*Python unit tests (`72`) are clustered `3` per problem (`n = 24`); `H7` tests problem-level pass-all-3 (`n = 24`). Independence across paired prompts is assumed, not demonstrated (shared templates & repeated prompt structures). `FI_sym` is **unadjusted `α = 0.05`** discordant-pair reversal fragility (flipping from `max(b, c)` toward `min(b, c)`); under Holm adjustment, `H1` flips to non-significant in `1` reversal (`(16,34) → p_Holm,7 = 0.0614`).*

| Hypothesis ID | `n` | `(b, c)` | Exact `p` (4 d.p. / 10-sig rounded) | `p_Holm,7` (4 d.p. / 10-sig rounded) | `FI_sym` unadj. *(raw if buggy)* |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `H1_mqar_rwkv7_vs_mamba_scalar_n120` | `120` | `(15, 35)` | `0.0066` (`0.006600447967`) | `0.0264` (`0.02640179187`) **(< 0.05)** *(reversed: 2nd > 1st)* | `3` *(raw `15`)* |
| `H2_mqar_rwkv7_vs_skip_neg_n120` | `120` | `(15, 10)` | `0.4244` (`0.4243562222`) | `0.4244` (`0.4243562222`) | `0` |
| `H3_mqar_teacher_vs_rwkv7_n120` | `120` | `(70, 0)` | `1.69e-21` (`1.694065895e-21`) | `1.19e-20` (`1.185846126e-20`) **(< 0.05)** | `27` |
| `H4_niah_rosa_vs_norosa_n36` | `36` | `(36, 0)` | `2.91e-11` (`2.910383046e-11`) | `1.75e-10` (`1.746229827e-10`) **(< 0.05)** | `12` |
| `H5_niah_rosa_vs_teacher_n36` | `36` | `(4, 0)` | `0.1250` (`0.125`) | `0.3750` (`0.375`) | `0` |
| `H6_sd_top1_rwkv7_vs_mamba_scalar_n48` | `48` | `(33, 1)` | `4.07e-09` (`4.074536264e-09`) | `2.04e-08` (`2.037268132e-08`) **(< 0.05)** | `10` |
| `H7_py_rwkv7_vs_skip_neg_n24` | `24` | `(0, 4)` | `0.1250` (`0.125`) | `0.3750` (`0.375`) | `0` |

---

## 5. Exploratory Secondary Pairs (Unadjusted Exact McNemar, Outside `m = 7` Family)

| Comparison ID | `(b, c)` | Unadj. Exact `p` (4 d.p. / 10-sig rounded) | `FI_sym` *(raw if buggy)* |
| :--- | :---: | :--- | :---: |
| `E1_py_teacher_vs_rwkv7_n24` | `(24, 0)` | `1.19e-07` (`1.192092896e-07`) | `7` |
| `E2_py_rwkv7_vs_mamba_scalar_n24` | `(0, 0)` | `1.0000` (`1`) | `0` |
| `E3_niah_teacher_vs_rwkv7_norosa_n36` | `(32, 0)` | `4.66e-10` (`4.656612873e-10`) | `10` |
| `E4_sd_top1_rwkv7_vs_skip_neg_n48` | `(0, 6)` | `0.0313` (`0.03125`) *(reversed: 2nd > 1st)* | `1` *(raw `0`)* |

---

## 6. Consolidated Negative Results & Root-Cause Hypotheses (`NR-15 #1..#6`)

- **`NR-15 #1` (Reversed `H1` — `RWKV-7 DPLR` Lost to Scalar Decay on `MQAR-Fuzzy`):** Under balanced `32`-seq Ridge calibration, `arm2_rwkv7_delta_norosa` (`25/120 = 20.83%`) scored significantly below `arm1_mamba_scalar_a0` (`45/120 = 37.50%`, `b=15, c=35, p_Holm,7 = 0.0264, FI_sym = 3`). `stale_trap_errors = 0` is **not** a success: `95/120` predictions fell outside target/stale sets.
- **`NR-15 #2` (AdamW `lr = 2.5e-3` Degraded Closed-Form Ridge on All `8/8` Layer-Arm Pairs):** Layerwise MSE rose from `0.00000–0.002329` (Ridge `mse_after`) to `0.000354–0.01331` (AdamW `final_mse`), and cosine fell on every layer (`L15` scalar `0.998414 → 0.946038`; `L35` scalar `0.99888 → 0.966261`; `L35` delta `0.999199 → 0.988204`). Cause hypothesis: excessive peak LR (`2.5e-3`) + stochastic `bs = 16` mini-batches destabilized the balanced Ridge optimum without end-to-end KL regularization.
- **`NR-15 #3` (Zero-Skip Ablation Beat Both Distilled Arms on `Slice D` & Python):** Simply zeroing all `4` attention blocks (`arm0_neg_skip_wo_zero`) achieved `KL = 0.04610 nats`, Top-1 **`48/48`**, and Python **`4/24 (52/72 UT)`** (`E4` reversed: `b=0, c=6, p_exact = 0.0313`, unadj. `FI_sym = 1`), **consistent with** strong short-context contribution from the `36` frozen `Mamba-2 + MoE` blocks alongside harmful residual drift from the poorly distilled replacements (mechanism not isolated in a factorial ablation).
- **`NR-15 #4` (Complete Collapse of Full-Pass Executable Python Synthesis):** In consistent arm order (`Teacher → zero-skip → scalar arm1 → delta arm2`), Teacher passed **`24/24 (72/72 UT)`**; zero-skip passed `4/24 (52/72 UT, 20 wrong_output, 0 syntax_error)`; scalar `arm1` collapsed to **`0/24 (9/72 UT, 9 wrong_output, 15 syntax_error)`**; and delta `arm2` collapsed to **`0/24 (22/72 UT, 11 wrong_output, 13 syntax_error)`** (`E1` vs. Teacher `p_exact = 1.19e-7`, unadj. `FI = 7`). Under the tested configuration, layerwise distillation **did not recover** multi-line code synthesis performance.
- **`NR-15 #5` (Pure-Neural `NoROSA` `Exact NIAH` `0/36` & External `rfind` Retrieval Control):** All `0 B` KV-cache neural arms (`arm0_neg`, `arm1`, `arm2`) scored **`0/36 (0.00%)`** vs. Teacher **`32/36 (88.89%)`** (`E3`: `p_exact = 4.66e-10`, unadj. `FI = 10`). `arm3` reaches `36/36` strictly via an **external `O(N)` UTF-8 `rfind` context-buffer retrieval control** (not pure fixed-state neural recall).
- **`NR-15 #6` (Raw-JSON One-Sided `FI` Bug & Untested Ridge-Only Eval):** The immutable remote JSON computed one-sided `b → c` flips; corrected **unadjusted** `FI_sym` values (`H1: 15 → 3`, `E4: 0 → 1`) are audited in companion artifact `arkon_v1_0_19_paper15_exact_ci_audit.json` (do not overwrite immutable raw JSON). Evaluating the **un-distilled balanced Ridge checkpoint directly** (0 AdamW steps), followed by low-LR end-to-end KL distillation (`lr <= 1e-4`), is the specified follow-up for `v1.0.20`.

---

## 7. Verified 64-Hex `SHA-256` Provenance & Author Spend Disclosure

*Every digest below is programmatically asserted `len == 64` lowercase hexadecimal (`[0-9a-f]{64}`) during compilation.*

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Clean-room JSON report (arkon_v1_0_19_granite4_surgery_cleanroom_report.json)` | `35a39cdf74027df16b0236977e1acf52c5f88534c8ce7c0da0964e772eae28d6` |
| `Harness script (scripts/224_run_v1019_granite4_surgery_cleanroom.py)` | `04c2219c6f80dbb1749cbf77747cd7a00b1d03f2b2c99e8740567181cd355676` |
| `Single-T4 runner (scripts/224b_run_v1019_granite4_surgery_colab_t4.py)` | `a79ae13170ff79f9224af807c575395ea8bc23710f48fbbea272a53f5536754c` |
| `Exact-CI & FI_sym audit JSON (arkon_v1_0_19_paper15_exact_ci_audit.json)` | `d99fc2223dd36878a04ee962abf681e69b42c1766c58f61c82580a1562a95764` |
| `tools/arkon_granite4_nope_surgery.py (Apache-2.0)` | `f10f5ded94338597f0a059e563d221261b3f414aaec283aaa094786edd9e1d8a` |
| `Exported 4-layer weights (arkon_granite4_htiny_4rwkv7_delta_layers.safetensors, 75,600,024 B)` | `44438cbb5904a05d7437addc4ebddff62b34cde45e919ec412b3f4c0766dac6e` |
| `cal_64 suite prompt SHA-256` | `2a782e6965ccac2e507ad1b49ab07eb495d9cd526f2296ba7b12f96ae88c19f8` |
| `niah_36 suite prompt SHA-256` | `982a5ddaa8f5f08630c03864c6709c76621701fc9c414dc260b406163b580ff6` |
| `mqar_120 suite prompt SHA-256` | `c97fc4e19e5f7dac54e22eec028cf618e8cdc44613b87cb134fc1db2f41a0881` |
| `py_24 suite prompt SHA-256` | `720571a486d90b121de5ab80ee69f4adcf9ba467d3380ea3fcb2a7c0adb5253f` |
| `slice_d_48 suite prompt SHA-256` | `2b0d271d03907a083dc75b9ba1b38380028d8d4f198fe49fe98d9366b3969a02` |

**Cost (author-reported subscription expenditure, not measured cloud experiment cost):** `$350` all-time (100% spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`, two days before `v1.0.0`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment.
