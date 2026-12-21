# Empirical Calibration, Orthogonal `Procrustes`, Live-State Closure Pack & `Paper #10 NR #9` Forensics on Frozen `RWKV7-G1n-2.9B`

**Arkon `v1.0.17` — Flagship Scientific Systems Preprint #13**  
*Self-deposited scientific preprint archived on CERN Zenodo (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**).*  
**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-21`  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Pinned Clean-Room Report `SHA-256` (64-hex, 2-space LF):** `47a75022dc81d283352d8f5236da71e3c8565bf5fad2f6f6a8efbe9be653ab74`

> **Self-Audit Principle:** Every negative result, overfitting gap, weak effect size, and null `p`-value from our live `NVIDIA Tesla T4` closure run (`359.74 s` remote / `397.86 s` total wall; `38.12 s` residual orchestration; `8`-thread HTTP `Range:` staging `32.49 s`; `0` orphan VMs) is reported upfront alongside verified engineering wins. Every prompt hash, hyperparameter, CI (`Decimal ROUND_HALF_UP`), and per-prompt token trace is embedded **directly inside the clean-room JSON** (`0` harness-only undocumented values).

---

## Abstract

`Arkon v1.0.16` (Preprint #12) disclosed four open empirical boundaries (`NR #1..#4`) across four `Apache-2.0` control and memory-readout subsystems, alongside an earlier unresolved trajectory-parity anomaly (`Paper #10 NR #9`, `1/16` exact matches in both Preprints `#10` and `#11`). This preprint reports five pre-registered, disjoint live-model closure experiments on frozen **`RWKV7-G1n-2.9B`** (`32` layers, `40` heads × `64`, `C = 2560`, `NVIDIA Tesla T4`), yielding **one decisive Holm-significant real-activation victory**, **one complete forensic root-cause closure**, **one concrete binary deserialization bug fix**, and **three candid empirical boundary findings**:

1. **M5 `Block Woodbury Plastic ChannelMix` (`NR #4` Closed — Only Nominally Significant `p_Holm,9 < 0.05` Win, Thin `FI = 2`):** On **real pretrained `RWKV7-G1n-2.9B` `L13/L16/L24/L32` `ffn.key` `ReLU²` activations** (`71.43%–90.05%` exact-zero sparsity, severe `0.96874` mean `|cos|` feature collision at `L16`, real SVD `Q_master` from `8` unrelated English sentences, `M = 32` disjoint modules), `Block Woodbury` achieves **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`mean cos = 0.9054`) vs. sequential `Widrow-Hoff` **`23/32`** (`71.88%`; W95 `[54.63%, 84.44%]`; CP95 `[53.25%, 86.25%]`) (`mean cos = 0.7184`, `b=9, c=0, p_exact = 0.0039, p_Holm,9 = 0.0352` [exact `0.03515625`], `FI = 2`; nominal under independent-unit McNemar assumptions), `0.0` permutation diff (`FP32`/`BF16`), `9.31e-10` surgical `v1 → v2` downdate parity (`184.01 ms`), and `BF16`-expanded QR max dot `0.003748` (**`0.094%` of the theoretical `BF16` mantissa rounding bound**; `FP32: 4.90e-07`).
2. **`Paper #10 NR #9` Forensically Closed (Zero Bug in Module!):** Full per-prompt live token traces on untouched `tools/arkon_dual_layer_suprachannel.py` (`3d5a6d973fff1ad3...`, `DualLayerStateForkDecoder.generate`, `if hit_stop: ... rendered_chunks[-1].endswith("User") and piece.startswith(":")`, lines `854–871` at that exact `SHA-256`) prove `1/16` strict equality (`i = 5` hit `max_new_tokens = 48`) vs. **`16/16` (`100.00%`, `W95 [80.64%, 100.00%]`, `CP95 [79.41%, 100.00%]`, `b=15, c=0, p_exact = 6.10e-05, FI = 4`)** identity after dropping the **single trailing token `24281` (`'User'`)** that `generate()` correctly strips on `stop:'User:'` while the benchmark's greedy reference loop left stranded (`0/16` false alarms, `CP95 [0.00%, 20.59%]`).
3. **M1 `Entity Sight` `Procrustes Q ∈ O(64)` (`NR-13 #1` + Bug Fix):** Fixed a latent `NameError` (`n_h` undefined) discovered in `EntityPinSignature.from_bytes()` (`8/8` `100.00%`, `CP95 [63.06%, 100.00%]` `ARKPIN01` round-trip at `num_heads=40`, `<= 3305 B`, `0`-bit `.arkdb` mutation, `32/32` null-gate `CP95 [89.11%, 100.00%]`). Closed-form `Q ∈ O(64)` (`||Q^T Q - I||_F = 1.16e-06`) overfits on `M=8` calibration entities (`-0.00105 → 0.45823` in-sample vs. `-0.00235 → 0.002` held-out). At the pre-registered `> +0.05` binary margin, all 4 arms score **`0/32`** (`p_Holm,9 = 1.0`). Continuous `n=8` entity-level margins shift upward (`-0.10612 → -0.07656`, vs. `-0.15413` random ortho; live `L16` `r_t` flips `-0.03258 → +0.03834`; Top-1 retention `3/8 → 5/8`; KL `0.44377 → 0.36345 nats`), **yet downstream fact `ΔlogP` remains negative (`-0.13863 nats`, 95% CI `[-0.81424, 0.48036]`)**.
4. **M4 `Looped Autopilot` Disjoint `2.9B` Quantile Calibration (`NR-13 #2`):** Zero-peeking calibration (`93` routine + `104` hard tok → held-out `64 + 64 = 128` tok, `0` `13`-gram overlap) raises `tau_err` from `0.62` to **`1.59882`** (`tau_high = 2.30005`, `ema_init = 1.42708`), increasing routine `S_proc` autopilot from `15/64 (23.44%)` to **`41/64 (64.06%)`**, cutting `fractional_layer_flop_overhead` by **`-65.9%`** (`0.6182 → 0.2109`, i.e. `effective_layer_pass_multiplier = 1 + overhead: 1.6182× → 1.2109×`), and boosting write SNR by **`+26.0%`** (`1.3858 → 1.7465`), while confirming exact bytewise `SHA-256` identity at `β_k = 0.0` and real `T4` single-token latencies `74.947 / 104.176 / 161.111 ms` (`1.00× / 1.390× / 2.150×`). However, hard deep-think rate drops (`58/64 → 34/64`), total binary accuracy barely moves (`73/128 → 75/128`, `p_Holm,9 = 1.0`, `AUROC = 0.72119`), and `β=0.16` bridge retention on `EVAL_HARD[0]` (`n=24`) is `19/24` (`KL = 0.06332 nats`).
5. **M3 `Dynamic Focus` Live `2.9B` `q_state` (`NR-13 #3`):** Under pure state isolation (`lex_weight = 0.0`, `12` scopes × `2` disjoint queries, `0` char `13`-gram overlap), live `2.9B` `q_state` lifts mean cosine **`11.7×`** over norm-matched random state (`0.16060` vs. `0.01371`) and hits `4/24 (16.67%)` vs. `2/24 (8.33%)` blind suffix and `0/24` random (`p_Holm,9 = 1.0`) — real directional signal, insufficient alone for high-precision homonym routing. Hybrid default (`state + lex`) scores `14/24 (58.33%)`; live `Zero-Harm` remains **`16/16` (`100.00%`, `CP95 [79.41%, 100.00%]`, `0.0` drift)**.

---

## 1. Experimental Setup & Full Embedded Auditability

- **Target Model:** `RWKV7-G1n-2.9B` (`rwkv7-g1n-2.9b-20261212-ctx65536.pth`, `32` layers, `40` heads × `64`, `C = 2560`, `SHA-256 = 2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32`).
- **Accelerator & Staging:** `NVIDIA Tesla T4` (`14912 MiB VRAM`), `8`-thread parallel HTTP `Range:` staging (`32.49 s`, `.pth` deleted immediately after load), matrix-fused `torch.matmul` WKV-7 DPLR recurrence.
- **Statistical Protocol & Precision Mapping:** `Decimal(ROUND_HALF_UP)` is stored AND displayed at `2` d.p. for `acc_pct`, `w95`, and `cp95`; raw `p_exact` / `p_holm_m9` values are stored as full IEEE-754 floats in JSON and displayed at `4` d.p. (or scientific `2` d.p. when `< 1e-3`). Bootstrap CIs (`B = 10,000`, deterministic seeds `20261701..20261704`) are stored and displayed at `5` d.p. Two-sided exact McNemar, fixed `m = 9` step-down Holm–Bonferroni correction, unadjusted-cutoff Fragility Index (`FI` targeting `p >= 0.05`), and exact two-sided sign tests on entity-level `n = 8` means are applied. All prompt corpus `SHA-256` digests, hyperparameters, and all `16` `NR #9` token streams reside directly inside `arkon_v1_0_17_calibration_closure_cleanroom_report.json`.
- **13-Gram Leakage Audits (all `0`):** M1 cal/test word overlap = `0`, M4 cal/eval = `0`, M4 routine/hard = `0`, M3 char overlap = `0`, M5 `Q_master`/modules = `0`.

---

## 2. Closure #1: M1 `Entity Sight` — Disjoint `Procrustes Q ∈ O(64)` & `ARKPIN01.from_bytes` Bug Fix

During `v1.0.17` closure verification we caught a real `NameError` in `tools/arkon_entity_attend_sight.py:EntityPinSignature.from_bytes()` (`num_heads=n_h` undefined after the `v1.0.16` `num_heads` generalization). Adding `*, num_heads: int = ARKON_NUM_HEADS` restores binary-compatible unpacking with **`8/8` (`100.00%`) exact round-trip** at `num_heads=40` (`<= 3305 B`, mean `3303.6 B < 4096 B`).

Fitting `ABTTEntityKeyWhitener` (`k_abtt=4`) and `fit_key_to_receptance_procrustes_np` (`ridge_identity=0.15`) strictly on `8` disjoint calibration entities (`cal_sha = bef1f410b96bb125...`) against real `RWKV7-G1n-2.9B` `L12..L23` receptance shifts `r(entity) - r(neutral)` yields exact orthogonality (`||Q^T Q - I||_∞ = 4.77e-07`, `||Q^T Q - I||_F = 1.16e-06`), **`0`-bit `.arkdb` mutation**, and **`32/32` `attend=None` null-gate identity** (`max_abs_logit_drift = 0.0`).

| Arm (`n = 32` held-out trials, `8` entities × `4` templates) | `margin > +0.05` | Mean Margin `cos` | Live `2.9B` `L16` `r_t` Margin (`n=8`) | Live Top-1 (`n=8`) | Live Mean KL (`nats`) | Live Mean `ΔlogP(fact)` (`nats`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_unsteered_ambiguous` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `-0.10612` | `-0.03258` | *(baseline)* | `0.00000` | `0.00000` |
| `arm1_raw_key_no_procrustes` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `-0.08297` | `0.03275` | **`3/8`** (`37.50%`; W95 `[13.68%, 69.43%]`; CP95 `[8.52%, 75.51%]`) | `0.44377` | `-0.12099` |
| `arm2_procrustes_aligned_pin` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `-0.07656` | **`0.03834`** | **`5/8`** (`62.50%`; W95 `[30.57%, 86.32%]`; CP95 `[24.49%, 91.48%]`) | **`0.36345`** | `-0.13863` |
| `arm3_random_ortho_control` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `-0.15413` | `-0.03771` | — | `1.32286` | `-0.77603` |

- **Entity-level `n = 8` paired continuous margins (non-clustered):** `a2 - a0 =` `0.02956` (95% bootstrap CI `[0.00223, 0.06391]`, `n=8`, `B=10000`, seed `20261701`) (sign test `5+/0-/3=`, `p = 0.0625`); `a2 - a1 =` `0.00641` (95% bootstrap CI `[0.00198, 0.01145]`, `n=8`, `B=10000`, seed `20261702`); `a2 - a3 =` `0.07757` (95% bootstrap CI `[0.04716, 0.10589]`, `n=8`, `B=10000`, seed `20261703`) (`8+/0-/0=`, `p = 0.0078`).
- **Overfitting Diagnosis & Explicit JSON Metric Mapping (`NR-13 #1`):** A `64 × 64` orthogonal matrix `Q ∈ O(64)` has **`4,096` matrix entries constrained to `2,016` continuous degrees of freedom** (`dim O(64) = 64 × 63 / 2 = 2,016`), so `M = 8` calibration vectors cannot uniquely identify `Q` without ridge regularization (`ridge_identity = 0.15`), producing a classic in-sample vs. out-of-sample gap across five distinct JSON metrics (do not conflate them): (i) `procrustes_fit_on_cal_n8.mean_cosine_before/after_procrustes` (`-0.00105 → +0.45823` in-sample), (ii) `heldout_test_mean_cos_before/after_procrustes` (`-0.00235 → +0.002` held-out), (iii) `entity_level_n8_paired.mean_margin_a0..a3` (`-0.10612 → -0.07656` synthetic ambiguous-query `L16` key-space margin), (iv) `live_2b9_fact_readout_n8.live_r_l16_mean_margin_*` (`-0.03258 → +0.03834` real live `2.9B` `L16` `r_t`), and (v) `live_2b9_fact_readout_n8.boot_ci_delta_logp_procrustes_vs_unsteered` (`-0.13863` (95% bootstrap CI `[-0.81424, 0.48036]`, `n=8`, `B=10000`, seed `20261704`)). Thus receptance steering does **not** yet raise target-fact recall probability at `M = 8`; testing `M >= 128` calibration anchors or low-rank/diagonal Givens regularization is a **proposed future experiment**, not an established requirement.

---

## 3. Closure #2: M4 `Looped Autopilot` — Disjoint `2.9B` Quantile Calibration & GPU Latency

Using a strictly pre-registered zero-peeking quantile rule on `CAL_ROUTINE` (`n = 93`, median `1.42708`, Q75 `1.68488`) and `CAL_HARD` (`n = 104`, Q25 `1.51275`, median `1.91937`, Q80 `2.30005`), we derive:
- **`ema_init = 1.42708`**, **`tau_err = 1.59882`** (`0.5·(Q75_r + Q25_h)`), **`tau_high = 2.30005`** (`Q80_h`), **`tau_delta = 0.24615`**, **`tau_delta_high = 0.87296`**, keeping `beta_pass2 = 0.16`, `beta_pass3 = 0.1`, `ema_eta = 0.04` fixed.

| Configuration (`n = 64` routine + `64` hard = `128` held-out tok) | Routine `m_t = 1` (`n=64`) | Hard `m_t >= 2` (`n=64`) | Gate Acc. (`n=128`) | `S_proc %` | Layer-Pass Mult. | Write SNR |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `arm0_7b2_default` (`tau_err=0.62`, `ema=0.42`) | **`15/64`** (`23.44%`; W95 `[14.75%, 35.13%]`; CP95 `[13.75%, 35.69%]`) | **`58/64`** (`90.63%`; W95 `[81.02%, 95.63%]`; CP95 `[80.70%, 96.48%]`) | **`73/128`** (`57.03%`; W95 `[48.37%, 65.28%]`; CP95 `[47.99%, 65.74%]`) | `16.41%` | `1.6182×` | `1.3858` |
| `arm1_2b9_calibrated` (`tau_err=1.59882`, `ema=1.42708`) | **`41/64`** (`64.06%`; W95 `[51.82%, 74.71%]`; CP95 `[51.10%, 75.68%]`) | **`34/64`** (`53.13%`; W95 `[41.07%, 64.82%]`; CP95 `[40.23%, 65.72%]`) | **`75/128`** (`58.59%`; W95 `[49.93%, 66.75%]`; CP95 `[49.55%, 67.23%]`) | **`55.47%`** | **`1.2109×`** | **`1.7465`** |
| `arm2_always_write_baseline` | `0/64 (0.00%)` | `64/64 (100.00%)` | **`64/128`** (`50.00%`; W95 `[41.47%, 58.53%]`; CP95 `[41.04%, 58.96%]`) | `0.00%` | `1.0000×` | — |

- **Bytewise `SHA-256` Identity at `β_k = 0.0`:** Both `h_in` (`462cbcffe2d6e621...`) and full `L12..L23` output logprobs (`c34302c43a5f1cad...`) match **bit-for-bit**.
- **Measured `Tesla T4` Single-Token Latency (`20` iters after `3` warmups):** `m_t = 1`: **`74.947 ms`** (`p95 83.079 ms`); `m_t = 2`: **`104.176 ms`** (**`1.39×`**); `m_t = 3`: **`161.111 ms`** (**`2.15×`**).
- **Bridge Injection (`beta = 0.16`, `EVAL_HARD[0]`, `n = 24`):** Woodbury calibration `33.42 ms`; mean KL `0.06332 nats` (`max 0.20873`), Top-1 **`19/24`** (`79.17%`; W95 `[59.53%, 90.76%]`; CP95 `[57.85%, 92.87%]`).
- **Explicit FLOP / Overhead Formula:** `effective_layer_pass_multiplier = 1 + fractional_layer_flop_overhead` (`arm0`: `1 + 0.6182 = 1.6182×`; `arm1`: `1 + 0.2109 = 1.2109×`). The headline **`-65.9%` reduction** measures relative change in the **fractional overhead term** `(0.6182 - 0.2109) / 0.6182 = 65.88% → 65.9%`, NOT total wall-clock or multiplier ratio (`1.2109 / 1.6182 = 0.7483×`).
- **Honest Trade-Off (`NR-13 #2`):** Threshold-free `e_t` separability is modest (`AUROC = 0.72119`, eval routine mean `1.55263` vs. hard `1.90226`). Quantile calibration dramatically cuts fractional compute overhead (`-65.9%`) and raises write SNR (`+26.0%`), **but trades hard recall (`58/64 → 34/64`)**, leaving overall binary accuracy statistically indistinguishable (`73/128 → 75/128`, `b=26, c=24, p_exact = 0.8877, p_Holm,9 = 1.0`).

---

## 4. Closure #3: M3 `Dynamic Focus` — Live `RWKV7-G1n-2.9B` `q_state` Isolation (`n = 24`)

All `12` near-homonym code scopes were prefilled live on `RWKV7-G1n-2.9B` to extract real `48:64` slow-state `WKV-7` matrices (`recalibrate_state_abtt()`), then queried with `24` disjoint domain-paraphrase prompts (`2` per scope, shared `"return "` tail, `0` char `13`-gram overlap).

| Mode (`n = 24`, `12` homonym scopes, `0` char `13`-g overlap) | Correct Top-1 Scope | Mean `state_cos` |
| :--- | :--- | :---: |
| `arm0_blind_suffix_only` (pure state, `q_state=None`) | **`2/24`** (`8.33%`; W95 `[2.32%, 25.85%]`; CP95 `[1.03%, 27.00%]`) | `0.00000` |
| `arm1_random_q_state_control` (pure state, norm-matched Gaussian) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) | `0.01371` |
| `arm2_live_2b9_q_state_guided` (pure state, `lex_weight = 0.0`) | **`4/24`** (`16.67%`; W95 `[6.68%, 35.85%]`; CP95 `[4.74%, 37.38%]`) | **`0.1606`** (`11.7×`) |
| *Secondary:* `hybrid_default` (`state + lex`, live `2.9B` `q_state`) | **`14/24`** (`58.33%`; W95 `[38.83%, 75.53%]`; CP95 `[36.64%, 77.89%]`) | — |
| Live `Zero-Harm` unrelated (`n = 16`, with live `q_state`) | **`16/16`** (`100.00%`; W95 `[80.64%, 100.00%]`; CP95 `[79.41%, 100.00%]`) | `max_drift = 0.0` |

**Honest Boundary (`NR-13 #3`):** Live `2.9B` `q_state` carries genuine semantic direction (`mean_cos` **`11.7×`** random, `b=4, c=0` vs. random, `p_exact = 0.1250`), yet pure zero-shot `q_state` alone reaches only `4/24 (16.67%)` (`p_Holm,9 = 1.0`). Lexical + state hybrid fusion (`14/24 = 58.33%`) confirms both signals are complementary; closing the remaining gap requires supervised/contrastive projection calibration rather than raw ABTT Gram-SVD.

---

## 5. Closure #4: M5 `Block Woodbury Plastic ChannelMix` on Real `RWKV7-G1n-2.9B` `ReLU²` Activations (`NR #4` Closed)

Replacing `v1.0.16`'s synthetic sparse blocks with **real pretrained `RWKV7-G1n-2.9B` `ffn.key` `ReLU²` activations** (`L13/L16/L24/L32`, `C = 2560`, `K = 640`, `M = 32` disjoint modules, real SVD `r = 8` `Q_master` extracted from `8` unrelated English prose sentences, `0` `13`-gram overlap) reveals extreme real-world interference:
- **Exact-zero `ReLU²` sparsity:** `L13 = 83.22%`, `L16 = 71.43%`, `L24 = 90.05%`, `L32 = 86.45%`.
- **Real `L16` `z_feat` pairwise `|cos|` collision:** **`0.96874`** (near-collinear active coalitions!).

| Method (`L16`, real `2.9B` `ReLU²`, `n = 32` modules) | Recall (`cos > 0.70`) | Mean `cos` (all / early 8 / late 8) |
| :--- | :--- | :---: |
| `arm0_cold_base` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `0.0000 / — / —` |
| `arm1_widrow_hoff_seq` (`lr = 0.85`) | **`23/32`** (`71.88%`; W95 `[54.63%, 84.44%]`; CP95 `[53.25%, 86.25%]`) | `0.7184 / 0.642 / 0.765` |
| **`arm2_block_woodbury_exact` (`BF16`)** | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) | **`0.9054 / 0.8901 / 0.8887`** |

- **Decisive (Nominal, `FI = 2`) `p_Holm,9 < 0.05` Result:** `b = 9, c = 0`, `p_exact = 0.0039`, **`p_Holm,9 = 0.0352`** (exact unrounded `9 × 2^-8 = 0.03515625`), `FI = 2` — note the thin fragility margin (`2` flipped outcomes cross `0.05`) and shared-state clustering caveat in §7.
- **Algebraic & `BF16` Rounding Bound Verification:** `0.0` permutation diff in both `FP32` and `BF16`; `9.31e-10` surgical `4`-module `v1 → v2` downdate parity (`184.01 ms`; full `32`-module solve `539.35 ms`); `FP32` QR max dot `4.90e-07`; `BF16`-expanded QR max dot **`0.003748`** = **`0.094%`** of the theoretical `BF16` mantissa rounding bound (`u_bf16 · ||ΔS||_row_max · √C`, `u_bf16 = 2^-8`). **Note (`NR-13 #4`):** `BF16` quantization introduces ~`3.7e-3` non-orthogonality to `Q_master` — well inside worst-case rounding error, though still non-zero compared to `FP32`.

---

## 6. Closure #5: Forensic Root-Cause Resolution of `Paper #10 NR #9` (`n = 16` Full Token Trace)

In Preprints `#10` (`v1.0.14`) and `#11` (`v1.0.15`), untouched `tools/arkon_dual_layer_suprachannel.py` (`3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b`) scored only `1/16` (`6.25%`) strict trajectory matches against the benchmark's greedy reference loop on `Slice D`, even after cloning `st_b` before `generate()`. Logging **every single prompt's exact token stream** in `v1.0.17` identifies the exact deterministic cause:

- **Pinned Source Anchor (`SHA-256 = 3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b`):** Inside `DualLayerStateForkDecoder.generate()` at that exact digest (lines `854–871`), the guard `if hit_stop: ... rendered_chunks[-1].endswith("User") and piece.startswith(":")` deliberately pops a trailing leaked `'User'` token (`id = 24281`) when the next token begins with `':'` (`stop:'User:'`). *(Code anchor quoted verbatim so verification does not rely on formatting-sensitive line numbers alone.)*
- The naive `greedy_ref` loop in the benchmark harness broke on `':'` **without stripping `'User'` (`24281`)**, stranding that single token at the end of `greedy_ref` (right after `token 0`, whose decoded string is `""`).
- **Historical `1/16` Reconciliation (`H9` Placeholder Disclosure):** In this `v1.0.17` trace, prompt **`i = 5`** is the lone unstripped exact match (`max_new_tokens = 48` before `'User:'`, yielding `exact_eq = True`, `48/48`). Because Preprints `#10` and `#11` archived only the aggregate count `1/16` without per-prompt indices, `H9` compares `i = 5` against positional placeholder `[True] + [False]*15`, producing `(b, c) = (1, 1)` (`p = 1.0`). **This `(1, 1)` entry is an index-alignment artifact of the missing historical indices — NOT evidence that a different prompt matched in Papers `#10`–`#11`, nor proof that prompt `i = 5` was necessarily the exact historical match.**
- **Result:** `0/16` false alarms (**`0/16`** (`0.00%`; W95 `[0.00%, 19.36%]`; CP95 `[0.00%, 20.59%]`)); `1/16` unstripped strict equality (**`1/16`** (`6.25%`; W95 `[1.11%, 28.33%]`; CP95 `[0.16%, 30.23%]`)); **`16/16` (`100.00%`, `W95 [80.64%, 100.00%]`, `CP95 [79.41%, 100.00%]`, `b=15, c=0, p_exact = 6.10e-05, FI = 4`)** identity after trimming that single stop-prefix token (`24281`). **No bug existed in `arkon_dual_layer_suprachannel.py`.**

| `idx` | `prompt_sha256` | `len (res/ref)` | `exact_eq` | `trimmed_minus1_eq` | `last_res_tok` | `dropped_tok` | `stop_reason_ref` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `27399a68b835...` | `8/9` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `1` | `5954e3bca77e...` | `16/17` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `2` | `79d25106ea1e...` | `11/12` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `3` | `be4d1f0c18ae...` | `7/8` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `4` | `15a6a76e8e1a...` | `21/22` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `5` | `eabaedffea2d...` | `48/48` | `True` | `True` | `45` (`','`) | — | `max_new_tokens` |
| `6` | `77d0f5b8c6de...` | `10/11` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `7` | `b37725a3dbe8...` | `12/13` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `8` | `0db63a7ca2b6...` | `14/15` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `9` | `9b4bbbb5f46c...` | `20/21` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `10` | `b23b684c70b0...` | `6/7` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `11` | `7f29380f2609...` | `10/11` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `12` | `0ac4d2d4079c...` | `14/15` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `13` | `9f2301827111...` | `22/23` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `14` | `ce25ddec3000...` | `9/10` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |
| `15` | `1c2abc436fd4...` | `22/23` | `False` | `True` | `0` (`''`) | `24281` (`'User'`) | `stop:'User:'` |

---

## 7. Fixed `m = 9` Two-Sided Exact McNemar Holm–Bonferroni Ledger

| Hypothesis ID | `n` | `(b, c)` | Two-Sided Exact `p` | `p_Holm,9` | `FI` (unadj. `p >= 0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `H1_m1_procrustes_vs_unsteered_n32` | `32` | `(0, 0)` | `1.0000` | `1.0000` | `0` |
| `H2_m1_procrustes_vs_no_procrustes_n32` | `32` | `(0, 0)` | `1.0000` | `1.0000` | `0` |
| `H3_m1_procrustes_vs_random_ortho_n32` | `32` | `(0, 0)` | `1.0000` | `1.0000` | `0` |
| `H4_m4_2b9_cal_vs_always_write_n128` | `128` | `(41, 30)` | `0.2351` | `1.0000` | `0` |
| `H5_m4_2b9_cal_vs_7b2_default_n128` | `128` | `(26, 24)` | `0.8877` | `1.0000` | `0` |
| `H6_m3_live_qstate_vs_blind_n24` | `24` | `(4, 2)` | `0.6875` | `1.0000` | `0` |
| `H7_m3_live_qstate_vs_random_qstate_n24` | `24` | `(4, 0)` | `0.1250` | `1.0000` | `0` |
| `H8_m5_woodbury_vs_widrow_hoff_real_n32` | `32` | `(9, 0)` | `0.0039` | `0.0352` **(< 0.05)** | `2` |
| `H9_nr9_exact_vs_paper10_prefix_n16` | `16` | `(1, 1)` | `1.0000` | `1.0000` | `0` |

*(Notes: `H8` exact unrounded `p_Holm,9 = 9 × 2^-8 = 0.03515625`, displayed as `0.0352` at `4` d.p. `ROUND_HALF_UP`. `H9` evaluates unstripped `exact_eq` `i = 5` (`1/16`) vs. positional placeholder `[True]+[False]*15` (`(b,c)=(1,1)`, `p=1.0`, see §6); the post-hoc forensic trimmed comparison `16/16` vs. `1/16` (`b=15, c=0, p_exact = 6.10e-05, FI = 4`) is kept outside `m = 9` to avoid post-hoc multiplicity inflation.)*

> **Statistical Independence & Clustering Caveat:** Exact two-sided McNemar tests assume independent paired observational units. Several fixtures carry potential within-group correlation: **M1** (`4` templates/entity — mitigated by reporting non-clustered `n = 8` entity-level means, bootstrap CIs, and exact sign tests), **M4** (sequential tokens within `4+4` prompts), **M3** (`2` queries/scope), and **M5** (`32` modules evaluated inside a single shared fitted `ΔS` plastic-memory state, where interference couples outcomes). Accordingly, **`H8` (`p_Holm,9 = 0.0352`, `FI = 2`) is strictly qualified as *nominally significant under independent-unit McNemar assumptions***, and multi-seed independent module-set replication remains future work.

### Summary of Remaining Honest Boundaries (`NR-13 #1..#4`)

| ID | Subsystem | Honest Negative Result / Remaining Scope Boundary |
| :--- | :--- | :--- |
| **`NR-13 #1`** | M1 `Entity Sight` | `M = 8` Procrustes `Q ∈ O(64)` (`2,016` DOF, `4,096` entries) overfits (`+0.45823` in-sample vs. `+0.00200` held-out); `0/32` binary margin across all 4 arms; live fact `ΔlogP = -0.13863 nats` (`CI [-0.81424, +0.48036]`). |
| **`NR-13 #2`** | M4 `Autopilot` | Quantile calibration cuts fractional overhead `-65.9%` (`0.6182→0.2109`) and boosts SNR `+26.0%`, but reduces hard `m_t >= 2` rate `58/64 → 34/64`; binary accuracy `73/128 → 75/128` (`p_Holm,9 = 1.0`, `AUROC = 0.72119`). |
| **`NR-13 #3`** | M3 `Dynamic Focus` | Pure live `2.9B` `q_state` alone (`lex_weight = 0`) hits `4/24 (16.67%)` (`p_Holm,9 = 1.0`), despite `11.7×` higher cosine vs. random (`0.16060` vs. `0.01371`). Hybrid `state + lex` reaches `14/24 (58.33%)`, statistically wide CI `[36.64%, 77.89%]`. |
| **`NR-13 #4`** | M5 `ChannelMix` | `BF16` storage leaves `0.003748` max QR non-orthogonality (`FP32: 4.90e-7`), equal to `0.094%` of the worst-case `BF16` mantissa rounding bound; `H8` has thin fragility `FI = 2` under shared-state clustering; real-text end-to-end perplexity impact at `M >= 100` remains untested. |

---

## 8. 64-Hex `SHA-256` Provenance, Cost & Prior Series Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| Clean-room JSON report (`arkon_v1_0_17_calibration_closure_cleanroom_report.json`) | `47a75022dc81d283352d8f5236da71e3c8565bf5fad2f6f6a8efbe9be653ab74` |
| Harness script (`scripts/218_run_v1017_calibration_closure.py`, *external manifest*) | `4942ac806600e36c70f6f595e63e51fb9e5feae29b1af9cd70cc1fa7a1250a4f` |
| Exact-CI audit JSON (`arkon_v1_0_17_paper13_exact_ci_audit.json`, *external manifest*) | `8bb5da5160ff8964e24060e6292f1f1a8074d74577c55727e38847d8e740323d` |
| `rwkv7-g1n-2.9b-20261212-ctx65536.pth` (HF checkpoint) | `2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32` |
| `tools/arkon_entity_attend_sight.py` (**patched `from_bytes` bug fix**) | `ee525a24a133c17c5dfdccaf08af3c2b8a937b589685046507a5416b470a37d5` |
| `tools/arkon_attention_focus.py` (untouched) | `456b3b555b9057d4b20fa3fcfcde50ee9d8a48dc09d5e45c40db00e67e3aed76` |
| `tools/arkon_looped_autopilot.py` (untouched) | `51efbc50d7495cbffa8161c89db98e4fbb99825a8073d8b49cc3fac9c8eafa20` |
| `tools/arkon_channelmix_woodbury.py` (untouched) | `6f24456358bf7433dfe3d0c99f0bfe836f839d34a8f58d1e5df63ff2e407b7a7` |
| `tools/arkon_dual_layer_suprachannel.py` (**untouched**) | `3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b` |
| M1 `test_shared` `.arkdb` state (`before == after`) | `91144f14cc2c47eaa7102deb436d5734ebfdbb8f3fce1c7cc6aef3f3b52cbdfa` |
| M4 `beta=0` `h_in` tensor (`orig == beta0`) | `462cbcffe2d6e621b758ddda6720d0df695eaa4574aedf6b7818998e11dfcb74` |
| M4 `beta=0` `L12..L23` logits (`ref == beta0`) | `c34302c43a5f1cadc35cbf3b5ce88c455700e69ec7aaaca1ea37f3cabee2ecdc` |

- **Cost (author disclosure):** `$350` all-time (100% spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`, two days before `v1.0.0`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment.
- **Prior Preprints in Series (`#1–#12`, self-deposited CERN Zenodo, not journal/conference peer-reviewed):** `#1–25321036`, `#2–25321394`, `#3–25367892`, `#4–25373011`, `#5–25380821`, `#6–25392895`, `#7–25401816`, `#8–25408520`, `#9–25422380`, `#10–25441910`, `#11–25477375`, `#12–25489726` (`Concept: 25489725`).
- **References:** (1) Peng et al., *RWKV-7 "Goose"*, `arXiv:2503.14456` (2025); (2) Mu & Viswanath, *All-but-the-Top*, `arXiv:1702.01417` (2018); (3) Schönemann, *Psychometrika* 31:1–10 (1966); (4) Mantush, *Arkon / OMRI Series `#1–#12`*, CERN Zenodo (2026).
