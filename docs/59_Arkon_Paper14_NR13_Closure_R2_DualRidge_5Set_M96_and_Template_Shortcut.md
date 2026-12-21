# Closure Round 2 on Frozen `RWKV7-G1n-2.9B`: Dual-Ridge `q_state` Routing, 5-Set `M=96` `Block Woodbury`, 9-Feature Surprise Probe, and `M=128` `Procrustes` Template-Shortcut Analysis

**Arkon `v1.0.18` — Flagship Scientific Systems Preprint #14**  
*Self-deposited scientific preprint archived on CERN Zenodo (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**).*  
**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-21`  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Pinned Clean-Room Report `SHA-256` (programmatically asserted `len = 64` hex, 2-space LF):** `2ec4a91d947b0214a0d8336e1e914c0e743f415ec9fa71e0ee26a4fae8de3af4`

> **Self-Audit Principle:** Following `Preprint #13` (`NR-13 #1..#4`), we pre-registered four targeted live `NVIDIA Tesla T4` closure experiments (`811.92 s` remote / `869.31 s` total wall; `57.39 s` orchestration; `8`-thread HTTP `Range:` staging `33.59 s`; `0` orphan VMs) with a fixed `m = 8` two-sided exact McNemar Holm–Bonferroni family. **`7/8` unit-level comparisons clear `p_Holm,8 < 0.05` under independence assumptions** (supplemented by cluster-level analyses below), while we explicitly expose a critical CV distribution-shift trap (`NR-14 #1`), supervision boundaries (`NR-14 #2`, `NR-14 #4`), and non-zero unrelated-prose KL / null `ΔNLL` at `M = 96` (`NR-14 #3`).

---

## Abstract

`Arkon v1.0.17` (Preprint #13) left four empirically open boundaries (`NR-13 #1..#4`): (`1`) `M=8` `Procrustes Q ∈ O(64)` overfit in `M1 Entity Sight`; (`2`) scalar `e_t` yielded `AUROC = 0.72119` in `M4 Looped Autopilot`; (`3`) raw ABTT-SVD pure `q_state` hit only `4/24` in `M3 Dynamic Focus`; and (`4`) `M5 Block Woodbury Plastic ChannelMix` rested on one `M=32` shared-state set (`FI = 2`, no live forward-pass KL check). This preprint reports **seven significant unit-level comparisons under the independence assumption (`7/8` `p_Holm,8 < 0.05`), supplemented by cluster-level analyses**, and **honestly refutes global linear `Procrustes` even at `M = 128`**:

1. **M3 `Dynamic Focus` (`NR-13 #3` Addressed via Dual Ridge Contrastive Readout):** Fitting a closed-form Dual Ridge linear readout over the `48 × 48` Gram matrix of `48` live `2.9B` slow-state (`48:64`) query anchors (`0.18 ms`, 4-fold scope-balanced CV selected `λ = 0.05`, CV acc `83.33%`, `0` char `13`-gram overlap on domain text) lifts **pure `q_state` routing** (`lex_weight = 0.0`, shared `"Assistant: <think></think>\nreturn "` tail only) from **`4/24`** (`16.67%`; W95 `[6.68%, 35.85%]`; CP95 `[4.74%, 37.38%]`) (`ABTT-SVD`) to ****`23/24`** (`95.83%`; W95 `[79.76%, 99.26%]`; CP95 `[78.88%, 99.89%]`)** (`b=20, c=1, p_Holm,8 = 6.29e-05, FI = 5`), vs. `1/24 (4.17%)` random (`p_Holm,8 = 1.19e-05, FI = 6`) and `2/24 (8.33%)` blind suffix (`p_Holm,8 = 4.77e-06, FI = 6`). Non-clustered scope-level `n = 12` exact sign test: `10 pos / 1 neg / 1 tie` (`p = 0.0117`) vs. `ABTT-SVD`; secondary hybrid reaches **`24/24 (100.00%)`** vs. `14/24`; live `Zero-Harm` **`16/16 (100.00%, 0.0 drift)`**. *(Caveat `NR-14 #2`: requires `48` labeled in-domain query anchors; 7-char IDs appear in scopes and test, not train.)*
2. **M5 `Block Woodbury Plastic ChannelMix` (`NR-13 #4` Addressed — Higher Recall on `5/5` Independent Sets + Conditional `M=96`):** Across **`5` completely disjoint domain corpora × `M = 32` real `2.9B` `ReLU²` modules** (`5` independent `ΔS` states, `160` modules total), `Block Woodbury` achieves **higher recall on `5/5` sets** (exact two-sided 5-set sign test **`p = 0.0625`**; `2/5` per-set unadjusted McNemar `p < 0.05`: biology `p = 0.0020` [exact `0.001953125`], energy `p = 0.0313` [exact `0.03125`]; set-level bootstrap diff `0.15`, `95% CI [0.075, 0.24375]`, `n=5`), pooling ****`160/160`** (`100.00%`; W95 `[97.66%, 100.00%]`; CP95 `[97.72%, 100.00%]`)** vs. `Widrow-Hoff` ****`136/160`** (`85.00%`; W95 `[78.65%, 89.71%]`; CP95 `[78.51%, 90.15%]`)** (`b=24, c=0, p_Holm,8 = 7.15e-07, FI = 7`), with `0.0` perm diff on all `5` sets and `BF16` QR dots **`3.8e-5–6.3e-5`** (`0.039%–0.061%` of rounding bound). As conditional within-state evidence at **`M = 96` (`185.09 ms` solve, `1` shared `ΔS` state)**, `Block Woodbury` retains ****`94/96`** (`97.92%`; W95 `[92.72%, 99.43%]`; CP95 `[92.68%, 99.75%]`)** vs. `Widrow-Hoff` ****`23/96`** (`23.96%`; W95 `[16.53%, 33.39%]`; CP95 `[15.83%, 33.75%]`)** (`b=72, c=1, p_Holm,8 = 1.25e-19, FI = 27`). In live `L16` forward passes (`NR-14 #3`), `BF16` matches `FP32` within `< 1e-5 nats` (`0.003549` vs. `0.003557 nats` KL, Top-1 **`257/265 = 96.98%`** on unrelated prose — small non-zero perturbation without `scope_vec`), while target-module `ΔNLL` is `-0.00563 nats` (`95% CI [-0.01391, 0.00404]`, spans zero).
3. **M4 `Looped Autopilot` (`NR-13 #2` Improved via 9-Feature Ridge Probe):** On `8+8 → 8+8` disjoint snippets (`256` cal → `256` eval tok, `0` word `13`-gram overlap), a closed-form `9`-feature Ridge probe (4-fold snippet-grouped CV `λ = 8.0`) raises token-level AUROC `0.70526 →` **`0.77045`** and unit-level accuracy from `170/256 (66.41%, S_proc 44.53%)` to **`192/256 (75.00%, S_proc 50.78%)`** (`b=38, c=16, p_Holm,8 = 0.0077, FI = 4`) vs. `7.2B` default `τ=0.62` at **`127/256 (49.61%, S_proc 0.39%)`** (`p_Holm,8 = 5.95e-08, FI = 21`). Non-clustered **snippet-level (`n = 16`) descriptive AUROC** is **`0.98438`** (Monte Carlo permutation test on `mean_diff`, `n_perm = 10,000` of `C(16,8) = 12,870`, `p_perm = 0.0005`; not a paired AUROC-difference test vs. scalar `e_t` `0.82813`, `mean_diff p_perm = 0.0072`). Exact bytewise `β = 0.0` `SHA-256` identity confirmed.
4. **M1 `Entity Sight` (`NR-13 #1` Refuted / `NR-14 #1` Template-Shortcut Discovery):** Scaling `Procrustes Q ∈ O(64)` (`dim O(64) = 2,016` DOF) to **`M = 128`** disjoint calibration entities (`4`-fold CV chose `ridge_identity = 0.15`, CV held-out cos **`0.28314`**) still fails to transfer to genuinely novel test templates (`TEST_ENTITIES_16`): in-sample **`-0.00235 → +0.56617`** vs. true OOS **`-0.00420 → +0.00357`** — exposing a **synthetic template-shortcut CV trap**. While `CV-Procrustes` is safer than raw-key or random-ortho steering (Top-1 `13/16` vs. `12/16` / `7/16`, KL `0.10849` vs. `0.37757` / `0.71404`, `ΔlogP` vs. random `+1.80769 nats` [`p_sign = 0.0042`]; binary Top-1 McNemar `p_Holm,8 = 0.1094, FI = 0`), relative to **unsteered baseline** first-token `ΔlogP` remains **`-0.10380 nats`** (`95% CI [-0.39561, 0.21328]`, `p_sign = 0.0768`; full multi-token **`-0.13276 nats`**, `95% CI [-0.38707, 0.12664]`, no separate full-answer-vs-unsteered sign test stored). `16/16` `from_bytes(..., num_heads=40)` (`<= 3305 B`), `0`-bit `.arkdb`, and `16/16` null-gate (`0.0` drift) pass cleanly.

---

## 1. Experimental Protocol & Statistical Transparency

- **Target Model:** `RWKV7-G1n-2.9B` (`rwkv7-g1n-2.9b-20261212-ctx65536.pth`, `32` layers, `40` heads × `64`, `C = 2560`, `SHA-256 = 2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32`).
- **Compute & Staging:** `NVIDIA Tesla T4` (`14912 MiB VRAM`), `8`-thread parallel HTTP `Range:` staging (`33.59 s`, `.pth` unlinked after load), matrix-fused `torch.matmul` WKV-7 DPLR recurrence.
- **Rounding & Precision Policy:** `Decimal(ROUND_HALF_UP)` at `2` d.p. for `%`, `W95`, `CP95`; full IEEE-754 float `p` stored in JSON and displayed consistently at **`4` d.p.** (or scientific `2` d.p. when `< 1e-3`, with `10`-significant-digit rounded float reference in Table 5); `5` d.p. for bootstrap CIs (`B = 10,000`) and cosines; `6` d.p. for live prose/target KL.
- **Fragility Index (`FI`) Definition:** Minimum number of paired discordant outcomes flipped from `b` (method win) to `c` (comparator win) required to push the unadjusted two-sided exact McNemar `p`-value to `>= 0.05` (`0` when already `>= 0.05`).
- **Clustered vs. Non-Clustered Inference:** Exact two-sided McNemar tests (`m = 8` Holm–Bonferroni family) treat paired units as independent; Holm correction controls multiplicity given valid constituent `p`-values, **not** within-cluster dependence. Because queries share scopes (`M3`), tokens share snippets (`M4`), and modules share `ΔS` states (`M5`), we **additionally report non-clustered summary tests**: `n = 16` entities (`M1` exact sign test), `n = 12` scopes (`M3` exact sign test), `n = 16` snippets (`M4` **Monte Carlo permutation test** on `mean_diff`, `n_perm = 10,000` of `C(16,8) = 12,870` balanced assignments), and `n = 5` independent `ΔS` sets (`M5` bootstrap CI + two-sided exact sign test **`p = 0.0625`**).
- **13-Gram Leakage Audits (all `0`):** M1 cal/test word overlap = `0`, M3 domain char overlap = `0`, M3 train/test char overlap = `0`, M4 cal/eval word overlap = `0`.

---

## 2. Closure #1: `M1 Entity Sight` — `M = 128` CV `Procrustes` & Template-Shortcut Diagnosis (`NR-14 #1`)

`ABTTEntityKeyWhitener` (`abtt_top_k = 4`) and `fit_key_to_receptance_procrustes_np` (`Q ∈ O(64)`, `dim O(64) = 2,016` DOF, `||Q^T Q - I||_∞ = 4.77e-07`) were fitted on `128` synthetic entity profiles (`8` domains × `8` regions × `2` groups) with `4`-fold CV over `ridge_identity ∈ {0.15, 0.5, 2.0, 8.0, 32.0}`.

- **CV Scores (same template family):** `0.15 → 0.28314`, `0.5 → 0.27112`, `2.0 → 0.21606`, `8.0 → 0.09413`, `32.0 → 0.02445` (best `λ = 0.15`).
- **Why CV Disagreed with True OOS (`NR-14 #1`):** All `128` calibration sentences shared the template `"Brief {dom}_{reg}_{grp}{idx} establishes review interval ..."`, letting `O(64)` align template-specific coordinates (`in-sample +0.56617`, `CV +0.28314`), whereas `TEST_ENTITIES_16` used novel domain templates (`Contract_`, `Ledger_`, `Vault_`, `Relay_`, `Freight_`, `Escrow_`), collapsing held-out alignment cosine to **`0.00357`** (vs. `-0.0042` unrotated).
- **Safety & Round-Trip:** `16/16 (100.00%, CP95 [79.41%, 100.00%])` `ARKPIN01.from_bytes(..., num_heads=40)` (`<= 3305 B`), `0`-bit `.arkdb` mutation, `16/16` `attend=None` null-gate (`max_abs_logit_drift = 0.0`).

| Arm (`n = 16` held-out novel-template entities) | Top-1 Retention | Mean KL (`nats`) | `ΔlogP` (1st tok, vs. unsteered) | `ΔlogP` (full multi-tok) | Live `L16 r_t` Margin |
| :--- | :--- | :---: | :--- | :--- | :---: |
| `unsteered` *(baseline)* | `16/16` *(ref)* | `0.00000` | `0.00000` | `0.00000` | `-0.11955` |
| `arm1_raw_key_no_proc` | **`12/16`** (`75.00%`; W95 `[50.50%, 89.82%]`; CP95 `[47.62%, 92.73%]`) | `0.37757` | `-1.52541` (95% CI `[-2.10271, -0.93258]`, `n=16`, `B=10000`, seed `20261801`) | `-1.85491` (95% CI `[-2.63521, -1.11501]`, `n=16`, `B=10000`, seed `20261821`) | `-0.07497` |
| `arm2_procrustes_r015_m128` | **`13/16`** (`81.25%`; W95 `[56.99%, 93.41%]`; CP95 `[54.35%, 95.95%]`) | `0.10849` | `-0.10380` (95% CI `[-0.38820, 0.21047]`, `n=16`, `B=10000`, seed `20261802`) | `-0.13276` (95% CI `[-0.39333, 0.13265]`, `n=16`, `B=10000`, seed `20261822`) | `-0.12297` |
| `arm3_procrustes_cv_m128` | **`13/16`** (`81.25%`; W95 `[56.99%, 93.41%]`; CP95 `[54.35%, 95.95%]`) | `0.10849` | `-0.10380` (95% CI `[-0.39561, 0.21328]`, `n=16`, `B=10000`, seed `20261803`) | `-0.13276` (95% CI `[-0.38707, 0.12664]`, `n=16`, `B=10000`, seed `20261823`) | `-0.12297` |
| `arm4_random_ortho_ctrl` | **`7/16`** (`43.75%`; W95 `[23.10%, 66.82%]`; CP95 `[19.75%, 70.12%]`) | `0.71404` | `-1.91149` (95% CI `[-2.82734, -0.99659]`, `n=16`, `B=10000`, seed `20261804`) | `-1.95614` (95% CI `[-2.88906, -1.05864]`, `n=16`, `B=10000`, seed `20261824`) | `-0.10827` |

**Entity-level (`n = 16`) exact sign tests:** `CV-Procrustes` first-token vs. unsteered `4 pos / 12 neg` (`p = 0.0768`); `CV-Procrustes` vs. random ortho **`14 pos / 2 neg` (`p = 0.0042`)** on both 1st-token (`mean diff = 1.80769`) and full multi-token (`mean diff = 1.82338`). Conclusion: **global linear `O(64)` `k → r` Procrustes is NOT a factual-boost mechanism** — it substantially reduces steering damage relative to raw/random vectors, while unsteered recall remains superior.

---

## 3. Closure #2: `M3 Dynamic Focus` — Pure Live `q_state` Dual Ridge Contrastive Readout (`NR-14 #2`)

Keeping `lex_weight = 0.0` and feeding ONLY the identical boilerplate tail `"Assistant: <think></think>\nreturn "` at query time, we trained a closed-form Dual Ridge multiclass readout (dual `48 × 48` Gram solve over `48` anchors) on `48` live `RWKV7-G1n-2.9B` slow-state (`48:64`) vectors (`12` homonym scopes × `4` paraphrased queries; `0` char `13`-gram overlap across scopes, train, and test). `4`-fold scope-balanced CV chose `λ = 0.05` (`83.33%` CV accuracy; fit wall time **`0.18 ms`**).

| Arm (`n = 24` held-out paraphrase queries, `12` scopes) | Mode | Accuracy (`ROUND_HALF_UP`) | Exact McNemar vs. Dual Ridge |
| :--- | :--- | :--- | :--- |
| `arm0_blind_suffix` | No `q_state`, tail only | **`2/24`** (`8.33%`; W95 `[2.32%, 25.85%]`; CP95 `[1.03%, 27.00%]`) | `b=21, c=0, p_Holm,8 = 4.77e-06, FI=6` |
| `arm1_random_qstate` | Norm-matched random `q_state` | **`1/24`** (`4.17%`; W95 `[0.74%, 20.24%]`; CP95 `[0.11%, 21.12%]`) | `b=23, c=1, p_Holm,8 = 1.19e-05, FI=6` |
| `arm2_raw_abtt_svd` | Unsupervised ABTT-SVD `q_state` | **`4/24`** (`16.67%`; W95 `[6.68%, 35.85%]`; CP95 `[4.74%, 37.38%]`) | `b=20, c=1, p_Holm,8 = 6.29e-05, FI=5` |
| **`arm3_dual_ridge_contrastive`** | **Pure `q_state` + Dual Ridge (`48` anchors)** | ****`23/24`** (`95.83%`; W95 `[79.76%, 99.26%]`; CP95 `[78.88%, 99.89%]`)** | *(reference)* |
| `hybrid_raw_abtt_plus_lex` *(secondary)* | Unsupervised `q_state` + lexical | **`14/24`** (`58.33%`; W95 `[38.83%, 75.53%]`; CP95 `[36.64%, 77.89%]`) | *(secondary baseline)* |
| **`hybrid_dual_ridge_plus_lex`** *(secondary)* | `0.65` Dual Ridge + `0.35` lexical | ****`24/24`** (`100.00%`; W95 `[86.20%, 100.00%]`; CP95 `[85.75%, 100.00%]`)** | *(secondary upper bound)* |

- **Non-clustered scope-level `n = 12` exact sign test:** `10 pos / 1 neg / 1 tie` (`p = 0.0117`, exact `0.01171875`) vs. `ABTT-SVD`; `11 pos / 0 neg / 1 tie` (`p = 9.77e-04`, exact `0.0009765625`) vs. random `q_state`.
- **Live `Zero-Harm` (`n = 16` unrelated prompts):** ****`16/16`** (`100.00%`; W95 `[80.64%, 100.00%]`; CP95 `[79.41%, 100.00%]`)** (`max_abs_logit_drift = 0.0`).
- **Disclosure (`NR-14 #2`):** `arm3` is a **supervised closed-form linear probe** trained on `48` labeled in-domain query states (`4` per scope), NOT zero-shot training-free routing. Additionally, 7-character scope ID codes (e.g., `EU-9410`) appear in both `HOMONYM_SCOPES` and `M3_TEST` (they do **not** appear in `M3_TRAIN`, so pure `q_state` Dual Ridge cannot memorize the code strings).

---

## 4. Closure #3: `M4 Looped Autopilot` — 9-Feature Closed-Form Ridge Surprise Probe (`NR-14 #4`)

On `8` routine + `8` hard calibration snippets (`256` tokens) → `8` routine + `8` hard held-out evaluation snippets (`256` tokens; `0` word `13`-gram overlap), we compare the `7.2B` default `τ=0.62`, calibrated `2.9B` quantile scalar `e_t` (`τ = 1.62606`), and a `9`-feature zero-overhead closed-form Ridge probe (`entropy_norm`, top-64 entropy, `margin_deficit`, `top1-top5`, `max_logp`, `velocity_jump`, `log1p(||h11||)`, `log1p(||h23||)`, `cos(h11, h23)`; `4`-fold snippet-grouped CV selected `λ = 8.0`, `τ_probe = 0.51215`).

| Arm (`n = 256` held-out tokens, `128` R + `128` H) | `S_proc` Autopilot % | Token Acc (`ROUND_HALF_UP`) | Token AUROC | Snippet AUROC (`n = 16`) & MC `mean_diff` `p` |
| :--- | :---: | :--- | :---: | :--- |
| `arm0_7b2_default_tau062` | `0.39%` | **`127/256`** (`49.61%`; W95 `[43.54%, 55.69%]`; CP95 `[43.32%, 55.90%]`) | `0.70526` *(shared `e_t`)* | `0.82813` (`p_mc = 0.0072`) |
| `arm1_2b9_quantile_e_t` | `44.53%` | **`170/256`** (`66.41%`; W95 `[60.42%, 71.91%]`; CP95 `[60.26%, 72.17%]`) | `0.70526` | `0.82813` (`p_mc = 0.0072`) |
| **`arm2_ridge_9feat_probe`** | **`50.78%`** | ****`192/256`** (`75.00%`; W95 `[69.35%, 79.91%]`; CP95 `[69.23%, 80.18%]`)** | **`0.77045`** | **`0.98438`** (`p_mc = 5.00e-04`) |

- **Exact bytewise `β = 0.0` `SHA-256` identity:** `True`.
- **Disclosure (`NR-14 #4`):** `7.2B` default `τ=0.62` collapses to `S_proc = 0.39%` on `2.9B` (mean routine `e_t = 1.51262` vs. hard `1.84513`), confirming cross-scale recalibration is mandatory. Token-level AUROC `0.77045` is bounded by routine sub-tokens inside hard prompts; the probe is supervised on `16` disjoint labeled snippets (not unsupervised). Note `p_mc` is a **Monte Carlo permutation test** (`10,000` of `12,870` balanced assignments) on each arm's hard-minus-routine `mean_diff`, **not** a paired AUROC-difference test comparing `0.98438` vs. `0.82813`.

---

## 5. Closure #4: `M5 Block Woodbury Plastic ChannelMix` — 5 Independent Sets (`n = 160`) & Conditional `M = 96` Live `2.9B` (`NR-14 #3`)

### 5.1 Part A: `5`-Set Independent Replication (`5` Disjoint `ΔS` States, `160` Real `2.9B` `ReLU²` Modules)

To mitigate the single-state clustering caveat from `Preprint #13`, we fit `5` **completely independent** `BlockWoodburyPlasticChannelMix` states on `5` disjoint domain corpora (`32` real `2.9B` `L16` `ReLU²` modules each):

| Domain Set (`M = 32`) | `Block Woodbury` (`BF16`, `mean cos`) | `Widrow-Hoff` (`mean cos`) | `(b, c)` | Unadj. Exact `p` (`FI`) | `FP32` Perm Diff | `BF16` QR Dot (`%` of bnd) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `finance` | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`0.8925`) | **`28/32`** (`87.50%`; W95 `[71.93%, 95.03%]`; CP95 `[71.01%, 96.49%]`) (`0.7937`) | `(4, 0)` | `0.1250` (`FI=0`) | `0.0` | `3.8e-05` (`0.039%`) |
| `systems` | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`0.901`) | **`31/32`** (`96.88%`; W95 `[84.26%, 99.45%]`; CP95 `[83.78%, 99.92%]`) (`0.7913`) | `(1, 0)` | `1.0000` (`FI=0`) | `0.0` | `6.3e-05` (`0.061%`) |
| `biology` | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`0.879`) | **`22/32`** (`68.75%`; W95 `[51.43%, 82.05%]`; CP95 `[49.99%, 83.88%]`) (`0.7409`) | `(10, 0)` | `0.0020` (`FI=2`) | `0.0` | `3.8e-05` (`0.039%`) |
| `logistics` | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`0.8929`) | **`29/32`** (`90.63%`; W95 `[75.78%, 96.76%]`; CP95 `[74.98%, 98.02%]`) (`0.8017`) | `(3, 0)` | `0.2500` (`FI=0`) | `0.0` | `5.1e-05` (`0.047%`) |
| `energy` | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`0.8816`) | **`26/32`** (`81.25%`; W95 `[64.69%, 91.11%]`; CP95 `[63.56%, 92.79%]`) (`0.7583`) | `(6, 0)` | `0.0313` (`FI=1`) | `0.0` | `5.5e-05` (`0.058%`) |

- **Set-level replication (`n = 5` independent sets):** Higher recall on **`5 / 5`** sets (**two-sided exact sign test `p = 0.0625`**; **`2 / 5`** sets individually reach unadjusted McNemar `p < 0.05`: biology `p = 0.0020` [exact `0.001953125`], energy `p = 0.0313` [exact `0.03125`]; finance `0.1250`, systems `1.0000`, logistics `0.2500`; set-level bootstrap diff `0.15`, `95% CI [0.075, 0.24375]`, `n = 5`, `B = 10,000`, seed `20261815`). Pooled significance must not be read as five individually significant replications.
- **Pooled unit-level (`n = 160` across `5` states):** `Block Woodbury` ****`160/160`** (`100.00%`; W95 `[97.66%, 100.00%]`; CP95 `[97.72%, 100.00%]`)** vs. `Widrow-Hoff` ****`136/160`** (`85.00%`; W95 `[78.65%, 89.71%]`; CP95 `[78.51%, 90.15%]`)** (`b=24, c=0, p_Holm,8 = 7.15e-07, FI = 7`).

### 5.2 Part B: Conditional Within-State `M = 96` Capacity Stress Test & End-to-End Live `2.9B` `L16` Audit

- **Vector Recall (`M = 96`, `1` shared `ΔS` state, solve time **`185.09 ms`**):** `Block Woodbury` (`BF16`) retains ****`94/96`** (`97.92%`; W95 `[92.72%, 99.43%]`; CP95 `[92.68%, 99.75%]`)** while sequential `Widrow-Hoff` collapses to ****`23/96`** (`23.96%`; W95 `[16.53%, 33.39%]`; CP95 `[15.83%, 33.75%]`)** (`b=72, c=1, p_Holm,8 = 1.25e-19, FI = 27`; conditional within-state evidence).
- **Live Unrelated Prose (`n = 16` sentences, `265` tokens — `NR-14 #3`):** `BF16` mean KL = **`0.003549 nats`** (`max = 0.005514 nats`) vs. `FP32` **`0.003557 nats`**; Top-1 retention is **identical** at ****`257/265`** (`96.98%`; W95 `[94.16%, 98.46%]`; CP95 `[94.14%, 98.69%]`)** for both `BF16` and `FP32` — proving `BF16` quantization adds `< 1e-5 nats` beyond `FP32`, **though perturbation is non-zero** when `scope_vec` gating is omitted.
- **Live Target Modules (`n = 16` prompts, `420` tokens — `NR-14 #3`):** `BF16` `ΔNLL` = `-0.00563` (95% CI `[-0.01391, 0.00404]`, `n=16`, `B=10000`, seed `20261831`), `FP32` `ΔNLL` = `-0.00663` (95% CI `[-0.01497, 0.00323]`, `n=16`, `B=10000`, seed `20261832`), `mean KL = 0.005202 nats` (`FP32: 0.005205 nats`), Top-1 ****`399/420`** (`95.00%`; W95 `[92.48%, 96.71%]`; CP95 `[92.46%, 96.88%]`)**. Single-layer `L16` injection preserves LM stability and dominates `Widrow-Hoff` in subspace recall (`94/96` vs. `23/96`), **but end-to-end `ΔNLL` CI spans zero at `M = 96`**.

---

## 6. Fixed `m = 8` Two-Sided Exact McNemar Holm–Bonferroni Ledger (Unit-Level Under Independence)

| Hypothesis ID | `n` | `(b, c)` | Exact `p` (4 d.p. / 10-sig rounded) | `p_Holm,8` (4 d.p. / 10-sig rounded) | `FI` (unadj.) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `H1_m1_cv_top1_vs_random_n16` | `16` | `(8, 2)` | `0.1094` (`0.109375`) | `0.1094` (`0.109375`) | `0` |
| `H2_m3_dual_ridge_vs_abtt_n24` | `24` | `(20, 1)` | `2.10e-05` (`2.098083496e-05`) | `6.29e-05` (`6.294250488e-05`) **(< 0.05)** | `5` |
| `H3_m3_dual_ridge_vs_random_n24` | `24` | `(23, 1)` | `2.98e-06` (`2.980232239e-06`) | `1.19e-05` (`1.192092896e-05`) **(< 0.05)** | `6` |
| `H4_m3_dual_ridge_vs_blind_n24` | `24` | `(21, 0)` | `9.54e-07` (`9.536743164e-07`) | `4.77e-06` (`4.768371582e-06`) **(< 0.05)** | `6` |
| `H5_m4_9feat_probe_vs_etq_tok` | `—` | `(38, 16)` | `0.0038` (`0.00383826588`) | `0.0077` (`0.007676531761`) **(< 0.05)** | `4` |
| `H6_m4_9feat_probe_vs_default_tok` | `—` | `(97, 32)` | `8.50e-09` (`8.498879647e-09`) | `5.95e-08` (`5.949215753e-08`) **(< 0.05)** | `21` |
| `H7_m5_pooled_5set_wb_vs_wh_n160` | `160` | `(24, 0)` | `1.19e-07` (`1.192092896e-07`) | `7.15e-07` (`7.152557373e-07`) **(< 0.05)** | `7` |
| `H8_m5_m96_wb_vs_wh_n96` | `96` | `(72, 1)` | `1.57e-20` (`1.567010952e-20`) | `1.25e-19` (`1.253608762e-19`) **(< 0.05)** | `27` |

---

## 7. Open Negative Results & Boundaries (`NR-14 #1..#4`)

- **`NR-14 #1` (`M1` Template-Shortcut CV Trap):** Global linear `O(64)` `k → r` `Procrustes` achieves `+0.28314` CV across same-template synthetic calibration folds yet only `+0.00357` true OOS across novel entity templates (`ΔlogP = -0.10380 nats` vs. unsteered, `p_sign = 0.0768`; full multi-token `-0.13276 nats`; `H1` `p_Holm,8 = 0.1094`). Recommended next step: replace global linear `Q` with multi-template contrastive calibration or drop linear steering when unsteered recall suffices.
- **`NR-14 #2` (`M3` Supervised Linear Readout & Scope-ID Disclosure):** `23/24` pure `q_state` relies on a separate `48`-anchor Dual Ridge probe (`4` labeled queries/scope), and `7`-char scope IDs appeared in `HOMONYM_SCOPES` & `M3_TEST` (not `M3_TRAIN`).
- **`NR-14 #3` (`M5` Weak Prose Perturbation & Null Single-Layer `ΔNLL`):** Without `scope_vec` gating, `M=96` `L16` hooks emit `0.003549 nats` mean KL on unrelated prose (`BF16 ≈ FP32` within `< 1e-5 nats`), and target-module `ΔNLL` (`-0.00563 nats`) spans zero (`95% CI [-0.01391, 0.00404]`). Multi-layer (`L13/L16/L24/L32`) scoped injection is required for end-to-end LM NLL gains.
- **`NR-14 #4` (`M4` Supervised Probe & Cross-Scale Collapse):** `7.2B` default `τ=0.62` yields `S_proc = 0.39%` on `2.9B`; the `9`-feature probe requires labeled snippets (`8+8`) and token-level AUROC `0.77045` reflects within-snippet boilerplate variance.

---

## 8. Verified 64-Hex `SHA-256` Provenance & Author Spend Disclosure

*Every full digest row below is programmatically asserted `len == 64` lowercase hexadecimal (`[0-9a-f]{64}`) during compilation.*

| Artifact | Full 64-Hex `SHA-256` (or Labeled 32-Hex Prefix) |
| :--- | :--- |
| `Clean-room JSON report (arkon_v1_0_18_closure_r2_cleanroom_report.json)` | `2ec4a91d947b0214a0d8336e1e914c0e743f415ec9fa71e0ee26a4fae8de3af4` |
| `Harness script (scripts/221_run_v1018_closure_r2.py, external manifest)` | `bc050e90227195495b5258ce5ba25e5f03f7e11c27f80b50087c2b281de9989c` |
| `Exact-CI audit JSON (arkon_v1_0_18_paper14_exact_ci_audit.json, external manifest)` | `829c2fcffd677a15c3fd4c0d7ae32621a2832b7ddaf65c0ebbaf1af3f5ead95f` |
| `rwkv7-g1n-2.9b-20261212-ctx65536.pth (HF checkpoint)` | `2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32` |
| `tools/arkon_entity_attend_sight.py (patched v1.0.17, untouched in v1.0.18)` | `ee525a24a133c17c5dfdccaf08af3c2b8a937b589685046507a5416b470a37d5` |
| `tools/arkon_attention_focus.py (untouched)` | `456b3b555b9057d4b20fa3fcfcde50ee9d8a48dc09d5e45c40db00e67e3aed76` |
| `tools/arkon_looped_autopilot.py (untouched)` | `51efbc50d7495cbffa8161c89db98e4fbb99825a8073d8b49cc3fac9c8eafa20` |
| `tools/arkon_channelmix_woodbury.py (untouched)` | `6f24456358bf7433dfe3d0c99f0bfe836f839d34a8f58d1e5df63ff2e407b7a7` |
| `M1 cal128 / test16 prompt hashes (32-hex prefixes)` | `98028a12ef3de60884f94d6ceb258cba / 35e1a355fa3e5af1b93e7e6fb7ce6d82` |
| `M3 train48 / test24 prompt hashes (32-hex prefixes)` | `0d3ace0cbb4db7361e483d66ba1aa8f6 / c0c21d314f09dd176dc5cad019b60b2a` |
| `M4 cal256 / eval256 prompt hashes (32-hex prefixes)` | `528e3726182de01915ec47fc70a70b5c / 99d0daa3526beb13b466c410eda7d3de` |
| `M5 unrelated prose16 hash` | `72cd95e6aaeb2ddd6c1f3833f706fd94e9fe5104975891705cc5f9ff5827fb9d` |

**Cost (author disclosure):** `$350` all-time (100% spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`, two days before `v1.0.0`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment.
