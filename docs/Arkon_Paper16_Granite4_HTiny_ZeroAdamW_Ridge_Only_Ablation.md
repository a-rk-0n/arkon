# Substantially Lower Observed Drift Without Recall Recovery: A Zero-AdamW Ridge-Only Ablation of `Granite-4.0-H-Tiny` → `4 × RWKV-7 DPLR` (`0 B` Attention KV-Cache)

**Arkon `v1.0.20` — Flagship Scientific Systems Preprint #16 (Follow-Up Ablation to Preprint #15, DOI: [`10.5281/zenodo.25503399`](https://doi.org/10.5281/zenodo.25503399))**  
*Self-deposited scientific preprint archived on CERN Zenodo (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**).*  
**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-21`  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Pinned Clean-Room Report `SHA-256` (programmatically asserted `len = 64` hex, 2-space LF):** `fc6c6a9fc060c5e65030329bd473dbc461339e3e2c394c51ae68d1cdcbc41cd9`

> **Self-Audit Principle (Mixed Outcome Published Unedited):** Preprint #15 (`v1.0.19`, `DOI: 10.5281/zenodo.25503399`) found that `200`-step `lr = 2.5e-3` AdamW degraded closed-form Ridge fits on `8/8` layer-arm pairs and proposed **two follow-up tests (`NR-15 #6`)**: (i) evaluate the **zero-AdamW Ridge-only checkpoint (`0` gradient steps)** directly with held-out `λ` cross-validation, and (ii) if frozen projections remain insufficient, test low-LR end-to-end KL distillation. This preprint executes **(i)** on `1 × Tesla T4` (`14912 MiB`, **`2383.88 s`** remote wall, **`adamw_steps_total = 0`**, identical `suite_sha256` and `tools/arkon_granite4_nope_surgery.py` `SHA-256 = f10f5ded94338597f0a059e563d221261b3f414aaec283aaa094786edd9e1d8a`). **Outcome: consistent with optimization-driven drift, but recall remains absent.** Relative to `v1.0.19` *(cross-run descriptive comparison, Table 4; held-out `λ*` CV also changed)*, removing AdamW was associated with dramatically lower drift (`Slice D` KL fell **`÷28.95×`** on scalar [`1.52562 → 0.05269 nats`] and **`÷4.73×` / `÷5.61×`** on `RWKV-7` [`0.31838 → 0.06724 / 0.05671 nats`]; Python syntax rose **`9/24 & 11/24 → 24/24 (100.00%)`**; Top-1 rose **`10/48 → 46/48`** scalar and **`42/48 → 45/48`** `RWKV-7`). **Yet frozen-projection `W_o`-only Ridge still fails to unlock `RWKV-7 DPLR` recall or outperform zero-skip on LM/code quality:** `MQAR-Fuzzy (n = 120)` remains **`25/120 (20.83%)`** vs. scalar **`35/120 (29.17%)`** (**`H1` reversed**: `(0, 10)`, `p_Holm,7 = 0.0117`, `FI_sym = 2`, `FI_holm,7 = 1`) and NS vs. zero-skip `20/120` (`H2`: `p_Holm,7 = 0.3125`), while zero-skip retains lower `Slice D` KL (`0.04610 nats`), `48/48` Top-1, and `4/24 (52/72 UT)` Python vs. `0/24 (48/72 UT)` for every Ridge arm (`NIAH = 0/36` across all four `0 B` KV arms).

---

## Abstract

In Preprint #15 (`v1.0.19`), layerwise AdamW distillation (`lr = 2.5e-3`) severely degraded balanced closed-form Ridge fits when replacing the `4` `NoPE GQA` layers `[5, 15, 25, 35]` of `ibm-granite/granite-4.0-h-tiny` (`Apache-2.0`, `36` frozen `Mamba-2 + 64-Expert MoE` blocks) with `RWKV-7 DPLR` (`29.1973 MiB` `FP16` total state, `0 B` attention KV-cache). Here we examine the zero-AdamW Ridge-only regime (**`adamw_steps_total = 0`**), sweeping `λ ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` on a `32`-sequence train / `32`-sequence unseen held-out validation split of `cal_64` (`40` Ridge fits, `min heldout_val_mse` selection, zero `13`-gram overlap, all `5` arms pure neural — **no external `rfind` retrieval proxy**):

1. **Drift Greatly Reduced Without AdamW (Cross-Run Descriptive vs. `v1.0.19`, Table 4):** Held-out validation cosines span **`0.947834–0.992231`** across the **`8` selected `λ*` layer-arm pairs** (full `40`-fit sweep: `0.855616–0.992231`). Relative to `v1.0.19` *(separate `T4` run; held-out `λ*` CV also changed; no cross-run paired McNemar claimed)*, `Slice D` KL dropped from **`1.52562 → 0.05269 nats` (`÷28.95×`)** on scalar decay and **`0.31838 → 0.06724 / 0.05671 nats` (`÷4.73×` / `÷5.61×`)** on `RWKV-7` (`λ = 0.01` / CV `λ*`), Top-1 agreement rose from **`10/48 → 46/48`** (scalar) and **`42/48 → 45/48`** (`RWKV-7` CV), **Python syntax rose from `9/24 & 11/24 → 24/24 (100.00%)`**, and Python unit-test passes rose from **`9/72 & 22/72 → 48/72 (66.67%)`**. Against zero-skip (`48/48`), **no significant difference was detected** on `RWKV-7` CV `Slice D` Top-1 (`H6`: `(0, 3), p_Holm,7 = 0.7500`; not an equivalence test).
2. **Recall Still Fails Under Frozen Projections (`NR-16 #1..#3`):** Even with `0` AdamW steps and CV-tuned `λ*`, **`RWKV-7 DPLR` (`25/120 = 20.83%`, `cor=25, stale=0, other=95`) still scored *below* scalar decay (`35/120 = 29.17%`, `cor=35, stale=5, other=80`) on `MQAR-Fuzzy`** (**`H1` reversed**: `(0, 10)`, two-sided `p_exact = 0.0020`, `p_Holm,7 = 0.0117`, unadj. `FI_sym = 2`, Holm `FI_holm,7 = 1`), matched `λ = 0.01` on **binary correctness** (`H3`: `(0, 0), p_Holm,7 = 1.0000`, though error profiles differed: `5` vs. `0` stale traps), did not significantly beat zero-skip `20/120` (`H2`: `(5, 0), p_Holm,7 = 0.3125`), and lagged Teacher `95/120` (`H4`: `(70, 0), p_Holm,7 = 1.19e-20`, `FI_sym = 27`, `FI_holm,7 = 24`). **All four `0 B` KV arms scored `0/36` on `Exact NIAH`** (Teacher `32/36`, `E5: p_exact = 4.66e-10`), while **every Ridge arm scored `0/24` full-pass Python** (`48/72` UT, `24 wrong_output, 0 syntax_error`), vs. **zero-skip `4/24 (52/72 UT)`** and Teacher `24/24 (72/72 UT)`.
3. **Comparable `FP16` Teacher Parity Baseline Observed:** Direct parity gating (`kl < 0.005 nats && top1_match`) passed on **Teacher `FP16` and all `3` Ridge student arms** on this single probe *(zero-skip is absent from `cache_parity_all_arms`; Teacher is `O(N)` KV, not `O(1)`)*. Notably, unmodified **`teacher_fp16_ref` itself exhibited `max|dlogit| = 0.449219, mean = 0.080123, KL = 0.004104 nats`**, whereas `rwkv7_delta_ridge_cv` had **`max|dlogit| = 0.453125, KL = 0.000531 nats`** (`7.7×` smaller KL on this probe). These observations are **consistent with** `GraniteMoeHybrid` `FP16` chunk-vs-step numerical variation on this probe (they do not exhaustively rule out bugs on arbitrary inputs).
4. **Conclusion & Untested Candidate Follow-Up:** `W_o`-only Ridge calibration exhibited substantially lower drift while leaving `W_r, W_k, W_v` and gating vectors (`w_0, a_0, k_k, k_a, r_k`) frozen at naive unfolded-GQA initialization. **An untested candidate follow-up** is end-to-end low-LR KL distillation (e.g., `lr <= 1e-4`) unfreezing `W_r, W_k, W_v, w_0, a_0` and downstream alignment.

---

## 1. Protocol, Zero-AdamW Isolation & All-Arm Cache Parity

- **Exact Pairing with Preprint #15 (`v1.0.19`):** Identical donor `ibm-granite/granite-4.0-h-tiny` (`Apache-2.0`, `40` layers, attention indices `[5, 15, 25, 35]`, `12` Q heads / `4` KV heads / `head_dim = 128`, load `196.47 s` via `8`-thread parallel HTTP `Range:` staging), identical `tools/arkon_granite4_nope_surgery.py` (`SHA-256 = f10f5ded94338597f0a059e563d221261b3f414aaec283aaa094786edd9e1d8a`), identical `arkdb_o1_state` (`30,615,552 B` = `29.1973 MiB` `FP16`, `0 B` KV-cache at `128K`), and identical `suite_sha256` across all `5` suites (`cal_64, niah_36, mqar_120, py_24, slice_d_48`; **three recorded calibration/evaluation word `13`-gram overlap checks**: `cal_vs_mqar = cal_vs_py = cal_vs_sliced = 0`; `NIAH` overlap is not serialized in JSON).
- **Strict Zero-AdamW Discipline (Single Deterministic Held-Out Validation Split):** `adamw_steps_total = 0`. `cal_64` is partitioned deterministically into `32` calibration sequences (`cal_64[::2]`) and `32` unseen held-out model-selection sequences (`cal_64[1::2]`; not `k`-fold CV). For each of the `4` attention layers × `2` architectures (`mamba_scalar`, `rwkv7_delta`), we evaluate `λ ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` (`40` CPU Ridge fits) and select `λ*` strictly by **minimum `heldout_val_mse`**.
- **Pure-Neural `5`-Arm Design (No External Retrieval Proxy):** Unlike `v1.0.19`, `arm3` is **`arm3_rwkv7_delta_ridge_cv`** (pure neural `0 B` KV-cache), omitting the external UTF-8 `rfind` proxy control so every `0 B` KV arm is strictly pure neural.
- **No NVMe Spill Needed & `_fwd_last(logits_to_keep=1)`:** Removing `FP32` AdamW optimizer states eliminated NVMe paging completely on `1 × Tesla T4` (`14912 MiB`). Decode parity verification *(Teacher `O(N)` KV plus three Ridge student arms; zero-skip not probed)* used `_fwd_last(..., logits_to_keep=1)` and probe `"Cache check: recurrent layers preserve logits across decode steps."` (`kl_threshold = 0.005`).
- **Rounding & Direct Symmetric/Holm `FI` Ledger:** `Decimal(ROUND_HALF_UP)` at `2` d.p. for `%`, `W95` *(approximate Wilson)*, and `CP95` *(exact Clopper–Pearson)* — all `30` binomial metrics verified exact in `arkon_v1_0_20_paper16_exact_ci_audit.json`. Note Python `72` unit tests are clustered `3` per program (`n = 24`); UT binomial intervals are descriptive independence-model intervals, while `H7` tests program-level pass-all-3 (`n = 24`). Fixing `NR-15 #6`, the immutable `v1.0.20` JSON directly stores both `fi_symmetric_unadj` (`α = 0.05` discordant-pair reversal from `max(b, c)` toward `min(b, c)`) and step-down `fi_holm_m7`!
- **Cross-Run Comparison Caveat:** Comparisons against `v1.0.19` (`Table 4`) are **descriptive cross-run comparisons** between two separate `Tesla T4` runs sharing identical `suite_sha256` (**Teacher and zero-skip match across all Table 4 point estimates; bootstrap `CI95` endpoints differ slightly because `n_boot = 10,000` resampling seeds changed: `20261910` in `v1.0.19` vs. `20262010` in `v1.0.20`**, e.g. zero-skip `[0.04053, 0.05241]` vs. `[0.04043, 0.05233]`), because item-level outcomes are not stored across releases for paired cross-run McNemar testing.

### Table 1. Teacher + Three Ridge-Arm Decode Cache Parity Probe (`FP16`, `kl_threshold = 0.005 nats`)

| Arm | `max\|dlogit\|` | `mean\|dlogit\|` | `KL (nats)` | `top1_match` | `passed` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `teacher_fp16_ref` | `0.449219` | `0.080123` | **`0.004104`** | `True` | `True` |
| `mamba_scalar_ridge_cv` | `0.181641` | `0.034125` | **`0.000318`** | `True` | `True` |
| `rwkv7_delta_ridge_001` | `0.496094` | `0.051405` | **`0.000870`** | `True` | `True` |
| `rwkv7_delta_ridge_cv` | `0.453125` | `0.036508` | **`0.000531`** | `True` | `True` |

*Note:* Unmodified `teacher_fp16_ref` sets a comparable `FP16` chunk-vs-step baseline on this single probe (`max|dlogit| = 0.449219, KL = 0.004104 nats`), and `rwkv7_delta_ridge_cv` (`max|dlogit| = 0.453125, KL = 0.000531 nats`) shows **`7.7×` smaller KL divergence** than Teacher on this probe (consistent with `FP16` chunk-vs-step numerical variation, though a single probe cannot prove absence of bugs on arbitrary inputs).

---

## 2. Held-Out Ridge `λ` Cross-Validation (`40` Fits, `0` AdamW Steps)

### Table 2a. Selected `λ*` Summary (`min heldout_val_mse` on `cal_64[1::2]`)

*Note:* Notice `‖W_o‖_F / donor` spans `0.007–0.1269` across selected fits (full sweep `0.0014–0.24`): expected because `pre_wo` is RMS-normalized inside `TransplantedRWKV7DeltaLayer` whereas donor attention output norms are smaller. On `layer_5` `rwkv7_delta_sweep`, both `λ = 0.01` and `λ = 0.1` serialize as `heldout_val_mse = 5e-06` at `6` d.p.; the JSON records `selected_cv_lambda = 0.1` (which also has higher `heldout_val_cos = 0.992171` vs. `0.988758`), though strict unrounded `FP64` MSE ordering is not independently reconstructible from the `6`-d.p. serialized table alone. On `layer_25` `rwkv7_delta_sweep`, `λ* = 0.01` was chosen strictly by `min heldout_val_mse = 0.003467` (vs. `0.003479` at `λ = 0.1`, where `heldout_val_cos = 0.970426` vs. `0.970149`).

| Layer | Scalar Decay (`a_t = 0`): Selected `λ*` (Uncal. → Train / Val) | `RWKV-7 DPLR` Delta: Selected `λ*` (Uncal. → Train / Val) | CPU Fit Wall |
| :--- | :--- | :--- | :---: |
| `layer_5` | `λ*=0.01` (`-0.417774` → tr `0.997574` / val **`0.992231`**, MSE `3e-06`, `‖W_o‖_F/donor=0.0192`) | `λ*=0.1` (`0.015537` → tr `0.998838` / val **`0.992171`**, MSE `5e-06`, `‖W_o‖_F/donor=0.007`) | `65.49 s` |
| `layer_15` | `λ*=0.1` (`0.211617` → tr `0.996653` / val **`0.982072`**, MSE `0.000756`, `‖W_o‖_F/donor=0.02`) | `λ*=0.1` (`0.357407` → tr `0.996509` / val **`0.981899`**, MSE `0.000754`, `‖W_o‖_F/donor=0.0311`) | `63.98 s` |
| `layer_25` | `λ*=0.1` (`0.492245` → tr `0.992344` / val **`0.970824`**, MSE `0.003511`, `‖W_o‖_F/donor=0.0311`) | `λ*=0.01` (`0.531348` → tr `0.99664` / val **`0.970149`**, MSE `0.003467`, `‖W_o‖_F/donor=0.0854`) | `64.82 s` |
| `layer_35` | `λ*=0.1` (`0.460339` → tr `0.987631` / val **`0.947834`**, MSE `0.025382`, `‖W_o‖_F/donor=0.0823`) | `λ*=0.1` (`0.55895` → tr `0.990055` / val **`0.950819`**, MSE `0.023953`, `‖W_o‖_F/donor=0.1269`) | `64.99 s` |

### Table 2b. Full `40`-Fit Held-Out Ridge Sweep Audit (`cal_64[::2]` → `cal_64[1::2]`)

| Layer | Arch | `λ` | Train / Val Cos | Train / Val MSE | `var_alpha` | `‖W_o‖_F` (`ratio vs donor`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `layer_5` | `scalar` | `0.01` **← CV `λ*`** | `0.997574` / `0.992231` | `1e-06` / `3e-06` | `1.00597` | `0.3329` (`0.0192`) |
| `layer_5` | `scalar` | `0.1` | `0.994214` / `0.991536` | `3e-06` / `5e-06` | `1.0117` | `0.1374` (`0.0079`) |
| `layer_5` | `scalar` | `1.0` | `0.989685` / `0.987983` | `6e-06` / `7e-06` | `1.02557` | `0.0694` (`0.004`) |
| `layer_5` | `scalar` | `10.0` | `0.979654` / `0.978422` | `1.2e-05` / `1.4e-05` | `1.07475` | `0.0416` (`0.0024`) |
| `layer_5` | `scalar` | `100.0` | `0.944444` / `0.940888` | `3.3e-05` / `3.7e-05` | `1.24016` | `0.0235` (`0.0014`) |
| `layer_5` | `rwkv7_delta` | `0.01` | `0.999647` / `0.988758` | `0.0` / `5e-06` | `1.00142` | `0.1914` (`0.011`) |
| `layer_5` | `rwkv7_delta` | `0.1` **← CV `λ*`** | `0.998838` / `0.992171` | `1e-06` / `5e-06` | `1.00548` | `0.1208` (`0.007`) |
| `layer_5` | `rwkv7_delta` | `1.0` | `0.995516` / `0.990953` | `3e-06` / `7e-06` | `1.01948` | `0.0701` (`0.004`) |
| `layer_5` | `rwkv7_delta` | `10.0` | `0.986863` / `0.983685` | `9e-06` / `1.3e-05` | `1.06804` | `0.0418` (`0.0024`) |
| `layer_5` | `rwkv7_delta` | `100.0` | `0.972209` / `0.969413` | `2.5e-05` / `2.9e-05` | `1.31051` | `0.0296` (`0.0017`) |
| `layer_15` | `scalar` | `0.01` | `0.998422` / `0.981343` | `5.1e-05` / `0.000789` | `1.00389` | `0.6231` (`0.0322`) |
| `layer_15` | `scalar` | `0.1` **← CV `λ*`** | `0.996653` / `0.982072` | `0.000112` / `0.000756` | `1.01217` | `0.387` (`0.02`) |
| `layer_15` | `scalar` | `1.0` | `0.990275` / `0.979303` | `0.000388` / `0.000882` | `1.03992` | `0.2174` (`0.0112`) |
| `layer_15` | `scalar` | `10.0` | `0.969661` / `0.961904` | `0.00119` / `0.001535` | `1.10777` | `0.1065` (`0.0055`) |
| `layer_15` | `scalar` | `100.0` | `0.927671` / `0.922868` | `0.002448` / `0.002705` | `1.36329` | `0.0672` (`0.0035`) |
| `layer_15` | `rwkv7_delta` | `0.01` | `0.998424` / `0.981003` | `5e-05` / `0.000792` | `1.00394` | `0.9869` (`0.0509`) |
| `layer_15` | `rwkv7_delta` | `0.1` **← CV `λ*`** | `0.996509` / `0.981899` | `0.000115` / `0.000754` | `1.01222` | `0.6031` (`0.0311`) |
| `layer_15` | `rwkv7_delta` | `1.0` | `0.989638` / `0.978883` | `0.000389` / `0.000865` | `1.03924` | `0.3348` (`0.0173`) |
| `layer_15` | `rwkv7_delta` | `10.0` | `0.970718` / `0.963201` | `0.00117` / `0.001499` | `1.10436` | `0.163` (`0.0084`) |
| `layer_15` | `rwkv7_delta` | `100.0` | `0.931083` / `0.926376` | `0.002346` / `0.002585` | `1.35826` | `0.1049` (`0.0054`) |
| `layer_25` | `scalar` | `0.01` | `0.996458` / `0.970541` | `0.000257` / `0.003542` | `1.0026` | `1.0204` (`0.0502`) |
| `layer_25` | `scalar` | `0.1` **← CV `λ*`** | `0.992344` / `0.970824` | `0.000644` / `0.003511` | `1.00856` | `0.631` (`0.0311`) |
| `layer_25` | `scalar` | `1.0` | `0.977135` / `0.962425` | `0.002342` / `0.004534` | `1.0259` | `0.3292` (`0.0162`) |
| `layer_25` | `scalar` | `10.0` | `0.938467` / `0.92817` | `0.006578` / `0.008346` | `1.06649` | `0.1597` (`0.0079`) |
| `layer_25` | `scalar` | `100.0` | `0.863947` / `0.855616` | `0.013523` / `0.015142` | `1.21351` | `0.0994` (`0.0049`) |
| `layer_25` | `rwkv7_delta` | `0.01` **← CV `λ*`** | `0.99664` / `0.970149` | `0.000244` / `0.003467` | `1.00249` | `1.7357` (`0.0854`) |
| `layer_25` | `rwkv7_delta` | `0.1` | `0.992506` / `0.970426` | `0.000618` / `0.003479` | `1.00815` | `1.0618` (`0.0523`) |
| `layer_25` | `rwkv7_delta` | `1.0` | `0.977102` / `0.962067` | `0.002211` / `0.004408` | `1.02534` | `0.5689` (`0.028`) |
| `layer_25` | `rwkv7_delta` | `10.0` | `0.938953` / `0.928962` | `0.006448` / `0.00819` | `1.06596` | `0.2762` (`0.0136`) |
| `layer_25` | `rwkv7_delta` | `100.0` | `0.865546` / `0.857288` | `0.013311` / `0.014918` | `1.21602` | `0.1737` (`0.0086`) |
| `layer_35` | `scalar` | `0.01` | `0.993993` / `0.940339` | `0.002329` / `0.030575` | `1.00262` | `4.1746` (`0.1584`) |
| `layer_35` | `scalar` | `0.1` **← CV `λ*`** | `0.987631` / `0.947834` | `0.005627` / `0.025382` | `1.00676` | `2.1699` (`0.0823`) |
| `layer_35` | `scalar` | `1.0` | `0.971222` / `0.942456` | `0.014831` / `0.026162` | `1.01676` | `1.0514` (`0.0399`) |
| `layer_35` | `scalar` | `10.0` | `0.926279` / `0.904859` | `0.034115` / `0.038165` | `1.0407` | `0.5243` (`0.0199`) |
| `layer_35` | `scalar` | `100.0` | `0.872484` / `0.856819` | `0.06183` / `0.061732` | `1.15343` | `0.3753` (`0.0142`) |
| `layer_35` | `rwkv7_delta` | `0.01` | `0.995489` / `0.942715` | `0.001686` / `0.027696` | `1.00201` | `6.3253` (`0.24`) |
| `layer_35` | `rwkv7_delta` | `0.1` **← CV `λ*`** | `0.990055` / `0.950819` | `0.004303` / `0.023953` | `1.00542` | `3.3452` (`0.1269`) |
| `layer_35` | `rwkv7_delta` | `1.0` | `0.975539` / `0.946384` | `0.011958` / `0.024274` | `1.01398` | `1.6504` (`0.0626`) |
| `layer_35` | `rwkv7_delta` | `10.0` | `0.941773` / `0.920174` | `0.027746` / `0.032923` | `1.03579` | `0.8586` (`0.0326`) |
| `layer_35` | `rwkv7_delta` | `100.0` | `0.877673` / `0.862988` | `0.051018` / `0.051911` | `1.15529` | `0.6574` (`0.0249`) |

---

## 3. Five-Arm Pure-Neural Evaluation (`v1.0.20`, `0` AdamW Steps)

### Table 3. End-to-End Clean-Room Results (`Decimal ROUND_HALF_UP`, `W95` / `CP95`; `Slice D` Bootstrap `n_boot = 10,000, seed = 20262010`)

| Arm | KV Cache | `Exact NIAH` (`n=36`, `[512,1536,3072]`) | `MQAR-Fuzzy` (`n=120`) | Executable Python (`n=24`) | `Slice D` (`n=48`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `arm0_teacher_kv` | `O(N) Teacher KV` | **`32/36`** (`88.89%`; W95 `[74.69%, 95.59%]`; CP95 `[73.94%, 96.89%]`) `['12/12', '9/12', '11/12']` | **`95/120`** (`79.17%`; W95 `[71.05%, 85.47%]`; CP95 `[70.80%, 86.04%]`) (`cor=95, stale=20, other=5`) | **`24/24`** (`100.00%`; W95 `[86.20%, 100.00%]`; CP95 `[85.75%, 100.00%]`) (`72/72` UT, syn `24/24`, `wrong=0, syn_err=0`) | KL `0.00000` `[0.00000, 0.00000]` · T1 `48/48` |
| `arm0_neg_skip_wo_zero` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`20/120`** (`16.67%`; W95 `[11.06%, 24.35%]`; CP95 `[10.49%, 24.56%]`) (`cor=20, stale=5, other=95`) | **`4/24`** (`16.67%`; W95 `[6.68%, 35.85%]`; CP95 `[4.74%, 37.38%]`) (`52/72` UT, syn `24/24`, `wrong=20, syn_err=0`) | KL `0.04610` `[0.04043, 0.05233]` · T1 `48/48` |
| `arm1_mamba_scalar_ridge_cv` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`35/120`** (`29.17%`; W95 `[21.78%, 37.84%]`; CP95 `[21.23%, 38.16%]`) (`cor=35, stale=5, other=80`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`48/72` UT, syn `24/24`, `wrong=24, syn_err=0`) | KL `0.05269` `[0.04469, 0.06164]` · T1 `46/48` |
| `arm2_rwkv7_delta_ridge_001` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`25/120`** (`20.83%`; W95 `[14.53%, 28.95%]`; CP95 `[13.96%, 29.20%]`) (`cor=25, stale=5, other=90`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`48/72` UT, syn `24/24`, `wrong=24, syn_err=0`) | KL `0.06724` `[0.05492, 0.08131]` · T1 `44/48` |
| `arm3_rwkv7_delta_ridge_cv` | `0` | **`0/36`** (`0.00%`; W95 `[0.00%, 9.64%]`; CP95 `[0.00%, 9.74%]`) `['0/12', '0/12', '0/12']` | **`25/120`** (`20.83%`; W95 `[14.53%, 28.95%]`; CP95 `[13.96%, 29.20%]`) (`cor=25, stale=0, other=95`) | **`0/24`** (`0.00%`; W95 `[0.00%, 13.80%]`; CP95 `[0.00%, 14.25%]`) (`48/72` UT, syn `24/24`, `wrong=24, syn_err=0`) | KL `0.05671` `[0.04771, 0.06675]` · T1 `45/48` |

### Table 4. Cross-Run Descriptive Comparison: `v1.0.19` (`200`-Step AdamW) → `v1.0.20` (`0`-Step Ridge)

*Descriptive cross-run table (identical `suite_sha256` and `tools/arkon_granite4_nope_surgery.py`, separate `T4` executions; no cross-run paired McNemar claimed).*

| Comparison | `MQAR-Fuzzy` (`n=120`) | Python Syntax & UT | `Slice D` KL (`nats`) | `Slice D` Top-1 (`48`) |
| :--- | :---: | :---: | :---: | :---: |
| Teacher (`O(N)` KV) | `95/120` → **`95/120`** | `24/24` → **`24/24`** (`72/72` → **`72/72`** UT) | `0.00000` → **`0.00000`** (identical ref) | `48/48` → **`48/48`** |
| Zero-skip (`W_o=0`, `0 B` KV) | `20/120` → **`20/120`** | `24/24` → **`24/24`** (`52/72` → **`52/72`** UT) | `0.04610` → **`0.04610`** (identical ref) | `48/48` → **`48/48`** |
| Scalar decay (`v1.0.19` AdamW → `v1.0.20` Ridge CV) | `45/120` → **`35/120`** | `9/24` → **`24/24`** (`9/72` → **`48/72`** UT) | `1.52562` → **`0.05269`** (KL ÷28.95×) | `10/48` → **`46/48`** |
| `RWKV-7` (`v1.0.19` AdamW → `v1.0.20` Ridge `λ=0.01`) | `25/120` → **`25/120`** | `11/24` → **`24/24`** (`22/72` → **`48/72`** UT) | `0.31838` → **`0.06724`** (KL ÷4.73×) | `42/48` → **`44/48`** |
| `RWKV-7` (`v1.0.19` AdamW → `v1.0.20` Ridge CV `λ*`) | `25/120` → **`25/120`** | `11/24` → **`24/24`** (`22/72` → **`48/72`** UT) | `0.31838` → **`0.05671`** (KL ÷5.61×) | `42/48` → **`45/48`** |

---

## 4. Fixed `m = 7` Two-Sided Exact McNemar Holm–Bonferroni Ledger (Unit-Level; Independence Assumed)

*All `7` primary tests are two-sided exact McNemar (`independence across paired prompts assumed, not demonstrated`). Both unadjusted `α = 0.05` symmetric reversal fragility (`FI_sym`) and step-down `m = 7` Holm-adjusted reversal fragility (`FI_holm,7`) are computed directly in the immutable clean-room JSON and re-verified here.*

| Hypothesis ID | `n` | `(b, c)` | Exact `p` (4 d.p. / 10-sig rounded) | `p_Holm,7` (4 d.p. / 10-sig rounded) | `FI_sym` / `FI_holm,7` |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `H1_mqar_delta_cv_vs_scalar_cv_n120` | `120` | `(0, 10)` | `0.0020` (`0.001953125`) | `0.0117` (`0.01171875`) **(< 0.05)** *(reversed: 2nd > 1st)* | `2` / `1` |
| `H2_mqar_delta_cv_vs_skip_neg_n120` | `120` | `(5, 0)` | `0.0625` (`0.0625`) | `0.3125` (`0.3125`) | `0` / `0` |
| `H3_mqar_delta_cv_vs_delta_001_n120` | `120` | `(0, 0)` | `1.0000` (`1`) | `1.0000` (`1`) | `0` / `0` |
| `H4_mqar_teacher_vs_delta_cv_n120` | `120` | `(70, 0)` | `1.69e-21` (`1.694065895e-21`) | `1.19e-20` (`1.185846126e-20`) **(< 0.05)** | `27` / `24` |
| `H5_sd_top1_delta_cv_vs_scalar_cv_n48` | `48` | `(0, 1)` | `1.0000` (`1`) | `1.0000` (`1`) | `0` / `0` |
| `H6_sd_top1_delta_cv_vs_skip_neg_n48` | `48` | `(0, 3)` | `0.2500` (`0.25`) | `0.7500` (`0.75`) | `0` / `0` |
| `H7_py_delta_cv_vs_skip_neg_n24` | `24` | `(0, 4)` | `0.1250` (`0.125`) | `0.5000` (`0.5`) | `0` / `0` |

---

## 5. Exploratory Secondary Pairs (Unadjusted Exact McNemar, Outside `m = 7` Family)

| Comparison ID | `(b, c)` | Unadj. Exact `p` (4 d.p. / 10-sig rounded) | `FI_sym` |
| :--- | :---: | :--- | :---: |
| `E1_py_teacher_vs_delta_cv_n24` | `(24, 0)` | `1.19e-07` (`1.192092896e-07`) *(first > second)* | `7` |
| `E2_py_delta_cv_vs_delta_001_n24` | `(0, 0)` | `1.0000` (`1`) | `0` |
| `E3_py_delta_cv_vs_scalar_cv_n24` | `(0, 0)` | `1.0000` (`1`) | `0` |
| `E4_sd_top1_delta_cv_vs_delta_001_n48` | `(3, 2)` | `1.0000` (`1`) | `0` |
| `E5_niah_teacher_vs_delta_cv_n36` | `(32, 0)` | `4.66e-10` (`4.656612873e-10`) *(first > second)* | `10` |

---

## 6. Consolidated Findings & Remaining Negative Results (`NR-16 #1..#4`)

- **`NR-16 #1` (Reversed `H1` Persists With `0` AdamW Steps):** Even after completely removing AdamW and selecting `λ*` by held-out validation MSE, **`arm3_rwkv7_delta_ridge_cv` (`25/120 = 20.83%`, `cor=25, stale=0, other=95`) scored significantly *below* `arm1_mamba_scalar_ridge_cv` (`35/120 = 29.17%`, `cor=35, stale=5, other=80`)** on `MQAR-Fuzzy` (`H1`: `(0, 10)`, `p_exact = 0.001953125`, `p_Holm,7 = 0.01171875`, `FI_sym = 2`, `FI_holm,7 = 1`). Notice `arm3`'s `stale_trap = 0` again masks `95/120` off-target/invalid outputs rather than accurate overwriting! Also note `arm3` CV `λ*` matched fixed `λ = 0.01` on **binary correctness** (`25/120`, `H3`: `(0, 0), p_Holm,7 = 1.0`), though error profiles differed (`0` vs. `5` stale traps).
- **`NR-16 #2` (Zero-Skip Outperforms Ridge Arms on KL, Top-1 & Python Point Estimates; Delta-CV vs. Zero-Skip NS on `MQAR`):** Against `arm0_neg_skip_wo_zero` (`20/120` `MQAR`, `KL = 0.04610 nats`, `48/48` Top-1, Python `4/24 [52/72 UT]`), point estimates favor Ridge on `MQAR-Fuzzy` (`35/120` scalar, `25/120` delta), **but `H2` (delta-CV vs. zero-skip; scalar vs. zero-skip is not in the `m=7` ledger) is non-significant** (`(5, 0), p_Holm,7 = 0.3125`), while zero-skip retains **lower `Slice D` KL** (`0.04610` vs. `0.05671 nats`; Top-1 `48/48` vs. `45/48`, `H6: p_Holm,7 = 0.7500`), and **higher Python pass rate** (`4/24 [52/72 UT]` vs. `0/24 [48/72 UT]`, `H7: p_Holm,7 = 0.5000`). This pattern is consistent with the `36` frozen `Mamba-2 + 64-Expert MoE` blocks carrying clean general syntax in the absence of AdamW drift, while `W_o`-only Ridge adds small residual perturbation without unlocking associative recall.
- **`NR-16 #3` (Zero Full-Pass Python & Zero Pure-Neural `Exact NIAH`):** All three Ridge arms achieved **`24/24 (100.00%)` valid Python syntax** and **`48/72 (66.67%)` unit tests** — showing no `syntax_error` failures (vs. `15` scalar and `13` delta in `v1.0.19`) — yet failed **every** problem on logic (`passed_all_3 = 0, wrong_output = 24`, vs. Teacher `24/24 [72/72 UT]`, `E1: p_exact = 1.19e-7, FI_sym = 7`). Pure-neural `Exact NIAH` stayed **`0/36`** across all four `0 B` KV arms (Teacher `32/36`, `E5: p_exact = 4.66e-10, FI_sym = 10`).
- **`NR-16 #4` (Boundary of Evidence & Untested Candidate Follow-Up):** This run executes the `NR-15 #6` zero-AdamW follow-up (with direct `FI_sym` & `FI_holm,7` in raw JSON plus a Teacher cache-parity baseline) and is **consistent with** `lr = 2.5e-3` AdamW contributing to the drift seen in `v1.0.19` *(cross-run comparison; held-out `λ*` CV also changed)*. **Open hypothesis (untested):** frozen-projection `W_o`-only Ridge leaves `W_r, W_k, W_v` and `RWKV-7` gates (`w_0, a_0, k_k, k_a, r_k`) fixed at unfolded-GQA initialization; testing **end-to-end low-LR KL distillation (e.g., `lr <= 1e-4`, `gradient_checkpointing` on multi-GPU / TPU)** with unfrozen projections and gates is a candidate next experiment, not yet demonstrated to solve recall.

---

## 7. Verified 64-Hex `SHA-256` Provenance & Author Spend Disclosure

*Every digest below is programmatically asserted `len == 64` lowercase hexadecimal (`[0-9a-f]{64}`) during compilation.*

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Clean-room JSON v1.0.20 (arkon_v1_0_20_granite4_ridge_only_cleanroom_report.json)` | `fc6c6a9fc060c5e65030329bd473dbc461339e3e2c394c51ae68d1cdcbc41cd9` |
| `Baseline JSON v1.0.19 (arkon_v1_0_19_granite4_surgery_cleanroom_report.json)` | `35a39cdf74027df16b0236977e1acf52c5f88534c8ce7c0da0964e772eae28d6` |
| `Colab T4 runner (scripts/227_run_v1020_granite4_ridge_only_ablation.py)` | `1b28f5c2fc43fa6125df8b48aecdf14bc143c0d488c29a8ed6189422e0e5b0db` |
| `Exact-CI & Holm audit JSON (arkon_v1_0_20_paper16_exact_ci_audit.json)` | `eecdbc75cf00b900fbc32ef24d8eeb60601c84de6f9f2a6b85feb7007d88ab31` |
| `tools/arkon_granite4_nope_surgery.py (Apache-2.0, unchanged from v1.0.19)` | `f10f5ded94338597f0a059e563d221261b3f414aaec283aaa094786edd9e1d8a` |
| `Exported Ridge-CV weights (arkon_granite4_htiny_4rwkv7_ridge_cv_layers.safetensors, 75,600,160 B)` | `952fd0f1af35faa91f2e33be00327274e17f1ee95c65241375c28bb045a0dc89` |
| `cal_64 suite prompt SHA-256 (identical to v1.0.19)` | `2a782e6965ccac2e507ad1b49ab07eb495d9cd526f2296ba7b12f96ae88c19f8` |
| `niah_36 suite prompt SHA-256 (identical to v1.0.19)` | `982a5ddaa8f5f08630c03864c6709c76621701fc9c414dc260b406163b580ff6` |
| `mqar_120 suite prompt SHA-256 (identical to v1.0.19)` | `c97fc4e19e5f7dac54e22eec028cf618e8cdc44613b87cb134fc1db2f41a0881` |
| `py_24 suite prompt SHA-256 (identical to v1.0.19)` | `720571a486d90b121de5ab80ee69f4adcf9ba467d3380ea3fcb2a7c0adb5253f` |
| `slice_d_48 suite prompt SHA-256 (identical to v1.0.19)` | `2b0d271d03907a083dc75b9ba1b38380028d8d4f198fe49fe98d9366b3969a02` |

**Cost (author-reported subscription expenditure, not measured cloud experiment cost):** `$350` all-time (100% spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`, two days before `v1.0.0`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment.
