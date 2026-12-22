# From Blind Slot-1 Weight Shifting to Decayed QR-Orthogonal Slot-Delta Banks: A 7-Experiment Controlled Ablation and 3×2 WikiText-2 Factorial Study

**`Arkon v1.0.22` — Flagship Scientific Systems Preprint #18** *(Follow-Up Systems Research; Prior Preprint #17 DOI: [`10.5281/zenodo.25508453`](https://doi.org/10.5281/zenodo.25508453))*
**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) · **Date:** `2026-12-22 UTC` · **License:** `Apache-2.0`
**Motto:** **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**
**Publication Status:** *Self-deposited CERN Zenodo scientific preprint (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**).*


> **Renumbering & Post-R2 Editorial Disclosure:** This manuscript was audited by the 9-model multi-vendor LLM Consilium (R1 `9.30/10` → R2 `9.64/10`, `Freeze Ready`, attached as `arkon_paper18_slot_delta_consilium_reviews.json`) under its initial draft label `Preprint #17 / Arkon v1.0.21` prior to renumbering to **`Preprint #18 / Arkon v1.0.22`** (live `v1.0.21` already shipped `Mojo 1.3.0 + MAX 26.8.0` / `ARKTPN01` as Paper #17, DOI [`10.5281/zenodo.25508453`](https://doi.org/10.5281/zenodo.25508453)). Post-R2 copy-edits (`R2-01..R2-05`, `n=1 parity` labels, unified `64 noise chunks` wording, and explicit `art_retention_pct` outlier exclusion note) were applied with **zero changes to any measured values or raw report hashes**.

---

## Abstract

We investigate whether an LLM can replace growing KV-caches by shifting the latest hidden state into a fixed weight slot ("slot #1 FIFO shifting") across **7 sequential, strictly chained Colab `Tesla T4` experiments (`248 → 254`, `26669.42 s` ≈ `7.41 h` remote GPU time, `0 B` weights/datasets stored on local disk, `3` seeds `{0, 1, 2}` per cell)**. Three findings emerge — two of which are explicit **self-corrections** caught by adversarial controls:

1. **Blind slot-1 shifting fails (`248–249`, synthetic tokens).** Both detached and BPTT FIFO slot-1 shifts stay near the `6.25%` chance floor (`6.59%–8.37%` in `248`; `6.21%` and surprise-gated `6.19%` in `249`). Literal token-embedding shifting (`arm1_literal_emb_shift`) starts with `static_before = 5.21%` (vs. `53.39%` for non-shifting `arm0_static_no_shift`, rising to `11.33%` after 64 noise chunks, `static_after_64noise_pct`, `+6.12 pp`).
2. **Fixed-template MQAR exaggerates architectural gaps (`249–252 Part A`, synthetic tokens).** While QR-orthogonal `8.00 KiB` content-addressed slot-delta banks (one-quarter of `32.00 KiB` delta-matrix `FP16` state) outperformed `32.00 KiB` matrices on fixed-template `gap64`/`gap128` noise probes (`94.45%` vs. `47.22%` `lag1` in `250`) and a `24.00 KiB` split-head reached `100.00 ± 0.00%` `gap0` with emergent `4.38×` read-masked noise-sink routing (`251`), a rotated probe caught a **fixed-position template shortcut** (`rot_gap64_k1 = 0.00%` on the three `8 KiB` arms vs. `6.25%`/`8.07%` on `24/32 KiB`, consistent with reliance on the fixed overwrite template where `k1` was always planted at slot 0 and overwritten). Removing that identified shortcut (`RandMQAR`, `252 Part A`) eliminated the `100%` gap: `g0` fell to `40.39%–41.73%` overall (`23.01%–23.68%` persist; across `g0/g16/g64`: `38.89%–42.77%` overall, `21.83%–23.68%` persist; `sym64 p0/p1/p2: 27.60%–38.54%`), with `8.00 KiB` orthogonal banks retaining a modest `+4.25` to `+4.98 pp` **three-seed mean** edge on extreme `gap128` (`4,096`-token) noise (`21.66%` / `20.93%` vs. `16.68%`; though seed 1 favors `arm3`: `18.44% / 15.96%` vs. `23.40%`).
3. **Complete `3 × 2` factorial on real `Salesforce/wikitext-2-raw-v1` UTF-8 bytes (`252 Part B + 253 + 254`, trained `384 B` → streamed `4,096 B`, `0`-memory baseline `2.9525 bpb`).** Without decay (`w = 1.0`, `252 Part B`), `32.00 KiB` delta matrices degraded sharply in late-window BPB (`3.0359 bpb` overall, late `3.1357 bpb`, `2,048 B` cross-article distractor drift `-0.1414 bpb`; undecayed norm not logged in `252B`), while `8.00 KiB` QR-orthogonal `V`-slots stayed lower (`2.9193 bpb`, drift `-0.0142 bpb`; `253` `s=0` `n=1` parity check norm ratio `1.55×` at `2.8807 bpb`). Crucially, adding learned decay (`253`, serialized 4 d.p. `n=1` parity `2.8807 == 2.8807 bpb`) **reversed the ranking**: `RWKV-7 DPLR diag(w_t)` (`32.00 KiB`, mean `w = 0.6710`, constant-equivalent gate half-life `1.74 B`) achieved **`2.5876 bpb`** (observed mean endpoint norm ratio `1.00×`, `clean +0.0071 bpb`), beating scalar `Gated DeltaNet` (`2.6404 bpb`, mean `w = 0.6488`), half-decayed `24.00 KiB` two-tier (`2.6737 bpb`; a fully decayed `24 KiB` split-head was not tested), and undecayed `8.00 KiB` slots (`2.5876 − 2.9193 = −0.3317 bpb`). Finally, adding the same per-channel `diag(w_t)` gate to **`8.00 KiB` fixed QR-orthogonal `V`-slots + read-masked sink (`254`, serialized 4 d.p. `n=1` parity `2.5797 == 2.5797 bpb`)** reduced BPB by `0.2448` (`2.9193 → 2.6745 bpb`, `Δ = −0.2448`; `−0.2780` vs. `0`-memory), showing a **`2.40×` larger scalar→`diag(w)` gain** (`−0.1265` vs. `−0.0528 bpb`) than on `32.00 KiB` matrices, nearly matching `3×`-larger `24.00 KiB` half-decayed two-tier (`2.6737 bpb`, `Δ = +0.0008 bpb`) with **`52.9%` lower measured wall time (`2.12×` speedup)**, **`19.1%` lower measured wall time (`1.24×` speedup)** than `RWKV-7 32 KiB` (`189.2 s` vs. `233.9 s`), observed mean endpoint norm ratio **`1.01×`**, and smaller distractor drift (`−0.0031` vs. `−0.0049 bpb`) at **one-quarter (`4.0×` smaller) `FP16` recurrent-state footprint**. All experiments use compact `L = 4, D = 256, H = 4` models; multi-billion-parameter BPE validation remains open future work.

---

## 1. Motivation & Experimental Chain (`248 → 254`)

Every experiment in this series is chained via its predecessor's verified 64-hex `SHA-256` digest (`follows_report_sha256`), shares the identical backbone scale (`L = 4` causal Transformer blocks, `D = 256`, `H = 4`, `d_head = 64`), runs on Colab `Tesla T4` with `0 B` local weight storage, and reports `Decimal(ROUND_HALF_UP)` aggregates across `3` seeds `{0, 1, 2}` (`n = 1` parity-check runs explicitly marked).

| Step | Report | Scientific Question Tested | Primary Outcome |
| :---: | :--- | :--- | :--- |
| `248` | `arkon_state_to_weight_shift_hypothesis_report.json` | Does blind FIFO slot-1 shift work vs. delta matrix? | **Refuted:** `6.45%–8.37%` (`arm1` emb-shift `static_before 5.21%` vs. `arm0 53.39%`) vs. `99.98%` delta |
| `249` | `arkon_addressed_slot_register_report.json` | Do surprise gating, LRU, or content-addressed slots fix shifting? | Surprise gate fails (`6.19%`); LRU evicts under filler (`gap64 lag1 = 7.46%`, overall `15.49%`); `8 KiB` addressed beats `32 KiB` on `gap64 lag1` (`78.30%` vs. `29.52%`) |
| `250` | `arkon_hybrid_slot_delta_report.json` | Staged ablation: delta → QR+`k_drift` → fixed `Q` (`V`-only) | Delta alone collapses (`16.88%`); QR+`k_drift` cuts `\|cos\|` by `-43.4%` vs. `arm0` (`-34.0%` vs. `arm1`; `gap64 = 71.31%`); fixed `V`-only hits `gap128 lag1 = 72.66%` (`3.03×` `arm4`) |
| `251` | `arkon_balanced_sink_two_tier_report.json` | Equal per-key loss (`1:1:1`), read-masked noise sink, `24 KiB` split-head | `24 KiB` hits `100.00%` `gap0`; sink learns `4.38×` filler routing; **catches `rot64_k1 = 0.00%` shortcut** |
| `252` | `arkon_unbiased_realtext_slot_report.json` | `RandMQAR` (`Part A`, synthetic tokens) + real `WikiText-2` UTF-8 (`Part B`, `w=1`) | Fixed-position shortcut removed (`sym64` balanced); undecayed `32 KiB` late BPB reaches `3.1357` vs. `8 KiB` late BPB `2.9134/2.9155` |
| `253` | `arkon_decayed_rwkv7_control_wikitext2_report.json` | **Self-criticism control:** add `Gated DeltaNet` / `RWKV-7 diag(w)` decay | **Flips crown:** `RWKV-7 diag(w)` `32 KiB` hits **`2.5876 bpb`** (`1.00×` norm); serialized parity `2.8807 == 2.8807` |
| `254` | `arkon_decayed_orth_slots_wikitext2_report.json` | Complete `3×2` factorial: add `α_t` & `diag(w_t)` to `8 KiB` QR-orth `V`-slots | **`8 KiB diag(w)` hits `2.6745 bpb`** (`Δ = −0.2448`, `1.24×` faster, `4.0×` smaller state); serialized parity `2.5797 == 2.5797` |

*Serialized 4 d.p. cross-run reproduction verified:* `252` vs. `253` (`arm0_fixed_orth_k16_sink s=0`: `2.8807 == 2.8807 bpb`, matching `late_gain`, `repeat_8b`, `dist2048`) and `253` vs. `254` (`arm_rwkv7_dplr_diag_32kib s=0`: `2.5797 == 2.5797 bpb`, matching `late_gain`, `repeat_8b`, `decay_w_mean`; author-reported separate Google accounts / T4 VMs; rounded JSON alone cannot prove raw unrounded tensor identity).

---

## 2. Phase I — Refuting Blind Slot-1 Shifting (`248` & `249`, Synthetic Tokens)

### 2.1 Experiment `248`: Iso-Parameter Blind FIFO Weight Shifting (`3,427,844` params, `900` steps × `bs=32`, chance `6.25%`)

| Arm (`248`) | Params | `MQAR` (`mean ± σ`) | Static `1..8` (`before → after 64 noise`) | `motif_NLL` | Wall/seed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_static_no_shift` (no carry) | `3,427,844` | `6.61 ± 0.48%` | `53.39% → 53.39%` (`0.00 pp`) | `2.7188` | `37.1 s` |
| `arm1_literal_emb_shift` (literal token-emb shift) | `3,427,844` | `6.67 ± 0.63%` | `5.21% → 11.33%` (`6.12 pp`) | `2.7091` | `32.6 s` |
| `arm2_fifo_weight_detach` (detached FIFO shift) | `3,427,844` | `6.59 ± 0.66%` | `52.74% → 58.47%` (`5.73 pp`) | `2.7121` | `33.8 s` |
| `arm3_fifo_weight_bptt` (BPTT FIFO shift) | `3,427,844` | `8.37 ± 2.67%` | `51.43% → 60.03%` (`8.59 pp`) | `2.7108` | `38.3 s` |
| `arm4_vec_gate_carry` (gated vector carry) | `3,427,844` | `6.45 ± 0.91%` | `50.39% → 48.18%` (`-2.22 pp`) | `2.7007` | `38.0 s` |
| **`arm5_delta_matrix_state` (`RWKV-7` control)** | `3,427,844` | `99.98 ± 0.03%` | `72.66% → 68.10%` (`-4.56 pp`) | `0.0453` | `246.3 s` |

All non-addressed arms (`arm0..arm4`, where `arm0` is a static non-shifting control and `arm4` is a gated-vector carry control) show observed means near chance (`6.45%–8.37%`, `motif_NLL ≈ 2.70–2.72`). Literally overwriting token embeddings (`arm1_literal_emb_shift`) starts severely impaired on static bijection rules (**`static_before = 5.21%`**, vs. **`53.39%`** for non-shifting `arm0_static_no_shift`, rising to `11.33%` after 64 noise chunks, `static_after_64noise_pct`, `+6.12 pp`). *(Rounding note: `static_drift_mean_pp` values are independently averaged across seeds and rounded per JSON seed-level aggregates — e.g., `arm3`: displayed `60.03 − 51.43 = 8.60` vs. reported `8.59 pp`; `arm4`: displayed `48.18 − 50.39 = -2.21` vs. reported `-2.22 pp`.)*

### 2.2 Experiment `249`: Surprise Gating, LRU Eviction, and Content-Addressed Slots (`900` steps × `bs=32`, gaps `[0,0,1,2]`)

*(Transparency note: docstring comments in script `249` misstated `16.0 / 16.06 KiB`; actual tensor/JSON `state_bytes_fp16` at `H=4, K_h=8, d_head=64` are **`8,192 B (8.00 KiB)`** — `4.00×` smaller than `32,768 B` — and **`8,256 B (8.06 KiB)`** — **`3.97×`** smaller than `32,768 B`.)*

| Arm (`249`) | State FP16 | `gap0` | `gap16` OOD | `gap64` OOD | `OV0` | `motif_NLL` | Static Drift | Wall/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_fifo_bptt_k8` | `4.00 KiB` | `6.21 ± 1.28%` | `6.94%` | `7.16%` | `6.68%` | `2.7040` | `4.69 pp` | `45.6 s` |
| `arm1_surprise_shift_k8` (surprise gate) | `4.00 KiB` | `6.19 ± 1.05%` | `6.77%` | `7.07%` | `6.51%` | `2.7042` | `-4.95 pp` | `43.8 s` |
| **`arm2_kv_slot_addr_k32` (content-addressed)** | `8.00 KiB` | `72.05 ± 5.64%` | `69.08%` | `45.31%` | `59.89%` | `0.0436` | `0.78 pp` | `419.7 s` |
| `arm3_kv_slot_match_alloc_k32` (LRU match-or-alloc) | `8.06 KiB` | `71.25 ± 10.29%` | `43.36%` | `15.49%` | `63.11%` | `0.0244` | `-0.13 pp` | `517.5 s` |
| `arm4_delta_matrix_state` (`RWKV-7` control) | `32.00 KiB` | `99.91 ± 0.15%` | `97.20%` | `53.34%` | `99.91%` | `0.0485` | `-9.24 pp` | `288.4 s` |

Adding a learned scalar surprise gate (`arm1_surprise_shift_k8`) fails to lift blind slot-1 shifting (`6.19%`). LRU eviction (`arm3_kv_slot_match_alloc_k32`) achieves strong `motif_NLL` (`0.0244`) and `-0.13 pp` drift, yet collapses at `gap64` (`lag1 = 7.46%`, overall `15.49%`), consistent with eviction of the quiet planted key by `usage = 0.99 * usage + w` during 64 noise chunks. By contrast, simple content-addressed soft overwrite (`arm2_kv_slot_addr_k32`, `8.00 KiB`) outperforms `32.00 KiB` `arm4` on surviving 64 noise chunks (`lag1`: **`78.30%` vs. `29.52%`, `+48.78 pp`**; `lag3`: `31.60%` vs. `28.47%`), though `arm2` trails on `lag2` (`k3`: `30.55%` vs. `99.74%` at `gap0`, `9.72%` vs. `55.38%` at `gap64`).

---

## 3. Phase II — QR-Orthogonality, Noise Sink, and Shortcut Discovery (`250` & `251`, Synthetic Tokens)

### 3.1 Experiment `250`: Staged Ablation (`Convex → Delta → QR + k_drift → Fixed QR V-Only`)

| Arm (`250`) | State FP16 | `gap0` (`L2`, `OV`) | `gap64` (`L1`, `L3`) | `gap128` (`L1`, `L3`) | Key `\|cos\|` | `\|\|S\|\|_F` | `motif_NLL` | Wall/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_kv_slot_addr_k8` (convex baseline) | `8.00 KiB` | `82.57%` (`L2 48.61%`, `OV 84.64%`) | `46.62%` (`L1 75.18%`, `L3 39.76%`) | `27.54%` (`L1 41.15%`, `L3 22.92%`) | `0.3264` | `10.79` | `0.0592` | `388.2 s` |
| `arm1_kv_slot_delta_k8` (delta, random `K`) | `8.00 KiB` | `76.36%` (`L2 30.99%`, `OV 75.52%`) | `16.88%` (`L1 20.66%`, `L3 10.42%`) | `7.81%` (`L1 8.07%`, `L3 7.03%`) | `0.2799` | `13.86` | `0.1061` | `454.1 s` |
| **`arm2_kv_slot_orth_delta_k8` (QR + `k_drift`)** | `8.00 KiB` | `83.03%` (`L2 51.74%`, `OV 80.47%`) | `71.31%` (`L1 94.45%`, `L3 86.98%`) | `47.79%` (`L1 66.93%`, `L3 39.84%`) | `0.1846` | `14.42` | `0.0448` | `458.5 s` |
| **`arm3_fixed_orth_delta_k16` (fixed QR, `V`-only)** | `8.00 KiB` | `74.76%` (`L2 27.86%`, `OV 73.18%`) | `61.50%` (`L1 94.62%`, `L3 76.04%`) | `47.07%` (`L1 72.66%`, `L3 51.82%`) | `0.0000` | `23.12` | `0.0221` | `212.5 s` |
| `arm4_delta_matrix_k64` (`RWKV-7` control) | `32.00 KiB` | `99.96%` (`L2 100.00%`, `OV 99.83%`) | `65.63%` (`L1 47.22%`, `L3 44.96%`) | `46.61%` (`L1 23.96%`, `L3 23.18%`) | `—` | `54.16` | `0.0899` | `264.5 s` |

Error-correcting delta **without** orthogonality protection (`arm1`) degrades sharply (`gap64: 46.62% → 16.88%`, `gap128 L1: 41.15% → 8.07%`). Jointly adding QR-orthonormal key initialization plus damped key drift (`arm2`, learned `k_drift ≈ 0.118`) cuts off-diagonal `|cos|` by **`-43.4%` relative to `arm0`** (`0.3264 → 0.1846`; **`-34.0%` relative to delta-only `arm1`**, `0.2799 → 0.1846`), jumping `gap64` to **`71.31%`** (`L1 = 94.45%` vs. `47.22%`, `+47.23 pp`) and `gap128 L1` to **`66.93%`** (vs. `23.96%`). Factoring static QR-orthonormal keys into model weights (`arm3_fixed_orth_delta_k16`, **`V`-only**, also doubling slot count to `16` at `8.00 KiB`, `|cos| = 0.0000`, parallelized chunk addressing) hits **`gap128 L1 = 72.66%` (`3.03×` `arm4`)**, **`motif_NLL = 0.0221` (`4.07×` better)**, and runs **`2.16×` faster** than `arm2` (tradeoff: unstable `s=2` static drift `-35.94 pp`, mean `-14.45 pp`).

### 3.2 Experiment `251`: Balanced `1:1:1` Loss, Read-Masked Noise Sink, and `24.00 KiB` Split-Head

Auditing chunk-level `reduction="mean"` CE in `248–250` revealed that `k2` received **`3.0×` more gradient weight** (`1/3 + 1/6 = 0.500`) than `k3` (`1/6 = 0.167`) and `k1_OV` (`0.167`). Experiment `251` balances per-key weights (`k1:k2:k3 = 1:1:1`, `static = 0.5`, divisor `3.5`), adds a write-only **read-masked noise sink** (`slot 0` masked `-1e4` on read), and tests a heterogeneous `24.00 KiB` split-head (`H0–1` fixed QR `k32+sink` = `8 KiB`, `H2–3` delta `64×64` = `16 KiB`, zero extra projections).

| Arm (`251`) | State FP16 | `gap0` (`L2`) | `gap64` (`L1`) | `gap128` (`L1`) | `rot64` (`k1`, `k3`) | `cap4` (`g0 / g64`) | `motif_NLL` | `sink` (`plant / fill`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_orth_delta_k8_bal` | `8.00 KiB` | `62.44%` (`L2 41.58%`) | `53.30%` (`L1 62.15%`) | `45.96%` (`L1 53.91%`) | `32.90%` (`k1 0.00%`, `k3 38.02%`) | `24.22% / 23.70%` | `0.0398` | `—` |
| **`arm1_fixed_orth_k16_sink`** | `8.00 KiB` | `56.05%` (`L2 9.29%`) | `46.48%` (`L1 72.92%`) | `43.29%` (`L1 63.02%`) | `32.20%` (`k1 0.00%`, `k3 26.04%`) | `23.48% / 25.59%` | `0.0184` | `0.0566 / 0.0924` |
| `arm2_orth_delta_k8_sink` | `8.00 KiB` | `55.17%` (`L2 30.47%`) | `48.92%` (`L1 54.17%`) | `46.23%` (`L1 50.26%`) | `34.38%` (`k1 0.00%`, `k3 50.26%`) | `27.91% / 24.15%` | `0.0429` | `0.0806 / 0.1804` |
| **`arm3_two_tier_24kib` (split-head)** | `24.00 KiB` | `100.00%` (`L2 100.00%`) | `59.77%` (`L1 61.63%`) | `42.71%` (`L1 38.28%`) | `16.23%` (`k1 6.25%`, `k3 8.85%`) | `8.68% / 10.09%` | `0.0410` | `0.0108 / 0.0473` |
| `arm4_delta_matrix_k64_bal` | `32.00 KiB` | `100.00%` (`L2 100.00%`) | `67.97%` (`L1 60.76%`) | `39.78%` (`L1 21.88%`) | `20.31%` (`k1 8.07%`, `k3 4.95%`) | `13.37% / 11.66%` | `0.1496` | `—` |

Three findings stand out: (i) **`arm3_two_tier_24kib`** hits `100.00 ± 0.00%` `gap0` (`-25%` smaller than `32 KiB`), `motif_NLL = 0.0410` (`3.65×` better than `arm4`'s `0.1496`), and **`4.38×` emergent sink routing** (`0.0108` plant vs. `0.0473` filler, zero noise supervision; `arm2`: `2.24×`; `arm1`: `1.63×`); (ii) **`arm1_fixed_orth_k16_sink`** sets the series `motif_NLL` record (**`0.0184`, `8.13×` better than `arm4`**) and `2.19×–2.54×` higher zero-shot `cap4_gap64` (`25.59%` vs. `11.66%` / `10.09%`); and (iii) **crucial self-disclosure:** `rot_gap64_k1 = 0.00%` across all three `8 KiB` arms (`6.25%` / `8.07%` on `24/32 KiB`) exposed a **fixed-template shortcut** — consistent with reliance on the fixed overwrite template where `k1` was always planted at positions `0:3` and overwritten later.

---

## 4. Phase III — Randomized `RandMQAR` (`252 Part A`, Synthetic Tokens)

Experiment `252 Part A` (`bs = 64, 450 steps = 28,800 seqs/seed`, `lr = 1.1e-3`, exact equal per-query CE) removes the identified fixed-position template shortcut: 3 keys are placed at **random disjoint 3-token blocks** in `0..29`, overwrite picks a **uniform random key** (`75%` overwrite, `25%` none), and query order is permuted across `c1..c3`.

| Arm (`252 Part A`) | State FP16 | `g0` (`P`, `OV`) | `g16` | `g64` (`P`) | `g128` (**`P`**) | `sym64` (`p0/p1/p2`) | `cap4` (`g0 / g64`) | Wall/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_fixed_orth_k16_sink` | `8.00 KiB` | `40.39%` (`P 23.68%`, `OV 90.54%`) | `40.41%` | `38.89%` (`P 21.83%`) | `35.68%` (**`P 21.66%`**) | `29.86 / 34.55 / 36.11%` | `24.97% / 25.00%` | `123.8 s` |
| `arm1_orth_delta_k8_sink` | `8.00 KiB` | `40.57%` (`P 23.17%`, `OV 92.68%`) | `41.62%` | `42.77%` (`P 23.61%`) | `38.80%` (**`P 20.93%`**) | `27.60 / 35.42 / 36.29%` | `25.72% / 24.22%` | `262.6 s` |
| `arm2_two_tier_24kib` | `24.00 KiB` | `41.12%` (`P 23.01%`, `OV 95.37%`) | `41.80%` | `41.96%` (`P 22.03%`) | `37.59%` (**`P 17.28%`**) | `30.73 / 30.73 / 38.54%` | `25.32% / 25.72%` | `245.3 s` |
| `arm3_delta_matrix_k64` | `32.00 KiB` | `41.73%` (`P 23.33%`, `OV 96.85%`) | `41.54%` | `42.42%` (`P 22.67%`) | `37.93%` (**`P 16.68%`**) | `31.60 / 33.68 / 36.29%` | `25.42% / 24.22%` | `141.1 s` |

The `0.00%` shortcut disappears (`sym64 p0/p1/p2` spans `27.60%–38.54%`, though mild positional variance remains). Importantly, removing the fixed template **collapses the huge `100%` vs. `55–83%` separation seen in `248–251`**: at **`g0` only**, all four architectures fall within `40.39%–41.73%` overall (`23.01%–23.68%` persist); across **`g0/g16/g64`**, overall spans **`38.89%–42.77%`** and persistence spans **`21.83%–23.68%`** (`cap4`: `24.22%–25.72%`). On extreme `gap128` (`4,096` filler tokens), both `8.00 KiB` orthogonal banks hold a **three-seed mean** persistence edge over `32.00 KiB` `arm3` (`21.66%` / `20.93%` vs. `16.68%`, **`+4.98 / +4.25 pp`**), though on seed 1 specifically `arm3` leads (`23.40%` vs. `18.44%` / `15.96%`) — indicating a mean trend, not universal per-seed dominance.

---

## 5. Phase IV — Real `WikiText-2-raw-v1` `3 × 2` Factorial (`252 Part B`, `253`, `254`, UTF-8 Bytes)

All three real-text runs reference the **identical** `Salesforce/wikitext-2-raw-v1` UTF-8 byte corpus digest strings (`vocab = 256`; train `10,951,562 B`, `SHA-256: c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8`; test `1,292,013 B`, `SHA-256: aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc`, `60` Wikipedia articles), `bs = 64, steps = 300, n_chunks = 6, chunk_len = 64` (`7,372,800` real bytes/seed, `lr = 1.2e-3`), evaluated continuously over **`4,096 B` (`10.7×` training horizon, no state reset)** plus a **real-world `2,048 B` cross-article distractor probe** (Article A `256 B` → `2,048 B` unrelated Wikipedia articles → Article A continuation `256 B`).

| Arm | Run | State FP16 | Decay | `overall_bpb` (`mean ± σ`) | `late_bpb` (`3,072–4,095`) | `late_gain` | `repeat_8b` | `clean_gain` | `dist2048` | `norm` (`4096/384`) | Mean `w` | Wall/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_rwkv7_dplr_diag_32kib` | `253` | `32.00 KiB` | `diag(w_t)` | **`2.5876 ± 0.0069`** | `2.5792` | `+0.0319` | `2.6678` | `+0.0071` | `-0.0049` | `1.00×` | `0.6710` | `233.9 s` |
| `arm_gated_deltanet_32kib` | `253` | `32.00 KiB` | scalar `α_t` | **`2.6404 ± 0.0106`** | `2.6307` | `+0.0350` | `2.7154` | `+0.0057` | `-0.0030` | `0.99×` | `0.6488` | `235.8 s` |
| `arm_two_tier_dplr_24kib` | `253` | `24.00 KiB` | half `diag(w_t)` | **`2.6737 ± 0.0081`** | `2.6691` | `+0.0220` | `2.7369` | `+0.0062` | `-0.0127` | `1.41×` | `0.6402` | `401.8 s` |
| `arm_fixed_orth_k16_diag_8kib` | `254` | `8.00 KiB` | `diag(w_t)` | **`2.6745 ± 0.0221`** | `2.6647` | `+0.0329` | `2.7474` | `+0.0058` | `-0.0031` | `1.01×` | `0.7034` | `189.2 s` |
| `arm_fixed_orth_k16_scalar_8kib` | `254` | `8.00 KiB` | scalar `α_t` | **`2.8010 ± 0.0103`** | `2.7917` | `+0.0282` | `2.8500` | `+0.0033` | `-0.0027` | `1.00×` | `0.6379` | `193.4 s` |
| `arm1_orth_delta_k8_sink` | `252` | `8.00 KiB` | none (`1.0`) | **`2.9185 ± 0.0093`** | `2.9134` | `+0.0185` | `2.9401` | `-0.0001` | `-0.0079` | `—` | `—` | `421.6 s` |
| `arm0_fixed_orth_k16_sink` | `252` | `8.00 KiB` | none (`1.0`) | **`2.9193 ± 0.0396`** | `2.9155` | `+0.0145` | `2.9424` | `+0.0001` | `-0.0142` | `1.55×` *(s=0)* | `—` | `168.9 s` |
| `arm_nomem_local64` | `252` | `0.00 KiB` | n/a | **`2.9525 ± 0.0539`** | `2.9426` | `+0.0246` | `2.9713` | `+0.0000` | `+0.0000` | `—` | `—` | `52.4 s` |
| `arm2_two_tier_24kib` | `252` | `24.00 KiB` | none (`1.0`) | **`2.9662 ± 0.0191`** | `3.0139` | `-0.0868` | `2.9922` | `+0.0002` | `-0.0770` | `—` | `—` | `379.1 s` |
| `arm3_delta_matrix_k64` | `252` | `32.00 KiB` | none (`1.0`) | **`3.0359 ± 0.0413`** | `3.1357` | `-0.1911` | `3.0588` | `-0.0015` | `-0.1414` | `—` | `—` | `210.4 s` |

### Compact `3 × 2` Factorial Summary (`overall_bpb`, lower is better; `0`-memory = `2.9525 bpb`)

| Decay Mechanism | `8.00 KiB` QR-Orth `V`-Slots (`4.0×` smaller state) | `32.00 KiB` Delta Matrix | `Δ (8 KiB − 32 KiB)` |
| :--- | :---: | :---: | :---: |
| **None (`w = 1.0`, `252B`)** | **`2.9193`** *(norm `1.55×` on `253 s=0` parity at `2.8807`)* | `3.0359` (`late 3.1357`) | **`-0.1166`** (`8 KiB` lower) |
| **Scalar `α_t` (`254` / `253`)** | `2.8010` (`norm 1.00×`, `w=0.6379`) | **`2.6404`** (`norm 0.99×`, `w=0.6488`) | **`+0.1606`** (`32 KiB` lower) |
| **Per-channel `diag(w_t)` (`254` / `253`)** | **`2.6745`** (`norm 1.01×`, `w=0.7034`, `189.2 s`) | **`2.5876`** (`norm 1.00×`, `w=0.6710`, `233.9 s`) | **`+0.0869`** (`32 KiB` lower) |

**Three mechanistic takeaways:**
1. **Decay is the dominant observed real-text lever (`253` self-correction).** Undecayed `32.00 KiB` delta matrices degrade sharply in late-window BPB over the `10.7×` horizon (`early 2.9446 → late 3.1357 bpb`; `252B` did not log norm trajectories). Adding learned decay (`w ≈ 0.65–0.67`, **constant-equivalent gate half-life** `ln(0.5)/ln(w_mean) = 1.60–1.74 B`) keeps the observed mean endpoint norm ratio flat (`0.99×–1.00×`) and reduces BPB by `0.4483` (`3.0359 → 2.5876 bpb`, `Δ = −0.4483`; vs. undecayed `8 KiB` `2.5876 − 2.9193 = −0.3317 bpb`) — **reversing** the undecayed `252 Part B` ranking. *(Because update rules also differ between arms, decay is the dominant consistent lever rather than a uniquely isolated mathematical proof of divergence.)*
2. **Per-channel `diag(w_t)` yields `2.40×` larger gains on `8 KiB` than on `32 KiB`.** Switching `scalar → diag(w_t)` lowers BPB by `0.1265` on `8.00 KiB` QR-orth `V`-slots (`2.8010 → 2.6745`, `Δ = −0.1265`) vs. `0.0528` on `32.00 KiB` matrices (`2.6404 → 2.5876`, `Δ = −0.0528`).
3. **Empirical Pareto frontier (`L = 4, D = 256` measured runs):**
   - **Quality peak (`32.00 KiB` FP16 state):** `RWKV-7 DPLR diag(w_t)` (`2.5876 bpb`, `−0.3649` vs. `0`-mem, `clean +0.0071 bpb`).
   - **Memory-efficiency Pareto point (`8.00 KiB` FP16 state, one-quarter / `4.0×` smaller recurrent-state footprint):** `arm_fixed_orth_k16_diag_8kib` (`2.6745 bpb`, `−0.2780` vs. `0`-mem, `+0.0341` vs. `32 KiB` Gated DeltaNet, `+0.0008` vs. `3×`-larger `24 KiB` half-decayed two-tier `2.6737 bpb` with **`52.9%` lower measured wall time (`2.12×` speedup)**, **`19.1%` lower measured wall time (`1.24×` speedup)** than `RWKV-7 32 KiB`, observed mean endpoint norm ratio `1.01×`, constant-equivalent gate half-life `1.97 B`, smaller distractor drift `−0.0031` vs. `−0.0049 bpb`; a fully decayed `24 KiB` split-head was not tested).

---

## 6. Consolidated Negative Results & Limitations (`NR-18 #1..#5`)

- **`NR-18 #1` (Blind Slot-1 Shift Refuted):** Neither detached/BPTT FIFO slot-1 shifts nor surprise-gated shifts learn associative recall (`6.19%–8.37%` vs. `6.25%` chance); literal embedding shifting (`arm1_literal_emb_shift`) shows `static_before = 5.21%` vs. `53.39%` for non-shifting `arm0_static_no_shift` (`11.33%` after 64 noise chunks, `static_after_64noise_pct`, `+6.12 pp`).
- **`NR-18 #2` (Template Shortcut Caveat in `248–251`):** Fixed-position `MQAR` (`k1` always at `0:3` and overwritten) caused `rot_gap64_k1 = 0.00%` on `8 KiB` arms in `251`. Only `252 Part A` (`RandMQAR`) removes that identified fixed-position shortcut (while retaining mild positional variance and per-seed noise at `g128`).
- **`NR-18 #3` (Undecayed Comparisons Are Insufficient):** Had we stopped at `252 Part B`, we would have erroneously favored `8 KiB` slots over `32 KiB` delta matrices on real text (`2.9193` vs. `3.0359 bpb`). Experiment `253` showed that adding decay flips the ranking to `RWKV-7 32 KiB` (`2.5876 bpb`).
- **`NR-18 #4` (Scale, Tokenization & Transfer Boundary):** All seven runs use `L = 4, D = 256, H = 4` (`~3M` active params) on synthetic tokens (`248–252A`) or UTF-8 bytes (`252B–254`, `7,372,800 B/seed`; **3-seed decayed `clean_gain` means: `+0.0033` to `+0.0071 bpb`; individual decayed seeds: `+0.0024` to `+0.0083 bpb`; `≈ 0.000` without decay** — hence raw `bpb` deltas are reported rather than unstable division-by-near-zero `art_retention_pct` percentages, whose extreme raw-JSON outliers such as `−4407.25%` in undecayed `252B` are explicitly excluded from surfaced metrics). Multi-billion-parameter BPE-tokenized runs and deployment-throughput fused Triton/Pallas kernels remain untested future work.
- **`NR-18 #5` (Two-Tier `24 KiB` vs. `8 KiB diag(w)` & `n = 3` Seeds):** Half-decayed `24 KiB` (`253`, `2.6737 bpb`) **numerically edges** `8 KiB diag(w)` (`2.6745 bpb`) by `0.0008 bpb` (nearly identical observed means; neither superiority nor formal equivalence is established), and a fully decayed `24 KiB` split-head (`diag(w)` on all 4 heads) was not evaluated; `n = 3` seeds per cell supports descriptive/reproducible conclusions rather than formal asymptotic power claims. In `252 Part B`, `arm3` seed 2 finished cleanly (`2.9966 bpb`, included in the three-seed `3.0359` mean); `s=0` parity checks in `253/254` intentionally use `n = 1`.

---

## 7. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

*All report, runner, and audit digests below are computed locally over the exact 2-space LF disk files (`len == 64`, lowercase `[0-9a-f]`); dataset hashes record the digest strings logged consistently across `252–254`.*

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| Report `248` (`arkon_state_to_weight_shift_hypothesis_report.json`) | `9d6a48166828cc82eab654cca506ebebf1ebc0b8faa56eb554470abe7b81a958` |
| Report `249` (`arkon_addressed_slot_register_report.json`) | `4f335de15bd21a4891ecbd4e795d7b593e391b641ef807e92173c7529f1ad4dc` |
| Report `250` (`arkon_hybrid_slot_delta_report.json`) | `0031c178321b9e1dba860f265191d593f1b2b5f1926db65f658663da7c2c8c39` |
| Report `251` (`arkon_balanced_sink_two_tier_report.json`) | `e7e6569802752d9cddd0db41e95e76468e774153d2051d04aafa4d0ee3d3235b` |
| Report `252` (`arkon_unbiased_realtext_slot_report.json`) | `8e52d7271dcb0750a690ea0f432ae775b43c332a9f2bebd932aa72dd03e8979a` |
| Report `253` (`arkon_decayed_rwkv7_control_wikitext2_report.json`) | `422256c1f19cb2510dd959537ef1c56bea3c20b41242c9d4e92e7ec03f4f3e3d` |
| Report `254` (`arkon_decayed_orth_slots_wikitext2_report.json`) | `5d1e08009c680bab30393f0c0d5537dc99ac01e0d3c6c28207edf8013e3433e3` |
| Runner `248` (`248_test_state_to_weight_shift_hypothesis.py`) | `75062e726ffb0de826b4d2ffc76b019872f756f440460cb61760fb44a5c69bff` |
| Runner `249` (`249_test_addressed_slot_register_t4.py`) | `e9b417b41beca4f762fa89c862e84441cb9fbc1856991596371d4428649cfc6f` |
| Runner `250` (`250_test_hybrid_slot_delta_t4.py`) | `f6a509ff51809bebd44c351e670d0bfc6f59a3f13b56f4d192f34011cc373f55` |
| Runner `251` (`251_test_balanced_sink_two_tier_t4.py`) | `7b5a18fe73090a3b2257feb548b3177b75d83667544bbdeda93007f189874f3a` |
| Runner `252` (`252_test_unbiased_realtext_slot_t4.py`) | `b1c4efce764ca2f9f63a80cca3c42ff8e122026013806145f3444ba585a1e8f7` |
| Runner `253` (`253_test_decayed_rwkv7_control_wikitext2_t4.py`) | `6fe86dff780540dc632203fe71fdd41db94b1fdf9a024ecea2d2ca22be235d8c` |
| Runner `254` (`254_test_decayed_orth_slots_wikitext2_t4.py`) | `2ebc6cfa3f104311d26f5683780aad9c499d67edeee15d7d9829c5611e17c326` |
| Exact Audit (`arkon_v1_0_22_paper18_exact_audit.json`) | `47deba52c49be1c8244a8f9c8e8565af885ab1bc18d492397444e934a80f233e` |
| Dataset `wikitext-2-raw-v1` train (`10,951,562 B`) | `c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8` |
| Dataset `wikitext-2-raw-v1` test (`1,292,013 B`) | `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`100%` spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`, two days before `v1.0.0`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. Author reports clean deletion of all 7 Colab `Tesla T4` VMs (`0` orphan VMs) and `0 B` weights/datasets saved on local disk.
