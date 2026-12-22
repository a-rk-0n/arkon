# `RWKV-7` on Single-Chip `TPU v5e-1` (`15.75 GiB` HBM): Mosaic Pallas VMEM Kernels, Neumann Custom-VJP, `ReLU²` Top-k, State-Fork `OneScript` CodeT, Speculative `EAGLE`, 32-Layer Causal MRI, and Negative Results

> **`Arkon v1.0.25` — Flagship Scientific Systems Preprint #21 (Revision R4 — post-Consilium R3 precision erratum)**
> **Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
> **Author:** Mike Mantush (ORCID: `0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-22`
> **Prior Preprint #20 DOI:** [`10.5281/zenodo.25541040`](https://doi.org/10.5281/zenodo.25541040) (Concept [`10.5281/zenodo.25541039`](https://doi.org/10.5281/zenodo.25541039)) · **Prior Software `v1.0.24` DOI:** [`10.5281/zenodo.25540935`](https://doi.org/10.5281/zenodo.25540935)
> **Publication Status:** *Prepared for self-deposition on CERN Zenodo (multi-vendor LLM Consilium audited; not peer-reviewed by an academic journal or conference). Note: the companion LaTeX PDF is a condensed edition; full narrative and Appendix A appear in this Markdown manuscript.*
> **Rounding & Archive Hygiene:** *Immutable JSON summary fields take precedence; derived ratios/deltas/unit conversions use `Decimal(ROUND_HALF_UP)` (Appendix A lists recomputed derived entries). All 13 archived reports passed secret/account-handle scanning (`hygiene_hits = 0`). Excluded local files: `tpu_v5e1_1chip_int8_int4_summary.json` (contains internal account handle strings) and two superseded CPU-estimate files (`benchmark_sprint1_full_pipeline.json`, `benchmark_sprint2_pallas_mxu.json`).*

---

## Abstract

We consolidate and transparently audit **`13` immutable experimental report files (`8 + 1 + 1 + 2 + 1 = 13`, `2026-11-28`–`2026-12-05` where timestamps are recorded)** for the `RWKV-7` `JAX / Mosaic TPU` stack: **`8` single-chip TPU-associated reports** (`v5e1_bench`, `matrix_1chip`, `neumann_relu2` recording `TPU v5e-1 / JAX 0.11.2`; `state_fork` recording `1` TPU chip / `JAX 0.11.2` without generation string; `eagle_v5e1` recording `TPU v5 lite` without JAX version; and `mri_32l`, `causal_32l`, `slotbank` omitting explicit `tpu_kind`/`jax_version`, inferred as `v5e-1` from filenames/author record), **`1` `2× Tesla T4` `EAGLE` report** (filename contains `_v5e8_` despite `tpu_kind: "Tesla T4"` — a filename artifact, not `v5e-8` hardware), **`1` pre-fix `Tesla T4` failure record** (`JAX 0.11.1`), **`2` `RLVR Dr.GRPO + PRISM` files** (`rlvr_prism` + `prism_raw`; `rlvr_training.tpu_chips = 2`, hardware kind omitted; `prism_raw` omits evaluation hardware), and **`1` host `8`-device XLA simulation** (`JAX 0.11.1`, `0` TPU/GPU quota). **(1) Mosaic Pallas VMEM & Single-Chip Quantized Matrix:** `rwkv7_pallas_vmem_zero_repack` agrees numerically within reported errors across `T ∈ {1,2,6,7,8,9,13,15,16}` (`max f32_out_err = 2.092e-05`, `max f32_state_err = 6.676e-06`; `bf16_out_err = 0.01443–0.03535`), accelerates `kernel_latency_H64_7B2_layer` at `T=16, H=64` (`Pallas 0.6560 ms` vs. `Python-XLA loop 26.2159 ms`, **`39.96×` speedup**; marginally slower by `0.0013 ms` than `jax.lax.scan 0.6547 ms`), and MXU chunkwise hits **`3.83×`** vs. `jax.lax.scan` at `T=1024, H=64` (`121,735.2` kernel tok/s at `H=80`). End-to-end `RWKV7-2.9B + MiSS 1C` hits **`3,984.3 tok/s` prefill-512** (`BF16`, `5.79 GiB`) and **`4,978.8 tok/s`** (`INT8`, `3.30 GiB`), **`7.2B INT8`** reaches **`2,500.5 / 46.70 tok/s`** (`7.65 GiB`, `8.10 GiB` headroom), and **`13.3B INT4 Q4_K_M-TPU`** runs at **`1,316.3 / 43.07 tok/s`** (`8.88 GiB`, `6.87 GiB` headroom) on a single `15.75 GiB` chip — while an earlier pre-fix `Tesla T4` `7.2B INT8/INT4` run looped degenerately. **(2) Neumann Custom-VJP vs. `ReLU²` Top-k Negative Result:** Numerical Neumann inverse parity on **`TPU v5e-1` (`JAX 0.11.2`, `neumann_relu2`)** reaches `FP32 grad_rel_l2 = 8.52e-8` / `BF16 = 7.43e-8` (`loss_abs_diff = 0.0`; distinct from host XLA sim `JAX 0.11.1`: `FP32 = 1.45e-7`, `BF16 = 1.35e-5`), speeding `1`-chip `1024`-token fwd+bwd from `36.217 ms` (`jax.lax.scan`, `4,721.45 MiB` compiled temp) to **`15.440 ms` (`2.35×`, `66,320.9` tok/s, `70.66%` compiled temp reduction; isolated temp `70.02%` reduction)**; real `7.2B` `ReLU²` sparsity averages **`89.14%`** (`99.552%` mean top-2048 L1 mass), yet sparse Top-k was **slower on `7.2B raw_decode_128`** (`INT8`: `0.620×`, `INT4`: `0.761×`, loaded-`MiSS`: `0.640×`, despite `top16_token_exact_match = 16` first-16-token prefix equivalence; `block16` mixed: `INT8 15.11→21.66`, `INT4 9.36→22.76`, loaded-`MiSS 19.86→19.66`) and isolated `INT4` (`0.663×` 1-chip; `0.861×` 8-shard-shaped microbench). **(3) `State-Fork B=8`, `EAGLE` & `RLVR Dr.GRPO + PRISM`:** RWKV recurrent-state size is independent of processed context length at fixed architecture; forking uses a buffer-view/broadcast representation (`0.1141 ms` at `B=8`, `341.9 agg. tok/s`, `7/8` unique branches — not a proof of constant cost in branch count or physical allocation). In crafted Part A, branches **`0, 1, 2, 6` all reported `5/5`** (selected `branch 0`, score `4.0005`); in live `7.2B INT8` Part B, **`1/8` had confirmed compilation success (`oscript_compiled`: `1 true, 2 false, 5 null`)**, and `branch 4` passed **`4/5` executed `OneScript` unit tests** (`t_undef`: `Iterator is not defined`; the other `7` received `0/0` executed tests). `EAGLE-RWKV` (`148.45 MiB`) reaches `99.48` vs. `82.85 tok/s` (`1.20×`) on `1`-chip `TPU v5 lite` (`2/4` exact match) and **`8.90` vs. `9.48 tok/s` (slower!)** on `2× Tesla T4` (filename contains `_v5e8_`, `4/4` exact). `RLVR Dr.GRPO` (`24` rounds, `4,219.55 s`) moved **first-quarter vs. last-quarter mean training reward** only `0.2025 → 0.2183` (`+0.0158`). On `PRISM core L1` (`n=15`, `67%` completeness — `O`/`P` unmeasured; `wrapt` sitecustomize error logged): `B=1` hit `S̄=1.2, M̄=0.72, Q̄=0.96`, **`1/15` attained `M=10.0` (A12: `S=6, M=10.0, Q=8.0`, `engine_parsed=false`, `ParseError`), `0/15` attained `Q=10.0`**; `B=8` hit `S̄=2.0, M̄=0.0, Q̄=1.00`, **`0/15` attained `M=10.0` or `Q=10.0`** (`A12 B=8` logs `engine_parsed=true` alongside `error_codes=["ParseError"]`). **(4) 32-Layer Causal MRI & Zero-Backprop `DirectReLU2SlotBank`:** Single-layer knockout across 6 `1C/BSL` probes observes a shift from early `TimeMix` to late `ChannelMix` dominance: **`L1` (`SOURCE_OF_V_FIRST`)** shows `full KL = 15.79762` (`TimeMix KL = 15.70686`, `ChannelMix KL = 0.54772`, `99.53%` sparsity), while **`L32`** shows `full KL = 1.06059` (`TimeMix KL = 0.55794`, `ChannelMix KL = 1.72037`, `70.23%` sparsity); dominant counts are **`25/32` `ChannelMix (FFN Knowledge)`**, **`6/32` `TimeMix (Memory)`**, **`1/32` `Balanced (Memory + FFN)`** (`L13` lowest full `KL = 0.01007`). Zero-backprop `DirectReLU2SlotBank` + `Perceptron Margin Polish` (`n=2` synthetic unseen APIs + `n=1` control) hits `4/4` markers on `Rust`, `2/3` on `1C/BSL`, and preserves the unrelated `1C` control bit-for-bit.

---

## 1. Mosaic Pallas VMEM Kernels & Single-Chip `15.75 GiB` Quantized Matrix

### 1.1 `rwkv7_pallas_vmem_zero_repack` & MXU Chunkwise Parity (`TPU v5e-1`, `JAX 0.11.2`)

Across all tested odd/even lengths `T ∈ {1,2,6,7,8,9,13,15,16}`, `rwkv7_pallas_vmem_zero_repack` maintains `f32_out_err ≤ 2.092e-05` and `f32_state_err ≤ 6.676e-06` (`bf16_out_err` `0.01443–0.03535`). MXU chunkwise `FP32` parity holds for normal decay (`T=128, C=64`: `out = 2.432e-5`, `state = 3.457e-6`), fast decay (`w=-0.50`: `out = 4.363e-5`, `state = 2.384e-6`), and mixed extreme decay (`T=512, H=40`: `out = 6.485e-5`, `state = 3.929e-4`), with exact `512`-token match and `8`-chip `shard_map` harness parity (`H=16, H=40`).

- **Layer kernel latency (`kernel_latency_H64_7B2_layer`, `H=64`):** `T=1` Pallas `0.1756 ms` vs. `jax.lax.scan` `0.1712 ms` (scan slightly faster) vs. Python-XLA loop `0.8476 ms` (`4.83×`); `T=16` Pallas `0.6560 ms` vs. `jax.lax.scan` **`0.6547 ms`** (competitive — scan slightly faster; Pallas does *not* beat optimized `lax.scan` at `T=16`) vs. `26.2159 ms` Python-XLA loop (**`39.96×`**); `T=1024, H=64` MXU chunkwise **`6.8093 ms`** vs. `26.1076 ms` `lax.scan` (**`3.83×`**); `T=1024, H=80 (32B)` MXU chunkwise **`8.4117 ms`** (**`121,735.2 kernel tok/s`**).
- **End-to-end `RWKV7-2.9B + MiSS 1C` (`2,948,060,160` params, 32 layers):** `auto` MXU + zero-repack achieves **`3,984.3 tok/s` prefill-512** (`128.50 ms`, `2.53×` vs. unpacked `lax.scan` `1,576.6 tok/s`, `43.67×` vs. embedded PyTorch T4 ref `91.23 tok/s`, `14.79×` vs. embedded Mojo 1.2 T4 ref `269.39 tok/s`), **`109.46 tok/s` block-16 decode** (`99.57 tok/s` block-1 streaming), and **`0.0011 ms`** `MiSS` HBM PyTree swap *(T4/Mojo/CPU baseline numbers are embedded `*_ref` constants in the report, not re-measured in the same session)*.

### 1.2 Live Single-Chip `15.75 GiB` `2.9B / 7.2B / 13.3B` Matrix (`colab_1chip_tpu_v5e1_7b2_13b3_live.json`)

Using lossless `BF16` embeddings with `FP32`-folded `blocks.0.ln0`, native MXU `W8A16`, and `Q4_K_M-TPU` (`group-32` asymmetric + `4`-point MSE scale/zero + `INT8` protection on `att.value`, `att.output`, `head.weight`; separately, `tpu_v5e1_state_fork_codet_live.json` records `part_d_tpu_int4_group32_parity_rel_l2 = 0.002654`):

| Model & Quantization (`TPU v5e-1`, `15.75 GiB`) | HBM Used | Free Headroom | Prefill-512 (`tok/s`) | Decode-128 Block-16 (`tok/s`) | `MiSS` Swap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2.9B + MiSS (`BF16`) | `5.79 GiB` | — | **`3984.3`** | **`109.46`** | `0.0011 ms` |
| 2.9B + MiSS (`INT8 W8A16`) | `3.30 GiB` | — | **`4978.8`** | **`75.39`** | — |
| 2.9B + MiSS (`INT4 Q4_K_M-TPU`) | `2.57 GiB` | — | **`4817.2`** | **`48.88`** | — |
| 7.2B + MiSS (`INT8 auto`) | `7.65 GiB` | `8.10 GiB` | **`2500.5`** | **`46.70`** | `0.0018 ms` |
| 13.3B (`INT4 Q4_K_M-TPU auto`) | `8.88 GiB` | `6.87 GiB` | **`1316.3`** | **`43.07`** | — |

*(Honest pre-fix failure — `colab_1chip_7b2_int8_int4_verified.json`, `Tesla T4`, `JAX 0.11.1`: an earlier `7.2B` run at load-level `7.66 GiB INT8 / 4.54 GiB INT4` — generation `7.67 / 4.55 GiB` — emitted degenerate repeating tokens `".С.\n\nС."`, `"</think>"`, and `",\n,"` [literal newline escapes shown as `\n`]. Because hardware, `JAX` version, and folding differed concurrently, cross-device evidence does not isolate `ln0` folding alone as the sole root cause.)*

---

## 2. Neumann Custom-VJP vs. `ReLU²` Top-k Negative Result

From `tpu_v5e1_neumann_vjp_relu2_live.json` (`TPU v5e-1`, `JAX 0.11.2`, `rwkv7-7.2b.pth`) and `jax_8dev_xla_verify.json` (host 8-device XLA simulation, **`JAX 0.11.1`**, `0` TPU/GPU quota: `DP=8` temp `110.06 → 24.05 MiB`, `2.9B INT8` train step `loss=1.8855`, `grad_l2=362.09`):

- **Numerical Neumann inverse & 12-arg VJP parity (TPU vs. host sim separated):** On **`TPU v5e-1` (`JAX 0.11.2`, `neumann_relu2`)**, `FP32 grad_rel_l2 = 8.516e-8`, `BF16 = 7.429e-8` (`loss_abs_diff = 0.0`, dtype preserved — numerical, not bitwise exact); end-to-end 12-arg `max_grad_rel_l2 = 5.312e-6` (normal) and `7.484e-6` (fast decay). By contrast, the **host `8`-device XLA simulation (`JAX 0.11.1`, `xla_8dev_sim`)** reports `FP32 = 1.452e-7` and `BF16 = 1.346e-5` (kept separate by backend).
- **`1`-chip `1024`-token `fwd+bwd` benchmark:**

| Method (`TPU v5e-1`, `1` chip, `1024` tok/step) | Median `fwd+bwd` | Throughput (`tok/s`) | Compiled Temp (`MiB`) | Speedup vs. `lax.scan` |
| :--- | :---: | :---: | :---: | :---: |
| `jax.lax.scan` (baseline) | `36.217 ms` | `28,273.9` | `4,721.45 MiB` | `1.00×` |
| `Neumann` (no `custom_vjp`) | `18.599 ms` | `55,058.0` | `1,706.90 MiB` | `1.95×` |
| **`Neumann + custom_vjp`** | **`15.440 ms`** | **`66,320.9`** | **`1,385.33 MiB`** | **`2.35×`** (`70.66%` temp reduction) |

Isolated Neumann temporary buffer drops **`640.83 → 192.12 MiB` (`−70.02%`)**. Single-chip (`dp_chips = 1`; note Stage-3 JSON model name string carries a legacy `"DP=8"` label) training of `RWKV7-G1l-7.2B INT8` + trainable `MiSS r=64` (`128` tok/step) hits **`985.5 tok/s`** (`14.22 GiB` peak) and with loaded `MiSS 1C` **`986.3 tok/s`** (`7.90 GiB` peak, `loss=1.0885`, finite grad norm `212.57`).

- **`ReLU²` Sparsity vs. Sparse Top-k Negative Result:** Real `7.2B` FFN sparsity averages **`89.14%`** (`mean_nnz = 1,778.9 / 16,384`, `min_top2048_l1_mass = 96.881%`, `mean = 99.552%`). Isolated `14336×4096` Top-k speeds `BF16` (`1.805×`) and `INT8` (stored `1.38`, recomputed `0.2192 / 0.1588 = 1.380×`), **but slows `INT4` (`0.663×` 1-chip; `0.861×` in an 8-shard-shaped `1792×4096` microbenchmark, not physical 8-chip execution)**. End-to-end `7.2B` **first-16-token prefix** matches (`top16_token_exact_match = 16`, not full-sequence equivalence). Throughput results diverge by path: **`raw_decode_128` is slower with Top-k in all three runs** — `INT8` **`29.37` vs. `47.37 tok/s` (`0.620×`)**, `INT4` **`20.04` vs. `26.35 tok/s` (`0.761×`)**, and loaded-`MiSS INT8` **`29.10` vs. `45.44 tok/s` (`0.640×`)** — whereas `decode_tok_s_block16` improves on `INT8` (`15.11 → 21.66`) and `INT4` (`9.36 → 22.76`) and is nearly flat on loaded-`MiSS` (`19.86 → 19.66`). *(8-chip `v5e-8` and `32B` sections were skipped because `tp=1`.)*

---

## 3. `State-Fork B=8`, `EAGLE-RWKV`, and `RLVR Dr.GRPO + PRISM L1`

- **RWKV Recurrent State-Fork + `OneScript 2.0.1` CodeT (`tpu_v5e1_state_fork_codet_live.json`, `TPU (1 chips)` / `JAX 0.11.2`, generation not recorded in JSON):**
  - *State-forking representation note:* RWKV recurrent-state size is independent of processed context length at fixed architecture. Buffer-view/broadcast representation is stated from the implementation/author record rather than measured directly by timing fields; the measured `B=8` latency (`0.1141 ms`; aggregate `2,161 / 6.32 = 341.9 tok/s`) does not establish constant cost in branch count or physical allocation.
  - *Part A (8 crafted BSL candidates, 5 unit tests):* **branches `0` (`4.0005`), `2` (`3.9892`), `6` (`3.9782`), and `1` (`3.2537`) all reported `5/5`** (`branch 0` was selected, not uniquely `5/5`); branch `3` passed `4/5` (`t_undef` runtime error `"Value is not of object type"`); branch `5` was rejected at compile time (`oscript_compiled=false`). Branch `1` scored `5/5` despite visibly divergent outputs (`[42]`, `[1, 2, 3]`, `[0, -1]`) — this discrepancy is consistent with permissive assertions or another scoring-harness issue; the report alone does not distinguish these explanations.
  - *Part B (live `7.2B INT8` Best-of-8):* **`fork_ms = 0.1141 ms`**, **`ttft_ms = 2.89 ms`**, **`341.9 agg. tok/s`** (`6.32 s` decode wall, `7/8` unique branches); **`codet_execution_used = true`, `codet_tests_count = 5`**. **`oscript_compiled` flags across 8 branches: `1 true` (`branch 4`, `temp=0.65`, `score=3.64`), `2 false` (branches `1` and `3`, OneScript `ArgumentOutOfRangeException`), and `5 null` (branches `0, 2, 5, 6, 7`, stopped before OneScript)**. Thus, one confirmed compilation success occurred among eight candidates; `branch 4` passed **`4/5` executed `OneScript` unit tests** (`codet_passed_tests=4, codet_total_tests=5`; failed `t_undef` with `"Iterator is not defined"`), while the other `7` branches received `0/0` executed tests.
  - *Part C (syntax repair micro-probe):* repaired missing closing `КонецЕсли; КонецФункции` (`24` tokens, `561.97 ms`, `repaired_oscript_compiled = true`).
- **`EAGLE-RWKV` 1-Layer DPLR Drafting (`148.45 MiB .npz`, `400` steps):**
  - *`1`-chip `TPU v5 lite` (`sprint3_eagle_tpu_v5e1_live.json`, inferred `v5e-1` from filename/sibling runs; `102,400` tok, `107.98 s`, `9.08 GiB` peak):* unseen `acc1_unseen = 48.05%` (`FP32`) / `47.69%` (`INT8`). Mean decode: base `82.85`, trie-only `94.78`, **`eagle_hybrid = 99.48 tok/s` (`1.20×`)**, `2.138 tok/pass`, `mean_eagle_acceptance_rate = 21.31%` — **honest negative:** only **`2/4` exact matches** (`all_tasks_lossless_exact = false`), and `mojo12_simd_dot` looped imports (`eagle_acceptance_rate = 6.94%`, distinct from `acc1_unseen`).
  - *`2× Tesla T4` (`eagle_rwkv7_distill_v5e8_report.json` — **filename contains `_v5e8_`, actual hardware `tpu_kind: "Tesla T4"`, NOT `v5e-8`**, `204,800` tok, `933.87 s`):* unseen `acc1_unseen = 50.32%` (`FP32`) / `50.17%` (`INT8`). `1`-chip T4: `5.24` vs. `3.72 tok/s` (`1.41×`, `3/4` exact). **`2`-chip T4: `4/4` lossless exact, *but* `eagle_hybrid` (`8.90 tok/s`) was *slower* than `base` (`9.48 tok/s`, `0.94×`) and `trie_only` (`9.95 tok/s`).**
- **`RLVR Dr.GRPO + PRISM core L1 v1.4.0` (`rlvr_drgrpo_prism_v5e8_report.json` + `prism_rlvr_auto_l1.json`, `rlvr_prism.rlvr_training.tpu_chips = 2` [hardware kind omitted; `prism_raw` does not independently establish evaluation hardware], `bsl-ls 0.29.0`):**
  - `58` verified tasks (`0` 13-gram drops), `10` RFT steps + `24` RLVR rounds (`4,219.55 s`, `17` zero-group RFT anchors, `24/24` `status=updated`, `peak_hbm_per_chip_gib = 0.0` unrecorded): **first-quarter vs. last-quarter mean RLVR training reward** barely shifted **`0.2025 → 0.2183` (`+0.0158`)** (not a PRISM evaluation delta).
  - **PRISM `auto_l1` (`n=15` tasks, `30` task-model rows, `67%` completeness `полнота` — `O`/`P` unmeasured; stdout logs `ModuleNotFoundError: No module named 'wrapt'` in `sitecustomize`):** **`B=1`:** `S̄=1.2, M̄=0.72` (stdout rounds `0.7`), `Q̄=0.96`; **`perfect_10_count = 1` (`6.7%`) counts `M=10.0`, NOT `Q=10.0` (`0/15` achieved `Q=10.0`)**, specifically task **`A12` (`S=6, M=10.0, Q=8.0`, `engine_parsed=false`, `ParseError`)** alongside `A11` (`S=6, M=0.8, Q=3.4`). **`B=8` State-Fork:** `S̄=2.0, M̄=0.0, Q̄=1.00`, **`0/15` attained `M=10.0` or `Q=10.0`** (note `A12 B=8` also records **`engine_parsed=true` alongside `error_codes=["ParseError"]`**, `S=8, M=0.0, Q=4.0`). *Display observation:* the ASCII breakdown bar prints `░░░░` ("не компилируется") across all attempts for both models, which may reflect different evaluator stages than `M`; it is preserved as printed output without asserting a confirmed scoring bug.

---

## 4. 32-Layer Physical MRI, Causal Knockout Passport & Zero-Backprop `DirectReLU2SlotBank`

Complete instrumental scan of `RWKV7-G1l-7.2B + MiSS 1C + RLVR (634)` on `TPU v5e-1` *(author-attributed; hardware/JAX metadata absent from report)* (`rwkv7_32layer_MRI_live_tpu_v5e1.json`, `rwkv7_32layer_CAUSAL_PASSPORT_100pct.json`):
- **Global layer-role partition (`32` layers across the 6 probed `1C/BSL` skills):** **`25/32` `ChannelMix (FFN Knowledge)`**, **`6/32` `TimeMix (Memory)`**, **`1/32` `Balanced (Memory + FFN)`**. Mean `ReLU²` zero sparsity across all 32 layers: **`89.91%`** (global min **`70.23%` at `L32`**, global max **`99.53%` at `L1`**). Median token half-life spans **`16.67` (`L1`) → `107.28` (`L18`)** tokens.
- **Top-4 and Bottom-2 single-layer causal knockout sensitivities (mean KL across 6 `1C/BSL` skills; `Full KL` is an independent full-layer knockout, not the sum of `TimeMix` and `ChannelMix` KL):**

| Layer | Full KL | `TimeMix` KL | `ChannelMix` KL | Dominant Subsystem | `ReLU²` Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `L1` (`blocks.0`) | `15.79762` | `15.70686` | `0.54772` | `TimeMix (Memory)` | `99.53%` |
| `L32` (`blocks.31`) | `1.06059` | `0.55794` | `1.72037` | `ChannelMix (FFN Knowledge)` | `70.23%` |
| `L31` (`blocks.30`) | `0.41574` | `0.07140` | `0.10253` | `ChannelMix (FFN Knowledge)` | `77.02%` |
| `L12` (`blocks.11`) | `0.39356` | `0.09615` | `0.02121` | `TimeMix (Memory)` | `92.43%` |
| `L13` (`blocks.12`) | `0.01007` | `0.00472` | `0.01177` | `ChannelMix (FFN Knowledge)` | `92.49%` |
| `L16` (`blocks.15`) | `0.01086` | `0.00444` | `0.01246` | `ChannelMix (FFN Knowledge)` | `83.30%` |

Across these 6 probes, we observe a shift from early `TimeMix` to late `ChannelMix` sensitivity (an interpretive hypothesis requiring broader benchmarks rather than general localization): **`L1`** (`blocks.0`, `ln0`, `broadcasts_or_receives_v_first = "SOURCE_OF_V_FIRST"`) has `full KL = 15.79762` (**`TimeMix KL = 15.70686`**, `ChannelMix KL = 0.54772`), whereas **`L32`** has `full KL = 1.06059` (`TimeMix KL = 0.55794`, **`ChannelMix KL = 1.72037`**).

- **LoRA-free zero-backprop `DirectReLU2SlotBank + Perceptron Margin Polish` (`rwkv7_lora_free_self_learning_live_report.json`, `TPU v5e-1` — author-attributed; hardware/JAX metadata absent from report):** `lora_used = false`, `backprop_gradients_used = false`, `278` tokens read, `69` surprised slots written (`sleep_consolidation`: `69 → 69`, `0` merged; `cassette_file_kb = 1,022.48` KB, `94.80 s`).
  - `Rust` unseen API (`HyperSeal`, `forge_v7`, `QuantumStrict`, `commit_atomic_crc64`): `0/4 → 4/4` direct & `4/4` paraphrased (`peak_slot_cosine = 1.0002` / `0.9996`; `>1.0` consistent with finite-precision floating-point rounding error).
  - `1C/BSL` unseen API: `0/3 → 2/3` direct & `2/3` paraphrased (**missed 3rd marker** `ЗафиксироватьБлокАсинх`; `peak_slot_cosine = 1.0001` / `0.9996`).
  - Unrelated `1C` control: preserved **bit-for-bit** (`peak_slot_cosine_below_gamma = 0.9184`).

---

## 5. Consolidated Negative Results & Limitations (`NR-21 #1..#8`)

- **`NR-21 #1` (Pre-Fix `Tesla T4` Degenerate `7.2B` Output):** `colab_1chip_7b2_int8_int4_verified.json` (`Tesla T4`, `JAX 0.11.1`, load `7.66 / 4.54 GiB`, gen `7.67 / 4.55 GiB`) emitted repeating degenerate tokens (`".С.\n\nС."`, `"</think>"`, `",\n,"` [newlines escaped as `\n`]); cross-device evidence alone does not isolate `ln0` folding as the sole cause.
- **`NR-21 #2` (`ReLU²` Top-k Slower on `raw_decode_128` & `INT4`):** Despite `89.14%` sparsity and `top16_token_exact_match = 16` (first-16-token prefix equivalence), sparse Top-k slowed isolated `INT4` (`0.663×` 1-chip; `0.861×` 8-shard-shaped microbench) and slowed all three `7.2B raw_decode_128` runs (`INT8 0.620×`, `INT4 0.761×`, loaded-`MiSS 0.640×`), though `block16` improved `INT8` (`15.11→21.66`) and `INT4` (`9.36→22.76`).
- **`NR-21 #3` (`EAGLE` Lossless/Speed Caveats & Filename `_v5e8_` Artifact):** `1`-chip `TPU v5 lite` (`v5e-1` inferred) hit `2/4` exact matches (`mojo12` loop, `eagle_acceptance_rate = 6.94%`). `eagle_rwkv7_distill_v5e8_report.json` actually ran on **`2× Tesla T4`** (`tpu_kind: "Tesla T4"`, NOT `v5e-8`), where `2`-chip hybrid decoding (`8.90 tok/s`) was slower than base (`9.48 tok/s`) and trie-only (`9.95 tok/s`).
- **`NR-21 #4` (`RLVR Dr.GRPO + PRISM core L1` Failure & Parser/Display Notes):** `24` RLVR rounds moved **first-quarter vs. last-quarter mean training reward** only `+0.0158` (`0.2025 → 0.2183`); on `PRISM core L1` (`n=15`, `67%` completeness, `wrapt` sitecustomize error), `B=8` raised `S̄` (`1.2 → 2.0`) but collapsed `M̄` (`0.72 → 0.0`, `0/15` `M=10.0` or `Q=10.0`; `A12 B=8` logs `engine_parsed=true` with `ParseError`); `B=1` had `1/15` `M=10.0` (`A12: S=6, M=10.0, Q=8.0, engine_parsed=false`, `0/15` `Q=10.0`). Printed all-`░` breakdown bars are noted neutrally without asserting a scoring bug.
- **`NR-21 #5` (`State-Fork` Part B Compilation Flags & Part A Multiple `5/5`s):** Part B `oscript_compiled` flags were `1 true` (`branch 4`), `2 false` (OneScript exceptions), `5 null` (pre-check stopped); `branch 4` passed **`4/5`** executed unit tests (`t_undef`: `"Iterator is not defined"`), while the other `7` received `0/0` tests. In Part A, **four branches (`0, 1, 2, 6`) all reported `5/5`** (`branch 0` selected; `branch 1` passed despite divergent array outputs).
- **`NR-21 #6` (`DirectReLU2SlotBank + Perceptron Margin Polish` Scope):** `n=2` synthetic unseen APIs + `n=1` control; `1C/BSL` missed 3rd marker (`2/3`); `0` slots merged in sleep consolidation; cosines `1.0002 / 1.0001` exceed `1.0` consistent with finite-precision rounding error.
- **`NR-21 #7` (Single-Chip Scope, Host Sim & Omitted Hardware/JAX Fields):** `8`-chip `v5e-8` and `32B` benchmarks were skipped (`tp=1`); `jax_8dev_xla_verify.json` is host simulation on `JAX 0.11.1` (Neumann `FP32=1.452e-7 / BF16=1.346e-5`, distinct from TPU `JAX 0.11.2`); `tpu_v5e1_live_benchmark.json` T4/Mojo/CPU baselines are embedded `*_ref` constants; `state_fork` omits TPU generation; `eagle_v5e1` logs `TPU v5 lite` without JAX version; `mri_32l`, `causal_32l`, and `slotbank` omit explicit `tpu_kind`/`jax_version`; `rlvr_drgrpo_prism_v5e8_report.json` omits `tpu_kind` and logs `peak_hbm_per_chip_gib = 0.0` (unrecorded); `stage3` label mentions `DP=8` while `dp_chips=1`.
- **`NR-21 #8` (Single-Run `n=1` Descriptive Scope):** All runs are `n=1` snapshots without multi-seed CIs; `tpu_v5e1_1chip_int8_int4_summary.json` and superseded CPU-estimate files are excluded from archival.

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Report v5e1_bench (tpu_v5e1_live_benchmark.json)` | `97d520b09758aa4c6b02bb1375b9e978512f3ad51457000a0628491a827a152c` |
| `Report matrix_1chip (colab_1chip_tpu_v5e1_7b2_13b3_live.json)` | `44e8c752cb2069431b72c2b60bf3a6b6eb716dba4653990ea0ca6aa352310ee0` |
| `Report t4_prefix_neg (colab_1chip_7b2_int8_int4_verified.json)` | `bbe40d4fc703ca0b195cb3833a049351397cc36696b95614003e949edd5449bb` |
| `Report state_fork (tpu_v5e1_state_fork_codet_live.json)` | `e9bad7fafc0cc96f03d4dba33a471cf4390bca73c927bd01c4a8c7f53312fd05` |
| `Report xla_8dev_sim (jax_8dev_xla_verify.json)` | `de08ef12ba7de0af967127db4cf0272cdcaaba35eae1d3c49cce3f180a603322` |
| `Report neumann_relu2 (tpu_v5e1_neumann_vjp_relu2_live.json)` | `12a7899ed823c103653d083a7a1a503012e1c2ad7211c3214c44058eae37da1d` |
| `Report eagle_v5e1 (sprint3_eagle_tpu_v5e1_live.json)` | `13ebe3499c89d9f59ecac2c4a97ebad26c78be7c89b604bfea5cca4485726cc6` |
| `Report eagle_2xt4 (eagle_rwkv7_distill_v5e8_report.json)` | `50461a20a921dcee924cdf5508722a5fe684ef1f51cfa950ec093dcaa84a01f1` |
| `Report rlvr_prism (rlvr_drgrpo_prism_v5e8_report.json)` | `96b1d89e8d6c91cb6308b9771d3c73e281608c2f464e69c8b1105adf22e2c831` |
| `Report prism_raw (prism_rlvr_auto_l1.json)` | `245eb2d5fc248f984a13e2036afe9fb26a4854bf39f7ab1ca22b7a326c38d87f` |
| `Report mri_32l (rwkv7_32layer_MRI_live_tpu_v5e1.json)` | `adcf1739a574d22c6cbe6c8be0a6b6a4eb98f961ffafad6151ecc056daf0af2e` |
| `Report causal_32l (rwkv7_32layer_CAUSAL_PASSPORT_100pct.json)` | `4e0e28bd5fab836eb3a397fc9626d5887dc175bcfccda0a3fe93080255aa145c` |
| `Report slotbank (rwkv7_lora_free_self_learning_live_report.json)` | `7eb244ddba9806d75ac67633bd69c80b36742511dc59578f2faf633409c99da8` |
| `Source tpu_pallas_wkv7/wkv7_pallas_kernels.py` | `6ce3aba259eb666f359ef9ba9c35bb42b1152106a039d884b9577026bdacf47a` |
| `Source tpu_pallas_wkv7/rwkv7_tpu_runner.py` | `29fa5cf61e18fcc1d7a875cc08c8635ddd07f084d71f36f30d87af10d5234e8b` |
| `Source tpu_pallas_wkv7/rwkv7_tpu_v5e8_runner.py` | `e94b9adb419216a42edcc65e74016f5d88d9433935a83abe2bc5b5ad0e271e11` |
| `Source tpu_pallas_wkv7/rwkv7_state_fork.py` | `7fb7a4c78e464401207102c4409175bbba8e3d3ad373e34a16abf77402076d46` |
| `Source tpu_pallas_wkv7/rwkv7_eagle_draft.py` | `d5d0ecda9237de377fda512338b9197928a49e64f11613e57da90c52352512fc` |
| `Source tpu_pallas_wkv7/rwkv7_self_learning_memory.py` | `d58726eda1ef8cd4dbdbdc088b1eb6d7d561f187cb631f84f462a5699d362541` |
| `Exact Audit (arkon_v1_0_25_paper21_exact_audit.json)` | `4b9c15aa4aaf2128f3e64f2b3096aa2324c8f787c5bd435fa5c03fc9780ff3e0` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`AI Pro` / `AI Ultra`; `AI Ultra` purchased `2026-12-13`; unverified Google subscription revocation `2026-12-18`). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. Local disk holds `0 B` model weights.

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Stored Report Field | Recomputed (`ROUND_HALF_UP`) |
| :--- | :--- | :---: | :---: |
| `t1_pallas_vs_py_loop` | `0.8476 / 0.1756` | `4.83` | `4.83` |
| `t16_pallas_vs_py_loop` | `26.2159 / 0.6560` | `39.96` | `39.96` |
| `t1024_h64_mxu_vs_scan` | `26.1076 / 6.8093` | `3.83` | `3.83` |
| `neumann_nocu_vs_scan` | `36.217 / 18.599` | *(derived only)* | `1.95` |
| `neumann_custom_vs_scan` | `36.217 / 15.44` | *(derived only)* | `2.35` |
| `neumann_compiled_temp_red_pct` | `(1 - 1452618752 / 4950795264) * 100` | *(derived only)* | `70.66` |
| `neumann_temp_scan_bytes_to_mib` | `4950795264 / 1048576` | *(derived only)* | `4721.45` |
| `neumann_temp_nocu_bytes_to_mib` | `1789816832 / 1048576` | *(derived only)* | `1706.9` |
| `neumann_temp_custom_bytes_to_mib` | `1452618752 / 1048576` | *(derived only)* | `1385.33` |
| `slotbank_wall_ms_to_sec` | `94796.94 / 1000` | *(derived only)* | `94.8` |
| `e2e_2b9_vs_unpacked_scan` | `3984.3 / 1576.6 (tpu_v5e1_xla_scan_fair_unpacked)` | `2.53` | `2.53` |
| `e2e_2b9_vs_pytorch_t4_ref` | `3984.3 / 91.23 (embedded ref)` | `43.67` | `43.67` |
| `e2e_2b9_vs_mojo12_t4_ref` | `3984.3 / 269.39 (embedded ref)` | `14.79` | `14.79` |
| `relu2_iso_int8_1chip` | `0.2192 / 0.1588` | `1.38` | `1.38` |
| `relu2_loaded_miss_raw128` | `29.10 / 45.44` | *(derived only)* | `0.64` |
| `eagle_v5e1_hybrid_vs_base` | `99.48 / 82.85` | *(derived only)* | `1.2` |
| `eagle_2xt4_1chip_hybrid_vs_base` | `5.24 / 3.72` | *(derived only)* | `1.41` |
| `eagle_2xt4_2chip_hybrid_vs_base` | `8.90 / 9.48` | *(derived only)* | `0.94` |
| `rlvr_reward_delta` | `0.2183 - 0.2025` | *(derived only)* | `0.0158` |
| `causal_32l_mean_sparsity_pct` | `mean(32 layer mean_relu2_zero_sparsity_pct)` | *(derived only)* | `89.91` |
