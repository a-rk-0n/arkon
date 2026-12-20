# Surgical `100% Zero-KV` Hybrid Conversion (`124.265×` at `128K`), Zero-Float `Q14.18` Exponential-Trapezoidal `2×2` Double-Cayley Integrators, Zero-Token `TRM` Latent Recursion, `k = 8` UTF-8 Byte `CausalDepthwiseConv1dRing`, and `ARKSUP01` Dual-Layer Telemetry Supra-Channels (`Arkon v1.0.14` — Systems Preprint #10)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**
>
> **Publication Status Disclosure:** Self-deposited scientific systems preprint (#10 in the `Arkon` / `OMRI` open-source series; **not peer-reviewed by an academic journal or conference**). Source code and manuscript audited across iterative multi-vendor LLM Consilium rounds (`Claude Opus 5.5`, `Claude Sonnet 5.5`, `Claude Sonnet 5`, `GPT-6.3 Astra`, `GPT-OSS-120B`, `GPT-5.4-Nano`, `Gemini 4 Hydrogen`, `Gemini 3 Flash`, `Gemini 3.1 Flash-Lite`, `Gemma 4 31B`, `Grok 4.7`; internal adversarial LLM defect audits, not external academic peer review). Released 100% free under `Apache-2.0`.
>
> **Author:** Mike Mantush (ORCID [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) · **Date:** `2026-12-20` · **Ecosystem:** [`https://a-rk-on.github.io`](https://a-rk-on.github.io) · [`https://github.com/a-rk-on/arkon`](https://github.com/a-rk-on/arkon) · **Pinned Clean-Room Report `SHA-256`:** `8480c85f8364367b0e14674a9b03cbd00f68001221637aa5adddce22a1ab486e`

---

## Abstract

We introduce, release under `Apache-2.0`, and empirically verify across four execution platforms (`Windows 11 ARM64`, `Linux x86_64`, `Linux ARM64 [qemu-aarch64]`, and `NVIDIA Tesla T4` GPU) five standalone mathematical subsystems for constant-state `O(1)` linear matrix-recurrent language models in **`Arkon v1.0.14`**, reporting both decisive positive results and upfront negative/boundary outcomes. *Precision policy:* All ratios use exact `ROUND_HALF_UP` from unrounded bytes (`Qwen3.5-4B`: `4,321,312,768 / 34,775,040 = 124.264782…`, hence **`124.265×` [3 dp] / `124.26×` [2 dp]**; `9B`: `124.177× / 124.18×`; `35B-A3B B=16`: `62.526× / 62.53×`), and all `W95`/`CP95` intervals are computed directly from integer `(k, n)` prior to 1-dp display rounding.

1. **Node 1 — Surgical `100% Zero-KV` Conversion of `3:1` Hybrid Transformers (`tools/arkon_qwen35_kda_surgery.py`):** De-interleaves `Qwen/Qwen3.5-4B-Base` (pinned commit `1001bb4d826a52d1f399e183466143f4da7b741b`) `q_proj` into query and pretrained `sigmoid(gate)`, unfolds GQA (`4 → 16`), applies Sylvester–Hadamard folding (`256 → 2×128`), and replaces all `8` `FullAttention` layers with per-channel vector-decay `KDA / RWKV-7 DPLR` (`[32, 128, 128]`), using Gemma-style `(1.0 + w)` `RMSNorm` offset. Live `use_cache=True` physical `past_key_values` drops from **`7,077,888 B` to `0 B`** (total recurrent state remains constant `O(1)`, not zero), achieving an analytical **`124.265×` total state+KV reduction at `128K`** on `4B` (`4121.125 MiB → 33.1641 MiB`), **`124.177×`** on `9B`, and **`62.526×`** at `B = 16` on `35B-A3B` (`256`-expert MoE). Under `origin_trust_mask == 0`, Layer-15 Protected Anchor Band `96:128` exhibits **`0.00000000` max-abs `float32` state drift** (vs `0.71621` in fast channels `0:96`; soft floor `decay >= 0.9995` when `mask == 1`). Under short `60`-step frozen-projection distillation (`NR #1`), `Slice A` (`n = 48`, `ROSA=OFF`) reaches `23/48` vs `22/48` (`Scalar GDN`) and `45/48` (teacher `KV`); `Slice B` (`n = 32`, prompt injection) scores `10/32` (gated and unmasked) vs `12/32` (`Scalar GDN`, `p_Holm,10 = 1.0000`) and `4/32` (frozen); on `Slice C` (`n = 32`), pairing `ROSA-256 + 16,384-bit XOR-VSA` achieves **`32/32`** exact passkey lookup at `0 B` KV-cache (`VSA-only` alone also scores `32/32`, confirming this is a discrete systems-assisted socket tier; `H2: p_Holm,10 = 3.81e-06`, `H3: p_Holm,10 = 2.29e-05`).
2. **Node 2 — `O(Δt³)` Local Truncation Error Exponential-Trapezoidal Discretization & Zero-Float `Q14.18` `2×2` Double-Cayley Rotations (`tools/arkon_trapezoidal_cayley_q14_18.py`):** Reuses `token-shift` (`+0 B` extra matrix state, `+0 B` `C×C` weights) for **`93.17×` lower complex-ODE error at `N = 64`** (step-halving ratios `8→16`: `3.942×`, `16→32`: **`3.871×`**, `32→64`: **`3.146×` (computed from displayed JSON errors)**, consistent with increasing finite-precision `Q14.18` quantization effects, vs `2.018×` ZOH). Embedded ISO C11 shows **`0` FP instructions detected by the specified regex disassembly filters** across all `4` audited `.o` objects (Cayley: `x86_64` `666`, `ARM64` `521`; SupraSignal: `x86_64` `144`, `ARM64` `147` insns), records **`0/2,097,153` (`x86_64`) and `0/2,097,153` (`ARM64 [qemu-aarch64]`) exhaustive Lyapunov rotation violations** (`c² + s² ≤ 2^36` across `|τ| ≤ 4·2^18`), produces **bit-identical reported `Node 2` fixture trajectories across 4 execution paths (`4× SHA-256`)**, and exhibits a strong positive `2×2` factorial gain on `Tesla T4` (`Task 2A Mod-4 Clock`: `89/128 → 128/128`, `H4: p_Holm,10 = 3.27e-11`; `Task 2B Coupled Trapezoid-Phase`: `zoh_real=27/128`, `trap_only=22/128`, `zoh_cayley=36/128`, **`trap_cayley=101/128`**, descriptive interaction `+54.69 pp`, `H5: p_Holm,10 = 7.61e-18`, `FI = 28`).
3. **Node 3 — Zero-Token `TRM` Latent Recursion & Honest Additive-Residual Boundary (`tools/arkon_trm_latent_recursion.py`):** Profiles live `RWKV7-G1n-2.9B` `JevDifficultyGearGate` latency at **`0.3066 ms` median** (`p95 = 0.3661 ms`, `p99 = 0.429 ms`) and shows silent `Core-8 (L12..L19)` inner ticks execute **`4.21×` faster** than full `32`-layer + `65,536`-vocab token steps (tick-level latency comparison, not equal-quality speedup). On disjoint `3`-hop pointer chasing (`n = 128`), explicit `3`-token `<think>` CoT solves **`64/64` (`100%`)**, whereas unprojected additive residual loopback (`h_cur = src + yt`) in `TRMRecurrentCoreModel` scores **`6/64`** (tied with `K=1` `6/64` and `Frozen` `6/64`; `H6: p_Holm,10 = 1.0000`, `H7: p_Holm,10 = 0.6563`, `H8: p_Holm,10 = 0.1250`), with `3.1715` max easy-slice test logit drift (`NR #4`–`#5`).
4. **Node 4 — Early-Layer `k = 8` UTF-8 Byte `CausalDepthwiseConv1dRing` (`tools/arkon_byte_conv1d_k8_rwkv7.py`):** `O(1)` autograd-safe circular shift registers (`28.0 KiB/layer` at `C = 2048`, `k − 1 = 7` history slots × `2048` × `2 B = 28,672 B`, `29`-byte `L1..L4` span, **`1.33e-15` `FP64` diff** vs `F.conv1d`, **`0.0` step-0 identity**) evaluated on a strictly `0`-`13`-gram-overlap trilingual UTF-8 corpus (`58,323 / 13,891 / 16,944` B). `arm1a_conv1d_k8_no_delta` achieves the **lowest overall test BPB (`4.0147` vs `4.1454` `k = 2`)**, while `arm1b_conv1d_k8_full_rwkv7` achieves the **lowest 3-byte Unicode Math BPB (`6.7242` vs `6.9122`)** and trails overall at `4.1812` (`NR #6`).
5. **Node 5 — Zero-Float C11 `SupraSignalDetectorQ14_18` & Hardened `ARKSUP01` Dual-Layer Telemetry Supra-Channel (`tools/arkon_dual_layer_suprachannel.py`):** Zero-FP C11 cosine kernel (`2^14 · (2^24)^2 = 2^62 < INT64_MAX`, Cauchy–Schwarz `q_part ≤ 3`; `0` FP hits under regex filters; Python `SHA-256` + C11 `FNV-1a64`, `0/32` mismatches), **`24/24` malformed binary parser fuzz rejections**, **`0/16` live `RWKV7-2.9B` `Slice D` detector false alarms** (separate predicate from strict trajectory equality `1/16`, pending a corrected rerun of the disclosed `clone_st` ordering bug at lines `2042-2043`; formal predicates in §5, `NR #9`), and paired `n = 24` evaluation comparing out-of-band `format_direct_supraline` (**`21/24` [`87.5%`]**, `0.2916` NLL = **`+0.0000` penalty vs `arm0`**, `2395.0 ms`, `H9: p_Holm,10 = 6.68e-06`), in-band `O(1)` State-Fork `ARKSUP01` (**`21/24` [`87.5%`]**, `2.5609` NLL, `6148.9 ms`, `H10: p_Holm,10 = 3.81e-05`), naive forced insertion (`3/24`), and Notepad-stripped HTML `<b>` (`0/24`).

We include an explicit `Arkon vs. Corp` open-science comparison (§7), fixed `m = 10` step-down Holm–Bonferroni multiplicity ledger (§6), and `9` upfront Negative Results & Harness Disclosures (`NR #1..#9`).

---

## 1. Environment, Timing Accounting, Dual-ISA Zero-Float Gate & Exact Arithmetic Bounds

Executed on `Tesla T4` (`14912.7 MiB VRAM`, driver `580.82.07`, CUDA `13.0`), `Intel(R) Xeon(R) CPU @ 2.00GHz` (`2` vCPU, Linux `6.6.159+`), Python `3.13.18`, NumPy `2.4.6`, PyTorch `2.14.1+cu130`, `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `qemu-aarch64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1.20)`, cross-verified against local `Windows 11 ARM64` (`Python 3.13.17`, `NumPy 2.5.4`).

**Split-Run Timing & JSON Schema Note:** Because Colab reclaimed the initial VM after Cell 2 completed, `scripts/209b_finish_v1014_cleanroom.py` reused immutable cached `cell1.json` (`30.19 s`) and `cell2.json` (`954.55 s`) and executed `Node 3` (`label_smoothing=0.45`), `Cell 3` (`569.25 s`), and `Cell 4` (`907.06 s`) on fresh `Tesla T4` VMs (`source_module_sha256` identical across all 5 modules). Therefore, **`total_cleanroom_wall_sec = 1844.27 s`** records the wall-clock duration of the continuation script `scripts/209b` (including VM provisioning/upload/download + Node 3 re-run), whereas the sum of all `4` cell compute fields is **`2461.05 s`**. Similarly, inside `windows_11_arm64_local_reference.node2_trap_cayley_q18_reference`, three Linux-only C11 fields (`c11_trajectory_sha256`, `c11_matches_python_sha256`, `exhaustive_2097153_lyapunov_violations`) are `null` because cross-ISA GCC compilation executes inside Linux Cell 1; their populated authoritative values reside in `gate_dual_isa_zero_float_and_4way_parity.node2_q14_18_4way_sha256`.

**Zero-Float Disassembly Audit Method & Cross-ISA Digest Definitions:** Each C11 source is compiled with `-O3 -std=c11 -fno-fast-math -ffp-contract=off` (`gcc` for `x86_64`, `aarch64-linux-gnu-gcc` for `ARM64`), disassembled via `objdump -d` / `aarch64-linux-gnu-objdump -d`, and checked by regex mnemonics (`X86_FP_RX` / `ARM_FP_RX` in `scripts/209_run_v1014_cleanroom_verification.py:486-517`) covering x87, scalar/packed SSE/AVX arithmetic, conversions, comparisons, and AArch64 `f*`/`scvtf`/`ucvtf` instructions. The audited fixtures produced bit-identical reported trajectories across the four tested execution paths, and no floating-point instructions were detected by the specified regex filters in the `4` audited `.o` objects (full-ELF zero-FP checking of `arkond` runs separately in release CI). **Hashed Artifacts:** For **Node 2**, all `4` paths (`Win11 ARM64 Py`, `Linux x86_64 Py`, `Linux x86_64 C11`, `Linux ARM64 C11 [qemu-aarch64]`) compute `SHA-256` over the identical serialized little-endian `int64` `Q14.18` trajectory buffer (`0dc9ae1959e7bd4cbc1b29074437c497f72ce719bd32acf9dc608965fdc1ecbb`). For **Node 5**, the `2` Python reference paths record `SHA-256` (`2e2a008ac1d73890a4a01763ca5bd2e7840a6a1bd4c7c958903657a317de87bd`), while the `2` compiled C11 binaries record `FNV-1a64` (`c21358802efa7d9b`) over the `32`-case cosine vector output (`c11_vs_python_32case_mismatches = 0`); we do *not* claim four independently recorded Node 5 `SHA-256` digests.

| Kernel / Verification Gate | `x86_64` Insns (FP) | `ARM64` Insns (FP) | Exact Parity / Bound | Warm C11 med / p95 / p99 |
| :--- | :---: | :---: | :--- | :--- |
| `hal_trap_cayley_q14_18.o` | `666` (**`0` hits**) | `521` (**`0` hits**) | `4× SHA-256` match; **`0/2,097,153` (`x86_64`); `0/2,097,153` (`ARM64 [qemu]`)** viols | `1338.33` / `1949.28` / `2125.74` µs (`[40,64,64]`) |
| `hal_suprasignal_q14_18.o` | `144` (**`0` hits**) | `147` (**`0` hits**) | Py `SHA-256` + C11 `FNV-1a64` (`0/32` mismatch); `n=16,384`: `same=262144`, `opp=-262144`, `mix=82897`, `isqrt_u64_max=4294967295` | `246.574` / `293.976` / `331.974` µs (`dim=640`) |
| `ARKSUP01` 2-bit/tok BIO Parser | — | — | **`24/24` malformed rejected** (`0` false accepts) | — |

**Exact Arithmetic Bounds (`hal_suprasignal_q14_18.c`, conditional on clamped inputs):** Inputs satisfy `|a_i|, |b_i| ≤ Q18_VEC_MAX_I64 = 16,777,216 = 2^24` and `n ≤ Q18_MAX_DIM_I64 = 16,384 = 2^14`. Therefore `|dot| ≤ 2^14 · (2^24)^2 = 2^62 < INT64_MAX = 2^63 − 1`, `na, nb ≤ 2^62 < UINT64_MAX`, and `sa = ⌊√na⌋, sb = ⌊√nb⌋ ≤ 2^31`, so `denom = sa · sb ≤ 2^62`. Whenever `na, nb > 0`, by Cauchy–Schwarz `udot ≤ √(na · nb) < (sa + 1)(sb + 1) ≤ 4 · sa · sb`, hence `q_part = ⌊udot / denom⌋ ≤ 3`, so `q_part · 2^18 ≤ 786,432 ≪ UINT64_MAX`.

---

## 2. Node 1 — Surgical `100% Zero-KV` Conversion of `Qwen/Qwen3.5-4B-Base`

Pinned HF revision: **`1001bb4d826a52d1f399e183466143f4da7b741b`** (`transformers 5.24.1`, `24` native `Gated DeltaNet` + `8` replaced `FullAttention` layers `[3, 7, 11, 15, 19, 23, 27, 31]`, `8`-thread `Range:` staging `79.2 s`, `base_vram_gib = 7.928 GiB`, distillation wall time `375.99 s`). **Harness Provenance Note:** `scripts/209_run_v1014_cleanroom_verification.py:2549` executes **`N_STEPS = 60` AdamW steps per replaced layer** (`lr = 2.5e-3`, `CosineAnnealingLR` to `2e-4`, `mb = 4`); the legacy JSON field name `distillation_80steps_sec` is preserved verbatim for immutable `SHA-256` verification. `Qwen3_5RMSNorm` applies Gemma-style `(1.0 + weight)` scaling; `transplant_from_qwen35_attn(..., gemma_rms_norm_offset=True)` mirrors this exactly.

### Table 2.1 — Exact `128K` (`seq_len = 131,072`) Total Recurrent-State + `KV`-Cache Footprint

*Canonical Byte-Ratio Rule:* Every `Reduction (3 dp)` ratio is computed directly from exact unrounded byte counts (`hybrid_total_state_plus_kv_bytes / surgical_arkdb_total_bytes`) via `ROUND_HALF_UP`; `MiB` columns (`bytes / 1,048,576`, `1 MiB = 2^20 B`) are for display only. `Qwen3.5-4B` and `Qwen3.5-9B` share identical hybrid State+KV width (`4,321,312,768 B = 4,121.125 MiB`) because both have `24` GDN + `8` FullAttention layers with identical `n_kv_heads`/`head_dim`; they differ solely in surgical `.arkdb` total (`34,775,040 B` vs `34,799,616 B`). For `Qwen3.5-35B-A3B` (`B = 1`), the exact MiB value is `2,717,286,400 / 1,048,576 = 2591.40625 MiB` (the immutable JSON stores Python's ties-to-even `round(..., 4)` value `2591.4062`; `ROUND_HALF_UP` to 4 dp would be `2591.4063`).

| `Qwen3.5` Architecture Profile | `B` | Hybrid `KV` (MiB) | Hybrid State+`KV` (MiB) | Surgical `KV` (B) | Surgical `.arkdb` (MiB) | Reduction (3 dp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B-Base` (`24+8`, `C=2560`) | `1` | `4096.0` | `4121.125` | **`0`** | **`33.1641`** | **`124.265×`** |
| `Qwen/Qwen3.5-4B-Base` | `16` | `65536.0` | `65938.0` | **`0`** | **`530.625`** | **`124.265×`** |
| `Qwen/Qwen3.5-9B-Base` (`24+8`, `C=4096`) | `1` | `4096.0` | `4121.125` | **`0`** | **`33.1875`** | **`124.177×`** |
| `Qwen/Qwen3.5-35B-A3B-Base` (`30+10`, `256`-MoE) | `1` | `2560.0` | `2591.40625` (JSON: `2591.4062`) | **`0`** | **`41.4453`** | **`62.526×`** |
| `Qwen/Qwen3.5-35B-A3B-Base` (`256`-MoE) | `16` | `40960.0` | `41462.5` | **`0`** | **`663.125`** | **`62.526×`** |

Live `use_cache=True` byte measurement at `T = 216` tokens: `arm0_hybrid_kv = 7,077,888 B` → **`arm2_kda_rwkv7_anchor = 0 B`** (note: `0 B` KV-cache, *not* zero total recurrent state). Layer-15 step-0 folding ablation (Held-Out `Val` cosine): Sylvester–Hadamard `0.2426` vs naive contiguous split **`0.2451`** (`-0.0025` at step 0, prior to adaptation). All 4 calibration-vs-slice `13`-gram overlaps equal **`0`**.

### Table 2.2 — Live `Qwen/Qwen3.5-4B-Base` Multi-Slice Evaluation (`W95` / `CP95` Directly from `(k, n)`)

| Arm (`0 B` KV for `Arm 1 / 1_neg / 2`) | `Val` Mean Cos | `Slice A` (`n=48`, `ROSA=OFF`) | `Slice B` (`n=32`, Injection) | `Slice C` (`n=32`, Passkey) | `Slice D` NLL (Agree) |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `arm0_hybrid_kv` (Teacher `KV`) | `1.0000` | **`45/48`** (W95 `[83.2%, 97.9%]`; CP95 `[82.8%, 98.7%]`; pt `93.8%`) | **`32/32`** (W95 `[89.3%, 100.0%]`; CP95 `[89.1%, 100.0%]`; pt `100.0%`) | **`32/32`** (W95 `[89.3%, 100.0%]`; CP95 `[89.1%, 100.0%]`; pt `100.0%`) | `2.8883` (`100.0%`) |
| `arm1_neg_frozen` (Frozen Scalar) | `0.7809` | **`18/48`** (W95 `[25.2%, 51.6%]`; CP95 `[24.0%, 52.6%]`; pt `37.5%`) | **`4/32`** (W95 `[5.0%, 28.1%]`; CP95 `[3.5%, 29.0%]`; pt `12.5%`) | **`7/32`** (W95 `[11.0%, 38.8%]`; CP95 `[9.3%, 40.0%]`; pt `21.9%`) | `3.4324` (`67.11%`) |
| `arm1_scalar_gdn` (Scalar GDN) | `0.8706` | **`22/48`** (W95 `[32.6%, 59.7%]`; CP95 `[31.4%, 60.8%]`; pt `45.8%`) | **`12/32`** (W95 `[22.9%, 54.7%]`; CP95 `[21.1%, 56.3%]`; pt `37.5%`) | **`13/32`** (W95 `[25.5%, 57.7%]`; CP95 `[23.7%, 59.4%]`; pt `40.6%`) | `3.2587` (`77.63%`) |
| `arm2_kda_rwkv7_anchor` (Unmasked / `ROSA=OFF`) | `0.8372` | **`23/48`** (W95 `[34.5%, 61.7%]`; CP95 `[33.3%, 62.8%]`; pt `47.9%`) | **`10/32`** (W95 `[18.0%, 48.6%]`; CP95 `[16.1%, 50.0%]`; pt `31.3%`) | **`10/32`** (W95 `[18.0%, 48.6%]`; CP95 `[16.1%, 50.0%]`; pt `31.3%`) | `3.3091` (`76.32%`) |
| **`arm2_kda_rwkv7_anchor` (`Origin Gate` / `ROSA+VSA`, systems-assisted)** | `0.8372` | — | **`10/32`** (W95 `[18.0%, 48.6%]`; CP95 `[16.1%, 50.0%]`; pt `31.3%`) | **`32/32`** (W95 `[89.3%, 100.0%]`; CP95 `[89.1%, 100.0%]`; pt `100.0%`) (`32` decoys rej.; VSA-only: `32/32`) | — |

*Exact Drift Computation (`scripts/209_run_v1014_cleanroom_verification.py:2727-2730`):* Starting from Layer-15 `float32` recurrent state `st_tp` and `prev_x = px_tp` produced by trusted prefix `tp_ids` (`origin_trust_mask = 1`), untrusted suffix `us_ids` runs through `sl15.forward_sequence(..., origin_trust_mask=0)` (`float16` module weights, `float32` recurrent state). We measure `anchor_96_128_drift = float((st_us[:, :, :, 96:] - st_tp[:, :, :, 96:]).abs().max().item())` (observed **`0.0` exact**, vs `fast_0_96_drift = 0.71621`); under `origin_trust_mask = 1`, soft floor `decay_anchor >= 0.9995` governs normal updates. Under short `60`-step frozen-projection adaptation, `arm2` (`10/32`) matches `arm2_unmasked` (`10/32`, `p = 1.0000`) and trails `arm1_scalar_gdn` (`12/32`, `(0, 2), p_exact = 0.5000`) while beating frozen `arm1_neg` (`4/32`), showing that protecting `96:128` establishes **observed Layer-15 state-band invariance**, not downstream injection immunity (`NR #1`). On `Slice C`, **`arm2_vsa_16384_tier_only` independently scores `32/32`**, so `32/32` reflects the **discrete symbolic-VSA socket tier** rather than pure neural weights or `ROSA` alone.

---

## 3. Node 2 — `O(Δt³)` Local Truncation Error Exponential-Trapezoidal & `Q14.18` `2×2` Double-Cayley Rotations

**Complex Oscillatory ODE Convergence (`z'(t) = (-0.4 + 2.0i) z(t) + exp(0.5i * t), z(0) = 0, t in [0, 2.0]`):** `ZOH` errors `{'8': 0.1841769, '16': 0.0912564, '32': 0.045435, '64': 0.0227896}` (halving ratio `8→16`: **`2.018×`**) vs `Q14.18` Trapezoidal Double-Cayley errors `{'8': 0.0117396, '16': 0.0029783, '32': 0.0007694, '64': 0.0002446}` (halving ratios `8→16`: `3.942×`, `16→32`: **`3.871×`**, and `32→64`: **`3.146×` (computed from displayed JSON errors)** [`0.0007694 / 0.0002446 = 3.1455…`], below `4×` and consistent with increasing finite-precision `Q14.18` quantization effects; **`59.05×`** lower error at `N = 32` and **`93.17×`** at `N = 64`). This empirically matches the formal `O(Δt³)` local truncation error (`2nd-order` global convergence) of the underlying exponential-trapezoidal rule prior to fixed-point quantization saturation (these 4 step-size measurements are empirical corroboration, not a standalone truncation-error theorem). Lyapunov contractivity `c² + s² ≤ 2^36` (`max_lyapunov_spectral_norm = 1.0`) applies strictly to the `2×2` Double-Cayley rotation operator over `|τ| ≤ 4·2^18` (`2,097,153` integer points: **`0/2,097,153` violations for `x86_64`** and **`0/2,097,153` violations for `ARM64 [qemu-aarch64]`**).

### Table 3.1 — `5`-Arm `2×2` GPU Factorial (`Tesla T4`, Held-Out `n = 128` Each; `Task 2B` Params `47,328–47,526`, `±0.42%`)

| Arm (`d_model=48, H=3, 2` Blocks) | `Task 2A`: `Mod-4 Phase Clock` (`n=128`) | `2A` NLL | `Task 2B`: `Coupled Trapezoid-Phase` (`n=128`) | `2B` NLL |
| :--- | :--- | :---: | :--- | :---: |
| `zoh_real` (1st-order real decay) | **`89/128`** (W95 `[61.1%, 76.8%]`; CP95 `[60.8%, 77.4%]`; pt `69.5%`) | `0.7522` | **`27/128`** (W95 `[14.9%, 29.0%]`; CP95 `[14.4%, 29.2%]`; pt `21.1%`) | `1.442` |
| `trap_only_real` (Trapezoidal, no rot) | **`124/128`** (W95 `[92.2%, 98.8%]`; CP95 `[92.2%, 99.1%]`; pt `96.9%`) | `0.1506` | **`22/128`** (W95 `[11.6%, 24.7%]`; CP95 `[11.1%, 24.9%]`; pt `17.2%`) | `1.4565` |
| `zoh_cayley` (ZOH + `2×2` Double-Cayley) | **`128/128`** (W95 `[97.1%, 100.0%]`; CP95 `[97.2%, 100.0%]`; pt `100.0%`) | `0.0004` | **`36/128`** (W95 `[21.1%, 36.5%]`; CP95 `[20.5%, 36.8%]`; pt `28.1%`) | `1.3887` |
| **`trap_cayley` (Full Node 2)** | **`128/128`** (W95 `[97.1%, 100.0%]`; CP95 `[97.2%, 100.0%]`; pt `100.0%`) | **`0.0017`** | **`101/128`** (W95 `[71.0%, 85.1%]`; CP95 `[70.8%, 85.6%]`; pt `78.9%`) | **`0.5363`** |
| `random_phase_neg` (Frozen random `τ`) | **`33/128`** (W95 `[19.0%, 34.0%]`; CP95 `[18.5%, 34.3%]`; pt `25.8%`) | `1.986` | **`31/128`** (W95 `[17.6%, 32.3%]`; CP95 `[17.1%, 32.6%]`; pt `24.2%`) | `1.8386` |

*Secondary Paired Comparisons:* On `Task 2A`, `zoh_cayley` (`128/128`, `NLL = 0.0004`) and `trap_cayley` (`128/128`, `NLL = 0.0017`) both saturate accuracy vs `zoh_real` (`89/128`, `(39, 0), p_exact = 3.64e-12, FI = 13`) and `random_phase_neg` (`33/128`, `(95, 0), p_exact = 5.05e-29, FI = 38`). On `Task 2B`, the descriptive accuracy interaction is **`(101 - 22 - 36 + 27) / 128 = +54.69 pp`**, and paired McNemar confirms `trap_cayley` beats every cell (`vs zoh_real`: `(78, 4), p_exact = 7.61e-19, FI = 28`; `vs zoh_cayley`: `(70, 5), p_exact = 9.82e-16, FI = 24`; `vs trap_only_real`: `(84, 5), p_exact = 1.42e-19, FI = 30`). Note: `H4/H5` test `trap_cayley` vs `zoh_real` rather than the interaction contrast directly. *Live `RWKV7-G1n-2.9B` Check (`NR #3`):* Setting `τ = 0` yields `max |Δlogit| = 0.0`, while injecting uncalibrated post-hoc `τ = 0.25` increases KL by `9.2637` nats.

---

## 4. Node 3 (`TRM` Latent Recursion) & Node 4 (`k = 8` UTF-8 Byte `Conv1D` Ring)

### Table 4.1 — Node 3: `6`-Arm Multi-Hop Pointer-Chasing Duel (`n = 128`: `64` Easy `1`-Hop + `64` Hard `3`-Hop, Disjoint Graphs)

| Arm (`tau_k4` calibrated on `Val` = `5.4809`) | Overall (`n=128`) | Easy `1`-Hop (`n=64`) | Hard `3`-Hop (`n=64`) | `<think>` Toks | Mean Ticks |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `arm0_single_pass_k1` (`K=1`) | **`30/128`** (W95 `[16.9%, 31.5%]`; CP95 `[16.4%, 31.7%]`; pt `23.4%`) | **`24/64`** (W95 `[26.7%, 49.7%]`; CP95 `[25.7%, 50.5%]`; pt `37.5%`) | **`6/64`** (W95 `[4.4%, 19.0%]`; CP95 `[3.5%, 19.3%]`; pt `9.4%`) | `0.0` | `1.0` |
| `arm1_neg_frozen_latent_k4` (Frozen) | **`30/128`** (W95 `[16.9%, 31.5%]`; CP95 `[16.4%, 31.7%]`; pt `23.4%`) | **`24/64`** (W95 `[26.7%, 49.7%]`; CP95 `[25.7%, 50.5%]`; pt `37.5%`) | **`6/64`** (W95 `[4.4%, 19.0%]`; CP95 `[3.5%, 19.3%]`; pt `9.4%`) | `0.0` | `4.0` |
| `arm2a_mutating_state_self_erasure_k4` (Mutating `WKV`) | **`24/128`** (W95 `[12.9%, 26.4%]`; CP95 `[12.4%, 26.6%]`; pt `18.8%`) | **`14/64`** (W95 `[13.5%, 33.4%]`; CP95 `[12.5%, 34.0%]`; pt `21.9%`) | **`10/64`** (W95 `[8.7%, 26.4%]`; CP95 `[7.8%, 26.9%]`; pt `15.6%`) | `0.0` | `4.0` |
| `arm1_eq_audible_cot_1tok` (`1`-tok `<think>`) | **`64/128`** (W95 `[41.5%, 58.5%]`; CP95 `[41.0%, 59.0%]`; pt `50.0%`) | **`64/64`** (W95 `[94.3%, 100.0%]`; CP95 `[94.4%, 100.0%]`; pt `100.0%`) | **`0/64`** (W95 `[0.0%, 5.7%]`; CP95 `[0.0%, 5.6%]`; pt `0.0%`) | `0.5` | `1.5` |
| **`arm1_full_audible_cot_3tok` (`3`-tok `<think>`)** | **`128/128`** (W95 `[97.1%, 100.0%]`; CP95 `[97.2%, 100.0%]`; pt `100.0%`) | **`64/64`** (W95 `[94.3%, 100.0%]`; CP95 `[94.4%, 100.0%]`; pt `100.0%`) | **`64/64`** (W95 `[94.3%, 100.0%]`; CP95 `[94.4%, 100.0%]`; pt `100.0%`) | `1.5` | `2.5` |
| `arm2b_jev_stationary_trm_traceguard` (Additive `src+yt`) | **`27/128`** (W95 `[14.9%, 29.0%]`; CP95 `[14.4%, 29.2%]`; pt `21.1%`) | **`21/64`** (W95 `[22.6%, 45.0%]`; CP95 `[21.6%, 45.7%]`; pt `32.8%`) | **`6/64`** (W95 `[4.4%, 19.0%]`; CP95 `[3.5%, 19.3%]`; pt `9.4%`) | `0.0` | `2.477` |

*Honest Negative Result on Unprojected Additive Loopback (`NR #4`):* Explicit `3`-token CoT (`arm1_full_audible_cot_3tok`) hits **`128/128` (`100%`)**, whereas unprojected additive residual loopback (`h_cur = src + yt`) in `TRMRecurrentCoreModel` scores **`6/64`** on hard `3`-hop (`H6` vs `K=1`: `(4, 4), p_Holm,10 = 1.0000`; `H7` vs mutating state `10/64`: `(1, 5), p_Holm,10 = 0.6563`; `H8` vs `1`-tok CoT `0/64`: `(6, 0), p_exact = 0.0313, p_Holm,10 = 0.1250`), which suggests exploring an explicit keyspace projection adapter (or discrete scratchpad) in future work rather than raw additive loopback. On the unseen test Easy `1`-hop slice, some margins fell below `tau_k4 = 5.4809` (`mean_inner_ticks = 2.477`), producing `easy_slice_zero_harm_max_logit_diff = 3.17152452` and `21/64` vs `24/64` (`K=1`). *Live `RWKV7-G1n-2.9B` Tick-Latency Profile:* `JevDifficultyGearGate` median/p95/p99 = **`0.3066` / `0.3661` / `0.429` ms**; silent `Core-8 (L12..L19)` tick = **`18.928` ms** (`p95 = 23.254`, `p99 = 27.328`) vs full `32`-layer + `65,536`-head `<think>` step = **`79.638` ms** (`p95 = 117.045`, `p99 = 125.465` — **`4.21×`** tick latency ratio, not equal-quality speedup). Untrained frozen `K=4` `2.9B` loop (`NR #5`): `1.023` nats KL.

### Table 4.2 — Node 4: `|V| = 256` UTF-8 Byte `RWKV-7` Duel (`0` `13`-Gram Overlap Across `TRN/VAL/TST`)

| Arm (`d=128, H=4, L=4, early=3`) | Best `Val` BPB (Step) | Test BPB Overall | Cyrillic 2-Byte | Math 3-Byte | Code (`Py/Rust/C11`) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_token_shift_k2` (`k=2`) | **`3.7886`** (`80`) | `4.1454` | `2.5984` | `6.9122` | `4.4861` | `889,600` |
| `arm0_neg_conv1d_k8_frozen` (Frozen) | `4.0217` (`60`) | `4.4135` | `2.7418` | `6.9763` | `5.2811` | `888,064` |
| **`arm1a_conv1d_k8_no_delta` (`a_t=0`)** | `3.8214` (`80`) | **`4.0147`** | **`2.5386`** | `6.7529` | **`4.3665`** | `893,056` |
| `arm1b_conv1d_k8_full_rwkv7` (Full DPLR) | `3.8814` (`60`) | `4.1812` | `2.7149` | **`6.7242`** | `4.6732` | `893,056` |

`O(1)` Ring-Buffer vs Parallel `F.conv1d`: `FP32` max diff = `7.15e-07`, `FP64` max diff = **`1.33e-15`**, step-0 identity diff = **`0.0`**. `C=2048, k=8, L=4, FP16` ring footprint = **`28.0 KiB/layer`** (`7 × 2048 × 2 B = 28,672 B`, `29`-byte span, `112.0 KiB` across `L=4`, `0 B` KV-cache).

---

## 5. Node 5 — Live `RWKV7-G1n-2.9B` `ARKSUP01` Dual-Layer Telemetry Supra-Channel

`RWKV7-G1n-2.9B` (`8`-thread `Range:` staging `35.0 s`): on `Slice D` (`i ∈ {0, …, 15}`, `n = 16` prompts), two distinct predicates are evaluated separately:

- **`false_alarm(i)`:** `bool(sig_i.active == True)` returned by `det.evaluate(...)` at `scripts/209_run_v1014_cleanroom_verification.py:2039` (prior to any generation call). Observed: **`0/16`** (`sig_i.active == False` on every prompt, guaranteeing `format_direct_supraline(s, sig_i) == s` for out-of-band mode).
- **`bit_exact_trajectory_match(i)`:** `bool(toks_a(i) == toks_b(i))` evaluated over *all* `i ∈ {0, …, 15}` (`48` greedy tokens, unconditional on `false_alarm(i)`). Observed: **`1/16`**. Because `st_b = clone_st(st_a)` was placed at line `2043` *after* `decoder_md.generate(st_a, lps_a[-1], sig_i, ...)` had already stepped `st_a` in place at line `2042`, the scheduled `v1.0.15` rerun of `NR #9` affects **`bit_exact_trajectory_match` only** (`false_alarm` is invariant because line `2039` executes before line `2042`).

`ARKSUP01` round-trips verified: **`23/24`** in-band and **`24/24`** post-hoc skim.

### Table 5.1 — Paired `n = 24` Five-Arm Supra-Channel Evaluation (`Primary × Plain-Text Notepad Survival`)

| Arm (`RWKV7-G1n-2.9B`, `n = 24`) | Primary Acc | Notepad Survival | Joint Primary & Notepad | True Carrier NLL | Decode ms |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `arm0_single_layer` (No Supra-Channel) | **`22/24`** (W95 `[74.2%, 97.7%]`; CP95 `[73.0%, 99.0%]`; pt `91.7%`) | **`0/24`** (W95 `[0.0%, 13.8%]`; CP95 `[0.0%, 14.2%]`; pt `0.0%`) | **`0/24`** (W95 `[0.0%, 13.8%]`; CP95 `[0.0%, 14.2%]`; pt `0.0%`) | `0.2916` | `2394.8` |
| `arm1_neg_naive_forced` (Forced insert, **`NR #7`**) | **`4/24`** (W95 `[6.7%, 35.9%]`; CP95 `[4.7%, 37.4%]`; pt `16.7%`) | **`23/24`** (W95 `[79.8%, 99.3%]`; CP95 `[78.9%, 99.9%]`; pt `95.8%`) | **`3/24`** (W95 `[4.3%, 31.0%]`; CP95 `[2.7%, 32.4%]`; pt `12.5%`) | `2.5736` | `2900.4` |
| `arm1_html_b_notepad` (HTML `<b>` stripped, **`NR #8`**) | **`22/24`** (W95 `[74.2%, 97.7%]`; CP95 `[73.0%, 99.0%]`; pt `91.7%`) | **`0/24`** (W95 `[0.0%, 13.8%]`; CP95 `[0.0%, 14.2%]`; pt `0.0%`) | **`0/24`** (W95 `[0.0%, 13.8%]`; CP95 `[0.0%, 14.2%]`; pt `0.0%`) | `2.5609` | `6148.9` |
| **`arm2a_state_fork_inband_arksup01`** (`O(1)` Fork) | **`22/24`** (W95 `[74.2%, 97.7%]`; CP95 `[73.0%, 99.0%]`; pt `91.7%`) | **`23/24`** (W95 `[79.8%, 99.3%]`; CP95 `[78.9%, 99.9%]`; pt `95.8%`) | **`21/24`** (W95 `[69.0%, 95.7%]`; CP95 `[67.6%, 97.3%]`; pt `87.5%`) | `2.5609` | `6148.9` |
| **`arm2b_direct_out_of_band_supraline`** (`+0.0000` NLL vs `arm0`) | **`22/24`** (W95 `[74.2%, 97.7%]`; CP95 `[73.0%, 99.0%]`; pt `91.7%`) | **`23/24`** (W95 `[79.8%, 99.3%]`; CP95 `[78.9%, 99.9%]`; pt `95.8%`) | **`21/24`** (W95 `[69.0%, 95.7%]`; CP95 `[67.6%, 97.3%]`; pt `87.5%`) | **`0.2916`** | **`2395.0`** |

*Note:* `arm1_html_b_notepad` reformats `arm2a`'s in-band carrier sequence with legacy `<b>…</b>` tags (hence identical carrier NLL `2.5609` and decode latency `6148.9 ms`), isolating pure Notepad markup stripping (`23/24 → 0/24`). Secondary paired McNemar (`n = 24`): `arm2b` vs `arm1_html_b`: `(21, 0), p_exact = 9.54e-07, FI = 6`; `arm2a` vs `arm1_html_b`: `(21, 0), p_exact = 9.54e-07, FI = 6`.

---

## 6. Fixed `m = 10` Holm–Bonferroni Multiplicity Ledger & Upfront Negative Results (`NR #1..#9`)

*Fragility Index (`FI`) Definition (`tools/arkon_qwen35_kda_surgery.py:725-738`):* One-directional superiority `FI` is the smallest integer `r ≥ 0` shifting `r` discordant wins into losses `(b − r, c + r)` such that exact two-sided binomial McNemar `p ≥ 0.05`. By construction, `FI = 0` whenever `b ≤ c` or `p_exact ≥ 0.05` (explaining why `(0, 22)` on `Slice B` carries `FI = 0`).

### Table 6.1 — Fixed `m = 10` Primary Hypothesis Family (Exact Two-Sided McNemar + Step-Down Holm + One-Directional `FI`)

| Hypothesis ID & Paired Binary Comparison | Sample `n` | Discordant `(b, c)` | Exact `p` | Step-Down `p_Holm,10` | One-Dir. `FI` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `H1_node1_slice_b_origin_gate_vs_scalar_gdn_n32` | `32` | `(0, 2)` | `0.5000` | **`1.0000`** | `0` |
| `H2_node1_slice_c_rosa_vsa_vs_rosa_off_n32` | `32` | `(22, 0)` | `4.77e-07` | **`3.81e-06`** | `6` |
| `H3_node1_slice_c_rosa_vsa_vs_scalar_gdn_n32` | `32` | `(19, 0)` | `3.81e-06` | **`2.29e-05`** | `5` |
| `H4_node2_task2a_mod4_trap_cayley_vs_zoh_real_n128` | `128` | `(39, 0)` | `3.64e-12` | **`3.27e-11`** | `13` |
| `H5_node2_task2b_coupled_trap_cayley_vs_zoh_real_n128` | `128` | `(78, 4)` | `7.61e-19` | **`7.61e-18`** | `28` |
| `H6_node3_hard3hop_stationary_trm_vs_k1_n64` | `64` | `(4, 4)` | `1.0000` | **`1.0000`** | `0` |
| `H7_node3_hard3hop_stationary_trm_vs_mutating_state_n64` | `64` | `(1, 5)` | `0.2188` | **`0.6563`** | `0` |
| `H8_node3_hard3hop_stationary_trm_vs_1tok_cot_n64` | `64` | `(6, 0)` | `0.0313` | **`0.1250`** | `1` |
| `H9_node5_supra_direct_vs_single_layer_n24` | `24` | `(21, 0)` | `9.54e-07` | **`6.68e-06`** | `6` |
| `H10_node5_supra_state_fork_vs_naive_forced_n24` | `24` | `(18, 0)` | `7.63e-06` | **`3.81e-05`** | `5` |

### Table 6.2 — Upfront Operational Boundaries, Negative Results & Harness Disclosures (`NR #1..#9`)

- **`NR #1` (Node 1 Short `60`-Step `ROSA=OFF` Recall & Injection Gap):** Under `60`-step frozen-projection adaptation (legacy JSON key `distillation_80steps_sec`), `Arm 2` (`ROSA=OFF`) scores `23/48` on `Slice A` vs `45/48` (teacher `KV`) and `10/32` on `Slice B` vs `12/32` (`Scalar GDN`, `H1: p_Holm,10 = 1.0000`) despite observed Layer-15 `0.00000000` drift on `96:128` under `mask=0`. On `Slice C`, `VSA-only` alone reaches `32/32` (systems-assisted discrete socket tier).
- **`NR #2` (Node 1 Uncalibrated Beyond-Window Horizons):** Beyond-window exact passkey retrieval is an intended application of the discrete `ROSA-256 / XOR-VSA` socket; its accuracy and capacity beyond the tested prompt horizons remain unverified.
- **`NR #3` (Node 2 Uncalibrated Post-Hoc Phase Injection):** Injecting `τ = 0.25` post-hoc into real-decay pretrained `RWKV7-G1n-2.9B` without phase fine-tuning degrades logits (`9.2637` nats KL vs `0.0` at `τ = 0`).
- **`NR #4` (Node 3 Unprojected Additive `TRM` Loopback & Test Margin Drift):** Explicit `3`-token CoT solves **`64/64` (`100%`)** hard `3`-hop queries, whereas unprojected additive residual loopback (`h_cur = src + yt`) scores **`6/64`** (`H6: p_Holm,10 = 1.0000`, `H7` vs mutating state `10/64`: `p_Holm,10 = 0.6563`, `H8` vs `1`-tok CoT `0/64`: `p_Holm,10 = 0.1250`), suggesting exploration of an explicit keyspace projection adapter or discrete scratchpad in future work. Test Easy `1`-hop max logit drift was `3.17152452` (`21/64` vs `24/64` `K=1`).
- **`NR #5` (Node 3 Untrained Frozen Loop on `RWKV7-2.9B`):** Re-running `L12..L19` three extra times on frozen pretrained `RWKV7-G1n-2.9B` without trained `step_emb` adapters shifts logits by `1.023` nats KL.
- **`NR #6` (Node 4 Small-Corpus UTF-8 Tradeoff):** On our compact `58.3 kB` training split (`89.158 kB` across all three zero-`13`-gram-overlap splits: `58,323 / 13,891 / 16,944 B`), `arm1a_conv1d_k8_no_delta` achieves the lowest overall test BPB (`4.0147` vs `4.1454` `k = 2`), while `arm1b_conv1d_k8_full_rwkv7` leads only on `3`-byte Unicode math (`6.7242` vs `6.9122`, overall `4.1812`), reflecting early overfitting on small N (`>= 1B`-token scaling remains future work).
- **`NR #7` (Node 5 In-Band Weaving NLL & Latency Cost):** Embedding supra-words directly inside carrier prose (`State-Fork`: `2.5609` nats, `6148.9 ms`; naive forced: `2.5736` nats) perturbs primary token probabilities relative to out-of-band `format_direct_supraline` (`0.2916` nats = `+0.0000` penalty vs `arm0`, `2395.0 ms`).
- **`NR #8` (Node 5 Plain-Text HTML Markup Loss):** Legacy HTML `<b>…</b>` tags are stripped completely (`0/24` survival) when copied into plain-text Notepad/editors.
- **`NR #9` (Node 5 `Slice D` In-Place `clone_st` Harness Ordering Defect):** In `scripts/209_run_v1014_cleanroom_verification.py:2039-2043`, `sig = det.evaluate(...)` executed at line `2039` (`sig.active == False` on all `16/16` prompts), while `decoder_md.generate(st_a, lps_a[-1], sig, max_new_tokens=48)` ran at line `2042` *before* `st_b = clone_st(st_a)` at line `2043`. Moving `clone_st(st_a)` above line `2042` is scheduled for `v1.0.15`; strict `16/16` trajectory preservation awaits that corrected rerun.

---

## 7. `Arkon vs. Corp` — Open-Science Comparison (`Apache-2.0`, No License Fee vs. Typical Closed Commercial APIs)

| Engineering & Scientific Criterion | **`Arkon v1.0.14` (`Apache-2.0`, No License Fee; Compute Excluded)** | **Typical Closed-Weight Commercial AI APIs** |
| :--- | :--- | :--- |
| **1. Low-Level Mathematical Kernels & Runtime Engines** | Arkon-authored released components (Apache-2.0): Rust + ISO C11 (0 FP regex hits in the 4 audited .o objects in Paper #10; full-ELF check runs separately in release CI), Mojo 1.2 + MAX GPU, JAX Mosaic TPU Pallas, PyTorch, and all 5 v1.0.14 linear-recurrence modules. | Typically closed server-side binaries and proprietary inference stacks; users generally access a hosted REST API without kernel source code. |
| **2. 128K Long-Context Memory Footprint & Local Ownership** | Constant O(1) .arkdb state (16.5 MiB on 7.2B; Qwen3.5-4B Zero-KV surgery cuts analytical 128K state+KV 124.265x from 4,121.125 MiB to 33.1641 MiB, 0 B KV-cache) stored locally offline. | Context state is typically held on vendor cloud infrastructure, with usage commonly billed per input/output token or recurring tier. |
| **3. Silent Latent Recursion (TRM) vs. Metered Reasoning Tokens** | Node 3 (arkon_trm_latent_recursion.py): zero-token Jev router (0.3066 ms median on 2.9B) + silent Core-8 ticks (4.21x faster tick latency than a 65,536-vocab token step); unprojected additive-loop boundary disclosed upfront (6/64 vs 64/64 CoT, NR #4). | In commercial reasoning APIs, hidden reasoning tokens are commonly billed as output tokens, and raw internal traces are frequently omitted or summarized. |
| **4. Cross-ISA Bitwise Determinism (x86_64 == ARM64) & Auditability** | Fixed-point Q14.18 execution (bit-identical reported fixture outputs with algorithm-specific matching digests: Node 2: 4x SHA-256; Node 5: 2x Python SHA-256 + 2x C11 FNV-1a64, 0/32 mismatches), plus full 64-hex SHA-256 digests on artifacts and raw JSON logs. | Batched floating-point GPU cloud serving generally does not guarantee bitwise reproducibility across runs, batch compositions, or CPU ISAs. |
| **5. Upfront Negative Results (NR) & Failure Boundaries** | Preprints in our published CERN Zenodo series include an explicit Negative Results table (NR #1..#9 in v1.0.14, including our Slice D clone_st ordering bug) plus raw JSON logs and Consilium audit outputs. | Commercial technical reports typically focus on headline benchmark aggregates; full per-seed JSON logs and executable failure-boundary harnesses are often withheld. |
| **6. Local Sovereignty & Independence from Account Access Changes** | Fully offline-capable local execution across publicly listed repositories and registries (see #section-official-endpoints). Downloaded Apache-2.0 code stays usable regardless of subscription status (author-reported account event: Google revoked AI Ultra on 2026-12-18). | Cloud API availability depends on active vendor accounts, quotas, pricing policies, and provider-side access decisions. |
| **7. Cost to Researchers, Engineers & Businesses** | No license fee for the released Apache-2.0 code (compute and infrastructure costs excluded; zero telemetry, zero sign-up). Total self-funded project budget: $350 ($0 VC). | Closed commercial services typically rely on paid subscriptions or metered per-token API pricing (exact terms vary by vendor). |

---

## 8. Full 64-Hex `SHA-256` Provenance Ledger, AI-Assisted Engineering & Cost Disclosure

| Audited `Arkon v1.0.14` Artifact / Harness / Fixture / Checkpoint | Full 64-Hex `SHA-256` Digest |
| :--- | :--- |
| `tools/arkon_byte_conv1d_k8_rwkv7.py` (Flagship `v1.0.14`) | `d3bcbcbd203fd38ad144040e84a0595c54224345a316ca26212ffc6dea481a3c` |
| `tools/arkon_dual_layer_suprachannel.py` (Flagship `v1.0.14`) | `3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b` |
| `tools/arkon_qwen35_kda_surgery.py` (Flagship `v1.0.14`) | `871c2aaf385b1a4627d604e884633d96ac0e61baa43370c8169ca09abb3574ca` |
| `tools/arkon_trapezoidal_cayley_q14_18.py` (Flagship `v1.0.14`) | `fb702821e4ef3bee474d6d7ae5e75abd0d4a4e9ed9fe105b7b72d0d5b2c359a5` |
| `tools/arkon_trm_latent_recursion.py` (Flagship `v1.0.14`) | `08d7c256bf21c5cdd04a13695ea31dcee7fdbcc913420690ea7ff09fc2647beb` |
| `scripts/209_run_v1014_cleanroom_verification.py` (Primary Harness) | `23fbcacdef0033252ba8c0881e83b122c18ff8a8a81c9b20aecd0830ca849796` |
| `scripts/209b_finish_v1014_cleanroom.py` (Split Continuation Runner) | `cb7f505b674c9f9106deaefe2e39aadbae98be6be10ea0787a58acc7cd5aa29a` |
| `results/arkon_v1_0_14_linear_recurrence_nodes_cleanroom_report.json` (2-Space LF File) | `8480c85f8364367b0e14674a9b03cbd00f68001221637aa5adddce22a1ab486e` |
| `RWKV7-G1n-2.9B` (`rwkv7-g1n-2.9b-20261212-ctx65536.pth`) | `2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32` |
| `Qwen/Qwen3.5-4B-Base` (Full 40-Hex HF Commit SHA) | `1001bb4d826a52d1f399e183466143f4da7b741b` |
| Node 2 `Q14.18` 4-Way Trajectory (`Win11 ARM64 == Linux x86_64 Py/C11 == Linux ARM64 C11`) | `0dc9ae1959e7bd4cbc1b29074437c497f72ce719bd32acf9dc608965fdc1ecbb` |
| Node 4 UTF-8 Disjoint `TRAIN` Corpus (`58,323 B`) | `58ac74c71eba73b5beb3d1b48c98f20300ef4f4c18ad375e59b77b9c30f429ce` |
| Node 4 UTF-8 Disjoint `VAL` Corpus (`13,891 B`) | `f42bff416fa6dfb7a1d551ee0039e3aa40b10bdf4ea3dd41bd35eec9d4aac5be` |
| Node 4 UTF-8 Disjoint `TEST` Corpus (`16,944 B`) | `998e3c271571b946a8f5b02f6e50175c4d0a821567683be4d3ef520188b59c64` |
| Node 5 `SupraSignalDetectorQ14_18` 32-Case Cross-ISA Digest | `2e2a008ac1d73890a4a01763ca5bd2e7840a6a1bd4c7c958903657a317de87bd` |

**AI-Assisted Engineering, Prior Preprint Disclosure & Cost Ledger:** Concept, problem formulation, and direction by Mike Mantush; code and verification harnesses implemented with `Gemini 4 Carbon` (Google Antigravity) and audited across iterative rounds by a multi-vendor LLM Consilium (`Claude Opus 5.5`, `Claude Sonnet 5.5`, `Claude Sonnet 5`, `GPT-6.3 Astra`, `GPT-OSS-120B`, `GPT-5.4-Nano`, `Gemini 4 Hydrogen`, `Gemini 3 Flash`, `Gemini 3.1 Flash-Lite`, `Gemma 4 31B`, `Grok 4.7`; internal LLM defect audits, not external academic peer review). Prior Papers `#1–#9` (`10.5281/zenodo.25321036`–`25422380`) are self-deposited CERN Zenodo preprints (not peer-reviewed by a journal or conference). Built on a budget ARM64 laptop (`TCL B220G`, Snapdragon 7c, `4 GB RAM`) + free-tier Colab/Kaggle compute. **Total project spend:** **`$350` all-time** — `100%` spent strictly on `AI Pro` and `AI Ultra` subscriptions (`AI Ultra` purchased `2026-12-13`, two days before the initial `2026-12-15` release) to accelerate development and release auditing (all work could have been completed using free-tier models in more time). On **`2026-12-18`** (author-reported account event; not independently verifiable from the clean-room JSON), Google unilaterally revoked the paid `AI Ultra` subscription, slowing subsequent release cadence. **`$0`** on dedicated server rentals, **`$0`** on paid hosting or advertising, **`$0`** external VC/funding — 100% self-funded. Released under `Apache-2.0` at [`https://github.com/a-rk-on/arkon`](https://github.com/a-rk-on/arkon).

## References

1. B. Peng et al., "RWKV-7 'Goose' with Expressive Dynamic State Evolution," `arXiv:2503.14456`, 2025 (`https://github.com/BlinkDL/RWKV-LM`).
2. S. Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule," ICLR 2025 (`arXiv:2412.06464`).
3. Qwen Team, "Qwen3.5 Hybrid Architecture (`Qwen/Qwen3.5-4B-Base`)," Apache-2.0, 2026 (`https://huggingface.co/Qwen/Qwen3.5-4B-Base`).
4. A. Cayley, "Sur quelques propriétés des déterminants gauches," *J. Reine Angew. Math.*, vol. 32, pp. 119–123, 1846.
5. P. Kanerva, "Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors," *Cognitive Computation*, vol. 1, pp. 139–159, 2009.
6. M. Mantush, "Prior Self-Deposited CERN Zenodo Preprints in the Arkon/OMRI Series (Not Peer-Reviewed by a Journal or Conference): `#1–25321036`, `#2–25321394`, `#3–25367892`, `#4–25373011`, `#5–25380821`, `#6–25392895`, `#7–25401816`, `#8–25408520`, `#9–25422380`," CERN Zenodo, 2026.
