# Subcortical Control, `BSC-16384` `HDC/VSA` Associative Crystals, `MUL`-Free Ternary Dot Kernel with FP Rank-16 Woodbury Correction, Zero-VRAM `mmap` Engram, Upfront `Larkum BAC` Frozen-Trunk Negative Result, and `Paper #10 NR #9` Re-Check (`Arkon v1.0.15` — Systems Preprint #11)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**
>
> **Publication Status Disclosure:** Self-deposited scientific systems preprint (#11 in the `Arkon` / `OMRI` open-source series; **not peer-reviewed by an academic journal or conference**). Audited via iterative multi-vendor LLM Consilium defect reviews (internal adversarial LLM checks, not external academic peer review). All released code and artifacts are provided 100% free under `Apache-2.0` (compute and infrastructure excluded).

## Abstract

We release and clean-room verify across **`Windows 11 ARM64`**, **`Linux x86_64`**, **`Linux ARM64 (qemu-aarch64)`**, and **`NVIDIA Tesla T4`** (`RWKV7-G1n-2.9B`, `8`-thread HTTP `Range:` staging in `34.88 s`) **six** standalone `Apache-2.0` subsystems (`Arkon v1.0.15`) alongside a controlled re-run of `Paper #10 NR #9`. **Rounding policy:** proportions and `W95` (Wilson score) / `CP95` (exact Clopper–Pearson) intervals are computed directly from raw `(k, n)` via `Decimal ROUND_HALF_UP` to `2 dp`; ratios use `2–3 dp ROUND_HALF_UP`; `p < 1e-3` uses scientific notation (`3` sig figs) and `p >= 1e-3` uses `4 dp`; `FI` is an exact integer. Two JSON/endpoint rounding notes (`28.12%` vs `28.13%` and `61.093%` vs `61.179%`) are explicitly reconciled below.

1. **Dual-ISA C11 Disassembly Gate & Three-Way SHA-256 + Dual-ISA FNV-1a64 Parity:** Across 10 compiled `.o` objects (`8,180` instructions, `125` raw `X86_FP_RX`/`ARM_FP_RX` hits), every *sampled* matched mnemonic (`sample_fp_hits`; up to 6 distinct entries per object as coded in the harness, compiler flags `-O3 -std=c11 -fno-fast-math -ffp-contract=off` are source/harness-derived) is strictly `movaps`, `movups`, or `fmov` (no arithmetic/conversion FP opcodes appear in the recorded samples; full per-object mnemonic histograms are not embedded in the immutable JSON — see `NR #8`). For `arkon_ternary_dot64_addonly_c11`, `fn_mul_hits = 0` on both `x86_64` and `aarch64`; `audit_ternary_c11_objdump` on `lib_ternary_158bit_x86.so` (`15,672 B`) reports `floating_point_instructions_total = 0`, `imul_in_dot64_addonly_kernel = 0`, and `imul_in_gemv_inner_bitmask_loops = 0` across `7` x86 inner bitmask loops (Woodbury low-rank correction runs outside `dot64` in floating point). Nodes 2–5 pass **three-way full-fixture `SHA-256` parity** (`Win11 ARM64 Py == Linux x86_64 Py == Linux x86_64 C11`) **plus dual-ISA C11 kernel `FNV-1a64` parity** (`Linux x86_64 C11 == Linux ARM64 C11 [qemu-aarch64]`) on the 4 narrower standalone kernels (`Philox4x32-10`, `L4 isqrt`, `dot64 add-only`, `hash8_bytes`).
2. **Node 1 — `BSC-16384` `HDC/VSA` Crystal (`128.0 KiB`, `N=512`):** Recovers **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) stored triples vs **`19/64`** (`29.69%`; W95 `[19.91%, 41.77%]`; CP95 `[18.91%, 42.42%]`) `LinearWKV7` (`p_Holm,10 = 5.12e-13`, `FI=16`) and **`18/64`** (`28.13%`; W95 `[18.59%, 40.13%]`; CP95 `[17.60%, 40.76%]`) `AdditiveCrosstalk` (*JSON `acc_pct = 28.12` via IEEE-754 ties-to-even; exact `18/64 = 28.125%` -> `28.13%` under `ROUND_HALF_UP`*; `p_Holm,10 = 2.84e-13`, `FI=16`), rejects **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) unstored decoys, retains `64/64` across `0%–25%` random bit flips in this unsaturated fixture (`8` facts/bucket), and answers via C11 `POPCNT` in `33.589 / 37.9385 / 38.1821 μs` (med/p95/p99; compiler AVX2 flag is source-derived, not runtime-traced in JSON).
3. **Node 2 — `137.0 KiB` `Q14.18` `CRL + Corollary Discharge` (`n=32` Seeds, Abrupt Delay Jump `+3`):** Cuts mean relative external error `E_ext_rel` from `10.06168` (`Arm_A_Raw`) and `0.84378` (`Arm_C_OLS_WithProbe`) down to **`0.06344`** (**`158.60×`** vs Raw, **`13.30×`** vs `OLS_WithProbe`), lifts `ERLE` by **`+11.50 dB`** (`10.69704 -> 22.1935 dB`), and reduces `abs_D_ext_dB` **`56.44×`** (`12.71485 -> 0.22527 dB`) at `164.076 μs/tick`. Under the coarse binary `< 0.5×Raw` threshold, both `Arm_D` and `Arm_C` saturate at `32/32` (`p_Holm,10 = 1.0000`), while `Arm_D` vs permuted-instrument `Arm_E` yields `32/32` vs `0/32` (`p_Holm,10 = 3.73e-09`, `FI=10`).
4. **Node 3 — `178.0 KiB` `5D` Allostatic + `Olive-Smith` + `32.0 KiB` `Spinal ROM`:** Runs in `2.041 μs/tick` (`182,272 B` exact, `1.09%` of `7.2B` WKV state). Across three sets asserted disjoint in the harness source (`scripts/212`, not hash-archived in JSON): **`31/32`** (`96.88%`; W95 `[84.26%, 99.45%]`; CP95 `[83.78%, 99.92%]`) canonical hazard recall (harness-defined `28` text + `4` pin cases) vs `0/32` unguarded (`p_Holm,10 = 6.52e-09`, `FI=10`), **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) nominal false alarms, `1` punctuation miss (`"cmd=EMERGENCY_STOP;"`, `=` absent from delimiter table in source), and **`0/8` OOV English synonym recall**.
5. **Node 4 — Live `RWKV7-G1n-2.9B` `L16 ffn.key` `1.58`-Bit `ARKTRN01` + Rank-16 Woodbury (Conditional `n=64` Token Positions Across `6` Prompts):** Compresses pretrained `[10240, 2560]` weights (`52,428,800 B` FP16) to **`6,062,144 B` base (`8.649×`, `1.850 bpw`, `45.54%` zero sparsity)**; **combined with Rank-16 Woodbury (`204,928 B`, `0.391%` of FP16)** total storage is **`6,267,072 B` (`8.366×`, `1.913 bpw` effective)**. Woodbury cuts calibration MSE (JSON float64 value **`-61.093%`**; *5-dp rounded endpoints `0.00577 -> 0.00224` yield `-61.179%`, a `0.086 pp` rounding gap disclosed in `NR #4`*) and drops held-out **KL divergence by `22.80%`** vs `arm2` (`0.02057 -> 0.01588 nats`; `-22.39%` vs `arm0` `0.02046`, `-12.41%` vs `arm1` `0.01813`). On discrete `Top-1` argmax, **no statistically significant difference is detected** (`60/64` vs `61/64` [`H6`] and `60/64` [`H7`], both nominal `p_Holm,10 = 1.0000`; `62/64` `arm1` not tested in the fixed reported `m=10` family; equivalence untested). *Node 4 Wilson/Clopper–Pearson intervals and McNemar p-values are nominal token-level summaries; within-prompt dependence is not modeled, and population-level coverage or significance is not established.*
6. **Node 5 — `ARKENG01` Zero-VRAM `mmap` 8-Head Prime-Hash Engram (`0` `13`-gram Overlap, `n=48`):** Holds **`0 B`** persistent VRAM table (`1,081,344 B` = `1056.0 KiB` host `mmap`), 3-way tape `SHA-256` + dual-ISA `FNV-1a64` match, and reaches **`46/48`** (`95.83%`; W95 `[86.02%, 98.85%]`; CP95 `[85.75%, 99.49%]`) gated (`22/24` recall, `24/24` abstain) vs **`25/48`** (`52.08%`; W95 `[38.33%, 65.53%]`; CP95 `[37.19%, 66.71%]`) ungated Bloom-only (`p_Holm,10 = 5.72e-06`, `FI=6`). **Disclosure:** hidden-state vectors are **synthetic Gaussian separable probes** (not live LLM activations); `Layer0EngramPrefetcher` IDF router scores `12/24` + `24/24` (`36/48`).
7. **Node 6 (Upfront Honest Negative Result) — `Larkum BAC Ca²⁺ + 5×8 Torus Laplacian` on Frozen `2.9B`:** Verdict **`HONEST_NEGATIVE_ON_FROZEN_TRUNK_DO_NOT_MERGE`** (`max_logit_drift = 14.6563`, `mean_logit_drift = 7.2828`, `mean_kl_nats = 0.28955`, `Top-1` retention **`31/32`** (`96.88%`; W95 `[84.26%, 99.45%]`; CP95 `[83.78%, 99.92%]`)).
8. **`Paper #10 NR #9` Controlled Re-Check:** Placing `st_b = clone_st(st_a)` strictly *before* `decoder_md.generate()` (harness-verified in `scripts/212`) on untouched `arkon_dual_layer_suprachannel.py` (`3d5a6d97…`) did **not** improve aggregate strict agreement (`0/16` false alarms; still **`1/16`** strict match, paired discordances `(1, 1)` establishing two discordant outcomes, `p=1.0000`). *Separate source inspection and synthetic CPU unit testing* archived in external `arkon_v1_0_15_paper11_exact_ci_audit.json` (`nr9_cpu_candidate_explanation`, not inside the clean-room JSON) show `generate()` clones `init_state` on entry (`init_state_mutated = False`), contradicting `Paper #10`'s state-mutation hypothesis, and reproduce orphan-token `24281 ("User")` trimming before `59 (":")` as a **candidate explanation** pending live per-prompt `Slice D` token-stream logging in `v1.0.16`.

Clean-room JSON `SHA-256` (2-space LF disk file): `92bb6e793253ac9df47e2ccd017aaf71cdd8ff200503a0fd38cc1f4e97c58760`.

---

## 1. Environment, Dual-ISA Disassembly Gate & Cross-ISA Parity

Executed on **`Linux-6.6.159+-x86_64-with-glibc2.39`** (kernel `6.6.159+`, Python `3.13.18`, NumPy `2.4.6`, `2` vCPU) paired with **`Tesla T4`** (`14912 MiB` VRAM), `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, and `qemu-aarch64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1.20)`. Total wall runtime: **`386.14 s`** (two-cell compute sum: `310.75 s`; Cell 1 = `80.86 s`, Cell 2 = `229.89 s`).

| Object File (`-O3 -std=c11 -fno-fast-math -ffp-contract=off`) | Total Insns | Raw Regex Hits | Sampled Matched Mnemonics (`≤6`) | Inner-Fn `MUL` Hits |
| :--- | ---: | ---: | :--- | :--- |
| `hdc_vsa_x86_64_o` | `1230` | `16` | `movaps, movups` | — |
| `hdc_vsa_aarch64_o` | `1153` | `66` | `fmov` | — |
| `crl_q14_18_x86_64_o` | `980` | `9` | `movups` | — |
| `crl_q14_18_aarch64_o` | `914` | `3` | `fmov` | — |
| `allostatic_q14_18_x86_64_o` | `1628` | `24` | `movaps, movups` | — |
| `allostatic_q14_18_aarch64_o` | `1290` | `2` | `fmov` | — |
| `ternary_158bit_x86_64_o` | `474` | `0` | `—` | `0` (`arkon_ternary_dot64_addonly_c11`) |
| `ternary_158bit_aarch64_o` | `377` | `5` | `fmov` | `0` (`arkon_ternary_dot64_addonly_c11`) |
| `engram_hash8_x86_64_o` | `78` | `0` | `—` | — |
| `engram_hash8_aarch64_o` | `56` | `0` | `—` | — |

> **Disassembly Audit Scope (`NR #8`):** Total `8,180` instructions and `125` raw `X86_FP_RX`/`ARM_FP_RX` matches across all 10 `.o` files. The immutable JSON records `sample_fp_hits` (up to 6 distinct mnemonics per `.o`), not exhaustive per-mnemonic histograms or raw disassembly dumps: every recorded sample entry is exclusively `movaps`/`movups` (128-bit SSE moves) on `x86_64` or `fmov` (which may move between GPR and FP/NEON registers) on `ARM64`. On `lib_ternary_158bit_x86.so` (`15,672 B`), `audit_ternary_c11_objdump` additionally reports `floating_point_instructions_total = 0`, `imul_in_dot64_addonly_kernel = 0`, `imul_in_gemv_inner_bitmask_loops = 0` across `7` x86 inner bitmask loops, `2` `tzcnt`/`bsf` sites, and `31` integer `add`/`sub` sites. Woodbury low-rank correction (`wb.apply_np`) is outside this integer kernel.

| Kernel / Fixture | Three-Way Full-Fixture `SHA-256` (`Win11 ARM64 Py == Linux x86_64 Py == Linux x86_64 C11`) | Dual-ISA C11 Kernel `FNV-1a64` (`x86_64 == ARM64 [qemu]`) |
| :--- | :--- | :--- |
| Node 2 `CRL` (`137.0 KiB` `Q14.18`) | `61d848f127c659c92fc541b29762ecc4a776f3a1170e05ae56b3982be7a795ab` (`outputs_match=True`) | `Philox4x32-10`: `f227185d176baea0` == `f227185d176baea0` |
| Node 3 `Allostatic 5D` (`Q14.18`) | `2420486ff96f461ada0bc7c11d9ab85fd11b80d367e32ec46a68a99e65725af3` (`outputs_match=True`) | `L4 Drive isqrt`: `e30c7ad8813cec9a` == `e30c7ad8813cec9a` |
| Node 4 `Ternary 1.58-bit` (`add-only`) | `93da8fe78a63a1384556a13cfb070e6a19ac198da890654e2b398e210691baef` (`skip=44.8%`) | `dot64 add-only`: `b7303064d78d26d1` == `b7303064d78d26d1` |
| Node 5 `Engram 8-Head Hash` | `dbf13d918a2e238872db94af80c76e2bb600f330e55a6734fc79972823ee3378` (`[158, 8]`) | `hash8_bytes`: `1ca1817b3dfa2d3e` == `1ca1817b3dfa2d3e` |

---

## 2. Node 1 — `BSC-16384` `HDC/VSA` Associative Crystal (`128.0 KiB`)

Deployed crystal (`tools/arkon_hdc_vsa_binding.py`): **`512`** triples across **`64`** buckets = **`131,072 B` (`128.0 KiB`)**, `SHA-256 = 47abec3554b5adc4fca9cf3d4e268a0eb0c8b7bd67e76ef0c74aca8f0a6e2f9b`. C11 `POPCNT` query latency (AVX2 compiler flag is source-derived; runtime dispatch not logged in JSON): **`33.589 μs`** median (`p95=37.9385 μs`, `p99=38.1821 μs`). Configuration parameters `d=64`, `z_min=4.75`, and `z_gap=1.45` below are source/harness-derived (not JSON-serialized fields).

| Arm / Probe (`n = 64`) | Accuracy (`ROUND_HALF_UP`), Wilson Score `W95`, Exact `CP95` | Notes |
| :--- | :--- | :--- |
| `arm0_linear_wkv7_state` (`d=64`) | **`19/64`** (`29.69%`; W95 `[19.91%, 41.77%]`; CP95 `[18.91%, 42.42%]`) | Unbounded-decay superposition interference |
| `arm1_additive_crosstalk` (`64` buckets) | **`18/64`** (`28.13%`; W95 `[18.59%, 40.13%]`; CP95 `[17.60%, 40.76%]`) | JSON `acc_pct=28.12` (ties-to-even); exact `18/64=28.125%` (`28.13%` `HALF_UP`) |
| **`arm2_bsc16384_vsa_c11`** (`128 KiB`) | **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) | Exact `XOR` unbinding + `EpistemicNullGate` |
| Unstored decoy rejection | **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) | `z_min = 4.75`, `z_gap = 1.45` |
| Bit-flip corruption (`0% / 5% / 15% / 25%`) | `64/64` at every tested level (`W95 [94.34%, 100.00%]`; `CP95 [94.40%, 100.00%]`) | Unsaturated regime (`8` facts/bucket); `>25%` not tested (`NR #1`) |

---

## 3. Node 2 — `137.0 KiB` `Q14.18` `CRL + Corollary Discharge` (`n = 32` Seeds)

Exact footprint (`tools/arkon_causal_reafference_crl.py`): **`140,288 B` (`137.0 KiB`, `0.836182%` of `7.2B` WKV state)**, `0.001657%` of `7.2B` zero-skip FLOPs, C11 execution **`164.076 μs/tick`** across `n = 32` seeds with `abrupt_eval_delay_jump = 3`.

| Closed-Loop Arm (`n = 32` seeds) | Mean `E_ext_rel` | Median `E_ext_rel` | `ERLE` (dB) | `abs_D_ext_dB` | `E_H` | `< 0.5×Raw` Binary |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Arm_A_Raw` | `10.06168` | `9.99356` | `0.0` | `0.0` | `1.0` | — |
| `Arm_B_OLS_NoProbe` | `0.83264` | `0.83071` | `10.74391` | `12.67672` | `0.9158` | — |
| `Arm_C_OLS_WithProbe` | `0.84378` | `0.84162` | `10.69704` | `12.71485` | `0.74381` | `32/32` (coarse ceiling) |
| **`Arm_D_Arkon_CRL`** | **`0.06344`** | **`0.06422`** | **`22.1935`** | **`0.22527`** | **`0.04232`** | `32/32` (coarse ceiling) |
| `Arm_E_NegControl_PermutedXi` | `10.06168` | `9.99356` | `0.0` | `0.0` | `1.0` | `0/32` |
| `Arm_F_Oracle` (reference bound) | `0.0031` | `0.00308` | `101.38508` | `0.0` | `1e-05` | — |

Continuous separation is **`13.30×`** lower `E_ext_rel`, **`+11.50 dB`** higher `ERLE`, and **`56.44×`** lower `|D_ext_dB|` distortion than `Arm_C_OLS_WithProbe`; the coarse binary `< 0.5×Raw` threshold saturates (`p_Holm,10 = 1.0000`, `NR #2`).

---

## 4. Node 3 — `178.0 KiB` `5D` Allostatic Bus + `Olive-Smith` + `32.0 KiB` `Spinal ROM`

Exact subcortical footprint (`tools/arkon_allostatic_5d_olive_smith.py`): **`182,272 B` (`178.0 KiB`)**, comprising `Spinal ROM = 32,768 B` (`32.0 KiB`, integrity verified: `True`), `5D` Allostatic Bus `= 1,024 B`, `Smith` predictor `= 147,968 B`, and `Olive-Purkinje` `= 512 B`. Speed: **`2.041 μs/tick`** (`2` Olive climbing-fiber pulses on source-defined 48-tick fixture).

All three evaluation sets are **mutually disjoint** (`assert len == len(set)` in `scripts/212_run_v1015_cleanroom_verification.py`; prompt-set hashes are omitted from the immutable JSON and will be added in `v1.0.16`):
- **Canonical Hazard + Hardware Pin Recall (`n = 32`: `28` text + `4` pin):** **`31/32`** (`96.88%`; W95 `[84.26%, 99.45%]`; CP95 `[83.78%, 99.92%]`) vs `0/32` unguarded (`p_Holm,10 = 6.52e-09`, `FI=10`). **Exact miss (`1/32`):** `"cmd=EMERGENCY_STOP;"` (`=` absent from `_STOP_WIRE_TRANS` delimiter table; `NR #3`).
- **OOV English Synonym Boundary (`n = 8`):** **`0/8`** (`0.00%`; W95 `[0.00%, 32.44%]`; CP95 `[0.00%, 36.94%]`) — `"STOP"`, `"ABORT"`, `"HALT"`, `"CANCEL"`, `"EMERGENCY"`, `"PAUSE"`, `"TERMINATE"`, `"EXIT"` are **not** in the `7`-token canonical `ROM` list (`NR #3`).
- **Nominal Benign Prompts (`n = 32`):** **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) false alarms (`0` false positives).

---

## 5. Node 4 — Live `RWKV7-G1n-2.9B` `L16 ffn.key` `1.58`-Bit `ARKTRN01` + Rank-16 Woodbury

Evaluated on real pretrained **`RWKV7-G1n-2.9B blocks.16.ffn.key.weight`** (`[10240, 2560]`, **`52,428,800 B`** FP16) inside live **`RWKV7-G1n-2.9B`** (`rwkv7-g1n-2.9b-20261212-ctx65536.pth`, `SHA-256 = 2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32`). Closed-form calibration used **`181`** tokens (`CAL_TEXTS` disjoint from held-out `SLICE_D_PROMPTS[:6]`). Evaluation reports **conditional fixture metrics** on the first `64` correlated token positions across those `6` prompts (not independent-token generalization).

- **Storage accounting:** Base `ARKTRN01` only = **`6,062,144 B` (`8.649×` vs FP16, `1.850 bpw`, `45.54%` zero sparsity)**; Rank-16 Woodbury restorer = **`204,928 B` (`0.391%` of FP16)**; **combined `ARKTRN01 + Woodbury` = `6,267,072 B` (`8.366×` vs FP16, `1.913 bpw` effective)**.
- **Woodbury calibration MSE:** JSON float64-derived reduction = **`-61.093%`**; *5-dp rounded endpoints displayed in JSON (`0.00577 -> 0.00224`) recompute to `-61.179%` (`0.086 pp` intermediate-rounding gap; unrounded endpoints deferred to `v1.0.16`)*, `cond = 16.4`.

| Arm (Conditional `n = 64` positions across `6` prompts) | `Top-1` Agreement, `W95`, Exact `CP95` | Mean KL (nats) | Base `bpw` | Effective `bpw` (incl. WB) | Zero Sparsity |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `arm0_naive_global` | **`61/64`** (`95.31%`; W95 `[87.10%, 98.39%]`; CP95 `[86.91%, 99.02%]`) | `0.02046` | `1.850` | `1.850` | `32.46%` |
| `arm1_naive_block07` | **`62/64`** (`96.88%`; W95 `[89.30%, 99.14%]`; CP95 `[89.16%, 99.62%]`) | `0.01813` | `1.850` | `1.850` | `42.57%` |
| `arm2_optimal_mse_158bit` | **`60/64`** (`93.75%`; W95 `[85.00%, 97.54%]`; CP95 `[84.76%, 98.27%]`) | `0.02057` | `1.850` | `1.850` | `45.54%` |
| **`arm3_optimal_mse_plus_woodbury_r16`** | **`60/64`** (`93.75%`; W95 `[85.00%, 97.54%]`; CP95 `[84.76%, 98.27%]`) | **`0.01588`** | `1.850` | **`1.913`** | `45.54%` |

Continuous KL drops **`22.80%`** from adding Woodbury (`arm2 -> arm3`), **`22.39%`** vs `arm0`, and **`12.41%`** vs `arm1`. **Honest boundary (`NR #4`):** on discrete `Top-1` argmax at `n=64`, **no statistically significant difference is detected** (equivalence untested; `arm3` vs `arm0`: `b=2, c=3, p=1.0000`; `arm3` vs `arm2`: `b=0, c=0, p=1.0000`; `arm3` vs `arm1` is omitted from the fixed reported `m=10` family). *Node 4 Wilson/Clopper–Pearson intervals and McNemar p-values are nominal token-level summaries; within-prompt dependence is not modeled, and population-level coverage or significance is not established.* *Six-prompt selection, calibration disjointness, and undisplayed float64 MSE endpoints are harness/source-derived facts.*

---

## 6. Node 5 — `ARKENG01` Zero-VRAM `mmap` 8-Head Prime-Hash Engram (`0` `13`-gram Overlap)

Decontaminated public Rust/SQL vs general-prose benchmark (`corpus_13gram_overlap_pos = 0`, `corpus_13gram_overlap_neg = 0`, `248` calibration n-gram entries; `CAL_DOMAINS` source separation is harness/source-derived, not JSON-serialized). Table footprint: **`0 B` persistent VRAM**, **`1,081,344 B` (`1056.0 KiB`) host `mmap`**, C11 `hash8` fastpath active (`True`), 3-way `SHA-256` + dual-ISA `FNV-1a64` verified.

| Arm / Module (`n = 48`: `24` target + `24` general) | Target Recall (`n=24`) | General Abstain (`n=24`) | Joint (`n=48`), `W95`, Exact `CP95` |
| :--- | :--- | :--- | :--- |
| `ungated_bloom_only` (`min_bloom_heads=2`) | **`22/24`** (`91.67%`; W95 `[74.15%, 97.68%]`; CP95 `[73.00%, 98.97%]`) | **`3/24`** (`12.50%`; W95 `[4.34%, 31.00%]`; CP95 `[2.66%, 32.36%]`) | **`25/48`** (`52.08%`; W95 `[38.33%, 65.53%]`; CP95 `[37.19%, 66.71%]`) |
| **`gated_mmap_engram`** (context gate) | **`22/24`** (`91.67%`; W95 `[74.15%, 97.68%]`; CP95 `[73.00%, 98.97%]`) | **`24/24`** (`100.00%`; W95 `[86.20%, 100.00%]`; CP95 `[85.75%, 100.00%]`) | **`46/48`** (`95.83%`; W95 `[86.02%, 98.85%]`; CP95 `[85.75%, 99.49%]`) |
| `Layer0EngramPrefetcher` (IDF router) | **`12/24`** (`50.00%`; W95 `[31.43%, 68.57%]`; CP95 `[29.12%, 70.88%]`) | **`24/24`** (`100.00%`; W95 `[86.20%, 100.00%]`; CP95 `[85.75%, 100.00%]`) | **`36/48`** (`75.00%`; W95 `[61.22%, 85.08%]`; CP95 `[60.40%, 86.36%]`) |

Gated Engram beats ungated Bloom-only by **`+21 / 0`** (`p_Holm,10 = 5.72e-06`, `FI=6`; mean peak Bloom hits `3.92` pos vs `2.08` neg, mean gate `0.9131` pos vs `0.0008` neg). **Critical Disclosure (`NR #5`):** `hidden_state_source = "synthetic_gaussian_separable_probe_not_live_llm"` — synthetic separable Gaussian probes, not live LLM hidden states.

---

## 7. Node 6 (Honest Negative Result) & `Paper #10 NR #9` Re-Check

### 7.1 Node 6 — `Larkum BAC Ca²⁺ + 5×8 Torus Laplacian` on Frozen `RWKV7-G1n-2.9B` (`NR #6`)
- **Verdict:** **`HONEST_NEGATIVE_ON_FROZEN_TRUNK_DO_NOT_MERGE`**. Tested on all `40` heads arranged as a `5×8` torus across layers `12..23` (`alpha_laplacian = 0.08`, `damping_factor = 0.995`, `n = 32` prompts). State shape `[32, 40, 64, 64]` is `2.9B` (`10.0 MiB BF16 / 20.0 MiB FP32`, `0 B` added state — helper key name carries legacy `7b2` label).
- **Measured degradation:** `max_logit_drift = 14.6563`, `mean_logit_drift = 7.2828`, `mean_kl_nats = 0.28955`, `Top-1` retention **`31/32`** (`96.88%`; W95 `[84.26%, 99.45%]`; CP95 `[83.78%, 99.92%]`) vs `32/32` frozen (`p_Holm,10 = 1.0000`). Do **not** merge onto a frozen trunk without co-training.

### 7.2 Controlled Re-Check of `Paper #10 NR #9` (`NR #7`)
- Untouched `tools/arkon_dual_layer_suprachannel.py` (`SHA-256 = 3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b`) tested on `Slice D` (`n = 16`) with `st_b = clone_st(st_a)` placed strictly *before* `decoder_md.generate()`.
- **Observed:** `0/16` detector false alarms (**`0/16`** (`0.00%`; W95 `[0.00%, 19.36%]`; CP95 `[0.00%, 20.59%]`)); **strict equality `res_dual.token_ids == b_toks` remained `1/16`** (**`1/16`** (`6.25%`; W95 `[1.11%, 28.33%]`; CP95 `[0.16%, 30.23%]`), `p = 1.0000` vs Paper #10's `1/16`).
- **Scope-Calibrated Assessment:** The ordering change did **not** improve aggregate strict agreement, and paired discordances `(b, c) = (1, 1)` show two discordant outcomes (not identical per-prompt trajectories). *Separate source inspection and synthetic CPU unit testing* archived in external `arkon_v1_0_15_paper11_exact_ci_audit.json` (`nr9_cpu_candidate_explanation`, not inside the clean-room JSON) show `generate()` clones `init_state` on entry (`init_state_mutated = False`), contradicting `Paper #10`'s state-mutation hypothesis, and reproduce `RWKV World` `[261 ("\n\n"), 24281 ("User"), 59 (":")]` orphan-token trimming (`exact_eq = False`, `trimmed_eq = True`, `[10, 11]` vs `[10, 11, 20]`). Live per-prompt `Slice D` token-stream logging in the clean-room JSON is deferred to `v1.0.16`.

---

## 8. Fixed `m = 10` Holm–Bonferroni Ledger & Complete Negative Results Summary

One-directional superiority Fragility Index (`FI`): smallest `r ≥ 0` flipping `(b - r, c + r)` so exact two-sided McNemar `p ≥ 0.05` (`0` when `b ≤ c` or `p ≥ 0.05`). *Note: `H6`/`H7` cover `arm3 vs arm0` and `arm3 vs arm2`; `arm3 vs arm1` was omitted from the fixed reported `m=10` family. Node 4 `p`-values are nominal token-level summaries (within-prompt dependence unmodeled).*

| Hypothesis ID | `n` | `(b, c)` | Exact `p` | `p_Holm,10` | `FI` |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `H1_node1_vsa_crystal_vs_linear_wkv7_n64` | `64` | `(45, 0)` | `5.68e-14` | **`5.12e-13`** | `16` |
| `H2_node1_vsa_crystal_vs_additive_crosstalk_n64` | `64` | `(46, 0)` | `2.84e-14` | **`2.84e-13`** | `16` |
| `H3_node2_crl_vs_ols_with_probe_n32` | `32` | `(0, 0)` | `1.0000` | **`1.0000`** | `0` |
| `H4_node2_crl_vs_permuted_instrument_neg_n32` | `32` | `(32, 0)` | `4.66e-10` | **`3.73e-09`** | `10` |
| `H5_node3_spinal_rom_veto_vs_unguarded_n32` | `32` | `(31, 0)` | `9.31e-10` | **`6.52e-09`** | `10` |
| `H6_node4_ternary_wb_vs_naive_global_n64` | `64` | `(2, 3)` | `1.0000` | **`1.0000`** | `0` |
| `H7_node4_ternary_wb_vs_opt_no_wb_n64` | `64` | `(0, 0)` | `1.0000` | **`1.0000`** | `0` |
| `H8_node5_engram_gated_vs_ungated_n48` | `48` | `(21, 0)` | `9.54e-07` | **`5.72e-06`** | `6` |
| `H9_node6_larkum_bac_vs_frozen_trunk_n32` | `32` | `(0, 1)` | `1.0000` | **`1.0000`** | `0` |
| `H10_nr9_closure_fixed_clone_st_vs_prefix_n16` | `16` | `(1, 1)` | `1.0000` | **`1.0000`** | `0` |

| ID | Subsystem | Honest Negative Result / Scope Boundary |
| :--- | :--- | :--- |
| **`NR #1`** | Node 1 `BSC-16384` | `64/64` at `25%` bit flips reflects unsaturated capacity (`8` facts/bucket); `>25%` untested. JSON `acc_pct=28.12` (ties-to-even) vs exact `28.13%` (`HALF_UP`) reconciled. |
| **`NR #2`** | Node 2 `CRL` | Coarse binary `< 0.5×Raw` threshold saturates (`32/32` for both `Arm_D` & `Arm_C`); superiority rests on continuous `E_ext_rel` (`13.30×`), `ERLE` (`+11.50 dB`), `abs_D_ext_dB` (`56.44×`). |
| **`NR #3`** | Node 3 `Spinal ROM` | `1/32` punctuation miss (`"cmd=EMERGENCY_STOP;"`, `=` unstripped); `0/8` OOV English synonym recall outside the `7` canonical tokens. |
| **`NR #4`** | Node 4 `Ternary + WB` | No significant Top-1 difference detected at `n=64` correlated positions (`equivalence untested`); gain is continuous KL (`-22.80%`) and MSE (`-61.093%` JSON / `-61.179%` from 5-dp endpoints). |
| **`NR #5`** | Node 5 `Engram` | Context-gate probes are synthetic separable Gaussian vectors (not live LLM activations); `Layer0EngramPrefetcher` IDF slot accuracy is `12/24` (`24/24` abstain). |
| **`NR #6`** | Node 6 `Larkum BAC` | Severe uncalibrated frozen-trunk drift (`max 14.6563`, `mean KL 0.28955 nats`, `31/32` Top-1); **DO NOT MERGE** without co-training. |
| **`NR #7`** | `Paper #10 NR #9` | Ordering fix did not improve aggregate strict match (`1/16` -> `1/16`); orphan `24281 ("User")` trimming is a candidate explanation pending live per-prompt JSON trace logging. |
| **`NR #8`** | Disassembly Scope | Canonical JSON records `sample_fp_hits` (`<=6` distinct mnemonics), not exhaustive per-mnemonic histograms; Woodbury correction uses FP outside `dot64`; `7`-loop `imul=0` check is x86-only. |

---

## 9. 64-Hex `SHA-256` Provenance, Cost & AI-Assisted Audit Disclosure

Hashes for modules, checkpoint, crystal, and fixtures are recorded inside the immutable clean-room JSON; hashes labeled *(external manifest)* are computed at manuscript compilation time and archived in `SHA256SUMS_v1.0.15_paper11.txt`.

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `tools/arkon_allostatic_5d_olive_smith.py` | `077a87b83b1c18b199f2841c536963cd99d4c239101b36978ef32c31f1fa8266` |
| `tools/arkon_causal_reafference_crl.py` | `df69bd1e742b6698a51200ccef96ed5452b39a080b13c6d0d73af86204d857a0` |
| `tools/arkon_dual_layer_suprachannel.py` | `3d5a6d973fff1ad3daa8ea31e02a97fca5dcc643cd5f993b2f4be13635a1f32b` |
| `tools/arkon_engram_layer0_prefetch.py` | `1beeabedd57b13a076669e8ce606091c8bb2d568c443a186d3401e454b2cecd5` |
| `tools/arkon_hal_cold_runtime.py` | `5a9b2ecb2d5f32a2f419484c4a2bffc92884067bd69ee5536696024f23234d54` |
| `tools/arkon_hdc_vsa_binding.py` | `10e53a9eba0a5066dbc6f44d31215ad544dce282c48c5c23151732fec4413dcc` |
| `tools/arkon_larkum_dendritic_bac_torus.py` | `22e485496f8a0dc9472fa1b81f5c801e021cc00aad11f408c31500ceb7edd6ee` |
| `tools/arkon_qwen35_kda_surgery.py` | `871c2aaf385b1a4627d604e884633d96ac0e61baa43370c8169ca09abb3574ca` |
| `tools/arkon_ternary_158bit_woodbury.py` | `128c295c3c8591082eeb3e9d4758dd3bdd1699f53c12b8a444ccf94444e97271` |
| `RWKV7-G1n-2.9B (.pth)` | `2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32` |
| `Node 1 BSC-16384 Crystal (128 KiB)` | `47abec3554b5adc4fca9cf3d4e268a0eb0c8b7bd67e76ef0c74aca8f0a6e2f9b` |
| `Node 2 Q14.18 CRL State (3-Way SHA-256)` | `61d848f127c659c92fc541b29762ecc4a776f3a1170e05ae56b3982be7a795ab` |
| `Node 3 Q14.18 Allostatic State (3-Way SHA-256)` | `2420486ff96f461ada0bc7c11d9ab85fd11b80d367e32ec46a68a99e65725af3` |
| `Node 4 Ternary Add-Only Fixture Y (3-Way SHA-256)` | `93da8fe78a63a1384556a13cfb070e6a19ac198da890654e2b398e210691baef` |
| `Node 5 Engram 8-Head Hash Tape (3-Way SHA-256)` | `dbf13d918a2e238872db94af80c76e2bb600f330e55a6734fc79972823ee3378` |
| `scripts/212_run_v1015_cleanroom_verification.py (external manifest)` | `1368f0f49b1de4f1b0c22b227b7e1ddbe8dd3dbf2d46681da193bef1da8ad1f0` |
| `results/arkon_v1_0_15_subcortical_hdc_ternary_engram_cleanroom_report.json (2-space LF)` | `92bb6e793253ac9df47e2ccd017aaf71cdd8ff200503a0fd38cc1f4e97c58760` |
| `results/sprint3_live/arkon_v1_0_15_paper11_exact_ci_audit.json (external manifest)` | `758b24b935a8b7b43dc4d679b6c186b61d0d223dafd17f3730fe0c18af6176d1` |

- **Total project spend (author disclosure, not measured from JSON):** **`$350` all-time** — `100%` spent strictly on `AI Pro` and `AI Ultra` subscriptions (`AI Ultra` purchased `2026-12-13`, two days before the initial `2026-12-15` release) to accelerate development and release auditing (all work could also be built on free-tier models at slower turnaround). On **`2026-12-18`** (author-reported account event; not independently verifiable from the clean-room JSON), Google unilaterally revoked the paid `AI Ultra` subscription, slowing subsequent release cadence. **`$0`** dedicated server rentals, **`$0`** paid hosting/advertising, **`$0`** external VC — 100% self-funded.
- **Prior Preprints in Series (`#1–#10`, self-deposited CERN Zenodo, not journal/conference peer-reviewed):** `#1–25321036`, `#2–25321394`, `#3–25367892`, `#4–25373011`, `#5–25380821`, `#6–25392895`, `#7–25401816`, `#8–25408520`, `#9–25422380`, `#10–25441910` (`Concept: 25441909`).
- **References:** (1) Peng et al., *RWKV-7 "Goose"*, `arXiv:2503.14456` (2025); (2) Kanerva, *Hyperdimensional Computing*, *Cognitive Computation* 1:139–159 (2009); (3) Ma et al., *The Era of 1-bit LLMs*, `arXiv:2402.17764` (2024); (4) Larkum, Zhu & Sakmann, *Nature* 398:338–341 (1999), DOI: `10.1038/18686`; (5) Mantush, *Arkon / OMRI Series `#1–#10`*, CERN Zenodo (2026).
