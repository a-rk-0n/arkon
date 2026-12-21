# Control & Memory Readout Pack: Explicit Entity Sight (`ARKPIN01`), `3D TAD` Torus Loops, Dynamic `Laser ↔ Panorama` Focus, Surprise-Gated Looped Autopilot, Block Woodbury `Plastic ChannelMix`, and `hal_q14_18.c` Dual-ISA `-Werror` Hardening (`Arkon v1.0.16` — Systems Preprint #12)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**
>
> **Publication Status Disclosure:** Self-deposited scientific systems preprint (#12 in the `Arkon` / `OMRI` open-source series; **not peer-reviewed by an academic journal or conference**). Audited via iterative multi-vendor LLM Consilium defect reviews (internal adversarial LLM checks, not external academic peer review). All released code and artifacts are provided 100% free under `Apache-2.0` (compute and infrastructure excluded).

## Abstract

We release and clean-room verify across **`Windows 11 ARM64`** (`Python 3.13.17`), **`Linux x86_64`** (`Python 3.13.18`), **`Linux ARM64 cross-GCC`** (`aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`), and live **`NVIDIA Tesla T4`** (`14912 MiB` VRAM, `RWKV7-G1n-2.9B`, `8`-thread HTTP `Range:` staging in `29.89 s`) **five** standalone `Apache-2.0` control and memory-readout subsystems (`Arkon v1.0.16`) plus defensive `-Werror` hardening of `arkond/src/hal_q14_18.c`. **Rounding & inference policy:** proportions and `W95` (Wilson score) / `CP95` (exact Clopper–Pearson) intervals are computed directly from raw `(k, n)` via `Decimal ROUND_HALF_UP` to `2 dp`; ratios use `2–4 dp ROUND_HALF_UP`; hypothesis tests use **two-sided exact McNemar** with step-down Holm–Bonferroni correction (`m = 8`; `p < 1e-3` in scientific notation, `3` sig figs; `p >= 1e-3` to `4 dp`); `FI` is an exact integer measuring loss of **unadjusted** significance (`p < 0.05`). This release comprises **three positive fixture/benchmark wins** (Module 2, Module 3 phase routing, Module 5), **two architectural feasibility / bridge evaluations** (Module 1 compact `ARKPIN01` / zero-mutation format; Module 4 live `2.9B` bridge + SNR), and **five upfront negative results / scope boundaries (`NR #1..#5`)** without post-hoc threshold tuning:

1. **Dual-ISA C11 `-Werror` Hardening (`arkond/src/hal_q14_18.c`):** Added explicit bounds checks (`H <= 0`, `HD <= 0 || HD > 128`) and zero-initialization (`int32_t kk_raw[128] = {0};`) inside `sherman_morrison_unread_slot_q18` *(source/patch-derived, archived externally)*. Compiled cleanly (`rc=0`) under `-O3 -std=c11 -fno-fast-math -ffp-contract=off -pthread -Wall -Wextra -Werror -c` with **`0` detected FP instruction regex hits on `x86_64`** and **`0` detected FP instruction regex hits on `aarch64`** (regex checks do not certify exhaustive zero-FP runtime execution without archived raw disassemblies). *Scope note (`NR #5`):* on Colab `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, the unpatched baseline returned `orig_x86_rc = 0` (`orig_aarch64_rc` was **not** compiled/recorded); the `-Werror=maybe-uninitialized` warning observed on GitHub Actions `ubuntu-latest` **remains to be verified on the post-push GitHub Actions runner**.
2. **Module 1 — Architectural Feasibility & `NR #1`: Live `RWKV7-G1n-2.9B` Explicit Entity Sight (`tools/arkon_entity_attend_sight.py`, `ARKPIN01`):** Generalized `num_heads` natively for both `40`-head `2.9B` and `64`-head `7.2B`. Achieves **`3305 B` max (`3303.6 B` mean, `< 4 KiB`)** entity signatures, **`0`-bit `.arkdb` mutation** (`SHA-256` identical before/after), `ABTT` orthogonality error `4.77e-07`, and **`32/32` zero-drift null-gate identity** (`attend=None`, `max_abs_logit_drift = 0.0`). **Upfront Negative Result (`NR #1` — not a superiority win):** without Procrustes `Q ∈ O(64)` alignment, the mean cosine margin increases by **`+0.1110`** to **`-0.3827`** (vs unsteered `-0.4937` and random-orthogonal `-0.5355`, `+0.1528`), remaining below `+0.05`; only **`4/32` (`12.50%`)** individual trials exceed the threshold, identical to both controls (`H1/H2: p_Holm,8 = 1.0000`, `FI=0`), and live `Top-1` retention drops to **`3/8` (`37.50%`)** (`mean KL = 0.18906 nats`, `max KL = 0.42522 nats`).
3. **Module 2 — `3D Chromatin TAD` Torus Loops (`tools/arkon_dna_3d_tad_torus_loops.py`):** Factored `CanonicalO8WormholeGauge` compresses pairwise `O(8)` bridges from `7.88 MiB` (`8,257,536 B`) to **`256.0 KiB` (`262,144 B`, `31.50×`)**, with orthogonality error `3.58e-07`, `512`-triangle Wilson-loop holonomy error `9.26e-07`, spectral norm `||M||_2 = 1.0`, and exact **Win11 ARM64 == Linux x86_64 `Q14.18` `SHA-256` parity**. On antipodal `d_torus = 8` propagation (`n = 32`), achieves **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`mean_aligned_arrival = 0.25`, `max_intermediate_bleed = 0.0`) vs **`0/32`** flat-2D and **`0/32`** random-chord (`H3/H4: p_Holm,8 = 3.26e-09`, `FI=10`), plus `32/32` closed null-gate (`max_abs_drift = 0.0`) and `0/32` false opens on synthetic uniform+jitter WKV states.
4. **Module 3 — Dynamic `Laser ↔ Panorama` Focus (`tools/arkon_attention_focus.py`, `0` `13`-gram Overlap):** Mean aperture `α_t = 0.14` (Panorama `<think>`) vs `0.9475` (Laser AST-slot); routes **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) correctly vs `16/32` always-panorama and `16/32` always-laser (`H5/H6: p_Holm,8 = 1.53e-04`, `FI=4`), separates `6/6` near-homonym scope pairs (`mean cos = 0.4216`, `max = 0.5855`), and passes `16/16` Zero-Harm unrelated prompts (`max_abs_logit_drift = 0.0`). **Upfront Negative Result (`NR #3`):** pure byte-suffix lookup on shared `"return "` tails without live `WKV-7` `q_state` scores **`0/12` in `always_panorama` and separately `0/12` in `always_laser`** (not pooled `2×12`).
5. **Module 4 — Live Bridge Feasibility & `NR #2`: `RWKV7-G1n-2.9B` Surprise-Gated Looped Autopilot (`tools/arkon_looped_autopilot.py`):** Closed-form Woodbury loop bridge calibrates in **`178.13 ms`**, preserves numerical identity on the tested fixture at `β_k = 0.0` (`max_diff = 0.0`), and when injected at `L11` (`β = 0.16`, *harness-derived*) with real causal pass-1 `h23` *(harness-derived)* across `n = 24` hard-prompt tokens keeps `mean KL = 0.03715 nats` (`max = 0.20363`) and **`23/24` (`95.83%`)** `Top-1` retention. Surprise weighting raises `compute_memory_write_snr_np` SNR **`+50.07%`** (`1.5007` vs `1.0`), and hard tokens yield **`+0.5886`** higher mean `e_t` (`2.0142` vs `1.4256`). **Upfront Bottleneck / Calibration Boundary (`NR #2`):** `7.2B`-default thresholds (`tau_err = 0.62`, `ema_init = 0.42`, *harness/source-derived in `scripts/215`, not serialized in JSON*) sit below `2.9B`'s routine `e_t`, firing looping on `29/32` routine tokens (`routine_autopilot_m1 = 3/32`, pooled `S_proc = 3/64 = 4.69%`, `mean_core_passes = 2.875`, **layer-pass-based FLOP estimate `1.7031×`**, `+70.31%`, not measured GPU FLOPs/latency). Separately, `H7` tests binary `gate_accuracy_vs_always_write_n64`: **`35/64`** vs **`32/64`** (`b=3, c=0, p_exact = 0.2500, p_Holm,8 = 0.7500, FI=0`).
6. **Module 5 — Closed-Form Block Woodbury `Plastic ChannelMix` (`tools/arkon_channelmix_woodbury.py`, `M = 64` Modules):** Achieves exact **Win11 ARM64 == Linux x86_64 `BF16` round-trip `SHA-256` parity**, memory passports of **`12.50 MiB` (`2.9B`, `C=2560`)** and **`20.00 MiB` (`7.2B`, `C=4096`)** across `4` layers (`K = 640`, *harness-derived*), full `64`-module solve in **`539.04 ms`**, surgical `4`-module `v1 -> v2` downdate in **`330.79 ms`**, **`0.0` FP32 permutation diff**, **`7.45e-09`** downdate-vs-scratch diff, **`4.30e-07`** FP32 QR orthogonality (**observed `BF16`-expanded maximum orthogonality error `0.001773`** — `NR #4`, not a universal floor), and **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) recall (`mean cos = 0.9901 / 0.9915`) vs **`0/64`** sequential `Widrow-Hoff` (`0.1485 / 0.1920`) and **`0/64`** cold base (`H8: p_Holm,8 = 8.67e-19`, `FI=24`) on synthetic sparse `ReLU²` module observation blocks.

Clean-room JSON 64-hex `SHA-256` (2-space LF disk file): `0772edca944e2b10af890b1b607a0df9d674ee3f89e7f7bd0e5d1765de0c4a45`.

---

## 1. Environment, `hal_q14_18.c` Dual-ISA `-Werror` Hardening & Cross-ISA Parity

Executed on **`Linux-6.6.159+-x86_64-with-glibc2.39`** (Python `3.13.18`, NumPy `2.4.6`), **`Windows 11 ARM64`** (Python `3.13.17`, NumPy `2.5.4`), and live **`Tesla T4`** (`14912 MiB` VRAM). Total wall runtime: **`220.67 s`** (Cell 1 = `44.5 s`, Cell 2 = `129.01 s`, summed cell elapsed time = `173.51 s`; **`47.16 s` residual wall time attributed to orchestration**). Checkpoint `rwkv7-g1n-2.9b-20261212-ctx65536.pth` (`32` layers, `40` heads, `C = 2560`, `SHA-256 = 2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32`) staged via `8`-thread HTTP `Range:` in **`29.89 s`** *(source-derived: unlinked immediately after loading to VRAM)*.

| Check (`arkond/src/hal_q14_18.c`, `sherman_morrison_unread_slot_q18`) | Bytes | Compiler | Exit Code | Detected FP Regex Hits |
| :--- | ---: | :--- | ---: | ---: |
| Unpatched `x86_64` (`08a262b2ad34...`) | `107,593` | `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` | `0` | — *(not audited)* |
| Unpatched `aarch64` (`08a262b2ad34...`) | `107,593` | `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` | — *(not run)* | — *(not audited)* |
| Patched `x86_64` (`2faa12013cdd...`) | `107,666` | `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` | **`0`** | **`0`** |
| Patched `aarch64` (`2faa12013cdd...`) | `107,666` | `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` | **`0`** | **`0`** |

> **Flags & Build Reproducibility Sidebar (`NR #5`):** Flags: `-O3 -std=c11 -fno-fast-math -ffp-contract=off -pthread -Wall -Wextra -Werror -c`. On Colab `GCC 13.3.0`, unpatched `x86_64` returned `orig_x86_rc = 0` (`orig_aarch64_rc` was not compiled/recorded). Explicit bounds checks (`H <= 0`, `HD <= 0 || HD > 128`) and `int32_t kk_raw[128] = {0};` are **intended to eliminate** the `-Werror=maybe-uninitialized` warning reported on GitHub Actions `ubuntu-latest`; cross-version compiler confirmation **remains to be verified on the post-push GitHub Actions runner**. Zero regex hits indicate `0` matches against `X86_FP_RX`/`ARM64_FP_RX` in `scripts/215`, not an exhaustive proof of zero-FP execution without archived raw disassemblies.

---

## 2. Module 1 — Live `RWKV7-G1n-2.9B` Explicit Entity Sight (`ARKPIN01`, Feasibility & `NR #1`)

Generalized `tools/arkon_entity_attend_sight.py` (`num_heads` read dynamically from profile/state, preserving `64`-head `7.2B` defaults) and evaluated on `8` entities across `L12..L23` (`12` layers × `40` heads × `64` dims) of live `RWKV7-G1n-2.9B` (`n = 32` paired query trials = `8` entities × `4` phrasings; `live_2b9_readout_n8` runs full steered forward passes on `1` template per entity). *Nominal-independence caveat: the `4` phrasings share `8` underlying entities; intervals and McNemar `p`-values are nominal fixture summaries.*

- **Compactness & Integrity:** `ARKPIN01` max **`3305 B`** (`mean 3303.6 B`, `< 4,096 B`), `ABTT` orthogonality error `4.77e-07`, **exact `0`-bit `.arkdb` mutation** (`91144f14cc2c47eaa7102deb436d5734ebfdbb8f3fce1c7cc6aef3f3b52cbdfa` == `91144f14cc2c47eaa7102deb436d5734ebfdbb8f3fce1c7cc6aef3f3b52cbdfa`), null-gate `attend=None`: **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`max_abs_logit_drift = 0.0`).

| Arm (`n = 32` Homonym Margin Trials, threshold `> +0.05`) | Pass Rate (`W95`, `CP95`) | Mean Cosine Margin | Live `2.9B` Readout (`n = 8`) |
| :--- | :--- | ---: | :--- |
| `arm0_unsteered_ambiguous` | **`4/32`** (`12.50%`; W95 `[4.97%, 28.07%]`; CP95 `[3.51%, 28.99%]`) | `-0.4937` | Reference baseline |
| `arm1_random_ortho_control` | **`4/32`** (`12.50%`; W95 `[4.97%, 28.07%]`; CP95 `[3.51%, 28.99%]`) | `-0.5355` | Negative control |
| **`arm2_entity_attend_pin`** (no Procrustes) | **`4/32`** (`12.50%`; W95 `[4.97%, 28.07%]`; CP95 `[3.51%, 28.99%]`) | **`-0.3827`** | `KL 0.18906` (max `0.42522`), Top-1 **`3/8` (`37.50%`)** |

**Honest Interpretation (`NR #1`):** The mean cosine margin increases by **`+0.1110`** to **`-0.3827`** (vs unsteered `-0.4937` and random-orthogonal `-0.5355`, `+0.1528`; no paired continuous-margin CI or entity-level test is archived), remaining below `+0.05`; only **`4/32` individual trials exceed the threshold, identical to both controls** (`H1/H2: p_Holm,8 = 1.0000`, `FI=0`), and live uncalibrated `2.9B` Top-1 drops to **`3/8` (`CP95 [8.52%, 75.51%]`)**. Closed-form Procrustes `Q ∈ O(64)` key-to-receptance alignment (`fit_key_to_receptance_procrustes_np`) is a **proposed calibration method** pending target-model evaluation.

---

## 3. Module 2 — `3D Chromatin TAD` Torus Loops (`31.50×` Gauge & Exact `Q14.18` Parity)

Evaluated `tools/arkon_dna_3d_tad_torus_loops.py` on an `8×8` periodic torus (`64` heads) with `CanonicalO8WormholeGauge` fitted across `[P=24, L=32, 64, 8]` boundary streams (`n_sweeps = 6`, *harness-derived in `scripts/215`*). *Nominal-independence caveat: `n = 32` antipodal trials share one fitted synthetic gauge instance.*

- **Gauge & Operator Diagnostics:** Serialized `FP16` gauge **`262,144 B` (`256.0 KiB`)** vs `8,257,536 B` (`7.88 MiB`) unfactored pairwise = **`31.50×`** compression (`orth error = 3.58e-07`, `512`-triangle Wilson holonomy error `9.26e-07`, `||M||_2 = 1.0`).
- **Cross-ISA `Q14.18` Determinism:** Exact `SHA-256` match (`Win11 ARM64 == Linux x86_64`): `b6db3ccb2ff937cb604d8ef495991a4e0f5c7129c68bf3a47dc6f14bbf646c45` (shape `[64, 8]`).

| Antipodal `d_torus = 8` 1-Hop Arm (`n = 32` seeds) | Pass Rate (`W95`, `CP95`) | Mean Aligned Arrival | Max Intermediate Bleed |
| :--- | :--- | ---: | ---: |
| `arm0_flat_2d_1hop` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `0.0` | — |
| `arm1_random_chord_1hop` | **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) | `0.0` | — |
| **`arm2_ctcf_3d_tad_1hop`** | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) | **`0.25`** | **`0.0`** |

Closed null-gate (`n = 32`): **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) (`max_abs_drift = 0.0`). Uniform+jitter WKV state detector false-open check (`n = 32`, synthetic, *jitter construction in `scripts/215`*): **`0/32`** (`0.00%`; W95 `[0.00%, 10.72%]`; CP95 `[0.00%, 10.89%]`) (`0` false opens; live-LLM state false-open rate remains untested).

---

## 4. Module 3 — Dynamic Attention Focus (`Laser ↔ Panorama`, `0` `13`-gram Overlap, `NR #3`)

Evaluated `tools/arkon_attention_focus.py` across `12` near-homonym public code scopes (*shared `12`-char prefix, harness-derived*), `16` `<think>` Panorama prompts, `16` AST-slot Laser prompts, and `16` unrelated Zero-Harm prompts (`corpus_13gram_overlap = 0`). *Nominal-independence caveat: template-structured prompt sets are fixed synthetic fixtures.*

| Probe / Arm | Result (`ROUND_HALF_UP`, `W95`, `CP95`) | Notes |
| :--- | :--- | :--- |
| `arm0_always_panorama` (`α = 0.0`) | **`16/32`** (`50.00%`; W95 `[33.63%, 66.37%]`; CP95 `[31.89%, 68.11%]`) | Misses all `16` Laser slots |
| `arm1_always_laser` (`α = 1.0`) | **`16/32`** (`50.00%`; W95 `[33.63%, 66.37%]`; CP95 `[31.89%, 68.11%]`) | Misses all `16` Panorama prompts |
| **`arm2_dynamic_alpha`** (`0.1400` / `0.9475`) | **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`) | `H5/H6: p_Holm,8 = 1.53e-04`, `FI=4` |
| Discriminative fine-sketch (`6` homonym pairs) | **`6/6`** pairs `cos < 0.65` | Mean `0.4216`, max `0.5855` |
| Zero-Harm unrelated prompts (`n = 16`) | **`16/16`** (`100.00%`; W95 `[80.64%, 100.00%]`; CP95 `[79.41%, 100.00%]`) | Exact `max_abs_logit_drift = 0.0` |
| **Pure-suffix Top-1 (`always_panorama`, `NR #3`)** | **`0/12`** (`0.00%`; W95 `[0.00%, 24.25%]`; CP95 `[0.00%, 26.46%]`) | Shared `"return "` suffix w/o live `q_state` |
| **Pure-suffix Top-1 (`always_laser`, `NR #3`)** | **`0/12`** (`0.00%`; W95 `[0.00%, 24.25%]`; CP95 `[0.00%, 26.46%]`) | Separate `n = 12` arm (not pooled `2×12`) |

---

## 5. Module 4 — Live `RWKV7-G1n-2.9B` Looped Autopilot & Surprise Write Gate (`NR #2`)

Evaluated `tools/arkon_looped_autopilot.py` on live `RWKV7-G1n-2.9B` (`Core L12..L23 = 12` layers, `37.5%` depth; `32` routine Python tokens + `32` hard math/logic tokens). Woodbury bridge calibration ran in **`178.13 ms`** (`β = 0.0` max diff = `0.0`). Injecting the bridge at `L11` (`β = 0.16`, *harness-derived*) using real causal pass-1 `h23` *(harness-derived: `cap_h[22][:n_br]` in `scripts/215`)* across `n = 24` hard-prompt tokens gave `mean KL = 0.03715 nats` (`max = 0.20363`) and **`23/24`** (`95.83%`; W95 `[79.76%, 99.26%]`; CP95 `[78.88%, 99.89%]`).

- **Continuous Surprise Signal:** Mean `e_t` rises from **`1.4256`** (routine) to **`2.0142`** (hard, **`+0.5886`** gap). Surprise weighting increases `compute_memory_write_snr_np` SNR (ratio of mean write weight on target/hard tokens over mean write weight across all tokens, *source-derived in `arkon_looped_autopilot.py`*) from **`1.0`** (uniform `1.0`) to **`1.5007`** (**`+50.07%`**).
- **Threshold Transfer Bottleneck (`NR #2` — distinct from `H7`):** Applying `7.2B`-default thresholds (`tau_err = 0.62`, `ema_init = 0.42`, *harness/source-derived in `scripts/215`, not serialized in JSON*) to `2.9B` acts as a performance bottleneck: `routine_autopilot_m1` = **`3/32`** (`9.38%`; W95 `[3.24%, 24.22%]`; CP95 `[1.98%, 25.02%]`), `hard_deep_think_mge2` = **`32/32`** (`100.00%`; W95 `[89.28%, 100.00%]`; CP95 `[89.11%, 100.00%]`), pooled `S_proc` = **`3/64 = 4.69%`**, `mean_core_passes = 2.875`, **layer-pass-based FLOP estimate = `1 + (2.875 - 1) × (12 / 32) = 1.7031×`** (`+70.31%`, **not** measured GPU FLOPs or latency).
- **Holm Entry `H7` (`gate_accuracy_vs_always_write_n64`):** Binary surprise-gate accuracy vs always-write baseline on pooled `n = 64` tokens: **`35/64`** (`54.69%`; W95 `[42.57%, 66.27%]`; CP95 `[41.75%, 67.18%]`) vs **`32/64`** (`50.00%`; W95 `[38.10%, 61.90%]`; CP95 `[37.23%, 62.77%]`) (`b=3, c=0, p_exact = 0.2500, p_Holm,8 = 0.7500, FI=0`). *Nominal-independence caveat: within-prompt token correlation is unmodeled.*

---

## 6. Module 5 — Closed-Form Block Woodbury `Plastic ChannelMix` (`M = 64` Modules)

Evaluated `tools/arkon_channelmix_woodbury.py` (`4` layers `[13, 16, 24, 32]`, `K = 640`, `λ = 0.18`, `BF16` storage, orthonormal rank-8 `Q_master` `[r, C]`, `4` rows/module, `12` active cols/row — *hyperparameters harness-derived in `scripts/215`*) across `M = 64` synthetic sparse `ReLU²` module observation blocks plus `4` surgical `v1 -> v2` module updates. *Nominal-independence caveat: all `n = 64` layer-16 queries come from one jointly fitted Gram system.*

- **Exact Properties & Speed:** Win11 ARM64 == Linux x86_64 `BF16` round-trip `SHA-256`: `528b26dc1b01e8ffe24c4dd202c1f78d38689ddf0f074bbf842d42c45337dafb`; `2.9B` passport `13,107,200 B` (`12.50 MiB`), `7.2B` passport `20,971,520 B` (`20.00 MiB`); full `64`-module solve **`539.04 ms`**, surgical `4`-module `v1 -> v2` update **`330.79 ms`**; **permutation invariance max diff = `0.0`**; **surgical downdate vs full scratch resolve max diff = `7.45e-09`**; `FP32` QR orthogonality max dot **`4.30e-07`**; **observed `BF16`-expanded maximum orthogonality error `0.001773`** (`NR #4`, not a universal numerical floor).

| Layer-16 Recall Arm (`n = 64` synthetic module queries, `cos > 0.70`) | Pass Rate (`W95`, `CP95`) | Mean Cos Early-16 | Mean Cos Late-16 |
| :--- | :--- | ---: | ---: |
| `arm0_cold_base` | **`0/64`** (`0.00%`; W95 `[0.00%, 5.66%]`; CP95 `[0.00%, 5.60%]`) | — | — |
| `arm1_widrow_hoff_seq` (1-step online) | **`0/64`** (`0.00%`; W95 `[0.00%, 5.66%]`; CP95 `[0.00%, 5.60%]`) | `0.1485` | `0.192` |
| **`arm2_block_woodbury_exact`** | **`64/64`** (`100.00%`; W95 `[94.34%, 100.00%]`; CP95 `[94.40%, 100.00%]`) | **`0.9901`** | **`0.9915`** |

---

## 7. Fixed `m = 8` Holm–Bonferroni Ledger & Complete Negative Results Summary

All `p_exact` values use the **two-sided exact McNemar binomial test** (e.g., for `(32, 0)`: `2 × 2^(-32) = 4.66e-10`; multiplied by step-down Holm factor `7` at tied rank 2/3 -> `3.26e-09`). One-directional superiority Fragility Index (`FI`): smallest `r ≥ 0` flipping `(b - r, c + r)` so **unadjusted** two-sided exact McNemar `p ≥ 0.05` (`0` when `b ≤ c` or `p ≥ 0.05`). *Holm controls family-wise error under arbitrary dependence between valid constituent tests; within-fixture clustering may compromise the nominal validity of the individual tests (`M1` 4 phrasings/entity, `M2` shared gauge, `M4` within-prompt tokens, `M5` jointly fitted Gram).*

| Hypothesis ID | `n` | `(b, c)` | Two-Sided Exact `p` | `p_Holm,8` | `FI` *(unadj.)* |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `H1_m1_pin_vs_unsteered_n32` | `32` | `(0, 0)` | `1.0000` | **`1.0000`** | `0` |
| `H2_m1_pin_vs_random_ortho_n32` | `32` | `(0, 0)` | `1.0000` | **`1.0000`** | `0` |
| `H3_m2_tad_vs_flat2d_n32` | `32` | `(32, 0)` | `4.66e-10` | **`3.26e-09`** | `10` |
| `H4_m2_tad_vs_random_chord_n32` | `32` | `(32, 0)` | `4.66e-10` | **`3.26e-09`** | `10` |
| `H5_m3_dyn_focus_vs_always_pan_n32` | `32` | `(16, 0)` | `3.05e-05` | **`1.53e-04`** | `4` |
| `H6_m3_dyn_focus_vs_always_laser_n32` | `32` | `(16, 0)` | `3.05e-05` | **`1.53e-04`** | `4` |
| `H7_m4_surprise_gate_vs_always_write_n64` | `64` | `(3, 0)` | `0.2500` | **`0.7500`** | `0` |
| `H8_m5_block_woodbury_vs_widrow_hoff_n64` | `64` | `(64, 0)` | `1.08e-19` | **`8.67e-19`** | `24` |

| ID | Subsystem | Honest Negative Result / Scope Boundary |
| :--- | :--- | :--- |
| **`NR #1`** | Module 1 `Entity Sight` | Without Procrustes, mean margin increases by `+0.1110` to `-0.3827` (remaining `< +0.05`); only `4/32` individual trials exceed `+0.05`, identical to both controls (`H1/H2: p_Holm,8 = 1.0000`); live Top-1 drops to `3/8` (`KL 0.18906 nats`). Procrustes `Q ∈ O(64)` is a proposed calibration method. |
| **`NR #2`** | Module 4 `Autopilot` | `7.2B`-default thresholds (`tau_err=0.62`, `ema_init=0.42`, harness-derived) act as a bottleneck below `2.9B` routine `e_t` (`1.4256`): `3/32` autopilot (`3/64 = 4.69% S_proc`, `1.7031×` layer-pass FLOP estimate). Separate binary `H7` (`35/64 vs 32/64`): `p_Holm,8 = 0.7500`. |
| **`NR #3`** | Module 3 `Focus` | Pure byte-suffix Top-1 lookup on shared `"return "` tails without live `WKV-7` `q_state` guidance scores **`0/12` in `always_panorama` and separately `0/12` in `always_laser`**. |
| **`NR #4`** | Module 5 `ChannelMix` | Observed `BF16`-expanded maximum QR orthogonality error is `0.001773` (`FP32: 4.30e-7`, not a universal floor); evaluation uses synthetic sparse `ReLU²` module blocks rather than end-to-end text tokens. |
| **`NR #5`** | `hal_q14_18.c` CI Fix | Colab `GCC 13.3.0` returned `orig_x86_rc = 0` (`orig_aarch64_rc` not compiled/recorded); `0` regex hits are not an exhaustive runtime FP proof; GitHub Actions `ubuntu-latest` confirmation remains pending post-push. |

---

## 8. 64-Hex `SHA-256` Provenance, Cost & Prior Series Disclosure

Hashes for modules, C11 files, checkpoint, `.arkdb`, and cross-ISA fixtures are recorded inside the immutable clean-room JSON; hashes labeled *(external manifest)* are computed at compilation time and archived in `SHA256SUMS_v1.0.16_paper12.txt`. Exact 64-hex length of `rep_sha` verified programmatically (`len = 64`).

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `tools/arkon_alphabet_rosa.py` | `42e1181d04372c7fe522e9b7685d8d891d3022b625a607ff7ef4ac18e2ba6a76` |
| `tools/arkon_attention_focus.py` | `456b3b555b9057d4b20fa3fcfcde50ee9d8a48dc09d5e45c40db00e67e3aed76` |
| `tools/arkon_channelmix_woodbury.py` | `6f24456358bf7433dfe3d0c99f0bfe836f839d34a8f58d1e5df63ff2e407b7a7` |
| `tools/arkon_dna_3d_tad_torus_loops.py` | `c08a95fb045333681d38338eefc8519464fb824b4d942f352b4471fd98a747ab` |
| `tools/arkon_entity_attend_sight.py` | `dd8a5fbe6ceb08cb0c7b296f50180dccfc2b4bbc8b23c3fafbb9fa3f58f4f415` |
| `tools/arkon_looped_autopilot.py` | `51efbc50d7495cbffa8161c89db98e4fbb99825a8073d8b49cc3fac9c8eafa20` |
| `tools/arkon_qwen35_kda_surgery.py` | `871c2aaf385b1a4627d604e884633d96ac0e61baa43370c8169ca09abb3574ca` |
| `tools/arkon_state_guided_rosa.py` | `69cc22825ccbb52c5c02849e8eb29345703a0c740dcd76dc662832adc1725cf3` |
| `tools/arkon_woodbury_crystallizer.py` | `b9950f4cd71ed4e1b476c7a5deb4ac6aa8e8c83113a1cbc60572bdb6ca48946b` |
| `arkond/src/hal_q14_18.c (orig pre-fix)` | `08a262b2ad34131d040584f7b0ec86960bb539e91d74d4a85a01669174400bc2` |
| `arkond/src/hal_q14_18.c (patched v1.0.16)` | `2faa12013cdd0e2dbc6ef5f29d4b8d2fe6e4e49137d7213a500695dd15ca914a` |
| `RWKV7-G1n-2.9B (.pth)` | `2dc721a74989fd7944a3844436d9ba060b372e42c885b9778663365535904b32` |
| `Module 1 .arkdb WKV State (before == after)` | `91144f14cc2c47eaa7102deb436d5734ebfdbb8f3fce1c7cc6aef3f3b52cbdfa` |
| `Module 2 Q14.18 TAD Step (Win11==Linux)` | `b6db3ccb2ff937cb604d8ef495991a4e0f5c7129c68bf3a47dc6f14bbf646c45` |
| `Module 5 BF16 Round-Trip (Win11==Linux)` | `528b26dc1b01e8ffe24c4dd202c1f78d38689ddf0f074bbf842d42c45337dafb` |
| `scripts/215_run_v1016_cleanroom_verification.py (external manifest)` | `433a78d2353f1ae96cff5da75db9ec0ae8070bed0cfae1bf9522cd9a08ca6958` |
| `results/arkon_v1_0_16_control_memory_readout_cleanroom_report.json (2-space LF)` | `0772edca944e2b10af890b1b607a0df9d674ee3f89e7f7bd0e5d1765de0c4a45` |
| `results/sprint3_live/arkon_v1_0_16_paper12_exact_ci_audit.json (external manifest)` | `7c51d353831159aa78a50c767c31d1f2ec820ba607c5f5a99eb577cca4f7d942` |

- **Total project spend (author disclosure, not measured from JSON):** **`$350` all-time** — `100%` spent strictly on `AI Pro` and `AI Ultra` subscriptions (`AI Ultra` purchased `2026-12-13`, two days before the initial `2026-12-15` release) to accelerate development and release auditing (all work could also be built on free-tier models at slower turnaround). On **`2026-12-18`** (author-reported account event; not independently verifiable from the clean-room JSON), Google unilaterally revoked the paid `AI Ultra` subscription, slowing subsequent release cadence. **`$0`** dedicated server rentals, **`$0`** paid hosting/advertising, **`$0`** external VC — 100% self-funded.
- **Prior Preprints in Series (`#1–#11`, self-deposited CERN Zenodo, not journal/conference peer-reviewed):** `#1–25321036`, `#2–25321394`, `#3–25367892`, `#4–25373011`, `#5–25380821`, `#6–25392895`, `#7–25401816`, `#8–25408520`, `#9–25422380`, `#10–25441910`, `#11–25477375` (`Concept: 25477374`).
- **References:** (1) Peng et al., *RWKV-7 "Goose"*, `arXiv:2503.14456` (2025); (2) Mu & Viswanath, *All-but-the-Top*, `arXiv:1702.01417` (2018); (3) Lieberman-Aiden et al., *Science* 326:289–293 (2009); (4) Mantush, *Arkon / OMRI Series `#1–#11`*, CERN Zenodo (2026).
