# Changelog — Arkon (`Ark-On` · `a-rk-on`)

All notable releases, architectural changes, external audit fixes, and reproducible benchmarks are recorded in this file. Commit history and versioned releases are permanently archived on GitHub (`https://github.com/a-rk-on/arkon/releases`) and CERN Zenodo (`10.5281/zenodo.25266761`).

---

## [1.0.8] — 2026-12-18 UTC (`Arkon v1.0.8 Addressable, Reversible & Epistemic Memory Ark + Flagship Systems Paper #4`)

- **Tier `L0` — Live `WKV-7` Recurrent State Un-Reader (`tpu_pallas_wkv7/arkon_wkv7_unreader.py`):** Exact right-acting DPLR affine monoid $(\Phi_m, \Delta_m)$, globally $C^\infty$-smooth Sherman–Morrison inverse, `float64` SVD Tikhonov spectral tail un-reader (`0` stored state snapshot; `16`-token poisoned continuation `KL` reduced `1.7571 -> 1.3348` nats, canary probability `0.17775 -> 0.00108` on 32-layer `RWKV7-G1n-2.9B`), plus `Arm 3a` (`FP32` log-decay light subspace summary) and `Arm 3b` exact monoid middle-document excision.
- **Tiers `L1–L3` — Reversible Zero-KV Document Ark (`arkon_document_ark.py`, `arkon_arkmem_v2.py`, `arkon_arkmem_layer.py`, `arkon_rns_substrates_and_l0_l3.py`):** `ROSA-256` byte Suffix Automaton (`929` length-preserving UTF-8 lower-fold pairs, `\x00` boundary guard, `O(N_rem)` wash rebuild), Split-A calibrated `Q14.18` `256×256 = 65,536` Product-Key `ABTT + Hopfield + Null-Gate` router, `512`-shard keyed-`BLAKE2b` Gödel Prime-Product + `Q14.18` Phasor cartridge (`20/20` `SHA-256(washed) == SHA-256(never_inserted)`), `4,097`-pt `Q24` Decimal Sine LUT (`0 LSB` drift after `100,000`-step geodesic walk), `BLAKE2b-512` stream-encrypted `0-RAM pread`, and per-slot `256`-bit key crypto-shredding (`100.00%` exact-quote recall, `50.50%` zero-ID paraphrase recall, `80.00%` OOD abstention, `7/7` bit-exact `Windows 11 ARM64 == Linux x86_64` golden `SHA-256` digests).
- **Pure-Integer `Q14.18` Epistemic Gate (`arkon_epistemic_decision.py`):** Jøsang Subjective-Logic Binomial Opinion `(b, d, u, a)` + Conflict Mass + `1,025`-entry `Q30->Q18` `ln_q18` (`<= 1 LSB`) Decay-LLR gate (`100.00%` held-out 3-way accuracy on `N=240`, `AURC = 0.00000`).
- **Self-Deposited CERN Zenodo Systems Preprint #4 (`docs/Arkon_Paper4_Addressable_Washable_Epistemic_Memory.md` + PDF + LaTeX (CERN Zenodo Preprint DOI: 10.5281/zenodo.25373011)):** Programmatic zero-drift manuscript with 16 upfront negative results and clean-room Dual-ISA + `Tesla T4` benchmark report.

## [1.0.7] — 2026-12-17 UTC (`Arkon v1.0.7 Tri-Engine Execution Suite & Flagship Systems Paper #3`)

- **Updated Project Motto (`v1.0.7`):** Updated official motto across header, website, manifests, and papers to **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**.
- **Engine I — `arkond v1.0.7` (`arkond/`, `arkond-linux-x86_64` & `arkond-linux-aarch64`):** Upgraded with `_Static_assert` LUT/ashr64 bounds, 128-bit `arkon_i128` UB-free accumulators, persistent `POSIX + Win32` worker pool (`2.48×` `ReLU²` zero-skip speedup on `7.2B` `ChannelMix` tile with `0` differing bits), HTTP `--dir` path-traversal & `<= 16 MiB` limit, pure-integer `CountSketch` in `rosa256.rs`, dynamic `D ∈ {64, 128}`, and built-in zero-Python `arkond --generate` (`15.29 tok/s` median `0.1B` decode = `2.929×` over `v1.0.5`, `2.81×` over `PyTorch CPU FP32` with `0` floats, `0 / 4,063,232` differing bits across `x86_64` & `ARM64`).
- **Engine II — `mojo_wkv7 v2.0.0` (`mojo_wkv7/`, `Mojo 1.2.0 + MAX 26.7.0`):** Open-sourced single-source SIMT/SIMD `wkv7_ops.mojo` (`1.25–2.50 KiB` `AddressSpace.SHARED`, `1×` SFU/channel, `1.445×` faster than `OpenAI Triton 3.8.0` at `Arkon-Zero D=128, T=512` on `Tesla T4`, `max |y_GPU - y_CPU| ≤ 4.77e-7`), `RWKV7MojoRunner` (`2.120 ms` live `CUDAGraph` `MiSS r=64` hot-swap on 32-layer `2.9B`), and `359.98 KiB` zero-Python native CPU binary (`rwkv7_native_cpu.mojo`).
- **Engine III — `tpu_pallas_wkv7 v2.0.0` (`tpu_pallas_wkv7/`, `JAX Mosaic TPU Pallas`):** Open-sourced clean VMEM + `128 × 128` systolic `MXU` engine verified on 1-chip `Google Cloud TPU v5e-1` (`shard_map` `TP = 2..8` code-implemented) with unclamped `Liquid dt` default (`clamp_w=None`), `exact_schur_doubling_inverse_mxu`, `(8, 128)`-aligned `O(T)` VMEM writes, native `1-to-1` `[128, 128]` `rwkv7_pallas_vmem_d128`, `BF16 / W8A16 / W4A16` quantization, and `0.00013 ms` host PyTree `MiSS` pointer swap (`34.451 ms` step 1, `0 ms` XLA recompile).
- **Self-Deposited CERN Zenodo Systems Preprint #3 (`docs/Arkon_Paper3_Tri_Engine_Architecture.md` + PDF + LaTeX (CERN Zenodo Preprint DOI: 10.5281/zenodo.25367892)):** Unified Tri-Engine architectural analysis, master supported hardware/ISA/OS matrix, clean-room JSON reports, 14 upfront negative results, and explicit `13.12.2026` `AI Ultra` (`$350` total) transparency disclosure.

## [1.0.6] — 2026-12-17 UTC (`Modular OMRI v1.0.6 + Tesla T4 5-Architecture Verification + DOI & Preprint Transparency`)

- **Modular `OMRI (Open LLM MRI) v1.0.6` Suite (`22` Python modules, `pip install omri==1.0.6`):** Closed all `43/43` code & statistical findings from the 11-LLM Consilium audit (`ModelSession` single VRAM load, end-to-end `nf4_fp16` `BitsAndBytesConfig` with pre-quantization FP32 `safetensors` SVD, universal `transformers 5.x` `DynamicCache` / `StaticCache` / `SlidingWindow` / Hybrid `Mamba-2` / `MLA` `CacheAdapter` & zero-drift `VerifiedSnapshot`, `SplitRegistry` zero-leakage prompt splits, `policy_mask_sha256` `DEGENERATE_BASELINE` canary, strict `allow_nan=False` `RFC-8259` JSON + `--out-npz` raw probe arrays). Byte-exact `v1.0.5` paper reproduction scripts preserved in `tools/repro_v1_0_5/`.
- **Six New `OMRI v1.0.6` Capabilities Verified on `Tesla T4` (`5/5` Architectures PASS):** `--emit-kivi-config` (zero-cost rank-$d$ `b_K` table & outlier-companded `pair_gamma` query fold), `--rate-distortion` (Lagrangian Pareto KV allocator), `--verify-slim-recipe` (distribution-free `Split-Conformal` & `Clopper-Pearson` closed-loop certificate), `--task-kernel` (non-ceiling $K_{\text{task}}(\Delta \mid q, M=16)$, `r = +0.9173`), `--mla-moe` (`DeepSeek MLA` + `Sparse MoE Router MRI`), `--mode diff` (`Diff v2` Silent Long-Context Lobotomy Detector), and `--out-html` (zero-CDN offline `HTML5/SVG` MRI Atlas).
- **Public DOI Registry & Preprint Status Clarity:** Added explicit `Concept DOI` vs `Pinned Version DOI` vs `Preprint DOI` registry table, clarified that both CERN Zenodo papers (`10.5281/zenodo.25321036`, `10.5281/zenodo.25321394`) are self-deposited scientific preprints audited across 4 rounds by an 11-LLM Consilium (not journal/conference peer-reviewed), added plain-language `Engine (Arkon) vs MRI Scanner (OMRI)` introduction, and added versionless paper aliases (`docs/OMRI_Paper1_Layer_MRI.md`, `docs/OMRI_KV_Paper2_Live_Cache_MRI.md`).

## [1.0.5] — 2026-12-17 UTC (`Unified Arkon v1.0.5 + OMRI / OMRI-KV v1.0.5`)

- **Dual-ISA Zero-Float `arkond` (`x86_64` & `ARM64`) + Two Self-Deposited CERN Zenodo Preprints (`OMRI` `10.5281/zenodo.25321036` & `OMRI-KV` `10.5281/zenodo.25321394`).**

## [1.0.4] — 2026-12-16

### Added (Full 32-Layer `RWKV7-G1n-7.2B` Execution on Zero-Float C11 `arkond` + Public `7.2B .arkhal` + Full `Arkon-Zero` Duel Code, Shards & Weights)
- **End-to-End 32-Layer `RWKV7-G1n-7.2B` (`7,199,141,888` Params) on Compiled Zero-Float C11 `arkond` (`benchmarks/results/v1_0_4_7b2_arkond_and_duel_repro.json`):**
  - Upgraded `arkond/src/hal_q14_18.c` (`0` floating-point instructions in `objdump -d`) with **layer-major 64-token windowed execution, 16-token tiled `INT8` `GEMM`, and 128B cache-line-aligned POSIX `pthread` column-striping** (`< 75 MiB` total heap + state RAM), plus low-RAM (`< 2.0 GiB` Host RAM) `mmap` streaming `.pth → .arkhal` export in [`tools/export_rwkv7_to_arkhal.py`](tools/export_rwkv7_to_arkhal.py) and stateful `O(1)` CLI chat in [`tools/run_arkond_chat.py`](tools/run_arkond_chat.py).
  - Exported and published all **32 layers** of official `BlinkDL/rwkv7-g1` (`rwkv7-g1n-7.2b-20261212-ctx65536.pth`) to Hugging Face ([`rwkv7_g1n_7b2_q1418.arkhal`](https://huggingface.co/a-rk-on/arkon/blob/main/rwkv7_g1n_7b2_q1418.arkhal), `6.6 GiB / 7,086,704,704 B`, `SHA-256: eb1b3c3602f7a9be1c0b746bbbc7202689c51bcd038455d0a7b335097610e144`).
  - **32-Layer `268,435,456`-Bit Determinism Proof (`T = 33` odd non-power-of-2 length):** **`0` differing state bits** and **`0` differing output bits** across `ARKON_THREADS=1 skip=0` (dense), `ARKON_THREADS=1 skip=1` (`ReLU²` exact zero-skip), and multi-thread `pthread` execution (`SHA-256: 21ad496381789009d8d9bcb9c56e0d807feba48542df01228d94ce2a8d61cbe1`).
  - **Multi-Domain `5 × 64 = 320`-Token Numerical Parity vs. Exact IEEE `PyTorch FP32` on Full 32-Layer `7.2B`:** Pooled Top-1 agreement = **`310 / 320 (96.88%)`** (`Wilson 95% CI: [94.34, 98.29]`, per-domain `mean ± std = 96.88% ± 1.11%`), Top-5 recall = **`320 / 320 (100.0%)`** (`95% CI: [98.81, 100.0]`), 32-layer hidden cosine = **`0.999216`**, 65,536-vocab logit cosine = **`0.999977`**, mean `KL = 0.002482`, empirical 32-layer FFN `ReLU²` sparsity = **`88.73%`**, **`0 / 167,772,160` (`0.0%`)** `relu2_cap250` hits (`max ReLU² = 97.9686`), **`0 / 131,072`** unit-snap decay channels, and 4 verified side-by-side 32-layer `7.2B` greedy text generations via `arkond --serve`.
- **Complete Public Reproducibility Package for the From-Scratch `Arkon-Zero` 3-Way Iso-FLOPs Knockout Duel (`160.16` vs `219.85` vs `276.53` PPL):**
  - Committed standalone training script [`benchmarks/reproduce_arkon_zero_3way_duel.py`](benchmarks/reproduce_arkon_zero_3way_duel.py) and fast checkpoint verifier [`benchmarks/verify_arkon_zero_duel_checkpoint.py`](benchmarks/verify_arkon_zero_duel_checkpoint.py).
  - Published the trained native duel checkpoint ([`arkon_zero_duel_native_weights.pt`](https://huggingface.co/a-rk-on/arkon/blob/main/arkon_zero_duel_native_weights.pt), `285.06 MiB`, `SHA-256: 6c226f53d59b3f5cd1778e150af982a2fe11d96a9f56b25289cb0fd028a6375c`) AND all **5 clean pre-tokenized open-corpus `uint16` shards** (`568,818,656` tokens, `1.06 GiB` in [`duel_shards_v1/`](https://huggingface.co/a-rk-on/arkon/tree/main/duel_shards_v1) with exact upstream Hugging Face provenance and `SHA-256` manifest) so anyone can verify `160.16` PPL in `< 20 s` or re-run the entire 3-way duel from `step = 0` without any external account.
- **Plain-Mathematics Module Glossary ([`docs/module_map.md`](docs/module_map.md)):** Documented exact coding-theory ($\mathrm{GF}(2^{23}-15)$ syndrome sketches, `CRC32`, rank-1 localization) and linear-algebra definitions for all 60 modules in `python/arkon/`.

### Fixed
- **`arkond` Version Reporting, Unclamped Step-0 `3.0B` PPL & Live Mirror URLs:**
  - Replaced hardcoded `"1.0.0"` in `arkond` `/v1/health` and `--help` with `env!("CARGO_PKG_VERSION")` (`1.0.4`).
  - Replaced the `min(ce, 15.0)` display clamp (`e^15 = 3,269,017.37`) at Step 0 in `arkon_zero_3b_session1_genesis_report.json` with exact unclamped `exp(raw_ce)` (`10.44M–12.32M`) and separated `staged_open_corpus_pool_tokens = 568,818,656` from `tokens_trained_in_session1 = 325,632`.
  - Replaced `a-rk-on.gitlab.io` (`HTTP 403`) with verified `200 OK` live website mirror `https://a-rk-0n.github.io` (keeping `https://gitlab.com/a-rk-on/arkon` as source mirror) and documented classic Wilson `95% CI` + `Mean PPL = exp(mean(CE_i))` conventions in [`docs/numerics.md`](docs/numerics.md).

---

## [1.0.3] — 2026-12-16

### Added (From-Scratch `Arkon-Zero` Iso-FLOPs 3-Way Knockout Duel, Live `3.0B` Pretraining Telemetry & `N=30` Post-Hoc NIAH)
- **Controlled 3-Way Iso-FLOPs / Iso-Data From-Scratch Knockout Duel (`benchmarks/results/arkon_zero_3way_iso_flops_knockout_duel_report.json`):**
  - Trained `Vanilla Transformer` (`25.70M` active non-emb params), `Vanilla RWKV-7` (`23.93M` active non-emb params), and native **`Arkon-Zero`** (`24.37M` active non-emb params, `0` foreign weights, `0%` domain contamination, MRI-Pyramid `64×64 → 128×128 → 256×256` + `SO(8)` 2D Torus + Liquid `Δt` + Aux-Loss-Free Top-2 Sparse MoE + `Conv1D k=4` + Native `Q14.18` QAT + State-Guided `ROSA-256` Socket) on **`5,529,600` identical clean tokens** (`code_py`, `en_edu`, `math`, `ru_wiki`).
  - Held-out Mean Perplexity: **`Arkon-Zero = 160.16`** (`165.54` pure neural spine with `ROSA OFF`) vs. `Vanilla RWKV-7 = 219.85` (**`-27.2%` PPL**) and `Vanilla Transformer = 276.53` (**`-42.1%` PPL**, including `2.62×` lower PPL on Russian, `1.67×` on Python, `1.58×` on Math), with `99.71%` (`1,021 / 1,024`) `Q14.18` C11 Top-1 parity and `0.000%` `cap250` saturation, plus full reporting of early-stage `2,048`-token out-of-length passkey (`0/60`) and origin-gate tuning boundaries.
- **Native Flagship `Arkon-Zero-3.0B-A1.1B` From-Scratch Pretraining Genesis (`benchmarks/results/arkon_zero_3b_session1_genesis_report.json`):**
  - Published architectural specification and Session-1 telemetry for native **`3,000,608,260`-parameter** (`1,087,999,492` active non-embedding, `10.0312 MiB` `BF16` `.arkdb` state, `0 B` KV-cache) from-scratch pretraining on `568.8M` clean open tokens (cryptographic Step-0 Genesis `SHA-256: e31dc876886e49e705b9e37562bc2b8c354198bfc8dbd529097d85000f042917`).
- **Full `N = 30` Unprimed Post-Hoc `16,384`-Token `Passkey NIAH` (`16K Document → Question at End`) & Multi-Query `ROSA-256` Amortization:**
  - Replaced the `v1.0.1` `N = 3` unanchored post-hoc probe (`1/3`) with a full `N = 30` (`5 depths × 6 trials`) anchored post-hoc evaluation: on a single salient 16K archive entry, `Plain RWKV-7 (Doc → Question)` scored **`30/30 (100.0%)`** (`95% CI: [88.65, 100.0]`) alongside `System-Level RAG (ROSA-256 → RWKV-7)` **`30/30 (100.0%)`** (median Python index build `158.55 ms`, median `O(|q|)` walk `100.5 µs`). On multi-key logs (`25` competing signatures, `Q = 1..1,000` queries), `ROSA-256` delivers `127×–135×` faster query walks than unindexed sliding LCS and `14.8×` end-to-end speedup including Python build time at `Q = 1,000` (`153.2 ms` vs. `2,267.6 ms`).
- **`1,024`-Token Real Multi-Domain Corpus Audit & `relu2_q16_cap250` Binding Rate on Compiled C11 `arkond` (`F3 & F4`):**
  - Expanded 12-layer official `BlinkDL/rwkv7-g1d-0.1b` C11 `arkond` parity from a 22-token probe to **`1,024` real multi-domain tokens**: **`0` differing bits** (`C11 skip=0 == C11 skip=1 == Python int64`), **`1012/1024 (98.83%)`** Top-1 agreement (`95% CI: [97.96, 99.33]`), **`1024/1024 (100.0%)`** Top-5 recall, mean `KL = 0.000949`, and **`0 / 37,748,736` (`0.0%`)** `relu2_cap250` binding events (`max ReLU² = 104.6348`).

### Fixed
- **Uncached Cold `Prefill tok/s`, Wall-Clock `TTFT (ms)` & Symmetric Single-Slot `VRAM` (`F1` Fix):**
  - Fixed a benchmark harness bug in `v1.0.2` where repeated runs of the identical prompt hit `Ollama / llama.cpp`'s single-slot recurrent prefix cache (`srv prompt_save`), inflating reported median prefill throughput to `238,990 tok/s`. Flushing slot 0 and cache-busting byte 0 on every trial (`assert prompt_eval_count >= 0.80 * target_tokens`) yields true cold `Tesla T4` prefill of **`757.5–848.4 tok/s`** (outpacing `Qwen2.5-7B-Instruct`'s quadratic `775.0 tok/s` cold prefill and `25.97 tok/s` decode at `32K` tokens while using `1,774 MiB` less VRAM: `4,683 MiB` vs. `6,457 MiB`!).
- **Decay Inequality Direction, `Q24` Taylor Documentation & 3-Way State Accounting (`F5 & F7`):**
  - Corrected the stationary decay inequality in `README.md` and `docs/numerics.md` (`0.545239 < exp(-exp(-softplus(-wp) - 0.5)) < 1`; `0.511545 <= d < 1` under the `-26214` `Q16` Sherman-Morrison clamp; `Q24` linear LUT + `1 - λ + λ²/2` Taylor branch resolving `1 - d` down to `2^-24`, `τ_max ≈ 16.7M`) and documented exact 3-way `7.2B` state sizes (`16.50 MiB BF16` / `33.00 MiB FP32 llama.cpp` / `34.00 MiB arkond C11` with `32 MiB int32 state_q18 + 2 MiB int64 prev_ln*_q16`).
- **Portable `x86_64` Build, C11 `_Static_assert`, Self-Verifying Demo & CI Zero-Float Gate (`F6 & F8`):**
  - Made portable `x86_64` the default in `arkond/build.rs` (opt-in `ARKON_X86_V3=1`, preventing `SIGILL` on older/virtualized CPUs), added ISO C11 `_Static_assert` on arithmetic right shift and updated header path `arkond/src/hal_q14_18.c`, enforced real `objdump -d` zero-float checks on both `x86_64` and `ARM64` in `.github/workflows/ci.yml`, and upgraded `benchmarks/demo_arkond_e2e_rwkv7_0b1.py` to self-verify `0`-bit diff and `FP32` parity across all 4 prompts.

---

## [1.0.2] — 2026-12-15

### Added & Fixed
- Exported all 12 layers of official `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`) to `.arkhal` (`105.1 MiB`) and verified end-to-end execution on compiled zero-float C11 `arkond` (`81.32%` empirical FFN sparsity).
- Completed full `HumanEval-164` paired evaluation on `Tesla T4` (`RWKV7-G1n-7.2B Q4_K_M`: `107/164 = 65.24%` vs. `Qwen2.5-7B-Instruct Q4_K_M`: `126/164 = 76.83%`), random-sample `GSM8K` (`N=150`: `115/150 = 76.67%`), 10-subject `MMLU` (`N=150`: `82/150 = 54.67%`), forward-primed `Passkey NIAH` (`N=30`), Python `3.10–3.12` compatibility, and `release-manifest.json`.

---

## [1.0.1] — 2026-12-15 (`DOI: 10.5281/zenodo.25248766`)

### Added & Changed
- Added explicit upstream attribution (`NOTICE`, `UPSTREAM.md`) crediting **Bo Peng (`BlinkDL`) & the RWKV Project** (`RWKV-7 "Goose"`, `arXiv:2503.14456`, `Apache-2.0`) and GGUF quantizer `shoumenchougou`, separated 3-backend guarantees, set clean `SYSTEM ""` in `Modelfile`, and launched dual-ISA CI + monochrome Light/Dark bilingual website.

---

## [1.0.0] — 2026-12-15 (`DOI: 10.5281/zenodo.25245858`)

### Added
- Initial open-source (`Apache-2.0`) release of standalone zero-crate `Rust + Portable C11` `Q14.18` daemon `arkond`, `python/arkon` (`59` modules), Ollama distribution (`a-rk-on/arkon`), and Exploratory Negative Results archive.
