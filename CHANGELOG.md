# Changelog — Arkon (`Ark-On` · `a-rk-on`)

All notable releases, architectural changes, external audit fixes, and reproducible benchmarks are recorded in this file. Commit history and versioned releases are permanently archived on GitHub (`https://github.com/a-rk-on/arkon/releases`) and CERN Zenodo (`10.5281/zenodo.25249567`).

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
