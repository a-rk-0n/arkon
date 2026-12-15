# Changelog — Arkon (`Ark-On` · `a-rk-on`)

All notable releases, architectural changes, audit fixes, and empirical benchmark expansions are recorded in this file. Commit history and versioned releases are permanently archived on GitHub (`https://github.com/a-rk-on/arkon/releases`) and CERN Zenodo (`10.5281/zenodo.25248766`).

---

## [1.0.2] — 2026-12-15

### Added (End-to-End Real-Model Integer Execution & Full-Scale GPU Benchmarks)
- **End-to-End Real `RWKV-7` Execution on Zero-Float C11 `arkond` (`tools/export_rwkv7_to_arkhal.py` + `benchmarks/demo_arkond_e2e_rwkv7_0b1.py`):**
  - Exported all 12 layers of official upstream `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`, `Apache-2.0`) to 64-byte-aligned `ARKQ1418` (`.arkhal`, `105.1 MiB`) and executed end-to-end inference through the compiled C11 `arkond` binary.
  - Verified **`0` floating-point instructions** in `objdump -d` of `hal_q14_18.o`, **`0 / 18,874,368` differing recurrent state bits** between C11 `arkond` (`skip_mode=0`), C11 `arkond` (`skip_mode=1` `ReLU²` exact zero-skip, `81.27%` empirical FFN sparsity), and Python `int64` reference, **`0.999565`** 12-layer hidden cosine similarity vs. native PyTorch `FP32` (`95.45%` Top-1 / `100.0%` Top-5 next-token agreement), plus empirical `w0` base decay channel histogram audit.
- **Full `HumanEval-164` (`N = 164 / 164`) + Head-to-Head `Qwen2.5-7B-Instruct Q4_K_M` Baseline on `Tesla T4`:**
  - Replaced the `N = 50` prefix slice with all `164` official HumanEval tasks: `RWKV7-G1n-7.2B Q4_K_M` (`a-rk-on/arkon`) solved **`107 / 164 (65.24%)`** (`95% CI: [57.68, 72.11]`) vs. `Qwen2.5-7B-Instruct Q4_K_M` **`126 / 164 (76.83%)`** (`95% CI: [69.8, 82.63]`) on the exact same `Tesla T4` GPU.
- **Stratified `GSM8K` (`N = 150`, fixed `seed = 20261215`) & 10-Subject `MMLU` (`N = 150`):**
  - `GSM8K` random sample (`N = 150 / 1,319`): **`115 / 150 (76.67%)`** (`95% CI: [69.28, 82.72]`).
  - `MMLU` 10-subject sample (`N = 150`): **`82 / 150 (54.67%)`** (`95% CI: [46.68, 62.42]`), plus `N = 50` `System✿` prefix ablation.
- **Statistically Powered `Passkey NIAH` (`N = 30` at `16,384` tokens, 4 Controlled Arms) & Fixed-`num_ctx = 32768` VRAM Audit:**
  - Verified both causal RNN regimes: forward-primed `Plain RWKV-7` (`Question → 16K Doc`): **`30/30 (100.0%)`** (`8/10` paraphrased) vs. post-hoc unprimed (`16K Doc → Question`: `1/3 = 33.3%`), and `System-Level RAG (ROSA-256 + RWKV-7)`: **`30/30 (100.0%)`** in `56.69 µs` alongside a naive substring linear-scan control and a zero-overlap paraphrased-query lexical-boundary control (`0/30`).
  - Measured `Ollama/llama.cpp` `llama_memory_recurrent` `33.00 MiB` (`FP32`) single-slot state buffer and fixed `num_ctx = 32768` VRAM across `512 → 32,768` tokens (`+38 MiB` total delta on `RWKV-7` vs. `+1,768 MiB` KV-cache growth on `Qwen2.5-7B`), plus 3 real, unedited user dialogues (`temperature = 0.0`).
- **Machine-Verified `release-manifest.json`:** Single source of truth unifying exact byte/GiB/GB sizes and 64-hex `SHA-256` digests across `README.md`, `index.html`, and GitHub Releases.

### Fixed
- **Python `3.10` & `3.11` Compatibility (`pip install arkond`):** Removed 4 PEP-701 backslashes inside `f"..."` expressions (`arkon_disassemble_assemble.py` and `arkon_perpetual_alarm_watchdog.py`) that caused `SyntaxError` on Python `< 3.12`, and added a `Python 3.10 / 3.11 / 3.12` wheel-install & full-import matrix to `.github/workflows/ci.yml`.
- **Package Alias Metadata Sync:** Updated compatibility aliases on PyPI (`pyarkon`, `a-rk-on-engine`) and `crates.io` (`arkon`, `a-rk-on`, `a-rk-0n`) to `v1.0.2` with full upstream `BlinkDL / RWKV-7` attribution, eliminating stale `v1.0.0` descriptions.
- **Documentation & Mobile Website UX (`https://a-rk-on.github.io`):**
  - Moved 1-command `ollama run a-rk-on/arkon` quickstart and clear hardware coverage (desktops, laptops, and `ARM64` edge/mobile via `arkond` / compact models) to the first screen, added 3 real unedited sample dialogues, FAQ, and standard LLM verification notice.
  - Clarified explicitly in both Human and Engineer views that `ROSA-256` and `.arkplug` are standalone developer modules (`arkond` / `python/arkon`) and are not bundled inside stock `ollama run`.
  - Fixed `320px` mobile CSS Grid overflow (`minmax(min(100%, ...), 1fr)`), replaced tiny 3-step SVG with responsive HTML cards, added FOUC-free `<head>` theme/language/hash (`#engineers`) detection, `<noscript>` fallback, OpenGraph tags, and clipboard error fallback.

---

## [1.0.1] — 2026-12-15 (`DOI: 10.5281/zenodo.25248766`)

### Added & Changed
- Added explicit upstream attribution (`NOTICE`, `UPSTREAM.md`) crediting **Bo Peng (`BlinkDL`) & the RWKV Project** (`RWKV-7 "Goose"`, `arXiv:2503.14456`, `RWKV7-G1n-7.2B-20261212-ctx65536`, `Apache-2.0`) and GGUF quantizer `shoumenchougou`.
- Separated guarantees across 3 distinct execution backends (`GGUF / Ollama`, `arkond Rust+C11 Q14.18`, `JAX Pallas TPU`) and accounted for `O(n)` Host CPU RAM in `ROSA-256`.
- Renamed the Stage C2 adapter archive to honest `rwkv7_7b2_c2_top2_5x_r32_adapters.npz` (`43,163,818` adapter parameters, `44.41 MiB`) and removed forced `System✿` identity prefix from `Modelfile` (`SYSTEM ""`).
- Added dual-ISA (`ubuntu-latest` `x86_64` + `ubuntu-24.04-arm` `ARM64`) GitHub Actions CI and monochrome Light/Dark bilingual (`RU`/`EN`) Human + Engineer website.

---

## [1.0.0] — 2026-12-15 (`DOI: 10.5281/zenodo.25245858`)

### Added
- Initial open-source (`Apache-2.0`) release of standalone `Rust + Portable C11` `Q14.18` fixed-point daemon `arkond` (`0` external Cargo crates), `python/arkon` (`59` modules: JAX Pallas TPU v5e kernels, closed-form dual Woodbury ridge readout solver, UTF-8 `ROSA-256` suffix automaton, `.arkdb` state snapshots), Ollama distribution (`a-rk-on/arkon`), and Exploratory Negative Results archive.
