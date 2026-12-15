# Arkon (`Ark-On` · `a-rk-on` · `v1.0.1`)

**Local Private Neural Model Distribution & Fixed-Point / TPU Adaptation Toolkit Built on `RWKV-7`.**  
**Локальная приватная нейросеть с нераздувающейся памятью диалога и системный инструментарий на базе `RWKV-7`.**

[![Zenodo Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25248766.svg)](https://doi.org/10.5281/zenodo.25248766)

> **Upstream Foundation & Attribution (`Apache-2.0`):** `Arkon` does **not** pretrain a new foundation model from scratch and does not claim authorship of `RWKV-7`. The `WKV-7` recurrence, constant-size recurrent state (`0 B` KV-cache), and unmodified pretrained **`RWKV7-G1n-7.2B-20261212-ctx65536`** weights were created by **Bo Peng ([`BlinkDL`](https://github.com/BlinkDL/RWKV-LM)) and the RWKV Project** ([Peng et al., arXiv:2503.14456](https://arxiv.org/abs/2503.14456) · [`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1), `Apache-2.0`; `Q4_K_M` GGUF conversion from [`shoumenchougou/RWKV7-G1n-7.2B-GGUF`](https://huggingface.co/shoumenchougou/RWKV7-G1n-7.2B-GGUF)). Byte-level suffix-automaton drafting (`ROSA-256`) follows **BlinkDL's RWKV-8 `ROSA`** and SAM-Decoding lineage. Practical mathematical language model — **not `AGI` and not `SI` (Superintelligence)**. See [`NOTICE`](NOTICE) and [`UPSTREAM.md`](UPSTREAM.md).

- **Website (Light/Dark B&W · Visual Human Guide + Engineer/AI Spec):** https://a-rk-on.github.io
- **Source & Multi-Arch (`x86_64` + `ARM64`) CI:** https://github.com/a-rk-on/arkon *(mirror: https://gitlab.com/a-rk-on/arkon)*
- **Weights & Adapters:** https://huggingface.co/a-rk-on/arkon · **1-Command Local Run:** `ollama run a-rk-on/arkon`
- **Native `Q14.18` Daemon (`Rust + C11`, `0` external crates):** `cargo install arkond` · **Python Toolkit:** `pip install arkond`
- **License:** `Apache-2.0` · **Zenodo Archive DOI:** [10.5281/zenodo.25248766](https://doi.org/10.5281/zenodo.25248766) *(self-deposited software snapshot, not peer-reviewed)*

---

## What `Ark-On` / `A-RK-ON` Means (Расшифровка имени)

- **`Ark-On` («Постоянный Ковчег» / Always-On Local Ark):** A self-contained offline AI vault on your own laptop or PC. Works **100% locally without internet** and **sends `0` bytes anywhere** — full privacy for your code, contracts, and private notes without cloud subscriptions.
- **`A-RK-ON` (Engineering Formula):**
  - **`A`** — **Alphabet & Allostatic `Q14.18`**: byte-level `UTF-8` exact-quote suffix lookup (`ROSA-256`) + deterministic `int32 Q14.18` fixed-point daemon (`arkond`).
  - **`RK`** — **Recurrent Kernel (`WKV-7`)**: recurrent state update (`RWKV-7` by `BlinkDL`) instead of growing Transformer KV-cache.
  - **`ON`** — **Always-On Constant Dialogue State**: dialogue state stays fixed at **`16.50 MiB`** (`FP16`, on top of `4.27 GiB` static model weights) regardless of conversation length.

---

# Part I — For Humans (Просто для людей: какую проблему решает и все плюсы)

### 1. Какую проблему решает `Arkon` / What Problem It Solves
1. **Приватность (Cloud Leak vs. Local Ark):** Облачные чаты отправляют ваши документы и код на чужие серверы и не работают без сети. `Arkon` запускается локально одной командой (`ollama run a-rk-on/arkon`) и работает при полностью выключенном Wi-Fi.
2. **Память не пухнет на длинных текстах (No Memory Bloat):** Обычные локальные модели (Трансформеры) копят в памяти весь чат (`KV-кэш` раздувается от сотен МБ до `+4..8 ГБ` на больших документах). В `Arkon` (ядро `RWKV-7`) сама модель весит `4.27 ГБ` (загружается один раз), а её **рабочий блокнот диалога весит ровно `16.50 МБ` и не растёт вообще**:

```text
Память диалога сверх весов модели (Dialogue State Memory Growth):
Трансформер (7B-8B):  [512 МБ] ──▶ [2 ГБ] ──▶ [8 ГБ] ──▶ Зависание ноутбука (OOM)
Arkon (RWKV-7 7.2B):  [16.5 МБ] ─▶ [16.5 МБ] ─▶ [16.5 МБ] (ровная линия + закладка ROSA-256 в CPU)
```

### 2. Все плюсы коротко / Key Benefits at a Glance
- **100% Офлайн и Приватно:** `0` байт уходит в интернет, никаких API-ключей и ежемесячной оплаты.
- **Ровная скорость на любой длине беседы:** `~38.1–38.4 tok/s` на видеокарте `Tesla T4` как на `512`, так и на `16 384` токенах.
- **Готовый чат-ассистент с рассуждением (Instruction + CoT `<think>`, а не сырая base-модель):** чекпоинт `RWKV7-G1n-7.2B` (`G1` = SFT/RL серия с выверенным безпробельным шаблоном `User✿...✿`) свободно отвечает на русском и английском (`17+` языков), решая **`84.0%`** задач Python `HumanEval` и **`78.0%`** математики `GSM8K`.
- **«Блокнот 16.5 МБ + Закладка `ROSA-256`»:** компактное состояние держит смысл разговора, а лёгкий побайтовый индекс `ROSA-256` в обычной памяти процессора (`~3.7 МБ` на `16K` токенов, `0 Б` видеопамяти) поднимает точный возврат случайных 8-значных кодов и номеров с `33.3%` до **`100%`**.
- **Нативный микро-движок `arkond` (`633 КБ`):** написан на `Rust + C11` без внешних библиотек, выдаёт побитово идентичный `SHA-256` на процессорах `x86_64` и `ARM64`.
- **Научная честность (`Science(Honesty) = Result`):** без сказок про «разум / AGI / SI», с открытой таблицей неудачных экспериментов и воспроизводимыми скриптами в [`benchmarks/`](benchmarks/).

### 3. Запуск за 1 минуту / 1-Minute Quickstart
```bash
# Установите бесплатный Ollama (https://ollama.com) и выполните 1 команду:
ollama run a-rk-on/arkon
```

---

# Part II — For Engineers & AI Auditors (Technical Specification & Reproducible Benchmarks)

## 1. Backend Support Matrix (Three Distinct Execution Paths)

The fixed-point native daemon (`arkond`), `GGUF / Ollama` inference (`llama.cpp`), and the `JAX Pallas TPU` toolkit are **separate implementations with different numerical guarantees** — their properties must not be conflated:

| Capability / Property | `GGUF / Ollama` (`llama.cpp`) | `arkond` (`Rust + C11 Q14.18`) | `python/arkon` (`JAX Pallas TPU & NumPy`) |
| :--- | :--- | :--- | :--- |
| **Full `7.2B` LLM text generation** | **Supported** (`Q4_K_M`, `4.20 GiB` weights) | **Unsupported** (executes `.arkon` `Q14.18` fixed-point kernels, not `.gguf`) | **Supported** (`TPU v5e-1 / v5e-8`, `BF16 / W8A16 / W4A16`) |
| **Numerical arithmetic** | Floating-point (`Q4_K_M -> FP16/FP32`) | **Integer `Q14.18`** (`int32` state, `int64` widened accumulators + clamp) | Floating-point (`BF16 / FP32` MXU) |
| **Cross-ISA bit-exact `SHA-256`** | **No** (standard FP non-associative rounding across CPU/CUDA/Metal) | **Verified on CPU** (`Linux x86_64 == Linux ARM64` tested in GitHub Actions CI) | **No** (XLA `BF16` floating-point) |
| **Exact `7.2B` state size (`8,650,752` scalars)** | **`16.50 MiB`** (`FP16`, `2 B/elem`) + `4.20 GiB` static weights | **`33.00 MiB`** (`int32 Q14.18`, `4 B/elem`; `--self-test` verifies reference vectors) | **`16.50 MiB`** (`BF16`, `2 B/elem`) + HBM weights |
| **Closed-form Woodbury readout adapters (`.arkplug`)** | Unsupported in stock `Ollama` | **Supported** (`ARKHAL01` `64B`-aligned `mmap` arena) | **Supported** (dual ridge solver + eval) |
| **External exact-recall indices (`ROSA-256` / `VSA`)** | Standalone Python sidecar (`benchmarks/`) | **Supported** (UTF-8 `ROSA-256` drafter; `929` simple `1:1` Unicode case-folds) | **Supported** |
| **5-Branch `r=32` Low-Rank Adapter Routing (`Stage C2`)** | Unsupported in stock `Ollama` | Unsupported | **Experimental** (`43.16M` adapter params over frozen `7.2B`) |

Detailed mathematical contracts: [`docs/numerics.md`](docs/numerics.md) · [`docs/state_layout.md`](docs/state_layout.md) · [`docs/woodbury.md`](docs/woodbury.md).

---

## 2. Architecture Comparison & Total Memory Accounting

Total runtime memory is $M_{\text{total}}(n) = M_{\text{weights}} + M_{\text{state}} + M_{\text{index}}(n)$. Static `7.2B` weights (`4.20 GiB` in `Q4_K_M`, `~14.4 GiB` in `BF16`) always reside in RAM/VRAM (`~5.2 GiB` GPU VRAM on `Tesla T4` — this `7.2B` checkpoint is **not** a `16 MiB` microcontroller model).

| Engineering Axis | GQA Transformer (`Llama-3.1-8B` / `Qwen2.5-7B`) | Hybrid `SSM + Attention` (`Mamba-2 + GQA`) | `RWKV-7 (7.2B)` + `Arkon` Toolkit |
| :--- | :--- | :--- | :--- |
| **Context State / KV Footprint at `4K → 64K` (`BF16`, excl. weights)** | `Llama-3.1-8B` (`128 KiB/tok`): `512 MiB → 8.0 GiB`<br>`Qwen2.5-7B` (`56 KiB/tok`): `224 MiB → 3.5 GiB`<br>*(reducible via INT8/INT4 KV quantization or SWA)* | `~64–160 MiB → ~1.0–2.5 GiB` KV on retained `Attention` layers + fixed SSM state | **Pure `RWKV-7` (`FP16/BF16`): `16.50 MiB → 16.50 MiB`** (`0 B` KV)<br>In `int32 Q14.18`: `33.00 MiB` constant |
| **External Exact-Recall Index Cost $M_{\text{index}}(n)$** | None needed within KV window (exact history already stored in VRAM KV-cache) | Handled by retained `Attention` KV-cache layers | **Explicit trade-off:** `0 B` without index (fixed `16.50 MiB` state loses high-entropy random passkeys as $n$ grows); **`0 B` VRAM + $O(n)$ host CPU RAM** when `ROSA-256` suffix automaton indexes the stream (or fixed `64–148 KiB` with bounded eviction) |
| **Asymptotic Per-Token Decode Cost vs. Context `n`** | `O(n)` KV-cache scan per generated token | `O(n)` on retained `Attention` layers | **`O(1)` in `RWKV-7` recurrence** (`~38.4 tok/s` single-stream `bs=1`, `~72.5 tok/s` across `4` parallel workers on `Tesla T4`) |
| **Fast Readout Adaptation vs. Full Nonlinear `LoRA`** | Gradient `LoRA` adapts all 32 nonlinear layers; linear probes also applicable | Gradient `LoRA` / linear readout | **(1) Dual Woodbury ridge readout** $W^* = X^\top(XX^\top+\lambda I)^{-1}Y$ on frozen features (`58.85 ms` CPU solve, linear readout only, *not* full 32-layer `LoRA`); **(2) Pretrained `5 × r=32` `C2` adapters** |
| **State Snapshot & Branching** | `PagedAttention / Prefix CoW` shares common prefix pages; divergent tokens allocate new KV blocks | Hybrid SSM state copy + paged KV CoW | **Direct `16.50 MiB` `.arkdb` state buffer snapshot / restore** |

---

## 3. Reproducible Benchmarks (`benchmarks/`)

Measured live on **`Tesla T4`** using unmodified `RWKV7-G1n-7.2B-20261212` (`Q4_K_M`, `SHA-256: 3b69c8d2...`) at `temperature = 0.0, seed = 42`. Every script and raw JSON output is committed in [`benchmarks/`](benchmarks/):

| Benchmark | Protocol & Split | Measured Result | Wilson `95% CI` / Error | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`HumanEval` (`pass@1`)** | `openai/openai_humaneval` (`N = 50`, tasks `0..49`, Python unit tests) | **`42 / 50` (`84.0%`)** | `71.49% – 91.66%` | Upstream `RWKV7-G1n-7.2B` capability (`v1.0.1 Modelfile` uses `SYSTEM ""`, giving `0.0 pp` wrapper overhead) |
| **`GSM8K` (`CoT <think>`)** | `openai/gsm8k` test (`N = 50`, tasks `0..49`, exact final number) | **`39 / 50` (`78.0%`)** | `64.76% – 87.25%` | Native `RWKV7-G1n` Chain-of-Thought reasoning |
| **`MMLU` (5 STEM/Logic subjects)** | `cais/mmlu` test (`N = 50`, 0-shot `A/B/C/D`) | **`22 / 50` (`44.0%`)** | `31.16% – 57.69%` | Strict 0-shot (no CoT): CS, Physics, College Math, ML, Logical Fallacies |
| **`Q14.18` vs. `FP64` (`T = 65,536`)** | `bench_q14_numerics_and_woodbury.py` (`D = 64` DPLR head) | **`RMSE = 5.1e-06`** (`w ∈ [0.60, 0.99]`)<br>`RMSE = 0.0001685` (`w ∈ [0.999, 0.99999]`) | `0` saturations | Verified bit-exact across `x86_64` & `ARM64` in CI; near-unit decay quantization (`0/64` channels snapped to `1.0`) reported openly |
| **Dual Woodbury vs. Primal `4096×4096` Ridge** | `d = 4096, N = 512, K = 32` (CPU solver isolated) | **`58.85 ms` vs. `2222.33 ms` (`37.76×`)** | `max|ΔW| = 1.47e-15` | Held-out top-1: `6.64%` (algebraically identical to primal ridge; excludes `7.2B` forward pass) |

### 3.1. VRAM Scaling & Passkey Needle-In-A-Haystack (`Plain RWKV-7` vs. `RWKV-7 + ROSA-256`)

8-character random alphanumeric passkeys (`RECORD_PASSKEY_ALPHA=<KEY>`) tested across needle depths `15%, 50%, 85%` on `Tesla T4`:

| Context Length | GPU VRAM (`nvidia-smi`) | Decode Throughput | Plain `RWKV-7` State Only (`0 B` index) | `RWKV-7 + ROSA-256` Suffix Index | `ROSA-256` Host CPU RAM (`O(n)` accounted) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `512` | `4,749 MiB` | `38.37 tok/s` | `3/3` (`100.0%`) | **`3/3` (`100.0%`)** | `120.6 KiB` (`4,919` states) |
| `2,048` | `4,757 MiB` | `38.26 tok/s` | `3/3` (`100.0%`) | **`3/3` (`100.0%`)** | `468.7 KiB` (`19,736` states) |
| `8,192` | `5,091 MiB` | `35.67 tok/s` | `3/3` (`100.0%`) | **`3/3` (`100.0%`)** | `1885.9 KiB` (`80,068` states) |
| `16,384` | `5,093 MiB` | `38.12 tok/s` | `1/3` (`33.3%`) | **`3/3` (`100.0%`)** | `3765.3 KiB` (`160,081` states) |

Reproduce locally:
```bash
python benchmarks/run_all.py
```

---

## 4. Exploratory Negative Results & Excluded Mechanisms

Internal pilot ablations (`n = 48..80`, unadjusted for multiple hypothesis testing) documented in plain engineering terms to record mechanisms **excluded** from production exports:

| Tested Mechanism | Empirical Observation & Failure Mode | Action |
| :--- | :--- | :--- |
| **1. Orthogonal Procrustes Alignment across Middle Layers (`L13..L24`)** | Degraded held-out token accuracy (`86.86% -> 86.38%`, `-0.48 pp`) due to cross-layer representation drift. | Excluded |
| **2. Early-Layer Adapter Routing (`L6` & Layer-0 Lexical Prefetch)** | Zero-lexical-overlap paraphrases gave `33.33%` routing accuracy at `L6` and `14.58%` agreement at Layer-0 vs. late-layer (`L20..L28`) activation pooling. | Excluded |
| **3. Post-Training `1.58-bit` Ternary PTQ & Uncalibrated Hard Top-4 FFN Pruning (`C1`)** | Without QAT or fine-tuning, hard Top-4 FFN pruning lost `5.41%` per-layer activation energy, collapsing multi-step code synthesis across 32 layers. | Excluded |
| **4. Untrained Cross-Layer Skip Connections & Heuristic Multiplicative State Gain** | Perturbed frozen LayerNorm calibration on the pretrained trunk; heuristic state gain underperformed native `WKV-7` DPLR decay. | Excluded |
| **5. Multi-Step Inverse State-Transition Division** | Amplifies rounding noise exponentially when decay eigenvalues approach `0`; rollback uses direct `.arkdb` buffer snapshots instead. | Bounded |
| **6. Mandatory `System✿` Identity Prefix on `RWKV7-G1n` (`v1.0.0` → Fixed in `v1.0.1`)** | Prepending a forced `System✿...✿` turn ahead of `User✿` degraded 0-shot accuracy on our 10-task parity probe (`HumanEval`: `100.0% -> 80.0%`, `MMLU`: `70.0% -> 40.0%`) by perturbing initial `WKV-7` state. | Fixed in `v1.0.1` (`Modelfile` defaults to `SYSTEM ""`) |

*(Note: `audits/arkon2_multilingual_capability_matrix.json` is a `n = 1` per-language qualitative UTF-8 smoke check on `20` natural + `6` programming languages, not a statistically powered FLORES/Belebele evaluation; Kazakh showed repetition instability and is recorded as a known limitation).*

---

## 5. Release `v1.0.1` Artifacts & Cryptographic `SHA-256` Manifest

| Artifact | Description & Provenance | Size | `SHA-256` |
| :--- | :--- | :---: | :--- |
| **`arkon2-7b2-Q4_K_M.gguf`** | Unmodified upstream **`BlinkDL/rwkv7-g1` (`RWKV7-G1n-7.2B-20261212-ctx65536`)** quantized to `Q4_K_M` (`Apache-2.0`, for `Ollama / llama.cpp`) | `4.20 GiB` | `3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384` |
| **`rwkv7_7b2_c2_top2_5x_r32_adapters.npz`** | 5 low-rank domain FFN adapter branches (`r = 32`) + Top-2 router (`43.16M` numeric params `43,163,818`; requires frozen `7.2B` backbone — **not** a standalone model) | `44.41 MiB` | `24dfb61aa373b99073a4b1afc89dd5317cd3fd08916b20ec89ae264e59bdd692` |
| **`arkond-linux-x86_64`** | Standalone stripped `Rust + Portable C11 Q14.18` fixed-point daemon (`0` external crates, cross-ISA CI verified) | `633.3 KiB` | `854cec5b8a3476242ff3d42f87c8d0842127081c13f8c38501759b9f3b0dd369` |
| **`arkon_aux_modules_v1_0_1.tar.gz`** | Auxiliary lookup tables: `lexical_stop_filter_v1.bin` (`11.16 KiB` deterministic pattern table), `vsa16384_index_v1.npz`, `arkengtb_core_64k.bin` | `156.7 KiB` | `7910ec46944c5f8dbc0617f7e88523e39e72a60c4a896e2ec6b0b4e063833d6c` |

---

## 6. Quickstart

```bash
# 1. Run RWKV7-G1n-7.2B locally via Ollama (llama.cpp Q4_K_M floating-point backend, ~5.2 GiB VRAM/RAM)
ollama run a-rk-on/arkon

# 2. Install & verify standalone native Q14.18 fixed-point daemon (0 external crates)
cargo install arkond
arkond --self-test

# 3. Install Python TPU/Adapter toolkit & run reproducible local benchmarks
pip install arkond
python benchmarks/run_all.py
```
