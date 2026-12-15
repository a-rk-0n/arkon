# Arkon = `Ark-On` + `a-rk-on` (`v1.0.2`)

> **`ARKON` — не `AI`, не `SI` и не `AGI`, а честная локальная статистическая рекуррентная система с фиксированной памятью (`Science(Honesty) = Result`).**  
> **`Arkon` (`Ark-On` / `A-RK-ON`) does not mislead users or tell fairy tales about `AI`, `SI`, or `AGI` that do not exist — we call things by their true mathematical names and document how the system works down to the very last bit.**

[![CI (x86_64 + ARM64 · Python 3.10–3.12)](https://github.com/a-rk-on/arkon/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/arkon/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/arkond.svg)](https://crates.io/crates/arkond)
[![PyPI](https://img.shields.io/pypi/v/arkond.svg)](https://pypi.org/project/arkond/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![Zenodo Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25256777.svg)](https://doi.org/10.5281/zenodo.25256777)

> **Upstream Foundation & Attribution (`Apache-2.0`):** `Arkon` does **not** pretrain a new foundation model from scratch and does not claim authorship of `RWKV-7`. The `WKV-7` ("Goose") recurrence, constant-size recurrent state (`0 B` KV-cache), and pretrained **`RWKV7-G1n-7.2B-20261212-ctx65536`** / **`RWKV7-G1d-0.1B-20260129-ctx8192`** weights were created by **Bo Peng ([`BlinkDL`](https://github.com/BlinkDL/RWKV-LM)) and the RWKV Project** ([Peng et al., arXiv:2503.14456](https://arxiv.org/abs/2503.14456) · [`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1), `Apache-2.0`). Our Ollama distribution redistributes the unmodified third-party `Q4_K_M` GGUF conversion from [`shoumenchougou/RWKV7-G1n-7.2B-GGUF`](https://huggingface.co/shoumenchougou/RWKV7-G1n-7.2B-GGUF) (`SHA-256: 3b69c8d284d8496b…3384`, `4.27 GiB / 4.58 GB`, no additional fine-tuning or requantization). Byte-level suffix-automaton lookup (`ROSA-256`) follows **BlinkDL's RWKV-8 `ROSA`** and Ukkonen / SAM-Decoding literature. See [`NOTICE`](NOTICE), [`UPSTREAM.md`](UPSTREAM.md), and [`CHANGELOG.md`](CHANGELOG.md).

- **Official Website (B&W Light/Dark · Human View + `#engineers` Technical Spec):** https://a-rk-on.github.io *(direct engineer link: https://a-rk-on.github.io/#engineers)*
- **Source, Commit History & Releases (`v1.0.0 → v1.0.1 → v1.0.2`):** https://github.com/a-rk-on/arkon · [`CHANGELOG.md`](CHANGELOG.md) *(mirror: https://gitlab.com/a-rk-on/arkon)*
- **Weights & Adapters:** https://huggingface.co/a-rk-on/arkon · **1-Command Desktop Chat:** `ollama run a-rk-on/arkon`
- **Zero-Float `Q14.18` Daemon (`Rust + C11`, `0` third-party Cargo crates):** `cargo install arkond` · **Python Toolkit (`3.10–3.12`):** `pip install arkond`
- **Machine-Readable Manifest:** [`release-manifest.json`](release-manifest.json) · **Zenodo Archive DOI:** [10.5281/zenodo.25256777](https://doi.org/10.5281/zenodo.25256777) *(self-deposited software snapshot, not peer-reviewed)*

---

# Part I — For Humans (Просто для людей: зачем это нужно и как запустить)

### 1. Что это такое в одном предложении / What `Arkon` (`Ark-On`) Is
**`Arkon` (`Ark-On` / `A-RK-ON`)** не вводит людей в заблуждение и не продаёт сказки про `AI`, `SI` и `AGI`, которых не существует — это честная локальная статистическая языковая модель **`RWKV-7 7.2B`** для вашего компьютера (работает одной командой в `Ollama` без облачных серверов) плюс наши инженерные инструменты с открытым кодом до последнего бита (целочисленный движок `arkond` `Q14.18` и побайтовый индекс `ROSA-256`).

- **`Ark-On` («Постоянный Ковчег» / Always-On Trainable Ark):** **`Ark`** — автономный **обучаемый** ковчег знаний на вашем собственном компьютере, ноутбуке или смартфоне. **`On`** — включён всегда, даже при отключённом интернете. Никаких утечек личных данных — ваши договоры, базы данных, исходный код, медицинские записи и личные заметки никогда не уходят на чужие серверы. Никаких ежемесячных подписок и банковских карт — всё абсолютно бесплатно. Никаких VPN и блокировок аккаунтов! Никаких серверов за $1 000 000 — работает практически на всём.
- **`A-RK-ON` (простыми словами):** **`A`** — точная работа с текстом и байтами · **`RK`** — компактное рекуррентное ядро (`RWKV-7`) · **`ON`** — автономная работа и фиксированный размер состояния диалога (`16.50 MiB` при `FP16`).

### 2. Быстрый запуск одной командой / One-Command Desktop Quickstart
```bash
# 1. Установите бесплатный Ollama с https://ollama.com (Windows, macOS, Linux)
# 2. Выполните одну команду в терминале:
ollama run a-rk-on/arkon
```
- **Где работает:** ПК и ноутбуки на `Windows`, `macOS` (включая `Apple Silicon M1–M4`) и `Linux` (от `6–8 GiB` свободной памяти для полной модели `7.2B`, разовая загрузка `4.27 GiB / 4.58 GB`), а также `ARM64`-устройства и смартфоны (нативное ядро `arkond` весит всего `633.3 KiB`, проверено на `ARM64`, поддерживает компактные модели `0.1B–1.5B` и работу по локальной домашней сети).
- **Приватность:** ваши запросы обрабатываются локально — **`0` байт вашего текста уходит на внешние серверы**. *(Само приложение Ollama при включённом интернете может проверять обновления — при желании ему можно закрыть доступ в сеть.)*
- **Ожидаемая скорость:** `32.7–34.4 tok/s` измерено на серверной видеокарте `Tesla T4`; на домашних картах NVIDIA RTX / чипах Apple M-серии обычно `~15–40 tok/s`, на ноутбуке без видеокарты (только CPU) — `~3–8 tok/s`.
- **Важное предупреждение:** как и любая языковая модель класса `7B`, `Arkon` может ошибаться и выдумывать факты — всегда перепроверяйте важные юридические, финансовые и медицинские сведения.

### 3. Какие проблемы решает и что входит в стандартный запуск, а что — для разработчиков
1. **Локальная работа без облачной подписки:** помогает разбирать тексты, писать код на Python (полный `HumanEval-164`: **`107/164 = 65.24%`** против **`126/164 = 76.83%`** у трансформера `Qwen2.5-7B-Instruct Q4_K_M` на той же карте `Tesla T4` — честная плата `100% RNN` без механизма внимания за нерастущее состояние памяти) и решать текстовую математику (`GSM8K`, случайная выборка `N=150`: **`115/150 = 76.67%`**). Поддерживает русский, английский и другие языки (в smoke-проверке протестировано 20 языков; качество по редким языкам различается).
2. **Фиксированный размер рекуррентного состояния (`RWKV-7`):** в обычных моделях-трансформерах кэш внимания (`KV-cache`) растёт пропорционально длине диалога (например, у `Llama-3.1-8B` в `BF16` — с `512 MiB` на `4K` токенах до `8.0 GiB` на `64K`, а у `Qwen2.5-7B` в нашем замере на `Tesla T4` VRAM выросла на **`+1,768 MiB`** между `4K` и `32K`). У `RWKV-7` логическое состояние занимает фиксированные **`16.50 MiB`** (`FP16`) или **`33.00 MiB`** (`FP32` буфер `llama_memory_recurrent` в `Ollama/llama.cpp` на 1 слот) сверх весов модели (`4.27 GiB`).
3. **Честно о причинной памяти RNN (порядок вопроса до/после текста) и модулях для разработчиков:** рекуррентная модель читает поток строго слева направо в фиксированное состояние. Если целевой ключ известен *заранее до чтения* `16 384` токенов (`Question → Document`, `N=30`), чистая модель удерживает его в **`30/30 (100.0%)`** случаев (и `8/10` при перефразировке). Но если вопрос задан *постфактум после* чтения `16K` текста без предварительной подсказки (`Document → Question`, тест `v1.0.1`), фиксированное состояние теряет случайные коды (`1/3 = 33.3%`). Для ретроспективного точного поиска по прошлым байтам в репозитории есть отдельный внешний индекс **`ROSA-256`** (`30/30 = 100.0%` за `56.69 µs` при наличии лексического якоря и `0/30` без общих слов), решатель адаптеров **`.arkplug`** и целочисленный демон **`arkond`** — **эти модули для разработчиков подключаются отдельно через Python/Rust и не встроены автоматически в `ollama run a-rk-on/arkon`**.

### 4. Кто это сделал, на чём и сколько это стоило / Who Built This, On What Hardware & What It Cost

| Пункт / Axis | Честный факт / Verified Fact |
| :--- | :--- |
| **Идея, архитектура видения и руководство** | **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) |
| **Инженерная реализация кода и стендов** | **`Gemini 4 Carbon`** *(в среде Google Antigravity)* + внешний двухэтапный аудит Консилиума из 10 моделей; базовая открытая архитектура и веса `RWKV-7` — **Bo Peng (`BlinkDL`) & RWKV Project** (`Apache-2.0`) |
| **Хронология проекта (от 1-го сообщения до релиза)** | Старт: **`23.11.2026` (`15:39`)** → Первый релиз: **`15.12.2026`** · Итог: **`22 дня` (`528 часов`)** |
| **На чём это сделано (локально + облако)** | Ноутбук **`TCL B220G`** (`ARM 7C / 4 GB RAM / 128 GB SSD`, `< 4 GB` свободно на диске `C:`) + облачные среды **`Google Colab`** и **`Kaggle`** (`CPU`, `Tesla T4 GPU`, `TPU v5e`) |
| **Полная стоимость проекта** | **`$350`** за всё время (**100% суммы ушло на подписки `AI Pro` и `AI Ultra`**; `$0` на аренду серверов, `$0` на хостинг/рекламу, `$0` внешних инвестиций) |

---

# Part II — For Engineers & LLM Auditors (Technical Specification & Reproducible Benchmarks)

## 1. Three-Backend Support Matrix & Binary Format Glossary

`GGUF / Ollama`, native `arkond` (`Rust + C11 Q14.18`), and `python/arkon` (`JAX Pallas TPU & NumPy`) are three distinct execution paths with separate numerical contracts:

| Capability / Numerical Contract | `GGUF / Ollama` (`llama.cpp`) | `arkond` (`Rust + Portable C11 Q14.18`) | `python/arkon` (`JAX Pallas TPU & NumPy`) |
| :--- | :--- | :--- | :--- |
| **Full `7.2B` LLM text generation** | **Supported** (`Q4_K_M .gguf`, `4.27 GiB / 4.58 GB`) | **Not bundled in `v1.0.2`** (executes `.arkhal` `ARKQ1418`, does **not** load `.gguf`; no `7.2B .arkhal` shipped) | **Experimental** (`TPU v5e-1 / v5e-8`, `BF16 / W8A16 / W4A16` runner source included; TPU throughput reported separately) |
| **End-to-end real `RWKV-7` checkpoint execution** | **Yes** (`RWKV7-G1n-7.2B Q4_K_M` verified on `Tesla T4`) | **Verified on real 12-layer `RWKV7-G1d-0.1B`** (`105.1 MiB` `.arkhal`, `0` FP insns, `0.999565` hidden cos vs PyTorch `FP32`) | **Yes** (NumPy `int64` reference HAL & JAX/PyTorch runners) |
| **Arithmetic & Rounding** | Floating-point (`Q4_K_M → FP16/FP32`) | **Zero-float `int32 Q14.18` state** (`int64` widened accumulators, explicit `[-2^31, 2^31-1]` clamp, `Q24` LUTs, `0` `<math.h>`) | Floating-point (`BF16 / FP32`) + exact `int64` NumPy simulator |
| **Cross-ISA Bit-Exact `SHA-256`** | **No** (FP rounding drift across CPU/CUDA/Metal) | **CI Verified** (**`Linux x86_64 == Linux ARM64`** on reference vectors & 12-layer `ARKQ1418` forward pass) | **Yes** for NumPy `int64` HAL (`e152f7e001e341a8…`); **No** for XLA `BF16` |
| **Logical `7.2B` Recurrent State (`8,650,752` scalars)** | `16.50 MiB` (`FP16`, 2 B/elem) or `33.00 MiB` (`FP32`, 4 B/elem in `llama.cpp` recurrent buffer) | **`33.00 MiB`** (`int32 Q14.18`, 4 B/elem) | `16.50 MiB` (`BF16`) / `33.00 MiB` (`FP32` state accumulator) |
| **Dual Woodbury Readout (`.arkplug`)** | Unsupported in stock `Ollama` | **Supported** (`ARKHAL01` 64B-aligned `mmap` arena; linear readout only) | **Supported** (Cholesky/solve dual ridge `X^T(XX^T+λI)^-1 Y`) |
| **External Byte Suffix Index (`ROSA-256`)** | Standalone Python sidecar (`benchmarks/`) | **Supported** (online UTF-8 SAM, 929 simple 1:1 case-folds; binds `127.0.0.1` by default) | **Supported** (`python/arkon/arkon_multilingual_utf8_rosa.py`) |
| **`5 × r=32` Adapter Router (`Stage C2`)** | Unsupported in stock `Ollama` | Unsupported | **Experimental** (`43,163,818` params in `44.41 MiB` `.npz`, `allow_pickle=False`) |

**Binary Format Glossary:**
- **`.arkhal` (`ARKQ1418` v1 magic header):** 64-byte-aligned multi-layer integer weight file consumed by `arkond --bench-q14-18` and `arkond --serve --weights` (exported from upstream `.pth` via [`tools/export_rwkv7_to_arkhal.py`](tools/export_rwkv7_to_arkhal.py)).
- **`ARKT0001`:** 64-byte-aligned pre-embedded `BF16` (`uint16` RNE) input sequence tensor header passed to `arkond --bench-q14-18`.
- **`.arkplug` (`ARKHAL01` 64B header + `FNV-1a` 64-bit payload checksum):** Hot-swappable `mmap` low-rank / linear readout adapter file.
- **`.arkdb`:** Direct recurrent state buffer snapshot file (`O(1)` w.r.t. sequence length `n`) for transactional savepoint/restore.

### 1.1. End-to-End 12-Layer Real `RWKV7-G1d-0.1B` Verification on Compiled Zero-Float C11 `arkond`

Reproducible via [`tools/export_rwkv7_to_arkhal.py`](tools/export_rwkv7_to_arkhal.py) and [`benchmarks/demo_arkond_e2e_rwkv7_0b1.py`](benchmarks/demo_arkond_e2e_rwkv7_0b1.py) on unmodified `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`, `L=12, D=768, H=12, D_head=64, FFN=3072`):

- **Zero-Float Disassembly Audit (`gcc -O3 -std=c11 -c arkond/src/hal_q14_18.c && objdump -d`):** **`0`** SSE/AVX scalar or packed floating-point instructions; `<math.h>`, `float`, and `double` are completely absent (`build.rs` invokes system `cc` directly with **`0` external Cargo crates** in `Cargo.toml`).
- **12-Layer Real-Weight Bit-Identity (`18,874,368` state bits):**
  - `arkond` C11 (`skip_mode=0` dense) vs. Python `int64` reference HAL: **`0` differing bits**.
  - `arkond` C11 (`skip_mode=1` `ReLU²` exact zero-skip, `81.27%` empirical FFN sparsity) vs. `skip_mode=0`: **`0` differing bits** (`SHA-256`: `88e11bed29832e9c862dea94b9a2f733b4f531785883ee23bc37e8295bba8419`).
- **Numerical Fidelity vs. Native PyTorch `FP32` (12 layers, 65,536-vocab logits):** Final hidden cosine similarity **`0.999565`**, full-vocab logit cosine similarity **`0.999959`**, Top-1 next-token agreement **`95.45%`**, Top-5 recall **`100.0%`**.
- **Empirical Real-Checkpoint Decay Channel Audit (`w = exp(-exp(-softplus(-w0) - 0.5))` across all `9,216` channels):** `min = 0.5517996`, `median = 0.98551667`, `p99 = 0.99973059`, `max = 0.99993795`; **`0 / 9,216` (`0.0%`)** channels exceed the `Q14.18` unit-snap threshold `1 - 2^-19 ≈ 0.99999809` at zero input (bounded in `hal_q14_18.c` because `-softplus(-wp) - 0.5 <= -0.5 => exp(-exp(-0.5)) <= 0.5452 < 1`!).

| Prompt (`12` greedy tokens) | Zero-Float C11 `arkond` (`INT8 + Q14.18`) | Native PyTorch `FP32` Reference |
| :--- | :--- | :--- |
| `The capital of France is` | `Paris. / - The capital of the United States is Washington` | `Paris. / - The capital of the United States is Washington` |
| `def square(x): /     return` | `x * x /  / # Test the function / print(square` | `x * x /  / # Test the function / print(square` |
| `1, 2, 3, 4, 5,` | `6, 7, 8, 9, 10, 11,` | `6, 7, 8, 9, 10, 11,` |
| `Water freezes at 0 degrees` | `Celsius and boils at 100 degrees Celsius. / -` | `Celsius and boils at 100 degrees Celsius. / -` |

---

## 2. Memory Accounting Equations & Architecture Comparison

To avoid conflating constant recurrent state payload with total host/GPU process allocation, we distinguish **core model payload** from **device runtime memory**:

$$M_{\text{core}}(n) = M_W + M_S + M_{\text{index}}(n)$$

$$M_{\text{device}}(n, B, \text{num\_ctx}) = M_{W,\text{resident}} + B \cdot M_S + M_{\text{workspace}}(\text{num\_ctx}) + M_{\text{runtime}}$$

- **Exact `RWKV-7 7.2B` Logical State (`L=32, H=64, d_h=64, D=4096`):** $N_{\text{state}} = 32 \times (64 \cdot 64^2 + 2 \cdot 4096) = 8,650,752$ scalars (`16.50 MiB` at 2 B/elem `FP16/BF16`; **`33.00 MiB`** at 4 B/elem `FP32` or `int32 Q14.18` — verified directly in `Ollama/llama.cpp` allocator logs: `llama_memory_recurrent: CUDA0 RS buffer size = 33.00 MiB (R f32: 1.00 MiB, S f32: 32.00 MiB)` per slot, or `132.00 MiB` at 4 parallel slots).
- **Why total `nvidia-smi` VRAM exceeds `M_W + M_S`:** For `4.27 GiB` (`4,156.06 MiB` CUDA model buffer) `Q4_K_M` weights, CUDA context + compute scratch buffers (`~289.51 MiB`) bring resident `B=1` footprint to `4,645–4,683 MiB`. When `num_ctx` is held fixed at `32,768` (`OLLAMA_NUM_PARALLEL=1`), measured `RWKV7-G1n-7.2B` VRAM stays flat at `4,683 MiB` from `8K` to `32K` (`Δ = +38 MiB` across `512 → 32,768` tokens), whereas `Qwen2.5-7B-Instruct Q4_K_M` grows by **`+1,768 MiB`** between `num_ctx = 4,096` (`4,663 MiB`) and `num_ctx = 32,768` (`6,431 MiB`).

| Engineering Axis | GQA Transformer (`Llama-3.1-8B` / `Qwen2.5-7B`) | Hybrid `SSM + Attention` (e.g. `Jamba` / `Zamba2`) | `RWKV-7 (7.2B)` + `Arkon` Toolkit |
| :--- | :--- | :--- | :--- |
| **State / KV Payload `4K → 64K` (`BF16`, excl. weights)** | `Llama-3.1-8B` (`128 KiB/tok`): `512 MiB → 8.0 GiB`<br>`Qwen2.5-7B` (`56 KiB/tok`): `224 MiB → 3.5 GiB`<br>*(reducible with quantized KV or SWA)* | Linear `O(n)` KV growth on retained shared/interleaved `Attention` layers + fixed SSM state | **`16.50 MiB → 16.50 MiB`** (`FP16/BF16`, `0 B` KV-cache)<br>`33.00 MiB` constant in `llama.cpp FP32` / `int32 Q14.18` |
| **External Exact-Lookup Index `M_index(n)`** | Retains per-token KV representations within active window (supports post-hoc unprimed queries) | Handled by retained `Attention` KV layers | **Causal trade-off:** `0 B` without index (`100%` `30/30` forward-primed 16K recall, but `33.3%` `1/3` unprimed post-hoc recall); **`0 B` VRAM + `O(n_bytes)` Host CPU RAM** with `ROSA-256` (`~2658.1 KiB` packed C @ 16K for retroactive byte lookup) |
| **Complexity vs. History Length `n`** | Decode step: `O(n)` attention over cached KV; Prefill: `O(n^2)` | Decode step: `O(n)` on Attention layers; Prefill: `O(n^2)` on Attention layers | **Decode step: `O(1)`** (`32.7–34.4 tok/s` @ `512..32K` on `T4`); **Prefill & index build: `O(n)`** |
| **Adaptation Mechanism** | Gradient `LoRA` adapts selected projections across 1+ layers; linear probes also applicable | Gradient `LoRA` / linear probes | Dual Woodbury ridge `W* = X^T(XX^T+λI)^-1 Y` (`58.85 ms` CPU solve, **linear readout only**, not a `LoRA` replacement) + experimental `5×r=32` `C2` adapters |
| **State Savepoint / Rollback** | `PagedAttention` prefix CoW shares pages; divergent tokens allocate new KV | SSM state copy + paged KV CoW | Direct `16.50 / 33.00 MiB` `.arkdb` buffer copy (`O(1)` w.r.t. `n`) |

---

## 3. Reproducible `Tesla T4` GPU & CPU Benchmarks ([`benchmarks/`](benchmarks/))

Environment: `Tesla T4` (Driver `580.82.07`, `Ollama 0.40.22 (llama.cpp CUDA)`), `temperature = 0.0`, raw JSON committed in [`benchmarks/results/v1_0_2_t4_full_benchmarks.json`](benchmarks/results/v1_0_2_t4_full_benchmarks.json).

| Benchmark & Sample Scope | Model / Method | Measured Result | Wilson 95% CI / Numerical Error | Notes & Attribution |
| :--- | :--- | :--- | :--- | :--- |
| **Full `HumanEval-164` (`N = 164 / 164`, all tasks)** | `a-rk-on/arkon` (`RWKV7-G1n-7.2B Q4_K_M`, `4.27 GiB`) | **`107 / 164 (65.24%)`** | `[57.68%, 72.11%]` | Measured by Arkon on `T4` (`17.44 tok/s` median @ 4 workers); reflects upstream `BlinkDL` `RWKV7-G1n-7.2B` capability |
| **Full `HumanEval-164` Paired Baseline (`N = 164 / 164`)** | `Qwen2.5-7B-Instruct Q4_K_M` (same `T4` & unit-test harness) | **`126 / 164 (76.83%)`** | `[69.8%, 82.63%]` | Paired McNemar `p = 0.003` (`RWKV`-only: `10`, `Qwen`-only: `29`) |
| **`GSM8K` Stratified Random Sample (`N = 150 / 1,319`)** | `a-rk-on/arkon` (`CoT <think>`, `seed = 20261215`) | **`115 / 150 (76.67%)`** | `[69.28%, 82.72%]` | Unbiased random sample across full `1,319`-problem test split |
| **`MMLU` 10-Subject Sample (`N = 150`, 0-shot `A/B/C/D`)** | `a-rk-on/arkon` (`15 × 10` STEM, Law, Med, Econ, History subjects) | **`82 / 150 (54.67%)`** | `[46.68%, 62.42%]` | Direct text `A/B/C/D` generation without CoT (lower than log-prob harness scoring) |
| **`Q14.18` vs. `FP64` Reference (`T = 65,536` steps)** | `bench_q14_numerics_and_woodbury.py` (`D = 64` DPLR head) | **`RMSE = 5.1e-06`** (`w ∈ [0.60, 0.99]`)<br>`RMSE = 0.0001685` (`w ∈ [0.999, 0.99999]`) | `0` saturations; golden `SHA-256` `e152f7e001e3…` | Bit-identical across `Linux x86_64` and `Linux ARM64` in GitHub Actions CI |
| **Dual Woodbury vs. Primal `4096×4096` Ridge** | `d = 4096, N = 512, K = 32, λ = 16.0` (CPU linear solve) | **`58.85 ms` vs. `2222.33 ms` (`37.76×`)** | `max_abs(ΔW) = 1.47e-15` | Algebraic identity check; synthetic isotropic Gaussian held-out top-1 = `6.64%` (`K=32` chance `3.125%`, preliminary solver benchmark, excludes `7.2B` forward pass) |

### 3.1. Fixed-`num_ctx = 32,768` Single-Slot VRAM & Throughput Scaling (`Tesla T4`, `OLLAMA_NUM_PARALLEL=1`)

| Context Length (Tokens) | Total GPU VRAM (`nvidia-smi`, fixed `num_ctx=32768`) | Median Prefill Speed (`O(n)` total work) | Median Decode Speed (`O(1)` per token, `min–max`) |
| :--- | :--- | :--- | :--- |
| `512` | `4,645 MiB` | `9331.2 tok/s` | **`33.69 tok/s`** (`33.7–33.7`) |
| `2,048` | `4,655 MiB` | `30863.3 tok/s` | **`32.99 tok/s`** (`33.0–33.5`) |
| `8,192` | `4,683 MiB` | `124508.6 tok/s` | **`32.73 tok/s`** (`32.5–33.1`) |
| `16,384` | `4,683 MiB` | `238990.4 tok/s` | **`34.17 tok/s`** (`34.0–34.2`) |
| `32,768` | `4,683 MiB` | `128201.4 tok/s` | **`34.40 tok/s`** (`34.3–34.5`) |

### 3.2. Controlled 4-Arm `Passkey NIAH` Ablation at `16,384` Tokens (`N = 30` Independent Trials across 5 Depths `10/30/50/70/90%`)

*(Note on causal RNN prompt order: in this `N=30` suite the target key name precedes the `16K` document (`Question → Document`, forward-primed), allowing `RWKV-7` to latch the value while streaming (`30/30`, and `8/10` even when paraphrased). When the question is asked only **after** reading an unprimed `16K` document (`Document → Question`, `v1.0.1` probe: `1/3 = 33.3%`), a fixed recurrent state cannot retroactively grep arbitrary unprimed bytes without an external index such as `ROSA-256`.)*

| Experimental Arm (`16,384` tokens, `N = 30`) | Retrieval / Generation Protocol | Recall (`Hits / 30`) | Wilson 95% CI | Median Index Lookup Latency & Memory |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 1: Plain `RWKV-7` (Forward-Primed State)** | Pure `RWKV7-G1n-7.2B` recurrent state (`Question → 16K Doc`, `0 B` external index) | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | `0 B` CPU index (`30/30` forward-primed; drops to `1/3 = 33.3%` on unprimed post-hoc `Doc → Question`) |
| **Arm 2: System-Level RAG (`ROSA-256` + `RWKV-7`)** | `ROSA-256` `O(|query|)` longest-anchor walk retrieves byte span in Host CPU RAM (works post-hoc regardless of prompt order) → `RWKV-7` generates answer | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | **`56.69 µs`** query walk · `~2658.1 KiB` packed C layout (`159,602` states, `0 B` VRAM) |
| **Arm 3: Simple Substring Scan Control** | Direct `O(n)` byte substring search for known `RECORD_PASSKEY_ALPHA=` prefix | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | `19.67 µs` linear scan (matches structured-prefix accuracy; `ROSA-256` generalizes to arbitrary longest-common-substring spans without hardcoded keys) |
| **Arm 4: Paraphrased Query Boundary Control** | Natural-language question *without* literal `RECORD_PASSKEY_ALPHA=` anchor | **`0 / 30 (0.0%)`** (`ROSA` span) | — | **Honest lexical boundary:** byte suffix automata require lexical overlap near the target (`0/30` on zero-overlap paraphrases vs. `8/10` semantic forward-primed `RWKV-7`) |

---

## 4. Exploratory Negative Results & Excluded Mechanisms

*(Exploratory pilot studies reported without multiple-comparison adjustment to prevent survivorship bias; causal mechanisms noted as hypotheses where isolated ablations were limited.)*

| Tested Mechanism | Observed Empirical Outcome | Status |
| :--- | :--- | :--- |
| **1. Orthogonal Procrustes Alignment (`L13..L24`)** | Held-out token accuracy dropped `86.86% → 86.38%` (`-0.48 pp`, pilot `n=80`); hypothesized cross-layer representation drift. | **Excluded** |
| **2. Early-Layer Adapter Routing (`L6` & Layer-0 Lexical Prefetch)** | Zero-overlap paraphrases yielded `33.33%` routing accuracy at `L6` (`n=48`) and `14.58%` agreement at Layer-0 vs. late-layer (`L20..L28`) pooling. | **Excluded** |
| **3a. Uncalibrated 1.58-bit Ternary PTQ (`Stage C1`)** | Direct ternary quantization without QAT degraded multi-step generation fidelity. | **Excluded** |
| **3b. Hard Top-4 FFN Pruning without Fine-Tuning** | Removed `5.41%` per-layer FFN activation energy across 32 layers, degrading code synthesis. | **Excluded** |
| **4. Untrained Cross-Layer Skip Connections & Heuristic State Gain** | Perturbed frozen LayerNorm calibration and underperformed native `WKV-7` DPLR decay. | **Excluded** |
| **5. Multi-Step Inverse State-Transition Division** | Amplified rounding error as decay factors approached zero; transactional rollback uses direct `.arkdb` buffer snapshots instead. | **Bounded** |
| **6. Long Philosophical `System✿` Passport (`v1.0.0 → Fixed in v1.0.1`)** | Long `v1.0.0` identity passport degraded our initial `N=10` probe (`70% → 40%`); on `N = 50` MMLU tasks in `v1.0.2`, clean `SYSTEM ""` scored **`48.0%`** (`24/50`) vs. **`50.0%`** (`25/50`) for a short `System✿` line (overlapping 95% CIs); `SYSTEM ""` is kept for zero-overhead upstream parity. | **Fixed (`SYSTEM ""`)** |

---

## 5. Pinned Reproducible Verification Commands & Cryptographic `SHA-256` Manifest

```bash
# 1. CPU-only (< 10 s, no GPU required): Rust + C11 Q14.18 daemon & numerical / Woodbury checks
cargo install arkond --version '=1.0.2'
arkond --self-test

git clone --branch v1.0.2 --depth 1 https://github.com/a-rk-on/arkon.git
cd arkon
python -m pip install "arkond==1.0.2"
python benchmarks/run_all.py

# 2. End-to-End 12-Layer Real RWKV7-G1d-0.1B Execution on Compiled Zero-Float C11 arkond (~382 MB download)
cargo build --release --manifest-path arkond/Cargo.toml
python -m pip install torch numpy
python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download

# 3. Full Tesla T4 GPU Benchmark Suite (requires NVIDIA GPU >= 8 GiB VRAM + Ollama + datasets)
python benchmarks/bench_t4_gguf_eval_and_niah.py
```

| Artifact (`v1.0.2` Manifest) | Role & Provenance | Exact Size | Full `SHA-256` (64 hex) |
| :--- | :--- | :--- | :--- |
| **`arkon2-7b2-Q4_K_M.gguf`** | Unmodified upstream `shoumenchougou` `Q4_K_M` GGUF of `BlinkDL/rwkv7-g1` `RWKV7-G1n-7.2B-20261212-ctx65536` (`Apache-2.0`) | `4.27 GiB` (`4.58 GB` / `4,579,576,128 B`) | `3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384` |
| **`rwkv7_7b2_c2_top2_5x_r32_adapters.npz`** | Experimental `5 × r=32` low-rank FFN adapter branches + Top-2 router (`43,163,818` params, `allow_pickle=False`) | `44.41 MiB` (`46,562,226 B`) | `24dfb61aa373b99073a4b1afc89dd5317cd3fd08916b20ec89ae264e59bdd692` |
| **`arkond-linux-x86_64`** | Standalone zero-crate `Rust + Portable C11 Q14.18` binary (`0` FP instructions in `hal_q14_18.o`, `x86_64 == ARM64` CI verified) | `633.3 KiB` (`648,536 B`) | `8de1f48a4fbed78f49e998462a11394c131657d7eae59d375951ef2e76baa360` |
| **`arkon_aux_modules_v1_0_1.tar.gz`** | Auxiliary lookup tables: `lexical_stop_filter_v1.bin` (`11.16 KiB`), `vsa16384_index_v1.npz` (`allow_pickle=False`), `arkengtb_core_64k.bin` | `156.7 KiB` (`160,454 B`) | `7910ec46944c5f8dbc0617f7e88523e39e72a60c4a896e2ec6b0b4e063833d6c` |

---

## License & Citation
Licensed under **Apache License 2.0** ([`LICENSE`](LICENSE)). Please cite **Bo Peng (`BlinkDL`) & the RWKV Project** (`arXiv:2503.14456`) for the `RWKV-7` architecture and pretrained foundation models; see [`CITATION.cff`](CITATION.cff) and [`UPSTREAM.md`](UPSTREAM.md).
