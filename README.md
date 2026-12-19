# Arkon = `Ark-On` + `a-rk-on` (`v1.0.7`)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website (`[ Arkon ]` | `[ OMRI (Open LLM MRI) ]`):** https://a-rk-on.github.io *(mirror: https://a-rk-0n.github.io · OMRI tab: https://a-rk-on.github.io/#omri)*

### Постоянные идентификаторы `CERN Zenodo DOI` (`Concept DOI` vs `Version DOI` vs `Preprint DOI`) и «Что есть что в `Arkon v1.0.12` & `OMRI v1.0.6`»

> **Честный статус научных публикаций:** обе статьи (`OMRI` и `OMRI-KV`) — это **самодепонированные научные препринты в архиве CERN Zenodo**, прошедшие 4 раунда автоматизированного перекрёстного LLM-аудита (Консилиум из 11 моделей; не заменяет рецензирование людьми) и верификацию воспроизводимыми бинарными CI-гейтами; они **не проходили формальное рецензирование академического журнала или конференции** (`Self-deposited scientific preprints on CERN Zenodo; 4-round automated cross-LLM Consilium audit; not peer-reviewed by an academic journal or conference`). Эмпирические таблицы обоих препринтов получены замороженным кодом `v1.0.5` (сохранён побайтово в `tools/repro_v1_0_5/` и PDF `*_v1_0_5.pdf`), а пакет `v1.0.6` модернизирует живой код сканера по итогам 43 замечаний к коду.

| Артефакт экосистемы (`Что есть что`) | Назначение одной строкой | Постоянный `Concept DOI` *(всегда ведёт на свежий релиз)* | Точный `Version / Preprint DOI` *(неизменяемый слепок)* |
| :--- | :--- | :---: | :---: |
| **1. `Arkon` (`Ark-On / a-rk-on`)** | Локальный рекуррентный движок (`arkond` `Rust + C11 Q14.18`, `0` float на `x86_64` и `ARM64`) + модели с нуля `Arkon-Zero` | [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857) | [`10.5281/zenodo.25401587`](https://doi.org/10.5281/zenodo.25401587) (`v1.0.7`) |
| **2. `OMRI` (`Open LLM MRI`)** | Модульный 2-в-1 МРТ-сканер слоёв и живого `KV`-кэша (`pip install omri==1.0.6`, `cargo install omri`) с бесплатными инференс-патчами, Парето-аллокатором и `HTML/SVG` атласом | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) (`v1.0.7`) |
| **3. Препринт №1 (`OMRI` Уровни `1–5`)** | Послойная анатомия `10` моделей (`9` семейств) + `72`-прогонная факторизация `Arkon-Zero` (`docs/OMRI_Paper1_Layer_MRI.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) |
| **4. Препринт №2 (`OMRI-KV` Уровни `KV-0..KV-3`)** | Контрфактическая томография живого `past_key_values` на `8` моделях + `3 840` парных тестов `McNemar` (`docs/OMRI_KV_Paper2_Live_Cache_MRI.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) |
| **4b. Препринт №3 (`Arkon Tri-Engine Architecture`)** | Системная архитектура 3 физических движков (`arkond` `ISO C11 Q14.18` + `Mojo 1.2` SIMT/SIMD + `JAX Mosaic TPU Pallas` VMEM/MXU при `D ∈ {64, 128}`, `docs/Arkon_Paper3_Tri_Engine_Architecture.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25367892`](https://doi.org/10.5281/zenodo.25367892) |
| **4c. Препринт №4 (`Arkon Memory Ark & Epistemic Gate`)** | 4-ярусная обратимая («промываемая») память `L0–L3` (живой un-reader `WKV-7` + `ROSA-256` + `Q14.18 PK-64K` + `512`-шардовый `ARKMEM02` с `crypto-shredding`) и `Q14.18` эпистемический вентиль (`docs/Arkon_Paper4_Addressable_Washable_Epistemic_Memory.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25373011`](https://doi.org/10.5281/zenodo.25373011) |
| **4d. Препринт №5 (`Arkon-Stream Sub-2GiB & LookAtMyQuant Zero-RAM`)** | Послойный стриминг `7.2B` в `<= 2.00 GiB` VRAM + `1-Pass Null-Space Woodbury` (`3.50 GiB`) и 6 примитивов `2.0 bpw RHT+Trellis`, `ARKEMB01 0-RAM pread` и `ROSA-256` спекуляции (`docs/Arkon_Paper5_Sub2GB_Streaming_Adaptation_and_ZeroRAM_Quantization.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25380821`](https://doi.org/10.5281/zenodo.25380821) |
| **4e. Препринт №6 (`Woodbury Plugins, Cross-Engine Sockets, SEP-2640 ABTT & Alphabet-ROSA 256`)** | Безградиентная кристаллизация `.arkplug` (`T_DC` + риманова `LayerNorm`), `+0 Б` `INT4 Q4_0` компенсатор, сокеты живого стейта и смены поколений чекпойнта (`G1n -> G1m`), `108`-инструментный `SEP-2640 ABTT` радар и побайтовый `|V|=256` `StateGuidedAlphabetROSA` (`docs/Arkon_Paper6_GradientFree_Woodbury_Sockets_and_Alphabet_ROSA.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25392895`](https://doi.org/10.5281/zenodo.25392895) |
| **4f. Препринт №7 (`ARKQL Live State Patching, Origin Gate, System-1 Jev, Argmax-Identical ROSA Burst & 80 MiB mmap Commutator`)** | Декларативная `Q14.18` хирургия состояния (`ARKQL` Python == Safe-Rust `0` бит, `rank=8` `2.51 МБ` `.arkpatch`), замок `OriginAdmissionGate (48+16)`, `0`-токенный `System-1 Jev`, жадно-эквивалентная спекуляция `ROSA` (`384/384 = 100.0%` argmax parity), турнир `B=8` фальсификаторов и горячая коммутация `20` `.arkplug` в арене `80 МБ` (`docs/Arkon_Paper7_ARKQL_Origin_Gate_Speculative_Burst_and_Hot_Commutation.md` + PDF + LaTeX) | — *(отдельный препринт)* | [`10.5281/zenodo.25401816`](https://doi.org/10.5281/zenodo.25401816) |
| **4g. Препринт №8 (`Full-ELF Zero-Float arkond v1.0.12, ARKTPN01 1.60 bpw Panels, State-Bit-Lossless ROSA Burst, Conflict-DAG, ISRC Pruning & HTTP ARKQL`)** | Полное удаление FP-опкодов из всего ELF `arkond` (`0` на `x86_64` и `ARM64` через `intfmt.rs`), `1.60 bpw` Base-3 панели `ARKTPN01` (`0` бит расхождения на `5` ISA), побитово-точная спекуляция `Q14.18 ROSA` (`36/36` токенов и `0` бит стейта), безбарьерный `Conflict-DAG`, сертификаты `ISRC` (`bad_skips = 0`) и живой HTTP `/v1/arkql` (`docs/Arkon_Paper8_FullELF_ZeroFloat_Arkond_Ternary_Panels_and_Deterministic_DAG.md` + PDF + LaTeX) | — *(отдельный препринт)* | `v1.0.12` Zenodo preprint |
| **5. Что нового в `v1.0.6`** | Исправлены все `43/43` замечания Консилиума к коду сканера (`1` загрузка в `ModelSession`, `transformers 5.x` `DynamicCache`, `nf4_fp16`), добавлены `--emit-kivi-config`, `--rate-distortion`, `--verify-slim-recipe` (маргинальный `Split-Conformal` для одношаговой `KL` + парный `Passkey`), `--task-kernel`, `--mla-moe`, `Diff v2` и офлайн `--out-html` МРТ-Атлас | `5/5` бинарных CI-гейтов `PASS` на 4 KV-моделях + `100.0%` DPLR-аудит `RWKV-7` (`Tesla T4`) | [omri_v1_0_6_t4_verification_report.json](benchmarks/results/omri_v1_0_6_t4_verification_report.json) |


> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness` — честная локальная статистическая языковая система фиксированной памяти (`0 B/tok` KV-кэша, без сказок про `AI`, `SI` и `AGI`).**  
> **`Arkon` (`Ark-On` / `A-RK-ON`) does not mislead users or tell fairy tales about `AI`, `SI`, or `AGI` that do not exist — we call things by their true mathematical names and document how the system works down to the very last bit.**

[![CI (x86_64 + ARM64 · Zero-Float objdump · Python 3.10–3.12)](https://github.com/a-rk-on/arkon/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/arkon/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/arkond.svg)](https://crates.io/crates/arkond)
[![PyPI](https://img.shields.io/pypi/v/arkond.svg)](https://pypi.org/project/arkond/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![Zenodo Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25401587.svg)](https://doi.org/10.5281/zenodo.25401587)

> **Upstream Foundation (`RWKV-7`) & Native From-Scratch (`Arkon-Zero`) Provenance (`Apache-2.0`):**
> 1. **Production `7.2B` Ollama Distribution (`RWKV-7` by Bo Peng / `BlinkDL`):** Our `ollama run a-rk-on/arkon` desktop package does **not** claim authorship of `RWKV-7`; it redistributes the unmodified `Q4_K_M` GGUF conversion from [`shoumenchougou/RWKV7-G1n-7.2B-GGUF`](https://huggingface.co/shoumenchougou/RWKV7-G1n-7.2B-GGUF) (`SHA-256: 3b69c8d284d8496b…3384`, `4.27 GiB / 4.58 GB`) of **`RWKV7-G1n-7.2B-20261212-ctx65536`** created by **Bo Peng ([`BlinkDL`](https://github.com/BlinkDL/RWKV-LM)) and the RWKV Project** ([arXiv:2503.14456](https://arxiv.org/abs/2503.14456) · [`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1), `Apache-2.0`). Byte suffix lookup (`ROSA-256`) follows **BlinkDL's RWKV-8 `ROSA`** and Ukkonen / SAM-Decoding literature.
> 2. **Arkon's Own Systems & Native From-Scratch Architectural Proof (`v1.0.7`):** Arkon contributes the zero-crate `Rust + Portable C11` `Q14.18` integer engine **`arkond`** (`0` FP instructions), `.pth → .arkhal` exporter, `ROSA-256` C/Rust/Python index, dual Woodbury `.arkplug` readout solver, `JAX Pallas TPU` kernels, **and** our controlled from-scratch **`Arkon-Zero` Iso-FLOPs 3-Way Knockout Duel** (`0` foreign weights: **`160.16`** held-out Mean PPL vs. `219.85` Vanilla RWKV-7 **`-27.2%`** and `276.53` Vanilla Transformer **`-42.1%`**) alongside ongoing **`Arkon-Zero-3.0B-A1.1B`** (`3,000,608,260` params) native cloud pretraining. See [`NOTICE`](NOTICE), [`UPSTREAM.md`](UPSTREAM.md), and [`CHANGELOG.md`](CHANGELOG.md).

- **Official Website (B&W Light/Dark · Human View + `#engineers` Technical Spec):** https://a-rk-on.github.io *(mirror: https://a-rk-0n.github.io · direct engineer link: https://a-rk-on.github.io/#engineers)*
- **Source, Commit History & Releases (`v1.0.0 → v1.0.1 → v1.0.2 → v1.0.3 → v1.0.4 → v1.0.5 → v1.0.6 → v1.0.7 → v1.0.8 → v1.0.9 → v1.0.10 → v1.0.11 → v1.0.12`):** https://github.com/a-rk-on/arkon · [`CHANGELOG.md`](CHANGELOG.md) *(mirror: https://gitlab.com/a-rk-on/arkon)*
- **Weights & Adapters:** https://huggingface.co/a-rk-on/arkon · **1-Command Desktop Chat:** `ollama run a-rk-on/arkon`
- **Zero-Float `Q14.18` Daemon (`Rust + C11`, `0` third-party Cargo crates):** `cargo install arkond` · **Python Toolkit (`3.10–3.12`):** `pip install arkond`
- **Machine-Readable Manifest:** [`release-manifest.json`](release-manifest.json) · **Zenodo Archive DOI:** [10.5281/zenodo.25401587](https://doi.org/10.5281/zenodo.25401587) *(self-deposited software snapshot, not peer-reviewed)*

---


> **Статус человеческого аудита и масштабных заявлений (`Open Call for Independent Human Review`):** Код, математические стенды и 5 препринтов созданы в тандеме человека-архитектора (**Mike Mantush**) и ИИ-инструментов с многораундовым перекрёстным аудитом Консилиума ИИ-моделей, но **пока не проходили независимого внешнего code-review сторонними людьми-исследователями** (не используйте без собственной экспертной проверки в критичных медицинских или юридических контурах; мы открыто приглашаем внешних ревьюеров воспроизводить и критиковать любой стенд). Дуэль `Arkon-Zero` (`-42.1%` PPL против Трансформера) проведена честно при равных FLOPs на микро-масштабе (`~24M` параметров, `5.5M` токенов ≈ `0.22` токена/параметр, где `81.8%` выигрыша даёт локальная свёртка `Conv1D(k=4)`) и **не переносится автоматически на взрослые масштабы `1B–3B+`** до завершения крупномасштабного обучения.

# Part I — For Humans (Просто для людей: зачем это нужно и как запустить)

### 1. Что это такое в одном предложении / What `Arkon` (`Ark-On`) Is
**`Arkon` (`Ark-On` / `A-RK-ON`)** не вводит людей в заблуждение и не продаёт сказки про `AI`, `SI` и `AGI`, которых не существует — это честная локальная статистическая рекуррентная модель **`RWKV-7 7.2B`** для вашего компьютера (работает одной командой в `Ollama` без облачных серверов) плюс наши инженерные инструменты с открытым кодом до последнего бита (целочисленный движок `arkond` `Q14.18`, индекс точного поиска `ROSA-256` и собственная обучаемая с нуля архитектура `Arkon-Zero`).

- **`Ark-On` («Постоянный Ковчег» / Always-On Trainable Ark):** **`Ark`** — автономный **обучаемый** ковчег знаний на вашем собственном компьютере, ноутбуке или смартфоне. **`On`** — включён всегда, даже при отключённом интернете. Никаких утечек личных данных — ваши договоры, базы данных, исходный код, медицинские записи и личные заметки никогда не уходят на чужие серверы. Никаких ежемесячных подписок и банковских карт — всё абсолютно бесплатно. Никаких VPN и блокировок аккаунтов! Никаких серверов за $1 000 000 — работает практически на всём.
- **`A-RK-ON` (простыми словами):** **`A`** — точная работа с текстом и байтами · **`RK`** — компактное рекуррентное ядро (`RWKV-7`) · **`ON`** — автономная работа и фиксированный размер состояния диалога (`16.50 MiB` при `FP16`).

#### 1.2b. `Arkon v1.0.7` Tri-Engine Execution Suite (`arkond` + `mojo_wkv7` + `tpu_pallas_wkv7`) & Flagship Systems Paper #3

In `v1.0.7`, we open-source all **three specialized physical execution engines** of `Arkon` alongside **Self-Deposited CERN Zenodo Preprint #3** ([`docs/Arkon_Paper3_Tri_Engine_Architecture.md`](docs/Arkon_Paper3_Tri_Engine_Architecture.md) · PDF: [`paper/Arkon_Paper3_Tri_Engine_Architecture_v1_0_7.pdf`](paper/Arkon_Paper3_Tri_Engine_Architecture_v1_0_7.pdf) · LaTeX: [`paper/arkon_paper3_tri_engine_architecture.tex`](paper/arkon_paper3_tri_engine_architecture.tex) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25367892`](https://doi.org/10.5281/zenodo.25367892); Consilium verdict: **`9.39 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **Engine I — [`arkond/`](arkond/) (`v1.0.7`, `Rust 1.85 + Portable ISO C11 Q14.18`, `0` float instructions, `0` external Cargo crates):**
   - Verified **`0` floating-point instructions** across `15,432` `x86_64` and `14,352` `aarch64` `objdump -d` lines, and **`0 / 4,063,232` differing state bits** across `x86_64` vs `ARM64` (`qemu-aarch64-static`) and `1` vs `4` threads across both `D = 64` and `Arkon-Zero D = 128` (`SHA-256: 519d2959092bddea…`).
   - Post-Consilium upgrades: `_Static_assert` LUT & arithmetic-shift proofs, 128-bit `arkon_i128` UB-free accumulators, persistent cross-platform `POSIX + Win32` worker pool (**`2.48×`** `ReLU²` zero-skip speedup over dense on `7.2B` `ChannelMix` tile with `0` differing bits), pure-integer `CountSketch` in `rosa256.rs`, and built-in zero-Python `arkond --generate` over `ARKR1418` `.arkro` + `RWKV World` Byte-Trie — lifting 12-layer `0.1B` decode from `5.22` to **`15.29 tok/s` (`2.929×` ratio-of-medians over `v1.0.5`, `2.81×` faster than `PyTorch CPU FP32` with `0` floats)** and `202`-token long-prompt decode by **`3.93×`** (`23.11 tok/s` prefill vs `2.67 tok/s` `v1.0.5`) while preserving bit-identical `Q18` states!
2. **Engine II — [`mojo_wkv7/`](mojo_wkv7/) (`v2.0.0`, `Mojo 1.2.0 + MAX 26.7.0` Single-Source Register-Resident SIMT/SIMD GPU + Native `mmap` CPU):**
   - Single-source `wkv7_ops.mojo` (`1.25–2.50 KiB` `AddressSpace.SHARED`, `1×` SFU/channel, `max |y_GPU - y_CPU| ≤ 4.77e-7`) reaches **`1.445×` speedup over `OpenAI Triton 3.8.0`** at `Arkon-Zero D = 128, T = 512` on `Tesla T4` (`3.2221 ms` vs `4.6559 ms`, `149.5×` over `PyTorch Eager`).
   - `RWKV7MojoRunner` delivers **`2.12 ms`** live physical VRAM `CUDAGraph` `MiSS (r=64)` domain hot-swap on 32-layer `RWKV7-G1n-2.9B` (`28.36 tok/s` `FP16` decode), plus a **`359.98 KiB`** `0`-Python native CPU ELF (`rwkv7_native_cpu.mojo`, `34.49 tok/s` on `0.1B`, exact `KL = 0` `ReLU²` zero-skip).
3. **Engine III — [`tpu_pallas_wkv7/`](tpu_pallas_wkv7/) (`v2.0.0`, `JAX Mosaic TPU Pallas` VMEM + `128 × 128` Systolic `MXU` on 1-Chip `TPU v5 lite`):**
   - Exact unclamped `exp(-exp(w))` default (`clamp_w=None` supporting `Arkon-Zero Liquid dt` `w > -0.4`), `exact_schur_doubling_inverse_mxu` (`log2(K)` `MXU` doubling), `(8, 128)`-aligned `O(T)` VMEM micro-block writes, native `1-to-1` `[128, 128]` `rwkv7_pallas_vmem_d128` (`D = 128` with zero 2-head packing overhead: `2.9B D=128` `208`-tok TTFT `114.015 ms` vs `D=64` `115.259 ms`), `1`-chip `2.9B` `BF16 / W8A16 / W4A16` quantization (`109.44` / `177.64` / `144.01 tok/s`), and **`0.00013 ms`** zero-recompile host PyTree pointer swap (`34.451 ms` first post-switch step).

| Raw `WKV-7 DPLR` Shape `(B, T, H, D)` | Engine I: `arkond v1.0.7` (`1`-Core ISO C11 `Q14.18`, `0` FP) | Engine II: `mojo_wkv7 v2.0` (`Tesla T4` SIMT Register+SRAM) | Engine III: `tpu_pallas_wkv7 v2.0` (`1`-Chip `TPU v5 lite` VMEM) |
| :--- | :---: | :---: | :---: |
| `(1, 128, 64, 64)` | `464.38 ms` (`0` FP, err `1.11e-04`) | **`1.0629 ms`** (vs Triton `0.5427` = **`0.511×`**) | **`1.6051 ms`** (vs XLA `lax.scan` `2.8133` = **`1.75×`**) |
| `(1, 512, 64, 64)` | `1169.29 ms` (`0` FP, err `1.13e-04`) | **`2.3661 ms`** (vs Triton `1.1981` = **`0.506×`**) | **`5.5580 ms`** (vs XLA `lax.scan` `10.4259` = **`1.88×`**) |
| `(1, 128, 32, 128)` | `576.38 ms` (`0` FP, err `1.40e-04`) | **`1.3308 ms`** (vs Triton `1.1423` = **`0.858×`**) | **`2.3882 ms`** (vs XLA `lax.scan` `2.7845` = **`1.17×`**) |
| `(1, 512, 32, 128)` | `2297.17 ms` (`0` FP, err `1.61e-04`) | **`3.2221 ms`** (vs Triton `4.6559` = **`1.445×`**) | **`8.3933 ms`** (vs XLA `lax.scan` `9.7067` = **`1.16×`**) |

### 1.2c. `Arkon v1.0.8` Addressable, Reversible & Epistemic Memory Ark (`L0–L3`) & Flagship Systems Paper #4

In `v1.0.8`, we open-source the complete **Four-Tier Addressable, Reversible ("Washable"), and Epistemically Calibrated Memory Suite** alongside **Self-Deposited CERN Zenodo Preprint #4** ([`docs/Arkon_Paper4_Addressable_Washable_Epistemic_Memory.md`](docs/Arkon_Paper4_Addressable_Washable_Epistemic_Memory.md) · PDF: [`paper/Arkon_Paper4_Addressable_Washable_Epistemic_Memory_v1_0_8.pdf`](paper/Arkon_Paper4_Addressable_Washable_Epistemic_Memory_v1_0_8.pdf) · LaTeX: [`paper/arkon_paper4_addressable_washable_epistemic_memory.tex`](paper/arkon_paper4_addressable_washable_epistemic_memory.tex) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25373011`](https://doi.org/10.5281/zenodo.25373011); Consilium verdict: **`9.90 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **`7/7` Bit-Exact Cross-ISA Integer Determinism (`Windows 11 ARM64 == Linux x86_64`):** `0` differing bits across all 7 golden `SHA-256` digests (`4,097`-pt `Q24` Decimal Sine LUT error `0.9825 LSB`; `100,000`-step `±θ` closed-loop geodesic rollback `0 LSB`; `1,025`-pt `Q30->Q18` `ln_q18` max error `1 LSB`; `20/20` `SHA-256(washed) == SHA-256(never_inserted)` digest equalities on `512`-shard Gödel+Phasor).
2. **Tier `L0` — Live `WKV-7` Recurrent State Un-Reader ([`tpu_pallas_wkv7/arkon_wkv7_unreader.py`](tpu_pallas_wkv7/arkon_wkv7_unreader.py)):** Right-acting DPLR affine monoid $(\Phi_m, \Delta_m)$ + `float64` SVD Tikhonov spectral un-reader (`0` stored state snapshot) cuts `16`-token poisoned continuation `KL` on 32-layer `RWKV7-G1n-2.9B` from `1.7571` to **`1.3348` nats** (`canary prob` `0.17775` $\to$ **`0.00108`**), while `Arm 3a` (`1325.00 KiB/doc`) and `Arm 3b` exact monoid replay excise buried middle Document `#3` out of `7` (`n=64`) with **`100.00%` / `100.00%`** healthy retention and `KL = 0.008110` nats.
3. **Tiers `L1–L3` — Unified Zero-KV Document Ark ([`tools/arkon_document_ark.py`](tools/arkon_document_ark.py), [`tools/arkon_arkmem_v2.py`](tools/arkon_arkmem_v2.py), [`tools/arkon_arkmem_layer.py`](tools/arkon_arkmem_layer.py)):** Under zero-leakage domain-disjoint evaluation (`Domains 0..9 -> 10..19` on `RWKV7-G1n-2.9B`), unified `L1 ROSA-256` (`929`-pair length-preserving UTF-8 SAM) + `L2 Q14.18 64K Product-Key` (`ABTT + Hopfield + Null-Gate ∅`) + `L3 ARKMEM02` (`512`-shard Gödel Prime + encrypted `0-RAM pread` + per-slot `256`-bit key crypto-shredding) achieves **`100.00%`** exact-quote recall (`200.86 µs`), **`50.50%`** zero-ID paraphrase recall (vs `BM25` `8.00%`), **`80.00%`** OOD abstention, and **`100.00%`** `Float32 == Q14.18` agreement at **`6060.17 µs`** median latency.
4. **Pure-Integer `Q14.18` Epistemic Gate ([`tools/arkon_epistemic_decision.py`](tools/arkon_epistemic_decision.py)):** Jøsang Subjective-Logic Binomial Opinion $(b, d, u, a)$ + Conflict Mass $C$ + Decay-LLR $V_t$ (`N_cal=120 -> N_test=240`) lifts held-out 3-way accuracy from `18.75%` (raw softmax) to **`100.00%`**, cuts unanswerable hallucination from `100.00%` to **`0.00%`**, catches **`100.00%`** contradictory clauses, and reduces `AURC` from `0.67356` to **`0.00000`**.

### 1.2d. `Arkon v1.0.9` Sub-`2 GiB` Local Layer-Streaming Adaptation (`Arkon-Stream`), `0-RAM` Ultra-Low-Bit Quantization (`LookAtMyQuant-Arkon`) & Flagship Systems Paper #5

In `v1.0.9`, we open-source **`Arkon-Stream`** ([`tools/arkon_stream_2gb_trainer.py`](tools/arkon_stream_2gb_trainer.py), adapted & extended for stateful matrix-recurrent `WKV-7` + `1`-pass null-space Woodbury from `MakazhanAlpamys/Soup`, Apache-2.0) and **`LookAtMyQuant-Arkon`** ([`tools/arkon_lookatmyquant_kit.py`](tools/arkon_lookatmyquant_kit.py), adapted & extended for cross-ISA `Q14.18` from `ShinMegamiBoson/lookatmyquant`, MIT) alongside **Self-Deposited CERN Zenodo Preprint #5** ([`docs/Arkon_Paper5_Sub2GB_Streaming_Adaptation_and_ZeroRAM_Quantization.md`](docs/Arkon_Paper5_Sub2GB_Streaming_Adaptation_and_ZeroRAM_Quantization.md) · PDF: [`paper/Arkon_Paper5_Sub2GB_Streaming_Adaptation_and_ZeroRAM_Quantization_v1_0_9.pdf`](paper/Arkon_Paper5_Sub2GB_Streaming_Adaptation_and_ZeroRAM_Quantization_v1_0_9.pdf) · LaTeX: [`paper/arkon_paper5_sub2gb_streaming_and_zeroram_quantization.tex`](paper/arkon_paper5_sub2gb_streaming_and_zeroram_quantization.tex) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25380821`](https://doi.org/10.5281/zenodo.25380821); Consilium verdict: **`9.45 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **`5/5` Bit-Exact Cross-ISA Integer Determinism (`Windows 11 ARM64 == Linux x86_64`):** `0` differing bits across `Q14.18` integer `FWHT-64`, `FWHT-128`, 50-digit `Decimal` `2.0 bpw` `Row-Trellis` LUT, `ARKEMB01` positional `pread`, and `Q14.18` stateful recurrence under `Zero-Draft ROSA-256` speculative verification (`0 LSB` state and token drift vs `B=1`).
2. **Sub-`2.00 GiB` & `3.50 GiB` Hardware-Capped Execution & `1-Pass Null-Space Woodbury` Adaptation on Real 32-Layer `RWKV7-G1n-7.2B` ([`tools/arkon_stream_2gb_trainer.py`](tools/arkon_stream_2gb_trainer.py)):** Under a hardware-enforced **`2.00 GiB` CUDA driver cap** (`Arm 0` full `FP16` `13.41 GiB` OOM at layer `2/32`), `Arm 1` (`2` rotating layer buffers + `SharedEmbHeadPingPong` saving `512.00 MiB` + `128`-token analytical cross-entropy capping logit VRAM at `32.00 MiB` with `0` loss/grad discrepancy) runs all `32` layers of **`RWKV7-G1n-7.2B`** in **`1.460 GiB` active peak VRAM**. Under a **`3.50 GiB` cap**, `Arm 2` pins `2` central layers (`[15, 16]`, `2.802 GiB` active peak) and adapts `7.2B` across `n = 24` syntactically diverse specifications (`6` genres, `0` shared `13-grams`) in a single forward PCIe sweep (**`2.96×` less PCIe traffic** than equal-pinned 3-pass; **`3.15×`** vs unpinned 3-pass), improving **`24/24` (`100.00%`)** held-out passages (`mean NLL` `2.9485` $\to$ **`2.7754` nats**) with disjoint OOD `Slice D` `KL = 0.00222` nats and `3/3` `ShipGate v2` auto-rollback verification.
3. **Six Zero-Leakage Ultra-Low-Bit & Zero-RAM Primitives on Live `RWKV7-G1n-2.9B` ([`tools/arkon_lookatmyquant_kit.py`](tools/arkon_lookatmyquant_kit.py)):** `Split A -> Held-Out Split B` `RHT + Row-Trellis 2.0 bpw + +0 B qad_spine` lowers `2`-bit output `MSE` **`2.07×`** vs scalar `2`-bit `RTN`; simultaneous `32`-layer `W4/W2` (`3.00 bpw`) empirical minimax scheduling lowers held-out worst-domain `KL` **`2.16×`** vs First-16 (`2.96718` nats); `ARKEMB01` eliminates `640 MiB` of user-space embedding RAM at **`0 LSB`** error (`2,350.7×` less SSD I/O at $T=32$); `Stacked MoE` cuts cold expert loads **`40.25×`**; `Zero-Draft ROSA-256` (`0 B` draft model) cuts `2.9B` forward passes **`4.00×`** on structured JSON/code/SQL (vs honest `1.00×` free-prose negative control); and `Sovereign 0.00556%` spine bake-in (`0` `FFN/Emb` `SHA-256` violations) lifts unseen `n=24` self-ID to **`20/24` (`83.33%`)**.

### 1.2e. `Arkon v1.0.10` Gradient-Free Woodbury Plugin Algebra, Cross-Engine `.arkdb` / Base Sockets, `SEP-2640` `ABTT` Routing, BPE-Free `|V| = 256` Alphabet-ROSA & Flagship Systems Paper #6

In `v1.0.10`, we harden and open-source the **7-module Closed-Form Woodbury, Cross-Quantization / Cross-Checkpoint Socket, `.arkdb` Routing, and `|V| = 256` Alphabet-ROSA Suite** ([`tools/arkon_woodbury_crystallizer.py`](tools/arkon_woodbury_crystallizer.py), [`tools/arkon_int4_adapter_compensator.py`](tools/arkon_int4_adapter_compensator.py), [`tools/arkon_state_socket.py`](tools/arkon_state_socket.py), [`tools/arkon_base_socket.py`](tools/arkon_base_socket.py), [`tools/arkon_project_db.py`](tools/arkon_project_db.py), [`tools/arkon_alphabet_rosa.py`](tools/arkon_alphabet_rosa.py), [`tools/arkon_state_guided_rosa.py`](tools/arkon_state_guided_rosa.py)) alongside **Self-Deposited CERN Zenodo Preprint #6** ([`docs/Arkon_Paper6_GradientFree_Woodbury_Sockets_and_Alphabet_ROSA.md`](docs/Arkon_Paper6_GradientFree_Woodbury_Sockets_and_Alphabet_ROSA.md) · PDF: [`paper/Arkon_Paper6_GradientFree_Woodbury_Sockets_and_Alphabet_ROSA_v1_0_10.pdf`](paper/Arkon_Paper6_GradientFree_Woodbury_Sockets_and_Alphabet_ROSA_v1_0_10.pdf) · LaTeX: [`paper/arkon_paper6_woodbury_sockets_and_alphabet_rosa.tex`](paper/arkon_paper6_woodbury_sockets_and_alphabet_rosa.tex) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25392895`](https://doi.org/10.5281/zenodo.25392895); Consilium verdict: **`9.90 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **`5/5` Bit-Exact Cross-ISA Automaton, Bijective UTF-8 & ACI CRDT Determinism (`Windows 11 ARM64 == Linux x86_64`):** `0` differing bits across `65,536`-entry bijective RU+ASCII UTF-8 case-folding, `|V| = 256` `StateGuidedAlphabetROSA` multi-endpos SAM transitions, canonical `StateGuidedMultiEndposROSA` DAWG indexing, `CRDTLWWPluginRegistry` ACI Join-Semilattice tie-breaking (`A ⊔ B == B ⊔ A`), and `SEP-2640` full-record canonical `SHA-256` digests.
2. **Sleepless Closed-Form `.arkplug` Woodbury Crystallizer & `+0 B` `INT4 Q4_0` Adapter Compensator:** $T_{\text{DC}}$ non-negative `ReLU²` balancing + Riemannian `LayerNorm` $\{1, \hat{x}\}^\perp$ Newton-Margin targets crystallize `r = 16` top-8-layer readout plugins on live **`RWKV7-G1n-2.9B`** in **`1249.61 ms`** (`0` backprop, **`19.18×` faster** than 20-step `AdamW`), lowering unseen Split-B specification `NLL` (`0` shared 13/8-grams) from `3.8373` to **`3.2313` nats** (`24/24` = **`100.00%`** improved, `Slice D` `KL = 0.02711` nats). Centered-variance Ledoit–Wolf `INT4 Q4_0` compensation across all `192` projections (**`+0 B` runtime overhead**) lowers held-out continuation `KL` vs `FP16` by **`13.30×`** (`4a`: `0.01286` nats) and **`12.13×`** (`4b`: `0.01409` nats vs `0.17100`).
3. **Cross-Quantization `BilinearLiveStateSocket` & Real Cross-Checkpoint `UniversalBaseAlignmentSocket` (`RWKV7-G1n-2.9B -> RWKV7-G1m-2.9B`):** `BilinearLiveStateSocket (r=1)` (`886.4 KiB`, `0.7673 ms` GPU `einsum`) migrates live `Edge Q4_0 -> Cloud FP16` states without re-reading history (`KL` `0.07392` $\to$ **`0.06013` nats**) while Clean Cloud `FP16` Teacher States injected into `Edge Q4_0` beat native `Q4_0` reading **`1.17×`**. Offline folding (`47.015 ms/plugin`, `0.000%` runtime overhead, `0` plugins seen during unlabeled socket fit) transfers all `24` `G1n-2.9B` plugins zero-shot onto real **`RWKV7-G1m-2.9B`**, improving **`24/24` (`100.00%`)** specifications (`3.8488` $\to$ **`3.2414` nats**).
4. **`108`-Tool `SEP-2640` `ABTT` Dual-Channel Radar, `.arkdb` `<think>` Bit-Exact Forking & BPE-Free `|V| = 256` `StateGuidedAlphabetROSA`:** Unsupervised `ABTT (n_pcs=3)` collapses Layer-28 off-diagonal cosine from `0.9283` to **`0.3657`**, reaching **`62/96` (`64.58%`)** blind `108`-tool accuracy (**`-99.36%`** prompt tokens in `1.557 ms/query`), while `.arkdb` canonical `<think>` replay preserves **`0.000000` (`0 ULP`)** state drift across `24/24` forks (vs `4.17%` visible-only). On `40` competing modules (**`0.00 MiB` GPU VRAM growth**), `|V| = 256` `StateGuidedAlphabetROSA` resolves **`24/24`** shared-prefix queries (vs `0/24` single-endpos `max j`) and beats `|V| = 65,536` `Token-ROSA` **`100.00%` vs `0.00%`** across `n = 48` BPE-shattering trials, while single-Cholesky Böhning-Woodbury (`η = 2.0`) compresses `2.9B` vocabulary I/O **`51.20×`** (`1.5000 BPB`).

### 1.2f. `Arkon v1.0.11` Live `Q14.18` State Tomography & Transactional Patching (`ARKQL`), Dual-Zone `OriginAdmissionGate`, Zero-Token `System-1 Jev`, Argmax-Token-Identical `ROSA` Burst-Drafting, `B=8` Falsifiers, `80 MiB mmap` Hot-Commutation, Cloud TPU Notebooks & Systems Paper #7

In `v1.0.11`, we open-source the **6-module Live Recurrent State Control, Zero-Token Readout, Argmax-Token-Identical Speculative Burst, and Bounded-`mmap` Commutation Suite** ([`tools/arkon_arkql_live_tomography.py`](tools/arkon_arkql_live_tomography.py), Safe-Rust [`arkond/src/arkql_engine.rs`](arkond/src/arkql_engine.rs), [`tools/arkon_origin_admission_gate.py`](tools/arkon_origin_admission_gate.py), [`tools/arkon_jev_system1_think_gear.py`](tools/arkon_jev_system1_think_gear.py), [`tools/arkon_rosa_burst_drafter.py`](tools/arkon_rosa_burst_drafter.py), [`tools/arkon_prosecutor_falsifier_b8.py`](tools/arkon_prosecutor_falsifier_b8.py), [`tools/arkon_tokenwise_plugin_commutator.py`](tools/arkon_tokenwise_plugin_commutator.py)) plus **3 1-Click Cloud TPU Notebooks** ([`notebooks/RWKV7_Colab_SingleChip_TPU_v5e1_INT8_INT4.ipynb`](notebooks/RWKV7_Colab_SingleChip_TPU_v5e1_INT8_INT4.ipynb), [`notebooks/RWKV7_Pallas_VMEM_TPU_v5e8_128GB.ipynb`](notebooks/RWKV7_Pallas_VMEM_TPU_v5e8_128GB.ipynb), [`notebooks/RWKV7_TorchTPU_Colab_Training.ipynb`](notebooks/RWKV7_TorchTPU_Colab_Training.ipynb)) alongside **Self-Deposited CERN Zenodo Preprint #7** ([`docs/Arkon_Paper7_ARKQL_Origin_Gate_Speculative_Burst_and_Hot_Commutation.md`](docs/Arkon_Paper7_ARKQL_Origin_Gate_Speculative_Burst_and_Hot_Commutation.md) · PDF: [`paper/Arkon_Paper7_ARKQL_Origin_Gate_Speculative_Burst_and_Hot_Commutation_v1_0_11.pdf`](paper/Arkon_Paper7_ARKQL_Origin_Gate_Speculative_Burst_and_Hot_Commutation_v1_0_11.pdf) · LaTeX: [`paper/arkon_paper7_arkql_origin_burst_and_commutation.tex`](paper/arkon_paper7_arkql_origin_burst_and_commutation.tex) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25401816`](https://doi.org/10.5281/zenodo.25401816); Consilium verdict: **`9.70 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **`5/5` Cross-ISA `SHA-256` Parity & `800`-Statement `Python == Safe-Rust` `0`-Bit Equivalence:** `0` differing bits across `Windows 11 ARM64` and `Linux x86_64`, plus **`0` differing bits out of `4,194,304` `Q14.18` state bits** between Python `ArkqlLiveEngine` and compiled `#![forbid(unsafe_code)]` `arkond/src/arkql_engine.rs` (`646.4 KiB` binary, `0` external crates, **`10.83 ms`** median `1,280`-head tomography).
2. **`ARKQL` Live Recurrent State Patching (`Pareto` Verified) & Dual-Zone `48+16` `OriginAdmissionGate`:** Targeted `rank=8` (`640`-head) `ARKPCH01` `.arkpatch` low-rank state patches (`2565.2 KiB` = `2.51 MiB`, `12.53%` of `20.0 MiB` `Q14.18` state; `769.1 ms`, **`9.98×`** faster than `7,676.4 ms` history re-read; `F1_rel = 1.0000`, `F1_abs = 0.4076`; Pareto `32/96/256/640` heads: `0.0% / 4.2% / 66.7% / 100.0%`) lift joint `(primary + neighbor)` survival on live **`RWKV7-G1n-2.9B`** from `4.2%` (corrupted) and `0.0%` (blind reset) to **`24/24` (`100.0%`)** with `24/24` `0`-bit `REVERT PATCH` roundtrips. `OriginAdmissionGate` freezes `48:64` slow factual anchor channels ($\Delta S_{48:64} \equiv 0$, `0.0` drift vs `25.27` ungated) during untrusted `<think>` / RAG floods, lifting factual retention from `4.2%` (`3/24 = 12.5%` inverted-zone control) to **`24/24` (`100.0%`)**.
3. **Zero-Token `System-1 Jev` Readout, `StateLoopTraceGuard`, Argmax-Token-Identical `ROSA` Burst-Drafting & `2×2` `B=8` Falsifier Factorial:** Dual Woodbury `System-1 Jev` (`0` decode tokens, `4.42 ms/query`, **`289.9×`** faster readout / **`5.76×`** E2E vs `16`-token AR) achieves **`44/48` (`91.7%`)** blind choice accuracy (`0` shared 13/8-grams, `100%/100%` `NOUL` P/R; uncalibrated softmax `ECE = 0.364` flagged as Class III calibration debt), while `StateLoopTraceGuard` escapes **`20/20` (`100.0%`)** cyclic `<think>` trajectories (`0/20` `Slice D` false triggers). Zero-model `|V|=256` `ROSA` burst-drafting (`+0 B` draft VRAM, **`384/384` = `100.0%` argmax greedy token parity** across `K ∈ {8, 16, 32}`; `0.127–0.235` `cuBLAS GEMV/GEMM` FP16/FP32 float `WKV` drift) emits **`5.73` tok/pass** (**`2.18×`** wall speedup to **`25.73 tok/s`** at `K_max=32`), and `B=8` `ABTT` orthogonal authors (`EffRank_2 = 6.00`) + `2` neuro-symbolic Prosecutor-Falsifiers reach **`36/36` (`100.0%`)** vs `18/36` (`50.0%`) `Arm 3b` prosecutors-only on homogeneous clones ($p_{\text{H4}} = 7.63 \times 10^{-6}$) and `0.0%` majority vote.
4. **Bounded `80.0 MiB` `ARKHAL01 mmap` `Top-2` `.arkplug` Hot-Commutation (`20` Plugins = `300 MiB` SSD Bank):** Re-routing every `16` tokens via a `33.7 KiB` L1 table (`0.303 ms`) with `48+16` `InterPluginPhaseGate48x16` (`45.0 / 80.0 MiB` peak arena, `-15.07 MiB` RSS delta over `300` swaps) lifts exact `4`-phase pipeline completion from `0.0%` (`Sum-20` soup), `0.0%` (prompt-start `Top-1`), and `25.0%` (`6/24` unramped hard switch, $p_{\text{H3}} = 0.0156$; `96`-window `83/96` vs `70/96`, $p = 0.000244$) to **`13/24` (`54.2%`)** (`16/16` `Null-Gate ∅` specificity on `Slice D`).

### 1.2g. `Arkon v1.0.12` Full-ELF Zero-Float `arkond`, `ARKTPN01` (`1.60 bpw`) Base-3 Panel GEMM, State-Bit-Lossless `Q14.18` `ROSA` Speculative Bursting, Barrier-Free `Conflict-DAG`, Certified `ISRC` Readout Pruning, Live HTTP `/v1/arkql` & Systems Paper #8

In `v1.0.12`, we upgrade the native zero-dependency `Rust + C11 Q14.18` **`arkond`** runtime ([`arkond/src/intfmt.rs`](arkond/src/intfmt.rs), [`arkond/src/hal_openset_panel_q14_18.c`](arkond/src/hal_openset_panel_q14_18.c), [`arkond/src/openset_accel.rs`](arkond/src/openset_accel.rs), [`arkond/src/hal_unhobblex_dag_q14_18.c`](arkond/src/hal_unhobblex_dag_q14_18.c), [`arkond/src/arkql_engine.rs`](arkond/src/arkql_engine.rs), [`tools/arkond_zero_float_gate.py`](tools/arkond_zero_float_gate.py), [`tools/arkon_openset_cpu_accelerations.py`](tools/arkon_openset_cpu_accelerations.py), [`tools/arkon_unhobblex_deterministic_parallel.py`](tools/arkon_unhobblex_deterministic_parallel.py)) alongside **Self-Deposited CERN Zenodo Preprint #8** ([`docs/Arkon_Paper8_FullELF_ZeroFloat_Arkond_Ternary_Panels_and_Deterministic_DAG.md`](docs/Arkon_Paper8_FullELF_ZeroFloat_Arkond_Ternary_Panels_and_Deterministic_DAG.md) · PDF: [`paper/Arkon_Paper8_FullELF_ZeroFloat_Arkond_Ternary_Panels_and_Deterministic_DAG_v1_0_12.pdf`](paper/Arkon_Paper8_FullELF_ZeroFloat_Arkond_Ternary_Panels_and_Deterministic_DAG_v1_0_12.pdf) · LaTeX: [`paper/arkon_paper8_fullelf_zerofloat_arkond.tex`](paper/arkon_paper8_fullelf_zerofloat_arkond.tex); Consilium verdict: **`9.79 / 10 Freeze Ready`**; *self-deposited scientific preprint on CERN Zenodo, not peer-reviewed by an academic journal or conference*):

1. **Hardened Full-ELF Dual-ISA Zero-Float Guarantee (`0` FP Opcodes Across Entire Linked Binaries):** Closing AT&T/x87/ARM64 mnemonic blind spots in `tools/arkond_zero_float_gate.py` while scaling `u128` round-half-even decimal telemetry (`arkond/src/intfmt.rs`) across all `+4` newly integrated subsystems preserves **`0` FP opcodes** on `Linux x86_64` (`931.3 KiB`) and **`0` FP opcodes** on `Linux ARM64` (`900.8 KiB`, `0` across all `3` C11 `.o` kernels vs `19` / `20` FP opcodes caught in a `10`-line `f64`-telemetry Rust control), while fixing `VmRSS` `/proc/self/status` KiB-to-MiB scaling and live `prefill_tok_per_s` telemetry.
2. **`ARKTPN01` Pre-Baked `16`-Row Base-3 (`1.60 bpw`) Zero-Float Panel GEMM (`openset-llm` MIT Lineage) & Honest PTQ Boundary:** Packing `5` trits/byte (`3^5 = 243 <= 256`) with `128`-bit group-flush accumulation produces **`0` differing bits** across `M = 1 == M = 8` and all **`5` cross-ISA engines** (`Windows 11 ARM64 == x86_64 Scalar == x86_64 AVX2 == ARM64 NEON v8.0 == ARM64 DotProd v8.2`), compressing FFN matrices **`4.26×` vs `INT8`** (**`8.52×` vs `BF16`**) and accelerating `ChannelMix` (`81.8%` natural `ReLU²` sparsity) by **`4.96×`** (`0.1B`), **`5.32×`** (`2.9B`), and **`4.83×`** (`7.2B` scale), while transparently documenting `NR #1` (`INT8 ARKQ1418`: `0.00109` nats KL vs `9.89` nats for naive all-`12`-layer `1.60 bpw` PTQ without QAT).
3. **State-Bit-Lossless `Q14.18` `ROSA` Speculative Bursting (Closing Paper #7 `NR #16`) & Agentic Safeguards:** Snapshotting the full sufficient state $\xi_t = (\text{wkv\_q18}, \text{att\_prev\_q16}, \text{ffn\_prev\_q16}, \text{step\_count})$ inside `arkond --generate --rosa-burst` on real `RWKV7-G1d-0.1B` (`n = 36` `16`-tok + `n = 12` `64`-tok) achieves **`36/36` (`100.0%`) greedy token parity AND `36/36` (`100.0%`) `0`-bit `Q14.18` `WKV` state `SHA-256` parity** (`6/6` `ARM64 == x86_64`, `12/12` on `64`-tok), cutting `Code` forward sweeps by **`2.61×–2.64×`**, paired with `BayesianSpecDepthControllerQ18` (`1540.5` vs `977.9 tok/s` no-shadow), `DivergenceSignatureArkdbPool` (`86.54%` vs `0.0%` 3-slot LRU), and `OovGuardedShortlistHeadQ16` (`42/48` vs `25/48` unguarded).
4. **Barrier-Free Non-Commutative `Conflict-DAG`, Three-Regime `128`-Bit `ISRC` Readout Pruning Double Dissociation (`UnhobbleX` MIT Lineage) & Live HTTP `/v1/arkql`:** `arkuhx_dag_exec_q18` guarantees **`0` differing bits** across `1, 2, 4, 8` POSIX threads and `4` OS/ISA hosts (`1.71×–1.82×` on `2`-vCPU cloud Xeon). Across `26,214,400` shadow-verified `(mode, query, row)` checks (`7,340,032` unique `(query, row)` pairs, **`bad_skips = 0`**), `1`-scalar Panel Hölder prunes `99.66%` on Zipf vocabularies yet collapses to `0.000%` on uniform-norm structured Woodbury rank-`24` heads (`65,536×768`), where `128`-bit ceiling **Integer Subspace-Residual Cauchy (`ISRC`)** certificates prune **`92.174%` ($R = 16$) and `99.988%` ($R = 32, 64$; `8.2` rows/query!)**, while $S^{D-1}$ concentration of measure (`NR #2`) forces worst-case norm bounds to `0.000%` on unconstrained full-rank base `RWKV7-0.1B/2.9B` heads, and live HTTP `POST /v1/arkql` inspects `144` heads in **`48.03 ms`** (`< 50 ms`) with **`36/36` (`100.0%`)** adversarial Red-Team & `0`-bit `ROLLBACK` integrity.

### 1.3. `OMRI` (`Open LLM MRI`) & `OMRI-KV` (`v1.0.5` Companion Mechanistic Tomography Suite + 2 CERN-Registered Scientific Papers)

In `v1.0.5`, we release **`OMRI` (`Open LLM MRI`, `pip install omri` / `cargo install omri` · CERN Zenodo Software DOI: [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409))** as a standalone vendor-neutral diagnostic suite alongside two CERN-registered multi-round Consilium-audited scientific papers and direct GitHub Release / Hugging Face archival of the `285.06 MiB` `Arkon-Zero` Iso-FLOPs Duel weights (`arkon_zero_duel_native_weights.pt`, `SHA-256: 6c226f53d59b3f5cd1778e150af982a2fe11d96a9f56b25289cb0fd028a6375c`):

1. **Paper #1 — `OMRI` (`Levels 1–5` Weight, Memory-Horizon & Causal Knockout MRI; `9.61 / 10 Freeze Ready` across 4 blind Consilium rounds):** [`docs/16_Arkon_v1_0_6_Universal_Neural_MRI_Paper.md`](docs/16_Arkon_v1_0_6_Universal_Neural_MRI_Paper.md) · PDF: [`paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf`](paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf) · LaTeX: [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) · CERN Zenodo DOI: [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) · Scanner: [`tools/universal_layer_mri.py`](tools/universal_layer_mri.py) (`SHA-256: 638ae2a7121bd1f9b051548a00c91fb548ef016845bf900d18bc89636cb9be5b`).
   - Audits **10 open-weight checkpoints across 9 model families** (`Qwen2.5`, `Qwen3`, `Llama-3.2`, `Gemma-2`, `Mistral-7B SWA`, `Phi-4`, `IBM Granite-4 Hybrid`, `DeepSeek-V2-Lite MLA`, `Falcon-Mamba`, `BlinkDL RWKV-7 7.2B`) + **72-run (`12` configs × `6` seeds) `Arkon-Zero` causal factorization** proving `Causal Conv1D(k=4)` accounts for **`81.8%`** (`-0.2318` nats, $p_{\text{Holm}} < 10^{-4}$) of the `A4 → A5` neural gain while exact continuation-state ablation proves `RWKV-7` requires `16.00 MiB` WKV + `0.50 MiB` Token-Shift (`KL = 6.08` nats when Token-Shift is zeroed).
2. **Paper #2 — `OMRI-KV` (`Levels KV-0..KV-3` Counterfactual Live `past_key_values` Tomography; `9.69 / 10 Freeze Ready` across 4 blind Consilium rounds):** [`docs/18_OMRI_KV_Live_Cache_Tomography_Paper.md`](docs/18_OMRI_KV_Live_Cache_Tomography_Paper.md) · PDF: [`paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf`](paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf) · LaTeX: [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) · CERN Zenodo DOI: [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) · Scanners: [`tools/omri_kv_cache_scanner.py`](tools/omri_kv_cache_scanner.py) & [`tools/omri_unified_scanner.py`](tools/omri_unified_scanner.py).
   - Audits **8 open checkpoints up to `7.24B`** + untrained `C0 Step-0 Random-Init RoPE` + **`3,840` zero-leakage paired `n = 48` passkey evaluations**: proves within-model `Pre-RoPE` inverse rotation cuts standardized `Key` stable rank in half and drops centered `K-SVD(r=16)` `KL` by **`2.17×–5.81×`** below `V-SVD(r=16)`; closes the causal `KL` loop separating additive `k_proj.bias` (`−R_{θ,t} b_K` alone drops `Qwen2.5-3B` per-token `K-INT4` `KL` by **`587.0×`**) from multiplicative `k_norm` $\gamma$ (`Un-RoPE /γ` drops `Qwen3-1.7B` `KL` by **`68.2×`**, forward `γ:=1` by **`502.3×`**); refutes `<bos>`-only sink attribution across `8/8` models + `M1-NoBOS`; and proves `Query-Window SnapKV-132` beats `Pre-Query H2O-132` on `8/8` models ($p_{\text{H8}} \le 1.19\times 10^{-7}$) while `True Streaming KIVI` (`65.53%` net saved) matches `Full KV` ($p_{\text{H8}} = 1.000$).

```bash
pip install omri==1.0.6
python -B tools/omri_unified_scanner.py --model Qwen/Qwen2.5-3B --dtype float16 --out unified_mri.json
```

## 2. Быстрый запуск одной командой и честные требования к железу
```bash
# 1. Установите бесплатный Ollama с https://ollama.com (Windows, macOS, Linux)
# 2. Выполните одну команду в терминале:
ollama run a-rk-on/arkon
```
- **ПК и ноутбуки (`Windows`, `macOS` включая `Apple M1–M4`, `Linux`):** запускается полная модель **`7.2B`** (`4.27 GiB / 4.58 GB`, от `8 GiB` свободной ОЗУ или `6–8 GiB` VRAM). Холодное чтение контекста на `Tesla T4`: **`758–848 tok/s`**, генерация ответа: **`30.0–35.5 tok/s`** (`~15–40 tok/s` на домашних NVIDIA RTX / Apple M-серии; `~3–8 tok/s` только на CPU).
- **Смартфоны и `ARM64`-устройства (честное разграничение):** полная модель `7.2B` (`4.27 GiB`) предназначена для ПК и ноутбуков; на смартфонах запускаются компактные модели **`0.1B–1.5B`**, нативный `ARM64`-движок **`arkond`** (`931.3 KiB`) либо локальное подключение телефона по домашнему Wi-Fi к ноутбуку без выхода в интернет.
- **Приватность и проверка фактов:** **`0` байт вашего текста уходит на внешние серверы**. Как и любая статистическая модель класса `7B`, она может ошибаться — всегда проверяйте юридические, финансовые и медицинские выводы.

### 3. Какие проблемы решает (и что проверено экспериментами)
1. **Локальная работа без облачной подписки:** полный `HumanEval-164`: **`107/164 = 65.24%`** против **`126/164 = 76.83%`** у трансформера `Qwen2.5-7B-Instruct Q4_K_M` на той же карте `Tesla T4`; математика `GSM8K` (`N=150`): **`115/150 = 76.67%`**; `MMLU` (`N=150`, 0-shot): **`82/150 = 54.67%`**.
2. **Нерастущее рекуррентное состояние (`0 B` KV-кэша):** при изменении окна контекста `num_ctx` с `4K` до `32K` на `Tesla T4` видеопамять трансформера `Qwen2.5-7B-Instruct Q4_K_M` вырастает на **`+1,768 MiB`**, тогда как у `RWKV7-G1n-7.2B` буфер состояния `llama_memory_recurrent` остаётся константным (**`33.00 MiB` `FP32`** / `16.50 MiB` `FP16`).
3. **Полный тест `N = 30` на точный поиск кода в `16 384` токенах (вопрос ДО и ПОСЛЕ текста) + многоключевой индекс `ROSA-256`:** на чекпоинте `RWKV7-G1n-7.2B` (`ctx65536`) одиночный выделенный 8-символьный ключ в потоке `16 384` токенов удерживается чистой моделью как при вопросе *до* текста (`Question → 16K Doc`: **`30/30 = 100.0%`**, и `8/10` при перефразировке), так и при вопросе *в самом конце после* текста с якорным префиксом ответа (`16K Doc → Question`: **`30/30 = 100.0%`**, `95% CI [88.65%, 100.0%]`; тогда как в свободном формате без префикса в `v1.0.1` было `1/3 = 33.3%`, а при сотнях конкурирующих идентификаторов в большой кодовой базе любое фиксированное состояние `16.50 MiB` неизбежно сжимает детали по принципу Дирихле). Для гарантированного дословного поиска десятков и тысяч ключей внешний индекс **`ROSA-256`** даёт **`30/30 (100.0%)`** и ускоряет многократный поиск произвольных общих подстрок в **`127×–135×`** после индексации (`153.2 ms` с учётом сборки против `2 267.6 ms` линейного сканирования на `1 000` запросах = **`14.8×` быстрее сквозным образом**). *(Индекс `ROSA-256`, `.arkplug` и `arkond` — отдельные инструменты Python/Rust для разработчиков, не встроенные в стандартный `ollama run`.)*
4. **Доказательство собственной архитектуры с нуля (`Arkon-Zero`, `0` чужих весов):** в честной дуэли с нуля при одинаковых данных (`5.53M` токенов) и меньшем числе активных параметров (`24.37M` против `25.70M` у Трансформера) наш стек **`Arkon-Zero`** снизил ошибку (Mean Perplexity) на **`-42.1%` против Трансформера** (`160.16` против `276.53`, в том числе в **`2.62×` лучше на русском языке** и в **`1.67×` на коде Python**) и на **`-27.2%` против базового `RWKV-7`** (`219.85`). Параллельно в облаке уже идёт обучение с нуля флагманской **`Arkon-Zero-3.0B-A1.1B`** (`3 000 608 260` параметров).

### 4. Кто это сделал, на чём и сколько это стоило / Who Built This, On What Hardware & What It Cost

| Пункт / Axis | Честный факт / Verified Fact |
| :--- | :--- |
| **Идея, архитектура видения и руководство** | **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) |
| **Инженерная реализация кода и стендов** | **`Gemini 4 Carbon`** *(в среде Google Antigravity)* + внешний трёхэтапный аудит Консилиума моделей; базовая открытая архитектура и веса `RWKV-7` — **Bo Peng (`BlinkDL`) & RWKV Project** (`Apache-2.0`) |
| **Хронология проекта (от 1-го сообщения до 1-го релиза)** | Старт: **`23.11.2026` (`15:39`)** → Релиз `v1.0.0`: **`15.12.2026`** · Итог: **`22 календарных дня` (`~528 часов`)** *(обновление `v1.0.12` — `2026-12-19 UTC`)* |
| **На чём это сделано (локально + облако)** | Ноутбук **`TCL B220G`** (`Qualcomm Snapdragon 7c` 8-core Kryo 468 `ARM64` [линейка `7c`] / `4 GB RAM` / `128 GB SSD`, `< 4 GB` свободно на диске `C:`) + облачные среды **`Google Colab`** и **`Kaggle`** (`CPU`, `Tesla T4 GPU`, `TPU v5e`) |
| **Полная стоимость проекта** | **`$350`** за всё время (**100% суммы ушло на подписки `AI Pro` и `AI Ultra`**; `$0` на аренду серверов, `$0` на хостинг/рекламу, `$0` внешних инвестиций) |

---

# Part II — For Engineers & LLM Auditors (Technical Specification & Reproducible Benchmarks)

## 1. Three-Backend Support Matrix & Exact 3-Way State Byte Accounting (`F7`)

| Capability / Numerical Contract | `GGUF / Ollama` (`llama.cpp`) | `arkond` (`Rust + Portable C11 Q14.18`) | `python/arkon` (`JAX Pallas TPU, PyTorch & NumPy`) |
| :--- | :--- | :--- | :--- |
| **Full `7.2B` LLM text generation** | **Supported** (`Q4_K_M .gguf`, `4.27 GiB / 4.58 GB`) | **Supported (`v1.0.7`)** (loads `rwkv7_g1n_7b2_q1418.arkhal` `6.6 GiB` from HF via [`tools/run_arkond_chat.py`](tools/run_arkond_chat.py); does **not** load `.gguf`) | **Experimental** (`TPU v5e-1 / v5e-8` `RWKV-7` & native `Arkon-Zero-3.0B` engines included) |
| **End-to-end real `RWKV-7` checkpoint execution** | **Yes** (`RWKV7-G1n-7.2B Q4_K_M` verified on `Tesla T4`) | **Verified on BOTH full 32-layer `RWKV7-G1n-7.2B`** (`0 / 268.4M` differing `Q14.18` state bits between `x86_64` & `ARM64`; `96.88%` Top-1 / `100.0%` Top-5 of `Q14.18 + INT8` readout vs `PyTorch FP32`) **& 12-layer `0.1B`** (`105.1 MiB` `.arkhal`, `0` FP insns, `98.83%` Top-1 vs PyTorch `FP32`) | **Yes** (NumPy `int64` reference HAL & JAX/PyTorch runners) |
| **Arithmetic, LUTs & Rounding (`F2, F5, F6`)** | Floating-point (`Q4_K_M → FP16/FP32`) | **Zero-float `int32 Q14.18` state** (`int64` accumulators, `Q24` 256-entry linearly interpolated 50-digit LUTs + `1 - λ + λ²/2` Taylor decay branch, ISO C11 `_Static_assert` on arithmetic shift, portable `x86_64` default) | Floating-point (`BF16 / FP32`) + exact `int64` NumPy simulator |
| **Cross-ISA Bit-Exact `SHA-256`** | **No** (FP rounding drift across CPU/CUDA/Metal) | **CI Verified + `objdump -d` Gated** (**`Linux x86_64 == Linux ARM64`**, `0` FP opcodes enforced in CI) | **Yes** for NumPy `int64` HAL (`e152f7e001e341a8…`); **No** for XLA `BF16` |
| **Exact `7.2B` Recurrent State (`8,650,752` scalars, `F7`)** | `16.50 MiB` logical `FP16` (`2 B/elem`); **`33.00 MiB`** allocated in `llama.cpp` (`S f32: 32.00 MiB + R f32: 1.00 MiB`) | **`34.00 MiB`** in C11 `ArkonLayerRuntime` (`32.00 MiB` `int32 state_q18` + `2.00 MiB` `int64 prev_ln{1,2}_q16`; `33.00 MiB` logical 4B/elem) | **`16.50 MiB`** (`BF16` `.arkdb`) / `33.00 MiB` (`FP32` accumulator) |
| **Dual Woodbury Readout (`.arkplug`) & `ROSA-256`** | Standalone Python sidecar (`benchmarks/`) | **Supported** (`ARKHAL01` 64B `mmap` + UTF-8 `ROSA-256` SAM; binds `127.0.0.1`) | **Supported** (`Python 3.10–3.12` CI verified; see [`docs/woodbury.md`](docs/woodbury.md)) |

### 1.1a. End-to-End 32-Layer Full `RWKV7-G1n-7.2B` (`7,199,932,416` Params) on Compiled Zero-Float C11 `arkond` (`v1.0.7`)

In `v1.0.4`, `arkond` (`0` floating-point instructions in `objdump -d hal_q14_18.o`) executes **all 32 layers of official `BlinkDL/rwkv7-g1` `rwkv7-g1n-7.2b-20261212-ctx65536.pth`** (`L=32, D=4096, H=64, D_head=64, FFN=16384`) using layer-major 64-token windowing, 16-token tiled `INT8` `GEMM`, and 128B cache-line-aligned POSIX `pthread` column-striping (`< 75 MiB` active heap + state RAM; pre-exported [`rwkv7_g1n_7b2_q1418.arkhal`](https://huggingface.co/a-rk-on/arkon/blob/main/rwkv7_g1n_7b2_q1418.arkhal) `6.6 GiB`, `SHA-256: eb1b3c3602f7a9be1c0b746bbbc7202689c51bcd038455d0a7b335097610e144`):

- **32-Layer `268,435,456`-Bit State & Output Determinism (`T = 33` odd non-power-of-2 length):** **`0` differing state bits** and **`0` differing output bits** across `ARKON_THREADS=1 skip=0` (dense), `ARKON_THREADS=1 skip=1` (`ReLU²` exact zero-skip), and multi-thread `pthread` execution (`SHA-256: 21ad496381789009d8d9bcb9c56e0d807feba48542df01228d94ce2a8d61cbe1`). *(Also verified `0`-bit diff on `0.1B` across `T = 33, 64, 97` and `1` vs `4` threads.)*
- **`5 × 64 = 320`-Token Multi-Domain Parity vs. Exact IEEE `PyTorch FP32` (`32` Layers of `7.2B`):**
  - **Pooled Top-1 Agreement:** **`310 / 320 (96.88%)`** (`Wilson 95% CI: [94.34%, 98.29%]`; per-domain `mean ± std = 96.88% ± 1.11%`).
  - **Pooled Top-5 Recall:** **`320 / 320 (100.0%)`** (`Wilson 95% CI: [98.81%, 100.0%]`; per-domain `mean ± std = 100.0% ± 0.0%`).
  - **32-Layer Hidden Cosine:** **`0.999216`** · **65,536-Vocab Logit Cosine:** **`0.999977`** · **Mean `KL(P_FP32 || P_Q14.18)`:** **`0.002482`** · **Empirical 32-Layer FFN Sparsity:** **`88.73%`**.
- **32-Layer `7.2B` `relu2_cap250` & `131,072`-Channel Decay Audit:** Across **`167,772,160`** FFN activations (`32 × 320 × 16,384`), **`0` (`0.0%`)** exceeded `250.0` (`global max ReLU² = 97.9686`); across all **`131,072`** decay channels of `7.2B`, **`0 / 131,072` (`0.0%`)** snap to `1.0` (`55.38%` served by the `Q24` 2nd-order Taylor branch).

| Domain (`64` tokens, 32-Layer `RWKV7-G1n-7.2B`) | Top-1 vs `FP32` | Top-5 vs `FP32` | 32-Layer Hidden Cos | 65,536-Vocab Logit Cos | Mean `KL` | FFN `ReLU²` Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `en_science` (`64` tok) | **`62 / 64 (96.88%)`** | **`64 / 64 (100.0%)`** | `0.998058` | `0.999952` | `0.006674` | `88.32%` |
| `python_code` (`64` tok) | **`62 / 64 (96.88%)`** | **`64 / 64 (100.0%)`** | `0.999445` | `0.999991` | `0.000736` | `87.9%` |
| `math_derivation` (`64` tok) | **`61 / 64 (95.31%)`** | **`64 / 64 (100.0%)`** | `0.999557` | `0.999983` | `0.001214` | `88.96%` |
| `ru_encyclopedia` (`64` tok) | **`62 / 64 (96.88%)`** | **`64 / 64 (100.0%)`** | `0.999557` | `0.999982` | `0.002376` | `89.93%` |
| `systems_c_rust` (`64` tok) | **`63 / 64 (98.44%)`** | **`64 / 64 (100.0%)`** | `0.999462` | `0.999977` | `0.001411` | `88.55%` |

| Prompt (`12` greedy tokens on **Full 32-Layer `RWKV7-G1n-7.2B`**) | Stateful `O(1)` Zero-Float C11 `arkond --serve` (`INT8 + Q14.18`) | Native `PyTorch FP32` 32-Layer Reference |
| :--- | :--- | :--- |
| `The capital of France is` | `Paris. / The capital of Japan is Tokyo. / The` | `Paris. / The capital of Japan is Tokyo. / The` |
| `def square(x): /     return` | `x * x /  / # Example usage: / x = 5` | `x * x /  / # Example usage: / x = 5` |
| `1, 2, 3, 4, 5,` | `6, 7, 8, 9, 10, 11,` | `6, 7, 8, 9, 10, 11,` |
| `Water freezes at 0 degrees` | `Celsius (32 degrees Fahrenheit) and boils at` | `Celsius (32 degrees Fahrenheit) and boils at` |

### 1.1b. `1,024`-Token Real Multi-Domain Corpus Audit (12-Layer `RWKV7-G1d-0.1B`) & `relu2_cap250` Binding Rate on Compiled C11 `arkond` (`F3, F4, F5, F8`)

Reproducible via [`arkond/src/hal_q14_18.c`](arkond/src/hal_q14_18.c), [`tools/export_rwkv7_to_arkhal.py`](tools/export_rwkv7_to_arkhal.py), and self-verifying [`benchmarks/demo_arkond_e2e_rwkv7_0b1.py`](benchmarks/demo_arkond_e2e_rwkv7_0b1.py) on official `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`, `L=12, D=768, H=12, D_head=64, FFN=3072`):

- **Zero-Float Disassembly Gate (`gcc -O3 -std=c11 -fno-fast-math -ffp-contract=off -c arkond/src/hal_q14_18.c && objdump -d`):** **`0`** floating-point instructions (enforced automatically on both `x86_64` and `ARM64` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)); portable `x86_64` baseline is now the default in [`arkond/build.rs`](arkond/build.rs) (`ARKON_X86_V3=1` opt-in).
- **12-Layer Bit-Identity Across `1,024` Real Multi-Domain Tokens (`18,874,368` state bits):**
  - `arkond` C11 (`skip_mode=0` dense) vs. Python `int64` reference HAL: **`0` differing state bits** and **`0` differing output bits**.
  - `arkond` C11 (`skip_mode=1` `ReLU²` exact zero-skip, **`81.32%`** empirical FFN sparsity) vs. `skip_mode=0`: **`0` differing bits** (`SHA-256`: `a036ac03df6d58d7a401ab805ca12d4d3c31f5b1cdd2b01bbc867157a3731f68`).
- **`1,024`-Token Next-Token Parity vs. Native PyTorch `FP32` (`F3`):**
  - **Top-1 Agreement:** **`1012 / 1,024 (98.83%)`** (`Wilson 95% CI: [97.96%, 99.33%]`).
  - **Top-5 Recall:** **`1024 / 1,024 (100.0%)`** (`Wilson 95% CI: [99.63%, 100.0%]`).
  - **12-Layer Hidden Cosine:** **`0.998909`** · **Full-65,536-Vocab Logit Cosine:** **`0.999943`** · **Mean `KL(P_FP32 || P_Q14.18)`:** **`0.000949`**.
- **`relu2_q16_cap250` Empirical FFN Saturation Audit (`F4`):** Across all **`37,748,736`** FFN activations (`12 × 1,024 × 3,072`), **`0` (`0.0%`)** activations exceeded the `250.0` overflow guard (`observed global max ReLU² = 104.6348`, mean layer `p99.9 = 5.165`).
- **Stationary & `Q24` Taylor Decay Channel Audit (`F5`, `9,216` channels):** Because $z = -\mathrm{softplus}(-w_p) - 0.5 < -0.5$ and $z \mapsto \exp(-\exp(z))$ is strictly decreasing, **`0.54523921 = exp(-exp(-0.5)) < w_decay < 1`** (and `0.511545 <= w_decay < 1` under the `-26214` `Q16` Sherman-Morrison clamp `d_q24 >= 8,582,326`). Empirical base decay spans `[0.5517996, 0.99993795]` (`median = 0.98551667`, `p99 = 0.99973059`); **`0 / 9,216` (`0.0%`)** channels snap to `1.0` under `hal_q14_18.c`'s `Q24` 2nd-order Taylor branch `1 - λ + λ²/2` (unit-snap threshold `1 - 2^-25`, $\tau_{\max} \approx 1.67 \times 10^7$ tokens; see [`docs/numerics.md`](docs/numerics.md)).

| Prompt (`12` greedy tokens) | Zero-Float C11 `arkond` (`INT8 + Q14.18`) | Native PyTorch `FP32` Reference |
| :--- | :--- | :--- |
| `The capital of France is` | `Paris. / - The capital of the United States is Washington` | `Paris. / - The capital of the United States is Washington` |
| `def square(x): /     return` | `x * x /  / # Test the function / print(square` | `x * x /  / # Test the function / print(square` |
| `1, 2, 3, 4, 5,` | `6, 7, 8, 9, 10, 11,` | `6, 7, 8, 9, 10, 11,` |
| `Water freezes at 0 degrees` | `Celsius and boils at 100 degrees Celsius. / -` | `Celsius and boils at 100 degrees Celsius. / -` |

---

### 1.2. Controlled From-Scratch Iso-FLOPs 3-Way Knockout Duel & Live `Arkon-Zero-3.0B-A1.1B` Pretraining (`0` Foreign Weights)

To test whether Arkon's own architectural mechanisms outperform both a standard causal `Transformer` and `Vanilla RWKV-7` **without a single foreign pretrained weight**, we trained three matched models from scratch (`step = 0` random initialization) on **`5,529,600` identical clean tokens** across 4 domains (`code_py`, `en_edu`, `math`, `ru_wiki`; raw JSON committed in [`benchmarks/results/arkon_zero_3way_iso_flops_knockout_duel_report.json`](benchmarks/results/arkon_zero_3way_iso_flops_knockout_duel_report.json)):

1. **`Vanilla Transformer` (`GQA + RoPE + SwiGLU`):** `25,698,816` active non-embedding parameters/token (`59,253,248` total).
2. **`Vanilla RWKV-7` (`Uniform 64×64 DPLR + Dense ReLU²`):** `23,926,784` active non-embedding parameters/token (`57,481,216` total).
3. **`Arkon-Zero` (5 Native Innovations from `step = 0`):** **`24,370,690` active non-embedding parameters/token** (`-5.2%` fewer active non-emb params than Transformer; `74,702,338` total sparse capacity):
   - **(i) Multi-Scale MRI-Pyramid State (`64×64 → 128×128 → 256×256`) + `SO(8)` 2D Torus Phase Coupling**;
   - **(ii) Input-Dependent Liquid `Δt` + Origin-State Gate**;
   - **(iii) Aux-Loss-Free Top-2 Sparse MoE + Causal `Conv1D (k=4)` + `ReLU²` Exact Zero-Skip**;
   - **(iv) Native `INT8 + Q14.18` Straight-Through Quantization-Aware Training (QAT)**;
   - **(v) Differentiable State-Guided `ROSA-256` Exact-Match Socket**.

| From-Scratch Model (`5,529,600` Identical Tokens, `0` Foreign Weights) | Active Non-Emb Params / Tok | Python Code PPL (`code_py`) | English Edu PPL (`en_edu`) | Math PPL (`math`) | Russian Wiki PPL (`ru_wiki`) | **Held-Out Mean PPL** (`Mean CE`) | Memory @ `262K` Context (`BF16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Vanilla Transformer`** | `25,698,816` | `150.35` | `563.32` | `407.37` | `169.47` | **`276.53`** (`5.6223`) | `1,024.0 MiB` KV (`O(n)`) |
| **`Vanilla RWKV-7`** | `23,926,784` | `133.42` | `535.7` | `349.75` | `93.45` | **`219.85`** (`5.3929`) | `0.516 MiB` (`O(1)`) |
| **`Arkon-Zero` (`ROSA OFF` — pure neural spine alone)** | `24,370,690` | `95.79` | `441.22` | `273.58` | `64.96` | **`165.54`** (`5.1092`) | `1.094 MiB` (`O(1)`) |
| **`Arkon-Zero` (`Full Stack`, QAT `Q14.18` + `ROSA-256`)** | **`24,370,690`** | **`90.26`** (`1.67×` vs TF) | **`436.45`** (`1.29×` vs TF) | **`258.34`** (`1.58×` vs TF) | **`64.66`** (`2.62×` vs TF) | **`160.16`** (`5.0762`, **`-42.1%` vs TF / `-27.2%` vs RWKV-7**) | **`1.094 MiB` (`0 B` KV)** |

- **Full Public Reproducibility Package (`v1.0.4` — Code + Shards + Trained Weights):**
  - **Standalone Training & Checkpoint Scripts:** [`benchmarks/reproduce_arkon_zero_3way_duel.py`](benchmarks/reproduce_arkon_zero_3way_duel.py) (re-trains all 3 arms from `step = 0` with symmetric `AdamW lr=6e-4, betas=(0.9,0.95), wd=0.1, grad_clip=1.0, seed=20261215`) and [`benchmarks/verify_arkon_zero_duel_checkpoint.py`](benchmarks/verify_arkon_zero_duel_checkpoint.py) (`< 20 s` checkpoint verifier).
  - **Hosted Checkpoint & `568.8M`-Token Open Dataset (`duel_shards_v1/`):** [`arkon_zero_duel_native_weights.pt`](https://huggingface.co/a-rk-on/arkon/blob/main/arkon_zero_duel_native_weights.pt) (`285.06 MiB`, `SHA-256: 6c226f53d59b3f5cd1778e150af982a2fe11d96a9f56b25289cb0fd028a6375c`) and all 5 pre-tokenized `uint16` shards (`FineWeb-Edu`, `Cosmopedia-v2`, `Wikipedia-RU`, `CodeParrot-Clean`, `FineMath-4plus`, `1.06 GiB` in [`duel_shards_v1/`](https://huggingface.co/a-rk-on/arkon/tree/main/duel_shards_v1)).
  - **Explicit Pilot-Scale Scope & Aggregation Formula:** `5,529,600` tokens corresponds to a controlled pilot-scale Iso-Active-FLOPs test (`0.227` tok/active-non-emb-param; `0.134` tok/total-non-emb-MoE-param across `41,147,906` sparse non-emb params vs `0.215` Transformer and `0.231` RWKV-7); `Mean PPL = exp(arithmetic_mean(CE_code_py, CE_en_edu, CE_math, CE_ru_wiki))`. Plain-mathematics glossary of all 60 `python/arkon/` modules: [`docs/module_map.md`](docs/module_map.md).
- **Native `Q14.18` QAT Integer Fidelity (`1,024` tokens on compiled C11 `hal_q14_18.o`, `0` FP instructions):** **`1021 / 1024 (99.71%)`** Top-1 agreement vs. `FP32` (`95% CI: [99.14%, 99.9%]`, `logit_cosine = 0.999994`, `KL = 0.000202`, **`0` (`0.000%`) `cap250` activations**).
- **Honest Early-Stage Duel Boundaries (`5.53M` tokens @ `seq_len = 256`, `~0.22` tok/param):** On out-of-length `2,048`-token (`8×` training window) 6-digit exact passkey generation, all three early-stage models scored `0 / 60`; and uncalibrated initial `origin_gate = +1.0` (`sigmoid = 0.73`) yielded `0.2339` vs. `0.3270` top-layer state cosine under `1,024`-token distractor flood — reported openly without cherry-picking.
- **Live Flagship `Arkon-Zero-3.0B-A1.1B` Pretraining Status ([`benchmarks/results/arkon_zero_3b_session1_genesis_report.json`](benchmarks/results/arkon_zero_3b_session1_genesis_report.json)):** Native 24-layer **`3,000,608,260`-parameter** (`1,087,999,492` active non-emb, `.arkdb = 10.0312 MiB BF16`, Step-0 Genesis `SHA-256: e31dc876886e49e705b9…`) pretraining draws from a staged open corpus pool of `568,818,656` tokens (`325,632` tokens / `159` pipeline-parallel steps completed in Session-1 Genesis verification; Session-1 validation CE dropped from `~16.22` at Step 0 to `code_py: 7.8505`, `math: 7.9321`, `en_edu: 8.0211`, `ru_wiki: 8.4142` by Step `159`; Marathon Session #2 in progress; weights will ship once full multi-hundred-million-token convergence completes).

---

## 2. Memory Accounting Equations & Architecture Comparison

$$M_{\text{core}}(n) = M_W + M_S + M_{\text{index}}(n), \qquad M_{\text{device}}(n, B, \text{num\_ctx}) = M_{W,\text{resident}} + B \cdot M_S + M_{\text{workspace}}(\text{num\_ctx}) + M_{\text{runtime}}$$

| Engineering Axis | GQA Transformer (`Llama-3.1-8B` / `Qwen2.5-7B`) | Hybrid `SSM + Attention` (`Jamba` / `Zamba2`) | `RWKV-7 (7.2B)` + `Arkon` Toolkit (`v1.0.7`) |
| :--- | :--- | :--- | :--- |
| **State / KV Payload `4K → 64K` (`BF16`, excl. weights)** | `Llama-3.1-8B` (`128 KiB/tok`): `512 MiB → 8.0 GiB`<br>`Qwen2.5-7B` (`56 KiB/tok`): `224 MiB → 3.5 GiB` | Linear `O(n)` KV growth on retained `Attention` layers + fixed SSM state | **`16.50 MiB → 16.50 MiB`** (`FP16/BF16`, `0 B` KV)<br>`33.00 MiB` (`llama.cpp FP32`) · `34.00 MiB` (`arkond C11`) |
| **External Exact-Lookup Index `M_index(n)`** | Per-token KV retained within active window (supports post-hoc queries) | Handled by retained `Attention` KV layers | `0 B` without index (`30/30` primed & single-needle anchored post-hoc @ 16K; `1/3` unanchored free-form probe; finite `16.5 MiB` state capacity on multi-key repos); **`0 B` VRAM + `O(n_bytes)` CPU RAM** with `ROSA-256` (`100%` multi-key byte recall, `14.8×` end-to-end speedup @ `Q=1,000`) |
| **Complexity vs. History Length `n`** | Decode step: `O(n)`; Prefill: `O(n^2)` | Decode step: `O(n)` on Attention layers | **Decode step: `O(1)`** (`30.0–35.5 tok/s`); **Cold prefill: `O(n)`** (`758–848 tok/s` on `T4`) |
| **Adaptation Mechanism** | Gradient `LoRA` across 1+ layers; linear probes | Gradient `LoRA` / linear probes | Dual Woodbury ridge `W* = X^T(XX^T+λI)^-1 Y` (`58.85 ms` CPU solve, linear readout; cf. `CLoQ / LQER / Any-SSR`) + `5×r=32` `C2` adapters |

---

## 3. Reproducible `Tesla T4` GPU & CPU Benchmarks ([`benchmarks/`](benchmarks/))

Environment: `Tesla T4` (Driver `580.82.07`, `Ollama 0.40.22 (llama.cpp CUDA)`), `temperature = 0.0`, raw JSON committed in [`benchmarks/results/v1_0_3_t4_full_benchmarks.json`](benchmarks/results/v1_0_3_t4_full_benchmarks.json).

| Benchmark & Sample Scope | Model / Method | Measured Result | Wilson 95% CI / Numerical Error | Notes & Attribution |
| :--- | :--- | :--- | :--- | :--- |
| **Full `HumanEval-164` (`N = 164 / 164`, all tasks)** | `a-rk-on/arkon` (`RWKV7-G1n-7.2B Q4_K_M`, `4.27 GiB`) | **`107 / 164 (65.24%)`** | `[57.68%, 72.11%]` | Measured on `Tesla T4` (`17.44 tok/s` @ 4 workers); reflects upstream `BlinkDL` `RWKV7-G1n-7.2B` |
| **Full `HumanEval-164` Paired Baseline (`N = 164 / 164`)** | `Qwen2.5-7B-Instruct Q4_K_M` (same `T4` & checker) | **`126 / 164 (76.83%)`** | `[69.8%, 82.63%]` | Paired McNemar `p = 0.003` (`RWKV`-only: `10`, `Qwen`-only: `29`) |
| **`GSM8K` Stratified Random Sample (`N = 150 / 1,319`)** | `a-rk-on/arkon` (`CoT <think>`, `seed = 20261215`) | **`115 / 150 (76.67%)`** | `[69.28%, 82.72%]` | Unbiased random sample across all `1,319` test problems |
| **`MMLU` 10-Subject Sample (`N = 150`, 0-shot `A/B/C/D`)** | `a-rk-on/arkon` (`15 × 10` STEM, Law, Med, Econ, History) | **`82 / 150 (54.67%)`** | `[46.68%, 62.42%]` | Direct text `A/B/C/D` generation without CoT |
| **`Q14.18` vs. `FP64` Reference (`T = 65,536` steps)** | `bench_q14_numerics_and_woodbury.py` (`D = 64` head) | **`RMSE = 5.1e-06`** (`w ∈ [0.60, 0.99]`)<br>`RMSE = 0.0001685` (`w ∈ [0.999, 0.99999]`) | `0` saturations; golden `e152f7e001e3…` | Bit-identical across `Linux x86_64` and `Linux ARM64` in GitHub Actions CI |
| **Dual Woodbury vs. Primal `4096×4096` Ridge** | `d = 4096, N = 512, K = 32, λ = 16.0` (CPU linear solve) | **`58.85 ms` vs. `2222.33 ms` (`37.76×`)** | `max_abs(ΔW) = 1.47e-15` | Algebraic identity check; synthetic Gaussian top-1 = `6.64%` (excludes `7.2B` forward pass) |

### 3.1. Uncached Cold Prefill, Wall-Clock `TTFT` & Symmetric Fixed-`num_ctx = 32,768` Scaling (`F1` Fix, `Tesla T4`, `OLLAMA_NUM_PARALLEL=1`)

*(Audit fix note `v1.0.2 → v1.0.3`: in `v1.0.2`, repeated runs of the identical prompt hit `llama.cpp`'s single-slot recurrent prefix cache (`srv prompt_save`), inflating median `prefill_tok_s` to `238,990 tok/s`. In `v1.0.3`, slot 0 is overwritten before every trial and byte 0 carries a unique random nonce (`prompt_eval_count` verified `>= 80%` of target), yielding true uncached cold CUDA prefill alongside symmetric `Qwen2.5-7B-Instruct Q4_K_M` measurements.)*

| Target Tokens (`Actual Eval`) | `RWKV-7` VRAM (`fixed num_ctx=32768`) | **Cold Uncached Prefill Speed** | Client Wall-Clock `TTFT` | **Median Decode Speed** (`min–max`) | Paired `Qwen2.5-7B` (`fixed 32K` VRAM / Decode) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `512` (`495` eval) | `4,647 MiB` | **`757.5 tok/s`** | `684 ms` | **`35.50 tok/s`** (`35.3–35.7`) | `6,439 MiB` / `32.3 tok/s` |
| `2,048` (`1,926` eval) | `4,653 MiB` | **`816.4 tok/s`** | `2382 ms` | **`34.68 tok/s`** (`34.5–34.8`) | `6,455 MiB` / `31.0 tok/s` |
| `4,096` (`3,846` eval) | `4,655 MiB` | **`848.4 tok/s`** | `4559 ms` | **`33.17 tok/s`** (`32.8–33.8`) | `6,455 MiB` / `29.2 tok/s` |
| `8,192` (`7,649` eval) | `4,683 MiB` | **`825.6 tok/s`** | `9294 ms` | **`29.97 tok/s`** (`28.6–31.8`) | `6,457 MiB` / `25.9 tok/s` |
| `16,384` (`15,314` eval) | `4,683 MiB` | **`839.3 tok/s`** | `18284 ms` | **`32.36 tok/s`** (`31.1–32.5`) | `6,457 MiB` / `27.9 tok/s` |
| `32,000` (`29,892` eval) | `4,683 MiB` | **`839.9 tok/s`** | `35643 ms` | **`31.42 tok/s`** (`31.2–31.6`) | `6,457 MiB` / `26.0 tok/s` |

### 3.1b. Symmetric Varying-`num_ctx` Single-Slot VRAM Pre-Allocation (`2,048 → 32,768`, `Tesla T4`, `B = 1`)

| Configured `Ollama num_ctx` | `RWKV7-G1n-7.2B Q4_K_M` Total VRAM | `Qwen2.5-7B-Instruct Q4_K_M` Total VRAM | `Qwen2.5` Minus `RWKV-7` VRAM Delta |
| :--- | :---: | :---: | :---: |
| `num_ctx = 2,048` | **`4,503 MiB`** | `4,551 MiB` | **`+48 MiB`** |
| `num_ctx = 4,096` | **`4,503 MiB`** | `4,665 MiB` | **`+162 MiB`** |
| `num_ctx = 8,192` | **`4,647 MiB`** | `5,041 MiB` | **`+394 MiB`** |
| `num_ctx = 16,384` | **`4,647 MiB`** | `5,505 MiB` | **`+858 MiB`** |
| `num_ctx = 32,768` | **`4,647 MiB`** | `6,433 MiB` | **`+1,786 MiB`** |

### 3.2. Both Causal Regimes of `Passkey NIAH` at `16,384` Tokens (`N = 30` Forward-Primed AND `N = 30` Post-Hoc Unprimed `Doc → Question`)

| Experimental Regime & Arm (`16,384` tokens, `N = 30`, 5 Depths `10..90%`) | Prompt Order & Retrieval Protocol | Recall (`Hits / 30`) | Wilson 95% CI | Index Build / Lookup Latency & Memory |
| :--- | :--- | :---: | :---: | :--- |
| **Post-Hoc Unprimed Arm A: Plain `RWKV-7`** | **`16K Document → Question at End`** (single salient entry, anchored completion prefix, `0 B` index) | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | `0 B` CPU index (`30/30` on single salient 16K entry with anchored prefix vs. `1/3` unanchored free-form `v1.0.1` probe; saturates when hundreds of keys compete in `16.5 MiB`) |
| **Post-Hoc Unprimed Arm B: `ROSA-256 + RWKV-7`** | **`16K Document → Question at End`** + `ROSA-256` `O(|query|)` span → `RWKV-7` | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | Paired McNemar **`p = 1.00e+00`** · `158.55 ms` 1-time Python build · **`100.5 µs`** walk |
| **Forward-Primed Arm 1: Plain `RWKV-7`** | **`Question → 16K Document`** (target key named ahead of stream, `0 B` index) | **`30 / 30 (100.0%)`** | `[88.65%, 100.0%]` | `0 B` CPU index (`8 / 10` even when forward question is paraphrased) |
| **Paraphrased Zero-Overlap Boundary Control** | Natural-language question *without* literal `RECORD_PASSKEY_ALPHA=` anchor | **`0 / 30 (0.0%)`** (`ROSA` span) | — | Honest lexical boundary: byte suffix automata require lexical overlap near target |

#### `ROSA-256` Multi-Query Amortization vs. Unindexed Sliding Longest-Common-Substring (`16K`-token / `105,596 B` log, `~2957.3 KiB` packed C)

| Query Batch Size | `ROSA-256` 1-Time Python Build | `ROSA-256` Walk Time (`Q` queries) | `ROSA-256` Total (`Build + Q`) | Unindexed Sliding LCS Scan (`Q` queries) | Indexed Query Walk Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q = 1` | `136.1 ms` | **`0.08 ms`** | `136.2 ms` | `2.0 ms` | **`24.4×`** |
| `Q = 10` | `136.1 ms` | **`0.19 ms`** | `136.3 ms` | `21.3 ms` | **`112.8×`** |
| `Q = 100` | `136.1 ms` | **`1.76 ms`** | `137.8 ms` | `224.2 ms` | **`127.0×`** |
| `Q = 500` | `136.1 ms` | **`8.28 ms`** | `144.4 ms` | `1114.7 ms` | **`134.6×`** |
| `Q = 1,000` | `136.1 ms` | **`17.09 ms`** | `153.2 ms` | `2267.6 ms` | **`132.7×`** |

---

## 4. Exploratory Negative Results & Excluded Mechanisms

| Tested Mechanism | Observed Empirical Outcome | Status |
| :--- | :--- | :--- |
| **1. Orthogonal Procrustes Alignment (`L13..L24`)** | Held-out token accuracy dropped `86.86% → 86.38%` (`-0.48 pp`, pilot `n=80`). | **Excluded** |
| **2. Early-Layer Adapter Routing (`L6` & Layer-0 Lexical Prefetch)** | Zero-overlap paraphrases yielded `33.33%` routing accuracy at `L6` (`n=48`) and `14.58%` agreement at Layer-0 vs. late-layer pooling. | **Excluded** |
| **3a. Uncalibrated 1.58-bit Ternary PTQ (`Stage C1`)** | Direct ternary quantization without QAT degraded multi-step generation fidelity (solved in `Arkon-Zero` via `INT8 + Q14.18` QAT from `step = 0`). | **Excluded (PTQ)** |
| **3b. Hard Top-4 FFN Pruning without Fine-Tuning** | Removed `5.41%` per-layer FFN activation energy across 32 layers, degrading code synthesis. | **Excluded** |
| **4. Untrained Cross-Layer Skip Connections & Heuristic State Gain** | Perturbed frozen LayerNorm calibration and underperformed native `WKV-7` DPLR decay. | **Excluded** |
| **5. Multi-Step Inverse State-Transition Division** | Amplified rounding error over multiple steps; single-slot `Q14.18` Sherman-Morrison un-read is bounded via `w_clamp <= -0.4` (`d_q24 >= 8,582,326`), while multi-step rollback uses `.arkdb` snapshots. | **Bounded** |
| **6. Long Philosophical `System✿` Passport (`v1.0.0 → Fixed in v1.0.1`)** | On `N = 50` MMLU tasks, clean `SYSTEM ""` scored `48.0%` (`24/50`) vs. `50.0%` (`25/50`) for a short `System✿` line; `SYSTEM ""` is kept. | **Fixed (`SYSTEM ""`)** |

---

## 5. Pinned Reproducible Verification Commands & Cryptographic `SHA-256` Manifest (`v1.0.7`)

```bash
# 1. CPU-only (< 10 s, portable x86_64 & ARM64): Rust + C11 Q14.18 daemon & 3-way state / Woodbury checks
cargo install arkond --version '=1.0.12'
arkond --self-test

git clone --branch v1.0.12 --depth 1 https://github.com/a-rk-on/arkon.git
cd arkon
python -m pip install "arkond==1.0.12"
python benchmarks/run_all.py

# 2. Self-Verifying 12-Layer Real RWKV7-G1d-0.1B Execution on Zero-Float C11 arkond (0-bit diff + FP32 parity)
cargo build --release --manifest-path arkond/Cargo.toml
python -m pip install torch numpy
python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download

# 3. Full Tesla T4 GPU Benchmark Suite (cold prefill + TTFT + symmetric VRAM + post-hoc NIAH N=30)
python benchmarks/bench_t4_gguf_eval_and_niah.py

# 4. Run Full 32-Layer RWKV7-G1n-7.2B (7.20B params!) in Pure Zero-Float C11 arkond (O(1) stateful chat)
python tools/run_arkond_chat.py --model 7.2b --download --prompt "The capital of France is" --tokens 16

# 5. Verify Published Arkon-Zero 3-Way Duel Checkpoint (160.16 Held-Out Mean PPL, < 20 s) or Re-Train From Step 0
python benchmarks/verify_arkon_zero_duel_checkpoint.py --download
python benchmarks/reproduce_arkon_zero_3way_duel.py
```

| Artifact (`v1.0.12` Manifest) | Role & Provenance | Exact Size | Full `SHA-256` (64 hex) |
| :--- | :--- | :--- | :--- |
| **`arkon2-7b2-Q4_K_M.gguf`** | Unmodified upstream `shoumenchougou` `Q4_K_M` GGUF of `BlinkDL/rwkv7-g1` `RWKV7-G1n-7.2B-20261212-ctx65536` (`Apache-2.0`) | `4.27 GiB` (`4.58 GB` / `4,579,576,128 B`) | `3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384` |
| **`rwkv7_7b2_c2_top2_5x_r32_adapters.npz`** | Experimental `5 × r=32` low-rank FFN adapter branches + Top-2 router (`43,163,818` params, `allow_pickle=False`) | `44.41 MiB` (`46,562,226 B`) | `24dfb61aa373b99073a4b1afc89dd5317cd3fd08916b20ec89ae264e59bdd692` |
| **`arkond-linux-aarch64`** | Pre-compiled Linux `ARM64 / aarch64` standalone zero-float `Rust + C11 Q14.18` daemon (`0` FP instructions in `aarch64-linux-gnu-objdump -d`, bit-exact parity with `x86_64` `931.3 KiB`) | `900.84 KiB` (`922,464 B`) | `7073926c8fc0862ef345ab40c8fc8d92fa64ce819ceec6725d612c2113f55d65` |
| **`arkond-linux-x86_64`** | Standalone zero-crate portable `Rust + C11 Q14.18` binary (`0` FP instructions in `hal_q14_18.o`, `x86_64 == ARM64` CI verified) | `931.3 KiB` (`953,648 B`) | `d08d267e011c322e223e2f2528bb10b32c8affa41fb2b576d3b3dc118cf99e30` |
| **`arkon_aux_modules_v1_0_1.tar.gz`** | Auxiliary lookup tables: `lexical_stop_filter_v1.bin` (`11.16 KiB`), `vsa16384_index_v1.npz` (`allow_pickle=False`), `arkengtb_core_64k.bin` | `156.7 KiB` (`160,454 B`) | `7910ec46944c5f8dbc0617f7e88523e39e72a60c4a896e2ec6b0b4e063833d6c` |
| **`rwkv7_g1n_7b2_q1418.arkhal`** | Full 32-layer `RWKV7-G1n-7.2B` (`7,199,141,888` serialized `.arkhal` trunk params; `7,199,932,416` total `.pth` scalars incl. `790,528` folded `ln0`/companion scalars) `64B`-aligned `ARKQ1418` integer checkpoint for zero-float C11 `arkond` | `6.6 GiB` (`7,086,704,704 B`) | `eb1b3c3602f7a9be1c0b746bbbc7202689c51bcd038455d0a7b335097610e144` |
| **`rwkv7_g1n_7b2_q1418.readout.npz`** | Embedding, `ln0`, `ln_out`, and `INT8` `head` readout sidecar (`allow_pickle=False`) for `rwkv7_g1n_7b2_q1418.arkhal` | `768.31 MiB` (`805,635,788 B`) | `4725ba9e97326bf9e8820174841aaf8baa6e8807a72abe4217218dd2cbb76556` |
| **`rwkv7_g1d_0b1_q1418.arkhal`** | Official 12-layer `RWKV7-G1d-0.1B` `64B`-aligned `ARKQ1418` integer checkpoint for fast `< 30 s` `arkond` audit | `105.1 MiB` (`110,205,760 B`) | `6d4d11db1ff2e0259df1e2f334ddaf9c8e211fa5bd65a85f24532a7ed232f7c3` |
| **`arkon_zero_duel_native_weights.pt`** | Trained native from-scratch `Arkon-Zero` 3-Way Iso-FLOPs Knockout Duel checkpoint (`160.16` Mean Held-Out PPL, `0` foreign weights) | `285.06 MiB` (`298,908,695 B`) | `6c226f53d59b3f5cd1778e150af982a2fe11d96a9f56b25289cb0fd028a6375c` |

---

## License & Citation
Licensed under **Apache License 2.0** ([`LICENSE`](LICENSE)). Please cite **Bo Peng (`BlinkDL`) & the RWKV Project** (`arXiv:2503.14456`) for the `RWKV-7` architecture and pretrained foundation models; see [`CITATION.cff`](CITATION.cff) and [`UPSTREAM.md`](UPSTREAM.md).
