# Upstream Model Provenance & Attribution (`UPSTREAM.md`)

`Arkon` is an independent open-source systems runtime, fixed-point kernel (`arkond`), TPU Pallas kernel library, and adaptation toolkit built on top of **RWKV-7**. It is **not** a newly pretrained foundation model.

## 1. Distributed `7.2B` GGUF Checkpoint Provenance

| Field | Value |
| :--- | :--- |
| **Upstream Architecture** | `RWKV-7 ("Goose")` — Expressive Dynamic State Evolution (`WKV-7` DPLR recurrence) |
| **Original Author** | **Bo Peng (`BlinkDL`) & the RWKV Project** ([github.com/BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM), [arXiv:2503.14456](https://arxiv.org/abs/2503.14456)) |
| **Upstream Checkpoint** | `RWKV7-G1n-7.2B-20261212-ctx65536` ([huggingface.co/BlinkDL/rwkv7-g1](https://huggingface.co/BlinkDL/rwkv7-g1)) |
| **Upstream License** | `Apache-2.0` |
| **Quantized GGUF Source** | `shoumenchougou/RWKV7-G1n-7.2B-GGUF` (`rwkv7-g1n-7.2b-Q4_K_M.gguf`, `llama.cpp` `Q4_K_M`) |
| **Exact File Size** | `4,510,365,568` bytes (`4.201 GiB`) |
| **SHA-256** | `3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384` |
| **Weight Modifications by Arkon** | **None (`0` bytes modified).** Paired with a clean `Modelfile` using native `RWKV7-G1n` delimiters (`User✿...✿` / `Bot✿<think>`). |

## 2. Clean Separation: Upstream `RWKV-7` vs. `Arkon` Contributions

| Component / Property | Origin |
| :--- | :--- |
| `WKV-7` DPLR matrix recurrence, `O(1)` recurrent state size (`0 B` KV-cache), `16.50 MiB` `FP16` state of `7.2B` | **Upstream RWKV-7 (Bo Peng / BlinkDL)** |
| Pretrained multilingual & reasoning capabilities (`17+` natural languages, code, math `<think>`) | **Upstream `RWKV7-G1n-7.2B` checkpoint** |
| `GGUF Q4_K_M` CPU/GPU inference engine used by `ollama run a-rk-on/arkon` | **Upstream `llama.cpp` / `Ollama`** |
| `arkond` standalone `Rust + Portable C11` `Q14.18` integer micro-daemon (`0` external crates, `64B`-aligned `ARKHAL01 mmap` arena, `ARKQL` inspector, cross-ISA `x86_64 == ARM64` CI verification) | **Arkon (`arkond/`)** |
| Custom 2-head-packed `[64, 128]` VMEM `JAX Pallas` (`Mosaic TPU`) `WKV-7` kernels & `1..8`-chip `TPU v5e` `W8A16/W4A16` runner | **Arkon (`python/arkon/wkv7_pallas_kernels.py`, `rwkv7_tpu_v5e8_runner.py`)** |
| Closed-form dual Woodbury ridge-regression readout adapters (`.arkplug`) & `Q4_0` quantization residual compensator | **Arkon (`python/arkon/`)** |
| Byte-level UTF-8 `ROSA-256` suffix-automaton drafter (following BlinkDL RWKV-8 `ROSA` & SAM-Decoding), `16,384`-bit `VSA` index, `ARKENGTB` `mmap` lookup table | **Arkon (`arkond/src/rosa256.rs`, `python/arkon/`)** |
| `5 × r=32` low-rank domain FFN adapter pack + Top-2 router (`rwkv7_7b2_c2_top2_5x_r32_adapters.npz`, `44.41 MiB`) | **Arkon (trained on Google `TPU v5e-8`)** |
