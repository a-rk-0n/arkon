# `mojo_wkv7` (`v2.0.0`) — Single-Source `Mojo 1.2 + MAX 26.7` GPU & Native CPU Recurrent Engine

`mojo_wkv7` is **Engine II** of the `Arkon` Tri-Engine Execution Architecture (`Apache-2.0`), targeting high-throughput `FP32/FP16/BF16` SIMT GPUs and `Q8_0 / Q4_0` multi-core `SIMD` CPUs from a single `Mojo` source codebase without maintaining separate `CUDA C++`, `AMD HIP`, and `AVX2 / ARM NEON` intrinsic trees.

## Package Components (`v2.0.0`)

1. **`mojo_wkv7/operations/wkv7_ops.mojo` (`784` non-comment LOC)** — Single-Source Register-Resident `DPLR` Kernels (`D = 64` & `Arkon-Zero D = 128`):
   - **GPU (`AddressSpace.SHARED` + `1x` SFU per channel)**: Assigns `1` thread per state matrix row (`8` `SIMD[.float32, 8]` registers/thread at `D = 64`; `16` `SIMD[.float32, 8]` registers/thread at `D = 128`) and stages `(r, d, k, aa, bb)` in `1.25–2.50 KiB` cooperative SRAM (`64x–128x` fewer `exp(-exp(w))` evaluations than naive per-thread global loads). Outperforms `PyTorch Eager` by `24.3x–240.2x`, `torch.compile` by `5.7x–13.4x`, and `OpenAI Triton 3.8.0` by **`1.445x`** at `Arkon-Zero D = 128, T = 512` (`3.2221 ms` vs `4.6559 ms` on `Tesla T4`).
   - **CPU (`sync_parallelize` + `SIMD8`)**: Lowers the exact same `Mojo` struct to `AVX2 / AVX-512 / ARM NEON` (`max |y_GPU - y_CPU| <= 4.77e-7`).
2. **`mojo_wkv7/rwkv7_mojo_MaxRunner.py`** — Zero-Allocation Hybrid GPU Runner + `< 2.2 ms` Live `CUDAGraph` `MiSS (r=64)` Hot-Swap:
   - Combines `Mojo v2.0` prefill over static pre-allocated workspace buffers (`0` per-layer `torch.stack` allocations) with a captured `TorchScript CUDAGraph` single-step decoder and **`2.120 ms`** live VRAM-resident `MiSS (r=64)` domain hot-swap on `32`-layer `2.9B` (`170.9x` faster than unpinned `v1`).
3. **`mojo_wkv7/rwkv7_native_cpu.mojo` + `mojo_wkv7/export_mojow.py`** — `0`-Python Standalone `359.98 KiB` Native CPU Binary:
   - Zero-copy `64B`-aligned `.mojow` `mmap` container (`Q8_0` & `Q4_0`), built-in `256`-way greedy `RWKV World` Byte-Trie tokenizer (`100%` token-ID parity with Python, `0` Python runtime files), and mathematically exact `thresh = 0.0` `ReLU^2 == 0` FFN zero-skip (`KL = 0`, `6.33x` median decode speedup over `PyTorch CPU FP32`).

## Quick Start

```bash
# 1. Compile standalone native CPU binary (Linux x86_64 / aarch64, macOS Apple Silicon, or WSL2):
mojo build -O3 --march=native mojo_wkv7/rwkv7_native_cpu.mojo -o rwkv7_native_cpu
./rwkv7_native_cpu --self-test

# 2. Export any RWKV-7 .pth checkpoint (+ embedded vocabulary) to 64B-aligned .mojow and generate with 0 Python:
python mojo_wkv7/export_mojow.py --pth rwkv7-g1d-0.1b-20260129-ctx8192.pth --vocab rwkv_vocab_v20230424.txt --qmode 8 --out model_q8.mojow
./rwkv7_native_cpu model_q8.mojow --prompt "Explain O(1) recurrent state memory:" --tokens 64 --stream
```

## Supported Hardware Devices, Architectures & Platform Boundaries

- **Empirically Benchmarked (`Arkon v1.0.7`)**: `NVIDIA Turing` (`Tesla T4 sm_75`, `CUDA 13.0`) + `Intel Xeon x86_64` (`AVX2 + FMA`, `Ubuntu Linux`).
- **Toolchain-Supported Targets (`Mojo 1.2.0 + MAX 26.7.0`)**: `NVIDIA Ampere / Ada / Hopper / Blackwell` (`RTX 30xx/40xx/50xx`, `L4`, `A100`, `H100`, `B200`), `AMD CDNA2/CDNA3 + RDNA3/RDNA4` (`MI250X/MI300X`, `RX 7900 XTX` via `ROCm 6+` on Linux), `x86_64 AVX2/AVX-512` Linux/WSL2 CPUs, `Apple Silicon M1/M2/M3/M4` (`macOS 14+ arm64 NEON`), and `Linux ARM64 / aarch64` (`Graviton`, `Ampere Altra`, `Grace`, `Raspberry Pi 5`).
- **Explicit Platform Limits**: Requires Modular shared runtime libraries (`libKGENCompilerRTShared.so`); on Windows requires `WSL2` (for native non-WSL `Windows 11 x64 / ARM64`, zero-float cross-ISA bit-determinism, or air-gapped `libc`-only deployment, use **Engine I: `arkond`**; for Google Cloud `TPU v5e / v6e / v5p`, use **Engine III: `tpu_pallas_wkv7`**).

## Additive `Mojo 1.3.0 + MAX 26.8.0` Package (`Arkon v1.0.21`)

See [`mojo_wkv7/operations_v13/README.md`](operations_v13/README.md) for the non-breaking `Mojo 1.3 + MAX 26.8` operator suite (`alignment=16` `WKV-7 D=64/128`, dynamic-SMEM `D=256`, and `0 LSB` SWAR `dp4a.u32.s32` `ARKTPN01`). Legacy `mojo_wkv7/operations/` remains unchanged for `Mojo 1.2 + MAX 26.7`.
