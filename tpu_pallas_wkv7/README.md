# `tpu_pallas_wkv7` (`v2.0.0`) — Mosaic TPU `VMEM` + Systolic `128 x 128` `MXU` Engine

`tpu_pallas_wkv7` is **Engine III** of the `Arkon` Tri-Engine Execution Architecture, targeting Google Cloud TPU accelerators (`Cloud TPU v5e-1` 15.8 GiB, `Cloud TPU v5e-8` 128 GiB, `TPU v6e Trillium`, and `TPU v5p`).

## Why a Dedicated JAX `Pallas` (`Mosaic TPU`) Engine?

Unlike CPUs (`arkond` ISO C11 `Q14.18` integer pipelines) or SIMT GPUs (`mojo_wkv7` per-thread Warp registers + Shared Memory), Google TPUs execute over **2D vector registers (`VREG`s)** of strict hardware tile geometry `(8 sublanes, 128 lanes)` inside on-chip `VMEM` SRAM feeding a **`128 x 128` systolic Matrix Multiply Unit (`MXU`)**:

1. **`D = 64` (`RWKV-7`) — 2-Head-Packed `[64, 128]` VMEM Fusion (`rwkv7_pallas_vmem_fused` & `rwkv7_pallas_vmem_zero_repack`)**:
   - Slicing `< 128` lanes for a single `[64, 64]` head violates Mosaic TPU lane alignment, while standard XLA `jax.lax.scan` bounces intermediate activations between HBM and VMEM across ~18 memory-bound ops per layer.
   - `tpu_pallas_wkv7` packs pairs of `[64, 64]` heads side-by-side into `[64, 128]` (`100%` 128-lane VREG utilization) and executes intra-head reductions (`kk` L2-norm, `S @ aa`, `S @ r`, `GroupNorm`, `r_k` bonus) directly on the `128 x 128` MXU (`Precision.HIGHEST`) using static `B_128` and `E_both` operator tiles.
2. **`D = 128` (`Arkon-Zero`) — Native `1-to-1` `[128, 128]` MXU Mapping (`rwkv7_pallas_vmem_d128`)**:
   - Maps each `[128, 128]` head state **1-to-1** onto a `[128, 128]` VMEM tile and the `128 x 128` systolic MXU (`grid = (B, H)`), eliminating `100%` of 2-head pair-packing transposes and odd-head padding.
3. **Long-Context Prefill (`T >= 64`) — `exact_schur_doubling_inverse_mxu` (`rwkv7_mxu_chunkwise_core`)**:
   - Reformulates intra-chunk DPLR recurrence into `log2(K)` exact Block-Recursive Schur Complement Doubling matrix inversions `(I - A_{ab})^{-1}` on the `128 x 128` MXU, seamlessly stitched with `rwkv7_pallas_vmem_fused` on any tail tokens `T % chunk_size`.
4. **`1..8`-Chip Megatron Tensor Parallelism & Native MXU Quantization (`RWKV7TPURunner`)**:
   - Supports lossless `BF16` (`ln0`-folded embeddings) + native TPU MXU `W8A16` (`int8`) and group-32 `W4A16` (`int4`), `< 0.1 ms` zero-recompile HBM `MiSS (r=64)` PyTree hot-swap, `State Cartridges`, and single-dispatch `lax.fori_loop` decode.

## Supported Hardware & Explicit Platform Boundaries

- **Supported Accelerators**: Google Cloud `TPU v5e` (`v5e-1` .. `v5e-8+`), `TPU v6e` (`Trillium`), `TPU v5p` (`Linux x86_64` TPU VM with `jax[tpu]` + `libtpu`). CPU/GPU fallback is supported via `interpret=True` / `rwkv7_jax_scan_core` strictly for functional testing, not production throughput.
- **Explicit Limits**: Requires Google Cloud / Colab TPU runtime (no local consumer PCIe TPU hardware exists); initial XLA + Mosaic Pallas JIT compilation takes `~5–25 s` once per static bucket shape.
