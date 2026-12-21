# `mojo_wkv7/operations_v13` — `Mojo 1.3.0 + MAX 26.8.0` Additive Operator Package (`Arkon v1.0.21`)

This directory is an **additive** `Mojo 1.3.0 + MAX 26.8.0` custom-op package (`Apache-2.0`). The legacy `mojo_wkv7/operations/` (`Mojo 1.2.0 + MAX 26.7.0`) package remains untouched for backwards compatibility.

## Three `MAX 26.8.0` Contract Changes Addressed
1. **`[target: StaticString]` removed from `execute()`** → take `ctx: DeviceContext` and branch with `comptime if ctx.target.is_gpu():`.
2. **`InputTensor`/`OutputTensor` (`ManagedTensorSlice`) removed from `execute()`** → use `Some[Input & Tensor]` / `Some[Output & Tensor]` + `TileTensorable` + `.to_tile_tensor[dtype]()` (`.as_imm()` for read-only inputs; separate `ImmUnsafeUntrackedOrigin` vs `MutUnsafeUntrackedOrigin`).
3. **Capturing GPU closures rejected by `enqueue_function()`** → pass non-capturing `thin` kernels as compile-time parameter `ctx.enqueue_function[_kernel_fn](raw_ptrs..., ...)` (and `execution_config=GridBlockLaunchConfig(...)` for dynamic shared memory).

## Included Operators
- **`wkv7_ops_v13.mojo`**:
  - `wkv7_fused_seq` (`D=64`, `alignment=16` `LDG.128`/`LDS.128`, `1.3692 ms` on `Tesla T4` vs `1.5014 ms` unaligned, `p_Holm = 1.94e-21`, `0.0` diff)
  - `wkv7_fused_seq_d128` (`D=128`, `alignment=16`, `1.5890 ms` vs `1.8647 ms` unaligned, `-15.9%`, `p_Holm = 6.55e-137`, `0.0` diff)
  - `wkv7_fused_seq_d256` (`D=256`, `grid=(bh,4), block=256, 5120 B dynamic SRAM`, `13.9711 ms`, `max_abs_err_y = 2.01e-9` vs `FP64`)
  - `wkv7_fused_step` (`D=64`, single-token decode)
- **`arktpn01_ops_v13.mojo`** (`0 LSB` bit-identical to `arkond_native/src/hal_openset_panel_q14_18.c` `Scalar` & `AVX2`):
  - `arktpn01_gemm_q16_portable` (portable `0` PTX, `0 B` SMEM, arbitrary batch `B`)
  - `arktpn01_gemm_q16_dp4a` (NVIDIA `sm_75+` carry-free SWAR Base-3 + `dp4a.u32.s32` + `lcm(20,32)=160` super-chunk Split-K + single-read `M`-reuse; `8192x16384 sp0 M=1`: `0.9942 ms` vs `1.0862 ms` `cuBLAS FP16` at **`8.52x` less VRAM**; `sp75 M=1`: `0.6549 ms`, **`1.64x` vs `FP16`**, **`18.09x` vs `C11 AVX2`**; `sp75 M=8`: **`32.31x` vs `C11 AVX2`**)
