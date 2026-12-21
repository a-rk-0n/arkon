# Flagship Scientific Systems Preprint #17 (`Arkon v1.0.21`)

**Title:** *Zero-SMEM SWAR `dp4a` Ternary `ARKTPN01` (`1.60 bpw`), `lcm(20, 32) = 160` Super-Chunk Split-K, and `Mojo 1.3.0 + MAX 26.8.0` Migration for `WKV-7` (`D = 64 / 128 / 256`)*  
**Author:** Mike Mantush (`a-rk-on` / `a-rk-0n`, independent systems engineering; Apache-2.0)  
**Date (UTC):** `2026-12-21` · **Motto:** *Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness*  
**Hardware:** Single headless Google Colab `NVIDIA Tesla T4` (`sm_75`, `15.0 GiB`, `320.0 GB/s` spec / `219.2 GB/s` measured raw `64 MiB` clone) + `Intel Xeon x86_64` (`AVX2`). Zero local multi-GB weights on host `C:`.  
**Preprint Lineage:** Additive `Mojo 1.3` companion to `Engine II: mojo_wkv7` (Paper #3 `v1.0.7`) and `ARKTPN01` (Paper #8 `v1.0.12`). Preserves `mojo_wkv7/operations/` (`Mojo 1.2 + MAX 26.7`) untouched.

---

## Abstract

We report an empirical clean-room migration and kernel-design study moving `Arkon`'s recurrent `WKV-7` (`D in {64, 128, 256}`) and pre-baked `16`-row Base-3 ternary **`ARKTPN01` (`1.60 bpw`)** operators from `Mojo 1.2.0 + MAX 26.7.0` to **`Mojo 1.3.0 (421b1046) + MAX 26.8.0`** (released `2026-12-17`). First, we document **three undocumented breaking contract changes** in `MAX 26.8.0` `CustomOpLibrary` (`[target: StaticString]` removal, `ManagedTensorSlice` removal in favor of `Some[Input/Output & Tensor] + TileTensorable`, and rejection of capturing GPU closures in `enqueue_function`). Second, while `MAX 26.8.0` cuts `CustomOpLibrary` load time by **`43.2%`** (`8.185 -> 4.649 s`, `1.76x`) and first-call JIT latency by **`21.3%–28.6%`**, a naive migration initially regressed `WKV-7 D=128` by **`+11.1%`**. Switching `unsafe_load/store` from `alignment=1` to `alignment=16` (`LDG.128`/`LDS.128`) resolves this completely across `n = 150` paired `AB/BA` CUDA-event repeats per shape (`max_abs_diff = 0.0`): **`D=64 B=1`: `-8.77%` (`p_Holm = 1.943e-21`)**, **`D=64 B=4`: `-5.31%` (`p_Holm = 5.942e-37`)**, and **`D=128 B=1`: `-15.88%` (`p_Holm = 6.549e-137`)**. Using `GridBlockLaunchConfig(shared_mem_bytes=5120)`, we add a working **`WKV-7 D=256`** dynamic-SMEM kernel (`grid=(16,4), block=256`, `13.9711 ms`, `max_abs_err_y = 2.01e-09` vs `FP64`). Third, for `ARKTPN01`, we show empirically that **staging `16 KiB` activation vectors in dynamic shared memory backfired** (`1.47x–2.50x` slower than `0 B`-SMEM `v1_naive` at `M=1`). Replacing SMEM staging with **zero-SMEM carry-free SWAR Base-3 unpacking + PTX `dp4a.u32.s32` + `lcm(20, 32) = 160` super-chunk Split-K** (only one associative `int64` warp reduction per row) + **single-read `M`-reuse** passes **`142/142` `0 LSB` bit-exact checks** against `C11 Scalar/AVX2` and outperforms **`PyTorch 2.14.1+cu130 cuBLAS FP16`** at **`8.52x` less VRAM** on large `M=1` GEMVs: **`8192x16384 sp0` (dense, `0%` sparsity): `0.9942 ms` vs `1.0862 ms` (`1.09x` faster)**, **`8192x16384 sp75`: `0.6549 ms` (`1.64x` vs `cuBLAS FP16`, `18.09x` vs `C11 AVX2`)**, **`4096x16384 sp75`: `0.4454 ms` (`1.22x` vs `FP16`)**, and **`8192x16384 sp75 M=8`: `32.31x` vs `C11 AVX2`**. We report honest boundaries: `C11 AVX2` still wins small `M=1` tiles (`1024x4096`, `1.01 MiB`) and naive `Mojo CPU` (`ARKTPN01`), `ARKTPN01` remains unpack/compute-bound (`~13.5%` of `T4` raw HBM copy roofline), and our `cuBLAS FP16` baseline excludes CPU activation quantization (`arktpn_quantize_act_q16`).

---

## 1. Breaking Changes Discovered Empirically (`Mojo 1.2 / MAX 26.7 -> Mojo 1.3 / MAX 26.8`)

1. **`rwkv7_native_cpu.mojo` (unmodified):** compiles cleanly (`rc = 0`) on `Mojo 1.3.0 (421b1046)` with deprecation warnings (`Layout(count=...) -> Layout(length=...)` and `MutUntrackedOrigin -> MutUnsafeUntrackedOrigin`), producing a **`10,000 B` smaller ELF** (`368,624 -> 358,624 B`, `-2.71%`). `--self-test` parity is exact (`wkv7_simd8_vs_fp64_max_err = 2.236e-08`).
2. **`wkv7_ops.mojo` (unmodified):** fails to compile on `MAX 26.8.0` due to **three breaking API changes**:
   - **Removal of `[target: StaticString]`:** `execute()` must accept `ctx: DeviceContext` and dispatch via `comptime if ctx.target.is_gpu():` / `ctx.target.is_cpu():`.
   - **Removal of `ManagedTensorSlice` (`InputTensor` / `OutputTensor`):** `execute()` requires `Some[Input & Tensor]` / `Some[Output & Tensor]`, `conforms_to(..., TileTensorable)`, and `.to_tile_tensor[dtype]()` (`.as_imm()` for inputs, strict `ImmUnsafeUntrackedOrigin` vs `MutUnsafeUntrackedOrigin`).
   - **Rejection of capturing GPU closures:** `ctx.enqueue_function[_kernel_fn](raw_ptrs..., ...)` requires a non-capturing `thin` function pointer passed as a compile-time parameter, with dynamic SRAM configured via `execution_config=GridBlockLaunchConfig(..., shared_mem_bytes=...)`.

### 1.1. Feature Probes (`Mojo 1.3.0 + MAX 26.8.0`)

| Probe | Result | Exact Evidence |
| :--- | :---: | :--- |
| `enum` / `union` / `match` / `guard` / typed `except` / `abi(.c)` | **PASS** | `rc=0`, stdout `"LANG13_OK 2 64 42 42"` |
| `interior origins` (`xs.append(40)` after `xs.unsafe_ptr()`) | **PASS** | Rejected at compile time (`use of invalidated interior reference 'xs["element"]'`) |
| `comptime external_call()` (`int32_t(int32_t)`) | **LIMIT** | Rejected: only pointers or 64-bit ints (`<= 6` args, `Int64`/void return) |
| `comptime external_call()` (`int64_t(int64_t)`, `--interpreter-libs`) | **PASS** | `rc=0`, stdout `"COMPTIME_EXT64_OK 493"` |
| `GridBlockLaunchConfig` / `ClusterLaunchConfig` import | **PASS** | `rc=0` (`ClusterLaunchConfig` requires Hopper/Blackwell; not runnable on `sm_75`) |
| `max.nn.Module`, `max.tensor.Tensor`, `max.functional` | **PASS** | All `true` (`max.torch` does not exist) |
| `max export` CLI | **LIMIT** | Requires full `max[serve]` (`pydantic_settings` + `opentelemetry.exporter.prometheus`) |

---

## 2. `WKV-7` Toolchain Comparison & `alignment=16` Fix (`Tesla T4`, `max |y13 - y12| = 0.0`)

### 2.1. Same-GPU Toolchain Overhead (`scripts/238`, unaligned `alignment=1` first pass)

| Metric | `Mojo 1.2 + MAX 26.7` | `Mojo 1.3 + MAX 26.8` | Delta |
| :--- | :---: | :---: | :---: |
| `rwkv7_native_cpu.mojo` build | `18.699 s` | `19.148 s` | `+0.449 s` |
| `rwkv7_native_cpu` ELF bytes | `368,624 B` | `358,624 B` | **`-2.71%`** |
| `CustomOpLibrary(wkv7_ops)` load | `8.185 s` | `4.649 s` | **`-43.2%` (`1.76x`)** |
| First JIT (`d64_B1_T512`) | `28.518 s` | `22.448 s` | **`-21.3%`** |
| First JIT (`d64_B4_T512`) | `27.555 s` | `20.893 s` | **`-24.2%`** |
| First JIT (`d128_B1_T512`) | `26.919 s` | `19.207 s` | **`-28.6%`** |
| First JIT (`step_d64_B1_H64`) | `25.370 s` | `19.824 s` | **`-21.9%`** |
| Unaligned `d128_B1_T512` median | `3.1841 ms` | `3.5369 ms` | **`+11.1%` (fixed below)** |
| Max abs diff across all 7 outputs | — | **`0.0`** | bit-exact |

### 2.2. Paired `AB/BA` Alignment Ablation (`alignment=1` vs `alignment=16`, `n = 150`/shape, `3` rounds, `scripts/239`)

| Shape | `align=1` Median `[95% CI]` | `align=16` Median `[95% CI]` | Delta (ms, `%`) | `p_Holm,3` | `max |diff|` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `d64_B1_T512` | `1.5014` `[1.4798, 1.5193]` | **`1.3692`** `[1.2253, 1.3996]` | **`-0.1316` (`-8.77%`)** | `1.943e-21` | `0.0` |
| `d64_B4_T512` | `3.1926` `[3.1846, 3.2053]` | **`3.0316`** `[3.0201, 3.0393]` | **`-0.1694` (`-5.31%`)** | `5.942e-37` | `0.0` |
| `d128_B1_T512` | `1.8647` `[1.8510, 1.8888]` | **`1.5890`** `[1.5708, 1.6042]` | **`-0.2962` (`-15.88%`)** | `6.549e-137` | `0.0` |

### 2.3. New `WKV-7 D=256` Dynamic-SMEM Kernel (`GridBlockLaunchConfig`, `shared_mem_bytes=5120`)

Initial `block_dim=512` attempts (both `2` and `4` lanes/row) failed on `Tesla T4` with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` (exceeding `65,536` registers/SM). Splitting rows across `grid=(16, 4), block=256` (`64` floats/thread, `4` lanes/row with 2 `shuffle_xor` reductions) launched cleanly at **`13.9711 ms`** `[13.9642, 13.9788]` (`first_jit = 22.361 s`), with `max_abs_err_y = 2.012e-09` and `max_abs_err_s = 1.337e-09` vs `FP64` (`T=64`).

---

## 3. `ARKTPN01` (`16`-Row Base-3, `1.60 bpw`): Why SMEM Backfired & How SWAR `dp4a` Beat `cuBLAS FP16`

### 3.1. Negative Result: Dynamic SMEM Staging (`16 KiB` `act_q` + `barrier()`) Hurt `M=1` (`scripts/239b`)

Staging the `16 KiB` activation vector into dynamic shared memory in `v2..v4` (`256x` redundant copies per layer on `M=1`, plus `barrier()`) consistently **slowed down** `M=1` compared to zero-SMEM `v1_naive` (relying on hardware L1/L2 cache broadcast). Removing SMEM and adding carry-free SWAR Base-3 + `dp4a.u32.s32` + `lcm(20, 32) = 160` super-chunk Split-K flipped every regime:

| Matrix | Config | `v1_naive` (`0 B` SMEM) | `v2` (`SMEM`) | `v3` (`SMEM+subwarp`) | `v4` (`SMEM+2pan`) | Best `v8/v9` (`0 B` SMEM `dp4a`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `4096x16384` | `sp0_M1` | **`2.5440`** | `3.7477` | `5.4687` | `3.8695` | **`0.6606`** |
| `8192x16384` | `sp0_M1` | **`2.6004`** | `5.7522` | `8.9873` | `5.6934` | **`0.9942`** |
| `8192x16384` | `sp75_M1` | **`1.1515`** | `1.5820` | `1.9923` | `1.5485` | **`0.6549`** |
| `8192x16384` | `sp75_M8` | `4.5724` | `6.6974` | `11.3776` | `7.0313` | **`1.3312`** |

### 3.2. Zero-SMEM SWAR Base-3 + `dp4a.u32.s32` + `lcm(20,32)=160` Super-Chunk Split-K (`scripts/239c`)

Each packed `UInt32` holds 4 Base-3 states (`0..242`). Separating even/odd bytes (`0x00FF00FF`) allows multiplying by `3` with **zero inter-byte carry** (`max = 242 * 3 = 726 < 65,536`), emitting 4 unsigned trit bytes (`{0,1,2}`) in one `UInt32` fed straight into PTX **`dp4a.u32.s32`** (4 exact MACs per cycle on `sm_75`). Partitioning `K` into `lcm(20, 32) = 160`-column super-chunks (`8` chunks = `5` complete `32`-k blocks) eliminates all cross-thread dependencies inside the loop, leaving **one associative `int64` warp `shuffle_down` reduction per row** (`0 LSB` error across all **`142/142`** checks).

| Matrix (`ARKTPN01` size, vs `FP16`) | Config | `C11 AVX2` (ms) | Best Mojo 1.3 Kernel & Median `[95% CI]` (ms) | `PyTorch FP16` (ms) | vs `AVX2` | vs `FP16` | `LSB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024x4096 (1.01 MiB, 7.91x)` | `sp75_M1` | `0.3271` | **`v9_dp4a_8super`: `0.4341`** `[0.4015, 0.4547]` | `0.0676` | **`0.75x`** | **`0.16x`** | `0` |
| `1024x4096 (1.01 MiB, 7.91x)` | `sp75_M8` | `1.1499` | **`v9_dp4a_8super`: `0.4977`** `[0.4928, 0.5078]` | `0.0819` | **`2.31x`** | **`0.16x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp0_M1` | `7.7665` | **`v9_dp4a_8super`: `0.6606`** `[0.6458, 0.6791]` | `0.5940` | **`11.76x`** | **`0.90x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp0_M8` | `37.8910` | **`v8_dp4a_4super`: `1.7314`** `[1.7251, 1.7370]` | `0.7025` | **`21.88x`** | **`0.41x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp50_M1` | `5.6938` | **`v9_dp4a_8super`: `0.5530`** `[0.5468, 0.5826]` | `0.5522` | **`10.30x`** | **`1.00x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp50_M8` | `36.6345` | **`v9_dp4a_8super`: `1.2631`** `[1.2580, 1.2742]` | `0.6062` | **`29.00x`** | **`0.48x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp75_M1` | `4.3695` | **`v9_dp4a_8super`: `0.4454`** `[0.4396, 0.4607]` | `0.5430` | **`9.81x`** | **`1.22x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp75_M8` | `23.3765` | **`v8_dp4a_4super`: `0.9396`** `[0.9364, 0.9835]` | `0.6122` | **`24.88x`** | **`0.65x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp90_M1` | `3.9634` | **`v9_dp4a_8super`: `0.4357`** `[0.4206, 0.4591]` | `0.5567` | **`9.10x`** | **`1.28x`** | `0` |
| `4096x16384 (15.03 MiB, 8.52x)` | `sp90_M8` | `14.5853` | **`v6_dp4a`: `0.6402`** `[0.6301, 0.6585]` | `0.6271` | **`22.78x`** | **`0.98x`** | `0` |
| `8192x16384 (30.06 MiB, 8.52x)` | `sp0_M1` | `17.2195` | **`v9_dp4a_8super`: `0.9942`** `[0.9738, 1.0086]` | `1.0862` | **`17.32x`** | **`1.09x`** | `0` |
| `8192x16384 (30.06 MiB, 8.52x)` | `sp0_M8` | `75.4980` | **`v8_dp4a_4super`: `2.8757`** `[2.8655, 2.8863]` | `1.1677` | **`26.25x`** | **`0.41x`** | `0` |
| `8192x16384 (30.06 MiB, 8.52x)` | `sp75_M1` | `11.8455` | **`v8_dp4a_4super`: `0.6549`** `[0.6436, 0.6652]` | `1.0773` | **`18.09x`** | **`1.64x`** | `0` |
| `8192x16384 (30.06 MiB, 8.52x)` | `sp75_M8` | `43.0111` | **`v8_dp4a_4super`: `1.3312`** `[1.3028, 1.3743]` | `1.1578` | **`32.31x`** | **`0.87x`** | `0` |

### 3.3. Key Engineering Findings & Honest Boundaries

1. **Beats `cuBLAS FP16` at `8.52x` less VRAM even at `0%` sparsity:** On `8192x16384 sp0 M=1` (`30.06 MiB` vs `256.00 MiB`), `v9_dp4a_8super` runs in **`0.9942 ms`** vs `1.0862 ms` (`1.09x`); at `sp75 M=1`, `v8` runs in **`0.6549 ms`** (`1.64x` faster than `cuBLAS FP16`, `18.09x` faster than `C11 AVX2`).
2. **Batch-adaptive Split-K trade-off:** `8`-lane Split-K (`v9`) wins `M=1` on `4096x16384` (all sparsities) and `8192x16384 sp0`, whereas `4`-lane (`v8`) wins `M=8` because keeping `8` `int64` accumulators per thread doubles register pressure and shuffle traffic.
3. **Small-tile boundary (negative result):** On `1024x4096` (`1.01 MiB`) `sp75 M=1`, `C11 AVX2` (`0.3271 ms`) still beats `Mojo 1.3 T4 GPU` (`0.4341 ms`, `0.75x`). On CPU, naive Mojo `ARKTPN01` (`scripts/238`, no `maddubs` intrinsic) is `7.7x–20.8x` slower than `C11 AVX2` and loses `arkond`'s zero-float ELF invariant — keep `ARKTPN01` CPU inside `C11`.
4. **Still unpack/compute-bound (`~13.5%` HBM roofline):** At `0.9942 ms` (`29.5 GB/s` unique panel read vs `219.2 GB/s` measured raw copy), `dp4a` `ARKTPN01` still has substantial headroom via lookup-table or fused 2-bit unpack.
5. **Scope disclosures:** `PyTorch FP16` baselines perform dense `16`-bit GEMM and do not include `arktpn_quantize_act_q16` (CPU `Q16 -> INT8` activation quantization); timings represent kernel-only steady-state GPU execution on a single `Tesla T4 sm_75`. All results are author-reported until independently replicated.

---

## 4. Production Package & Verified 64-Hex `SHA-256` Provenance

Additive package committed in `mojo_wkv7/operations_v13/` (`wkv7_ops_v13.mojo`, `arktpn01_ops_v13.mojo`, `README.md`).

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `results/sprint3_live/mojo_1_3_vs_1_2_and_arktpn01_t4_report.json` | `d977d8dc08f3dcd741031c2a56b2a2fe8b5bd8a23260da3382346b5ee5c38356` |
| `results/sprint3_live/arktpn01_gpu_opt_and_wkv7_d128_d256_mojo13_t4.json` | `7422cf8f6dcdb6a7ca02df9ff7dfefe41751279b3f54bca91215b2a83466e220` |
| `results/sprint3_live/arktpn01_nosmem_dp4a_mreuse_mojo13_t4.json` | `8ffcc045eba0c963f2759c7eb34371304110f639a56726e5586ec80daccba263` |
| `mojo_wkv7/operations_v13/wkv7_ops_v13.mojo` | `8f467b6d358e4b99021ce633789623d68cba72ad98fecd7e93c1b2422d9dcfa2` |
| `mojo_wkv7/operations_v13/arktpn01_ops_v13.mojo` | `e65b4ffb6ca5585bddc79e30a5daa1cc2ef27ef4264a686bddfed69ed41f6d19` |
| `arkond_native/src/hal_openset_panel_q14_18.c` | `f7b1e567796ab18c4e27d006870a696c7dcb73f049977a205393c0e89d60a6b6` |
| `scripts/238_benchmark_mojo_1_3_vs_1_2_and_arktpn01_t4.py` | `88e4dc4333e925e0f7938473754a146786877e9f4dfd577b41cb552bffeb889f` |
| `scripts/239_arktpn01_gpu_opt_and_wkv7_d128_d256_mojo13_t4.py` | `9a58d3a42477554f722073494cf8ca2da7378d3944ca1b747169a53d9a2876a5` |
| `scripts/239b_run_arktpn01_gpu_ladder_only.py` | `bf4d2e3d918345417ff631a67f891870f760b74e66713ece92f0ed6edb936466` |
| `scripts/239c_arktpn01_nosmem_dp4a_mreuse_t4.py` | `bfed481d29172a5f73259f97a3c089324596a484d62d30612c51183ce622be0b` |
| `results/sprint3_live/arkon_v1_0_21_paper17_exact_ci_audit.json` | `7ba56147f8eb2ac3acfcb6c1196626a1d98a189a752bd6c4ffb4f3d429f666de` |

**Cost Disclosure (author-reported subscription expenditure, not measured cloud experiment cost):** $350 all-time (100% AI Pro / AI Ultra subscriptions; $0 rented dedicated servers, $0 paid hosting or ads, $0 external investment).
