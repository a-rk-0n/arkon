# Native `RISC-V 64` Support in Zero-Float / `0-MUL` `arkond v1.0.30`: Universal `RV64GC` + Runtime-Dispatched Ratified `RVV 1.0` (`vrgather.vv`) Twin, `15/15` `0`-Bit Cross-ISA Parity Across `4` Platforms / `3` ISAs, and `OMRI v1.3.2` Cross-ISA Determinism

**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`)  
**Series:** Arkon Engineering Technical Note / Preprint `#26` (`Arkon v1.0.30`, `2026-12-31 UTC`, `Apache-2.0`)  
**Follows:** `Arkon v1.0.29` (Software DOI [`10.5281/zenodo.25845695`](https://doi.org/10.5281/zenodo.25845695), Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857)) & Note / Preprint `#25` (DOI [`10.5281/zenodo.25845175`](https://doi.org/10.5281/zenodo.25845175))  
**Status & Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`* — Prospective self-deposited CERN Zenodo engineering technical note / preprint (multi-vendor 9-model LLM Consilium audited; **not peer-reviewed by an academic journal or conference**). All `RISC-V 64` executions reported here were verified under `qemu-riscv64 8.2.2` user-mode emulation; physical `RISC-V` silicon benchmarking (`TH1520` / `SpacemiT K1`) is explicitly listed as pending onboarding (`§5`, `NR-26 #1`).

---

## Abstract

In `Arkon v1.0.29` (Note `#25`), the unified `11`-module zero-float / `0-MUL` `arkond` daemon shipped across `3` platforms (`Windows 11 ARM64 NEON`, `Linux x86_64 AVX2`, and `Linux aarch64 NEON`), leaving `RISC-V 64` unsupported. Across `2` immutable release audit reports (`r1030` and baseline `r1029`), **`Arkon v1.0.30`** adds **native `RISC-V 64` support targeting one portable `1,528,840 B` (`1.46 MiB`) ELF binary (`arkond-linux-riscv64`)** — where the `x86_64` and `aarch64` binaries are `1.99×` and `1.29×` the `RISC-V 64` binary size — while keeping **`0` external Cargo crates**, **`11/11` linked zero-float ISO C11 modules**, and **`100.0%` `0`-bit digest preservation vs `v1.0.29`**:

1. **`SIGILL`-Free on Tested `QEMU` Profiles (Designed for `RV64GC` Compatibility):** Base compilation targets `-march=rv64gc -mabi=lp64d -mstrict-align` (`-Wall -Wextra -Werror`, mitigation intended for misaligned accesses; physical M-mode trap counts unmeasured; `Zihintpause` `pause` encoded via `.insn i 0x0F, 0, x0, x0, 0x010`). Five `VLEN`-agnostic ratified `RVV 1.0` `0-MUL` kernels (`vrgather.vv` + `vwaddu.wv` + `vsra.vv`) are compiled inside scoped `.option push; .option arch, +v; ... .option pop` blocks and gated by `arkon_q18_has_rvv10()` via Linux 6.4+ `__NR_riscv_hwprobe (258)` (`RISCV_HWPROBE_IMA_V`) with a `/proc/cpuinfo` pre-ratified T-Head (`thead`/`th1520`/`c910`/`c906`/`c920`) blocklist before `AT_HWCAP` `'V'`. Under `qemu-riscv64 -cpu rv64,v=false`, an unguarded vector probe traps with `SIGILL` (`returncode = 132`), whereas `arkond-linux-riscv64` runs cleanly on `riscv64gc_scalar_0mul` (`status = ok`); inside the **exact same ELF**, it switches automatically to `riscv64_rvv_0mul` on both `rv64,v=true,vlen=128,vext_spec=v1.0` and `rv64,v=true,vlen=256,vext_spec=v1.0` (`SpacemiT K1`-class).
2. **`0`-FP & Default-DENY `0-MUL` Disassembly Audit Across `4` Platforms:** Across all `3` stripped Linux ELFs (**`1,452,003` disassembly lines** total: `x86_64` `642,096`, `aarch64` `412,073`, `riscv64` `397,834` — with **`0` SIMD data-move idioms** on `riscv64`), our extended `tools/arkond_zero_float_gate.py` (catching `fadd.d`, `fld`, `c.fld`, `fmv.d.x`, `vfadd.vv`) **reports `fp_count = 0` per binary**. All `11/11` MSVC ARM64 `.obj` modules report **`c11_fp_count = 0`** across `95,341` instructions (`+crt-static` embeds `libucrt.lib` outside C11 `.obj`; linker configuration is repository/build metadata outside `r1030` JSON). Default-DENY `0-MUL` positive-allowlist gates pass **`17/17` ARM64 (MSVC & Linux)**, **`15/15` `x86_64 AVX2`**, and **`12/12` `RISC-V 64`** (`7` `RV64GC` scalar + `5` `RVV 1.0` vector kernels; `0` `mul*`/`vmul*`/`vmacc*`/`vf*`).
3. **`15/15` `0`-Bit Cross-ISA Parity (`12` `SHA-256` + `3` `FNV-1a64`) Across `6` Executions (`4` Platforms, `3` ISAs) & `OMRI v1.3.2` Check:** All `12` `SHA-256` and `3` `FNV-1a64` verification digests match bit-for-bit across `Win11 ARM64 NEON`, `Linux x86_64 AVX2`, `Linux aarch64 NEON`, `Linux riscv64` (`v=false`), `RVV 1.0 VLEN=128`, and `RVV 1.0 VLEN=256`, **and match `Arkon v1.0.29` (`15/15` unchanged)**. `OMRI v1.3.2` (`320`-probe bank, `SplitRegistry` zero-leakage cert: `layer_calib = 96`, `layer_eval = 224`, `0` intersections) yields identical `determinism_sha256 = a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38` between `Win11 ARM64` (full metrics reported: `AUROC = 1.0`, `brier = 0.055362`, `ece_4bin = 0.21375`, exact-test `wilcoxon_p = 0.007812` as recorded) and `Linux x86_64` (`omri_v132_linux_sha256`; `riscv64_omri_python_tested_yet = false`).

---

## 1. Design of Universal `RV64GC` + Ratified `RVV 1.0` Runtime Dispatch

Why does shipping one `riscv64` binary require extra engineering? Early RISC-V developer silicon (`T-Head TH1520` / `Xuantie C910` powering Scaleway `EM-RV1` / `RISE` CI) implemented **pre-ratified `RVV 0.7.1`** (`XTheadVector`), whose encodings conflict with ratified `RVV 1.0` and where Linux disables vector support due to `GhostWrite`. By contrast, newer `RVA22U64` silicon (`SpacemiT K1`, `8× X60`, `VLEN = 256`) implements **ratified `RVV 1.0`**, whose `vrgather.vv` instruction is the architectural counterpart to `ARM64 NEON TBL` (`vqtbl1q_u8`) and `x86_64 AVX2 vpshufb`. Meanwhile, in-order `SiFive U74` (`VisionFive 2`) cores have no vector unit and trap unaligned loads/stores to M-mode firmware (SBI), causing severe slowdowns.

| Mechanism in `arkond v1.0.30` | Source Location | Engineering Purpose & Hardware Guard |
| :--- | :--- | :--- |
| **Strict-aligned `RV64GC` baseline** | `build.rs` (`L236–260`) | Compiles all `11` C11 units with `-march=rv64gc -mabi=lp64d -mstrict-align -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror` (gate `fp_count = 0`; compiled to mitigate misaligned accesses, physical M-mode trap counts unmeasured). |
| **Scoped `.option arch, +v` RVV 1.0** | `arkond_mosaic_q18.c` (`L1812–1905`, `L3585–3653`) | Isolates `vrgather.vv` + `vwaddu.wv` + `vsra.vv` inside `VLEN`-agnostic (`128/256/512+`) assembly blocks without polluting global ELF ISA flags. |
| **Dual-layer `arkon_q18_has_rvv10()`** | `arkond_mosaic_q18.c` (`L1567–1643`) | Primary check: Linux 6.4+ `__NR_riscv_hwprobe (258)` querying `RISCV_HWPROBE_KEY_IMA_EXT_0 (4)` & `RISCV_HWPROBE_IMA_V (1<<2)`. Fallback on `-ENOSYS`: blocks `thead`/`th1520`/`c910`/`c906`/`c920` in `/proc/cpuinfo` before checking `AT_HWCAP` `'V'`. Env overrides: `ARKOND_FORCE_SCALAR=1`, `ARKOND_FORCE_RVV10=1`. |
| **`Zihintpause` spin-wait (`pause`)** | `arkond_mosaic_q18.c` (`L2396`), `hal_unhobblex_dag_q14_18.c` (`L65`) | Emits `.insn i 0x0F, 0, x0, x0, 0x010` (`fence w, 0` hint = architectural `NOP` on pre-`Zihintpause` `RV64GC`, `0` syscall overhead during hybrid spin-then-yield). |
| **Aligned `4-in-13` unpack & Rust `arkond`** | `arkond_mosaic_q18.c`, `arkond_cmd.rs`, `main.rs` | Byte-aligned assembly in `4-in-13` avoids misaligned `memcpy(&w0, ...)`; `main.rs --audit-disasm` accepts `--arch riscv64-gnu`; `Cargo.toml` stays at `0` external crates (`24` packaged files, `hygiene_hits = 0`). |

### Audited `12/12` Default-DENY `0-MUL` RISC-V 64 Hot-Path Kernels

`tools/arkond_zero_float_gate.py` enforces a strict **default-DENY positive allowlist** (`RISCV64_ZERO_MUL_POSITIVE_ALLOWLIST`: pure `RV64I`/`Zba`/`Zbb`/`RVC` integer + ratified `RVV 1.0` `vrgather`/`vwaddu`/`vsra`/`vadd`/load-store ops; **explicitly rejecting** `mul*`, `div*`, `rem*`, `c.mul`, `c.fld*`/`c.fsd*`, `vmul*`, `vwmul*`, `vmacc*`, `vmadd*`, `vdiv*`, `vf*`, `vmf*`):

- **`7` `RV64GC` Scalar Kernels:** `arkon_q18_xor_flip512`, `arkon_q18_quarter_turn_rot32`, `arkon_q18_power_dot64`, `arkon_q18_power_tile32_dot64_scalar`, `arkon_q18_power_tile32_dot64_t2_scalar`, `arkon_q18_rosa256_shiftxor`, `arkon_q18_unpack_4in13_row16`.
- **`5` Ratified `RVV 1.0` Vector Kernels (`vrgather.vv` / `vsra.vv`):** `arkm_tile32_tbl3_bias_rvv10`, `arkm_tile256_wide_tbl3_bias_rvv10`, `arkm_tile32_tbl3_bias_pack13_rvv10`, `arkm_tile256_wide_tbl3_bias_pack13_rvv10`, `arkon_q18_power_tile32_dot64_rvv10` (all-`int32_t` shift-add twin for `|xu| > 8388607` fallback).

*(Note: As in Note `#25`, general `Q14.18` control, RMS, and `UnhobbleX` helpers outside the Base-9 dyadic/ROSA hot path use integer multiplication by design.)*

---

## 2. Quad-Platform (`3`-ISA) Build, `0-FP`, `0-MUL` & `SHA-256` Release Matrix (`r1030`)

| Released Binary (`arkond v1.0.30`, `0` Crates, `11/11` C11) | Bytes (`MiB`) | Delta vs `v1.0.29` | Full 64-Hex `SHA-256` | `0-FP` Disassembly Gate | `0-MUL` Allowlist |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `arkond-linux-x86_64` (`AVX2`) | `3,042,504` (`2.90`) | `+15,008 B` (`+0.50%`) | `b1a448e9979f51ce364f60a67b857664b70d7be3dcd54dbdec38a10432120ebe` | **`0` FP** (`642,096` lines, `7,028` data moves) | **`15/15` PASS** |
| `arkond-linux-aarch64` (`NEON`) | `1,971,072` (`1.88`) | `0 B` size (`0.00%`; hash rebuilt) | `ee422b465fad904c7c53f71e7c3ba05ff19c5e3552a4936332ae3b11a5b6dc6d` | **`0` FP** (`412,073` lines, `734` data moves) | **`17/17` PASS** |
| **`arkond-linux-riscv64` (`RV64GC` + `RVV 1.0`)** | **`1,528,840`** (**`1.46`**) | *New platform* (`x86_64` is `1.99×` size) | `0611264ed553d8be7d94e952069210b606da27caa417d47c4677d7692f2e1466` | **`0` FP** (`397,834` lines, **`0` data moves**) | **`12/12` PASS** |
| `arkond-windows-arm64.exe` (`NEON`, `+crt-static`) | `1,575,424` (`1.50`) | `+9,216 B` (`+0.59%`) | `bbdc2c8998b38608a061eac1f062d801902772e40e8ad586075bec31ab6831c2` | **`0` FP in `11/11` `.obj`** (`95,341` C11 ins, `+12`) | **`17/17` PASS** |

**Toolchains (`r1030`):** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `riscv64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `qemu-riscv64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1.20)` (`ci_gcc_wall_wextra_werror_all_3_isas = true`, `crates_io_lib_target_verified = true`, `build_sec`: Win11 ARM64 `128.61 s`, Linux `x86_64` `124.32 s`, `aarch64` `113.16 s`, `riscv64` `78.7 s`; Win11 HTTP `/v1/health` returned `"1.0.30"`).

**Runtime `RISC-V 64` Dispatch & `SIGILL` Trap Verification (`r1030`):**

| Test Profile (`arkond-linux-riscv64` — **identical ELF**) | CPU Spec / Gate | Observed `simd_backend` | `SIGILL`? | `self_test` (`ms`) | `self_test_all` (`s`, *QEMU*) | `15/15` Digests |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Negative control (`rvv_trap_probe`) | `qemu-riscv64 -cpu rv64,v=false` | *(unguarded vector opcode)* | **YES (`rc = 132`)** | — | — | — |
| `TH1520` / `U74` safe profile | `qemu-riscv64 -cpu rv64,v=false` | **`riscv64gc_scalar_0mul`** | **NO (`status = ok`)** | `17.668` | `43.92` | **`15/15` exact** |
| `RVA22` `RVV 1.0` `128`-bit profile | `rv64,v=true,vlen=128,vext_spec=v1.0` | **`riscv64_rvv_0mul`** | **NO (`status = ok`)** | `29.908` | `103.98` | **`15/15` exact** |
| `SpacemiT K1` `RVV 1.0` `256`-bit profile | `rv64,v=true,vlen=256,vext_spec=v1.0` | **`riscv64_rvv_0mul`** | **NO (`status = ok`)** | `18.162` | `110.27` | **`15/15` exact** |

*(Emulation Caveat: Elapsed `self_test_all` times under `qemu-riscv64 8.2.2` user-mode emulation were `43.92 s` on `riscv64gc_scalar_0mul` vs `103.98 s` on `RVV 1.0 VLEN=128` vs `110.27 s` on `RVV 1.0 VLEN=256`. These timings are not predictive of physical `RVV 1.0` hardware performance and validate functional vector execution and `0`-bit parity only — see `NR-26 #1`.)*

---

## 3. Complete `15/15` `0`-Bit Cross-ISA Digest Ledger (`6/6` Runs, `100%` Match to `v1.0.29`)

| Verification Digest Key | Full `SHA-256` / `FNV-1a64` Digest (`v1.0.30 == v1.0.29`) | Exact Runs |
| :--- | :--- | :---: |
| `token_chunk_arkql_probe_sha256` | `c012ffd497f64f7b4edda2e5dcc5239034022f089a143f84957f8c6d057b17bd` | `6/6` (`0`-bit) |
| `token_chunk_trace_sha256` | `f61fa472e05b1e267ae74ef90ecdbb37568b5725026814e37fdb7a9dcd063f2a` | `6/6` (`0`-bit) |
| `arktpn01_sha256` | `e27d60a586128471645e810be1a50d85916c6f32ec42c23ce9e113634b756214` | `6/6` (`0`-bit) |
| `unhobblex_dag_sha256` | `0c113a3212041d9ba3d8ba2d9beb6a734f9119cc366767d241c61c449007cccf` | `6/6` (`0`-bit) |
| `int4_4plane_eq_nibble_sha256` | `6d53cc8659782f03eebcb4e6757e3278cc7f6ee3c090c9239e0433f68bbd4dcb` | `6/6` (`0`-bit) |
| `jacobi_svd_q18_sha256` | `de87b2e0254486bad4d56ef1b4ef0dd5fa02881777a6fb70ab250a3b73be68c5` | `6/6` (`0`-bit) |
| `diloco_kw_sha256` | `b572c47697798ded1fcbc75da87a07778d7034cd81a03d9e409110b66abf8d3f` | `6/6` (`0`-bit) |
| `power_gemm_0mul_sha256` | `e892b96482ebfe50fa793a22cb01f9f5cccbaa8aa3694392410656421bd922bc` | `6/6` (`0`-bit) |
| `mosaic_2x2_state_fnv64` | `483b635076d0525b` | `6/6` (`0`-bit) |
| `mosaic_2x2_logits_fnv64` | `c8443eb1df0c74fe` | `6/6` (`0`-bit) |
| `mosaic_2x2_unit_sleep_fnv64` | `e5f55ded5275be7c` | `6/6` (`0`-bit) |
| `bench_plain_arktpn01_out_sha256` | `67d8139db0a9fa909ec19c801ceb2c0f874a3aba09899d3b34d153cdf7676bc9` | `6/6` (`0`-bit) |
| `bench_unhobblex_dag_dag_sha256` | `e3c1122f11565f28a3ddb48e81eba0b31bbc6ef1398e01cf9d6aec94ecf5775a` | `6/6` (`0`-bit) |
| `bench_unhobblex_gather_gather_sha256` | `38ba65f14b99a2785a524b1a84f3c0cd1622b0c76e973a6bc988cc375e7f99e2` | `6/6` (`0`-bit) |
| `arkql_selftest_roundtrip_sha256` | `6e36f9a64961c70c5c7125475d1e100196df385108ede86233d3c7baa559dd80` | `6/6` (`0`-bit) |

**Micro-Benchmarks Observed in `r1030` (Informational; Native vs. Emulated Clearly Separated):**
- **Native `Linux x86_64 AVX2`:** `ARKTPN01` (`1024×4096`, `3.95×` compression, `0` diff bits): scalar `1285 µs` vs panel `M=1` `315 µs` (`4.08×`), `M=8` `155 µs/tok` (`8.29×`); `UnhobbleX` `2,724`-edge DAG `1T` `3380 µs` → `4T` `2353 µs` (`1.44×`, `99.66%` reach pruning, `0` bad skips); `Power-GEMM` `1T` `10793 µs` → `8T` `2339 µs`.
- **Native `Win11 ARM64 NEON` (author-reported `Snapdragon 7c`, `c11_fp_count = 0` in audited C11 `.obj`):** `Power-GEMM` `1T` `6972 µs` → `8T` `921 µs`; `self_test` `1.893 ms`; `self_test_all` `3880.199 ms`; `bench_plain` runs `portable_c11_scalar` (`0` diff bits; `_WIN32` `bench_unhobblex` records `dag_edges = 0` with identical `dag_sha256`).
- **Page Discard (`SharedCachePool64K` & `ARKPWR02`):** `256 KiB` (`api_kind = 1` Win32 `DiscardVirtualMemory`, `api_kind = 4` Linux `MADV_DONTNEED` across `x86_64`, `aarch64`, and all `3` `riscv64` profiles) and `384 KiB` inactive brick discard verified across all `6/6` executions.

---

## 4. `OMRI v1.3.2` Cross-ISA Determinism Verification (`Win11 ARM64 == Linux x86_64`)

As a companion regression check alongside `arkond v1.0.30` (`r1030`), we re-verified `OMRI v1.3.2` (`320`-probe bank, `master_seed = 20261216`, `passkey_independent_seed = 629739788`, `task_kernel_independent_seed = 3766003492`):
- **Zero-Leakage Audit Certificate:** `layer_calib = 96`, `layer_eval = 224`, `layer_probe_intersection_count = 0`, `kv_calib_vs_conformal_intersection_count = 0`, `verified_zero_prompt_leakage = true` (`shared_template_families_note = 60`, `4` balanced domains × `80` probes).
- **Exact Cross-ISA Metrics:** On `Win11 ARM64`, `r1030` records `AUROC = 1.0`, `brier = 0.055362`, `ece_4bin = 0.21375`, exact-test `wilcoxon_p = 0.007812` (as recorded), and `determinism_sha256 = a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38`; `Linux x86_64` records the identical hash (`omri_v132_linux_sha256`). *(Note: `OMRI v1.3.2` on physical `riscv64` is wired into `.github/workflows/riscv64.yml` pending hardware onboarding; `riscv64_omri_python_tested_yet = false` in `r1030`.)*

---

## 5. Physical `RISC-V` Silicon Onboarding Readiness & Negative Results (`NR-26 #1..#4`)

The release ships a ready-to-activate physical-silicon GitHub Actions workflow (`.github/workflows/riscv64.yml`, targeting `ubuntu-24.04-riscv` — Scaleway `EM-RV1`, T-Head `TH1520` `4× C910 @ 1.85 GHz`, `16 GB` RAM — set to `workflow_dispatch` until the free [`RISE RISC-V Runners`](https://github.com/apps/rise-risc-v-runners) app is installed on `a-rk-on`, docs: https://riscv-runners.riseproject.dev) plus copy-paste onboarding applications (`docs/tracks/08_RISCV_Silicon_Onboarding_and_Applications.md`; mirrored in the public release repo as `docs/RISCV_Silicon_Onboarding_and_Applications.md`) for **`GCC Compile Farm`** (`cfarm95` `SpacemiT K1 RVV 1.0 VLEN=256`, `cfarm94` `VisionFive 2 U74`), **`Cloud-V SSH`**, and the **`RISC-V Developer Boards Program`**.

| ID | Honest Boundary / Negative Result | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-26 #1`** | **No physical `RISC-V` silicon benchmark yet** (`QEMU 8.2.2` only) | All `3` `riscv64` profiles ran under `qemu-riscv64 8.2.2` user-mode emulation; `RVV 1.0` emulation (`103.98–110.27 s`) is slower than scalar (`43.92 s`). Real `tok/s`, `RVWMO` stress, and `rdcycle` timings await `RISE TH1520` / `cfarm95` silicon. |
| **`NR-26 #2`** | **`OMRI v1.3.2` Python check ran on `Win11 ARM64 == Linux x86_64` only** | Identical `determinism_sha256` verified on `2/4` platforms (`r1030`); `riscv64` `OMRI` step is staged inside `.github/workflows/riscv64.yml` for physical silicon CI. |
| **`NR-26 #3`** | **`riscv64` `bench_plain` uses `portable_c11_scalar` & `RVV 1.0` `ARKTPN01` twin is future work** | In `v1.0.30`, ratified `RVV 1.0` implements vectorized versions of the `5` Base-9 / `pack13` `0-MUL` `Arkon-Mosaic 2x2` kernels; `ARKTPN01` ternary GEMM stays portable scalar (`0` diff bits) on `riscv64`. |
| **`NR-26 #4`** | **Operational & PE-CRT boundaries** | Repository/build configuration outside `r1030` JSON: `RISE` GitHub App is not yet installed on `a-rk-on` (`riscv64.yml` defaults to `workflow_dispatch` so `push` CI stays green), and Windows PE `.exe` links static `libucrt.lib` outside `11/11` `0-FP` C11 `.obj` modules. `r1030` specifies `qemu-riscv64 8.2.2` for the three `riscv64` runs (`linux_aarch64` runner environment is not separately specified inside `r1030`). |

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `results/sprint3_live/arkond_v1_0_30_4plat_riscv64_report.json` | `c0f3faecf2f3b357859dbc71544a490aeb179e641ddc6e79706be81619873e88` |
| `results/sprint3_live/arkond_v1_0_29_3plat_release_report.json` | `04f9e9cc2827d1ebba233fa6f1886bfb11ca99212328877f1eb1af8eb00f2af8` |
| `results/release_arkond_v1_0_30_riscv64/RELEASE_MANIFEST.json` | `ffbad0c1f375a6aabd402a8462a0c346391e5ce983cdeb88d866008db7f2c039` |
| `arkond_native/Cargo.toml` | `9ca33c4b709cfdeca5104ab09b8c17712b2ee6138731040791f25f97e78e5289` |
| `arkond_native/build.rs` | `aa9afb5e0444b2f06739fee0959488e95e26ad87ba0d0a1262963646c41efde4` |
| `arkond_native/src/arkond_mosaic_q18.c` | `fe403039743aa96681525f62e51f94a3f6cc07232b123382ae029577aea883e4` |
| `arkond_native/src/hal_unhobblex_dag_q14_18.c` | `4405f221b7e2e553ea97fe4de4f02355ab3e7b2901685753b64f207a4a290809` |
| `arkond_native/src/arkond_cmd.rs` | `bdb49e7237c95c4d967b800003832693fca1b06805f7dc5bd673863b0134c586` |
| `arkond_native/src/main.rs` | `28428bdf43620691c591871cd619b83870c6b7c6d77d102c885e46837021d1b9` |
| `tools/arkond_zero_float_gate.py` | `a0ab96bf5a48e575282d1802d69364ca20095754ee4ca3e269816cf81ff8c4cf` |
| `docs/tracks/08_RISCV_Silicon_Onboarding_and_Applications.md` | `4c27ccda58f1531644ef41052d6562b56e6679040184a184dc2212f5bbbc0b9e` |

**Cost & Operational Disclosure (author-self-reported):** `$350` self-reported cumulative subscription spend (`AI Pro` / `AI Ultra`, unverified Google revocation `2026-12-18`); `$0` dedicated servers, paid hosting, ads, or external investment; `0 B` model weights on local `C:` (`17.662 GiB` free in `r1030`). Ephemeral cloud build VMs deleted immediately (`ephemeral_colab_cpu_vm_deleted = true`).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)` Presentation Layer)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r30_linux_x86_mib` | `3042504 / 1048576` | `2.901558` | `2.90` |
| `r30_linux_arm_mib` | `1971072 / 1048576` | `1.879761` | `1.88` |
| `r30_linux_rv64_mib` | `1528840 / 1048576` | `1.458015` | `1.46` |
| `r30_linux_rv64_kib` | `1528840 / 1024` | `1493.007813` | `1493.01` |
| `r30_win_arm64_mib` | `1575424 / 1048576` | `1.502441` | `1.50` |
| `r30_delta_x86_vs_v1029_bytes` | `3042504 - 3027496` | `15008.000000` | `15008` |
| `r30_delta_x86_vs_v1029_pct` | `((3042504 - 3027496) / 3027496) * 100` | `0.495723` | `0.50` |
| `r30_delta_arm_vs_v1029_bytes` | `1971072 - 1971072` | `0.000000` | `0` |
| `r30_delta_win_vs_v1029_bytes` | `1575424 - 1566208` | `9216.000000` | `9216` |
| `r30_delta_win_vs_v1029_pct` | `((1575424 - 1566208) / 1566208) * 100` | `0.588428` | `0.59` |
| `r30_rv64_vs_x86_size_ratio_x` | `3042504 / 1528840` | `1.990074` | `1.99` |
| `r30_rv64_vs_arm_size_ratio_x` | `1971072 / 1528840` | `1.289260` | `1.29` |
| `r30_win_c11_ins_delta_vs_v1029` | `95341 - 95329` | `12.000000` | `12` |
| `r30_total_elf_ins_3_linux` | `642096 + 412073 + 397834` | `1452003.000000` | `1452003` |
| `r30_x86_arktpn01_m1_speedup_x` | `1285 / 315` | `4.079365` | `4.08` |
| `r30_x86_arktpn01_m8_speedup_x` | `1285 / 155` | `8.290323` | `8.29` |
| `r30_rv64_self_test_all_gc_s` | `43920.83 / 1000` | `43.920830` | `43.92` |
| `r30_rv64_self_test_all_v128_s` | `103978.923 / 1000` | `103.978923` | `103.98` |
| `r30_rv64_self_test_all_v256_s` | `110266.728 / 1000` | `110.266728` | `110.27` |
