# RISC-V 64 RVV 1.0 Fast-Path Parity (`T2` Power-GEMM, Dense-64 `T2` `tile32`/`wide256` `0-MUL`, and Strided `INT4 g32` LM-Head), `19/19` RV64 `0-MUL` Kernels, and Multi-Threaded `RVWMO` Regression Gate in `arkond v1.0.32`, with Green Physical `Scaleway EM-RV1` (`TH1520` `C910`) `RISE` CI for `v1.0.31` (Run `#53184755812`)

**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`)  
**Series:** Arkon Engineering Technical Note / Preprint `#28` (`Arkon v1.0.32`, `Apache-2.0`, `2027-01-02`)  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Prior Releases:** Software Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857) · `v1.0.31` [`10.5281/zenodo.25875894`](https://doi.org/10.5281/zenodo.25875894) · Note `#27` [`10.5281/zenodo.25875165`](https://doi.org/10.5281/zenodo.25875165) · `v1.0.30` [`10.5281/zenodo.25852845`](https://doi.org/10.5281/zenodo.25852845) · Note `#26` [`10.5281/zenodo.25852353`](https://doi.org/10.5281/zenodo.25852353) · `v1.0.29` [`10.5281/zenodo.25845695`](https://doi.org/10.5281/zenodo.25845695) · Note `#25` [`10.5281/zenodo.25845175`](https://doi.org/10.5281/zenodo.25845175)  
**Status:** Prospective self-deposited CERN Zenodo engineering technical note *(multi-vendor 9-model LLM Consilium audited; **not peer-reviewed by an academic journal or conference**)*.

---

## Abstract

In `Arkon v1.0.31` (Note `#27`, DOI [`10.5281/zenodo.25875165`](https://doi.org/10.5281/zenodo.25875165); Software DOI [`10.5281/zenodo.25875894`](https://doi.org/10.5281/zenodo.25875894)), dual `0-MUL` `RISC-V 64` `ARKTPN01` joined the `5` Base-9/`pack13` `Mosaic 2x2` vector kernels (`16/16` RISC-V `0-MUL`), while `T2` Power-GEMM, Dense-64 `T2` (`tile32`/`wide256`), and strided `INT4 g32` LM-head fast paths remained scalar on `RVV 1.0`, multi-threaded `RVWMO` weak-memory execution lacked a targeted concurrency regression gate, and live physical `RISE` CI Run `#53136609966` (`v1.0.30`, `12/12` RV64 `0-MUL` baseline) had failed at Step 7 (`--objdump`). Across **6 immutable audit reports** (`r1032`, `r_rise_run2`, `r_rise_run1`, `r1031`, `r1030`, `r1029`), **`Arkon v1.0.32`** delivers:

1. **Ratified `RVV 1.0` Fast-Path Parity & `19/19` Default-DENY `0-MUL` (`arkond_mosaic_q18.c`):** Adds `3` exported default-DENY-audited `0-MUL` vector kernels — `arkm_tile32_tbl3_bias_dense64_t2_rvv10`, `arkm_tile256_wide_tbl3_bias_dense64_t2_rvv10` (both sharing `arkm_rvv10_tbl3_exec32_dense64_t2` + `arkm_rvv10_combine_planes_to_out32`), and `arkon_q18_power_tile32_dot64_t2_rvv10` (`vsetivli zero, 4, e32, m1, ta, ma`, `vsra.vv` weight-stationary nibbles) — expanding Linux `riscv64` from `16/16` to **`19/19` `0-MUL` kernels** (`19/19` Win11 ARM64, `17/17` Linux `x86_64`, `19/19` Linux `aarch64`, **`19/19` Linux `riscv64`**). Also adds `VLEN`-agnostic strided `arkm_dot32_i4pack_x16_rvv10` (`vlse16.v` + `vwmul.vv`/`vwmacc.vv`/`vredsum.vs` LM-head helper, outside `0-MUL` allowlist like `NEON`/`AVX2` twins), verified by built-in differential self-tests (`arkond_mosaic_q18.c` `L14382–14429`).
2. **Targeted Multi-Threaded `RVWMO` Concurrency Regression Gate (`arkond_cmd.rs` `L5698–5783`):** Runs a 4-thread `SlotPool<u64>` (`64` capacity, targeting `4 × 500` insert/read/detach/recycle iterations with `SeqCst` error latches and `total_ops > 0` completion check) plus a `128`-slot / `256`-task `Conflict-DAG` bit-exactness test (`1T == 2T == 4T == 8T` × `4` epochs). All **`6/6` executions across `4` platforms / `3` ISAs** pass with `rvwmo_stress_ok = true` (targeted regression test, not exhaustive weak-memory proof).
3. **First Fully Green Physical `Scaleway EM-RV1` (`T-Head TH1520`) `RISE` CI Run (`#53184755812` on `v1.0.31`):** Following `v1.0.31`'s direct `\x7fELF` gate fix, physical runner `riscv-runner-ci-yo4bxjger` executed **`11/11` steps with `conclusion = "success"`** against **`v1.0.31` commit `053f31ba98fa`** (`688 s` = `11.47 min` workflow wall; `663 s` = `11.05 min` job wall; sum of all `11` step durations `654 s` + `9 s` runner overhead: Step 4 `74 s`, Step 6 native C11 + Rust `--release` `530 s`, Step 7 `0-FP` + `16/16` `0-MUL` `12 s`, Step 8 `15/15` parity + `OMRI v1.3.2` `conclusion = "success"` `19 s`, Step 9 artifact `arkond-linux-riscv64-silicon` `923,191 B` `5 s`). On the same `TH1520` board class, `r_rise_run1` (`#53136609966`) explicitly records `rv64imafdcsu` and `vector_disabled_in_kernel = true` (inferred for Run 2, as Step 3 stdout is absent from `r_rise_run2`); pre-release `v1.0.32` `RVV 1.0` & `RVWMO` tests ran under `qemu-riscv64 8.2.2` (`NR-28 #1`).
4. **Full-ELF `0-FP` & `15/15` `0`-Bit Cross-ISA Parity (`r1032 == r1031 == r1030 == r1029`):** Staged `arkond-linux-riscv64` is `1,541,128 B` (`1.47 MiB`, `+12,288 B` / `+0.80%` vs `v1.0.31`, `0` gate-classified data-move idioms). Full-ELF `objdump -d` reports **`fp_count = 0`** across all `3` Linux ELFs (`1,459,573` lines vs `1,453,246` in `v1.0.31`, `+6,327` lines) and `11/11` MSVC `.obj` (`95,458` audited instructions, `Δ0` audited instructions vs `v1.0.31`; executable size `+6,144 B`). All `15/15` digests (`12` SHA-256 + `3` FNV-1a64) match `0`-bit across `6/6` runs and `3` prior releases; `OMRI v1.3.2` (`320` probes, `0` prompt intersections, `60` shared template families) matches `Win11 ARM64 == Linux x86_64`.

---

## 1. New Ratified `RVV 1.0` Fast-Path Kernels & `19/19` `0-MUL` Allowlist

All new vector code sits inside scoped `.option push / .option arch, +v / .option pop` blocks in `arkond_mosaic_q18.c` (clean `v1.0.32` snapshot, `0` external Cargo crates, `11/11` C11 modules under `-Wall -Wextra -Werror`):

- **`arkm_rvv10_tbl3_exec32_dense64_t2` + `arkm_tile32_tbl3_bias_dense64_t2_rvv10` (`L1938`, `L2055`) & `arkm_tile256_wide_tbl3_bias_dense64_t2_rvv10` (`L2064`):** Weight-stationary 2-token (`T2`) Dense-64 `0-MUL` 3-plane lookup (`arkm_rvv10_combine_planes_to_out32`, `L1858+`), eliminating redundant weight reloads across adjacent token pairs while dispatching directly at `L4544`, `L6349`, and `L6680`.
- **`arkon_q18_power_tile32_dot64_t2_rvv10` (`L2428`):** Weight-stationary `T2` Power-GEMM `0-MUL` vector twin using `vsetivli zero, 4, e32, m1, ta, ma` and `vsra.vv`/`vxor.vv`/`vsub.vv`/`vand.vv`/`vadd.vv` across `8` packed nibbles (`16` vector accumulators `v0..v15`) with optional zero-skip (`beqz`) and runtime dispatch in `arkon_q18_power_tile32_dot64_t2_auto` (`L2575`).
- **`arkm_dot32_i4pack_x16_rvv10` (`L8271`, LM-head helper, *non-`0-MUL`*):** `VLEN`-agnostic (`VLEN >= 128`) strided `INT4 g32` LM-head dot product (`vle8.v` → `vsext.vf2` → strided `vlse16.v` with byte stride `4` → `vwmul.vv` + `vwmacc.vv` → `vredsum.vs` → `vmv.x.s`), avoiding interleaving overhead. Because it uses integer `vwmul.vv`/`vwmacc.vv` by design (like `NEON`/`AVX2` LM-head twins), it is verified by differential self-test (`L14427`, returning `-28` on mismatch) and intentionally excluded from the `19/19` `0-MUL` allowlist.

**Expanded `19/17/19/19` Default-DENY `0-MUL` Audit:** All `19` Linux `riscv64` `0-MUL` kernels (`15` Mosaic + `4` `ARKTPN01`) pass default-DENY positive-allowlist verification inside `arkond-linux-riscv64` alongside `19/19` Win11 ARM64, `17/17` Linux `x86_64`, and `19/19` Linux `aarch64` (`zero_mul_allowlist_all_4_platforms.all_passed = true`).

---

## 2. Targeted Multi-Threaded `RVWMO` Concurrency Regression Gate (`arkond_cmd.rs` `L5698–5783`)

To provide targeted regression coverage against weak memory-ordering bugs under `RVWMO` (RISC-V Weak Memory Order) and `ARMv8` without adding external crates:
1. **`SlotPool<u64>` 4-Thread ABA / Recycle Storm (`L5701–5741`):** Capacity `64`, `4` scoped threads targeting `500` iterations each of `insert(magic)` → `try_acquire_read` (`*rg == magic`) → `detach` → `finish_detached_recycle` → stale-handle rejection (`try_acquire_read.is_none()`), verifying `err_flag == 0`, `live_count() == 0`, and `total_ops > 0` with `SeqCst` error latches (note: the asserted predicate verifies non-zero completion without recording exact executed iteration counts in JSON).
2. **`Conflict-DAG` Multi-Thread Parity Storm (`L5743–5782`):** `128` slots, `256` deterministic 3-slot `ArkuhxSlotTaskC` tasks (`seed = 0x2027_0101_1032_CAFE`), asserting exact `Vec<i32>` bit-equality `1T == 2T == 4T == 8T` across **`4` consecutive epochs**.

All **`6/6` executions** in `r1032` (`Win11 ARM64`, `Linux x86_64 AVX2`, `Linux aarch64 NEON`, `Linux riscv64gc v=false`, `RVV 1.0 VLEN=128`, `RVV 1.0 VLEN=256`) pass with `rvwmo_stress_ok = true`.

---

## 3. Staged `v1.0.32` 4-Platform Binary Matrix & Green Physical `TH1520` `RISE` CI (`v1.0.31`)

| Staged Release Binary (`v1.0.32`) | Bytes (`MiB`) | Δ vs `v1.0.31` | Full `SHA-256` | `0-FP` Audit (`lines`/`ins`) | `0-MUL` |
| :--- | ---: | ---: | :--- | :---: | :---: |
| `arkond-linux-x86_64` | 3,051,032 (`2.91`) | +6,120 B (+0.20%) | `00e94af3295c1fddf95750660b6803d4772e16dac71c67421f4fb5c6c34ffc50` | `0` FP (`643,946`, `7,050` mv) | `17/17` |
| `arkond-linux-aarch64` | 2,036,608 (`1.94`) | +0 B (new SHA) | `4e02100df4a3142ea3d53ec500167e7c119d9b2548592655a29f0349741fd3b9` | `0` FP (`413,623`, `735` mv) | `19/19` |
| **`arkond-linux-riscv64`** | **1,541,128** (**`1.47`**) | **+12,288 B (+0.80%)** | `97619416d11ef748098c1358fb23ebff28875b37f756a294e9376c5397fd209c` | **`0` FP (`402,004`, `0` mv)** | **`19/19`** |
| `arkond-windows-arm64.exe` | 1,583,616 (`1.51`) | +6,144 B (+0.39%) | `5841fa9507117e39013ba704fc16cf8e1d9d9c9df5b216b0f297fc7e5a63dfd7` | `0` FP (`95,458` `.obj`) | `19/19` |

**`qemu-riscv64 8.2.2` Runtime Dispatch (`r1032`, binary `SIGILL`-free; unguarded probe `rc = 132`):** On `rv64,v=false`, an unguarded vector probe traps with `SIGILL` (`rc = 132`), while `arkond-linux-riscv64` reports `status = "ok"` with **both** `simd_backend` and `arktpn01_simd_backend` = `riscv64gc_scalar_0mul` (`self_test_all` `48.76 s`). On `vlen=128` and `vlen=256` (`vext_spec=v1.0`), both switch in-place to `riscv64_rvv_0mul` (`102.33 s` and `105.22 s` under QEMU interpreter; not predictive of physical silicon throughput).

**Physical `Scaleway EM-RV1` (`T-Head TH1520` board class) `RISE` CI Evolution (`r_rise_run1` → `r_rise_run2`):**

| Step / Metric | Run `#53136609966` (`v1.0.30`, `12/12` baseline) | **Run `#53184755812` (`v1.0.31`, `053f31ba98fa`, `16/16` gate)** |
| :--- | :---: | :---: |
| **Workflow Wall / Job Wall** | `failure` *(no workflow/job start–end timestamps in `r_rise_run1`)* | **`success` (`11/11` steps; `688 s` = `11.47 min` workflow / `663 s` = `11.05 min` job; steps `654 s` + `9 s` overhead)** |
| **Runner Name & Kernel Vector State** | `riscv-runner-ci-6mo22jk8q` (`rv64imafdcsu`, `vector_disabled_in_kernel=true`) | `riscv-runner-ci-yo4bxjger` *(Step 3 `success`; kernel flags not in `r_rise_run2` JSON)* |
| **Step 4 (`apt` C11 + NumPy)** | *not listed in `r_rise_run1`* | `success` (`74 s`) |
| **Step 6 (C11 + Rust `--release`)** | `success` (`535 s`, `11/11` C11 attested in `r_rise_run1`) | `success` (`530 s` = `8.83 min`) |
| **Step 7 (`0-FP` + `0-MUL` gate)** | `failure` (`--objdump` CLI flag mismatch; `v1.0.30` baseline `12/12`) | **`success` (`12 s`, direct `\x7fELF`, `16/16` `0-MUL`)** |
| **Step 8 (`15/15` parity + `OMRI v1.3.2`)** | *not recorded in `r_rise_run1`* | **`success` (`19 s`, `conclusion = "success"`)** |
| **Step 9 (Artifact upload)** | *not recorded in `r_rise_run1`* | **`success` (`5 s`, `923,191 B` / `901.55 KiB`)** |

---

## 4. Complete `15/15` `0`-Bit Cross-ISA Digest Ledger (`6/6` Runs, `r1032 == r1031 == r1030 == r1029`) & `OMRI v1.3.2`

| Verification Digest Key | Full `SHA-256` / `FNV-1a64` Digest (`r1032 == r1031 == r1030 == r1029`) | Exact Runs |
| :--- | :--- | :---: |
| `token_chunk_arkql_probe_sha256` | `c012ffd497f64f7b4edda2e5dcc5239034022f089a143f84957f8c6d057b17bd` | `6/6` (`== r1031..r1029`) |
| `token_chunk_trace_sha256` | `f61fa472e05b1e267ae74ef90ecdbb37568b5725026814e37fdb7a9dcd063f2a` | `6/6` (`== r1031..r1029`) |
| `arktpn01_sha256` | `e27d60a586128471645e810be1a50d85916c6f32ec42c23ce9e113634b756214` | `6/6` (`== r1031..r1029`) |
| `unhobblex_dag_sha256` | `0c113a3212041d9ba3d8ba2d9beb6a734f9119cc366767d241c61c449007cccf` | `6/6` (`== r1031..r1029`) |
| `int4_4plane_eq_nibble_sha256` | `6d53cc8659782f03eebcb4e6757e3278cc7f6ee3c090c9239e0433f68bbd4dcb` | `6/6` (`== r1031..r1029`) |
| `jacobi_svd_q18_sha256` | `de87b2e0254486bad4d56ef1b4ef0dd5fa02881777a6fb70ab250a3b73be68c5` | `6/6` (`== r1031..r1029`) |
| `diloco_kw_sha256` | `b572c47697798ded1fcbc75da87a07778d7034cd81a03d9e409110b66abf8d3f` | `6/6` (`== r1031..r1029`) |
| `power_gemm_0mul_sha256` | `e892b96482ebfe50fa793a22cb01f9f5cccbaa8aa3694392410656421bd922bc` | `6/6` (`== r1031..r1029`) |
| `mosaic_2x2_state_fnv64` | `483b635076d0525b` | `6/6` (`== r1031..r1029`) |
| `mosaic_2x2_logits_fnv64` | `c8443eb1df0c74fe` | `6/6` (`== r1031..r1029`) |
| `mosaic_2x2_unit_sleep_fnv64` | `e5f55ded5275be7c` | `6/6` (`== r1031..r1029`) |
| `bench_plain_arktpn01_out_sha256` | `67d8139db0a9fa909ec19c801ceb2c0f874a3aba09899d3b34d153cdf7676bc9` | `6/6` (`== r1031..r1029`) |
| `bench_unhobblex_dag_dag_sha256` | `e3c1122f11565f28a3ddb48e81eba0b31bbc6ef1398e01cf9d6aec94ecf5775a` | `6/6` (`== r1031..r1029`) |
| `bench_unhobblex_gather_gather_sha256` | `38ba65f14b99a2785a524b1a84f3c0cd1622b0c76e973a6bc988cc375e7f99e2` | `6/6` (`== r1031..r1029`) |
| `arkql_selftest_roundtrip_sha256` | `6e36f9a64961c70c5c7125475d1e100196df385108ede86233d3c7baa559dd80` | `6/6` (`== r1031..r1029`) |

**Micro-Benchmarks & `OMRI v1.3.2` (`r1032`):**
- **Linux `x86_64 AVX2`:** `ARKTPN01` (`1024×4096`, `3.95×` compression, `0` diff bits): scalar `1330 µs` vs `M=1` `329 µs` (`4.04×`), `M=8` `154 µs/tok` (`8.64×`); `Conflict-DAG` (`2,724` POSIX `pthread` edges) `1T` `3248 µs` → `4T` `2351 µs` (`1.38×`, `99.66%` reach pruned, `0` bad skips); `Power-GEMM` `1T scalar` `15215 µs` → `8T zero-skip` `2769 µs`.
- **Win11 `ARM64 NEON` (`19/19` `0-MUL`, `c11_fp_count = 0`):** `Power-GEMM` `1T scalar` `11918 µs` → `8T zero-skip` `884 µs`; `bench_plain` `ARKTPN01` runs `portable_c11_scalar` (`M=1`: `2120 µs`, `M=8`: `3349 µs/tok`, `0` diff bits); `_WIN32` `bench_unhobblex` runs `arkuhx_dag_serial_ref_q18` directly (`hal_unhobblex_dag_q14_18.c` `L348–353`, `dag_edges = 0`, identical `dag_sha256`).
- **`OMRI v1.3.2` (`320`-Probe Bank Audit):** `master_seed = 20261216`, `layer_calib = 96`, `layer_eval = 224`, `0` measured prompt intersections (`60` shared template families); `AUROC = 1.0`, `brier = 0.055362`, `ece_4bin = 0.21375`, exact-test `wilcoxon_p = 0.007812` (as recorded), and `determinism_sha256 = a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38` (`Win11 ARM64 == Linux x86_64` attested in `r1032`). On physical `TH1520` (`v1.0.31` Run `#53184755812`), Step 8 attests `conclusion = "success"` (`19 s`); the raw silicon Step 8 digest log is outside `r_rise_run2` JSON.

---

## 5. Honest Boundaries & Negative Results (`NR-28 #1..#4`)

| ID | Honest Boundary / Negative Result | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-28 #1`** | **Green Run `#53184755812` tested `v1.0.31` (`16/16`); `v1.0.32` (`19/19` + `RVWMO`) ran under `QEMU 8.2.2` pre-freeze, and `r1032` retains prior `run1` ID** | Physical `TH1520` Run `#53184755812` (`11/11` `success`, `688 s` workflow / `663 s` job) executed `v1.0.31` commit `053f31ba98fa` (`rv64imafdcsu` / `vector_disabled_in_kernel=true` recorded on `r_rise_run1`, inferred for Run 2). Note that `r1032.manifest.rise_physical_silicon_onboarding.physical_compile_verified_run_id` still records prior failed run `53136609966`; separate immutable `r_rise_run2` attests green `#53184755812`. `v1.0.32`'s `3` new `RVV 1.0` `0-MUL` kernels and `RVWMO` gate ran under `qemu-riscv64 8.2.2` in `r1032`; updated `19`-kernel `riscv64.yml` executes on physical `TH1520` upon `v1.0.32` push. `arkm_dot32_i4pack_x16_rvv10` uses integer `vwmul.vv`/`vwmacc.vv` by design (outside `0-MUL` allowlist). Physical ratified `RVV 1.0` silicon (`SpacemiT K1`) awaits external grant. |
| **`NR-28 #2`** | **No static `musl` ELF built yet in `v1.0.32`** | `rustup_target_added = true` for `riscv64gc-unknown-linux-musl`, but `cross_cc_available = false` and `built_static_elf = false` inside `r1032` (`musl` static build deferred to a follow-up release). |
| **`NR-28 #3`** | **`Win11 ARM64` `ARKTPN01` remains `portable_c11_scalar` in `v1.0.32`** | `M=1`: `2120 µs` (`0.58×`), `M=8`: `3349 µs/tok` (`0.37×`), `0` diff bits; MSVC `<arm64_neon.h>` `ARKTPN01` acceleration is deferred to a follow-up release. |
| **`NR-28 #4`** | **Build/CI scope outside `r1032` JSON** | Windows PE links static `libucrt.lib` (`+crt-static`) outside `11/11` `0-FP` C11 `.obj` units; mirror org `a-rk-0n/arkon` skips `riscv64.yml` (`RISE` App `200155076` installed on `a-rk-on`); `linux_aarch64` ran on Colab cross-audit container; Win11 `bench_unhobblex` records `dag_edges = 0` (`_WIN32` serial ref path `hal_unhobblex_dag_q14_18.c` `L348–353`). |

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `reports/r1032` (`arkond_v1_0_32_4plat_riscv64_report.json`) | `b4c505f17f0f7e964a9f9ed775782bf734c32fc801912ccaf436569ede0c9bcf` |
| `reports/r_rise_run2` (`arkon_v1_0_31_rise_th1520_ci_run2_green_telemetry.json`) | `6bd9fd4e7241af4f7f2598536b36f4aa639e8e4d8747302625792c3109fd0187` |
| `reports/r_rise_run1` (`arkon_v1_0_30_rise_th1520_ci_run1_telemetry.json`) | `d24cee546b8530669646a6a21c5d1f75f8ed37c4bd57f06ce6aeabd136fb2424` |
| `reports/r1031` (`arkond_v1_0_31_4plat_riscv64_report.json`) | `659dc35c303f784fd68a6ef15ee48f880483af6a7cea274c5da7db178aa467ca` |
| `reports/r1030` (`arkond_v1_0_30_4plat_riscv64_report.json`) | `c0f3faecf2f3b357859dbc71544a490aeb179e641ddc6e79706be81619873e88` |
| `reports/r1029` (`arkond_v1_0_29_3plat_release_report.json`) | `04f9e9cc2827d1ebba233fa6f1886bfb11ca99212328877f1eb1af8eb00f2af8` |
| `RELEASE_MANIFEST.json` (`v1.0.32`) | `a6ceab8e47f1e23e5230276a47904f621da6663cbb3b35d3f381ae3b365c66ee` |
| `sources/cargo_toml` (`Cargo.toml`) | `dc3b9829c566ba67860efd87da445ab1f1501ea7d993e301edbde11e04f90b88` |
| `sources/build_rs` (`build.rs`) | `aa9afb5e0444b2f06739fee0959488e95e26ad87ba0d0a1262963646c41efde4` |
| `sources/mosaic_q18_c` (`arkond_mosaic_q18.c`) | `acf7e5312f9932da51c3616365bb00016863ae317df9ee5dca43859aef085c1f` |
| `sources/hal_tpn_c` (`hal_openset_panel_q14_18.c`) | `9f4fe2683c69f1886fe5d147d070d4e061da371287f1cf730587afbd68065a0e` |
| `sources/hal_uhx_c` (`hal_unhobblex_dag_q14_18.c`) | `4405f221b7e2e553ea97fe4de4f02355ab3e7b2901685753b64f207a4a290809` |
| `sources/arkond_cmd_rs` (`arkond_cmd.rs`) | `823edcb0d5bc1eb4fc4b01c666eb2048ff7fd6a8f059f2e31e68605e486b9cba` |
| `sources/zero_float_gate_py` (`arkond_zero_float_gate.py`) | `af31ee45245bc5cd017f3677d1cd02a3a8a6b46c747d5816c1a63a2201abc6e0` |
| `sources/riscv64_yml` (`riscv64.yml`) | `62e60f704c8b8fec933e9414cf3852524a01402fc4b63557498b24c563fc8e4c` |

**Cost & Operational Disclosure (author-self-reported):** `$350` self-reported cumulative subscription spend (`AI Pro` / `AI Ultra`; author-reported Google account revocation `2026-12-18`, externally unverified); `$0` dedicated servers, paid hosting, ads, or external investment (`RISE RISC-V Runners` is free for open-source projects); `0 B` model weights on local `C:` (`17.568 GiB` free in `r1032`). Ephemeral cloud build VMs deleted (`ephemeral_colab_cpu_vm_deleted = true`).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)` Presentation Layer)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r32_linux_x86_mib` | `3051032 / 1048576` | `2.909691` | `2.91` |
| `r32_linux_arm_mib` | `2036608 / 1048576` | `1.942261` | `1.94` |
| `r32_linux_rv64_mib` | `1541128 / 1048576` | `1.469734` | `1.47` |
| `r32_win_arm64_mib` | `1583616 / 1048576` | `1.510254` | `1.51` |
| `r32_linux_rv64_kib` | `1541128 / 1024` | `1505.007813` | `1505.01` |
| `r32_delta_x86_vs_v1031_bytes` | `3051032 - 3044912` | `6120.000000` | `6120` |
| `r32_delta_x86_vs_v1031_pct` | `100 * (3051032 - 3044912) / 3044912` | `0.200991` | `0.20` |
| `r32_delta_arm_vs_v1031_bytes` | `2036608 - 2036608` | `0.000000` | `0` |
| `r32_delta_rv64_vs_v1031_bytes` | `1541128 - 1528840` | `12288.000000` | `12288` |
| `r32_delta_rv64_vs_v1031_pct` | `100 * (1541128 - 1528840) / 1528840` | `0.803747` | `0.80` |
| `r32_delta_win_vs_v1031_bytes` | `1583616 - 1577472` | `6144.000000` | `6144` |
| `r32_delta_win_vs_v1031_pct` | `100 * (1583616 - 1577472) / 1577472` | `0.389484` | `0.39` |
| `r32_rv64_vs_x86_size_ratio_x` | `3051032 / 1541128` | `1.979740` | `1.98` |
| `r32_rv64_vs_arm_size_ratio_x` | `2036608 / 1541128` | `1.321505` | `1.32` |
| `r32_total_elf_ins_3_linux` | `643946 + 413623 + 402004` | `1459573.000000` | `1459573` |
| `r32_elf_ins_delta_vs_v1031` | `1459573 - 1453246` | `6327.000000` | `6327` |
| `r32_rv64_elf_ins_delta_vs_v1031` | `402004 - 398253` | `3751.000000` | `3751` |
| `r32_rv64_self_test_all_gc_s` | `48757.216 / 1000` | `48.757216` | `48.76` |
| `r32_rv64_self_test_all_v128_s` | `102328.899 / 1000` | `102.328899` | `102.33` |
| `r32_rv64_self_test_all_v256_s` | `105219.388 / 1000` | `105.219388` | `105.22` |
| `r32_rise_run2_wall_min` | `688 / 60` | `11.466667` | `11.47` |
| `r32_rise_run2_job_min` | `663 / 60` | `11.050000` | `11.05` |
| `r32_rise_run2_step6_min` | `530 / 60` | `8.833333` | `8.83` |
| `r32_rise_run2_artifact_kib` | `923191 / 1024` | `901.553711` | `901.55` |
| `r32_x86_arktpn01_m1_speedup_x` | `1330 / 329` | `4.042553` | `4.04` |
| `r32_x86_arktpn01_m8_speedup_x` | `1330 / 154` | `8.636364` | `8.64` |
| `r32_x86_dag_4t_speedup_x` | `3248 / 2351` | `1.381540` | `1.38` |
