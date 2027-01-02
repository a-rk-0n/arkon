# Statically Linked `riscv64gc-unknown-linux-musl` ELF (`0 DT_NEEDED` Libs), Win11 ARM64 MSVC `<arm64_neon.h>` `ARKTPN01` (`3.21×` `M=8`, Closing `NR-27 #3`), and First Live Bare-Metal `Scaleway EM-RV1` (`TH1520` `4× C910`) `glibc` vs `musl` Benchmarks in `arkond v1.0.33`

**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`)  
**Series:** Arkon Engineering Technical Note / Preprint `#29` (`Arkon v1.0.33`, `Apache-2.0`, `2027-01-02`)  
**Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`  
**Prior Releases:** Software Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857) · `v1.0.32` [`10.5281/zenodo.25894414`](https://doi.org/10.5281/zenodo.25894414) · Note `#28` [`10.5281/zenodo.25894098`](https://doi.org/10.5281/zenodo.25894098) · `v1.0.31` [`10.5281/zenodo.25875894`](https://doi.org/10.5281/zenodo.25875894) · Note `#27` [`10.5281/zenodo.25875165`](https://doi.org/10.5281/zenodo.25875165) · `v1.0.30` [`10.5281/zenodo.25852845`](https://doi.org/10.5281/zenodo.25852845)  
**Status:** Prospective self-deposited CERN Zenodo engineering technical note *(multi-vendor 9-model LLM Consilium audited; **not peer-reviewed by an academic journal or conference**)*.

---

## Abstract

Following `Arkon v1.0.32` (Note `#28`, DOI [`10.5281/zenodo.25894098`](https://doi.org/10.5281/zenodo.25894098); Software DOI [`10.5281/zenodo.25894414`](https://doi.org/10.5281/zenodo.25894414)), **`Arkon v1.0.33`** ships **5 staged release binaries** across **3 ISAs / 5 target environments** and closes both `NR-27 #3` (`Win11 ARM64` `ARKTPN01`) and `NR-28 #2` (static `musl` RISC-V 64 ELF) while delivering the project's **first live bare-metal `Scaleway EM-RV1` (`T-Head TH1520` `4× Xuantie C910 @ 1.848 GHz`) `glibc` vs static `musl` benchmark** via direct `RISE MCP` SSH:

1. **Statically Linked `arkond-linux-riscv64-musl` (`0 DT_NEEDED` Libs, `1.52 MiB`, `+53,048 B` / `+3.44%` vs `glibc`):** Cross-compiled with `Bootlin` `riscv64-buildroot-linux-musl-gcc 15.3.0` after fixing `TARGET`-aware `CC_<triple>`/`AR_<triple>` selection in `build.rs` and zero-initializing C11 structs in `hal_q14_18.c` (`= {0}`). Produces `needed_shared_libs = 0`, runs under `qemu-riscv64` with **no `-L` sysroot**, passes `19/19` default-DENY `0-MUL` checks, and achieves **`0` FP instructions in all `11/11` user C11 `.o` modules** *(not full-binary FP-free: statically linked `libc.a` CRT adds **`126` FP mnemonics**: `fld=50`, `fsd=39`, `fmv=23`, `fmul=8`, `fcvt=5`, `fsw=1` — `NR-29 #1`)*.
2. **Closing `NR-27 #3` — Win11 ARM64 MSVC `<arm64_neon.h>` `ARKTPN01` (`arm64_neon_v8`):** Adding MSVC ARM64 NEON intrinsics (`hal_openset_panel_q14_18.c`) upgrades `arkond-windows-arm64.exe` (`1,584,128 B`, `1.51 MiB`, `+512 B`, `95,656` audited C11 `.obj` instructions, `Δ+198`, `0` FP in `11/11` audited C11 `.obj`, `19/19` `0-MUL`) from `v1.0.32`'s `portable_c11_scalar` backend (same `ARKTPN01` kernel definition) to `arm64_neon_v8`. On `1024×4096` (`3.95×` compression, `0` diff bits), batched `M=8` drops from **`3349 µs/tok` (`v1.0.32` scalar) → `1043 µs/tok` (`3.21×` faster vs `v1.0.32` scalar; `4.64×` combined batching+NEON vs `r1033` `M=1` `4843 µs` scalar ref)**; `M=1` moves `2120 → 2181 µs` (`+2.88%` / `0.97×` vs `v1.0.32`). *Single-observation baseline disclosure: `r1032` `scalar_m1_us=1229` vs `r1033` `4843` (`3.94×` drift across releases).*
3. **First Live Bare-Metal `Scaleway EM-RV1` (`TH1520` `4× C910 @ 1.848 GHz`, `Linux 5.10.113-scw1`, `rv64imafdcsu`) `glibc` vs Static `musl` Benchmark (`r_th1520_bm`, single-observation telemetry):** Both staged `v1.0.33` binaries executed natively on ephemeral bare-metal board `riscv-runner-mcp-jz1fmr15e` (released after run): `glibc` / static `musl` achieve `self_test` **`10.12 / 9.155 ms`**, `self_test_all` **`15.56 / 14.87 s`**, `ARKPWR02 mmap` (`1,060,416 B`) `1T` cold boot **`1.362 / 1.317 ms`**, `Conflict-DAG` (`2,724` `pthread` edges) **`1T→4T` `3521→1880 µs` (`1.87×`)** vs **`3473→2001 µs` (`1.74×`)**, and `ARKTPN01 M=8` **`4300 vs 3773 µs/tok`** (`1.14×`), with `rvwmo_stress_ok = true` and harness-asserted `15/15` `0`-bit parity (`3` direct ledger SHA-256 outputs + `mmap` `state_fnv64` archived in `r_th1520_bm`).
4. **Full-ELF `0-FP` (`3/3` Dynamic Linux ELFs + `11/11` User C11 under `musl` & MSVC), `17/19/19/19/19` `0-MUL` & `15/15` `0`-Bit Parity:** All `3` dynamic Linux ELFs report `fp_count = 0` (`1,459,749` lines; `1,890,206` including static `musl`), `0` gate-classified data-move idioms on both `riscv64` binaries, **`17/19/19/19/19` `0-MUL`** (in Table 1 binary order: `x86_64=17`, `aarch64=19`, `rv64 glibc=19`, `rv64 musl=19`, `Win11 ARM64=19`), `15/15` digests identical across all **`7` `r1033` runs + `r1032..r1029`** (and physical `TH1520`: `3` directly serialized SHA-256s + harness `15/15` assertion), and `OMRI v1.3.2` exact deterministic check (`AUROC=1.0`, `sha256=a88173566cfc640b...`).

---

## 1. Staged 5-Binary Release Matrix (`Arkon v1.0.33`, `0` External Crates)

| Staged Binary (`v1.0.33`) | Bytes (`MiB`) | Full `SHA-256` | `0-FP` Gate (`lines`/`ins`) | `0-MUL` | Notes |
| :--- | ---: | :--- | :---: | :---: | :--- |
| `arkond-linux-x86_64` | 3,051,256 (`2.91`) | `a42264e6ee68921ad8e481c9042c1bd0c2196af54fd6993d52e3e27995d51e9d` | `0` FP (`643,966`, `7,050` mv) | `17/17` | `+224 B` vs `v1.0.32` |
| `arkond-linux-aarch64` | 2,036,608 (`1.94`) | `66a3275635cde60d37bf633791afa8db4355842c8abe10765c1af0afef3c3bfb` | `0` FP (`413,711`, `735` mv) | `19/19` | `arm64_neon_v8` + `0-MUL` |
| `arkond-linux-riscv64` (`glibc`) | 1,541,128 (`1.47`) | `ac23ecaa48af8ab6f6b464921e2c0e6e1127cec5d82df3ef3e32adb59694c460` | `0` FP (`402,072`, `0` mv) | `19/19` | `RV64GC` + runtime `RVV 1.0` |
| **`arkond-linux-riscv64-musl`** | **1,594,176 (`1.52`)** | `18fca5193cb780afe98a888178c6f0d0603baf76f85aa427b9dd8c8dcedc992a` | **`0` FP in `11/11` user C11 `.o`** *(126 static `libc.a` CRT FP — `NR-29 #1`)* | **`19/19`** | **`0 DT_NEEDED`, no `-L` sysroot** |
| **`arkond-windows-arm64.exe`** | **1,584,128 (`1.51`)** | `4acc76d411e5ccc11bd08147732a3abab9f7fca213387d9f646b669dccfbc5c0` | **`0` FP in `11/11` C11 `.obj` (`95,656`)** | **`19/19`** | **`arm64_neon_v8` (`NR-27 #3` closed)** |

**Statically Linked `musl` Build & Link Fixes (`build.rs`, `hal_q14_18.c`):** `build.rs` now resolves `TARGET`-specific `CC_<triple>`/`AR_<triple>` and `riscv64-buildroot-linux-musl-gcc` (`Bootlin 2026.08-1`, `GCC 15.3.0`) under `-Wall -Wextra -Werror`. In `hal_q14_18.c`, explicit zero-initialization (`= {0}`) clears `-Wmaybe-uninitialized` warnings exposed by `GCC 15.3.0`. Static `libc.a` links `126` CRT FP mnemonics (`fld=50`, `fsd=39`, `fmv=23`, `fmul=8`, `fcvt=5`, `fsw=1`), e.g. `fsd ft0,256(a0)` register save/restore frames — zero originate from our `11/11` user C11 modules (`c11_11_modules_fp_count = 0`; the linked binary as a whole is not FP-free).

**Win11 ARM64 MSVC `<arm64_neon.h>` `ARKTPN01` (`NR-27 #3` Closed):** `arkond-windows-arm64.exe` switches `bench_plain.simd_backend` from `v1.0.32`'s `portable_c11_scalar` baseline (same `ARKTPN01` kernel definition) to `arm64_neon_v8`: `M=1` moves from `2120 µs` (`v1.0.32`) to `2181 µs` (`+2.88%` / `0.97×` vs `v1.0.32`; `2.22×` vs `r1033` `4843 µs` scalar ref), while **`M=8` drops `3349 → 1043 µs/tok` (`3.21×` vs `v1.0.32` scalar; `4.64×` combined batching+NEON vs `r1033` `4843 µs` scalar ref, `0` differing bits)**. *Caveat:* `r1032` recorded `scalar_m1_us = 1229 µs` versus `4843 µs` in `r1033` (`3.94×` drift across single-observation runs); use the `M=8` cross-release ratio (`3.21×`) as the primary backend comparison.

---

## 2. First Live Bare-Metal `Scaleway EM-RV1` (`TH1520` `4× C910`) `glibc` vs Static `musl` Benchmark

Single-observation telemetry (no multi-repetition dispersion, warm-up sweep, or explicit core pinning) executed natively via `RISE MCP` SSH on ephemeral board `riscv-runner-mcp-jz1fmr15e` (`Linux-5.10.113-scw1-riscv64-with-glibc2.39`, `4× Xuantie C910 @ 1.848 GHz`, `rv64imafdcsu`, `64 KiB` I/D L1, `1 MiB` L2, `64 B` cacheline, `sv39`; released after telemetry capture; `vector_disabled_in_kernel=true` on the `EM-RV1 TH1520` board class per prior `r_rise_run1` telemetry — not separately serialized in `r_th1520_bm` — and both binaries ran `riscv64gc_scalar_0mul`):

| Bare-Metal `TH1520` Metric (`r_th1520_bm`) | `arkond-linux-riscv64` (`glibc`) | `arkond-linux-riscv64-musl` (static) | Notes |
| :--- | ---: | ---: | :--- |
| `self_test` wall (`ms`) | `10.12` | **`9.155`** | Consistent with reduced dynamic loader work *(hypothesis)* |
| `self_test_all` wall (`ms` / `s`) | `15563.098` (`15.56 s`) | **`14872.181` (`14.87 s`)** | `rvwmo_stress_ok = true`, harness `15/15` assert |
| `Power-GEMM` `1T scalar → 8T zero-skip` (`µs`) | `13041` → **`10205`** | `12897` → `15637` | `musl` `8T` `+21.25%` slower (algo+threads changed; `NR-29 #2`) |
| `ARKTPN01` `scalar / M=1 / M=8` (`µs(/tok)`) | `3781` / `5215` / `4300` | `3838` / **`4776`** / **`3773`** | `musl` `M=8` `1.14×` faster (`0` diff bits) |
| `Conflict-DAG` `1T / 2T / 4T / 8T` (`µs`, `2,724` edges) | `3521` / `2553` / **`1880` (`1.87×`)** / `2297` | `3473` / `2778` / **`2001` (`1.74×`)** / `2380` | Fastest observed at **`4T` = `4` physical C910 cores** |
| `ARKPWR02 mmap` (`1,060,416 B`) cold boot `1T/2T/4T` (`ms`) | **`1.362`** / `2.021` / `1.632` | **`1.317`** / `1.583` / `9.453` | `state_fnv64=f63b563481e53ae8`; `musl` `4T` `9.453 ms` outlier (`NR-29 #2`) |
| `ARKPWR02 mmap` decode `elapsed_ms` `1T/2T/4T` (`ms`) | `133.386` / **`123.868`** / `143.613` | `125.315` / **`100.125`** / `150.805` | `2T` lowest on mini driver (pool barrier overhead *plausible hypothesis*) |

---

## 3. Complete `15/15` `0`-Bit Cross-ISA Digest Ledger (`7/7` `r1033` + `TH1520` `3` Direct + Harness Assert + `r1032..r1029`) & `OMRI v1.3.2`

| Verification Digest Key | Full `SHA-256` / `FNV-1a64` Digest | Verified Matrix |
| :--- | :--- | :---: |
| `token_chunk_arkql_probe_sha256` | `c012ffd497f64f7b4edda2e5dcc5239034022f089a143f84957f8c6d057b17bd` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `token_chunk_trace_sha256` | `f61fa472e05b1e267ae74ef90ecdbb37568b5725026814e37fdb7a9dcd063f2a` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `arktpn01_sha256` | `e27d60a586128471645e810be1a50d85916c6f32ec42c23ce9e113634b756214` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `unhobblex_dag_sha256` | `0c113a3212041d9ba3d8ba2d9beb6a734f9119cc366767d241c61c449007cccf` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `int4_4plane_eq_nibble_sha256` | `6d53cc8659782f03eebcb4e6757e3278cc7f6ee3c090c9239e0433f68bbd4dcb` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `jacobi_svd_q18_sha256` | `de87b2e0254486bad4d56ef1b4ef0dd5fa02881777a6fb70ab250a3b73be68c5` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `diloco_kw_sha256` | `b572c47697798ded1fcbc75da87a07778d7034cd81a03d9e409110b66abf8d3f` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `power_gemm_0mul_sha256` | `e892b96482ebfe50fa793a22cb01f9f5cccbaa8aa3694392410656421bd922bc` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `mosaic_2x2_state_fnv64` | `483b635076d0525b` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `mosaic_2x2_logits_fnv64` | `c8443eb1df0c74fe` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `mosaic_2x2_unit_sleep_fnv64` | `e5f55ded5275be7c` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |
| `bench_plain_arktpn01_out_sha256` | `67d8139db0a9fa909ec19c801ceb2c0f874a3aba09899d3b34d153cdf7676bc9` | `7/7` `r1033` + `TH1520 direct 2/2` (`== r1032..r1029`) |
| `bench_unhobblex_dag_dag_sha256` | `e3c1122f11565f28a3ddb48e81eba0b31bbc6ef1398e01cf9d6aec94ecf5775a` | `7/7` `r1033` + `TH1520 direct 2/2` (`== r1032..r1029`) |
| `bench_unhobblex_gather_gather_sha256` | `38ba65f14b99a2785a524b1a84f3c0cd1622b0c76e973a6bc988cc375e7f99e2` | `7/7` `r1033` + `TH1520 direct 2/2` (`== r1032..r1029`) |
| `arkql_selftest_roundtrip_sha256` | `6e36f9a64961c70c5c7125475d1e100196df385108ede86233d3c7baa559dd80` | `7/7` `r1033` + `TH1520 harness assert` (`== r1032..r1029`) |

*Physical parity note:* `r_th1520_bm` asserts `parity_15_of_15_zero_bit_exact = true` inside the benchmark harness (`scripts/305_bench_th1520_rise_mcp_v1033.py`) and directly persists `3` of the `15` ledger SHA-256 outputs per binary (`bench_plain_arktpn01_out_sha256`, `bench_unhobblex_dag_dag_sha256`, `bench_unhobblex_gather_gather_sha256`) plus `mmap` `state_fnv64=f63b563481e53ae8`. Full `digests_15` archival for physical runs is planned for `v1.0.34`.

**`OMRI v1.3.2` (`320` probes, exact deterministic check):** `master_seed=20261216`, `96` calib / `224` eval, `0` prompt intersections (`60` shared template families), exact-metric `AUROC=1.0`, `brier=0.055362`, `ece_4bin=0.21375`, exact-test `wilcoxon_p=0.007812` (as recorded), and `determinism_sha256=a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38` (`Win11 ARM64 == Linux x86_64`).

---

## 4. Honest Boundaries & Negative Results (`NR-29 #1..#3`)

| ID | Honest Boundary / Negative Result | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-29 #1`** | **Statically linked `musl` ELF includes `126` CRT `libc.a` FP mnemonics** | All **`11/11` user C11 `.o` modules** compiled under `GCC 15.3.0` contain **`0` FP instructions** (`c11_11_modules_fp_count = 0`), and all `3/3` dynamic Linux ELFs have `fp_count = 0`. However, full-ELF disassembly of `arkond-linux-riscv64-musl` (`430,457` lines) records `126` FP mnemonics from statically linked `libc.a` (`fld=50`, `fsd=39`, `fmv=23`, `fmul=8`, `fcvt=5`, `fsw=1`, e.g. `fsd ft0,256(a0)` context-save frames); the static ELF as a whole is **not** FP-free. *Erratum:* frozen `r1033.manifest.milestone` retains the legacy label `"Static Zero-Libc"` (kept immutable to preserve its SHA-256; read as `"Statically Linked musl ELF, 0 DT_NEEDED"`). |
| **`NR-29 #2`** | **Bare-metal `TH1520` scalar-only, single-observation telemetry, `musl` `8T` `+21.25%` slowdown & `9.453 ms` `4T` boot outlier** | Physical `Scaleway EM-RV1 TH1520` runs `rv64imafdcsu` without ratified `RVV 1.0`, so `19`-kernel `RVV 1.0` vector fast paths (`vlen=128/256`) remain QEMU-tested pending `SpacemiT K1` / `K3` grant (`docs/tracks/08_RISCV_Silicon_Onboarding_and_Applications.md`). Single-observation `Power-GEMM` `8T zero-skip` vs `1T scalar` (both algorithm and thread count changed) slowed `12,897→15,637 µs` (`+21.25%`) under static `musl` (while `glibc` reached `10,205 µs`), `pthread` contention is a plausible hypothesis pending profiling. `musl` `mmap` `4T` `cold_boot_ms = 9.453 ms` is a `5.79×–7.18×` outlier (`5.79×` vs `glibc` `4T` `1.632 ms`, `5.97×` vs `musl` `2T` `1.583 ms`, `7.18×` vs `musl` `1T` `1.317 ms`), reported unmodified. `ARKTPN01` scalar `M=1` was `0.73×–0.80×` vs `scalar_m1_us` (`musl` `M=8`: `1.02×`). |
| **`NR-29 #3`** | **External / Build Scope, Parity Archival & Unverified Spend** | Windows PE links static `libucrt.lib` (`+crt-static`) outside `11/11` `0-FP` C11 `.obj` units; Win11 `r1032→r1033` `scalar_m1_us` drifted `1229→4843 µs` (`3.94×`); Win11 `_WIN32` `bench_unhobblex` runs `arkuhx_dag_serial_ref_q18` (`dag_edges = 0`); `r_th1520_bm` archives `3` direct ledger SHA-256s + harness `15/15` assert (`digests_15` dump queued for `v1.0.34`); `linux_aarch64` ran on Colab container; mirror `a-rk-0n/arkon` skips `riscv64.yml`. `$350` self-reported cumulative AI spend (unverified Google revocation `2026-12-18`); `$0` servers/ads. |

---

## 5. Verified 64-Hex `SHA-256` Provenance

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `reports/r1033` (`arkond_v1_0_33_5plat_musl_neon_report.json`) | `44278987eb6e05099dd1c463f328bf4d65294ed516d6f0d535ac5c2eaf18c782` |
| `reports/r_th1520_bm` (`arkon_v1_0_33_th1520_baremetal_bench.json`) | `0f3c882c5c9ca89ad83777b723926a184f0ab5e0aecbc4194efba18e8fc00c68` |
| `reports/r1032` (`arkond_v1_0_32_4plat_riscv64_report.json`) | `b4c505f17f0f7e964a9f9ed775782bf734c32fc801912ccaf436569ede0c9bcf` |
| `reports/r_rise_run2` (`arkon_v1_0_31_rise_th1520_ci_run2_green_telemetry.json`) | `6bd9fd4e7241af4f7f2598536b36f4aa639e8e4d8747302625792c3109fd0187` |
| `reports/r1031` (`arkond_v1_0_31_4plat_riscv64_report.json`) | `659dc35c303f784fd68a6ef15ee48f880483af6a7cea274c5da7db178aa467ca` |
| `reports/r1030` (`arkond_v1_0_30_4plat_riscv64_report.json`) | `c0f3faecf2f3b357859dbc71544a490aeb179e641ddc6e79706be81619873e88` |
| `reports/r1029` (`arkond_v1_0_29_3plat_release_report.json`) | `04f9e9cc2827d1ebba233fa6f1886bfb11ca99212328877f1eb1af8eb00f2af8` |
| `RELEASE_MANIFEST.json` (`v1.0.33`) | `a69b3c5cdff5a632439740c78bfa4aed5d976d287a54a4c95b651566017400c1` |
| `sources/cargo_toml` (`Cargo.toml`) | `c05c986154a90af31780d27ae7b33a0e1b411ace2d851ee798cef31b129c1330` |
| `sources/build_rs` (`build.rs`) | `35b9c1cfcea9a69befed818e733c868e58cfcb5c647443d20b6ec7267011dd15` |
| `sources/hal_q14_18_c` (`hal_q14_18.c`) | `bc62eede72e29175dfe58f6d138f0defb8a2e4aab4490e62216173eea7d26868` |
| `sources/hal_tpn_c` (`hal_openset_panel_q14_18.c`) | `978132a6baf48b5f7121b7ea4b4aa52e6ed9df36e45f7351b3ef584961e099a7` |
| `sources/mosaic_q18_c` (`arkond_mosaic_q18.c`) | `acf7e5312f9932da51c3616365bb00016863ae317df9ee5dca43859aef085c1f` |
| `sources/arkond_cmd_rs` (`arkond_cmd.rs`) | `823edcb0d5bc1eb4fc4b01c666eb2048ff7fd6a8f059f2e31e68605e486b9cba` |
| `sources/rise_mcp_py` (`rise_riscv_mcp.py`) | `b59c2e3dbe5e5bd07807ddfd6e7d3efb45fa02b0ca2855dcc459cef9d170ef65` |
| `sources/bench_305_py` (`305_bench_th1520_rise_mcp_v1033.py`) | `33b39ca7a99502d1ad66f40c3c91012a0ea358d44af8baa4794bab6b0a9abd4e` |
| `sources/zero_float_gate_py` (`arkond_zero_float_gate.py`) | `af31ee45245bc5cd017f3677d1cd02a3a8a6b46c747d5816c1a63a2201abc6e0` |

Local `C:` free disk in `r1033`: **`17.525 GiB`** (`0 B` model weights stored locally; `ephemeral_colab_cpu_vm_deleted = true`; RISE MCP board `riscv-runner-mcp-jz1fmr15e` released).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r33_x86_mib` | `3051256 / 1048576` | `2.909904` | `2.91` |
| `r33_arm_mib` | `2036608 / 1048576` | `1.942261` | `1.94` |
| `r33_rv64_mib` | `1541128 / 1048576` | `1.469734` | `1.47` |
| `r33_rv64_musl_mib` | `1594176 / 1048576` | `1.520325` | `1.52` |
| `r33_win_arm64_mib` | `1584128 / 1048576` | `1.510742` | `1.51` |
| `r33_rv64_musl_kib` | `1594176 / 1024` | `1556.812500` | `1556.81` |
| `r33_musl_vs_glibc_bytes` | `1594176 - 1541128` | `53048.000000` | `53048` |
| `r33_musl_vs_glibc_pct` | `100 * (1594176 - 1541128) / 1541128` | `3.442154` | `3.44` |
| `r33_delta_x86_vs_v1032_bytes` | `3051256 - 3051032` | `224.000000` | `224` |
| `r33_delta_win_vs_v1032_bytes` | `1584128 - 1583616` | `512.000000` | `512` |
| `r33_delta_win_c11_ins` | `95656 - 95458` | `198.000000` | `198` |
| `r33_total_dyn_elf_lines_3` | `643966 + 413711 + 402072` | `1459749.000000` | `1459749` |
| `r33_total_elf_lines_4_incl_musl` | `1459749 + 430457` | `1890206.000000` | `1890206` |
| `r33_win_neon_m1_vs_v1032_x` | `2120 / 2181` | `0.972031` | `0.97` |
| `r33_win_neon_m8_vs_v1032_x` | `3349 / 1043` | `3.210930` | `3.21` |
| `r33_win_neon_m1_vs_scalar_ref_x` | `4843 / 2181` | `2.220541` | `2.22` |
| `r33_win_neon_m8_vs_scalar_ref_x` | `4843 / 1043` | `4.643337` | `4.64` |
| `r33_win_m1_reg_pct` | `100 * (2181 - 2120) / 2120` | `2.877358` | `2.88` |
| `r33_win_scalar_ref_drift_x` | `4843 / 1229` | `3.940602` | `3.94` |
| `r33_win_scalar_m1_ref_v1032_us` | `1229` | `1229.000000` | `1229` |
| `r33_bm_glibc_dag_4t_x` | `3521 / 1880` | `1.872872` | `1.87` |
| `r33_bm_musl_dag_4t_x` | `3473 / 2001` | `1.735632` | `1.74` |
| `r33_bm_musl_vs_glibc_m8_ratio_x` | `4300 / 3773` | `1.139677` | `1.14` |
| `r33_bm_musl_pgemm_8t_slow_pct` | `100 * (15637 - 12897) / 12897` | `21.245251` | `21.25` |
| `r33_bm_glibc_self_test_all_s` | `15563.098 / 1000` | `15.563098` | `15.56` |
| `r33_bm_musl_self_test_all_s` | `14872.181 / 1000` | `14.872181` | `14.87` |
