# Dual `0-MUL` `RISC-V 64` `ARKTPN01` (`1.60 bpw` Base-3 Panel GEMM: `RV64GC` SWAR + Runtime-Dispatched Ratified `RVV 1.0`) and Physical `Scaleway EM-RV1` (`T-Head TH1520` `C910`) `RISE` CI Compilation Telemetry in Zero-Float `arkond v1.0.31`

**Author:** Mike Mantush (`ORCID: 0009-0004-8539-6661`)  
**Series:** Arkon Engineering Technical Note / Preprint `#27` (`Arkon v1.0.31`, `2027-01-01 UTC`, `Apache-2.0`)  
**Follows:** `Arkon v1.0.30` (Software DOI [`10.5281/zenodo.25852845`](https://doi.org/10.5281/zenodo.25852845), Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857)) & Note / Preprint `#26` (DOI [`10.5281/zenodo.25852353`](https://doi.org/10.5281/zenodo.25852353), Concept [`10.5281/zenodo.25852352`](https://doi.org/10.5281/zenodo.25852352))  
**Status & Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`* — Prospective self-deposited CERN Zenodo engineering technical note / preprint (multi-vendor 9-model LLM Consilium audited; **not peer-reviewed by an academic journal or conference**). Scope distinction: physical `Scaleway EM-RV1` (`T-Head TH1520`, `4× Xuantie C910`) Run `#53136609966` (`r_rise` / `r_rise_run`, testing `v1.0.30` commit `e82ec8458c2b`) verified native C11+Rust compilation (`535 s`, Steps `1–6` `conclusion = "success"`) while overall workflow `conclusion = "failure"` at Step 7 (`<1 s` `--objdump` CLI flag mismatch, leaving Steps `8–9` `skipped`); all `v1.0.31` `RISC-V 64` runtime benchmarks and new `ARKTPN01` kernels in `r1031` were cross-compiled and verified under `qemu-riscv64 8.2.2` user-mode emulation (`§3`, `§5`, `NR-27 #1`).

---

## Abstract

In `Arkon v1.0.30` (Note `#26`, DOI [`10.5281/zenodo.25852353`](https://doi.org/10.5281/zenodo.25852353)), ratified `RVV 1.0` `0-MUL` acceleration covered the `5` Base-9 / `pack13` `Arkon-Mosaic 2x2` kernels while leaving `RISC-V 64` `ARKTPN01` (`1.60 bpw` Base-3 `5-trits/byte` `16`-row ternary panel GEMM) on `portable_c11_scalar` (`NR-26 #3`), and physical `RISC-V` CI remained inactive (`workflow_dispatch`, `NR-26 #4`). Across `5` immutable audit reports (`r1031`, `r_rise`, `r_rise_run`, `r1030`, and `r1029`), **`Arkon v1.0.31`** closes `NR-26 #3` for `RISC-V 64` and documents initial physical `RISC-V` CI compilation telemetry inside one **`1,528,840 B` (`1.46 MiB`)** `arkond-linux-riscv64` ELF (`0 B` size delta vs `v1.0.30` due to ELF segment alignment, **with a distinct rebuilt `SHA-256` `7d309bb3b6ff...` vs `v1.0.30`'s `0611264ed553...`** and `+419` disassembly lines; `x86_64` and `aarch64` binaries are `1.99×` and `1.33×` the `RISC-V 64` size; `0` external Cargo crates; `11/11` linked zero-float C11 modules):

1. **Closing `NR-26 #3` on `RISC-V 64` — Dual `0-MUL` `ARKTPN01` Kernels (`RV64GC` 64-Bit SWAR + Ratified `RVV 1.0`):** `hal_openset_panel_q14_18.c` adds four exported default-DENY-audited `0-MUL` kernels: (`i`) `arktpn_decode_chunk_step_64_scalar_0mul` (`8 B/iter` 64-bit SWAR `(ev<<1)+ev` Base-3 decode, strict-align safe) and (`ii`) `arktpn_dp4_16rows_scalar_0mul` (`16`-row × `4`-trit branchless mask-add dot using UB-free unsigned shift `(int32_t)((uint32_t)q << 1)`, `0` stack arrays/canaries, `0` branches, `0` `mul*`), paired with (`iii`) `arktpn_decode_chunk_step_64_rvv10` (`VLEN`-agnostic `vle8.v` → `vzext.vf2` → `vsll.vi + vadd.vv` → `vnsrl.wi`) and (`iv`) `arktpn_dp4_16rows_rvv10` (`vsetivli zero, 16, e32, m4` `16`-lane `vand.vi` + `vrsub.vi` + `vand.vx` + `vsll.vi` + `vadd.vv` dot) inside scoped `.option arch, +v` blocks gated by `arktpn_cpu_has_rvv10()`. Under `qemu-riscv64`, **both** `Mosaic 2x2` (`simd_backend`) and `ARKTPN01` (`arktpn01_simd_backend`) dispatch `riscv64gc_scalar_0mul` on `rv64,v=false` (`SIGILL`-free; unguarded probe traps `rc = 132`) and switch inside the **exact same ELF** to `riscv64_rvv_0mul` on `VLEN=128` and `VLEN=256`.
2. **Physical `Scaleway EM-RV1` (`T-Head TH1520` `4× C910`) `v1.0.30` Compile Telemetry & `v1.0.31` Gate Fix (`r_rise` / `r_rise_run`):** Following installation of [`RISE RISC-V Runners`](https://github.com/apps/rise-risc-v-runners) on GitHub organization `a-rk-on` (`installation_id = 200155076`), physical RISC-V Run `#53136609966` (`job_id = 164544785883`, runner `riscv-runner-ci-6mo22jk8q`, `Scaleway EM-RV1 (Alibaba T-Head TH1520)`, `4× Xuantie C910 @ 1.848 GHz`, `rv64imafdcsu`, `vector_disabled_in_kernel = true`, `rustc 1.100.1 (20ddd0171 2026-11-25)`, `LLVM 23.1.5`) ran on `v1.0.30` commit `e82ec8458c2b`: **Steps `1–6` natively compiled all `11/11` C11 modules (`-Wall -Wextra -Werror`) and `cargo build --release --locked` (`--lib` & `--bin arkond`) with `conclusion = "success"` in `535 s` (`8.92 min`), whereas overall workflow `conclusion` was `"failure"`** because Step 7 (`0-FP`/allowlist gate) failed in `<1 s` on an unsupported `--objdump objdump` CLI flag, leaving Steps `8–9` (runtime parity & `OMRI`) `"skipped"`. `v1.0.31` adds `--objdump` and direct `\x7fELF` auto-disassembly to `tools/arkond_zero_float_gate.py` (`rise_ci_step7_direct_elf_gate_verified = true` in `r1031`), hardens `/proc/cpuinfo` guards with `TH1520` tokens (`xthead`, `cpu-vector`, `0.7.1`), configures `.github/workflows/riscv64.yml` for `push`/`pull_request`/`workflow_dispatch` on `a-rk-on/arkon`, and adds bare-metal SSH MCP client `mcp/rise_riscv_mcp.py`.
3. **Expanded `19/17/19/16` Default-DENY `0-MUL` Gates, `0` FP, `15/15` `0`-Bit Parity & `OMRI v1.3.2`:** Full-ELF `objdump -d` disassembly scanning (`elf_ins_audited`) reports **`fp_count = 0`** across all `3` stripped Linux ELFs (**`1,453,246` total disassembly lines**: `642,577 + 412,416 + 398,253`, `+1,243` vs `v1.0.30`'s `642,096 + 412,073 + 397,834 = 1,452,003`; **`0` SIMD data moves** on `riscv64`) and **`c11_fp_count = 0`** across `11/11` MSVC ARM64 `.obj` modules (`95,458` ins, `+117`). Default-DENY `0-MUL` allowlists pass **`19/19` Win11 ARM64**, **`17/17` Linux `x86_64`**, **`19/19` Linux `aarch64`**, and **`16/16` Linux `riscv64`** (`12` Mosaic + `4` `ARKTPN01`). All **`15/15`** digests (`12` `SHA-256` + `3` `FNV-1a64`) match `0`-bit across all `6` runs (`4` platforms / `3` ISAs) **and match primary baselines `r1030` (`v1.0.30`) and `r1029` (`v1.0.29`)**. `OMRI v1.3.2` (`320` probes; `0` measured prompt intersections across `96` calib / `224` eval, `shared_template_families_note = 60`) matches `determinism_sha256 = a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38` across `Win11 ARM64 == Linux x86_64` (`AUROC = 1.0`, `brier = 0.055362`, `ece_4bin = 0.21375`, exact-test `wilcoxon_p = 0.007812` as recorded).

---

## 1. Dual `0-MUL` `RISC-V 64` `ARKTPN01` Architecture (`RV64GC` SWAR + Ratified `RVV 1.0`)

In `ARKTPN01` (`hal_openset_panel_q14_18.c`), `16` ternary weight rows × `20` columns (`320` trits in `{-1, 0, +1}`, shifted to `c in {0, 1, 2}` with pre-negated block-32 `neg_asum = -sum_{j=0..31} q_j` offset for `q_j in [-127, +127]`) pack into one `64 B` cache-aligned chunk (`64 × 8 / 320 = 1.60 bpw`, `5` trits per byte via `byte = (q * 256 + 242) / 243` for `q in 0..242`). Decoding each trit step multiplies the unsigned byte state by `3` (`prod = (s << 1) + s`, `trit = prod >> 8`, `s' = prod & 0xFF`) with **zero division and zero multiplication instructions**, and each 32-column `int32_t` block accumulator satisfies `|blk_acc| = |sum_{j=0..31} (c_j - 1) * q_j| <= 32 × 127 = 4,064 << 2^31 - 1` before exact `Q16` `int64_t` group flush:

| `v1.0.31` Addition | Source Location | Zero-Float / `0-MUL` Mechanism & ISO C11 Invariant |
| :--- | :--- | :--- |
| **`arktpn_decode_chunk_step_64_scalar_0mul`** | `hal_openset_panel_q14_18.c` (`L494–528`) | 64-bit SWAR processes `8 B/iter` on 8-byte-aligned buffers (`0x00FF00FF00FF00FFULL` / `0xFF00FF00FF00FF00ULL` even/odd lane split `(ev<<1)+ev`, byte loop fallback if unaligned; `0` `mul*`, safe under `-mstrict-align`). |
| **`arktpn_dp4_16rows_scalar_0mul`** | `hal_openset_panel_q14_18.c` (`L533–569`) | Precomputes `q_2 = (int32_t)((uint32_t)q << 1)` in unsigned `uint32_t` (avoiding ISO C11 signed left-shift UB on negative `q`) and evaluates `c * q = (-(int32_t)(c & 1u) & q) + (-(int32_t)((c >> 1) & 1u) & q_2)` across `16` rows × `4` k-steps (`0` stack arrays/canaries, `0` branches, `0` `mul*`). |
| **`arktpn_decode_chunk_step_64_rvv10`** | `hal_openset_panel_q14_18.c` (`L574–606`) | Scoped `.option arch, +v` `VLEN`-agnostic (`128/256/512+`) strip-mined loop: `vle8.v` (`e8,m1`) → `vzext.vf2` (`e16,m2`) → `vsll.vi + vadd.vv` (`*3`) → `vnsrl.wi ..., 8` & `vnsrl.wi ..., 0` → `vse8.v`. |
| **`arktpn_dp4_16rows_rvv10`** | `hal_openset_panel_q14_18.c` (`L610–657`) | Fixed `16`-row panel matches `vsetivli zero, 16, e32, m4, ta, ma`: loads `64 B` (`16 × uint32_t`) via `vle32.v` and `acc16` via `vle32.v`, unrolling `4` k-steps of `vand.vi` + `vrsub.vi` + `vand.vx` + `vsll.vi` + `vadd.vv` (`0` cross-row reductions, `0` `vmul*`/`vmacc*`). |
| **Hardened `arktpn_cpu_has_rvv10()` & `arkon_q18_has_rvv10()`** | `hal_openset_panel_q14_18.c` (`L129–205`), `arkond_mosaic_q18.c` (`L1567–1646`) | Linux 6.4+ `__NR_riscv_hwprobe (258)` (`RISCV_HWPROBE_IMA_V`) primary check; `-ENOSYS` `/proc/cpuinfo` fallback blocks `thead`, `xthead`, `th1520`, `c910`, `c906`, `c920`, `cpu-vector`, and `0.7.1` before `AT_HWCAP` `'V'`. Backend codes `4` (`riscv64_rvv_0mul`) & `5` (`riscv64gc_scalar_0mul`); `0-LSB` `--self-test` parity check in `main.rs`. |

### Expanded Default-DENY `0-MUL` Positive-Allowlist Totals (`19 / 17 / 19 / 16`)

In `v1.0.31`, `tools/arkond_zero_float_gate.py` audits **both** `arkond_mosaic_q18` and `hal_openset_panel_q14_18` object modules:
- **`Win11 ARM64 MSVC` (`19/19`) & `Linux aarch64 NEON` (`19/19`):** `17` `Mosaic 2x2` `0-MUL` kernels + `2` portable `ARKTPN01` scalar `0-MUL` kernels (`arktpn_decode_chunk_step_64_scalar_0mul`, `arktpn_dp4_16rows_scalar_0mul`). *(On Linux `aarch64`, `ARKTPN01`'s `arm64_neon_v8` path uses integer `vmull_s8`/`vdotq_s32` SIMD by design.)*
- **`Linux x86_64 AVX2` (`17/17`):** `15` `Mosaic 2x2` `0-MUL` kernels + `2` portable `ARKTPN01` scalar `0-MUL` kernels. *(On `x86_64`, `ARKTPN01`'s `x86_64_avx2` path uses integer `_mm256_maddubs_epi16`/`_mm256_madd_epi16` SIMD by design.)*
- **`Linux riscv64` (`16/16`):** `12` `Mosaic 2x2` `0-MUL` kernels (`7` `RV64GC` scalar + `5` `RVV 1.0` `vrgather.vv`/`vsra.vv`) + **`4` `ARKTPN01` `0-MUL` kernels** (`2` `RV64GC` SWAR/mask scalar + `2` ratified `RVV 1.0` `vzext.vf2`/`vnsrl.wi`/`vrsub.vi` vector kernels — `100%` multiplication-free on both scalar and vector `RISC-V 64` paths!).

---

## 2. Quad-Platform (`3`-ISA) Build Matrix (`r1031`) & Dual-Engine `RISC-V 64` Runtime Dispatch

| Staged `v1.0.31` Release Binary (`0` Crates, `11/11` C11) | Bytes (`MiB`) | Delta vs `v1.0.30` | Full 64-Hex `SHA-256` | `0-FP` Disassembly Gate (`objdump -d` lines / `.obj` ins.) | `0-MUL` Allowlist |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `arkond-linux-x86_64` (`AVX2`) | `3,044,912` (`2.90`) | `+2,408 B` (`+0.08%`) | `9225e8558d925872f286fa319b2bb5b59fe70e9d6e3e3ca0e7c4638b755fe4bc` | **`0` FP** (`642,577` lines, `7,037` data moves) | **`17/17` PASS** |
| `arkond-linux-aarch64` (`NEON`) | `2,036,608` (`1.94`) | `+65,536 B` (`+3.32%`) | `cbedd7f7c12459643f103184bf5296f44d23a099aa62a7a952e481c0474e9bf6` | **`0` FP** (`412,416` lines, `734` data moves) | **`19/19` PASS** |
| **`arkond-linux-riscv64` (`RV64GC` + `RVV 1.0`)** | **`1,528,840`** (**`1.46`**) | `0 B` (`0.00%`; new `SHA-256`, `+419` lines) | `7d309bb3b6ff1bb5a48347f4e093a745a594c2f0f3af9aa67b797bcd23fa8d15` | **`0` FP** (`398,253` lines, **`0` data moves**) | **`16/16` PASS** |
| `arkond-windows-arm64.exe` (`NEON`, `+crt-static`) | `1,577,472` (`1.50`) | `+2,048 B` (`+0.13%`) | `4414f6c0be3960120d0ac86ddc59d9cf41fc541d4cf560792796ee34ac20bc4f` | **`0` FP in `11/11` `.obj`** (`95,458` C11 ins, `+117`) | **`19/19` PASS** |

**Toolchains (`r1031`, `published_externally = false` at pre-deposit freeze):** `rustc 1.101.0 (4fe83d837 2026-12-22)`, `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `aarch64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `riscv64-linux-gnu-gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`, `qemu-riscv64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1.20)` (`ci_gcc_wall_wextra_werror_all_3_isas = true`, `cargo_lib_check_passed = true`, `rise_ci_step7_direct_elf_gate_verified = true`; `build_sec`: Win11 ARM64 `242.71 s`, Linux `x86_64` `140.48 s`, `aarch64` `160.29 s`, `riscv64` `85.03 s`; Win11 HTTP `/v1/health` returned `"1.0.31"`).

**Dual-Engine Runtime `RISC-V 64` Dispatch & `SIGILL` Trap Verification (`r1031`, identical `arkond-linux-riscv64` ELF):**

| Test Profile (`arkond-linux-riscv64`) | CPU Spec / Gate | `Mosaic 2x2` `simd_backend` | `ARKTPN01` `simd_backend` | `SIGILL`? | `self_test_all` (`s`, *QEMU*) | `ARKTPN01` `M=1` (`µs`) / `M=8` (`µs/tok`, *QEMU*) | `15/15` Digests |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Negative control (`rvv_trap_probe`) | `qemu-riscv64 -cpu rv64,v=false` | *(unguarded vector)* | — | **YES (`rc = 132`)** | — | — | — |
| `TH1520` / `U74` safe profile | `qemu-riscv64 -cpu rv64,v=false` | **`riscv64gc_scalar_0mul`** | **`riscv64gc_scalar_0mul`** | **NO (`status = ok`)** | `38.02` | `6425` / `4459` | **`15/15` exact** |
| `RVA22` `RVV 1.0` `128`-bit profile | `rv64,v=true,vlen=128,vext_spec=v1.0` | **`riscv64_rvv_0mul`** | **`riscv64_rvv_0mul`** | **NO (`status = ok`)** | `101.23` | `64036` / `31554` | **`15/15` exact** |
| `SpacemiT K1` `RVV 1.0` `256`-bit profile | `rv64,v=true,vlen=256,vext_spec=v1.0` | **`riscv64_rvv_0mul`** | **`riscv64_rvv_0mul`** | **NO (`status = ok`)** | `115.87` | `101397` / `76197` | **`15/15` exact** |

*(Emulation Caveat: Under `qemu-riscv64 8.2.2` software interpretation, `RVV 1.0` vector lane emulation incurs interpreter overhead — `101.23 s` and `115.87 s` vs `38.02 s` SWAR scalar — and is not predictive of physical `RVV 1.0` silicon throughput; see `NR-27 #1`.)*

---

## 3. Physical `Scaleway EM-RV1` (`T-Head TH1520`) `RISE` CI Run `#53136609966` Forensics & `v1.0.31` Gate Fix

Between `v1.0.30` and `v1.0.31`, [`RISE RISC-V Runners`](https://github.com/apps/rise-risc-v-runners) (https://riscv-runners.riseproject.dev) was installed on GitHub organization `a-rk-on` (`installation_id = 200155076`), provisioning bare-metal `ubuntu-24.04-riscv` pods (`r_rise`, `r_rise_run`):

- **Exact Run `#53136609966` Attribution & Outcome (`r_rise_run.latest_run`):** Run `#53136609966` (`job_id = 164544785883`, runner `riscv-runner-ci-6mo22jk8q`) executed against **`Arkon v1.0.30` commit `e82ec8458c2b40e6a49845e36f6c61f7161dbb6f`**, with **overall workflow and job `conclusion = "failure"`** (`passed = false` in `r_rise_run`):
  - **Steps `1–6` (`conclusion = "success"`, `535 s` = `8.92 min`, `12:14:05Z → 12:23:00Z`):** On physical `Scaleway EM-RV1 (Alibaba T-Head TH1520)` (`4× Xuantie C910 @ 1.848 GHz`, `Linux riscv-runner-15 5.10.113-scw1 #1 SMP PREEMPT Fri Jul 12 15:31:22 UTC 2024 riscv64 riscv64 riscv64 GNU/Linux`, `rv64imafdcsu`, `vector_disabled_in_kernel = true`, `sv39`, `64KB` L1i + `64KB` L1d + `1MB` L2, `64 B` cacheline, `rustc 1.100.1 (20ddd0171 2026-11-25)`, `riscv64gc-unknown-linux-gnu`, `LLVM 23.1.5`), all `11/11` `v1.0.30` C11 modules compiled with **`0` warnings/errors** under `-std=c11 -O3 -march=rv64gc -mabi=lp64d -mstrict-align -Wall -Wextra -Werror`, and native `cargo build --release --locked` built both `--lib` and `--bin arkond` (`SUCCESS`).
  - **Step 7 (`conclusion = "failure"`, `<1 s`, `12:23:00Z → 12:23:00Z`) & Steps `8–9` (`conclusion = "skipped"`):** Neither `0-FP`/allowlist verification nor runtime `15/15` parity / `OMRI` execution completed on physical `TH1520` in Run `#53136609966` because `v1.0.30`'s `riscv64.yml` passed `--objdump objdump` to `tools/arkond_zero_float_gate.py` before direct ELF disassembly was supported (`r_rise.step7_cli_flag_fix_staged_locally`).
- **Staged Fixes Verified in `v1.0.31` (`r1031`):**
  1. `tools/arkond_zero_float_gate.py` (`L488–505`) accepts `--objdump <bin>` **and** auto-detects `\x7fELF` headers (`rise_ci_step7_direct_elf_gate_verified = true` on `arkond-linux-riscv64` in `r1031`).
  2. `.github/workflows/riscv64.yml` is **configured to execute** Steps `1–9` (`16/16` RISC-V `0-MUL` audit + full-ELF `0-FP` + `15/15` `0`-bit parity + native `riscv64` `OMRI v1.3.2`) on `push` / `pull_request` / `workflow_dispatch` on `a-rk-on/arkon`.
  3. `mcp/rise_riscv_mcp.py` provides a zero-dependency RFC 7591 + PKCE S256 client for RISE's remote MCP SSH allocator (`scaleway/scaleway-em-rv1`, isolated temporary `ssh_config`, `0` writes to `~/.ssh/`).

---

## 4. Complete `15/15` `0`-Bit Cross-ISA Digest Ledger (`6/6` Runs, `r1031 == r1030 == r1029`) & `OMRI v1.3.2`

| Verification Digest Key | Full `SHA-256` / `FNV-1a64` Digest (`r1031 == r1030 == r1029`) | Exact Runs |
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

**Micro-Benchmarks & Companion `OMRI v1.3.2` Determinism (`r1031`):**
- **Native `Linux x86_64 AVX2`:** `ARKTPN01` (`1024×4096`, `3.95×` compression, `0` diff bits): scalar `1278 µs` vs panel `M=1` `301 µs` (`4.25×`), `M=8` `158 µs/tok` (`8.09×`); `UnhobbleX` `2,724`-edge POSIX `pthread` conflict DAG `1T` `3283 µs` → `4T` `2380 µs` (`1.38×`, `99.66%` reach pruned, `0` bad skips); `Power-GEMM` `1T` `11272 µs` → `8T` `2845 µs`.
- **Native `Win11 ARM64 NEON` (`19/19` `0-MUL`, `c11_fp_count = 0`):** `Power-GEMM` `1T` `7078 µs` → `8T` `778 µs`; `self_test` `0.505 ms`; `self_test_all` `5168.591 ms`. On `_WIN32`, `arkuhx_dag_exec_q18` (`hal_unhobblex_dag_q14_18.c` `L348–353`) runs `arkuhx_dag_serial_ref_q18` directly on the identical `1,500`-task / `256`-slot sequence without constructing the POSIX `pthread` conflict-edge graph, so `bench_unhobblex` records `dag_edges = 0` while producing the bit-identical final state hash `dag_sha256` (`e3c1122f...`). `SharedCachePool64K` (`256 KiB`) and `ARKPWR02` (`384 KiB`) page discard pass across all `6/6` executions.
- **`OMRI v1.3.2` (`320`-Probe Bank Audit):** `master_seed = 20261216`, `layer_calib = 96`, `layer_eval = 224`, **`0` prompt intersections** (`layer_probe_intersection_count = 0`, `kv_calib_vs_conformal_intersection_count = 0`, `verified_zero_prompt_leakage = true`; `60` shared template families across `4 × 80` domains); `Win11 ARM64` records `AUROC = 1.0`, `brier = 0.055362`, `ece_4bin = 0.21375`, exact-test `wilcoxon_p = 0.007812` (as recorded), and `determinism_sha256 = a88173566cfc640bf8147ada08cbfd51bdf3035d041813797e4aa5c009504a38`, matching `Linux x86_64` (`omri_v132_linux_sha256`).

---

## 5. Honest Boundaries & Remaining Hardware Roadmap (`NR-27 #1..#4`)

| ID | Honest Boundary / Negative Result | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-27 #1`** | **Run `#53136609966` (`conclusion = "failure"`) verified `v1.0.30` native `TH1520` compile (`535 s`) only; `v1.0.31` runtime benchmarks ran under `QEMU 8.2.2`, and physical `RVV 1.0` silicon awaits grant** | On physical `TH1520`, Steps `1–6` (`v1.0.30` commit `e82ec8458c2b`) succeeded (`535 s`), Step 7 failed on `--objdump`, and Steps `8–9` were skipped; `v1.0.31`'s `4` new `ARKTPN01` kernels were cross-compiled and verified under `qemu-riscv64 8.2.2` in `r1031`, with fixed `riscv64.yml` configured to execute Steps `1–9` on physical `TH1520` upon `v1.0.31` push. Because `TH1520` has `vector_disabled_in_kernel = true`, physical ratified `RVV 1.0` (`SpacemiT K1` `cfarm95` / `Cloud-V` / Boards Program) remains pending external hardware access. |
| **`NR-27 #2`** | **Pre-release `OMRI v1.3.2` hash verified on `Win11 ARM64 == Linux x86_64` (`r1031`)** | `determinism_sha256` (`a8817356...`) matched across `Win11 ARM64` and `Linux x86_64` in `r1031`; native `riscv64` `OMRI v1.3.2` verification is configured in Step 8 of `.github/workflows/riscv64.yml` for physical `TH1520` CI. |
| **`NR-27 #3`** | **`Win11 ARM64` `ARKTPN01` dispatches `portable_c11_scalar` (`0` diff bits)** | `NR-26 #3` was specifically the `RISC-V 64` `ARKTPN01` gap (now closed via `RV64GC` SWAR + `RVV 1.0`). On `ARM64`, `Mosaic 2x2` runs `arm64_neon_0mul` on both `Win11` and `Linux`, whereas `ARKTPN01` NEON (`arm64_neon_v8`) is currently gated on GNU/Clang `__aarch64__ && __ARM_NEON` (MSVC `<arm64_neon.h>` `ARKTPN01` port is future work). |
| **`NR-27 #4`** | **PE-CRT & mirror-org CI scope** | Repository/build metadata outside `r1031` JSON: Windows PE `.exe` links static `libucrt.lib` (`+crt-static`) outside the `11/11` `0-FP` C11 `.obj` modules; `RISE` app (`installation_id = 200155076`) is installed on primary org `a-rk-on` (resilience mirror `a-rk-0n/arkon` is configured to skip `riscv64.yml` via `repository_owner == 'a-rk-on'`); `linux_aarch64` in `r1031` ran on the Colab cross-audit container. |

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `results/sprint3_live/arkond_v1_0_31_4plat_riscv64_report.json` | `659dc35c303f784fd68a6ef15ee48f880483af6a7cea274c5da7db178aa467ca` |
| `results/sprint3_live/arkon_v1_0_30_rise_th1520_ci_run1_telemetry.json` | `d24cee546b8530669646a6a21c5d1f75f8ed37c4bd57f06ce6aeabd136fb2424` |
| `results/sprint3_live/arkon_v1_0_30_physical_riscv64_rise_report.json` | `4d14c1a80339ecfb948a484453dd50eae87f3910429914174ac3cf8fb56cbf03` |
| `results/sprint3_live/arkond_v1_0_30_4plat_riscv64_report.json` | `c0f3faecf2f3b357859dbc71544a490aeb179e641ddc6e79706be81619873e88` |
| `results/sprint3_live/arkond_v1_0_29_3plat_release_report.json` | `04f9e9cc2827d1ebba233fa6f1886bfb11ca99212328877f1eb1af8eb00f2af8` |
| `results/release_arkond_v1_0_31_riscv64/RELEASE_MANIFEST.json` | `ab032fe958f354c66d385e1ef0e2e9e29648c3d307604f10f78098dbf81bd2c2` |
| `arkond_native/Cargo.toml` | `072ca272d128e6ce33db03aa0400fa86e262cb2d95de88fb28504e49e54f8836` |
| `arkond_native/build.rs` | `aa9afb5e0444b2f06739fee0959488e95e26ad87ba0d0a1262963646c41efde4` |
| `arkond_native/src/hal_openset_panel_q14_18.c` | `9f4fe2683c69f1886fe5d147d070d4e061da371287f1cf730587afbd68065a0e` |
| `arkond_native/src/hal_unhobblex_dag_q14_18.c` | `4405f221b7e2e553ea97fe4de4f02355ab3e7b2901685753b64f207a4a290809` |
| `arkond_native/src/arkond_mosaic_q18.c` | `38e849b1e56ac800330c17a4aeb7ffd9e189e0fae20a689075c9679b34a7407a` |
| `arkond_native/src/main.rs` | `5142ac3533f2e5267731b04a186789f4f4b54bacdad4bb30fcab59090401e007` |
| `tools/arkond_zero_float_gate.py` | `af31ee45245bc5cd017f3677d1cd02a3a8a6b46c747d5816c1a63a2201abc6e0` |
| `mcp/rise_riscv_mcp.py` | `c6ff1c6cf641dd2b09c6f54321ef5fb470c628e44a8529a776a1a4b6a47f917e` |
| `docs/tracks/08_RISCV_Silicon_Onboarding_and_Applications.md` | `1090be4aa1604a00fe7f6e39e15b75f5a5b05c945791dc421ae21ffaf02a5e5b` |

**Cost & Operational Disclosure (author-self-reported):** `$350` self-reported cumulative subscription spend (`AI Pro` / `AI Ultra`; author-reported Google account revocation `2026-12-18`, externally unverified); `$0` dedicated servers, paid hosting, ads, or external investment (`RISE RISC-V Runners` is free for open-source projects); `0 B` model weights on local `C:` (`18.076 GiB` free in `r1031`). Ephemeral cloud build VMs deleted immediately (`ephemeral_colab_cpu_vm_deleted = true`).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)` Presentation Layer)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r31_linux_x86_mib` | `3044912 / 1048576` | `2.903854` | `2.90` |
| `r31_linux_arm_mib` | `2036608 / 1048576` | `1.942261` | `1.94` |
| `r31_linux_rv64_mib` | `1528840 / 1048576` | `1.458015` | `1.46` |
| `r31_linux_rv64_kib` | `1528840 / 1024` | `1493.007813` | `1493.01` |
| `r31_win_arm64_mib` | `1577472 / 1048576` | `1.504395` | `1.50` |
| `r31_delta_x86_vs_v1030_bytes` | `3044912 - 3042504` | `2408.000000` | `2408` |
| `r31_delta_x86_vs_v1030_pct` | `((3044912 - 3042504) / 3042504) * 100` | `0.079145` | `0.08` |
| `r31_delta_arm_vs_v1030_bytes` | `2036608 - 1971072` | `65536.000000` | `65536` |
| `r31_delta_arm_vs_v1030_pct` | `((2036608 - 1971072) / 1971072) * 100` | `3.324891` | `3.32` |
| `r31_delta_rv64_vs_v1030_bytes` | `1528840 - 1528840` | `0.000000` | `0` |
| `r31_delta_win_vs_v1030_bytes` | `1577472 - 1575424` | `2048.000000` | `2048` |
| `r31_delta_win_vs_v1030_pct` | `((1577472 - 1575424) / 1575424) * 100` | `0.129997` | `0.13` |
| `r31_rv64_vs_x86_size_ratio_x` | `3044912 / 1528840` | `1.991649` | `1.99` |
| `r31_rv64_vs_arm_size_ratio_x` | `2036608 / 1528840` | `1.332126` | `1.33` |
| `r31_win_c11_ins_delta_vs_v1030` | `95458 - 95341` | `117.000000` | `117` |
| `r31_rv64_elf_ins_delta_vs_v1030` | `398253 - 397834` | `419.000000` | `419` |
| `r30_total_elf_ins_3_linux` | `642096 + 412073 + 397834` | `1452003.000000` | `1452003` |
| `r31_total_elf_ins_3_linux` | `642577 + 412416 + 398253` | `1453246.000000` | `1453246` |
| `r31_total_elf_ins_delta_vs_v1030` | `1453246 - 1452003` | `1243.000000` | `1243` |
| `r31_x86_arktpn01_m1_speedup_x` | `1278 / 301` | `4.245847` | `4.25` |
| `r31_x86_arktpn01_m8_speedup_x` | `1278 / 158` | `8.088608` | `8.09` |
| `r31_rv64_self_test_all_gc_s` | `38024.911 / 1000` | `38.024911` | `38.02` |
| `r31_rv64_self_test_all_v128_s` | `101230.554 / 1000` | `101.230554` | `101.23` |
| `r31_rv64_self_test_all_v256_s` | `115870.068 / 1000` | `115.870068` | `115.87` |
| `r31_rise_th1520_compile_min` | `535 / 60` | `8.916667` | `8.92` |
