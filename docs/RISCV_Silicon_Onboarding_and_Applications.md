# RISC-V 64 Physical Silicon Onboarding & Ready-to-Submit Applications (`arkond v1.0.30` + `OMRI v1.3.2`)

This runbook documents the staged `RISC-V 64` (`RV64GC` + runtime-dispatched ratified `RVV 1.0`) configuration for **`Arkon` (`a-rk-on/arkon`)** and provides copy-paste English application texts for free interactive SSH access and physical developer hardware.

> **Workflow Split:** All code, cross-ISA `15/15` `0`-bit digests, and `.github/workflows/riscv64.yml` are prepared and verified locally here. Pushing `.github/workflows/riscv64.yml` to `a-rk-on/arkon` and publishing `Arkon v1.0.30` / Note `#26` is handled exclusively by the dedicated Arkon Publication chat.

---

## 1. RISE RISC-V Runners (0-Waitlist Physical `TH1520` GitHub Actions)

- **Hardware:** Scaleway `EM-RV1` — T-Head `TH1520` (`4× Xuantie C910 @ 1.85 GHz`, `16 GB` RAM, ephemeral 1-job-per-pod isolation).
- **One-Time GitHub Org Action (2 minutes):**
  1. Open **`https://github.com/apps/rise-risc-v-runners`** (documentation: `https://riscv-runners.riseproject.dev`).
  2. Click **Install** -> select the **`a-rk-on`** organization -> grant access to **`a-rk-on/arkon`**.
  3. Once the publication chat pushes `.github/workflows/riscv64.yml` (`runs-on: ubuntu-24.04-riscv`), GitHub Actions automatically compiles `arkond` natively on physical `TH1520` silicon, runs the full-ELF `0-FP` and `12`-kernel `0-MUL` gates, verifies all `15/15` `Q14.18` digests + `OMRI v1.3.2`, and uploads the native `riscv64` artifact & telemetry JSON.
- **Why `arkond v1.0.30` Runs `100%` `SIGILL`-Free on `TH1520` AND Accelerated on `SpacemiT K1`:**
  - Base C11 + Rust compilation uses `-march=rv64gc -mabi=lp64d -mstrict-align` (`0` floating-point opcodes, `0` unaligned `ld`/`sd` M-mode SBI traps, `Zihintpause` `.insn i 0x0F, 0, x0, x0, 0x010` spin-wait).
  - Ratified `RVV 1.0` (`vrgather.vv` + `vwaddu.wv` + `vsra.vv`) `0-MUL` kernels are compiled inside scoped `.option push; .option arch, +v; ... .option pop` blocks (`100%` `VLEN`-agnostic across `VLEN = 128`, `VLEN = 256` on `SpacemiT K1 X60`, and `VLEN = 512+`) and gated at runtime by Linux `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`, syscall `258`).
  - On `TH1520` (`RVV 0.7.1` disabled by Linux due to `GhostWrite`), `arkon_q18_has_rvv10()` returns `0` (`riscv64gc_scalar_0mul`), executing zero vector instructions. On `SpacemiT K1` (`cfarm95`), `arkon_q18_has_rvv10()` returns `1` (`riscv64_rvv_0mul`), activating all 5 ratified `RVV 1.0` `0-MUL` kernels inside the **exact same ELF binary**.

---

## 2. GCC Compile Farm (`cfarm95` SpacemiT K1 `RVA22 + RVV 1.0` & `cfarm94` VisionFive 2 `U74`)

- **Application URL:** `https://portal.cfarm.net/users/new/` (or `https://gcc.gnu.org/wiki/CompileFarm`)
- **Primary Target Machines:**
  - **`cfarm95`**: Banana Pi `BPI-F3` (`SpacemiT K1`, `8× X60`, **`RVA22U64 + ratified RVV 1.0` `VLEN=256`**, `16 GB` RAM, Debian 13) — ideal for benchmarking `riscv64_rvv_0mul` (`vrgather.vv` 3-plane Base-9 `0-MUL` vs `RV64GC` scalar)!
  - **`cfarm94`**: StarFive `VisionFive 2` (`JH7110`, `4× SiFive U74`, `RV64GC`, `8 GB` RAM, Alpine musl) — ideal for dual-microarchitecture in-order `U74` vs out-of-order `C910`/`X60` determinism & musl libc validation!

### Ready-to-Paste Application Text (`Project Description & Justification`)

```text
Project: Arkon (arkond + OMRI) — Apache-2.0 Zero-Float Integer Q14.18 & 0-MUL Recurrent Inference Engine
Repository: https://github.com/a-rk-on/arkon
License: Apache-2.0 (100% Free / Open-Source Software)
ORCID: https://orcid.org/0009-0004-8539-6661
Zenodo Concept / Software DOIs: https://doi.org/10.5281/zenodo.25245857 , https://doi.org/10.5281/zenodo.25845695

We develop Arkon (`arkond`), an Apache-2.0 zero-dependency Rust + ISO C11 inference and mechanistic tomography engine built strictly on fixed-point integer arithmetic (Q14.18 / Q8.24) and multiplication-free (`0-MUL`) Base-9 shift-add / byte-table kernels, verified by a full-ELF disassembly gate to emit zero floating-point instructions across x86_64 (AVX2), ARM64 (NEON), and RISC-V 64 (RV64GC + ratified RVV 1.0).

We request SSH access to GCC Compile Farm RISC-V machines — specifically cfarm95 (SpacemiT K1, 8x X60, RVA22 + ratified RVV 1.0, VLEN=256, Debian 13) and cfarm94 (StarFive VisionFive 2, JH7110 4x U74, RV64GC, Alpine musl) — to:
1. Validate bit-exact (`0` differing bits across all 15 cryptographic SHA-256 / FNV-1a64 state and output digests) cross-ISA execution between x86_64, ARM64, in-order RV64GC (U74), and out-of-order RVA22 + RVV 1.0 (X60) under the weak RVWMO memory model.
2. Benchmark and tune our VLEN-agnostic ratified RVV 1.0 `vrgather.vv + vwaddu.wv` multiplication-free kernels and runtime `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`) dispatch on physical 256-bit RVV 1.0 silicon (cfarm95) alongside strict-alignment (`-mstrict-align`) musl builds (cfarm94).
3. Publish reproducible open-source benchmark notes and upstream any GCC/binutils RVV 1.0 codegen findings.
```

---

## 3. Cloud-V Interactive Bare-Metal SSH (`10xEngineers` / `RISE` / `RISC-V International`)

- **Application URL:** `https://cloud-v.co/ssh-access`

### Ready-to-Paste Application Text

```text
Project Name: Arkon (arkond + Open LLM MRI)
Open-Source Repository: https://github.com/a-rk-on/arkon (Apache-2.0 License)
Author ORCID: https://orcid.org/0009-0004-8539-6661
Archived Releases: https://doi.org/10.5281/zenodo.25845695

Use Case:
Arkon (`arkond`) is an open-source (Apache-2.0), zero-external-crate Rust + 11-module C11 integer inference engine (Q14.18 fixed-point + `0-MUL` Base-9 table/shift kernels) designed for bit-exact cross-ISA determinism (`0` floating-point opcodes in the linked ELF across x86_64, ARM64, and RISC-V 64) on low-memory edge boards via 64 KiB page-aligned `mmap` containers (`ARKPWR02`/`ARKPWR04`).

We request bare-metal SSH access on Cloud-V physical RISC-V boards (RV64GC and RVV 1.0 platforms) to run interactive multi-threaded RVWMO lock-free thread-pool stress tests, `mmap`/`madvise(MADV_DONTNEED)` resident-memory profiling, and hardware cycle-counter (`rdcycle`) latency benchmarks of our RV64GC scalar and ratified RVV 1.0 `vrgather.vv` `0-MUL` kernels for an open Zenodo technical report.
```

---

## 4. RISC-V Developer Boards Program (Physical Board Shipped Free for Open-Source Monthly Reports)

- **Application URL:** `https://riscv.org/developers/boards/` (RISC-V International Developer Boards Program)
- **Recommended Target Board Choice:** `SpacemiT K1` (`Banana Pi BPI-F3` / `Milk-V Jupiter`, `8× X60`, `RVA22 + ratified RVV 1.0`, `16 GB` RAM) — gives permanent local 8-core `RVV 1.0` silicon alongside your existing Snapdragon `ARM64` laptops!

### Ready-to-Paste Application Text

```text
Project Title: Native Zero-Float Q14.18 & Multiplication-Free RVV 1.0 Inference on Edge RISC-V Silicon (Arkon / arkond)
Repository & License: https://github.com/a-rk-on/arkon (Apache-2.0)
ORCID & Publication Track Record: https://orcid.org/0009-0004-8539-6661 (25+ open-access Zenodo technical notes & archived software releases, Concept DOI: 10.5281/zenodo.25245857)

Project Summary & Monthly Reporting Plan:
Arkon (`arkond`) is an Apache-2.0 Rust + C11 deterministic neural inference runtime that eliminates all IEEE-754 floating-point instructions (`0-FP` verified by automated ELF disassembly gates) and replaces dense matrix multiplications with multiplication-free (`0-MUL`) Base-9 byte-plane table lookups (`vrgather.vv` + `vwaddu.wv` on ratified RVV 1.0; strict-aligned scalar fallback on RV64GC) over 64 KiB page-aligned `mmap` model containers.

With a physical RVA22 + RVV 1.0 developer board (e.g., SpacemiT K1 / Milk-V Jupiter / BPI-F3, 16 GB RAM), we will:
- Month 1: Publish a complete bare-metal RV64GC vs. RVV 1.0 (`VLEN=256`) throughput, resident-RAM (`mmap`), and cross-ISA `0`-bit determinism benchmark comparing physical RISC-V X60 cores directly against ARM64 (Snapdragon 7c / Oryon) and x86_64 (AVX2).
- Month 2: Optimize multi-core `VROOOM-Sched` RVWMO atomic work-stealing and L1/L2 cache-tile sizing for 8-core X60 clusters, plus native `OMRI` mechanistic diagnostic suite packaging for `riscv64-linux-gnu`.
- Month 3: Release pre-built, zero-dependency static `arkond-linux-riscv64` binaries and reproducible open-access benchmark reports (Zenodo DOI + GitHub releases) for the RISC-V developer community.
```
