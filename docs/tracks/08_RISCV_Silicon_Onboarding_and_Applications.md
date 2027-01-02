# RISC-V 64 Physical Silicon Onboarding & Ready-to-Submit Applications (`Arkon v1.0.31` + `OMRI v1.3.2`)

This runbook documents the two **0-waitlist physical RISC-V (`Scaleway EM-RV1`, T-Head `TH1520` `4× C910 @ 1.85 GHz`, `16 GB` RAM)** channels provided by **RISE** (`riscv-runners.riseproject.dev` / `ci.riseproject.dev`), plus updated copy-paste English application texts citing the live **`Arkon v1.0.31`** (`10.5281/zenodo.25875894`), **Preprint `#27`** (`10.5281/zenodo.25875165`), and **green physical `TH1520` CI Run `#53184755812`** for **`SpacemiT K1` (`RVA22 + ratified RVV 1.0`, `VLEN=256`)** and **`SpacemiT K3` (`RVA23`)** silicon.

---

## 1. Channel A1 — RISE RISC-V Runners GitHub Actions (`a-rk-on/arkon`, 0-Waitlist — ACTIVE & GREEN)

- **Hardware:** Scaleway `EM-RV1` — T-Head `TH1520` (`4× Xuantie C910 @ 1.848 GHz`, `16 GB` RAM, `Linux 5.10.113-scw1`, `isa: rv64imafdcsu`, `vector_disabled_in_kernel = true`, ephemeral 1-job-per-pod isolation).
- **Installed App:** `RISE RISC-V Runners` on org **`a-rk-on`** (`installation_id = 200155076`).
- **Live Workflow (`Arkon v1.0.31`):** `https://github.com/a-rk-on/arkon/actions/workflows/riscv64.yml` (`runs-on: ubuntu-24.04-riscv`, triggers on `push` / `pull_request` / `workflow_dispatch`).
- **Verified Green Physical Run:** **`https://github.com/a-rk-on/arkon/actions/runs/53184755812`** — **`completed / success` across all 9 steps** (native `C11 -Wall -Wextra -Werror` + `cargo build --release --locked`, full-ELF `0-FP` gate, **`16/16`** Default-DENY RISC-V `0-MUL` kernels, **`15/15`** `0`-bit cross-ISA parity, native `riscv64` `OMRI v1.3.2` `determinism_sha256`, and `arkond-linux-riscv64-silicon` artifact upload).
- **Re-check / Monitor Locally:**
  ```powershell
  python -B scripts/300_physical_riscv64_rise_runner_and_verifier.py --wait-gh-ci
  ```

---

## 2. Channel A2 — RISE RISC-V MCP Direct Bare-Metal SSH (`mcp/rise_riscv_mcp.py`, 0-Waitlist!)

In addition to GitHub Actions, RISE exposes an official remote MCP server (`https://riseriscvrunnerappqdvknz9s-mcp.functions.fnc.fr-par.scw.cloud/mcp`, docs: `https://ci.riseproject.dev/docs/mcp.html`) that allocates **ephemeral bare-metal `scaleway/scaleway-em-rv1` (`TH1520` `4× C910`, `16 GB` RAM) containers with direct interactive OpenSSH (`runner@<pod>`) for up to 4 hours** to any GitHub user (`0` waitlist, `0` approval delay):

1. **One-time GitHub OAuth PKCE sign-in (opens browser, stores refresh token in `~/.config/rise-riscv-mcp/auth.json`):**
   ```powershell
   python -B mcp/rise_riscv_mcp.py --login
   ```
2. **Autonomous bare-metal SSH build, `0-FP`/`0-MUL` ELF audit, `15/15` `0`-bit parity, native `riscv64` `OMRI v1.3.2` (`NR-26 #2`), and `C910` benchmark (`NR-26 #1`) with automatic `release` (`0` orphan machines, `0` writes to `~/.ssh/`):**
   ```powershell
   python -B scripts/300_physical_riscv64_rise_runner_and_verifier.py --run-mcp-ssh
   ```

### Live Submission Log (`2027-01-02`)
- **A (`RISE SpacemiT K1 / K3` GitHub Issue):** **SUBMITTED** — `https://github.com/riseproject-dev/riscv-runner/issues/185` (org `a-rk-on`).
- **B (`GCC Compile Farm` — `cfarm95` `SpacemiT K1` + `cfarm94` `VisionFive 2`):** **SUBMITTED** — awaiting manual moderation review.
- **C1 (`Cloud-V Bare-Metal SSH` — `Milk-V Jupiter 2` / `SpacemiT K3` `RVA23 + RVV 1.0`, `14 days`):** Dedicated SSH keypair generated outside git; awaiting email confirmation.
- **C2 (`RISC-V Developer Boards Program`):** `Banana Pi F3` listed under *Inactive Programs*; `Orange Pi RV2` currently listed *on hold*; draft saved.

### Submitted Text for `SpacemiT K1` (`RVV 1.0`) / `SpacemiT K3` (`RVA23`) Quota on RISE MCP (`riseproject-dev/riscv-runner#185`)
RISE's MCP control-plane also hosts `spacemit-k1` (`RVA22 + ratified RVV 1.0`) and `spacemit-k3` (`RVA23`) boards granted per GitHub account via `https://github.com/riseproject-dev/riscv-runner/issues`:

```text
Title: [Board Request] SpacemiT K1 (RVV 1.0) access for Arkon (Apache-2.0 zero-float / 0-MUL Rust+C11 engine)

Hello RISE team,

Thank you for building RISE RISC-V Runners and the remote MCP allocation service!
We maintain Arkon (`arkond`, https://github.com/a-rk-on/arkon, Apache-2.0; Zenodo Software DOI: https://doi.org/10.5281/zenodo.25875894, Note #27: https://doi.org/10.5281/zenodo.25875165, Note #26: https://doi.org/10.5281/zenodo.25852353), a zero-dependency Rust + 11-module ISO C11 integer inference runtime (`0` floating-point instructions in the linked `glibc` ELF and all `11/11` C11 modules under `musl`) featuring `19/19` audited `0-MUL` RISC-V kernels — including runtime-dispatched ratified RVV 1.0 (`vrgather.vv` + `vwaddu.wv` + `vsra.vv` + `T2` dense-64/power kernels for Mosaic 2x2 and `vzext.vf2` + `vnsrl.wi` + `vrsub.vi` for ARKTPN01 1.60 bpw Base-3 GEMM) plus RVV 1.0 `INT4 g32` LM-head (`vlse16.v` + `vwmul.vv`) gated via `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`).

Our RV64GC scalar path is already green on physical `scaleway/scaleway-em-rv1` (`TH1520`, `4× C910 @ 1.848 GHz`) via BOTH RISE GitHub Actions (https://github.com/a-rk-on/arkon/actions/runs/53184755812 — all 9 steps `success`, including native `OMRI v1.3.2` determinism) AND live RISE MCP bare-metal benchmarks (`v1.0.33` `glibc` + static zero-libc `musl` `0 NEEDED` libs: `1.32 ms` `ARKPWR02` `mmap` cold boot, `1.87×` `4T` `RVWMO` Conflict-DAG scaling, `3.77 ms/tok` `ARKTPN01` `M=8`, `15/15` `0`-bit digests, `rvwmo_stress_ok = true`). We would love to request MCP board access to `spacemit-k1` (and/or `spacemit-k3` when available) for our GitHub account to benchmark our VLEN-agnostic ratified RVV 1.0 `0-MUL` kernels and cross-ISA `0`-bit determinism on physical RVV 1.0 silicon.

GitHub Account / Org: <YOUR_GITHUB_LOGIN> (org: https://github.com/a-rk-on)
ORCID: https://orcid.org/0009-0004-8539-6661
```

---

## 3. GCC Compile Farm (`cfarm95` SpacemiT K1 `RVA22 + RVV 1.0` & `cfarm94` VisionFive 2 `U74`)

- **Application URL:** `https://portal.cfarm.net/users/new/`
- **Target Machines:**
  - **`cfarm95`**: Banana Pi `BPI-F3` (`SpacemiT K1`, `8× X60`, **`RVA22U64 + ratified RVV 1.0` `VLEN=256`**, `16 GB` RAM, Debian 13).
  - **`cfarm94`**: StarFive `VisionFive 2` (`JH7110`, `4× SiFive U74`, `RV64GC`, `8 GB` RAM, Alpine musl).

### Ready-to-Paste Application Text (`Project Description & Justification`)

```text
Project: Arkon (arkond v1.0.31 + OMRI v1.3.2) — Apache-2.0 Zero-Float Integer Q14.18 & 0-MUL Recurrent Inference Engine
Repository: https://github.com/a-rk-on/arkon
License: Apache-2.0 (100% Free / Open-Source Software)
ORCID: https://orcid.org/0009-0004-8539-6661
Zenodo DOIs: https://doi.org/10.5281/zenodo.25875894 (Arkon v1.0.31 Software), https://doi.org/10.5281/zenodo.25875165 (Note #27: ARKTPN01 RVV 1.0/SWAR & Physical RISE TH1520 CI), https://doi.org/10.5281/zenodo.25852353 (Note #26)
Verified Physical TH1520 Results: https://github.com/a-rk-on/arkon/actions/runs/53184755812 (all 9 steps green: 0-FP ELF, 0-MUL kernels, 15/15 0-bit parity, native OMRI v1.3.2) + live v1.0.33 bare-metal TH1520 MCP benchmark (`glibc` & static `musl` 0-NEEDED: 1.32 ms ARKPWR02 mmap cold boot, 1.87x 4T RVWMO Conflict-DAG scaling, 19/19 audited RV64 0-MUL kernels)

We develop Arkon (`arkond`), an Apache-2.0 zero-dependency Rust + 11-module ISO C11 inference and mechanistic tomography engine built strictly on fixed-point integer arithmetic (Q14.18 / Q8.24) and multiplication-free (`0-MUL`) Base-9 shift-add / byte-table kernels, verified by a full-ELF disassembly gate to emit zero floating-point instructions across x86_64 (AVX2), ARM64 (NEON), and RISC-V 64 (RV64GC + ratified RVV 1.0).

We request SSH access to GCC Compile Farm RISC-V machines — specifically cfarm95 (SpacemiT K1, 8x X60, RVA22 + ratified RVV 1.0, VLEN=256, Debian 13) and cfarm94 (StarFive VisionFive 2, JH7110 4x U74, RV64GC, Alpine musl) — to:
1. Validate bit-exact (`0` differing bits across all 15 cryptographic SHA-256 / FNV-1a64 state and output digests) cross-ISA execution between x86_64, ARM64, in-order RV64GC (U74), and out-of-order RVA22 + RVV 1.0 (X60) under the weak RVWMO memory model.
2. Benchmark and tune our VLEN-agnostic ratified RVV 1.0 `vrgather.vv + vwaddu.wv` multiplication-free kernels and runtime `riscv_hwprobe` (`RISCV_HWPROBE_IMA_V`) dispatch on physical 256-bit RVV 1.0 silicon (cfarm95) alongside strict-alignment (`-mstrict-align`) musl builds (cfarm94).
3. Publish reproducible open-source benchmark notes and upstream any GCC/binutils RVV 1.0 codegen findings.
```

---

## 4. Cloud-V Interactive Bare-Metal SSH (`10xEngineers` / `RISE` / `RISC-V International`)

- **Application URL:** `https://cloud-v.co/ssh-access`

### Ready-to-Paste Application Text

```text
Project Name: Arkon (arkond v1.0.31 + Open LLM MRI v1.3.2)
Open-Source Repository: https://github.com/a-rk-on/arkon (Apache-2.0 License)
Author ORCID: https://orcid.org/0009-0004-8539-6661
Archived Releases & RISC-V Technical Notes: https://doi.org/10.5281/zenodo.25875894 , https://doi.org/10.5281/zenodo.25875165 , https://doi.org/10.5281/zenodo.25852353
Green Physical TH1520 CI Run: https://github.com/a-rk-on/arkon/actions/runs/53184755812

Use Case:
Arkon (`arkond`) is an open-source (Apache-2.0), zero-external-crate Rust + 11-module C11 integer inference engine (Q14.18 fixed-point + `0-MUL` Base-9 table/shift kernels) designed for bit-exact cross-ISA determinism (`0` floating-point opcodes in the linked ELF across x86_64, ARM64, and RISC-V 64) on low-memory edge boards via 64 KiB page-aligned `mmap` containers (`ARKPWR02`/`ARKPWR04`).

We request bare-metal SSH access on Cloud-V physical RISC-V boards (RV64GC and RVV 1.0 platforms) to run interactive multi-threaded RVWMO lock-free thread-pool stress tests, `mmap`/`madvise(MADV_DONTNEED)` resident-memory profiling, and hardware cycle-counter (`rdcycle`) latency benchmarks of our RV64GC scalar and ratified RVV 1.0 `vrgather.vv` `0-MUL` kernels for an open Zenodo technical report.
```

---

## 5. RISC-V Developer Boards Program (Physical Board Shipped Free for Open-Source Monthly Reports)

- **Application URL:** `https://riscv.org/developers/boards/`
- **Recommended Target Board Choice:** `SpacemiT K1` (`Banana Pi BPI-F3` / `Milk-V Jupiter`, `8× X60`, `RVA22 + ratified RVV 1.0`, `16 GB` RAM).

### Ready-to-Paste Application Text

```text
Project Title: Native Zero-Float Q14.18 & Multiplication-Free RVV 1.0 Inference on Edge RISC-V Silicon (Arkon / arkond)
Repository & License: https://github.com/a-rk-on/arkon (Apache-2.0)
ORCID & Publication Track Record: https://orcid.org/0009-0004-8539-6661 (27 open-access Zenodo technical notes & archived software releases; RISC-V Note #27 DOI: https://doi.org/10.5281/zenodo.25875165 , Note #26 DOI: https://doi.org/10.5281/zenodo.25852353 , Software v1.0.31 DOI: https://doi.org/10.5281/zenodo.25875894 , Green TH1520 CI: https://github.com/a-rk-on/arkon/actions/runs/53184755812)

Project Summary & Monthly Reporting Plan:
Arkon (`arkond`) is an Apache-2.0 Rust + C11 deterministic neural inference runtime that eliminates all IEEE-754 floating-point instructions (`0-FP` verified by automated ELF disassembly gates across 398,253 riscv64 disassembly lines and 16/16 audited `0-MUL` kernels) and replaces dense matrix multiplications with multiplication-free (`0-MUL`) Base-9 byte-plane table lookups (`vrgather.vv` + `vwaddu.wv` on ratified RVV 1.0; strict-aligned scalar fallback on RV64GC) and Base-3 1.60 bpw panel GEMM (`ARKTPN01`) over 64 KiB page-aligned `mmap` model containers.

With a physical RVA22 + RVV 1.0 developer board (e.g., SpacemiT K1 / Milk-V Jupiter / BPI-F3, 16 GB RAM), we will:
- Month 1: Publish a complete bare-metal RV64GC vs. RVV 1.0 (`VLEN=256`) throughput, resident-RAM (`mmap`), and cross-ISA `0`-bit determinism benchmark comparing physical RISC-V X60 cores directly against ARM64 (Snapdragon 7c / Oryon) and x86_64 (AVX2).
- Month 2: Optimize multi-core RVWMO atomic work-stealing and L1/L2 cache-tile sizing for 8-core X60 clusters, plus native `ARKTPN01` RVV 1.0 ternary GEMM kernels and `OMRI` mechanistic diagnostic suite packaging for `riscv64-linux-gnu`.
- Month 3: Release pre-built, zero-dependency static `arkond-linux-riscv64` binaries and reproducible open-access benchmark reports (Zenodo DOI + GitHub releases) for the RISC-V developer community.
```
