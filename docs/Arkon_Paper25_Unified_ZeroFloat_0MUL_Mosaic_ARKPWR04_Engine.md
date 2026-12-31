# Consolidating 32 Checkpoints (`r29..r60`) into Unified Zero-Float / `0-MUL` `arkond v1.0.29`: 11-Module C11 Integration, `VROOOM`-Adapted Scheduling & `--mmap`, `ARKPWR04` (`4-in-13` + Block-32 `INT4` Embeddings + Un-Padded `t=0` SFT), `40.80 tok/s` on Snapdragon X Oryon, and Clean-Room `Mode 3` Brick Forensics

**Arkon `v1.0.29` — Engineering Technical Note / Preprint #25**  
**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661))  
**Date:** `2026-12-31` · **License:** `Apache-2.0`  
**Follows:** Software `v1.0.28` ([`10.5281/zenodo.25566470`](https://doi.org/10.5281/zenodo.25566470), Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857)) · Note / Preprint #24 ([`10.5281/zenodo.25567511`](https://doi.org/10.5281/zenodo.25567511), Concept [`10.5281/zenodo.25567510`](https://doi.org/10.5281/zenodo.25567510)) · Note #23 ([`10.5281/zenodo.25559440`](https://doi.org/10.5281/zenodo.25559440)) · Preprint #8 ([`10.5281/zenodo.25408520`](https://doi.org/10.5281/zenodo.25408520))  
**Honest Status:** **Self-deposited CERN Zenodo engineering technical note / preprint** (multi-vendor 9-model LLM Consilium audited; **not peer-reviewed by an academic journal or conference**; staged locally with `published_externally = false` in `r1029` during pre-deposition freeze audit). To avoid package-registry churn and omit reverted lab trials (`r59 eo_sdot`), this single **`Arkon v1.0.29`** release package consolidates **32 internal development checkpoints (`r29..r60` / `arkond v3.0 -> v4.0`, internally tagged `1.0.29..1.0.60` during lab iteration)** and links **all `11` zero-float ISO C11 modules** directly into the zero-crate Rust `arkond` binary.

---

## Abstract

In `Arkon v1.0.28` (Note #24), the released Rust `arkond` daemon linked only `3` C11 modules (`hal_q14_18.c`, `hal_openset_panel_q14_18.c`, `hal_unhobblex_dag_q14_18.c`), while our `1.49B` bilateral `0-MUL` `Arkon-Mosaic 2x2` runtime (`Hemisphere-L 750M` + `Hemisphere-R 750M` + `Corpus Callosum` + sovereign bricks `B1..B10`) ran through a separate Windows-only Python/`ctypes` DLL with `float` wrapper stages (`load_seconds = 1,598.05 s`) whose multi-brick `Mode 3` decode under `pagefile.sys` thrashing collapsed to `9,291.38 ms/tok` (`0.11 tok/s`; `5,042.98 ms/tok` on 3-step `Mode 3`) — **`21.33×`** slower than non-swapping `Mode 1` decode (`435.51 ms/tok`, `2.30 tok/s`), with `O(1)` `savepoint` ballooning **`44.67×`** (`17.592 -> 785.868 ms`) on a 4 GB Snapdragon 7c laptop (`r1`).

Across `7` immutable JSON reports (`r1`–`r6` + `r1029`), **`Arkon v1.0.29`** consolidates 32 internal engine/container/adapter checkpoints (`r29..r60`) into one zero-Python, zero-external-crate `Rust + 11-Module ISO C11` `Q14.18` runtime:
1. **11-Module Zero-Float / `0-MUL` Unification, `VROOOM`-Adapted Systems & ARM64 `CASAL` Fix (`r1`, `r3`, `r1029`):** Clean-room C11/Rust adaptations of `6/6` systems mechanisms from `google/vrooom v0.1.0` (`128 B`-padded Dekker `SeqCst` + `wake_n` pool, `64 KiB` `DiscardVirtualMemory`/`MADV_DONTNEED` `SharedCachePool64K` [`256 KiB` discard] + `PAGE_READONLY --mmap` `ARKPWR02` [`384 KiB` inactive brick discard] + `T_chunk = 32`, fallible `"No-OOM"` arena + lock-free generational `SlotPool<T>`, `128 KiB` 64B-aligned direct-threaded `TokenChunk`, per-worker L1 scratchpads + `AVX2` `0-MUL` twins, and built-in `--self-test-all` + default-deny `--audit-disasm`) remove the `~1,048 MiB` dirty-heap weight unpack (`mmap` cold boot `< 25 ms` and `Mode 1`/`Mode 3` `--mmap` smoke verified on the `3,686 MiB` Snapdragon 7c host in `r1`, `r3`), and cut `1.07 GiB` (`1093.56 MiB`, `1,146,676,016 B`) `mmap` open on Snapdragon X Oryon (`X126100`, 8 cores, `15.61 GiB` RAM, NVMe, `Balanced`) to **`5.017 ms` cold / `0.671 ms` warm**. Replacing MSVC ARM64 `InterlockedCompareExchange` (`CASAL`) polling with shared-read `__ldar32`/`__ldar64` (`ldar = 14 -> 21, casal = 0`) plus 16-matrix brick bundling sped up `8T Mode 2` decode **`2.63×`** (`284.444 -> 108.118 ms`) and `8T Mode 3` **`2.44×`** (`239.494 -> 98.010 ms`).
2. **`+0x800000` 3-Plane `0-MUL` `NEON TBL` / `AVX2 vpshufb`, `wide256`, `s_work int16` & `Zero-Replay` (`r2`):** Eliminating the 4th sign plane (`100.0%` `bias3_ok` across `1,600` real activation groups and `1,615,872,320` Base-9 weights, Shannon entropy `3.08918 bpw`) accelerated Oryon `8T Power-GEMM` to **`181 µs`** (**`24.50×`** vs `1T` scalar `4,435 µs`). Aligning sparse outputs to `128`-column `wide256` lifted `64 B` DRAM line skipping to **`83.843%` / `74.406%` / `50.593%`** (`Mode 1` `8T`: `-12.86%`); optional `s_work int16` compressed recurrent state **`1.99×`** (`33.42 -> 16.77 MB`, `-13.71%` WKV time, `48/48` & `60/60` exact token match); and `Zero-Replay verify_draft_k` reduced `K=8` `a=4/8` speculative rollback overhead to **`+10.73 ms`** (**`11.92×`** faster than `127.87 ms` `pf4`).
3. **Directed-Causal `Gen-3..3.2`, Bijective `4-in-13` `pack13`, Block-32 `INT4` Embeddings & Un-Padded `t=0` SFT (`r3`–`r4`):** Setting `gamma_r2l = 0` lifted `L` `Passkey N=60 @ 2048` from `90.0% -> 100.0%` and guaranteed **`0`-bit `Mode 1E == Mode 1` `hL + hR` parity** under cross-turn `Lazy-R` (`512` tokens). Lossless `4-in-13` (`3.25 bpw`, `9^4 <= 2^13`, `0`-bit roundtrip `SHA-256 = 06584b2b...`) plus fused GP-to-SIMD `pack13` kernels saved `-143.81 MiB`, while block-32 `INT4` tied embeddings (`emb_i4_g32`, **`1.88×`** less LM Head traffic, `100%` Rust==Python `89,128,960 B` `SHA-256` match) and un-padded `t=0` SFT shrank the `1.49B` container by **`26.68%`** (`1,146.68 -> 840.72 MB` / **`801.77 MiB`** `flags=2027`) and sped up `Turn-1 Cold` `Mode 3` by **`6.28×`** (`12,570.10 -> 2,000.82 ms`).
4. **Win11 QoS + Small-Bundle Cap, `-63` L1d Barrier Fusion (`40.80 tok/s`) & Clean-Room `Mode 3` Brick Forensics (`r5`–`r6`, `r1029`):** Zero-FP microsecond stage profiling exposed a Windows 11 ARM64 `8T` slowdown (`P2-pre`: `8T` `36.77 ms/tok` > `4T` `31.45 ms/tok`); combining `ABOVE_NORMAL_PRIORITY_CLASS` + `ProcessPowerThrottling` OFF with a `<=4T` small-bundle cap (`P2-post`, `lm_head = 1.356 ms/tok` = **`65.73 GB/s` / `61.22 GiB/s`**) plus `-63` stack L1d-fused brick barriers/tok (`P3`, `tm_brick` `-13.09%` from raw `239,730 -> 208,346 µs` over `62` steps; `P3` `lm_head` `1.479 ms/tok`) reached **`40.80 tok/s`** (`24.509 ms/tok`, `speed_aligned64 1771`; **`2.07×`** over `v3.6` `Mode 1` and **`9.71×`** on `Mode 3` at **`40.54 tok/s`**) and **`37.44 tok/s`** (`26.706 ms/tok`) on `compact 2027` (`0` GPU, `0` NPU, `0` FP, `0-MUL` Base-9 trunk). Disjoint `Gen-4` `B7/B8` ablations (`V17`–`V20`) showed `V19`'s `40.0%–60.0%` Russian refusal leakage occurred in `Mode 3` (where `B5/B6` are gated off, `g_v3 = 0`) while `ctrl_zero_spine` had `0/10` leaks; clean-room `V20` `B7/B8` training (`0` `GEN2_V13` `15/16`-abstention inheritance, `1,020` hard-IT plans) observed **`0.0%` refusal leaks (`0/10` arm; `0/40` across 4 trained arms; `0/50` incl. control)** with `B5/B6` `7/7` `100.000%` bit-exact, while disclosing open-plan `sem_ok = 2/10` alongside `Gen-3.2 step0_base` `en_edu val_256 PPL = 143.54` (`r4`). All 3 staged `arkond v1.0.29` binaries pass **`15/15` `0`-bit cross-ISA parity**, `0` FP (`x86_64` & `aarch64` full ELFs + `11/11` MSVC ARM64 `.obj`), and `17/17` ARM64 & `15/15` `x86_64` Base-9 hot-path `0-MUL` allowlist gates.

---

## 1. Prior Art, Consolidation Rationale & Architectural Scope

- **Why One Consolidated `v1.0.29` Release Instead of 32 Micro-Releases:** Between `2026-12-28` and `2026-12-31`, `arkond` underwent 32 atomic lab iterations (`r29..r60`, internally built as `1.0.29..1.0.60`). Publishing 32 separate tags across CERN Zenodo, `crates.io`, and PyPI would create archival noise and include superseded intermediate experiments (such as `r59` `eo_sdot`, which reduced `SSE-48` throughput to `0.43×` [`-56.80%`] of `r58` and was reverted in `r60`). We therefore ship the verified superset as **`Arkon v1.0.29`** while documenting all 4 phases and negative results (`NR-25 #1..#7`) transparently.
- **Prior Art & Attribution:**
  1. **`google/vrooom v0.1.0`** ([GitHub](https://github.com/google/vrooom/releases/tag/v0.1.0), `Apache-2.0`, 64-bit CPU software Vulkan 1.4 ICD): we do **not** link `vrooom`, `Cranelift`, or `fearless_simd`; instead, we re-implemented six of its systems patterns (`128 B`-aligned Dekker `SeqCst` + `wake_n`, `64 KiB` VA-tagged page discard, fallible `"No-OOM"` generational `SlotPool`, `64 B`-aligned direct-threaded `TokenChunk`, per-worker L1 scratchpads, and coupled `Fast-Path == Scalar` + positive-allowlist disassembly gates) in zero-crate Rust and zero-float ISO C11.
  2. **Bo Peng (`BlinkDL`) & the RWKV Project** (`RWKV-7` [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456), `RWKV-8 ROSA`, `Apache-2.0`); **LUT-GEMM prior art** (`T-MAC`, `llama.cpp` `vpshufb`/`TBL` lookup kernels — our `+0x800000`-biased 3-plane kernel is an engineering specialization for symmetric Base-9 dyadic weights `w in {0, +-2^{0..-3}}`, not a claim of inventing LUT-GEMM); and public SFT corpora (`IlyaGusev/saiga_scored`, `yahma/alpaca-cleaned`, `databricks/databricks-dolly-15k`) used in `Gen-4.1..4.3` `B7/B8` diagnostics.
- **11-Module Linked Scope vs. Note #24:** Unlike `v1.0.28` (`3` linked C11 files), `arkond v1.0.29` compiles and statically links **all `11` zero-float C11 translation units** via `build.rs` (`GNU gcc/clang + ar` and native `MSVC cl.exe + lib.exe`): `hal_q14_18.c`, `hal_openset_panel_q14_18.c`, `hal_unhobblex_dag_q14_18.c` (upgraded with portable zero-float `{uint64_t lo; int64_t hi;}` 128-bit arithmetic on MSVC `#else` so `__int128` is no longer required), `hal_hnet_dc_q14_18.c`, `hal_ternary_wval_sparse_q14_18.c`, `hal_int34_sym_bitplane_q14_18.c`, `hal_jacobi_unit_v12.c`, `hal_diloco_moe_merge_q18.c`, `hal_net2arkon_growth_q18.c`, `arkond_int34_ar.c`, and `arkond_mosaic_q18.c`. *(Windows PE disclosure: all `11/11` MSVC ARM64 `.obj` files have `0` FP instructions across `95,329` instructions; statically linking `+crt-static` embeds standard Microsoft `libucrt.lib` startup code in the `.exe` tail so `VCRUNTIME140.dll` is not required on clean Windows 11 ARM64 hosts, whereas both Linux `x86_64` and `aarch64` stripped ELFs contain `0` FP instructions across the entire binary.)*

---

## 2. Phase 1 (`r29..r40`): `6/6` `VROOOM` Systems Adaptations, `ARKPWR02 --mmap` & Fixing the ARM64 `CASAL` Storm (`r1`)

In the pre-`v3.0` DLL+Python runner on 4 GB Snapdragon 7c (`r1`), unpacking Base-9 weights into `~1,048 MiB` of dirty anonymous heap plus an unchunked `ARK_MAX_PREFILL = 512` workspace (`~180 MiB`) triggered severe `pagefile.sys` thrashing on multi-brick `Mode 3` (`9,291.38 ms/tok`, `0.11 tok/s`; `5,042.98 ms/tok` on 3-step `Mode 3` — **`21.33×`** slower than non-swapping `Mode 1` at `435.51 ms/tok`, with `savepoint` ballooning `17.592 -> 785.868 ms`). Implementing pre-tiled `64 B`/`64 KiB`-aligned **`ARKPWR02`** (`1,146,676,016 B` = `1093.56 MiB` / `1.07 GiB`, `PAGE_READONLY --mmap`), `T_chunk = 32` (`~10.8 MiB` workspace), `SharedCachePool64K` (`256 KiB` self-test page discard), and `DiscardVirtualMemory` / `madvise(MADV_DONTNEED)` on inactive bricks (`384 KiB` mini across all 4 platforms after `4 KiB` alignment in `r3`; `27.9–111.6 MiB` full `1.49B`) eliminated dirty-heap weight allocation (`mmap` cold boot `< 25 ms` and `Mode 1`/`Mode 3` `--mmap` verified on the `3,686 MiB` Snapdragon 7c host in `r1`, `r3`) and reduced cold `mmap` open on physical **Snapdragon X `X126100` Oryon** (`8` cores, `15.61 GiB` RAM, NVMe, `Balanced`) to **`5.017 ms`** and warm open to **`0.671 ms`**.

| Metric (`1.49B Gen-2 ARKPWR02`, `X126100` Oryon `Balanced`) | `v3.6` `8T` (`CASAL` spin) | `v3.6` `4T` | **`v3.8` `8T` (`__ldar` + `bundle16`)** | `8T` Ratio (`v3.6 / v3.8`) | `8T n_rep=3 state_fnv64` (`0`-bit == `x86_64`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Mode 0` `DECODE_T1` (`ms/tok`) | `52.868` | `77.019` | `64.074`* | `0.83×`* | `7beabe70240b30fe` |
| `Mode 1` `DECODE_T1` (`ms/tok`) | `50.782` | `74.066` | `53.600`* | `0.95×`* | `93d3d316f4f69b7a` |
| **`Mode 2` `DECODE_T1` (`ms/tok`)** | `284.444` (`3.52 t/s`) | `95.183` | **`108.118`** (`9.25 t/s`) | **`2.63×`** | `e65dabf6893844f1` |
| **`Mode 3` `DECODE_T1` (`ms/tok`)** | `239.494` (`4.18 t/s`) | `83.614` | **`98.010`** (`10.20 t/s`) | **`2.44×`** | `5e2ea5925e28ad0e` |
| `Mode 3` `PREFILL_T32` (`ms`) | `2,410.018` | `2,082.249` | **`2,116.452`** | `1.14×` | `64d379a83f637084` (`PF4`) |

*\*Note:* `v3.6` `gen2_bench_8t` used `n_rep=3` (`v3.6` `4T` used `n_rep=2`; `v3.8` `gen2_parity_8t` at matched `n_rep=3` gave `56.849 / 56.951 / 115.823 / 98.037 ms` with identical `state_fnv64`), whereas `v3.8` `equal_sweep_n6` used matched `n_rep=6, warmup=3` across `1T/4T/8T` (`r1`). Root cause of the `v3.6` `4T > 8T` inversion: MSVC ARM64 `InterlockedCompareExchange` emitted write-exclusive **`CASAL`** inside worker spin-wait, causing cross-cluster cache-line invalidation storms across the two 4-core Oryon clusters; switching to shared-read `__ldar32`/`__ldar64` (`worker_loop_ldar_count = 14` in `v3.8`, `21` in `v3.20`; `casal_ldaxr_count = 0`) and merging brick dispatches (`ARKM_BUNDLE_MAX_MATS = 16`, `504 -> 126` barriers/tok in `Mode 2`) eliminated the storm without altering model architecture.

---

## 3. Phase 2 (`r41..r53`): `+0x800000` 3-Plane `0-MUL` `TBL`/`vpshufb`, Structural Probe, `wide256`, `s_work int16` & `Zero-Replay` (`r2`)

1. **`+0x800000` 3-Plane `0-MUL` `NEON TBL` & `AVX2 vpshufb` (`v3.11`):** For activation block sums `xu in [-8388607, +8388607]` (**`100.0%` hit rate** across `1,600` real high-channel groups in `r2.gen2_149b_structural_probe.tbl3_real_hc`), adding `+0x800000` per active nibble removes the 4th sign byte-plane and subtracts `(uint32_t)na << 23` once during `4×4` SIMD transpose flush (`xu == -8388608` falls back bit-exactly to 4-plane `TBL`). Combined with compact `48 B` LUT builders (`running pointers`, `0` `smaddl`/`madd` addressing), 1-barrier `LoRA-5`, and runtime `u2` vs `sp` auto-calibration (`use_tbl3_sp = 0` selected on both Snapdragon 7c and Oryon), Oryon `8T Power-GEMM` dropped to **`181 µs`** (**`24.50×`** vs `1T` scalar `4,435 µs`), `Mode 1` `8T` decode dropped `53.600 -> 32.098 ms` (**`1.67×`**, `31.15 tok/s`), and `Mode 2` `8T` dropped `108.118 -> 45.207 ms` (**`2.39×`**; `Mode 3`: `36.415 ms`, `27.46 tok/s`).
2. **`1.49B Gen-2` Structural Probe (`1,615,872,320` Base-9 weights, `807.94 MB`, `0` invalid nibbles):** Global 9-symbol histogram Shannon entropy is **`3.08918 bpw`** (`3.08917573 bpw`, `12.1913%` zeros; global histogram lower bound `623,964,194 B`, category-conditioned lower bound `623,964,194 B`; `4-in-13` achieves `656,448,130 B`), and `798,661 / 798,661` scale blocks satisfy `alpha_sh in [0..5]`. On real `L0..L20` activations, widening output tiles from `32` to `128` columns (`128 B/u`, 1 Oryon cache-line pair, **`0 B` file growth**) raises `64 B` DRAM cache-line skipping from `56.217% -> 83.843%` (`W_ffn_sh_out`), `40.465% -> 74.406%` (`W_exp_out`), and `6.608% -> 50.593%` (`br_W_out`). Enabling `ARKPWR03_FLAG_WIDE256_OUT` (`flags=107`, `1,070,154,352 B` = `1020.58 MiB`) cut Oryon `8T Mode 1` from `29,465 -> 25,676 µs` (**`-12.86%`**) with `0`-bit parity (`v315 == v319`).
3. **Optional `s_work int16` (`--swork-i16`) & `1-Pass T=2` + `Zero-Replay verify_draft_k`:** Storing `53,760` `[H, N=64]` WKV-7 state rows as `int16 + uint8_t rsh` (`rows_sh_over16 = 0`, probe `rel_rmse = 0.00537%`) shrinks active state from `33,423,360` to **`16,765,440 B`** (**`1.99×`**), cutting 21-layer NEON WKV-7 from `2,946 -> 2,542 µs` (**`-13.71%`**) with `48/48` (`Mode 1`) and `60/60` (`Mode 2`) identical output token IDs (`r2.v3_20_swork_i16`). Adding `1-pass T=2` `NEON`/`AVX2` kernels (`PF32 Mode 0`: `706.05 -> 645.19 ms`) and transient `Zero-Replay` WKV-only state rollback reduced `K=8` partial-accept (`a=4/8`) rollback cost to **`+10.73 ms`** (`270.80 - 260.07 ms`) vs `127.87 ms` `pf4` re-prefill (**`11.92×`** faster rollback; `0`-bit exact vs non-speculative `d7efe32d2c3fb18a`).

---

## 4. Phase 3 (`r54..r59`): Directed-Causal `Gen-3..3.2`, Bijective `4-in-13` `pack13`, `emb_i4_g32` & Un-Padded `t=0` SFT (`r3`–`r4`)

- **Directed-Causal `Gen-3` (`gamma_r2l = [0,0,0,0]`) & Cross-Turn `Lazy-R` (`r3`):** Zeroing the weak `R -> L` bridge (`||r2l||/||xL|| = 0.15%–0.98%` in `r2.gen2_149b_structural_probe.callosum_r2l_norm_ratio`) and running `240` TBPTT QAT steps on `Tesla T4` improved `val1024_tbptt` Arm-6 PPL (`37.899 -> 37.572`, `L`: `41.086 -> 40.459`) and lifted BPE-aligned `Passkey N=60 @ 2048` on `Hemisphere-L` from **`90.0% -> 100.0%`** (`R = 100.0%`, `Arm 6 = 100.0%`). Because `hL` no longer depends on `hR`, Dual-Criterion `Mode 1E` (`hi_conf = -0.25 nats`, `margin = +2.25 nats`, `213/213 = 100.0%` calibration match) defers `Hemisphere-R` across turns (`ARKM_MAX_RPEND = 512`) while preserving **`0`-bit `hL + hR` identity** vs full `Mode 1` upon `sync_r`. Phase 3A also fixed `4 KiB`-page Linux `madvise` (`384 KiB` discard on all 4 platforms), added `O(1)` ring-buffer `CausalRosa256State`, and hardened OpenAI `/v1/chat/completions` (`messages[]`, constant-time `--api-key` `HTTP 401`, `--dir` sandbox `HTTP 403`).
- **Bijective `4-in-13` (`3.25 bpw`) + Register-Direct `pack13` `0-MUL` Kernels (`r3`):** Packing 4 Base-9 weights (`9^4 = 6,561 <= 8,192 = 2^13`) into `13` bits (`16 B -> 13 B` per 32-weight row) shrank `Gen-3` from `1,070,154,352` to **`919,360,368 B`** (`876.77 MiB`, **`-143.81 MiB` / `-14.09%`** total container, `-18.75%` `w_tiles`). Repacking `flags=491 -> flags=107` restored all `1,070,154,352 B` with **bit-identical `SHA-256 = 06584b2b927c036d64e9d9d54e63ca77a742eff61ecc6747bce8bd06bddc55fd`**, and 4 fused `pack13 -> NEON TBL / AVX2 vpshufb` `0-MUL` kernels eliminated intermediate L1d unpack stores.
- **Block-32 `INT4` Tied Embeddings (`emb_i4_g32`) & Un-Padded `t=0` SFT (`r4`):** Replacing `emb_i8 [65536, 1280]` per hemisphere with packed signed nibbles `emb_i4_pack [65536, 640]` + `uint8_t qstep [65536, 40]` (`qstep in [2..20]`) saved another `-78,643,200 B` (`-75.00 MiB`), reaching **`840,717,168 B` (`801.77 MiB`, `flags=2027`, `-26.68%` vs `ARKPWR02`)** and **`991,511,152 B` (`945.58 MiB`, `flags=1771` `speed_aligned64`)**, cutting 2-hemisphere LM Head reads **`1.88×`** (`167.77 -> 89.13 MB`) with `100.0%` bit-exact `SHA-256` parity between Rust `pack-arkpwr3 --emb-i4` and Python GPU QAT (`Gen-3.2` `240`-step QAT `composite_ce = 3.645453` vs `Gen-3 emb_i8` `3.636799`, `+0.008654` nats; `Passkey N=60 = 100.0%`). Training `B5/B6` and `B7/B8` un-padded at `t = 0` (`0` leading `pad_id=10`, `0 B` `s_pad_t` RAM) sped up Oryon `Turn-1 Cold` `Mode 1E` **`2.33×`** (`3,587.42 -> 1,538.50 ms`) and `Mode 3` **`6.28×`** (`12,570.10 -> 2,000.82 ms` on `1771`; **`5.86×`** at `2,143.53 ms` on `2027`).

---

## 5. Phase 4 (`r60`): Win11 EcoQoS Un-Parking, `-63` L1d Barrier Fusion (`40.80 tok/s`), Clean-Room `Mode 3` Forensics & `v1.0.29` Audit (`r5`–`r6`, `r1029`)

### 5.1. Stage-Profiled Snapdragon X `X126100` Oryon Throughput (`r5`, `0` GPU, `0` NPU, `0` FP, `0-MUL` Base-9 Trunk)

Adding zero-FP microsecond stage timers (`stage_profile_us`, `0`-bit parity `profile=true == false`) revealed a Windows 11 `NORMAL_PRIORITY_CLASS` (`Balanced` battery plan) `8T` slowdown (`P2-pre`: `8T Mode 1` `36.77 ms/tok` [`27.20 tok/s`], `Mode 3` `36.93 ms/tok` [`27.08 tok/s`] — slower than `4T Mode 1` at `31.45 ms/tok`). Combining `arkm_win32_disable_ecoqos_once()` (`ABOVE_NORMAL_PRIORITY_CLASS` + `ProcessPowerThrottling` OFF; opt-out `ARKOND_NORMAL_PRIO=1`) with a `<=4T` worker cap for `<=24`-tile small bundles (`P2-post`) dropped `speed_aligned64` `8T Mode 1` to `24.87 ms/tok` (**`40.21 tok/s`**, `P2-post` `lm_head = 1.356 ms/tok` = **`65.73 GB/s` / `61.22 GiB/s`** across `89,128,960 B`; in `P3` `B1+B2`, `lm_head` averaged `1.479 ms/tok`). Fusing `tm_A+B+RMS`, `wo_A+B+RMS`, and `ff_U+V+XOR` on worker L1d stacks (`-63` barriers/tok, `A-B-B-A` paired 8T evaluation, `31` steps/run = `62` steps/condition) achieved:

| Profile (`1.49B Gen-3.2`, `31` decode steps, `A-B-B-A` `8T`) | Pre-Fusion `ms/tok` (`tok/s`) | **`P3` Fused `ms/tok` (`tok/s`)** | `tm_brick` (`ms/tok`) | `ffn_brick` (`ms/tok`) | `moe` (`ms/tok`) | `0`-Bit `state_fnv64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`speed_aligned64` (`1771`, `945.58 MiB`) `Mode 1`** | `25.279` (`39.56`) | **`24.509` (`40.80`)** | `3.867 -> 3.360` (**`-13.09%`** raw) | `3.165 -> 3.040` | `7.038 -> 6.966` | `44877f1b211ac6a2` |
| **`speed_aligned64` (`1771`, `945.58 MiB`) `Mode 3`** | `25.306` (`39.52`) | **`24.669` (`40.54`)** | `3.839 -> 3.358` | `3.166 -> 3.040` | `7.072 -> 7.022` | `4757fcd1689f6577` |
| **`compact` (`2027`, `801.77 MiB`) `Mode 1`** | `27.435` (`36.45`) | **`26.706` (`37.44`)** | `4.209 -> 3.958` | `3.481 -> 3.349` | `8.072 -> 7.790` | `44877f1b211ac6a2` |
| **`compact` (`2027`, `801.77 MiB`) `Mode 3`** | `27.245` (`36.70`) | **`26.773` (`37.35`)** | `4.099 -> 3.906` | `3.432 -> 3.378` | `8.101 -> 7.870` | `4757fcd1689f6577` |

### 5.2. Disjoint `Gen-4` `B7/B8` Adapter Ablation & Abstention-Leak Forensics (`r6`, `Tesla T4`)

Across all `Gen-4` runs, `Hemisphere-L/R`, `Callosum`, and `B5/B6` remained frozen (`B5/B6` verified **`7/7` `100.000%` BIT-EXACT** to `Gen-3.2`, e.g., `m1_sft_74918_sync = 628e154fc95caf82`, `m2_calc_sft_x7 = 7ca6897f973356b4`):

| `Mode 3` `B7/B8` Run (`Tesla T4`, `10` unseen RU+EN IT prompts/arm) | `B7/B8` Init | Dataset (`RU + EN`) | `abstention_leak` (Arm / Pooled) | `dup_stutter` (Arm / Range) | `grammar_ok` | `grounded` | `sem_ok` | Diagnostic Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `V17` (`step320`, `rp_262144`) | `GEN2_V13` | `1,693` (`1005+688` comb.) | **`0.0%`** (`0/10`; `0/30` 3 `rp` arms) | `10.0%` (`10–70%` across `rp`) | `100.0%` | `70.0%` | **`6/10`** | Overfit low-diversity phrases on unseen topics |
| `V18` (`step480`, `rp_196608`) | `GEN2_V13` | `2,700` (`1500+1200` open) | `0.0%` at `rp0` (`20%` summed `196k+327k`) | `10.0%` (`0.0%` at `327k`) | — | `10.0%` (`20.0%` `rp0`) | `1/10` | `0.53` epoch on unfiltered general text underfit (`r6`) |
| `V19` (`step960`, `rp_196608`) | `GEN2_V13` | `1,855` (`905+950` tech) | **`60.0%`** (`6/10`; `40–60%` across 3 `rp`) | `30.0%` (`30–90%` across `rp`) | `80.0%` | `50.0%` | `1/10` | **Leaked RU refusals in `Mode 3` (`g_v3=0`, `B5/B6` OFF)!** |
| **`V20` (`ctrl_zero_spine`, `B7/B8 = 0`)** | Zero (`0`) | Frozen spine control | **`0.0%`** (`0/10`) | `20.0%` | `20.0%` | `100.0%` | `0/10` | Spine alone has `0` refusals; drifts (`en_edu PPL 143.54`, `r4`) |
| **`V20` (`step960`, `rp_196608`)** | **Clean-room** | `1,020` (`220+800` hard-IT) | **`0.0%` (`0/10`; `0/40` trained; `0/50` all)** | `50.0%` (`50–90%` across `rp`) | **`100.0%`** | **`70.0%`** | `2/10` | **Observed `0/40` trained leaks; init + corpus changed vs `V19`** |

*Note on Causal Attribution:* In `Mode 3`, `B5/B6` are architecturally gated off (`mode3_b56_gate_g_v3 = 0` in `r6`, activating only `B7..B10`), while `ctrl_zero_spine` (`B7/B8 = 0`) produced `0/10` refusals, isolating `V19`'s `40%–60%` RU abstentions inside `B7/B8`. Re-training `B7/B8` from clean-room init (`0` `GEN2_V13` `15/16`-abstention inheritance) on `1,020` filtered hard-IT plans (`V20`) yielded `0` observed refusal leaks across all 4 trained settings on the 10-prompt suite (`0/40`, or `0/50` including `ctrl_zero_spine`; a single-factor init-only ablation on `V19`'s `1,855` rows was not separately run).

### 5.3. Unified `arkond v1.0.29` 3-Platform Release Verification (`r1029`)

| Released Binary (`v1.0.29`, `0` Crates, `11/11` C11 Modules) | Size (`B` / `MiB`) | Full 64-Hex `SHA-256` | Disassembly `0-FP` Gate | Base-9 Hot-Path `0-MUL` Gate | `15/15` `0`-Bit Parity |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `arkond-v1.0.29-linux-x86_64-avx2` | `3,027,496` (`2.89`) | `dc8ad4b791be30d143a8c41d8f85a1be109ac9434a3cb6df41c0082686bbe964` | **`0` FP** (`641,445` ELF ins + `-Werror`) | **`15/15` PASS** | **`true`** |
| `arkond-v1.0.29-linux-aarch64-neon` | `1,971,072` (`1.88`) | `1a180432ba96cbe71d47f967a3aba9331ccfb00741cb941f2b2cd304d797245e` | **`0` FP** (`411,437` ELF ins) | **`17/17` PASS** | **`true`** |
| `arkond-v1.0.29-windows-aarch64-neon.exe` | `1,566,208` (`1.49`) | `cb08989cffe44827164f71d576481f897c5255e0f276a5a2bfe90b04a28f4800` | **`0` FP in `11/11` `.obj`** (`95,329` C11 ins; `+crt-static`) | **`17/17` PASS** | **`true`** |

*Cross-OS Audit Notes (`r1029`):* (1) The default-deny `0-MUL` positive allowlist covers all `17` ARM64 (`NEON`/scalar) and `15` `x86_64` (`AVX2`/scalar) Base-9 dyadic/ROSA hot-path kernels (`Q14.18` control, RMS, and `UnhobbleX` fixed-point helpers use integer multiplication by design). (2) In `bench_unhobblex`, `_WIN32` (no `<pthread.h>`) executes `arkuhx_dag_serial_ref_q18` (`dag_edges = 0`), whereas Linux builds and runs the `2,724`-edge `pthread` slot-conflict DAG; both produce the identical `dag_sha256 = e3c1122f11565f28a3ddb48e81eba0b31bbc6ef1398e01cf9d6aec94ecf5775a`.

---

## 6. Consolidated Negative Results & Boundaries (`NR-25 #1..#7`)

| ID | Negative Result / Boundary | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-25 #1`** | De-interleaved `eo_sdot` (`r59`) reduced live `SSE-48` throughput to `0.43×` (`-56.80%`) and was reverted | `46.496 -> 20.084 tok/s` (`1771`), `41.754 -> 18.709 tok/s` (`2027`, `r4`); reverted in `r60` (`r5`) |
| **`NR-25 #2`** | Software prefetch `prfm_1`, `c32_static` & `tb_64` regressed `compact_2027` or trailed fused `P3` on Oryon | `compact_2027` `prfm_1`: `+3.11 ms/tok` (`987,894 -> 1,084,302 µs`); non-fused `speed_1771` `prfm_1 = 858,204 µs` (vs fused `P3` `759,776 µs`), `c32_static = 1,116,132 µs`, `tb_64 = 1,070,657 µs` (`r5`, rejected) |
| **`NR-25 #3`** | `emb_R - emb_L` delta coding & `SVD r=16..96` Cauchy–Schwarz vocabulary pruning fail on `1.49B` | Delta entropy `6.8976 > 6.3239/6.3370 bpw`; `SVD r=16..96` keeps `65,536/65,536` (`0%` pruned, `r2`) |
| **`NR-25 #4`** | `ROSA-Draft (K=8)` with `Zero-Replay` is net-slower at `4.0` accepted tokens/verify (requires `> 4.0` to break even) | At `28/7 = 4.0 tok/verify`: `4,849.35 -> 5,110.28 ms` (`+5.38%` slower on `int32`, `r2`); kept opt-in (`default = false`) |
| **`NR-25 #5`** | `s_work int16` (`1.99×` smaller) changes raw `state_fnv64` vs `int32` (`0.00537%` RMSE) | `48/48` & `60/60` output tokens match `int32` (`r2`), `0`-bit deterministic across ISAs (`r3`/`r4`), kept opt-in (`--swork-i16`) |
| **`NR-25 #6`** | Frozen `750M+750M` spine (`Gen-3.2 step0_base en_edu val_256 PPL = 143.54`, `r4`) contextualizes open-ended `Mode 3` IT planning | Clean-room `V20` observed `0` refusal leaks (`0/10` arm; `0/40` trained; `0/50` total), while unseen open-plan `sem_ok = 2/10` (`rp_196608`, `r6`) without spine DevOps pretraining |
| **`NR-25 #7`** | Operational & measurement boundaries | Win11 `arkm_win32_disable_ecoqos_once()` sets `ABOVE_NORMAL_PRIORITY_CLASS` (`ARKOND_NORMAL_PRIO=1` opt-out); `qemu-aarch64` verifies bit-parity only (not cycle speed); Windows PE `.exe` links static `libucrt.lib` outside the `11/11` `0-FP` C11 `.obj` modules |

---

## 7. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `results/sprint3_live/p25_r1_vrooom_casal_mmap_foundation.json` | `4cd329c8ac31e6cf516a5ddaa5c9f90b2fbe049d12dc27198b53a7ad8f3f2b43` |
| `results/sprint3_live/p25_r2_tbl3_bias_wide256_swork_t2_zeroreplay.json` | `4890634479246ff806d6ac9304c2801013fca4561ca286aea9b7b87d26ea4ecd` |
| `results/sprint3_live/p25_r3_gen3_causal_lazy_r_4in13_pack13.json` | `228adaf306c56d8cc5610118ca7c2311650a7a692959585c7b8b26ec7fea8c59` |
| `results/sprint3_live/p25_r4_gen31_gen32_emb_i4_unpadded_sft.json` | `5f94f0197a85082eb4dbb0df208b1a824825846a11b0aca3c928040f9be3452c` |
| `results/sprint3_live/p25_r5_v40_ecoqos_barrier_fusion_40_8_tps.json` | `8a66c3010110ca8ace988424a32c53022bb7cdd1d06781de047c2bd241f3d3fe` |
| `results/sprint3_live/p25_r6_gen4_v17_v20_cleanroom_brick_ablation.json` | `3e55c4567303f55560bcc37885c32cf89c3981ede5adbfdb487203c4233c5c8a` |
| `results/sprint3_live/arkond_v1_0_29_3plat_release_report.json` | `04f9e9cc2827d1ebba233fa6f1886bfb11ca99212328877f1eb1af8eb00f2af8` |
| `arkond_native/Cargo.toml` | `e485328afefa42558920cc2f33a17b6b10d6e4f257c91598778d957fb091815f` |
| `arkond_native/build.rs` | `9500508e2a50df2710798a66e7d1d6af6e8277480f4b91ea1a3190727b2a0d1a` |
| `arkond_native/src/lib.rs` | `f1e677bed633744e8593b2af0a986f5ab162c4cb58fe44d3a5f5106cb7dfd79d` |
| `arkond_native/src/main.rs` | `6f0b0c4f83c7006a136d3b552f573c2993ecc7ef6dc4005e69037e0e82b022c7` |
| `arkond_native/src/arkond_cmd.rs` | `ea004b9e49942d511bc4bc11693e5af7eabad59a1aafa1eb685d02aaa583b11e` |
| `arkond_native/src/arktok02.rs` | `bcdb5da15469b18b9f762d1764e125be86ddbf43fb8a1189f40e41b1762655c9` |
| `arkond_native/src/arkond_mosaic_q18.c` | `6b33c219cc421d073c56337ac2987dc4d389060e7fed031c60ffc8cd684ff4d7` |
| `arkond_native/src/hal_q14_18.c` | `55cf9452cb3774feb8abad01139f0cfd937da620d4ab95316f2a248ffb55377f` |
| `arkond_native/src/hal_unhobblex_dag_q14_18.c` | `e4b9d68b8a6a87fffc01c9f1e85cc4031d6b3d5a9cace327f724e89aa2d0ffd1` |
| `results/sprint3_live/arkon_v1_0_29_paper25_exact_audit.json` | `335dea88feddc19a44d7a7560b5a94b1dfdb8e358b465d71afe5517393d3c3a3` |

**Cost & Operational Disclosure (author-self-reported, not independently attested by raw JSON):** `$350` self-reported all-time subscription expenditure (`AI Pro` / `AI Ultra`; `AI Ultra` purchased `2026-12-13`; unverified Google subscription revocation `2026-12-18`); `$0` self-reported dedicated servers, paid hosting, ads, or external investment; `0 B` model weights stored on local `C:` (`r3`). All ephemeral cloud VMs were deleted immediately after build/verification (`0` orphan VMs).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r1_sd7c_mode3_swap_collapse_x` | `9291.38 / 435.51` | `21.334481` | `21.33` |
| `r1_sd7c_savepoint_swap_blowup_x` | `785.868 / 17.592` | `44.671896` | `44.67` |
| `r1_arkpwr02_mib` | `1146676016 / 1048576` | `1093.555466` | `1093.56` |
| `r1_arkpwr02_gib` | `1146676016 / 1073741824` | `1.067925` | `1.07` |
| `r1_oryon_cold_open_ms` | `5017 / 1000` | `5.017000` | `5.017` |
| `r1_oryon_warm_open_ms` | `671 / 1000` | `0.671000` | `0.671` |
| `r1_casal_m0_8t_ratio_x` | `52868 / 64074` | `0.825108` | `0.83` |
| `r1_casal_m1_8t_ratio_x` | `50782 / 53600` | `0.947425` | `0.95` |
| `r1_casal_m2_8t_speedup_x` | `284444 / 108118` | `2.630866` | `2.63` |
| `r1_casal_m3_8t_speedup_x` | `239494 / 98010` | `2.443567` | `2.44` |
| `r1_v36_m2_8t_tok_s` | `1000000 / 284444` | `3.515630` | `3.52` |
| `r1_v36_m3_8t_tok_s` | `1000000 / 239494` | `4.175470` | `4.18` |
| `r1_v38_m2_8t_tok_s` | `1000000 / 108118` | `9.249154` | `9.25` |
| `r1_v38_m3_8t_tok_s` | `1000000 / 98010` | `10.203041` | `10.20` |
| `r1_casal_pf32_m3_8t_speedup_x` | `2410018 / 2116452` | `1.138707` | `1.14` |
| `r2_pgemm_oryon_8t_vs_scalar_x` | `4435 / 181` | `24.502762` | `24.50` |
| `r2_tbl3_m1_8t_speedup_vs_v38_x` | `53600 / 32098` | `1.669886` | `1.67` |
| `r2_tbl3_m2_8t_speedup_vs_v38_x` | `108118 / 45207` | `2.391621` | `2.39` |
| `r2_v311_m1_8t_tok_s` | `1000000 / 32098` | `31.154589` | `31.15` |
| `r2_v311_m3_8t_tok_s` | `1000000 / 36415` | `27.461211` | `27.46` |
| `r2_wide256_m1_8t_drop_pct` | `(1 - 25676 / 29465)*100` | `12.859325` | `12.86` |
| `r2_swork_i16_compression_x` | `33423360 / 16765440` | `1.993587` | `1.99` |
| `r2_swork_i16_wkv_drop_pct` | `(1 - 2542 / 2946)*100` | `13.713510` | `13.71` |
| `r2_zeroreplay_a4_ovh_ms` | `10729 / 1000` | `10.729000` | `10.73` |
| `r2_zeroreplay_a4_vs_pf4_x` | `127871 / 10729` | `11.918259` | `11.92` |
| `r2_rosa_draft_k8_slowdown_pct` | `((5110.277 - 4849.349) / 4849.349)*100` | `5.380681` | `5.38` |
| `r3_flags107_mib` | `1070154352 / 1048576` | `1020.578720` | `1020.58` |
| `r3_flags491_mib` | `919360368 / 1048576` | `876.770370` | `876.77` |
| `r3_4in13_saved_mib` | `150793984 / 1048576` | `143.808350` | `143.81` |
| `r3_4in13_file_drop_pct` | `(1 - 919360368 / 1070154352)*100` | `14.090863` | `14.09` |
| `r4_emb_i4_lm_head_bw_reduction_x` | `167772160 / 89128960` | `1.882353` | `1.88` |
| `r4_flags2027_mib` | `840717168 / 1048576` | `801.770370` | `801.77` |
| `r4_flags1771_mib` | `991511152 / 1048576` | `945.578720` | `945.58` |
| `r4_total_container_drop_vs_arkpwr02_pct` | `(1 - 840717168 / 1146676016)*100` | `26.682240` | `26.68` |
| `r4_m1e_cold_1771_speedup_x` | `3587.416 / 1538.495` | `2.331770` | `2.33` |
| `r4_m3_cold_1771_speedup_x` | `12570.099 / 2000.818` | `6.282480` | `6.28` |
| `r4_m3_cold_2027_speedup_x` | `12570.099 / 2143.531` | `5.864202` | `5.86` |
| `r4_gen32_minus_gen3_ce` | `3.645453 - 3.636799` | `0.008654` | `0.008654` |
| `r4_eo_sdot_1771_ratio_x` | `20.084 / 46.496` | `0.431951` | `0.43` |
| `r4_eo_sdot_1771_drop_pct` | `(1 - 20.084 / 46.496)*100` | `56.804886` | `56.80` |
| `r5_pre_ecoqos_t8_ms_per_tok` | `1139787 / 31000` | `36.767323` | `36.77` |
| `r5_pre_ecoqos_t8_tok_s` | `31000000 / 1139787` | `27.198064` | `27.20` |
| `r5_pre_ecoqos_m3_t8_ms_per_tok` | `1144843 / 31000` | `36.930419` | `36.93` |
| `r5_pre_ecoqos_m3_t8_tok_s` | `31000000 / 1144843` | `27.077949` | `27.08` |
| `r5_pre_ecoqos_t4_ms_per_tok` | `974931 / 31000` | `31.449387` | `31.45` |
| `r5_post_ecoqos_t8_ms_per_tok` | `770888 / 31000` | `24.867355` | `24.87` |
| `r5_post_ecoqos_t8_tok_s` | `31000000 / 770888` | `40.213364` | `40.21` |
| `r5_post_ecoqos_lm_head_ms_per_tok` | `42035 / 31000` | `1.355968` | `1.356` |
| `r5_lm_head_2hemi_gb_per_s` | `0.089128960 / (42035 / 31000000)` | `65.730885` | `65.73` |
| `r5_lm_head_2hemi_gib_per_s` | `(89128960 / 1024^3) / (42035 / 31000000)` | `61.216657` | `61.22` |
| `r5_p3_tm_brick_drop_1771_pct` | `(1 - 208346 / 239730)*100` | `13.091394` | `13.09` |
| `r5_p3_fused_lm_head_ms_per_tok` | `91684 / 62000` | `1.478774` | `1.479` |
| `r5_total_oryon_m1_speedup_vs_v36_x` | `50.782 / 24.509` | `2.071974` | `2.07` |
| `r5_total_oryon_m3_speedup_vs_v36_x` | `239.494 / 24.669` | `9.708298` | `9.71` |
| `r5_prfm1_compact_penalty_ms_per_tok` | `(1084302 - 987894) / 31000` | `3.109935` | `3.11` |
| `r1029_win_arm64_mib` | `1566208 / 1048576` | `1.493652` | `1.49` |
| `r1029_linux_x86_mib` | `3027496 / 1048576` | `2.887245` | `2.89` |
| `r1029_linux_arm_mib` | `1971072 / 1048576` | `1.879761` | `1.88` |
