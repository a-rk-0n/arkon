# From PTQ `1.58-Bit` Ternary & Block Pruning to Bit-Exact Zero-Float `INT3_sym`/`INT4_sym` + `INT8 Woodbury SV-Adam` on `x86_64 AVX2` and Physical `Snapdragon 7c ARM64`

> **`Arkon v1.0.27` — Engineering Technical Note / Preprint #23 (Prepared for Self-Deposition)**
> **Document Kind:** *Empirical quantization benchmark, honest negative-result ablation, and additive zero-float ISO C11/Python implementation note — **NOT** a claim of a novel quantization theory (prior art: Zhu et al. 2026 *Nature Computational Science* [`10.1038/s43588-026-01089-4`](https://www.nature.com/articles/s43588-026-01089-4), `ESSA` `arXiv:2507.04453`, BlinkDL `RWKV-7` `arXiv:2503.14456`).*
> **Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
> **Author:** Mike Mantush (ORCID: `0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-23`
> **Follows:** Software `v1.0.26` [`10.5281/zenodo.25545962`](https://doi.org/10.5281/zenodo.25545962) (concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857)) · Note #22 [`10.5281/zenodo.25546001`](https://doi.org/10.5281/zenodo.25546001) · Preprint #21 [`10.5281/zenodo.25544517`](https://doi.org/10.5281/zenodo.25544517) · Preprint #20 [`10.5281/zenodo.25541040`](https://doi.org/10.5281/zenodo.25541040)
> **Publication Status:** *Prepared for self-deposition on CERN Zenodo (multi-vendor LLM Consilium audited; not peer-reviewed by an academic journal or conference). All 3 additive C11 source files (`hal_ternary_wval_sparse_q14_18.c`, `hal_int34_sym_bitplane_q14_18.c`, `arkond_int34_ar.c`) are standalone and NOT yet linked into the released `arkond` Rust binary (`build.rs`/`main.rs` untouched). Note: the companion LaTeX PDF is a condensed edition; full tables and Appendix A appear in this Markdown note.*
> **Rounding & Hygiene:** *Derived ratios/deltas in Appendix A use `Decimal(ROUND_HALF_UP)` directly from raw JSON fields; main-text PPL/BPB/ms values match each cited report's rounded precision (note `r257` logged `FP16 BPB = 0.86922` vs. `r258/r259/r275/r277` `0.86921`, `dev PPL = 10.800`; `r280/r281` `tok_per_sec` fields are copied verbatim from JSON and are slightly truncated relative to `ROUND_HALF_UP(1000/ms)`, e.g., `81.31→12.29` vs. `12.30`, `307.71→3.24` vs. `3.25`, `40.23→24.85` vs. `24.86`). Per-layer footprints use `MiB/L` (`L` = layer); aggregate model/tensor footprints use `MiB`. "Full `g=64` scale accounting" means counting all `6,291,456` row-wise `u16` per-group scales (`12.00 MiB`), not an optimistic per-block/per-layer estimate. All 13 immutable JSON reports and 5 source/test files passed hygiene scanning (`hygiene_hits = 0`). Zero model weights are stored on local disk (`0 B` on `C:`).*

---

## Abstract

Inspired by the MatMul-free `MLGRU` scaling demonstrated on `Loihi 2` (`Zhu et al., 2026`, *Nature Computational Science*, `doi:10.1038/s43588-026-01089-4`), we evaluate whether zero-FP-arithmetic, inner-loop multiply-free ternary `1.58-bit` `W_val` quantization and `16×64` block pruning can replace `FP16` `W_val` on frozen `RWKV7-World-1.5B` without retraining. Across **`13` immutable experiment/consilium reports (`255–259`, `274–281`)**, we document **sharp honest negative results** followed by a **verified cross-ISA engineering solution**: (1) Unstructured `90%`-weight-zero `CSR` (`12.81 MiB/L`) is only **`1.44%` smaller** than dense `Base-3` (`13.00 MiB/L`), and while faster at `0%` act-zero (`9.088` vs. `25.626 ms/L`, `2.82×`), trails `Block 16×64 Mask` in activation-sparse regimes on `x86_64 Xeon` (`16.234` vs. `8.761 ms/L` at `90.75%` `ReLU²` activation zeros; `45.433` vs. `21.379 ms/L` at `50%`); (2) **`50%/75%/90%` PTQ block pruning collapses frozen `RWKV7-World-1.5B`** (`test PPL 110.238–1,455.497` vs. `FP16 test 14.884` / `dev 10.800`), and ridge-`λ` tuning fails; (3) **`SV-only` `6 KiB` `Adam` calibration** (`ARKWSV01`, `6,172 B`, zero-cost fold-back `+0 B/+0 FLOPs`) outperforms `ESSA` `Sep-CMA-ES` and drops `tern_nat_158b + WB64` from `21.780` to **`19.951 PPL` (`L1`, `WD1 = 19.964`)** — beating `scalar24_adam` (`21.165` vs. `WD1 19.964`, `-1.201 PPL` in a controlled comparison on identical `24,576` tokens; trajectory/checkpoint effects not separately ablated) — yet still leaves `+5.067 PPL` (`+34.0%`) above `FP16` at **full `g=64` byte cost `138.00 MiB` (`2.875 bpw`)**; (4) Under a `5/8`-model equal-MiB Pareto fork, **`INT3_sym` (`156.00 MiB`, `3.25 bpw`, `28.27%` weight zeros)** reaches **`16.326 PPL`** (`noWB`) / **`15.925`** (`+INT8 WB64`, `171.01 MiB`, `4.49×` compression) / **`15.717`** (`+SV-Adam 16` folded to equal test PPL to 3 dp in `INT8`/`FP16`: **`15.717` vs. `15.717`**, **`+0.833 PPL` vs. `FP16`**), and **`INT4_sym` (`204.00 MiB`)** reaches **`15.233`** (`noWB`) / **`15.099`** (`+INT8 WB64`, `219.01 MiB`, `3.51×`), killing PTQ `1.58-bit` in favor of `INT3_sym`/`INT4_sym`; (5) A standalone zero-FP-arithmetic 24-layer C11 binary **`arkond_int34_ar`** (`211,648 B` `x86_64`, `853,680 B` static `aarch64`) executes greedy 12-token generation of `RWKV7-World-1.5B` (`ARKAR001`, `1,250.06 MiB`, `en_paris 12/12`, `ru_moscow 12/12`, `en_water 2/12` token agreement vs. PyTorch `FP32`; full 24L cross-ISA `x86_64 == qemu-aarch64` checksum parity verified on **`en_paris` only**, `state_fnv = 55b391f41ebb091d`); (6) Comparing physical **Qualcomm Snapdragon 7c `ARM64` (`MSVC 14.44`, `6×A55 + 2×A76`)** against **`Linux x86_64 GCC 13.3 AVX2`** reveals an **`INT4_sym` hardware winner inversion**: on isolated `r276` `AVX2` kernels, `4plane` (zero inner `MUL`) beats `nibble` (`1.16×–1.44×`; `r281` `T=1`: `1.28×` `1.5B`, `1.11×` `7.2B`; separately, `INT3_sym` `3plane` wins on `AVX2` in `r276` `0%` act-zero and `r281` `T=1`, while `4plane` is faster at `r276` `50%`/`90.75%`), whereas under **NEON** on Snapdragon `ARM64`, packed **`nibble`** beats both `4plane` and `3plane` by **`1.19×–3.25×`**. An upgraded mutex-free disjoint-column `arkond_int34_ar` with `auto` dispatch passes **`34/34` self-tests**, **`0` compiler warning diagnostics** (`r281` `zero_warnings=true`; `r280` MSVC emitted only source/linker notices, `0` warnings), **`0` FP arithmetic instructions in audited `x86_64`/`aarch64` objects** (no physical MSVC disassembly in `r280`; register-move `fmov` and integer `mul` itemized below), and **within-backend cross-platform FNV checksum parity** (`3`-platform `24L` at `T=1`, plus `2`-platform `Xeon + Snapdragon` `32L`; `W_val+WB64` only, `--bench-24l`: `1.5B 24L` `2×A76` **`12.29 tok/s` cold [`unique_layers=1`] / `20.21 tok/s` warm [`unique_layers=0`]**; `7.2B 32L` `8t` **`4.13 tok/s` warm**; `Xeon AVX2` `1.5B 24L` `T=1` **`24.85 tok/s` `4plane` / `30.35 tok/s` `3plane`**).

---

## 1. Prior Art & Corrected `SRC-028` Reference

- **Zhu et al. (2026),** *"Scalable MatMul-free language modeling on neuromorphic hardware"*, *Nature Computational Science*, published Dec 16, 2026, `doi:10.1038/s43588-026-01089-4`. Trained `MLGRU` ternary (`{-1, 0, +1}`) models at **`370M`, `1.3B`, and `2.7B`** scales on Intel `Loihi 2` (correcting a secondary tech-news URL truncation that conflated `2.7B` and `2.5 W` into `27B / 25W`). Optimized `370M` reached `~99.7 tok/s` at `25.1 mJ/tok` (`~2.5 W`), and `~90%` unstructured pruning shrank `1.3B` to `~1/10` chip count with modest quality loss. Unlike `Loihi 2` (research SRAM event-driven silicon), `Arkon` targets commodity `x86_64` and `ARM64` CPUs with zero-FP-arithmetic execution (`0` FP arithmetic instructions in audited `x86_64`/`aarch64` `objdump -d` objects; register-move `fmov` and non-inner-loop integer `mul` counts itemized below).
- **ESSA (`arXiv:2507.04453 [cs.LG]`):** Evolutionary singular-value search evaluated as a zero-gradient baseline on `1× Tesla T4` and archived in favor of gradient `SV-only Adam` on our differentiable `NLL` objective (note: ESSA's headline `6×–7.8×` speedups refer to 128-GPU clusters, not single-GPU T4).
- **Upstream Backbone (`BlinkDL / RWKV-7`, weights licensed `Apache-2.0`, `arXiv:2503.14456`):** All live GPU/C11 quality runs use frozen `BlinkDL/rwkv-7-world :: RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth` (`24` layers, `d_model=2048`, `d_ffn=8192`, `402,653,184` `W_val` params = `768.00 MiB` `FP16`). `7.2B` (`16,384 × 4,096 × 32L`) rows are synthetic-weight throughput/memory microbenchmarks of the exact `RWKV7-G1n-7.2B` `W_val` shape.

---

## 2. Ternary `1.58-Bit` `W_val` Kernels: `v1` vs. `v2 col-major k-outer` (`255` & `256`)

Additive kernel: `arkond_native/src/hal_ternary_wval_sparse_q14_18.c` (benchmarked on ephemeral `Intel Xeon @ 2.20GHz`, `1` thread; `x86_64 == qemu-aarch64` parity **`0` differing bits** across all `12` modes in both `255` and `256`).

- **`objdump -d` (`255`):** `x86_64` (`21,344 B` `.o`): `0` FP arithmetic, `0` `fmov`, `0` integer `mul/imul`. `aarch64` (`11,088 B` `.o`): `0` FP arithmetic, `4` `fmov`, `0` `mul` in bitmask/CSR (`54` `mul`/`madd` in `Base-3`/`init_lut` for div-by-3 / addressing).
- **`objdump -d` (`256`, `AVX2=True`):** `x86_64` (`22,744 B` `.o`): `0` FP arithmetic, `0` `fmov`, `0` integer `mul`/`imul` in unscaled kernels (`16` integer `mul`/`imul` instructions in `arkwval_block16x64_colmajor_scaled_q18` for `1` `Q24` flush per block row outside the inner loop). `aarch64` (`17,416 B` `.o`): `0` FP arithmetic, `12` `fmov`, `0` `mul` in bitmask kernels (`54` `mul`/`madd` in `Base-3`/`init_lut`).

| `255` Shape `16,384 × 4,096` (`x86_64`, `1t`) | `Base-3` LUT (`ms/L`) | `Bitmask` (`ms/L`) | `CSR` unstruct (`ms/L`) | `Block 16×64 Mask` (`ms/L`) | `Block 16×64 Base-3` (`ms/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `natural 45%` / `act_zero 0%` (`13.00 / 16.00 / 70.42 / 16.13 / 13.13 MiB/L`*) | `511.23` | `60.31` | `47.30` | `58.47` | `512.56` |
| `natural 45%` / `act_zero 50%` | `543.13` | `40.67` | `243.18` | **`38.26`** | `486.17` |
| `natural 45%` / `act_zero 90.75%` | `508.04` | `22.55` | `80.75` | **`19.48`** | `561.90` |
| `unstruct 90%` / `act_zero 90.75%` (`CSR 12.8 MiB/L`) | `178.96` | `10.89` | `16.23` | **`8.76`** | `163.33` |
| `block 16×64 75%` / `act_zero 90.75%` (`4.04 MiB/L` Mask) | `289.85` | `13.71` | `26.06` | **`6.22`** | `155.62` |
| `block 16×64 90%` / `act_zero 90.75%` (`1.60 MiB/L` Mask) | `147.14` | `5.28` | `7.79` | **`2.10`** | `47.67` |

*(`*` Exact `BF16` reference per layer = `134,217,728 B` = `128.00 MiB/L` = `4,096.00 MiB` across `32` layers; `bytes_dense_base3 = 13,631,488 B` = `13.00 MiB/L`; `bytes_bitmask_2bpw = 16,777,216 B` = `16.00 MiB/L`; `bytes_csr_unstruct(natural) = 73,839,016 B` = `70.42 MiB/L`.)*

In `256` (`v2 col-major k-outer` `AVX2`, `ReLU² = 90.75%`):
- **`natural_blk100pct`:** `v1 row-major` `24.70` → `v2 col AVX2` **`2.67 ms/L`** (**`9.25×`** over `v1`, **`190.3×`** over `255 Base-3 LUT`!), with `Q24` flush **`3.95 ms/L`** (`6.25×`).
- **`block_75pct_zero`:** `6.59` → **`0.64 ms/L`** (`10.30×`), `Q24`: `0.92 ms/L`.
- **`block_90pct_zero`:** `2.60` → **`0.36 ms/L`** (`7.25×`), `Q24`: `0.37 ms/L`.
- *(`256` scale-accounting note: `bytes_q24_scaled = 17,171,460 B` assumed `1` `Q24` scale per `16×64` block; actual row-wise `g=64` quantization stores `1` scale per `64` weights — corrected uniformly in Section 4 below.)*

---

## 3. Live `RWKV7-World-1.5B` Block Pruning (`257`) & `ESSA` vs. `SV-Only` `6 KiB` `Adam` (`258`–`259`)

Measured on `Salesforce/wikitext-2-raw-v1` (`Tesla T4`):
- **Report `258` (`ESSA` vs. `Adam`)** used a **3-way disjoint split** (`calib=8,192 / opt_total=2,048 / test=8,192`, `test_utf8_bytes=36,715`; hashes `aeebd078a7914778 / 708e7785bdf699d3 / 0148b2fec283c1a3`).
- **Reports `259 / 275 / 277`** used a **4-way disjoint split** (`calib=8,192 / opt_unique=24,576 / dev=8,192 / test=8,192`, `test_utf8_bytes=36,715`; hashes `aeebd078a7914778 / 474b5360a416da9c / a68f4b21f21b388c / 0148b2fec283c1a3`; note `r277` repeats the split hashes without enumerating token counts itself).
- Measured **`ReLU²` activation zero rate** across `24` layers (`257`): mean **`88.73%`** (`min=79.76%`, `max=98.62%`). Reference **`FP16` `W_val` (`768.00 MiB`)**: `test PPL = 14.884`, `BPB = 0.86921`, `dev PPL = 10.800` (note `257` logged `FP16 NLL = 2.70027`, `PPL = 14.884`, `BPB = 0.86922`).

### 3.1. PTQ `16×64` Block Pruning (`257`) — Honest Negative Result

| Arm (`24× W_val`, `tern_nat` `47.02%` zero) | Live Blocks | `noWB` `PPL / BPB` | `+Woodbury r=64` (`+30.00 MiB` `FP16`) `PPL / BPB` |
| :--- | :---: | :---: | :---: |
| `tern_nat_158b` (`0%` pruned) | `100.0%` | `23.414` / `1.01505` | **`21.779`** / `0.99175` |
| `tern_blk50_energy` | `50.0%` | `110.238` / `1.51378` | `137.094` / `1.58396` *(degraded!)* |
| `tern_blk75_energy` | `25.0%` | `364.264` / `1.89853` | `331.056` / `1.86776` |
| `tern_blk75_frob` *(naive control)* | `25.0%` | **`374,173.974`** / `4.13077` | — |
| `tern_blk90_energy` | `10.0%` | `1,455.497` / `2.34443` | `624.735` / `2.07218` (`-57.1%`, still unusable) |

Naive Frobenius pruning yields **`1027.2×` higher PPL** than energy-weighted pruning (`374,173.974` vs. `364.264`), but **`50%–90%` PTQ block pruning without sparsity-aware fine-tuning is completely unusable** (`PPL 110.2–1,455.5`).

### 3.2. Ridge-`λ` Control, `ESSA` Baseline (`258`), and `SV-Only` `6 KiB` `Adam` Fold-Back (`259`)

Module `tpu_pallas_wkv7/arkon_woodbury_sv_calibrator.py` (`4/4` unit tests in `test_arkon_woodbury_sv_calibrator.py`) stores `1,536` `FP32` singular-value scales (`24×64`, **`6,172 B` `ARKWSV01` sidecar**, i.e., `1,536 × 4 B` + `28 B` header including CRC32) and folds them back into `B_cal = diag(s) · Σ V_r` (**`31,457,280 → 31,457,280 B`, `+0 B` / `+0 FLOPs`**).

- **Ridge-`λ` sweep fails (`259`):** `tern_nat_158b + WB64`: `λ_rel = 0.05 → 21.780`, `0.50 → 21.809`, `2.00 → 21.875`. `tern_blk50_energy + WB64`: `0.05 → 137.273`, `0.50 → 147.968`, `2.00 → 144.680` (vs. `noWB = 109.114`).
- **`ESSA` `Sep-CMA-ES` (`258`, `opt=2k`, archived):** `tern_nat_158b`: `ESSA Sep-CMA-ES` **`21.039`** (`antithetic_es`: `21.266`, `scalar24_cma`: `21.157`, vs. `258` gradient Adam **`20.127`**); `tern_blk50_energy`: `ESSA Sep-CMA-ES` **`85.950`** (`scalar24_cma`: `100.855`, vs. `258` gradient Adam **`70.900`**).
- **`SV-Only Adam` on `24,576` tokens (`259`, `24` steps, `best_step=24`):**
  - `tern_nat_158b + sv_adam_24k_wd1`: explicit `19.962`, folded **`19.964`** (`BPB 0.96374`, `dev NLL 2.66006`).
  - `tern_nat_158b + sv_adam_24k_l1_zero` (`l1=0.08`): explicit `19.952`, folded **`19.951`** (`BPB 0.96353`, closes **`26.5%`** of `WB64→FP16` gap, yet remains **`+34.0%`** above `FP16`; `sv_stats.mean=0.8431`, `frac_zero_or_near0=0.0`).
  - `tern_blk50_energy + sv_adam_24k_wd1`: explicit `67.878`, folded **`67.876`** (`-50.6%` vs. `137.273`, still unusable without retraining).

---

## 4. Consilium Fork (`274`, `5/8` Models) & Honest `Equal-MiB` Pareto (`275`)

`scripts/274_woodbury_sv_ternary_consilium.py` queried `8` models across `5` families (`5/8` responded; the unabridged `r274` file on disk records the individual HTTP error/empty-response details and reviewer text, while the compact audit bundle summarizes statuses only). Reviewers independently flagged that **`98.26 MiB` (`Mask`) + `30.00 MiB` (`WB64 FP16`) is NOT `1.58 bpw`** — once full row-wise `g=64` scales (`u16 = 12.00 MiB` across `6,291,456` groups) are included, `tern_nat_158b Mask` costs **`108.00 MiB` (`2.25 bpw`)** and **`138.00 MiB` (`2.875 bpw`)** with `WB64 FP16`.

| Format (`24× W_val`, full `g=64` bytes, `r275`) | `w_zero` | `noWB` (`MiB / bpw`) | `noWB` `PPL / BPB` | `+FP16 WB64` (`MiB / bpw`) | `+FP16 WB64` `PPL / BPB` | `+Adam 24k` folded (`+0 B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `tern_nat_158b` *(Mask; Base-3 ref: `88.80 / 103.81 MiB`)* | `47.02%` | `108.00` / `2.25` | `23.413` / `1.0150` | `138.00` / `2.875` | `21.780` / `0.9918` | `SV-WD1`: `19.964` / `L1`: **`19.951`** (`259`); `scalar24`: `21.165` |
| `int2_sym` *(no exact `0`)* | `0.00%` | `108.00` / `2.25` | `173.681` / `1.6601` | `138.00` / `2.875` | `98.320` / `1.4770` | `SV`: `57.284` / `1.3031` |
| **`int2_asym`** *(`{0..3}`, `0.03%` zero)* | `0.03%` | `120.00` / `2.5` | `21.164` / `0.9825` | `150.00` / `3.125` | `18.620` / `0.9413` | `SV`: **`17.988`** / `0.9302` |
| **`int3_sym`** *(`{-3..+3}`, has `0`)* | `28.27%` | `156.00` / `3.25` | `16.326` / `0.8990` | `186.00` / `3.875` | `15.923` / `0.8909` | — *(dev `11.474 ≤ 11.5`; `r277` `SV-16 INT8`: **`15.717`**)* |
| `int3_asym` *(`{0..7}`)* | `0.00%` | `168.00` / `3.5` | `15.849` / `0.8895` | `198.00` / `4.125` | `15.525` / `0.8828` | — |
| **`int4_sym`** *(`{-7..+7}`, has `0`)* | `14.62%` | `204.00` / `4.25` | `15.233` / `0.8767` | `234.00` / `4.875` | `15.100` / `0.8739` | — *(`r277` `u16`: `15.101` `FP16` / **`15.099`** `INT8`)* |
| `int4_asym` *(`{0..15}`)* | `0.01%` | `216.00` / `4.5` | `15.106` / `0.8740` | `246.00` / `5.125` | `15.026` / `0.8723` | — |

*(Note: in `r275`, raw JSON logs `int4_sym` `+FP16 WB64` `test.ppl = 15.1` [padded `15.100`]; `r277` `u16_wb64_fp16` logs `15.101` and `u16_wb64_i8` logs `15.099`.)*

Three decisive findings:
1. **Controlled comparison vs. `scalar24_adam`:** On identical `24,576` tokens, `scalar24_adam` reached `21.165` (`best_step=12`) vs. `SV-only Adam` **`19.964`** (`-1.201 PPL`; optimization-trajectory and checkpoint-selection differences were not separately ablated).
2. **Zero-containing ternary outperformed the tested zero-less symmetric INT2 codebook:** At an exact byte-for-byte tie (`108.00 / 138.00 MiB`), `tern_nat_158b` (`47.02%` zeros) outperformed zero-less `int2_sym` (`23.413` vs. `173.681`, `19.964` vs. `57.284`). Because codebook levels and zero representation co-vary here, this does not isolate zero as the sole causal factor (and `int3_asym` with `0.00%` zeros reaches `15.849 PPL` `noWB`).
3. **PTQ `1.58-bit` kill criterion (`≤ 17.0 PPL`) met:** **`int3_sym` (`156.00 MiB`, `3.25 bpw`, `28.27%` weight zeros) achieves `16.326 PPL` without `Woodbury`**, and `int4_sym` (`204.00 MiB`) achieves `15.233` (`+0.349` above `FP16`).

---

## 5. Zero-Float `INT3_sym`/`INT4_sym` + `INT8 WB64` (`276` & `277`)

Additive kernel: `arkond_native/src/hal_int34_sym_bitplane_q14_18.c` (branchless vectorized `arkint_flush_group_u16_q24`, truncation toward zero for cross-ISA determinism, `AVX2`, `NEON`, and portable C11 scalar). **Parity (`512×256`, `276`):** `x86_64 AVX2 == x86_64 scalar == qemu-aarch64 NEON` and `int4_4plane == int4_nibble` (`diff4 = 0`): **`e0ab94c3c8c96033 3c801ae378f39f1c 3c801ae378f39f1c 2078bb74506ef375 0`**.

- **`objdump -d` (`276`):** `x86_64 AVX2`: `0` FP arithmetic and `0` `fmov` in all `4` kernels (`mul=4` in `3plane`/`4plane` group-flush only, `0` inner `MUL`; `mul=5` in `nibble`; `mul=2` in `wb64_i8`). `aarch64 NEON`: `0` FP arithmetic in all `4` kernels (`fmov: 9/9/10/0`, `mul: 8/8/8/18`).
- **`276` `Xeon AVX2` (`16,384 × 4,096`, `1t`, `ReLU² = 90.75%`):** `int3_3plane` **`7.65 ms/L`** (`26.00 MiB/L`, `832.0 MiB` total `32L`), `int4_4plane` **`7.325 ms/L`** (`34.00 MiB/L`, `1,088.0 MiB` total `32L`, `1.16×` over `nibble` `8.516 ms/L`; at `50%` act-zero `4plane` `28.354` < `3plane` `29.847 ms/L`; at `0%` act-zero `4plane` leads `nibble` by **`1.44×`**, and `3plane` leads `4plane` by **`1.19×`**), `woodbury_r64_i8` **`0.649 ms/L`** (`1.27 MiB/L`), `int3_3plane + wb64_i8` **`8.299 ms/L`** (`265.6 ms/32L`, **`3.77 tok/s`**).

### 5.1. End-to-End `u16` Scale + `INT8 WB64` (`15.01 MiB` vs. `30.00 MiB`) & Real `L12` C11 Parity (`277`)

| Format (`24× W_val`, `FP16=14.884`) | `FP32` scale `noWB` | `u16` scale `noWB` (`Δ`) | `+WB64 FP16` | `+WB64 INT8` (`Δ`) | `+SV-Adam 16` folded `INT8` | Total `MiB` (`+WB64 INT8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`int3_sym`** | `16.326` | **`16.326`** (`+0.000`) | `15.923` | **`15.925`** (`+0.002`) | **`15.717`** (`BPB 0.88676`) | **`171.01`** (`4.49×`) |
| **`int4_sym`** | `15.233` | **`15.233`** (`+0.000`) | `15.101` | **`15.099`** (`-0.002`) | — | **`219.01`** (`3.51×`) |
| `tern_nat_158b` | `23.413` | `23.416` (`+0.003`) | `21.779` | `21.778` (`-0.001`) | — | `103.81` *(Base-3)* |

Real `RWKV7-World-1.5B` **Layer `12`** C11 kernel check (`zero_pct = 82.70%`, `preshift_s_in = 3`, `max_abs_x_q18 = 236,288 ≤ 2^18`; no explicit overflow counter recorded in `r277`):
- `int3_sym`: `noWB cosine = 0.99999991` (`rel_l2 = 0.000488`, `max_abs = 0.001525`), `+WB64 INT8 cosine = 0.99999991` (`max_abs = 0.001516`).
- `int4_sym`: `noWB cosine = 0.9999999` (`rel_l2 = 0.000517`, `max_abs = 0.00133`), `+WB64 INT8 cosine = 0.9999999` (`max_abs = 0.001337`).

*(Note: `sv_adam_16_fold` on `int3_sym` folded to equal test PPL to three decimal places in `FP16` and `INT8`: **`15.717` vs. `15.717`** [`FP16 NLL 2.75473` vs. `INT8 NLL 2.75476`, `ΔNLL = 0.00003`], `dev NLL = 2.42561` at `best_step = 16`. Likewise, `FP32→u16` `noWB` deltas are `0.000` rounded to three decimal places.)*

---

## 6. Standalone 24-Layer Autoregressive Binary (`279`) & Physical `Snapdragon 7c ARM64` (`278`, `280`, `281`)

### 6.1. End-to-End 24-Layer `RWKV7-World-1.5B` Inside Zero-Float `arkond_int34_ar` (`279`)

Source: `arkond_native/src/arkond_int34_ar.c` (`x86_64 AVX2`: **`211,648 B`**, `obj_arkond_int34_ar_fp_x86 = 0`; static `aarch64`: **`853,680 B`**, `obj_arkond_int34_ar_fp_arith_arm64 = 0`). Container `ARKAR001`: **`1,250.06 MiB`** (`emb/head/att/ffn.key` in `INT8 Q24`; all `24` `W_val` layers in `INT3_sym 3-plane + u16 + INT8 WB64`).

| Tag | Prompt (`gen=12` greedy) | Match vs. `PT FP32` | `ReLU²` Zero % | `wall` / `s/tok` (`Xeon 1t`) | `state_fnv` / `logits_fnv` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `en_paris` | `The capital of France is` | **`12/12`** | `89.05%` | `16.44 s` / `1.028` | `55b391f41ebb091d` / `8995aae5eb9ed077` |
| `en_water` | `Water boils at 100 degrees` | `2/12` *(diverged after tok 2)* | `87.84%` | `18.03 s` / `1.002` | `fefb301cb47000b3` / `5ae41df7c96f7921` |
| `ru_moscow` | `Столица России — это` | **`12/12`** | `89.17%` | `19.49 s` / `1.083` | `3b6e39346b3c3c90` / `3271a1bc5e6091ed` |

**Full 24-layer cross-ISA parity (`en_paris` only, `x86_64 == qemu-aarch64`):** `exact_bit_match = True`, `gen_ids_match = True`, `state_fnv = 55b391f41ebb091d`, `logits_fnv = 8995aae5eb9ed077` (`qemu` elapsed `115.4 s`). *(Note: `arkond_x86_sec_per_tok` includes prompt processing, e.g., `en_paris`: `16.44 / (5 + 12 - 1) = 1.028 s/tok`; `en_water`: `18.03 / (7 + 12 - 1) = 1.002`; `ru_moscow`: `19.49 / (7 + 12 - 1) = 1.083`. Smoke scope note: `WB64` in `279` was calibrated on the prompt activations; held-out `WikiText-2` quality is audited separately in `277`.)*

### 6.2. Physical Qualcomm Snapdragon 7c `ARM64` (`278`): Hardware Winner Inversion

Host: `ARMv8 (64-bit) Family 8 Model 805 Revision D0E, Qualcomm Technologies Inc` (`8` cores, `6× Cortex-A55 + 2× Cortex-A76`, Windows 11 `ARM64`, `MSVC 14.44.35207 Hostarm64\arm64\cl.exe /O2 /std:c11`, pinned single-thread `core 0`). **5-way cross-ISA parity (`parity_exact_match_4way = True`):** `Snapdragon NEON == Snapdragon Scalar == Linux x86_64 AVX2 == Linux x86_64 Scalar == qemu-aarch64 NEON` = **`e0ab94c3c8c96033 3c801ae378f39f1c 3c801ae378f39f1c 2078bb74506ef375 0`**.

| `act_zero_pct` | `1.5B` NEON `3p / 4p / nib / wb` (`ms/L`) | `1.5B` Scalar `3p / nib` | `7.2B` NEON `3p / 4p / nib / wb` (`ms/L`) | `7.2B` Scalar `3p / nib` |
| :--- | :---: | :---: | :---: | :---: |
| `0%` | `206.870` / `120.196` / **`63.625`** / `4.471` | `107.611` / `74.268` | `355.492` / `481.812` / **`248.565`** / `10.088` | `834.947` / `330.763` |
| `50%` | `83.649` / `77.817` / **`30.839`** / `4.377` | `60.164` / `34.629` | `189.182` / `227.726` / **`130.170`** / `9.124` | `243.003` / `243.703` |
| `88.73%` | `20.964` / `21.946` / **`12.325`** / `3.365` | `17.743` / `12.044` | `62.981` / `71.657` / **`52.769`** / `8.487` | `75.605` / `68.803` |
| `90.75%` | `15.951` / `21.807` / **`11.693`** / `3.238` | `16.225` / `11.239` | `53.280` / `70.784` / **`42.831`** / `9.333` | `67.977` / `47.986` |

**Hardware Winner Inversion:** Whereas on isolated `r276` `Xeon AVX2` kernels `INT4_sym` **`4plane`** (zero inner `MUL`) beats `nibble` by **`1.16×–1.44×`** (`r281` `T=1`: `1.5B` **`1.28×`**, `7.2B` **`1.11×`**; note `INT3_sym` `3plane` is faster on `AVX2` at `r276` `0%` act-zero [`31.745` vs. `37.815`] and in `r281` `1.5B/7.2B T=1`, while `4plane` is faster at `r276` `50%`/`90.75%` [`28.354` vs. `29.847`, `7.325` vs. `7.650`]), under **NEON** on physical **Snapdragon 7c `ARM64`** packed **`nibble`** beats both `4plane` and `3plane` across every NEON shape and sparsity level (**`1.36×`–`3.25×`** on `1.5B`, **`1.19×`–`1.94×`** on `7.2B`; overall NEON range **`1.19×–3.25×`**; scalar exception: on `7.2B` scalar `50%` act-zero, `3plane` `243.003 ms` edged `nibble` `243.703 ms`). Note MSVC `14.44` emitted a NEON-vs-scalar regression on `1.5B` `3plane` pinned to `LITTLE` `core 0` (`206.87` vs. `107.61 ms`), whereas NEON decisively beat scalar on `7.2B` (`355.49` vs. `834.95 ms`).

### 6.3. Upgraded `arkond_int34_ar`: `auto` Dispatcher & Mutex-Free Disjoint-Column Thread Pool (`280` & `281`)

Upgrades added strictly to `hal_int34_sym_bitplane_q14_18.c` and `arkond_int34_ar.c`: `arkint_select_int4_backend` (`x86_64 → 4plane`, `ARM64 → nibble`), lossless `arkint_pack_4plane_to_nibble`, register-only NEON nibble unpack (`vzip_u8` / `vmovl_u8`), persistent thread pool (`Win32 CreateThread` / `POSIX pthread`) partitioning disjoint `8`-column slices (zero mutexes, zero reductions → bit-exact across tested **`T ∈ {1, 2, 4, 8}`**; scalar and `qemu_arm64` subsets tested `{1, 4}`), removed unused `gen_ids`, added `--bench-24l` (integer-only telemetry). **Storage definitions in `r280`:** **`WARM` = reused single-layer storage** (`unique_layers=0`, `alloc_mib = 9.13 MiB` `1.5B` nibble / `7.13 MiB` `3plane` / `35.26 MiB` `7.2B` nibble / `27.26 MiB` `3plane`), whereas **`COLD` = distinct layers** (`unique_layers=1`, `alloc_mib = 219.24 MiB` `1.5B` nibble).

- **Builds & Audits:**
  - Physical Snapdragon `MSVC 14.44` `/W3` (`280`): `neon = 247,296 B`, `scalar = 246,272 B`, `0` warning diagnostics (captured stdout contains only source filenames and `.lib/.exp` linker notices, zero `"warning"` lines; no physical MSVC disassembly audit included in `r280`), **`14/14` self-tests PASS**, `auto → nibble`, **`mt_parity_15b_warm_ok = True`**, **`mt_parity_15b_cold_ok = True`**, **`mt_parity_72b_ok = True`**.
  - Linux `GCC 13.3.0` `-Wall -Wextra` + `aarch64-linux-gnu-gcc` + `qemu-aarch64` (`281`, `nproc = 2` vCPU, `AVX2 = True`): `x86_avx2 = 262,648 B`, `x86_scalar = 184,824 B`, `arm64_static = 858,296 B`, **`zero_warnings = True`**, **`0` FP arithmetic instructions** across all `4` object audits (`x86_ar=0, x86_hal_int34=0, arm64_ar=0, arm64_hal_int34=0`), **`20/20` self-tests PASS** (**`34/34` combined**), `x86_auto → 4plane`, `arm64_auto → nibble`, **`cross_isa_24l_exact_ok = True`**.
- **Snapdragon 7c `big.LITTLE` core probe (`1.5B` `nibble` warm, `24L`):** `cores 0..5` (`A55`) = `308.61–378.15 ms` (`core 0 = 378.15 ms`), `cores 6, 7` (`A76`) = **`80.28` & `79.50 ms`** (**`4.76×`** faster than `core 0`).

**Physical Snapdragon 7c `W_val + INT8 WB64` (`280`, `--bench-24l` — NOT full `ARKAR001`; `WARM` = `unique_layers=0`, `COLD` = `unique_layers=1`; `tok/s` copied verbatim from JSON):**

| Label | Backend | `T` (`affinity`) | `wval` (`ms/L`) | `wb64` (`ms/L`) | `tok` (`ms`) | `tok/s` | `FNV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `cold_nibble_core0_1t` | `nibble` | `1` (`0x1`) | `19.46` | `6.27` | `617.5` | `1.61` | `604635892eac119c` |
| `cold_nibble_pcore_1t` | `nibble` | `1` (`0x80`) | `7.62` | `1.28` | `213.7` | `4.68` | `604635892eac119c` |
| `cold_nibble_pcores_2t` | `nibble` | `2` (`0xc0`) | `2.69` | `0.70` | `81.3` | `12.29` | `604635892eac119c` |
| `cold_nibble_all_4t` | `nibble` | `4` (`0x0`) | `3.43` | `1.19` | `110.9` | `9.02` | `604635892eac119c` |
| `cold_nibble_all_8t` | `nibble` | `8` (`0x0`) | `2.68` | `1.04` | `89.2` | `11.21` | `604635892eac119c` |
| `core0_1t` | `nibble` | `1` (`0x1`) | `12.79` | `4.37` | `411.9` | `2.42` | `1a3a49fabd542725` |
| `pcore_1t` | `nibble` | `1` (`0x80`) | `2.78` | `0.52` | `79.3` | `12.60` | `1a3a49fabd542725` |
| `pcores_2t` | `nibble` | `2` (`0xc0`) | `1.67` | `0.40` | `49.5` | `20.21` | `1a3a49fabd542725` |
| `all_4t` | `nibble` | `4` (`0x0`) | `2.24` | `0.65` | `69.3` | `14.42` | `1a3a49fabd542725` |
| `all_8t` | `nibble` | `8` (`0x0`) | `1.75` | `0.68` | `58.4` | `17.12` | `1a3a49fabd542725` |
| `4plane_pcore_1t` | `4plane` | `1` (`0x80`) | `4.23` | `0.69` | `118.0` | `8.47` | `75ea90a07f164365` |
| `4plane_all_8t` | `4plane` | `8` (`0x0`) | `2.78` | `0.76` | `84.9` | `11.78` | `75ea90a07f164365` |
| `int3_pcore_1t` | `3plane` | `1` (`0x80`) | `3.91` | `0.52` | `106.2` | `9.41` | `93e597399b65c985` |
| `int3_all_8t` | `3plane` | `8` (`0x0`) | `2.07` | `0.62` | `64.5` | `15.51` | `93e597399b65c985` |
| `72b_core0_1t` | `nibble` | `1` (`0x1`) | `50.51` | `11.49` | `1984.0` | `0.50` | `11d0dd8ecede8525` |
| `72b_pcore_1t` | `nibble` | `1` (`0x80`) | `12.80` | `1.32` | `451.9` | `2.21` | `11d0dd8ecede8525` |
| `72b_pcores_2t` | `nibble` | `2` (`0xc0`) | `8.29` | `1.72` | `320.5` | `3.12` | `11d0dd8ecede8525` |
| `72b_all_4t` | `nibble` | `4` (`0x0`) | `7.70` | `1.72` | `301.5` | `3.31` | `11d0dd8ecede8525` |
| `72b_all_8t` | `nibble` | `8` (`0x0`) | `6.00` | `1.56` | `241.9` | `4.13` | `11d0dd8ecede8525` |
| `72b_4plane_all_8t` | `4plane` | `8` (`0x0`) | `8.27` | `1.34` | `307.7` | `3.24` | `e8b5c1359c5c3625` |
| `72b_int3_all_8t` | `3plane` | `8` (`0x0`) | `8.19` | `1.51` | `310.5` | `3.22` | `6ed4791fa6298525` |

**Linux `x86_64 Xeon AVX2` (`281`, `nproc = 2` vCPU, `W_val + INT8 WB64`; `7.2B 32L` has `0` `qemu-aarch64` rows; `tok/s` copied verbatim from JSON):**

| Label | Bits | Backend | `T` | `wval` (`ms/L`) | `wb64` (`ms/L`) | `tok` (`ms`) | `tok/s` | `FNV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `x86_15b_auto_1t` | `4` | `4plane` | `1` | `1.443` | `0.232` | `40.23` | `24.85` | `75ea90a07f164365` |
| `x86_15b_auto_2t` | `4` | `4plane` | `2` | `1.337` | `0.249` | `38.09` | `26.25` | `75ea90a07f164365` |
| `x86_15b_nib_1t` | `4` | `nibble` | `1` | `1.891` | `0.257` | `51.59` | `19.38` | `1a3a49fabd542725` |
| `x86_15b_i3_1t` | `3` | `3plane` | `1` | `1.146` | `0.226` | `32.94` | `30.35` | `93e597399b65c985` |
| `x86_15b_i3_2t` | `3` | `3plane` | `2` | `1.118` | `0.259` | `33.08` | `30.22` | `93e597399b65c985` |
| `qemu_15b_4p_1t` | `4` | `4plane` | `1` | `17.440` | `2.012` | `466.88` | `2.14` | `75ea90a07f164365` |
| `qemu_15b_nib_1t` | `4` | `nibble` | `1` | `16.750` | `2.476` | `461.44` | `2.16` | `1a3a49fabd542725` |
| `qemu_15b_i3_1t` | `3` | `3plane` | `1` | `16.107` | `2.397` | `444.13` | `2.25` | `93e597399b65c985` |
| `x86_72b_auto_1t` | `4` | `4plane` | `1` | `5.793` | `0.673` | `206.93` | `4.83` | `e8b5c1359c5c3625` |
| `x86_72b_auto_2t` | `4` | `4plane` | `2` | `4.990` | `0.615` | `179.38` | `5.57` | `e8b5c1359c5c3625` |
| `x86_72b_nib_1t` | `4` | `nibble` | `1` | `6.530` | `0.643` | `229.57` | `4.35` | `11d0dd8ecede8525` |
| `x86_72b_i3_1t` | `3` | `3plane` | `1` | `4.305` | `0.651` | `158.62` | `6.30` | `6ed4791fa6298525` |

**Within-Backend Cross-Platform FNV Checksum Parity** *(checksum evidence, not bytewise dump comparison; `4plane` vs. `nibble` use distinct per-mode benchmark initializations, whereas the separate common-input self-test verifies cross-backend equivalence `diff4 = 0`)*: **`1.5B 24L` (`3`-platform `Xeon == qemu == Snapdragon` at `T=1`, plus `Xeon T ∈ {1, 2}` and `Snapdragon T ∈ {1, 2, 4, 8}` as tabulated):** `nibble` = **`1a3a49fabd542725`**, `4plane` = **`75ea90a07f164365`**, `3plane` = **`93e597399b65c985`**. **`7.2B 32L` (`2`-platform `Xeon == Snapdragon`; `r281` has `0` `qemu` `32L` rows):** `nibble` = **`11d0dd8ecede8525`**, `4plane` = **`e8b5c1359c5c3625`**, `3plane` = **`6ed4791fa6298525`**.

---

## 7. Honest Negative Results & Scope Limits (`NR-23 #1..#7`)

- **`NR-23 #1` (`PTQ 1.58-bit` Retired for Frozen Models):** With honest `g=64` scaling (`138.00 MiB = 2.875 bpw`), `tern_nat_158b + WB64 + SV-Adam` yields **`19.951 PPL` (`+34.0%` over `FP16 14.884`)**, decisively beaten by `INT3_sym` (`156.00 MiB` `noWB`: `16.326`; `171.01 MiB` `+INT8 WB64 + SV-Adam`: `15.717`). Revisit `1.58-bit` only under future QAT/STE training.
- **`NR-23 #2` (`50%–90%` PTQ Block Pruning & `CSR 90%` in Activation-Sparse Regimes):** `50%/75%/90%` `16×64` PTQ pruning severely degrades held-out perplexity (`PPL 110.2–1,455.5`, naive Frob `374,174.0`, `blk50 + SV-Adam = 67.876`; `r257` measures PPL, not generated samples); unstructured `90%`-weight-zero `CSR` (`13,435,024 B`, `12.81 MiB/L`) is only **`1.44%` smaller** than dense `Base-3` (`13,631,488 B`, `13.00 MiB/L`). While `CSR 90%` is faster than `Block 16×64 Mask` at **`0%` act-zero** (`9.088` vs. `25.626 ms/L`, **`2.82×`**), it trails `Block 16×64 Mask` in the activation-sparse operating regime at `50%` act-zero (`45.433` vs. `21.379 ms/L`, **`2.13×`**) and `90.75%` act-zero (`16.234` vs. `8.761 ms/L`, **`1.85×`**). For comparison, `natural_45pct_zero` `CSR` (`70.42 MiB/L`) at `50%` act-zero reaches `243.18 ms/L` vs. `38.255 ms/L` (`6.36×`, hypothesized branch-misprediction/irregular-access overhead; no hardware performance counters collected).
- **`NR-23 #3` (Zero-Less `INT2_sym`, `ESSA`, & Ridge-`λ`):** `int2_sym` (`0.00%` exact zeros) collapses (`173.681 / 98.320 / 57.284 PPL`); `ESSA` `Sep-CMA-ES` trails gradient `Adam` on `1× T4`; increasing ridge `λ_rel` (`0.05 → 0.50 / 2.00`) degrades both `nat` and `blk50`.
- **`NR-23 #4` (`--bench-24l` Scope vs. Full `ARKAR001`):** `280`/`281` `--bench-24l` measures **`W_val + INT8 WB64` only** (`alloc_mib = 219.24 MiB` for `1.5B` cold [`unique_layers=1`], vs. `219.01 MiB` theoretical tensor size in `r275`; warm `unique_layers=0` reuses `9.13 MiB` `1.5B` / `35.26 MiB` `7.2B` single-layer storage) — NOT full `ARKAR001` (`1,250.06 MiB`, which exceeded `~398.2 MiB` available RAM on the **`3,686.7 MiB` = `3.60 GiB`** Snapdragon laptop). Attention, `ffn.key`, and `emb/head` add latency on full end-to-end decoding.
- **`NR-23 #5` (`279` Smoke Calibration & `en_water` Divergence):** `279`'s standalone binary test calibrated `WB64` on prompt activations (held-out `WikiText-2` quality is measured separately in `277`); `en_water` matched `2/12` tokens against PyTorch `FP32` (diverged after token 2).
- **`NR-23 #6` (`big.LITTLE` Barrier Hypothesis & `SV-Adam` Final-Step Check):** Static equal-column partitioning yielded slower `4t`/`8t` timings than `2×A76` on `1.5B COLD` (interpreted as `A76`-behind-`A55` barrier wait; no synchronization traces collected; cold `2×A76` vs. `1×A76` speedup `2.63×` may partly reflect DVFS/DRAM effects). In `259`/`277`, `best_step == 24` / `16` hit the final optimization step (possible nonconvergence; full step histories omitted from compact bundle) and `l1_to_zero = 0.08` produced `frac_zero_or_near0 = 0.0` (shrank `sv_stats.mean` to `0.8431`, zero exact zeros). `281` ran on a `2`-vCPU cloud VM (limiting `T=2+` scaling); `qemu-aarch64` validates correctness, not latency.
- **`NR-23 #7` (Standalone C11 Build Linkage & `x86_scalar` Dispatch):** The `3` additive C11 files enter **separate** standalone benchmark binaries: `hal_ternary_wval_sparse_q14_18.c` powers `255`/`256`, while existing `hal_q14_18.c` + `hal_int34_sym_bitplane_q14_18.c` + `arkond_int34_ar.c` build the `279–281` AR binaries (`r280.compiler_warnings_neon` confirms those exact `3` inputs; `x86_avx2 = 262,648 B` in `281`). None of the `3` new additive files are linked into the released `arkond` Rust binary (`build.rs`/`main.rs` untouched). Note `arkint_select_int4_backend` dispatches by compile-time architecture (`x86_64 → 4plane`, `ARM64 → nibble`), so `x86_scalar` also selects `4plane` in `281`. Note also in Appendix A that `r255_b90_90_blk_vs_nat_base3_x` (`242.0×`) is cross-row against `natural 45%` Base-3 (`508.037`), whereas same-row `block 90%` Base-3 (`147.138`) yields `70.1×` (`r255_b90_90_blk_vs_samerow_base3_x`).

---

## 8. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Report r255 (ternary_wval_sparse_dual_isa_report.json)` | `3709e33ac30d235f5a7da8eab940547628dc0af99746a3415613f5aa9d2a1810` |
| `Report r256 (ternary_wval_colmajor_v2_dual_isa_report.json)` | `0d996b0b78a3362691372e2c55e75705b910c425544ea78ef2845dfa62c8fcd6` |
| `Report r257 (rwkv7_15b_wval_block_prune_woodbury_t4_report.json)` | `5eaa1100ec4ff924a89f1c956b6f3b22c4d9cee6b933bd9b648f2059ad3cadfc` |
| `Report r258 (essa_sv_woodbury_rwkv7_15b_t4_report.json)` | `5e3ac9393b80c41f9a00d11cc01e13985a11069f2281e512b44f8e2428d9d608` |
| `Report r259 (woodbury_sv_adam_scaled_t4_report.json)` | `fbff52e3029055f121bd11a3bf4545fa1854023b8aaa188552311929fee51201` |
| `Report r274 (woodbury_sv_ternary_consilium_reviews.json)` | `da7248c923d8cd895b763dd0ec38173d86b79ca52febe43a25b30cb8cf14d7a5` |
| `Report r275 (equal_mib_int234_vs_ternary_pareto_t4_report.json)` | `8122270d7f9ece5b31281f0768b834d38779bc50f8934cec590971e80f897693` |
| `Report r276 (int34_sym_bitplane_dual_isa_report.json)` | `04cd48b6d2cddf3991737dbfe9c7abd3a01b49d98b2c959122dbb57c84585e0f` |
| `Report r277 (int34_u16_wb64_i8_parity_t4_report.json)` | `3ca902ef2012a79d95a163d1dc56b4765d8143d99a52622667ca5afdd2ee9849` |
| `Report r278 (int34_physical_snapdragon_arm64_report.json)` | `ca3436045271e8df064599e0cf9607eab7f6476c5329d749eb1bd26db42b6868` |
| `Report r279 (arkond_int34_24layer_ar_report.json)` | `9a539ee8390a8928c9d220a6503798badae4abc1d94558c3348fb1708875fe18` |
| `Report r280 (arkond_int34_ar_mt_snapdragon_arm64_report.json)` | `99ac5065d18dbbe906cbcfdccebfb2e94521dc7d424f818a202892f49cbdd378` |
| `Report r281 (arkond_int34_ar_linux_x86_qemu_report.json)` | `688a954f3f280bd7e0c814344d7ce8999b4363a9f8212c744deec77de1c60e78` |
| `Source arkond_native/src/hal_ternary_wval_sparse_q14_18.c` | `2aaeb3cb6794e6e6b6275258df23e46f50c0167c9033b9fcb643c5f2fad4e5a7` |
| `Source arkond_native/src/hal_int34_sym_bitplane_q14_18.c` | `06c7d9c9c540c3d718c4f9ed63f6f15bc36328f4431468f723677bf9754e0431` |
| `Source arkond_native/src/arkond_int34_ar.c` | `031e1ba1f681a649ae18d3e033d58e0d4d80aa3f5dc464cf2ab1dfd555453e2d` |
| `Source tpu_pallas_wkv7/arkon_woodbury_sv_calibrator.py` | `28e2f8d4709a54dc4616079a909425d567ef62176c68054463c2994319cf1878` |
| `Source tests/test_arkon_woodbury_sv_calibrator.py` | `f80f49473692299c7080d98c4306f33e098d08da903fa0c77e3a0ceb7464f74f` |
| `Exact Audit (arkon_v1_0_27_paper23_exact_audit.json)` | `45ab5d2bcead543953ea94df40e42f9bc8402e4fe59cc3717bc2e3694dc5274f` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`AI Pro` / `AI Ultra`; `AI Ultra` purchased `2026-12-13`; unverified Google subscription revocation `2026-12-18`). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. Local disk holds `0 B` model weights.

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Ratio (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r255_nat_90_blk_vs_base3_x` | `508.037 / 19.475` | `26.086624` | `26.1` |
| `r255_b90_90_blk_vs_nat_base3_x` | `508.037 / 2.099` | `242.037637` | `242.0` |
| `r255_b90_90_blk_vs_samerow_base3_x` | `147.138 / 2.099` | `70.099095` | `70.1` |
| `r255_u90_csr_smaller_than_base3_pct` | `(1 - 13435024 / 13631488) * 100` | `1.441251` | `1.44` |
| `r255_b90_90_blk_vs_csr_x` | `7.793 / 2.099` | `3.712720` | `3.71` |
| `r255_u90_csr_vs_blk_x` | `16.234 / 8.761` | `1.852985` | `1.85` |
| `r255_u90_0_blk_vs_csr_x` | `25.626 / 9.088` | `2.819762` | `2.82` |
| `r255_u90_50_csr_vs_blk_x` | `45.433 / 21.379` | `2.125123` | `2.13` |
| `r255_nat_50_csr_vs_blk_x` | `243.18 / 38.255` | `6.356816` | `6.36` |
| `r256_nat_90_v2_avx2_vs_v1_x` | `24.698 / 2.67` | `9.250187` | `9.25` |
| `r256_nat_90_v2_q24_vs_v1_x` | `24.698 / 3.951` | `6.251076` | `6.25` |
| `r256_nat_90_v2_avx2_vs_r255_base3_x` | `508.037 / 2.67` | `190.276030` | `190.3` |
| `r256_b75_90_v2_avx2_vs_v1_x` | `6.592 / 0.64` | `10.300000` | `10.30` |
| `r256_b90_90_v2_avx2_vs_v1_x` | `2.595 / 0.358` | `7.248603` | `7.25` |
| `r257_b75_frob_vs_energy_ppl_x` | `374173.974 / 364.264` | `1027.205472` | `1027.2` |
| `r257_b90_wb64_ppl_reduction_pct` | `(1 - 624.735 / 1455.497) * 100` | `57.077548` | `57.1` |
| `r259_nat_sv_gap_closed_pct` | `(21.78 - 19.951) / (21.78 - 14.884) * 100` | `26.522622` | `26.5` |
| `r259_blk50_sv_ppl_drop_pct` | `(1 - 67.876 / 137.273) * 100` | `50.554006` | `50.6` |
| `r259_nat_l1_over_fp16_pct` | `(19.951 / 14.884 - 1) * 100` | `34.043268` | `34.0` |
| `r275_scalar24_minus_sv_wd1_ppl` | `(21.165 - 19.964) / 1` | `1.201000` | `1.201` |
| `r280_total_phys_gib` | `3686.7 / 1024` | `3.600293` | `3.60` |
| `r276_int4_4p_vs_nibble_90_x` | `8.516 / 7.325` | `1.162594` | `1.16` |
| `r276_int4_4p_vs_nibble_0_x` | `54.577 / 37.815` | `1.443263` | `1.44` |
| `r276_int3_vs_int4_4p_0_x` | `37.815 / 31.745` | `1.191211` | `1.19` |
| `r276_int3_plus_wb64_tok_s` | `1000 / 265.6` | `3.765060` | `3.77` |
| `r277_int3_wb_i8_compress_x` | `768.0 / 171.01` | `4.490965` | `4.49` |
| `r277_int4_wb_i8_compress_x` | `768.0 / 219.01` | `3.506689` | `3.51` |
| `r278_sd15_nib_vs_4p_90_x` | `21.807 / 11.693` | `1.864962` | `1.86` |
| `r278_sd15_nib_vs_3p_90_x` | `15.951 / 11.693` | `1.364149` | `1.36` |
| `r278_sd15_nib_vs_3p_0_x` | `206.87 / 63.625` | `3.251395` | `3.25` |
| `r278_sd72_nib_vs_4p_0_x` | `481.812 / 248.565` | `1.938374` | `1.94` |
| `r278_sd72_nib_vs_3p_88_x` | `62.981 / 52.769` | `1.193523` | `1.19` |
| `r278_sd72_nib_vs_3p_90_x` | `53.28 / 42.831` | `1.243959` | `1.24` |
| `r281_15b_nib_vs_4p_1t_x` | `51.59 / 40.23` | `1.282376` | `1.28` |
| `r281_72b_nib_vs_4p_1t_x` | `229.57 / 206.93` | `1.109409` | `1.11` |
| `r280_a55_core0_vs_a76_core7_x` | `378.15 / 79.5` | `4.756604` | `4.76` |
| `r280_cold_2xA76_vs_1xA76_x` | `213.66 / 81.31` | `2.627721` | `2.63` |
