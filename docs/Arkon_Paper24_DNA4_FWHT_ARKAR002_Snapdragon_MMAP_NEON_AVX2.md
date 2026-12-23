# Auditing `DNA4-RWKV` Signed-FWHT on Uniform `INT4_sym`, `ARKAR002` (`827.88 MiB`), Live Scalar-Dense `--mmap` on Snapdragon 7c ARM64, Isolated `NEON` Benchmarks, and Full-Model `AVX2` Profiling

**Arkon `v1.0.28` — Engineering Technical Note / Preprint #24**  
**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661))  
**Date:** `2026-12-23` · **License:** `Apache-2.0`  
**Follows:** Software `v1.0.27` ([`10.5281/zenodo.25558191`](https://doi.org/10.5281/zenodo.25558191), Concept [`10.5281/zenodo.25245857`](https://doi.org/10.5281/zenodo.25245857)) · Note / Preprint #23 ([`10.5281/zenodo.25559440`](https://doi.org/10.5281/zenodo.25559440), Concept [`10.5281/zenodo.25559439`](https://doi.org/10.5281/zenodo.25559439)) · Note #22 ([`10.5281/zenodo.25546001`](https://doi.org/10.5281/zenodo.25546001))  
**Honest Status:** **Self-deposited CERN Zenodo engineering technical note / preprint** (multi-vendor LLM Consilium audited; **not peer-reviewed by an academic journal or conference**). Empirical benchmark & additive zero-float ISO C11 implementation note — **not** a novel quantization or rotation theory. All referenced C11 files remain **standalone benchmark sources unlinked from the released Rust `arkond` binary**.

---

## Abstract

Inspired by `ziq-ao/DNA4-RWKV` (*Dynamical Neural Adaptation from a 4-bit Prior*, last push `2026-09-11`), which combines seeded orthogonal rotations, 4-bit `NF4`, online continual fine-tuning, and arithmetic coding (and explicitly notes that *"cross-hardware bitwise identity is not guaranteed"* under floating-point CUDA/PyTorch execution), we ask three narrow engineering questions for frozen `RWKV7-World-1.5B` (`ARKAR001` `1,250.06 MiB`): (1) does kurtosis-minimizing signed `FWHT` rotation help **uniform** `INT4_sym g=64` dense layers (`att/fk/head`), (2) can an unrotated mixed-precision container (`ARKAR002`, `827.88 MiB`, size reduced by **`33.77%`** from `1,250.06 MiB`) run end-to-end across all 24 layers on a physical **Qualcomm Snapdragon 7c ARM64** laptop (`3,686.7 MiB` = **`3.60 GiB`** OS-visible RAM; 4 GB-class SKU) starting with only `522.7 MiB` free RAM via zero-copy `--mmap`, and (3) how much speedup do bit-exact `NEON`/`AVX2` 2-row-unrolled dense GEMV kernels and disjoint-row multithreading unlock?

Across `6` new immutable JSON reports (`r282`–`r287`, plus Paper #23 baseline `r279`):
1. **Honest `FWHT` Non-Adoption (`r282`):** Signed `FWHT` (`best-of-100` kurtosis search, `38.7 s`) reduced kurtosis on **`121/121`** dense matrices (`avg 5.146 -> 3.781`, `max 31.195 -> 13.91`), yet shifted frozen uniform `INT4_sym g=64` dense-only `test PPL` from `16.636 -> 16.626` (**`-0.010`**; `1-seed` was `+0.050` worse at `16.686`), while improving `dev` (`11.987 -> 11.779`) and `INT3_sym` dense (`25.915 -> 23.966`, **`-1.949`** PPL, still unusable) and slightly worsening zero-order Shannon entropy (`3.5723 -> 3.5977 bpw`). In the **`FWHT`-rotated `r282` ablation** (closest measured proxy; unrotated `head8` WikiText-2 PPL was **not** directly measured), keeping **`head.weight`** at `INT8` (**`+60.32 MiB`** container delta vs `all-INT4`) recovered **`-0.782`** dense test PPL (`16.626 -> 15.844`) and **`-0.834`** combined experimental **`v2 FWHT ARKAR`** PPL (`17.803 -> 16.969`). *(Scope caveat: `DNA4-RWKV` uses `NF4` + online adaptation + arithmetic coding; this result does **not** test or refute `DNA4-RWKV`.)*
2. **Live Physical 24-Layer `--mmap` Execution & Cross-Platform FNV Parity (`r283`–`r285`):** Implementing unrotated **`ARKAR002`** (`att/fk/emb` = `INT4_sym g=64 u16` nibble, `head` = `INT8 Q24`, `W_val` = `INT3_sym` 3-plane + `u16` + `WikiText-2 train[:140000]` `INT8 WB64` calibrated in `r283`; **`827.88 MiB`**) with zero-copy `--mmap` (`CreateFileMappingA`/`MapViewOfFile` on Windows, `mmap` on POSIX) enabled live 24-layer `RWKV7-World-1.5B` generation with a zero-float `MSVC 14.44 ARM64` build on physical **Snapdragon 7c** (`522.7 MiB` free RAM at start -> `1,246.0 MiB` at end, `0` OOM; pre-SIMD `r284` self-test binary `250,368 B`, `r285` `--mmap` binary size not recorded in JSON). Warm scalar-dense execution hit **`0.961 s/tok`** (`1.04 tok/s`, `1×A76`) on `en_paris` and **`0.935 s/tok`** (`1.07 tok/s`, `2×A76`) on `ru_moscow` (`1×A55` = `4.839 s/tok`, **`5.03×`** slower by `compute_sec`). `gen_ids`, `state_fnv`, and `logits_fnv` checksums matched across **3 platforms** (`Linux x86_64 AVX2 == qemu-aarch64 == physical Snapdragon 7c`) on **`en_paris` only** (`22369e40152fd03d` / `66b646d55433c4f1`), and across **2 platforms** (`x86_64 == Snapdragon 7c`) on **`en_water`** (`6279242a9e4e13f4`, `2/12` tokens vs `FP32`) and **`ru_moscow`** (`d27f3afc1e6deb49`, `12/12`).
3. **`NEON`/`AVX2` 2-Row-Unrolled Dense GEMV & ThreadPool Fixes (`r286`–`r287`):** Separate from the pre-SIMD `r284` baseline self-tests, adding bit-exact SIMD + disjoint-row multithreading (`att/fk/head`), fixing two caught bugs (per-pool `wargs[]` deadlock and `PoolJob` designated initializers), and verifying **`0` warnings** across `GCC x86_64`/`GCC aarch64`/`MSVC ARM64` plus **`0` FP instructions** in all 4 audited GCC objects (`r283`/`r287`; no MSVC `dumpbin` performed) delivered **`2.90×`** combined SIMD+threading full end-to-end `ARKAR002` speedup on cloud `Xeon` (`15,359 -> 5,290 ms`, **`3.02 tok/s`** at `T=2`) and **`6.46×`** on the isolated physical Snapdragon 7c `head [65536×2048] INT8` GEMV benchmark (`128.192 -> 19.858 ms`, **`6.29 GiB/s`** raw weights), cutting isolated synthetic-buffer dense GEMV `24×(4×att+fk)+head` from `530.33` to **`212.96 ms/tok`** (**`2.49×` synthetic projection**; full `828 MiB --mmap NEON` rerun on Snapdragon unmeasured).

---

## 1. Prior Art, Motivation & Scope

- **`ziq-ao/DNA4-RWKV`** ([GitHub](https://github.com/ziq-ao/DNA4-RWKV), `pushed_at: 2026-09-11`; based on `RWKV-LM` and `NNCP` by Fabrice Bellard; repository lists no SPDX license field and notes it follows the `RWKV-LM` license plus original `NNCP` license): achieves `enwik9 = 105,554,360 B (0.844435 bpb)` including a `68,812 B` decoder (`105,485,548 B` data-side archive) using an `RWKV-7 x070 L5-D512` (`V=16,384, ctx=2,048`) prior, seeded orthogonal rotations, `4-bit NF4`, synchronized online fine-tuning, and arithmetic coding (`17.41 h` train / `2.37 h` compress / `2.64 h` decompress on `RTX 4090 + Xeon 8352Y`, `17.30 GiB` peak VRAM). Crucially, its README states: *"GPU architecture, CUDA, driver, PyTorch, and DeepSpeed versions can change floating-point evaluation and cause training trajectories or compressed archive bytes to diverge... cross-hardware bitwise identity is not guaranteed."*
- **Arkon Prior Context (`v1.0.27` / Paper #23, [`10.5281/zenodo.25559440`](https://doi.org/10.5281/zenodo.25559440); base weights `BlinkDL RWKV-7`, [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456), `Apache-2.0`):** `ARKAR001` compressed only `W_val` (`INT3_sym` `171.01 MiB`, `13.7%` of `1,250.06 MiB`), leaving dense matrices (`att/fk/emb/head`) in `INT8 Q24` (`~1,079 MiB`, `86.3%`). Consequently, Paper #23 could only run `W_val+WB64` (`--bench-24l`) on the Snapdragon 7c laptop (`~398 MiB` free RAM at that time). Note #23 also calibrated `WB64` on prompt activations in `r279` (smoke check only).
- **Arithmetic & Provenance Rules:** Manuscript-recomputed derived ratios/differences use `Decimal(ROUND_HALF_UP)` from raw JSON values (Appendix A); inherited JSON aggregates (e.g., `r286` `projected_dense_ms_per_tok`) are reported verbatim alongside displayed-input sums. No model weights remain on local `C:` (`rwkv7_15b_arkar002.arkar` `868,091,136 B` was deleted immediately after `r285`).

---

## 2. Signed-`FWHT` & Uniform `INT4_sym` Dense Ablation (`r282`)

We did **not** rotate `W_val` because rotating `W_val` destroys `88.7–90.75%` `ReLU²` activation sparsity and breaks zero-skip. All `121` dense projection/output matrices (`blocks.*.att.{r,k,v,o}`, `blocks.*.ffn.key`, `head`) have power-of-two input dimension `d_in = 2,048 = 2¹¹` (`FWHT` round-trip max error `7.152557373046875e-07`); `emb` is a lookup table (unrotated). Hygiene checks confirmed **`head_eq_emb = false`** (`head_emb_cos512 = 0.0041`, untied) and **`dead_l0_att_v1_v2 = [false, false]`**. Evaluation used the same 4-way disjoint `WikiText-2` split as Paper #23 (`FP16 test PPL = 14.884`, `BPB = 0.86921`, `dev PPL = 10.800`).

Kurtosis search across `121` matrices × `100` signed-`FWHT` trials (`38.7 s` on `Tesla T4`) reduced kurtosis on **`121/121`** matrices: `avg 5.146 -> seed1 3.814 -> best100 3.781` (`max 31.195 -> 13.91`; control `W_val L12: 3.582 -> 3.133`).

### 2.1. Dense-Only Ablation (`W_val = FP16`, `r282`)

| Label | `att_fk / emb / head` bits | Seed | Avg `rel_L2` | `test PPL` (`Δ` vs FP16) | `dev PPL` | `test BPB` | Full `ARKAR` (`+W_val i3+wb`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_int8_q24_ref` | `8/8/8` | `none` | `0.00989` | `14.903` (`+0.019`) | `10.807` | `0.86963` | `1250.06` MiB |
| `dense_int4_sym_norot` | `4/4/4` | `none` | `0.10440` | `16.636` (`+1.752`) | `11.987` | `0.90505` | `767.56` MiB |
| `dense_int4_sym_fwht_1seed` | `4/4/4` | `seed1` | `0.10018` | `16.686` (`+1.802`) | `11.884` | `0.90601` | `767.56` MiB |
| `dense_int4_sym_fwht_k100` | `4/4/4` | `k100` | `0.10012` | `16.626` (`+1.742`) | `11.779` | `0.90485` | `767.56` MiB |
| `dense_int4_fwht_k100_emb8` | `4/8/4` | `k100` | `0.09933` | `16.489` (`+1.605`) | `11.743` | `0.90218` | `827.88` MiB |
| `dense_int4_fwht_k100_head8` | `4/4/8` | `k100` | `0.09936` | `15.844` (`+0.960`) | `11.272` | `0.88934` | `827.88` MiB |
| `dense_int4_fwht_k100_emb8_head8` | `4/8/8` | `k100` | `0.09858` | `15.719` (`+0.835`) | `11.237` | `0.88680` | `888.19` MiB |
| `dense_int3_sym_norot` | `3/4/3` | `none` | `0.21531` | `25.915` (`+11.031`) | `19.155` | `1.04773` | `655.56` MiB |
| `dense_int3_sym_fwht_k100` | `3/4/3` | `k100` | `0.20737` | `23.966` (`+9.082`) | `16.704` | `1.02257` | `655.56` MiB |

### 2.2. Combined Full `ARKAR` Stack (`W_val = INT3_sym u16 + INT8 WB64`, unrotated, `r282`)

| Assembly | Size (MiB) | `noWB test PPL` | `+INT8 WB64 test PPL` (`BPB`) | `+SV-Adam 16 i8` |
| :--- | :---: | :---: | :---: | :---: |
| `v1_dense_i8_wval_i3_wb64` | `1250.06` | `16.338` | `15.935` (`0.89118`) | — |
| `v2_dense_i4_norot_wval_i3_wb64` | `767.56` | `18.345` | `17.850` (`0.92771`) | — |
| `v2_dense_i4_fwht_k100_wval_i3_wb64` | `767.56` | `18.314` | `17.803` (`0.92688`) | `17.571` (`0.92264`, dev `12.468`) |
| `v2_dense_i4_fwht_head8_wval_i3_wb64` | `827.88` | `17.480` | `16.969` (`0.91143`) | — |

**Key `r282` findings & honest caveats:**
- **`FWHT` does not pay off on frozen uniform `INT4_sym g=64`:** `test PPL` moved by **`-0.010`** (`16.636 -> 16.626`; `1-seed` degraded by `+0.050` to `16.686`), though `dev PPL` dropped monotonically (`11.987 -> 11.884 -> 11.779`, `-0.208`) and `INT3_sym` dense improved strongly (`25.915 -> 23.966`, `-1.949`, still far behind `FP16`).
- **The real lever is `head = INT8`:** keeping `head.weight` at `INT8` (`+60.32 MiB`, `767.56 -> 827.88 MiB`) recovered **`-0.782`** dense `test PPL` (`16.626 -> 15.844`) and **`-0.834`** combined `ARKAR` PPL (`17.803 -> 16.969`), whereas `emb = INT8` recovered only **`-0.137`**.
- **Critical caveat (no untested conflation):** `v2_dense_i4_fwht_head8_wval_i3_wb64` (`16.969` PPL) **used `FWHT` on `att/fk`**, whereas `ARKAR002` (`r283`–`r287`) **omits `FWHT`**. Exact `WikiText-2` PPL of unrotated `head8` was **not** directly measured in `r282`; based on the `all-INT4` `norot` vs `FWHT` gap (`+0.047` PPL with `WB64_i8`), unrotated `ARKAR002` is expected around `~17.0` PPL (estimate only). Likewise, `WB64` `cal_z_samples` in `r282` came from `FP16` dense activations (not re-captured under `INT4`), and `SV-Adam 16` was only run on `767.56 MiB v2` (`17.803 -> 17.571`, **`-0.232`**), not on `827.88 MiB head8`.

### 2.3. Zero-Order Shannon Entropy Audit & Real `zlib -9` Check (`r282`)

| Weight Stream | Elements | Raw `bpw` / MiB | Shannon `bpw` / MiB | Theoretical Saving | Zero % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `wval_int3_sym_unrotated` | `402,653,184` | `3.000` / `144.00` | `2.5432` / `122.07` | **`-15.23%`** | `28.27%` |
| `dense_att_fk_int8_q24` | `805,306,368` | `8.000` / `768.00` | `7.0820` / `679.87` | **`-11.48%`** | `1.44%` |
| `dense_att_fk_int4_norot` | `805,306,368` | `4.000` / `384.00` | `3.5723` / `342.94` | **`-10.69%`** | `14.21%` |
| `dense_att_fk_int4_fwht_k100` | `805,306,368` | `4.000` / `384.00` | `3.5977` / `345.38` | **`-10.06%`** | `13.48%` |
| `emb_int4_norot` | `134,217,728` | `4.000` / `64.00` | `3.5816` / `57.31` | **`-10.46%`** | `14.00%` |
| `head_int4_norot` | `134,217,728` | `4.000` / `64.00` | `3.5935` / `57.50` | **`-10.16%`** | `13.54%` |
| `head_int4_fwht_k100` | `134,217,728` | `4.000` / `64.00` | `3.5977` / `57.56` | **`-10.06%`** | `13.45%` |

Note: `ac_est_mib` is the **theoretical zero-order Shannon lower bound** (not an arithmetic coder output). On the single real tensor tested (`blocks.12.att.output.weight (2048x2048 INT4_sym FWHT)`, **rotated `FWHT`**, `2,097,152 B` packed nibbles): theoretical Shannon = `1,896,906 B` (`-9.55%`), **`zlib -9` on packed nibbles** = **`1,916,095 B`** (**`-8.63%`**, only `0.92 pp` gap), while `zlib -9` on unpacked `uint8` indices = `2,184,190 B` (`+4.15%`, larger than raw nibbles). `FWHT` slightly worsened dense `INT4` Shannon entropy (`3.5723 -> 3.5977 bpw`).

---

## 3. `ARKAR002` Format (`827.88 MiB`), `WB64` Fix & Cross-Platform Verification (`r283`–`r284`)

`ARKAR002` extends `arkond_native/src/arkond_int34_ar.c` strictly additively (retaining the `ARKAR001` header/load path; magic guard verified in `r284`, no `ARKAR001` regression inference re-run in `r283`–`r287`): `h[13] = dense_bits | (emb_bits << 8) | (head_bits << 16)`, row-major bias-8 `INT4_sym g=64 u16` nibbles for `att.{r,k,v,o}`, `ffn.key`, and `emb` (**no `FWHT`**), `head` in `INT8 Q24`, and all 24 `W_val` layers in `INT3_sym` 3-plane + `u16` + `INT8 WB64`. File size reduced by **`33.77%`** from `1,250.06 MiB` (`ARKAR001`, `r279`) to **`827.88 MiB`** (**`-422.18 MiB`**).

**Closing `r279`'s calibration caveat:** Unlike Paper #23's `r279` (which calibrated `WB64` on prompt activations), `r283` attests `INT8 WB64` calibration on **`disjoint Salesforce/wikitext-2-raw-v1 train[:140000] (1024 sampled ReLU^2 vectors/layer)`**; downstream reports (`r285`, `r287`) consume the exported `ARKAR002` model file rather than recalibrating it.

**Build & self-test hygiene (`r283`–`r284`):**
- `r283` (Linux `GCC 13.3` + `aarch64-linux-gnu-gcc`): `x86_avx2 = 266,824 B`, `arm64_static = 858,472 B`, **`zero_warnings = true`**, **`0` FP instructions** in `objdump -d` on all 4 objects (`x86_ar`, `x86_i34`, `arm64_ar`, `arm64_i34`).
- `r284` (physical Snapdragon 7c `MSVC 14.44 ARM64 /O2 /std:c11 /W3`): `neon = 250,368 B`, `scalar = 249,344 B`, **`0` warnings**, **`14/14` self-tests PASS** (`auto -> nibble`, `diff_mt = 0`, `magic_guard_arkar001_002_ok = true`, parity `e0ab94c3c8c96033 3c801ae378f39f1c 3c801ae378f39f1c 2078bb74506ef375 0`). *Note: no MSVC disassembly (`dumpbin`) count was recorded.*
- `r283` wall speedup vs `r279` (`ARKAR001`) on cloud `Xeon`: `en_paris` `16.44 -> 9.18 s` (**`1.79×`**), `en_water` `18.03 -> 10.25 s` (**`1.76×`**), `ru_moscow` `19.49 -> 9.63 s` (**`2.02×`**); `qemu-aarch64` `en_paris` `115.4 -> 60.84 s` (**`1.90×`**).

---

## 4. Live 24-Layer `ARKAR002` (`827.88 MiB`) on Physical Snapdragon 7c via Zero-Copy `--mmap` (`r285`)

To avoid `malloc(828 MiB)` OOM on the `3,686.7 MiB` (**`3.60 GiB`**) Qualcomm Snapdragon 7c laptop (`522.7 MiB` free RAM at start after closing browser tabs; `1,246.0 MiB` free at end), `--mmap` (`CreateFileMappingA`/`MapViewOfFile` on Windows, `mmap(PROT_READ, MAP_PRIVATE)` on POSIX) was added to `arkond_int34_ar.c`. The exported model (`rwkv7_15b_arkar002.arkar`, `868,091,136 B`) was transferred via a 6-thread Python HTTPS `Range:` fallback (JSON field `rclone_download_sec = 1461.1` records elapsed download time, avg **`0.57 MiB/s`**; proxy TLS blocked `rclone`) and deleted immediately after the test (`0 B` on `C:`).

### 4.1. End-to-End Greedy 12-Token Prompts (`r285`, `--mmap --threads 2 --affinity 0xc0`, pre-SIMD scalar dense)

| Prompt Tag | `load_ms` | `compute` (`s/tok`)* | `vs PT FP32` (`r283`) | `ReLU²` 0% | `state_fnv` | `logits_fnv` | Cross-Platform Parity Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `en_paris` (cold) | `70` | `22.32 s` (`1.395`) | **`12/12`** | `89.36%` | `22369e40152fd03d` | `66b646d55433c4f1` | **3-platform** (`x86_64 == qemu == SD 7c`) |
| `en_water` (warm) | `1` | `17.29 s` (`0.961`) | `2/12`† | `88.16%` | `6279242a9e4e13f4` | `14a9c4a2de4f29a3` | **2-platform** (`x86_64 == SD 7c`)‡ |
| `ru_moscow` (warm) | `0` | `16.83 s` (`0.935`) | **`12/12`** | `89.24%` | `d27f3afc1e6deb49` | `549443ea886b8325` | **2-platform** (`x86_64 == SD 7c`)‡ |

*`s/tok = (elapsed_ms / 1,000) / (prompt_tokens + gen_tokens - 1)` (`16` forward steps for `en_paris`, `18` for `en_water`/`ru_moscow`). †`en_water` output: `" Celsius, but it can be boiled at higher temperatures.
"` (grammatically coherent, scientifically imprecise without pressure caveat; `FP32`: `" Celsius, or 212 degrees Fahrenheit.
The"`). ‡`qemu-aarch64` was only executed on `en_paris` in `r283` and `r287`; although `r285` JSON sets `exact_match_vs_283_x86_and_qemu: true` / `all_3platform_exact_bit_match: true`, this note intentionally narrows those two prompts to 2-platform parity.*

### 4.2. Core & Thread Scaling on Live `827.88 MiB` `--mmap` (`r285`, `en_paris`, pre-SIMD scalar dense)

| Config | Threads (affinity) | `compute_sec` | `s/tok` | `wall_sec` | Exact vs `r283` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pcore_1t_a76`** | `1` (`0x80`, `1×A76`) | **`15.38 s`** | **`0.961`** (`1.04 tok/s`) | **`15.76 s`** | `true` |
| `pcores_2t_2xa76` | `2` (`0xc0`, `2×A76`) | `15.54 s` | `0.971` | `15.88 s` | `true` |
| `all_8t` | `8` (`0x0`, `2×A76+6×A55`) | `19.25 s` | `1.203` | `19.69 s` | `true` |
| `ecore_1t_a55` | `1` (`0x1`, `1×A55`) | `77.43 s` | `4.839` | `78.31 s` | `true` |

Why `2×A76` did not beat `1×A76` in `r285`: only `W_val + WB64` was multithreaded, while dense `att/fk/head` ran single-threaded scalar C. Meanwhile, `8t` slowed down (hypothesized barrier stalls behind `A55`, which is **`5.03×`** slower than `A76`; no sync traces collected). Matched 2-thread cold `en_paris` (`22.32 s`) paid **`+6.78 s`** vs warm `2×A76` (`15.54 s`), likely from initial `--mmap` page faults (not directly instrumented).

---

## 5. Bit-Exact `NEON` + `AVX2` (2-Row Unroll) Dense GEMV Accelerator (`r286`–`r287`)

Upgraded `arkond_int34_ar.c` (`77,752 B`, `1,709 L`, **superseding** Paper #23's `48,870 B` snapshot strictly additively) adds:
- `ar_gemv_i4_u16_slice` (`NEON` + `AVX2`, 2-row unroll with pre-deinterleaved `x_even`/`x_odd`) for `att.{r,k,v,o}` and `ffn.key`;
- `ar_gemv_i8_q24_slice` (`NEON vpadalq_s32` + `AVX2`, 2-row unroll, `256`-element chunks so each `int32x4` lane accumulates `<= 64` products: `64 × 127 × 2¹⁷ ≈ 1.065e9 < INT32_MAX`, loose `128`-bound `1.073e9`, `0` overflow) for `head` and low-rank projections;
- `TASK_GEMV_I8` / `TASK_GEMV_I4` in `ThreadPool` (disjoint row ranges `[r0, r1)`, bit-exact across tested thread counts — keeping pre-SIMD `r284` baseline self-tests [`T ∈ {1,2,4,8}`] separate from accelerator validation: `r286` aggregate `parity_exact_neon_eq_scalar_eq_mt = true` / `diff_mt = 0` with matrix timings at `T ∈ {1,2,8}`, `r287` `T ∈ {1,2}` `x86_avx2` `en_paris`) plus integer phase timers (`att_ms`, `lr_ms`, `wkv_ms`, `wo_ms`, `fk_ms`, `wv_ms`, `head_ms`).

**Two real bugs caught & fixed during `r286`/`r287` development:**
1. Adding new fields to `PoolJob` shifted positional initializers in `run_self_test` / `run_bench_24l`; moved new fields to the struct tail and converted initializers to C11 designated `.field = ...`.
2. Global `static WorkerArg g_wargs[]` caused overwrites/deadlock when multiple `ThreadPool` instances existed concurrently; moved `wargs[AR_MAX_THREADS]` inside `struct ThreadPool`.

### 5.1. Isolated Dense Matrix Benchmarks on Physical Snapdragon 7c (`r286`, `MSVC 14.44`, `0` `/W3` warnings)

Bit-exact parity (aggregate `r286` JSON flags; matrix timings recorded at `T ∈ {1,2,8}`, `T=4` not individually enumerated in `r286`): `NEON == SCALAR`, `diff_mt = 0`, `i8_fnv = 575f32d136d2138d`, `i4_fnv = aae4f345f4db6c97`, `INT8` overflow stress (`±2¹⁷ × ±127` across `2,048` elems = `3.4e10 > INT32_MAX`): `row0 = 639696587` (`NEON == SCALAR`).

| Matrix / Aggregate | `SCALAR 1×A76` | `NEON 1×A76` | `SCALAR 2×A76` | **`NEON 2×A76`** | `NEON all_8t` | `NEON 2×A76` vs `SCAL 1×A76` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `att_2048x2048_i4` (`ms`) | `2.029` | `1.547` | `1.661` | **`1.05`** | `1.044` | **`1.93×`** |
| `fk_8192x2048_i4` (`ms`) | `8.64` | `6.652` | `5.406` | **`3.846`** | `3.601` | **`2.25×`** |
| `head_65536x2048_i8` (`128 MiB`, `ms`) | `128.192` | `41.21` | `78.144` | **`19.858`** | `22.587` | **`6.46×`** |
| `24×(4×att + fk) + head` (`ms/tok`) | `530.33` | `349.37` | `367.34` | **`212.96`** | `209.23`* | **`2.49×`** |

*`r286` rounding erratum note:* `r286` JSON reports `all_8t = 209.23` and `SCAL 1×A76 = 530.33` (underlying internal precision unavailable), whereas displayed-row sums `24×(4×1.044+3.601)+22.587 = 209.235` and `24×(4×2.029+8.640)+128.192 = 530.336` round under `HALF_UP` to **`209.24`** and **`530.34`** (while `NEON 2×A76` `212.962 -> 212.96`). Headline ratios (`2.49×`, `2.53×`) hold unchanged.

At `19.858 ms`, `head_65536x2048_i8` (`128.00 MiB` raw `INT8` weights, excluding small Q24 scales) streams **`6.29 GiB/s`** on `2×A76` (`3.94×` over `SCALAR 2×A76`, `3.11×` at `1×A76`). **Strict honesty caveat:** `r286` standalone benchmark executables (`neon = 212,992 B`, `scalar = 208,896 B`) did **not** re-run the full `827.88 MiB` `ARKAR002` file via `--mmap` on Snapdragon (avoiding a second `~24 min` download over the `0.57 MiB/s` proxy). Subtracting the synthetic dense saving (`317.37 ms`) is a **projection only**, not a measured live full-token speedup.

### 5.2. Full `827.88 MiB` `ARKAR002` End-to-End Profiling (`r287`, Cloud `Xeon` & `qemu-aarch64`, `0` warnings, `0` FP)

Binaries: `x86_avx2 = 275,248 B`, `x86_scalar = 197,472 B`, `arm64_static = 858,464 B`. **`all_exact_match_vs_283_285 = true`**.

| Run (`en_paris`, `5+12` tok) | Total `ms` | `s/tok` | `att` | `lr` | `wkv` | `wo` | `fk` | `wv` | `head` | Unattr. (`emb/LN/misc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `x86_scal_1t` | `15359` | `0.960` | `3302` | `1196` | `180` | `1102` | `4331` | `2307` | `2898` | `43` |
| `x86_avx2_1t` | `5827` | `0.364` | `1573` | `362` | `204` | `548` | `2060` | `554` | `496` | `30` |
| **`x86_avx2_2t`** | **`5290`** | **`0.331`** (`3.02 tok/s`) | `1376` | `395` | `212` | `470` | `1791` | `552` | `450` | `44` |
| `qemu_arm_1t` | `41179` | — | `10856` | `2280` | `1248` | `3610` | `14425` | `4396` | `4217` | `147` |

*(Additional `r287` `x86_avx2_1t` verified prompts: `en_water` `6757 ms`, `state_fnv=6279242a9e4e13f4`; `ru_moscow` `6814 ms`, `state_fnv=d27f3afc1e6deb49`.)* Speedups of `x86_avx2_2t` vs `x86_scal_1t`: overall **`2.90×`** (vs `r283` `elapsed_ms=8,648`: **`1.63×`**), `head` **`6.44×`**, `wv` **`4.18×`**, `fk` **`2.42×`**, `att` **`2.40×`**.

---

## 6. Consolidated Negative Results & Boundaries (`NR-24 #1..#6`)

| ID | Negative Result / Boundary | Exact Evidence |
| :--- | :--- | :--- |
| **`NR-24 #1`** | Kurtosis-min signed `FWHT` improves frozen uniform `INT4_sym g=64` test PPL by only `0.010` | `16.636 -> 16.626` (`-0.010` PPL; `1-seed` `+0.050` worse); entropy `3.5723 -> 3.5977 bpw` (`r282`) |
| **`NR-24 #2`** | Dense `INT3_sym` (`emb=4`) fails severely even with `FWHT k100` | `25.915 -> 23.966` PPL (`+9.082` vs `FP16 14.884`, `r282`) |
| **`NR-24 #3`** | Unpacked `uint8` indices inflate `zlib -9` size; `head` and `emb` are untied (not identical; lossless weight tying unavailable) | `zlib -9` `uint8` `+4.15%` vs raw nibbles (`r282`); `head_emb_cos512 = 0.0041` |
| **`NR-24 #4`** | `ARKAR002` `en_water` diverges after token 2 vs `FP32` (imprecise wording) | `2/12` match; `"but it can be boiled at higher temperatures."` (`r283`/`r285`/`r287`) |
| **`NR-24 #5`** | `all_8t` slows live `ARKAR002` vs `1×A76` on asymmetric `6×A55+2×A76` Snapdragon 7c | `19.25` vs `15.38 s` (`r285`), `A55` is `5.03×` slower than `A76`; `head` `NEON 8t 22.587 > 2×A76 19.858 ms` (`r286`) |
| **`NR-24 #6`** | Unmeasured items explicitly disclosed | Unrotated `head8` WikiText-2 PPL (`~17.0` est. only); `SV-Adam` on `827.88 MiB`; live `NEON 2×A76` full `828 MiB` `--mmap` rerun on Snapdragon; `qemu-aarch64` on `en_water`/`ru_moscow`; `MSVC dumpbin` FP audit |

---

## 7. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `results/sprint3_live/fwht_int4_dense_layers_arkar_t4_report.json` | `66cc115f2e8437a13955134b1e845e8709c85bca379c507071c236a20aa3ed88` |
| `results/sprint3_live/arkond_arkar002_24layer_ar_report.json` | `4812b149e91cc86758928278237546a63f9fecce2b306dc7f83d36f413bceed7` |
| `results/sprint3_live/arkar002_msvc_arm64_selftest_report.json` | `1a9b1e5d2182eaa114e1b4853c5853efcb5bfb6f88138b6be2961e36f4054433` |
| `results/sprint3_live/arkar002_live_physical_snapdragon_report.json` | `62fd91a5a879f68fa5f0237881cd8611c21df03f5ed9090e8d351636a1756e79` |
| `results/sprint3_live/arkar002_dense_neon_mt_snapdragon_report.json` | `6c0b66c6fd6bca6689827da55663a1ab9bd4db121d3894873e8fac69221ff50d` |
| `results/sprint3_live/arkar002_simd_mt_linux_qemu_report.json` | `8fd5fff614ea654bbf2bdbd5f7236c0ebeb87b6c7f110d3e616efc79a88eb4fc` |
| `results/sprint3_live/arkond_int34_24layer_ar_report.json` | `9a539ee8390a8928c9d220a6503798badae4abc1d94558c3348fb1708875fe18` |
| `arkond_native/src/arkond_int34_ar.c` | `f0cde71379c35e8b7cb704489a5cb1bce61f68cc0010c601edd1faf514139823` |
| `arkond_native/src/hal_int34_sym_bitplane_q14_18.c` | `06c7d9c9c540c3d718c4f9ed63f6f15bc36328f4431468f723677bf9754e0431` |
| `arkond_native/src/hal_q14_18.c` | `8b0b550a4619484ff89eb59a3f1429d2c88ceb003257f71cd48d2ba52c395082` |
| `scripts/282_fwht_int4_dense_layers_arkar_t4.py` | `2c4934b7cbf7587233bfb1a965877e7ea38d44a88c1b7c91afbf3d6ad97a8524` |
| `scripts/283_arkond_arkar002_24layer_ar_t4.py` | `c564cf66430f1f72fffc0b7296ff12d5fea056ce09fba2314f7d28516c29b8a7` |
| `scripts/284_verify_arkar002_msvc_arm64_selftest.py` | `a73a0e77a2de64a56fc1b57df0d60855a83ad30b1d3c087d4dff6e54cdb14ac2` |
| `scripts/285_run_live_arkar002_snapdragon_arm64.py` | `c5837bbacd91a0f8095ba3aa22c90a710fb993c9116377e9288ba783be0ab31f` |
| `scripts/286_bench_dense_neon_mt_snapdragon_arm64.py` | `08b4908fda32ca5db502bc3bf561130df7557f26df7fe5e282ca41cd588795e8` |
| `scripts/287_verify_arkar002_simd_mt_linux_qemu.py` | `da6015617f796cde944e1f063e933f5fa792aea1031400cb10efe8544c2f2728` |
| `results/sprint3_live/arkon_v1_0_28_paper24_exact_audit.json` | `930e3baa3c29128100fe19408380e9d1c8f7709fd47041551cb53a51cb39db57` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`AI Pro` / `AI Ultra`; `AI Ultra` purchased `2026-12-13`; unverified Google subscription revocation `2026-12-18`). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. Local disk holds `0 B` model weights. All ephemeral Colab `Tesla T4` VMs were deleted after each run (`0` orphan VMs).

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Value (6 dp, HALF_UP) | Rounded |
| :--- | :--- | :---: | :---: |
| `r282_i4_fwht_k100_vs_norot_test_ppl` | `16.626 - 16.636` | `-0.010000` | `-0.010` |
| `r282_i4_fwht_1seed_vs_norot_test_ppl` | `16.686 - 16.636` | `0.050000` | `0.050` |
| `r282_i4_fwht_k100_vs_norot_dev_ppl` | `11.779 - 11.987` | `-0.208000` | `-0.208` |
| `r282_i3_fwht_k100_vs_norot_test_ppl` | `23.966 - 25.915` | `-1.949000` | `-1.949` |
| `r282_head8_vs_all_i4_fwht_dense_ppl` | `15.844 - 16.626` | `-0.782000` | `-0.782` |
| `r282_emb8_vs_all_i4_fwht_dense_ppl` | `16.489 - 16.626` | `-0.137000` | `-0.137` |
| `r282_combo_head8_vs_v2_i4_wb_ppl` | `16.969 - 17.803` | `-0.834000` | `-0.834` |
| `r282_combo_v2_fwht_vs_norot_wb_ppl` | `17.803 - 17.850` | `-0.047000` | `-0.047` |
| `r282_combo_svadam_gain_ppl` | `17.571 - 17.803` | `-0.232000` | `-0.232` |
| `r282_l12_zlib9_nibble_saving_pct` | `(1 - 1916095/2097152)*100` | `8.633471` | `8.63` |
| `r282_l12_ac_minus_zlib_pp` | `(1916095 - 1896906) / 2097152 * 100` | `0.915003` | `0.92` |
| `r283_size_saving_mib` | `1250.06 - 827.88` | `422.180000` | `422.18` |
| `r283_wall_en_paris_vs_279_x` | `16.44 / 9.18` | `1.790850` | `1.79` |
| `r283_wall_en_water_vs_279_x` | `18.03 / 10.25` | `1.759024` | `1.76` |
| `r283_wall_ru_moscow_vs_279_x` | `19.49 / 9.63` | `2.023884` | `2.02` |
| `r283_qemu_vs_279_x` | `115.4 / 60.84` | `1.896778` | `1.90` |
| `r285_total_phys_gib` | `3686.7 / 1024` | `3.600293` | `3.60` |
| `r285_a55_vs_a76_compute_x` | `77.43 / 15.38` | `5.034460` | `5.03` |
| `r285_a76_1t_tok_per_sec` | `16 / 15.38` | `1.040312` | `1.04` |
| `r285_ru_moscow_tok_per_sec` | `18 / 16.826` | `1.069773` | `1.07` |
| `r285_avg_dl_mib_per_s` | `827.88 / 1461.1` | `0.566614` | `0.57` |
| `r286_head_neon1_vs_scal1_x` | `128.192 / 41.21` | `3.110701` | `3.11` |
| `r286_head_neon2_vs_scal2_x` | `78.144 / 19.858` | `3.935139` | `3.94` |
| `r286_head_neon2_vs_scal1_x` | `128.192 / 19.858` | `6.455434` | `6.46` |
| `r286_fk_neon2_vs_scal1_x` | `8.64 / 3.846` | `2.246490` | `2.25` |
| `r286_att_neon2_vs_scal1_x` | `2.029 / 1.05` | `1.932381` | `1.93` |
| `r286_proj_dense_neon2_vs_scal1_x` | `530.33 / 212.96` | `2.490280` | `2.49` |
| `r282_head8_mib_delta_vs_all_i4` | `827.88 - 767.56` | `60.320000` | `60.32` |
| `r285_en_paris_cold_vs_warm_2t_sec` | `22.32 - 15.54 (matched T=2)` | `6.780000` | `6.78` |
| `r286_disp_row_sum_neon8_ms` | `24*(4*1.044+3.601)+22.587 (HALF_UP vs r286 209.23)` | `209.235000` | `209.24` |
| `r286_proj_dense_neon8_vs_scal1_x` | `530.33 / 209.235 (displayed-row 209.235; r286 JSON 209.23)` | `2.534614` | `2.53` |
| `r286_disp_row_sum_scal1_ms` | `24*(4*2.029+8.64)+128.192` | `530.336000` | `530.34` |
| `r286_disp_row_sum_neon2_ms` | `24*(4*1.05+3.846)+19.858` | `212.962000` | `212.96` |
| `r286_proj_dense_saved_ms_neon2_vs_scal1` | `530.33 - 212.96` | `317.370000` | `317.37` |
| `r286_head_i8_raw_weights_gibs_neon2` | `(65536*2048 / 1024^3) / 0.019858` | `6.294692` | `6.29` |
| `r287_x86_avx2_1t_vs_scal_1t_x` | `15359 / 5827` | `2.635833` | `2.64` |
| `r287_x86_avx2_2t_vs_scal_1t_x` | `15359 / 5290` | `2.903403` | `2.90` |
| `r287_x86_avx2_2t_vs_r283_1t_x` | `8648 / 5290` | `1.634783` | `1.63` |
| `r287_x86_avx2_2t_tok_per_sec` | `16 / 5.290` | `3.024575` | `3.02` |
| `r287_x86_avx2_2t_s_per_tok` | `5.290 / 16` | `0.330625` | `0.331` |
| `r287_x86_avx2_1t_s_per_tok` | `5.827 / 16` | `0.364188` | `0.364` |
| `r287_x86_scal_1t_s_per_tok` | `15.359 / 16` | `0.959938` | `0.960` |
| `r287_head_avx2_2t_vs_scal_1t_x` | `2898 / 450` | `6.440000` | `6.44` |
| `r287_wv_avx2_2t_vs_scal_1t_x` | `2307 / 552` | `4.179348` | `4.18` |
| `r287_fk_avx2_2t_vs_scal_1t_x` | `4331 / 1791` | `2.418202` | `2.42` |
| `r287_att_avx2_2t_vs_scal_1t_x` | `3302 / 1376` | `2.399709` | `2.40` |
| `r287_avx2_1t_residual_ms` | `5827 - stage_sum` | `30.000000` | `30` |
| `r287_avx2_2t_residual_ms` | `5290 - stage_sum` | `44.000000` | `44` |
| `r287_scal_1t_residual_ms` | `15359 - stage_sum` | `43.000000` | `43` |
| `r287_qemu_residual_ms` | `41179 - stage_sum` | `147.000000` | `147` |
