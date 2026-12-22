# `ARKBSH01`: An Engineering `Range:`-Compatible Byte-Plane Container vs. `PNG RGBA` on Real Weights, Plus `Step 5b` Targeted `UTF-8` Guard Dual-ISA Verification

> **`Arkon v1.0.26` — Engineering Technical Note / Preprint #22 (Prepared for Self-Deposition)**
> **Document Kind:** *Engineering container specification & empirical benchmark note — **NOT** a claim of a novel compression algorithm (prior art: `HDF5` shuffle filter, `Blosc`, `ZipNN` `arXiv:2411.05239`, `RFC-1952` `gzip`, `Zstandard`, Web `Compression Streams API`).*
> **Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
> **Author:** Mike Mantush (ORCID: `0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-22`
> **Follows:** Preprint #21 [`10.5281/zenodo.25544517`](https://doi.org/10.5281/zenodo.25544517) · Preprint #20 [`10.5281/zenodo.25541040`](https://doi.org/10.5281/zenodo.25541040) · Software `v1.0.25` [`10.5281/zenodo.25544428`](https://doi.org/10.5281/zenodo.25544428)
> **Publication Status:** *Prepared for self-deposition on CERN Zenodo (multi-vendor LLM Consilium audited; not peer-reviewed by an academic journal or conference). Note: the companion LaTeX PDF is a condensed edition; full narrative, struct-field notes, and Appendix A appear in this Markdown note.*
> **Rounding & Hygiene:** *Immutable JSON summary fields take precedence; all displayed rounded numbers and derived ratios/deltas use `Decimal(ROUND_HALF_UP)` directly from raw JSON values (Appendix A; supersedes informal rounding in pre-audit note `docs/66_ARKBSH01_ByteShuffle_Codec_vs_PNG.md`, whose archived SHA-256 is preserved below). All 3 archived reports and 4 source/doc files passed hygiene scanning (`hygiene_hits = 0`).*

---

## Abstract

Motivated by `TensorRGBA` weight-in-PNG packaging (`Habr #1123488`, `2026-12-22`), we specify, test, and benchmark **`ARKBSH01`** — a minimal HTTP `Range:`-compatible binary container (`64 B` little-endian header + `24 B × num_chunks` directory) combining well-known lossless transforms (`byte_shuffle` for `elem_size ∈ {2,4,8}`, bijective `ZipNN`-style `bf16_exp_split` for `BF16`, per-chunk `auto_transform`, and `raw` fallback) with `gzip` (`mtime=0`, reproducible within the tested implementation; zero-dependency browser decoding via `DecompressionStream('gzip')`) and optional `zstd`. Across **`2` remote Colab CPU benchmark suites (`253` & `254`, `Python 3.13.18`, `zstandard 0.26.0`, `pillow 13.0.0`, `numpy 2.4.6`; `100%` `SHA-256` roundtrip verified, `0 B` weights on local `C:`)** and **`8/8` local tests** (including live Node.js `fetchArkbsh01Chunk` against HTTP `206 Partial Content`: `13` responses, `122,184 B` served `== 121,928 + 4×64`), `ARKBSH01` **approximately doubles compression savings over `PNG RGBA lvl9` on the two `16 MiB` dense `BF16` weight workloads sampled from linear projections**: **`RWKV-7 1.5B` `layers.2.ffn.key`** (`16 MiB` slice of `[8192,2048]` tensor; `1.4470× / +30.89%` vs. `1.1815× / +15.36%`, `2.01×` savings, `2.93×` faster full decode, **`47.3×` faster random `1 MiB` read** with `19.6×` fewer compressed bytes read) and **`Qwen2.5-0.5B` `layers.0.mlp`** (`16 MiB` prefix of `down_proj` + `gate_proj` concat; `17,432,576 B` total, omitting trailing `655,360 B`; `1.4434× / +30.72%` vs. `1.1824× / +15.43%`, `1.99×` savings, **`59.6×` faster random `1 MiB` read** with `19.5×` fewer compressed bytes read). On a **separately generated** `90%`-zero synthetic `BF16` delta (`30c8dd29f7e22574`, fresh `default_rng(42)` — *not* byte-identical to Report `253`'s `71b116c8542f2ade`), `auto_transform=True` selected `plain` on `8/8` chunks and reached `6.9355×` (vs. that workload's streaming `zstd-9` `6.9173×` and `PNG RGBA` `6.7187×`); encoding throughput under `auto_transform` vs. streaming baselines varies by workload and codec (`1.44×–4.81×` slower in Report `254`; no identical-byte fixed-vs-auto ablation was run). Honest negative/boundary results: on `real_int8_from_bf16_8mb`, `PNG RGBA lvl9` reached only `1.3264×` (`+24.61%`, `17.0×` slower encode / `4.39×` slower decode than `zstd-9` stream); `real_q4km_gguf_8mb` (`H=7.66`) barely compresses under any method (`1.0366×–1.0402×`); on `real_q18_from_mlp_16mb`, `1 MiB`-chunked `ARKBSH01 zstd9 auto` (`2.2346×`, `7,507,761 B`) is **`+1.48%` larger** than streaming `zstd-9` (`2.2678×`, `7,398,065 B`; stream is `1.46%` smaller), while reading a random `1 MiB` chunk `11.4×` faster than streaming `zstd-9` (`4.49` vs. `51.07 ms`). Finally, for Preprint #20's `Step 5b` module (`utf8_continuation_splits_blocked = 0` in the original stream), a targeted dual-ISA probe of **`arkhnet_routing_lowrank_step_q18`** blocks **`13/13`** continuation bytes (`13` allowed lead bytes, `27`-byte UTF-8 input, `probe_en0=[1,1,1,1]`, `probe_en1=[1,1,0,0]`, `sos_b0=1`, `sos_p0=262144`) bit-identically on **`x86_64 == aarch64` (`FNV 80b77bbbf523a1f0`)**.

---

## 1. Container Format, Zero-Dependency Web Decoder & Prior Art Attribution

- **Format (`tpu_pallas_wkv7/arkon_byteshuffle_codec.py`, `FORMAT_VERSION = 1`):**
  - `64 B` little-endian header (`<8sHBBB3sIQI32s`): `ARKBSH01` magic (`8 B`), `version=1` (`u16`), `codec ∈ {raw=0, gzip=1, zstd=2}` (`u8`), `flags ∈ {none=0, byte_shuffle=1, bf16_exp_split=2}` (`u8`), `elem_size ∈ {1,2,4,8}` (`u8`), `_rsv` (`3s`, writer emits `b"\x00\x00\x00"`; `parse_header` currently unpacks without asserting zero), `chunk_bytes` (`u32`, default `1 MiB`), `total_raw_bytes` (`u64`), `num_chunks` (`u32`), and full-file `raw_sha256` (`32 B`).
  - `24 B × num_chunks` directory (`<QIIIBBH`): `comp_offset` (`u64`), `comp_len` (`u32`), `raw_len` (`u32`), `crc32_raw` (`u32`), `chunk_codec` (`u8`), `chunk_flags` (`u8`), `_pad` (`u16`, writer emits `0`; `parse_index` currently unpacks without asserting zero).
  - **Lossless transforms:** `byte_shuffle` (`[N, elem_size] → [elem_size, N]`); `bf16_exp_split` (`[exp = (u>>7)&0xFF, sign_mant = ((u>>15)<<7)|(u&0x7F)]`, verified bijectively across all `65,536` `uint16` patterns); per-chunk `auto_transform` selecting `min(raw, plain, byte_shuffle[, bf16_exp_split])`; strict `raw` fallback bounds total container size by **`64 + 24 × N` bytes** over raw (header + directory overhead).
- **Browser / Node.js Decoder (`tpu_pallas_wkv7/arkbsh01_browser_decoder.mjs`):** `0` external JS dependencies (`DataView`, `DecompressionStream('gzip')`, `crypto.subtle`, HTTP `Range:`). Verified locally by `tests/test_arkon_byteshuffle_codec.py` **`8/8 PASS`** (`zstd_available=False` locally on Windows ARM64), including live `HTTP 206 Partial Content` (`requests=13`: `4` chunks × [`64 B` hdr + `24 B` entry + payload] + `1` OOR `64 B` hdr probe, `bytes_served=122,184 == blob 121,928 + 4×64` repeated hdr reads; `RangeError` on out-of-bounds chunk index).
- **Prior Art & Attribution (explicitly NOT claimed as novel algorithms):** Byte-plane shuffling predates `ARKBSH01` in the `HDF5` shuffle filter and `Blosc`; lossless `BF16` exponent grouping is established by **`ZipNN: Lossless Compression for AI Models` (`arXiv:2411.05239`)**; entropy coding and browser decoding rely on `RFC-1952` (`gzip`), `Zstandard`, and the Web `Compression Streams API`. Our contribution is strictly the minimal `64 B + 24 B/chunk` `Range:`-indexed container, `raw` fallback, zero-dependency Web decoder, and paired empirical audit against `PNG RGBA`.

---

## 2. Baseline Benchmark `253` (`arkbsh01_vs_png_real_weights_report.json`)

Measured `2026-12-22T18:58:47Z` (`Python 3.13.18`, `zstandard 0.26.0`, `pillow 13.0.0`, `numpy 2.4.6`, default `chunk_bytes = 1,048,576`, `100%` `sha256_ok = true`; single-pass `n=1` unrepeated timing on middle chunk `cidx = len(entries)//2`; CPU model, warm-up, and dispersion were not recorded in the JSON reports; JSON fields `enc_mb_s`/`dec_mb_s` divide by `2^20`, i.e., **binary `MiB/s`**; note `raw` in `253` reports synthetic identity-copy speeds, whereas `254` records `null` / `0-copy reference`). **Table convention:** boldface highlights the `ARKBSH01 zstd9` column for readability (not always the row maximum: `H-Net` `gzip6` `1.8354×`, `INT8` `PNG` `1.3264×`, `Q4_K_M` stream `1.0402×`, and `sparse_90pct` stream `6.9179×` / `PNG` `6.7221×` exceed `ARKBSH01 zstd9` on those rows).

| Workload (`raw_bytes`, entropy `H` bits/B) | `PNG RGBA lvl9` | `zstd-9` stream | `ARKBSH01 gzip6` | `ARKBSH01 zstd9` | Random read (`PNG` vs `ARKBSH01 zstd9`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Real `BF16` `Qwen2.5-0.5B` emb (`16 MiB`, `H=6.1857`) | `1.2121×` (`+17.50%`) | `1.3007×` (`+23.12%`) | `1.4379×` (`+30.45%`) | **`1.4484×`** (`+30.96%`) | `196.84` vs **`3.09 ms`** (`63.8×`) |
| Real `FP32` `GPT-2` `c_proj` (`8 MiB`, `H=7.3748`) | `1.0465×` (`+4.44%`) | `1.0780×` (`+7.23%`) | `1.1700×` (`+14.53%`) | **`1.1750×`** (`+14.90%`) | `74.50` vs **`6.80 ms`** (`11.0×`) |
| Real `Q14.18` from `Qwen2.5` emb (`16 MiB`, `H=4.5364`) | `2.0755×` (`+51.82%`) | `2.2892×` (`+56.32%`) | `2.2008×` (`+54.56%`) | **`2.2644×`** (`+55.84%`) | `140.33` vs **`7.25 ms`** (`19.3×`) |
| Synth `H-Net v2` `Q14.18` (`1 MiB`, `256 KiB` chunk*, `H=5.2888`) | `1.5444×` (`+35.25%`) | `1.7186×` (`+41.81%`) | `1.8354×` (`+45.52%`) | **`1.7634×`** (`+43.29%`) | `9.63` vs **`1.08 ms`** (`9.0×`) |
| Real `INT8` from `Qwen2.5` (`8 MiB`, `H=5.9883`) | `1.3264×` (`+24.61%`) | `1.3223×` (`+24.37%`) | `1.3094×` (`+23.63%`) | **`1.3222×`** (`+24.37%`) | `61.06` vs **`2.55 ms`** (`24.0×`) |
| Real `Q4_K_M` GGUF `Qwen2.5` (`8 MiB`, `H=7.6600`) | `1.0387×` (`+3.73%`) | `1.0402×` (`+3.86%`) | `1.0366×` (`+3.54%`) | **`1.0401×`** (`+3.86%`) | `63.30` vs **`1.80 ms`** (`35.1×`) |
| Synth `90%`-zero `BF16` (`8 MiB`, `71b116c8...`, no `auto`, `H=1.0851`) | `6.7221×` (`+85.12%`) | `6.9179×` (`+85.54%`) | `5.5020×` (`+81.82%`) | **`5.7253×`** (`+82.53%`) | `50.14` vs **`3.60 ms`** (`13.9×`) |

*(`*` Important chunk-size note for `hnet_v2_q18_router_1mb`: `scripts/253_arkbsh01_vs_png_real_weights_bench.py:342` passed **`chunk_bytes = 262,144` (`256 KiB`, `4` chunks)** instead of `1 MiB`. Its `rand` entry therefore compares reading `1` `256 KiB` chunk (`149,950 B` container bytes read, `1.08 ms`) against decoding the full `1 MiB` `PNG RGBA` (`678,954 B`, `9.63 ms`) — **not** a `1 MiB`-vs-`1 MiB` read. Note also on `elem_size = 1` workloads (`real_int8_from_bf16_8mb`, `real_q4km_gguf_8mb`), `_bshuf` is only a benchmark method label: `scripts/253:210` passes `byte_shuffle_enabled=(elem_size > 1)`, so byte shuffling is disabled (`FLAG_NONE`). Also on `real_bf16_llm_16mb`, `bf16_exp_split` decoded **`1.89×` faster** than `byte_shuffle` under `zstd-9`: `263.05` vs. `139.45 MiB/s`. On `sparse_90pct_delta_bf16_8mb` (`71b116c8542f2ade`), Report `253` ran fixed transforms without `auto_transform`: `arkbsh_zstd9_bf16exp = 5.7253×` and `arkbsh_zstd9_bshuf = 5.6932×` vs. streaming `zstd-9` `6.9179×`.)*

---

## 3. Hardening Benchmark `254`: `auto_transform=True` & Dense Linear Layers (`arkbsh01_hardening_and_step5b_utf8_report.json`)

Measured `2026-12-22T19:16:04Z` (`chunk_bytes = 1,048,576`, `100%` `sha256_ok = true`) on real dense `BF16` linear projections (`fla-hub/rwkv7-1.5B-world` and `Qwen/Qwen2.5-0.5B`) plus a **separately generated** `90%`-zero synthetic `BF16` delta (`30c8dd29f7e22574`, fresh `default_rng(42)`). **Boldface** again highlights the `ARKBSH01 zstd9 auto` column (not always row-max: on `real_q18_from_mlp_16mb`, streaming `zstd-9` `2.2678×` exceeds `2.2346×`).

| Workload (`H` bits/B) | `PNG RGBA lvl9` | `zstd-9` stream | `ARKBSH01 gzip6 auto` | `ARKBSH01 zstd9 auto` | `auto` Choices | `rand 1 MiB` (`PNG` vs `zstd9 auto`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real `RWKV-7 1.5B` `layers.2.ffn.key` `BF16` (`16 MiB`, `H=6.2192`) | `1.1815×` (`+15.36%`) | `1.2936×` (`+22.70%`) | `1.4363×` (`+30.38%`) | **`1.4470×`** (`+30.89%`) | `zstd:bf16exp:16` | `167.05` vs **`3.53 ms`** (`47.3×`) |
| Real `Qwen2.5-0.5B` `layers.0.mlp` `BF16` (`16 MiB`, `H=6.2280`) | `1.1824×` (`+15.43%`) | `1.2911×` (`+22.55%`) | `1.4324×` (`+30.19%`) | **`1.4434×`** (`+30.72%`) | `zstd:bf16exp:16` | `191.63` vs **`3.22 ms`** (`59.6×`) |
| Real `Q14.18` from `Qwen2.5` MLP (`16 MiB`, `H=4.5399`) | `2.0681×` (`+51.65%`) | `2.2678×` (`+55.90%`) | `2.1798×` (`+54.13%`) | **`2.2346×`** (`+55.25%`) | `zstd:bshuf:16` | `162.50` vs **`4.49 ms`** (`36.2×`) |
| Synth `90%`-zero `BF16` (`8 MiB`, `30c8dd29...`, fresh `seed=42`, `H=1.0852`) | `6.7187×` (`+85.12%`) | `6.9173×` (`+85.54%`) | `6.5267×` (`+84.68%`) | **`6.9355×`** (`+85.58%`) | `zstd:plain:8` | `36.33` vs **`1.67 ms`** (`21.7×`) |

Key empirical findings (and explicit scope limits):
1. **`bf16_exp_split` won `16/16` chunks** on both `16 MiB` dense `BF16` weight workloads sampled from linear projections (`RWKV-7` `ffn.key` `16 MiB` slice of `[8192,2048]`: `+30.89%` vs. `+15.36%` PNG = **`2.01×` savings**, full decode `280.36` vs. `95.78 MiB/s` = **`2.93×`**, random `1 MiB` read **`19.6×` fewer compressed bytes read** [`14,200,414` vs. `724,633 B`, payload byte count, not measured network traffic] / **`47.3×` faster**; `Qwen2.5` MLP `16 MiB` prefix of `down_proj`/`gate_proj` concat (`655,360 B` truncated): `+30.72%` vs. `+15.43%` PNG = **`1.99×` savings**, **`19.5×` fewer compressed bytes read** [`14,189,153` vs. `726,662 B`] / **`59.6×` faster**).
2. **Separately generated sparse workload (`30c8dd29f7e22574`, NOT byte-identical to `253`'s `71b116c8542f2ade`):** Report `253` reused `rng=default_rng(42)` after generating `hnet_v2_q18_router_1mb`, whereas Report `254` initialized a fresh `default_rng(42)`. Therefore we do **not** claim a causal before/after ablation on identical bytes. What Report `254` shows directly is that on `30c8dd29f7e22574` (`H=1.0852`), `auto_transform=True` chose `plain` on all `8/8` chunks and reached **`6.9355×`**, slightly exceeding that workload's streaming `zstd-9` baseline (`6.9173×`) and `PNG RGBA lvl9` (`6.7187×`).
3. **Observed stream-vs-`auto_transform` encoding rates (no identical-byte fixed-vs-auto ablation run):** The encoder evaluates up to `3` candidate transforms per chunk; observed end-to-end encoding throughput was lower than same-codec streaming baselines by workload-dependent factors (chunking, framing, and implementation overhead are confounded): `RWKV-7` `gzip-6` **`3.28×`** (`8.33` vs. `2.54 MiB/s`), `zstd-9` **`2.85×`** (`29.47` vs. `10.35 MiB/s`); `Qwen2.5 MLP` `gzip-6` **`3.33×`** (`8.12` vs. `2.44 MiB/s`), `zstd-9` **`2.27×`** (`23.75` vs. `10.46 MiB/s`); `Q14.18 MLP` `gzip-6` **`1.73×`** (`4.44` vs. `2.56 MiB/s`), `zstd-9` **`1.44×`** (`17.10` vs. `11.85 MiB/s`); `sparse_90pct (254)` `gzip-6` **`4.81×`** (`26.20` vs. `5.45 MiB/s`), `zstd-9` **`3.69×`** (`31.79` vs. `8.61 MiB/s`). Decoding performs **no** transform search (paired fixed-vs-auto decode throughput was not separately ablated).
4. **Chunked vs. stream size gap (`real_q18_from_mlp_16mb`):** `1 MiB`-chunked `ARKBSH01 zstd9 auto` (`7,507,761 B`, `2.2346×`) is **`+1.48%` larger** than streaming `zstd-9` (`7,398,065 B`, `2.2678×`; equivalently, streaming `zstd-9` is **`1.46%` smaller**). We do not assign this gap solely to LZ77 window size because `zstd` `windowLog` was not recorded and framing/directory overhead (`64 + 24×16 = 448 B`) was not separately ablated. On random `1 MiB` access, `ARKBSH01` is **`36.2×` faster** than `PNG RGBA` (`4.49` vs. `162.50 ms`) and **`11.4×` faster** than streaming `zstd-9` (`51.07 ms`).

---

## 4. `Step 5b` Targeted `UTF-8` Guard Dual-ISA Verification

In Preprint #20 (`10.5281/zenodo.25541040`, report `hnet_step5b_arkond_lowrank_router_dual_isa_report.json`, source `hal_hnet_dc_q14_18.c` SHA `69d2f46ebd8ef68b9bedfe95d6f6914e13d8905759c565020b04504e4d19cc58`), the reference stream recorded `utf8_continuation_splits_blocked = 0` (the specific cause is not independently logged in `step5b_ref`). Report `254` adds a **targeted unit probe** exercising `arkhnet_routing_lowrank_step_q18` directly across both ISAs:

| Field | `x86_64` | `aarch64` (`qemu-aarch64`, `scripts/254:480`) | Status |
| :--- | :---: | :---: | :---: |
| `FNV-1a` 64-bit digest (`fnv` in JSON; `scripts/254:63-89`) | `80b77bbbf523a1f0` | `80b77bbbf523a1f0` | **bit-exact (this probe)** |
| `utf8_bytes` / `cont_total` / `allowed_leads` | `27` / `13` / `13` | `27` / `13` / `13` | **match** |
| `blocked_cnt` (continuation bytes blocked) | **`13` / `13`** | **`13` / `13`** | **pass** |
| `probe_en0` / `probe_en1` | `[1, 1, 1, 1]` / `[1, 1, 0, 0]` | `[1, 1, 1, 1]` / `[1, 1, 0, 0]` | **match** |
| `sos_b0` / `sos_p0` / `p_high_q18` | `1` / `262144` / `262144` | `1` / `262144` / `262144` | **match** |

*(Note: `hal_hnet_dc_q14_18.c` remains a standalone additive C11 module and is not yet linked into the released `arkond` binary `build.rs`.)*

---

## 5. Honest Negative Results & Boundaries (`NR-22 #1..#5`)

- **`NR-22 #1` (Not a Novel Compression Algorithm):** Byte shuffling (`HDF5`/`Blosc`) and `BF16` exponent splitting (`ZipNN` `arXiv:2411.05239`) are prior art; `ARKBSH01` is published strictly as an engineering container and empirical audit.
- **`NR-22 #2` (`INT8` & `Q4_K_M` Limits):** Motivated by `TensorRGBA` (`Habr #1123488`), our test on `real_int8_from_bf16_8mb` yielded only **`1.3264×` (`+24.61%`)** for `PNG RGBA lvl9`, while encoding **`17.0×` slower** and decoding **`4.39×` slower** than `zstd-9` stream (`1.3223×`). On `real_q4km_gguf_8mb` (`H=7.66`), no method compresses meaningfully (`1.0366×–1.0402×`).
- **`NR-22 #3` (`auto_transform` Encode Overhead & Unablated Gaps):** No identical-byte fixed-vs-auto ablation or `windowLog` recording was performed. Observed `auto_transform` encoding vs. same-codec streaming baselines is `1.44×–4.81×` slower across Report `254`; on `real_q18_from_mlp_16mb`, `1 MiB`-chunked `ARKBSH01 zstd9 auto` is **`+1.48%` larger** than streaming `zstd-9` (stream is `1.46%` smaller); `sparse_90pct` in `253` vs. `254` used non-identical bytes (`71b116c8542f2ade` vs. `30c8dd29f7e22574`); `hnet_v2_q18_router_1mb` in `253` used `256 KiB` chunks rather than `1 MiB`.
- **`NR-22 #4` (Failed `cartesia-ai/hnet_1stage_L.pt` Router ZIP Scan):** The ZIP Central Directory `Range:` scan in Report `254` was attempted and failed (`ValueError: no q_proj/k_proj found in safe scan; tensor_map_keys=[], num_entries=220` — this does not prove those tensors are absent from the checkpoint); the downstream router benchmark was skipped without downloading the full remote file (exact size not recorded in `254` JSON).
- **`NR-22 #5` (Integration & Local Environment Scope):** `ARKBSH01` is not yet wired into `arkond` (Rust/C11) or `build.rs`; `zstandard` is not installed locally on Windows 11 ARM64 (`zstd_available=False`; all `zstd` metrics were measured on ephemeral Colab CPU `Python 3.13.18` with `zstandard 0.26.0`, VM deleted). Note also `arkbsh01_browser_decoder.mjs` implements `gzip` (`DecompressionStream`) + `raw` only (not `zstd`), and `parse_header`/`parse_index` currently unpack `_rsv`/`_pad` without asserting zero.

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Report arkbsh_253 (arkbsh01_vs_png_real_weights_report.json)` | `121ffd562d56d1cc58453b201cf571e08ee9c824a715327e1be674adb6ecf1f0` |
| `Report arkbsh_254 (arkbsh01_hardening_and_step5b_utf8_report.json)` | `351f162b67b8475d7ec875d939b82730ae87e14083ec657b95923e117bcc7d68` |
| `Report step5b_ref (hnet_step5b_arkond_lowrank_router_dual_isa_report.json)` | `db2f08c8627009bb2ee21cc946b7db17a54161345dc6f53b31875e5aacdbb462` |
| `Source tpu_pallas_wkv7/arkon_byteshuffle_codec.py` | `b753efc022e5d98e8e85f0933f11a29e32e5f27e80d99f268c66a42a9e80e34c` |
| `Source tpu_pallas_wkv7/arkbsh01_browser_decoder.mjs` | `ab1365ce7eb2d480e34a0def8bc58ef7c5c2f37000f599d3036bdcbe8f5e3bc1` |
| `Source tests/test_arkon_byteshuffle_codec.py` | `47a9718168083549919b5ab125600eea032ab3dbec02e374398d9379d5d3501e` |
| `Source docs/66_ARKBSH01_ByteShuffle_Codec_vs_PNG.md` | `663e58b1889a347d059ecbe478b26288c71c00aa7485029fc86942fba1d49015` |
| `Exact Audit (arkon_v1_0_26_paper22_exact_audit.json)` | `4501bc53a4baa5ee20be71b55a2de7c8cde26f45595420b691a7507ab3bdd989` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`AI Pro` / `AI Ultra`; `AI Ultra` purchased `2026-12-13`; unverified Google subscription revocation `2026-12-18`). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. Local disk holds `0 B` model weights.

---

## Appendix A. Derived Ratio & Rounding Provenance (`Decimal(ROUND_HALF_UP)`)

All ratios are computed directly from raw JSON summary fields (never from 2-decimal rounded table displays) via `Decimal(ROUND_HALF_UP)`. Note that savings multipliers (`rwkv7_savings_mult_vs_png_254`, `qwen_mlp_savings_mult_vs_png_254`) divide previously rounded JSON `savings_pct` fields (headline `2.01×` / `1.99×` unchanged). This supersedes informal rounding in pre-audit note `docs/66_ARKBSH01_ByteShuffle_Codec_vs_PNG.md` (archived hash preserved above).

| Audit Field (`derived_ratios_and_rounding`) | Formula / Raw Values | Ratio (6 dp, HALF_UP) | Recomputed (`ROUND_HALF_UP`) |
| :--- | :--- | :---: | :---: |
| `bf16_exp_vs_bshuf_dec_mb_s_253` | `263.05 / 139.45` | `1.886339` | `1.89` |
| `rwkv7_savings_mult_vs_png_254` | `30.89 / 15.36` | `2.011068` | `2.01` |
| `qwen_mlp_savings_mult_vs_png_254` | `30.72 / 15.43` | `1.990927` | `1.99` |
| `rwkv7_rand_1mib_speedup_vs_png` | `167.051 / 3.534` | `47.269666` | `47.3` |
| `qwen_mlp_rand_1mib_speedup_vs_png` | `191.632 / 3.218` | `59.550031` | `59.6` |
| `qwen_emb_rand_1mib_speedup_vs_png_253` | `196.839 / 3.087` | `63.763848` | `63.8` |
| `gpt2_fp32_rand_1mib_speedup_vs_png_253` | `74.496 / 6.795` | `10.963355` | `11.0` |
| `q18_emb_rand_1mib_speedup_vs_png_253` | `140.327 / 7.253` | `19.347442` | `19.3` |
| `q18_mlp_rand_1mib_speedup_vs_png_254` | `162.502 / 4.489` | `36.200045` | `36.2` |
| `q18_mlp_rand_1mib_speedup_vs_zstd9_stream_254` | `51.065 / 4.489` | `11.375585` | `11.4` |
| `hnet_synth_256k_chunk_vs_full_1mib_png_253` | `9.629 / 1.075` | `8.957209` | `9.0` |
| `int8_rand_1mib_speedup_vs_png_253` | `61.056 / 2.548` | `23.962323` | `24.0` |
| `q4km_rand_1mib_speedup_vs_png_253` | `63.301 / 1.802` | `35.128191` | `35.1` |
| `sparse_90_rand_1mib_speedup_vs_png_253` | `50.139 / 3.603` | `13.915903` | `13.9` |
| `sparse_90_rand_1mib_speedup_vs_png_254` | `36.334 / 1.672` | `21.730861` | `21.7` |
| `rwkv7_dec_mb_s_vs_png_254` | `280.36 / 95.78` | `2.927125` | `2.93` |
| `rwkv7_rand_bytes_ratio_png_vs_arkbsh` | `14200414 / 724633` | `19.596698` | `19.6` |
| `qwen_mlp_rand_bytes_ratio_png_vs_arkbsh` | `14189153 / 726662` | `19.526483` | `19.5` |
| `q18_mlp_chunk_larger_than_stream_pct` | `(7507761 / 7398065 - 1) * 100` | `1.482766` | `1.48` |
| `q18_mlp_stream_smaller_than_chunk_pct` | `(1 - 7398065 / 7507761) * 100` | `1.461101` | `1.46` |
| `int8_png_enc_slower_than_zstd9_x` | `185.44 / 10.88` | `17.044118` | `17.0` |
| `int8_png_dec_slower_than_zstd9_x` | `575.64 / 131.03` | `4.393192` | `4.39` |
| `rwkv7_gzip_stream_vs_auto_enc_ratio` | `8.33 / 2.54` | `3.279528` | `3.28` |
| `rwkv7_zstd9_stream_vs_auto_enc_ratio` | `29.47 / 10.35` | `2.847343` | `2.85` |
| `qwen_mlp_gzip_stream_vs_auto_enc_ratio` | `8.12 / 2.44` | `3.327869` | `3.33` |
| `qwen_mlp_zstd9_stream_vs_auto_enc_ratio` | `23.75 / 10.46` | `2.270554` | `2.27` |
| `q18_mlp_gzip_stream_vs_auto_enc_ratio` | `4.44 / 2.56` | `1.734375` | `1.73` |
| `q18_mlp_zstd9_stream_vs_auto_enc_ratio` | `17.10 / 11.85` | `1.443038` | `1.44` |
| `sparse_254_gzip_stream_vs_auto_enc_ratio` | `26.20 / 5.45` | `4.807339` | `4.81` |
| `sparse_254_zstd9_stream_vs_auto_enc_ratio` | `31.79 / 8.61` | `3.692218` | `3.69` |
