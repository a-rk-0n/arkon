# Byte-Native `H-RWKV-7 v2`: UTF-8-Atomic Dynamic Chunking, Per-Window Balanced Multilingual Routing, Low-Rank `Q14.18` Cross-ISA Parity, and an Iso-FLOP Duel Against BPE

> **`Arkon v1.0.24` — Flagship Scientific Systems Preprint #20**
> **Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
> **Author:** Mike Mantush (ORCID: `0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-22`
> **Prior Preprint #19 DOI:** [`10.5281/zenodo.25537818`](https://doi.org/10.5281/zenodo.25537818) (Concept [`10.5281/zenodo.25537817`](https://doi.org/10.5281/zenodo.25537817)) · **Prior Software `v1.0.23` DOI:** [`10.5281/zenodo.25537581`](https://doi.org/10.5281/zenodo.25537581)
> **Publication Status:** *Prepared for self-deposition on CERN Zenodo (multi-vendor LLM Consilium audited; not peer-reviewed by an academic journal or conference).*
> **Rounding Convention:** *Immutable JSON summary fields take precedence when rounding published per-seed values differs in the last digit; derived display ratios and deltas use `Decimal(ROUND_HALF_UP)`.*
> **External Reference Attribution (`SRC-027`):** *Inspired by `goombalab/hnet` (Hwang, Wang, Gu, `arXiv:2507.07955v2`, MIT, public `v1 / LH-Net` pushed `2025-11-20`) and Cartesia's *From Tokens to Bytes I & II* (Oct 28, 2026) — explicitly distinguished from Cartesia's closed post-v1 architecture. `mamba_ssm_imported = false` is explicitly logged in `Step 2`, `Step 4`, `v2_abl`, and `v2_duel` (`Step 6` records `ModuleNotFoundError: No module named 'mamba_ssm'`; `Step 3` omits the field while sharing runner `246` with `Step 2`).*

---

## Abstract

We document and evaluate **`H-RWKV-7 v2`**, a pure-PyTorch / ISO-C11 byte-native dynamic-chunking (`DC`) integration for `Arkon` (`0` KV-cache bytes, `0 B` weights on local disk), across **nine immutable experimental reports**: **`36` trained GPU runs** (`Step 2`: `8`, `Step 4`: `6`, `v2_abl`: `10`, `v2_duel`: `12`; cumulative summed per-run `train_sec = 1472.76 + 2204.99 + 1499.00 + 4094.09 = 9270.84 s`), plus eval-only `Step 6` (`elapsed_sec = 60.17 s` ⇒ **`9331.01 s` ≈ `2.59 h`** selected T4 compute), `Step 1` (`0` GPU), `Step 3` (eval-only `ROSA-256` trigger probe, explicitly **not** counted in the `36` trained runs), and `Steps 5 / 5b` (CPU ISO-C11 dual-ISA). Throughout, `± s` denotes **sample** standard deviation (`n-1` denominator), and decimal MB (`1 MB = 10⁶ B`) is used where abbreviated. **(1) Prompt-boundary surrogate & UTF-8 atomicity (`Steps 1, 2, 3, 6`):** On 25 canonical boundary cases evaluated with a **bigram-LM scoring surrogate** (not a neural model), `utf8_bytes_256` yields **`0/25` mismatches (`0.00000` BPB bias)**, whereas `rwkv_world_v20230424_65529` yields **`8/25` (`32.0%`) mismatches** and `9/25` cases with `|ΔBPB| > 1e-4` (`mean_abs_delta_naive_vs_canonical_bpb = 1.590`, `max_abs = 15.167`). Without `RFC-3629` UTF-8 continuation shielding (`(b & 0xC0) == 0x80`), **our unguarded `LH-Net-v1`-inspired routing implementation** (`arm_dc_no_utf8_guard`) produced **`1,459` mid-codepoint splits** in `Step 2` (`ru_wiki` seed `137`: `0.0%` valid chunks; `zh_wiki` `2.129 / 4.395 B/chunk`), and router-only inspection of `cartesia-ai/hnet_1stage_L` produced **`156` splits** (`Step 6`: `73` RU, `44` 1C/BSL, `39` CJK; `mamba_ssm` absent; `Step 3` trigger probes had `0` mid-codepoint splits). Separately, adding `RFC-3629` interior-boundary shielding plus a pure-PyTorch `O(log M)` parallel-depth affine doubling scan (`max_abs = 4.77e-7` vs. sequential `.step()`) in `arm_dc_utf8_atomic` achieves **`0` interior mid-codepoint splits** and best `Step 2` validation **`3.9600 ± 0.0165 BPB`**. Under `1.8%` Chinese (`7,600 / 413,423 B`), `arm_dc_utf8_atomic` shows `zh_wiki` chunk lengths of `27.307` and `128.000 B/chunk` and **complete-chunk UTF-8 validity of `88.0%` (seed `42`) and `43.75%` (seed `137`)** despite `0` counted interior splits (`99.00%` aggregate), indicating both an interaction between global `ratio_loss` and UTF-8 guarding and a gap between interior-boundary protection and complete-chunk validity. **(2) `H-RWKV-7 v2` fixes — per-window ratio loss, balanced sampling & low-rank `I + U·Vᵀ` router (`v2` ablation, `10` runs, `n=2`):** Using `scripts/250`'s explicit sampling weights (`balanced=false`: `en/ru/code/zh = 68:18:12:2` from a `621,850 B` pool containing `20.86%` Chinese; `balanced=true`: `25:25:25:25`), switching to `per-window` byte-unit `ratio_loss` plus low-rank `I + U·Vᵀ` (`V=0` init, `r=32`, `4.0×` smaller router: `131,072 → 32,768` params) shrinks `zh` chunks under `68:18:12:2` sampling from **`126.000 → 5.051 B/chunk`** (overall **`3.6101`** vs. `3.7584`, `Δ = −0.1483 BPB`). With balanced `25×4` sampling, **`bal_perwin_lowr` (`3.3472 ± 0.0067 BPB`)** has a **lower observed 2-seed mean BPB** than full-rank `bal_perwin_full` (`3.3632 ± 0.0366`, descriptive `5.5×` lower sample SD) and raises `s=42` `ROSA-256` `cjk_delimiterless` strict recall vs. `imbal_global_full` from **`0.0% → 66.67%`** (`6`-domain mean strict `26.39% → 45.84%`). **(3) Expanded `2×T4` approximately iso-FLOP duel (`12` runs, `n=3`, `925,534 B` train corpus, nominal `1,474,560 B/run` byte-equivalent exposure, corpus SHA `11cb6565...`):** All `"wins"`/`"beats"` statements below are **per-metric** (not holistic: **`5/18`** unadjusted 95% CIs exclude zero; **`13/18`** span zero). Against `BPE-nopretok` (`6.88M`, est. `14.43M FLOP/B`), `H-RWKV-7 v2` (`4.79M`, est. `14.94M FLOP/B`, `+3.51%` gap) wins **`OOD` macro BPB by `−0.1808` (`95% CI [−0.3327, −0.0288]`, `df=2`)** and **`ood_1c_bsl` by `−0.1823` (`[−0.3065, −0.0580]`)**. Against regex-pretokenized **`BPE-pretok`** (`6.88M`, est. `15.32M FLOP/B`, `−2.53%` gap), **`BPE-pretok` wins `ID` (`+0.2234 [+0.1536, +0.2932]`), `id_zh` (`+0.3960 [+0.3289, +0.4632]`), and `ood_mojo` (`+0.0863 [+0.0353, +0.1373]`)**; on `OOD` macro (`+0.0180 [−0.0463, +0.0822]`) and `ood_sql` (`−0.1070 [−0.3187, +0.1047]`, negative point deltas on `3/3` seeds), there is **no statistically detectable difference at the unadjusted 95% level** while `v2` uses `30.4%` fewer parameters (`2,094,336` fewer), shows **`0.0%` vs. `20.0%` (`BPE-pretok`) boundary mismatch**, keeps `100.00%` trimmed UTF-8-valid chunks, averages `zh = 3.435 B/chunk` (`[3.587, 3.446, 3.273]`), and achieves `66.67%` 3-seed mean `cjk_delimiterless` strict `ROSA-256` recall (`37.04%` 6-domain mean strict / `62.04%` combined). **(4) Zero-float ISO-C11 `Q14.18` kernels (`Steps 5 & 5b`, standalone additive `hal_hnet_dc_q14_18.c`):** `Step 5` (`SHA a53aad76...`) reports `0` FP insns (`x86_64`), `3` `fmov` moves (`aarch64`, JSON `aarch64_fp_instructions: 3`), FNV `ea4f98641f55c8cc` (`0` differing bits on tested streams, `7` UTF-8 splits blocked), cosine MAE `1.1e-5`, and `bs=1` skip speedups `1.000× / 2.477× / 4.484× / 7.731×`. `Step 5b` (`SHA 69d2f46e...`, low-rank `I + U·Vᵀ`) reports `0` FP insns (`x86_64`), `0` FP arithmetic insns / `15` `fmov` moves (`aarch64`), exact `Step 5` regression, 64-step stream `56667af0aefe76ca` (`0` differing bits; `0` random-stream splits blocked), `prob_p` MAE `5.3e-6` (`100.0%` discrete agreement vs. `float64`), and paired `x86_64` router speedups **`3.31×` (`d=256, r=32`, `4.0×` smaller)** and **`20.70×` (`d=1024, r=64`, `8.0×` smaller)**. *(Honest boundary: `hal_hnet_dc_q14_18.c` is not yet linked into `build.rs` / `main.rs` of released `arkond` binaries, and `0.93 MB` train / nominal `1.47 MB` exposure cannot validate Cartesia's multi-billion-parameter `10×` claims.)*

---

## 1. Background, Scope & Relation to `goombalab/hnet` (`SRC-027`)

`goombalab/hnet` (`MIT`, `arXiv:2507.07955v2`, public `v1 / LH-Net` pushed `2025-11-20`) introduced end-to-end cosine-similarity Dynamic Chunking (`RoutingModule` with identity-initialized `q/k`, `DeChunkLayer` causal EMA backed by `mamba_chunk_scan_combined`, STE gate with FP32 zero-init `residual_proj`, balancing `ratio_loss`, and staged `lr_multiplier`). Cartesia's October 28, 2026 blog posts (*From Tokens to Bytes I & II*) describe a newer closed architecture and prompt-boundary scoring pitfalls. Our implementation strictly transfers only verifiable mathematical components from public `v1` into `Arkon` with four explicit design boundaries: **(i)** zero `mamba_ssm` imports (replaced by a pure-PyTorch `O(log M)` parallel-depth affine doubling scan), **(ii)** no attachment of `DC` to a frozen `7.2B` checkpoint, **(iii)** no extrapolation of `10×` large-scale claims to `4.8–6.9M` / `1.47 MB` tests, and **(iv)** no heavy neural byte duels on CPU. All 9 reports follow Preprint #19 (`10.5281/zenodo.25537818`); only `Step 1` explicitly records `omri_published_slice_touched = false` in JSON.

---

## 2. Prompt-Boundary Bias, UTF-8 Atomicity & `ROSA-256` (`Steps 1, 2, 3, 6`)

### 2.1 `Step 1` — Prompt-Boundary `BPB` Marginalization Audit (`0` GPU)

Evaluating `log P(completion | prompt)` via naive concatenation `encode(prompt) + encode(completion)` can diverge from canonical joint-minus-prompt or boundary-marginalized scoring whenever a token merges across the boundary. Table 1 audits 25 canonical boundary cases (`en`, `ru`, `1C/BSL`, `mojo`, `sql`, `json`, `zh`) using **`arkon_prompt_boundary_bpb_audit.py`'s bigram-LM scoring surrogate** (finite UTF-8 backtrack marginalization `nll_marginalized_ratio = -(logsumexp(joint_lps) - logsumexp(prompt_lps))` vs. `nll_canonical_ratio = nll_full_joint - nll_prompt_only`; note canonical ratios can be negative, e.g., `rwkv_world`'s `sp_en_2` canonical ratio `−5.64923` [marginalized counterpart `−5.64925`], reflecting a bigram surrogate rather than normalized neural conditional NLLs):

| Tokenizer | Vocab | Boundary Mismatch | Cases &#124;ΔBPB&#124; &gt; 1e-4 | Mean &#124;ΔBPB&#124; (canon) | Max &#124;ΔBPB&#124; | Pooled `B/tok`\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `utf8_bytes_256` | `256` | `0/25` (`0.0%`) | `0/25` | `0.000` | `0.000` | `1.0000` |
| `in_corpus_byte_bpe_pretok_530` | `530` | `3/25` (`12.0%`) | `3/25` | `0.238` | `3.116` | `1.7158` |
| `in_corpus_byte_bpe_nopretok_585` | `585` | `11/25` (`44.0%`) | `12/25` | `2.256` | `14.312` | `1.6801` |
| `rwkv_world_v20230424_65529` | `65,530` | `8/25` (`32.0%`) | `9/25` | `1.590` | `15.167` | `3.5975` |

*\*JSON field `macro_bytes_per_token` is pooled `total_bytes / total_tokens` (e.g., `2,342 / 651 = 3.5975` for `rwkv_world`), not arithmetic mean across domains.*

Byte-level `utf8_bytes_256` eliminates boundary mismatch identically (`0/25`, `0.00000` BPB bias), whereas `rwkv_world_v20230424_65529` compresses English `6.0625 B/tok`, Russian `5.4536`, 1C/BSL `3.7186`, CJK `3.0000`, SQL `2.9792`, Mojo `2.4190`, and minified JSON `2.3375 B/tok` — distorting `9/25` surrogate completion scores up to **`15.167 BPB`** (`mean_abs_delta_naive_vs_marginalized_bpb = 1.590`, `in_corpus_byte_bpe_nopretok_585 = 2.256`, `pretok_530 = 0.238`).

### 2.2 `Step 2` — Micro `H-RWKV-7` `DC` & `RFC-3629` UTF-8 Shielding (`Tesla T4`, `8` runs, `n=2`)

Unit checks (`all_unit_checks_passed = true`) verify: `O(log M)` parallel-depth `CausalEMADeChunk` affine doubling scan vs. sequential `.step()` `max_abs = 4.77e-7`; `W_q = W_k = I` (`0.0`); `ratio_loss = 1.0` (`N=4`) / `4.0` (all-ones collapse); synthetic UTF-8 splits `30 → 0`; and staged LR groups `[0.001, 0.003]`. Corpus: `train_total_bytes = 413,423 B` (`zh = 7,600 B`, `1.8%`; sum of 4 domain fields = `413,417 B`, `6 B` discrepancy consistent with separator bytes between domains — preserved as reported in immutable `step2.corpus`; `bytes_per_run = 737,280 B = 180 × 32 × 128`).

| Arm (`Step 2`, `n=2`, seeds `42, 137`) | Val BPB (`mean ± s`) | `en` | `ru` | `code` | `zh` | Avg `N` | Mid-CP Splits | Valid UTF-8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_dc_utf8_atomic` | `3.9600 ± 0.0165` | `3.1032` | `2.2851` | `3.3698` | `7.0817` | `23.331` | `0` | `99.00%` |
| `arm_fixed_stride_4` | `4.0740 ± 0.1363` | `3.2339` | `2.2719` | `3.5267` | `7.2637` | `6.766` | `0` | `99.05%` |
| `arm_dc_no_utf8_guard` | `4.0938 ± 0.2745` | `3.1266` | `2.2939` | `3.4783` | `7.4764` | `3.904` | `1,459` | `61.00%` |
| `arm_static_hash_filter` | `4.2013 ± 0.1600` | `3.1302` | `2.2273` | `3.4146` | `8.0333` | `3.003` | `0` | `99.50%` |

Without `RFC-3629` shielding, **our unguarded `LH-Net-v1`-inspired routing implementation** (`arm_dc_no_utf8_guard`) produced **`1,459` mid-codepoint splits** (`317` seed `42`, `1,142` seed `137`; `ru_wiki` seed `137` drops to **`0.0%` valid chunks**; `zh_wiki` averages `2.129 / 4.395 B/chunk`). Separately, adding interior-boundary `RFC-3629` shielding in `arm_dc_utf8_atomic` cuts counted interior splits to **`0`** and lowers validation BPB to **`3.9600 ± 0.0165`** (best on `en`, `code`, and `zh`). However, interior-boundary protection is distinct from complete-chunk validity: under `1.8%` Chinese (`7,600 / 413,423 B`), `arm_dc_utf8_atomic` records `zh_wiki` chunks of `27.307` and `128.000 B/chunk` (`avg_compression_n` rising to `23.331`) and **`zh_wiki` complete-chunk UTF-8 validity of `88.0%` (`s=42`) and `43.75%` (`s=137`, `step2.all_runs[7]`)** despite `0` counted interior splits (`99.00%` aggregate; `ru_wiki`: `97.67% / 98.67%`). We do not attribute this gap to window truncation without source-level evidence; the later `trimmed` validity metric in `v2_abl` / `v2_duel` is distinct.

### 2.3 `Step 3` & `Step 6` — Dynamic `ROSA-256` Triggers & `cartesia-ai/hnet_1stage_L` Router Inspection

- **`Step 3` (6 domains, `Tesla T4`):** `static_ws_punct` scores `0.0%` strict (`66.67%` combined; `0%` on `cjk_delimiterless` and `delim_free_concat`). `static_hash_filter` hits `100.0%` combined only by shredding text to `1.710 B/chunk` (`15.28%` strict). `frozen_cosine_trigger` (control) scores `23.61%` strict / `54.45%` combined (`6.256 B/chunk`). `dc_trained_trigger` (from `Step 2`) achieves best mean strict recall **`30.55%`** (`100.0%` on `ru_prose_and_1c`, `50.0%` on `delim_free_concat`, `33.33%` on `mojo_kernel`), but `0.0%` on `cjk_delimiterless` (`56.0 B/chunk`), `sql_dense`, and `minified_json`.
- **`Step 6` (`cartesia-ai/hnet_1stage_L`, `2,717,693,627 B`, `Apache-2.0`, `mamba_ssm` absent → `emb_plus_pretrained_router_only`, `60.17 s`):** The pretrained router moved far from identity (`‖W_q − I‖_F = 175.0901`, `‖W_k − I‖_F = 226.9436`, top-5 SV `[160.08, 57.31, 26.34, 13.41, 3.57]`; FP32 `residual_proj` `‖W_res‖_F = 531.7856`). Without `RFC-3629` shielding, it produced **`156` mid-codepoint splits** (`ru_prose`: `73`, `code_1c_bsl`: `44`, `cjk_zh`: `39`, `code_sql`: `0`, `minified_json`: `0`, `code_mojo`: `0`).

---

## 3. Initial Duel (`Step 4`), `H-RWKV-7 v2` Ablation & Expanded `2×T4` Iso-FLOP Duel

### 3.1 `Step 4` — Preliminary Byte-Native Duel (`901,120 B` ≈ `0.90 MB`/run, `n=2`, `iso-FLOP gap = −0.11%`)

On `612,106 B` train / `901,120 B` seen per run (`T4`, summed `train_sec = 2,204.99 s`; JSON `elapsed_sec = 2,306.94 s`): `arm_bpe_rwkv7` (`8.04M`, `L=13`, `vocab=2048`, `3.194 B/tok`) scores **`3.0500 ± 0.0066 BPB`** (`ood_1c_mojo = 3.8503`), `arm_static_patch_rwkv7` (`4.89M`, `N=3.925`) scores `3.0718 ± 0.0403` (`ood_1c_mojo = 3.6029`), and `arm_h_rwkv7_1stage` (`4.89M`, `N=4.087`, `0` splits) scores `3.1304 ± 0.1157` — best on `ood_1c_mojo` (**`3.5866`**, `−0.2637` vs. BPE) and better than BPE on `ru_wiki` (`2.2838` vs. `2.3416`). Attaching `ROSA-256` yields **`42.86%` (`3/7`, `s=42`, strict chunk hits `2/7`, byte acc `47.66%`)** and **`85.71%` (`6/7`, `s=137`, strict chunk hits `1/7`, byte acc `92.19%`)** combined span recall, vs. **`0/7` (`0.0%`) pure-model exact-ID hits** (`pure_h_rwkv7_exact_id_pct`; note baseline exact-ID and ROSA combined span recall are distinct metrics). *(Blueprint audit: the earlier dense `ArkonZeroHRWKV7Config` yields `0.6063B` params, not `3B`, motivating the explicit MoE sweeps below.)*

### 3.2 `H-RWKV-7 v2` Ablation: Per-Window `ratio_loss`, Balanced Sampling & Low-Rank `I + U·Vᵀ` (`10` runs, `n=2`, summed `train_sec = 1,499.00 s`)

The underlying training pool (`621,850 B`) contains **`20.86%` Chinese (`129,748 B`)**, while **`scripts/250_hnet_v2_lowrank_perwindow_and_3b_moe_t4.py` lines `367–375`** explicitly sets `BalancedMultilingualByteSampler` probabilities to **`en/ru/code/zh = 68:18:12:2`** when `balanced=false` and **`25:25:25:25`** when `balanced=true` (source SHA archived in Section 6). Replacing global `ratio_loss` with `per-window` / `per-domain` byte-unit loss and factorizing `q/k` as **`I + U·Vᵀ`** (`V=0` init, `r=32`, **`4.0×`** router compression at `d=256`: `131,072 → 32,768` params; **`8.0×`** at `d=1024, r=64`) yields `0` mid-codepoint splits and `100.00%` trimmed UTF-8-valid chunks across all 5 arms:

| Arm (`v2`, `n=2`, seeds `42, 137`) | Router Params | Val BPB (`mean ± s`) | `en` / `ru` / `code` / `zh` BPB | `en` / `ru` / `code` / **`zh` B/chunk** | Splits (Valid) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bal_perwin_lowr` | `32,768` | `3.3472 ± 0.0067` | `3.4547` / `2.3542` / `3.1933` / `4.3864` | `3.196` / `3.846` / `3.414` / **`3.922`** | `0` (`100.00%`) |
| `bal_perwin_full` | `131,072` | `3.3632 ± 0.0366` | `3.4680` / `2.4031` / `3.2532` / `4.3285` | `3.769` / `3.931` / `3.712` / **`3.800`** | `0` (`100.00%`) |
| `bal_perdom_lowr` | `32,768` | `3.3756 ± 0.0168` | `3.4676` / `2.3827` / `3.2335` / `4.4186` | `4.364` / `3.727` / `4.014` / **`3.170`** | `0` (`100.00%`) |
| `imbal_perwin_lowr` | `32,768` | `3.6101 ± 0.0037` | `3.1735` / `2.5060` / `3.4897` / `5.2710` | `3.036` / `3.685` / `3.904` / **`5.051`** | `0` (`100.00%`) |
| `imbal_global_full` | `131,072` | `3.7584 ± 0.0021` | `3.3080` / `2.6338` / `3.5387` / `5.5532` | `4.531` / `12.011` / `6.331` / **`126.000`** | `0` (`100.00%`) |

- **Mitigating observed Chinese chunk collapse under `2%` Chinese sampling (`68:18:12:2`):** `imbal_perwin_lowr` drops overall BPB by **`−0.1483`** vs. `imbal_global_full` and shrinks `zh` chunks **`126.000 → 5.051 B/chunk`** *(note: loss mode and router rank change jointly between these two arms)*.
- **Balanced `25×4` + low-rank:** `bal_perwin_lowr` achieves the **lower observed 2-seed mean BPB** (**`3.3472 ± 0.0067`** vs. full-rank `bal_perwin_full` `3.3632 ± 0.0366`, descriptive `5.5×` lower SD — not proven variance reduction at `n=2`), and balanced `3.196–3.922 B/chunk` across all 4 scripts. On `s=42` `ROSA-256` recheck (baseline: **`imbal_global_full`**), `cjk_delimiterless` strict recall jumps **`0.0% (504 B/chunk) → 66.67%` (`100.0%` combined, `4.383 B/chunk`)**, and 6-domain mean strict recall rises **`26.39% → 45.84%`** *(in this `s=42` recheck only: `mojo` strict moved `100% → 66.67%`; `minified_json` and `delim_free_concat` stayed `0%`)*.
- **Honest MoE architecture blueprints (untrained parameter/FLOP specs, `0 B` KV-cache):** `arkon-zero-h-rwkv7-2.94b-a1.13b-moe` (`2,939,855,876` total / `1,127,916,548` active params, `8.0×` low-rank router `262,144` params, `10.551 MiB BF16` state, `1.6902 GFLOP/B` at `N=4.5`, `2.1046` at `N=3.5`) and `arkon-zero-h-rwkv7-1.02b-a0.41b-moe` (`1,022,103,939` / `416,944,515`, `5.61 MiB BF16` state, `0.6624 GFLOP/B` at `N=4.5`).

### 3.3 Expanded `H-RWKV-7 v2` Iso-FLOP Duel (`2× Tesla T4`, `12` runs, `n=3`, summed `train_sec = 4,094.09 s`)

Unified bundle (`SHA-256: 11cb6565249f7a1e736c433d2d6337761246f909b79713ee8159596baf66de78`): **`925,534 B` train** (`en 320 KB`, `ru 260 KB`, `zh 220 KB` from HF `pleisto/wikipedia-cn-20230720-filtered`, `code 125.5 KB`), **`138,000 B` ID val**, **`80,105 B` unseen OOD val** (`ood_1c_bsl`, `ood_mojo`, `ood_sql`), balanced `25×4` sampling across all 4 arms, **nominal `1,474,560 B/run` byte-equivalent exposure** *(BPE sequence lengths are `52` / `49` tokens ≈ `128.09` / `128.18` estimated B/seq vs. `128` B for byte-native arms; realized byte exposure is not guaranteed identical)*, seeds `42, 137, 2026`. *(Cumulative `train_sec` reconciliation: `Step 2` `1472.76 s` [JSON `elapsed_sec = 1494.7`] + `Step 4` `2204.99 s` [`elapsed_sec = 2306.94`] + `v2_abl` `1499.00 s` [`elapsed_sec = 1541.68`] + `v2_duel` `4094.09 s` [sum of 12 `all_runs[*].train_sec`; JSON `wall_clock_sec = 0.19 s` is aggregator runtime] = **`9270.84 s`**; `+ Step 6 60.17 s = 9331.01 s ≈ 2.59 h`.)* **Approximately matched estimated `FLOP/B`** (not measured execution FLOPs): `H-RWKV-7 v2` (`14.94M FLOP/B`) vs. `BPE-pretok` (`15.32M FLOP/B`, `gap = −2.53%`) vs. `BPE-nopretok` (`14.43M FLOP/B`, `gap = +3.51%`). Prompt-boundary mismatch on the 25-case audit: **`BPE-pretok 20.0% (5/25)`**, `BPE-nopretok 12.0% (3/25)`, **`byte-level 0.0% (0/25)`**.

| Arm (`Expanded Duel`, `n=3`) | Params | `ID` Macro BPB | `OOD` Macro BPB | `en` / `ru` / `code` / `zh` BPB | `1C` / `Mojo` / `SQL` BPB | Macro `B/chunk` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_bpe_rwkv7_pretok` | `6,883,328` | **`2.9055 ± 0.0207`** | **`4.1487 ± 0.0173`** | `3.1299` / `2.2113` / `2.7990` / `3.4817` | `2.9874` / `4.0431` / `5.4155` | `2.463` |
| `arm_bpe_rwkv7_nopretok` | `6,883,328` | **`3.2005 ± 0.0567`** | **`4.3474 ± 0.0567`** | `3.5526` / `2.4415` / `3.1348` / `3.6729` | `3.2442` / `4.3034` / `5.4946` | `2.616` |
| `arm_static_patch_rwkv7` | `4,887,296` | **`3.0450 ± 0.0370`** | **`4.1560 ± 0.0282`** | `3.1130` / `2.2471` / `2.9580` / `3.8618` | `3.0677` / `4.0592` / `5.3411` | `3.253` |
| `arm_h_rwkv7_v2_lowrank_perwin` | `4,788,992` | **`3.1289 ± 0.0465`** | **`4.1666 ± 0.0087`** | `3.1992` / `2.2504` / `3.1879` / `3.8777` | `3.0620` / `4.1294` / `5.3086` | `2.700` |

| Paired Comparison (`v2 − Base`) | Metric | Mean `Δ` | `95% CI` (`df=2, t=4.303`) | Per-Seed `[42, 137, 2026]` | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v2 − BPE-pretok` | ID macro | `+0.2234` | `[+0.1536, +0.2932]` | `[0.2089, 0.2055, 0.2558]` | `CI>0` |
| `v2 − BPE-pretok` | ID ZH | `+0.3960` | `[+0.3289, +0.4632]` | `[0.4078, 0.3651, 0.4152]` | `CI>0` |
| `v2 − BPE-pretok` | OOD macro | `+0.0180` | `[−0.0463, +0.0822]` | `[0.0472, 0.0086, -0.0019]` | `spans 0` |
| `v2 − BPE-pretok` | OOD 1C/BSL | `+0.0746` | `[−0.0193, +0.1684]` | `[0.0764, 0.1114, 0.0359]` | `spans 0` |
| `v2 − BPE-pretok` | OOD Mojo | `+0.0863` | `[+0.0353, +0.1373]` | `[0.074, 0.0749, 0.11]` | `CI>0` |
| `v2 − BPE-pretok` | OOD SQL | `−0.1070` | `[−0.3187, +0.1047]` | `[-0.0087, -0.1605, -0.1517]` | `spans 0` |
| `v2 − BPE-nopretok` | ID macro | `−0.0716` | `[−0.2758, +0.1326]` | `[-0.0716, -0.1538, 0.0106]` | `spans 0` |
| `v2 − BPE-nopretok` | ID ZH | `+0.2048` | `[−0.0250, +0.4347]` | `[0.2004, 0.1146, 0.2995]` | `spans 0` |
| `v2 − BPE-nopretok` | OOD macro | `−0.1808` | `[−0.3327, −0.0288]` | `[-0.1235, -0.2452, -0.1736]` | `CI<0` |
| `v2 − BPE-nopretok` | OOD 1C/BSL | `−0.1823` | `[−0.3065, −0.0580]` | `[-0.1565, -0.2399, -0.1504]` | `CI<0` |
| `v2 − BPE-nopretok` | OOD Mojo | `−0.1740` | `[−0.3978, +0.0498]` | `[-0.2004, -0.248, -0.0737]` | `spans 0` |
| `v2 − BPE-nopretok` | OOD SQL | `−0.1860` | `[−0.5622, +0.1901]` | `[-0.0135, -0.2478, -0.2968]` | `spans 0` |
| `v2 − Static-Patch` | ID macro | `+0.0839` | `[−0.0985, +0.2662]` | `[0.006, 0.0938, 0.1518]` | `spans 0` |
| `v2 − Static-Patch` | ID ZH | `+0.0159` | `[−0.1190, +0.1508]` | `[-0.0415, 0.0227, 0.0665]` | `spans 0` |
| `v2 − Static-Patch` | OOD macro | `+0.0106` | `[−0.0620, +0.0833]` | `[0.03, -0.023, 0.0249]` | `spans 0` |
| `v2 − Static-Patch` | OOD 1C/BSL | `−0.0057` | `[−0.0617, +0.0503]` | `[-0.0305, 0.0136, -0.0003]` | `spans 0` |
| `v2 − Static-Patch` | OOD Mojo | `+0.0702` | `[−0.0329, +0.1734]` | `[0.0689, 0.0294, 0.1124]` | `spans 0` |
| `v2 − Static-Patch` | OOD SQL | `−0.0325` | `[−0.2363, +0.1712]` | `[0.0518, -0.112, -0.0374]` | `spans 0` |

All 3 seeds of `H-RWKV-7 v2` hold `0` mid-codepoint splits, `100.00%` trimmed UTF-8 validity, `zh` mean **`3.435 B/chunk`** (per seed: `[3.587, 3.446, 3.273]`), **`30.4%` fewer params than `BPE-pretok`** (`4,788,992` vs. `6,883,328`), **`3.2×` lower `OOD` seed SD than `Static-Patch`**, and `ROSA-256` 3-seed `cjk_delimiterless` strict recall **`66.67% / 100.0% / 33.33%`** (`mean 66.67%`, `3.36–3.45 B/chunk`; `minified_json` strict `[0.0, 50.0, 0.0]` = **`1/6` = `16.67%`**; `delim_free_concat` strict `[66.67, 66.67, 0.0]` = **`4/9` = `44.44%`** *(mean of rounded per-seed pcts: `44.45%`)*; 6-domain mean **`37.04%` strict / `62.04%` combined**).

---

## 4. Zero-Float ISO-C11 `Q14.18` Cross-ISA Kernels (`Steps 5 & 5b`, `x86_64 == ARM64`)

Standalone additive module `arkond_native/src/hal_hnet_dc_q14_18.c` (note two revisions in Section 6: **`Step 5` ran on `SHA a53aad762cf2a71fc1aa88f2adc06031464aff181ee7d8c1ad43277bb0165cf9`**; **`Step 5b` ran on current `SHA 69d2f46ebd8ef68b9bedfe95d6f6914e13d8905759c565020b04504e4d19cc58`** adding low-rank **`I + U·Vᵀ`** functions `arkhnet_lowrank_id_proj_q18`, `arkhnet_dense_proj_q18`, `arkhnet_routing_lowrank_step_q18`; overflow guard, `0` `malloc`, and `64`-step stream length are source-verified in `scripts/252` & `hal_hnet_dc_q14_18.c`):

| Verification Item | `x86_64` | `aarch64` (`qemu-aarch64`) | Parity / Accuracy / Speedup |
| :--- | :---: | :---: | :---: |
| `Step 5` `objdump -d` FP audit (`6,616 / 7,264 B` `.o`) | `0` FP insns | `3` `fmov` moves (JSON `aarch64_fp_instructions: 3`) | `route_fnv = ea4f98641f55c8cc`, **`0` diff bits** on tested inputs, `7` UTF-8 splits blocked |
| `Step 5` cosine vs. `float64` (`200` trials) & `bs=1` skip | `2.637 → 0.341 s` | matching FNVs | `MAE = 1.1e-5`, `MaxAE = 5.46e-5`; **`1.000× / 2.477× / 4.484× / 7.731×`** |
| `Step 5b` `objdump -d` FP audit (`11,792 / 15,216 B` `.o`) | **`0` FP insns** | **`0` FP arith** (`15` `fmov`) | Step 5 reg `ea4f98641f55c8cc` exact; `step=0` identity `true` |
| `Step 5b` 64-step low-rank stream (`d=256, r=32`) | `56667af0aefe76ca` | `56667af0aefe76ca` | **`0` diff bits** on tested stream (`utf8_continuation_splits_blocked = 0`*) |
| `Step 5b` vs. `float64` (`200` std / `20` `12×` extreme) | `prob_p` MAE `5.3e-6` | Max `1.85e-5` / `1.38e-5` | **`100.0%` discrete boundary agreement** (proj max err mean `5.6e-6`) |
| `Step 5b` paired `d=256, r=32` (`600` iters, `4.0×`) | `327.35 → 99.00 µs` | `9b314afb513c4787` exact | **`3.31×` faster** (`524,288 → 131,072 B` Q18) |
| `Step 5b` paired `d=1024, r=64` (`60` iters, `8.0×`) | `15,776.63 → 762.22 µs` | `2ba687a88b9c5b12` exact | **`20.70×` faster** (`8,388,608 → 1,048,576 B` Q18; author hypothesizes L2/L3 cache benefit) |

*Note: In `Step 5b`'s random 64-step stream, no continuation-byte step crossed `p > 0.5` (`utf8_continuation_splits_blocked = 0`); the shielding branch `(raw_byte & 0xC0) == 0x80` is identical to `Step 5`, where `7` splits were blocked.*

---

## 5. Consolidated Negative Results & Limitations (`NR-20 #1..#6`)

- **`NR-20 #1` (`BPE-pretok` Wins `ID`, `id_zh` & `ood_mojo` at `1.47 MB` Exposure):** In the expanded 3-seed duel, regex-pretokenized `BPE` beats `H-RWKV-7 v2` on `ID` (`+0.2234 [+0.1536, +0.2932]`), `id_zh` (`+0.3960 [+0.3289, +0.4632]`), and `ood_mojo` (`+0.0863 [+0.0353, +0.1373]`). Only `BPE-nopretok` (`OOD −0.1808`, `ood_1c_bsl −0.1823`) shows a `95% CI` strictly below zero; `OOD` vs. `BPE-pretok` (`+0.0180 [−0.0463, +0.0822]`), `ood_sql` (`−0.1070 [−0.3187, +0.1047]`), and `Static-Patch` (`+0.0106 [−0.0620, +0.0833]`) show **no statistically detectable difference at the unadjusted 95% level** (not proven equivalence).
- **`NR-20 #2` (Corpus, Exposure & Model Scale Ceiling):** Training corpora span `413,423 B` (`Step 2`), `612,106 B` (`Step 4`, `901,120 B`/run exposure), `621,850 B` (`v2_abl`), and `925,534 B` (`v2_duel`, nominal `1,474,560 B/run` byte-equivalent exposure; `BPE` arms are approximately matched on estimated `FLOP/B`, not measured FLOPs); exact model parameter counts span `2,476,800–8,039,424` *(note: `v2_duel` JSON's own disclaimer text says `7.3–8.0M` BPE, whereas actual `arm_bpe_rwkv7_*` params are `6,883,328` — we report exact `6,883,328`)*. Cartesia's multi-billion-parameter `10×` claims cannot be asserted or refuted here. `1.02B` / `2.94B` MoE entries are untrained parameter/FLOP blueprints.
- **`NR-20 #3` (Small Sample Sizes & Unadjusted `CIs`):** `Steps 2/4/v2` use `n=2` seeds; the expanded duel uses `n=3` seeds (wide `df=2, t=4.303` intervals, unadjusted for multiple comparisons).
- **`NR-20 #4` (`Step 6` Router-Only Inspection):** Without `mamba_ssm`, `cartesia-ai/hnet_1stage_L` was evaluated in `emb_plus_pretrained_router_only` mode (measuring learned router geometry and unguarded UTF-8 splits, not full-model BPB).
- **`NR-20 #5` (Standalone C11 Module, Two Source Revisions & `Step 5b` Random Guard Count):** `hal_hnet_dc_q14_18.c` is additive and **not yet linked** into `build.rs` / `main.rs` of released `arkond` binaries (`v1.0.24` retains verified `arkond` runtime behavior). `Step 5` ran on revision `a53aad76...` and `Step 5b` on `69d2f46e...`. `Step 5b`'s `64`-step random stream triggered `0` continuation-byte threshold crossings (vs. `7` blocked in `Step 5`); **AArch64 outputs were parity-checked under `qemu-aarch64`; timings are `x86_64` only**. Matching FNVs establish tested checksum agreement, not universal formal proof.
- **`NR-20 #6` (`ROSA-256` Domain Gaps & Wall-Time Accounting):** **In the `s=42` `v2` ablation recheck only**, `ROSA-256` strict recall was `0.0%` on `minified_json` and `delim_free_concat` (`mojo` strict `100% → 66.67%`). In the **expanded 3-seed duel**, `ROSA-256` strict recall equals **`1/6` = `16.67%` on `minified_json` (`[0.0, 50.0, 0.0]`)** and **`4/9` = `44.44%` on `delim_free_concat` (`[66.67, 66.67, 0.0]`; mean of rounded pcts `44.45%`)**. Cumulative GPU time (`9,270.84 s`) sums per-run `all_runs[*].train_sec` across the 36 runs (distinct from `elapsed_sec` and `v2_duel`'s `0.19 s` aggregator `wall_clock_sec`).

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Report step1 (hnet_step1_prompt_boundary_bpb_audit.json)` | `152bffd48a3c9b154ca0cdfda312d30c47b9e1ac086e60fa3c113fce903147f3` |
| `Report step2 (hnet_step2_micro_wkv7_dc_t4_report.json)` | `504ecd531e770ea4529211c1bdef6697f97ad163c85a4be35821a037196dd87b` |
| `Report step3 (hnet_step3_rosa_dynamic_boundary_t4_report.json)` | `4092d82b4b6d15cd068d438f24e47502cd7e89df6c776dd9dbd20d4ed09e8f6b` |
| `Report step4 (hnet_step4_arkon_zero_byte_duel_t4_report.json)` | `9c6c2855a4e157c0c3673c4790e336ba275416def24d38910860a018fb621faa` |
| `Report step5 (hnet_step5_arkond_q14_18_dc_dual_isa_report.json)` | `40b93bdcc7d0147d946a56b19fc604e65cd5179f797fdf862de9f6ddaffdc130` |
| `Report step5b (hnet_step5b_arkond_lowrank_router_dual_isa_report.json)` | `db2f08c8627009bb2ee21cc946b7db17a54161345dc6f53b31875e5aacdbb462` |
| `Report step6 (hnet_step6_cartesia_boundary_inspect_t4_report.json)` | `a5525b590446972c06c29852c87488ff7520b475dfca2d78c4a704464ff8e5f1` |
| `Report v2_abl (hnet_v2_lowrank_perwindow_3b_moe_t4_report.json)` | `3bdc140da5fb0c3fd91e76f112cf82e8cb657c9fe9ad7b44a936a34a7e331a4f` |
| `Report v2_duel (hnet_v2_expanded_iso_flop_duel_t4_report.json)` | `1535fa1aeb7dda100b7547b7f0ab7ef09ac482b6e83b89bc3893071f3dd59201` |
| `Source tpu_pallas_wkv7/arkon_prompt_boundary_bpb_audit.py (Step 5b / current)` | `082c315dead6c4d11d61e8eb0faa03a9b4895fab953b99102bec20a6279633db` |
| `Source tpu_pallas_wkv7/arkon_hnet_dc_micro_wkv7.py (Step 5b / current)` | `5a07ab9d620c3e035324657d413ec180d29f2cd9e6414519c52bc8828d3a5dd7` |
| `Source tpu_pallas_wkv7/arkon_rosa_dynamic_boundary.py (Step 5b / current)` | `51bd6f535eea14003d7097eb3b16c6ecae20f8ba9bf721fd1bdcad0ff859fa74` |
| `Source tpu_pallas_wkv7/arkon_zero_h_rwkv7.py (Step 5b / current)` | `34c84db7dbbdad888b4e57467b6524a9f46dd3cd002f4b72513c0594632fea44` |
| `Source arkond_native/src/hal_hnet_dc_q14_18.c (Step 5b / current)` | `69d2f46ebd8ef68b9bedfe95d6f6914e13d8905759c565020b04504e4d19cc58` |
| `Source arkond_native/src/hal_hnet_dc_q14_18.c (Step 5 historical run)` | `a53aad762cf2a71fc1aa88f2adc06031464aff181ee7d8c1ad43277bb0165cf9` |
| `Runner 245_run_hnet_prompt_boundary_bpb_audit.py` | `708664582c8e2e59cce34c2d9ae52f04021239e8b34aef5382e325e29d2c0d9b` |
| `Runner 246_hnet_steps2_3_micro_wkv7_dc_and_rosa_t4.py` | `76c556c387d2ca737b9e07fd245dc0599ae698c20c9bfb5c2887fabfb20655f4` |
| `Runner 247_hnet_step4_arkon_zero_byte_duel_t4.py` | `885e8744258a57de67152c4fbed856fb1042c7e49442ac8ff42195985f5c6d23` |
| `Runner 248_hnet_step5_arkond_q14_18_dc_dual_isa.py` | `c45e3989779a1f35e398042b23c05c7431c278a787a5b5f3dbfe5bda7312eee0` |
| `Runner 249_hnet_step6_cartesia_boundary_inspect_t4.py` | `a9f1546c6d052a4b0c57dade0d035e71ed4f6c28cbda57e29262b175e9fa65b1` |
| `Runner 250_hnet_v2_lowrank_perwindow_and_3b_moe_t4.py` | `64a13d65545d6082104af775a14523138835029a6ab7eef4f4d58b1137824186` |
| `Runner 251_hnet_v2_expanded_iso_flop_duel_t4.py` | `66cd72f32a7a91f0f80f40dec6a0a655647b73be16c03c1f50efe9596c708190` |
| `Runner 252_hnet_step5b_arkond_lowrank_router_dual_isa.py` | `801240b307fecf04a456d4a17a57186f049ad2b15ebb78519d26096147f7a420` |
| `Exact Audit (arkon_v1_0_24_paper20_exact_audit.json)` | `4c1bea4a4ec40125826bb368576bf2e83af871de7b61c4a8142263ba19c7d39d` |
| `Expanded Duel Corpus Bundle (sha256)` | `11cb6565249f7a1e736c433d2d6337761246f909b79713ee8159596baf66de78` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`100%` spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. All Colab `Tesla T4` VMs used for `Steps 2, 3, 4, and 6`, `v2`, and the `2×T4` duel were reported deleted cleanly (`0 B` model weights stored on local disk).
