# Closing the Slot-Delta Factorial: Full-Decayed `24 KiB` Split-Heads, `22.6M` Scale Transfer, and the BPE Decay-Horizon Initialization Trap

> **`Arkon v1.0.23` — Flagship Scientific Systems Preprint #19**
> **Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
> **Author:** Mike Mantush (ORCID: `0009-0004-8539-6661`) · **License:** `Apache-2.0` · **Date:** `2026-12-22`
> **Prior Preprint #18 DOI:** [`10.5281/zenodo.25528169`](https://doi.org/10.5281/zenodo.25528169) (Concept [`10.5281/zenodo.25528168`](https://doi.org/10.5281/zenodo.25528168))
> **Publication Status:** *Self-deposited scientific preprint on CERN Zenodo (multi-vendor LLM Consilium audited; not peer-reviewed by an academic journal or conference).*
> **Rounding Convention:** *All displayed derived figures use `Decimal(ROUND_HALF_UP)` applied to the published aggregate fields.*

---

## Abstract

We close every open empirical gap flagged in Preprint #18 (`NR-18 #4` & `NR-18 #5`) across **five controlled Colab `Tesla T4` experiments (`258`, `259`, `260`, `261a`, `261b`; `72` runs; `17435.78 s` ≈ `4.84 h` remote GPU; `0 B` weights on local disk)** on the identical `Salesforce/wikitext-2-raw-v1` corpus (`train SHA-256` / `test SHA-256` verified byte-for-byte in all runs). **(1) Missing `24 KiB` factorial cell & `21.3×`-horizon (`8,192 / 384 B`) norm curves (`Exp 258`, UTF-8 bytes, `L=4, D=256, H=4`):** With `4/4` exact 4-decimal `s=0` parity matches to Preprint #18 (`2.5797`, `2.6492`, `2.8807`, `2.6649`), adding per-channel `diag(w_t)` to the slot tier of `24 KiB` two-tier (`arm_two_tier_full_diag_24kib`, `n=3`) achieves **`2.6419 ± 0.0099 bpb`** — **`−0.0318` vs. Preprint #18's `n=3` half-decayed `24 KiB` mean (`2.6737`, `253`)** and **`−0.0326` vs. `n=3` `8 KiB diag(w)` mean (`2.6745`, `254`)**, closing **`37.5%`** of the `n=3` `8 KiB → 32 KiB` gap `(2.6745 − 2.6419) / (2.6745 − 2.5876)` to `RWKV-7 32 KiB` (`2.5876`, `253`). *(Note for transparency: comparing this `n=3` mean descriptively against `Exp 258`'s single-seed `s=0` parity rows `half=2.6649`, `orth8=2.6492`, `rwkv7=2.5797` gives smaller mixed-`n` gaps of `−0.0230`, `−0.0073`, and `10.5%`.)* On the `4,096 / 384 B` horizon, the slot-tier norm ratio drops from `1.79×` (half-decayed `s=0`) to **`1.01×`** (full-decayed `n=3`), matrix stays flat (`1.01× → 1.00×`), and full-decayed total `8,192 / 384 B` ratio is **`1.00×`**; `2,048 B` distractor drift shrinks from `−0.0127` (`253` `n=3`; `258 s=0`: `−0.0124`) to **`−0.0044`**. Newly logged `undecayed_delta_32kib` (`n=3`, closing `252B`'s unlogged norm gap) grows **`35.47 → 89.77 (2.53×) → 118.73 (3.34×` mean of seed ratios; `3.35×` ratio of aggregate norms)** (`ext_late = 3.4346`), while `RWKV-7 32 KiB diag(w)` holds **`1.00×`** at both `4,096 / 384 B` and `8,192 / 384 B`. **(2) Scale transfer (`Exp 260`, `L=8, D=512, H=8`, `~22.6M` params — `7.28×` the small `RWKV-7` config: `22,599,176` vs. `3,102,468`, UTF-8 bytes, width-scaled `lr=8e-4`, FP16 blocks/FP32 memory, `n=3`):** `RWKV-7 64 KiB` (**`2.4132`**) remains best, and the `16 KiB` orthogonal-slot arm (**`2.4617`**) improves BPB by **`0.0970`** over zero memory (`2.5587`) while using **one quarter of `RWKV-7`'s FP16-equivalent recurrent-state storage** (at a `+0.0485` BPB penalty; recurrent updates run in FP32); meanwhile **full two-tier `48 KiB` (`2.4314`) overtakes `Gated DeltaNet 64 KiB` (`2.4565`) on the mean** (reversing their small-scale 3-seed order: `253` `GD = 2.6404` vs. `258` full two-tier `2.6419`; all decayed arms `0.99×–1.01×` norm at `8,192 / 384 B`). The `1×` vs. `4×` state BPB gap **narrows by `44.2%`** (`+0.0869` from Preprint #18 → `+0.0485 bpb`), and `16 KiB` retains **`2.01×`** isolated CUDA-Event memory-layer speedup (`15.09` vs. `30.31 ms`; `19.4%` lower `mean_train_wall_sec`). **(3) BPE tokenization transfer & the decay-horizon initialization trap (`Exps 259, 261a, 261b`, `gpt2 r50k_base`, `vocab=50,257`, tied emb = `12.87M` / `81.2%` of `15.84M` params, `4.5562 B/tok`):** At Preprint #18's `w_init=0.95` (`259`, `220` steps, `n=3`), the ranking **reverses**: `8 KiB diag(w)` **`2.0443`** beats `0-mem` `2.0547` and **`32 KiB RWKV-7` `2.0770`** (`Δ = −0.0327`, `3/3` seeds). Rather than reporting a premature BPE win, **`Exp 259`** records `decay_w_mean` in `0.9485–0.9498` (`decay_w_slot_mean = 0.9504`; `w = 0.95` ⇒ **`61.57 B` half-life**, `35.4×` longer than Preprint #18's `n=3` byte-level `RWKV-7` `1.74 B` at `w=0.6710`; `258 s=0` `w=0.6686` gives `1.72 B`), while separate diagnostic runs (`261a`, `261b`) record **`76` `bias_gnorm` checkpoints spanning `0.0000–0.0041`** (rounded zeros, not proof of exact zero gradients; peak `0.0041` at `261b arm_rwkv7_dplr_diag_32kib w_init=0.5 seed=1 step220_bias_gnorm`) — consistent with limited decay adaptation under our training setup (contributions of embedding tying and gradient clipping remain unisolated). Re-initializing to the approximately byte-horizon-matched decay **`w_init=0.15` (`1.66 B` vs. `1.74 B`)** at `220` steps (`261a`, `n=3`) lowers `32 KiB RWKV-7` by **`−0.0402 bpb`** (**`2.0368`** vs. `8 KiB` `2.0451`, flipping `32 KiB` back to #1 on the 3-seed mean, `2/3` seeds). At `660` steps (`261b`, `n=2`, `0-mem` drops `2.0547 → 1.7840`), `32 KiB RWKV-7` at intermediate **`w_init=0.50` (`4.56 B`)** leads overall (**`1.7695 ± 0.0023`**), while under slow `w_init=0.95`, `8 KiB diag(w)` leads on the 2-seed mean (`1.7721` vs. `1.7805`, `Δ = −0.0084`, `1/2` seeds: `[−0.0183, +0.0015]`).

---

## 1. Study Design & Continuity from Preprint #18

Preprint #18 (`Arkon v1.0.22`, DOI [`10.5281/zenodo.25528169`](https://doi.org/10.5281/zenodo.25528169)) completed a `3×2` `WikiText-2-raw-v1` UTF-8 byte factorial at `L=4, D=256, H=4` (`~3.1M` params), explicitly leaving three empirical boundaries open (`NR-18 #4` & `NR-18 #5`): (i) the missing **full-decayed `24 KiB` split-head** cell and unlogged `252B` undecayed norm trajectories, (ii) **scale transfer** (`L=8, D=512, H=8`, `~22.6M` params, width-scaled `lr=8e-4`, FP16 Transformer blocks/FP32 memory), and (iii) **BPE tokenization transfer** (`gpt2 r50k_base`, `vocab=50,257`, tied embeddings, `bs=32, 220` steps, FP16 blocks/FP32 memory, exact byte-normalized BPB = `nats_sum / (ln(2) · exact_utf8_bytes_sum)`). Every experiment uses the identical corpus (`train = 10,951,562 B`, `test = 1,292,013 B`, exact `SHA-256` asserted inside every remote runner), **FP32** recurrent memory updates, and clean VM deletion (`0` orphan `T4` VMs). All three Preprint #18 reference JSONs (`252`, `253`, `254`) and all five new reports (`258`, `259`, `260`, `261a`, `261b`) are SHA-256-indexed in Section 6.

---

## 2. Experiment `258` — Full-Decayed `24 KiB` Split-Head, `8,192 B` Norm Curves & CUDA Microbench (`NR-18 #5`)

Exact Preprint #18 protocol (`bs=64, steps=300, n_chunks=6, chunk_len=64, lr=1.2e-3, UTF-8 bytes`), extended with a non-interfering `128`-chunk (`8,192 B = 21.3×` horizon) pass, `11`-point norm curves (`64 B .. 8,192 B`), separate slot/matrix norms for two-tier arms, and an isolated `torch.cuda.Event` memory-only forward microbenchmark (`B=64, T=64, warmup=20, iters=60`). All `4/4` `s=0` parity checks match Preprint #18 (`252/253/254`) to all 4 decimals (`rwkv7_32kib = 2.5797`, `orth8_diag = 2.6492`, `undecayed_orth8 = 2.8807`, `two_tier_half24 = 2.6649`), and `undecayed_delta_32kib` `n=3` matches `252B` (`3.0359 == 3.0359`).

| Arm (`L=4, D=256, H=4`, UTF-8) | State FP16 | `overall_bpb` (`4 KiB`) | `ext8k` (`late 7–8 KiB`) | `clean_gain` | `dist2048` | `norm` (`4K → 8K / 384 B`) | Mean `w` (mat / slot) | CUDA Fwd (`B=64, T=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_rwkv7_dplr_diag_32kib` (`s=0` parity vs `253` `n=3: 2.5876`) | `32 KiB` | `2.5797` | `2.6011` (`2.5969`) | `+0.0083` | `−0.0041` | `1.00× → 1.00×` | `0.6686` | `36.26 ms` |
| **`arm_two_tier_full_diag_24kib` (`n=3`, NEW)** | `24 KiB` | `2.6419 ± 0.0099` | `2.6644` (`2.6598`) | `+0.0060` | `−0.0044` | `1.01× → 1.00×` | `0.6461 / s:0.6972` | `48.82 ms` |
| `arm_fixed_orth_k16_diag_8kib` (`s=0` parity vs `254` `n=3: 2.6745`) | `8 KiB` | `2.6492` | `2.6761` (`2.6710`) | `+0.0061` | `−0.0034` | `0.97× → 1.01×` | `0.7031` | `17.03 ms` |
| `arm_two_tier_half_diag_24kib` (`s=0` parity vs `253` `n=3: 2.6737`) | `24 KiB` | `2.6649` | `2.6934` (`2.6979`) | `+0.0070` | `−0.0124` | `1.43× → 1.72×` | `0.6306` | `48.84 ms` |
| `arm_undecayed_orth_k16_sink_8kib` (`s=0` parity vs `252` `n=3: 2.9193`) | `8 KiB` | `2.8807` | `2.9190` (`2.9411`) | `−0.0012` | `−0.0146` | `1.55× → 2.00×` | `—` | `13.97 ms` |
| `arm_undecayed_delta_32kib` (`n=3`, norms) | `32 KiB` | `3.0359 ± 0.0413` | `3.1974` (`3.4346`) | `−0.0015` | `−0.1414` | `2.53× → 3.34×` | `—` | `28.15 ms` |

**Key `258` findings:**
- **Missing cell resolved (`two_tier_full_diag_24kib`, `n=3`):** Putting `diag(w_t)` on the 2 slot heads (`w_slot = 0.6972`, half-life `1.92 B`; `w_mat = 0.6461`, half-life `1.59 B`) lowers `overall_bpb` by **`−0.0318`** vs. Preprint #18's `n=3` half-decayed `24 KiB` mean (`2.6737`, `253`) and **`−0.0326`** vs. Preprint #18's `n=3` `8 KiB diag(w)` mean (`2.6745`, `254`), closing **`37.5%`** of the `n=3` `8 KiB → 32 KiB` gap (`(2.6745 − 2.6419) / (2.6745 − 2.5876)`; `+0.0543` from `RWKV-7 32 KiB` `2.5876`, `253`). *(Descriptive mixed-`n` comparison against `Exp 258`'s single-seed `s=0` parity rows `half=2.6649`, `orth8=2.6492`, `rwkv7=2.5797`: `−0.0230`, `−0.0073`, `10.5%`.)* Split norms explain why `253` grew `1.41×`: in `two_tier_half_diag_24kib` `s=0`, the **undecayed slot tier** reached `1.79×` on `4,096 / 384 B` (`20.69 → 37.14 → 48.38`, i.e., `2.34×` on `8,192 / 384 B`; total `8,192 / 384 B = 1.72×`) while the decayed matrix tier stayed flat (`1.01×` on `4,096 / 384 B`); in `full_diag` (`n=3`), **both tiers stay flat (`slot 1.01×` & `mat 1.00×` on `4,096 / 384 B`; total `8,192 / 384 B = 1.00×`)**, and `dist2048` drift shrinks from `−0.0127` (`253` `n=3`; `258 s=0`: `−0.0124`) to **`−0.0044`**.
- **Unlogged `252B` norm curve closed:** `undecayed_delta_32kib` (`n=3`) explodes monotonically across the `21.3×` (`8,192 / 384 B`) horizon (`35.47 → 89.77 [2.53×] → 118.73 [3.34×]` mean of per-seed ratios; dividing aggregate norms `118.73 / 35.47` gives `3.35×`; `ext_late = 3.4346`), while `undecayed_orth_8kib` (`s=0`) reaches `2.00×` (`16.51 → 25.61 → 32.98`). Every fully decayed arm stays within **`0.97×–1.01×`** at both `4,096 / 384 B` and `8,192 / 384 B`.
- **Isolated CUDA-Event throughput (`B=64, T=64, H=4`):** `8 KiB diag(w)` (`17.03 ms`, `240.5 KB/s`) runs **`2.13×` faster** than `32 KiB RWKV-7` (`36.26 ms`, `113.0 KB/s`) and **`2.87×` faster** than two-tier `24 KiB` (`48.82 ms`, Python dual-branch loop overhead). *(Self-caught bug excluded: `Exp 258`'s `repeat_8b_bpb` field had a denominator typo outputting invalid near-constant `1.4434` on 5 arms and `1.4435` on `RWKV-7 s=0`, approx. `1/ln(2)=1.4427` with integer-truncation effects; see `NR-19 #1`.)*

---

## 3. Experiment `260` — Scale Transfer: `L=8, D=512, H=8` (`~22.6M` Params, UTF-8, `NR-18 #4b`)

Same UTF-8 byte corpus, exact `bs=64, steps=300, n_chunks=6, chunk_len=64` (`7,372,800 B/seed`), FP16 autocast on Transformer blocks (`GradScaler`), explicit **FP32** recurrent memory, width-scaled `lr_peak = 8e-4` (`20`-step warmup), exact **`1× : 3× : 4×`** FP16 state-size ratios (`16 / 48 / 64 KiB`), `n=3` seeds per arm (`15` runs).

| Arm (`L=8, D=512, H=8`, UTF-8) | Params | State FP16 | `overall_bpb` (`mean ± σ`) | `ext8k` | `repeat_8b` | `clean_gain` | `dist2048` | `norm` (`4K/8K`) | Mean `w` (mat / slot) | Train Wall | CUDA Fwd (`H=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_rwkv7_dplr_diag` | `22.60M` | `64 KiB` | `2.4132 ± 0.0067` | `2.4339` | `2.5184` | `+0.0077` | `−0.0075` | `0.99×/1.00×` | `0.6458` | `251.0 s` | `30.31 ms` |
| `arm_two_tier_full_diag` | `22.61M` | `48 KiB` | `2.4314 ± 0.0080` | `2.4520` | `2.5275` | `+0.0085` | `−0.0073` | `1.01×/1.01×` | `0.6289 / s:0.6881` | `425.7 s` | `51.77 ms` |
| `arm_gated_deltanet` | `22.34M` | `64 KiB` | `2.4565 ± 0.0132` | `2.4797` | `2.5556` | `+0.0064` | `−0.0054` | `0.99×/1.00×` | `0.6423` | `248.9 s` | `33.92 ms` |
| `arm_fixed_orth_k16_diag` | `22.61M` | `16 KiB` | `2.4617 ± 0.0147` | `2.4832` | `2.5589` | `+0.0065` | `−0.0062` | `1.00×/0.99×` | `0.6655` | `202.4 s` | `15.09 ms` |
| `arm_nomem_local64` | `21.28M` | `0 KiB` | `2.5587 ± 0.0134` | `2.5780` | `2.6464` | `+0.0000` | `+0.0000` | `n/a*` | `—` | `88.5 s` | `—` |

- **RWKV-7 leads, full two-tier overtakes Gated DeltaNet, gap narrows by `44.2%`:** At `7.28×` the small `RWKV-7` parameter count (`22,599,176` vs. `3,102,468`; note `lr_peak` and `FP16` block autocast also changed with scale), `RWKV-7 64 KiB diag(w)` remains best (`2.4132`, `−0.1455` vs. `0`-mem; `1.00×` norm at `8,192 / 384 B`) and **`16 KiB QR-orth diag(w)` (`2.4617`, `−0.0970` vs. `0`-mem)** uses **one quarter of `RWKV-7`'s FP16-equivalent recurrent-state storage** at a `+0.0485` BPB penalty (recurrent updates execute in FP32; `*` = JSON stores sentinel `0.0` for undefined `0/0` zero-memory norm ratio), while **`two-tier 48 KiB full` (`2.4314`, `+0.0182` from `64 KiB`) overtakes `Gated DeltaNet 64 KiB` (`2.4565`) on the mean** (small-scale 3-seed ordering was `253` `GD = 2.6404` < `258` full two-tier `2.6419`). The `1×` vs. `4×` state BPB gap shrank from **`+0.0869` (`253/254` `n=3` at `L=4, D=256`: `2.6745 − 2.5876`) → `+0.0485` (`L=8, D=512`, `3/3` seeds paired: `[0.0366, 0.0563, 0.0527]`)** — **`44.2%` narrower** — while keeping `4.0×` less FP16 state, **`2.01×` isolated CUDA-Event speedup** (`3.43×` vs. `48 KiB`), and **`19.4%` lower `mean_train_wall_sec` (`1.24×`)**. Note also `16 KiB diag(w)` is close to `4×`-larger scalar `Gated DeltaNet 64 KiB` (`Δ = +0.0052`).

---

## 4. Experiments `259`, `261a`, `261b` — BPE Transfer (`gpt2 r50k_base`) & The Decay-Horizon Initialization Trap (`NR-18 #4a`)

Tokenizing the identical `WikiText-2-raw-v1` corpus with **`gpt2 r50k_base` BPE** (`vocab = 50,257`, tied `tok_emb`/`lm_head` = **`12,865,792` params = `81.2%` of `15,837,188` total** in `RWKV-7`, `train = 2,403,644 tok` at **`4.5562 B/tok`**, `test = 284,614 tok` at `4.5395 B/tok`, lossless round-trip asserted) evaluates BPE transfer with exact UTF-8 byte-normalized `BPB` (note: `bs=32, 220 steps, lr=1.5e-3`, FP16 blocks/FP32 memory).

### 4.1 Complete 8-Arm BPE Factorial at Preprint #18's `w_init = 0.95` (`Exp 259`, `220` steps, `n=3`, `~2.70M` tok/seed)

| Arm (`L=4, D=256, H=4`, `gpt2` BPE, `w_init=0.95`) | State FP16 | `overall_bpb` (`mean ± σ`) | `PPL` | `repeat_4tok` | `clean_gain` | `norm` (`2K/384 tok`) | Mean `w` | Train Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_fixed_orth_k16_diag_8kib` | `8 KiB` | `2.0443 ± 0.0125` | `621.63` | `2.0769` | `+0.0006` | `0.97×` | `0.9493` | `149.3 s` |
| `arm_fixed_orth_k16_scalar_8kib` | `8 KiB` | `2.0446 ± 0.0124` | `622.19` | `2.0803` | `+0.0004` | `0.96×` | `0.9485` | `143.8 s` |
| `arm_nomem_local64` | `0 KiB` | `2.0547 ± 0.0124` | `642.19` | `2.0936` | `+0.0000` | `n/a*` | `—` | `58.3 s` |
| `arm_undecayed_orth_k16_sink_8kib` | `8 KiB` | `2.0660 ± 0.0066` | `665.31` | `2.1054` | `+0.0005` | `1.42×` | `—` | `137.1 s` |
| `arm_undecayed_delta_32kib` | `32 KiB` | `2.0684 ± 0.0021` | `670.33` | `2.1113` | `+0.0021` | `1.32×` | `—` | `166.2 s` |
| `arm_two_tier_full_diag_24kib` | `24 KiB` | `2.0709 ± 0.0131` | `675.84` | `2.1114` | `+0.0007` | `0.96×` | `0.9498` | `309.3 s` |
| `arm_gated_deltanet_32kib` | `32 KiB` | `2.0749 ± 0.0104` | `684.36` | `2.1163` | `+0.0007` | `0.94×` | `0.9488` | `173.1 s` |
| `arm_rwkv7_dplr_diag_32kib` | `32 KiB` | `2.0770 ± 0.0058` | `688.72` | `2.1186` | `+0.0009` | `0.93×` | `0.9497` | `176.3 s` |

At face value, `Exp 259` **reversed** Preprint #18: **`8 KiB diag(w)` (`2.0443`) beat `0`-mem (`2.0547`, `Δ = −0.0104`, `3/3` seeds) AND `32 KiB RWKV-7` (`2.0770`, `Δ = −0.0327`, `3/3` seeds: `[-0.0295, -0.0224, -0.0463]`)**, while every matrix arm scored *worse* than `0`-mem (`+0.0137` to `+0.0223 bpb`).

### 4.2 Initialization-Sensitivity Diagnostics: `w_init` Sweep (`261a`, `220` steps, `n=3`) & `3×` Longer Training (`261b`, `660` steps, `n=2`)

In `Exp 259`, **`decay_w_mean` stayed near init (`0.9485–0.9498`; `decay_w_slot_mean = 0.9504`)**. Because each BPE token packs **`4.5562` bytes**, `w = 0.95` yields a constant-equivalent half-life of **`13.51` tok = `61.57 B`** — **`35.4×` longer** than Preprint #18's `n=3` byte-level `RWKV-7` half-life (`1.74 B` at `w=0.6710`; `258 s=0` `w=0.6686` gives `1.72 B`). Across all `76` diagnostic `bias_gnorm` checkpoints in `261a/261b`, **`ww_d.bias.grad` norms span `0.0000–0.0041` (peak `0.0041` at `261b arm_rwkv7_dplr_diag_32kib w_init=0.5 seed=1 step220_bias_gnorm`)** — consistent with limited decay adaptation under our training budget. *(No untied-embedding control or clipping ablation was run, so the separate contributions of `12.87M` tied embeddings and `clip_grad_norm_(1.0)` remain unisolated.)*

| Steps | Seeds | `w_init` (byte HL) | Arm (Run) | `overall_bpb` (`mean ± σ`) | `PPL` | `repeat_4tok` | `clean_gain` | Final `w_mean` | `norm` (`2K/384`) |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 220 (~1.1 ep) | `n=3` | n/a | `0-mem` (`259`) | `2.0547 ± 0.0124` | `642.19` | `2.0936` | `+0.0000` | `—` | `n/a*` |
| 220 (~1.1 ep) | `n=3` | 0.95 (61.57 B) | `8 KiB diag` (`259`) | `2.0443 ± 0.0125` | `621.63` | `2.0769` | `+0.0006` | `0.9493` | `0.97×` |
| 220 (~1.1 ep) | `n=3` | 0.95 (61.57 B) | `32 KiB RWKV-7` (`259`) | `2.0770 ± 0.0058` | `688.72` | `2.1186` | `+0.0009` | `0.9497` | `0.93×` |
| 220 (~1.1 ep) | `n=3` | 0.50 (4.56 B) | `8 KiB diag` (`261a`) | `2.0615 ± 0.0104` | `656.03` | `2.1045` | `+0.0002` | `0.4948` | `0.81×` |
| 220 (~1.1 ep) | `n=3` | 0.50 (4.56 B) | `32 KiB RWKV-7` (`261a`) | `2.0498 ± 0.0114` | `632.34` | `2.0871` | `+0.0001` | `0.4996` | `0.86×` |
| 220 (~1.1 ep) | `n=3` | 0.15 (1.66 B) | `8 KiB diag` (`261a`) | `2.0451 ± 0.0027` | `622.93` | `2.0848` | `+0.0000` | `0.1646` | `0.85×` |
| 220 (~1.1 ep) | `n=3` | 0.15 (1.66 B) | **`32 KiB RWKV-7` (`261a`)** | `2.0368 ± 0.0133` | `607.12` | `2.0727` | `+0.0001` | `0.1655` | `0.87×` |
| 660 (~3.4 ep) | `n=2` | n/a | `0-mem` (`261b`) | `1.7840 ± 0.0052` | `273.86` | `1.7725` | `+0.0000` | `—` | `n/a*` |
| 660 (~3.4 ep) | `n=2` | 0.95 (61.57 B) | `8 KiB diag` (`261b`) | `1.7721 ± 0.0059` | `263.86` | `1.7544` | `+0.0052` | `0.9391` | `0.94×` |
| 660 (~3.4 ep) | `n=2` | 0.95 (61.57 B) | `32 KiB RWKV-7` (`261b`) | `1.7805 ± 0.0081` | `270.96` | `1.7643` | `+0.0041` | `0.9380` | `0.95×` |
| 660 (~3.4 ep) | `n=2` | 0.50 (4.56 B) | `8 KiB diag` (`261b`) | `1.7856 ± 0.0050` | `275.28` | `1.7721` | `+0.0016` | `0.5217` | `0.87×` |
| 660 (~3.4 ep) | `n=2` | 0.50 (4.56 B) | **`32 KiB RWKV-7` (`261b`)** | `1.7695 ± 0.0023` | `261.70` | `1.7512` | `+0.0018` | `0.5288` | `0.87×` |

**Three key BPE observations:**
1. **`Exp 259`'s reversal depends strongly on `w_init`:** Setting `w_init` to the approximately byte-horizon-matched decay **`0.15` (`0.37` tok = `1.66 B` vs. `1.74 B`)** at the exact same `220` steps (`261a`, `n=3`) lowers `32 KiB RWKV-7` by **`−0.0402 bpb`** (`2.0770 → 2.0368`), **flipping `32 KiB RWKV-7` back to #1 on the 3-seed mean** (`8 KiB − 32 KiB = +0.0083`, `2/3` seeds paired: `[0.0069, 0.0213, -0.0032]`).
2. **At `3×` longer training (`660` steps, `261b`, `n=2`), intermediate `w_init=0.50` (`4.56 B`) leads overall:** `0`-mem drops `2.0547 → 1.7840` (`ppl 642 → 274`); **`32 KiB RWKV-7 @ w_init=0.50` (`4.56 B` — intermediate between `1.66 B` and `61.57 B`)** reaches the best overall mean (**`1.7695 ± 0.0023`**, `−0.0145` vs. `0`-mem, `−0.0161` vs. `8 KiB @ 0.50`, `−0.0026` vs. `8 KiB @ 0.95`), while `w` diversifies slightly (`p10–p90 = [0.393, 0.670]`).
3. **Initialization sensitivity differs across architectures:** Under slow `w_init=0.95`, `32 KiB RWKV-7` underperforms the tested alternative initialization(s) at both budgets (`2.0770` vs. `2.0368` at `220` steps; `1.7805` vs. `1.7695` at `660` steps), whereas `8 KiB diag(w)` shifts little across the `220`-step endpoints (`2.0443` at `0.95` vs. `2.0451` at `0.15`, with a non-monotonic BPB peak at `w_init=0.50` [`2.0615`] in the three-point `220`-step sweep) and beats `32 KiB @ 0.95` by `−0.0327` (`3/3` seeds) at `220` steps and by `−0.0084` **on the `n=2` mean** at `660` steps (`1/2` seeds paired: `[-0.0183, 0.0015]`, seed 1 slightly favors `32 KiB`: `1.7748` vs. `1.7763`; `clean_gain +0.0052` vs. `+0.0041`; at `660` steps only two initializations `{0.95, 0.50}` were tested, with `8 KiB @ 0.50 = 1.7856`).

---

## 5. Consolidated Negative Results & Limitations (`NR-19 #1..#5`)

- **`NR-19 #1` (Self-Caught `Exp 258` `repeat_8b_bpb` Denominator Bug):** In `Exp 258` only, `r_n += int(lt[rmc].sum().item())` replaced `numel()`, outputting invalid near-constant **`1.4434` on 5 arms and `1.4435` on `RWKV-7 s=0`** (approx. `1/ln(2) = 1.4427` with integer-truncation effects). That field is **explicitly excluded** from all tables/claims here; `259`, `260`, `261a`, and `261b` exhibit plausible values (`repeat_8b_bpb = 2.5184–2.6464` in `260`, `repeat_4tok_bpb = 1.7512–2.1186` in `259/261`; source-level runner checks and dataset assertions are author-attested, with all runner scripts published alongside SHA-256 digests in Section 6).
- **`NR-19 #2` (Premature BPE Ranking Reversal Refuted by Diagnostics):** Reporting `Exp 259` alone would have falsely claimed `8 KiB` slots beat `32 KiB RWKV-7` on BPE. `Exps 261a/261b` falsified that headline and documented small `ww_d.bias.grad` norms (`0.0000–0.0041`; peak `0.0041` at `261b arm_rwkv7_dplr_diag_32kib w_init=0.5 seed=1 step220_bias_gnorm`) alongside `w_init` horizon mismatch (`61.57 B` vs. `1.66 B`); exact attribution to embedding tying vs. clipping remains untested.
- **`NR-19 #3` (`261a` Mixed Control, `660`-Step Sample Size & Untested `w_init=0.15` at `660` Steps):** `Exp 261a` comprises **`13` runs**: four swept configurations × `n=3` seeds plus one seed-0 `0-mem` parity control (`2.0657`; the displayed `n=3` `0-mem` row comes from `Exp 259`). `Exp 261b` uses `n=2` seeds and tests `w_init ∈ {0.95, 0.50}` (not `0.15`); `259/260` use `n=3` seeds (descriptive reproducibility, not asymptotic power).
- **`NR-19 #4` (Scale Ceiling, Unisolated Setup Shifts & Unfused Loops):** Largest UTF-8 backbone tested is `L=8, D=512, H=8` (`~22.6M` params, `7.37 MB`/seed, `lr_peak=8e-4`, FP16 block autocast); BPE runs use `L=4, D=256, H=4` (`15.84M` params with tied embeddings, `bs=32`, `2.70M` tok/seed at `220` steps / `8.11M` tok/seed at `660` steps, `lr_peak=1.5e-3`). Multi-billion-parameter runs and fused Triton/Pallas/Mojo kernels (to remove Python dual-branch overhead in `two_tier_full_diag`) remain untested.
- **`NR-19 #5` (`2,048 B` Cross-Article Distractor Negative Across Fully Decayed UTF-8 Arms):** Across UTF-8 experiments `258` and `260`, every **fully decayed** arm shows positive `clean_gain` (`+0.0060` to `+0.0085 bpb`) yet negative `dist2048` (`−0.0034` to `−0.0075 bpb`; note half-decayed `258 s=0` is outside this band at `−0.0124`, `clean_gain = +0.0070`). These arms operate at approximately `1.49–1.97 B` constant-equivalent half-lives; a causal mechanism for the `2,048 B` distractor degradation is not isolated.

---

## 6. Verified 64-Hex `SHA-256` Provenance & Cost Disclosure

*All report, runner, and audit digests below are computed locally over exact LF disk files (`len == 64`, lowercase `[0-9a-f]`); dataset digests match across all 5 runs and Preprint #18.*

| Artifact | Full 64-Hex `SHA-256` |
| :--- | :--- |
| `Report 258 (arkon_full_decayed_24kib_and_norms_wikitext2_report.json)` | `653e5412f1be605f9217f71e3d4cd6cfcf4b2965f59e9534e67944e00d021f78` |
| `Report 259 (arkon_bpe_gpt2_slot_factorial_wikitext2_report.json)` | `a9b3a1bbcea6e8a99149720bf09d2bea929e3c5e13d3dda6538c9e9ec1b1797d` |
| `Report 260 (arkon_scale_l8_d512_h8_wikitext2_report.json)` | `4b3019a21d95455ad54895faa31d76d69511629ebb5f3a9b1ba4afe247d8b4ec` |
| `Report 261a (arkon_bpe_diag_init_sweep_wikitext2_report.json)` | `13184e9c34bab043b1ed019f7036f5f4ecec7ddfdaa410bc51736a2e9d8e5604` |
| `Report 261b (arkon_bpe_diag_long_660_wikitext2_report.json)` | `a52eb4093473aa660b113aa496b19c86b212e0014cfbf9ab0e7f978c506797bb` |
| `Ref Paper #18 Report 252 (arkon_unbiased_realtext_slot_report.json)` | `8e52d7271dcb0750a690ea0f432ae775b43c332a9f2bebd932aa72dd03e8979a` |
| `Ref Paper #18 Report 253 (arkon_decayed_rwkv7_control_wikitext2_report.json)` | `422256c1f19cb2510dd959537ef1c56bea3c20b41242c9d4e92e7ec03f4f3e3d` |
| `Ref Paper #18 Report 254 (arkon_decayed_orth_slots_wikitext2_report.json)` | `5d1e08009c680bab30393f0c0d5537dc99ac01e0d3c6c28207edf8013e3433e3` |
| `Runner 258 (258_test_full_decayed_24kib_and_norms_t4.py)` | `ba86ed1d8b534204c1fa99c445890039549e304215452379d805e7ac3e2c549e` |
| `Runner 259 (259_test_bpe_tokenization_transfer_t4.py)` | `dce441eefd63397a39916362cfa7fb886adf03af90c1bfbd7139c42a775477c5` |
| `Runner 260 (260_test_scale_l8_d512_h8_wikitext2_t4.py)` | `00850946786902c98a45ee6f06d45dff393d9c86469061ccf58a23142a27d033` |
| `Runner 261 (261_diag_bpe_decay_horizon_t4.py)` | `22c9ab7639535429a64a6ee4b31d55d8fd91572018b833e8823582a8430d71ce` |
| `Exact Audit (arkon_v1_0_23_paper19_exact_audit.json)` | `406876598d51bfef9084822c3b58d0a1176dd4fdcf7428a6bbf43cb35e38349c` |
| `Dataset wikitext-2-raw-v1 train (10,951,562 B)` | `c58d555a94ada0882d1e8c0b3dc7ba68e1c269da5ad9e7a057300245d130c4e8` |
| `Dataset wikitext-2-raw-v1 test (1,292,013 B)` | `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc` |

**Cost & Operational Disclosure (author-reported, not independently attested by raw JSON):** `$350` all-time subscription expenditure (`100%` spent on `AI Pro` / `AI Ultra` subscriptions; `AI Ultra` purchased `2026-12-13`; unverified author-reported Google subscription revocation `2026-12-18` slowed subsequent releases). `$0` rented dedicated servers, `$0` paid hosting or ads, `$0` external investment. All 5 Colab `Tesla T4` VMs used for `258–261b` were reported deleted cleanly (`0` orphan `T4` VMs; `0 B` weights/datasets stored on local disk). *(Post-R4 freeze polish `M16–M20` applied after 9-model Consilium R4 `Freeze Ready`, `9.59 / 10`.)*
