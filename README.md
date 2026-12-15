# Arkon (`a-rk-on` · mirror `a-rk-0n`)

**Deterministic Fixed-Memory Recurrent Engine (`Q14.18`, constant `16.50 MiB` state, `0 B` KV-cache) with Closed-Form Woodbury Skill Modules.**

> **`Science(Honesty) = Result` / `Наука(Честность) = Результат`** — zero hype, negative results published upfront, bit-exact verification.

- **Official Site:** https://a-rk-on.github.io *(independent cloud mirror: https://a-rk-on.gitlab.io · `0·n` mirror: https://a-rk-0n.github.io)*
- **Source Repositories:** https://github.com/a-rk-on/arkon · https://gitlab.com/a-rk-on/arkon · https://github.com/a-rk-0n/arkon
- **Weights & Binary Organs:** https://huggingface.co/a-rk-on/arkon *(mirror: https://huggingface.co/a-rk-0n/arkon)*
- **One-Command Local Model (`GGUF`):** `ollama run a-rk-on/arkon`
- **Standalone Native Daemon (`Rust + C11 Q14.18`, `0` external crates):** `cargo install arkond`
- **Python Engine (`import arkon`):** `pip install arkond` · `pip install a-rk-on-engine` · `pip install pyarkon`
- **License:** `Apache-2.0` · **Author ORCID:** https://orcid.org/0009-0004-8539-6661

---

## 1. What `Arkon` Is — and What It Is NOT (Honest Statistical Passport)

`Arkon` is a **deterministic fixed-memory statistical recurrent engine and model lineup** built on `100%` recurrent `WKV-7` DPLR matrix state dynamics (`O(1)` memory complexity in sequence length $n$, i.e. **`0·n` bytes of context-dependent memory growth** and **`0 B` KV-cache**).

- **Not "AI", Not "AGI", Not an "OS":** Every model in the `Arkon` family carries an immutable factual passport in its `chat_template` and `Modelfile`: it mathematically computes next-token probability distributions via fixed-size matrix state equations, possesses no mind, agency, or consciousness, and makes zero "Artificial Intelligence / AGI" claims. Nor is `arkond` an operating system — it is a standalone user-space `Rust + Portable C11` fixed-point runtime daemon.
- **Verify in 3 Seconds (`0 / 16,777,216` differing bits across `x86_64`, `ARM64`, `CUDA`, and `TPU`):**
  ```bash
  cargo install arkond
  arkond --self-test
  ```
  Executes `< 0.1 ms` deterministic integer `Q14.18` (`0` floating-point instructions in the recurrent core) `NIST SHA-256` verification, `929` bijective UTF-8 case-fold pairs (`Alphabet-ROSA 256`), and `64B`-aligned `ARKHAL01 mmap` slot checks.

---

## 2. Physical Architecture Comparison: `Arkon` vs. Transformers & Hybrids

| Engineering Axis | Standard Transformer (`7B–8B`, Softmax GQA) | `SSM + Attention` Hybrid (`7B–9B`, Mamba-2 + GQA) | **`Arkon` (`100% RNN WKV-7 + Q14.18`)** |
| :--- | :--- | :--- | :--- |
| **Memory Growth with Context Length `n`** | Linear `O(n)` (`O(n²)` prefill compute) | Linear `O(n)` on every retained `Attention` layer | **Strict Constant `O(1)` (`0·n` B/token)** |
| **State / KV Footprint at `4K → 64K → 1M` Tokens (`BF16`)** | `~256 MiB → ~4 GiB → ~64 GiB` | `~64 MiB → ~1 GiB → ~16 GiB` | **`16.50 MiB → 16.50 MiB → 16.50 MiB` (`0 B` KV)** |
| **Per-Token Decode Latency Scaling at Context `n`** | Linear `O(n)` (`tok/s` degrades as KV grows) | Linear `O(n)` on every retained `Attention` layer | **Strict `O(1)` (token `#100` = token `#1,000,000+`, `35–36 tok/s` for `7.2B Q4_K_M` on `Tesla T4`)** |
| **Cross-ISA Bit-Exact `SHA-256` (`x86_64 · ARM64 · GPU · TPU`)** | No (`FP16/BF16` non-associative `Softmax` drift) | No (`FP16/BF16` drift across `Attention` & `SSM`) | **`0 / 16,777,216` differing bits (integer `Q14.18` core in `arkond`)** |
| **Exact Long-Range Literal & Identifier Recall** | Full KV-cache scan on every generated token | Relies on remaining `Attention` KV-cache layers | **`Alphabet-ROSA 256` (`15–38 µs`, `KL = 0.0`) + `16,384`-bit `HDC/VSA` (`1.6 µs`) + `ARKENGTB` (`0 B` VRAM)** |
| **Adding a `24 MiB` Domain Skill & Hot-Swap** | Gradient `LoRA` training (`AdamW + backprop` on GPU) | Gradient `LoRA` training (`AdamW + backprop` on GPU) | **Closed-form Woodbury `.arkplug` (`0` `backprop`: `338 ms` 1-core CPU / `2.08 s` TPU, `~1 µs` `mmap` swap)** |
| **State Forking & Transactional Rollback (`SAVEPOINT`)** | Multi-GiB KV-cache duplication per branch | Multi-hundred-MiB hybrid buffer copy | **`16.50 MiB` `.arkdb` clone/rollback in `154 µs` (`L_inf = 0.0`) + Sherman-Morrison un-read (`8.88 ms`)** |
| **Hardware-Reflex Safety Stop (`STOP`)** | Post-hoc text filter gated by cortical pass | Post-hoc text filter gated by cortical pass | **Parallel `11.16 KiB` Subcortical `ROM` (`ARKROM01`, `0-LSB`, `1` tick = `36–107 µs` even under cortex freeze)** |
| **Runtime Footprint & Dependencies** | Multi-GB Python / CUDA / C++ inference stack | Dual kernel stack (`Attention` + custom `SSM` CUDA/Triton ops) | **Single `~650 KiB` `Rust + C11` ELF (`arkond`, `0` external crates) + standard `GGUF` (`Ollama`) & `JAX Pallas TPU`** |
| **Honest Physical Trade-Off** | Stores arbitrary noise until VRAM exhaustion (`OOM`) | Memory still grows linearly `O(n)` and hits `OOM` on unbounded streams | **Finite Shannon capacity of a `16.50 MiB` matrix for random noise — resolved via `0 B` VRAM discrete organs (`ROSA 256 + VSA + ARKENGTB`)** |

---

## 3. Falsified & Rejected Hypotheses (Published Upfront)

Following `Science(Honesty) = Result`, every architectural hypothesis that failed pre-registered statistical gates during development is published upfront and **excluded** from the production export (`arkon.__all__`):

| Falsified / Bounded Hypothesis | Empirical Finding & Failure Mode | Statistical Verdict | Production Action |
| :--- | :--- | :--- | :--- |
| **1. Orthogonal Procrustes Alignment across Middle Layers (`L13..L24`)** | Degraded ground-truth token accuracy (`86.86% -> 86.38%`) due to cross-layer phase shear. | Rejected (`Δ = -0.48 pp`) | Excluded; replaced by identity-anchored low-rank output socket (`+21.99 pp` cold transfer). |
| **2. Shallow `L6` Skill Radar** | High false-routing rate on zero-lexical-overlap paraphrases (`33.33%` before semantic layers form). | Rejected | Excluded; replaced by Deep MRI Radar (`L20+L24+L28+ln_out + ABTT k=3`, `100.0%` on `60/60`, `0.35 ms`). |
| **3. Layer-0 Lexical Async Prefetcher (before `L24`)** | Achieved only `14.58%` routing agreement on zero-13-gram paraphrases (`6.88%–10.81% < 90%` latency-hiding gate). | Rejected | Excluded from `__all__`; only `0 B VRAM` Woodbury-gated `mmap` table (`ARKENGTB`, `68:0` wins, `McNemar p = 0.0`, `0/48` regressions) adopted. |
| **4. Zero-Training `1.58-bit {-1,0,+1}` PTQ Backbone** | Post-training ternary quantization without QAT collapsed multi-step recurrent coherence across 32 layers. | Rejected without QAT | Excluded from `v1.0.0`; production uses `Q4_K_M` / `W8A16` + 25-second Woodbury `INT4` error compensator (`-82.1% KL`). |
| **5. Zero-Training `C1` Hard Top-4 MoEfication of Dense `7.2B`** | Spectral clustering captured `94.59%` per-layer `ReLU²` energy (`4.87x` over random), but the missing `5.41%` compounds across 32 layers (`0.9459^32 ≈ 0.168`), collapsing open code synthesis (`0/48`). | Rejected without fine-tuning | Excluded from release binaries; production uses `C0` Exact Zero-Router Skip (`+16.0% tok/s`, `48/48` zero-harm) and `C2` 5-Domain Upcycling (`3.00x` vs Dense-LoRA, `McNemar p = 0.0309`). |
| **6. 3D Chromatin `TAD` Torus Chords on Frozen Backbone** | Non-local skip chords injected into a frozen pre-trained trunk perturb residual norm calibration without co-training. | Rejected on frozen trunk | Excluded from `__all__`. |
| **7. Linear Query Rotation `r_t -> k_E` for Forced Entity Sight** | Single linear rotation cannot isolate multi-token entity bindings inside a saturated `64x64` head without interference. | Rejected | Excluded; exact fact pinning handled by `16,384`-bit `HDC/VSA` XOR hypervector crystal (`1.60 µs`). |
| **8. Manual Dendritic `BAC` Gain vs Native `WKV-7` `δ`-Rule** | Hand-crafted calcium multiplier underperformed native `WKV-7` data-dependent `DPLR` decay+removal. | Rejected | Excluded from `__all__`. |
| **9. Multi-Step Inverse Division (`MutL`) without `SAVEPOINT`** | Unbounded multi-step inverse state division amplifies numerical noise exponentially once eigenvalue modulus approaches `0`. | Bounded | Restricted strictly to single-chunk Sherman-Morrison un-reading (`8.88 ms`) backed by `154 µs` exact `SAVEPOINT` rollback (`L_inf = 0.0`). |
| **10. Hidden Kronecker Channel Lattice `π* ∈ S_4096` & Single-Thread `B=1` Self-Review** | Spectral channel permutation `π*` gave `+0.20 pp < 2.0 pp` gate (`2.08 MiB` irreducible Shannon residual entropy); single-thread `B=1` self-review solved `40/40` clean tasks but `0/80` dual-trap tasks due to shared prefix trajectory lock-in. | Boundaries Recorded (`McNemar`) | `π*` & `B=1` self-review excluded from `__all__`; production uses `192 KiB .arktt` (`162.7 µs`) for behavioral skills, `VSA + ARKENGTB` for exact literals, and parallel `B=8 State-Fork` (`6 Authors + 2 Prosecutors`). |

---

## 4. Verified Multilingual & Programming Capability Matrix (`Tesla T4`, `0` UTF-8 Replacement Errors)

Measured directly on `arkon2-7b2-Q4_K_M.gguf` (`audits/arkon2_multilingual_capability_matrix.json`, `audits/arkon2_honest_identity_12test_audit.json`):

- **Tier A — Clean Native Generation (`17 / 20` natural languages tested, `35.5–36.5 tok/s`, `fffd = 0`):**
  English (`en`), Russian (`ru`), Chinese (`zh`), German (`de`), French (`fr`), Spanish (`es`), Portuguese (`pt`), Italian (`it`), Polish (`pl`), Ukrainian (`uk`), Japanese (`ja`), Korean (`ko`), Arabic (`ar`), Turkish (`tr`), Hindi (`hi`), Vietnamese (`vi`), Hebrew (`he`).
- **Tier B — Valid Script, Imprecise Definition Nuance (`2 / 20`, reported honestly):**
  Belarusian (`be`), Persian (`fa`).
- **Tier C — Repetition Instability without Domain `.arkplug` (`1 / 20`, reported honestly):**
  Kazakh (`kk`).
- **Programming Languages (`6 / 6` exact idiomatic synthesis at `34.9–35.6 tok/s`):**
  `Python`, `Rust`, `C (C11)`, `TypeScript`, `Go`, `SQL`.

---

## 5. Release `v1.0.0` Artifacts & Cryptographic `SHA-256` Manifest

| Artifact | Role | Size | `SHA-256` |
| :--- | :--- | :---: | :--- |
| **`arkon2-7b2-Q4_K_M.gguf`** | General-purpose `Arkon-2 (7.2B)` `100%` RNN `Q4_K_M` weights (`Apache-2.0`, `.arkdb = 16.50 MiB`, `0 B` KV-cache) | `4.20 GiB` | `3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384` |
| **`arkon2_24b_a3b6_moe_c2_tpu_v5e8_pack.npz`** | `Arkon-2-24B-A3.6B` (`Stage C2`) 5-domain sparse upcycled branches + `4096`-dim neural `Top-2` router + `Causal Conv1D k=4` (`.arkdb = 17.25 MiB`) | `44.41 MiB` | `24dfb61aa373b99073a4b1afc89dd5317cd3fd08916b20ec89ae264e59bdd692` |
| **`arkond-linux-x86_64`** | Standalone stripped `Rust + Portable C11 Q14.18` native micro-daemon (`0` external crates, `--self-test < 0.1 ms`) | `633.4 KiB` | `abb01382a4ed2cd23087f116ff74a17ab3e3310090962c68061399a30196ea7a` |
| **`arkon2_runtime_pack_v1.tar.gz`** | Verified binary organs bundle: `subcortex_rom_v1.bin` (`11.16 KiB` `ARKROM01` `0-LSB`), `vsa16384_crystal_v1.npz`, `arkengtb_core_64k.bin` | `156.7 KiB` | `4f3b458b4f1037180dc5f2985ea133a6472850d13f0efcf626a13dcabaaac154` |

---

## 6. Quickstart

```bash
# 1. Run Arkon-2 (7.2B) locally via Ollama (0 B KV-cache, built-in factual passport)
ollama run a-rk-on/arkon

# 2. Install & verify standalone native Q14.18 daemon (0 external crates)
cargo install arkond
arkond --self-test

# 3. Install Python & TPU/GPU engine
pip install arkond          # aliases: pip install a-rk-on-engine | pip install pyarkon
python -c "import arkon; print(len(arkon.__all__))"
```
