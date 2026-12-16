# `python/arkon/` Engineering Module Map & Plain-Mathematics Glossary (`docs/module_map.md`)

During early R&D sprints, several experimental modules in `python/arkon/` (`60` modules, `286` exported symbols) were given biological or physical working filenames. As verified by external code auditors, **every module implements standard linear algebra, finite-field coding theory, suffix automata, or fixed-point signal processing — zero biological simulation or heuristic mysticism.**

## 1. Plain-Mathematics Translation of `Arkon-Zero` Architectural Components

| Project Name in Code / Reports | Standard Mathematical / Systems Engineering Definition |
| :--- | :--- |
| **`MRI-Pyramid` (`64×64 → 128×128 → 256×256`)** | **Multi-Scale Recurrent State Matrix Hierarchy:** Early layers allocate more heads of smaller state rank ($H_l = d / 64,\ S \in \mathbb{R}^{64 \times 64}$) for local syntax, while upper layers fuse heads into wider associative state matrices ($S \in \mathbb{R}^{128 \times 128}$ and $\mathbb{R}^{256 \times 256}$) at constant active FLOPs/token. |
| **`2D Torus SO(8)` Seam** | **Cayley Block-Orthogonal Cross-Head Mixing:** Parameterizes an exact orthogonal matrix $Q = (I_8 + A)^{-1}(I_8 - A) \in \mathrm{SO}(8)$ from skew-symmetric $A = \frac{1}{2}(G - G^\top)$ and mixes an 8-channel slice across 2D neighbor heads ($\sqrt{0.85}\,y + \sqrt{0.15}\,\bar{y}_{\mathrm{nb}} Q$). |
| **`Liquid Δt` Time-Constant Gate** | **Input-Gated Step-Size Modulation:** Scales per-channel log-decay by a learned bounded factor $\Delta t_t \in [0.25,\ 1.75]$ ($g_{\log} = -\lambda_t \cdot \Delta t_t$). |
| **`Origin Admission Gate (3:1)`** | **Split-Subspace Write Mask:** Partitions each head dimension into a 75% protected subspace (gated by $\sigma(g_{\mathrm{orig}})$ on untrusted tokens) and a 25% scratchpad subspace. |
| **`C2 Aux-Loss-Free Top-2 Sparse MoE`** | **Bias-Balanced Sparse Mixture-of-Experts:** 1 shared FFN + Top-2 of $E$ routed `ReLU²` experts using gradient-free sign-bias load balancing (DeepSeek-V3 style, zero auxiliary loss term). |
| **`State-Guided ROSA-256 Socket`** | **Online Suffix-Automaton Token Pointer Residual:** Causal hash/SAM exact n-gram lookback injecting a gated low-rank embedding residual ($\sigma(g_{\mathrm{rosa}}) U D e_{\mathrm{ptr}}$) on top layers. |

## 2. Coding-Theory & Systems Mapping of Legacy Filenames in `python/arkon/`

| File in `python/arkon/` | Underlying Mathematical / Algorithmic Implementation |
| :--- | :--- |
| `arkon_cross_device_determinism.py` | Reference `int64` / `Q14.18` fixed-point WKV-7 HAL + 50-digit `Decimal(ROUND_HALF_EVEN)` `Q24` LUT generator (bit-exact twin of `arkond/src/hal_q14_18.c`). |
| `rwkv7_rosa_trie.py` / `arkon_alphabet_rosa.py` / `arkon_multilingual_utf8_rosa.py` | Byte-level & UTF-8 Ukkonen online Suffix Automaton (`ROSA-256`, following BlinkDL's RWKV-8 ROSA) + `RWKVWorldTokenizer` trie. |
| `arkon_woodbury_crystallizer.py` / `arkon_kronecker_tt_arkplug.py` | Dual Sherman–Morrison–Woodbury ridge solver $W^* = X^\top(XX^\top + \lambda I_N)^{-1}Y$ and Kronecker / Tensor-Train low-rank `.arkplug` containers (`ARKHAL01` 64B `mmap`). |
| `wkv7_pallas_kernels.py` / `rwkv7_tpu_v5e8_runner.py` | JAX `Pallas` (`Mosaic TPU`) VMEM-fused WKV-7 kernels and `shard_map` Megatron tensor-parallel runner for Google Cloud `TPU v5e-1 / v5e-8`. |
| `rwkv7_state_fork.py` / `arkon_project_db.py` | Copy-on-write recurrent state snapshotting (`.arkdb` `SAVEPOINT` / rollback) and single-step Sherman–Morrison inverse rank-1 state un-reading. |
| `arkon_dna_double_helix_repair.py` | **Finite-Field Algebraic State Checksumming:** Polynomial syndrome sketches over prime field $\mathrm{GF}(2^{23} - 15)$, `CRC32` parity tiles, and rank-1 corruption localization/repair on `.arkdb` state matrices. |
| `arkon_dna_duon_frames.py` / `arkon_dna_epigenetic_arkseed.py` | Dual-stride byte/token framing and compact sparse bitmask serialization for deterministic initialization seeds. |
| `arkon_allostatic_5d_olive_smith.py` | Multi-objective PID / primal-dual controller regulating memory arena budget, latency, and router load thresholds. |
| `arkon2_head_geometry_pyramid.py` / `arkon2_gestation_morphogenesis.py` | Multi-scale head-dimension allocation (`64 → 128 → 256`) and rank-expansion tensor projection utilities. |
| `arkon_hdc_vsa_binding.py` | Hyperdimensional Computing / Vector Symbolic Architecture (`16,384`-bit bipolar SimHash & XOR/permutation associative key-value bundling). |
| `arkon_int4_adapter_compensator.py` | Post-quantization SVD / ridge low-rank quantization-error compensator (cf. `LQER`, ICML 2024). |
