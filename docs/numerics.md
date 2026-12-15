# Fixed-Point `Q14.18` Arithmetic Specification (`docs/numerics.md`)

This document specifies the exact integer fixed-point contract implemented in `arkond/src/hal_q14_18.c` and tested against `FP64` in `benchmarks/bench_q14_numerics_and_woodbury.py`.

## 1. Representation & Accumulator Rules
- **Storage Type:** Signed 32-bit two's-complement integer (`int32_t`), scale $2^{18} = 262{,}144$.
- **Representable Range & Resolution:** $[-8192.0,\ +8192.0 - 2^{-18}]$, $\\mathrm{LSB} = 2^{-18} \\approx 3.814697 \\times 10^{-6}$.
- **Multiplication & Dot-Product Widening:** Every product of two `Q14.18` operands is widened to signed 64-bit (`int64_t`) before shifting:
  $$\\mathrm{mul}_{Q14.18}(a, b) = \\mathrm{sat}_{32}\\!\\left(((\\text{int64})a \\cdot (\\text{int64})b + 2^{17}) \\gg 18\\right)$$
  Vector dot products accumulate in `int64_t` (head dimension $D = 64$ up to $d = 4096$ cannot overflow `int64_t` since $4096 \\cdot 2^{62} \\ll 2^{63}-1$ when inputs stay within `int32_t` bounds, and intermediate head reductions $D = 64$ have $> 26$ bits of headroom).
- **Overflow Policy:** Explicit saturating clamp (`sat32`) to $[-2^{31},\\ 2^{31}-1]$ — zero C11 signed-overflow undefined behavior.

## 2. Known Numerical Trade-Offs & Dynamic Range Limits
1. **Near-Unit Decay Quantization:** For slow-memory channels where $w = \\exp(-\\exp(\\cdot)) \\in (1 - 2^{-19}, 1)$, rounding to `Q14.18` snaps $w$ to $1.0$ (`262,144`), eliminating exponential decay on those ultra-slow channels unless block re-normalization or `Q2.30` decay representation is used. `benchmarks/bench_q14_numerics_and_woodbury.py` measures both normal decay ($w \\in [0.60, 0.99]$) and near-unit decay ($w \\in [0.999, 0.99999]$) over $T = 65{,}536$ steps against `FP64`.
2. **Scope of Bit-Exactness:** Bit-exact `SHA-256` reproducibility applies **strictly** to the `arkond` integer `Q14.18` CPU engine (`Linux x86_64` and `Linux ARM64` verified in `.github/workflows/ci.yml`). It does **not** apply to `Ollama / llama.cpp` (`Q4_K_M` floating-point) or `JAX Pallas TPU` (`BF16`).
