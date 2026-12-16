# Closed-Form Dual Woodbury Readout Adapters (`docs/woodbury.md`)

## 1. Objective & Dual Ridge Identity
Given frozen backbone hidden representations $X \in \mathbb{R}^{N \times d}$ ($d = 4096$) and target residual/logit shifts $Y \in \mathbb{R}^{N \times K}$, regularized ridge regression on a frozen input projection minimizes:
$$\min_{W \in \mathbb{R}^{d \times K}} \|X W - Y\|_F^2 + \lambda \|W\|_F^2$$

When sample count $N < d$ (e.g., $N = 512$, $d = 4096$), the Sherman–Morrison–Woodbury dual identity replaces the $d \times d$ primal system $(X^\top X + \lambda I_d)^{-1} X^\top Y$ with an $N \times N$ Gram solve:
$$W^* = X^\top (X X^\top + \lambda I_N)^{-1} Y$$

## 2. Prior Literature & Explicit Scope Boundary vs. Gradient `LoRA`
- **Related Prior Work:** Closed-form / recursive least-squares (RLS) adaptation on frozen neural features builds upon classical ridge / RLS theory and recent LLM adapter work including **CLoQ** (closed-form low-rank quantization/initialization), **LQER** (ICML 2024 quantization-error low-rank compensation), **Any-SSR** (ICCV 2025 analytical RLS routing), and **SHIFT-LLM** (closed-form residual adapters). Arkon packages this solver with a 64-byte-aligned `ARKHAL01 mmap` `.arkplug` file container (`FNV-1a` payload verification).
- **What `.arkplug` does vs. does NOT do:** It solves the convex linear/readout squared-error objective on frozen features in milliseconds without iterative backprop, whereas end-to-end nonlinear multi-layer fine-tuning under cross-entropy requires gradient updates (such as our `MiSS r=64` / `C2` adapters or native from-scratch `Arkon-Zero` pretraining).
