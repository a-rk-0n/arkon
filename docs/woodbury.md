# Closed-Form Dual Woodbury Readout Adapters (`docs/woodbury.md`)

## 1. Objective & Dual Ridge Identity
Given frozen backbone hidden representations $X \in \mathbb{R}^{N \times d}$ ($d = 4096$) and target residual/logit shifts $Y \in \mathbb{R}^{N \times K}$, regularized ridge regression minimizes:
$$\min_{W \in \mathbb{R}^{d \times K}} \|X W - Y\|_F^2 + \lambda \|W\|_F^2$$

When sample count $N < d$ (e.g., $N = 512$, $d = 4096$), the Sherman–Morrison–Woodbury dual identity replaces the $d \times d$ primal system $(X^\top X + \lambda I_d)^{-1} X^\top Y$ with an $N \times N$ Gram solve:
$$W^* = X^\top (X X^\top + \lambda I_N)^{-1} Y$$

## 2. Explicit Scope Boundary vs. Gradient `LoRA`
- **What `.arkplug` does:** Solves the exact convex linear/low-rank readout ridge objective on frozen representations in milliseconds without iterative gradient steps.
- **What `.arkplug` does NOT do:** It optimizes squared error on frozen features rather than end-to-end autoregressive cross-entropy across all 32 nonlinear recurrent layers. Solver wall-clock (`benchmarks/bench_q14_numerics_and_woodbury.py`) measures the linear-algebra solve after features $X$ have been extracted by a forward pass of the `7.2B` backbone.
