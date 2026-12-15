#!/usr/bin/env python3
"""
Reproducible Q14.18 fixed-point vs FP64 reference benchmark & Dual Woodbury vs Primal/SGD solver test.
Run in GitHub Actions on BOTH `x86_64` and `ARM64` with `--assert-golden <sha256>` to verify cross-ISA bit identity.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
import numpy as np

SCALE = 1 << 18
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

def to_q14(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * SCALE), I32_MIN, I32_MAX).astype(np.int64)

def sat32(x: np.ndarray) -> tuple[np.ndarray, int]:
    over = int(np.sum((x < I32_MIN) | (x > I32_MAX)))
    return np.clip(x, I32_MIN, I32_MAX).astype(np.int64), over

def run_q14_vs_fp64(max_steps: int = 4096) -> dict:
    D = 64
    rng = np.random.default_rng(42)
    S_fp = np.zeros((D, D), dtype=np.float64)
    S_q = np.zeros((D, D), dtype=np.int64)
    w_base = np.linspace(0.60, 0.99, D, dtype=np.float64)
    wq = to_q14(w_base)
    sat_total = 0
    for _ in range(max_steps):
        # Integer-generated inputs ensure deterministic cross-ISA inputs independent of libm float RNG
        k_int = rng.integers(-48000, 48001, size=D, dtype=np.int64)
        v_int = rng.integers(-48000, 48001, size=D, dtype=np.int64)
        kk_int = (k_int * 91750) >> 18
        k_fp = k_int.astype(np.float64) / SCALE
        v_fp = v_int.astype(np.float64) / SCALE
        kk_fp = kk_int.astype(np.float64) / SCALE

        sa_fp = S_fp @ kk_fp
        S_fp = S_fp * w_base[None, :] - sa_fp[:, None] * kk_fp[None, :] + v_fp[:, None] * k_fp[None, :]

        sa_q, o1 = sat32((S_q @ kk_int + (1 << 17)) >> 18)
        t_dec = (S_q * wq[None, :] + (1 << 17)) >> 18
        t_rem = (sa_q[:, None] * kk_int[None, :] + (1 << 17)) >> 18
        t_add = (v_int[:, None] * k_int[None, :] + (1 << 17)) >> 18
        S_q, o2 = sat32(t_dec - t_rem + t_add)
        sat_total += (o1 + o2)

    S_qf = S_q.astype(np.float64) / SCALE
    rmse = float(np.sqrt(np.mean((S_fp - S_qf) ** 2)))
    sha = hashlib.sha256(S_q.astype("<i4").tobytes()).hexdigest()
    return {"steps": max_steps, "rmse_vs_fp64": round(rmse, 8), "saturation_events": sat_total, "q14_sha256_le": sha}

def run_woodbury_bench() -> dict:
    rng = np.random.default_rng(123)
    N_tr, N_te, d_feat, K_cls, lam = 512, 256, 4096, 32, 16.0
    W_true = rng.normal(0.0, 1.0 / math.sqrt(d_feat), size=(d_feat, K_cls))
    X_tr = rng.normal(0.0, 1.0, size=(N_tr, d_feat))
    X_te = rng.normal(0.0, 1.0, size=(N_te, d_feat))
    y_tr = np.argmax(X_tr @ W_true, axis=1)
    y_te = np.argmax(X_te @ W_true, axis=1)
    Y_tr = np.eye(K_cls)[y_tr]

    t0 = time.perf_counter()
    W_wood = X_tr.T @ np.linalg.solve(X_tr @ X_tr.T + lam * np.eye(N_tr), Y_tr)
    wood_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    W_prim = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(d_feat), X_tr.T @ Y_tr)
    prim_ms = (time.perf_counter() - t0) * 1000.0

    acc = float(np.mean(np.argmax(X_te @ W_wood, axis=1) == y_te)) * 100.0
    return {
        "dual_woodbury_ms": round(wood_ms, 2),
        "primal_ridge_ms": round(prim_ms, 2),
        "max_abs_diff": float(np.max(np.abs(W_wood - W_prim))),
        "heldout_acc_pct": round(acc, 2),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4096)
    ap.add_argument("--assert-golden", type=str, default="")
    args = ap.parse_args()
    q = run_q14_vs_fp64(args.steps)
    w = run_woodbury_bench()
    if args.assert_golden:
        assert q["q14_sha256_le"] == args.assert_golden, f"Cross-ISA SHA mismatch: {q['q14_sha256_le']} != {args.assert_golden}"
    assert w["max_abs_diff"] < 1e-9
    print(json.dumps({"q14_18": q, "woodbury": w}, indent=2))
