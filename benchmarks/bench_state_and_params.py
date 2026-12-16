#!/usr/bin/env python3
"""Reproducible 3-way state byte accounting (`F7`) & Stage-C2 adapter parameter census (`benchmarks/bench_state_and_params.py`)."""
from __future__ import annotations
import argparse, hashlib, json, pathlib
import numpy as np

def compute_rwkv7_7b2_state_accounting() -> dict:
    L, H, D, d = 32, 64, 64, 4096
    wkv = L * H * D * D
    shift = L * 2 * d
    tot = wkv + shift
    arkond_c11_bytes = wkv * 4 + shift * 8  # int32 state_q18 (32 MiB) + int64 prev_ln{1,2}_q16 (2 MiB)
    return {
        "layers": L, "heads": H, "head_dim": D, "hidden_dim": d,
        "wkv_matrix_elements": wkv,
        "token_shift_elements": shift,
        "total_elements": tot,
        "fp16_bytes": tot * 2,
        "fp16_mib": round(tot * 2 / (1024 ** 2), 2),
        "llama_cpp_fp32_bytes": tot * 4,
        "llama_cpp_fp32_mib": round(tot * 4 / (1024 ** 2), 2),
        "q14_18_int32_logical_bytes": tot * 4,
        "q14_18_int32_mib": round(tot * 4 / (1024 ** 2), 2),
        "arkond_c11_runtime_bytes": arkond_c11_bytes,
        "arkond_c11_runtime_mib": round(arkond_c11_bytes / (1024 ** 2), 2),
    }

def inspect_npz_params(npz_path: pathlib.Path) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    total = 0
    tensors = {}
    for k in sorted(z.files):
        a = z[k]
        tensors[k] = {"shape": list(a.shape), "dtype": str(a.dtype), "count": int(a.size)}
        if a.ndim > 0 and not str(a.dtype).startswith("<U"):
            total += int(a.size)
    return {
        "file": npz_path.name,
        "bytes": npz_path.stat().st_size,
        "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "total_adapter_and_router_params": total,
        "tensors": tensors,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, default="", help="Optional path to rwkv7_7b2_c2_top2_5x_r32_adapters.npz")
    args = ap.parse_args()
    out = {"state_accounting": compute_rwkv7_7b2_state_accounting()}
    assert out["state_accounting"]["fp16_mib"] == 16.50
    assert out["state_accounting"]["llama_cpp_fp32_mib"] == 33.00
    assert out["state_accounting"]["arkond_c11_runtime_mib"] == 34.00
    if args.npz and pathlib.Path(args.npz).is_file():
        out["adapter_census"] = inspect_npz_params(pathlib.Path(args.npz))
    print(json.dumps(out, indent=2))
