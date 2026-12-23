#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7/arkon_woodbury_sv_calibrator.py`
=================================================
Additive **Singular-Value-Only (`SV-only`) Gradient Calibrator** for closed-form
`Woodbury` `.arkplug` adapters (`r = 64` -> `6.0 KiB` FP32 trainable scales across 24 layers).

Origin & Empirical Justification (`Science(Honesty) = Result`):
  - Inspired by the *parameterization* of `ESSA` (`arXiv:2507.04453`), NOT its black-box ES
    optimizer: live `RWKV7-World-1.5B` benchmarking (`scripts/258_essa_sv_woodbury_rwkv7_15b_t4.py`)
    demonstrated that:
      1. Closed-form layer-independent `Woodbury r=64` systematically over-corrects deep layers
         (`L12-L19` damped to `0.20-0.48` on `tern_nat_158b`; `L17` damped to `0.031` on `blk50`).
      2. On 1 GPU with a differentiable NLL objective, exact-gradient `Adam` over the SAME
         `1,536` singular-value scales (`6.0 KiB` FP32) significantly beat `Sep-CMA-ES`
         (`20.127` vs `21.039` PPL on `tern_nat_158b`; `70.900` vs `85.950` PPL on `blk50`).
  - **Zero-Overhead Deployment (`fold_sv_scales_into_ab_np` / `fold_sv_scales_into_arkplug`):**
    Because `Delta_W_l = U_l @ diag(s_l) @ (diag(Sigma_l) @ V_l)` is linear in `s_l`, once `s_l`
    is calibrated it folds directly back into `B_r_cal = diag(s_l) @ SigV_l` — **`+0` extra bytes**
    and **`+0` extra FLOPs** in the deployed `.arkplug`!
  - **`ARKWSV01` Sidecar Format:** Deterministic little-endian binary container (`28 B` header +
    CRC32 + `float32[n_layers, rank]`) for keeping base `.arkplug` frozen across calibration sets.
"""
from __future__ import annotations

import math
import struct
import time
import zlib
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

ARKWSV_MAGIC = b"ARKWSV01"
ARKWSV_VERSION = 1
# <8s (magic) H (ver) H (flags) I (n_layers) I (rank) I (crc32) I (reserved) -> 28 bytes
ARKWSV_HEADER_STRUCT = struct.Struct("<8sHHIIII")
ARKWSV_HEADER_BYTES = 28
assert ARKWSV_HEADER_STRUCT.size == ARKWSV_HEADER_BYTES


def svd_factor_ab_np(
    a_in_r: np.ndarray,
    b_r_out: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact economy QR + SVD factorization of low-rank Woodbury delta `Delta_W = A_r @ B_r`:
      - `a_in_r`:  `[d_in, r]`
      - `b_r_out`: `[r, d_out]`
    Returns `(u_r [d_in, r], sigv_r [r, d_out], singular_values [r], rel_fro_err)` in `float32`,
    satisfying `u_r @ sigv_r == a_in_r @ b_r_out` and `u_r.T @ u_r == I_r`.
    """
    a = np.asarray(a_in_r, dtype=np.float64)
    b = np.asarray(b_r_out, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for A @ B: {a.shape} and {b.shape}")
    qa, ra = np.linalg.qr(a, mode="reduced")
    qb, rb = np.linalg.qr(b.T, mode="reduced")
    core = ra @ rb.T
    um, sig, vht = np.linalg.svd(core, full_matrices=False)
    u_r = qa @ um
    v_r = vht @ qb.T
    sigv_r = sig[:, None] * v_r
    ref = a @ b
    denom = float(np.linalg.norm(ref))
    rel_err = float(np.linalg.norm((u_r @ sigv_r) - ref) / denom) if denom > 1e-12 else 0.0
    return (
        np.ascontiguousarray(u_r.astype(np.float32)),
        np.ascontiguousarray(sigv_r.astype(np.float32)),
        np.ascontiguousarray(sig.astype(np.float32)),
        rel_err,
    )


def fold_sv_scales_into_ab_np(
    u_r: np.ndarray,
    sigv_r: np.ndarray,
    sv_scales: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-overhead deployment fold: absorbs calibrated singular-value scales `s_r [r]` directly
    into `B_cal = diag(s_r) @ SigV_r` so inference incurs **`0` extra bytes and `0` extra FLOPs**.
    """
    u = np.asarray(u_r, dtype=np.float32)
    sv = np.asarray(sigv_r, dtype=np.float32)
    s = np.asarray(sv_scales, dtype=np.float32).reshape(-1)
    if sv.ndim != 2 or u.ndim != 2 or u.shape[1] != sv.shape[0] or s.shape[0] != sv.shape[0]:
        raise ValueError(f"Shape mismatch: U={u.shape}, SigV={sv.shape}, s={s.shape}")
    return np.ascontiguousarray(u), np.ascontiguousarray(s[:, None] * sv)


def fold_sv_scales_into_arkplug(
    arkplug: Any,
    sv_scales_by_key: Mapping[str, np.ndarray],
    *,
    factorized_by_key: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Any:
    """
    Applies calibrated `SV-only` scales to a `WoodburyModelArkplug` and folds them directly back
    into standard `(A_r, B_r)` entries (`+0` extra bytes in serialized `.npz`).
    """
    if __package__:
        from .arkon_ternary_158bit_woodbury import (
            WoodburyModelArkplug,
            WoodburyProjectionRestorer,
        )
    else:
        from arkon_ternary_158bit_woodbury import (
            WoodburyModelArkplug,
            WoodburyProjectionRestorer,
        )

    new_entries: Dict[str, WoodburyProjectionRestorer] = {}
    for key, rest in arkplug.entries.items():
        if key not in sv_scales_by_key:
            new_entries[key] = rest
            continue
        if factorized_by_key is not None and key in factorized_by_key:
            u_r, sigv_r = factorized_by_key[key]
        else:
            a_f, b_f = _decode_restorer_float_ab(rest)
            u_r, sigv_r, _, _ = svd_factor_ab_np(a_f, b_f)
        a_cal, b_cal = fold_sv_scales_into_ab_np(u_r, sigv_r, sv_scales_by_key[key])
        new_entries[key] = WoodburyProjectionRestorer.from_float_ab(
            a_cal, b_cal, store_int8=bool(rest.store_int8)
        )
    return WoodburyModelArkplug(
        entries=new_entries,
        calibration_tokens=int(arkplug.calibration_tokens),
        solver_wall_sec=float(arkplug.solver_wall_sec),
    )


def _decode_restorer_float_ab(rest: Any) -> Tuple[np.ndarray, np.ndarray]:
    if getattr(rest, "store_int8", False) and rest.a_scale is not None and rest.b_scale is not None:
        a = rest.a_q_or_f16.astype(np.float32) * np.asarray(rest.a_scale, dtype=np.float32)[None, :]
        b = rest.b_q_or_f16.astype(np.float32) * np.asarray(rest.b_scale, dtype=np.float32)[:, None]
        return a, b
    return rest.a_q_or_f16.astype(np.float32), rest.b_q_or_f16.astype(np.float32)


def pack_arkwsv01(sv_scales_lr: np.ndarray, *, flags: int = 0) -> bytes:
    """Packs `float32[n_layers, rank]` singular-value scales into deterministic `ARKWSV01` bytes."""
    arr = np.ascontiguousarray(np.asarray(sv_scales_lr, dtype="<f4"))
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D `[n_layers, rank]` array, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value in singular-value scales")
    payload = arr.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = ARKWSV_HEADER_STRUCT.pack(
        ARKWSV_MAGIC,
        ARKWSV_VERSION,
        int(flags) & 0xFFFF,
        int(arr.shape[0]),
        int(arr.shape[1]),
        crc,
        0,
    )
    return header + payload


def unpack_arkwsv01(blob: bytes) -> Tuple[np.ndarray, Dict[str, int]]:
    """Validates magic, version, byte length, and CRC32 before returning `float32[n_layers, rank]`."""
    if len(blob) < ARKWSV_HEADER_BYTES:
        raise ValueError(f"ARKWSV01 buffer too short: {len(blob)} < {ARKWSV_HEADER_BYTES}")
    magic, ver, flags, n_lay, rank, crc_exp, reserved = ARKWSV_HEADER_STRUCT.unpack_from(blob, 0)
    if magic != ARKWSV_MAGIC:
        raise ValueError(f"Invalid ARKWSV01 magic: {magic!r}")
    if ver != ARKWSV_VERSION:
        raise ValueError(f"Unsupported ARKWSV01 version: {ver}")
    if reserved != 0:
        raise ValueError(f"Unexpected non-zero ARKWSV01 reserved field: {reserved}")
    exp_len = ARKWSV_HEADER_BYTES + int(n_lay) * int(rank) * 4
    if len(blob) != exp_len:
        raise ValueError(f"ARKWSV01 length mismatch: got {len(blob)}, expected {exp_len}")
    payload = blob[ARKWSV_HEADER_BYTES:]
    crc_got = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_got != crc_exp:
        raise ValueError(f"ARKWSV01 CRC32 mismatch: got 0x{crc_got:08x}, expected 0x{crc_exp:08x}")
    arr = np.frombuffer(payload, dtype="<f4").reshape(int(n_lay), int(rank)).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite float32 in decoded ARKWSV01 payload")
    return arr.astype(np.float32), {"version": int(ver), "flags": int(flags), "n_layers": int(n_lay), "rank": int(rank)}


def sv_scale_stats(sv_scales: np.ndarray) -> Dict[str, float]:
    f = np.asarray(sv_scales, dtype=np.float64).reshape(-1)
    return {
        "mean": round(float(f.mean()), 4),
        "std": round(float(f.std()), 4),
        "min": round(float(f.min()), 4),
        "max": round(float(f.max()), 4),
        "frac_zero_or_near0": round(float((f <= 0.05).mean()), 4),
        "frac_gt_1p2": round(float((f >= 1.2).mean()), 4),
    }


def calibrate_woodbury_sv_adam(
    n_layers: int,
    rank: int,
    step_loss_fn: Callable[[Any, int], Any],
    *,
    n_steps: int = 24,
    lr: float = 0.04,
    min_lr_ratio: float = 0.15,
    wd_to_one: float = 0.0,
    l1_to_zero: float = 0.0,
    clip_lo: float = 0.0,
    clip_hi: float = 2.5,
    dev_eval_fn: Optional[Callable[[Any], float]] = None,
    eval_every: int = 6,
    device: Any = "cpu",
    init_scales: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Calibrates frozen-basis `Woodbury` singular-value scales `s in R^{n_layers x rank}` using
    exact-gradient `Adam` with cosine LR decay, optional L2 shrinkage toward identity (`1.0`),
    optional L1 sparsity penalty toward `0.0` (rank pruning), and optional `dev` early stopping.

    `step_loss_fn(s_param, step_idx)` must return a scalar PyTorch loss depending on `s_param`
    (base weights and SVD factors `U, SigV` stay strictly frozen with `requires_grad=False`).
    """
    import torch

    if init_scales is not None:
        s0 = torch.tensor(np.asarray(init_scales, dtype=np.float32), device=device, dtype=torch.float32)
        assert s0.shape == (n_layers, rank), f"Expected {(n_layers, rank)}, got {tuple(s0.shape)}"
        s_param = torch.nn.Parameter(s0.clone())
    else:
        s_param = torch.nn.Parameter(torch.ones((n_layers, rank), device=device, dtype=torch.float32))

    opt = torch.optim.Adam([s_param], lr=float(lr))
    history = []
    best_dev = float("inf")
    best_step = 0
    best_s = s_param.detach().cpu().numpy().copy()

    if dev_eval_fn is not None:
        init_dev = float(dev_eval_fn(s_param.detach()))
        best_dev = init_dev
        history.append({"step": 0, "dev_nll": round(init_dev, 5), "m_mean": round(float(s_param.mean().item()), 4)})

    t0 = time.time()
    for step in range(int(n_steps)):
        # Cosine LR decay across `n_steps`
        frac = float(step) / max(1.0, float(n_steps - 1)) if n_steps > 1 else 0.0
        cur_lr = float(lr) * (float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        task_loss = step_loss_fn(s_param, step)
        reg_loss = task_loss
        if wd_to_one > 0.0:
            reg_loss = reg_loss + float(wd_to_one) * torch.mean((s_param - 1.0) ** 2)
        if l1_to_zero > 0.0:
            reg_loss = reg_loss + float(l1_to_zero) * torch.mean(torch.abs(s_param))
        reg_loss.backward()
        opt.step()
        with torch.no_grad():
            s_param.clamp_(float(clip_lo), float(clip_hi))

        rec: Dict[str, Any] = {
            "step": step + 1,
            "lr": round(cur_lr, 5),
            "task_nll": round(float(task_loss.detach().item()), 5),
            "m_mean": round(float(s_param.mean().item()), 4),
            "m_std": round(float(s_param.std().item()), 4),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        if dev_eval_fn is not None and (((step + 1) % int(eval_every) == 0) or (step + 1 == int(n_steps))):
            dv = float(dev_eval_fn(s_param.detach()))
            rec["dev_nll"] = round(dv, 5)
            if dv < best_dev:
                best_dev = dv
                best_step = step + 1
                best_s = s_param.detach().cpu().numpy().copy()
        history.append(rec)

    if dev_eval_fn is None:
        best_s = s_param.detach().cpu().numpy().copy()
        best_step = int(n_steps)

    return best_s.astype(np.float32), {
        "n_steps": int(n_steps),
        "best_step": int(best_step),
        "best_dev_nll": round(best_dev, 5) if dev_eval_fn is not None else None,
        "lr": float(lr),
        "wd_to_one": float(wd_to_one),
        "l1_to_zero": float(l1_to_zero),
        "trainable_params": int(n_layers * rank),
        "fp32_kib": round(n_layers * rank * 4 / 1024.0, 2),
        "arkwsv01_bytes": int(ARKWSV_HEADER_BYTES + n_layers * rank * 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "sv_stats": sv_scale_stats(best_s),
        "history": history,
    }
