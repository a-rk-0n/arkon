#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`wkv7_pallas_kernels.py` (`v2.0.0`) — Custom JAX `Pallas` (`Mosaic TPU`) VMEM-Resident & Systolic `MXU`
Kernels for `RWKV-7` (`D = 64` 2-Head-Packed `[64, 128]`) and `Arkon-Zero` (`D = 128` 1-to-1 `[128, 128]`).

Hardware Architecture (`Google Cloud TPU v5e / v6e / v5p`):
  1. Mosaic TPU vector registers (`VREG`s) in on-chip `VMEM` SRAM require strict `(8 sublanes, 128 lanes)`
     tile geometry and feed a `128 x 128` systolic Matrix Multiply Unit (`MXU`).
  2. Standard `D = 64` (`RWKV-7`):
     Packs pairs of `[64, 64]` head states side-by-side into `[64, 128]` (`8 x (8, 128)` VREGs, `100%` lane
     utilization) and uses static block-diagonal `B_128 = diag(1_{64x64}, 1_{64x64})` and double-identity
     `E_both = [I_64 | I_64]` tiles so intra-head reductions execute directly on the `128 x 128` MXU (`Precision.HIGHEST`).
  3. `Arkon-Zero D = 128` (`rwkv7_pallas_vmem_d128`):
     Maps each `[128, 128]` head state **1-to-1** onto a `[128, 128]` VMEM tile (`16 x (8, 128)` VREGs) and the
     `128 x 128` MXU (`grid = (B, H)`, zero pair-packing transposes, zero odd-head padding, exact `* 2^-7` GroupNorm).
  4. `v2.0.0` Upgrades:
     - Exact unclamped `d = exp(-exp(w))` by default (`clamp_w=None`, overflow-safe via `min(w, 80.0)`),
       supporting arbitrary inputs and `Arkon-Zero Liquid dt` (`w > -0.4`), with opt-in `clamp_w=-0.4`
       for invertible Sherman-Morrison un-reading (`d >= 0.5117`).
     - Hardware-valid `(8, 128)`-aligned `O(T)` VMEM output stores (`0` `O(T^2)` `jnp.where` masks; state-only
       `lax.fori_loop` carry across 8-token micro-blocks for `T > 16`).
     - `exact_schur_doubling_inverse_mxu` (`log2(K)` Block-Recursive Schur Doubling Inverse on `128 x 128` MXU).
     - `wkv7_raw_pallas_vmem` (`D in {64, 128}`) for direct isolated DPLR recurrence parity against `Mojo` and `arkond`.
"""

from __future__ import annotations

import functools
from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl

__version__ = "2.0.0"

# ---------------------------------------------------------------------------
# Static Module-Level Invariant VMEM Operator Tiles (0 Tracer Leaks, XLA Constant-Folded)
# ---------------------------------------------------------------------------
_R64_NP = np.arange(64, dtype=np.int32)[:, None]
_C128_NP = np.arange(128, dtype=np.int32)[None, :]
_E_BOTH_NP = np.where((_C128_NP == _R64_NP) | (_C128_NP == (_R64_NP + 64)), 1.0, 0.0).astype(np.float32)

_BR_NP = np.arange(128, dtype=np.int32)[:, None]
_BC_NP = np.arange(128, dtype=np.int32)[None, :]
_B_128_NP = np.where(((_BR_NP < 64) & (_BC_NP < 64)) | ((_BR_NP >= 64) & (_BC_NP >= 64)), 1.0, 0.0).astype(np.float32)
_ONES_128_NP = np.ones((128, 128), dtype=np.float32)
_EYE_128_NP = np.eye(128, dtype=np.float32)


def _get_invariant_vmem_ops_d64() -> Tuple[jax.Array, jax.Array]:
    """Returns `[128, 128]` block-ones `B_128` and `[64, 128]` double-identity `E_both`."""
    return jnp.asarray(_B_128_NP), jnp.asarray(_E_BOTH_NP)


def _get_invariant_vmem_ops_d128() -> Tuple[jax.Array, jax.Array]:
    """Returns `[128, 128]` full-ones `ONES_128` and `[128, 128]` identity `EYE_128`."""
    return jnp.asarray(_ONES_128_NP), jnp.asarray(_EYE_128_NP)


def _decay_from_w(w: jax.Array, clamp_w: Optional[float] = None) -> jax.Array:
    """Computes `d = exp(-exp(w))` in `FP32`.
    When `clamp_w is None` (default), caps `w` only at `+80.0` where `exp(80.0) = 5.54e34 < FLT_MAX`
    and `exp(-exp(80.0)) == 0.0` bit-identically in IEEE-754 `FP32` and `FP64` (zero `Inf`/`NaN`, zero
    semantic floor!). When `clamp_w` is provided (e.g. `-0.4`), enforces `w <= clamp_w` for invertible un-reading.
    """
    upper = 80.0 if clamp_w is None else float(clamp_w)
    return jnp.exp(-jnp.exp(jnp.minimum(w, upper)))


def _row_from_tile(tile: jax.Array, row_idx: jax.Array | int) -> jax.Array:
    """Extracts `tile[row_idx : row_idx + 1, :]` (`[1, 128]`) in VMEM without unaligned sublane slicing."""
    sub = lax.broadcasted_iota(jnp.int32, tile.shape, 0)
    return jnp.sum(jnp.where(sub == row_idx, tile, 0.0), axis=0, keepdims=True)


def _mxu_reduce_sum_128(vec_1x128: jax.Array, op_128x128: jax.Array) -> jax.Array:
    """Reduces `[1, 128]` via `128 x 128` MXU (`B_128` for paired 64-dim heads; `ONES_128` for 128-dim head).
    `0.125 = 2^-3` cancels the 8 broadcast sublanes with zero IEEE-754 mantissa rounding.
    """
    v8 = jnp.broadcast_to(vec_1x128, (8, 128))
    s8 = jnp.dot(v8, op_128x128, precision=lax.Precision.HIGHEST)
    return jnp.sum(s8, axis=0, keepdims=True) * 0.125


# ---------------------------------------------------------------------------
# 1. Raw Isolated WKV-7 DPLR Recurrence Kernels (`D in {64, 128}`)
#    Matches exact `(r, w, k, v, aa, bb, state)` signature of `Mojo v2.0` & `arkond v1.0.7`
# ---------------------------------------------------------------------------
def _wkv7_raw_step_d64_vmem(
    S: jax.Array,
    rp: jax.Array,
    wp: jax.Array,
    kp: jax.Array,
    vp: jax.Array,
    aap: jax.Array,
    bbp: jax.Array,
    b_128: jax.Array,
    e_both: jax.Array,
    clamp_w: Optional[float],
) -> Tuple[jax.Array, jax.Array]:
    d = _decay_from_w(wp, clamp_w)
    sa = jnp.dot(S * jnp.broadcast_to(aap, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    v_mat = jnp.dot(e_both * jnp.broadcast_to(vp, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    S_new = (
        S * jnp.broadcast_to(d, (64, 128))
        + sa * jnp.broadcast_to(bbp, (64, 128))
        + v_mat * jnp.broadcast_to(kp, (64, 128))
    )
    y_cols = jnp.dot(S_new * jnp.broadcast_to(rp, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    yp = jnp.sum(y_cols * e_both, axis=0, keepdims=True)
    return S_new, yp


def _wkv7_raw_step_d128_vmem(
    S: jax.Array,
    rp: jax.Array,
    wp: jax.Array,
    kp: jax.Array,
    vp: jax.Array,
    aap: jax.Array,
    bbp: jax.Array,
    ones_128: jax.Array,
    eye_128: jax.Array,
    clamp_w: Optional[float],
) -> Tuple[jax.Array, jax.Array]:
    d = _decay_from_w(wp, clamp_w)
    sa = jnp.dot(S * jnp.broadcast_to(aap, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    v_mat = jnp.dot(eye_128 * jnp.broadcast_to(vp, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    S_new = (
        S * jnp.broadcast_to(d, (128, 128))
        + sa * jnp.broadcast_to(bbp, (128, 128))
        + v_mat * jnp.broadcast_to(kp, (128, 128))
    )
    y_cols = jnp.dot(S_new * jnp.broadcast_to(rp, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    yp = jnp.sum(y_cols * eye_128, axis=0, keepdims=True)
    return S_new, yp


def _pallas_wkv7_raw_kernel(
    u_ref,
    s_in_ref,
    op_a_ref,
    op_b_ref,
    out_ref,
    s_out_ref,
    *,
    T: int,
    T_pad8: int,
    head_dim: int,
    clamp_w: Optional[float],
):
    S = s_in_ref[...]
    op_a = op_a_ref[...]
    op_b = op_b_ref[...]
    step_fn = _wkv7_raw_step_d64_vmem if head_dim == 64 else _wkv7_raw_step_d128_vmem

    if T == 1:
        u0 = u_ref[0:8, :]
        S_new, y0 = step_fn(
            S,
            _row_from_tile(u0, 0),
            _row_from_tile(u0, 1),
            _row_from_tile(u0, 2),
            _row_from_tile(u0, 3),
            _row_from_tile(u0, 4),
            _row_from_tile(u0, 5),
            op_a,
            op_b,
            clamp_w,
        )
        out_ref[...] = jnp.broadcast_to(y0, (T_pad8, 128))
        s_out_ref[...] = S_new
    elif T <= 16:
        u_all = u_ref[...]
        outs = []
        for t in range(T):
            u_t = u_all[t * 8 : (t + 1) * 8, :]
            S, y_t = step_fn(
                S,
                _row_from_tile(u_t, 0),
                _row_from_tile(u_t, 1),
                _row_from_tile(u_t, 2),
                _row_from_tile(u_t, 3),
                _row_from_tile(u_t, 4),
                _row_from_tile(u_t, 5),
                op_a,
                op_b,
                clamp_w,
            )
            outs.append(y_t)
        if T_pad8 > T:
            outs.append(jnp.zeros((T_pad8 - T, 128), dtype=jnp.float32))
        out_ref[...] = jnp.concatenate(outs, axis=0)
        s_out_ref[...] = S
    else:
        n_blks = T_pad8 // 8

        def _blk_body(blk: jax.Array, S_cur: jax.Array) -> jax.Array:
            u_off = pl.multiple_of(blk * 64, 64) if hasattr(pl, "multiple_of") else (blk * 64)
            u_blk = u_ref[pl.ds(u_off, 64), :]
            blk_outs = []
            for k_i in range(8):
                t_idx = blk * 8 + k_i
                u_t = u_blk[k_i * 8 : (k_i + 1) * 8, :]
                S_cand, y_t = step_fn(
                    S_cur,
                    _row_from_tile(u_t, 0),
                    _row_from_tile(u_t, 1),
                    _row_from_tile(u_t, 2),
                    _row_from_tile(u_t, 3),
                    _row_from_tile(u_t, 4),
                    _row_from_tile(u_t, 5),
                    op_a,
                    op_b,
                    clamp_w,
                )
                valid = t_idx < T
                S_cur = jnp.where(valid, S_cand, S_cur)
                blk_outs.append(jnp.where(valid, y_t, 0.0))
            o_off = pl.multiple_of(blk * 8, 8) if hasattr(pl, "multiple_of") else (blk * 8)
            out_ref[pl.ds(o_off, 8), :] = jnp.concatenate(blk_outs, axis=0)
            return S_cur

        s_out_ref[...] = lax.fori_loop(0, n_blks, _blk_body, S)


@functools.partial(jax.jit, static_argnames=("clamp_w", "interpret"))
def wkv7_raw_pallas_vmem(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    aa: jax.Array,
    bb: jax.Array,
    state: jax.Array,
    *,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Isolated VMEM-resident Pallas WKV-7 DPLR recurrence for `D in {64, 128}` (`[B, T, H, D]`, `state [B, H, D, D]`)."""
    orig_dtype = r.dtype
    B, T, H, D = r.shape
    if D not in (64, 128):
        raise ValueError(f"wkv7_raw_pallas_vmem supports D in {{64, 128}}, got D={D}.")
    T_pad8 = ((T + 7) // 8) * 8

    def _pad_t(x: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        return xf if T_pad8 == T else jnp.pad(xf, ((0, 0), (0, T_pad8 - T), (0, 0), (0, 0)))

    rf, wf, kf, vf, aaf, bbf = map(_pad_t, (r, w, k, v, aa, bb))

    if D == 64:
        odd = (H % 2) == 1
        H_pad = H + 1 if odd else H
        HP = H_pad // 2
        if odd:
            pad_h = lambda z: jnp.pad(z, ((0, 0), (0, 0), (0, 1), (0, 0)))
            rf, wf, kf, vf, aaf, bbf = map(pad_h, (rf, wf, kf, vf, aaf, bbf))
            st_pad = jnp.pad(state.astype(jnp.float32), ((0, 0), (0, 1), (0, 0), (0, 0)))
        else:
            st_pad = state.astype(jnp.float32)
        to_hp = lambda z: z.reshape(B, T_pad8, HP, 128)
        rp, wp, kp, vp, aap, bbp = map(to_hp, (rf, wf, kf, vf, aaf, bbf))
        zp = jnp.zeros_like(rp)
        u_packed = jnp.stack([rp, wp, kp, vp, aap, bbp, zp, zp], axis=3).transpose(0, 2, 1, 3, 4).reshape(B, HP, T_pad8 * 8, 128)
        s_in = st_pad.reshape(B, HP, 2, 64, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP, 64, 128)
        op_a, op_b = _get_invariant_vmem_ops_d64()
        out_pad, s_out = pl.pallas_call(
            functools.partial(_pallas_wkv7_raw_kernel, T=T, T_pad8=T_pad8, head_dim=64, clamp_w=clamp_w),
            grid=(B, HP),
            in_specs=[
                pl.BlockSpec((None, None, T_pad8 * 8, 128), lambda b, p: (b, p, 0, 0)),
                pl.BlockSpec((None, None, 64, 128), lambda b, p: (b, p, 0, 0)),
                pl.BlockSpec((128, 128), lambda b, p: (0, 0)),
                pl.BlockSpec((64, 128), lambda b, p: (0, 0)),
            ],
            out_shape=(
                jax.ShapeDtypeStruct((B, HP, T_pad8, 128), jnp.float32),
                jax.ShapeDtypeStruct((B, HP, 64, 128), jnp.float32),
            ),
            out_specs=(
                pl.BlockSpec((None, None, T_pad8, 128), lambda b, p: (b, p, 0, 0)),
                pl.BlockSpec((None, None, 64, 128), lambda b, p: (b, p, 0, 0)),
            ),
            interpret=interpret,
        )(u_packed, s_in, op_a, op_b)
        y_unp = out_pad[:, :, :T, :].transpose(0, 2, 1, 3).reshape(B, T, H_pad, 64)
        s_unp = s_out.reshape(B, HP, 64, 2, 64).transpose(0, 1, 3, 2, 4).reshape(B, H_pad, 64, 64)
        if odd:
            y_unp = y_unp[:, :, :H, :]
            s_unp = s_unp[:, :H, :, :]
        return y_unp.astype(orig_dtype), s_unp

    # D == 128: Native 1-to-1 `[128, 128]` MXU mapping (0 head-pair packing, 0 odd-head pad!)
    zp = jnp.zeros_like(rf)
    u_packed = jnp.stack([rf, wf, kf, vf, aaf, bbf, zp, zp], axis=3).transpose(0, 2, 1, 3, 4).reshape(B, H, T_pad8 * 8, 128)
    s_in = state.astype(jnp.float32)
    op_a, op_b = _get_invariant_vmem_ops_d128()
    out_pad, s_out = pl.pallas_call(
        functools.partial(_pallas_wkv7_raw_kernel, T=T, T_pad8=T_pad8, head_dim=128, clamp_w=clamp_w),
        grid=(B, H),
        in_specs=[
            pl.BlockSpec((None, None, T_pad8 * 8, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((None, None, 128, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((128, 128), lambda b, h: (0, 0)),
            pl.BlockSpec((128, 128), lambda b, h: (0, 0)),
        ],
        out_shape=(
            jax.ShapeDtypeStruct((B, H, T_pad8, 128), jnp.float32),
            jax.ShapeDtypeStruct((B, H, 128, 128), jnp.float32),
        ),
        out_specs=(
            pl.BlockSpec((None, None, T_pad8, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((None, None, 128, 128), lambda b, h: (b, h, 0, 0)),
        ),
        interpret=interpret,
    )(u_packed, s_in, op_a, op_b)
    y_valid = out_pad[:, :, :T, :].transpose(0, 2, 1, 3)
    return y_valid.astype(orig_dtype), s_out


@functools.partial(jax.jit, static_argnames=("clamp_w",))
def wkv7_raw_jax_scan(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    aa: jax.Array,
    bb: jax.Array,
    state: jax.Array,
    *,
    clamp_w: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Standard XLA `jax.lax.scan` raw DPLR recurrence baseline (`D in {64, 128}`)."""
    orig_dtype = r.dtype
    hp = lax.Precision.HIGHEST
    xs = tuple(jnp.moveaxis(x.astype(jnp.float32), 1, 0) for x in (r, w, k, v, aa, bb))

    def _step(st, tok):
        rt, wt, kt, vt, aat, bbt = tok
        dt = _decay_from_w(wt, clamp_w)
        sa = jnp.matmul(st, aat[..., :, None], precision=hp)
        st_new = (
            st * dt[:, :, None, :]
            + jnp.matmul(sa, bbt[..., None, :], precision=hp)
            + jnp.matmul(vt[..., :, None], kt[..., None, :], precision=hp)
        )
        yt = jnp.matmul(st_new, rt[..., :, None], precision=hp).squeeze(-1)
        return st_new, yt

    st_final, ys = lax.scan(_step, state.astype(jnp.float32), xs)
    return jnp.moveaxis(ys, 0, 1).astype(orig_dtype), st_final


# ---------------------------------------------------------------------------
# 2. Full 18-Op Fused TimeMix VMEM Kernels (`D = 64` 2-Head-Packed & `D = 128` 1-to-1)
# ---------------------------------------------------------------------------
def _wkv7_single_step_vmem_d64(
    S: jax.Array,
    rp: jax.Array,
    wp: jax.Array,
    kp: jax.Array,
    vp: jax.Array,
    ap: jax.Array,
    gp: jax.Array,
    kk_w: jax.Array,
    ka_w: jax.Array,
    rk_w: jax.Array,
    ln_w: jax.Array,
    ln_b: jax.Array,
    b_128: jax.Array,
    e_both: jax.Array,
    eps_gn: float,
    clamp_w: Optional[float],
) -> Tuple[jax.Array, jax.Array]:
    """One fused 18-op RWKV-7 step on a 2-head-packed `[64, 128]` state `S` inside TPU VMEM (`D = 64`)."""
    kk_raw = kp * kk_w
    kk_n2 = _mxu_reduce_sum_128(kk_raw * kk_raw, b_128)
    kk = kk_raw * lax.rsqrt(jnp.maximum(kk_n2, 1e-12))

    ks = kp * (1.0 + (ap - 1.0) * ka_w)
    d = _decay_from_w(wp, clamp_w)
    aa = -kk
    bb = kk * ap

    sa = jnp.dot(S * jnp.broadcast_to(aa, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    v_mat = jnp.dot(e_both * jnp.broadcast_to(vp, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    S_new = (
        S * jnp.broadcast_to(d, (64, 128))
        + sa * jnp.broadcast_to(bb, (64, 128))
        + v_mat * jnp.broadcast_to(ks, (64, 128))
    )

    y_cols = jnp.dot(S_new * jnp.broadcast_to(rp, (64, 128)), b_128, precision=lax.Precision.HIGHEST)
    yp = jnp.sum(y_cols * e_both, axis=0, keepdims=True)

    # 1/64 = 0.015625 = 2^-6 (bit-exact in IEEE-754 float32)
    mean_p = _mxu_reduce_sum_128(yp, b_128) * 0.015625
    diff_p = yp - mean_p
    var_p = _mxu_reduce_sum_128(diff_p * diff_p, b_128) * 0.015625
    y_gn = diff_p * lax.rsqrt(var_p + eps_gn) * ln_w + ln_b

    rk_dot = _mxu_reduce_sum_128(rp * ks * rk_w, b_128)
    out_t = (y_gn + rk_dot * vp) * gp
    return S_new, out_t


def _wkv7_single_step_vmem_d128(
    S: jax.Array,
    rp: jax.Array,
    wp: jax.Array,
    kp: jax.Array,
    vp: jax.Array,
    ap: jax.Array,
    gp: jax.Array,
    kk_w: jax.Array,
    ka_w: jax.Array,
    rk_w: jax.Array,
    ln_w: jax.Array,
    ln_b: jax.Array,
    ones_128: jax.Array,
    eye_128: jax.Array,
    eps_gn: float,
    clamp_w: Optional[float],
) -> Tuple[jax.Array, jax.Array]:
    """One fused 18-op step on a native 1-to-1 `[128, 128]` state `S` inside TPU VMEM (`Arkon-Zero D = 128`)."""
    kk_raw = kp * kk_w
    kk_n2 = _mxu_reduce_sum_128(kk_raw * kk_raw, ones_128)
    kk = kk_raw * lax.rsqrt(jnp.maximum(kk_n2, 1e-12))

    ks = kp * (1.0 + (ap - 1.0) * ka_w)
    d = _decay_from_w(wp, clamp_w)
    aa = -kk
    bb = kk * ap

    sa = jnp.dot(S * jnp.broadcast_to(aa, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    v_mat = jnp.dot(eye_128 * jnp.broadcast_to(vp, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    S_new = (
        S * jnp.broadcast_to(d, (128, 128))
        + sa * jnp.broadcast_to(bb, (128, 128))
        + v_mat * jnp.broadcast_to(ks, (128, 128))
    )

    y_cols = jnp.dot(S_new * jnp.broadcast_to(rp, (128, 128)), ones_128, precision=lax.Precision.HIGHEST)
    yp = jnp.sum(y_cols * eye_128, axis=0, keepdims=True)

    # 1/128 = 0.0078125 = 2^-7 (bit-exact in IEEE-754 float32)
    mean_p = _mxu_reduce_sum_128(yp, ones_128) * 0.0078125
    diff_p = yp - mean_p
    var_p = _mxu_reduce_sum_128(diff_p * diff_p, ones_128) * 0.0078125
    y_gn = diff_p * lax.rsqrt(var_p + eps_gn) * ln_w + ln_b

    rk_dot = _mxu_reduce_sum_128(rp * ks * rk_w, ones_128)
    out_t = (y_gn + rk_dot * vp) * gp
    return S_new, out_t


def _pallas_wkv7_vmem_kernel(
    u_ref,
    param_ref,
    s_in_ref,
    op_a_ref,
    op_b_ref,
    out_ref,
    s_out_ref,
    *,
    T: int,
    T_pad8: int,
    head_dim: int,
    eps_gn: float,
    clamp_w: Optional[float],
):
    """Mosaic TPU Pallas VMEM kernel (`D = 64` `grid=(B, HP)` or `D = 128` `grid=(B, H)`), `O(T)` aligned writes."""
    params = param_ref[...]
    S = s_in_ref[...]
    op_a = op_a_ref[...]
    op_b = op_b_ref[...]
    step_fn = _wkv7_single_step_vmem_d64 if head_dim == 64 else _wkv7_single_step_vmem_d128

    kk_w = _row_from_tile(params, 0)
    ka_w = _row_from_tile(params, 1)
    rk_w = _row_from_tile(params, 2)
    ln_w = _row_from_tile(params, 3)
    ln_b = _row_from_tile(params, 4)

    if T == 1:
        u0 = u_ref[0:8, :]
        S_new, out_0 = step_fn(
            S,
            _row_from_tile(u0, 0),
            _row_from_tile(u0, 1),
            _row_from_tile(u0, 2),
            _row_from_tile(u0, 3),
            _row_from_tile(u0, 4),
            _row_from_tile(u0, 5),
            kk_w, ka_w, rk_w, ln_w, ln_b, op_a, op_b, eps_gn, clamp_w,
        )
        out_ref[...] = jnp.broadcast_to(out_0, (T_pad8, 128))
        s_out_ref[...] = S_new
    elif T <= 16:
        u_all = u_ref[...]
        outs = []
        for t in range(T):
            u_t = u_all[t * 8 : (t + 1) * 8, :]
            S, out_t = step_fn(
                S,
                _row_from_tile(u_t, 0),
                _row_from_tile(u_t, 1),
                _row_from_tile(u_t, 2),
                _row_from_tile(u_t, 3),
                _row_from_tile(u_t, 4),
                _row_from_tile(u_t, 5),
                kk_w, ka_w, rk_w, ln_w, ln_b, op_a, op_b, eps_gn, clamp_w,
            )
            outs.append(out_t)
        if T_pad8 > T:
            outs.append(jnp.zeros((T_pad8 - T, 128), dtype=jnp.float32))
        out_ref[...] = jnp.concatenate(outs, axis=0)
        s_out_ref[...] = S
    else:
        n_blks = T_pad8 // 8

        def _blk_body(blk: jax.Array, S_cur: jax.Array) -> jax.Array:
            u_off = pl.multiple_of(blk * 64, 64) if hasattr(pl, "multiple_of") else (blk * 64)
            u_blk = u_ref[pl.ds(u_off, 64), :]
            blk_outs = []
            for k_i in range(8):
                t_idx = blk * 8 + k_i
                u_t = u_blk[k_i * 8 : (k_i + 1) * 8, :]
                S_cand, out_t = step_fn(
                    S_cur,
                    _row_from_tile(u_t, 0),
                    _row_from_tile(u_t, 1),
                    _row_from_tile(u_t, 2),
                    _row_from_tile(u_t, 3),
                    _row_from_tile(u_t, 4),
                    _row_from_tile(u_t, 5),
                    kk_w, ka_w, rk_w, ln_w, ln_b, op_a, op_b, eps_gn, clamp_w,
                )
                valid = t_idx < T
                S_cur = jnp.where(valid, S_cand, S_cur)
                blk_outs.append(jnp.where(valid, out_t, 0.0))
            o_off = pl.multiple_of(blk * 8, 8) if hasattr(pl, "multiple_of") else (blk * 8)
            out_ref[pl.ds(o_off, 8), :] = jnp.concatenate(blk_outs, axis=0)
            return S_cur

        s_out_ref[...] = lax.fori_loop(0, n_blks, _blk_body, S)


def _pad_odd_heads_3d(x: jax.Array, H: int) -> jax.Array:
    if H % 2 == 0:
        return x
    B, T, _ = x.shape
    return jnp.concatenate([x, jnp.zeros((B, T, 64), dtype=x.dtype)], axis=-1)


def _pad_odd_heads_1d(v: jax.Array, H: int, pad_val: float = 0.0) -> jax.Array:
    v_flat = v.reshape(-1)
    if H % 2 == 0:
        return v_flat
    return jnp.concatenate([v_flat, jnp.full((64,), pad_val, dtype=v_flat.dtype)], axis=0)


# ---------------------------------------------------------------------------
# 3. Zero-Repack Fast Decode / Draft-Verify VMEM Kernels (`1 <= T <= 16`, `D in {64, 128}`)
# ---------------------------------------------------------------------------
def _pallas_wkv7_zero_repack_kernel(
    r_ref,
    w_ref,
    k_ref,
    v_ref,
    a_ref,
    g_ref,
    param_ref,
    s_in_ref,
    op_a_ref,
    op_b_ref,
    out_ref,
    s_out_ref,
    *,
    T_valid: int,
    T_pad: int,
    head_dim: int,
    eps_gn: float,
    clamp_w: Optional[float],
):
    op_a = op_a_ref[...]
    op_b = op_b_ref[...]
    params = param_ref[...]
    S = s_in_ref[...]
    step_fn = _wkv7_single_step_vmem_d64 if head_dim == 64 else _wkv7_single_step_vmem_d128

    kk_w = _row_from_tile(params, 0)
    ka_w = _row_from_tile(params, 1)
    rk_w = _row_from_tile(params, 2)
    ln_w = _row_from_tile(params, 3)
    ln_b = _row_from_tile(params, 4)

    r_all = r_ref[...]
    w_all = w_ref[...]
    k_all = k_ref[...]
    v_all = v_ref[...]
    a_all = a_ref[...]
    g_all = g_ref[...]

    if T_pad == 1:
        S_new, out_0 = step_fn(
            S, r_all, w_all, k_all, v_all, a_all, g_all,
            kk_w, ka_w, rk_w, ln_w, ln_b, op_a, op_b, eps_gn, clamp_w,
        )
        out_ref[...] = out_0
        s_out_ref[...] = S_new
    else:
        outs = []
        for t in range(T_valid):
            S, out_t = step_fn(
                S,
                _row_from_tile(r_all, t),
                _row_from_tile(w_all, t),
                _row_from_tile(k_all, t),
                _row_from_tile(v_all, t),
                _row_from_tile(a_all, t),
                _row_from_tile(g_all, t),
                kk_w, ka_w, rk_w, ln_w, ln_b, op_a, op_b, eps_gn, clamp_w,
            )
            outs.append(out_t)
        if T_pad > T_valid:
            outs.append(jnp.zeros((T_pad - T_valid, 128), dtype=jnp.float32))
        out_ref[...] = jnp.concatenate(outs, axis=0)
        s_out_ref[...] = S


def _pallas_zero_repack_aligned_f32(
    r_f32: jax.Array,
    w_f32: jax.Array,
    k_f32: jax.Array,
    v_f32: jax.Array,
    a_f32: jax.Array,
    g_f32: jax.Array,
    param_packed: jax.Array,
    state_packed: jax.Array,
    op_a: jax.Array,
    op_b: jax.Array,
    *,
    T_valid: int,
    head_dim: int = 64,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    B, T_pad, C = r_f32.shape
    grid_h = C // 128
    s_rows = 64 if head_dim == 64 else 128
    act_spec = pl.BlockSpec((None, T_pad, 128), lambda b, p: (b, 0, p))
    return pl.pallas_call(
        functools.partial(
            _pallas_wkv7_zero_repack_kernel,
            T_valid=T_valid,
            T_pad=T_pad,
            head_dim=head_dim,
            eps_gn=eps_gn,
            clamp_w=clamp_w,
        ),
        grid=(B, grid_h),
        in_specs=[
            act_spec,
            act_spec,
            act_spec,
            act_spec,
            act_spec,
            act_spec,
            pl.BlockSpec((None, 8, 128), lambda b, p: (p, 0, 0)),
            pl.BlockSpec((None, None, s_rows, 128), lambda b, p: (b, p, 0, 0)),
            pl.BlockSpec((128, 128), lambda b, p: (0, 0)),
            pl.BlockSpec((s_rows, 128), lambda b, p: (0, 0)),
        ],
        out_shape=(
            jax.ShapeDtypeStruct((B, T_pad, C), jnp.float32),
            jax.ShapeDtypeStruct((B, grid_h, s_rows, 128), jnp.float32),
        ),
        out_specs=(
            act_spec,
            pl.BlockSpec((None, None, s_rows, 128), lambda b, p: (b, p, 0, 0)),
        ),
        interpret=interpret,
    )(r_f32, w_f32, k_f32, v_f32, a_f32, g_f32, param_packed, state_packed, op_a, op_b)


def _rwkv7_pallas_vmem_zero_repack_impl(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    param_packed: jax.Array,
    state_packed: jax.Array,
    *,
    head_dim: Optional[int] = None,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Zero-repack VMEM kernel (`1 <= T <= 16`) for `D = 64` (`[B, HP, 64, 128]`) or `D = 128` (`[B, H, 128, 128]`)."""
    if eps_gn <= 0.0:
        raise ValueError(f"eps_gn must be > 0, got {eps_gn}.")
    B, T, C = r.shape
    hd = int(state_packed.shape[-2]) if head_dim is None else int(head_dim)
    if hd not in (64, 128):
        raise ValueError(f"Unsupported head_dim={hd}; expected 64 or 128.")
    if C % 128 != 0:
        raise ValueError(f"rwkv7_pallas_vmem_zero_repack requires C={C} divisible by 128.")
    if not (1 <= T <= 16):
        raise ValueError(f"rwkv7_pallas_vmem_zero_repack requires 1 <= T <= 16, got T={T}.")

    io_dtype = r.dtype
    T_pad = 1 if T == 1 else ((T + 7) // 8) * 8

    def _prep_act(x: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        return xf if T_pad == T else jnp.pad(xf, ((0, 0), (0, T_pad - T), (0, 0)))

    op_a, op_b = _get_invariant_vmem_ops_d64() if hd == 64 else _get_invariant_vmem_ops_d128()
    out_pad, s_out = _pallas_zero_repack_aligned_f32(
        _prep_act(r),
        _prep_act(w),
        _prep_act(k),
        _prep_act(v),
        _prep_act(a),
        _prep_act(g),
        param_packed.astype(jnp.float32),
        state_packed.astype(jnp.float32),
        op_a,
        op_b,
        T_valid=T,
        head_dim=hd,
        eps_gn=eps_gn,
        clamp_w=clamp_w,
        interpret=interpret,
    )
    out_valid = out_pad[:, :T, :] if T_pad != T else out_pad
    return out_valid.astype(io_dtype), s_out


@functools.partial(jax.jit, static_argnames=("eps_gn", "clamp_w", "interpret"))
def rwkv7_pallas_vmem_zero_repack(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    param_packed: jax.Array,
    state_packed: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """JIT-compiled zero-repack VMEM kernel (`D = 64` or `D = 128`, auto-detected from `state_packed.shape[-2]`)."""
    return _rwkv7_pallas_vmem_zero_repack_impl(
        r, w, k, v, a, g, param_packed, state_packed,
        eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
    )


@functools.partial(jax.jit, static_argnames=("eps_gn", "clamp_w", "interpret"))
def rwkv7_pallas_vmem_zero_repack_d128(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    param_packed: jax.Array,
    state_d128: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """JIT-compiled 1-to-1 `[128, 128]` zero-repack VMEM kernel for `Arkon-Zero D = 128`."""
    return _rwkv7_pallas_vmem_zero_repack_impl(
        r, w, k, v, a, g, param_packed, state_d128,
        head_dim=128, eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
    )


# ---------------------------------------------------------------------------
# 4. General Fused VMEM TimeMix Entry Points (`D = 64` & `Arkon-Zero D = 128`)
# ---------------------------------------------------------------------------
def _rwkv7_pallas_vmem_d128_impl(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Native 1-to-1 `[128, 128]` Mosaic TPU VMEM/MXU TimeMix kernel for `Arkon-Zero D = 128` (`0` pair-pack)."""
    if eps_gn <= 0.0:
        raise ValueError(f"eps_gn must be > 0, got {eps_gn}.")
    orig_dtype = r.dtype
    B, T, C = r.shape
    H = C // 128
    T_pad8 = ((T + 7) // 8) * 8

    def _prep_3d(x: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32).reshape(B, T, H, 128)
        return xf if T_pad8 == T else jnp.pad(xf, ((0, 0), (0, T_pad8 - T), (0, 0), (0, 0)))

    rp, wp, kp, vp, ap, gp = map(_prep_3d, (r, w, k, v, a, g))
    zp = jnp.zeros_like(rp)
    u_packed = jnp.stack([rp, wp, kp, vp, ap, gp, zp, zp], axis=3).transpose(0, 2, 1, 3, 4).reshape(B, H, T_pad8 * 8, 128)

    kk_p = k_k.astype(jnp.float32).reshape(H, 128)
    ka_p = k_a.astype(jnp.float32).reshape(H, 128)
    rk_p = r_k.astype(jnp.float32).reshape(H, 128)
    lnw_p = ln_x_w.astype(jnp.float32).reshape(H, 128)
    lnb_p = ln_x_b.astype(jnp.float32).reshape(H, 128)
    zp_1d = jnp.zeros_like(kk_p)
    param_packed = jnp.stack([kk_p, ka_p, rk_p, lnw_p, lnb_p, zp_1d, zp_1d, zp_1d], axis=1)

    ones_128, eye_128 = _get_invariant_vmem_ops_d128()
    out_padded, s_out = pl.pallas_call(
        functools.partial(
            _pallas_wkv7_vmem_kernel,
            T=T,
            T_pad8=T_pad8,
            head_dim=128,
            eps_gn=eps_gn,
            clamp_w=clamp_w,
        ),
        grid=(B, H),
        in_specs=[
            pl.BlockSpec((None, None, T_pad8 * 8, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((None, 8, 128), lambda b, h: (h, 0, 0)),
            pl.BlockSpec((None, None, 128, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((128, 128), lambda b, h: (0, 0)),
            pl.BlockSpec((128, 128), lambda b, h: (0, 0)),
        ],
        out_shape=(
            jax.ShapeDtypeStruct((B, H, T_pad8, 128), jnp.float32),
            jax.ShapeDtypeStruct((B, H, 128, 128), jnp.float32),
        ),
        out_specs=(
            pl.BlockSpec((None, None, T_pad8, 128), lambda b, h: (b, h, 0, 0)),
            pl.BlockSpec((None, None, 128, 128), lambda b, h: (b, h, 0, 0)),
        ),
        interpret=interpret,
    )(u_packed, param_packed, state.astype(jnp.float32), ones_128, eye_128)

    out_valid = out_padded[:, :, :T, :].transpose(0, 2, 1, 3).reshape(B, T, C)
    return out_valid.astype(orig_dtype), s_out


def _rwkv7_pallas_vmem_impl(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Fused VMEM-resident Pallas RWKV-7 core (`D = 64` 2-head-packed or `D = 128` 1-to-1, auto-detected from `state`)."""
    if eps_gn <= 0.0:
        raise ValueError(f"eps_gn must be > 0, got {eps_gn}.")
    head_dim = int(state.shape[-1])
    if head_dim == 128:
        return _rwkv7_pallas_vmem_d128_impl(
            r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state,
            eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
        )
    if head_dim != 64:
        raise ValueError(f"Unsupported head_dim={head_dim} in state shape {state.shape}; expected 64 or 128.")

    orig_dtype = r.dtype
    B, T, C = r.shape
    H = C // 64
    odd = (H % 2) == 1
    H_pad = H + 1 if odd else H
    HP = H_pad // 2
    T_pad8 = ((T + 7) // 8) * 8

    def _prep_d64(x: jax.Array) -> jax.Array:
        xp = _pad_odd_heads_3d(x, H).astype(jnp.float32).reshape(B, T, HP, 128)
        return xp if T_pad8 == T else jnp.pad(xp, ((0, 0), (0, T_pad8 - T), (0, 0), (0, 0)))

    r_p, w_p, k_p, v_p, a_p, g_p = map(_prep_d64, (r, w, k, v, a, g))
    z_p = jnp.zeros_like(r_p)
    u_packed = jnp.stack([r_p, w_p, k_p, v_p, a_p, g_p, z_p, z_p], axis=3).transpose(0, 2, 1, 3, 4).reshape(B, HP, T_pad8 * 8, 128)

    kk_p = _pad_odd_heads_1d(k_k, H, 0.0).astype(jnp.float32).reshape(HP, 128)
    ka_p = _pad_odd_heads_1d(k_a, H, 0.0).astype(jnp.float32).reshape(HP, 128)
    rk_p = _pad_odd_heads_1d(r_k, H, 0.0).astype(jnp.float32).reshape(HP, 128)
    lnw_p = _pad_odd_heads_1d(ln_x_w, H, 0.0).astype(jnp.float32).reshape(HP, 128)
    lnb_p = _pad_odd_heads_1d(ln_x_b, H, 0.0).astype(jnp.float32).reshape(HP, 128)
    zp_1d = jnp.zeros_like(kk_p)
    param_packed = jnp.stack([kk_p, ka_p, rk_p, lnw_p, lnb_p, zp_1d, zp_1d, zp_1d], axis=1)

    if odd:
        st_pad = jnp.concatenate([state.astype(jnp.float32), jnp.zeros((B, 1, 64, 64), dtype=jnp.float32)], axis=1)
    else:
        st_pad = state.astype(jnp.float32)
    s_in_packed = st_pad.reshape(B, HP, 2, 64, 64).transpose(0, 1, 3, 2, 4).reshape(B, HP, 64, 128)

    b_128, e_both = _get_invariant_vmem_ops_d64()
    out_padded, s_out_packed = pl.pallas_call(
        functools.partial(
            _pallas_wkv7_vmem_kernel,
            T=T,
            T_pad8=T_pad8,
            head_dim=64,
            eps_gn=eps_gn,
            clamp_w=clamp_w,
        ),
        grid=(B, HP),
        in_specs=[
            pl.BlockSpec((None, None, T_pad8 * 8, 128), lambda b, p: (b, p, 0, 0)),
            pl.BlockSpec((None, 8, 128), lambda b, p: (p, 0, 0)),
            pl.BlockSpec((None, None, 64, 128), lambda b, p: (b, p, 0, 0)),
            pl.BlockSpec((128, 128), lambda b, p: (0, 0)),
            pl.BlockSpec((64, 128), lambda b, p: (0, 0)),
        ],
        out_shape=(
            jax.ShapeDtypeStruct((B, HP, T_pad8, 128), jnp.float32),
            jax.ShapeDtypeStruct((B, HP, 64, 128), jnp.float32),
        ),
        out_specs=(
            pl.BlockSpec((None, None, T_pad8, 128), lambda b, p: (b, p, 0, 0)),
            pl.BlockSpec((None, None, 64, 128), lambda b, p: (b, p, 0, 0)),
        ),
        interpret=interpret,
    )(u_packed, param_packed, s_in_packed, b_128, e_both)

    out_valid = out_padded[:, :, :T, :].transpose(0, 2, 1, 3).reshape(B, T, H_pad * 64)
    if odd:
        out_valid = out_valid[:, :, :C]
    s_unpacked = s_out_packed.reshape(B, HP, 64, 2, 64).transpose(0, 1, 3, 2, 4).reshape(B, H_pad, 64, 64)
    if odd:
        s_unpacked = s_unpacked[:, :H, :, :]
    return out_valid.astype(orig_dtype), s_unpacked


@functools.partial(jax.jit, static_argnames=("eps_gn", "clamp_w", "interpret"))
def rwkv7_pallas_vmem_fused(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """JIT-compiled fused VMEM Pallas RWKV-7 core (`D = 64` or `D = 128`, auto-dispatched via `state.shape[-1]`)."""
    return _rwkv7_pallas_vmem_impl(
        r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state,
        eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
    )


@functools.partial(jax.jit, static_argnames=("eps_gn", "clamp_w", "interpret"))
def rwkv7_pallas_vmem_d128(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Explicit JIT-compiled 1-to-1 `[128, 128]` Mosaic TPU VMEM/MXU kernel for `Arkon-Zero D = 128`."""
    return _rwkv7_pallas_vmem_d128_impl(
        r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state,
        eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
    )


# ---------------------------------------------------------------------------
# 5. Exact Block-Recursive Schur Doubling Inverse on `128 x 128` MXU (with Custom VJP)
# ---------------------------------------------------------------------------
def _schur_doubling_inverse_fwd(A: jax.Array) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    """Exact `M = (I - A)^{-1}` for strictly lower-triangular `A` `[..., K, K]` (`K <= 128`)
    via `log2(K)` Block-Recursive Schur Complement Doubling (`M_{2b} = M_b + M_b @ A_{10} @ M_b`).
    """
    A_f = A.astype(jnp.float32)
    K = int(A_f.shape[-1])
    if K > 128:
        raise ValueError(f"Chunk size K={K} exceeds 128x128 TPU MXU tile limit; use chunk_size <= 128.")
    hp = lax.Precision.HIGHEST
    if K >= 2 and (K & (K - 1)) == 0:
        r_idx = jnp.arange(K, dtype=jnp.int32)
        same_2 = (r_idx[:, None] // 2) == (r_idx[None, :] // 2)
        mask_2diag = same_2 & (r_idx[:, None] > r_idx[None, :])
        M = jnp.eye(K, dtype=jnp.float32) + jnp.where(mask_2diag, A_f, 0.0)
        bs = 2
        while bs < K:
            blk_10_mask = (
                ((r_idx[:, None] // (2 * bs)) == (r_idx[None, :] // (2 * bs)))
                & (((r_idx[:, None] // bs) & 1) == 1)
                & (((r_idx[None, :] // bs) & 1) == 0)
            )
            A10 = jnp.where(blk_10_mask, A_f, 0.0)
            M = M + jnp.matmul(jnp.matmul(M, A10, precision=hp), M, precision=hp)
            bs *= 2
    elif K == 1:
        M = jnp.ones_like(A_f, dtype=jnp.float32)
    else:
        eye_b = jnp.broadcast_to(jnp.eye(K, dtype=jnp.float32), A_f.shape)
        M = lax.linalg.triangular_solve(
            jnp.eye(K, dtype=jnp.float32) - A_f,
            eye_b,
            left_side=True,
            lower=True,
            unit_diagonal=True,
            transpose_a=False,
        )
    dtype_probe = jnp.empty((0,), dtype=A.dtype)
    return M, (M, dtype_probe)


def _schur_doubling_inverse_bwd(res: Tuple[jax.Array, jax.Array], g_M: jax.Array) -> Tuple[jax.Array]:
    M, dtype_probe = res
    hp = lax.Precision.HIGHEST
    M_T = jnp.swapaxes(M, -1, -2)
    inner = jnp.matmul(g_M.astype(jnp.float32), M_T, precision=hp)
    g_A = jnp.matmul(M_T, inner, precision=hp)
    K = M.shape[-1]
    idx = jnp.arange(K, dtype=jnp.int32)
    mask_lt = idx[:, None] > idx[None, :]
    return (jnp.where(mask_lt, g_A, 0.0).astype(dtype_probe.dtype),)


@jax.custom_vjp
def exact_schur_doubling_inverse_mxu(A: jax.Array) -> jax.Array:
    """Exact `log2(K)` Block-Recursive Schur Doubling Inverse `(I - A)^{-1}` for strictly lower-triangular `A`
    (`K <= 128`) on the TPU `128 x 128` systolic MXU with custom VJP.
    """
    M, _ = _schur_doubling_inverse_fwd(A)
    return M


exact_schur_doubling_inverse_mxu.defvjp(_schur_doubling_inverse_fwd, _schur_doubling_inverse_bwd)

# Backward-compatible alias for earlier v1.x notebooks
exact_neumann_inverse_mxu = exact_schur_doubling_inverse_mxu


# ---------------------------------------------------------------------------
# 6. Standard XLA `lax.scan` Baseline & Parallel Systolic MXU Chunkwise Core (`D in {64, 128}`)
# ---------------------------------------------------------------------------
def _rwkv7_jax_scan_impl(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Standard XLA `jax.lax.scan` RWKV-7 recurrent core (`D in {64, 128}`, auto-detected from `state`)."""
    orig_dtype = r.dtype
    B, T, C_dim = r.shape
    N = int(state.shape[-1])
    H = C_dim // N
    hp = lax.Precision.HIGHEST

    r_f, w_f, k_f, v_f, a_f, g_f = (x.astype(jnp.float32) for x in (r, w, k, v, a, g))
    kk_w = k_k.astype(jnp.float32).reshape(1, C_dim)
    ka_w = k_a.astype(jnp.float32).reshape(1, C_dim)
    rk_w = r_k.astype(jnp.float32).reshape(1, H, N)
    lnw = ln_x_w.astype(jnp.float32).reshape(1, C_dim)
    lnb = ln_x_b.astype(jnp.float32).reshape(1, C_dim)

    xs = tuple(jnp.moveaxis(z, 1, 0) for z in (r_f, w_f, k_f, v_f, a_f, g_f))

    def _step(st, tok):
        rt, wt, kt, vt, at, gt = tok
        kk_raw = (kt * kk_w).reshape(B, H, N)
        kk = kk_raw * lax.rsqrt(jnp.maximum(jnp.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks = (kt * (1.0 + (at - 1.0) * ka_w)).reshape(B, H, N)
        d = _decay_from_w(wt.reshape(B, H, N), clamp_w)

        aa_f = (-kk)[..., :, None]
        bb_f = (kk * at.reshape(B, H, N))[..., None, :]
        st_new = (
            st * d[:, :, None, :]
            + jnp.matmul(jnp.matmul(st, aa_f, precision=hp), bb_f, precision=hp)
            + jnp.matmul(vt.reshape(B, H, N, 1), ks.reshape(B, H, 1, N), precision=hp)
        )
        y = jnp.matmul(st_new, rt.reshape(B, H, N, 1), precision=hp).squeeze(-1)
        mean_y = jnp.mean(y, axis=-1, keepdims=True)
        var_y = jnp.mean((y - mean_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y - mean_y) * lax.rsqrt(var_y + eps_gn)).reshape(B, C_dim) * lnw + lnb
        bonus = (jnp.sum(rt.reshape(B, H, N) * ks * rk_w, axis=-1, keepdims=True) * vt.reshape(B, H, N)).reshape(B, C_dim)
        return st_new, (y_gn + bonus) * gt

    st_final, outs = lax.scan(_step, state.astype(jnp.float32), xs)
    return jnp.moveaxis(outs, 0, 1).astype(orig_dtype), st_final


@functools.partial(jax.jit, static_argnames=("eps_gn", "clamp_w"))
def rwkv7_jax_scan_core(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """JIT-compiled XLA `jax.lax.scan` baseline (`D in {64, 128}`)."""
    return _rwkv7_jax_scan_impl(
        r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state, eps_gn=eps_gn, clamp_w=clamp_w
    )


def _rwkv7_mxu_chunkwise_impl(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    chunk_size: int = 64,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Parallel `log2(chunk_size)` Block-Recursive Schur Doubling DPLR prefill on the `128 x 128` MXU
    (`D in {64, 128}`, `K <= 128`, `T % chunk_size == 0`), with automatic `lax.cond` overflow guard
    for extreme `Liquid dt` fast-reset spans (`|G - G_mid| > 80.0`).
    """
    orig_dtype = r.dtype
    B, T, C_dim = r.shape
    N = int(state.shape[-1])
    H = C_dim // N
    if T % chunk_size != 0:
        raise ValueError(f"T={T} must be divisible by chunk_size={chunk_size}")
    if chunk_size > 128:
        raise ValueError(f"chunk_size={chunk_size} exceeds 128x128 TPU MXU tile limit.")
    n_chunks = T // chunk_size
    K = chunk_size

    w_upper = 20.0 if clamp_w is None else float(clamp_w)
    w_eff_all = jnp.minimum(w.astype(jnp.float32), w_upper)

    def _to_c(x4: jax.Array) -> jax.Array:
        return x4.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, K, N)

    g_c_probe = -jnp.exp(_to_c(w_eff_all.reshape(B, T, H, N)))
    G_c_probe = jnp.cumsum(g_c_probe, axis=-2)
    G_prev_probe = jnp.concatenate([jnp.zeros_like(G_c_probe[:, :, :, :1, :]), G_c_probe[:, :, :, :-1, :]], axis=-2)
    G_mid_probe = G_c_probe[:, :, :, K // 2 : K // 2 + 1, :]
    needs_exact_scan = jnp.any((G_prev_probe - G_mid_probe) > 75.0) | jnp.any((G_mid_probe - G_c_probe) > 75.0)

    def _scan_fallback(_):
        return _rwkv7_jax_scan_impl(
            r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state, eps_gn=eps_gn, clamp_w=clamp_w
        )

    def _mxu_fast(_):
        r_f, k_f, v_f, a_f, g_f = (x.astype(jnp.float32) for x in (r, k, v, a, g))
        kk_raw = (k_f * k_k.astype(jnp.float32).reshape(1, 1, C_dim)).reshape(B, T, H, N)
        kk = kk_raw * lax.rsqrt(jnp.maximum(jnp.sum(kk_raw * kk_raw, axis=-1, keepdims=True), 1e-12))
        ks = (k_f * (1.0 + (a_f - 1.0) * k_a.astype(jnp.float32).reshape(1, 1, C_dim))).reshape(B, T, H, N)
        aa = -kk
        bb = kk * a_f.reshape(B, T, H, N)

        r_c = _to_c(r_f.reshape(B, T, H, N))
        k_c = _to_c(ks)
        v_c = _to_c(v_f.reshape(B, T, H, N))
        a_c = _to_c(aa)
        b_c = _to_c(bb)

        # Safe clamp inside dead branch when lax.cond traces both branches
        G_c = G_c_probe
        G_prev = G_prev_probe
        G_mid = G_mid_probe
        d_rel = jnp.clip(G_c - G_mid, -80.0, 80.0)
        d_prev_rel = jnp.clip(G_prev - G_mid, -80.0, 80.0)

        exp_G = jnp.exp(G_c)
        exp_G_prev = jnp.exp(G_prev)
        exp_G_rel = jnp.exp(d_rel)
        exp_neg_G_rel = jnp.exp(-d_rel)
        exp_G_prev_rel = jnp.exp(d_prev_rel)

        idx = jnp.arange(K, dtype=jnp.int32)
        mask_le = (idx[:, None] >= idx[None, :])[None, None, None, :, :]
        mask_lt = (idx[:, None] > idx[None, :])[None, None, None, :, :]

        r_exp = r_c * exp_G
        r_rel = r_c * exp_G_rel
        a_prev_rel = a_c * exp_G_prev_rel
        k_neg_rel_t = jnp.swapaxes(k_c * exp_neg_G_rel, -1, -2)
        b_neg_rel_t = jnp.swapaxes(b_c * exp_neg_G_rel, -1, -2)

        hp = lax.Precision.HIGHEST
        A_qk = jnp.where(mask_le, jnp.matmul(r_rel, k_neg_rel_t, precision=hp), 0.0)
        A_qb = jnp.where(mask_le, jnp.matmul(r_rel, b_neg_rel_t, precision=hp), 0.0)
        A_ab = jnp.where(mask_lt, jnp.matmul(a_prev_rel, b_neg_rel_t, precision=hp), 0.0)
        A_ak = jnp.where(mask_lt, jnp.matmul(a_prev_rel, k_neg_rel_t, precision=hp), 0.0)

        M = exact_schur_doubling_inverse_mxu(A_ab)

        u_intra = jnp.matmul(M, jnp.matmul(A_ak, v_c, precision=hp), precision=hp)
        w_state = jnp.matmul(M, exp_G_prev * a_c, precision=hp)

        S_T = jnp.swapaxes(state.astype(jnp.float32), -1, -2)
        decay_end = exp_G[:, :, :, -1, :]
        decay_to_end = jnp.exp(G_c[:, :, :, -1:, :] - G_c)

        scan_xs = tuple(
            jnp.moveaxis(z, 2, 0)
            for z in (v_c, u_intra, w_state, A_qk, A_qb, r_exp, k_c, b_c, decay_end, decay_to_end)
        )

        def _chunk_step(S_cur, xs):
            vi, ui, wi, aqk_i, aqb_i, rexp_i, ki, bi, dend_i, dto_i = xs
            v2_i = ui + jnp.matmul(wi, S_cur, precision=hp)
            o_i = (
                jnp.matmul(aqk_i, vi, precision=hp)
                + jnp.matmul(aqb_i, v2_i, precision=hp)
                + jnp.matmul(rexp_i, S_cur, precision=hp)
            )
            S_nxt = (
                S_cur * dend_i[:, :, :, None]
                + jnp.matmul(jnp.swapaxes(ki * dto_i, -1, -2), vi, precision=hp)
                + jnp.matmul(jnp.swapaxes(bi * dto_i, -1, -2), v2_i, precision=hp)
            )
            return S_nxt, o_i

        S_T_final, chunk_outs = lax.scan(_chunk_step, S_T, scan_xs)
        y = jnp.moveaxis(chunk_outs, 0, 2).reshape(B, H, T, N).transpose(0, 2, 1, 3)

        mean_y = jnp.mean(y, axis=-1, keepdims=True)
        var_y = jnp.mean((y - mean_y) ** 2, axis=-1, keepdims=True)
        y_gn = ((y - mean_y) * lax.rsqrt(var_y + eps_gn)).reshape(B, T, C_dim)
        y_gn = y_gn * ln_x_w.astype(jnp.float32).reshape(1, 1, C_dim) + ln_x_b.astype(jnp.float32).reshape(1, 1, C_dim)

        bonus = (
            jnp.sum(
                r_f.reshape(B, T, H, N) * ks * r_k.astype(jnp.float32).reshape(1, 1, H, N),
                axis=-1,
                keepdims=True,
            )
            * v_f.reshape(B, T, H, N)
        ).reshape(B, T, C_dim)
        out = (y_gn + bonus) * g_f
        return out.astype(orig_dtype), jnp.swapaxes(S_T_final, -1, -2)

    return lax.cond(needs_exact_scan, _scan_fallback, _mxu_fast, operand=None)


@functools.partial(jax.jit, static_argnames=("chunk_size", "eps_gn", "clamp_w"))
def rwkv7_mxu_chunkwise_core(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    chunk_size: int = 64,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
) -> Tuple[jax.Array, jax.Array]:
    """JIT-compiled MXU Schur-Doubling chunkwise prefill core (`D in {64, 128}`)."""
    return _rwkv7_mxu_chunkwise_impl(
        r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state,
        chunk_size=chunk_size, eps_gn=eps_gn, clamp_w=clamp_w,
    )


# ---------------------------------------------------------------------------
# 7. Unified Auto-Dispatcher (`T < chunk_size` -> Pallas VMEM, `T >= chunk_size` -> MXU Schur + Pallas Tail)
# ---------------------------------------------------------------------------
def rwkv7_tpu_att_core(
    r: jax.Array,
    w: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    g: jax.Array,
    k_k: jax.Array,
    k_a: jax.Array,
    r_k: jax.Array,
    ln_x_w: jax.Array,
    ln_x_b: jax.Array,
    state: jax.Array,
    *,
    chunk_size: int = 64,
    eps_gn: float = 64e-5,
    clamp_w: Optional[float] = None,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Dispatches `T < chunk_size` to `rwkv7_pallas_vmem_fused` and `T >= chunk_size` to
    `rwkv7_mxu_chunkwise_core` (`t_main`) + `rwkv7_pallas_vmem_fused` (`t_tail`), supporting `D in {64, 128}`.
    """
    T = int(r.shape[1])
    if T < chunk_size:
        return rwkv7_pallas_vmem_fused(
            r, w, k, v, a, g, k_k, k_a, r_k, ln_x_w, ln_x_b, state,
            eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
        )
    t_main = (T // chunk_size) * chunk_size
    t_tail = T - t_main
    out_main, st_mid = rwkv7_mxu_chunkwise_core(
        r[:, :t_main], w[:, :t_main], k[:, :t_main], v[:, :t_main], a[:, :t_main], g[:, :t_main],
        k_k, k_a, r_k, ln_x_w, ln_x_b, state,
        chunk_size=chunk_size, eps_gn=eps_gn, clamp_w=clamp_w,
    )
    if t_tail == 0:
        return out_main, st_mid
    out_tail, st_end = rwkv7_pallas_vmem_fused(
        r[:, t_main:], w[:, t_main:], k[:, t_main:], v[:, t_main:], a[:, t_main:], g[:, t_main:],
        k_k, k_a, r_k, ln_x_w, ln_x_b, st_mid,
        eps_gn=eps_gn, clamp_w=clamp_w, interpret=interpret,
    )
    return jnp.concatenate([out_main, out_tail], axis=1), st_end


# ---------------------------------------------------------------------------
# 8. Optional PyTorch/XLA (`TorchTPU`) Bridge via `make_kernel_from_pallas`
# ---------------------------------------------------------------------------
def make_torchtpu_pallas_op(
    eps_gn: float = 64e-5,
    head_dim: int = 64,
    clamp_w: Optional[float] = None,
):
    """Wraps `_pallas_zero_repack_aligned_f32` (`D in {64, 128}`, `1 <= T <= 16`) as a PyTorch/XLA (`TorchTPU`) op."""
    import torch
    import torch.nn.functional as F_pt
    from torch_xla.experimental.custom_kernel import make_kernel_from_pallas

    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128, got {head_dim}.")
    op_a_np = _B_128_NP if head_dim == 64 else _ONES_128_NP
    op_b_np = _E_BOTH_NP if head_dim == 64 else _EYE_128_NP
    op_cache: dict[Tuple[int, int], Any] = {}
    const_cache: dict[Any, Tuple[Any, Any]] = {}

    def _get_op(T_valid: int, T_pad: int):
        key = (T_valid, T_pad)
        if key not in op_cache:
            pure_pallas_fn = functools.partial(
                _pallas_zero_repack_aligned_f32,
                T_valid=T_valid,
                head_dim=head_dim,
                eps_gn=eps_gn,
                clamp_w=clamp_w,
                interpret=False,
            )

            def _shape_fn(r, w, k, v, a, g, param_packed, state_packed, opa, opb):
                return [(r.shape, torch.float32), (state_packed.shape, torch.float32)]

            op_cache[key] = make_kernel_from_pallas(pure_pallas_fn, _shape_fn)
        return op_cache[key]

    def _call(r, w, k, v, a, g, param_packed, state_packed):
        orig_dtype = r.dtype
        _, T, C = r.shape
        if C % 128 != 0 or not (1 <= T <= 16):
            raise ValueError(f"TorchTPU Pallas op requires C % 128 == 0 and 1 <= T <= 16, got T={T}, C={C}.")
        T_pad = 1 if T == 1 else ((T + 7) // 8) * 8

        def _prep(x):
            xf = x.to(torch.float32)
            return xf if T_pad == T else F_pt.pad(xf, (0, 0, 0, T_pad - T))

        dev = r.device
        if dev not in const_cache:
            const_cache[dev] = (
                torch.from_numpy(op_a_np).to(dev),
                torch.from_numpy(op_b_np).to(dev),
            )
        opa_t, opb_t = const_cache[dev]
        op = _get_op(T, T_pad)
        out_pad, s_out = op(
            _prep(r), _prep(w), _prep(k), _prep(v), _prep(a), _prep(g),
            param_packed.to(torch.float32), state_packed.to(torch.float32), opa_t, opb_t,
        )
        out_valid = out_pad[:, :T, :] if T_pad != T else out_pad
        return out_valid.to(orig_dtype), s_out

    return _call
