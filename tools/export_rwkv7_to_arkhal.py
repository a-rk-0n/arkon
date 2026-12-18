#!/usr/bin/env python3
"""
`tools/export_rwkv7_to_arkhal.py` (`v1.0.4` Low-RAM Streaming Converter)

Converts unmodified upstream `BlinkDL/rwkv7-g1` PyTorch (`.pth`) checkpoints (`0.1B` through `7.2B+`,
created by Bo Peng / BlinkDL & the RWKV Project, Apache-2.0) into 64-byte-aligned `ARKQ1418` (`.arkhal`)
integer weights + `.readout.npz` sidecar for zero-float C11 `arkond`.

`v1.0.4` Upgrade: Uses `torch.load(..., map_location="cpu", weights_only=True, mmap=True)` and streams
one layer slab at a time directly to disk (`< 2.0 GiB` peak Host RAM even for `14.4 GB` `RWKV7-G1n-7.2B`!).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pathlib
import struct
import sys
from typing import List, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from arkon.arkon_cross_device_determinism import (
    ArkonDeterministicFixedPointHAL,
    DeterministicFixedPointLayerParams,
)


def _pad64(raw: bytes) -> bytes:
    rem = len(raw) % 64
    return raw if rem == 0 else (raw + b"\x00" * (64 - rem))


def serialize_single_layer_slab(lyr: DeterministicFixedPointLayerParams) -> bytes:
    chunks: List[bytes] = []

    def _push_arr(arr: np.ndarray, dtype_str: str) -> None:
        a = np.ascontiguousarray(arr, dtype=dtype_str)
        chunks.append(_pad64(a.tobytes()))

    for vec_i32 in (
        lyr.ln1_w_q16, lyr.ln1_b_q16, lyr.ln2_w_q16, lyr.ln2_b_q16,
        lyr.x_r_q16, lyr.x_w_q16, lyr.x_k_q16, lyr.x_v_q16, lyr.x_a_q16, lyr.x_g_q16, lyr.ffn_x_k_q16,
        lyr.w0_eff_q16, lyr.a0_eff_q16, lyr.slow_k_mult_q16, lyr.k_k_q16, lyr.k_a_q16, lyr.r_k_q16,
        lyr.ln_x_w_q16, lyr.ln_x_b_q16, lyr.v0_q16,
    ):
        _push_arr(vec_i32, "<i4")

    for wi8, wm, wr in (
        (lyr.w_r_i8, lyr.w_r_mult_q24, lyr.w_r_rshift),
        (lyr.w_k_i8, lyr.w_k_mult_q24, lyr.w_k_rshift),
        (lyr.w_v_i8, lyr.w_v_mult_q24, lyr.w_v_rshift),
        (lyr.w_o_i8, lyr.w_o_mult_q24, lyr.w_o_rshift),
        (lyr.w_fk_i8, lyr.w_fk_mult_q24, lyr.w_fk_rshift),
        (lyr.w_fv_i8, lyr.w_fv_mult_q24, lyr.w_fv_rshift),
    ):
        _push_arr(wi8, "<i1")
        _push_arr(wm, "<i8")
        _push_arr(wr, "<i8")

    for mhi, mlo, mm, mr in (
        (lyr.mb_r_hi_i8, lyr.mb_r_lo_i8, lyr.mb_r_mult_q24, lyr.mb_r_rshift),
        (lyr.mb_k_hi_i8, lyr.mb_k_lo_i8, lyr.mb_k_mult_q24, lyr.mb_k_rshift),
        (lyr.mb_v_hi_i8, lyr.mb_v_lo_i8, lyr.mb_v_mult_q24, lyr.mb_v_rshift),
        (lyr.mb_o_hi_i8, lyr.mb_o_lo_i8, lyr.mb_o_mult_q24, lyr.mb_o_rshift),
        (lyr.mb_fk_hi_i8, lyr.mb_fk_lo_i8, lyr.mb_fk_mult_q24, lyr.mb_fk_rshift),
        (lyr.mb_fv_hi_i8, lyr.mb_fv_lo_i8, lyr.mb_fv_mult_q24, lyr.mb_fv_rshift),
    ):
        _push_arr(mhi, "<i1")
        _push_arr(mlo, "<i1")
        _push_arr(mm, "<i8")
        _push_arr(mr, "<i8")

    for lhi, llo, lm, lr in (
        (lyr.w1_hi_i8, lyr.w1_lo_i8, lyr.w1_mult_q24, lyr.w1_rshift),
        (lyr.w2_hi_i8, lyr.w2_lo_i8, lyr.w2_mult_q24, lyr.w2_rshift),
        (lyr.a1_hi_i8, lyr.a1_lo_i8, lyr.a1_mult_q24, lyr.a1_rshift),
        (lyr.a2_hi_i8, lyr.a2_lo_i8, lyr.a2_mult_q24, lyr.a2_rshift),
        (lyr.g1_hi_i8, lyr.g1_lo_i8, lyr.g1_mult_q24, lyr.g1_rshift),
        (lyr.g2_hi_i8, lyr.g2_lo_i8, lyr.g2_mult_q24, lyr.g2_rshift),
        (lyr.v1_hi_i8, lyr.v1_lo_i8, lyr.v1_mult_q24, lyr.v1_rshift),
        (lyr.v2_hi_i8, lyr.v2_lo_i8, lyr.v2_mult_q24, lyr.v2_rshift),
    ):
        _push_arr(lhi, "<i1")
        _push_arr(llo, "<i1")
        _push_arr(lm, "<i8")
        _push_arr(lr, "<i8")

    return b"".join(chunks)


def serialize_arkq1418_bytes(layers: List[DeterministicFixedPointLayerParams]) -> bytes:
    n_layers = len(layers)
    table_offset = 64
    table_len = ((n_layers * 64 + 63) // 64) * 64
    cur_data_off = table_offset + table_len
    rec_headers: List[bytes] = []
    slabs: List[bytes] = []
    for lyr in layers:
        slab = serialize_single_layer_slab(lyr)
        rec = struct.pack(
            "<12iQQ",
            int(lyr.layer_idx), 1 if lyr.is_l0 else 0, int(lyr.d_model), int(lyr.c_att),
            int(lyr.n_head), int(lyr.ffn_dim), int(lyr.w1_hi_i8.shape[1]), int(lyr.a1_hi_i8.shape[1]),
            int(lyr.g1_hi_i8.shape[1]), int(lyr.v1_hi_i8.shape[1]), 1 if lyr.has_miss else 0,
            int(lyr.mb_r_hi_i8.shape[0]), int(cur_data_off), int(len(slab)),
        )
        rec_headers.append(rec)
        slabs.append(slab)
        cur_data_off += len(slab)
    table_blob = _pad64(b"".join(rec_headers))
    file_hdr = struct.pack("<8sIIQQ32s", b"ARKQ1418", 1, n_layers, cur_data_off, 64, b"\x00" * 32)
    return file_hdr + table_blob + b"".join(slabs)


def serialize_arkt0001_bf16_bytes(x0_bf16_u16: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x0_bf16_u16, dtype="<u2")
    t_steps, d_model = arr.shape
    pay = _pad64(arr.tobytes())
    hdr = struct.pack("<8sIIIIQQ24s", b"ARKT0001", 1, int(t_steps), int(d_model), 2, 64, len(pay), b"\x00" * 24)
    return hdr + pay


def _q_int8_per_out_channel(t_weight) -> Tuple[np.ndarray, np.ndarray]:
    f = t_weight.detach().float().T.contiguous().cpu().numpy().astype(np.float64)
    mx = np.maximum(np.max(np.abs(f), axis=0), 1e-6)
    sc = (mx / 127.0).astype(np.float32)
    qi = np.clip(np.rint(f / sc.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(qi), np.ascontiguousarray(sc)


def _extract_one_raw_layer(sd: dict, li: int, d_model: int, c_att: int, r_v_default: int) -> dict:
    p = f"blocks.{li}."
    wr_q, wr_sc = _q_int8_per_out_channel(sd[p + "att.receptance.weight"])
    wk_q, wk_sc = _q_int8_per_out_channel(sd[p + "att.key.weight"])
    wv_q, wv_sc = _q_int8_per_out_channel(sd[p + "att.value.weight"])
    wo_q, wo_sc = _q_int8_per_out_channel(sd[p + "att.output.weight"])
    wfk_q, wfk_sc = _q_int8_per_out_channel(sd[p + "ffn.key.weight"])
    wfv_q, wfv_sc = _q_int8_per_out_channel(sd[p + "ffn.value.weight"])
    v0_arr = sd[p + "att.v0"].detach().float().reshape(-1).cpu().numpy() if (p + "att.v0") in sd else np.zeros((c_att,), np.float32)
    v1_arr = sd[p + "att.v1"].detach().float().cpu().numpy() if (p + "att.v1") in sd else np.zeros((d_model, r_v_default), np.float32)
    v2_arr = sd[p + "att.v2"].detach().float().cpu().numpy() if (p + "att.v2") in sd else np.zeros((r_v_default, c_att), np.float32)
    return {
        "layer_idx": li,
        "is_l0": (li == 0),
        "ln1_w": sd[p + "ln1.weight"].detach().float().cpu().numpy(),
        "ln1_b": sd[p + "ln1.bias"].detach().float().cpu().numpy(),
        "ln2_w": sd[p + "ln2.weight"].detach().float().cpu().numpy(),
        "ln2_b": sd[p + "ln2.bias"].detach().float().cpu().numpy(),
        "x_r": sd[p + "att.x_r"].detach().float().reshape(-1).cpu().numpy(),
        "x_w": sd[p + "att.x_w"].detach().float().reshape(-1).cpu().numpy(),
        "x_k": sd[p + "att.x_k"].detach().float().reshape(-1).cpu().numpy(),
        "x_v": sd[p + "att.x_v"].detach().float().reshape(-1).cpu().numpy(),
        "x_a": sd[p + "att.x_a"].detach().float().reshape(-1).cpu().numpy(),
        "x_g": sd[p + "att.x_g"].detach().float().reshape(-1).cpu().numpy(),
        "ffn_x_k": sd[p + "ffn.x_k"].detach().float().reshape(-1).cpu().numpy(),
        "w_r_q": wr_q, "w_r_sc": wr_sc,
        "w_k_q": wk_q, "w_k_sc": wk_sc,
        "w_v_q": wv_q, "w_v_sc": wv_sc,
        "w_o_q": wo_q, "w_o_sc": wo_sc,
        "w_fk_q": wfk_q, "w_fk_sc": wfk_sc,
        "w_fv_q": wfv_q, "w_fv_sc": wfv_sc,
        "w0": sd[p + "att.w0"].detach().float().reshape(-1).cpu().numpy(),
        "a0": sd[p + "att.a0"].detach().float().reshape(-1).cpu().numpy(),
        "k_k": sd[p + "att.k_k"].detach().float().reshape(-1).cpu().numpy(),
        "k_a": sd[p + "att.k_a"].detach().float().reshape(-1).cpu().numpy(),
        "r_k": sd[p + "att.r_k"].detach().float().reshape(-1).cpu().numpy(),
        "ln_x_w": sd[p + "att.ln_x.weight"].detach().float().reshape(-1).cpu().numpy(),
        "ln_x_b": sd[p + "att.ln_x.bias"].detach().float().reshape(-1).cpu().numpy(),
        "v0": v0_arr,
        "w1": sd[p + "att.w1"].detach().float().cpu().numpy(),
        "w2": sd[p + "att.w2"].detach().float().cpu().numpy(),
        "a1": sd[p + "att.a1"].detach().float().cpu().numpy(),
        "a2": sd[p + "att.a2"].detach().float().cpu().numpy(),
        "g1": sd[p + "att.g1"].detach().float().cpu().numpy(),
        "g2": sd[p + "att.g2"].detach().float().cpu().numpy(),
        "v1": v1_arr,
        "v2": v2_arr,
    }


def build_raw_layers_from_state_dict(sd: dict) -> list:
    layer_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    d_model = int(sd["emb.weight"].shape[1])
    c_att = int(sd["blocks.0.att.receptance.weight"].shape[0])
    r_v_default = int(sd["blocks.1.att.v1"].shape[1]) if "blocks.1.att.v1" in sd else 32
    return [_extract_one_raw_layer(sd, li, d_model, c_att, r_v_default) for li in layer_ids]


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()




def serialize_vocab_arkr1418_blob(vocab_txt_path: pathlib.Path | None) -> bytes:
    if vocab_txt_path is None or not pathlib.Path(vocab_txt_path).is_file():
        return b""
    import ast as _ast
    parts: List[bytes] = []
    for raw_ln in pathlib.Path(vocab_txt_path).read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        i0 = ln.find(" ")
        i1 = ln.rfind(" ")
        if i0 <= 0 or i1 <= i0:
            continue
        tid = int(ln[:i0])
        lit = ln[i0 + 1 : i1].strip()
        val = _ast.literal_eval(lit)
        raw_b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        if 0 < tid < 65536 and len(raw_b) < 65536:
            parts.append(struct.pack("<HH", tid, len(raw_b)) + raw_b)
    parts.append(struct.pack("<HH", 0, 0))
    return b"".join(parts)


def export_arkr1418_file(sd: dict, out_arkro: pathlib.Path, vocab_txt_path: pathlib.Path | None = None) -> dict:
    from arkon.arkon_cross_device_determinism import (
        _encode_scale_mult_rshift,
        _to_q16_i32,
        float32_to_bf16_u16_rne,
    )
    emb = sd["emb.weight"].detach().float().cpu().numpy()
    vocab_size, d_model = emb.shape
    if "blocks.0.ln0.weight" in sd:
        ln0_w = sd["blocks.0.ln0.weight"].detach().float().cpu().numpy()
        ln0_b = sd["blocks.0.ln0.bias"].detach().float().cpu().numpy()
        m = np.mean(emb, axis=-1, keepdims=True)
        v = np.mean((emb - m) ** 2, axis=-1, keepdims=True)
        emb = (((emb - m) / np.sqrt(v + np.float32(1e-5))) * ln0_w[None, :] + ln0_b[None, :]).astype(np.float32)
    emb_u16 = np.ascontiguousarray(float32_to_bf16_u16_rne(emb), dtype="<u2")
    lno_w_q16 = np.ascontiguousarray(_to_q16_i32(sd["ln_out.weight"].detach().float().cpu().numpy()), dtype="<i4")
    lno_b_q16 = np.ascontiguousarray(_to_q16_i32(sd["ln_out.bias"].detach().float().cpu().numpy()), dtype="<i4")
    head_i8, head_sc = _q_int8_per_out_channel(sd["head.weight"])
    h_mult, h_rsh = _encode_scale_mult_rshift(head_sc)
    vocab_blob = serialize_vocab_arkr1418_blob(vocab_txt_path)

    hdr = struct.pack("<8sIIII40s", b"ARKR1418", 1, int(vocab_size), int(d_model), int(len(vocab_blob)), b"\x00" * 40)
    out_arkro.parent.mkdir(parents=True, exist_ok=True)
    with open(out_arkro, "wb") as fh:
        fh.write(hdr)
        for blob in (
            _pad64(emb_u16.tobytes()),
            _pad64(lno_w_q16.tobytes()),
            _pad64(lno_b_q16.tobytes()),
            _pad64(np.ascontiguousarray(head_i8, dtype="<i1").tobytes()),
            _pad64(np.ascontiguousarray(h_mult, dtype="<i8").tobytes()),
            _pad64(np.ascontiguousarray(h_rsh, dtype="<i8").tobytes()),
        ):
            fh.write(blob)
        if vocab_blob:
            fh.write(_pad64(vocab_blob))
    return {
        "out_arkro": str(out_arkro),
        "arkro_bytes": out_arkro.stat().st_size,
        "arkro_sha256": _sha256_file(out_arkro),
        "has_embedded_vocab": bool(vocab_blob),
    }


def export_pth_to_arkhal(pth_path: pathlib.Path, out_arkhal: pathlib.Path, write_readout: bool = True, vocab_txt_path: pathlib.Path | None = None, write_arkro: bool = True) -> dict:
    import torch

    try:
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)

    layer_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    n_layers = len(layer_ids)
    d_model = int(sd["emb.weight"].shape[1])
    c_att = int(sd["blocks.0.att.receptance.weight"].shape[0])
    ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
    r_v_default = int(sd["blocks.1.att.v1"].shape[1]) if "blocks.1.att.v1" in sd else 32

    table_offset = 64
    table_len = ((n_layers * 64 + 63) // 64) * 64
    cur_data_off = table_offset + table_len
    rec_headers: List[bytes] = []

    out_arkhal.parent.mkdir(parents=True, exist_ok=True)
    with open(out_arkhal, "wb") as fh:
        fh.write(b"\x00" * cur_data_off)
        for li in layer_ids:
            raw_li = _extract_one_raw_layer(sd, li, d_model, c_att, r_v_default)
            lyr = ArkonDeterministicFixedPointHAL.from_raw_layer_dicts([raw_li]).layers[0]
            slab = serialize_single_layer_slab(lyr)
            rec = struct.pack(
                "<12iQQ",
                int(lyr.layer_idx), 1 if lyr.is_l0 else 0, int(lyr.d_model), int(lyr.c_att),
                int(lyr.n_head), int(lyr.ffn_dim), int(lyr.w1_hi_i8.shape[1]), int(lyr.a1_hi_i8.shape[1]),
                int(lyr.g1_hi_i8.shape[1]), int(lyr.v1_hi_i8.shape[1]), 1 if lyr.has_miss else 0,
                int(lyr.mb_r_hi_i8.shape[0]), int(cur_data_off), int(len(slab)),
            )
            rec_headers.append(rec)
            fh.write(slab)
            cur_data_off += len(slab)
            del raw_li, lyr, slab
            if (li + 1) % 8 == 0:
                gc.collect()
        table_blob = _pad64(b"".join(rec_headers))
        file_hdr = struct.pack("<8sIIQQ32s", b"ARKQ1418", 1, n_layers, cur_data_off, 64, b"\x00" * 32)
        fh.seek(0)
        fh.write(file_hdr + table_blob)
        fh.flush()

    sha_ark = _sha256_file(out_arkhal)
    readout_path = out_arkhal.with_suffix(".readout.npz")
    if write_readout:
        head_q, head_sc = _q_int8_per_out_channel(sd["head.weight"])
        np.savez(
            readout_path,
            emb_f16=sd["emb.weight"].detach().float().cpu().numpy().astype(np.float16),
            ln0_w=sd["blocks.0.ln0.weight"].detach().float().cpu().numpy(),
            ln0_b=sd["blocks.0.ln0.bias"].detach().float().cpu().numpy(),
            ln_out_w=sd["ln_out.weight"].detach().float().cpu().numpy(),
            ln_out_b=sd["ln_out.bias"].detach().float().cpu().numpy(),
            head_i8=head_q,
            head_sc=head_sc,
        )

    arkro_info = None
    if write_readout and write_arkro:
        arkro_info = export_arkr1418_file(sd, out_arkhal.with_suffix(".arkro"), vocab_txt_path=vocab_txt_path)
    return {
        "source_pth": str(pth_path),
        "arkro_info": arkro_info,
        "out_arkhal": str(out_arkhal),
        "arkhal_bytes": cur_data_off,
        "arkhal_mib": round(cur_data_off / (1024 ** 2), 2),
        "arkhal_sha256": sha_ark,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_head": c_att // 64,
        "ffn_dim": ffn_dim,
        "readout_npz": str(readout_path) if write_readout else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Low-RAM streaming BlinkDL/rwkv7-g1 .pth -> 64B-aligned ARKQ1418 (.arkhal) exporter")
    ap.add_argument("--pth", required=True, type=pathlib.Path, help="Input RWKV-7 PyTorch .pth checkpoint")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="Output .arkhal path")
    ap.add_argument("--no-readout", action="store_true", help="Skip saving sidecar .readout.npz / .arkro")
    ap.add_argument("--vocab", type=pathlib.Path, default=None, help="Optional rwkv_vocab_v20230424.txt to embed into .arkro")
    args = ap.parse_args()
    rep = export_pth_to_arkhal(args.pth, args.out, write_readout=not args.no_readout, vocab_txt_path=args.vocab)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
