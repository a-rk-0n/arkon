#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`mojo_wkv7/export_mojow.py`

One-shot exporter converting an RWKV-7 `.pth` checkpoint (+ optional `MiSS r=64` or Woodbury `.arkplug` adapter)
into a flat 64-byte-aligned `.mojow` weight file (`q8` 8.5-bpw symmetric Group-64 `Q8_0` or `q4` 4.5-bpw
16-level signed-max Group-64 `Q4_0`) with embedded 65,536-token byte vocabulary for the 100% standalone
compiled Mojo 1.2 binary `mojo_wkv7/rwkv7_native_cpu.mojo` (0% Python & 0% PyTorch at runtime).
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import struct
from typing import BinaryIO, Dict, List, Optional

import numpy as np
import torch

MAGIC_RWK7 = 0x52574B37


def _pad64(fh: BinaryIO) -> None:
    rem = fh.tell() % 64
    if rem:
        fh.write(b"\x00" * (64 - rem))


def _write_f32(fh: BinaryIO, arr: np.ndarray) -> None:
    fh.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    _pad64(fh)


def _write_i32(fh: BinaryIO, arr: np.ndarray) -> None:
    fh.write(np.ascontiguousarray(arr, dtype=np.int32).tobytes())
    _pad64(fh)


def _write_u8(fh: BinaryIO, raw: bytes | np.ndarray) -> None:
    if isinstance(raw, np.ndarray):
        fh.write(np.ascontiguousarray(raw, dtype=np.uint8).tobytes())
    else:
        fh.write(raw)
    _pad64(fh)


def _write_q8_mat(fh: BinaryIO, mat_t: torch.Tensor) -> None:
    """Writes Group-64 symmetric `Q8_0` matrix (`8.5 bpw`): `scales[rows, cols//64]` (f32) + `q8[rows, cols]` (int8)."""
    rows, cols = mat_t.shape
    assert cols % 64 == 0, f"cols={cols} must be divisible by 64"
    ng = cols // 64
    w = mat_t.float().reshape(rows, ng, 64)
    scales = (w.abs().amax(dim=2).clamp(min=1e-7) / 127.0).contiguous()
    q8 = torch.round(w / scales.unsqueeze(2)).clamp(-127, 127).to(torch.int8).reshape(rows, cols).contiguous()
    _write_f32(fh, scales.cpu().numpy())
    fh.write(np.ascontiguousarray(q8.cpu().numpy(), dtype=np.int8).tobytes())
    _pad64(fh)


def _write_qmat(fh: BinaryIO, mat_t: torch.Tensor, qmode: int) -> None:
    if qmode == 8:
        _write_q8_mat(fh, mat_t)
        return
    assert qmode == 4, f"Unsupported qmode={qmode}"
    # Signed-Max 16-level Group-64 Q4_0 (`4.5 bpw`, exact 0.0 at q=8, full [-8..+7] grid via signed scale):
    #   scales    : [rows, n_groups] float32 -> scale = signed_argmax(w) / -8.0
    #   packed_u8 : [rows, n_groups, 32] uint8 where each 16-byte half packs lo/hi 8-lanes for SIMD16:
    #     bytes[0..7]   = q[0..7]   | (q[8..15]  << 4)
    #     bytes[8..15]  = q[16..23] | (q[24..31] << 4)
    #     bytes[16..23] = q[32..39] | (q[40..47] << 4)
    #     bytes[24..31] = q[48..55] | (q[56..63] << 4)
    rows, cols = mat_t.shape
    assert cols % 64 == 0, f"cols={cols} must be divisible by 64"
    n_groups = cols // 64
    w = mat_t.float().reshape(rows, n_groups, 64)
    idx = w.abs().argmax(dim=2, keepdim=True)
    mx = w.gather(2, idx).squeeze(2)
    scale = torch.where(mx.abs() < 1e-7, torch.full_like(mx, 1e-7), mx / -8.0).contiguous()
    q = (torch.round(w / scale.unsqueeze(2)) + 8.0).clamp(0, 15).to(torch.uint8)

    b0 = q[:, :, 0:8] | (q[:, :, 8:16] << 4)
    b1 = q[:, :, 16:24] | (q[:, :, 24:32] << 4)
    b2 = q[:, :, 32:40] | (q[:, :, 40:48] << 4)
    b3 = q[:, :, 48:56] | (q[:, :, 56:64] << 4)
    packed = torch.cat([b0, b1, b2, b3], dim=2).contiguous()

    _write_f32(fh, scale.cpu().numpy())
    _write_u8(fh, packed.cpu().numpy())


def _load_vocab_bytes_table(vocab_size: int, vocab_txt_path: Optional[pathlib.Path] = None) -> tuple[List[int], bytes]:
    """Loads RWKV World 65,536-token byte table from `vocab_txt_path`, local repo, or `rwkv` package."""
    idx2bytes: Dict[int, bytes] = {0: b""}
    candidates: List[pathlib.Path] = []
    if vocab_txt_path is not None:
        candidates.append(vocab_txt_path)
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            repo_root / "ark_fast_layer" / "Tokenizers" / "rwkv_vocab_v20230424.txt",
            repo_root / "rwkv_vocab_v20230424.txt",
            pathlib.Path("/tmp/rwkv_vocab_v20230424.txt"),
        ]
    )
    used_txt: Optional[pathlib.Path] = next((p for p in candidates if p.is_file()), None)
    if used_txt is not None:
        for line in used_txt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            p1 = line.find(" ")
            p2 = line.rfind(" ")
            if p1 <= 0 or p2 <= p1:
                continue
            tid = int(line[:p1])
            lit = line[p1 + 1 : p2]
            val = ast.literal_eval(lit)
            raw_b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            idx2bytes[tid] = raw_b
    else:
        from rwkv.utils import PIPELINE

        tok = PIPELINE(None, "rwkv_vocab_v20230424")
        t_inner = getattr(tok, "tokenizer", tok)
        idx2w = getattr(t_inner, "idx2token", None) or getattr(t_inner, "idx2word", None) or {}
        for idx in range(1, vocab_size):
            b = idx2w.get(idx, None)
            if b is None and hasattr(t_inner, "decodeBytes"):
                try:
                    b = t_inner.decodeBytes([idx])
                except Exception:
                    b = b""
            if b is None:
                b = b""
            if isinstance(b, str):
                b = b.encode("utf-8")
            idx2bytes[idx] = bytes(b)

    offsets = [0]
    raw_chunks: List[bytes] = []
    for idx in range(vocab_size):
        b = idx2bytes.get(idx, b"")
        raw_chunks.append(b)
        offsets.append(offsets[-1] + len(b))
    vocab_blob = b"".join(raw_chunks)
    assert len(vocab_blob) > 0, "Vocabulary byte table is empty!"
    return offsets, vocab_blob


def export_mojow(
    ckpt_path: pathlib.Path,
    out_mojow: pathlib.Path,
    adapter_bin: Optional[pathlib.Path] = None,
    qmode: int = 8,
    vocab_txt_path: Optional[pathlib.Path] = None,
) -> dict:
    sd = dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True))
    n_layer = max(int(k.split(".")[1]) for k in sd.keys() if k.startswith("blocks.")) + 1

    allowed_miss_subkeys = {
        "att.receptance.weight",
        "att.key.weight",
        "att.value.weight",
        "att.output.weight",
        "ffn.key.weight",
        "ffn.value.weight",
    }
    merged_cnt = 0
    if adapter_bin and adapter_bin.exists():
        ab = torch.load(str(adapter_bin), map_location="cpu", weights_only=True)
        with torch.no_grad():
            for hk, mb in ab.items():
                wk = hk.replace("base_model.model.", "").replace(".miss_block.default", "") + ".weight"
                sub_wk = ".".join(wk.split(".")[2:]) if wk.startswith("blocks.") else wk
                if wk in sd and sub_wk in allowed_miss_subkeys:
                    wt = sd[wk]
                    assert mb.shape[1] == wt.shape[0] and wt.shape[1] % mb.shape[0] == 0, (
                        f"Incompatible MiSS shape {mb.shape} for {wk} {wt.shape}"
                    )
                    dw = mb.float().transpose(0, 1).repeat(1, wt.shape[1] // mb.shape[0])
                    # Keep merged weights in exact FP32 prior to quantization (never truncate dw back to BF16!)
                    sd[wk] = wt.float() + dw
                    merged_cnt += 1
        del ab
        expected_tensors = 6 * n_layer
        if merged_cnt != expected_tensors:
            raise ValueError(
                f"Adapter {adapter_bin} matched {merged_cnt} tensors, expected exactly 6 * n_layer = {expected_tensors}"
            )

    emb = sd["emb.weight"].float()
    vocab_size, C = emb.shape
    H = C // 64
    ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
    d_w = int(sd["blocks.0.att.w1"].shape[1])
    d_a = int(sd["blocks.0.att.a1"].shape[1])
    d_v = int(sd["blocks.1.att.v1"].shape[1]) if (n_layer > 1 and "blocks.1.att.v1" in sd) else 64
    d_g = int(sd["blocks.0.att.g1"].shape[1])

    ln0_w = sd["blocks.0.ln0.weight"].float().reshape(-1).numpy() if "blocks.0.ln0.weight" in sd else np.ones(C, dtype=np.float32)
    ln0_b = sd["blocks.0.ln0.bias"].float().reshape(-1).numpy() if "blocks.0.ln0.bias" in sd else np.zeros(C, dtype=np.float32)

    offsets, vocab_blob = _load_vocab_bytes_table(vocab_size, vocab_txt_path=vocab_txt_path)

    out_mojow.parent.mkdir(parents=True, exist_ok=True)
    with open(out_mojow, "wb") as fh:
        header = [MAGIC_RWK7, qmode, n_layer, C, H, vocab_size, ffn_dim, d_w, d_a, d_v, d_g, 2, 0, 0, 0, 0]
        fh.write(struct.pack("<16i", *header))
        assert fh.tell() == 64

        # 1. Exact FP32 `ln0` + Group-64 Q8_0 Embedding (preserves RWKV-7 `ln0` outlier channels)
        _write_f32(fh, ln0_w)
        _write_f32(fh, ln0_b)
        _write_q8_mat(fh, emb)
        del emb

        # 2. Layers
        for l_idx in range(n_layer):
            p = f"blocks.{l_idx}."
            for k_vec in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"):
                _write_f32(fh, sd[p + k_vec].float().reshape(-1).numpy())
            for k_sh in ("att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g"):
                _write_f32(fh, sd[p + k_sh].float().reshape(-1).numpy())

            assert sd[p + "att.w1"].shape == (C, d_w), f"Layer {l_idx} w1={sd[p + 'att.w1'].shape} != {(C, d_w)}"
            assert sd[p + "att.a1"].shape == (C, d_a), f"Layer {l_idx} a1={sd[p + 'att.a1'].shape} != {(C, d_a)}"
            assert sd[p + "att.g1"].shape == (C, d_g), f"Layer {l_idx} g1={sd[p + 'att.g1'].shape} != {(C, d_g)}"
            _write_f32(fh, sd[p + "att.w0"].float().reshape(-1).numpy())
            _write_f32(fh, sd[p + "att.w1"].float().transpose(0, 1).contiguous().numpy())
            _write_f32(fh, sd[p + "att.w2"].float().transpose(0, 1).contiguous().numpy())

            _write_f32(fh, sd[p + "att.a0"].float().reshape(-1).numpy())
            _write_f32(fh, sd[p + "att.a1"].float().transpose(0, 1).contiguous().numpy())
            _write_f32(fh, sd[p + "att.a2"].float().transpose(0, 1).contiguous().numpy())

            _write_f32(fh, sd[p + "att.g1"].float().transpose(0, 1).contiguous().numpy())
            _write_f32(fh, sd[p + "att.g2"].float().transpose(0, 1).contiguous().numpy())

            if l_idx > 0:
                assert sd[p + "att.v1"].shape == (C, d_v), f"Layer {l_idx} v1={sd[p + 'att.v1'].shape} != {(C, d_v)}"
                _write_f32(fh, sd[p + "att.v0"].float().reshape(-1).numpy())
                _write_f32(fh, sd[p + "att.v1"].float().transpose(0, 1).contiguous().numpy())
                _write_f32(fh, sd[p + "att.v2"].float().transpose(0, 1).contiguous().numpy())

            for k_misc in ("att.k_k", "att.k_a", "att.r_k", "att.ln_x.weight", "att.ln_x.bias", "ffn.x_k"):
                _write_f32(fh, sd[p + k_misc].float().reshape(-1).numpy())

            rkv = torch.cat([sd.pop(p + "att.receptance.weight"), sd.pop(p + "att.key.weight"), sd.pop(p + "att.value.weight")], dim=0)
            _write_qmat(fh, rkv, qmode)
            del rkv
            _write_qmat(fh, sd.pop(p + "att.output.weight"), qmode)
            _write_qmat(fh, sd.pop(p + "ffn.key.weight"), qmode)
            _write_qmat(fh, sd.pop(p + "ffn.value.weight"), qmode)

        # 3. Output Head (always Q8_0 to preserve 65,536-token logit separation even when body is Q4_0)
        _write_f32(fh, sd.pop("ln_out.weight").float().reshape(-1).numpy())
        _write_f32(fh, sd.pop("ln_out.bias").float().reshape(-1).numpy())
        _write_q8_mat(fh, sd.pop("head.weight"))

        # 4. Embedded Vocabulary Table (enables zero-Python greedy World-Trie tokenization directly in Mojo!)
        _write_i32(fh, np.array(offsets, dtype=np.int32))
        _write_u8(fh, vocab_blob)

    sz_gib = round(out_mojow.stat().st_size / (1024**3), 4)
    return {
        "path": str(out_mojow),
        "qmode": qmode,
        "size_gib": sz_gib,
        "n_layer": n_layer,
        "C": C,
        "merged_adapter_tensors": merged_cnt,
    }


def encode_prompt_file(prompt_text: str, out_toks: pathlib.Path, vocab_txt_path: Optional[pathlib.Path] = None) -> int:
    offsets, vocab_blob = _load_vocab_bytes_table(65536, vocab_txt_path=vocab_txt_path)
    # Build greedy longest-match byte trie (exact RWKV World tokenizer algorithm)
    trie: Dict[int, Dict[int, int]] = {0: {}}
    tok_at: Dict[int, int] = {}
    nxt_node = 1
    for tid in range(1, len(offsets) - 1):
        b0, b1 = offsets[tid], offsets[tid + 1]
        if b1 <= b0:
            continue
        cur = 0
        for byte_v in vocab_blob[b0:b1]:
            d = trie[cur]
            if byte_v not in d:
                d[byte_v] = nxt_node
                trie[nxt_node] = {}
                nxt_node += 1
            cur = d[byte_v]
        tok_at[cur] = tid

    src = prompt_text.encode("utf-8")
    ids: List[int] = []
    pos = 0
    n = len(src)
    while pos < n:
        cur = 0
        best_id = -1
        best_end = pos
        i = pos
        while i < n:
            b = src[i]
            nxt = trie[cur].get(b)
            if nxt is None:
                break
            cur = nxt
            i += 1
            tid_hit = tok_at.get(cur)
            if tid_hit is not None:
                best_id = tid_hit
                best_end = i
        if best_id < 0:
            raise ValueError(f"Unmapped UTF-8 byte 0x{src[pos]:02x} at byte offset {pos}")
        ids.append(best_id)
        pos = best_end

    arr = np.array(ids, dtype=np.int32)
    out_toks.write_bytes(arr.tobytes())
    return len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=pathlib.Path)
    ap.add_argument("--adapter", type=pathlib.Path, default=None)
    ap.add_argument("--vocab", type=pathlib.Path, default=None)
    ap.add_argument("--qmode", type=int, default=8, choices=[4, 8])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--out-toks", type=pathlib.Path, default=None)
    args = ap.parse_args()
    info = export_mojow(args.ckpt, args.out, args.adapter, args.qmode, vocab_txt_path=args.vocab)
    if args.prompt:
        toks_dst = args.out_toks or args.out.with_suffix(".toks")
        info["prompt_tokens"] = encode_prompt_file(args.prompt, toks_dst, vocab_txt_path=args.vocab)
        info["prompt_toks_path"] = str(toks_dst)
    print(info)
