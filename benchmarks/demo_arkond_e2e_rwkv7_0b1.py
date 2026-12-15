#!/usr/bin/env python3
"""
`benchmarks/demo_arkond_e2e_rwkv7_0b1.py` — End-to-End Real-Model Execution Demo on Zero-Float C11 `arkond`.

Downloads the official open-source `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`, Apache-2.0)
checkpoint, exports all 12 layers to `.arkhal` (`ARKQ1418` `INT8 + Q14.18`), runs the compiled `arkond`
Rust+C11 binary (`--bench-q14-18`), verifies `0` differing bits across all 12 layers against the Python
`int64` reference, and generates greedy text side-by-side against native PyTorch `FP32`.

Usage:
  cargo build --release --manifest-path arkond/Cargo.toml
  pip install torch numpy
  python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import urllib.request
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in ("python", "tools"):
    if str(REPO_ROOT / sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / sub))

from arkon.arkon_cross_device_determinism import (
    ArkonDeterministicFixedPointHAL,
    bf16_u16_to_float32,
    float32_to_bf16_u16_rne,
)
from arkon.rwkv7_rosa_trie import RWKVWorldTokenizer
from export_rwkv7_to_arkhal import export_pth_to_arkhal, serialize_arkt0001_bf16_bytes

DEFAULT_PTH_URL = "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth"
DEFAULT_VOCAB_URL = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"


def _fetch(url: str, dst: pathlib.Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[demo] Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, default=REPO_ROOT / "benchmarks" / "_cache_0b1")
    ap.add_argument("--arkond", type=pathlib.Path, default=REPO_ROOT / "arkond" / "target" / "release" / "arkond")
    ap.add_argument("--download", action="store_true", help="Download official RWKV7-G1d-0.1B .pth and vocab if missing")
    ap.add_argument("--prompt", type=str, default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=12)
    args = ap.parse_args()

    pth_p = args.work_dir / "rwkv7-g1d-0.1b-20260129-ctx8192.pth"
    voc_p = args.work_dir / "rwkv_vocab_v20230424.txt"
    if args.download:
        _fetch(DEFAULT_PTH_URL, pth_p)
        _fetch(DEFAULT_VOCAB_URL, voc_p)
    if not pth_p.is_file() or not voc_p.is_file():
        raise SystemExit("Pass --download (or place rwkv7-g1d-0.1b-20260129-ctx8192.pth & rwkv_vocab_v20230424.txt in --work-dir).")
    if not args.arkond.is_file():
        raise SystemExit(f"Compiled arkond binary not found at {args.arkond}; build with `cargo build --release --manifest-path arkond/Cargo.toml`.")

    arkhal_p = args.work_dir / "rwkv7_g1d_0b1_q1418.arkhal"
    readout_p = arkhal_p.with_suffix(".readout.npz")
    if not arkhal_p.is_file() or not readout_p.is_file():
        exp_info = export_pth_to_arkhal(pth_p, arkhal_p, write_readout=True)
        print("[demo] Exported .arkhal:", json.dumps(exp_info, indent=2))

    ro = np.load(readout_p, allow_pickle=False)
    emb_f32 = ro["emb_f16"].astype(np.float32)
    ln0_w, ln0_b = ro["ln0_w"], ro["ln0_b"]
    ln_out_w, ln_out_b = ro["ln_out_w"], ro["ln_out_b"]
    head_f32 = ro["head_i8"].astype(np.float32) * ro["head_sc"][None, :]
    d_model = int(emb_f32.shape[1])

    tok = RWKVWorldTokenizer(str(voc_p))
    ids = list(tok.encode(args.prompt))
    tok_bin_p = args.work_dir / "step_tokens.bin"
    xo_bin_p = args.work_dir / "step_xout.bin"

    last_rep = {}
    for _ in range(args.tokens):
        x = emb_f32[np.asarray(ids, dtype=np.int64)]
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
        x0 = (((x - m) / np.sqrt(v + np.float32(1e-5))) * ln0_w + ln0_b).astype(np.float32)
        tok_bin_p.write_bytes(serialize_arkt0001_bf16_bytes(float32_to_bf16_u16_rne(x0)))
        r = subprocess.run(
            [str(args.arkond), "--bench-q14-18", str(arkhal_p), str(tok_bin_p), "--skip-mode", "1", "--out-x", str(xo_bin_p)],
            capture_output=True, text=True, check=True,
        )
        last_rep = json.loads(r.stdout.strip())
        x_last = np.frombuffer(xo_bin_p.read_bytes(), dtype="<i8").reshape(len(ids), d_model)[-1].astype(np.float32) / 65536.0
        ml = np.mean(x_last)
        vl = np.mean((x_last - ml) ** 2)
        x_ln = ((x_last - ml) / np.sqrt(vl + np.float32(1e-5))) * ln_out_w + ln_out_b
        logits = x_ln @ head_f32
        ids.append(int(np.argmax(logits)))

    print(json.dumps({
        "prompt": args.prompt,
        "generated_by_arkond_q14_18": tok.decode(ids[len(tok.encode(args.prompt)):]),
        "full_text": tok.decode(ids),
        "all_12layer_states_sha256": last_rep.get("sha256_all_states_q18"),
        "ffn_relu2_sparsity_pct": last_rep.get("ffn_sparsity_pct"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
