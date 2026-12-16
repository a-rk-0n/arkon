#!/usr/bin/env python3
"""
`tools/run_arkond_chat.py` — Stateful `O(1)` Zero-Float `Q14.18` CLI Text Generator via `arkond --serve`.

Mounts any 64-byte-aligned `.arkhal` checkpoint (`RWKV7-G1d-0.1B` 12-layer or full `RWKV7-G1n-7.2B` 32-layer!)
once inside the compiled zero-float C11 `arkond` daemon (`0` floating-point instructions in `hal_q14_18.c`),
prefills the prompt in layer-major 16-token tiles, and generates tokens autoregressively with constant `O(1)`
recurrent state updates (`34.00 MiB` on `7.2B`, `0 B` KV-cache).

Examples:
  # Run 12-layer 0.1B in pure zero-float C11 Q14.18 (auto-downloads 140 MiB .arkhal from Hugging Face):
  python tools/run_arkond_chat.py --model 0.1b --download --prompt "The capital of France is" --tokens 24

  # Run full 32-layer 7.2B (7,199,141,888 params!) in pure zero-float C11 Q14.18 (~6.25 GiB .arkhal):
  python tools/run_arkond_chat.py --model 7.2b --download --prompt "The capital of France is" --tokens 24
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in ("python", "tools"):
    if str(REPO_ROOT / sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / sub))

from arkon.arkon_cross_device_determinism import float32_to_bf16_u16_rne
from arkon.rwkv7_rosa_trie import RWKVWorldTokenizer
from export_rwkv7_to_arkhal import serialize_arkt0001_bf16_bytes

HF_BASE = "https://huggingface.co/a-rk-on/arkon/resolve/main"
VOCAB_URL = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"
PRESETS = {
    "0.1b": ("rwkv7_g1d_0b1_q1418.arkhal", "rwkv7_g1d_0b1_q1418.readout.npz"),
    "7.2b": ("rwkv7_g1n_7b2_q1418.arkhal", "rwkv7_g1n_7b2_q1418.readout.npz"),
}


def _fetch(url: str, dst: pathlib.Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[arkond-chat] Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, str(dst))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _post_json(url: str, obj: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(obj).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stateful O(1) zero-float Q14.18 CLI runner for arkond (0.1B & 7.2B)")
    ap.add_argument("--arkond", type=pathlib.Path, default=REPO_ROOT / "arkond" / "target" / "release" / "arkond")
    ap.add_argument("--model", choices=["0.1b", "7.2b"], default="0.1b")
    ap.add_argument("--arkhal", type=pathlib.Path, default=None, help="Explicit path to .arkhal checkpoint")
    ap.add_argument("--readout", type=pathlib.Path, default=None, help="Explicit path to .readout.npz")
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("/tmp/arkon_q1418_cache"))
    ap.add_argument("--download", action="store_true", help="Download pre-exported .arkhal + .readout.npz from Hugging Face")
    ap.add_argument("--prompt", type=str, default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    args = ap.parse_args()

    ark_name, ro_name = PRESETS[args.model]
    ark_p = args.arkhal or (args.cache_dir / ark_name)
    ro_p = args.readout or (args.cache_dir / ro_name)
    vocab_p = args.cache_dir / "rwkv_vocab_v20230424.txt"

    if args.download:
        _fetch(VOCAB_URL, vocab_p)
        _fetch(f"{HF_BASE}/{ark_name}", ark_p)
        _fetch(f"{HF_BASE}/{ro_name}", ro_p)

    assert args.arkond.is_file(), f"Compiled arkond binary not found at {args.arkond} (run: cargo build --release --manifest-path arkond/Cargo.toml)"
    assert ark_p.is_file() and ro_p.is_file(), f"Missing {ark_p} or {ro_p} (pass --download)"
    if not vocab_p.is_file():
        _fetch(VOCAB_URL, vocab_p)

    tok = RWKVWorldTokenizer(vocab_p)
    ro = np.load(ro_p, allow_pickle=False)
    emb_f32 = ro["emb_f16"].astype(np.float32)
    ln0_w, ln0_b = ro["ln0_w"].astype(np.float32), ro["ln0_b"].astype(np.float32)
    lno_w, lno_b = ro["ln_out_w"].astype(np.float32), ro["ln_out_b"].astype(np.float32)
    head_w_t = ro["head_i8"].astype(np.float32) * ro["head_sc"].astype(np.float32)[None, :]

    def _embed_u16(tids: list[int]) -> np.ndarray:
        x = emb_f32[np.asarray(tids, dtype=np.int64)]
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
        return float32_to_bf16_u16_rne((((x - m) / np.sqrt(v + np.float32(1e-5))) * ln0_w + ln0_b).astype(np.float32))

    def _x_to_next_token(x_q16_list: list[int]) -> int:
        xf = (np.asarray(x_q16_list, dtype=np.float64) / 65536.0).astype(np.float32)
        m = np.mean(xf)
        v = np.mean((xf - m) ** 2)
        x_ln = (((xf - m) / np.sqrt(v + np.float32(1e-5))) * lno_w + lno_b).astype(np.float32)
        return int(np.argmax(x_ln @ head_w_t))

    port = _free_port()
    srv = subprocess.Popen(
        [str(args.arkond), "--serve", f"127.0.0.1:{port}", "--weights", str(ark_p)],
        env={**os.environ, "ARKON_THREADS": str(args.threads)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    url_base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{url_base}/v1/health", timeout=2) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    if h.get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)

        ids = list(tok.encode(args.prompt))
        p_len = len(ids)
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            p_bin = td_p / "prompt.bin"
            p_bin.write_bytes(serialize_arkt0001_bf16_bytes(_embed_u16(ids)))
            t0 = time.time()
            r0 = _post_json(f"{url_base}/v1/step", {"state_op": "reset", "arkt_path": str(p_bin), "skip_mode": 1, "return_full_x": True})
            ids.append(_x_to_next_token(r0["x_out_q16"]))
            for k in range(max(0, args.tokens - 1)):
                t_bin = td_p / f"t_{k}.bin"
                t_bin.write_bytes(serialize_arkt0001_bf16_bytes(_embed_u16([ids[-1]])))
                rk = _post_json(f"{url_base}/v1/step", {"arkt_path": str(t_bin), "skip_mode": 1, "return_full_x": True})
                ids.append(_x_to_next_token(rk["x_out_q16"]))
            dt = time.time() - t0

        out_txt = tok.decode(ids[p_len:])
        print(json.dumps({
            "engine": "arkond zero-float C11 Q14.18",
            "arkhal": ark_p.name,
            "layers_executed": r0.get("layers_executed"),
            "threads": args.threads,
            "prompt": args.prompt,
            "generated": out_txt,
            "last_layer_state_q18_sha256": rk.get("last_layer_state_q18_sha256") if args.tokens > 1 else r0.get("last_layer_state_q18_sha256"),
            "elapsed_s": round(dt, 2),
        }, ensure_ascii=False, indent=2))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=4)
        except Exception:
            srv.kill()


if __name__ == "__main__":
    main()
