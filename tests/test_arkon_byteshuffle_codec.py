#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & cross-runtime parity tests for `ARKBSH01` (`arkon_byteshuffle_codec.py`)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tpu_pallas_wkv7"))
import arkon_byteshuffle_codec as bsh  # noqa: E402

NODE_EXE = ROOT / "tools" / "node" / "node.exe"
JS_DECODER = ROOT / "tpu_pallas_wkv7" / "arkbsh01_browser_decoder.mjs"


def test_bf16_exp_split_bijective_all_65536() -> None:
    all_u16 = np.arange(65536, dtype="<u2").tobytes()
    split = bsh.bf16_exp_split(all_u16)
    restored = bsh.bf16_exp_unsplit(split)
    assert restored == all_u16


def test_byte_shuffle_roundtrip_and_odd_tail() -> None:
    rng = np.random.default_rng(42)
    for elem_size in (1, 2, 4, 8):
        for n in (1, elem_size - 1, elem_size, elem_size * 13 + 3, 4096 + 5):
            if n <= 0:
                continue
            raw = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
            sh = bsh.byte_shuffle(raw, elem_size)
            assert bsh.byte_unshuffle(sh, elem_size) == raw


def test_container_gzip_shuffle_and_bf16_split_roundtrip() -> None:
    rng = np.random.default_rng(7)
    # Realistic BF16-like weights (small Gaussian -> narrow exponent band).
    f32 = (rng.normal(0.0, 0.03, size=131072)).astype(np.float32)
    bf16_raw = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()

    blob_sh = bsh.encode_bytes(bf16_raw, elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=True, chunk_bytes=65536)
    assert bsh.decode_bytes(blob_sh) == bf16_raw
    info_sh = bsh.inspect_container(blob_sh)
    assert info_sh["num_chunks"] == 4
    assert info_sh["container_bytes"] < len(bf16_raw)

    blob_exp = bsh.encode_bytes(
        bf16_raw, elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=False, bf16_exp_split_enabled=True, chunk_bytes=65536
    )
    assert bsh.decode_bytes(blob_exp) == bf16_raw
    print(f"  [BF16 256KiB] raw={len(bf16_raw)} shuf_gz={len(blob_sh)} exp_gz={len(blob_exp)}")
    assert len(blob_exp) < len(bf16_raw)

    # Random-access seek single-chunk read (simulating HTTP Range:).
    bio = io.BytesIO(blob_exp)
    chunk_2 = bsh.decode_single_chunk_from_file(bio, 2)
    assert chunk_2 == bf16_raw[2 * 65536 : 3 * 65536]

    # Determinism check (mtime=0).
    blob_exp_2 = bsh.encode_bytes(
        bf16_raw, elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=False, bf16_exp_split_enabled=True, chunk_bytes=65536
    )
    assert blob_exp == blob_exp_2


def test_incompressible_raw_fallback_and_corruption_detection() -> None:
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=131072, dtype=np.uint8).tobytes()
    blob = bsh.encode_bytes(noise, elem_size=4, codec="gzip", level=6, chunk_bytes=65536, allow_raw_fallback=True)
    info = bsh.inspect_container(blob)
    assert info["raw_fallback_chunks"] == 2
    assert info["container_bytes"] == len(noise) + 64 + 2 * 24
    assert bsh.decode_bytes(blob) == noise

    # Flip 1 bit inside chunk payload -> CRC32 must catch it.
    corrupted = bytearray(blob)
    corrupted[-10] ^= 0x01
    try:
        bsh.decode_bytes(corrupted)
        raise AssertionError("expected CRC32 failure on corrupted payload")
    except ValueError as exc:
        assert "CRC32" in str(exc) or "SHA-256" in str(exc)


def test_q14_18_and_empty_and_zstd_optional() -> None:
    assert bsh.decode_bytes(bsh.encode_bytes(b"", elem_size=4, codec="gzip")) == b""
    rng = np.random.default_rng(99)
    q18 = np.rint(rng.normal(0.0, 0.25, size=65536) * (1 << 18)).astype("<i4").tobytes()
    blob = bsh.encode_bytes(q18, elem_size=4, codec="gzip", level=6, chunk_bytes=65536)
    assert bsh.decode_bytes(blob) == q18
    if bsh.has_zstd():
        zblob = bsh.encode_bytes(q18, elem_size=4, codec="zstd", level=3, chunk_bytes=65536)
        assert bsh.decode_bytes(zblob) == q18


def test_cross_runtime_python_to_node_web_api_decoder() -> None:
    if not NODE_EXE.exists():
        print("  SKIP node decoder test (tools/node/node.exe missing)")
        return
    rng = np.random.default_rng(2026)
    f32 = rng.normal(0.0, 0.04, size=100000).astype(np.float32)
    bf16_raw = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    q18_raw = np.rint(rng.normal(0.0, 0.2, size=50000) * (1 << 18)).astype("<i4").tobytes()
    noise_raw = rng.integers(0, 256, size=40000, dtype=np.uint8).tobytes()

    cases = [
        ("bf16_exp", bf16_raw, dict(elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=False, bf16_exp_split_enabled=True, chunk_bytes=32768)),
        ("q18_shuf", q18_raw, dict(elem_size=4, codec="gzip", level=6, byte_shuffle_enabled=True, chunk_bytes=32768)),
        ("noise_fallback", noise_raw, dict(elem_size=4, codec="gzip", level=6, byte_shuffle_enabled=True, chunk_bytes=16384)),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        manifest = []
        for name, raw, kw in cases:
            p = td_p / f"{name}.arkbsh"
            blob = bsh.encode_bytes(raw, **kw)
            p.write_bytes(blob)
            manifest.append({"name": name, "path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "raw_len": len(raw)})
        manifest_path = td_p / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        js_url = JS_DECODER.resolve().as_uri()
        runner = (
            f"import fs from 'node:fs';\n"
            f"import {{ decodeArkbsh01Buffer }} from {json.dumps(js_url)};\n"
            f"const items = JSON.parse(fs.readFileSync({json.dumps(str(manifest_path))}, 'utf8'));\n"
            f"for (const it of items) {{\n"
            f"  const buf = fs.readFileSync(it.path);\n"
            f"  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);\n"
            f"  const res = await decodeArkbsh01Buffer(ab, true);\n"
            f"  if (res.bytes.length !== it.raw_len) throw new Error(it.name + ': len mismatch');\n"
            f"  if (res.header.rawSha256 !== it.sha256) throw new Error(it.name + ': sha mismatch');\n"
            f"  console.log('JS_OK', it.name, res.header.numChunks, res.bytes.length, res.header.rawSha256.slice(0, 16));\n"
            f"}}\n"
        )
        proc = subprocess.run(
            [str(NODE_EXE), "--input-type=module", "-e", runner],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.startswith("JS_OK ")]
        assert len(lines) == len(cases), f"unexpected node output: {proc.stdout} {proc.stderr}"
        for ln in lines:
            print(" ", ln)


def test_auto_transform_mixed_chunks_and_sparse_fix() -> None:
    rng = np.random.default_rng(314)
    # Chunk 0: 90%-zero sparse BF16 delta (plain gzip beats shuffle)
    sp = np.zeros(32768, dtype=np.float32)
    m = rng.random(sp.size) < 0.10
    sp[m] = rng.normal(0.0, 0.01, size=int(m.sum())).astype(np.float32)
    c0 = (sp.view(np.uint32) >> 16).astype("<u2").tobytes()
    # Chunk 1: dense Gaussian BF16 (shuffle/exp-split beats plain gzip)
    c1 = (rng.normal(0.0, 0.03, size=32768).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    # Chunk 2: incompressible random bytes (raw fallback)
    c2 = rng.integers(0, 256, size=65536, dtype=np.uint8).tobytes()
    mixed = c0 + c1 + c2

    blob_auto = bsh.encode_bytes(mixed, elem_size=2, codec="gzip", level=6, auto_transform=True, chunk_bytes=65536)
    blob_shuf = bsh.encode_bytes(mixed, elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=True, chunk_bytes=65536)
    blob_plain = bsh.encode_bytes(mixed, elem_size=2, codec="gzip", level=6, byte_shuffle_enabled=False, chunk_bytes=65536)
    assert bsh.decode_bytes(blob_auto) == mixed
    assert len(blob_auto) <= min(len(blob_shuf), len(blob_plain))

    hdr = bsh.parse_header(blob_auto[: bsh.HEADER_BYTES])
    entries = bsh.parse_index(hdr, blob_auto[bsh.HEADER_BYTES : bsh.HEADER_BYTES + hdr.index_bytes])
    flags_picked = [e.chunk_flags for e in entries]
    codecs_picked = [e.chunk_codec for e in entries]
    print(f"  [AUTO] mixed flags={flags_picked} codecs={codecs_picked} auto={len(blob_auto)} shuf={len(blob_shuf)} plain={len(blob_plain)}")
    assert codecs_picked[2] == bsh.CODEC_RAW

    if NODE_EXE.exists():
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "mixed_auto.arkbsh"
            p.write_bytes(blob_auto)
            sha = hashlib.sha256(mixed).hexdigest()
            js_url = JS_DECODER.resolve().as_uri()
            runner = (
                f"import fs from 'node:fs';\n"
                f"import {{ decodeArkbsh01Buffer }} from {json.dumps(js_url)};\n"
                f"const b = fs.readFileSync({json.dumps(str(p))});\n"
                f"const res = await decodeArkbsh01Buffer(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), true);\n"
                f"if (res.header.rawSha256 !== {json.dumps(sha)}) throw new Error('sha mismatch');\n"
                f"console.log('JS_AUTO_OK', res.header.numChunks, res.bytes.length);\n"
            )
            proc = subprocess.run([str(NODE_EXE), "--input-type=module", "-e", runner], capture_output=True, text=True, check=True)
            assert "JS_AUTO_OK 3 196608" in proc.stdout


def test_http_range_206_node_fetch_chunk() -> None:
    if not NODE_EXE.exists():
        print("  SKIP HTTP 206 test (tools/node/node.exe missing)")
        return
    import http.server
    import re
    import threading

    rng = np.random.default_rng(777)
    sp = np.zeros(32768, dtype=np.float32)
    m = rng.random(sp.size) < 0.08
    sp[m] = rng.normal(0.0, 0.01, size=int(m.sum())).astype(np.float32)
    c0 = (sp.view(np.uint32) >> 16).astype("<u2").tobytes()           # 65536 B sparse
    c1 = (rng.normal(0.0, 0.03, size=32768).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()  # 65536 B dense
    c2 = rng.integers(0, 256, size=65536, dtype=np.uint8).tobytes()    # 65536 B random (raw fallback)
    c3 = rng.integers(0, 256, size=1001, dtype=np.uint8).tobytes()     # odd tail chunk
    raw = c0 + c1 + c2 + c3
    blob = bsh.encode_bytes(raw, elem_size=2, codec="gzip", level=6, auto_transform=True, chunk_bytes=65536)

    stats = {"bytes_served": 0, "status_206": 0, "requests": 0}
    lock = threading.Lock()

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            if not rng_hdr:
                self.send_response(400)
                self.end_headers()
                return
            mm = re.fullmatch(r"bytes=(\d+)-(\d+)", rng_hdr.strip())
            if not mm:
                self.send_response(416)
                self.end_headers()
                return
            start, end = int(mm.group(1)), int(mm.group(2))
            if start > end or end >= len(blob):
                self.send_response(416)
                self.end_headers()
                return
            slice_b = blob[start : end + 1]
            with lock:
                stats["bytes_served"] += len(slice_b)
                stats["status_206"] += 1
                stats["requests"] += 1
            self.send_response(206)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(len(slice_b)))
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(slice_b)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/model.arkbsh"
        js_url = JS_DECODER.resolve().as_uri()
        chunk_shas = [
            hashlib.sha256(c).hexdigest() for c in (c0, c1, c2, c3)
        ]
        runner = (
            f"import {{ fetchArkbsh01Chunk, bytesToHex }} from {json.dumps(js_url)};\n"
            f"const expected = {json.dumps(chunk_shas)};\n"
            f"for (let i = 0; i < expected.length; i++) {{\n"
            f"  const res = await fetchArkbsh01Chunk({json.dumps(url)}, i);\n"
            f"  const dig = new Uint8Array(await crypto.subtle.digest('SHA-256', res.bytes));\n"
            f"  const hex = bytesToHex(dig);\n"
            f"  if (hex !== expected[i]) throw new Error('chunk ' + i + ' sha mismatch');\n"
            f"  console.log('RANGE_OK', i, res.entry.chunkCodec, res.entry.chunkFlags, res.entry.compLen, res.bytes.length);\n"
            f"}}\n"
            f"let oor = false;\n"
            f"try {{ await fetchArkbsh01Chunk({json.dumps(url)}, 4); }} catch (e) {{ oor = e instanceof RangeError; }}\n"
            f"if (!oor) throw new Error('expected RangeError for out-of-range chunkIndex');\n"
            f"console.log('OOR_RANGE_ERROR_OK');\n"
        )
        proc = subprocess.run([str(NODE_EXE), "--input-type=module", "-e", runner], capture_output=True, text=True, check=True)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert sum(1 for ln in lines if ln.startswith("RANGE_OK ")) == 4, proc.stdout
        assert "OOR_RANGE_ERROR_OK" in lines, proc.stdout
        # Every chunk fetch uses 3 Range requests (hdr 64B + entry 24B + chunk payload);
        # plus 1 hdr fetch for the out-of-range check => 13 HTTP 206 responses total.
        assert stats["status_206"] == 13, stats
        expected_served = len(blob) + (4 * 64)
        # Actual served across all 4 chunks + 1 extra header = exact header+entry+payload sum:
        assert stats["bytes_served"] == expected_served, (stats["bytes_served"], expected_served)
        print(f"  HTTP_206_OK requests={stats['requests']} bytes_served={stats['bytes_served']} blob={len(blob)} raw={len(raw)}")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    tests = [
        test_bf16_exp_split_bijective_all_65536,
        test_byte_shuffle_roundtrip_and_odd_tail,
        test_container_gzip_shuffle_and_bf16_split_roundtrip,
        test_incompressible_raw_fallback_and_corruption_detection,
        test_q14_18_and_empty_and_zstd_optional,
        test_cross_runtime_python_to_node_web_api_decoder,
        test_auto_transform_mixed_chunks_and_sparse_fix,
        test_http_range_206_node_fetch_chunk,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED (zstd_available={bsh.has_zstd()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
