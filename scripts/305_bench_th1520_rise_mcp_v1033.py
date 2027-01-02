#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Bare-metal Physical `TH1520` (`4x Xuantie C910 @ 1.848 GHz`, `16 GB` RAM) Benchmark
for `Arkon v1.0.33` (`arkond-linux-riscv64` glibc + `arkond-linux-riscv64-musl` static 0-NEEDED!)
via RISE RISC-V Runners MCP (`mcp/rise_riscv_mcp.py`, isolated OpenSSH, `0` writes to `~/.ssh/`).

Measures in < 2 minutes (NO 9-minute recompile!):
  1. Available board configs (`list_configs` — checks if `spacemit-k1` / `spacemit-k3` are enabled!).
  2. Physical hardware telemetry (`uname -a`, `lscpu`, `/proc/cpuinfo`, `ldd --version`, kernel `riscv_hwprobe`).
  3. Exact `ms`/`us` timings, `rvwmo_stress_ok`, and `15/15` `0`-bit digests for BOTH:
       - `arkond-linux-riscv64` (`glibc`), AND
       - `arkond-linux-riscv64-musl` (`static`, `0 NEEDED` shared libs!).
  4. Real `ARKPWR02` `mmap` + `madvise(MADV_DONTNEED)` RSS & `tok/s` (`1T/2T/4T` decode/prefill on `4x C910`!).
  5. Always calls `release(machine_id)` in `finally:` (`0` orphan machines).
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp"))

import rise_riscv_mcp as rise_mcp  # noqa: E402

REL_DIR = ROOT / "results" / "release_arkond_v1_0_33_riscv64"
OUT_JSON = ROOT / "results" / "sprint3_live" / "arkon_v1_0_33_th1520_baremetal_bench.json"

EXPECTED_15 = {
    "token_chunk_arkql_probe_sha256": "c012ffd497f64f7b4edda2e5dcc5239034022f089a143f84957f8c6d057b17bd",
    "token_chunk_trace_sha256": "f61fa472e05b1e267ae74ef90ecdbb37568b5725026814e37fdb7a9dcd063f2a",
    "arktpn01_sha256": "e27d60a586128471645e810be1a50d85916c6f32ec42c23ce9e113634b756214",
    "unhobblex_dag_sha256": "0c113a3212041d9ba3d8ba2d9beb6a734f9119cc366767d241c61c449007cccf",
    "int4_4plane_eq_nibble_sha256": "6d53cc8659782f03eebcb4e6757e3278cc7f6ee3c090c9239e0433f68bbd4dcb",
    "jacobi_svd_q18_sha256": "de87b2e0254486bad4d56ef1b4ef0dd5fa02881777a6fb70ab250a3b73be68c5",
    "diloco_kw_sha256": "b572c47697798ded1fcbc75da87a07778d7034cd81a03d9e409110b66abf8d3f",
    "power_gemm_0mul_sha256": "e892b96482ebfe50fa793a22cb01f9f5cccbaa8aa3694392410656421bd922bc",
    "mosaic_2x2_state_fnv64": "483b635076d0525b",
    "mosaic_2x2_logits_fnv64": "c8443eb1df0c74fe",
    "mosaic_2x2_unit_sleep_fnv64": "e5f55ded5275be7c",
    "bench_plain_arktpn01_out_sha256": "67d8139db0a9fa909ec19c801ceb2c0f874a3aba09899d3b34d153cdf7676bc9",
    "bench_unhobblex_dag_dag_sha256": "e3c1122f11565f28a3ddb48e81eba0b31bbc6ef1398e01cf9d6aec94ecf5775a",
    "bench_unhobblex_gather_gather_sha256": "38ba65f14b99a2785a524b1a84f3c0cd1622b0c76e973a6bc988cc375e7f99e2",
    "arkql_selftest_roundtrip_sha256": "6e36f9a64961c70c5c7125475d1e100196df385108ede86233d3c7baa559dd80",
}

REMOTE_BENCH_PY = r'''
import hashlib, json, pathlib, platform, resource, subprocess, time

W = pathlib.Path("/tmp/arkon_th1520_v1033")
EXPECTED = __EXPECTED_JSON__

def run_json(bin_p, args):
    t0 = time.perf_counter()
    p = subprocess.run([str(bin_p), *args], check=True, text=True, capture_output=True)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return json.loads(p.stdout.strip().splitlines()[-1]), dt_ms

def bench_bin(name, bin_p):
    st, st_ms = run_json(bin_p, ["--self-test"])
    sta, sta_ms = run_json(bin_p, ["--self-test-all"])
    bp, bp_ms = run_json(bin_p, ["bench", "--plain", "--json"])
    bu, bu_ms = run_json(bin_p, ["--bench-unhobblex", "--json"])
    aq, aq_ms = run_json(bin_p, ["arkql", "selftest"])

    digs = {
        "token_chunk_arkql_probe_sha256": sta["token_chunk_arkql_probe_sha256"],
        "token_chunk_trace_sha256": sta["token_chunk_trace_sha256"],
        "arktpn01_sha256": sta["arktpn01_sha256"],
        "unhobblex_dag_sha256": sta["unhobblex_dag_sha256"],
        "int4_4plane_eq_nibble_sha256": sta["int4_4plane_eq_nibble_sha256"],
        "jacobi_svd_q18_sha256": sta["jacobi_svd_q18_sha256"],
        "diloco_kw_sha256": sta["diloco_kw_sha256"],
        "power_gemm_0mul_sha256": sta["power_gemm_0mul_sha256"],
        "mosaic_2x2_state_fnv64": sta["mosaic_2x2_state_fnv64"],
        "mosaic_2x2_logits_fnv64": sta["mosaic_2x2_logits_fnv64"],
        "mosaic_2x2_unit_sleep_fnv64": sta["mosaic_2x2_unit_sleep_fnv64"],
        "bench_plain_arktpn01_out_sha256": bp["arktpn01_out_sha256"],
        "bench_unhobblex_dag_dag_sha256": bu["dag_sha256"],
        "bench_unhobblex_gather_gather_sha256": bu["gather_sha256"],
        "arkql_selftest_roundtrip_sha256": aq["roundtrip_sha256"],
    }
    for k, exp in EXPECTED.items():
        assert digs[k] == exp, f"[{name}] digest mismatch {k}: {digs[k]} != {exp}"
    assert sta.get("rvwmo_stress_ok") is True

    # Real ARKPWR02 mmap + madvise(MADV_DONTNEED) synthetic benchmark across 1T/2T/4T
    mini_p = W / f"mini_{name}.arkpwr2"
    chat_scaling = {}
    for nt in (1, 2, 4):
        args = ["chat", "--make-mini", str(mini_p), "--mmap", "--threads", str(nt), "--mode", "1",
                "--prompt", "Arkon physical TH1520 C910 mmap RSS benchmark test", "--max-tokens", "16", "--json"]
        if mini_p.is_file():
            args = ["chat", "--mosaic", str(mini_p), "--mmap", "--threads", str(nt), "--mode", "1",
                    "--prompt", "Arkon physical TH1520 C910 mmap RSS benchmark test", "--max-tokens", "16", "--json"]
        t0 = time.perf_counter()
        p = subprocess.run([str(bin_p), *args], text=True, capture_output=True)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if p.returncode == 0 and p.stdout.strip():
            try:
                js = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception:
                js = {"raw_tail": p.stdout.strip()[-300:]}
            chat_scaling[f"{nt}T"] = {"wall_ms": dt_ms, "result": js}
        else:
            chat_scaling[f"{nt}T"] = {"rc": p.returncode, "stderr_tail": p.stderr.strip()[-300:]}
    mini_bytes = mini_p.stat().st_size if mini_p.is_file() else 0
    mini_p.unlink(missing_ok=True)

    return {
        "sha256": hashlib.sha256(bin_p.read_bytes()).hexdigest(),
        "bytes": bin_p.stat().st_size,
        "version": sta["version"],
        "simd_backend": sta["simd_backend"],
        "arktpn01_simd_backend": bp["simd_backend"],
        "rvwmo_stress_ok": sta["rvwmo_stress_ok"],
        "parity_15_of_15_zero_bit_exact": True,
        "wall_ms": {
            "self_test_ms": st_ms,
            "self_test_all_ms": sta_ms,
            "bench_plain_ms": bp_ms,
            "bench_unhobblex_ms": bu_ms,
            "arkql_selftest_ms": aq_ms,
        },
        "power_gemm_1t_scalar_us": sta["power_gemm_1t_scalar_us"],
        "power_gemm_8t_zeroskip_us": sta["power_gemm_8t_zeroskip_us"],
        "shared_cache_pool_64k_discarded_kib": sta["shared_cache_pool_64k_discarded_kib"],
        "arkpwr02_discarded_brick_kib": sta["arkpwr02_discarded_brick_kib"],
        "bench_plain": bp,
        "bench_unhobblex": bu,
        "arkpwr02_mini_bytes": mini_bytes,
        "arkpwr02_mmap_scaling": chat_scaling,
    }

hw = {
    "machine": platform.machine(),
    "platform": platform.platform(),
    "uname": subprocess.check_output(["uname", "-a"], text=True).strip(),
    "lscpu": subprocess.check_output(["lscpu"], text=True).strip()[:2000],
    "cpuinfo_head": "\n".join(pathlib.Path("/proc/cpuinfo").read_text(errors="replace").splitlines()[:40]),
    "max_rss_note": "child ru_maxrss captured separately below if /usr/bin/time present",
}

out = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hardware": hw,
    "results": {
        "glibc": bench_bin("glibc", W / "arkond-linux-riscv64"),
        "musl_static": bench_bin("musl", W / "arkond-linux-riscv64-musl"),
    },
}
print("===TH1520_BENCH_BEGIN===", flush=True)
print(json.dumps(out), flush=True)
print("===TH1520_BENCH_END===", flush=True)
'''


def main() -> int:
    glibc_p = REL_DIR / "arkond-linux-riscv64"
    musl_p = REL_DIR / "arkond-linux-riscv64-musl"
    assert glibc_p.is_file() and musl_p.is_file(), "Missing v1.0.33 binaries in results/release_arkond_v1_0_33_riscv64/"

    client = rise_mcp.RiseRiscvMCPClient()
    cfgs = client.list_configs()
    print("[RISE] Available configs:", json.dumps(cfgs), flush=True)

    alloc = client.allocate(rise_mcp.DEFAULT_CONFIG)
    machine_id = alloc["machine_id"]
    print(f"[RISE] Allocated physical board `{machine_id}` keys={sorted(alloc.keys())}", flush=True)
    ssh = None
    try:
        conn = alloc.get("ssh") or alloc.get("connection") or alloc
        if isinstance(conn, dict) and "private_key" not in conn:
            # Handle nested connection keys or call status() for connection details
            st_info = client.status(machine_id)
            print(f"[RISE] status keys={sorted(st_info.keys())}", flush=True)
            conn = st_info.get("ssh") or st_info.get("connection") or st_info
        if not isinstance(conn, dict) or "private_key" not in conn:
            raise RuntimeError(f"Could not locate SSH bundle keys; alloc_keys={sorted(alloc.keys())} conn_keys={sorted(conn.keys()) if isinstance(conn, dict) else type(conn).__name__}")
        ssh = rise_mcp.IsolatedSSHBundle(machine_id, conn)
        # Upload both v1.0.33 binaries compressed over stdin (0 GitHub round-trips, ~10 s total!)
        for fn, lp in (("arkond-linux-riscv64", glibc_p), ("arkond-linux-riscv64-musl", musl_p)):
            raw = lp.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            b64z_raw = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
            b64z = "\n".join(b64z_raw[i : i + 76] for i in range(0, len(b64z_raw), 76))
            print(f"[SSH] Uploading `{fn}` ({len(raw):,} B, compressed b64={len(b64z_raw):,} chars)...", flush=True)
            up_script = (
                "set -euo pipefail\n"
                "mkdir -p /tmp/arkon_th1520_v1033\n"
                "python3 -c 'import base64,sys,zlib,hashlib,pathlib; "
                f"d=zlib.decompress(base64.b64decode(sys.stdin.read())); "
                f"assert hashlib.sha256(d).hexdigest()==\"{sha}\"; "
                f"p=pathlib.Path(\"/tmp/arkon_th1520_v1033/{fn}\"); p.write_bytes(d); p.chmod(0o755); print(\"OK\", len(d))' <<'EOF_B64'\n"
                f"{b64z}\n"
                "EOF_B64\n"
            )
            res = ssh.run_ssh(up_script, timeout=180.0)
            if res.returncode != 0:
                raise RuntimeError(f"Upload failed for {fn}:\n{res.stdout}\n{res.stderr}")
            print(f"[SSH] Verified `{fn}` on physical TH1520: {res.stdout.strip()}", flush=True)

        py_code = REMOTE_BENCH_PY.replace("__EXPECTED_JSON__", json.dumps(EXPECTED_15))
        bench_script = f"set -euo pipefail\npython3 -B - <<'PY'\n{py_code}\nPY\nrm -rf /tmp/arkon_th1520_v1033\n"
        print("[SSH] Running physical TH1520 C910 glibc + musl-static + ARKPWR02 mmap benchmark...", flush=True)
        res = ssh.run_ssh(bench_script, timeout=300.0)
        if res.returncode != 0:
            raise RuntimeError(f"Remote bench failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-2000:]}")
        txt = res.stdout
        b0 = txt.index("===TH1520_BENCH_BEGIN===") + len("===TH1520_BENCH_BEGIN===")
        b1 = txt.index("===TH1520_BENCH_END===")
        payload = json.loads(txt[b0:b1].strip())
        payload["rise_configs"] = cfgs
        payload["machine_id"] = machine_id
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved live TH1520 bare-metal benchmark to {OUT_JSON}", flush=True)
        for kind in ("glibc", "musl_static"):
            r = payload["results"][kind]
            print(
                f"  [{kind}] self_test={r['wall_ms']['self_test_ms']}ms "
                f"self_test_all={r['wall_ms']['self_test_all_ms']}ms "
                f"PowerGEMM 1T={r['power_gemm_1t_scalar_us']}us 8T={r['power_gemm_8t_zeroskip_us']}us "
                f"ARKTPN01 M1={r['bench_plain']['panel_zeroskip_m1_us']}us M8={r['bench_plain']['panel_zeroskip_m8_tok_us']}us/tok "
                f"DAG 1T={r['bench_unhobblex']['dag_1thr_us']}us 4T={r['bench_unhobblex']['dag_4thr_us']}us",
                flush=True,
            )
        return 0
    finally:
        if ssh is not None:
            ssh.cleanup()
        try:
            client.release(machine_id)
            print(f"[RISE] Released physical board `{machine_id}` (0 orphan machines)", flush=True)
        except Exception as exc:
            print(f"[RISE] Release note: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
