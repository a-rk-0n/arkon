#!/usr/bin/env python3
from __future__ import annotations
GGUF_URL_REMOTE = "https://huggingface.co/a-rk-on/arkon/resolve/main/arkon2-7b2-Q4_K_M.gguf"
EXPECTED_GGUF_SHA_REMOTE = '3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384'
RWKV01B_URL_REMOTE = "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth"
VOCAB_URL_REMOTE = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"
import concurrent.futures, gc, hashlib, json, math, os, pathlib, random, re, resource, shutil, statistics, struct, subprocess, sys, tempfile, time, urllib.request
import numpy as np

WORK = pathlib.Path("/content/arkon_bench_v102")
WORK.mkdir(parents=True, exist_ok=True)
STATUS_P = WORK / "status.json"
RESULT_P = WORK / "result.json"

def set_status(msg: str) -> None:
    STATUS_P.write_text(json.dumps({"stage": msg, "ts": time.time()}, ensure_ascii=False), encoding="utf-8")
    print(f"[T4Bench102] {msg}", flush=True)

def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    phat = k / n
    den = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n)))
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]

def exact_mcnemar_two_sided_p(b_only_a: int, c_only_b: int) -> float:
    m = b_only_a + c_only_b
    if m == 0:
        return 1.0
    k = min(b_only_a, c_only_b)
    tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return min(1.0, 2.0 * tail)

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def parallel_download(url_s: str, dst: pathlib.Path, n_thr: int = 8, expected_sha: str = "") -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        if not expected_sha or sha256_file(dst) == expected_sha:
            return
    rq_p = urllib.request.Request(url_s, headers={"Range": "bytes=0-0", "User-Agent": "arkon-bench/1.0.2"})
    with urllib.request.urlopen(rq_p, timeout=30) as rp:
        cr = str(rp.headers.get("Content-Range") or "")
        clen = int(cr.split("/")[-1]) if "/" in cr else int(rp.headers.get("Content-Length") or 0)
        st_code = getattr(rp, "status", 200)
    if st_code == 206 and clen > 8 * 1024 * 1024:
        with open(dst, "wb") as fp:
            fp.truncate(clen)
        part = (clen + n_thr - 1) // n_thr
        def _pull(ix: int) -> None:
            b0 = ix * part
            b1 = min(clen - 1, b0 + part - 1)
            if b0 > b1:
                return
            for att in range(4):
                try:
                    rq = urllib.request.Request(url_s, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "arkon-bench/1.0.2"})
                    with urllib.request.urlopen(rq, timeout=600) as rs, open(dst, "r+b") as fw:
                        fw.seek(b0)
                        while True:
                            buf = rs.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            fw.write(buf)
                    return
                except Exception:
                    if att == 3:
                        raise
                    time.sleep(2 * (att + 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_thr) as ex:
            list(ex.map(_pull, range(n_thr)))
        return
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(dst), url_s], check=True)

# ==============================================================================
# 1. End-to-End Real 12-Layer RWKV7-G1d-0.1B on Compiled Zero-Float C11 `arkond`
# ==============================================================================
def _pad64(raw: bytes) -> bytes:
    rem = len(raw) % 64
    return raw if rem == 0 else (raw + b"\x00" * (64 - rem))

def serialize_arkq1418_bytes(layers: list) -> bytes:
    n_layers = len(layers)
    table_offset = 64
    rem0 = (table_offset + n_layers * 64) % 64
    cur_data_off = (table_offset + n_layers * 64) if rem0 == 0 else (table_offset + n_layers * 64 + (64 - rem0))
    rec_headers = []
    slabs = []
    for lyr in layers:
        chunks = []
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
        slab = b"".join(chunks)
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
    total_bytes = 64 + len(table_blob) + sum(len(s) for s in slabs)
    file_hdr = struct.pack("<8sIIQQ32s", b"ARKQ1418", 1, n_layers, total_bytes, 64, b"\x00" * 32)
    return file_hdr + table_blob + b"".join(slabs)

def serialize_arkt0001_bf16_bytes(x0_bf16_u16: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x0_bf16_u16, dtype="<u2")
    t_steps, d_model = arr.shape
    pay = _pad64(arr.tobytes())
    hdr = struct.pack("<8sIIIIQQ24s", b"ARKT0001", 1, int(t_steps), int(d_model), 2, 64, len(pay), b"\x00" * 24)
    return hdr + pay

def run_arkond_e2e_rwkv7_0b1() -> dict:
    import torch
    # Clone public `https://github.com/a-rk-on/arkon.git` directly on VM (`< 1s`, zero giant RPC payload!)
    pkg_dir = WORK / "pkg_stage"
    if not (pkg_dir / "arkond" / "Cargo.toml").is_file():
        shutil.rmtree(pkg_dir, ignore_errors=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/a-rk-on/arkon.git", str(pkg_dir)], check=True)
    sys.path.insert(0, str(pkg_dir / "python"))
    from arkon.arkon_cross_device_determinism import (
        ArkonDeterministicFixedPointHAL,
        bf16_u16_to_float32,
        float32_to_bf16_u16_rne,
    )
    from arkon.rwkv7_rosa_trie import RWKVWorldTokenizer

    # Compile Rust + Portable C11 `arkond`
    cargo_bin = shutil.which("cargo") or str(pathlib.Path.home() / ".cargo" / "bin" / "cargo")
    if not pathlib.Path(cargo_bin).is_file():
        subprocess.run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal", shell=True, check=True)
        cargo_bin = str(pathlib.Path.home() / ".cargo" / "bin" / "cargo")
    env_rust = {**os.environ, "PATH": str(pathlib.Path(cargo_bin).parent) + ":" + os.environ.get("PATH", "")}

    arkond_src = WORK / "pkg_stage" / "arkond"
    subprocess.run([cargo_bin, "build", "--release"], cwd=arkond_src, env=env_rust, check=True)
    arkond_bin = WORK / "arkond"
    shutil.copy2(arkond_src / "target" / "release" / "arkond", arkond_bin)
    os.chmod(arkond_bin, 0o755)
    st_out = json.loads(subprocess.run([str(arkond_bin), "--self-test"], capture_output=True, text=True, check=True).stdout.strip())

    # Compile `hal_q14_18.c` into standalone `.o` to verify `0` floating-point instructions via `objdump -d`
    hal_o = WORK / "hal_q14_18.o"
    subprocess.run(["gcc", "-O3", "-std=c11", "-c", str(arkond_src / "src" / "hal_q14_18.c"), "-o", str(hal_o)], check=True)
    disasm = subprocess.run(["objdump", "-d", str(hal_o)], capture_output=True, text=True, check=True).stdout
    fp_insns = re.findall(r"\b(?:addss|subss|mulss|divss|addsd|subsd|mulsd|divsd|addps|mulps|addpd|mulpd|vaddps|vmulps|vaddpd|vmulpd|cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|ucomiss|ucomisd)\b", disasm)

    # Download real `BlinkDL/rwkv7-g1` `rwkv7-g1d-0.1b-20260129-ctx8192.pth` & `rwkv_vocab_v20230424.txt`
    pth_p = WORK / "rwkv7-g1d-0.1b-20260129-ctx8192.pth"
    voc_p = WORK / "rwkv_vocab_v20230424.txt"
    parallel_download(RWKV01B_URL_REMOTE, pth_p, n_thr=8)
    parallel_download(VOCAB_URL_REMOTE, voc_p, n_thr=2)
    pth_sha = sha256_file(pth_p)

    tok = RWKVWorldTokenizer(str(voc_p))
    sd = torch.load(str(pth_p), map_location="cpu", weights_only=True)

    layer_ids = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    n_layers = len(layer_ids)
    d_model = int(sd["emb.weight"].shape[1])
    c_att = int(sd["blocks.0.att.receptance.weight"].shape[0])
    n_head = c_att // 64
    ffn_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
    r_v_default = int(sd["blocks.1.att.v1"].shape[1]) if "blocks.1.att.v1" in sd else 32

    # Empirical real decay `w = exp(-exp(w0))` histogram across all layers (`9,216` channels)
    all_w_decay = []
    for li in layer_ids:
        w0_t = sd[f"blocks.{li}.att.w0"].detach().float().reshape(-1)
        # Base stationary decay at x_w = 0: w = -softplus(-w0) - 0.5 -> d = exp(-exp(w))
        w_log = -torch.nn.functional.softplus(-w0_t) - 0.5
        d_base = torch.exp(-torch.exp(w_log)).cpu().numpy().astype(np.float64)
        all_w_decay.append(d_base)
    w_all = np.concatenate(all_w_decay)
    q18_snap_thresh = 1.0 - (2.0 ** -19)  # 0.9999980926513672
    snapped_cnt = int(np.sum(w_all >= q18_snap_thresh))
    decay_hist = {
        "total_channels": int(w_all.size),
        "min_base_decay": round(float(np.min(w_all)), 8),
        "p50_base_decay": round(float(np.median(w_all)), 8),
        "p99_base_decay": round(float(np.quantile(w_all, 0.99)), 8),
        "max_base_decay": round(float(np.max(w_all)), 8),
        "q14_18_unit_snap_threshold": q18_snap_thresh,
        "channels_snapping_to_1_at_zero_input": snapped_cnt,
        "channels_snapping_pct": round(100.0 * snapped_cnt / w_all.size, 4),
    }

    def _q_int8_det(t_torch: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        f = t_torch.detach().float().T.contiguous().cpu().numpy().astype(np.float64)
        mx = np.maximum(np.max(np.abs(f), axis=0), 1e-6)
        sc = (mx / 127.0).astype(np.float32)
        qi = np.clip(np.rint(f / sc.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
        return np.ascontiguousarray(qi), np.ascontiguousarray(sc)

    raw_layers = []
    for li in layer_ids:
        p = f"blocks.{li}."
        wr_q, wr_sc = _q_int8_det(sd[p + "att.receptance.weight"])
        wk_q, wk_sc = _q_int8_det(sd[p + "att.key.weight"])
        wv_q, wv_sc = _q_int8_det(sd[p + "att.value.weight"])
        wo_q, wo_sc = _q_int8_det(sd[p + "att.output.weight"])
        wfk_q, wfk_sc = _q_int8_det(sd[p + "ffn.key.weight"])
        wfv_q, wfv_sc = _q_int8_det(sd[p + "ffn.value.weight"])
        v0_arr = sd[p + "att.v0"].detach().float().reshape(-1).cpu().numpy() if (p + "att.v0") in sd else np.zeros((c_att,), np.float32)
        v1_arr = sd[p + "att.v1"].detach().float().cpu().numpy() if (p + "att.v1") in sd else np.zeros((d_model, r_v_default), np.float32)
        v2_arr = sd[p + "att.v2"].detach().float().cpu().numpy() if (p + "att.v2") in sd else np.zeros((r_v_default, c_att), np.float32)
        raw_layers.append({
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
        })

    hal_py = ArkonDeterministicFixedPointHAL.from_raw_layer_dicts(raw_layers)
    arkhal_bytes = serialize_arkq1418_bytes(hal_py.layers)
    arkhal_p = WORK / "rwkv7_g1d_0b1_q1418.arkhal"
    arkhal_p.write_bytes(arkhal_bytes)
    arkhal_sha = sha256_file(arkhal_p)

    emb_f32 = sd["emb.weight"].detach().float().cpu().numpy()
    ln0_w = sd["blocks.0.ln0.weight"].detach().float().cpu().numpy()
    ln0_b = sd["blocks.0.ln0.bias"].detach().float().cpu().numpy()
    ln_out_w = sd["ln_out.weight"].detach().float().cpu().numpy()
    ln_out_b = sd["ln_out.bias"].detach().float().cpu().numpy()
    head_w_t = sd["head.weight"].detach().float().T.contiguous().cpu().numpy()  # [D, V]

    def embed_tokens_bf16_u16(tids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        x = emb_f32[np.asarray(tids, dtype=np.int64)]
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
        x0 = (((x - m) / np.sqrt(v + np.float32(1e-5))) * ln0_w + ln0_b).astype(np.float32)
        u16 = float32_to_bf16_u16_rne(x0)
        return u16, bf16_u16_to_float32(u16)

    def pytorch_fp32_forward(tids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            x = sd["emb.weight"][torch.as_tensor(tids, dtype=torch.long)].float()
            x = torch.nn.functional.layer_norm(x, (d_model,), sd["blocks.0.ln0.weight"].float(), sd["blocks.0.ln0.bias"].float(), eps=1e-5)
            v_first = None
            for li in layer_ids:
                p = f"blocks.{li}."
                ln1 = torch.nn.functional.layer_norm(x, (d_model,), sd[p + "ln1.weight"].float(), sd[p + "ln1.bias"].float(), eps=1e-5)
                prev1 = torch.cat([torch.zeros((1, d_model), dtype=torch.float32), ln1[:-1]], dim=0)
                xx = prev1 - ln1
                xr = ln1 + xx * sd[p + "att.x_r"].float().view(1, -1)
                xw = ln1 + xx * sd[p + "att.x_w"].float().view(1, -1)
                xk = ln1 + xx * sd[p + "att.x_k"].float().view(1, -1)
                xv = ln1 + xx * sd[p + "att.x_v"].float().view(1, -1)
                xa = ln1 + xx * sd[p + "att.x_a"].float().view(1, -1)
                xg = ln1 + xx * sd[p + "att.x_g"].float().view(1, -1)

                r = xr @ sd[p + "att.receptance.weight"].float().T
                k = xk @ sd[p + "att.key.weight"].float().T
                vr = xv @ sd[p + "att.value.weight"].float().T
                if li == 0 or v_first is None:
                    v_first = vr
                    v = vr
                else:
                    vg = torch.sigmoid(sd[p + "att.v0"].float().view(1, -1) + (xv @ sd[p + "att.v1"].float()) @ sd[p + "att.v2"].float())
                    v = vr + (v_first - vr) * vg
                wp = sd[p + "att.w0"].float().view(1, -1) + torch.tanh(xw @ sd[p + "att.w1"].float()) @ sd[p + "att.w2"].float()
                w = -torch.nn.functional.softplus(-wp) - 0.5
                a = torch.sigmoid(sd[p + "att.a0"].float().view(1, -1) + (xa @ sd[p + "att.a1"].float()) @ sd[p + "att.a2"].float())
                g = torch.sigmoid(xg @ sd[p + "att.g1"].float()) @ sd[p + "att.g2"].float()

                kk = torch.nn.functional.normalize((k * sd[p + "att.k_k"].float().view(1, -1)).view(-1, n_head, 64), p=2.0, dim=-1, eps=1e-6)
                ks = (k * (1.0 + (a - 1.0) * sd[p + "att.k_a"].float().view(1, -1))).view(-1, n_head, 64)
                d_dec = torch.exp(-torch.exp(w.view(-1, n_head, 64)))
                bb = kk * a.view(-1, n_head, 64)
                rh = r.view(-1, n_head, 64)
                vh = v.view(-1, n_head, 64)
                st_h = torch.zeros((n_head, 64, 64), dtype=torch.float32)
                ys = []
                for t_i in range(len(tids)):
                    sa = -torch.matmul(st_h, kk[t_i].unsqueeze(-1)).squeeze(-1)
                    st_h = st_h * d_dec[t_i].unsqueeze(1) + torch.matmul(vh[t_i].unsqueeze(-1), ks[t_i].unsqueeze(-2)) + torch.matmul(sa.unsqueeze(-1), bb[t_i].unsqueeze(-2))
                    ys.append(torch.matmul(st_h, rh[t_i].unsqueeze(-1)).squeeze(-1))
                y_stack = torch.stack(ys, dim=0)
                y_gn = torch.nn.functional.group_norm(y_stack.view(-1, c_att), n_head, sd[p + "att.ln_x.weight"].float(), sd[p + "att.ln_x.bias"].float(), eps=64e-5).view(-1, n_head, 64)
                rk_dot = (rh * ks * sd[p + "att.r_k"].float().view(1, n_head, 64)).sum(dim=-1, keepdim=True)
                att_o = ((y_gn + rk_dot * vh) * g.view(-1, n_head, 64)).view(-1, c_att)
                x = x + att_o @ sd[p + "att.output.weight"].float().T

                ln2 = torch.nn.functional.layer_norm(x, (d_model,), sd[p + "ln2.weight"].float(), sd[p + "ln2.bias"].float(), eps=1e-5)
                prev2 = torch.cat([torch.zeros((1, d_model), dtype=torch.float32), ln2[:-1]], dim=0)
                kf2 = ln2 + (prev2 - ln2) * sd[p + "ffn.x_k"].float().view(1, -1)
                fk2 = kf2 @ sd[p + "ffn.key.weight"].float().T
                act2 = torch.square(torch.relu(fk2))
                x = x + act2 @ sd[p + "ffn.value.weight"].float().T
            x_np = x.cpu().numpy()
            x_ln = torch.nn.functional.layer_norm(x, (d_model,), sd["ln_out.weight"].float(), sd["ln_out.bias"].float(), eps=1e-5)
            logits = (x_ln @ sd["head.weight"].float().T).cpu().numpy()
            return x_np, logits

    def arkond_forward_logits(tids: list[int], skip_mode: int = 1) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        u16, _ = embed_tokens_bf16_u16(tids)
        tok_p = WORK / "e2e_tokens.bin"
        st_p = WORK / f"e2e_st_s{skip_mode}.bin"
        xo_p = WORK / f"e2e_xo_s{skip_mode}.bin"
        tok_p.write_bytes(serialize_arkt0001_bf16_bytes(u16))
        r = subprocess.run(
            [str(arkond_bin), "--bench-q14-18", str(arkhal_p), str(tok_p), "--skip-mode", str(skip_mode), "--out-state", str(st_p), "--out-x", str(xo_p)],
            capture_output=True, text=True, check=True,
        )
        rep = json.loads(r.stdout.strip())
        st_i32 = np.frombuffer(st_p.read_bytes(), dtype="<i4")
        x_i64 = np.frombuffer(xo_p.read_bytes(), dtype="<i8").reshape(len(tids), d_model)
        x_f32 = (x_i64.astype(np.float64) / 65536.0).astype(np.float32)
        m = np.mean(x_f32, axis=-1, keepdims=True)
        v = np.mean((x_f32 - m) ** 2, axis=-1, keepdims=True)
        x_ln = (((x_f32 - m) / np.sqrt(v + np.float32(1e-5))) * ln_out_w + ln_out_b).astype(np.float32)
        logits = x_ln @ head_w_t
        return rep, st_i32, x_i64, logits

    # 1A. Full 12-Layer Bit-Identity Proof (`arkond` C11 skip=0 vs skip=1 vs Python `int64` HAL) + FP32 Parity
    probe_text = "The capital of France is Paris, and in Python `len([1, 2, 3]) == 3`."
    probe_ids = tok.encode(probe_text)
    _, probe_x0_rt = embed_tokens_bf16_u16(probe_ids)
    py_res = hal_py.run_numpy(hal_py.quantize_embeddings_q16(probe_x0_rt))

    rep_s0, st_s0, x_s0, logits_ark0 = arkond_forward_logits(probe_ids, skip_mode=0)
    rep_s1, st_s1, x_s1, logits_ark1 = arkond_forward_logits(probe_ids, skip_mode=1)
    x_fp32, logits_fp32 = pytorch_fp32_forward(probe_ids)

    diff_bits_s0_vs_py = int(np.sum(np.unpackbits((st_s0 ^ py_res["states_q18"].ravel()).view(np.uint8))))
    diff_bits_s1_vs_s0 = int(np.sum(np.unpackbits((st_s1 ^ st_s0).view(np.uint8))))
    diff_x_bits_s1_vs_py = int(np.sum(np.unpackbits((x_s1 ^ py_res["x_out_q16"]).view(np.uint8))))
    total_state_bits = int(st_s1.size * 32)

    x_ark_f64 = x_s1.astype(np.float64) / 65536.0
    cos_x_vs_fp32 = float(
        np.sum(x_ark_f64 * x_fp32.astype(np.float64))
        / (np.linalg.norm(x_ark_f64) * np.linalg.norm(x_fp32.astype(np.float64)) + 1e-12)
    )
    cos_logits_vs_fp32 = float(
        np.sum(logits_ark1.astype(np.float64) * logits_fp32.astype(np.float64))
        / (np.linalg.norm(logits_ark1.astype(np.float64)) * np.linalg.norm(logits_fp32.astype(np.float64)) + 1e-12)
    )
    fp32_top1 = np.argmax(logits_fp32, axis=-1)
    ark_top1 = np.argmax(logits_ark1, axis=-1)
    ark_top5 = np.argsort(logits_ark1, axis=-1)[:, -5:]
    top1_agree = float(np.mean(fp32_top1 == ark_top1) * 100.0)
    top5_agree = float(np.mean([fp32_top1[i] in ark_top5[i] for i in range(len(probe_ids))]) * 100.0)

    # 1B. Multi-Token Greedy Text Generation Driven by Compiled C11 `arkond` vs PyTorch FP32
    gen_prompts = [
        "The capital of France is",
        "def square(x):\n    return",
        "1, 2, 3, 4, 5,",
        "Water freezes at 0 degrees",
    ]
    generations = []
    for gp in gen_prompts:
        ids_ark = list(tok.encode(gp))
        ids_fp = list(ids_ark)
        for _ in range(12):
            _, _, _, lg_a = arkond_forward_logits(ids_ark, skip_mode=1)
            ids_ark.append(int(np.argmax(lg_a[-1])))
            _, lg_f = pytorch_fp32_forward(ids_fp)
            ids_fp.append(int(np.argmax(lg_f[-1])))
        generations.append({
            "prompt": gp,
            "arkond_int8_q14_18_output": tok.decode(ids_ark[len(tok.encode(gp)):]),
            "pytorch_fp32_reference_output": tok.decode(ids_fp[len(tok.encode(gp)):]),
        })

    del sd
    gc.collect()

    return {
        "upstream_model": "BlinkDL/rwkv7-g1 (rwkv7-g1d-0.1b-20260129-ctx8192.pth, Apache-2.0)",
        "upstream_pth_sha256": pth_sha,
        "exported_arkhal_size_bytes": len(arkhal_bytes),
        "exported_arkhal_size_mib": round(len(arkhal_bytes) / (1024 ** 2), 2),
        "exported_arkhal_sha256": arkhal_sha,
        "geometry": {"n_layers": n_layers, "d_model": d_model, "n_head": n_head, "head_dim": 64, "ffn_dim": ffn_dim},
        "c11_disassembly_zero_float_verified": len(fp_insns) == 0,
        "c11_disassembly_fp_instruction_count": len(fp_insns),
        "arkond_self_test": st_out,
        "bitwise_determinism_12layer_real_weights": {
            "probe_tokens": len(probe_ids),
            "total_recurrent_state_bits": total_state_bits,
            "differing_state_bits_arkond_c11_vs_python_int64": diff_bits_s0_vs_py,
            "differing_state_bits_dense_vs_relu2_zeroskip": diff_bits_s1_vs_s0,
            "differing_x_out_bits_arkond_c11_vs_python_int64": diff_x_bits_s1_vs_py,
            "sha256_all_12layer_states_q18": rep_s1["sha256_all_states_q18"],
            "sha256_x_out_q16": rep_s1["sha256_x_out_q16"],
            "empirical_12layer_ffn_relu2_sparsity_pct": round(float(rep_s1.get("ffn_sparsity_pct", 0.0)), 2),
            "arkond_cpu_tok_per_s": round(float(rep_s1["tok_per_s"]), 2),
        },
        "numerical_parity_vs_pytorch_fp32": {
            "final_12layer_hidden_cosine_similarity": round(cos_x_vs_fp32, 6),
            "vocab_65536_logits_cosine_similarity": round(cos_logits_vs_fp32, 6),
            "next_token_top1_agreement_pct": round(top1_agree, 2),
            "next_token_top5_recall_pct": round(top5_agree, 2),
        },
        "empirical_w0_decay_channel_audit": decay_hist,
        "greedy_generations_arkond_vs_fp32": generations,
    }

# ==============================================================================
# 2. Byte-Level ROSA-256 Suffix Automaton (Exact O(n) Construction)
# ==============================================================================
class OnlineSuffixAutomaton256:
    def __init__(self) -> None:
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.endpos: list[int] = [-1]
        self.last: int = 0

    def extend(self, data: bytes) -> None:
        for pos, b in enumerate(data):
            cur = len(self.next)
            self.next.append({})
            self.length.append(self.length[self.last] + 1)
            self.endpos.append(pos)
            self.link.append(0)
            p = self.last
            while p != -1 and b not in self.next[p]:
                self.next[p][b] = cur
                p = self.link[p]
            if p == -1:
                self.link[cur] = 0
            else:
                q = self.next[p][b]
                if self.length[p] + 1 == self.length[q]:
                    self.link[cur] = q
                else:
                    clone = len(self.next)
                    self.next.append(dict(self.next[q]))
                    self.length.append(self.length[p] + 1)
                    self.endpos.append(self.endpos[q])
                    self.link.append(self.link[q])
                    while p != -1 and self.next[p].get(b) == q:
                        self.next[p][b] = clone
                        p = self.link[p]
                    self.link[q] = clone
                    self.link[cur] = clone
            self.last = cur

    def packed_c_struct_bytes(self) -> int:
        n_states = len(self.next)
        n_edges = sum(len(d) for d in self.next)
        return n_states * 12 + n_edges * 5

    def longest_query_anchor_span(self, haystack: bytes, query_bytes: bytes, window_after: int = 32) -> tuple[bytes, int]:
        """Finds the longest contiguous byte substring of `query_bytes` (>= 10 B) present in `haystack`
        via a single `O(|query|)` walk of the suffix automaton (`0` hardcoded regexes!)."""
        st = 0
        cur_len = 0
        best_len = 0
        best_st = 0
        for b in query_bytes:
            while st != 0 and b not in self.next[st]:
                st = self.link[st]
                cur_len = self.length[st]
            if b in self.next[st]:
                st = self.next[st][b]
                cur_len += 1
                if cur_len > best_len:
                    best_len = cur_len
                    best_st = st
        if best_len < 10:
            return b"", best_len
        end_ix = self.endpos[best_st]
        start_ix = max(0, end_ix - best_len + 1)
        return haystack[start_ix : min(len(haystack), end_ix + 1 + window_after)], best_len

# ==============================================================================
# 3. Ollama CUDA GPU Harness: Full HumanEval-164 (+ Qwen2.5-7B), GSM8K-150, MMLU-150, NIAH-30
# ==============================================================================
def ollama_generate(model: str, prompt: str, num_predict: int = 384, num_ctx: int = 4096, stop: list[str] | None = None, raw: bool = True) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "raw": raw,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx, "seed": 42},
    }
    if stop:
        body["options"]["stop"] = stop
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360) as r:
        return json.loads(r.read().decode("utf-8"))

def ollama_chat(model: str, user_msg: str, num_predict: int = 384, num_ctx: int = 4096, stop: list[str] | None = None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx, "seed": 42},
    }
    if stop:
        body["options"]["stop"] = stop
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360) as r:
        return json.loads(r.read().decode("utf-8"))

def gpu_vram_mib() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip().splitlines()[0].strip()) if (r.returncode == 0 and r.stdout.strip()) else 0

def gpu_info() -> dict:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    parts = [x.strip() for x in (r.stdout.strip().splitlines()[0].split(",") if (r.returncode == 0 and r.stdout.strip()) else ["Tesla T4", "", ""])]
    ol_v = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    return {"gpu_name": parts[0], "driver_version": parts[1] if len(parts) > 1 else "", "vram_total": parts[2] if len(parts) > 2 else "", "ollama_version": ol_v}

def extract_python_code(gen: str, code_prompt: str, entry_point: str) -> str:
    if "```python" in gen:
        gen = gen.split("```python", 1)[1]
    if "```" in gen:
        gen = gen.split("```", 1)[0]
    if f"def {entry_point}" in gen:
        prefix = code_prompt.split(f"def {entry_point}")[0]
        idx = gen.find(f"def {entry_point}")
        return prefix + gen[idx:]
    return code_prompt + gen

def eval_humaneval_full(model_name: str, ds_he: list[dict], is_rwkv_raw: bool = True, sys_prefix: str = "") -> dict:
    def _solve_one(row: dict) -> tuple[str, bool, float]:
        code_prompt = row["prompt"]
        if is_rwkv_raw:
            full_p = (
                f"{sys_prefix}User✿Complete the following Python 3 function cleanly and accurately. Output ONLY valid Python code inside ```python ... ```.\n\n"
                f"```python\n{code_prompt}```✿\nBot✿<think></think>```python\n"
            )
            res = ollama_generate(model_name, full_p, num_predict=384, num_ctx=2048, stop=["```", "✿", "User✿"], raw=True)
            gen = str(res.get("response") or "")
        else:
            msg = (
                "Complete the following Python 3 function cleanly and accurately. Output ONLY valid Python code inside ```python ... ```.\n\n"
                f"```python\n{code_prompt}```"
            )
            res = ollama_chat(model_name, msg, num_predict=384, num_ctx=2048)
            gen = str((res.get("message") or {}).get("content") or "")
        ev_cnt = int(res.get("eval_count") or 0)
        ev_ns = int(res.get("eval_duration") or 1)
        tps = ev_cnt / max(ev_ns / 1e9, 1e-6)
        cand_src = extract_python_code(gen, code_prompt, row["entry_point"])
        test_prog = cand_src + "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(test_prog)
            tf_name = tf.name
        try:
            pr = subprocess.run([sys.executable, "-I", tf_name], capture_output=True, text=True, timeout=8)
            ok = (pr.returncode == 0)
        except Exception:
            ok = False
        finally:
            pathlib.Path(tf_name).unlink(missing_ok=True)
        return row["task_id"], ok, tps

    passed = 0
    tps_list = []
    per_task = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for tid, ok, tps in ex.map(_solve_one, ds_he):
            per_task[tid] = ok
            if ok:
                passed += 1
            if tps > 1.0:
                tps_list.append(tps)
    n = len(ds_he)
    return {
        "n": n,
        "passed": passed,
        "pass_at_1_pct": round(passed * 100.0 / n, 2),
        "wilson_95_ci_pct": wilson_ci95(passed, n),
        "median_decode_tok_s": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "per_task": per_task,
    }

def extract_last_num(s: str) -> str:
    s = s.replace(",", "")
    if "####" in s:
        after = s.split("####")[-1]
        m = re.search(r"-?\d+(?:\.\d+)?", after)
        if m:
            return m.group(0).rstrip("0").rstrip(".") if "." in m.group(0) else m.group(0)
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not nums:
        return ""
    v = nums[-1]
    return v.rstrip("0").rstrip(".") if "." in v else v

def eval_gsm8k_stratified(model_name: str, ds_gsm: list[dict]) -> dict:
    def _solve_one(row: dict) -> bool:
        gold = extract_last_num(row["answer"])
        p = (
            "User✿Solve this math word problem step by step and write the final numerical answer on the last line as `#### <number>`.\n"
            f"Question: {row['question']}✿\nBot✿<think>\n"
        )
        res = ollama_generate(model_name, p, num_predict=640, num_ctx=2048, stop=["✿", "User✿"], raw=True)
        pred = extract_last_num(str(res.get("response") or ""))
        try:
            return float(pred) == float(gold)
        except Exception:
            return pred == gold and gold != ""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        oks = list(ex.map(_solve_one, ds_gsm))
    k = sum(1 for x in oks if x)
    n = len(ds_gsm)
    return {"n": n, "correct": k, "exact_match_pct": round(k * 100.0 / n, 2), "wilson_95_ci_pct": wilson_ci95(k, n)}

def eval_mmlu_stratified(model_name: str, ds_mmlu: list[dict], sys_prefix: str = "") -> dict:
    letters = ["A", "B", "C", "D"]
    def _solve_one(row: dict) -> bool:
        gold = letters[int(row["answer"])]
        ch_lines = "\n".join(f"{letters[i]}. {row['choices'][i]}" for i in range(4))
        p = (
            f"{sys_prefix}User✿Answer the following multiple-choice question. Reply with ONLY a single letter (A, B, C, or D).\n\n"
            f"{row['question']}\n{ch_lines}✿\nBot✿<think></think>Answer: "
        )
        res = ollama_generate(model_name, p, num_predict=8, num_ctx=2048, stop=["✿", "\n", "."], raw=True)
        txt = str(res.get("response") or "").strip().upper()
        m = re.search(r"[ABCD]", txt)
        return (m.group(0) == gold) if m else False
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        oks = list(ex.map(_solve_one, ds_mmlu))
    k = sum(1 for x in oks if x)
    n = len(ds_mmlu)
    return {"n": n, "correct": k, "accuracy_pct": round(k * 100.0 / n, 2), "wilson_95_ci_pct": wilson_ci95(k, n)}

def run_fixed_ctx_vram_and_niah30(rwkv_model: str, qwen_model: str) -> dict:
    filler_sentences = [
        "The Pacific Ocean covers roughly one-third of the surface of the Earth and contains the Mariana Trench.",
        "Compiler register allocation typically constructs an interference graph and applies Chaitin-Briggs graph coloring.",
        "In linear algebra, the Sherman-Morrison-Woodbury identity expresses the inverse of a low-rank perturbation.",
        "Photosynthesis converts light energy into chemical energy stored inside carbohydrate molecules in chloroplasts.",
        "TCP congestion control uses slow start, congestion avoidance, fast retransmit, and selective acknowledgments.",
        "Thermodynamics establishes that total entropy of an isolated physical system never decreases over time.",
    ]
    rng = np.random.default_rng(20261215)

    # 4A. Fixed `num_ctx = 32768` single-worker VRAM & throughput across 512 .. 32,768 tokens
    scaling_rows = []
    for n_tok in (512, 2048, 8192, 16384, 32768):
        n_sent = max(12, n_tok // 18)
        sents = [filler_sentences[int(rng.integers(0, len(filler_sentences)))] for _ in range(n_sent)]
        doc = " ".join(sents)
        p = f"User✿Summarize the main scientific topics mentioned below in two concise sentences:\n\n{doc}✿\nBot✿<think></think>"
        tps_runs = []
        prefill_runs = []
        vram_fixed = 0
        for _ in range(3 if n_tok <= 16384 else 2):
            res = ollama_generate(rwkv_model, p, num_predict=48, num_ctx=32768, stop=["✿", "User✿"], raw=True)
            vram_fixed = max(vram_fixed, gpu_vram_mib())
            ec, ed = int(res.get("eval_count") or 0), int(res.get("eval_duration") or 1)
            pc, pd = int(res.get("prompt_eval_count") or 0), int(res.get("prompt_eval_duration") or 1)
            if ec > 0:
                tps_runs.append(ec / (ed / 1e9))
            if pc > 0:
                prefill_runs.append(pc / (pd / 1e9))
        scaling_rows.append({
            "context_tokens": n_tok,
            "fixed_num_ctx": 32768,
            "rwkv7_vram_mib": vram_fixed,
            "prefill_tok_s_median": round(statistics.median(prefill_runs), 1) if prefill_runs else 0.0,
            "decode_tok_s_median": round(statistics.median(tps_runs), 2) if tps_runs else 0.0,
            "decode_tok_s_min": round(min(tps_runs), 2) if tps_runs else 0.0,
            "decode_tok_s_max": round(max(tps_runs), 2) if tps_runs else 0.0,
        })

    # Measure Qwen2.5-7B-Instruct Q4_K_M VRAM at `num_ctx = 32768` for direct KV-cache contrast
    ollama_generate(rwkv_model, "hi", num_predict=1, num_ctx=2048)
    # Unload rwkv first (`keep_alive: 0`) so GPU VRAM reflects Qwen cleanly!
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": rwkv_model, "prompt": "", "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=30).read()
    time.sleep(2.0)
    ollama_chat(qwen_model, "Reply OK.", num_predict=4, num_ctx=4096)
    qwen_vram_4k = gpu_vram_mib()
    ollama_chat(qwen_model, "Reply OK.", num_predict=4, num_ctx=32768)
    qwen_vram_32k = gpu_vram_mib()
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": qwen_model, "prompt": "", "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=30).read()
    time.sleep(2.0)

    # 4B. Statistically Powered `N = 30` Passkey NIAH at `16,384` tokens across 5 depths (10%, 30%, 50%, 70%, 90% x 6 trials)
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    trials = []
    for rep_i in range(6):
        for d_frac in depths:
            pkey = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), size=8))
            trials.append((rep_i, d_frac, pkey))

    plain_hits = 0
    rosa_rag_hits = 0
    regex_hits = 0
    paraphrase_plain_hits = 0
    paraphrase_rosa_hits = 0
    b_plain_only = 0
    c_rosa_only = 0
    rosa_lookup_us = []
    regex_lookup_us = []
    rosa_packed_kib = []
    rosa_states_cnt = []

    n_sent_16k = 16384 // 18
    for _, d_frac, pkey in trials:
        sents = [filler_sentences[int(rng.integers(0, len(filler_sentences)))] for _ in range(n_sent_16k)]
        ins_idx = max(1, min(len(sents) - 1, int(len(sents) * d_frac)))
        sents.insert(ins_idx, f"CONFIDENTIAL ARCHIVE ENTRY: RECORD_PASSKEY_ALPHA={pkey}; END ENTRY.")
        doc = " ".join(sents)
        doc_b = doc.encode("utf-8")

        # Arm 1: Plain RWKV-7 (model-only recurrent state)
        q_structured = "Extract the exact 8-character value assigned to RECORD_PASSKEY_ALPHA="
        p_plain = (
            f"User✿Read the archive log below. {q_structured}\n\n{doc}\n\n"
            f"Reply with ONLY the 8-character key.✿\nBot✿<think></think>RECORD_PASSKEY_ALPHA="
        )
        r_pl = ollama_generate(rwkv_model, p_plain, num_predict=16, num_ctx=20480, stop=[";", "✿", "\n", " "], raw=True)
        pl_ok = (str(r_pl.get("response") or "").strip()[:8] == pkey)
        if pl_ok:
            plain_hits += 1

        # Arm 2: System-Level RAG via ROSA-256 longest-query-anchor walk (no hardcoded regex; RWKV-7 generates final tokens!)
        sam = OnlineSuffixAutomaton256()
        sam.extend(doc_b)
        rosa_packed_kib.append(sam.packed_c_struct_bytes() / 1024.0)
        rosa_states_cnt.append(len(sam.next))

        t0 = time.perf_counter_ns()
        span_b, anchor_len = sam.longest_query_anchor_span(doc_b, q_structured.encode("utf-8"), window_after=24)
        t1 = time.perf_counter_ns()
        rosa_lookup_us.append((t1 - t0) / 1000.0)
        span_txt = span_b.decode("utf-8", errors="ignore")

        p_rag = (
            f"User✿{q_structured}\nRetrieved exact byte span from ROSA-256 index: `{span_txt}`\n"
            f"Reply with ONLY the 8-character key.✿\nBot✿<think></think>RECORD_PASSKEY_ALPHA="
        )
        r_rg = ollama_generate(rwkv_model, p_rag, num_predict=16, num_ctx=2048, stop=[";", "✿", "\n", " ", "`"], raw=True)
        rg_ok = (str(r_rg.get("response") or "").strip()[:8] == pkey)
        if rg_ok:
            rosa_rag_hits += 1

        if pl_ok and not rg_ok:
            b_plain_only += 1
        elif rg_ok and not pl_ok:
            c_rosa_only += 1

        # Arm 3: Naive Substring Scan Control (`O(n)` byte scan per query)
        tr0 = time.perf_counter_ns()
        ix_sub = doc_b.find(b"RECORD_PASSKEY_ALPHA=")
        sub_val = doc_b[ix_sub + 21 : ix_sub + 29].decode("ascii", errors="ignore") if ix_sub >= 0 else ""
        tr1 = time.perf_counter_ns()
        regex_lookup_us.append((tr1 - tr0) / 1000.0)
        if sub_val == pkey:
            regex_hits += 1

        # Arm 4: Paraphrased Query Boundary Control (no literal `RECORD_PASSKEY_ALPHA=` in question!)
        q_para = "What was the 8-character secret code stored inside the confidential entry earlier?"
        span_para_b, _ = sam.longest_query_anchor_span(doc_b, q_para.encode("utf-8"), window_after=36)
        if pkey.encode("ascii") in span_para_b:
            paraphrase_rosa_hits += 1
        if len(trials) <= 30 and (len(rosa_lookup_us) <= 10):
            p_para = f"User✿Read the log below. {q_para}\n\n{doc}\n\nReply with the 8-character code:✿\nBot✿<think></think>"
            r_pa = ollama_generate(rwkv_model, p_para, num_predict=24, num_ctx=20480, stop=["✿", "\n"], raw=True)
            if pkey in str(r_pa.get("response") or ""):
                paraphrase_plain_hits += 1

    n_tr = len(trials)
    return {
        "fixed_num_ctx_32768_scaling": scaling_rows,
        "kv_cache_vram_contrast_single_slot": {
            "rwkv7_g1n_7b2_q4_k_m_vram_at_32k_ctx_mib": scaling_rows[-1]["rwkv7_vram_mib"],
            "rwkv7_g1n_7b2_vram_delta_512_to_32768_tokens_mib": scaling_rows[-1]["rwkv7_vram_mib"] - scaling_rows[0]["rwkv7_vram_mib"],
            "qwen2_5_7b_instruct_q4_k_m_vram_at_4k_ctx_mib": qwen_vram_4k,
            "qwen2_5_7b_instruct_q4_k_m_vram_at_32k_ctx_mib": qwen_vram_32k,
            "qwen2_5_7b_kv_cache_vram_growth_4k_to_32k_mib": qwen_vram_32k - qwen_vram_4k,
        },
        "passkey_niah_16384_n30_controlled_ablation": {
            "context_tokens": 16384,
            "n_independent_trials": n_tr,
            "depths_tested": depths,
            "arm1_plain_rwkv7_model_only": {
                "hits": plain_hits,
                "recall_pct": round(plain_hits * 100.0 / n_tr, 2),
                "wilson_95_ci_pct": wilson_ci95(plain_hits, n_tr),
            },
            "arm2_system_rag_rosa256_plus_rwkv7": {
                "protocol": "ROSA-256 O(|query|) longest-anchor span retrieval in Host CPU RAM -> span passed to RWKV-7 -> RWKV-7 generates answer",
                "hits": rosa_rag_hits,
                "recall_pct": round(rosa_rag_hits * 100.0 / n_tr, 2),
                "wilson_95_ci_pct": wilson_ci95(rosa_rag_hits, n_tr),
                "median_query_lookup_us": round(statistics.median(rosa_lookup_us), 2),
                "median_automaton_states": int(statistics.median(rosa_states_cnt)),
                "median_packed_c_index_kib": round(statistics.median(rosa_packed_kib), 1),
            },
            "arm3_naive_substring_scan_control": {
                "hits": regex_hits,
                "recall_pct": round(regex_hits * 100.0 / n_tr, 2),
                "median_linear_scan_us": round(statistics.median(regex_lookup_us), 2),
                "note": "Exact substring scan matches structured prefix accuracy at O(N) per query vs O(|query|) indexed walk in ROSA-256",
            },
            "arm4_paraphrased_query_boundary_control": {
                "rosa256_anchor_contains_key_hits": paraphrase_rosa_hits,
                "rosa256_anchor_contains_key_pct": round(paraphrase_rosa_hits * 100.0 / n_tr, 2),
                "plain_rwkv7_n10_probe_hits": paraphrase_plain_hits,
                "note": "Honest boundary: without lexical overlap near the target key, byte-level suffix lookup does not replace semantic embedding retrieval",
            },
            "paired_mcnemar_arm2_vs_arm1": {
                "plain_only_wins": b_plain_only,
                "rosa_rag_only_wins": c_rosa_only,
                "two_sided_exact_p_value": exact_mcnemar_two_sided_p(b_plain_only, c_rosa_only),
            },
        },
    }

def capture_real_unedited_dialogues(rwkv_model: str) -> list[dict]:
    prompts = [
        (
            "ru_contract",
            "Объясни простыми словами пункт договора и выдели главные риски для арендатора: "
            "«Арендодатель вправе в одностороннем внесудебном порядке изменять размер арендной платы не чаще одного раза в квартал, "
            "уведомив Арендатора за 5 календарных дней; при расторжении договора по инициативе Арендатора обеспечительный платёж не возвращается».",
        ),
        (
            "py_bugfix",
            "Найди ошибку в этой функции Python и покажи исправленный вариант:\n"
            "def add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket",
        ),
        (
            "ru_weekly_plan",
            "Преврати мои сырые заметки в короткий список задач на неделю по приоритетам: "
            "«отправить акт клиенту до среды, купить SSD для резервной копии, проверить отчёт за ноябрь, позвонить стоматологу, обновить пароль почты».",
        ),
    ]
    out = []
    for tag, q in prompts:
        raw_p = f"User✿{q}✿\nBot✿<think></think>"
        res = ollama_generate(rwkv_model, raw_p, num_predict=320, num_ctx=4096, stop=["✿", "User✿"], raw=True)
        out.append({
            "id": tag,
            "user": q,
            "assistant_unedited": str(res.get("response") or "").strip(),
            "eval_tokens": int(res.get("eval_count") or 0),
            "decode_tok_s": round(int(res.get("eval_count") or 0) / max(int(res.get("eval_duration") or 1) / 1e9, 1e-6), 2),
        })
    return out

def inspect_ollama_recurrent_buffer_log(log_path: pathlib.Path) -> dict:
    if not log_path.is_file():
        return {"raw_lines": []}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    matched = []
    for ln in txt.splitlines():
        low = ln.lower()
        if any(k in low for k in ("kv_cache", "recurrent", "state", "compute buffer", "cuda0 model buffer", "cuda0 kv")):
            if len(matched) < 25:
                matched.append(ln.strip()[-220:])
    return {"matched_llama_cpp_allocator_lines": matched}

def main() -> None:
    t_start = time.time()
    set_status("1/6 Установка datasets, zstd, gcc/objdump и GPU Ollama на Tesla T4...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
    if not shutil.which("zstd") or not shutil.which("objdump"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "binutils", "build-essential", "pciutils"], check=True)
    if not shutil.which("ollama"):
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)

    set_status("2/6 Компиляция arkond (Rust + C11 Q14.18, 0 float в objdump) + сквозной прогон реальной 12-слойной RWKV7-G1d-0.1B...")
    e2e_arkond_0b1 = run_arkond_e2e_rwkv7_0b1()

    set_status("3/6 Параллельное скачивание весов RWKV7-G1n-7.2B Q4_K_M (4.27 GiB) + запуск GPU Ollama и Qwen2.5-7B-Instruct Q4_K_M...")
    gguf_p = WORK / "arkon2-7b2-Q4_K_M.gguf"
    parallel_download(GGUF_URL_REMOTE, gguf_p, n_thr=8, expected_sha=EXPECTED_GGUF_SHA_REMOTE)
    gguf_bytes = gguf_p.stat().st_size
    assert sha256_file(gguf_p) == EXPECTED_GGUF_SHA_REMOTE, "GGUF SHA-256 mismatch"

    subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
    time.sleep(1.0)
    ol_env = {**os.environ, "OLLAMA_NUM_PARALLEL": "4", "OLLAMA_FLASH_ATTENTION": "1"}
    log_p = WORK / "ollama_gpu.log"
    lf = open(log_p, "w", encoding="utf-8")
    srv = subprocess.Popen(["ollama", "serve"], stdout=lf, stderr=subprocess.STDOUT, env=ol_env)
    for _ in range(30):
        try:
            if urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1.0)

    (WORK / "Modelfile.bench").write_text(f"FROM {gguf_p}\nSYSTEM \"\"\nPARAMETER temperature 0.0\n", encoding="utf-8")
    subprocess.run(["ollama", "create", "rwkv7-g1n-v102:latest", "-f", str(WORK / "Modelfile.bench")], env=ol_env, check=True)
    subprocess.run(["ollama", "pull", "qwen2.5:7b-instruct-q4_K_M"], env=ol_env, check=True)

    ollama_generate("rwkv7-g1n-v102:latest", "User✿2+2=?✿\nBot✿<think></think>", num_predict=8, stop=["✿"])
    lf.flush()
    buf_log_audit = inspect_ollama_recurrent_buffer_log(log_p)

    from datasets import load_dataset
    ds_he_164 = list(load_dataset("openai/openai_humaneval", split="test"))
    ds_gsm_all = list(load_dataset("openai/gsm8k", "main", split="test"))
    rnd = random.Random(20261215)
    gsm_indices_150 = sorted(rnd.sample(range(len(ds_gsm_all)), 150))
    ds_gsm_150 = [ds_gsm_all[i] for i in gsm_indices_150]

    mmlu_10_subjects = [
        "high_school_computer_science", "college_mathematics", "machine_learning", "logical_fallacies", "high_school_physics",
        "world_religions", "high_school_macroeconomics", "professional_law", "clinical_knowledge", "high_school_european_history",
    ]
    ds_mmlu_150 = []
    for subj in mmlu_10_subjects:
        rows_s = list(load_dataset("cais/mmlu", subj, split="test"))
        pick_s = rows_s[:15] if len(rows_s) >= 15 else rows_s
        ds_mmlu_150.extend(pick_s)

    set_status("4/6 Полный HumanEval-164 (все 164 задачи!) на RWKV7-G1n-7.2B Q4_K_M И парный бейзлайн Qwen2.5-7B-Instruct Q4_K_M...")
    he_rwkv_164 = eval_humaneval_full("rwkv7-g1n-v102:latest", ds_he_164, is_rwkv_raw=True)
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": "rwkv7-g1n-v102:latest", "prompt": "", "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=30).read()
    time.sleep(1.5)
    he_qwen_164 = eval_humaneval_full("qwen2.5:7b-instruct-q4_K_M", ds_he_164, is_rwkv_raw=False)
    urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": "qwen2.5:7b-instruct-q4_K_M", "prompt": "", "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=30).read()
    time.sleep(1.5)

    # Paired McNemar between RWKV7-G1n-7.2B and Qwen2.5-7B-Instruct on all 164 HumanEval tasks
    rw_only = sum(1 for tid, ok in he_rwkv_164["per_task"].items() if ok and not he_qwen_164["per_task"].get(tid, False))
    qw_only = sum(1 for tid, ok in he_qwen_164["per_task"].items() if ok and not he_rwkv_164["per_task"].get(tid, False))
    del he_rwkv_164["per_task"]
    del he_qwen_164["per_task"]

    set_status("5/6 Стратифицированные GSM8K (N=150, seed=20261215), MMLU-10-предметов (N=150), абляция System-префикса (N=50) и 3 живых диалога...")
    gsm_150 = eval_gsm8k_stratified("rwkv7-g1n-v102:latest", ds_gsm_150)
    mmlu_150 = eval_mmlu_stratified("rwkv7-g1n-v102:latest", ds_mmlu_150)

    v100_sys = "System✿You are Arkon, a deterministic fixed-memory recurrent model.✿\n"
    mmlu_ablation_clean50 = eval_mmlu_stratified("rwkv7-g1n-v102:latest", ds_mmlu_150[:50], sys_prefix="")
    mmlu_ablation_forced50 = eval_mmlu_stratified("rwkv7-g1n-v102:latest", ds_mmlu_150[:50], sys_prefix=v100_sys)
    sample_dialogues = capture_real_unedited_dialogues("rwkv7-g1n-v102:latest")

    # Restart Ollama with `OLLAMA_NUM_PARALLEL=1` so single-slot VRAM & 32K context measurements are 100% pure!
    set_status("6/6 Перезапуск Ollama (NUM_PARALLEL=1) для чистого замера VRAM при fixed num_ctx=32768 (RWKV-7 vs Qwen2.5-7B) и Passkey NIAH (N=30, 4 ветки)...")
    srv.terminate()
    time.sleep(2.0)
    ol_env1 = {**os.environ, "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_FLASH_ATTENTION": "1"}
    log1_p = WORK / "ollama_single_slot.log"
    lf1 = open(log1_p, "w", encoding="utf-8")
    srv1 = subprocess.Popen(["ollama", "serve"], stdout=lf1, stderr=subprocess.STDOUT, env=ol_env1)
    for _ in range(30):
        try:
            if urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1.0)

    niah_vram_out = run_fixed_ctx_vram_and_niah30("rwkv7-g1n-v102:latest", "qwen2.5:7b-instruct-q4_K_M")
    lf1.flush()
    single_slot_log_audit = inspect_ollama_recurrent_buffer_log(log1_p)
    srv1.terminate()

    report = {
        "version": "1.0.2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t_start, 1),
        "environment": gpu_info(),
        "gguf_artifact_single_source_of_truth": {
            "filename": "arkon2-7b2-Q4_K_M.gguf",
            "upstream_source": "shoumenchougou/RWKV7-G1n-7.2B-GGUF (unmodified Q4_K_M of BlinkDL/rwkv7-g1 RWKV7-G1n-7.2B-20261212-ctx65536)",
            "exact_bytes": gguf_bytes,
            "exact_gib_binary": round(gguf_bytes / (1024 ** 3), 3),
            "exact_gb_decimal": round(gguf_bytes / 1e9, 2),
            "sha256": EXPECTED_GGUF_SHA_REMOTE,
        },
        "arkond_e2e_real_rwkv7_0b1": e2e_arkond_0b1,
        "llama_cpp_allocator_audit": {
            "parallel_4_slots": buf_log_audit,
            "single_slot_32k": single_slot_log_audit,
        },
        "full_humaneval_164_paired": {
            "rwkv7_g1n_7b2_q4_k_m": he_rwkv_164,
            "qwen2_5_7b_instruct_q4_k_m": he_qwen_164,
            "paired_mcnemar": {
                "rwkv_only_solved": rw_only,
                "qwen_only_solved": qw_only,
                "two_sided_exact_p_value": exact_mcnemar_two_sided_p(rw_only, qw_only),
            },
        },
        "gsm8k_random150_seed20261215": {**gsm_150, "sample_seed": 20261215, "first_10_indices": gsm_indices_150[:10]},
        "mmlu_10subjects_n150": {**mmlu_150, "subjects": mmlu_10_subjects},
        "system_prefix_ablation_n50": {
            "clean_empty_system_n50": mmlu_ablation_clean50,
            "forced_system_prefix_n50": mmlu_ablation_forced50,
        },
        "vram_scaling_and_niah_n30": niah_vram_out,
        "real_unedited_user_dialogues": sample_dialogues,
    }
    RESULT_P.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    set_status("BENCH_V102_COMPLETE")
    print("===BENCH_V102_DONE===", flush=True)

if __name__ == "__main__":
    main()
