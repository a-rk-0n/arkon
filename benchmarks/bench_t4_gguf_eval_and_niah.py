#!/usr/bin/env python3
from __future__ import annotations
GGUF_URL_REMOTE = "https://huggingface.co/a-rk-on/arkon/resolve/main/arkon2-7b2-Q4_K_M.gguf"
EXPECTED_GGUF_SHA_REMOTE = '3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384'
RWKV01B_URL_REMOTE = "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth"
VOCAB_URL_REMOTE = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"
import concurrent.futures, gc, hashlib, json, math, os, pathlib, random, re, shutil, statistics, struct, subprocess, sys, time, urllib.request, uuid
import numpy as np

WORK = pathlib.Path("/content/arkon_bench_v103")
WORK.mkdir(parents=True, exist_ok=True)
STATUS_P = WORK / "status.json"
RESULT_P = WORK / "result_patch.json"

def set_status(msg: str) -> None:
    STATUS_P.write_text(json.dumps({"stage": msg, "ts": time.time()}, ensure_ascii=False), encoding="utf-8")
    print(f"[T4Bench103] {msg}", flush=True)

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

def gpu_vram_mib() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return int(r.stdout.strip().splitlines()[0].strip())

def gpu_info() -> dict:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True)
    parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    ov = "Ollama (llama.cpp CUDA)"
    try:
        vj = json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=5).read().decode("utf-8"))
        ov = f"Ollama {vj.get('version', '')} (llama.cpp CUDA)"
    except Exception:
        pass
    return {"gpu_name": parts[0], "driver_version": parts[1], "vram_total": parts[2], "ollama_version": ov}

def parallel_download(url_s: str, dst: pathlib.Path, n_thr: int = 8, expected_sha: str = "") -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        if not expected_sha or sha256_file(dst) == expected_sha:
            return
    rq_p = urllib.request.Request(url_s, headers={"Range": "bytes=0-0", "User-Agent": "arkon-bench/1.0.3"})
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
                    rq = urllib.request.Request(url_s, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "arkon-bench/1.0.3"})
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

# ==============================================================================
# 1. `F3 & F4 & F5`: 1,024-Token Real Multi-Domain Corpus Audit on Zero-Float C11 `arkond`
# ==============================================================================
def run_arkond_e2e_1024tok_rwkv7_0b1(prev_generations: list[dict]) -> tuple[dict, object]:
    import torch
    pkg_dir = WORK / "pkg_stage"
    if not (pkg_dir / "arkond" / "Cargo.toml").is_file():
        shutil.rmtree(pkg_dir, ignore_errors=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/a-rk-on/arkon.git", str(pkg_dir)], check=True)

    # Inject our updated v1.0.3 `hal_q14_18.c` (with `_Static_assert` F6 & `arkond/src/hal_q14_18.c` F8) and portable `build.rs`
    if (WORK / "hal_q14_18_v103.c").is_file():
        shutil.copy2(WORK / "hal_q14_18_v103.c", pkg_dir / "arkond" / "src" / "hal_q14_18.c")
    if (WORK / "build_v103.rs").is_file():
        shutil.copy2(WORK / "build_v103.rs", pkg_dir / "arkond" / "build.rs")

    sys.path.insert(0, str(pkg_dir / "python"))
    from arkon.arkon_cross_device_determinism import (
        ArkonDeterministicFixedPointHAL,
        bf16_u16_to_float32,
        float32_to_bf16_u16_rne,
    )
    from arkon.rwkv7_rosa_trie import RWKVWorldTokenizer

    cargo_bin = shutil.which("cargo") or str(pathlib.Path.home() / ".cargo" / "bin" / "cargo")
    if not pathlib.Path(cargo_bin).is_file():
        subprocess.run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal", shell=True, check=True)
        cargo_bin = str(pathlib.Path.home() / ".cargo" / "bin" / "cargo")
    env_rust = {**os.environ, "PATH": str(pathlib.Path(cargo_bin).parent) + ":" + os.environ.get("PATH", "")}

    arkond_src = pkg_dir / "arkond"
    subprocess.run([cargo_bin, "build", "--release"], cwd=arkond_src, env=env_rust, check=True)
    arkond_bin = WORK / "arkond"
    shutil.copy2(arkond_src / "target" / "release" / "arkond", arkond_bin)
    os.chmod(arkond_bin, 0o755)
    st_out = json.loads(subprocess.run([str(arkond_bin), "--self-test"], capture_output=True, text=True, check=True).stdout.strip())

    # Strict `objdump -d` disassembly audit on portable `-O3 -std=c11 -fno-fast-math -ffp-contract=off` C11 object
    hal_o = WORK / "hal_q14_18.o"
    subprocess.run(
        ["gcc", "-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-c", str(arkond_src / "src" / "hal_q14_18.c"), "-o", str(hal_o)],
        check=True,
    )
    disasm = subprocess.run(["objdump", "-d", str(hal_o)], capture_output=True, text=True, check=True).stdout
    fp_insns = re.findall(
        r"\b(?:addss|subss|mulss|divss|sqrtss|maxss|minss|addsd|subsd|mulsd|divsd|sqrtsd|addps|subps|mulps|divps|addpd|subpd|mulpd|divpd|vaddps|vsubps|vmulps|vdivps|vaddpd|vsubpd|vmulpd|vdivpd|vfmadd\w*|cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtps2pd|cvtpd2ps|ucomiss|ucomisd|comiss|comisd|fld\w*|fstp\w*|fmul\w*|fadd\w*|fdiv\w*)\b",
        disasm,
    )
    assert len(fp_insns) == 0, f"CRITICAL: Found FP instructions in hal_q14_18.o: {fp_insns[:10]}"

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

    # Corrected `F5` decay audit: `0.545239 < exp(-exp(-softplus(-w0) - 0.5)) < 1` + Q24 Taylor `1 - 2^-25`
    all_w_decay = []
    for li in layer_ids:
        w0_t = sd[f"blocks.{li}.att.w0"].detach().float().reshape(-1)
        w_log = -torch.nn.functional.softplus(-w0_t) - 0.5
        d_base = torch.exp(-torch.exp(w_log)).cpu().numpy().astype(np.float64)
        all_w_decay.append(d_base)
    w_all = np.concatenate(all_w_decay)
    q18_snap_thresh = 1.0 - (2.0 ** -19)
    q24_taylor_snap_thresh = 1.0 - (2.0 ** -25)
    decay_hist = {
        "total_channels": int(w_all.size),
        "theoretical_stationary_lower_bound_exp_neg_exp_neg_0p5": round(math.exp(-math.exp(-0.5)), 8),
        "hal_c11_clamp_lower_bound_w_le_neg0p4": round(math.exp(-math.exp(-26214.0 / 65536.0)), 8),
        "min_base_decay": round(float(np.min(w_all)), 8),
        "p50_base_decay": round(float(np.median(w_all)), 8),
        "p99_base_decay": round(float(np.quantile(w_all, 0.99)), 8),
        "max_base_decay": round(float(np.max(w_all)), 8),
        "q24_taylor_unit_snap_threshold": q24_taylor_snap_thresh,
        "q14_18_state_lsb_threshold": q18_snap_thresh,
        "channels_snapping_to_1_in_q24_taylor": int(np.sum(w_all >= q24_taylor_snap_thresh)),
        "channels_snapping_to_1_at_zero_input": int(np.sum(w_all >= q18_snap_thresh)),
        "channels_snapping_pct": round(100.0 * int(np.sum(w_all >= q24_taylor_snap_thresh)) / w_all.size, 4),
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
    head_w_t = sd["head.weight"].detach().float().T.contiguous().cpu().numpy()

    def embed_tokens_bf16_u16(tids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        x = emb_f32[np.asarray(tids, dtype=np.int64)]
        m = np.mean(x, axis=-1, keepdims=True)
        v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
        x0 = (((x - m) / np.sqrt(v + np.float32(1e-5))) * ln0_w + ln0_b).astype(np.float32)
        u16 = float32_to_bf16_u16_rne(x0)
        return u16, bf16_u16_to_float32(u16)

    def pytorch_fp32_forward_with_ffn_audit(tids: list[int]) -> tuple[np.ndarray, np.ndarray, dict]:
        total_ffn_elems = 0
        exceed_cap250 = 0
        zero_elems = 0
        max_relu2 = 0.0
        p999_samples = []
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

                # `F4` Audit: exact `relu(fk)^2 > 250.0` binding rate across all 12 layers x 1024 tokens x 3072 FFN channels!
                total_ffn_elems += int(act2.numel())
                exceed_cap250 += int((act2 > 250.0).sum().item())
                zero_elems += int((fk2 <= 0.0).sum().item())
                cur_mx = float(act2.max().item())
                if cur_mx > max_relu2:
                    max_relu2 = cur_mx
                p999_samples.append(float(torch.quantile(act2.reshape(-1), 0.999).item()))

                x = x + act2 @ sd[p + "ffn.value.weight"].float().T
            x_np = x.cpu().numpy()
            x_ln = torch.nn.functional.layer_norm(x, (d_model,), sd["ln_out.weight"].float(), sd["ln_out.bias"].float(), eps=1e-5)
            logits = (x_ln @ sd["head.weight"].float().T).cpu().numpy()
        ffn_audit = {
            "total_ffn_activations_evaluated": total_ffn_elems,
            "cap250_threshold": 250.0,
            "activations_exceeding_cap250_count": exceed_cap250,
            "cap250_binding_rate_pct": round(100.0 * exceed_cap250 / max(1, total_ffn_elems), 6),
            "observed_global_max_relu2": round(max_relu2, 4),
            "observed_mean_layer_p999_relu2": round(float(np.mean(p999_samples)), 4),
            "fp32_exact_zero_sparsity_pct": round(100.0 * zero_elems / max(1, total_ffn_elems), 2),
        }
        return x_np, logits, ffn_audit

    def arkond_forward_logits(tids: list[int], skip_mode: int = 1) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        u16, _ = embed_tokens_bf16_u16(tids)
        tok_p = WORK / "e2e_1024_tokens.bin"
        st_p = WORK / f"e2e_1024_st_s{skip_mode}.bin"
        xo_p = WORK / f"e2e_1024_xo_s{skip_mode}.bin"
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

    # Build a rich 1,024-token multi-domain evaluation sequence (English science, Python code, Math, Russian prose)
    corpus_blocks = [
        "In numerical linear algebra, the Sherman-Morrison-Woodbury formula computes the inverse of a rank-k correction to an invertible matrix. "
        "Recurrent sequence models compress arbitrary-length histories into a fixed-dimensional state tensor updated at every time step without storing a growing key-value cache.\n",
        "def binary_search_leftmost(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n",
        "Theorem: For any positive integer n, the sum of the first n odd integers equals n^2, because 1 + 3 + 5 + ... + (2n - 1) = n * (1 + 2n - 1) / 2 = n^2. "
        "Similarly, fixed-point Q14.18 integer arithmetic eliminates non-associative IEEE-754 floating-point drift across x86_64 and ARM64 processors.\n",
        "Фиксированное рекуррентное состояние позволяет обрабатывать длинные технические документы, исходный код и математические выкладки при постоянном расходе оперативной памяти. "
        "Для точного поиска редких идентификаторов и цитат по прошлым байтам используется внешний суффиксный автомат ROSA-256 в оперативной памяти процессора.\n",
    ]
    full_corpus_txt = "\n".join(corpus_blocks * 10)
    corpus_ids_all = tok.encode(full_corpus_txt)
    assert len(corpus_ids_all) >= 1024, f"Corpus too short: {len(corpus_ids_all)}"
    probe_ids = list(corpus_ids_all[:1024])

    _, probe_x0_rt = embed_tokens_bf16_u16(probe_ids)
    py_res = hal_py.run_numpy(hal_py.quantize_embeddings_q16(probe_x0_rt))

    rep_s0, st_s0, x_s0, logits_ark0 = arkond_forward_logits(probe_ids, skip_mode=0)
    rep_s1, st_s1, x_s1, logits_ark1 = arkond_forward_logits(probe_ids, skip_mode=1)
    x_fp32, logits_fp32, ffn_cap250_audit = pytorch_fp32_forward_with_ffn_audit(probe_ids)

    diff_bits_s0_vs_py = int(np.sum(np.unpackbits((st_s0 ^ py_res["states_q18"].ravel()).view(np.uint8))))
    diff_bits_s1_vs_s0 = int(np.sum(np.unpackbits((st_s1 ^ st_s0).view(np.uint8))))
    diff_x_bits_s1_vs_py = int(np.sum(np.unpackbits((x_s1 ^ py_res["x_out_q16"]).view(np.uint8))))
    assert diff_bits_s0_vs_py == 0 and diff_bits_s1_vs_s0 == 0 and diff_x_bits_s1_vs_py == 0, "Bitwise Q14.18 mismatch!"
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
    ark_top5 = np.argpartition(logits_ark1, -5, axis=-1)[:, -5:]
    n_eval = len(probe_ids)
    top1_hits = int(np.sum(fp32_top1 == ark_top1))
    top5_hits = int(sum(1 for i in range(n_eval) if fp32_top1[i] in ark_top5[i]))

    # Mean KL(P_FP32 || P_Q14_18) across all 1,024 tokens in float64 log-softmax
    kl_vals = []
    for i in range(0, n_eval, 64):
        lf = logits_fp32[i : i + 64].astype(np.float64)
        la = logits_ark1[i : i + 64].astype(np.float64)
        lf_s = lf - np.max(lf, axis=-1, keepdims=True)
        la_s = la - np.max(la, axis=-1, keepdims=True)
        log_pf = lf_s - np.log(np.sum(np.exp(lf_s), axis=-1, keepdims=True))
        log_pa = la_s - np.log(np.sum(np.exp(la_s), axis=-1, keepdims=True))
        pf = np.exp(log_pf)
        kl_batch = np.sum(pf * (log_pf - log_pa), axis=-1)
        kl_vals.extend(kl_batch.tolist())
    mean_kl = float(np.mean(kl_vals))

    del sd
    gc.collect()

    out_e2e = {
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
            "probe_tokens": n_eval,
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
            "evaluated_tokens": n_eval,
            "final_12layer_hidden_cosine_similarity": round(cos_x_vs_fp32, 6),
            "vocab_65536_logits_cosine_similarity": round(cos_logits_vs_fp32, 6),
            "mean_kl_divergence_fp32_vs_q14_18": round(mean_kl, 6),
            "next_token_top1_agree_count": top1_hits,
            "next_token_top1_agreement_pct": round(100.0 * top1_hits / n_eval, 2),
            "next_token_top1_wilson_95_ci_pct": wilson_ci95(top1_hits, n_eval),
            "next_token_top5_recall_count": top5_hits,
            "next_token_top5_recall_pct": round(100.0 * top5_hits / n_eval, 2),
            "next_token_top5_wilson_95_ci_pct": wilson_ci95(top5_hits, n_eval),
        },
        "relu2_cap250_ffn_binding_audit": ffn_cap250_audit,
        "empirical_w0_decay_channel_audit": decay_hist,
        "greedy_generations_arkond_vs_fp32": prev_generations,
    }
    return out_e2e, tok

# ==============================================================================
# 2. Byte-Level ROSA-256 Suffix Automaton + Multi-Query Amortization Benchmark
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
# 3. Uncached Cold-Prefill Streaming Harness + Symmetric VRAM + Post-Hoc NIAH-30
# ==============================================================================
def ollama_unload(model: str) -> None:
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=45).read()
    time.sleep(2.0)

def flush_single_slot_cache(model: str, num_ctx: int, raw: bool = True) -> None:
    """Overwrites single-slot (`OLLAMA_NUM_PARALLEL=1`) prompt cache at position 0 with a unique token
    that shares 0 prefix bytes with `User✿...` or chat prompts, keeping weights warm in GPU VRAM!"""
    nonce = f"SLOT_CACHE_RESET_{uuid.uuid4().hex}"
    body = {
        "model": model,
        "prompt": nonce,
        "raw": raw,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 1, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=120).read()

def ollama_generate_stream_timed(
    model: str,
    prompt: str,
    num_predict: int = 48,
    num_ctx: int = 32768,
    stop: list[str] | None = None,
    raw: bool = True,
) -> dict:
    """Streams `/api/generate` to measure exact client wall-clock TTFT (`ms` to first non-empty token)
    plus exact server-reported `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`."""
    opts: dict = {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx}
    if stop:
        opts["stop"] = stop
    body = {"model": model, "prompt": prompt, "raw": raw, "stream": True, "options": opts}
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks_txt: list[str] = []
    final_pkt: dict = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw_ln in resp:
            if not raw_ln.strip():
                continue
            pkt = json.loads(raw_ln.decode("utf-8"))
            piece = str(pkt.get("response") or "")
            if piece and t_first is None:
                t_first = time.perf_counter()
            if piece:
                chunks_txt.append(piece)
            if pkt.get("done"):
                final_pkt = pkt
                if t_first is None:
                    t_first = time.perf_counter()
                break
    ttft_ms = ((t_first or time.perf_counter()) - t0) * 1000.0
    final_pkt["response"] = "".join(chunks_txt)
    final_pkt["wall_clock_ttft_ms"] = ttft_ms
    return final_pkt

def run_v103_cold_prefill_vram_and_posthoc_niah(rwkv_model: str, qwen_model: str, rwkv_tok: object, prev_niah_block: dict) -> dict:
    filler_sentences = [
        "The Pacific Ocean covers roughly one-third of the surface of the Earth and contains the Mariana Trench.",
        "Compiler register allocation typically constructs an interference graph and applies Chaitin-Briggs graph coloring.",
        "In linear algebra, the Sherman-Morrison-Woodbury identity expresses the inverse of a low-rank perturbation.",
        "Photosynthesis converts light energy into chemical energy stored inside carbohydrate molecules in chloroplasts.",
        "TCP congestion control uses slow start, congestion avoidance, fast retransmit, and selective acknowledgments.",
        "Thermodynamics establishes that total entropy of an isolated physical system never decreases over time.",
        "Cryptographic hash functions map arbitrary byte sequences onto fixed-width digests with collision resistance.",
        "Operating system virtual memory translates linear page addresses through multi-level hardware page tables.",
        "Fourier analysis decomposes periodic waveforms into orthogonal sinusoidal harmonics across frequency bands.",
        "Database write-ahead logging guarantees atomic transaction durability across unexpected power interruptions.",
    ]
    rng = np.random.default_rng(20261216)

    def make_exact_token_doc(target_toks: int, nonce_tag: str) -> str:
        prefix = f"User✿[COLD-{nonce_tag}] Summarize the main scientific topics mentioned below in two concise sentences:\n\n"
        suffix = "✿\nBot✿<think></think>"
        overhead = len(rwkv_tok.encode(prefix)) + len(rwkv_tok.encode(suffix))
        need_body = max(64, target_toks - overhead)
        parts: list[str] = []
        acc = 0
        # pre-measure sentence token lengths once
        sent_lens = [len(rwkv_tok.encode(s + " ")) for s in filler_sentences]
        while acc < need_body:
            ix = int(rng.integers(0, len(filler_sentences)))
            parts.append(filler_sentences[ix])
            acc += sent_lens[ix]
        return prefix + " ".join(parts) + suffix

    # 3A. Symmetric Varying-`num_ctx` VRAM Audit (`num_ctx = 2048, 4096, 8192, 16384, 32768`)
    set_status("3A/5 Симметричный замер VRAM при переменном num_ctx = 2K..32K (RWKV7-G1n-7.2B vs Qwen2.5-7B-Instruct)...")
    varying_ctx_rows = []
    rwkv_vram_by_ctx: dict[int, int] = {}
    qwen_vram_by_ctx: dict[int, int] = {}

    ollama_unload(qwen_model)
    for n_ctx in (2048, 4096, 8192, 16384, 32768):
        flush_single_slot_cache(rwkv_model, num_ctx=n_ctx, raw=True)
        p_warm = make_exact_token_doc(min(512, n_ctx // 2), f"rwctx{n_ctx}")
        ollama_generate_stream_timed(rwkv_model, p_warm, num_predict=8, num_ctx=n_ctx, stop=["✿"], raw=True)
        rwkv_vram_by_ctx[n_ctx] = gpu_vram_mib()
    ollama_unload(rwkv_model)

    for n_ctx in (2048, 4096, 8192, 16384, 32768):
        flush_single_slot_cache(qwen_model, num_ctx=n_ctx, raw=False)
        p_qw = f"[CTX-{n_ctx}-{uuid.uuid4().hex[:8]}] Reply with OK."
        ollama_generate_stream_timed(qwen_model, p_qw, num_predict=4, num_ctx=n_ctx, raw=False)
        qwen_vram_by_ctx[n_ctx] = gpu_vram_mib()
    ollama_unload(qwen_model)

    for n_ctx in (2048, 4096, 8192, 16384, 32768):
        varying_ctx_rows.append({
            "num_ctx": n_ctx,
            "rwkv7_g1n_7b2_q4_k_m_vram_mib": rwkv_vram_by_ctx[n_ctx],
            "qwen2_5_7b_instruct_q4_k_m_vram_mib": qwen_vram_by_ctx[n_ctx],
            "qwen_minus_rwkv_vram_mib": qwen_vram_by_ctx[n_ctx] - rwkv_vram_by_ctx[n_ctx],
        })

    # 3B. `F1` Fix: Uncached Cold `Prefill tok/s`, Wall-Clock `TTFT (ms)`, Decode `tok/s`, and Symmetric Fixed-`num_ctx=32768` VRAM
    set_status("3B/5 Замер честного ХОЛОДНОГО Prefill tok/s (0 кэша префикса!) + Wall-Clock TTFT + VRAM при fixed num_ctx=32768...")
    ctx_points = [512, 2048, 4096, 8192, 16384, 32000]
    rwkv_fixed_map: dict[int, dict] = {}

    # Warm load RWKV-7 once at num_ctx=32768 so weights stay in VRAM while slot cache is flushed before EVERY trial!
    flush_single_slot_cache(rwkv_model, num_ctx=32768, raw=True)
    for n_tok in ctx_points:
        n_reps = 3 if n_tok <= 16384 else 2
        cold_prefill_runs = []
        ttft_ms_runs = []
        tps_runs = []
        pc_counts = []
        vram_max = 0
        for rep_i in range(n_reps):
            flush_single_slot_cache(rwkv_model, num_ctx=32768, raw=True)
            p_trial = make_exact_token_doc(n_tok, f"rw-{n_tok}-r{rep_i}-{uuid.uuid4().hex[:8]}")
            res = ollama_generate_stream_timed(rwkv_model, p_trial, num_predict=48, num_ctx=32768, stop=["✿", "User✿"], raw=True)
            vram_max = max(vram_max, gpu_vram_mib())
            pc = int(res.get("prompt_eval_count") or 0)
            pd = int(res.get("prompt_eval_duration") or 1)
            ec = int(res.get("eval_count") or 0)
            ed = int(res.get("eval_duration") or 1)
            assert pc >= int(0.80 * n_tok), f"Prefix cache leak detected! Expected >= {int(0.8*n_tok)} prompt_eval_count, got {pc}"
            pc_counts.append(pc)
            cold_prefill_runs.append(pc / (pd / 1e9))
            ttft_ms_runs.append(float(res["wall_clock_ttft_ms"]))
            if ec > 0:
                tps_runs.append(ec / (ed / 1e9))
        rwkv_fixed_map[n_tok] = {
            "context_tokens": n_tok,
            "actual_prompt_eval_tokens_median": int(statistics.median(pc_counts)),
            "fixed_num_ctx": 32768,
            "rwkv7_vram_mib": vram_max,
            "prefill_tok_s_median": round(statistics.median(cold_prefill_runs), 1),
            "prefill_tok_s_min": round(min(cold_prefill_runs), 1),
            "prefill_tok_s_max": round(max(cold_prefill_runs), 1),
            "wall_clock_ttft_ms_median": round(statistics.median(ttft_ms_runs), 1),
            "decode_tok_s_median": round(statistics.median(tps_runs), 2),
            "decode_tok_s_min": round(min(tps_runs), 2),
            "decode_tok_s_max": round(max(tps_runs), 2),
        }
    ollama_unload(rwkv_model)

    # Symmetric fixed `num_ctx = 32768` sweep on `Qwen2.5-7B-Instruct Q4_K_M`!
    set_status("3C/5 Симметричный холодный прогон Qwen2.5-7B-Instruct Q4_K_M при fixed num_ctx=32768 (512..32000 токенов)...")
    flush_single_slot_cache(qwen_model, num_ctx=32768, raw=False)
    scaling_rows = []
    for n_tok in ctx_points:
        n_reps_q = 2 if n_tok <= 16384 else 1
        q_prefill_runs = []
        q_ttft_runs = []
        q_tps_runs = []
        q_pc_counts = []
        q_vram_max = 0
        for rep_i in range(n_reps_q):
            flush_single_slot_cache(qwen_model, num_ctx=32768, raw=False)
            p_raw = make_exact_token_doc(n_tok, f"qw-{n_tok}-r{rep_i}-{uuid.uuid4().hex[:8]}")
            # Strip RWKV markers for Qwen raw=False template
            p_clean = p_raw.replace("User✿", "").replace("✿\nBot✿<think></think>", "\n\nTwo-sentence summary:")
            res_q = ollama_generate_stream_timed(qwen_model, p_clean, num_predict=48, num_ctx=32768, raw=False)
            q_vram_max = max(q_vram_max, gpu_vram_mib())
            pc_q = int(res_q.get("prompt_eval_count") or 0)
            pd_q = int(res_q.get("prompt_eval_duration") or 1)
            ec_q = int(res_q.get("eval_count") or 0)
            ed_q = int(res_q.get("eval_duration") or 1)
            q_pc_counts.append(pc_q)
            if pc_q > 0:
                q_prefill_runs.append(pc_q / (pd_q / 1e9))
            q_ttft_runs.append(float(res_q["wall_clock_ttft_ms"]))
            if ec_q > 0:
                q_tps_runs.append(ec_q / (ed_q / 1e9))
        row_merged = dict(rwkv_fixed_map[n_tok])
        row_merged["qwen2_5_7b_vram_fixed32k_mib"] = q_vram_max
        row_merged["qwen2_5_7b_prompt_eval_tokens"] = int(statistics.median(q_pc_counts)) if q_pc_counts else 0
        row_merged["qwen2_5_7b_prefill_tok_s_median"] = round(statistics.median(q_prefill_runs), 1) if q_prefill_runs else 0.0
        row_merged["qwen2_5_7b_ttft_ms_median"] = round(statistics.median(q_ttft_runs), 1) if q_ttft_runs else 0.0
        row_merged["qwen2_5_7b_decode_tok_s_median"] = round(statistics.median(q_tps_runs), 2) if q_tps_runs else 0.0
        scaling_rows.append(row_merged)
    ollama_unload(qwen_model)

    # 4. Full `N = 30` Unprimed Post-Hoc `16,384`-Token `Passkey NIAH` (`16K Document -> Question ONLY at the End`)
    set_status("4/5 Полный N=30 Post-Hoc Unprimed Passkey NIAH (16K документ -> вопрос ТОЛЬКО в конце, Plain RWKV-7 vs ROSA-256)...")
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    trials = []
    for rep_i in range(6):
        for d_frac in depths:
            pkey = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), size=8))
            trials.append((rep_i, d_frac, pkey))

    posthoc_plain_hits = 0
    posthoc_rosa_hits = 0
    b_post_plain_only = 0
    c_post_rosa_only = 0
    rosa_build_ms_list = []
    rosa_lookup_us_list = []
    posthoc_by_depth: dict[str, dict[str, int]] = {f"{int(d*100)}%": {"n": 0, "plain_hits": 0, "rosa_hits": 0} for d in depths}

    n_sent_16k = 16384 // 17
    flush_single_slot_cache(rwkv_model, num_ctx=20480, raw=True)
    for t_idx, (_, d_frac, pkey) in enumerate(trials):
        d_key = f"{int(d_frac*100)}%"
        posthoc_by_depth[d_key]["n"] += 1
        sents = [filler_sentences[int(rng.integers(0, len(filler_sentences)))] for _ in range(n_sent_16k)]
        ins_idx = max(1, min(len(sents) - 1, int(len(sents) * d_frac)))
        sents.insert(ins_idx, f"CONFIDENTIAL ARCHIVE ENTRY: RECORD_PASSKEY_ALPHA={pkey}; END ENTRY.")
        doc = f"[ARCHIVE-LOG-{uuid.uuid4().hex[:10]}] " + " ".join(sents)
        doc_b = doc.encode("utf-8")

        # Post-Hoc Arm 1: Unprimed `16K Document -> Question asked ONLY after the entire document`!
        q_posthoc = "What was the exact 8-character value assigned to RECORD_PASSKEY_ALPHA= earlier in the archive log?"
        p_posthoc_plain = (
            f"User✿{doc}\n\n"
            f"Question: {q_posthoc} Reply with ONLY the 8-character key.✿\n"
            f"Bot✿<think></think>RECORD_PASSKEY_ALPHA="
        )
        flush_single_slot_cache(rwkv_model, num_ctx=20480, raw=True)
        r_pl = ollama_generate_stream_timed(rwkv_model, p_posthoc_plain, num_predict=16, num_ctx=20480, stop=[";", "✿", "\n", " "], raw=True)
        pl_ok = (str(r_pl.get("response") or "").strip()[:8] == pkey)
        if pl_ok:
            posthoc_plain_hits += 1
            posthoc_by_depth[d_key]["plain_hits"] += 1

        # Post-Hoc Arm 2: System-Level RAG (`ROSA-256` one-time index build + `O(|q|)` query walk -> `RWKV-7`)
        tb0 = time.perf_counter_ns()
        sam = OnlineSuffixAutomaton256()
        sam.extend(doc_b)
        tb1 = time.perf_counter_ns()
        rosa_build_ms_list.append((tb1 - tb0) / 1e6)

        tq0 = time.perf_counter_ns()
        span_b, _ = sam.longest_query_anchor_span(doc_b, q_posthoc.encode("utf-8"), window_after=24)
        tq1 = time.perf_counter_ns()
        rosa_lookup_us_list.append((tq1 - tq0) / 1000.0)
        span_txt = span_b.decode("utf-8", errors="ignore")

        p_posthoc_rag = (
            f"User✿Question: {q_posthoc}\n"
            f"Retrieved exact byte span from ROSA-256 index: `{span_txt}`\n"
            f"Reply with ONLY the 8-character key.✿\nBot✿<think></think>RECORD_PASSKEY_ALPHA="
        )
        r_rg = ollama_generate_stream_timed(rwkv_model, p_posthoc_rag, num_predict=16, num_ctx=2048, stop=[";", "✿", "\n", " ", "`"], raw=True)
        rg_ok = (str(r_rg.get("response") or "").strip()[:8] == pkey)
        if rg_ok:
            posthoc_rosa_hits += 1
            posthoc_by_depth[d_key]["rosa_hits"] += 1

        if pl_ok and not rg_ok:
            b_post_plain_only += 1
        elif rg_ok and not pl_ok:
            c_post_rosa_only += 1

    # 5. Multi-Query `ROSA-256` Amortization Benchmark (`Q = 1, 10, 100, 500, 1000` queries on a 16K-token / ~105 KiB document)
    set_status("5/5 Замер многозапросной амортизации ROSA-256 (build_ms + Q * lookup_us при Q = 1..1000)...")
    sents_mq = [filler_sentences[int(rng.integers(0, len(filler_sentences)))] for _ in range(n_sent_16k)]
    mq_keys = []
    for k_i in range(25):
        pk_i = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), size=8))
        pos_i = max(1, min(len(sents_mq) - 1, int(len(sents_mq) * ((k_i + 1) / 26.0))))
        sents_mq.insert(pos_i, f"MODULE_ENTRY_{k_i:02d}_SIGNATURE={pk_i};")
        mq_keys.append((f"What value was assigned to MODULE_ENTRY_{k_i:02d}_SIGNATURE= in the log?".encode("utf-8"), pk_i.encode("ascii")))
    mq_doc_b = (" ".join(sents_mq)).encode("utf-8")

    tb0 = time.perf_counter_ns()
    sam_mq = OnlineSuffixAutomaton256()
    sam_mq.extend(mq_doc_b)
    mq_build_ms = (time.perf_counter_ns() - tb0) / 1e6

    # Compare arbitrary Longest-Common-Substring (LCS) anchor search without knowing which prefix appears in the query:
    # Naive `O(|doc| * |q|)` dynamic/sliding-window LCS vs `O(|q|)` ROSA-256 suffix-automaton walk!
    def naive_lcs_anchor_scan(hay: bytes, q_b: bytes, window_after: int = 24) -> bytes:
        best_l = 0
        best_pos = -1
        ql = len(q_b)
        # Check longest matching substring >= 10 B via sliding `bytes.find`
        for i in range(0, ql - 9):
            if ql - i <= best_l:
                break
            if hay.find(q_b[i : i + max(10, best_l + 1)]) < 0:
                continue
            for l_cand in range(max(10, best_l + 1), ql - i + 1):
                ix = hay.find(q_b[i : i + l_cand])
                if ix >= 0:
                    best_l = l_cand
                    best_pos = ix
                else:
                    break
        if best_l < 10 or best_pos < 0:
            return b""
        return hay[best_pos : min(len(hay), best_pos + best_l + window_after)]

    mq_rows = []
    for q_cnt in (1, 10, 100, 500, 1000):
        qs = [mq_keys[i % len(mq_keys)] for i in range(q_cnt)]
        t_r0 = time.perf_counter_ns()
        r_hits = 0
        for qb, gold_b in qs:
            sp, _ = sam_mq.longest_query_anchor_span(mq_doc_b, qb, window_after=24)
            if gold_b in sp:
                r_hits += 1
        rosa_walk_only_ms = (time.perf_counter_ns() - t_r0) / 1e6

        t_n0 = time.perf_counter_ns()
        n_hits = 0
        for qb, gold_b in qs:
            sp_n = naive_lcs_anchor_scan(mq_doc_b, qb, window_after=24)
            if gold_b in sp_n:
                n_hits += 1
        naive_lcs_total_ms = (time.perf_counter_ns() - t_n0) / 1e6

        mq_rows.append({
            "num_queries": q_cnt,
            "rosa256_one_time_python_build_ms": round(mq_build_ms, 2),
            "rosa256_queries_only_ms": round(rosa_walk_only_ms, 3),
            "rosa256_total_with_python_build_ms": round(mq_build_ms + rosa_walk_only_ms, 2),
            "unindexed_sliding_lcs_scan_total_ms": round(naive_lcs_total_ms, 2),
            "query_walk_speedup_after_index": round(naive_lcs_total_ms / max(rosa_walk_only_ms, 1e-4), 1),
            "exact_hits": r_hits,
        })

    n_tr = len(trials)
    merged_niah = dict(prev_niah_block["passkey_niah_16384_n30_controlled_ablation"])
    merged_niah["unprimed_posthoc_16384_n30_doc_then_question"] = {
        "protocol": "16,384-token document streamed FIRST with zero prior question hint -> question asked ONLY at the very end (`Doc -> Question`)",
        "n_independent_trials": n_tr,
        "depths_tested": depths,
        "plain_rwkv7_posthoc_unprimed": {
            "hits": posthoc_plain_hits,
            "recall_pct": round(100.0 * posthoc_plain_hits / n_tr, 2),
            "wilson_95_ci_pct": wilson_ci95(posthoc_plain_hits, n_tr),
        },
        "system_rag_rosa256_plus_rwkv7_posthoc": {
            "hits": posthoc_rosa_hits,
            "recall_pct": round(100.0 * posthoc_rosa_hits / n_tr, 2),
            "wilson_95_ci_pct": wilson_ci95(posthoc_rosa_hits, n_tr),
            "median_python_index_build_ms": round(statistics.median(rosa_build_ms_list), 2),
            "median_query_lookup_us": round(statistics.median(rosa_lookup_us_list), 2),
        },
        "paired_mcnemar_posthoc_rosa_vs_plain": {
            "plain_only_wins": b_post_plain_only,
            "rosa_rag_only_wins": c_post_rosa_only,
            "two_sided_exact_p_value": exact_mcnemar_two_sided_p(b_post_plain_only, c_post_rosa_only),
        },
        "breakdown_by_needle_depth": posthoc_by_depth,
    }
    merged_niah["rosa256_multiquery_amortization_16k_doc"] = {
        "document_bytes": len(mq_doc_b),
        "packed_c_struct_kib": round(sam_mq.packed_c_struct_bytes() / 1024.0, 1),
        "automaton_states": len(sam_mq.next),
        "rows": mq_rows,
    }

    return {
        "fixed_num_ctx_32768_scaling": scaling_rows,
        "symmetric_varying_num_ctx_vram": varying_ctx_rows,
        "kv_cache_vram_contrast_single_slot": {
            "rwkv7_g1n_7b2_q4_k_m_vram_at_4k_ctx_mib": rwkv_vram_by_ctx[4096],
            "rwkv7_g1n_7b2_q4_k_m_vram_at_32k_ctx_mib": scaling_rows[-1]["rwkv7_vram_mib"],
            "rwkv7_g1n_7b2_vram_delta_4k_to_32k_ctx_mib": rwkv_vram_by_ctx[32768] - rwkv_vram_by_ctx[4096],
            "rwkv7_g1n_7b2_vram_delta_512_to_32768_tokens_mib": scaling_rows[-1]["rwkv7_vram_mib"] - scaling_rows[0]["rwkv7_vram_mib"],
            "qwen2_5_7b_instruct_q4_k_m_vram_at_4k_ctx_mib": qwen_vram_by_ctx[4096],
            "qwen2_5_7b_instruct_q4_k_m_vram_at_32k_ctx_mib": qwen_vram_by_ctx[32768],
            "qwen2_5_7b_kv_cache_vram_growth_4k_to_32k_mib": qwen_vram_by_ctx[32768] - qwen_vram_by_ctx[4096],
            "qwen2_5_7b_fixed32k_vram_at_32k_tokens_mib": scaling_rows[-1]["qwen2_5_7b_vram_fixed32k_mib"],
        },
        "passkey_niah_16384_n30_controlled_ablation": merged_niah,
    }

def main() -> None:
    t_start = time.time()
    base_v102 = json.loads((WORK / "base_v102.json").read_text(encoding="utf-8"))

    set_status("1/5 Установка zstd, gcc/objdump и GPU Ollama на Tesla T4...")
    if not shutil.which("zstd") or not shutil.which("objdump"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "binutils", "build-essential", "pciutils"], check=True)
    if not shutil.which("ollama"):
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)

    set_status("2/5 Прогон 1,024 реальных токенов через скомпилированный C11 arkond (hal_q14_18.o, 0 float) + аудит relu2_cap250 (37.7M активаций)...")
    prev_gens = base_v102["arkond_e2e_real_rwkv7_0b1"]["greedy_generations_arkond_vs_fp32"]
    e2e_1024, rwkv_tok = run_arkond_e2e_1024tok_rwkv7_0b1(prev_gens)

    set_status("3/5 Параллельное скачивание весов RWKV7-G1n-7.2B Q4_K_M (8 потоков HTTP Range) + Qwen2.5-7B-Instruct Q4_K_M в single-slot Ollama...")
    gguf_p = WORK / "arkon2-7b2-Q4_K_M.gguf"
    parallel_download(GGUF_URL_REMOTE, gguf_p, n_thr=8, expected_sha=EXPECTED_GGUF_SHA_REMOTE)
    assert sha256_file(gguf_p) == EXPECTED_GGUF_SHA_REMOTE, "GGUF SHA-256 mismatch"

    subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
    time.sleep(1.5)
    ol_env1 = {**os.environ, "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_FLASH_ATTENTION": "1"}
    log1_p = WORK / "ollama_v103_single_slot.log"
    lf1 = open(log1_p, "w", encoding="utf-8")
    srv1 = subprocess.Popen(["ollama", "serve"], stdout=lf1, stderr=subprocess.STDOUT, env=ol_env1)
    for _ in range(30):
        try:
            if urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1.0)

    (WORK / "Modelfile.bench103").write_text(f'FROM {gguf_p}\nSYSTEM ""\nPARAMETER temperature 0.0\n', encoding="utf-8")
    subprocess.run(["ollama", "create", "rwkv7-g1n-v103:latest", "-f", str(WORK / "Modelfile.bench103")], env=ol_env1, check=True)
    subprocess.run(["ollama", "pull", "qwen2.5:7b-instruct-q4_K_M"], env=ol_env1, check=True)

    # Unlink raw `.gguf` immediately after Ollama registers its content-addressed blob!
    gguf_p.unlink(missing_ok=True)

    vram_niah_v103 = run_v103_cold_prefill_vram_and_posthoc_niah(
        "rwkv7-g1n-v103:latest",
        "qwen2.5:7b-instruct-q4_K_M",
        rwkv_tok,
        base_v102["vram_scaling_and_niah_n30"],
    )
    env_now = gpu_info()
    srv1.terminate()

    out_v103 = dict(base_v102)
    out_v103["version"] = "1.0.3"
    out_v103["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_v103["v1_0_3_patch_elapsed_sec"] = round(time.time() - t_start, 1)
    out_v103["environment"] = env_now
    out_v103["arkond_e2e_real_rwkv7_0b1"] = e2e_1024
    out_v103["vram_scaling_and_niah_n30"] = vram_niah_v103

    RESULT_P.write_text(json.dumps(out_v103, ensure_ascii=False, indent=2), encoding="utf-8")
    set_status("BENCH_V103_COMPLETE")
    print("===BENCH_V103_DONE===", flush=True)

if __name__ == "__main__":
    main()
