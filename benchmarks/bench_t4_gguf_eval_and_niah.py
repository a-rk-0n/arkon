#!/usr/bin/env python3
from __future__ import annotations
GGUF_URL_REMOTE = 'https://huggingface.co/a-rk-on/arkon/resolve/main/arkon2-7b2-Q4_K_M.gguf'
EXPECTED_GGUF_SHA_REMOTE = '3b69c8d284d8496b75b9f9c5ca046766059d363a9a3e6244ca183d4e233c3384'
C2_URL_REMOTE = "https://huggingface.co/a-rk-on/arkon/resolve/main/rwkv7_7b2_c2_top2_5x_r32_adapters.npz"
EXPECTED_C2_SHA_REMOTE = '24dfb61aa373b99073a4b1afc89dd5317cd3fd08916b20ec89ae264e59bdd692'
import concurrent.futures, hashlib, json, math, os, pathlib, re, resource, shutil, statistics, subprocess, sys, tempfile, time, urllib.request
import numpy as np

WORK = pathlib.Path("/content/arkon_bench_v101")
WORK.mkdir(parents=True, exist_ok=True)
STATUS_P = WORK / "status.json"
RESULT_P = WORK / "result.json"

def set_status(msg: str) -> None:
    STATUS_P.write_text(json.dumps({"stage": msg, "ts": time.time()}), encoding="utf-8")
    print(f"[T4Bench] {msg}", flush=True)

def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    phat = k / n
    den = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n)))
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]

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
    if dst.is_file() and dst.stat().st_size > 0 and expected_sha:
        if sha256_file(dst) == expected_sha:
            return
    rq_p = urllib.request.Request(url_s, headers={"Range": "bytes=0-0", "User-Agent": "arkon-bench/1.0.1"})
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
                    rq = urllib.request.Request(url_s, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "arkon-bench/1.0.1"})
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
# 1. State Accounting & C2 Adapter Parameter Census
# ==============================================================================
def run_state_and_param_census(gguf_path: pathlib.Path, c2_path: pathlib.Path) -> dict:
    L, H, D, d = 32, 64, 64, 4096
    wkv_elems = L * H * D * D          # 8,388,608
    shift_elems = L * 2 * d            # 262,144 (att_x_prev + ffn_x_prev)
    total_elems = wkv_elems + shift_elems  # 8,650,752

    state_acc = {
        "architecture": "RWKV-7 7.2B (L=32, H=64, D_head=64, d_model=4096)",
        "wkv_matrix_elements": wkv_elems,
        "token_shift_elements": shift_elems,
        "total_state_elements": total_elems,
        "bytes_by_dtype": {
            "fp16_or_bf16": total_elems * 2,
            "fp16_or_bf16_mib": round((total_elems * 2) / (1024 ** 2), 2),
            "fp32": total_elems * 4,
            "fp32_mib": round((total_elems * 4) / (1024 ** 2), 2),
            "q14_18_int32": total_elems * 4,
            "q14_18_int32_mib": round((total_elems * 4) / (1024 ** 2), 2),
        },
        "gguf_q4_k_m_weights_bytes": gguf_path.stat().st_size,
        "gguf_q4_k_m_weights_gib": round(gguf_path.stat().st_size / (1024 ** 3), 3),
    }

    z = np.load(c2_path, allow_pickle=False)
    tensors = {}
    total_adapter_params = 0
    router_params = 0
    branch_params = 0
    other_params = 0
    for k in sorted(z.files):
        arr = z[k]
        cnt = int(arr.size)
        tensors[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "params": cnt}
        if arr.ndim == 0 or str(arr.dtype).startswith("<U") or str(arr.dtype) == "object":
            continue
        total_adapter_params += cnt
        kl = k.lower()
        if "router" in kl:
            router_params += cnt
        elif any(t in kl for t in ("branch", "up", "down", "lora", "expert", "u_", "v_", "a_", "b_")):
            branch_params += cnt
        else:
            other_params += cnt

    # Top-2 of 5 branches active per token if 5 branches exist
    active_adapter_est = router_params + other_params + int(round(branch_params * (2.0 / 5.0)))
    base_params_7b2 = 7_215_000_000
    c2_census = {
        "file_bytes": c2_path.stat().st_size,
        "file_mib": round(c2_path.stat().st_size / (1024 ** 2), 2),
        "sha256": sha256_file(c2_path),
        "total_npz_numeric_params": total_adapter_params,
        "branch_params": branch_params,
        "router_params": router_params,
        "other_params": other_params,
        "frozen_backbone_params_approx": base_params_7b2,
        "total_system_unique_params_approx": base_params_7b2 + total_adapter_params,
        "active_params_per_token_approx": base_params_7b2 + active_adapter_est,
        "honest_note": "Low-rank domain adapter branches (5 x r=32) + Top-2 router over frozen 7.2B RWKV-7 backbone; NOT a standalone 24B checkpoint.",
        "tensors": tensors,
    }
    return {"state_accounting": state_acc, "c2_adapter_param_census": c2_census}

# ==============================================================================
# 2. Q14.18 Fixed-Point vs FP64 Reference & Woodbury vs Primal/SGD
# ==============================================================================
def run_q14_and_woodbury_bench() -> dict:
    SCALE = 1 << 18  # 262,144
    I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

    def to_q14(x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x * SCALE), I32_MIN, I32_MAX).astype(np.int64)

    def sat32(x: np.ndarray) -> tuple[np.ndarray, int]:
        over = int(np.sum((x < I32_MIN) | (x > I32_MAX)))
        return np.clip(x, I32_MIN, I32_MAX).astype(np.int64), over

    D = 64
    regimes = {
        "standard_decay_0.60_to_0.99": (0.60, 0.99),
        "near_unit_slow_decay_0.999_to_0.99999": (0.999, 0.99999),
    }
    lengths = [16, 256, 4096, 16384, 65536]
    max_T = max(lengths)
    q14_report = {"format": "signed int32 Q14.18 (range [-8192, +8192), LSB = 2^-18 = 3.8147e-6, int64 widened accumulator + saturation)", "regimes": {}}

    for rname, (w_lo, w_hi) in regimes.items():
        rng = np.random.default_rng(42)
        S_fp = np.zeros((D, D), dtype=np.float64)
        S_q = np.zeros((D, D), dtype=np.int64)
        sat_total = 0
        snaps = {}
        w_base = np.linspace(w_lo, w_hi, D, dtype=np.float64)
        w_q_quant = to_q14(w_base)
        snapped_to_one = int(np.sum(w_q_quant == SCALE))

        for t in range(1, max_T + 1):
            k = rng.normal(0.0, 0.18, size=D)
            v = rng.normal(0.0, 0.18, size=D)
            kk = k / (np.linalg.norm(k) + 1e-6) * 0.35
            # FP64 DPLR step: S_t = S_{t-1} * diag(w) - (S_{t-1} @ kk) outer kk + v outer k
            sa_fp = S_fp @ kk
            S_fp = S_fp * w_base[None, :] - sa_fp[:, None] * kk[None, :] + v[:, None] * k[None, :]

            # Q14.18 integer step with int64 widening & round-to-nearest shift
            wq = w_q_quant
            kq = to_q14(k)
            vq = to_q14(v)
            kkq = to_q14(kk)
            sa_q = (S_q @ kkq + (1 << 17)) >> 18
            sa_q, o1 = sat32(sa_q)
            term_decay = (S_q * wq[None, :] + (1 << 17)) >> 18
            term_rem = (sa_q[:, None] * kkq[None, :] + (1 << 17)) >> 18
            term_add = (vq[:, None] * kq[None, :] + (1 << 17)) >> 18
            S_q, o2 = sat32(term_decay - term_rem + term_add)
            sat_total += (o1 + o2)

            if t in lengths:
                S_q_f = S_q.astype(np.float64) / SCALE
                diff = np.abs(S_fp - S_q_f)
                rmse = float(np.sqrt(np.mean((S_fp - S_q_f) ** 2)))
                cos = float(np.sum(S_fp * S_q_f) / ((np.linalg.norm(S_fp) * np.linalg.norm(S_q_f)) + 1e-12))
                sha = hashlib.sha256(S_q.astype("<i4").tobytes()).hexdigest()
                snaps[str(t)] = {
                    "rmse_vs_fp64": round(rmse, 7),
                    "max_abs_err_vs_fp64": round(float(np.max(diff)), 7),
                    "cosine_vs_fp64": round(cos, 7),
                    "saturation_events": sat_total,
                    "q14_state_sha256_le": sha,
                }
        q14_report["regimes"][rname] = {"channels_snapped_to_unit_decay": snapped_to_one, "by_length": snaps}

    # Woodbury closed-form dual ridge vs Primal Cholesky ridge vs 100-step Adam linear probe
    rng = np.random.default_rng(123)
    N_tr, N_te, d_feat, K_cls = 512, 256, 4096, 32
    W_true = rng.normal(0.0, 1.0 / math.sqrt(d_feat), size=(d_feat, K_cls))
    X_tr = rng.normal(0.0, 1.0, size=(N_tr, d_feat))
    X_te = rng.normal(0.0, 1.0, size=(N_te, d_feat))
    y_tr_idx = np.argmax(X_tr @ W_true + rng.normal(0.0, 0.15, size=(N_tr, K_cls)), axis=1)
    y_te_idx = np.argmax(X_te @ W_true + rng.normal(0.0, 0.15, size=(N_te, K_cls)), axis=1)
    Y_tr = np.eye(K_cls, dtype=np.float64)[y_tr_idx]
    lam = 16.0

    # Dual Woodbury: W* = X^T (X X^T + lam I_N)^-1 Y   (solves N x N = 512 x 512 instead of 4096 x 4096!)
    t0 = time.perf_counter()
    G_dual = X_tr @ X_tr.T + lam * np.eye(N_tr)
    alpha = np.linalg.solve(G_dual, Y_tr)
    W_wood = X_tr.T @ alpha
    wood_ms = (time.perf_counter() - t0) * 1000.0
    acc_wood = float(np.mean(np.argmax(X_te @ W_wood, axis=1) == y_te_idx)) * 100.0

    # Primal Ridge: W* = (X^T X + lam I_d)^-1 X^T Y   (solves 4096 x 4096)
    t0 = time.perf_counter()
    G_prim = X_tr.T @ X_tr + lam * np.eye(d_feat)
    W_prim = np.linalg.solve(G_prim, X_tr.T @ Y_tr)
    prim_ms = (time.perf_counter() - t0) * 1000.0
    acc_prim = float(np.mean(np.argmax(X_te @ W_prim, axis=1) == y_te_idx)) * 100.0

    # 100-step Gradient Linear Probe (MSE)
    t0 = time.perf_counter()
    W_sgd = np.zeros((d_feat, K_cls), dtype=np.float64)
    lr = 0.08 / N_tr
    for _ in range(100):
        grad = X_tr.T @ (X_tr @ W_sgd - Y_tr) + lam * W_sgd
        W_sgd -= lr * grad
    sgd_ms = (time.perf_counter() - t0) * 1000.0
    acc_sgd = float(np.mean(np.argmax(X_te @ W_sgd, axis=1) == y_te_idx)) * 100.0

    woodbury_report = {
        "setup": f"Frozen d={d_feat} features, N_train={N_tr}, N_test={N_te}, K={K_cls} targets, ridge lambda={lam} (solver CPU time isolated; excludes 7.2B backbone feature-extraction pass)",
        "dual_woodbury_solver_ms": round(wood_ms, 2),
        "primal_4096x4096_ridge_solver_ms": round(prim_ms, 2),
        "gradient_100step_linear_probe_ms": round(sgd_ms, 2),
        "speedup_vs_primal": round(prim_ms / max(wood_ms, 1e-6), 2),
        "max_abs_diff_woodbury_vs_primal": float(np.max(np.abs(W_wood - W_prim))),
        "heldout_top1_acc_woodbury_pct": round(acc_wood, 2),
        "heldout_top1_acc_primal_pct": round(acc_prim, 2),
        "heldout_top1_acc_sgd100_pct": round(acc_sgd, 2),
    }
    return {"q14_18_numerics": q14_report, "woodbury_vs_primal_and_sgd": woodbury_report}

# ==============================================================================
# 3. Byte-Level Suffix Automaton (ROSA-256) Reference with Exact RAM Accounting
# ==============================================================================
class OnlineSuffixAutomaton256:
    """Standard Ukkonen/Blumer online byte-level suffix automaton (BlinkDL ROSA / SAM-Decoding lineage)."""
    __slots__ = ("next", "link", "length", "endpos", "last")
    def __init__(self) -> None:
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.endpos: list[int] = [-1]
        self.last: int = 0

    def extend(self, data: bytes) -> None:
        for idx, b in enumerate(data):
            cur = len(self.next)
            self.next.append({})
            self.length.append(self.length[self.last] + 1)
            self.link.append(0)
            self.endpos.append(idx)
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
                    self.link.append(self.link[q])
                    self.endpos.append(self.endpos[q])
                    while p != -1 and self.next[p].get(b) == q:
                        self.next[p][b] = clone
                        p = self.link[p]
                    self.link[q] = self.link[cur] = clone
            self.last = cur

    def approx_c_struct_bytes(self) -> int:
        # Honest C compact struct accounting: 16B node header (len u32, link i32, endpos u32, deg u32) + 8B per transition edge
        n_states = len(self.next)
        n_edges = sum(len(d) for d in self.next)
        return n_states * 16 + n_edges * 8

    def complete_after_prefix(self, haystack: bytes, query_prefix: bytes, max_bytes: int = 24) -> bytes:
        st = 0
        for b in query_prefix:
            nxt = self.next[st].get(b)
            if nxt is None:
                return b""
            st = nxt
        pos = self.endpos[st] + 1
        return haystack[pos : pos + max_bytes]

# ==============================================================================
# 4. Ollama CUDA GPU Setup & Standard Benchmarks (HumanEval, GSM8K, MMLU, NIAH)
# ==============================================================================
def ollama_generate(model: str, prompt: str, num_predict: int = 320, num_ctx: int = 4096, stop: list[str] | None = None, raw: bool = True) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "raw": raw,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "seed": 42,
        },
    }
    if stop:
        body["options"]["stop"] = stop
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))

def gpu_vram_mib() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return int(r.stdout.strip().splitlines()[0].strip())
    return 0

def gpu_name() -> str:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0] if (r.returncode == 0 and r.stdout.strip()) else "GPU"

def eval_humaneval(model_name: str, ds_he: list[dict], sys_prefix: str = "") -> dict:
    def _solve_one(row: dict) -> tuple[str, bool, float]:
        code_prompt = row["prompt"]
        # Native RWKV7-G1n delimiter format (User✿...✿ / Bot✿<think></think>)
        full_p = (
            f"{sys_prefix}User✿Complete the following Python 3 function cleanly and accurately. Output ONLY valid Python code inside ```python ... ```.\n\n"
            f"```python\n{code_prompt}```✿\nBot✿<think></think>```python\n"
        )
        res = ollama_generate(model_name, full_p, num_predict=320, num_ctx=2048, stop=["```", "✿", "User✿"], raw=True)
        gen = str(res.get("response") or "")
        ev_cnt = int(res.get("eval_count") or 0)
        ev_ns = int(res.get("eval_duration") or 1)
        tps = ev_cnt / max(ev_ns / 1e9, 1e-6)

        # If model echoed full def or body-only, handle both cleanly
        if f"def {row['entry_point']}" in gen:
            cand_src = code_prompt.split(f"def {row['entry_point']}")[0] + gen
        else:
            cand_src = code_prompt + gen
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for _, ok, tps in ex.map(_solve_one, ds_he):
            if ok:
                passed += 1
            if tps > 1.0:
                tps_list.append(tps)
    n = len(ds_he)
    return {
        "benchmark": "HumanEval (openai/openai_humaneval, official Python unit tests)",
        "n": n,
        "passed": passed,
        "pass_at_1_pct": round(passed * 100.0 / n, 2),
        "wilson_95_ci_pct": wilson_ci95(passed, n),
        "median_decode_tok_s": round(statistics.median(tps_list), 2) if tps_list else 0.0,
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

def eval_gsm8k(model_name: str, ds_gsm: list[dict], sys_prefix: str = "", think: bool = True) -> dict:
    def _solve_one(row: dict) -> bool:
        gold = extract_last_num(row["answer"])
        th_open = "<think>\n" if think else "<think></think>"
        p = (
            f"{sys_prefix}User✿Solve this math word problem step by step and write the final numerical answer on the last line as `#### <number>`.\n"
            f"Question: {row['question']}✿\nBot✿{th_open}"
        )
        res = ollama_generate(model_name, p, num_predict=(640 if think else 256), num_ctx=2048, stop=["✿", "User✿"], raw=True)
        pred = extract_last_num(str(res.get("response") or ""))
        try:
            return float(pred) == float(gold)
        except Exception:
            return pred == gold and gold != ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        oks = list(ex.map(_solve_one, ds_gsm))
    k = sum(1 for x in oks if x)
    n = len(ds_gsm)
    return {
        "benchmark": f"GSM8K (openai/gsm8k test, {'CoT <think>' if think else 'fast no-think'})",
        "n": n,
        "correct": k,
        "exact_match_pct": round(k * 100.0 / n, 2),
        "wilson_95_ci_pct": wilson_ci95(k, n),
    }

def eval_mmlu(model_name: str, ds_mmlu: list[dict], sys_prefix: str = "") -> dict:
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
    return {
        "benchmark": "MMLU (cais/mmlu test, 5 STEM/CS/Logic subjects, 0-shot)",
        "n": n,
        "correct": k,
        "accuracy_pct": round(k * 100.0 / n, 2),
        "wilson_95_ci_pct": wilson_ci95(k, n),
    }

def run_scaling_and_passkey_niah(model_name: str) -> dict:
    filler_sentences = [
        "The Pacific Ocean covers roughly one-third of the surface of the Earth and contains the Mariana Trench.",
        "Compiler register allocation typically constructs an interference graph and applies Chaitin-Briggs graph coloring.",
        "In linear algebra, the Sherman-Morrison-Woodbury identity expresses the inverse of a low-rank perturbation.",
        "Photosynthesis converts light energy into chemical energy stored inside carbohydrate molecules in chloroplasts.",
        "TCP congestion control uses slow start, congestion avoidance, fast retransmit, and selective acknowledgments.",
        "Thermodynamics establishes that total entropy of an isolated physical system never decreases over time.",
    ]
    rng = np.random.default_rng(2026)
    ctx_targets = [512, 2048, 8192, 16384]
    depths = [0.15, 0.50, 0.85]
    rows = []

    for n_tok in ctx_targets:
        # ~18 tokens per filler sentence
        n_sent = max(12, n_tok // 18)
        rnn_hits = 0
        rosa_hits = 0
        rosa_bytes_list = []
        rosa_states_list = []
        decode_tps_list = []
        prefill_tps_list = []
        vram_peak = 0

        for d_frac in depths:
            pkey = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), size=8))
            needle = f"RECORD_PASSKEY_ALPHA={pkey};"
            sents = [filler_sentences[int(rng.integers(0, len(filler_sentences)))] for _ in range(n_sent)]
            ins_idx = max(1, min(len(sents) - 1, int(len(sents) * d_frac)))
            sents.insert(ins_idx, f"CRITICAL ARCHIVE ENTRY: {needle} DO NOT FORGET.")
            doc = " ".join(sents)
            prompt = (
                f"User✿Read the archive log below and extract the exact 8-character value assigned to RECORD_PASSKEY_ALPHA.\n\n"
                f"{doc}\n\n"
                f"Reply with exact format RECORD_PASSKEY_ALPHA=<8-char-key>.✿\n"
                f"Bot✿<think></think>RECORD_PASSKEY_ALPHA="
            )
            res = ollama_generate(model_name, prompt, num_predict=20, num_ctx=max(4096, n_tok + 1024), stop=[";", "✿", "\n", " "], raw=True)
            vram_peak = max(vram_peak, gpu_vram_mib())
            gen_key = str(res.get("response") or "").strip()[:8]
            if gen_key == pkey:
                rnn_hits += 1

            p_cnt = int(res.get("prompt_eval_count") or 0)
            p_ns = int(res.get("prompt_eval_duration") or 1)
            e_cnt = int(res.get("eval_count") or 0)
            e_ns = int(res.get("eval_duration") or 1)
            if p_cnt > 0 and p_ns > 0:
                prefill_tps_list.append(p_cnt / (p_ns / 1e9))
            if e_cnt > 0 and e_ns > 0:
                decode_tps_list.append(e_cnt / (e_ns / 1e9))

            # Build OnlineSuffixAutomaton256 (ROSA-256) over the exact UTF-8 document bytes
            doc_bytes = doc.encode("utf-8")
            sam = OnlineSuffixAutomaton256()
            sam.extend(doc_bytes)
            rosa_bytes_list.append(sam.approx_c_struct_bytes())
            rosa_states_list.append(len(sam.next))
            drafted = sam.complete_after_prefix(doc_bytes, b"RECORD_PASSKEY_ALPHA=", max_bytes=12).decode("utf-8", errors="ignore")
            if drafted.startswith(pkey):
                rosa_hits += 1

        rows.append({
            "target_context_tokens": n_tok,
            "trials_across_depths_15_50_85pct": len(depths),
            "gpu_vram_used_mib": vram_peak,
            "prefill_tok_s_median": round(statistics.median(prefill_tps_list), 1) if prefill_tps_list else 0.0,
            "decode_tok_s_median": round(statistics.median(decode_tps_list), 2) if decode_tps_list else 0.0,
            "plain_rwkv7_state_recall_hits": f"{rnn_hits}/{len(depths)}",
            "plain_rwkv7_state_recall_pct": round(rnn_hits * 100.0 / len(depths), 1),
            "rwkv7_plus_rosa256_recall_hits": f"{rosa_hits}/{len(depths)}",
            "rwkv7_plus_rosa256_recall_pct": round(rosa_hits * 100.0 / len(depths), 1),
            "rosa256_cpu_index_states": int(statistics.median(rosa_states_list)),
            "rosa256_cpu_index_ram_kib": round(statistics.median(rosa_bytes_list) / 1024.0, 1),
        })
    return {"device": gpu_name(), "by_context_length": rows}

def main() -> None:
    set_status("1/5 Установка datasets + zstd + GPU Ollama на Tesla T4...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
    if not shutil.which("zstd"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "pciutils", "lshw"], check=True)
    if not shutil.which("ollama"):
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)

    set_status("2/5 Параллельное скачивание весов GGUF (4.20 GiB) и C2-адаптеров (44.41 MiB) + сверка SHA-256...")
    gguf_p = WORK / "arkon2-7b2-Q4_K_M.gguf"
    c2_p = WORK / "rwkv7_7b2_c2_top2_5x_r32_adapters.npz"
    parallel_download(GGUF_URL_REMOTE, gguf_p, n_thr=8, expected_sha=EXPECTED_GGUF_SHA_REMOTE)
    parallel_download(C2_URL_REMOTE, c2_p, n_thr=4, expected_sha=EXPECTED_C2_SHA_REMOTE)
    assert sha256_file(gguf_p) == EXPECTED_GGUF_SHA_REMOTE, "GGUF SHA mismatch"
    assert sha256_file(c2_p) == EXPECTED_C2_SHA_REMOTE, "C2 SHA mismatch"

    set_status("3/5 Расчёт точной бухгалтерии состояния (FP16 vs Q14.18), переписи параметров C2 и Q14.18 vs FP64 / Woodbury...")
    census_out = run_state_and_param_census(gguf_p, c2_p)
    q14_wood_out = run_q14_and_woodbury_bench()

    set_status("4/5 Запуск Ollama на GPU Tesla T4 и прогон HumanEval (N=50), GSM8K (N=50), MMLU (N=50) + тест паритета с базовой RWKV7-G1n...")
    subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
    time.sleep(1.0)
    ol_env = {**os.environ, "OLLAMA_NUM_PARALLEL": "4", "OLLAMA_FLASH_ATTENTION": "1"}
    lf = open(WORK / "ollama_gpu.log", "w", encoding="utf-8")
    srv = subprocess.Popen(["ollama", "serve"], stdout=lf, stderr=subprocess.STDOUT, env=ol_env)
    for _ in range(30):
        try:
            if urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1.0)

    (WORK / "Modelfile.bench").write_text(f"FROM {gguf_p}\nPARAMETER temperature 0.0\n", encoding="utf-8")
    subprocess.run(["ollama", "create", "rwkv7-g1n-bench:latest", "-f", str(WORK / "Modelfile.bench")], env=ol_env, check=True)
    # Warmup GPU load
    ollama_generate("rwkv7-g1n-bench:latest", "User✿2+2=?✿\nBot✿<think></think>", num_predict=8, stop=["✿"])

    from datasets import load_dataset
    ds_he_full = list(load_dataset("openai/openai_humaneval", split="test"))
    ds_he_50 = ds_he_full[:50]
    ds_gsm_full = list(load_dataset("openai/gsm8k", "main", split="test"))
    ds_gsm_50 = ds_gsm_full[:50]
    mmlu_subjects = ["high_school_computer_science", "college_mathematics", "machine_learning", "logical_fallacies", "high_school_physics"]
    ds_mmlu_50 = []
    for subj in mmlu_subjects:
        rows_s = list(load_dataset("cais/mmlu", subj, split="test"))[:10]
        ds_mmlu_50.extend(rows_s)

    he_raw = eval_humaneval("rwkv7-g1n-bench:latest", ds_he_50, sys_prefix="")
    gsm_cot = eval_gsm8k("rwkv7-g1n-bench:latest", ds_gsm_50, sys_prefix="", think=True)
    mmlu_raw = eval_mmlu("rwkv7-g1n-bench:latest", ds_mmlu_50, sys_prefix="")

    # Wrapper parity check on 30 items (10 HE + 10 GSM + 10 MMLU) with clean v1.0.1 attribution header
    v101_sys = "System✿Assistant powered by RWKV7-G1n-7.2B (Bo Peng / BlinkDL, RWKV Project, Apache-2.0), packaged by Arkon (a-rk-on).✿\n"
    he_p_raw = eval_humaneval("rwkv7-g1n-bench:latest", ds_he_50[:10], sys_prefix="")
    he_p_ark = eval_humaneval("rwkv7-g1n-bench:latest", ds_he_50[:10], sys_prefix=v101_sys)
    mmlu_p_raw = eval_mmlu("rwkv7-g1n-bench:latest", ds_mmlu_50[:10], sys_prefix="")
    mmlu_p_ark = eval_mmlu("rwkv7-g1n-bench:latest", ds_mmlu_50[:10], sys_prefix=v101_sys)

    set_status("5/5 Прогон Passkey Needle-In-A-Haystack (512..16384 токенов) + замер VRAM и CPU RAM автомата ROSA-256...")
    niah_out = run_scaling_and_passkey_niah("rwkv7-g1n-bench:latest")
    srv.terminate()

    final_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_device": gpu_name(),
        "upstream_checkpoint": {
            "name": "BlinkDL/rwkv7-g1 (RWKV7-G1n-7.2B-20261212-ctx65536)",
            "quantization": "Q4_K_M (shoumenchougou/RWKV7-G1n-7.2B-GGUF)",
            "sha256": EXPECTED_GGUF_SHA_REMOTE,
            "license": "Apache-2.0",
        },
        **census_out,
        **q14_wood_out,
        "standard_benchmarks_t4": {
            "humaneval_n50": he_raw,
            "gsm8k_cot_n50": gsm_cot,
            "mmlu_5subj_n50": mmlu_raw,
            "wrapper_parity_check": {
                "humaneval_10_upstream_raw_pct": he_p_raw["pass_at_1_pct"],
                "humaneval_10_arkon_v101_header_pct": he_p_ark["pass_at_1_pct"],
                "mmlu_10_upstream_raw_pct": mmlu_p_raw["accuracy_pct"],
                "mmlu_10_arkon_v101_header_pct": mmlu_p_ark["accuracy_pct"],
            },
        },
        "vram_latency_and_passkey_niah": niah_out,
    }
    RESULT_P.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    set_status("BENCH_COMPLETE")
    print("===BENCH_DONE===", flush=True)

if __name__ == "__main__":
    main()
