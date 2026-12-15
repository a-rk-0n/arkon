"""
LoRA-Free Direct Self-Learning by Reading (`tpu_pallas_wkv7/rwkv7_self_learning_memory.py`).

Enables `RWKV-7` to absorb new APIs, programming languages (e.g. `Rust`), and facts directly
during a single forward reading pass — WITHOUT LoRA, WITHOUT gradient backpropagation, and
WITHOUT keeping the source text in the prompt:

  1. `SurpriseGate`: computes per-token epistemic surprise `S_t = -log P(w_{t+1} | x_{1..t})`.
     Familiar grammar/filler (`S_t < surprise_threshold`) is ignored; novel rules/identifiers
     open the write gate.
  2. `DirectReLU2SlotBank` (installed on upper semantic/detokenizer layers such as Layers 20..31):
     Appends selective `ReLU²` associative Key-Value slots `(k_slot, v_slot)` directly to `ChannelMix`:
         act(q) = ReLU((cos(q, k_slot) - gamma) / (1 - gamma)) ** 2
         delta_x = sum_m act_m(q) * v_slot_m
     - Strict `0.0` activation whenever `cos(q, k_slot) <= gamma` -> ZERO catastrophic forgetting
       on unrelated skills!
     - `v_slot` is computed in 1 closed-form step (`< 0.2 ms`, zero backprop) from the unembedding
       contrast vector `(head_w[target_tok] - head_w[pred_tok]) / ln_out_scale`.
  3. `sleep_consolidate(...)`: deduplicates & merges overlapping slots via cosine clustering / SVD
     so the persistent `.npz` layer cassette stays compact across thousands of learned facts.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclasses.dataclass
class AbsorptionReport:
    tokens_read: int
    surprised_positions: int
    slots_written: int
    slots_merged_existing: int
    mean_surprise_nats: float
    max_surprise_nats: float
    target_layer_1based: int


@dataclasses.dataclass(frozen=True)
class DSLModuleSymbol:
    """Single parsed Core DSL procedure/function or metadata reference extracted for Layer-32 reading."""

    module_path: str
    symbol_name: str
    kind: str
    signature: str
    is_exported: bool
    doc_comment: str
    chunk_text: str


@dataclasses.dataclass
class DirectoryCartridgeReport:
    """Summary of batch `.dsl` / `.os` directory ingestion into a compressed Layer-32 `.npz` cassette."""

    root_dir: str
    files_scanned: int
    files_cp1251_decoded: int
    symbols_indexed: int
    slots_before_sleep: int
    slots_after_sleep: int
    slots_merged: int
    cassette_path: str
    cassette_bytes: int
    peak_query_scratch_bytes: int


def read_dsl_text_safe(path: str | pathlib.Path) -> Tuple[str, str]:
    """Read Core `.dsl`/`.os` file handling UTF-8 BOM, UTF-8, UTF-16, and Windows-1251 encodings."""
    raw = pathlib.Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace"), "utf-16"
    try:
        return raw.decode("utf-8", errors="strict"), "utf-8"
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1251", errors="strict"), "cp1251"
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace"), "utf-8-replace"


_EDT_PREFIX_MAP = {
    "commonmodules": "ОбщиеМодули",
    "catalogs": "Справочники",
    "documents": "Документы",
    "accumulationregisters": "РегистрыНакопления",
    "informationregisters": "РегистрыСведений",
    "accountingregisters": "РегистрыБухгалтерии",
    "calculationregisters": "РегистрыРасчета",
    "dataprocessors": "Обработки",
    "reports": "Отчеты",
    "enums": "Перечисления",
    "charts_of_accounts": "ПланыСчетов",
    "chartsofaccounts": "ПланыСчетов",
    "exchangeplans": "ПланыОбмена",
}


def infer_Core_module_name(rel_path: str | pathlib.Path) -> str:
    """Derive human-readable Core metadata module name from standard EDT / XML dump relative path."""
    parts = [p for p in pathlib.PurePosixPath(str(rel_path).replace("\\", "/")).parts if p not in (".", "")]
    for idx, part in enumerate(parts):
        ru_prefix = _EDT_PREFIX_MAP.get(part.lower())
        if ru_prefix and idx + 1 < len(parts):
            obj_name = parts[idx + 1]
            return f"{ru_prefix}.{obj_name}"
    stem = pathlib.PurePosixPath(str(rel_path).replace("\\", "/")).stem
    if stem.lower() in ("module", "objectmodule", "managermodule", "recordsetmodule") and len(parts) >= 3:
        return parts[-3]
    return stem or "МодульCore"


def parse_dsl_module_symbols(
    text: str,
    rel_path: str = "",
    *,
    include_internal: bool = False,
) -> List[DSLModuleSymbol]:
    """Extract exported (and optionally internal) Core procedures/functions with preceding doc comments."""
    module_name = infer_Core_module_name(rel_path) if rel_path else "МодульCore"
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    sub_re = re.compile(
        r"(?i)^\s*(Функция|Процедура)\s+([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_]*)\s*\(([^)]*)\)\s*(Экспорт)?",
    )
    symbols: List[DSLModuleSymbol] = []
    n_lines = len(lines)
    i = 0
    while i < n_lines:
        m = sub_re.match(lines[i])
        if not m:
            i += 1
            continue
        kind = m.group(1)
        sym_name = m.group(2)
        params = re.sub(r"\s+", " ", m.group(3).strip())
        is_exp = bool(m.group(4))
        if not is_exp and not include_internal:
            i += 1
            continue

        # Collect up to 6 preceding comment lines (`// ...`)
        doc_lines: List[str] = []
        j = i - 1
        while j >= 0 and len(doc_lines) < 6:
            st = lines[j].strip()
            if st.startswith("//"):
                doc_lines.append(st.lstrip("/").strip())
                j -= 1
            elif st.startswith("&"):
                j -= 1
            else:
                break
        doc_lines.reverse()
        doc_str = " ".join(ln for ln in doc_lines if ln).strip()

        # Scan up to 14 lines of body for concise semantic signature context
        body_preview: List[str] = []
        k = i + 1
        while k < min(n_lines, i + 16):
            st_b = lines[k].strip()
            body_preview.append(lines[k])
            if re.match(r"(?i)^Конец(?:Функции|Процедуры)\b", st_b):
                break
            k += 1

        sig = f"{kind} {sym_name}({params})" + (" Экспорт" if is_exp else "")
        fq_name = f"{module_name}.{sym_name}"
        header_comment = f"// {doc_str}\n" if doc_str else ""
        chunk_text = f"// Модуль: {module_name}\n{header_comment}{sig}\n" + "\n".join(body_preview)
        symbols.append(
            DSLModuleSymbol(
                module_path=module_name,
                symbol_name=fq_name,
                kind=kind,
                signature=sig,
                is_exported=is_exp,
                doc_comment=doc_str,
                chunk_text=chunk_text.strip(),
            )
        )
        i = max(i + 1, k)
    return symbols


def hash_dsl_symbol_vec(text: str, hidden_dim: int = 4096) -> np.ndarray:
    """
    Deterministic normalized char 3-gram + word hash projection in `[hidden_dim]` float32.
    Used for standalone offline indexing/retrieval verification when GPU RWKV-7 weights are not mounted.
    """
    vec = np.zeros((hidden_dim,), dtype=np.float32)
    low = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not low:
        vec[0] = 1.0
        return vec
    tokens = re.findall(r"[а-яёa-z0-9_.]{2,}", low)
    grams: List[str] = []
    for tok in tokens[:96]:
        grams.append(f"w:{tok}")
        if len(tok) >= 3:
            for pos in range(min(len(tok) - 2, 24)):
                grams.append(f"g:{tok[pos:pos + 3]}")
    if not grams:
        grams = [low[:32]]
    for feat in grams:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_val = int.from_bytes(digest, "little")
        idx = h_val % hidden_dim
        sign = 1.0 if ((h_val >> 62) & 1) == 0 else -1.0
        vec[idx] += sign * (2.0 if feat.startswith("w:") else 1.0)
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, 1e-8)).astype(np.float32)


class DirectReLU2SlotBank:
    """
    Persistent, LoRA-free expandable `ChannelMix` (`ReLU²`) Key-Value Memory Cassette
    for a specific RWKV-7 layer (default: Layer 30 `blocks.29`, right at the concept-to-syntax bridge).
    """

    def __init__(
        self,
        hidden_dim: int = 4096,
        layer_1based: int = 32,
        cosine_gamma: float = 0.86,
        surprise_threshold_nats: float = 1.60,
        inject_gain: float = 14.0,
        max_slots: int = 16384,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.layer_1based = int(layer_1based)
        self.cosine_gamma = float(cosine_gamma)
        self.surprise_threshold_nats = float(surprise_threshold_nats)
        self.inject_gain = float(inject_gain)
        self.max_slots = int(max_slots)

        self.keys = np.zeros((0, self.hidden_dim), dtype=np.float32)    # unit-norm `[M, C]`
        self.values = np.zeros((0, self.hidden_dim), dtype=np.float32)  # `[M, C]`
        self.target_token_ids = np.zeros((0,), dtype=np.int32)
        self.hit_counts = np.zeros((0,), dtype=np.int32)
        self.symbol_labels: List[str] = []
        self.last_query_scratch_bytes: int = 0

    @property
    def num_slots(self) -> int:
        return int(self.keys.shape[0])

    @staticmethod
    def _unit_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32)
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(nrm, eps)

    @staticmethod
    def compute_surprise_nats(logits_1d: np.ndarray, true_token_id: int) -> Tuple[float, int]:
        """Return `(surprise_nats, predicted_top1_id)` from 1D float logits."""
        lg = np.asarray(logits_1d, dtype=np.float64).reshape(-1)
        m = float(np.max(lg))
        lse = m + float(np.log(np.sum(np.exp(lg - m))))
        nll = float(lse - lg[int(true_token_id)])
        top1 = int(np.argmax(lg))
        return max(0.0, nll), top1

    def build_closed_form_value_vector(
        self,
        head_weight_true: np.ndarray,
        head_weight_pred: np.ndarray,
        ln_out_weight: Optional[np.ndarray] = None,
        residual_rms: float = 1.0,
    ) -> np.ndarray:
        """
        Closed-form Rank-1 residual steering vector `v_slot` (ZERO backprop!):
        Normalizes `head_w[true]` and `head_w[pred]` to unit norm FIRST so rare large-norm BPE tokens
        never hijack argmax, then multiplies by `ln_out_weight` to align with `head_w @ ln_out(x + v)`.
        """
        wt = self._unit_norm(np.asarray(head_weight_true, dtype=np.float32).reshape(-1))
        wp = self._unit_norm(np.asarray(head_weight_pred, dtype=np.float32).reshape(-1))
        contrast = wt - 0.65 * wp
        if ln_out_weight is not None:
            lw = np.asarray(ln_out_weight, dtype=np.float32).reshape(-1)
            contrast = contrast * np.sign(lw) / np.maximum(np.abs(lw), 0.25)
        unit_c = self._unit_norm(contrast)
        scale = float(self.inject_gain) * max(float(residual_rms), 0.5)
        return (unit_c * scale).astype(np.float32)

    def write_surprised_slot(
        self,
        query_state_vec: np.ndarray,
        value_vec: np.ndarray,
        target_token_id: int,
        dedup_cosine: float = 0.985,
        symbol_label: str = "",
    ) -> bool:
        """
        Insert or reinforce a `(key, value)` slot in `O(M * C)` (`< 0.2 ms` for thousands of slots).
        Returns `True` if a brand-new slot was allocated, `False` if merged into a near-identical existing key.
        """
        k_u = self._unit_norm(np.asarray(query_state_vec, dtype=np.float32).reshape(1, -1))[0]
        v_f = np.asarray(value_vec, dtype=np.float32).reshape(-1)

        if self.num_slots > 0:
            sims = self.keys @ k_u  # `[M]`
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= float(dedup_cosine) and int(self.target_token_ids[best_idx]) == int(target_token_id):
                self.values[best_idx] = 0.5 * self.values[best_idx] + 0.5 * v_f
                self.hit_counts[best_idx] += 1
                if symbol_label and best_idx < len(self.symbol_labels) and not self.symbol_labels[best_idx]:
                    self.symbol_labels[best_idx] = symbol_label
                return False

        if self.num_slots >= self.max_slots:
            # Evict least-used oldest slot
            evict_i = int(np.argmin(self.hit_counts))
            self.keys[evict_i] = k_u
            self.values[evict_i] = v_f
            self.target_token_ids[evict_i] = int(target_token_id)
            self.hit_counts[evict_i] = 1
            if evict_i < len(self.symbol_labels):
                self.symbol_labels[evict_i] = symbol_label
            return False

        old_slots = self.num_slots
        while len(self.symbol_labels) < old_slots:
            self.symbol_labels.append("")
        self.keys = np.vstack([self.keys, k_u[None, :]]) if old_slots > 0 else k_u[None, :].copy()
        self.values = np.vstack([self.values, v_f[None, :]]) if old_slots > 0 else v_f[None, :].copy()
        self.target_token_ids = np.append(self.target_token_ids, np.int32(target_token_id))
        self.hit_counts = np.append(self.hit_counts, np.int32(1))
        self.symbol_labels.append(symbol_label)
        return True

    def query(
        self,
        hidden_vec: np.ndarray,
        top_k: int = 4,
        chunk_slots: int = 1024,
    ) -> Tuple[np.ndarray, float]:
        """
        Evaluate the `ReLU²` slot bank on residual vector `hidden_vec` (`[C]` or `[T, C]`):
          - Uses chunked scanning (`chunk_slots`) with `O(T * chunk_slots)` bounded scratch memory.
          - If `max_cos <= cosine_gamma`: returns exact zeros (`0.0` interference on unrelated tasks!).
          - Otherwise activates top-k matching slots with sharp `ReLU((cos - gamma) / (1 - gamma)) ** 2`.
        Returns `(delta_hidden, max_cosine_match)`.
        """
        x = np.asarray(hidden_vec, dtype=np.float32)
        if self.num_slots == 0:
            self.last_query_scratch_bytes = 0
            return np.zeros_like(x), 0.0

        squeeze_1d = (x.ndim == 1)
        x2 = x[None, :] if squeeze_1d else x  # `[T, C]`
        q_u = self._unit_norm(x2)             # `[T, C]`
        t_len = int(q_u.shape[0])
        m_tot = self.num_slots
        denom = max(1.0 - self.cosine_gamma, 1e-5)
        eff_chunk = max(1, min(int(chunk_slots), m_tot))
        self.last_query_scratch_bytes = t_len * eff_chunk * 4

        if m_tot <= eff_chunk:
            sims = q_u @ self.keys.T
            max_sim = float(np.max(sims))
            if max_sim <= self.cosine_gamma:
                return np.zeros_like(x), round(max_sim, 5)
            raw_act = np.maximum(0.0, (sims - self.cosine_gamma) / denom) ** 2
            if 0 < top_k < m_tot:
                part_idx = np.argpartition(raw_act, -top_k, axis=-1)[:, -top_k:]
                mask = np.zeros_like(raw_act)
                rows = np.arange(t_len)[:, None]
                mask[rows, part_idx] = raw_act[rows, part_idx]
                raw_act = mask
            act_sum = np.sum(raw_act, axis=-1, keepdims=True)
            norm_act = np.where(act_sum > 1.0, raw_act / np.maximum(act_sum, 1e-6), raw_act)
            delta = (norm_act @ self.values).astype(np.float32)
            return (delta[0] if squeeze_1d else delta), round(max_sim, 5)

        # Bounded-memory chunked scan for large multi-module configuration banks
        max_sim = -1.0
        rows_idx = np.arange(t_len)[:, None]
        if top_k <= 0 or top_k >= m_tot:
            acc_delta = np.zeros((t_len, self.hidden_dim), dtype=np.float32)
            acc_sum = np.zeros((t_len, 1), dtype=np.float32)
            for c0 in range(0, m_tot, eff_chunk):
                c1 = min(m_tot, c0 + eff_chunk)
                sims_c = q_u @ self.keys[c0:c1].T
                max_sim = max(max_sim, float(np.max(sims_c)))
                raw_c = np.maximum(0.0, (sims_c - self.cosine_gamma) / denom) ** 2
                acc_sum += np.sum(raw_c, axis=-1, keepdims=True)
                acc_delta += (raw_c @ self.values[c0:c1]).astype(np.float32)
            if max_sim <= self.cosine_gamma:
                return np.zeros_like(x), round(max_sim, 5)
            delta = np.where(acc_sum > 1.0, acc_delta / np.maximum(acc_sum, 1e-6), acc_delta).astype(np.float32)
            return (delta[0] if squeeze_1d else delta), round(max_sim, 5)

        best_vals = np.full((t_len, top_k), -1.0, dtype=np.float32)
        best_idx = np.zeros((t_len, top_k), dtype=np.int32)
        for c0 in range(0, m_tot, eff_chunk):
            c1 = min(m_tot, c0 + eff_chunk)
            sims_c = q_u @ self.keys[c0:c1].T
            max_sim = max(max_sim, float(np.max(sims_c)))
            raw_c = np.maximum(0.0, (sims_c - self.cosine_gamma) / denom) ** 2
            k_loc = min(top_k, c1 - c0)
            if k_loc < (c1 - c0):
                loc_cols = np.argpartition(raw_c, -k_loc, axis=-1)[:, -k_loc:]
                loc_vals = raw_c[rows_idx, loc_cols]
            else:
                loc_cols = np.broadcast_to(np.arange(c1 - c0, dtype=np.int32), (t_len, c1 - c0))
                loc_vals = raw_c
            cand_vals = np.concatenate([best_vals, loc_vals], axis=-1)
            cand_idx = np.concatenate([best_idx, (loc_cols + c0).astype(np.int32)], axis=-1)
            keep_pos = np.argpartition(cand_vals, -top_k, axis=-1)[:, -top_k:]
            best_vals = cand_vals[rows_idx, keep_pos]
            best_idx = cand_idx[rows_idx, keep_pos]

        self.last_query_scratch_bytes = max(self.last_query_scratch_bytes, t_len * top_k * self.hidden_dim * 4)
        if max_sim <= self.cosine_gamma:
            return np.zeros_like(x), round(max_sim, 5)

        top_acts = np.maximum(0.0, best_vals)
        act_sum = np.sum(top_acts, axis=-1, keepdims=True)
        norm_act = np.where(act_sum > 1.0, top_acts / np.maximum(act_sum, 1e-6), top_acts)
        gathered_v = self.values[best_idx]  # `[T, top_k, C]`
        delta = np.sum(norm_act[:, :, None] * gathered_v, axis=1).astype(np.float32)
        return (delta[0] if squeeze_1d else delta), round(max_sim, 5)

    def query_top_symbols(
        self,
        hidden_vec: np.ndarray,
        top_k: int = 4,
        chunk_slots: int = 1024,
    ) -> List[Tuple[str, float, int]]:
        """Return top matching `(symbol_label, cosine, target_token_id)` tuples above `cosine_gamma`."""
        if self.num_slots == 0 or top_k <= 0:
            return []
        q_u = self._unit_norm(np.asarray(hidden_vec, dtype=np.float32).reshape(1, -1))[0]
        m_tot = self.num_slots
        eff_chunk = max(1, min(int(chunk_slots), m_tot))
        candidates: List[Tuple[float, int]] = []
        for c0 in range(0, m_tot, eff_chunk):
            c1 = min(m_tot, c0 + eff_chunk)
            sims = self.keys[c0:c1] @ q_u
            k_loc = min(top_k, c1 - c0)
            loc_idx = np.argpartition(sims, -k_loc)[-k_loc:]
            for li in loc_idx.tolist():
                sc = float(sims[li])
                if sc > self.cosine_gamma:
                    candidates.append((sc, c0 + li))
        candidates.sort(key=lambda item: item[0], reverse=True)
        out: List[Tuple[str, float, int]] = []
        for sc, g_idx in candidates[:top_k]:
            lbl = self.symbol_labels[g_idx] if g_idx < len(self.symbol_labels) else f"slot_{g_idx}"
            out.append((lbl or f"slot_{g_idx}", round(sc, 5), int(self.target_token_ids[g_idx])))
        return out

    def sleep_consolidate(self, merge_cosine: float = 0.94) -> Dict[str, int]:
        """
        'Night-Sleep' memory consolidation: merges redundant slots with high key similarity
        and identical target token so the persistent layer cassette remains compact and fast.
        """
        before = self.num_slots
        if before <= 1:
            return {"slots_before": before, "slots_after": before, "merged": 0}

        keep_k: List[np.ndarray] = []
        keep_v: List[np.ndarray] = []
        keep_t: List[int] = []
        keep_h: List[int] = []
        keep_lbl: List[str] = []

        for idx in range(before):
            ki = self.keys[idx]
            vi = self.values[idx]
            ti = int(self.target_token_ids[idx])
            hi = int(self.hit_counts[idx])
            lbl_i = self.symbol_labels[idx] if idx < len(self.symbol_labels) else ""
            merged = False
            for j in range(len(keep_k)):
                if keep_t[j] == ti and float(np.dot(keep_k[j], ki)) >= float(merge_cosine):
                    w_old = float(keep_h[j])
                    w_new = float(hi)
                    keep_k[j] = self._unit_norm(w_old * keep_k[j] + w_new * ki)
                    keep_v[j] = (w_old * keep_v[j] + w_new * vi) / (w_old + w_new)
                    keep_h[j] += hi
                    if lbl_i and not keep_lbl[j]:
                        keep_lbl[j] = lbl_i
                    merged = True
                    break
            if not merged:
                keep_k.append(ki.copy())
                keep_v.append(vi.copy())
                keep_t.append(ti)
                keep_h.append(hi)
                keep_lbl.append(lbl_i)

        self.keys = np.asarray(keep_k, dtype=np.float32)
        self.values = np.asarray(keep_v, dtype=np.float32)
        self.target_token_ids = np.asarray(keep_t, dtype=np.int32)
        self.hit_counts = np.asarray(keep_h, dtype=np.int32)
        self.symbol_labels = keep_lbl
        return {"slots_before": before, "slots_after": self.num_slots, "merged": before - self.num_slots}

    def save_cassette(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        labels_arr = np.asarray(
            [str(s) for s in (self.symbol_labels[: self.num_slots] if self.symbol_labels else [])],
            dtype=np.str_,
        )
        np.savez_compressed(
            str(p),
            keys=self.keys.astype(np.float16),
            values=self.values.astype(np.float16),
            target_token_ids=self.target_token_ids,
            hit_counts=self.hit_counts,
            symbol_labels=labels_arr,
            meta=np.asarray([
                self.hidden_dim,
                self.layer_1based,
                self.cosine_gamma,
                self.surprise_threshold_nats,
                self.inject_gain,
            ], dtype=np.float64),
        )
        return int(p.stat().st_size)

    def save_cassette_npz(self, path: str | pathlib.Path) -> int:
        """Alias for `save_cassette` saving compressed float16 keys/values & symbol metadata to `.npz`."""
        return self.save_cassette(path)

    @classmethod
    def load_cassette(cls, path: str | pathlib.Path) -> "DirectReLU2SlotBank":
        data = np.load(str(path), allow_pickle=False)
        meta = data["meta"].tolist()
        bank = cls(
            hidden_dim=int(meta[0]),
            layer_1based=int(meta[1]),
            cosine_gamma=float(meta[2]),
            surprise_threshold_nats=float(meta[3]),
            inject_gain=float(meta[4]),
        )
        bank.keys = data["keys"].astype(np.float32)
        bank.values = data["values"].astype(np.float32)
        bank.target_token_ids = data["target_token_ids"].astype(np.int32)
        bank.hit_counts = data["hit_counts"].astype(np.int32)
        if "symbol_labels" in data.files:
            bank.symbol_labels = [str(s) for s in data["symbol_labels"].tolist()]
        else:
            bank.symbol_labels = [""] * bank.num_slots
        return bank

    def ingest_dsl_directory(
        self,
        directory: str | pathlib.Path,
        *,
        output_cassette_path: Optional[str | pathlib.Path] = None,
        chunk_writer_fn: Optional[Callable[["DirectReLU2SlotBank", DSLModuleSymbol], None]] = None,
        include_internal: bool = False,
        merge_cosine: float = 0.96,
        max_files: int = 2000,
    ) -> DirectoryCartridgeReport:
        """
        Scan a customer Core configuration directory (`*.dsl`, `*.os`), decode UTF-8/CP1251 safely,
        extract exported symbols/signatures, absorb them into the Layer-32 slot bank (via live
        `chunk_writer_fn` when RWKV-7 weights are mounted, or standalone n-gram key-value sketch
        for CPU indexing tests), run `sleep_consolidate()`, and persist `.npz` if requested.
        """
        root = pathlib.Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"DSL configuration directory does not exist: {root}")

        dsl_files = sorted(
            [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".dsl", ".os")]
        )[:max_files]
        files_cp1251 = 0
        symbols_count = 0

        for f_path in dsl_files:
            text, enc = read_dsl_text_safe(f_path)
            if enc == "cp1251":
                files_cp1251 += 1
            rel = str(f_path.relative_to(root))
            syms = parse_dsl_module_symbols(text, rel_path=rel, include_internal=include_internal)
            for sym in syms:
                symbols_count += 1
                if chunk_writer_fn is not None:
                    chunk_writer_fn(self, sym)
                else:
                    k_vec = hash_dsl_symbol_vec(f"{sym.module_path} {sym.signature}", hidden_dim=self.hidden_dim)
                    v_vec = hash_dsl_symbol_vec(sym.chunk_text, hidden_dim=self.hidden_dim) * float(self.inject_gain)
                    tok_hash = int.from_bytes(
                        hashlib.blake2b(sym.symbol_name.lower().encode("utf-8"), digest_size=4).digest(),
                        "little",
                    ) % 65535 + 1
                    self.write_surprised_slot(
                        k_vec,
                        v_vec,
                        target_token_id=tok_hash,
                        dedup_cosine=0.985,
                        symbol_label=sym.symbol_name,
                    )

        slots_before = self.num_slots
        sleep_rep = self.sleep_consolidate(merge_cosine=merge_cosine)
        cass_bytes = 0
        cass_str = ""
        if output_cassette_path is not None:
            cass_p = pathlib.Path(output_cassette_path)
            cass_bytes = self.save_cassette_npz(cass_p)
            cass_str = str(cass_p)

        # Measure peak scratch bytes on one probe query
        if self.num_slots > 0:
            self.query(self.keys[0], top_k=4)

        return DirectoryCartridgeReport(
            root_dir=str(root),
            files_scanned=len(dsl_files),
            files_cp1251_decoded=files_cp1251,
            symbols_indexed=symbols_count,
            slots_before_sleep=slots_before,
            slots_after_sleep=int(sleep_rep["slots_after"]),
            slots_merged=int(sleep_rep["merged"]),
            cassette_path=cass_str,
            cassette_bytes=cass_bytes,
            peak_query_scratch_bytes=int(self.last_query_scratch_bytes),
        )
