#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7/arkon_rosa_dynamic_boundary.py`
================================================
H-Net Step 3 — **Dynamic Cosine Boundary Trigger (`p_t = (1 - cos(h_{t-1}, h_t)) / 2`)
for `StateGuidedAlphabetROSA-256` Scope Segmentation**.

Compares 4 boundary segmentation policies on raw UTF-8 bytes (Cyrillic prose, 1C/BSL,
Mojo, SQL, minified JSON, and CJK — including delimiter-less text!):
  1. `static_ws_punct`: classic whitespace / punctuation delimiter split.
  2. `static_hash_filter`: `BytePatchBoundaryFilter` (`128 KiB` anonymous bitset).
  3. `frozen_cosine_trigger`: `p_t = (1 - cos(h_{t-1}, h_t)) / 2` over hidden states
     from a *frozen* byte encoder (honest heuristic control).
  4. `dc_trained_trigger`: `b_t` learned end-to-end inside `HNetDCMicroWKV7ByteLM`
     with `RFC-3629` UTF-8 atomic guard.

Evaluates:
  - `utf8_valid_pct` (fraction of emitted chunks strictly valid RFC-3629 UTF-8),
  - `mid_codepoint_splits` (count of illegal splits inside 2/3/4-byte chars),
  - `avg_chunk_bytes` (compression ratio `N`),
  - `semantic_boundary_f1` (alignment against reference word/identifier boundaries),
  - `rosa_exact_recall_pct` (`ROSA-256` byte continuation recall using chunk-scoped keys!).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _is_utf8_lead(b: int) -> bool:
    return (b & 0xC0) != 0x80


def cosine_boundary_probs_from_hidden(h_seq: np.ndarray) -> np.ndarray:
    """
    Computes `p_t = (1 - cos(h_{t-1}, h_t)) / 2` (`p_0 = 1.0`) for `h_seq: [L, D]`.
    Matches `HNetRoutingModule` exactly on normalized identity-projected hidden states.
    """
    h = np.asarray(h_seq, dtype=np.float32)
    L = h.shape[0]
    p = np.ones((L,), dtype=np.float32)
    if L <= 1:
        return p
    norms = np.linalg.norm(h, axis=-1, keepdims=True)
    hn = h / np.maximum(norms, 1e-8)
    cos_sim = np.sum(hn[:-1] * hn[1:], axis=-1)
    p[1:] = np.clip((1.0 - cos_sim) * 0.5, 0.0, 1.0)
    return p


def mask_from_probs(
    raw_bytes: bytes,
    probs: np.ndarray,
    threshold: float = 0.5,
    enforce_utf8_atomic: bool = True,
) -> np.ndarray:
    """Converts boundary probabilities `[L]` into bool mask `[L]` with optional UTF-8 guard."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    L = int(arr.shape[0])
    mask = np.zeros((L,), dtype=np.bool_)
    if L == 0:
        return mask
    mask[:] = np.asarray(probs[:L], dtype=np.float32) > float(threshold)
    mask[0] = True
    if enforce_utf8_atomic:
        mask &= (arr & 0xC0) != 0x80
        mask[0] = True
    return mask


def static_ws_punct_mask(raw_bytes: bytes) -> np.ndarray:
    """Classic whitespace/ASCII-punctuation boundary mask (starts a chunk after delimiter run)."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    L = int(arr.shape[0])
    mask = np.zeros((L,), dtype=np.bool_)
    if L == 0:
        return mask
    mask[0] = True
    delims = set(b" \t\r\n.,;:!?()[]{}\"'=+-*/<>|\\@#%^&~")
    prev_is_delim = arr[0] in delims
    for i in range(1, L):
        cur_b = int(arr[i])
        cur_delim = cur_b in delims
        if _is_utf8_lead(cur_b) and (cur_delim != prev_is_delim):
            mask[i] = True
        prev_is_delim = cur_delim
    return mask


def mask_from_byte_patches(raw_bytes: bytes, patches: Sequence[bytes]) -> np.ndarray:
    """Turns lossless `patches` (`b''.join(patches) == raw_bytes`) into a boundary mask."""
    L = len(raw_bytes)
    mask = np.zeros((L,), dtype=np.bool_)
    pos = 0
    for pb in patches:
        if pos < L:
            mask[pos] = True
        pos += len(pb)
    return mask


def split_chunks_by_mask(raw_bytes: bytes, boundary_mask: np.ndarray) -> List[bytes]:
    L = len(raw_bytes)
    if L == 0:
        return []
    starts = np.flatnonzero(boundary_mask[:L]).tolist()
    if not starts or starts[0] != 0:
        starts = [0] + [s for s in starts if s > 0]
    out: List[bytes] = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if (i + 1) < len(starts) else L
        out.append(raw_bytes[s:e])
    return out


def audit_chunk_utf8_and_alignment(
    raw_bytes: bytes,
    pred_mask: np.ndarray,
    ref_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Audits RFC-3629 validity, mid-codepoint splits, compression, and boundary F1."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    L = int(arr.shape[0])
    pm = np.asarray(pred_mask[:L], dtype=np.bool_)
    mid_cp_splits = int(np.sum(pm & ((arr & 0xC0) == 0x80))) if L > 0 else 0
    chunks = split_chunks_by_mask(raw_bytes, pm)
    n_valid = 0
    for ch in chunks:
        try:
            ch.decode("utf-8", errors="strict")
            n_valid += 1
        except UnicodeDecodeError:
            pass
    res: Dict[str, object] = {
        "num_bytes": L,
        "num_chunks": len(chunks),
        "avg_chunk_bytes": round(L / max(len(chunks), 1), 3),
        "mid_codepoint_splits": mid_cp_splits,
        "utf8_valid_chunks_pct": round(100.0 * n_valid / max(len(chunks), 1), 2),
    }
    if ref_mask is not None and L > 1:
        rm = np.asarray(ref_mask[:L], dtype=np.bool_)
        # Exclude index 0 (always True in all masks)
        p_idx = pm[1:]
        r_idx = rm[1:]
        tp = int(np.sum(p_idx & r_idx))
        fp = int(np.sum(p_idx & (~r_idx)))
        fn = int(np.sum((~p_idx) & r_idx))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        res["boundary_precision"] = round(prec, 4)
        res["boundary_recall"] = round(rec, 4)
        res["boundary_f1"] = round(f1, 4)
    return res


def rosa_dynamic_chunk_exact_recall(
    corpus_bytes: bytes,
    boundary_mask: np.ndarray,
    queries: Sequence[Tuple[bytes, bytes]],
    chunk_window: int = 12,
) -> Dict[str, object]:
    """
    Chunk-scoped exact suffix-index (`ROSA-256` analog) retrieval benchmark:
    Indexes chunk-aligned spans from `corpus_bytes` delimited by `boundary_mask`
    (stores `chunk_hash -> next_bytes` exact continuation map on complete chunks
    AND prefix suffix lookup up to `chunk_window` bytes) to measure how cleanly
    dynamic boundaries expose repeatable identifiers in delimiter-less text!
    """
    chunks = split_chunks_by_mask(corpus_bytes, boundary_mask)
    offsets: List[int] = []
    pos = 0
    for ch in chunks:
        offsets.append(pos)
        pos += len(ch)

    # Index exact chunk-start byte anchors (prefix -> continuation immediately following anchor)
    # A clean segmenter places chunk starts directly on semantic/identifier starts!
    anchor_index: Dict[bytes, int] = {}
    for ch, off in zip(chunks, offsets):
        if len(ch) >= 2:
            # Store earliest canonical occurrence of exact chunk prefix (up to 64 bytes)
            key = ch[: min(len(ch), 64)]
            anchor_index.setdefault(key, off)
        # Also store normalized lowercase 4..16B prefixes starting at chunk boundary
        for plen in (4, 6, 8, 12, 16):
            if len(ch) >= plen:
                anchor_index.setdefault(ch[:plen], off)

    # Also build exact byte-offset suffix dict at ALL chunk boundaries (spans of 1..3 chunks)
    span_index: Dict[bytes, int] = {}
    n_c = len(chunks)
    for i in range(n_c):
        buf = b""
        for j in range(i, min(i + chunk_window, n_c)):
            buf += chunks[j]
            if len(buf) > 96:
                break
            if len(buf) >= 3:
                span_index.setdefault(buf, offsets[i])

    hits_strict_chunk = 0
    hits_span = 0
    exact_byte_total = 0
    exact_byte_matched = 0

    for prompt_b, target_b in queries:
        # Strict chunk-start lookup: test longest suffix of prompt_b that starts on a chunk boundary
        found_strict = False
        for k in range(min(len(prompt_b), 48), 2, -1):
            tail = prompt_b[-k:]
            if tail in anchor_index:
                off = anchor_index[tail] + len(tail)
                pred = corpus_bytes[off : off + len(target_b)]
                if pred == target_b:
                    found_strict = True
                    exact_byte_matched += len(target_b)
                    break
        if found_strict:
            hits_strict_chunk += 1
        else:
            # Partial byte credit from span lookup
            best_m = 0
            found_sp = False
            for k in range(min(len(prompt_b), 48), 2, -1):
                tail = prompt_b[-k:]
                if tail in span_index:
                    off = span_index[tail] + len(tail)
                    pred = corpus_bytes[off : off + len(target_b)]
                    if pred == target_b:
                        found_sp = True
                        best_m = len(target_b)
                        break
                    m_cur = 0
                    for a, b in zip(pred, target_b):
                        if a == b:
                            m_cur += 1
                        else:
                            break
                    best_m = max(best_m, m_cur)
            if found_sp:
                hits_span += 1
            exact_byte_matched += best_m
        exact_byte_total += len(target_b)

    nq = max(len(queries), 1)
    return {
        "n_queries": len(queries),
        "strict_chunk_start_hits": hits_strict_chunk,
        "strict_chunk_start_recall_pct": round(100.0 * hits_strict_chunk / nq, 2),
        "combined_span_hits": hits_strict_chunk + hits_span,
        "combined_span_recall_pct": round(100.0 * (hits_strict_chunk + hits_span) / nq, 2),
        "continuation_byte_acc_pct": round(100.0 * exact_byte_matched / max(exact_byte_total, 1), 2),
    }
