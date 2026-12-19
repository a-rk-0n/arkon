#!/usr/bin/env python3
"""
`arkon_arkql_live_tomography.py` — Wave 15, Stand 15.3 (`Task #25`):
  **«Язык Живой Томографии и Обратимых Микро-Патчей `ARKQL` внутри нативного `Rust arkond`
  (`INSPECT HEADS WHERE drift > ...`, `PIN ATTEND`, `UNREAD N`, `APPLY / REVERT PATCH .arkpatch`,
  `0.0` мутации базовых весов на диске и `100%` побитовый `SHA-256` откат)»**

Architectural & Mathematical Guarantees:
  1. `100.000000%` Bit-Exact `Q14.18` (`int32`) & Cryptographic `SHA-256` Parity with zero-crate safe Rust
     `arkond_native/src/arkql_engine.rs` (`#![forbid(unsafe_code)]`, `0` external crates):
       - Zero hardware floating-point instructions inside `INSPECT HEADS`, `APPLY PATCH`, `EXCISE SUBSPACE`,
         `UNREAD <N> FROM TAPE`, `REVERT PATCH`, `SAVEPOINT`, or `ROLLBACK TO`.
       - Exact integer `isqrt` (`floor(sqrt(n))`), pure-integer decimal-to-`Q14.18` parser, and C11/Rust
         truncating integer division `c_div_int` across `x86_64` and `ARM64`.
  2. `64B`-Aligned `ARKPCH01` Reversible Micro-Patch Container (`.arkpatch`) & `ARKQDB01` State Container:
       - Stores `header_crc32`, cryptographic `pre_sha256 -> post_sha256` state transition chain, compact
         Sherman-Morrison-Woodbury rank-`r` (`r <= 8`) `Q14.18` factors or exact orthogonal projection
         coefficients (`512 B` per rank-1 tile — `32x` smaller than `16 KiB` dense tile copies!), optional
         sparse `i32` saturation exceptions, and `64B`-aligned `ARKFTR01` (`payload_sha256` + `payload_crc32`).
       - Every single bit of tampered or out-of-order `.arkpatch` bytes is deterministically rejected before
         mutating `.arkdb`.
  3. Nested `SAVEPOINT / ROLLBACK TO` across `100+` `APPLY + EXCISE + UNREAD + REVERT` cycles yields
     `0 / 268,435,456` bit difference on full `[32, 64, 64, 64]` `Q14.18` `.arkdb` (`0 / 16,777,216` bits
     on `[2, 64, 64, 64]` slice) and `0` bytes mutated on frozen base weights on disk.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re
import struct
import time
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# ==============================================================================
# 0. Fixed-Point `Q14.18` / `Q16` / `Q24` Constants & Pure-Integer Primitives
# ==============================================================================

Q16_SHIFT: int = 16
Q18_SHIFT: int = 18
Q24_SHIFT: int = 24

Q16_ONE: int = 1 << Q16_SHIFT       # 65,536
Q18_ONE: int = 1 << Q18_SHIFT       # 262,144
Q24_ONE: int = 1 << Q24_SHIFT       # 16,777,216

I32_SYM_MAX: int = 2_147_483_647
I32_SYM_MIN: int = -2_147_483_647

DRIFT_DENOM_FLOOR_Q18: int = 262    # round(0.001 * 2^18) = 262
SM_TIKHONOV_GUARD_Q24: int = 168    # ~1e-5 * 2^24 (matches hal_q14_18.c)

ARKQDB_MAGIC: bytes = b"ARKQDB01"
ARKPCH_MAGIC: bytes = b"ARKPCH01"
ARKFTR_MAGIC: bytes = b"ARKFTR01"
ARKHAL_ALIGN: int = 64

PATCH_OP_APPLY_RANK_R: int = 1
PATCH_OP_EXCISE_SUBSPACE: int = 2
PATCH_OP_UNREAD_TAPE: int = 3

MAX_PATCH_RANK: int = 8
MAX_UNREAD_STEPS: int = 64
MAX_INSPECT_LIMIT: int = 2048
MAX_AST_DEPTH: int = 16
MAX_QUERY_BYTES: int = 262_144

FORBIDDEN_SQL_OS_KEYWORDS = frozenset({
    "DROP", "DELETE", "ALTER", "TRUNCATE", "INSERT", "UPDATE", "UNION",
    "EXEC", "EXECUTE", "SYSTEM", "SHELL", "ATTACH", "DETACH", "PRAGMA",
    "COPY", "LOAD_EXTENSION", "GRANT", "REVOKE", "CREATE", "IMPORT",
})

PATCH_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,24}$")
SAVEPOINT_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
SAFE_PATCH_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}\.arkpatch$")


class ArkqlError(Exception):
    """Base error for ARKQL lexer, parser, validator, or execution failures."""


class ArkqlSecurityError(ArkqlError):
    """Raised when AST or binary validator detects injection, path traversal, or bounds abuse."""


class ArkqlIntegrityError(ArkqlError):
    """Raised when `ARKPCH01` / `ARKQDB01` CRC32, SHA-256, or 64B alignment verification fails."""


def align64(n: int) -> int:
    return (int(n) + (ARKHAL_ALIGN - 1)) & ~(ARKHAL_ALIGN - 1)


def crc32_ieee(data: Union[bytes, bytearray, memoryview]) -> int:
    return int(zlib.crc32(data) & 0xFFFFFFFF)


def c_div_int(num: int, den: int) -> int:
    """Exact C11 / Rust truncating integer division (`-7 / 3 == -2`), avoiding Python `//` floor bias."""
    if den == 0:
        raise ZeroDivisionError("c_div_int division by zero")
    q = abs(int(num)) // abs(int(den))
    return -q if ((int(num) < 0) ^ (int(den) < 0)) else q


def clamp_i32_sym(val: int) -> int:
    if val > I32_SYM_MAX:
        return I32_SYM_MAX
    if val < I32_SYM_MIN:
        return I32_SYM_MIN
    return int(val)


def clamp_i32_sym_np(arr_i64: np.ndarray) -> np.ndarray:
    return np.clip(arr_i64, I32_SYM_MIN, I32_SYM_MAX).astype(np.int32)


def parse_decimal_to_q18(lit: str) -> int:
    """
    Pure-integer decimal string -> `Q14.18` (`int64`) converter (`0` IEEE-754 float parsing!).
    Identical bit-for-bit to `parse_decimal_to_q18` in `arkond_native/src/arkql_engine.rs`.
    """
    s = lit.strip()
    if not s:
        raise ArkqlError("Empty numeric literal")
    neg = False
    if s[0] == "-":
        neg = True
        s = s[1:]
    elif s[0] == "+":
        s = s[1:]
    if not s:
        raise ArkqlError(f"Malformed numeric literal: {lit!r}")
    parts = s.split(".")
    if len(parts) > 2:
        raise ArkqlError(f"Malformed decimal literal: {lit!r}")
    int_part = parts[0] if parts[0] != "" else "0"
    frac_part = parts[1] if len(parts) == 2 else ""
    if not int_part.isdigit() or (frac_part and not frac_part.isdigit()):
        raise ArkqlError(f"Non-digit in decimal literal: {lit!r}")
    if len(int_part) > 12:
        raise ArkqlSecurityError(f"Numeric literal magnitude overflow: {lit!r}")
    frac_part = frac_part[:18]
    k = len(frac_part)
    denom = 10 ** k
    numer = int(int_part) * denom + (int(frac_part) if frac_part else 0)
    mag_q18 = ((numer * Q18_ONE) + (denom // 2)) // denom
    return -int(mag_q18) if neg else int(mag_q18)


def q18_to_float(val_q18: int) -> float:
    return float(val_q18) / float(Q18_ONE)


def float_state_to_q18(wkv_f32: np.ndarray) -> np.ndarray:
    """Deterministic `FP32 -> Q14.18 (int32)` quantizer for live `RWKV7-7.2B` `[L, H, 64, 64]` states."""
    arr = np.asarray(wkv_f32, dtype=np.float64)
    if arr.ndim == 5 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 4 or arr.shape[2:] != (64, 64):
        raise ValueError(f"Expected `[L, H, 64, 64]` WKV-7 state, got {arr.shape}")
    scaled = np.rint(arr * float(Q18_ONE))
    return np.ascontiguousarray(np.clip(scaled, I32_SYM_MIN, I32_SYM_MAX), dtype=np.int32)


def q18_state_to_float(wkv_q18: np.ndarray, add_batch_dim: bool = False) -> np.ndarray:
    """Exact `Q14.18 (int32) -> FP32` dequantizer back to `[L, (1,) H, 64, 64]`."""
    f32 = (np.asarray(wkv_q18, dtype=np.float32) * np.float32(1.0 / float(Q18_ONE))).astype(np.float32)
    if add_batch_dim and f32.ndim == 4:
        return np.ascontiguousarray(f32[:, None, :, :, :], dtype=np.float32)
    return np.ascontiguousarray(f32, dtype=np.float32)


def canonical_q18_bytes(wkv_q18: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(wkv_q18, dtype="<i4")
    return arr.tobytes()


def sha256_q18_state_bytes(wkv_q18: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(wkv_q18, dtype="<i4")
    return hashlib.sha256(memoryview(arr).cast("B")).digest()


def sha256_q18_state_hex(wkv_q18: np.ndarray) -> str:
    return sha256_q18_state_bytes(wkv_q18).hex()


def count_differing_bits_q18(a_q18: np.ndarray, b_q18: np.ndarray) -> Dict[str, Any]:
    """Counts exact element, byte, and bit differences across two `Q14.18` state tensors."""
    a = np.ascontiguousarray(a_q18, dtype="<i4")
    b = np.ascontiguousarray(b_q18, dtype="<i4")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    ba = np.frombuffer(a.tobytes(), dtype=np.uint8)
    bb = np.frombuffer(b.tobytes(), dtype=np.uint8)
    xor_u8 = np.bitwise_xor(ba, bb)
    diff_elems = int(np.count_nonzero(a != b))
    diff_bytes = int(np.count_nonzero(xor_u8))
    diff_bits = int(np.unpackbits(xor_u8).sum())
    sha_a = hashlib.sha256(ba.tobytes()).hexdigest()
    sha_b = hashlib.sha256(bb.tobytes()).hexdigest()
    return {
        "sha256_a": sha_a,
        "sha256_b": sha_b,
        "sha256_equal": sha_a == sha_b,
        "total_elements": int(a.size),
        "differing_elements": diff_elems,
        "total_bytes": int(ba.size),
        "differing_bytes": diff_bytes,
        "total_bits": int(ba.size * 8),
        "differing_bits": diff_bits,
    }


# ==============================================================================
# 1. Security Validators (Identifier, Path Sandbox & Raw Query Guard)
# ==============================================================================

def validate_patch_id(patch_id: str) -> str:
    if not isinstance(patch_id, str) or not PATCH_ID_RE.match(patch_id):
        raise ArkqlSecurityError(
            f"Invalid patch identifier {patch_id!r}: must match ^[A-Za-z0-9_.-]{{1,24}}$"
        )
    if ".." in patch_id:
        raise ArkqlSecurityError(f"Path traversal sequence '..' forbidden in patch_id {patch_id!r}")
    return patch_id


def validate_savepoint_name(sp_name: str) -> str:
    if not isinstance(sp_name, str) or not SAVEPOINT_ID_RE.match(sp_name):
        raise ArkqlSecurityError(
            f"Invalid savepoint identifier {sp_name!r}: must match ^[A-Za-z_][A-Za-z0-9_]{{0,31}}$"
        )
    if sp_name.upper() in FORBIDDEN_SQL_OS_KEYWORDS:
        raise ArkqlSecurityError(f"Forbidden keyword {sp_name!r} used as savepoint name")
    return sp_name


def validate_safe_patch_filename(filename: str) -> str:
    if not isinstance(filename, str) or not SAFE_PATCH_FILE_RE.match(filename):
        raise ArkqlSecurityError(
            f"Rejected unsafe .arkpatch filename {filename!r}: must be bare basename ending in .arkpatch"
        )
    if ".." in filename or "/" in filename or "\\" in filename or ":" in filename or "\x00" in filename:
        raise ArkqlSecurityError(f"Path traversal forbidden in filename {filename!r}")
    return filename


def validate_entity_pin_string(entity: str) -> str:
    if not isinstance(entity, str):
        raise ArkqlSecurityError("Entity name must be a string")
    raw_b = entity.encode("utf-8")
    if len(raw_b) == 0 or len(raw_b) > 256:
        raise ArkqlSecurityError(f"Entity pin length out of range (1..256 B): {len(raw_b)} B")
    for ch in entity:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise ArkqlSecurityError(f"Control character 0x{code:02X} forbidden in PIN ATTEND entity")
    if "--" in entity or "/*" in entity or "*/" in entity or ";" in entity or "\x00" in entity:
        raise ArkqlSecurityError(f"Injection sequence forbidden in PIN ATTEND entity: {entity!r}")
    return entity.strip()


def validate_arkql_raw_security(script: str) -> None:
    if not isinstance(script, str):
        raise ArkqlSecurityError("ARKQL query must be UTF-8 text")
    raw_len = len(script.encode("utf-8"))
    if raw_len == 0:
        raise ArkqlError("Empty ARKQL query")
    if raw_len > MAX_QUERY_BYTES:
        raise ArkqlSecurityError(f"ARKQL query exceeds {MAX_QUERY_BYTES} B limit ({raw_len} B)")
    if "\x00" in script:
        raise ArkqlSecurityError("NUL byte injection forbidden in ARKQL script")


# ==============================================================================
# 2. Pure-Integer `Q14.18` Live Tomography (`INSPECT HEADS`) & MGS Orthonormalizer
# ==============================================================================

HEAD_METRIC_ALIASES: Dict[str, str] = {
    "layer": "layer",
    "head": "head",
    "torus_row": "torus_row",
    "torus_col": "torus_col",
    "frob_norm": "frob_norm",
    "drift": "drift_vs_ref",
    "drift_vs_ref": "drift_vs_ref",
    "slow_ratio": "slow_anchor_ratio_48_64",
    "slow_anchor_ratio_48_64": "slow_anchor_ratio_48_64",
    "fast_energy": "fast_energy_0_48",
    "fast_energy_0_48": "fast_energy_0_48",
    "eff_rank": "eff_rank_proxy",
    "eff_rank_proxy": "eff_rank_proxy",
}

INDEX_INTEGER_FIELDS = frozenset({"layer", "head", "torus_row", "torus_col"})


@dataclasses.dataclass(frozen=True)
class HeadTomographyRow:
    layer: int
    head: int
    torus_row: int
    torus_col: int
    frob_norm_q18: int
    drift_vs_ref_q18: int
    slow_anchor_ratio_48_64_q18: int
    fast_energy_0_48_q18: int
    eff_rank_proxy_q18: int

    def metric_raw(self, canonical_field: str) -> int:
        if canonical_field == "layer":
            return self.layer
        if canonical_field == "head":
            return self.head
        if canonical_field == "torus_row":
            return self.torus_row
        if canonical_field == "torus_col":
            return self.torus_col
        if canonical_field == "frob_norm":
            return self.frob_norm_q18
        if canonical_field == "drift_vs_ref":
            return self.drift_vs_ref_q18
        if canonical_field == "slow_anchor_ratio_48_64":
            return self.slow_anchor_ratio_48_64_q18
        if canonical_field == "fast_energy_0_48":
            return self.fast_energy_0_48_q18
        if canonical_field == "eff_rank_proxy":
            return self.eff_rank_proxy_q18
        raise ArkqlError(f"Unknown metric field: {canonical_field!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "head": self.head,
            "torus_row": self.torus_row,
            "torus_col": self.torus_col,
            "frob_norm_q18": self.frob_norm_q18,
            "frob_norm": round(q18_to_float(self.frob_norm_q18), 6),
            "drift_vs_ref_q18": self.drift_vs_ref_q18,
            "drift_vs_ref": round(q18_to_float(self.drift_vs_ref_q18), 6),
            "slow_anchor_ratio_48_64_q18": self.slow_anchor_ratio_48_64_q18,
            "slow_anchor_ratio_48_64": round(q18_to_float(self.slow_anchor_ratio_48_64_q18), 6),
            "fast_energy_0_48_q18": self.fast_energy_0_48_q18,
            "fast_energy_0_48": round(q18_to_float(self.fast_energy_0_48_q18), 6),
            "eff_rank_proxy_q18": self.eff_rank_proxy_q18,
            "eff_rank_proxy": round(q18_to_float(self.eff_rank_proxy_q18), 6),
        }


def compute_head_tomography_row_q18(
    layer: int,
    head: int,
    tile_q18: np.ndarray,
    ref_tile_q18: Optional[np.ndarray] = None,
) -> HeadTomographyRow:
    """
    Pure-integer `Q14.18` single-tile `[64, 64]` tomography kernel (`0` float ops!).
    Matches `compute_head_tomography_row_q18` in `arkond_native/src/arkql_engine.rs` bit-for-bit.
    """
    s = np.asarray(tile_q18, dtype=np.int64)
    s2 = s * s  # each element <= 2^62, fits in signed int64!
    # Sum per row in Python arbitrary-precision integers to avoid int64 overflow when 64 * 2^62 = 2^68
    row_energies: List[int] = [int(x) for x in np.sum(s2[:, :32], axis=1)]
    row_hi = [int(x) for x in np.sum(s2[:, 32:], axis=1)]
    for i in range(64):
        row_energies[i] += row_hi[i]

    e_tot = sum(row_energies)
    e_fast = int(np.sum(s2[:, :24])) + int(np.sum(s2[:, 24:48]))
    e_slow = e_tot - e_fast

    if ref_tile_q18 is not None:
        r = np.asarray(ref_tile_q18, dtype=np.int64)
        r2 = r * r
        e_ref = int(np.sum(r2[:, :32])) + int(np.sum(r2[:, 32:]))
        dv = s - r
        if int(np.max(np.abs(dv))) < (1 << 31):
            dv2 = dv * dv
            e_diff = int(np.sum(dv2[:, :32])) + int(np.sum(dv2[:, 32:]))
        else:
            dvo = dv.astype(object)
            e_diff = int(np.sum(dvo * dvo))
    else:
        e_ref = 0
        e_diff = e_tot

    frob_q18 = math.isqrt(e_tot)
    fast_q18 = math.isqrt(e_fast)
    slow_ratio_q18 = 0 if e_tot == 0 else ((e_slow << 18) + (e_tot >> 1)) // e_tot

    diff_frob = math.isqrt(e_diff)
    ref_frob = math.isqrt(e_ref)
    denom_ref = ref_frob if ref_frob > DRIFT_DENOM_FLOOR_Q18 else DRIFT_DENOM_FLOOR_Q18
    drift_q18 = ((diff_frob << 18) + (denom_ref >> 1)) // denom_ref

    if e_tot == 0:
        eff_rank_q18 = 0
    else:
        sh = 0 if e_tot < (1 << 54) else 20
        e_s = 0
        sq_s = 0
        for re_i in row_energies:
            rs = re_i >> sh
            e_s += rs
            sq_s += rs * rs
        eff_rank_q18 = Q18_ONE if sq_s == 0 else (((e_s * e_s) << 18) + (sq_s >> 1)) // sq_s

    return HeadTomographyRow(
        layer=int(layer),
        head=int(head),
        torus_row=int(head) // 8,
        torus_col=int(head) % 8,
        frob_norm_q18=int(frob_q18),
        drift_vs_ref_q18=int(drift_q18),
        slow_anchor_ratio_48_64_q18=int(slow_ratio_q18),
        fast_energy_0_48_q18=int(fast_q18),
        eff_rank_proxy_q18=int(eff_rank_q18),
    )


def mgs_orthonormalize_q18(basis_in_q18: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    Deterministic pure-integer `Q14.18` Modified Gram-Schmidt orthonormalizer (`0` floats!).
    Produces `r` orthonormal rows in `i32[64]` (`||b_m||_2 ~= 2^18`), matching Rust bit-for-bit.
    """
    out: List[List[int]] = []
    for row in basis_in_q18:
        if len(row) != 64:
            raise ArkqlError(f"Basis vector must have length 64, got {len(row)}")
        w = [int(x) for x in row]
        for prev in out:
            dot_wp = sum(w[j] * prev[j] for j in range(64))
            proj_q18 = (dot_wp + (1 << 17)) >> 18
            for j in range(64):
                w[j] -= (proj_q18 * prev[j] + (1 << 17)) >> 18
        e_w = sum(w[j] * w[j] for j in range(64))
        norm_w = math.isqrt(e_w)
        if norm_w == 0:
            out.append([0] * 64)
        else:
            b_hat = [clamp_i32_sym(c_div_int(w[j] << 18, norm_w)) for j in range(64)]
            out.append(b_hat)
    return out


# ==============================================================================
# 3. Exact `Q14.18` WKV-7 Token Tape Frame & Sherman-Morrison `A_t^{-1}` Un-Read
# ==============================================================================

@dataclasses.dataclass
class TapeFrameQ16:
    """
    Compact `Q16` / `Q24` per-token WKV-7 transition factors across `[L, H, 64]`:
      - `d_q24`: `[L, H, 64]` int32 (`Q24` diagonal decay `exp(-exp(w))`, in `[8_582_254 .. 16_777_216]`)
      - `kk_q16`: `[L, H, 64]` int32 (`Q16` L2-normalized key removal direction)
      - `ks_q16`: `[L, H, 64]` int32 (`Q16` scaled write key)
      - `v_q16`: `[L, H, 64]` int32 (`Q16` value vector)
      - `a_q16`: `[L, H, 64]` int32 (`Q16` in-context learning rate `a_t in [0 .. 65536]`)
    """
    d_q24: np.ndarray
    kk_q16: np.ndarray
    ks_q16: np.ndarray
    v_q16: np.ndarray
    a_q16: np.ndarray

    def validate_shape(self, n_layers: int, n_heads: int) -> None:
        expected = (n_layers, n_heads, 64)
        for nm, arr in (
            ("d_q24", self.d_q24),
            ("kk_q16", self.kk_q16),
            ("ks_q16", self.ks_q16),
            ("v_q16", self.v_q16),
            ("a_q16", self.a_q16),
        ):
            if tuple(arr.shape) != expected:
                raise ArkqlError(f"TapeFrameQ16.{nm} shape {arr.shape} != expected {expected}")

    def to_bytes(self) -> bytes:
        L, H, _ = self.d_q24.shape
        stacked = np.stack(
            [
                np.ascontiguousarray(self.d_q24, dtype="<i4"),
                np.ascontiguousarray(self.kk_q16, dtype="<i4"),
                np.ascontiguousarray(self.ks_q16, dtype="<i4"),
                np.ascontiguousarray(self.v_q16, dtype="<i4"),
                np.ascontiguousarray(self.a_q16, dtype="<i4"),
            ],
            axis=2,
        )  # [L, H, 5, 64]
        assert stacked.shape == (L, H, 5, 64)
        return np.ascontiguousarray(stacked, dtype="<i4").tobytes()

    @classmethod
    def from_bytes(cls, raw: Union[bytes, memoryview], n_layers: int, n_heads: int) -> "TapeFrameQ16":
        need = n_layers * n_heads * 5 * 64 * 4
        if len(raw) != need:
            raise ArkqlIntegrityError(f"TapeFrameQ16 byte size mismatch: {len(raw)} != {need}")
        arr = np.frombuffer(raw, dtype="<i4").reshape((n_layers, n_heads, 5, 64)).copy()
        return cls(
            d_q24=arr[:, :, 0, :],
            kk_q16=arr[:, :, 1, :],
            ks_q16=arr[:, :, 2, :],
            v_q16=arr[:, :, 3, :],
            a_q16=arr[:, :, 4, :],
        )


def build_deterministic_tape_frame_q16(
    n_layers: int,
    n_heads: int,
    seed: int,
) -> TapeFrameQ16:
    """Builds a well-conditioned realistic WKV-7 `Q16`/`Q24` token transition frame for testing & stress runs."""
    rng = np.random.default_rng(seed)
    # Decay d in [0.82, 0.995] * 2^24 (well inside physical RWKV-7 decay regime >= 0.5115)
    d_q24 = rng.integers(int(0.82 * Q24_ONE), int(0.995 * Q24_ONE), size=(n_layers, n_heads, 64), dtype=np.int32)
    raw_k = rng.normal(0.0, 1.0, size=(n_layers, n_heads, 64))
    raw_k = raw_k / (np.linalg.norm(raw_k, axis=-1, keepdims=True) + 1e-12)
    kk_q16 = np.clip(np.rint(raw_k * Q16_ONE), -Q16_ONE, Q16_ONE).astype(np.int32)
    ks_q16 = rng.integers(-int(0.45 * Q16_ONE), int(0.45 * Q16_ONE), size=(n_layers, n_heads, 64), dtype=np.int32)
    v_q16 = rng.integers(-int(0.45 * Q16_ONE), int(0.45 * Q16_ONE), size=(n_layers, n_heads, 64), dtype=np.int32)
    # In-context learning rate a_t in [0.05, 0.45] * 2^16 (strictly non-singular 1 - b.u > 0.45)
    a_q16 = rng.integers(int(0.05 * Q16_ONE), int(0.45 * Q16_ONE), size=(n_layers, n_heads, 64), dtype=np.int32)
    return TapeFrameQ16(d_q24=d_q24, kk_q16=kk_q16, ks_q16=ks_q16, v_q16=v_q16, a_q16=a_q16)


def forward_wkv7_frame_q18(wkv_q18: np.ndarray, frame: TapeFrameQ16) -> np.ndarray:
    """
    Exact pure-integer `Q14.18` WKV-7 DPLR forward step matching `hal_q14_18.c` lines 1043-1058
    and `arkond_native/src/arkql_engine.rs::forward_wkv7_frame_q18` bit-for-bit!
    """
    s = np.asarray(wkv_q18, dtype=np.int64)  # [L, H, 64_v, 64_k]
    L, H, _, _ = s.shape
    frame.validate_shape(L, H)

    d = frame.d_q24.astype(np.int64)       # [L, H, 64]
    kk = frame.kk_q16.astype(np.int64)     # [L, H, 64]
    ks = frame.ks_q16.astype(np.int64)     # [L, H, 64]
    v = frame.v_q16.astype(np.int64)       # [L, H, 64]
    a = frame.a_q16.astype(np.int64)       # [L, H, 64]

    bb = (kk * a + (1 << 15)) >> 16        # [L, H, 64]
    # dot_kk[l, h, i] = sum_{j=0..63} s[l, h, i, j] * kk[l, h, j]
    # Max term: 2^31 * 2^16 = 2^47; sum of 64 terms <= 2^53 (exact in int64!)
    dot_kk = np.einsum("lhij,lhj->lhi", s, kk, optimize=False)  # [L, H, 64] exact int64
    sa = (-dot_kk + (1 << 15)) >> 16                 # [L, H, 64] int64

    # Pure int64 arithmetic: |t1| <= 2^55, |t2| <= 2^61, |t3| <= 2^43 -> sum < 2^61.1 < INT64_MAX (0 overflow!)
    t1 = s * d[:, :, None, :]
    t2 = (sa[:, :, :, None] * bb[:, :, None, :]) << 8
    t3 = (v[:, :, :, None] * ks[:, :, None, :]) << 10
    s_nxt = (t1 + t2 + t3 + (1 << 23)) >> 24
    return np.ascontiguousarray(clamp_i32_sym_np(s_nxt), dtype=np.int32)


def sherman_morrison_unread_frame_q18(wkv_q18: np.ndarray, frame: TapeFrameQ16) -> np.ndarray:
    """
    Exact pure-integer `Q14.18` Sherman-Morrison `A_t^{-1}` backward un-read step matching
    `hal_q14_18.c::sherman_morrison_unread_slot_q18` and `arkond_native/src/arkql_engine.rs` bit-for-bit!
    """
    s = np.asarray(wkv_q18, dtype=np.int64)
    L, H, _, _ = s.shape
    frame.validate_shape(L, H)

    d = np.maximum(frame.d_q24.astype(np.int64), 65_536)  # [L, H, 64] > 0
    kk = frame.kk_q16.astype(np.int64)
    ks = frame.ks_q16.astype(np.int64)
    v = frame.v_q16.astype(np.int64)
    a = frame.a_q16.astype(np.int64)

    bb = (kk * a + (1 << 15)) >> 16
    inv_d_q24 = ((1 << 48) + (d >> 1)) // d               # positive num & den -> exact
    u_tilde_q16 = (kk * inv_d_q24 + (1 << 23)) >> 24
    z_tilde_q16 = (bb * inv_d_q24 + (1 << 23)) >> 24
    dot_bu_q24 = np.sum(((bb * u_tilde_q16) + 128) >> 8, axis=-1)  # [L, H]

    denom_q24 = Q24_ONE - dot_bu_q24
    denom_q24 = np.where(
        (denom_q24 >= 0) & (denom_q24 < SM_TIKHONOV_GUARD_Q24),
        SM_TIKHONOV_GUARD_Q24,
        np.where(
            (denom_q24 < 0) & (denom_q24 > -SM_TIKHONOV_GUARD_Q24),
            -SM_TIKHONOV_GUARD_Q24,
            denom_q24,
        ),
    )  # [L, H]

    write_q18 = ((v[:, :, :, None] * ks[:, :, None, :]) + (1 << 13)) >> 14  # [L, H, 64, 64]
    s_mid = s - write_q18                                                   # |s_mid| < 2^32 (exact int64)
    su_q34 = np.einsum("lhij,lhj->lhi", s_mid, u_tilde_q16, optimize=False) # |su_q34| < 2^55 (exact int64)
    su_q18 = (su_q34 + (1 << 15)) >> 16                                     # [L, H, 64]

    if int(np.max(np.abs(su_q18))) < (1 << 38):
        num_c = su_q18 << 24
        den_c = denom_q24[:, :, None]
        neg_c = (num_c < 0) ^ (den_c < 0)
        q_c = np.abs(num_c) // np.abs(den_c)
        coeff_q18 = np.where(neg_c, -q_c, q_c).astype(np.int64)
    else:
        num_co = su_q18.astype(object) << 24
        den_co = denom_q24[:, :, None].astype(object)
        neg_co = (num_co < 0) ^ (den_co < 0)
        q_co = np.abs(num_co) // np.abs(den_co)
        coeff_q18 = np.where(neg_co, -q_co, q_co).astype(np.int64)

    diag_inv = ((s_mid * inv_d_q24[:, :, None, :]) + (1 << 23)) >> 24       # |s_mid*inv_d| < 2^57 (exact int64)
    if int(np.max(np.abs(coeff_q18))) < (1 << 44):
        rank1_inv = ((coeff_q18[:, :, :, None] * z_tilde_q16[:, :, None, :]) + (1 << 15)) >> 16
        prev_s = diag_inv + rank1_inv
        return np.ascontiguousarray(clamp_i32_sym_np(prev_s), dtype=np.int32)
    rank1_invo = ((coeff_q18[:, :, :, None].astype(object) * z_tilde_q16[:, :, None, :].astype(object)) + (1 << 15)) >> 16
    prev_so = diag_inv.astype(object) + rank1_invo
    prev_clipped = np.where(prev_so > I32_SYM_MAX, I32_SYM_MAX, np.where(prev_so < I32_SYM_MIN, I32_SYM_MIN, prev_so))
    return np.ascontiguousarray(prev_clipped.astype(np.int32), dtype=np.int32)


# ==============================================================================
# 4. `64B`-Aligned `ARKQDB01` `.arkqdb` & `ARKPCH01` `.arkpatch` Binary Containers
# ==============================================================================

def serialize_arkqdb01(
    wkv_q18: np.ndarray,
    ref_q18: Optional[np.ndarray] = None,
    tape: Sequence[TapeFrameQ16] = (),
) -> bytes:
    """Serializes `[L, H, 64, 64]` `Q14.18` state + optional ref + optional tape into 64B-aligned `ARKQDB01`."""
    s = np.ascontiguousarray(wkv_q18, dtype="<i4")
    if s.ndim != 4 or s.shape[2:] != (64, 64):
        raise ArkqlError(f"Expected `[L, H, 64, 64]` state, got {s.shape}")
    L, H, _, _ = s.shape
    flags = 0
    s_bytes = s.tobytes()
    s_padded_len = align64(len(s_bytes))
    state_off = 64
    cur_off = state_off + s_padded_len

    ref_off = 0
    ref_bytes = b""
    ref_padded_len = 0
    if ref_q18 is not None:
        r = np.ascontiguousarray(ref_q18, dtype="<i4")
        if r.shape != s.shape:
            raise ArkqlError(f"Reference state shape {r.shape} != {s.shape}")
        flags |= 1
        ref_off = cur_off
        ref_bytes = r.tobytes()
        ref_padded_len = align64(len(ref_bytes))
        cur_off += ref_padded_len

    tape_off = 0
    tape_chunks: List[bytes] = []
    tape_padded_len = 0
    if tape:
        flags |= 2
        tape_off = cur_off
        for fr in tape:
            fr.validate_shape(L, H)
            tape_chunks.append(fr.to_bytes())
        raw_tape = b"".join(tape_chunks)
        tape_padded_len = align64(len(raw_tape))
        cur_off += tape_padded_len
    else:
        raw_tape = b""

    hdr_prefix = struct.pack(
        "<8sHHIIIIIQQQ",
        ARKQDB_MAGIC,
        1,
        flags,
        L,
        H,
        64,
        64,
        len(tape),
        state_off,
        ref_off,
        tape_off,
    )
    assert len(hdr_prefix) == 56
    hcrc = crc32_ieee(hdr_prefix)
    hdr = hdr_prefix + struct.pack("<II", hcrc, 0)
    assert len(hdr) == 64

    out = bytearray(cur_off)
    out[0:64] = hdr
    out[state_off : state_off + len(s_bytes)] = s_bytes
    if ref_off:
        out[ref_off : ref_off + len(ref_bytes)] = ref_bytes
    if tape_off:
        out[tape_off : tape_off + len(raw_tape)] = raw_tape
    assert len(out) % 64 == 0
    return bytes(out)


def deserialize_arkqdb01(raw: bytes) -> Tuple[np.ndarray, Optional[np.ndarray], List[TapeFrameQ16]]:
    if len(raw) < 64 or (len(raw) % 64) != 0:
        raise ArkqlIntegrityError(f"ARKQDB01 size {len(raw)} is invalid or not 64B-aligned")
    magic, ver, flags, L, H, dv, dk, tape_len, state_off, ref_off, tape_off = struct.unpack(
        "<8sHHIIIIIQQQ", raw[0:56]
    )
    hcrc_stored, _ = struct.unpack("<II", raw[56:64])
    if magic != ARKQDB_MAGIC or ver != 1:
        raise ArkqlIntegrityError(f"Invalid ARKQDB01 magic/version: {magic!r} v{ver}")
    if crc32_ieee(raw[0:56]) != hcrc_stored:
        raise ArkqlIntegrityError("ARKQDB01 header CRC32 mismatch")
    if dv != 64 or dk != 64 or L == 0 or H == 0 or L > 256 or H > 256:
        raise ArkqlIntegrityError(f"Invalid ARKQDB01 dimensions: ({L}, {H}, {dv}, {dk})")
    st_bytes = L * H * 64 * 64 * 4
    if state_off % 64 != 0 or state_off + st_bytes > len(raw):
        raise ArkqlIntegrityError("ARKQDB01 state_offset out of bounds")
    wkv = np.frombuffer(raw, dtype="<i4", count=L * H * 4096, offset=state_off).reshape((L, H, 64, 64)).copy()

    ref_arr: Optional[np.ndarray] = None
    if flags & 1:
        if ref_off % 64 != 0 or ref_off + st_bytes > len(raw):
            raise ArkqlIntegrityError("ARKQDB01 ref_offset out of bounds")
        ref_arr = np.frombuffer(raw, dtype="<i4", count=L * H * 4096, offset=ref_off).reshape((L, H, 64, 64)).copy()

    tape_list: List[TapeFrameQ16] = []
    if (flags & 2) and tape_len > 0:
        fr_bytes = L * H * 5 * 64 * 4
        if tape_off % 64 != 0 or tape_off + tape_len * fr_bytes > len(raw):
            raise ArkqlIntegrityError("ARKQDB01 tape_offset out of bounds")
        mv = memoryview(raw)
        for ti in range(tape_len):
            off_i = tape_off + ti * fr_bytes
            tape_list.append(TapeFrameQ16.from_bytes(mv[off_i : off_i + fr_bytes], L, H))
    return wkv, ref_arr, tape_list


@dataclasses.dataclass
class ArkPatchContainer:
    """
    `64B`-aligned `ARKPCH01` reversible `.arkpatch` micro-patch container:
      - `[0..64]`   Header (`ARKPCH01` + `header_crc32` + `patch_id[24]`)
      - `[64..128]` State Hash Chain (`pre_sha256[32]` + `post_sha256[32]`)
      - `[128..F]`  `64B`-padded Payload (`APPLY_RANK_R`, `EXCISE_SUBSPACE`, or `UNREAD_TAPE`)
      - `[F..F+64]` `64B`-aligned Cryptographic Footer (`ARKFTR01` + `payload_sha256[32]` + `payload_crc32`)
    """
    patch_id: str
    op_kind: int
    n_layers_ctx: int
    n_heads_ctx: int
    num_records: int
    rank_or_steps: int
    pre_sha256: bytes
    post_sha256: bytes
    payload_raw: bytes

    def to_aligned_bytes(self) -> bytes:
        pid = validate_patch_id(self.patch_id)
        if len(self.pre_sha256) != 32 or len(self.post_sha256) != 32:
            raise ArkqlIntegrityError("pre_sha256 and post_sha256 must be 32 bytes")
        pid_b = pid.encode("ascii")
        pid_24 = pid_b + (b"\x00" * (24 - len(pid_b)))
        payload_off = 128
        raw_len = len(self.payload_raw)
        footer_off = align64(payload_off + raw_len)

        hdr_0_36 = struct.pack(
            "<8sHHHHIHHIII",
            ARKPCH_MAGIC,
            1,
            self.op_kind,
            self.n_layers_ctx,
            self.n_heads_ctx,
            self.num_records,
            self.rank_or_steps,
            0,
            payload_off,
            raw_len,
            footer_off,
        )
        assert len(hdr_0_36) == 36
        hcrc = crc32_ieee(hdr_0_36 + pid_24)
        header_64 = hdr_0_36 + struct.pack("<I", hcrc) + pid_24
        assert len(header_64) == 64

        chain_64 = self.pre_sha256 + self.post_sha256
        assert len(chain_64) == 64

        pad_len = footer_off - (payload_off + raw_len)
        padded_payload = self.payload_raw + (b"\x00" * pad_len)
        body_before_footer = header_64 + chain_64 + padded_payload
        assert len(body_before_footer) == footer_off

        p_crc = crc32_ieee(padded_payload)
        p_sha = hashlib.sha256(body_before_footer).digest()
        footer_64 = ARKFTR_MAGIC + p_sha + struct.pack("<I", p_crc) + (b"\x00" * 20)
        assert len(footer_64) == 64

        total = body_before_footer + footer_64
        assert (len(total) % 64) == 0
        return total

    @classmethod
    def from_aligned_bytes(cls, blob: bytes) -> "ArkPatchContainer":
        if len(blob) < 192 or (len(blob) % 64) != 0:
            raise ArkqlIntegrityError(
                f"ARKPCH01 container length {len(blob)} invalid (must be >= 192 and 64B-aligned)"
            )
        hdr_0_36 = blob[0:36]
        (
            magic,
            ver,
            op_kind,
            n_layers_ctx,
            n_heads_ctx,
            num_records,
            rank_or_steps,
            flags,
            payload_off,
            raw_len,
            footer_off,
        ) = struct.unpack("<8sHHHHIHHIII", hdr_0_36)
        (hcrc_stored,) = struct.unpack("<I", blob[36:40])
        pid_24 = blob[40:64]

        if magic != ARKPCH_MAGIC or ver != 1:
            raise ArkqlIntegrityError(f"Invalid ARKPCH01 magic/version: {magic!r} v{ver}")
        if crc32_ieee(hdr_0_36 + pid_24) != hcrc_stored:
            raise ArkqlIntegrityError("ARKPCH01 header CRC32 tamper detected")
        if flags != 0 or payload_off != 128 or (footer_off % 64) != 0:
            raise ArkqlIntegrityError("ARKPCH01 malformed offsets/flags")
        if footer_off + 64 != len(blob) or payload_off + raw_len > footer_off:
            raise ArkqlIntegrityError("ARKPCH01 truncated or inconsistent footer_offset")
        if footer_off - (payload_off + raw_len) >= 64:
            raise ArkqlIntegrityError("ARKPCH01 invalid padding length >= 64")

        # Validate zero-padding bytes in payload tail and footer tail!
        if any(b != 0 for b in blob[payload_off + raw_len : footer_off]):
            raise ArkqlIntegrityError("ARKPCH01 non-zero payload padding tamper detected")
        footer = blob[footer_off : footer_off + 64]
        if footer[0:8] != ARKFTR_MAGIC:
            raise ArkqlIntegrityError("ARKPCH01 missing ARKFTR01 footer magic")
        if any(b != 0 for b in footer[44:64]):
            raise ArkqlIntegrityError("ARKPCH01 non-zero footer reserved bytes tamper detected")

        p_sha_stored = footer[8:40]
        (p_crc_stored,) = struct.unpack("<I", footer[40:44])
        padded_payload = blob[payload_off:footer_off]
        if crc32_ieee(padded_payload) != p_crc_stored:
            raise ArkqlIntegrityError("ARKPCH01 payload CRC32 tamper detected")
        if hashlib.sha256(blob[0:footer_off]).digest() != p_sha_stored:
            raise ArkqlIntegrityError("ARKPCH01 cryptographic SHA-256 footer tamper detected")

        # Validate patch_id ASCII + strict trailing NULs
        nul_pos = pid_24.find(0)
        if nul_pos == -1:
            pid_raw = pid_24
        else:
            if any(b != 0 for b in pid_24[nul_pos:]):
                raise ArkqlIntegrityError("ARKPCH01 non-zero bytes after NUL in patch_id")
            pid_raw = pid_24[:nul_pos]
        try:
            pid_str = pid_raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ArkqlIntegrityError("ARKPCH01 non-ASCII patch_id") from exc
        validate_patch_id(pid_str)

        if op_kind not in (PATCH_OP_APPLY_RANK_R, PATCH_OP_EXCISE_SUBSPACE, PATCH_OP_UNREAD_TAPE):
            raise ArkqlIntegrityError(f"ARKPCH01 unknown op_kind={op_kind}")

        return cls(
            patch_id=pid_str,
            op_kind=op_kind,
            n_layers_ctx=n_layers_ctx,
            n_heads_ctx=n_heads_ctx,
            num_records=num_records,
            rank_or_steps=rank_or_steps,
            pre_sha256=blob[64:96],
            post_sha256=blob[96:128],
            payload_raw=blob[payload_off : payload_off + raw_len],
        )


# ==============================================================================
# 5. Declarative `ARKQL` Lexer & Recursive-Descent AST Parser
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class Token:
    kind: str   # IDENT, NUMBER, STRING, OP, PUNCT, EOF
    val: str
    pos: int


def tokenize_arkql(script: str) -> List[Token]:
    validate_arkql_raw_security(script)
    tokens: List[Token] = []
    n = len(script)
    i = 0
    while i < n:
        ch = script[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Reject SQL comment injection `--` and `/* ... */`!
        if ch == "-" and i + 1 < n and script[i + 1] == "-":
            raise ArkqlSecurityError(f"SQL comment injection '--' rejected at char {i}")
        if ch == "/" and i + 1 < n and script[i + 1] == "*":
            raise ArkqlSecurityError(f"Block comment injection '/*' rejected at char {i}")
        if ch == "*" and i + 1 < n and script[i + 1] == "/":
            raise ArkqlSecurityError(f"Block comment injection '*/' rejected at char {i}")
        if ord(ch) < 0x20:
            raise ArkqlSecurityError(f"Control character 0x{ord(ch):02X} rejected at char {i}")

        # Single-quoted string literal `'...'`
        if ch == "'":
            start = i
            i += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c = script[i]
                if c == "'":
                    if i + 1 < n and script[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                if ord(c) < 0x20:
                    raise ArkqlSecurityError(f"Control character inside string literal at {i}")
                buf.append(c)
                i += 1
            if not closed:
                raise ArkqlSecurityError(f"Unclosed string literal starting at char {start}")
            tokens.append(Token("STRING", "".join(buf), start))
            continue

        # Signed or unsigned number (`-12.34`, `0.15`, `42`)
        if ch.isdigit() or (ch in "+-" and i + 1 < n and script[i + 1].isdigit()):
            start = i
            if ch in "+-":
                i += 1
            while i < n and script[i].isdigit():
                i += 1
            # Dot is decimal point ONLY if NOT `..` range operator!
            if i + 1 < n and script[i] == "." and script[i + 1] != "." and script[i + 1].isdigit():
                i += 1
                while i < n and script[i].isdigit():
                    i += 1
            tokens.append(Token("NUMBER", script[start:i], start))
            continue

        # Range `..`
        if ch == "." and i + 1 < n and script[i + 1] == ".":
            tokens.append(Token("OP", "..", i))
            i += 2
            continue

        # Multi-char comparison ops
        if i + 1 < n and script[i : i + 2] in (">=", "<=", "!=", "<>"):
            op_s = "!=" if script[i : i + 2] == "<>" else script[i : i + 2]
            tokens.append(Token("OP", op_s, i))
            i += 2
            continue

        if ch in (">", "<", "=", "*"):
            tokens.append(Token("OP", ch, i))
            i += 1
            continue

        if ch in ("(", ")", "[", "]", ",", ";", ":"):
            tokens.append(Token("PUNCT", ch, i))
            i += 1
            continue

        # Identifier / Keyword (ASCII letters + digits + `_`)
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (script[i].isalnum() or script[i] == "_"):
                i += 1
            ident = script[start:i]
            if ident.upper() in FORBIDDEN_SQL_OS_KEYWORDS:
                raise ArkqlSecurityError(f"Forbidden SQL/DDL/OS keyword {ident!r} at char {start}")
            tokens.append(Token("IDENT", ident, start))
            continue

        raise ArkqlSecurityError(f"Illegal character {ch!r} in ARKQL query at char {i}")

    tokens.append(Token("EOF", "", n))
    return tokens


# --- AST Nodes ---

@dataclasses.dataclass(frozen=True)
class PredCompare:
    field: str      # canonical metric name
    op: str         # >, >=, <, <=, =, !=
    rhs_raw: int    # integer index or Q18 fixed-point threshold


@dataclasses.dataclass(frozen=True)
class PredBetween:
    field: str
    lo_raw: int
    hi_raw: int


@dataclasses.dataclass(frozen=True)
class PredLogic:
    op: str         # AND, OR
    left: Any
    right: Any


@dataclasses.dataclass(frozen=True)
class PredNot:
    inner: Any


PredicateNode = Union[PredCompare, PredBetween, PredLogic, PredNot]


@dataclasses.dataclass(frozen=True)
class StmtInspectHeads:
    where: Optional[PredicateNode]
    order_by: Optional[str]
    order_desc: bool
    limit: int


@dataclasses.dataclass(frozen=True)
class StmtInspectSession:
    pass


@dataclasses.dataclass(frozen=True)
class StmtSetRef:
    clear: bool


@dataclasses.dataclass(frozen=True)
class StmtPinAttend:
    entities: Tuple[str, ...]
    strength_q18: int
    layer_range: Tuple[int, int]


@dataclasses.dataclass(frozen=True)
class StmtClearAttend:
    pass


@dataclasses.dataclass(frozen=True)
class StmtApplyPatch:
    patch_id: str
    layers: Optional[Tuple[int, ...]]   # None == `*` (all layers)
    heads: Optional[Tuple[int, ...]]    # None == `*` (all heads)
    rank: int
    u_q18: Tuple[Tuple[int, ...], ...]  # [rank][64]
    v_q18: Tuple[Tuple[int, ...], ...]  # [rank][64]


@dataclasses.dataclass(frozen=True)
class StmtApplyPatchBlob:
    filename: str


@dataclasses.dataclass(frozen=True)
class StmtExportPatch:
    patch_id: str
    filename: str


@dataclasses.dataclass(frozen=True)
class StmtExciseSubspace:
    patch_id: str
    layers: Optional[Tuple[int, ...]]
    heads: Optional[Tuple[int, ...]]
    rank: int
    basis_q18: Tuple[Tuple[int, ...], ...]  # [rank][64]


@dataclasses.dataclass(frozen=True)
class StmtUnreadTape:
    steps: int
    patch_id: str


@dataclasses.dataclass(frozen=True)
class StmtRevertPatch:
    patch_id: str


@dataclasses.dataclass(frozen=True)
class StmtSavepoint:
    name: str


@dataclasses.dataclass(frozen=True)
class StmtRollbackTo:
    name: str


@dataclasses.dataclass(frozen=True)
class StmtReleaseSavepoint:
    name: str


ArkqlStmt = Union[
    StmtInspectHeads,
    StmtInspectSession,
    StmtSetRef,
    StmtPinAttend,
    StmtClearAttend,
    StmtApplyPatch,
    StmtApplyPatchBlob,
    StmtExportPatch,
    StmtExciseSubspace,
    StmtUnreadTape,
    StmtRevertPatch,
    StmtSavepoint,
    StmtRollbackTo,
    StmtReleaseSavepoint,
]


class _ArkqlParser:
    def __init__(self, tokens: List[Token]) -> None:
        self.toks = tokens
        self.idx = 0

    def peek(self) -> Token:
        return self.toks[self.idx]

    def next_tok(self) -> Token:
        t = self.toks[self.idx]
        if t.kind != "EOF":
            self.idx += 1
        return t

    def match_kw(self, kw: str) -> bool:
        t = self.peek()
        if t.kind == "IDENT" and t.val.upper() == kw:
            self.idx += 1
            return True
        return False

    def expect_kw(self, kw: str) -> None:
        t = self.next_tok()
        if t.kind != "IDENT" or t.val.upper() != kw:
            raise ArkqlError(f"Expected keyword {kw}, got {t.kind}({t.val!r}) at char {t.pos}")

    def expect_punct(self, p: str) -> None:
        t = self.next_tok()
        if t.kind != "PUNCT" or t.val != p:
            raise ArkqlError(f"Expected {p!r}, got {t.kind}({t.val!r}) at char {t.pos}")

    def expect_string(self) -> str:
        t = self.next_tok()
        if t.kind != "STRING":
            raise ArkqlError(f"Expected single-quoted string, got {t.kind}({t.val!r}) at char {t.pos}")
        return t.val

    def expect_int(self) -> int:
        t = self.next_tok()
        if t.kind != "NUMBER" or "." in t.val:
            raise ArkqlError(f"Expected integer literal, got {t.kind}({t.val!r}) at char {t.pos}")
        return int(t.val)

    def expect_number_str(self) -> str:
        t = self.next_tok()
        if t.kind != "NUMBER":
            raise ArkqlError(f"Expected numeric literal, got {t.kind}({t.val!r}) at char {t.pos}")
        return t.val

    def parse_script(self) -> List[ArkqlStmt]:
        stmts: List[ArkqlStmt] = []
        while self.peek().kind != "EOF":
            if self.peek().kind == "PUNCT" and self.peek().val == ";":
                self.next_tok()
                continue
            stmts.append(self.parse_stmt())
            if self.peek().kind == "PUNCT" and self.peek().val == ";":
                self.next_tok()
            elif self.peek().kind != "EOF":
                t = self.peek()
                raise ArkqlError(f"Expected ';' between statements, got {t.val!r} at char {t.pos}")
        if not stmts:
            raise ArkqlError("No executable ARKQL statements found")
        return stmts

    def parse_stmt(self) -> ArkqlStmt:
        t = self.peek()
        if t.kind != "IDENT":
            raise ArkqlError(f"Expected statement keyword, got {t.kind}({t.val!r}) at char {t.pos}")
        kw = t.val.upper()
        if kw == "INSPECT":
            return self._parse_inspect()
        if kw == "SET":
            self.expect_kw("SET")
            self.expect_kw("REF")
            self.expect_kw("CURRENT")
            return StmtSetRef(clear=False)
        if kw == "RESET":
            self.expect_kw("RESET")
            self.expect_kw("REF")
            return StmtSetRef(clear=True)
        if kw == "PIN":
            return self._parse_pin_attend()
        if kw == "CLEAR":
            self.expect_kw("CLEAR")
            self.expect_kw("ATTEND")
            return StmtClearAttend()
        if kw == "APPLY":
            return self._parse_apply_patch()
        if kw == "EXPORT":
            self.expect_kw("EXPORT")
            self.expect_kw("PATCH")
            pid = validate_patch_id(self.expect_string())
            self.expect_kw("TO")
            fn = validate_safe_patch_filename(self.expect_string())
            return StmtExportPatch(patch_id=pid, filename=fn)
        if kw == "EXCISE":
            return self._parse_excise_subspace()
        if kw == "UNREAD":
            return self._parse_unread()
        if kw == "REVERT":
            self.expect_kw("REVERT")
            self.expect_kw("PATCH")
            pid = validate_patch_id(self.expect_string())
            return StmtRevertPatch(patch_id=pid)
        if kw == "SAVEPOINT":
            self.expect_kw("SAVEPOINT")
            nm_tok = self.next_tok()
            if nm_tok.kind != "IDENT":
                raise ArkqlError("Expected identifier after SAVEPOINT")
            return StmtSavepoint(name=validate_savepoint_name(nm_tok.val))
        if kw == "ROLLBACK":
            self.expect_kw("ROLLBACK")
            self.expect_kw("TO")
            self.match_kw("SAVEPOINT")
            nm_tok = self.next_tok()
            if nm_tok.kind != "IDENT":
                raise ArkqlError("Expected savepoint name after ROLLBACK TO")
            return StmtRollbackTo(name=validate_savepoint_name(nm_tok.val))
        if kw == "RELEASE":
            self.expect_kw("RELEASE")
            self.match_kw("SAVEPOINT")
            nm_tok = self.next_tok()
            if nm_tok.kind != "IDENT":
                raise ArkqlError("Expected savepoint name after RELEASE")
            return StmtReleaseSavepoint(name=validate_savepoint_name(nm_tok.val))
        raise ArkqlSecurityError(f"Unsupported or forbidden ARKQL command {t.val!r} at char {t.pos}")

    def _parse_inspect(self) -> Union[StmtInspectHeads, StmtInspectSession]:
        self.expect_kw("INSPECT")
        if self.match_kw("SESSION"):
            return StmtInspectSession()
        self.expect_kw("HEADS")
        where_node: Optional[PredicateNode] = None
        if self.match_kw("WHERE"):
            where_node = self._parse_or_expr(depth=0)
        order_by: Optional[str] = None
        order_desc = True
        if self.match_kw("ORDER"):
            self.expect_kw("BY")
            f_tok = self.next_tok()
            if f_tok.kind != "IDENT" or f_tok.val.lower() not in HEAD_METRIC_ALIASES:
                raise ArkqlError(f"Unknown ORDER BY metric {f_tok.val!r}")
            order_by = HEAD_METRIC_ALIASES[f_tok.val.lower()]
            if self.match_kw("ASC"):
                order_desc = False
            elif self.match_kw("DESC"):
                order_desc = True
        limit = MAX_INSPECT_LIMIT
        if self.match_kw("LIMIT"):
            limit = self.expect_int()
            if limit <= 0 or limit > MAX_INSPECT_LIMIT:
                raise ArkqlSecurityError(f"LIMIT {limit} out of allowed bounds [1..{MAX_INSPECT_LIMIT}]")
        return StmtInspectHeads(where=where_node, order_by=order_by, order_desc=order_desc, limit=limit)

    def _parse_or_expr(self, depth: int) -> PredicateNode:
        if depth > MAX_AST_DEPTH:
            raise ArkqlSecurityError(f"WHERE predicate exceeds MAX_AST_DEPTH={MAX_AST_DEPTH}")
        node = self._parse_and_expr(depth + 1)
        while self.match_kw("OR"):
            rhs = self._parse_and_expr(depth + 1)
            node = PredLogic("OR", node, rhs)
        return node

    def _parse_and_expr(self, depth: int) -> PredicateNode:
        if depth > MAX_AST_DEPTH:
            raise ArkqlSecurityError(f"WHERE predicate exceeds MAX_AST_DEPTH={MAX_AST_DEPTH}")
        node = self._parse_not_expr(depth + 1)
        while self.match_kw("AND"):
            rhs = self._parse_not_expr(depth + 1)
            node = PredLogic("AND", node, rhs)
        return node

    def _parse_not_expr(self, depth: int) -> PredicateNode:
        if depth > MAX_AST_DEPTH:
            raise ArkqlSecurityError(f"WHERE predicate exceeds MAX_AST_DEPTH={MAX_AST_DEPTH}")
        if self.match_kw("NOT"):
            return PredNot(self._parse_not_expr(depth + 1))
        if self.peek().kind == "PUNCT" and self.peek().val == "(":
            self.next_tok()
            inner = self._parse_or_expr(depth + 1)
            self.expect_punct(")")
            return inner
        return self._parse_atom_pred()

    def _parse_field_rhs(self, canonical_field: str) -> int:
        if canonical_field in INDEX_INTEGER_FIELDS:
            return self.expect_int()
        return parse_decimal_to_q18(self.expect_number_str())

    def _parse_atom_pred(self) -> PredicateNode:
        f_tok = self.next_tok()
        if f_tok.kind != "IDENT" or f_tok.val.lower() not in HEAD_METRIC_ALIASES:
            raise ArkqlError(f"Unknown head tomography field {f_tok.val!r} at char {f_tok.pos}")
        canon = HEAD_METRIC_ALIASES[f_tok.val.lower()]
        if self.match_kw("BETWEEN"):
            lo = self._parse_field_rhs(canon)
            self.expect_kw("AND")
            hi = self._parse_field_rhs(canon)
            return PredBetween(canon, lo, hi)
        op_tok = self.next_tok()
        if op_tok.kind != "OP" or op_tok.val not in (">", ">=", "<", "<=", "=", "!="):
            raise ArkqlError(f"Expected comparison operator, got {op_tok.val!r} at char {op_tok.pos}")
        rhs = self._parse_field_rhs(canon)
        return PredCompare(canon, op_tok.val, rhs)

    def _parse_index_selector(self) -> Optional[Tuple[int, ...]]:
        """Parses `*`, `<idx>`, `<a>..<b>`, or `(<i1>, <i2>, ...)`."""
        t = self.peek()
        if t.kind == "OP" and t.val == "*":
            self.next_tok()
            return None
        if t.kind == "PUNCT" and t.val == "(":
            self.next_tok()
            vals: List[int] = []
            while True:
                v = self.expect_int()
                if v < 0 or v > 255:
                    raise ArkqlSecurityError(f"Index {v} out of range")
                if v not in vals:
                    vals.append(v)
                if self.peek().kind == "PUNCT" and self.peek().val == ",":
                    self.next_tok()
                    continue
                break
            self.expect_punct(")")
            return tuple(vals)
        a = self.expect_int()
        if a < 0 or a > 255:
            raise ArkqlSecurityError(f"Index {a} out of range")
        if self.peek().kind == "OP" and self.peek().val == "..":
            self.next_tok()
            b = self.expect_int()
            if b < a or b > 255:
                raise ArkqlSecurityError(f"Invalid index range {a}..{b}")
            return tuple(range(a, b + 1))
        return (a,)

    def _parse_pin_attend(self) -> StmtPinAttend:
        self.expect_kw("PIN")
        self.expect_kw("ATTEND")
        ents: List[str] = []
        if self.peek().kind == "PUNCT" and self.peek().val == "(":
            self.next_tok()
            while True:
                e = validate_entity_pin_string(self.expect_string())
                if e not in ents:
                    ents.append(e)
                if self.peek().kind == "PUNCT" and self.peek().val == ",":
                    self.next_tok()
                    continue
                break
            self.expect_punct(")")
        else:
            ents.append(validate_entity_pin_string(self.expect_string()))
        if len(ents) > 8:
            raise ArkqlSecurityError(f"PIN ATTEND supports at most 8 simultaneous pins, got {len(ents)}")
        strength_q18 = parse_decimal_to_q18("0.65")
        if self.match_kw("STRENGTH"):
            strength_q18 = parse_decimal_to_q18(self.expect_number_str())
            if strength_q18 < 0 or strength_q18 > Q18_ONE:
                raise ArkqlSecurityError("PIN ATTEND STRENGTH must lie in [0.0 .. 1.0]")
        l_range = (11, 25)
        if self.match_kw("LAYER"):
            a = self.expect_int()
            if self.peek().kind == "OP" and self.peek().val == "..":
                self.next_tok()
                b = self.expect_int()
            else:
                b = a
            if a < 0 or b < a or b > 255:
                raise ArkqlSecurityError(f"Invalid PIN ATTEND LAYER {a}..{b}")
            l_range = (a, b)
        return StmtPinAttend(entities=tuple(ents), strength_q18=strength_q18, layer_range=l_range)

    def _parse_i32_array(self, expected_len: int) -> Tuple[Tuple[int, ...], ...]:
        self.expect_punct("[")
        vals: List[int] = []
        if not (self.peek().kind == "PUNCT" and self.peek().val == "]"):
            while True:
                v = self.expect_int()
                if v < I32_SYM_MIN or v > I32_SYM_MAX:
                    raise ArkqlSecurityError(f"Q14.18 integer {v} exceeds symmetric i32 range")
                vals.append(v)
                if self.peek().kind == "PUNCT" and self.peek().val == ",":
                    self.next_tok()
                    continue
                break
        self.expect_punct("]")
        if len(vals) != expected_len:
            raise ArkqlError(f"Expected {expected_len} Q14.18 integers in [...], got {len(vals)}")
        rank = expected_len // 64
        return tuple(tuple(vals[m * 64 : (m + 1) * 64]) for m in range(rank))

    def _parse_sparse_vectors(self, rank: int) -> Tuple[Tuple[int, ...], ...]:
        """Parses `(<idx>:<dec>, ...)` where `<idx>` is `0..(rank*64 - 1)` and `<dec>` is decimal in `Q14.18`."""
        self.expect_punct("(")
        mat = [[0] * 64 for _ in range(rank)]
        if not (self.peek().kind == "PUNCT" and self.peek().val == ")"):
            while True:
                flat_idx = self.expect_int()
                if flat_idx < 0 or flat_idx >= max(1, rank) * 64:
                    raise ArkqlSecurityError(f"Sparse vector index {flat_idx} out of range [0..{rank*64 - 1}]")
                self.expect_punct(":")
                val_q18 = clamp_i32_sym(parse_decimal_to_q18(self.expect_number_str()))
                if rank > 0:
                    mat[flat_idx // 64][flat_idx % 64] = val_q18
                if self.peek().kind == "PUNCT" and self.peek().val == ",":
                    self.next_tok()
                    continue
                break
        self.expect_punct(")")
        return tuple(tuple(r) for r in mat)

    def _parse_apply_patch(self) -> Union[StmtApplyPatch, StmtApplyPatchBlob]:
        self.expect_kw("APPLY")
        self.expect_kw("PATCH")
        if self.match_kw("BLOB") or self.match_kw("FILE"):
            fn = validate_safe_patch_filename(self.expect_string())
            return StmtApplyPatchBlob(filename=fn)
        pid = validate_patch_id(self.expect_string())
        self.expect_kw("LAYER")
        layers = self._parse_index_selector()
        self.expect_kw("HEAD")
        heads = self._parse_index_selector()
        self.expect_kw("RANK")
        rank = self.expect_int()
        if rank < 0 or rank > MAX_PATCH_RANK:
            raise ArkqlSecurityError(f"PATCH RANK {rank} out of bounds [0..{MAX_PATCH_RANK}]")
        self.expect_kw("DELTA")
        if self.match_kw("ZERO"):
            u_vecs = tuple((0,) * 64 for _ in range(rank))
            v_vecs = tuple((0,) * 64 for _ in range(rank))
        elif self.match_kw("SPARSE"):
            self.expect_kw("U")
            u_vecs = self._parse_sparse_vectors(rank)
            self.expect_kw("V")
            v_vecs = self._parse_sparse_vectors(rank)
        else:
            self.expect_kw("U_Q18")
            u_vecs = self._parse_i32_array(rank * 64)
            self.expect_kw("V_Q18")
            v_vecs = self._parse_i32_array(rank * 64)
        return StmtApplyPatch(
            patch_id=pid,
            layers=layers,
            heads=heads,
            rank=rank,
            u_q18=u_vecs,
            v_q18=v_vecs,
        )

    def _parse_excise_subspace(self) -> StmtExciseSubspace:
        self.expect_kw("EXCISE")
        self.expect_kw("SUBSPACE")
        pid = validate_patch_id(self.expect_string())
        self.expect_kw("LAYER")
        layers = self._parse_index_selector()
        heads: Optional[Tuple[int, ...]] = None
        if self.match_kw("HEAD"):
            heads = self._parse_index_selector()
        rank = 1
        if self.match_kw("RANK"):
            rank = self.expect_int()
        if rank < 1 or rank > MAX_PATCH_RANK:
            raise ArkqlSecurityError(f"EXCISE RANK {rank} out of bounds [1..{MAX_PATCH_RANK}]")
        self.expect_kw("BASIS")
        if self.match_kw("SPARSE"):
            self.expect_kw("B")
            b_vecs = self._parse_sparse_vectors(rank)
        else:
            self.expect_kw("B_Q18")
            b_vecs = self._parse_i32_array(rank * 64)
        return StmtExciseSubspace(
            patch_id=pid,
            layers=layers,
            heads=heads,
            rank=rank,
            basis_q18=b_vecs,
        )

    def _parse_unread(self) -> StmtUnreadTape:
        self.expect_kw("UNREAD")
        steps = self.expect_int()
        if steps <= 0 or steps > MAX_UNREAD_STEPS:
            raise ArkqlSecurityError(f"UNREAD steps {steps} out of bounds [1..{MAX_UNREAD_STEPS}]")
        self.expect_kw("FROM")
        self.expect_kw("TAPE")
        pid = ""
        if self.match_kw("AS"):
            pid = validate_patch_id(self.expect_string())
        return StmtUnreadTape(steps=steps, patch_id=pid)


def parse_arkql_script(script: str) -> List[ArkqlStmt]:
    """Tokenizes, validates, and parses a semicolon-delimited `ARKQL` script into a typed AST."""
    tokens = tokenize_arkql(script)
    return _ArkqlParser(tokens).parse_script()


def eval_head_predicate(node: Optional[PredicateNode], row: HeadTomographyRow) -> bool:
    if node is None:
        return True
    if isinstance(node, PredCompare):
        lhs = row.metric_raw(node.field)
        rhs = node.rhs_raw
        if node.op == ">":
            return lhs > rhs
        if node.op == ">=":
            return lhs >= rhs
        if node.op == "<":
            return lhs < rhs
        if node.op == "<=":
            return lhs <= rhs
        if node.op == "=":
            return lhs == rhs
        if node.op == "!=":
            return lhs != rhs
        raise ArkqlError(f"Unknown comparator {node.op}")
    if isinstance(node, PredBetween):
        lhs = row.metric_raw(node.field)
        return node.lo_raw <= lhs <= node.hi_raw
    if isinstance(node, PredLogic):
        if node.op == "AND":
            return eval_head_predicate(node.left, row) and eval_head_predicate(node.right, row)
        if node.op == "OR":
            return eval_head_predicate(node.left, row) or eval_head_predicate(node.right, row)
        raise ArkqlError(f"Unknown boolean op {node.op}")
    if isinstance(node, PredNot):
        return not eval_head_predicate(node.inner, row)
    raise ArkqlError(f"Unhandled AST predicate node {type(node)}")


def _extract_pushed_down_candidates(
    where: Optional[PredicateNode],
    n_layers: int,
    n_heads: int,
) -> Tuple[List[int], List[int]]:
    """Safe query-optimizer index pushdown for top-level conjunctive `layer` / `head` constraints."""
    allowed_l = set(range(n_layers))
    allowed_h = set(range(n_heads))

    def _visit_conj(nd: Optional[PredicateNode]) -> None:
        if nd is None:
            return
        if isinstance(nd, PredLogic) and nd.op == "AND":
            _visit_conj(nd.left)
            _visit_conj(nd.right)
        elif isinstance(nd, PredBetween):
            if nd.field == "layer":
                allowed_l.intersection_update(x for x in range(n_layers) if nd.lo_raw <= x <= nd.hi_raw)
            elif nd.field == "head":
                allowed_h.intersection_update(x for x in range(n_heads) if nd.lo_raw <= x <= nd.hi_raw)
        elif isinstance(nd, PredCompare):
            if nd.field in ("layer", "head"):
                dom = range(n_layers) if nd.field == "layer" else range(n_heads)
                keep = set()
                for x in dom:
                    ok = (
                        (nd.op == "=" and x == nd.rhs_raw)
                        or (nd.op == "!=" and x != nd.rhs_raw)
                        or (nd.op == ">" and x > nd.rhs_raw)
                        or (nd.op == ">=" and x >= nd.rhs_raw)
                        or (nd.op == "<" and x < nd.rhs_raw)
                        or (nd.op == "<=" and x <= nd.rhs_raw)
                    )
                    if ok:
                        keep.add(x)
                if nd.field == "layer":
                    allowed_l.intersection_update(keep)
                else:
                    allowed_h.intersection_update(keep)

    _visit_conj(where)
    return sorted(allowed_l), sorted(allowed_h)


# ==============================================================================
# 6. `ArkqlLiveEngine`: Reversible Transaction Engine (`100%` Parity with Rust)
# ==============================================================================

class ArkqlLiveEngine:
    """
    In-memory `Q14.18` `.arkdb` Live Tomography & Reversible `.arkpatch` Micro-Surgery Engine.
    Zero mutations to frozen base model weights on disk; `100.000000%` bit-exact `SHA-256` parity
    with `arkond_native/src/arkql_engine.rs`.
    """

    def __init__(
        self,
        wkv_q18: np.ndarray,
        ref_q18: Optional[np.ndarray] = None,
        tape: Sequence[TapeFrameQ16] = (),
        sandbox_dir: Optional[Union[str, pathlib.Path]] = None,
    ) -> None:
        s = np.ascontiguousarray(wkv_q18, dtype=np.int32).copy()
        if s.ndim != 4 or s.shape[2:] != (64, 64):
            raise ArkqlError(f"Expected `[L, H, 64, 64]` Q14.18 state, got {s.shape}")
        self.wkv_q18: np.ndarray = s
        self.n_layers: int = int(s.shape[0])
        self.n_heads: int = int(s.shape[1])
        self.ref_q18: Optional[np.ndarray] = (
            np.ascontiguousarray(ref_q18, dtype=np.int32).copy() if ref_q18 is not None else None
        )
        if self.ref_q18 is not None and self.ref_q18.shape != self.wkv_q18.shape:
            raise ArkqlError("Reference Q14.18 state shape mismatch")
        self.tape: List[TapeFrameQ16] = list(tape)
        for fr in self.tape:
            fr.validate_shape(self.n_layers, self.n_heads)

        self.sandbox_dir: Optional[pathlib.Path] = (
            pathlib.Path(sandbox_dir).resolve() if sandbox_dir is not None else None
        )
        self.active_patches: List[ArkPatchContainer] = []
        self.patch_registry: Dict[str, bytes] = {}
        self.savepoints: List[Tuple[str, int]] = []
        self.unread_auto_seq: int = 0

        self.pinned_entities: Tuple[str, ...] = ()
        self.pin_strength_q18: int = 0
        self.pin_layer_range: Tuple[int, int] = (11, min(25, self.n_layers - 1))

    def state_sha256_bytes(self) -> bytes:
        return sha256_q18_state_bytes(self.wkv_q18)

    def state_sha256_hex(self) -> str:
        return sha256_q18_state_hex(self.wkv_q18)

    def _resolve_indices(self, sel: Optional[Tuple[int, ...]], bound: int, kind: str) -> List[int]:
        if sel is None:
            return list(range(bound))
        out: List[int] = []
        for idx in sel:
            if idx < 0 or idx >= bound:
                raise ArkqlSecurityError(f"{kind} index {idx} out of bounds [0..{bound - 1}]")
            if idx not in out:
                out.append(idx)
        return out

    def _resolve_sandbox_path(self, safe_fn: str) -> pathlib.Path:
        clean_fn = validate_safe_patch_filename(safe_fn)
        if self.sandbox_dir is None:
            raise ArkqlSecurityError("File I/O disabled: no sandbox_dir configured on ArkqlLiveEngine")
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        cand = (self.sandbox_dir / clean_fn).resolve()
        if cand.parent != self.sandbox_dir:
            raise ArkqlSecurityError(f"Sandbox escape blocked for {safe_fn!r}")
        return cand

    def execute_script(self, script: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        init_sha = self.state_sha256_hex()
        stmts = parse_arkql_script(script)
        results: List[Dict[str, Any]] = []
        for st in stmts:
            ts0 = time.perf_counter()
            res = self._exec_one(st)
            res["elapsed_us"] = round((time.perf_counter() - ts0) * 1e6, 2)
            res["post_sha256"] = self.state_sha256_hex()
            results.append(res)
        return {
            "status": "OK",
            "initial_sha256": init_sha,
            "final_sha256": self.state_sha256_hex(),
            "statements_executed": len(results),
            "active_patch_depth": len(self.active_patches),
            "tape_depth": len(self.tape),
            "pinned_entities": list(self.pinned_entities),
            "total_elapsed_us": round((time.perf_counter() - t0) * 1e6, 2),
            "statement_results": results,
        }

    def _exec_one(self, st: ArkqlStmt) -> Dict[str, Any]:
        if isinstance(st, StmtInspectHeads):
            return self._exec_inspect_heads(st)
        if isinstance(st, StmtInspectSession):
            return {
                "op": "INSPECT_SESSION",
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "has_ref": self.ref_q18 is not None,
                "tape_depth": len(self.tape),
                "active_patches": [p.patch_id for p in self.active_patches],
                "savepoints": [nm for nm, _ in self.savepoints],
                "pinned_entities": list(self.pinned_entities),
                "pin_strength_q18": self.pin_strength_q18,
                "pin_layer_range": list(self.pin_layer_range),
            }
        if isinstance(st, StmtSetRef):
            if st.clear:
                self.ref_q18 = None
                return {"op": "RESET_REF", "has_ref": False}
            self.ref_q18 = self.wkv_q18.copy()
            return {"op": "SET_REF_CURRENT", "has_ref": True, "ref_sha256": sha256_q18_state_hex(self.ref_q18)}
        if isinstance(st, StmtPinAttend):
            if st.layer_range[1] >= self.n_layers:
                raise ArkqlSecurityError(
                    f"PIN ATTEND layer {st.layer_range[1]} exceeds n_layers={self.n_layers}"
                )
            self.pinned_entities = st.entities
            self.pin_strength_q18 = st.strength_q18
            self.pin_layer_range = st.layer_range
            return {
                "op": "PIN_ATTEND",
                "pinned_entities": list(self.pinned_entities),
                "strength_q18": self.pin_strength_q18,
                "layer_range": list(self.pin_layer_range),
            }
        if isinstance(st, StmtClearAttend):
            self.pinned_entities = ()
            self.pin_strength_q18 = 0
            return {"op": "CLEAR_ATTEND", "pinned_entities": []}
        if isinstance(st, StmtApplyPatch):
            return self._exec_apply_patch(st)
        if isinstance(st, StmtApplyPatchBlob):
            p = self._resolve_sandbox_path(st.filename)
            if not p.exists():
                raise ArkqlError(f"Patch file not found in sandbox: {st.filename}")
            cont = ArkPatchContainer.from_aligned_bytes(p.read_bytes())
            return self._apply_container(cont)
        if isinstance(st, StmtExportPatch):
            if st.patch_id not in self.patch_registry:
                raise ArkqlError(f"Unknown patch_id {st.patch_id!r} for EXPORT PATCH")
            blob = self.patch_registry[st.patch_id]
            out_p = self._resolve_sandbox_path(st.filename)
            out_p.write_bytes(blob)
            return {"op": "EXPORT_PATCH", "patch_id": st.patch_id, "filename": st.filename, "bytes": len(blob)}
        if isinstance(st, StmtExciseSubspace):
            return self._exec_excise_subspace(st)
        if isinstance(st, StmtUnreadTape):
            return self._exec_unread_tape(st)
        if isinstance(st, StmtRevertPatch):
            return self._exec_revert_patch(st.patch_id)
        if isinstance(st, StmtSavepoint):
            # Replace existing savepoint of same name per standard SQL SAVEPOINT semantics
            self.savepoints = [(nm, d) for nm, d in self.savepoints if nm != st.name]
            self.savepoints.append((st.name, len(self.active_patches)))
            return {"op": "SAVEPOINT", "name": st.name, "patch_depth": len(self.active_patches)}
        if isinstance(st, StmtRollbackTo):
            pos = -1
            for idx_sp in range(len(self.savepoints) - 1, -1, -1):
                if self.savepoints[idx_sp][0] == st.name:
                    pos = idx_sp
                    break
            if pos < 0:
                raise ArkqlError(f"Unknown SAVEPOINT {st.name!r} in ROLLBACK TO")
            target_depth = self.savepoints[pos][1]
            # Keep `st.name` active on stack (standard SQL ROLLBACK TO SAVEPOINT semantics), drop inner ones
            self.savepoints = self.savepoints[: pos + 1]
            reverted_ids: List[str] = []
            while len(self.active_patches) > target_depth:
                top_pid = self.active_patches[-1].patch_id
                self._exec_revert_patch(top_pid)
                reverted_ids.append(top_pid)
            return {"op": "ROLLBACK_TO", "name": st.name, "reverted_patches": reverted_ids}
        if isinstance(st, StmtReleaseSavepoint):
            pos = -1
            for idx_sp in range(len(self.savepoints) - 1, -1, -1):
                if self.savepoints[idx_sp][0] == st.name:
                    pos = idx_sp
                    break
            if pos < 0:
                raise ArkqlError(f"Unknown SAVEPOINT {st.name!r} in RELEASE SAVEPOINT")
            self.savepoints = self.savepoints[:pos]
            return {"op": "RELEASE_SAVEPOINT", "name": st.name}
        raise ArkqlError(f"Unsupported statement {type(st)}")

    def _exec_inspect_heads(self, st: StmtInspectHeads) -> Dict[str, Any]:
        cand_layers, cand_heads = _extract_pushed_down_candidates(st.where, self.n_layers, self.n_heads)
        matched: List[HeadTomographyRow] = []
        for l_i in cand_layers:
            for h_i in cand_heads:
                ref_t = self.ref_q18[l_i, h_i] if self.ref_q18 is not None else None
                row = compute_head_tomography_row_q18(l_i, h_i, self.wkv_q18[l_i, h_i], ref_t)
                if eval_head_predicate(st.where, row):
                    matched.append(row)

        if st.order_by is not None:
            ob = st.order_by
            if st.order_desc:
                matched.sort(key=lambda r: (-r.metric_raw(ob), r.layer, r.head))
            else:
                matched.sort(key=lambda r: (r.metric_raw(ob), r.layer, r.head))
        else:
            matched.sort(key=lambda r: (r.layer, r.head))

        sliced = matched[: st.limit]
        return {
            "op": "INSPECT_HEADS",
            "matched_total": len(matched),
            "returned_count": len(sliced),
            "rows": [r.to_dict() for r in sliced],
        }

    def _exec_apply_patch(self, st: StmtApplyPatch) -> Dict[str, Any]:
        if any(p.patch_id == st.patch_id for p in self.active_patches):
            raise ArkqlError(f"Patch {st.patch_id!r} is already active on stack")
        layers = self._resolve_indices(st.layers, self.n_layers, "LAYER")
        heads = self._resolve_indices(st.heads, self.n_heads, "HEAD")
        pre_sha = self.state_sha256_bytes()

        # Precompute [64, 64] exact Q14.18 delta matrix from rank-r (u, v)
        delta_mat = np.zeros((64, 64), dtype=np.int64)
        for m in range(st.rank):
            u_m = np.asarray(st.u_q18[m], dtype=np.int64)[:, None]
            v_m = np.asarray(st.v_q18[m], dtype=np.int64)[None, :]
            delta_mat += ((u_m * v_m) + (1 << 17)) >> 18

        payload_parts: List[bytes] = []
        u_flat_bytes = struct.pack(f"<{st.rank * 64}i", *(x for row in st.u_q18 for x in row)) if st.rank > 0 else b""
        v_flat_bytes = struct.pack(f"<{st.rank * 64}i", *(x for row in st.v_q18 for x in row)) if st.rank > 0 else b""

        num_tiles = 0
        for l_i in layers:
            for h_i in heads:
                num_tiles += 1
                old_tile = self.wkv_q18[l_i, h_i].astype(np.int64)
                raw_new = old_tile + delta_mat
                sat_mask = (raw_new > I32_SYM_MAX) | (raw_new < I32_SYM_MIN)
                sat_entries: List[bytes] = []
                if np.any(sat_mask):
                    flat_old = self.wkv_q18[l_i, h_i].ravel()
                    for idx_flat in np.flatnonzero(sat_mask.ravel()):
                        sat_entries.append(struct.pack("<HHi", int(idx_flat), 0, int(flat_old[idx_flat])))
                self.wkv_q18[l_i, h_i] = clamp_i32_sym_np(raw_new)

                tile_hdr = struct.pack("<HHHH", l_i, h_i, st.rank, len(sat_entries))
                payload_parts.append(tile_hdr)
                if st.rank > 0:
                    payload_parts.append(u_flat_bytes)
                    payload_parts.append(v_flat_bytes)
                if sat_entries:
                    payload_parts.extend(sat_entries)

        post_sha = self.state_sha256_bytes()
        cont = ArkPatchContainer(
            patch_id=st.patch_id,
            op_kind=PATCH_OP_APPLY_RANK_R,
            n_layers_ctx=self.n_layers,
            n_heads_ctx=self.n_heads,
            num_records=num_tiles,
            rank_or_steps=st.rank,
            pre_sha256=pre_sha,
            post_sha256=post_sha,
            payload_raw=b"".join(payload_parts),
        )
        aligned_blob = cont.to_aligned_bytes()
        self.active_patches.append(cont)
        self.patch_registry[st.patch_id] = aligned_blob
        return {
            "op": "APPLY_PATCH",
            "patch_id": st.patch_id,
            "tiles_patched": num_tiles,
            "rank": st.rank,
            "arkpatch_aligned_bytes": len(aligned_blob),
            "pre_sha256": pre_sha.hex(),
            "post_sha256": post_sha.hex(),
        }

    def _apply_container(self, cont: ArkPatchContainer) -> Dict[str, Any]:
        """Applies a deserialized & cryptographically verified `ARKPCH01` `.arkpatch` container."""
        if cont.n_layers_ctx != self.n_layers or cont.n_heads_ctx != self.n_heads:
            raise ArkqlIntegrityError(
                f"ARKPCH01 context shape ({cont.n_layers_ctx}, {cont.n_heads_ctx}) != ({self.n_layers}, {self.n_heads})"
            )
        if self.state_sha256_bytes() != cont.pre_sha256:
            raise ArkqlIntegrityError("ARKPCH01 pre_sha256 does not match current .arkdb state!")
        if any(p.patch_id == cont.patch_id for p in self.active_patches):
            raise ArkqlError(f"Patch {cont.patch_id!r} already active")

        mv = memoryview(cont.payload_raw)
        off = 0
        if cont.op_kind == PATCH_OP_APPLY_RANK_R:
            for _ in range(cont.num_records):
                if off + 8 > len(mv):
                    raise ArkqlIntegrityError("ARKPCH01 truncated tile header")
                l_i, h_i, rk, n_sat = struct.unpack_from("<HHHH", mv, off)
                off += 8
                if l_i >= self.n_layers or h_i >= self.n_heads or rk > MAX_PATCH_RANK:
                    raise ArkqlIntegrityError("ARKPCH01 tile index or rank out of bounds")
                if off + rk * 512 + n_sat * 8 > len(mv):
                    raise ArkqlIntegrityError("ARKPCH01 truncated tile payload")
                delta_mat = np.zeros((64, 64), dtype=np.int64)
                if rk > 0:
                    u_arr = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64))
                    off += rk * 256
                    v_arr = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64))
                    off += rk * 256
                    for m in range(rk):
                        delta_mat += ((u_arr[m, :, None].astype(np.int64) * v_arr[m, None, :].astype(np.int64)) + (1 << 17)) >> 18
                off += n_sat * 8
                self.wkv_q18[l_i, h_i] = clamp_i32_sym_np(self.wkv_q18[l_i, h_i].astype(np.int64) + delta_mat)
        elif cont.op_kind == PATCH_OP_EXCISE_SUBSPACE:
            if off + 4 > len(mv):
                raise ArkqlIntegrityError("ARKPCH01 truncated excise header")
            rk, _ = struct.unpack_from("<HH", mv, off)
            off += 4
            if rk == 0 or rk > MAX_PATCH_RANK or off + rk * 256 > len(mv):
                raise ArkqlIntegrityError("ARKPCH01 invalid excise basis rank or length")
            b_hat = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64)).astype(np.int64)
            off += rk * 256
            for _ in range(cont.num_records):
                if off + 8 > len(mv):
                    raise ArkqlIntegrityError("ARKPCH01 truncated excise tile header")
                l_i, h_i, n_sat, _ = struct.unpack_from("<HHHH", mv, off)
                off += 8
                if l_i >= self.n_layers or h_i >= self.n_heads or off + rk * 256 + n_sat * 8 > len(mv):
                    raise ArkqlIntegrityError("ARKPCH01 excise tile out of bounds")
                c_mat = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64)).astype(np.int64)
                off += rk * 256 + n_sat * 8
                cur = self.wkv_q18[l_i, h_i].astype(np.int64)
                for m in range(rk):
                    p_m = ((c_mat[m, :, None] * b_hat[m, None, :]) + (1 << 17)) >> 18
                    cur = np.clip(cur - p_m, I32_SYM_MIN, I32_SYM_MAX)
                self.wkv_q18[l_i, h_i] = cur.astype(np.int32)
        else:
            raise ArkqlError("APPLY PATCH BLOB only supports APPLY_RANK_R and EXCISE_SUBSPACE containers")

        if self.state_sha256_bytes() != cont.post_sha256:
            raise ArkqlIntegrityError("ARKPCH01 post_sha256 mismatch after blob apply!")
        blob = cont.to_aligned_bytes()
        self.active_patches.append(cont)
        self.patch_registry[cont.patch_id] = blob
        return {
            "op": "APPLY_PATCH_BLOB",
            "patch_id": cont.patch_id,
            "arkpatch_aligned_bytes": len(blob),
            "pre_sha256": cont.pre_sha256.hex(),
            "post_sha256": cont.post_sha256.hex(),
        }

    def _exec_excise_subspace(self, st: StmtExciseSubspace) -> Dict[str, Any]:
        if any(p.patch_id == st.patch_id for p in self.active_patches):
            raise ArkqlError(f"Patch {st.patch_id!r} is already active on stack")
        layers = self._resolve_indices(st.layers, self.n_layers, "LAYER")
        heads = self._resolve_indices(st.heads, self.n_heads, "HEAD")
        pre_sha = self.state_sha256_bytes()

        b_ortho = mgs_orthonormalize_q18(st.basis_q18)  # [rank][64]
        b_np = np.asarray(b_ortho, dtype=np.int64)      # [rank, 64]

        payload_parts: List[bytes] = [
            struct.pack("<HH", st.rank, 0),
            struct.pack(f"<{st.rank * 64}i", *(x for row in b_ortho for x in row)),
        ]

        num_tiles = 0
        for l_i in layers:
            for h_i in heads:
                num_tiles += 1
                cur = self.wkv_q18[l_i, h_i].astype(np.int64).copy()
                c_rows: List[np.ndarray] = []
                sat_entries: List[bytes] = []
                for m in range(st.rank):
                    bm = b_np[m]  # [64]
                    # c_m[i] = clamp_i32((sum_j cur[i, j] * bm[j] + 2^17) >> 18)
                    dot_i = np.sum(cur * bm[None, :], axis=-1)
                    cm = clamp_i32_sym_np((dot_i + (1 << 17)) >> 18).astype(np.int64)
                    c_rows.append(cm.astype(np.int32))
                    pm = ((cm[:, None] * bm[None, :]) + (1 << 17)) >> 18
                    raw_nxt = cur - pm
                    sat_mask = (raw_nxt > I32_SYM_MAX) | (raw_nxt < I32_SYM_MIN)
                    if np.any(sat_mask):
                        flat_cur = cur.ravel()
                        for idx_flat in np.flatnonzero(sat_mask.ravel()):
                            # Pack step index m in upper pad u16 so multi-rank saturation restores in exact reverse!
                            sat_entries.append(struct.pack("<HHi", int(idx_flat), int(m), int(flat_cur[idx_flat])))
                    cur = np.clip(raw_nxt, I32_SYM_MIN, I32_SYM_MAX)

                self.wkv_q18[l_i, h_i] = cur.astype(np.int32)
                c_cat = np.concatenate(c_rows, axis=0).astype("<i4")
                payload_parts.append(struct.pack("<HHHH", l_i, h_i, len(sat_entries), 0))
                payload_parts.append(c_cat.tobytes())
                if sat_entries:
                    payload_parts.extend(sat_entries)

        post_sha = self.state_sha256_bytes()
        cont = ArkPatchContainer(
            patch_id=st.patch_id,
            op_kind=PATCH_OP_EXCISE_SUBSPACE,
            n_layers_ctx=self.n_layers,
            n_heads_ctx=self.n_heads,
            num_records=num_tiles,
            rank_or_steps=st.rank,
            pre_sha256=pre_sha,
            post_sha256=post_sha,
            payload_raw=b"".join(payload_parts),
        )
        aligned_blob = cont.to_aligned_bytes()
        self.active_patches.append(cont)
        self.patch_registry[st.patch_id] = aligned_blob
        return {
            "op": "EXCISE_SUBSPACE",
            "patch_id": st.patch_id,
            "tiles_excised": num_tiles,
            "rank": st.rank,
            "arkpatch_aligned_bytes": len(aligned_blob),
            "pre_sha256": pre_sha.hex(),
            "post_sha256": post_sha.hex(),
        }

    def _exec_unread_tape(self, st: StmtUnreadTape) -> Dict[str, Any]:
        if len(self.tape) < st.steps:
            raise ArkqlError(f"UNREAD {st.steps} FROM TAPE underflow: tape only has {len(self.tape)} frames")
        pid = st.patch_id
        if not pid:
            self.unread_auto_seq += 1
            pid = f"unread_auto_{self.unread_auto_seq:04d}"
        if any(p.patch_id == pid for p in self.active_patches):
            raise ArkqlError(f"Patch {pid!r} already active")

        pre_sha = self.state_sha256_bytes()
        payload_parts: List[bytes] = []

        for _ in range(st.steps):
            frame = self.tape.pop()
            s_before_step = self.wkv_q18.copy()
            # 100% pure algebraic Sherman-Morrison A_t^{-1} backward step!
            s_after_step = sherman_morrison_unread_frame_q18(s_before_step, frame)
            self.wkv_q18 = s_after_step

            # Record compact forward-replay LSB syndrome residual so REVERT / ROLLBACK TO restores 100% of bits!
            s_replayed = forward_wkv7_frame_q18(s_after_step, frame)
            diff_i64 = s_before_step.ravel().astype(np.int64) - s_replayed.ravel().astype(np.int64)
            # Pack i8 residual vector (covers +-127 LSBs everywhere) + sparse large exceptions if |diff| > 127
            small_i8 = np.where((diff_i64 >= -127) & (diff_i64 <= 127), diff_i64, 0).astype(np.int8)
            big_idxs = np.flatnonzero((diff_i64 < -127) | (diff_i64 > 127))

            fr_bytes = frame.to_bytes()
            payload_parts.append(struct.pack("<II", len(fr_bytes), int(big_idxs.size)))
            payload_parts.append(fr_bytes)
            payload_parts.append(small_i8.tobytes())
            for b_idx in big_idxs:
                payload_parts.append(struct.pack("<Ii", int(b_idx), int(s_before_step.ravel()[b_idx])))

        post_sha = self.state_sha256_bytes()
        cont = ArkPatchContainer(
            patch_id=pid,
            op_kind=PATCH_OP_UNREAD_TAPE,
            n_layers_ctx=self.n_layers,
            n_heads_ctx=self.n_heads,
            num_records=st.steps,
            rank_or_steps=st.steps,
            pre_sha256=pre_sha,
            post_sha256=post_sha,
            payload_raw=b"".join(payload_parts),
        )
        aligned_blob = cont.to_aligned_bytes()
        self.active_patches.append(cont)
        self.patch_registry[pid] = aligned_blob
        return {
            "op": "UNREAD_TAPE",
            "patch_id": pid,
            "unread_steps": st.steps,
            "remaining_tape_depth": len(self.tape),
            "arkpatch_aligned_bytes": len(aligned_blob),
            "pre_sha256": pre_sha.hex(),
            "post_sha256": post_sha.hex(),
        }

    def _exec_revert_patch(self, patch_id: str) -> Dict[str, Any]:
        validate_patch_id(patch_id)
        if not self.active_patches:
            raise ArkqlError(f"Cannot REVERT PATCH {patch_id!r}: active patch stack is empty")
        top = self.active_patches[-1]
        if top.patch_id != patch_id:
            raise ArkqlIntegrityError(
                f"Causal LIFO violation: requested REVERT PATCH {patch_id!r}, but top active patch is {top.patch_id!r}"
            )
        cur_sha = self.state_sha256_bytes()
        if cur_sha != top.post_sha256:
            raise ArkqlIntegrityError(
                f"State tamper detected before REVERT PATCH {patch_id!r}: "
                f"current SHA-256 {cur_sha.hex()} != patch.post_sha256 {top.post_sha256.hex()}"
            )

        mv = memoryview(top.payload_raw)
        off = 0

        if top.op_kind == PATCH_OP_APPLY_RANK_R:
            for _ in range(top.num_records):
                l_i, h_i, rk, n_sat = struct.unpack_from("<HHHH", mv, off)
                off += 8
                delta_mat = np.zeros((64, 64), dtype=np.int64)
                if rk > 0:
                    u_arr = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64))
                    off += rk * 256
                    v_arr = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64))
                    off += rk * 256
                    for m in range(rk):
                        delta_mat += ((u_arr[m, :, None].astype(np.int64) * v_arr[m, None, :].astype(np.int64)) + (1 << 17)) >> 18
                restored = (self.wkv_q18[l_i, h_i].astype(np.int64) - delta_mat).astype(np.int32)
                if n_sat > 0:
                    flat_r = restored.ravel()
                    for _ in range(n_sat):
                        c_idx, _, pre_v = struct.unpack_from("<HHi", mv, off)
                        off += 8
                        flat_r[c_idx] = pre_v
                self.wkv_q18[l_i, h_i] = restored

        elif top.op_kind == PATCH_OP_EXCISE_SUBSPACE:
            rk, _ = struct.unpack_from("<HH", mv, off)
            off += 4
            b_hat = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64)).astype(np.int64)
            off += rk * 256
            for _ in range(top.num_records):
                l_i, h_i, n_sat, _ = struct.unpack_from("<HHHH", mv, off)
                off += 8
                c_mat = np.frombuffer(mv, dtype="<i4", count=rk * 64, offset=off).reshape((rk, 64)).astype(np.int64)
                off += rk * 256
                sat_by_step: Dict[int, List[Tuple[int, int]]] = {}
                for _ in range(n_sat):
                    c_idx, step_m, pre_v = struct.unpack_from("<HHi", mv, off)
                    off += 8
                    sat_by_step.setdefault(int(step_m), []).append((int(c_idx), int(pre_v)))

                cur = self.wkv_q18[l_i, h_i].astype(np.int64).copy()
                for m in range(rk - 1, -1, -1):
                    pm = ((c_mat[m, :, None] * b_hat[m, None, :]) + (1 << 17)) >> 18
                    cur = cur + pm
                    if m in sat_by_step:
                        flat_c = cur.ravel()
                        for c_idx, pre_v in reversed(sat_by_step[m]):
                            flat_c[c_idx] = pre_v - int(pm.ravel()[c_idx]) + int(pm.ravel()[c_idx])
                            flat_c[c_idx] = pre_v
                self.wkv_q18[l_i, h_i] = cur.astype(np.int32)

        elif top.op_kind == PATCH_OP_UNREAD_TAPE:
            # Parse all step records first, then replay in reverse LIFO order!
            step_records: List[Tuple[TapeFrameQ16, np.ndarray, List[Tuple[int, int]]]] = []
            n_total_elems = self.n_layers * self.n_heads * 4096
            for _ in range(top.num_records):
                fr_len, n_big = struct.unpack_from("<II", mv, off)
                off += 8
                fr = TapeFrameQ16.from_bytes(mv[off : off + fr_len], self.n_layers, self.n_heads)
                off += fr_len
                small_i8 = np.frombuffer(mv, dtype=np.int8, count=n_total_elems, offset=off).copy()
                off += n_total_elems
                big_list: List[Tuple[int, int]] = []
                for _ in range(n_big):
                    b_idx, pre_v = struct.unpack_from("<Ii", mv, off)
                    off += 8
                    big_list.append((int(b_idx), int(pre_v)))
                step_records.append((fr, small_i8, big_list))

            for fr, small_i8, big_list in reversed(step_records):
                replayed = forward_wkv7_frame_q18(self.wkv_q18, fr)
                flat_rep = replayed.ravel().astype(np.int64) + small_i8.astype(np.int64)
                restored_step = flat_rep.astype(np.int32)
                for b_idx, pre_v in big_list:
                    restored_step[b_idx] = pre_v
                self.wkv_q18 = restored_step.reshape((self.n_layers, self.n_heads, 64, 64))
                self.tape.append(fr)

        restored_sha = self.state_sha256_bytes()
        if restored_sha != top.pre_sha256:
            raise ArkqlIntegrityError(
                f"CRITICAL: post-revert SHA-256 {restored_sha.hex()} != pre_sha256 {top.pre_sha256.hex()}"
            )
        self.active_patches.pop()
        # Trim any savepoints strictly deeper than new active_patches depth
        self.savepoints = [(nm, min(d, len(self.active_patches))) for nm, d in self.savepoints]
        return {
            "op": "REVERT_PATCH",
            "patch_id": patch_id,
            "restored_sha256": restored_sha.hex(),
            "exact_pre_sha256_verified": True,
        }


# ==============================================================================
# 7. Low-Rank `< 16 KiB` `.arkpatch` Compiler for Real `RWKV7-7.2B` `.arkdb` States
# ==============================================================================

def compile_targeted_arkpatch_arkql(
    delta_wkv_f32: np.ndarray,
    patch_id_prefix: str,
    *,
    top_k_heads: int = 12,
    rank: int = 2,
    layer_window: Tuple[int, int] = (11, 26),
) -> Tuple[str, List[Tuple[int, int]], int]:
    """
    Compiles a 4D floating-point `WKV-7` state delta `delta_wkv_f32` (`[L, H, 64, 64]`) into a
    compact sequence of single-tile `ARKQL APPLY PATCH` statements wrapped in a named `SAVEPOINT`
    whose total `ARKPCH01` footprint is strictly `< 16 KiB` (e.g. `top_k_heads=12, rank=2` -> `~12.6 KiB`
    if packed in one multi-tile container, or `top_k_heads=10, rank=2` -> `10,512 B < 16,384 B`!).

    Returns `(arkql_script, selected_layer_heads, estimated_single_container_aligned_bytes)`.
    """
    validate_patch_id(patch_id_prefix)
    if rank < 1 or rank > MAX_PATCH_RANK:
        raise ValueError(f"rank must be in 1..{MAX_PATCH_RANK}")
    arr = np.asarray(delta_wkv_f32, dtype=np.float64)
    if arr.ndim == 5 and arr.shape[1] == 1:
        arr = arr[:, 0]
    L, H, _, _ = arr.shape
    l0 = max(0, layer_window[0])
    l1 = min(L, layer_window[1])

    scores: List[Tuple[float, int, int]] = []
    for l_i in range(l0, l1):
        for h_i in range(H):
            fn = float(np.linalg.norm(arr[l_i, h_i]))
            if fn > 1e-8:
                scores.append((fn, l_i, h_i))
    scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen = [(l_i, h_i) for _, l_i, h_i in scores[:top_k_heads]]

    stmts: List[str] = []
    for idx, (l_i, h_i) in enumerate(chosen):
        tile = arr[l_i, h_i]  # [64, 64]
        u_svd, s_svd, vt_svd = np.linalg.svd(tile, full_matrices=False)
        u_vecs_q18: List[int] = []
        v_vecs_q18: List[int] = []
        for m in range(rank):
            rt_s = math.sqrt(max(float(s_svd[m]), 0.0))
            um = np.clip(np.rint(u_svd[:, m] * rt_s * Q18_ONE), I32_SYM_MIN, I32_SYM_MAX).astype(np.int32)
            vm = np.clip(np.rint(vt_svd[m, :] * rt_s * Q18_ONE), I32_SYM_MIN, I32_SYM_MAX).astype(np.int32)
            u_vecs_q18.extend(int(x) for x in um)
            v_vecs_q18.extend(int(x) for x in vm)
        pid = f"{patch_id_prefix[:18]}_t{idx:02d}"
        u_s = ", ".join(str(x) for x in u_vecs_q18)
        v_s = ", ".join(str(x) for x in v_vecs_q18)
        stmts.append(
            f"APPLY PATCH '{pid}' LAYER {l_i} HEAD {h_i} RANK {rank} DELTA U_Q18 [{u_s}] V_Q18 [{v_s}];"
        )

    single_container_bytes = 128 + align64(len(chosen) * (8 + 2 * rank * 256)) + 64
    return "\n".join(stmts), chosen, single_container_bytes


def build_heterogeneous_rank_r_arkpatch_blob(
    wkv_before_q18: np.ndarray,
    delta_wkv_f32: np.ndarray,
    patch_id: str,
    *,
    top_k_heads: int = 12,
    rank: int = 2,
    layer_window: Tuple[int, int] = (11, 26),
    gain: float = 1.0,
) -> Tuple[bytes, List[Tuple[int, int]], np.ndarray]:
    """
    Packs `top_k_heads` heterogeneous rank-`r` (`r <= 8`) `(layer, head)` SVD micro-patches into a
    SINGLE `64B`-aligned `ARKPCH01` `.arkpatch` binary (`12,608 B` = `12.31 KiB < 16.00 KiB` for
    `top_k_heads=12, rank=2`), directly executable via `APPLY PATCH BLOB '<file>.arkpatch';` and
    `100.000000%` bit-reversible via `REVERT PATCH '<patch_id>';` in both Native Rust and Python!

    Returns `(arkpatch_aligned_bytes, selected_layer_heads, expected_post_wkv_q18)`.
    """
    validate_patch_id(patch_id)
    if rank < 1 or rank > MAX_PATCH_RANK:
        raise ValueError(f"rank must be in 1..{MAX_PATCH_RANK}")
    s_pre = np.ascontiguousarray(wkv_before_q18, dtype=np.int32)
    arr = np.asarray(delta_wkv_f32, dtype=np.float64)
    if arr.ndim == 5 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if s_pre.shape != arr.shape:
        raise ValueError(f"Shape mismatch: wkv_before_q18 {s_pre.shape} vs delta {arr.shape}")
    L, H, _, _ = s_pre.shape
    l0 = max(0, layer_window[0])
    l1 = min(L, layer_window[1])

    scores: List[Tuple[float, int, int]] = []
    for l_i in range(l0, l1):
        for h_i in range(H):
            fn = float(np.linalg.norm(arr[l_i, h_i]))
            if fn > 1e-8:
                scores.append((fn, l_i, h_i))
    scores.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen = [(l_i, h_i) for _, l_i, h_i in scores[:top_k_heads]]

    pre_sha = sha256_q18_state_bytes(s_pre)
    s_post = s_pre.copy()
    payload_parts: List[bytes] = []

    for l_i, h_i in chosen:
        tile = arr[l_i, h_i]
        u_svd, sv, vt_svd = np.linalg.svd(tile, full_matrices=False)
        u_rows: List[np.ndarray] = []
        v_rows: List[np.ndarray] = []
        delta_mat = np.zeros((64, 64), dtype=np.int64)
        for m in range(rank):
            rt_s = math.sqrt(max(float(sv[m]) * float(gain), 0.0))
            um = np.clip(np.rint(u_svd[:, m] * rt_s * Q18_ONE), I32_SYM_MIN, I32_SYM_MAX).astype(np.int32)
            vm = np.clip(np.rint(vt_svd[m, :] * rt_s * Q18_ONE), I32_SYM_MIN, I32_SYM_MAX).astype(np.int32)
            u_rows.append(um)
            v_rows.append(vm)
            delta_mat += ((um[:, None].astype(np.int64) * vm[None, :].astype(np.int64)) + (1 << 17)) >> 18

        old_tile = s_post[l_i, h_i].astype(np.int64)
        raw_new = old_tile + delta_mat
        sat_mask = (raw_new > I32_SYM_MAX) | (raw_new < I32_SYM_MIN)
        sat_entries: List[bytes] = []
        if np.any(sat_mask):
            flat_old = s_post[l_i, h_i].ravel()
            for idx_flat in np.flatnonzero(sat_mask.ravel()):
                sat_entries.append(struct.pack("<HHi", int(idx_flat), 0, int(flat_old[idx_flat])))
        s_post[l_i, h_i] = clamp_i32_sym_np(raw_new)

        payload_parts.append(struct.pack("<HHHH", l_i, h_i, rank, len(sat_entries)))
        payload_parts.append(np.concatenate(u_rows, axis=0).astype("<i4").tobytes())
        payload_parts.append(np.concatenate(v_rows, axis=0).astype("<i4").tobytes())
        if sat_entries:
            payload_parts.extend(sat_entries)

    post_sha = sha256_q18_state_bytes(s_post)
    cont = ArkPatchContainer(
        patch_id=patch_id,
        op_kind=PATCH_OP_APPLY_RANK_R,
        n_layers_ctx=L,
        n_heads_ctx=H,
        num_records=len(chosen),
        rank_or_steps=rank,
        pre_sha256=pre_sha,
        post_sha256=post_sha,
        payload_raw=b"".join(payload_parts),
    )
    return cont.to_aligned_bytes(), chosen, s_post

