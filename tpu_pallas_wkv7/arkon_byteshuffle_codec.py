#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
ARKBSH01 — Chunked Lossless Byte-Plane Shuffle Codec for Arkon
(`tpu_pallas_wkv7/arkon_byteshuffle_codec.py`).

A pragmatic, HTTP-`Range:`-friendly binary alternative to packing weights into PNG:
  - Fixed 64-byte little-endian header + `24 B * num_chunks` directory table.
  - Per-chunk reversible transforms:
      * `byte_shuffle` (`elem_size` in `{2, 4, 8}`): groups MSB/LSB byte planes
        (`Q14.18`/`int32`, `FP32`, `BF16`, `FP16`, `int64`) before entropy coding.
      * `bf16_exp_split` (`elem_size == 2`): exact bijective `zipNN`-style split
        into `[exp_plane (bits 14..7), sign_mant_plane (bit 15 | bits 6..0)]`.
  - Two codecs:
      * `gzip` (`RFC-1952`, `mtime=0` deterministic): natively decoded in browsers
        with `new DecompressionStream('gzip')` (0 JS decoder dependency!).
      * `zstd` (optional `zstandard` package): high-speed GB/s archive/cloud storage.
  - Strict per-chunk raw fallback: if a chunk does not shrink (e.g. high-entropy
    `Q4_K_M` / `Q8_0` blocks), it is stored raw with `chunk_codec=0, chunk_flags=0`
    so incompressible data never bloats beyond the directory overhead.
  - Exact integrity: per-chunk `CRC32` of raw unshuffled bytes + whole-file `SHA-256`.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import pathlib
import struct
import zlib
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

try:
    import zstandard as _zstd  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _zstd = None

MAGIC = b"ARKBSH01"
FORMAT_VERSION = 1

CODEC_RAW = 0
CODEC_GZIP = 1
CODEC_ZSTD = 2

CODEC_NAMES = {CODEC_RAW: "raw", CODEC_GZIP: "gzip", CODEC_ZSTD: "zstd"}

FLAG_NONE = 0
FLAG_BYTE_SHUFFLE = 1
FLAG_BF16_EXP_SPLIT = 2

HEADER_STRUCT = struct.Struct("<8sHBBB3sIQI32s")
HEADER_BYTES = HEADER_STRUCT.size  # 64
INDEX_ENTRY_STRUCT = struct.Struct("<QIIIBBH")
INDEX_ENTRY_BYTES = INDEX_ENTRY_STRUCT.size  # 24

DEFAULT_CHUNK_BYTES = 1024 * 1024  # 1 MiB
VALID_ELEM_SIZES = (1, 2, 4, 8)
MAX_ALLOWED_CHUNK_BYTES = 256 * 1024 * 1024  # 256 MiB safety bound


@dataclasses.dataclass(frozen=True)
class ArkbshHeader:
    version: int
    codec: int
    flags: int
    elem_size: int
    chunk_bytes: int
    total_raw_bytes: int
    num_chunks: int
    raw_sha256: bytes

    @property
    def index_bytes(self) -> int:
        return self.num_chunks * INDEX_ENTRY_BYTES

    @property
    def data_offset(self) -> int:
        return HEADER_BYTES + self.index_bytes


@dataclasses.dataclass(frozen=True)
class ChunkEntry:
    comp_offset: int
    comp_len: int
    raw_len: int
    crc32_raw: int
    chunk_codec: int
    chunk_flags: int


def has_zstd() -> bool:
    return _zstd is not None


def _validate_transform_args(elem_size: int, flags: int) -> None:
    if elem_size not in VALID_ELEM_SIZES:
        raise ValueError(f"elem_size must be one of {VALID_ELEM_SIZES}, got {elem_size}")
    if flags & ~(FLAG_BYTE_SHUFFLE | FLAG_BF16_EXP_SPLIT):
        raise ValueError(f"unsupported flags bitmask: {flags:#x}")
    if (flags & FLAG_BYTE_SHUFFLE) and (flags & FLAG_BF16_EXP_SPLIT):
        raise ValueError("FLAG_BYTE_SHUFFLE and FLAG_BF16_EXP_SPLIT are mutually exclusive")
    if (flags & FLAG_BF16_EXP_SPLIT) and elem_size != 2:
        raise ValueError("FLAG_BF16_EXP_SPLIT requires elem_size == 2")


def byte_shuffle(data: bytes | bytearray | memoryview, elem_size: int) -> bytes:
    """Transpose `[N, elem_size]` -> `[elem_size, N]` C-contiguous (tail bytes kept intact)."""
    if elem_size not in VALID_ELEM_SIZES:
        raise ValueError(f"unsupported elem_size: {elem_size}")
    raw = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
    n = len(raw)
    if elem_size == 1 or n < elem_size:
        return bytes(raw)
    n_elems = n // elem_size
    n_full = n_elems * elem_size
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_full).reshape(n_elems, elem_size)
    shuffled = np.ascontiguousarray(arr.T).tobytes()
    if n_full == n:
        return shuffled
    return shuffled + bytes(memoryview(raw)[n_full:])


def byte_unshuffle(data: bytes | bytearray | memoryview, elem_size: int) -> bytes:
    """Exact inverse of `byte_shuffle`."""
    if elem_size not in VALID_ELEM_SIZES:
        raise ValueError(f"unsupported elem_size: {elem_size}")
    raw = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
    n = len(raw)
    if elem_size == 1 or n < elem_size:
        return bytes(raw)
    n_elems = n // elem_size
    n_full = n_elems * elem_size
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_full).reshape(elem_size, n_elems)
    restored = np.ascontiguousarray(arr.T).tobytes()
    if n_full == n:
        return restored
    return restored + bytes(memoryview(raw)[n_full:])


def bf16_exp_split(data: bytes | bytearray | memoryview) -> bytes:
    """
    Exact bijective `zipNN`-style split for little-endian `BF16` (`uint16`):
      - plane 0: `exp = (u >> 7) & 0xFF` (all 8 IEEE/bfloat16 exponent bits!)
      - plane 1: `sign_mant = ((u >> 15) << 7) | (u & 0x7F)`
    """
    n = len(data)
    if n < 2:
        return bytes(data)
    n_elems = n // 2
    n_full = n_elems * 2
    u = np.frombuffer(data, dtype="<u2", count=n_elems)
    exp = ((u >> 7) & 0xFF).astype(np.uint8)
    sign_mant = (((u >> 15) << 7) | (u & 0x7F)).astype(np.uint8)
    out = exp.tobytes() + sign_mant.tobytes()
    if n_full == n:
        return out
    return out + bytes(memoryview(data)[n_full:])


def bf16_exp_unsplit(data: bytes | bytearray | memoryview) -> bytes:
    """Exact inverse of `bf16_exp_split` across all 65,536 `uint16` bit patterns."""
    n = len(data)
    if n < 2:
        return bytes(data)
    n_elems = n // 2
    n_full = n_elems * 2
    exp = np.frombuffer(data, dtype=np.uint8, count=n_elems, offset=0).astype(np.uint16)
    sign_mant = np.frombuffer(data, dtype=np.uint8, count=n_elems, offset=n_elems).astype(np.uint16)
    u = (((sign_mant >> 7) & 0x01) << 15) | (exp << 7) | (sign_mant & 0x7F)
    out = u.astype("<u2", copy=False).tobytes()
    if n_full == n:
        return out
    return out + bytes(memoryview(data)[n_full:])


def apply_transform(data: bytes, elem_size: int, flags: int) -> bytes:
    _validate_transform_args(elem_size, flags)
    if flags == FLAG_BF16_EXP_SPLIT:
        return bf16_exp_split(data)
    if flags == FLAG_BYTE_SHUFFLE:
        return byte_shuffle(data, elem_size)
    return data


def reverse_transform(data: bytes, elem_size: int, flags: int) -> bytes:
    _validate_transform_args(elem_size, flags)
    if flags == FLAG_BF16_EXP_SPLIT:
        return bf16_exp_unsplit(data)
    if flags == FLAG_BYTE_SHUFFLE:
        return byte_unshuffle(data, elem_size)
    return data


def _compress_payload(payload: bytes, codec: int, level: int) -> bytes:
    if codec == CODEC_RAW:
        return payload
    if codec == CODEC_GZIP:
        return gzip.compress(payload, compresslevel=level, mtime=0)
    if codec == CODEC_ZSTD:
        if _zstd is None:
            raise RuntimeError("zstandard package is not installed in this environment")
        return _zstd.ZstdCompressor(level=level).compress(payload)
    raise ValueError(f"unsupported codec id: {codec}")


def _decompress_payload(payload: bytes, codec: int, expected_len: int) -> bytes:
    if codec == CODEC_RAW:
        out = payload
    elif codec == CODEC_GZIP:
        out = gzip.decompress(payload)
    elif codec == CODEC_ZSTD:
        if _zstd is None:
            raise RuntimeError("zstandard package is not installed in this environment")
        out = _zstd.ZstdDecompressor().decompress(payload, max_output_size=max(expected_len, 1))
    else:
        raise ValueError(f"unsupported chunk codec id: {codec}")
    if len(out) != expected_len:
        raise ValueError(f"decompressed length mismatch: got {len(out)}, expected {expected_len}")
    return out


def _normalize_codec(codec: str | int) -> int:
    if isinstance(codec, int):
        if codec not in CODEC_NAMES:
            raise ValueError(f"unsupported codec id: {codec}")
        return codec
    low = codec.strip().lower()
    mapping = {"raw": CODEC_RAW, "none": CODEC_RAW, "gzip": CODEC_GZIP, "gz": CODEC_GZIP, "zstd": CODEC_ZSTD}
    if low not in mapping:
        raise ValueError(f"unsupported codec name: {codec!r}")
    return mapping[low]


def parse_header(header_bytes: bytes | bytearray | memoryview) -> ArkbshHeader:
    if len(header_bytes) < HEADER_BYTES:
        raise ValueError(f"header too short: {len(header_bytes)} < {HEADER_BYTES}")
    magic, version, codec, flags, elem_size, _rsv, chunk_bytes, total_raw, num_chunks, sha = (
        HEADER_STRUCT.unpack_from(header_bytes, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"invalid magic: {magic!r} != {MAGIC!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported format version: {version}")
    if codec not in CODEC_NAMES:
        raise ValueError(f"invalid header codec: {codec}")
    _validate_transform_args(elem_size, flags)
    if chunk_bytes == 0 or chunk_bytes > MAX_ALLOWED_CHUNK_BYTES or (chunk_bytes % elem_size) != 0:
        raise ValueError(f"invalid chunk_bytes={chunk_bytes} for elem_size={elem_size}")
    expected_chunks = (total_raw + chunk_bytes - 1) // chunk_bytes if total_raw > 0 else 0
    if num_chunks != expected_chunks:
        raise ValueError(f"num_chunks mismatch: header={num_chunks}, expected={expected_chunks}")
    return ArkbshHeader(
        version=version,
        codec=codec,
        flags=flags,
        elem_size=elem_size,
        chunk_bytes=chunk_bytes,
        total_raw_bytes=total_raw,
        num_chunks=num_chunks,
        raw_sha256=sha,
    )


def parse_index(header: ArkbshHeader, index_bytes: bytes | bytearray | memoryview) -> List[ChunkEntry]:
    if len(index_bytes) < header.index_bytes:
        raise ValueError(f"index too short: {len(index_bytes)} < {header.index_bytes}")
    entries: List[ChunkEntry] = []
    min_off = header.data_offset
    for idx in range(header.num_chunks):
        off, comp_len, raw_len, crc_raw, c_codec, c_flags, _pad = INDEX_ENTRY_STRUCT.unpack_from(
            index_bytes, idx * INDEX_ENTRY_BYTES
        )
        if off < min_off:
            raise ValueError(f"chunk {idx} offset {off} overlaps header/index (< {min_off})")
        if c_codec not in CODEC_NAMES:
            raise ValueError(f"chunk {idx} invalid codec {c_codec}")
        _validate_transform_args(header.elem_size, c_flags)
        if raw_len == 0 or raw_len > header.chunk_bytes:
            raise ValueError(f"chunk {idx} invalid raw_len {raw_len}")
        entries.append(
            ChunkEntry(
                comp_offset=off,
                comp_len=comp_len,
                raw_len=raw_len,
                crc32_raw=crc_raw,
                chunk_codec=c_codec,
                chunk_flags=c_flags,
            )
        )
    return entries


def range_for_chunk(entry: ChunkEntry) -> Tuple[int, int]:
    """Return `(start_offset, byte_length)` suitable for HTTP `Range: bytes=s-(s+n-1)`."""
    return entry.comp_offset, entry.comp_len


def decode_chunk(
    comp_bytes: bytes,
    entry: ChunkEntry,
    elem_size: int,
    verify_crc: bool = True,
) -> bytes:
    """Decode one `ARKBSH01` chunk payload and verify its raw `CRC32`."""
    if len(comp_bytes) != entry.comp_len:
        raise ValueError(f"chunk payload len mismatch: got {len(comp_bytes)}, expected {entry.comp_len}")
    transformed = _decompress_payload(comp_bytes, entry.chunk_codec, entry.raw_len)
    raw = reverse_transform(transformed, elem_size, entry.chunk_flags)
    if verify_crc:
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        if crc != entry.crc32_raw:
            raise ValueError(f"chunk CRC32 mismatch: got {crc:#010x}, expected {entry.crc32_raw:#010x}")
    return raw


def encode_bytes(
    data: bytes | bytearray | memoryview,
    *,
    elem_size: int = 2,
    codec: str | int = "gzip",
    level: int = 6,
    byte_shuffle_enabled: bool = True,
    bf16_exp_split_enabled: bool = False,
    auto_transform: bool = False,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    allow_raw_fallback: bool = True,
) -> bytes:
    """
    Encode raw bytes into an `ARKBSH01` chunked container.

    When `auto_transform=True`, each chunk picks the smallest candidate among
    `plain` (`FLAG_NONE`), `byte_shuffle` (`elem_size > 1`), `bf16_exp_split`
    (`elem_size == 2`), and `raw` fallback — avoiding the sparse-zero penalty
    of shuffling without changing the container format or decoder.
    """
    codec_id = _normalize_codec(codec)
    flags = FLAG_NONE
    if bf16_exp_split_enabled:
        flags = FLAG_BF16_EXP_SPLIT
    elif byte_shuffle_enabled and elem_size > 1:
        flags = FLAG_BYTE_SHUFFLE
    _validate_transform_args(elem_size, flags)
    if chunk_bytes <= 0 or chunk_bytes > MAX_ALLOWED_CHUNK_BYTES or (chunk_bytes % elem_size) != 0:
        raise ValueError(f"chunk_bytes ({chunk_bytes}) must be positive multiple of elem_size ({elem_size})")

    raw_mv = memoryview(data)
    total_raw = len(raw_mv)
    raw_sha = hashlib.sha256(raw_mv).digest()
    num_chunks = (total_raw + chunk_bytes - 1) // chunk_bytes if total_raw > 0 else 0
    data_start = HEADER_BYTES + num_chunks * INDEX_ENTRY_BYTES

    chunks_out: List[bytes] = []
    index_buf = bytearray(num_chunks * INDEX_ENTRY_BYTES)
    cur_off = data_start

    for idx in range(num_chunks):
        s = idx * chunk_bytes
        e = min(s + chunk_bytes, total_raw)
        raw_chunk = bytes(raw_mv[s:e])
        crc_raw = zlib.crc32(raw_chunk) & 0xFFFFFFFF

        if codec_id == CODEC_RAW:
            comp_chunk = raw_chunk
            used_codec = CODEC_RAW
            used_flags = FLAG_NONE
        elif auto_transform:
            best_payload = raw_chunk
            best_codec = CODEC_RAW
            best_flags = FLAG_NONE
            candidates = [FLAG_NONE]
            if elem_size > 1:
                candidates.append(FLAG_BYTE_SHUFFLE)
            if elem_size == 2:
                candidates.append(FLAG_BF16_EXP_SPLIT)
            for cand_flag in candidates:
                transformed = apply_transform(raw_chunk, elem_size, cand_flag)
                comp_candidate = _compress_payload(transformed, codec_id, level)
                if len(comp_candidate) < len(best_payload) or (
                    not allow_raw_fallback and best_codec == CODEC_RAW
                ):
                    best_payload = comp_candidate
                    best_codec = codec_id
                    best_flags = cand_flag
            comp_chunk = best_payload
            used_codec = best_codec
            used_flags = best_flags
        else:
            transformed = apply_transform(raw_chunk, elem_size, flags)
            comp_candidate = _compress_payload(transformed, codec_id, level)
            if allow_raw_fallback and len(comp_candidate) >= len(raw_chunk):
                comp_chunk = raw_chunk
                used_codec = CODEC_RAW
                used_flags = FLAG_NONE
            else:
                comp_chunk = comp_candidate
                used_codec = codec_id
                used_flags = flags

        INDEX_ENTRY_STRUCT.pack_into(
            index_buf,
            idx * INDEX_ENTRY_BYTES,
            cur_off,
            len(comp_chunk),
            len(raw_chunk),
            crc_raw,
            used_codec,
            used_flags,
            0,
        )
        chunks_out.append(comp_chunk)
        cur_off += len(comp_chunk)

    header_bytes = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        codec_id,
        flags,
        elem_size,
        b"\x00\x00\x00",
        chunk_bytes,
        total_raw,
        num_chunks,
        raw_sha,
    )
    return b"".join([header_bytes, bytes(index_buf), *chunks_out])


def decode_bytes(blob: bytes | bytearray | memoryview, verify_sha256: bool = True) -> bytes:
    """Decode a full `ARKBSH01` container and verify chunk CRC32s + whole-file SHA-256."""
    mv = memoryview(blob)
    header = parse_header(mv[:HEADER_BYTES])
    entries = parse_index(header, mv[HEADER_BYTES : HEADER_BYTES + header.index_bytes])
    parts: List[bytes] = []
    for idx, entry in enumerate(entries):
        end_off = entry.comp_offset + entry.comp_len
        if end_off > len(mv):
            raise ValueError(f"chunk {idx} exceeds container bounds: {end_off} > {len(mv)}")
        parts.append(decode_chunk(bytes(mv[entry.comp_offset : end_off]), entry, header.elem_size, verify_crc=True))
    raw = b"".join(parts)
    if len(raw) != header.total_raw_bytes:
        raise ValueError(f"total raw bytes mismatch: got {len(raw)}, expected {header.total_raw_bytes}")
    if verify_sha256:
        got_sha = hashlib.sha256(raw).digest()
        if got_sha != header.raw_sha256:
            raise ValueError(f"SHA-256 mismatch: got {got_sha.hex()}, expected {header.raw_sha256.hex()}")
    return raw


def decode_single_chunk_from_file(fp: BinaryIO, chunk_idx: int, verify_crc: bool = True) -> bytes:
    """Seek-only single-chunk read (simulates HTTP `Range:` random access)."""
    fp.seek(0)
    header = parse_header(fp.read(HEADER_BYTES))
    if not (0 <= chunk_idx < header.num_chunks):
        raise IndexError(f"chunk_idx {chunk_idx} out of range [0, {header.num_chunks})")
    fp.seek(HEADER_BYTES + chunk_idx * INDEX_ENTRY_BYTES)
    entry_raw = fp.read(INDEX_ENTRY_BYTES)
    off, comp_len, raw_len, crc_raw, c_codec, c_flags, _pad = INDEX_ENTRY_STRUCT.unpack(entry_raw)
    entry = ChunkEntry(off, comp_len, raw_len, crc_raw, c_codec, c_flags)
    fp.seek(off)
    comp_bytes = fp.read(comp_len)
    return decode_chunk(comp_bytes, entry, header.elem_size, verify_crc=verify_crc)


def inspect_container(blob: bytes | bytearray | memoryview) -> Dict[str, object]:
    mv = memoryview(blob)
    header = parse_header(mv[:HEADER_BYTES])
    entries = parse_index(header, mv[HEADER_BYTES : HEADER_BYTES + header.index_bytes])
    raw_fallback_chunks = sum(1 for e in entries if e.chunk_codec == CODEC_RAW and header.codec != CODEC_RAW)
    return {
        "format": "ARKBSH01",
        "version": header.version,
        "codec": CODEC_NAMES[header.codec],
        "flags": header.flags,
        "elem_size": header.elem_size,
        "chunk_bytes": header.chunk_bytes,
        "total_raw_bytes": header.total_raw_bytes,
        "container_bytes": len(mv),
        "ratio": round(header.total_raw_bytes / len(mv), 4) if len(mv) else 0.0,
        "num_chunks": header.num_chunks,
        "raw_fallback_chunks": raw_fallback_chunks,
        "raw_sha256": header.raw_sha256.hex(),
    }


def pack_file(
    src_path: pathlib.Path | str,
    dst_path: pathlib.Path | str,
    **kwargs,
) -> Dict[str, object]:
    src = pathlib.Path(src_path)
    dst = pathlib.Path(dst_path)
    raw = src.read_bytes()
    blob = encode_bytes(raw, **kwargs)
    dst.write_bytes(blob)
    return inspect_container(blob)


def unpack_file(src_path: pathlib.Path | str, dst_path: pathlib.Path | str) -> str:
    src = pathlib.Path(src_path)
    dst = pathlib.Path(dst_path)
    raw = decode_bytes(src.read_bytes(), verify_sha256=True)
    dst.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
