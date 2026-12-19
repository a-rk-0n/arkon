#!/usr/bin/env python3
"""
Wave 9 — Stand 9.1: `Arkon-HAL` Cold Local Edge Runtime (`ArkonHalColdRuntime`).

Three Hardware Pillars of the Cross-Platform `Rust Host + 4-Function extern "C" Arkon-HAL + Portable C11 / NPU` Body
(`0% Softmax Attention`, Frozen `Arkon-1-7.2B v5`, `16.0 MiB` `WKV-7` State):
  1. **`ReLU^2` Exact Zero-Skip (`tau_delta = 0.0`) + `DeltaRNN` Temporal State-Delta Zero-Skip (`tau_delta > 0`)**:
     - Mode A (`ARKON_HAL_RELU2_EXACT`): skips fetching `W_val[i, :]` columns for all `D_ffn` channels where
       `z_{t, i} = ReLU(k_{t, i})^2 == 0.0`, preserving bit-exact `0.00000000` numerical identity to dense GEMV.
     - Mode B (`ARKON_HAL_DELTARNN`): caches previous layer output `y_{t-1} = W_val^T z_ref` (`16 KiB/layer` =
       `512 KiB` total across `32` layers of `7.2B`) and updates `y_t = y_{t-1} + W_val^T Delta_z_t` over active
       channels `|z_{t, i} - z_ref_i| > tau_delta * rms(z_t)` (with adaptive minimum-fetch direct fallback on sharp
       token transitions and periodic exact zero-drift refresh every `K_refresh = 32` steps).
  2. **Flat `64-Byte Aligned` Zero-Copy `ARKHAL01` `mmap` Container & `< 2.0 ms` Async Double-Buffered NVMe Arena**:
     - Zero-`pickle`, zero-deserialization `64B`-aligned binary `.arkplug` (`24.0 MiB` for `32 x 16 x {4096,16384,4096}`
       in `FP16`) and `.arkdb` (`16.0 MiB` for `32 x 64 x 64 x 64` `WKV-7` state in `2B` `FP16/BF16`).
     - Bounded `ArkonMmapArena` (`80.0 MiB` default RAM ceiling: `max_active_plugs=2` + `max_active_dbs=1` +
       `max_prefetch_slots=1`) with background Deep MRI Radar (`L20/L24/L28`) async NVMe prefetch.
  3. **Compiled `Portable C11` `4-Function extern "C"` `Arkon-HAL` Shared-Library Kernel**:
     - `hal_load_base`, `hal_bind_adapter`, `hal_step`, `hal_state_op` compiled via `gcc -O3 -march=native -shared`
       on Linux (with automatic C-ABI-equivalent pure-NumPy fallback when `gcc` is absent on Windows).
"""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import dataclasses
import gc
import hashlib
import mmap
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import zlib
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

ARKHAL_MAGIC = b"ARKHAL01"
ARKHAL_VERSION = 1
ARKHAL_ALIGNMENT = 64
ARKHAL_HEADER_BYTES = 64
ARKHAL_HEADER_STRUCT = struct.Struct("<8sHHIIIIIQQQ8s")
assert ARKHAL_HEADER_STRUCT.size == ARKHAL_HEADER_BYTES

ARKHAL_KIND_ARKPLUG = 1
ARKHAL_KIND_ARKDB = 2

ARKHAL_DTYPE_FLOAT16 = 1
ARKHAL_DTYPE_BFLOAT16_U16 = 2
ARKHAL_DTYPE_FLOAT32 = 3

ARKON_HAL_DENSE = 0
ARKON_HAL_RELU2_EXACT = 1
ARKON_HAL_DELTARNN = 2

ARKON_QUANT_FP32 = 0
ARKON_QUANT_INT8 = 1

ARKON_STATE_RESET_DELTA = 0
ARKON_STATE_EXPORT_DELTA = 1
ARKON_STATE_IMPORT_DELTA = 2
ARKON_STATE_BIND_ARKDB_MMAP = 3
ARKON_STATE_RELEASE_SLOTS = 4

ARKON_MAX_LAYERS = 64
ARKON_MAX_INSTANCES = 64
_INSTANCE_LOCK = threading.Lock()
_FREE_INSTANCE_IDS = collections.deque(range(ARKON_MAX_INSTANCES))
DEFAULT_ARENA_BUDGET_BYTES = 80 * 1024 * 1024  # 80.0 MiB fixed ceiling (2x24 MiB plugs + 16 MiB db + 16 MiB shadow)


def align64(offset: int) -> int:
    """Rounds `offset` up to the next `64-byte` cache-line / SIMD / NPU DMA boundary."""
    return (int(offset) + (ARKHAL_ALIGNMENT - 1)) & ~(ARKHAL_ALIGNMENT - 1)


def ptr_address(arr: np.ndarray) -> int:
    """Returns the raw virtual memory address of a NumPy array buffer."""
    return int(arr.ctypes.data)


def is_aligned64(arr_or_addr: Any) -> bool:
    """Checks strict `64-byte` alignment (`addr % 64 == 0`)."""
    addr = int(arr_or_addr) if isinstance(arr_or_addr, int) else ptr_address(arr_or_addr)
    return (addr % ARKHAL_ALIGNMENT) == 0


def alloc_aligned64_array(shape: Sequence[int], dtype: Any = np.float32, zero: bool = True) -> np.ndarray:
    """Allocates a contiguous NumPy array whose data pointer is guaranteed `64-byte` aligned (`addr % 64 == 0`)."""
    dt = np.dtype(dtype)
    shape_t = tuple(int(d) for d in shape)
    n_elem = int(np.prod(shape_t, dtype=np.int64)) if shape_t else 1
    n_bytes = max(0, n_elem * dt.itemsize)
    backing = np.zeros((n_bytes + ARKHAL_ALIGNMENT,), dtype=np.uint8) if zero else np.empty((n_bytes + ARKHAL_ALIGNMENT,), dtype=np.uint8)
    pad = (ARKHAL_ALIGNMENT - (int(backing.ctypes.data) % ARKHAL_ALIGNMENT)) % ARKHAL_ALIGNMENT
    arr = backing[pad : pad + n_bytes].view(dt).reshape(shape_t)
    if not is_aligned64(arr):
        raise RuntimeError(f"64B alignment invariant violated: addr={ptr_address(arr)}")
    return arr


def ensure_aligned64_copy(arr: np.ndarray, dtype: Optional[Any] = None) -> np.ndarray:
    """Returns `arr` directly if already C-contiguous, matching `dtype`, and `64B`-aligned; otherwise copies into a `64B`-aligned slab."""
    dt = np.dtype(dtype) if dtype is not None else arr.dtype
    if arr.dtype == dt and arr.flags["C_CONTIGUOUS"] and is_aligned64(arr):
        return arr
    out = alloc_aligned64_array(arr.shape, dtype=dt, zero=False)
    np.copyto(out, np.asarray(arr, dtype=dt))
    return out


@dataclasses.dataclass(frozen=True)
class ArkHeaderInfo:
    magic: bytes
    version: int
    kind: int
    dtype_code: int
    n_layers: int
    dim0: int
    dim1: int
    dim2: int
    payload_offset: int
    payload_nbytes: int
    checksum64: int
    slot_tag: str
    total_file_bytes: int


def _compute_checksum64(chunks: Sequence[memoryview | bytes]) -> int:
    crc = 0
    total = 0
    for ch in chunks:
        crc = zlib.crc32(ch, crc) & 0xFFFFFFFF
        total += len(ch)
    return ((total & 0xFFFFFFFF) << 32) | crc


def _arkplug_layout(n_layers: int, rank: int, hidden_size: int, ffn_size: int, itemsize: int) -> Tuple[int, int, int, int, int, int, int]:
    """Computes `64B`-aligned offsets `(off_po, nb_po, off_pfk, nb_pfk, off_pfv, nb_pfv, payload_nbytes)` inside `.arkplug`."""
    off_po = ARKHAL_HEADER_BYTES
    nb_po = int(n_layers) * int(rank) * int(hidden_size) * int(itemsize)
    off_pfk = align64(off_po + nb_po)
    nb_pfk = int(n_layers) * int(rank) * int(ffn_size) * int(itemsize)
    off_pfv = align64(off_pfk + nb_pfk)
    nb_pfv = int(n_layers) * int(rank) * int(hidden_size) * int(itemsize)
    end_off = align64(off_pfv + nb_pfv)
    return off_po, nb_po, off_pfk, nb_pfk, off_pfv, nb_pfv, (end_off - ARKHAL_HEADER_BYTES)


def write_arkplug_aligned64(
    path: str | pathlib.Path,
    po: np.ndarray,
    pfk: np.ndarray,
    pfv: np.ndarray,
    *,
    slot_tag: str = "plug0000",
    store_dtype: Any = np.float16,
) -> ArkHeaderInfo:
    """
    Writes a flat, zero-`pickle`, `64-byte` aligned `ARKHAL01` `.arkplug` binary container.
    For `Arkon-1-7.2B` (`n_layers=32, rank=16, D=4096, D_ffn=16384`, `FP16`), payload is exact `24.000000 MiB` (`25,165,824 B`).
    """
    dt = np.dtype(store_dtype)
    if dt == np.float16:
        dt_code = ARKHAL_DTYPE_FLOAT16
    elif dt == np.float32:
        dt_code = ARKHAL_DTYPE_FLOAT32
    else:
        raise ValueError(f"Unsupported .arkplug store_dtype={dt}")

    po_c = np.ascontiguousarray(po, dtype=dt)
    pfk_c = np.ascontiguousarray(pfk, dtype=dt)
    pfv_c = np.ascontiguousarray(pfv, dtype=dt)
    if po_c.ndim != 3 or pfk_c.ndim != 3 or pfv_c.ndim != 3:
        raise ValueError("Expected 3D tensors [n_layers, rank, dim] for po, pfk, pfv")
    n_layers, rank, d_model = po_c.shape
    if pfk_c.shape[:2] != (n_layers, rank) or pfv_c.shape != (n_layers, rank, d_model):
        raise ValueError(f"Mismatched .arkplug shapes: po={po_c.shape}, pfk={pfk_c.shape}, pfv={pfv_c.shape}")
    d_ffn = int(pfk_c.shape[2])

    off_po, nb_po, off_pfk, nb_pfk, off_pfv, nb_pfv, payload_nb = _arkplug_layout(n_layers, rank, d_model, d_ffn, dt.itemsize)
    b_po = memoryview(po_c).cast("B")
    b_pfk = memoryview(pfk_c).cast("B")
    b_pfv = memoryview(pfv_c).cast("B")
    pad1 = b"\x00" * (off_pfk - (off_po + nb_po))
    pad2 = b"\x00" * (off_pfv - (off_pfk + nb_pfk))
    pad3 = b"\x00" * ((ARKHAL_HEADER_BYTES + payload_nb) - (off_pfv + nb_pfv))
    csum = _compute_checksum64([b_po, pad1, b_pfk, pad2, b_pfv, pad3])
    tag_b = slot_tag.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
    hdr = ARKHAL_HEADER_STRUCT.pack(
        ARKHAL_MAGIC,
        ARKHAL_VERSION,
        ARKHAL_KIND_ARKPLUG,
        dt_code,
        int(n_layers),
        int(rank),
        int(d_model),
        int(d_ffn),
        ARKHAL_HEADER_BYTES,
        int(payload_nb),
        int(csum),
        tag_b,
    )
    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(hdr)
        f.write(b_po)
        if pad1:
            f.write(pad1)
        f.write(b_pfk)
        if pad2:
            f.write(pad2)
        f.write(b_pfv)
        if pad3:
            f.write(pad3)
    return ArkHeaderInfo(
        magic=ARKHAL_MAGIC,
        version=ARKHAL_VERSION,
        kind=ARKHAL_KIND_ARKPLUG,
        dtype_code=dt_code,
        n_layers=int(n_layers),
        dim0=int(rank),
        dim1=int(d_model),
        dim2=int(d_ffn),
        payload_offset=ARKHAL_HEADER_BYTES,
        payload_nbytes=int(payload_nb),
        checksum64=int(csum),
        slot_tag=slot_tag[:8],
        total_file_bytes=ARKHAL_HEADER_BYTES + int(payload_nb),
    )


def write_arkdb_aligned64(
    path: str | pathlib.Path,
    wkv: np.ndarray,
    *,
    slot_tag: str = "db000000",
    store_dtype: Any = np.float16,
) -> ArkHeaderInfo:
    """
    Writes a flat, zero-`pickle`, `64-byte` aligned `ARKHAL01` `.arkdb` `WKV-7` recurrent state container.
    For `Arkon-1-7.2B` (`[32, 64, 64, 64]`, `2B` `FP16` or raw `BF16 uint16`), payload is exact `16.000000 MiB` (`16,777,216 B`).
    """
    dt = np.dtype(store_dtype)
    if dt == np.float16:
        dt_code = ARKHAL_DTYPE_FLOAT16
    elif dt == np.uint16:
        dt_code = ARKHAL_DTYPE_BFLOAT16_U16
    elif dt == np.float32:
        dt_code = ARKHAL_DTYPE_FLOAT32
    else:
        raise ValueError(f"Unsupported .arkdb store_dtype={dt}")

    w_c = np.ascontiguousarray(wkv, dtype=dt)
    if w_c.ndim == 5 and w_c.shape[1] == 1:
        w_c = w_c[:, 0, :, :, :]
    if w_c.ndim != 4:
        raise ValueError(f"Expected 4D [n_layers, n_heads, head_dim, head_dim] WKV-7 state, got {w_c.shape}")
    n_layers, n_heads, hd0, hd1 = w_c.shape
    raw_nb = int(w_c.nbytes)
    payload_nb = align64(raw_nb)
    pad = b"\x00" * (payload_nb - raw_nb)
    b_w = memoryview(w_c).cast("B")
    csum = _compute_checksum64([b_w, pad])
    tag_b = slot_tag.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
    hdr = ARKHAL_HEADER_STRUCT.pack(
        ARKHAL_MAGIC,
        ARKHAL_VERSION,
        ARKHAL_KIND_ARKDB,
        dt_code,
        int(n_layers),
        int(n_heads),
        int(hd0),
        int(hd1),
        ARKHAL_HEADER_BYTES,
        int(payload_nb),
        int(csum),
        tag_b,
    )
    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(hdr)
        f.write(b_w)
        if pad:
            f.write(pad)
    return ArkHeaderInfo(
        magic=ARKHAL_MAGIC,
        version=ARKHAL_VERSION,
        kind=ARKHAL_KIND_ARKDB,
        dtype_code=dt_code,
        n_layers=int(n_layers),
        dim0=int(n_heads),
        dim1=int(hd0),
        dim2=int(hd1),
        payload_offset=ARKHAL_HEADER_BYTES,
        payload_nbytes=int(payload_nb),
        checksum64=int(csum),
        slot_tag=slot_tag[:8],
        total_file_bytes=ARKHAL_HEADER_BYTES + int(payload_nb),
    )


def _dtype_from_code(dt_code: int) -> np.dtype:
    if dt_code == ARKHAL_DTYPE_FLOAT16:
        return np.dtype(np.float16)
    if dt_code == ARKHAL_DTYPE_BFLOAT16_U16:
        return np.dtype(np.uint16)
    if dt_code == ARKHAL_DTYPE_FLOAT32:
        return np.dtype(np.float32)
    raise ValueError(f"Unknown ARKHAL01 dtype_code={dt_code}")


class MappedArkSlot:
    """
    Zero-copy, zero-`pickle`, `64-byte` aligned read-only `mmap` handle over an `ARKHAL01` `.arkplug` or `.arkdb` file.
    """

    def __init__(
        self,
        slot_id: str,
        path: str | pathlib.Path,
        *,
        verify_checksum: bool = False,
        touch_pages: bool = False,
    ) -> None:
        self.slot_id = str(slot_id)
        self.path = pathlib.Path(path)
        self._closed = False
        self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            fsize = os.fstat(self._fd).st_size
            if fsize < ARKHAL_HEADER_BYTES:
                raise ValueError(f"File too small for ARKHAL01 header: {self.path} ({fsize} B)")
            self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

        try:
            (
                magic,
                ver,
                kind,
                dt_code,
                n_layers,
                dim0,
                dim1,
                dim2,
                pay_off,
                pay_nb,
                csum,
                tag_b,
            ) = ARKHAL_HEADER_STRUCT.unpack_from(self._mm, 0)
            if magic != ARKHAL_MAGIC or ver != ARKHAL_VERSION:
                raise ValueError(f"Invalid ARKHAL01 header magic={magic!r} ver={ver} in {self.path}")
            if (pay_off % ARKHAL_ALIGNMENT) != 0 or pay_off + pay_nb > fsize:
                raise ValueError(f"Unaligned or truncated payload offset={pay_off} len={pay_nb} fsize={fsize}")

            self.header = ArkHeaderInfo(
                magic=magic,
                version=int(ver),
                kind=int(kind),
                dtype_code=int(dt_code),
                n_layers=int(n_layers),
                dim0=int(dim0),
                dim1=int(dim1),
                dim2=int(dim2),
                payload_offset=int(pay_off),
                payload_nbytes=int(pay_nb),
                checksum64=int(csum),
                slot_tag=tag_b.rstrip(b"\x00").decode("ascii", errors="ignore"),
                total_file_bytes=int(fsize),
            )

            if hasattr(self._mm, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
                try:
                    self._mm.madvise(mmap.MADV_WILLNEED, int(pay_off), int(pay_nb))
                except OSError:
                    pass

            if verify_checksum:
                mv = memoryview(self._mm)[int(pay_off) : int(pay_off + pay_nb)]
                got = _compute_checksum64([mv])
                mv.release()
                if got != int(csum):
                    raise ValueError(f"ARKHAL01 checksum mismatch in {self.path}: expected {csum:#x}, got {got:#x}")
            elif touch_pages:
                # Lightweight 64 KiB stride read to populate OS PTEs in background prefetch thread (< 1.5 ms on NVMe).
                _ = self._mm[int(pay_off)]
                step = 65536
                end_p = int(pay_off + pay_nb)
                acc_b = 0
                for pos in range(int(pay_off), end_p, step):
                    acc_b ^= self._mm[pos]
                self._prefetch_touch_xor = acc_b

            dt = _dtype_from_code(int(dt_code))
            self._views: Dict[str, np.ndarray] = {}
            if int(kind) == ARKHAL_KIND_ARKPLUG:
                off_po, _, off_pfk, _, off_pfv, _, _ = _arkplug_layout(
                    int(n_layers), int(dim0), int(dim1), int(dim2), dt.itemsize
                )
                v_po = np.frombuffer(self._mm, dtype=dt, count=int(n_layers * dim0 * dim1), offset=off_po).reshape(
                    int(n_layers), int(dim0), int(dim1)
                )
                v_pfk = np.frombuffer(self._mm, dtype=dt, count=int(n_layers * dim0 * dim2), offset=off_pfk).reshape(
                    int(n_layers), int(dim0), int(dim2)
                )
                v_pfv = np.frombuffer(self._mm, dtype=dt, count=int(n_layers * dim0 * dim1), offset=off_pfv).reshape(
                    int(n_layers), int(dim0), int(dim1)
                )
                for nm, vw in (("po", v_po), ("pfk", v_pfk), ("pfv", v_pfv)):
                    vw.flags.writeable = False
                    if not is_aligned64(vw):
                        raise RuntimeError(f"Tensor {nm} in {self.path} is not 64B aligned: addr={ptr_address(vw)}")
                    self._views[nm] = vw
            elif int(kind) == ARKHAL_KIND_ARKDB:
                v_wkv = np.frombuffer(
                    self._mm, dtype=dt, count=int(n_layers * dim0 * dim1 * dim2), offset=int(pay_off)
                ).reshape(int(n_layers), int(dim0), int(dim1), int(dim2))
                v_wkv.flags.writeable = False
                if not is_aligned64(v_wkv):
                    raise RuntimeError(f"Tensor wkv in {self.path} is not 64B aligned: addr={ptr_address(v_wkv)}")
                self._views["wkv"] = v_wkv
            else:
                raise ValueError(f"Unsupported ARKHAL01 kind={kind}")
        except Exception:
            self.close()
            raise

    @property
    def mapped_bytes(self) -> int:
        return 0 if self._closed else int(self.header.payload_nbytes)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def tensor_names(self) -> Tuple[str, ...]:
        return tuple(self._views.keys())

    def get_view(self, name: str) -> np.ndarray:
        """
        Returns the zero-copy `64B`-aligned `np.ndarray` view.
        Callers must NOT retain references across slot eviction so `munmap` (`close()`) remains instantaneous.
        """
        if self._closed:
            raise RuntimeError(f"MappedArkSlot {self.slot_id!r} is already closed")
        return self._views[name]

    def tensor_addresses(self) -> Dict[str, int]:
        if self._closed:
            raise RuntimeError(f"MappedArkSlot {self.slot_id!r} is already closed")
        return {k: ptr_address(v) for k, v in self._views.items()}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._views.clear()
        mm_obj = getattr(self, "_mm", None)
        if mm_obj is not None:
            if hasattr(mm_obj, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                try:
                    mm_obj.madvise(mmap.MADV_DONTNEED)
                except OSError:
                    pass
            try:
                mm_obj.close()
            except BufferError:
                gc.collect()
                mm_obj.close()
            finally:
                self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1


class ArkonMmapArena:
    """
    Bounded-RAM `64B`-aligned `mmap` Arena with Async Deep MRI Radar Double-Buffered NVMe Prefetch.

    Enforces:
      - `max_active_plugs` (default `2` x `24.0 MiB` = `48.0 MiB`)
      - `max_active_dbs`   (default `1` x `16.0 MiB` = `16.0 MiB`)
      - `max_prefetch_slots` (default `1` shadow slot)
      - Hard byte budget `arena_budget_bytes` (default `80.0 MiB`) across active + prefetched slots combined.
    """

    def __init__(
        self,
        *,
        arena_budget_bytes: int = DEFAULT_ARENA_BUDGET_BYTES,
        max_active_plugs: int = 2,
        max_active_dbs: int = 1,
        max_prefetch_slots: int = 1,
    ) -> None:
        self.arena_budget_bytes = int(arena_budget_bytes)
        self.max_active_plugs = int(max_active_plugs)
        self.max_active_dbs = int(max_active_dbs)
        self.max_prefetch_slots = int(max_prefetch_slots)

        self._lock = threading.RLock()
        self._catalog: Dict[str, Tuple[pathlib.Path, int, int]] = {}  # slot_id -> (path, kind, payload_bytes)
        self._active_plugs: "collections.OrderedDict[str, MappedArkSlot]" = collections.OrderedDict()
        self._active_dbs: "collections.OrderedDict[str, MappedArkSlot]" = collections.OrderedDict()
        self._prefetch_ready: "collections.OrderedDict[str, MappedArkSlot]" = collections.OrderedDict()
        self._prefetch_futures: Dict[str, concurrent.futures.Future[MappedArkSlot]] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="arkon-nvme-prefetch")

        self.peak_mapped_bytes = 0
        self.total_swaps = 0
        self.prefetch_hits = 0
        self.evictions = 0

    def register_file(self, slot_id: str, path: str | pathlib.Path) -> ArkHeaderInfo:
        p = pathlib.Path(path)
        with open(p, "rb") as f:
            raw_h = f.read(ARKHAL_HEADER_BYTES)
        if len(raw_h) < ARKHAL_HEADER_BYTES:
            raise ValueError(f"Invalid ARKHAL01 file {p}")
        magic, ver, kind, dt_code, nl, d0, d1, d2, pay_off, pay_nb, csum, tag_b = ARKHAL_HEADER_STRUCT.unpack(raw_h)
        if magic != ARKHAL_MAGIC or ver != ARKHAL_VERSION:
            raise ValueError(f"Invalid ARKHAL01 magic in {p}")
        info = ArkHeaderInfo(
            magic=magic,
            version=int(ver),
            kind=int(kind),
            dtype_code=int(dt_code),
            n_layers=int(nl),
            dim0=int(d0),
            dim1=int(d1),
            dim2=int(d2),
            payload_offset=int(pay_off),
            payload_nbytes=int(pay_nb),
            checksum64=int(csum),
            slot_tag=tag_b.rstrip(b"\x00").decode("ascii", errors="ignore"),
            total_file_bytes=p.stat().st_size,
        )
        with self._lock:
            self._catalog[str(slot_id)] = (p, int(kind), int(pay_nb))
        return info

    @property
    def current_mapped_bytes(self) -> int:
        with self._lock:
            tot = sum(s.mapped_bytes for s in self._active_plugs.values())
            tot += sum(s.mapped_bytes for s in self._active_dbs.values())
            tot += sum(s.mapped_bytes for s in self._prefetch_ready.values())
            return int(tot)

    @property
    def active_plug_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._active_plugs.keys())

    @property
    def active_db_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._active_dbs.keys())

    def _evict_for_incoming_locked(self, incoming_bytes: int, target_kind: Optional[int], for_prefetch: bool) -> None:
        if for_prefetch:
            while len(self._prefetch_ready) >= self.max_prefetch_slots and self._prefetch_ready:
                _, old = self._prefetch_ready.popitem(last=False)
                old.close()
                self.evictions += 1
        elif target_kind == ARKHAL_KIND_ARKPLUG:
            while len(self._active_plugs) >= self.max_active_plugs and self._active_plugs:
                _, old = self._active_plugs.popitem(last=False)
                old.close()
                self.evictions += 1
        elif target_kind == ARKHAL_KIND_ARKDB:
            while len(self._active_dbs) >= self.max_active_dbs and self._active_dbs:
                _, old = self._active_dbs.popitem(last=False)
                old.close()
                self.evictions += 1

        # Enforce hard byte budget across all mapped slots (`<= arena_budget_bytes`).
        while self.current_mapped_bytes + incoming_bytes > self.arena_budget_bytes:
            if self._prefetch_ready and not for_prefetch:
                _, old = self._prefetch_ready.popitem(last=False)
                old.close()
                self.evictions += 1
            elif self._active_plugs and (not for_prefetch or len(self._active_plugs) > 1):
                _, old = self._active_plugs.popitem(last=False)
                old.close()
                self.evictions += 1
            elif self._active_dbs and (not for_prefetch or len(self._active_dbs) > 1):
                _, old = self._active_dbs.popitem(last=False)
                old.close()
                self.evictions += 1
            elif self._prefetch_ready:
                _, old = self._prefetch_ready.popitem(last=False)
                old.close()
                self.evictions += 1
            else:
                break

    def _update_peak_locked(self) -> None:
        cur = self.current_mapped_bytes
        if cur > self.peak_mapped_bytes:
            self.peak_mapped_bytes = cur

    def prefetch_async(self, slot_id: str, path: Optional[str | pathlib.Path] = None, *, touch_pages: bool = True) -> None:
        """Asynchronously mounts & warms `slot_id` into the shadow prefetch slot without exceeding `arena_budget_bytes`."""
        sid = str(slot_id)
        if path is not None and sid not in self._catalog:
            self.register_file(sid, path)
        with self._lock:
            if sid in self._active_plugs or sid in self._active_dbs or sid in self._prefetch_ready or sid in self._prefetch_futures:
                return
            p, _, pay_nb = self._catalog[sid]
            if self.max_prefetch_slots <= 0 or pay_nb > self.arena_budget_bytes:
                return

        def _worker() -> MappedArkSlot:
            slot = MappedArkSlot(sid, p, verify_checksum=False, touch_pages=touch_pages)
            with self._lock:
                self._prefetch_futures.pop(sid, None)
                if sid in self._active_plugs or sid in self._active_dbs:
                    slot.close()
                    return self._active_plugs.get(sid) or self._active_dbs[sid]
                self._evict_for_incoming_locked(slot.mapped_bytes, target_kind=None, for_prefetch=True)
                if self.current_mapped_bytes + slot.mapped_bytes > self.arena_budget_bytes:
                    slot.close()
                    raise RuntimeError("Prefetch slot exceeded arena_budget_bytes")
                self._prefetch_ready[sid] = slot
                self._update_peak_locked()
            return slot

        with self._lock:
            self._prefetch_futures[sid] = self._executor.submit(_worker)

    def trigger_deep_mri_radar_prefetch(
        self,
        radar_query_vec: np.ndarray,
        catalog_centroids: np.ndarray,
        slot_ids: Sequence[str],
        *,
        touch_pages: bool = True,
    ) -> str:
        """
        Selects the highest-cosine Deep MRI (`L20+L24+L28`) target `.arkplug` / `.arkdb` during Pass-1 and launches
        background NVMe `mmap` prefetch before Pass-2 decode needs it.
        """
        q = np.asarray(radar_query_vec, dtype=np.float32).reshape(-1)
        c = np.asarray(catalog_centroids, dtype=np.float32)
        qn = q / max(float(np.linalg.norm(q)), 1e-8)
        cn = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)
        best_idx = int(np.argmax(cn @ qn))
        winner = str(slot_ids[best_idx])
        self.prefetch_async(winner, touch_pages=touch_pages)
        return winner

    def activate_slot(
        self,
        slot_id: str,
        path: Optional[str | pathlib.Path] = None,
        *,
        verify_checksum: bool = False,
        touch_pages: bool = False,
    ) -> Tuple[MappedArkSlot, float]:
        """
        Activates `slot_id` into the bounded active arena, promoting from the async shadow slot in `< 0.1 ms` if prefetched.
        Returns `(MappedArkSlot, swap_latency_ms)`.
        """
        t0 = time.perf_counter()
        sid = str(slot_id)
        if path is not None and sid not in self._catalog:
            self.register_file(sid, path)

        fut: Optional[concurrent.futures.Future[MappedArkSlot]] = None
        with self._lock:
            if sid in self._active_plugs:
                self._active_plugs.move_to_end(sid)
                self.total_swaps += 1
                return self._active_plugs[sid], (time.perf_counter() - t0) * 1000.0
            if sid in self._active_dbs:
                self._active_dbs.move_to_end(sid)
                self.total_swaps += 1
                return self._active_dbs[sid], (time.perf_counter() - t0) * 1000.0
            fut = self._prefetch_futures.get(sid)

        if fut is not None:
            fut.result(timeout=10.0)

        with self._lock:
            pref = self._prefetch_ready.pop(sid, None)
            if pref is not None and not pref.is_closed:
                kind = pref.header.kind
                target_map = self._active_plugs if kind == ARKHAL_KIND_ARKPLUG else self._active_dbs
                max_cap = self.max_active_plugs if kind == ARKHAL_KIND_ARKPLUG else self.max_active_dbs
                while len(target_map) >= max_cap and target_map:
                    _, old = target_map.popitem(last=False)
                    old.close()
                    self.evictions += 1
                target_map[sid] = pref
                self._update_peak_locked()
                self.prefetch_hits += 1
                self.total_swaps += 1
                return pref, (time.perf_counter() - t0) * 1000.0

            p, kind, pay_nb = self._catalog[sid]
            if pay_nb > self.arena_budget_bytes:
                raise ValueError(f"Slot {sid} ({pay_nb} B) exceeds arena budget ({self.arena_budget_bytes} B)")
            self._evict_for_incoming_locked(pay_nb, target_kind=kind, for_prefetch=False)

        slot = MappedArkSlot(sid, p, verify_checksum=verify_checksum, touch_pages=touch_pages)
        with self._lock:
            self._evict_for_incoming_locked(slot.mapped_bytes, target_kind=slot.header.kind, for_prefetch=False)
            target_map = self._active_plugs if slot.header.kind == ARKHAL_KIND_ARKPLUG else self._active_dbs
            target_map[sid] = slot
            self._update_peak_locked()
            self.total_swaps += 1
        return slot, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for d in (self._prefetch_ready, self._active_plugs, self._active_dbs):
                while d:
                    _, s = d.popitem(last=False)
                    s.close()


# ==============================================================================
# Portable C11 4-Function `extern "C"` `Arkon-HAL` Shared-Library Kernel
# ==============================================================================
ARKON_HAL_C11_SOURCE = r"""
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
  #define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(_WIN32)
  #define ARKON_API __declspec(dllexport)
#else
  #define ARKON_API __attribute__((visibility("default")))
#endif

#define ARKON_MAX_SLOTS 4096

typedef struct {
    int32_t active_rows;
    int32_t total_rows;
    int32_t skipped_rows;
    int32_t used_delta_cache;
    int32_t did_refresh;
    int32_t pad0;
    int64_t bytes_read_wval;
} ArkonHalStepStats;

typedef struct {
    int initialized;
    int d_model;
    int d_ffn;
    int quant_mode; /* 0 = FP32, 1 = INT8 + float32 scale[d_model] */
    const void* w_val;
    const float* w_scale;

    int miss_rank;
    const float* mb_fv;
    int plug_rank;
    const uint16_t* plug_pfv_fp16;
    float plug_gate;

    float* y_cache;     /* 64B-aligned [d_model] (16 KiB/layer -> 512 KiB across 32 layers) */
    float* z_cache;     /* 64B-aligned [d_ffn] */
    float* z_scratch;   /* 64B-aligned [d_ffn] */
    int32_t* idx_a;     /* [d_ffn] */
    int32_t* idx_b;     /* [d_ffn] */
    int64_t step_count;

    const void* bound_arkdb_ptr;
    size_t bound_arkdb_nbytes;
} ArkonLayerCtx;

static ArkonLayerCtx g_layers[ARKON_MAX_SLOTS];

static void* alloc_aligned64(size_t nbytes) {
    size_t sz = (nbytes + 63u) & ~((size_t)63u);
    if (sz == 0) sz = 64u;
#if defined(_WIN32)
    return _aligned_malloc(sz, 64u);
#else
    void* p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
#endif
}

static void free_aligned64(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

/* 1. hal_load_base */
ARKON_API int hal_load_base(
    int layer_id,
    int d_model,
    int d_ffn,
    const void* w_val_aligned64,
    const float* w_scale_or_null,
    int quant_mode
) {
    if (layer_id < 0 || layer_id >= ARKON_MAX_SLOTS) return -1;
    if (d_model <= 0 || d_ffn <= 0 || !w_val_aligned64) return -2;
    if (((uintptr_t)w_val_aligned64 % 64u) != 0u) return -3;
    if (quant_mode == 1 && !w_scale_or_null) return -4;

    ArkonLayerCtx* ctx = &g_layers[layer_id];
    if (ctx->initialized) {
        free_aligned64(ctx->y_cache);
        free_aligned64(ctx->z_cache);
        free_aligned64(ctx->z_scratch);
        free_aligned64(ctx->idx_a);
        free_aligned64(ctx->idx_b);
        memset(ctx, 0, sizeof(*ctx));
    }

    ctx->d_model = d_model;
    ctx->d_ffn = d_ffn;
    ctx->quant_mode = quant_mode;
    ctx->w_val = w_val_aligned64;
    ctx->w_scale = w_scale_or_null;
    ctx->y_cache = (float*)alloc_aligned64((size_t)d_model * sizeof(float));
    ctx->z_cache = (float*)alloc_aligned64((size_t)d_ffn * sizeof(float));
    ctx->z_scratch = (float*)alloc_aligned64((size_t)d_ffn * sizeof(float));
    ctx->idx_a = (int32_t*)alloc_aligned64((size_t)d_ffn * sizeof(int32_t));
    ctx->idx_b = (int32_t*)alloc_aligned64((size_t)d_ffn * sizeof(int32_t));
    if (!ctx->y_cache || !ctx->z_cache || !ctx->z_scratch || !ctx->idx_a || !ctx->idx_b) return -5;

    memset(ctx->y_cache, 0, (size_t)d_model * sizeof(float));
    memset(ctx->z_cache, 0, (size_t)d_ffn * sizeof(float));
    ctx->step_count = 0;
    ctx->initialized = 1;
    return 0;
}

/* 2. hal_bind_adapter */
ARKON_API int hal_bind_adapter(
    int layer_id,
    int miss_rank,
    const float* mb_fv_or_null,
    int plug_rank,
    const uint16_t* plug_pfv_fp16_or_null,
    float plug_gate
) {
    if (layer_id < 0 || layer_id >= ARKON_MAX_SLOTS) return -1;
    ArkonLayerCtx* ctx = &g_layers[layer_id];
    if (!ctx->initialized) return -2;
    if (plug_pfv_fp16_or_null && (((uintptr_t)plug_pfv_fp16_or_null % 64u) != 0u)) return -3;

    ctx->miss_rank = (mb_fv_or_null && miss_rank > 0) ? miss_rank : 0;
    ctx->mb_fv = mb_fv_or_null;
    ctx->plug_rank = (plug_pfv_fp16_or_null && plug_rank > 0) ? plug_rank : 0;
    ctx->plug_pfv_fp16 = plug_pfv_fp16_or_null;
    ctx->plug_gate = plug_gate;
    return 0;
}

static inline void accum_row_fp32(float* __restrict__ dst, const float* __restrict__ w_row, float coeff, int D) {
    for (int j = 0; j < D; ++j) {
        dst[j] += coeff * w_row[j];
    }
}

static inline void accum_row_i8(float* __restrict__ dst, const int8_t* __restrict__ w_row, float coeff, int D) {
    for (int j = 0; j < D; ++j) {
        dst[j] += coeff * (float)w_row[j];
    }
}

/* 3. hal_step */
ARKON_API int hal_step(
    int layer_id,
    const float* k_pre_or_z,
    int input_is_z,
    float* y_out,
    int skip_mode,
    float tau_delta,
    int k_refresh,
    ArkonHalStepStats* stats_out
) {
    if (layer_id < 0 || layer_id >= ARKON_MAX_SLOTS) return -1;
    ArkonLayerCtx* ctx = &g_layers[layer_id];
    if (!ctx->initialized || !k_pre_or_z || !y_out) return -2;

    const int D = ctx->d_model;
    const int F = ctx->d_ffn;
    float* __restrict__ z = ctx->z_scratch;

    double sq_sum = 0.0;
    if (input_is_z) {
        for (int i = 0; i < F; ++i) {
            float v = k_pre_or_z[i];
            float zi = (v > 0.0f) ? v : 0.0f;
            z[i] = zi;
            sq_sum += (double)zi * (double)zi;
        }
    } else {
        for (int i = 0; i < F; ++i) {
            float v = k_pre_or_z[i];
            if (v <= 0.0f) {
                z[i] = 0.0f;
            } else {
                if (v > 250.0f) v = 250.0f;
                float zi = v * v;
                z[i] = zi;
                sq_sum += (double)zi * (double)zi;
            }
        }
    }

    int32_t active_rows = 0;
    int32_t used_delta = 0;
    int32_t did_refresh = 0;
    float* __restrict__ y_raw = ctx->y_cache;

    if (skip_mode == 0) {
        /* Dense baseline */
        memset(y_raw, 0, (size_t)D * sizeof(float));
        if (ctx->quant_mode == 0) {
            const float* W = (const float*)ctx->w_val;
            for (int i = 0; i < F; ++i) {
                accum_row_fp32(y_raw, W + (size_t)i * (size_t)D, z[i], D);
            }
        } else {
            const int8_t* W = (const int8_t*)ctx->w_val;
            for (int i = 0; i < F; ++i) {
                accum_row_i8(y_raw, W + (size_t)i * (size_t)D, z[i], D);
            }
        }
        memcpy(ctx->z_cache, z, (size_t)F * sizeof(float));
        active_rows = F;
        did_refresh = 1;
    } else if (skip_mode == 1 || tau_delta <= 0.0f || (k_refresh > 0 && (ctx->step_count % (int64_t)k_refresh) == 0)) {
        /* Mode A: Exact ReLU^2 Zero-Skip (or periodic DeltaRNN zero-drift refresh) */
        memset(y_raw, 0, (size_t)D * sizeof(float));
        int32_t nnz = 0;
        for (int i = 0; i < F; ++i) {
            if (z[i] != 0.0f) ctx->idx_a[nnz++] = i;
        }
        if (ctx->quant_mode == 0) {
            const float* W = (const float*)ctx->w_val;
            for (int k = 0; k < nnz; ++k) {
                int i = ctx->idx_a[k];
                accum_row_fp32(y_raw, W + (size_t)i * (size_t)D, z[i], D);
            }
        } else {
            const int8_t* W = (const int8_t*)ctx->w_val;
            for (int k = 0; k < nnz; ++k) {
                int i = ctx->idx_a[k];
                accum_row_i8(y_raw, W + (size_t)i * (size_t)D, z[i], D);
            }
        }
        memcpy(ctx->z_cache, z, (size_t)F * sizeof(float));
        active_rows = nnz;
        did_refresh = 1;
    } else {
        /* Mode B: DeltaRNN Cached State-Delta Zero-Skip */
        float rms_z = (float)sqrt(sq_sum / (double)F);
        float theta = tau_delta * rms_z;
        int32_t nnz_delta = 0;
        int32_t nnz_direct = 0;
        float* __restrict__ zc = ctx->z_cache;
        for (int i = 0; i < F; ++i) {
            float zi = z[i];
            float df = zi - zc[i];
            if (df < 0.0f) df = -df;
            if (df > theta) ctx->idx_a[nnz_delta++] = i;
            if (zi > theta) ctx->idx_b[nnz_direct++] = i;
        }
        if (nnz_delta <= nnz_direct) {
            if (ctx->quant_mode == 0) {
                const float* W = (const float*)ctx->w_val;
                for (int k = 0; k < nnz_delta; ++k) {
                    int i = ctx->idx_a[k];
                    float dz = z[i] - zc[i];
                    zc[i] = z[i];
                    accum_row_fp32(y_raw, W + (size_t)i * (size_t)D, dz, D);
                }
            } else {
                const int8_t* W = (const int8_t*)ctx->w_val;
                for (int k = 0; k < nnz_delta; ++k) {
                    int i = ctx->idx_a[k];
                    float dz = z[i] - zc[i];
                    zc[i] = z[i];
                    accum_row_i8(y_raw, W + (size_t)i * (size_t)D, dz, D);
                }
            }
            active_rows = nnz_delta;
            used_delta = 1;
        } else {
            memset(y_raw, 0, (size_t)D * sizeof(float));
            memset(zc, 0, (size_t)F * sizeof(float));
            if (ctx->quant_mode == 0) {
                const float* W = (const float*)ctx->w_val;
                for (int k = 0; k < nnz_direct; ++k) {
                    int i = ctx->idx_b[k];
                    float zi = z[i];
                    zc[i] = zi;
                    accum_row_fp32(y_raw, W + (size_t)i * (size_t)D, zi, D);
                }
            } else {
                const int8_t* W = (const int8_t*)ctx->w_val;
                for (int k = 0; k < nnz_direct; ++k) {
                    int i = ctx->idx_b[k];
                    float zi = z[i];
                    zc[i] = zi;
                    accum_row_i8(y_raw, W + (size_t)i * (size_t)D, zi, D);
                }
            }
            active_rows = nnz_direct;
            did_refresh = 1;
        }
    }

    ctx->step_count += 1;

    if (ctx->quant_mode == 1) {
        const float* sc = ctx->w_scale;
        for (int j = 0; j < D; ++j) {
            y_out[j] = y_raw[j] * sc[j];
        }
    } else {
        memcpy(y_out, y_raw, (size_t)D * sizeof(float));
    }

    /* Optional low-rank MiSS (r=64) master adapter + mmap-ed .arkplug (r=16, FP16) */
    if (ctx->miss_rank > 0 && ctx->mb_fv && (F % ctx->miss_rank) == 0) {
        const int R = ctx->miss_rank;
        const int G = F / R;
        float xs[256];
        if (R <= 256) {
            memset(xs, 0, (size_t)R * sizeof(float));
            for (int g = 0; g < G; ++g) {
                const float* zg = z + (size_t)g * (size_t)R;
                for (int r = 0; r < R; ++r) xs[r] += zg[r];
            }
            for (int r = 0; r < R; ++r) {
                float xr = xs[r];
                if (xr != 0.0f) accum_row_fp32(y_out, ctx->mb_fv + (size_t)r * (size_t)D, xr, D);
            }
        }
    }

    if (ctx->plug_rank > 0 && ctx->plug_pfv_fp16 && ctx->plug_gate != 0.0f && (F % ctx->plug_rank) == 0) {
        const int PR = ctx->plug_rank;
        const int PG = F / PR;
        float ps[64];
        if (PR <= 64) {
            memset(ps, 0, (size_t)PR * sizeof(float));
            float inv_sqrt_pg = 1.0f / sqrtf((float)PG);
            for (int g = 0; g < PG; ++g) {
                const float* zg = z + (size_t)g * (size_t)PR;
                for (int r = 0; r < PR; ++r) ps[r] += zg[r];
            }
            for (int r = 0; r < PR; ++r) {
                float coeff = ps[r] * inv_sqrt_pg * ctx->plug_gate;
                if (coeff != 0.0f) {
                    const uint16_t* prow = ctx->plug_pfv_fp16 + (size_t)r * (size_t)D;
                    for (int j = 0; j < D; ++j) {
                        y_out[j] += coeff * fp16_to_fp32(prow[j]);
                    }
                }
            }
        }
    }

    if (stats_out) {
        int64_t elem_b = (ctx->quant_mode == 1) ? 1LL : 4LL;
        stats_out->active_rows = active_rows;
        stats_out->total_rows = F;
        stats_out->skipped_rows = F - active_rows;
        stats_out->used_delta_cache = used_delta;
        stats_out->did_refresh = did_refresh;
        stats_out->pad0 = 0;
        stats_out->bytes_read_wval = (int64_t)active_rows * (int64_t)D * elem_b;
    }
    return 0;
}

/* 4. hal_state_op */
ARKON_API int hal_state_op(int op_code, int layer_id, void* buf_aligned64, size_t buf_nbytes) {
    if (op_code == 4) {
        int lo = layer_id;
        int hi = layer_id + (int)buf_nbytes - 1;
        if (lo < 0 || hi >= ARKON_MAX_SLOTS || hi < lo) return -1;
        for (int l = lo; l <= hi; ++l) {
            ArkonLayerCtx* ctx = &g_layers[l];
            if (ctx->initialized) {
                free_aligned64(ctx->y_cache);
                free_aligned64(ctx->z_cache);
                free_aligned64(ctx->z_scratch);
                free_aligned64(ctx->idx_a);
                free_aligned64(ctx->idx_b);
                memset(ctx, 0, sizeof(*ctx));
            }
        }
        return 0;
    }
    if (op_code == 0) {
        /* ARKON_STATE_RESET_DELTA */
        int lo = (layer_id < 0) ? 0 : layer_id;
        int hi = (layer_id < 0) ? (ARKON_MAX_SLOTS - 1) : ((buf_nbytes > 1) ? (layer_id + (int)buf_nbytes - 1) : layer_id);
        if (lo < 0 || hi >= ARKON_MAX_SLOTS) return -1;
        for (int l = lo; l <= hi; ++l) {
            ArkonLayerCtx* ctx = &g_layers[l];
            if (ctx->initialized) {
                memset(ctx->y_cache, 0, (size_t)ctx->d_model * sizeof(float));
                memset(ctx->z_cache, 0, (size_t)ctx->d_ffn * sizeof(float));
                ctx->step_count = 0;
            }
        }
        return 0;
    }
    if (!buf_aligned64 || (((uintptr_t)buf_aligned64 % 64u) != 0u)) return -3;

    if (op_code == 1 || op_code == 2) {
        /* ARKON_STATE_EXPORT_DELTA (1) / ARKON_STATE_IMPORT_DELTA (2) */
        if (layer_id < 0 || layer_id >= ARKON_MAX_SLOTS) return -1;
        ArkonLayerCtx* ctx = &g_layers[layer_id];
        if (!ctx->initialized) return -2;
        size_t need = (size_t)ctx->d_model * sizeof(float);
        if (buf_nbytes < need) return -4;
        if (op_code == 1) {
            memcpy(buf_aligned64, ctx->y_cache, need);
        } else {
            memcpy(ctx->y_cache, buf_aligned64, need);
        }
        return 0;
    }
    if (op_code == 3) {
        /* ARKON_STATE_BIND_ARKDB_MMAP: zero-copy bind 64B-aligned .arkdb WKV-7 state & reset temporal DeltaRNN cache */
        int lo = (layer_id < 0) ? 0 : layer_id;
        int hi = (layer_id < 0) ? (ARKON_MAX_SLOTS - 1) : (layer_id + 63);
        if (hi >= ARKON_MAX_SLOTS) hi = ARKON_MAX_SLOTS - 1;
        if (lo < 0 || buf_nbytes == 0) return -1;
        for (int l = lo; l <= hi; ++l) {
            ArkonLayerCtx* ctx = &g_layers[l];
            ctx->bound_arkdb_ptr = buf_aligned64;
            ctx->bound_arkdb_nbytes = buf_nbytes;
            if (ctx->initialized) {
                memset(ctx->y_cache, 0, (size_t)ctx->d_model * sizeof(float));
                memset(ctx->z_cache, 0, (size_t)ctx->d_ffn * sizeof(float));
                ctx->step_count = 0;
            }
        }
        return 0;
    }
    return -9;
}
"""


class _CStepStats(ctypes.Structure):
    _fields_ = [
        ("active_rows", ctypes.c_int32),
        ("total_rows", ctypes.c_int32),
        ("skipped_rows", ctypes.c_int32),
        ("used_delta_cache", ctypes.c_int32),
        ("did_refresh", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("bytes_read_wval", ctypes.c_int64),
    ]


@dataclasses.dataclass(frozen=True)
class ArkonHalStepStats:
    active_rows: int
    total_rows: int
    skipped_rows: int
    used_delta_cache: bool
    did_refresh: bool
    bytes_read_wval: int
    backend: str

    @property
    def sparsity_pct(self) -> float:
        return 100.0 * float(self.skipped_rows) / max(1, int(self.total_rows))


def compile_arkon_hal_c11_library(force_recompile: bool = False) -> Optional[Tuple[ctypes.CDLL, pathlib.Path, str]]:
    """
    Compiles `ARKON_HAL_C11_SOURCE` into a native shared library via `gcc -O3 -march=native -std=c11 -shared`
    (or `clang` fallback). Returns `(cdll, lib_path, compiler_cmd)` or `None` if no C compiler is present.
    """
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    ext = ".dll" if os.name == "nt" else ".so"
    src_hash = hashlib.sha256(ARKON_HAL_C11_SOURCE.encode("utf-8")).hexdigest()[:12]
    build_dir = pathlib.Path(tempfile.gettempdir()) / f"arkon_hal_c11_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)
    src_p = build_dir / "arkon_hal_cold.c"
    lib_p = build_dir / f"libarkon_hal_cold{ext}"

    if force_recompile or not lib_p.exists():
        src_p.write_text(ARKON_HAL_C11_SOURCE, encoding="utf-8")
        cmd = [cc, "-O3", "-std=c11", "-shared"]
        if os.name != "nt":
            cmd.extend(["-fPIC", "-march=native"])
        cmd.extend([str(src_p), "-o", str(lib_p)])
        if os.name != "nt":
            cmd.append("-lm")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            # Retry without -march=native on cross/virtualized toolchains
            cmd_fb = [x for x in cmd if x != "-march=native"]
            proc = subprocess.run(cmd_fb, capture_output=True, text=True)
            if proc.returncode != 0:
                return None
            cmd = cmd_fb
    else:
        cmd = [cc, "-O3", "-std=c11", "-shared"] + (["-fPIC", "-march=native"] if os.name != "nt" else []) + [str(lib_p)]

    lib = ctypes.CDLL(str(lib_p))
    lib.hal_load_base.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.hal_load_base.restype = ctypes.c_int

    lib.hal_bind_adapter.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_float,
    ]
    lib.hal_bind_adapter.restype = ctypes.c_int

    lib.hal_step.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(_CStepStats),
    ]
    lib.hal_step.restype = ctypes.c_int

    lib.hal_state_op.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.hal_state_op.restype = ctypes.c_int
    return lib, lib_p, " ".join(cmd)


@dataclasses.dataclass
class _NumpyLayerCtx:
    d_model: int
    d_ffn: int
    quant_mode: int
    w_val: np.ndarray
    w_scale: Optional[np.ndarray]
    y_cache: np.ndarray
    z_cache: np.ndarray
    step_count: int = 0
    miss_rank: int = 0
    mb_fv: Optional[np.ndarray] = None
    plug_rank: int = 0
    plug_pfv_fp16: Optional[np.ndarray] = None
    plug_gate: float = 1.0
    bound_arkdb_addr: int = 0
    bound_arkdb_nbytes: int = 0


class ArkonHalColdRuntime:
    """
    Unified Cross-Platform `Arkon-HAL` Cold Edge Runtime wrapping:
      - The 4 `extern "C"` ABI functions (`hal_load_base`, `hal_bind_adapter`, `hal_step`, `hal_state_op`),
        backed by compiled `Portable C11` (`gcc -O3 -march=native`) when available or exact pure-NumPy fallback.
      - An integrated `ArkonMmapArena` (`80.0 MiB` fixed RAM ceiling) for `< 2.0 ms` zero-`pickle` `64B`-aligned
        NVMe hot-swapping of `.arkplug` (`24.0 MiB`) and `.arkdb` (`16.0 MiB`).
    """

    def __init__(
        self,
        *,
        prefer_c11: bool = True,
        arena_budget_bytes: int = DEFAULT_ARENA_BUDGET_BYTES,
        max_active_plugs: int = 2,
        max_active_dbs: int = 1,
        max_prefetch_slots: int = 1,
    ) -> None:
        self.arena = ArkonMmapArena(
            arena_budget_bytes=arena_budget_bytes,
            max_active_plugs=max_active_plugs,
            max_active_dbs=max_active_dbs,
            max_prefetch_slots=max_prefetch_slots,
        )
        self._c_lib: Optional[ctypes.CDLL] = None
        self.c_lib_path: Optional[pathlib.Path] = None
        self.compiler_cmd: str = "pure_numpy_fallback"
        if prefer_c11:
            comp = compile_arkon_hal_c11_library()
            if comp is not None:
                self._c_lib, self.c_lib_path, self.compiler_cmd = comp

        self._instance_id: Optional[int] = None
        self._c_slot_base = 0
        if self._c_lib is not None:
            with _INSTANCE_LOCK:
                self._instance_id = _FREE_INSTANCE_IDS.popleft() if _FREE_INSTANCE_IDS else 0
            self._c_slot_base = int(self._instance_id) * ARKON_MAX_LAYERS

        self._pinned_refs: Dict[int, Dict[str, Any]] = {}
        self._np_layers: Dict[int, _NumpyLayerCtx] = {}
        self._closed = False

    def _c_slot(self, layer_id: int) -> int:
        if not (0 <= int(layer_id) < ARKON_MAX_LAYERS):
            raise ValueError(f"layer_id out of range: {layer_id}")
        return self._c_slot_base + int(layer_id)

    @property
    def backend_name(self) -> str:
        return "c11_native_shared" if self._c_lib is not None else "numpy_fallback"

    def hal_load_base(
        self,
        layer_id: int,
        w_val_aligned64: np.ndarray,
        w_scale: Optional[np.ndarray] = None,
        quant_mode: Optional[int] = None,
    ) -> int:
        """
        C-ABI Function #1 (`hal_load_base`): binds `64B`-aligned `[D_ffn, D]` `W_val` (`FP32` or `INT8`) to `layer_id`.
        """
        if not (0 <= int(layer_id) < ARKON_MAX_LAYERS):
            raise ValueError(f"layer_id out of range: {layer_id}")
        if w_val_aligned64.ndim != 2 or not w_val_aligned64.flags["C_CONTIGUOUS"]:
            raise ValueError("w_val_aligned64 must be a 2D C-contiguous [D_ffn, D] array")
        if not is_aligned64(w_val_aligned64):
            raise ValueError(f"w_val_aligned64 must be 64-byte aligned (got addr={ptr_address(w_val_aligned64)})")

        d_ffn, d_model = int(w_val_aligned64.shape[0]), int(w_val_aligned64.shape[1])
        if quant_mode is None:
            quant_mode = ARKON_QUANT_INT8 if w_val_aligned64.dtype == np.int8 else ARKON_QUANT_FP32
        if quant_mode == ARKON_QUANT_FP32 and w_val_aligned64.dtype != np.float32:
            raise ValueError(f"Expected float32 w_val for quant_mode=0, got {w_val_aligned64.dtype}")
        if quant_mode == ARKON_QUANT_INT8:
            if w_val_aligned64.dtype != np.int8 or w_scale is None:
                raise ValueError("quant_mode=1 requires int8 w_val and float32 w_scale[d_model]")
            w_scale = ensure_aligned64_copy(np.asarray(w_scale, dtype=np.float32).reshape(d_model), dtype=np.float32)

        self._pinned_refs.setdefault(int(layer_id), {})["w_val"] = w_val_aligned64
        self._pinned_refs[int(layer_id)]["w_scale"] = w_scale

        if self._c_lib is not None:
            sc_ptr = w_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if w_scale is not None else None
            rc = int(
                self._c_lib.hal_load_base(
                    self._c_slot(layer_id),
                    d_model,
                    d_ffn,
                    ctypes.c_void_p(ptr_address(w_val_aligned64)),
                    sc_ptr,
                    int(quant_mode),
                )
            )
            if rc != 0:
                raise RuntimeError(f"C11 hal_load_base failed with code {rc}")
            return rc

        self._np_layers[int(layer_id)] = _NumpyLayerCtx(
            d_model=d_model,
            d_ffn=d_ffn,
            quant_mode=int(quant_mode),
            w_val=w_val_aligned64,
            w_scale=w_scale,
            y_cache=alloc_aligned64_array((d_model,), dtype=np.float32, zero=True),
            z_cache=alloc_aligned64_array((d_ffn,), dtype=np.float32, zero=True),
        )
        return 0

    def hal_bind_adapter(
        self,
        layer_id: int,
        mb_fv: Optional[np.ndarray] = None,
        plug_pfv_fp16: Optional[np.ndarray] = None,
        plug_gate: float = 1.0,
    ) -> int:
        """
        C-ABI Function #2 (`hal_bind_adapter`): O(1) pointer swap binding `MiSS (r=64)` and `64B`-aligned `.arkplug` `pfv`.
        """
        lid = int(layer_id)
        miss_r = 0
        mb_c: Optional[np.ndarray] = None
        if mb_fv is not None:
            mb_c = ensure_aligned64_copy(mb_fv, dtype=np.float32)
            miss_r = int(mb_c.shape[0])

        plug_r = 0
        pfv_u16: Optional[np.ndarray] = None
        if plug_pfv_fp16 is not None:
            if plug_pfv_fp16.dtype != np.float16 or not plug_pfv_fp16.flags["C_CONTIGUOUS"]:
                raise ValueError("plug_pfv_fp16 must be C-contiguous float16 [rank, D]")
            if not is_aligned64(plug_pfv_fp16):
                raise ValueError(f"plug_pfv_fp16 must be 64B aligned (got addr={ptr_address(plug_pfv_fp16)})")
            plug_r = int(plug_pfv_fp16.shape[0])
            pfv_u16 = plug_pfv_fp16.view(np.uint16)

        # Keep master MiSS pinned, but avoid pinning `.arkplug` views across evictions when unbound!
        refs = self._pinned_refs.setdefault(lid, {})
        refs["mb_fv"] = mb_c
        if pfv_u16 is not None:
            refs["plug_pfv"] = pfv_u16
        else:
            refs.pop("plug_pfv", None)

        if self._c_lib is not None:
            mb_ptr = mb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if mb_c is not None else None
            pl_ptr = pfv_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if pfv_u16 is not None else None
            rc = int(self._c_lib.hal_bind_adapter(self._c_slot(lid), miss_r, mb_ptr, plug_r, pl_ptr, float(plug_gate)))
            if rc != 0:
                raise RuntimeError(f"C11 hal_bind_adapter failed with code {rc}")
            return rc

        ctx = self._np_layers[lid]
        ctx.miss_rank = miss_r
        ctx.mb_fv = mb_c
        ctx.plug_rank = plug_r
        ctx.plug_pfv_fp16 = plug_pfv_fp16
        ctx.plug_gate = float(plug_gate)
        return 0

    def unbind_all_plugins(self, n_layers: int) -> None:
        """Detaches `.arkplug` mmap views across `0..n_layers-1` so evicted slots can `munmap` cleanly."""
        for lid in range(int(n_layers)):
            if lid in self._pinned_refs:
                mb_cur = self._pinned_refs[lid].get("mb_fv")
                if lid in self._np_layers or self._c_lib is not None:
                    try:
                        self.hal_bind_adapter(lid, mb_fv=mb_cur, plug_pfv_fp16=None, plug_gate=0.0)
                    except Exception:
                        self._pinned_refs[lid].pop("plug_pfv", None)

    def bind_arkplug_slot(
        self,
        slot_id: str,
        path: Optional[str | pathlib.Path] = None,
        *,
        mb_fv_all: Optional[np.ndarray] = None,
        plug_gate: float = 1.0,
        loaded_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[MappedArkSlot, float]:
        """Activates `slot_id` in `ArkonMmapArena` and binds its `64B`-aligned `pfv` slices via `hal_bind_adapter`."""
        t0 = time.perf_counter()
        # Detach any previously bound mmap views before arena eviction closes old slots.
        target_layers = list(loaded_layers) if loaded_layers is not None else sorted(self._pinned_refs.keys())
        for lid in target_layers:
            mb_l = mb_fv_all[lid] if mb_fv_all is not None else self._pinned_refs.get(lid, {}).get("mb_fv")
            self.hal_bind_adapter(lid, mb_fv=mb_l, plug_pfv_fp16=None, plug_gate=0.0)
        slot, _ = self.arena.activate_slot(slot_id, path=path)
        pfv_3d = slot.get_view("pfv")
        for lid in target_layers:
            if lid < pfv_3d.shape[0]:
                mb_l = mb_fv_all[lid] if mb_fv_all is not None else self._pinned_refs.get(lid, {}).get("mb_fv")
                self.hal_bind_adapter(lid, mb_fv=mb_l, plug_pfv_fp16=pfv_3d[lid], plug_gate=plug_gate)
        return slot, (time.perf_counter() - t0) * 1000.0

    def hal_step(
        self,
        layer_id: int,
        k_pre_or_z: np.ndarray,
        *,
        input_is_z: bool = False,
        skip_mode: int = ARKON_HAL_RELU2_EXACT,
        tau_delta: float = 0.0,
        k_refresh: int = 32,
        y_out: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, ArkonHalStepStats]:
        """
        C-ABI Function #3 (`hal_step`): executes 1 `ChannelMix` projection step (`Dense`, `Exact ReLU^2`, or `DeltaRNN`).
        """
        lid = int(layer_id)
        inp = np.ascontiguousarray(k_pre_or_z, dtype=np.float32).reshape(-1)

        if self._c_lib is not None:
            w_ref = self._pinned_refs[lid]["w_val"]
            d_model = int(w_ref.shape[1])
            out = (
                y_out
                if (y_out is not None and y_out.dtype == np.float32 and y_out.flags["C_CONTIGUOUS"])
                else alloc_aligned64_array((d_model,), dtype=np.float32, zero=False)
            )
            cst = _CStepStats()
            rc = int(
                self._c_lib.hal_step(
                    self._c_slot(lid),
                    inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1 if input_is_z else 0,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(skip_mode),
                    float(tau_delta),
                    int(k_refresh),
                    ctypes.byref(cst),
                )
            )
            if rc != 0:
                raise RuntimeError(f"C11 hal_step failed with code {rc}")
            return out, ArkonHalStepStats(
                active_rows=int(cst.active_rows),
                total_rows=int(cst.total_rows),
                skipped_rows=int(cst.skipped_rows),
                used_delta_cache=bool(cst.used_delta_cache),
                did_refresh=bool(cst.did_refresh),
                bytes_read_wval=int(cst.bytes_read_wval),
                backend="c11_native_shared",
            )

        ctx = self._np_layers[lid]
        if inp.shape[0] != ctx.d_ffn:
            raise ValueError(f"Expected length {ctx.d_ffn}, got {inp.shape[0]}")
        if input_is_z:
            z = np.maximum(inp, np.float32(0.0))
        else:
            z = np.square(np.clip(np.maximum(inp, np.float32(0.0)), np.float32(0.0), np.float32(250.0))).astype(np.float32)

        used_delta = False
        did_refresh = False
        if skip_mode == ARKON_HAL_DENSE:
            acc = np.zeros((ctx.d_model,), dtype=np.float32)
            for i in range(ctx.d_ffn):
                acc += np.float32(z[i]) * ctx.w_val[i].astype(np.float32, copy=False)
            np.copyto(ctx.y_cache, acc)
            np.copyto(ctx.z_cache, z)
            active_rows = ctx.d_ffn
            did_refresh = True
        elif skip_mode == ARKON_HAL_RELU2_EXACT or tau_delta <= 0.0 or (k_refresh > 0 and (ctx.step_count % k_refresh) == 0):
            acc = np.zeros((ctx.d_model,), dtype=np.float32)
            nz = np.flatnonzero(z != np.float32(0.0))
            for i in nz:
                acc += np.float32(z[i]) * ctx.w_val[i].astype(np.float32, copy=False)
            np.copyto(ctx.y_cache, acc)
            np.copyto(ctx.z_cache, z)
            active_rows = int(nz.shape[0])
            did_refresh = True
        else:
            rms_z = float(np.sqrt(np.mean(z.astype(np.float64) ** 2)))
            theta = np.float32(float(tau_delta) * rms_z)
            idx_delta = np.flatnonzero(np.abs(z - ctx.z_cache) > theta)
            idx_direct = np.flatnonzero(z > theta)
            if idx_delta.shape[0] <= idx_direct.shape[0]:
                acc = ctx.y_cache
                for i in idx_delta:
                    dz = np.float32(z[i] - ctx.z_cache[i])
                    ctx.z_cache[i] = z[i]
                    acc += dz * ctx.w_val[i].astype(np.float32, copy=False)
                active_rows = int(idx_delta.shape[0])
                used_delta = True
            else:
                acc = np.zeros((ctx.d_model,), dtype=np.float32)
                ctx.z_cache.fill(0.0)
                for i in idx_direct:
                    zi = np.float32(z[i])
                    ctx.z_cache[i] = zi
                    acc += zi * ctx.w_val[i].astype(np.float32, copy=False)
                np.copyto(ctx.y_cache, acc)
                active_rows = int(idx_direct.shape[0])
                did_refresh = True

        ctx.step_count += 1
        out = y_out if (y_out is not None and y_out.dtype == np.float32) else np.empty((ctx.d_model,), dtype=np.float32)
        if ctx.quant_mode == ARKON_QUANT_INT8 and ctx.w_scale is not None:
            np.multiply(ctx.y_cache, ctx.w_scale, out=out)
        else:
            np.copyto(out, ctx.y_cache)

        if ctx.miss_rank > 0 and ctx.mb_fv is not None and (ctx.d_ffn % ctx.miss_rank) == 0:
            xs = np.sum(z.reshape(ctx.d_ffn // ctx.miss_rank, ctx.miss_rank), axis=0, dtype=np.float32)
            out += xs @ ctx.mb_fv
        if ctx.plug_rank > 0 and ctx.plug_pfv_fp16 is not None and ctx.plug_gate != 0.0 and (ctx.d_ffn % ctx.plug_rank) == 0:
            pg = ctx.d_ffn // ctx.plug_rank
            ps = np.sum(z.reshape(pg, ctx.plug_rank), axis=0, dtype=np.float32) * np.float32(1.0 / np.sqrt(float(pg)))
            out += np.float32(ctx.plug_gate) * (ps @ ctx.plug_pfv_fp16.astype(np.float32))

        elem_b = 1 if ctx.quant_mode == ARKON_QUANT_INT8 else 4
        return out, ArkonHalStepStats(
            active_rows=active_rows,
            total_rows=ctx.d_ffn,
            skipped_rows=ctx.d_ffn - active_rows,
            used_delta_cache=used_delta,
            did_refresh=did_refresh,
            bytes_read_wval=int(active_rows) * int(ctx.d_model) * elem_b,
            backend="numpy_fallback",
        )

    def hal_state_op(
        self,
        op_code: int,
        layer_id: int = -1,
        buf_aligned64: Optional[np.ndarray] = None,
    ) -> int:
        """
        C-ABI Function #4 (`hal_state_op`): resets/exports/imports `DeltaRNN` caches or zero-copy binds `64B`-aligned `.arkdb`.
        """
        op = int(op_code)
        lid = int(layer_id)
        ptr_v = 0
        nb = 0
        if op != ARKON_STATE_RESET_DELTA:
            if buf_aligned64 is None or not is_aligned64(buf_aligned64):
                raise ValueError("hal_state_op requires a 64-byte aligned buffer for export/import/bind")
            ptr_v = ptr_address(buf_aligned64)
            nb = int(buf_aligned64.nbytes)

        if self._c_lib is not None:
            if op == ARKON_STATE_RESET_DELTA:
                c_lid = self._c_slot_base if lid < 0 else self._c_slot(lid)
                c_nb = ARKON_MAX_LAYERS if lid < 0 else 1
                rc = int(self._c_lib.hal_state_op(op, c_lid, ctypes.c_void_p(0), ctypes.c_size_t(c_nb)))
            elif op == ARKON_STATE_BIND_ARKDB_MMAP:
                c_lid = self._c_slot_base if lid < 0 else self._c_slot(lid)
                rc = int(self._c_lib.hal_state_op(op, c_lid, ctypes.c_void_p(ptr_v), ctypes.c_size_t(nb)))
            else:
                rc = int(self._c_lib.hal_state_op(op, self._c_slot(lid), ctypes.c_void_p(ptr_v), ctypes.c_size_t(nb)))
            if rc != 0:
                raise RuntimeError(f"C11 hal_state_op(op={op}) failed with code {rc}")
            return rc

        if op == ARKON_STATE_RESET_DELTA:
            targets = list(self._np_layers.keys()) if lid < 0 else [lid]
            for l_i in targets:
                ctx = self._np_layers[l_i]
                ctx.y_cache.fill(0.0)
                ctx.z_cache.fill(0.0)
                ctx.step_count = 0
            return 0
        if op in (ARKON_STATE_EXPORT_DELTA, ARKON_STATE_IMPORT_DELTA):
            ctx = self._np_layers[lid]
            assert buf_aligned64 is not None
            flat = buf_aligned64.view(np.uint8)[: ctx.y_cache.nbytes].view(np.float32)
            if op == ARKON_STATE_EXPORT_DELTA:
                np.copyto(flat, ctx.y_cache)
            else:
                np.copyto(ctx.y_cache, flat)
            return 0
        if op == ARKON_STATE_BIND_ARKDB_MMAP:
            targets = list(self._np_layers.keys()) if lid < 0 else [lid]
            for l_i in targets:
                ctx = self._np_layers[l_i]
                ctx.bound_arkdb_addr = ptr_v
                ctx.bound_arkdb_nbytes = nb
                ctx.y_cache.fill(0.0)
                ctx.z_cache.fill(0.0)
                ctx.step_count = 0
            return 0
        raise ValueError(f"Unsupported hal_state_op op_code={op}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.unbind_all_plugins(ARKON_MAX_LAYERS)
        if self._c_lib is not None and self._instance_id is not None:
            try:
                self._c_lib.hal_state_op(
                    ARKON_STATE_RELEASE_SLOTS,
                    self._c_slot_base,
                    ctypes.c_void_p(0),
                    ctypes.c_size_t(ARKON_MAX_LAYERS),
                )
            finally:
                with _INSTANCE_LOCK:
                    _FREE_INSTANCE_IDS.append(self._instance_id)
                self._instance_id = None
        self.arena.close()
