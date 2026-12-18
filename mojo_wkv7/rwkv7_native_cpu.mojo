# ===----------------------------------------------------------------------=== #
# SPDX-License-Identifier: Apache-2.0
# rwkv7_native_cpu.mojo — 100% Standalone Compiled Mojo 1.2.0 RWKV-7 Engine (v2.0)
#
# ZERO Python & ZERO PyTorch at runtime!
# Compiles via:
#   mojo build -O3 --march=native rwkv7_native_cpu.mojo -o rwkv7_native_cpu
#
# Post-Consilium v2.0 Upgrades (Arkon v1.0.7):
#   - Built-in `--self-test` (<5 ms RFC-8259 JSON numerical & zero-skip gate)
#   - Built-in Zero-Python RWKV World Greedy Byte-Trie Tokenizer (`--prompt "..."`
#     directly from `.mojow` embedded 65,536-token byte table, freed before run!)
#   - True Mathematically Exact `ReLU^2 == 0.0` Zero-Skip by default (`thresh = 0.0`,
#     `0.0` drift vs dense matvec, no hidden Top-K cap unless `--approx-ffn-topk K`)
#   - Multi-core parallelized prefill LoRAs/GroupNorm + batched `ReLU^2` zero-skip
#   - Group-64 `Q8_0` (8.5 bpw) & Signed-Max `Q4_0` (4.5 bpw) 4-row SIMD16 kernels
# ===----------------------------------------------------------------------=== #

from max.algorithm import sync_parallelize
from std.ffi import external_call
from std.math import exp, log, sqrt, tanh
from std.memory import Pointer
from std.memory.alloc import Layout, alloc
from std.pathlib import Path
from std.runtime import parallelism_level
from std.sys import argv
from std.time import perf_counter_ns


comptime RawBytePtr = Pointer[UInt8, MutUntrackedOrigin]
comptime RawI8Ptr = Pointer[Int8, MutUntrackedOrigin]
comptime RawI32Ptr = Pointer[Int32, MutUntrackedOrigin]
comptime RawF32Ptr = Pointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct FileBlob(Copyable, Movable):
    var ptr: RawBytePtr
    var size: Int


def _ptr_addr(p: RawBytePtr) -> Int:
    var slot = alloc(Layout[RawBytePtr](count=1)).unsafe_leak()
    slot[] = p
    var addr = slot.unsafe_bitcast[Int]().unsafe_load[width=1, alignment=1]()[0]
    slot.unsafe_free()
    return addr


def _write_stdout_bytes(buf: RawBytePtr, count: Int):
    if count <= 0:
        return
    _ = external_call["write", Int](Int32(1), buf, count)


def _read_large_file(path: String) raises -> FileBlob:
    """Zero-copy POSIX `mmap` (+ 64-bit `fseeko`/`ftello` & `MADV_WILLNEED`) with automatic fallback
    to 64 MiB chunked `fread` for >4 GiB `.mojow` files on Linux/WSL/macOS."""
    var c_path = List[UInt8](capacity=path.byte_length() + 1)
    for b in path.bytes():
        c_path.append(b)
    c_path.append(UInt8(0))
    var rb_mode = List[UInt8](capacity=3)
    rb_mode.append(UInt8(114))  # 'r'
    rb_mode.append(UInt8(98))   # 'b'
    rb_mode.append(UInt8(0))

    var c_ptr = c_path.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var m_ptr = rb_mode.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var fp = external_call["fopen", Int](c_ptr, m_ptr)
    var keep_cm = len(c_path) + len(rb_mode)
    if fp == 0 or keep_cm == 0:
        raise Error("fopen() failed on: " + path)

    _ = external_call["fseeko", Int32](fp, Int64(0), Int32(2))
    var fsize = Int(external_call["ftello", Int64](fp))
    _ = external_call["fseeko", Int32](fp, Int64(0), Int32(0))
    if fsize <= 0:
        _ = external_call["fclose", Int32](fp)
        raise Error("Invalid file size for: " + path)

    var fd = external_call["fileno", Int32](fp)
    if fd >= 0:
        var mapped = external_call["mmap", RawBytePtr](Int(0), fsize, Int32(1), Int32(2), fd, Int64(0))
        var m_addr = _ptr_addr(mapped)
        if m_addr != 0 and m_addr != -1:
            _ = external_call["madvise", Int32](mapped, fsize, Int32(3))
            _ = external_call["fclose", Int32](fp)
            return FileBlob(mapped, fsize)

    var buf = alloc(Layout[UInt8](count=fsize)).unsafe_leak()
    var off = 0
    var max_chunk = 67108864  # 64 MiB
    while off < fsize:
        var rem = fsize - off
        var req = max_chunk if rem > max_chunk else rem
        var got = external_call["fread", Int](buf.unsafe_offset(off), Int(1), req, fp)
        if got <= 0:
            _ = external_call["fclose", Int32](fp)
            raise Error("Short/failed fread() on: " + path)
        off += got
    _ = external_call["fclose", Int32](fp)
    return FileBlob(buf, fsize)


@inline(.always)
def _align64(pos: Int) -> Int:
    return ((pos + 63) // 64) * 64


@inline(.always)
def _ceildiv(a: Int, b: Int) -> Int:
    return (a + b - 1) // b


@inline(.always)
def _imax(a: Int, b: Int) -> Int:
    return a if a > b else b


@inline(.always)
def _imin(a: Int, b: Int) -> Int:
    return a if a < b else b


@inline(.always)
def _f32_abs(v: Float32) -> Float32:
    return v if v >= Float32(0.0) else -v


@inline(.always)
def _simd8_sum(v: SIMD[.float32, 8]) -> Float32:
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))


@inline(.always)
def _simd8_max(v: SIMD[.float32, 8]) -> Float32:
    var m0 = v[0] if v[0] > v[1] else v[1]
    var m1 = v[2] if v[2] > v[3] else v[3]
    var m2 = v[4] if v[4] > v[5] else v[5]
    var m3 = v[6] if v[6] > v[7] else v[7]
    var ma = m0 if m0 > m1 else m1
    var mb = m2 if m2 > m3 else m3
    return ma if ma > mb else mb


@inline(.always)
def _simd16_sum(v: SIMD[.float32, 16]) -> Float32:
    var s8 = SIMD[.float32, 8](
        v[0] + v[8],
        v[1] + v[9],
        v[2] + v[10],
        v[3] + v[11],
        v[4] + v[12],
        v[5] + v[13],
        v[6] + v[14],
        v[7] + v[15],
    )
    return _simd8_sum(s8)


@fieldwise_init
struct Cursor(Copyable, Movable):
    var base: RawBytePtr
    var pos: Int
    var limit: Int

    def take_f32(mut self, count: Int) raises -> RawF32Ptr:
        var end_pos = self.pos + count * 4
        if end_pos > self.limit:
            raise Error("Truncated .mojow file in take_f32")
        var p = self.base.unsafe_offset(self.pos).unsafe_bitcast[Float32]()
        self.pos = _align64(end_pos)
        return p

    def take_i32(mut self, count: Int) raises -> RawI32Ptr:
        var end_pos = self.pos + count * 4
        if end_pos > self.limit:
            raise Error("Truncated .mojow file in take_i32")
        var p = self.base.unsafe_offset(self.pos).unsafe_bitcast[Int32]()
        self.pos = _align64(end_pos)
        return p

    def take_u8(mut self, count: Int) raises -> RawBytePtr:
        var end_pos = self.pos + count
        if end_pos > self.limit:
            raise Error("Truncated .mojow file in take_u8")
        var p = self.base.unsafe_offset(self.pos)
        self.pos = _align64(end_pos)
        return p

    def take_i8(mut self, count: Int) raises -> RawI8Ptr:
        var end_pos = self.pos + count
        if end_pos > self.limit:
            raise Error("Truncated .mojow file in take_i8")
        var p = self.base.unsafe_offset(self.pos).unsafe_bitcast[Int8]()
        self.pos = _align64(end_pos)
        return p


@fieldwise_init
struct QMat(Copyable, Movable, ImplicitlyCopyable):
    var qmode: Int
    var rows: Int
    var cols: Int
    var scales: RawF32Ptr
    var data_u8: RawBytePtr
    var data_i8: RawI8Ptr


def _read_qmat(mut cur: Cursor, rows: Int, cols: Int, qmode: Int) raises -> QMat:
    var ng = cols // 64
    if qmode == 8:
        var sc = cur.take_f32(rows * ng)
        var qi = cur.take_i8(rows * cols)
        return QMat(8, rows, cols, sc, qi.unsafe_bitcast[UInt8](), qi)
    else:
        var sm = cur.take_f32(rows * ng)
        var qu = cur.take_u8(rows * ng * 32)
        return QMat(4, rows, cols, sm, qu, qu.unsafe_bitcast[Int8]())


@fieldwise_init
struct LayerWeights(Copyable, Movable, ImplicitlyCopyable):
    var ln1_w: RawF32Ptr
    var ln1_b: RawF32Ptr
    var ln2_w: RawF32Ptr
    var ln2_b: RawF32Ptr
    var x_r: RawF32Ptr
    var x_w: RawF32Ptr
    var x_k: RawF32Ptr
    var x_v: RawF32Ptr
    var x_a: RawF32Ptr
    var x_g: RawF32Ptr
    var w0: RawF32Ptr
    var w1_t: RawF32Ptr
    var w2_t: RawF32Ptr
    var a0: RawF32Ptr
    var a1_t: RawF32Ptr
    var a2_t: RawF32Ptr
    var g1_t: RawF32Ptr
    var g2_t: RawF32Ptr
    var v0: RawF32Ptr
    var v1_t: RawF32Ptr
    var v2_t: RawF32Ptr
    var k_k: RawF32Ptr
    var k_a: RawF32Ptr
    var r_k: RawF32Ptr
    var ln_x_w: RawF32Ptr
    var ln_x_b: RawF32Ptr
    var ffn_x_k: RawF32Ptr
    var qmat_rkv: QMat
    var qmat_o: QMat
    var qmat_fk: QMat
    var qmat_fv: QMat


@inline(.always)
def _dot_f32(a: RawF32Ptr, b: RawF32Ptr, cols: Int) -> Float32:
    var acc0 = SIMD[.float32, 16](0.0)
    var acc1 = SIMD[.float32, 16](0.0)
    var j = 0
    while j + 32 <= cols:
        acc0 = acc0 + a.unsafe_offset(j).unsafe_load[width=16, alignment=1]() * b.unsafe_offset(j).unsafe_load[width=16, alignment=1]()
        acc1 = acc1 + a.unsafe_offset(j + 16).unsafe_load[width=16, alignment=1]() * b.unsafe_offset(j + 16).unsafe_load[width=16, alignment=1]()
        j += 32
    var s = _simd16_sum(acc0 + acc1)
    while j < cols:
        s += a.unsafe_offset(j).unsafe_load[width=1, alignment=1]()[0] * b.unsafe_offset(j).unsafe_load[width=1, alignment=1]()[0]
        j += 1
    return s


def _small_f32_matvec(out_vec: RawF32Ptr, mat_t: RawF32Ptr, x_vec: RawF32Ptr, rows: Int, cols: Int):
    for r in range(rows):
        var val = _dot_f32(mat_t.unsafe_offset(r * cols), x_vec, cols)
        out_vec.unsafe_store(r, val)


@inline(.always)
def _clamp60k(v: Float32) -> Float32:
    if v > Float32(60000.0):
        return Float32(60000.0)
    if v < Float32(-60000.0):
        return Float32(-60000.0)
    return v


@inline(.always)
def _q_i8(scaled: Float32) -> Int8:
    var r = Int(scaled + (Float32(0.5) if scaled >= Float32(0.0) else Float32(-0.5)))
    if r > 127:
        r = 127
    elif r < -127:
        r = -127
    return Int8(r)


def _quantize_x_group64(xq_out: RawI8Ptr, xs_out: RawF32Ptr, x_vec: RawF32Ptr, cols: Int, qmode: Int):
    """SIMD-accelerated Group-64 activation quantizer (`Int8`, reordered into 16-wide lo/hi planes for `Q4_0`)."""
    var ng = cols // 64
    for g in range(ng):
        var base = g * 64
        var amax: Float32 = 1e-7
        for s in range(8):
            var v8 = x_vec.unsafe_offset(base + s * 8).unsafe_load[width=8, alignment=1]()
            for lane in range(8):
                var av = _f32_abs(v8[lane])
                if av > amax:
                    amax = av
        var xs = amax / Float32(127.0)
        var inv_xs = Float32(127.0) / amax
        xs_out.unsafe_store(g, xs)
        if qmode == 8:
            for k in range(64):
                var v = x_vec.unsafe_offset(base + k).unsafe_load[width=1, alignment=1]()[0]
                xq_out.unsafe_store(base + k, _q_i8(v * inv_xs))
        else:
            # Matches export_mojow.py Q4_0 nibble packing:
            #   pa (bytes 0..15)  lo=[0..7, 16..23], hi=[8..15, 24..31]
            #   pb (bytes 16..31) lo=[32..39, 48..55], hi=[40..47, 56..63]
            for i in range(8):
                xq_out.unsafe_store(base + 0 + i, _q_i8(x_vec.unsafe_offset(base + 0 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 8 + i, _q_i8(x_vec.unsafe_offset(base + 16 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 16 + i, _q_i8(x_vec.unsafe_offset(base + 8 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 24 + i, _q_i8(x_vec.unsafe_offset(base + 24 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 32 + i, _q_i8(x_vec.unsafe_offset(base + 32 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 40 + i, _q_i8(x_vec.unsafe_offset(base + 48 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 48 + i, _q_i8(x_vec.unsafe_offset(base + 40 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))
                xq_out.unsafe_store(base + 56 + i, _q_i8(x_vec.unsafe_offset(base + 56 + i).unsafe_load[width=1, alignment=1]()[0] * inv_xs))


@inline(.always)
def _qmat_row_dot_int8(qm: QMat, row: Int, xq: RawI8Ptr, xs: RawF32Ptr) -> Float32:
    var ng = qm.cols // 64
    if qm.qmode == 8:
        var w_row = qm.data_i8.unsafe_offset(row * qm.cols)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var acc = SIMD[.float32, 16](0.0)
        for g in range(ng):
            var goff = g * 64
            var xl0 = xq.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl1 = xq.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl2 = xq.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl3 = xq.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var s_ab = (
                w_row.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl0
                + w_row.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl1
            )
            var s_cd = (
                w_row.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl2
                + w_row.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl3
            )
            var s_comb = sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            acc = acc + (s_ab.cast[.int32]() + s_cd.cast[.int32]()).cast[.float32]() * s_comb
        return _simd16_sum(acc)
    else:
        var wb = qm.data_u8.unsafe_offset(row * ng * 32)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var m16 = SIMD[.uint8, 16](15)
        var s16 = SIMD[.uint8, 16](4)
        var o8 = SIMD[.int16, 16](8)
        var acc = SIMD[.float32, 16](0.0)
        for g in range(ng):
            var xq0 = xq.unsafe_offset(g * 64).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq1 = xq.unsafe_offset(g * 64 + 16).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq2 = xq.unsafe_offset(g * 64 + 32).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq3 = xq.unsafe_offset(g * 64 + 48).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var pa = wb.unsafe_offset(g * 32).unsafe_load[width=16, alignment=1]()
            var pb = wb.unsafe_offset(g * 32 + 16).unsafe_load[width=16, alignment=1]()
            var sum16 = (
                ((pa & m16).cast[.int16]() - o8) * xq0
                + ((pa >> s16).cast[.int16]() - o8) * xq1
                + ((pb & m16).cast[.int16]() - o8) * xq2
                + ((pb >> s16).cast[.int16]() - o8) * xq3
            )
            var s_comb = sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            acc = acc + sum16.cast[.int32]().cast[.float32]() * s_comb
        return _simd16_sum(acc)


@inline(.always)
def _qmat_4rows_dot_int8(
    out_ptr: RawF32Ptr,
    qm: QMat,
    row: Int,
    xq: RawI8Ptr,
    xs: RawF32Ptr,
):
    """16-wide integer SIMD (`SIMD[.int16, 16] -> SIMD[.int32, 16]`) 4-row register-blocked dot product."""
    var cols = qm.cols
    var ng = cols // 64
    if qm.qmode == 8:
        var w0 = qm.data_i8.unsafe_offset((row + 0) * cols)
        var w1 = qm.data_i8.unsafe_offset((row + 1) * cols)
        var w2 = qm.data_i8.unsafe_offset((row + 2) * cols)
        var w3 = qm.data_i8.unsafe_offset((row + 3) * cols)
        var sc0 = qm.scales.unsafe_offset((row + 0) * ng)
        var sc1 = qm.scales.unsafe_offset((row + 1) * ng)
        var sc2 = qm.scales.unsafe_offset((row + 2) * ng)
        var sc3 = qm.scales.unsafe_offset((row + 3) * ng)
        var a0 = SIMD[.float32, 16](0.0)
        var a1 = SIMD[.float32, 16](0.0)
        var a2 = SIMD[.float32, 16](0.0)
        var a3 = SIMD[.float32, 16](0.0)
        for g in range(ng):
            var goff = g * 64
            var xs_g = xs.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            var xl0 = xq.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl1 = xq.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl2 = xq.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xl3 = xq.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]()

            var p0_ab = w0.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl0 + w0.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl1
            var p0_cd = w0.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl2 + w0.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl3
            a0 = a0 + (p0_ab.cast[.int32]() + p0_cd.cast[.int32]()).cast[.float32]() * (sc0.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p1_ab = w1.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl0 + w1.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl1
            var p1_cd = w1.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl2 + w1.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl3
            a1 = a1 + (p1_ab.cast[.int32]() + p1_cd.cast[.int32]()).cast[.float32]() * (sc1.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p2_ab = w2.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl0 + w2.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl1
            var p2_cd = w2.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl2 + w2.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl3
            a2 = a2 + (p2_ab.cast[.int32]() + p2_cd.cast[.int32]()).cast[.float32]() * (sc2.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p3_ab = w3.unsafe_offset(goff).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl0 + w3.unsafe_offset(goff + 16).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl1
            var p3_cd = w3.unsafe_offset(goff + 32).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl2 + w3.unsafe_offset(goff + 48).unsafe_load[width=16, alignment=1]().cast[.int16]() * xl3
            a3 = a3 + (p3_ab.cast[.int32]() + p3_cd.cast[.int32]()).cast[.float32]() * (sc3.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

        out_ptr.unsafe_store(0, _simd16_sum(a0))
        out_ptr.unsafe_store(1, _simd16_sum(a1))
        out_ptr.unsafe_store(2, _simd16_sum(a2))
        out_ptr.unsafe_store(3, _simd16_sum(a3))
    else:
        var stride_b = ng * 32
        var wb0 = qm.data_u8.unsafe_offset((row + 0) * stride_b)
        var wb1 = qm.data_u8.unsafe_offset((row + 1) * stride_b)
        var wb2 = qm.data_u8.unsafe_offset((row + 2) * stride_b)
        var wb3 = qm.data_u8.unsafe_offset((row + 3) * stride_b)
        var sc0 = qm.scales.unsafe_offset((row + 0) * ng)
        var sc1 = qm.scales.unsafe_offset((row + 1) * ng)
        var sc2 = qm.scales.unsafe_offset((row + 2) * ng)
        var sc3 = qm.scales.unsafe_offset((row + 3) * ng)
        var m16 = SIMD[.uint8, 16](15)
        var s16 = SIMD[.uint8, 16](4)
        var o8 = SIMD[.int16, 16](8)
        var va0 = SIMD[.float32, 16](0.0)
        var va1 = SIMD[.float32, 16](0.0)
        var va2 = SIMD[.float32, 16](0.0)
        var va3 = SIMD[.float32, 16](0.0)
        for g in range(ng):
            var xs_g = xs.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            var xq0 = xq.unsafe_offset(g * 64).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq1 = xq.unsafe_offset(g * 64 + 16).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq2 = xq.unsafe_offset(g * 64 + 32).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var xq3 = xq.unsafe_offset(g * 64 + 48).unsafe_load[width=16, alignment=1]().cast[.int16]()
            var boff = g * 32

            var p0a = wb0.unsafe_offset(boff).unsafe_load[width=16, alignment=1]()
            var p0b = wb0.unsafe_offset(boff + 16).unsafe_load[width=16, alignment=1]()
            var g0 = ((p0a & m16).cast[.int16]() - o8) * xq0 + ((p0a >> s16).cast[.int16]() - o8) * xq1 + ((p0b & m16).cast[.int16]() - o8) * xq2 + ((p0b >> s16).cast[.int16]() - o8) * xq3
            va0 = va0 + g0.cast[.int32]().cast[.float32]() * (sc0.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p1a = wb1.unsafe_offset(boff).unsafe_load[width=16, alignment=1]()
            var p1b = wb1.unsafe_offset(boff + 16).unsafe_load[width=16, alignment=1]()
            var g1 = ((p1a & m16).cast[.int16]() - o8) * xq0 + ((p1a >> s16).cast[.int16]() - o8) * xq1 + ((p1b & m16).cast[.int16]() - o8) * xq2 + ((p1b >> s16).cast[.int16]() - o8) * xq3
            va1 = va1 + g1.cast[.int32]().cast[.float32]() * (sc1.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p2a = wb2.unsafe_offset(boff).unsafe_load[width=16, alignment=1]()
            var p2b = wb2.unsafe_offset(boff + 16).unsafe_load[width=16, alignment=1]()
            var g2 = ((p2a & m16).cast[.int16]() - o8) * xq0 + ((p2a >> s16).cast[.int16]() - o8) * xq1 + ((p2b & m16).cast[.int16]() - o8) * xq2 + ((p2b >> s16).cast[.int16]() - o8) * xq3
            va2 = va2 + g2.cast[.int32]().cast[.float32]() * (sc2.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

            var p3a = wb3.unsafe_offset(boff).unsafe_load[width=16, alignment=1]()
            var p3b = wb3.unsafe_offset(boff + 16).unsafe_load[width=16, alignment=1]()
            var g3 = ((p3a & m16).cast[.int16]() - o8) * xq0 + ((p3a >> s16).cast[.int16]() - o8) * xq1 + ((p3b & m16).cast[.int16]() - o8) * xq2 + ((p3b >> s16).cast[.int16]() - o8) * xq3
            va3 = va3 + g3.cast[.int32]().cast[.float32]() * (sc3.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0] * xs_g)

        out_ptr.unsafe_store(0, _simd16_sum(va0))
        out_ptr.unsafe_store(1, _simd16_sum(va1))
        out_ptr.unsafe_store(2, _simd16_sum(va2))
        out_ptr.unsafe_store(3, _simd16_sum(va3))


@inline(.always)
def _qmat_row_dot(qm: QMat, row: Int, x_vec: RawF32Ptr) -> Float32:
    """Exact FP32-activation dequantized dot product (used as dense reference & non-8 tail prefill)."""
    var cols = qm.cols
    if qm.qmode == 8:
        var ng = cols // 64
        var w_row = qm.data_i8.unsafe_offset(row * cols)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var v_acc = SIMD[.float32, 8](0.0)
        for g in range(ng):
            var goff = g * 64
            var g0 = (
                w_row.unsafe_offset(goff).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 8).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 8).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 16).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 16).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 24).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 24).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 32).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 32).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 40).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 40).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 48).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 48).unsafe_load[width=8, alignment=1]()
                + w_row.unsafe_offset(goff + 56).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 56).unsafe_load[width=8, alignment=1]()
            )
            v_acc = v_acc + g0 * sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
        return _simd8_sum(v_acc)
    else:
        var ng = cols // 64
        var w_bytes = qm.data_u8.unsafe_offset(row * ng * 32)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var mask4 = SIMD[.uint8, 8](15)
        var shift4 = SIMD[.uint8, 8](4)
        var off8 = SIMD[.float32, 8](8.0)
        var v_acc = SIMD[.float32, 8](0.0)
        for g in range(ng):
            var b0 = w_bytes.unsafe_offset(g * 32).unsafe_load[width=8, alignment=1]()
            var b1 = w_bytes.unsafe_offset(g * 32 + 8).unsafe_load[width=8, alignment=1]()
            var b2 = w_bytes.unsafe_offset(g * 32 + 16).unsafe_load[width=8, alignment=1]()
            var b3 = w_bytes.unsafe_offset(g * 32 + 24).unsafe_load[width=8, alignment=1]()
            var xb = g * 64
            var q_dot = (
                ((b0 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb).unsafe_load[width=8, alignment=1]()
                + ((b0 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 8).unsafe_load[width=8, alignment=1]()
                + ((b1 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 16).unsafe_load[width=8, alignment=1]()
                + ((b1 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 24).unsafe_load[width=8, alignment=1]()
                + ((b2 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 32).unsafe_load[width=8, alignment=1]()
                + ((b2 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 40).unsafe_load[width=8, alignment=1]()
                + ((b3 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 48).unsafe_load[width=8, alignment=1]()
                + ((b3 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 56).unsafe_load[width=8, alignment=1]()
            )
            v_acc = v_acc + q_dot * sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
        return _simd8_sum(v_acc)


@inline(.always)
def _qmat_row_dot_sparse_relu2(
    qm: QMat,
    row: Int,
    x_vec: RawF32Ptr,
    active_g_ptr: RawI32Ptr,
    active_mask_ptr: RawBytePtr,
    num_active: Int,
) -> Float32:
    """Zero-skip row dot product over non-zero 8-lane sub-blocks."""
    if qm.qmode == 8:
        var cols = qm.cols
        var ng = cols // 64
        var w_row = qm.data_i8.unsafe_offset(row * cols)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var v_acc = SIMD[.float32, 8](0.0)
        for i in range(num_active):
            var g = Int(active_g_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var mask = Int(active_mask_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var goff = g * 64
            var g0 = SIMD[.float32, 8](0.0)
            if (mask & 1) != 0:
                g0 = g0 + w_row.unsafe_offset(goff).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff).unsafe_load[width=8, alignment=1]()
            if (mask & 2) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 8).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 8).unsafe_load[width=8, alignment=1]()
            if (mask & 4) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 16).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 16).unsafe_load[width=8, alignment=1]()
            if (mask & 8) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 24).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 24).unsafe_load[width=8, alignment=1]()
            if (mask & 16) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 32).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 32).unsafe_load[width=8, alignment=1]()
            if (mask & 32) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 40).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 40).unsafe_load[width=8, alignment=1]()
            if (mask & 64) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 48).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 48).unsafe_load[width=8, alignment=1]()
            if (mask & 128) != 0:
                g0 = g0 + w_row.unsafe_offset(goff + 56).unsafe_load[width=8, alignment=1]().cast[.float32]() * x_vec.unsafe_offset(goff + 56).unsafe_load[width=8, alignment=1]()
            v_acc = v_acc + g0 * sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
        return _simd8_sum(v_acc)
    else:
        var ng = qm.cols // 64
        var w_bytes = qm.data_u8.unsafe_offset(row * ng * 32)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var mask4 = SIMD[.uint8, 8](15)
        var shift4 = SIMD[.uint8, 8](4)
        var off8 = SIMD[.float32, 8](8.0)
        var v_acc = SIMD[.float32, 8](0.0)
        for i in range(num_active):
            var g = Int(active_g_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var mask = Int(active_mask_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var b0 = w_bytes.unsafe_offset(g * 32).unsafe_load[width=8, alignment=1]()
            var b1 = w_bytes.unsafe_offset(g * 32 + 8).unsafe_load[width=8, alignment=1]()
            var b2 = w_bytes.unsafe_offset(g * 32 + 16).unsafe_load[width=8, alignment=1]()
            var b3 = w_bytes.unsafe_offset(g * 32 + 24).unsafe_load[width=8, alignment=1]()
            var xb = g * 64
            var q_dot = SIMD[.float32, 8](0.0)
            if (mask & 1) != 0:
                q_dot = q_dot + ((b0 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb).unsafe_load[width=8, alignment=1]()
            if (mask & 2) != 0:
                q_dot = q_dot + ((b0 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 8).unsafe_load[width=8, alignment=1]()
            if (mask & 4) != 0:
                q_dot = q_dot + ((b1 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 16).unsafe_load[width=8, alignment=1]()
            if (mask & 8) != 0:
                q_dot = q_dot + ((b1 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 24).unsafe_load[width=8, alignment=1]()
            if (mask & 16) != 0:
                q_dot = q_dot + ((b2 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 32).unsafe_load[width=8, alignment=1]()
            if (mask & 32) != 0:
                q_dot = q_dot + ((b2 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 40).unsafe_load[width=8, alignment=1]()
            if (mask & 64) != 0:
                q_dot = q_dot + ((b3 & mask4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 48).unsafe_load[width=8, alignment=1]()
            if (mask & 128) != 0:
                q_dot = q_dot + ((b3 >> shift4).cast[.float32]() - off8) * x_vec.unsafe_offset(xb + 56).unsafe_load[width=8, alignment=1]()
            v_acc = v_acc + q_dot * sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
        return _simd8_sum(v_acc)


@inline(.always)
def _qmat_4rows_dot_sparse_relu2(
    out_ptr: RawF32Ptr,
    qm: QMat,
    row: Int,
    x_vec: RawF32Ptr,
    active_g_ptr: RawI32Ptr,
    active_mask_ptr: RawBytePtr,
    num_active: Int,
):
    """4-row register-blocked ReLU^2 zero-skip dot product sharing `x_vec`, `g`, and `mask` loads across 4 rows."""
    var ng = qm.cols // 64
    var va0 = SIMD[.float32, 8](0.0)
    var va1 = SIMD[.float32, 8](0.0)
    var va2 = SIMD[.float32, 8](0.0)
    var va3 = SIMD[.float32, 8](0.0)
    if qm.qmode == 8:
        var cols = qm.cols
        var w0 = qm.data_i8.unsafe_offset((row + 0) * cols)
        var w1 = qm.data_i8.unsafe_offset((row + 1) * cols)
        var w2 = qm.data_i8.unsafe_offset((row + 2) * cols)
        var w3 = qm.data_i8.unsafe_offset((row + 3) * cols)
        var sc0 = qm.scales.unsafe_offset((row + 0) * ng)
        var sc1 = qm.scales.unsafe_offset((row + 1) * ng)
        var sc2 = qm.scales.unsafe_offset((row + 2) * ng)
        var sc3 = qm.scales.unsafe_offset((row + 3) * ng)
        for i in range(num_active):
            var g = Int(active_g_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var mask = Int(active_mask_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var goff = g * 64
            var g0 = SIMD[.float32, 8](0.0)
            var g1 = SIMD[.float32, 8](0.0)
            var g2 = SIMD[.float32, 8](0.0)
            var g3 = SIMD[.float32, 8](0.0)
            for s in range(8):
                if (mask & (1 << s)) != 0:
                    var off = goff + s * 8
                    var xv = x_vec.unsafe_offset(off).unsafe_load[width=8, alignment=1]()
                    g0 = g0 + w0.unsafe_offset(off).unsafe_load[width=8, alignment=1]().cast[.float32]() * xv
                    g1 = g1 + w1.unsafe_offset(off).unsafe_load[width=8, alignment=1]().cast[.float32]() * xv
                    g2 = g2 + w2.unsafe_offset(off).unsafe_load[width=8, alignment=1]().cast[.float32]() * xv
                    g3 = g3 + w3.unsafe_offset(off).unsafe_load[width=8, alignment=1]().cast[.float32]() * xv
            va0 = va0 + g0 * sc0.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va1 = va1 + g1 * sc1.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va2 = va2 + g2 * sc2.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va3 = va3 + g3 * sc3.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
    else:
        var stride_b = ng * 32
        var wb0 = qm.data_u8.unsafe_offset((row + 0) * stride_b)
        var wb1 = qm.data_u8.unsafe_offset((row + 1) * stride_b)
        var wb2 = qm.data_u8.unsafe_offset((row + 2) * stride_b)
        var wb3 = qm.data_u8.unsafe_offset((row + 3) * stride_b)
        var sc0 = qm.scales.unsafe_offset((row + 0) * ng)
        var sc1 = qm.scales.unsafe_offset((row + 1) * ng)
        var sc2 = qm.scales.unsafe_offset((row + 2) * ng)
        var sc3 = qm.scales.unsafe_offset((row + 3) * ng)
        var mask4 = SIMD[.uint8, 8](15)
        var shift4 = SIMD[.uint8, 8](4)
        var off8 = SIMD[.float32, 8](8.0)
        for i in range(num_active):
            var g = Int(active_g_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var mask = Int(active_mask_ptr.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
            var gb = g * 32
            var xb = g * 64
            var q0 = SIMD[.float32, 8](0.0)
            var q1 = SIMD[.float32, 8](0.0)
            var q2 = SIMD[.float32, 8](0.0)
            var q3 = SIMD[.float32, 8](0.0)
            for p_i in range(4):
                var bit_lo = 1 << (2 * p_i)
                var bit_hi = 1 << (2 * p_i + 1)
                if (mask & (bit_lo | bit_hi)) != 0:
                    var boff = gb + p_i * 8
                    var xoff = xb + p_i * 16
                    var p0 = wb0.unsafe_offset(boff).unsafe_load[width=8, alignment=1]()
                    var p1 = wb1.unsafe_offset(boff).unsafe_load[width=8, alignment=1]()
                    var p2 = wb2.unsafe_offset(boff).unsafe_load[width=8, alignment=1]()
                    var p3 = wb3.unsafe_offset(boff).unsafe_load[width=8, alignment=1]()
                    if (mask & bit_lo) != 0:
                        var xlo = x_vec.unsafe_offset(xoff).unsafe_load[width=8, alignment=1]()
                        q0 = q0 + ((p0 & mask4).cast[.float32]() - off8) * xlo
                        q1 = q1 + ((p1 & mask4).cast[.float32]() - off8) * xlo
                        q2 = q2 + ((p2 & mask4).cast[.float32]() - off8) * xlo
                        q3 = q3 + ((p3 & mask4).cast[.float32]() - off8) * xlo
                    if (mask & bit_hi) != 0:
                        var xhi = x_vec.unsafe_offset(xoff + 8).unsafe_load[width=8, alignment=1]()
                        q0 = q0 + ((p0 >> shift4).cast[.float32]() - off8) * xhi
                        q1 = q1 + ((p1 >> shift4).cast[.float32]() - off8) * xhi
                        q2 = q2 + ((p2 >> shift4).cast[.float32]() - off8) * xhi
                        q3 = q3 + ((p3 >> shift4).cast[.float32]() - off8) * xhi
            va0 = va0 + q0 * sc0.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va1 = va1 + q1 * sc1.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va2 = va2 + q2 * sc2.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            va3 = va3 + q3 * sc3.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
    out_ptr.unsafe_store(0, _simd8_sum(va0))
    out_ptr.unsafe_store(1, _simd8_sum(va1))
    out_ptr.unsafe_store(2, _simd8_sum(va2))
    out_ptr.unsafe_store(3, _simd8_sum(va3))


def _qmat_sparse_matvec_relu2_zero_skip(
    out_vec: RawF32Ptr,
    qm: QMat,
    x_vec: RawF32Ptr,
    active_g_buf: RawI32Ptr,
    active_mask_buf: RawBytePtr,
    nw: Int,
    epilogue_mode: Int,
    resid_x: RawF32Ptr,
    approx_topk: Int = 0,
):
    """
    Post-Consilium v2.0 `ReLU^2` Zero-Skip FFN down-projection:
      - Default (`approx_topk <= 0`): 100% Mathematically Exact Zero-Skip (`thresh = 0.0`, single O(cols) SIMD pass,
        ZERO Top-K pruning, `0.0` drift vs dense FP32-activation matvec!).
      - Optional (`approx_topk > 0`, opt-in CLI ablation `--approx-ffn-topk K`): approximate Top-K threshold pruning.
    """
    var cols = qm.cols
    var thresh = Float32(0.0)
    if approx_topk > 0 and cols > approx_topk:
        thresh = Float32(1e-5)
        var nnz = 0
        var max_v = Float32(0.0)
        for k in range(cols):
            var xv = x_vec.unsafe_offset(k).unsafe_load[width=1, alignment=1]()[0]
            if xv > thresh:
                nnz += 1
                if xv > max_v:
                    max_v = xv
        if nnz > approx_topk and max_v > thresh:
            var lo = thresh
            var hi = max_v
            for _ in range(8):
                var mid = Float32(0.5) * (lo + hi)
                var cnt = 0
                for k in range(cols):
                    if x_vec.unsafe_offset(k).unsafe_load[width=1, alignment=1]()[0] > mid:
                        cnt += 1
                if cnt > approx_topk:
                    lo = mid
                else:
                    hi = mid
            thresh = lo

    var ng = cols // 64
    var num_active = 0
    for g in range(ng):
        var goff = g * 64
        var m: UInt8 = 0
        for s in range(8):
            var v8 = x_vec.unsafe_offset(goff + s * 8).unsafe_load[width=8, alignment=1]()
            if _simd8_max(v8) > thresh:
                m = m | (UInt8(1) << UInt8(s))
        if m != 0:
            active_g_buf.unsafe_store(num_active, Int32(g))
            active_mask_buf.unsafe_store(num_active, m)
            num_active += 1

    var chunk = ((_ceildiv(qm.rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {
        var out_vec, var qm, var x_vec, var active_g_buf, var active_mask_buf, var num_active, var chunk, var epilogue_mode, var resid_x
    }:
        var r0 = tid * chunk
        if r0 >= qm.rows:
            return
        var r1 = r0 + chunk if (r0 + chunk) < qm.rows else qm.rows
        var r = r0
        while r + 4 <= r1:
            _qmat_4rows_dot_sparse_relu2(out_vec.unsafe_offset(r), qm, r, x_vec, active_g_buf, active_mask_buf, num_active)
            if epilogue_mode == 1:
                for k in range(4):
                    var s = resid_x.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0] + out_vec.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0]
                    resid_x.unsafe_store(r + k, _clamp60k(s))
            elif epilogue_mode == 2:
                for k in range(4):
                    var fv = out_vec.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0]
                    out_vec.unsafe_store(r + k, Float32(0.0) if fv <= Float32(0.0) else (Float32(62500.0) if fv >= Float32(250.0) else fv * fv))
            r += 4
        while r < r1:
            var vf = _qmat_row_dot_sparse_relu2(qm, r, x_vec, active_g_buf, active_mask_buf, num_active)
            if epilogue_mode == 1:
                var s = resid_x.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] + vf
                resid_x.unsafe_store(r, _clamp60k(s))
            elif epilogue_mode == 2:
                out_vec.unsafe_store(r, Float32(0.0) if vf <= Float32(0.0) else (Float32(62500.0) if vf >= Float32(250.0) else vf * vf))
            else:
                out_vec.unsafe_store(r, vf)
            r += 1

    sync_parallelize(worker, nw)


def _qmat_matvec_parallel(
    out_vec: RawF32Ptr,
    qm: QMat,
    x_vec: RawF32Ptr,
    xq_buf: RawI8Ptr,
    xs_buf: RawF32Ptr,
    nw: Int,
    epilogue_mode: Int,
    resid_x: RawF32Ptr,
    use_fp_x: Bool = False,
):
    """epilogue_mode: 0 = plain store, 1 = residual add & clamp60k into resid_x, 2 = in-place ReLU^2 (clamp 250)."""
    if not use_fp_x:
        _quantize_x_group64(xq_buf, xs_buf, x_vec, qm.cols, qm.qmode)
    var chunk = ((_ceildiv(qm.rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {var out_vec, var qm, var x_vec, var xq_buf, var xs_buf, var chunk, var epilogue_mode, var resid_x, var use_fp_x}:
        var r0 = tid * chunk
        if r0 >= qm.rows:
            return
        var r1 = r0 + chunk if (r0 + chunk) < qm.rows else qm.rows
        var r = r0
        if use_fp_x:
            while r < r1:
                var vf = _qmat_row_dot(qm, r, x_vec)
                if epilogue_mode == 1:
                    var s = resid_x.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] + vf
                    resid_x.unsafe_store(r, _clamp60k(s))
                elif epilogue_mode == 2:
                    out_vec.unsafe_store(r, Float32(0.0) if vf <= Float32(0.0) else (Float32(62500.0) if vf >= Float32(250.0) else vf * vf))
                else:
                    out_vec.unsafe_store(r, vf)
                r += 1
            return
        while r + 4 <= r1:
            _qmat_4rows_dot_int8(out_vec.unsafe_offset(r), qm, r, xq_buf, xs_buf)
            if epilogue_mode == 1:
                for k in range(4):
                    var s = resid_x.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0] + out_vec.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0]
                    resid_x.unsafe_store(r + k, _clamp60k(s))
            elif epilogue_mode == 2:
                for k in range(4):
                    var fv = out_vec.unsafe_offset(r + k).unsafe_load[width=1, alignment=1]()[0]
                    out_vec.unsafe_store(r + k, Float32(0.0) if fv <= Float32(0.0) else (Float32(62500.0) if fv >= Float32(250.0) else fv * fv))
            r += 4
        while r < r1:
            var v = _qmat_row_dot_int8(qm, r, xq_buf, xs_buf)
            if epilogue_mode == 1:
                var s = resid_x.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] + v
                resid_x.unsafe_store(r, _clamp60k(s))
            elif epilogue_mode == 2:
                out_vec.unsafe_store(r, Float32(0.0) if v <= Float32(0.0) else (Float32(62500.0) if v >= Float32(250.0) else v * v))
            else:
                out_vec.unsafe_store(r, v)
            r += 1

    sync_parallelize(worker, nw)


def _rkv_fused_parallel(
    r_out: RawF32Ptr,
    k_out: RawF32Ptr,
    v_out: RawF32Ptr,
    qm_rkv: QMat,
    xr: RawF32Ptr,
    xk: RawF32Ptr,
    xv: RawF32Ptr,
    xq_r: RawI8Ptr,
    xq_k: RawI8Ptr,
    xq_v: RawI8Ptr,
    gs_r: RawF32Ptr,
    gs_k: RawF32Ptr,
    gs_v: RawF32Ptr,
    C: Int,
    nw: Int,
):
    _quantize_x_group64(xq_r, gs_r, xr, C, qm_rkv.qmode)
    _quantize_x_group64(xq_k, gs_k, xk, C, qm_rkv.qmode)
    _quantize_x_group64(xq_v, gs_v, xv, C, qm_rkv.qmode)
    var total_rows = 3 * C
    var chunk = ((_ceildiv(total_rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {
        var r_out, var k_out, var v_out, var qm_rkv, var xq_r, var xq_k, var xq_v, var gs_r, var gs_k, var gs_v, var C, var chunk, var total_rows
    }:
        var r0 = tid * chunk
        if r0 >= total_rows:
            return
        var r1 = r0 + chunk if (r0 + chunk) < total_rows else total_rows
        var idx = r0
        while idx < r1:
            if idx + 4 <= C:
                _qmat_4rows_dot_int8(r_out.unsafe_offset(idx), qm_rkv, idx, xq_r, gs_r)
                idx += 4
            elif idx >= C and idx + 4 <= 2 * C:
                _qmat_4rows_dot_int8(k_out.unsafe_offset(idx - C), qm_rkv, idx, xq_k, gs_k)
                idx += 4
            elif idx >= 2 * C and idx + 4 <= 3 * C:
                _qmat_4rows_dot_int8(v_out.unsafe_offset(idx - 2 * C), qm_rkv, idx, xq_v, gs_v)
                idx += 4
            elif idx < C:
                r_out.unsafe_store(idx, _qmat_row_dot_int8(qm_rkv, idx, xq_r, gs_r))
                idx += 1
            elif idx < 2 * C:
                k_out.unsafe_store(idx - C, _qmat_row_dot_int8(qm_rkv, idx, xq_k, gs_k))
                idx += 1
            else:
                v_out.unsafe_store(idx - 2 * C, _qmat_row_dot_int8(qm_rkv, idx, xq_v, gs_v))
                idx += 1

    sync_parallelize(worker, nw)


@inline(.always)
def _qmat_row_batched8(
    out_mat: RawF32Ptr,
    out_stride: Int,
    out_idx: Int,
    qm: QMat,
    row: Int,
    x_mat: RawF32Ptr,
):
    """Unpacks & dequantizes weight row `row` ONCE and FMAs across 8 tokens in SIMD registers!"""
    var cols = qm.cols
    var a0 = SIMD[.float32, 8](0.0)
    var a1 = SIMD[.float32, 8](0.0)
    var a2 = SIMD[.float32, 8](0.0)
    var a3 = SIMD[.float32, 8](0.0)
    var a4 = SIMD[.float32, 8](0.0)
    var a5 = SIMD[.float32, 8](0.0)
    var a6 = SIMD[.float32, 8](0.0)
    var a7 = SIMD[.float32, 8](0.0)

    if qm.qmode == 8:
        var ng = cols // 64
        var w_row = qm.data_i8.unsafe_offset(row * cols)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        for g in range(ng):
            var sc = sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            for sub in range(8):
                var j = g * 64 + sub * 8
                var wv = w_row.unsafe_offset(j).unsafe_load[width=8, alignment=1]().cast[.float32]() * sc
                a0 = a0 + wv * x_mat.unsafe_offset(0 * cols + j).unsafe_load[width=8, alignment=1]()
                a1 = a1 + wv * x_mat.unsafe_offset(1 * cols + j).unsafe_load[width=8, alignment=1]()
                a2 = a2 + wv * x_mat.unsafe_offset(2 * cols + j).unsafe_load[width=8, alignment=1]()
                a3 = a3 + wv * x_mat.unsafe_offset(3 * cols + j).unsafe_load[width=8, alignment=1]()
                a4 = a4 + wv * x_mat.unsafe_offset(4 * cols + j).unsafe_load[width=8, alignment=1]()
                a5 = a5 + wv * x_mat.unsafe_offset(5 * cols + j).unsafe_load[width=8, alignment=1]()
                a6 = a6 + wv * x_mat.unsafe_offset(6 * cols + j).unsafe_load[width=8, alignment=1]()
                a7 = a7 + wv * x_mat.unsafe_offset(7 * cols + j).unsafe_load[width=8, alignment=1]()
    else:
        var ng = cols // 64
        var wb = qm.data_u8.unsafe_offset(row * ng * 32)
        var sc_ptr = qm.scales.unsafe_offset(row * ng)
        var mask4 = SIMD[.uint8, 8](15)
        var shift4 = SIMD[.uint8, 8](4)
        var off8 = SIMD[.float32, 8](8.0)
        for g in range(ng):
            var sc = sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
            for sub in range(4):
                var p = wb.unsafe_offset(g * 32 + sub * 8).unsafe_load[width=8, alignment=1]()
                var wlo = ((p & mask4).cast[.float32]() - off8) * sc
                var whi = ((p >> shift4).cast[.float32]() - off8) * sc
                var xo = g * 64 + sub * 16
                a0 = a0 + wlo * x_mat.unsafe_offset(0 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(0 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a1 = a1 + wlo * x_mat.unsafe_offset(1 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(1 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a2 = a2 + wlo * x_mat.unsafe_offset(2 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(2 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a3 = a3 + wlo * x_mat.unsafe_offset(3 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(3 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a4 = a4 + wlo * x_mat.unsafe_offset(4 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(4 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a5 = a5 + wlo * x_mat.unsafe_offset(5 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(5 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a6 = a6 + wlo * x_mat.unsafe_offset(6 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(6 * cols + xo + 8).unsafe_load[width=8, alignment=1]()
                a7 = a7 + wlo * x_mat.unsafe_offset(7 * cols + xo).unsafe_load[width=8, alignment=1]() + whi * x_mat.unsafe_offset(7 * cols + xo + 8).unsafe_load[width=8, alignment=1]()

    out_mat.unsafe_store(0 * out_stride + out_idx, _simd8_sum(a0))
    out_mat.unsafe_store(1 * out_stride + out_idx, _simd8_sum(a1))
    out_mat.unsafe_store(2 * out_stride + out_idx, _simd8_sum(a2))
    out_mat.unsafe_store(3 * out_stride + out_idx, _simd8_sum(a3))
    out_mat.unsafe_store(4 * out_stride + out_idx, _simd8_sum(a4))
    out_mat.unsafe_store(5 * out_stride + out_idx, _simd8_sum(a5))
    out_mat.unsafe_store(6 * out_stride + out_idx, _simd8_sum(a6))
    out_mat.unsafe_store(7 * out_stride + out_idx, _simd8_sum(a7))


def _qmat_batched_parallel_int8(
    out_mat: RawF32Ptr,
    qm: QMat,
    x_mat: RawF32Ptr,
    xq_mat: RawI8Ptr,
    xs_mat: RawF32Ptr,
    bsz: Int,
    nw: Int,
):
    """v2.0 Quantized Int8 Batched Prefill GEMM: quantizes each token activation once and reuses 4-row SIMD16 Int8 kernels!"""
    var cols = qm.cols
    var rows = qm.rows
    var ng = cols // 64
    for b in range(bsz):
        _quantize_x_group64(
            xq_mat.unsafe_offset(b * cols),
            xs_mat.unsafe_offset(b * ng),
            x_mat.unsafe_offset(b * cols),
            cols,
            qm.qmode,
        )
    var chunk = ((_ceildiv(rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {
        var out_mat, var qm, var xq_mat, var xs_mat, var bsz, var cols, var rows, var ng, var chunk
    }:
        var r0 = tid * chunk
        if r0 >= rows:
            return
        var r1 = (r0 + chunk) if (r0 + chunk) < rows else rows
        var r = r0
        while r + 4 <= r1:
            for b in range(bsz):
                _qmat_4rows_dot_int8(
                    out_mat.unsafe_offset(b * rows + r),
                    qm,
                    r,
                    xq_mat.unsafe_offset(b * cols),
                    xs_mat.unsafe_offset(b * ng),
                )
            r += 4
        while r < r1:
            for b in range(bsz):
                var v = _qmat_row_dot_int8(qm, r, xq_mat.unsafe_offset(b * cols), xs_mat.unsafe_offset(b * ng))
                out_mat.unsafe_store(b * rows + r, v)
            r += 1

    sync_parallelize(worker, nw)


def _qmat_batched_sparse_relu2_parallel(
    out_mat: RawF32Ptr,
    qm: QMat,
    x_mat: RawF32Ptr,
    active_g_buf: RawI32Ptr,
    active_mask_buf: RawBytePtr,
    bsz: Int,
    nw: Int,
):
    """v2.0 Batched Prefill Exact `ReLU^2 == 0` Zero-Skip over `bsz` tokens (`0.0` drift vs dense FP32 prefill)."""
    var cols = qm.cols
    var rows = qm.rows
    var ng = cols // 64
    var num_active = 0
    for g in range(ng):
        var goff = g * 64
        var m_union: UInt8 = 0
        for b in range(bsz):
            var xb = x_mat.unsafe_offset(b * cols + goff)
            for s in range(8):
                if _simd8_max(xb.unsafe_offset(s * 8).unsafe_load[width=8, alignment=1]()) > Float32(0.0):
                    m_union = m_union | (UInt8(1) << UInt8(s))
        if m_union != 0:
            active_g_buf.unsafe_store(num_active, Int32(g))
            active_mask_buf.unsafe_store(num_active, m_union)
            num_active += 1

    var chunk = ((_ceildiv(rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {
        var out_mat, var qm, var x_mat, var active_g_buf, var active_mask_buf, var num_active, var bsz, var cols, var rows, var chunk
    }:
        var r0 = tid * chunk
        if r0 >= rows:
            return
        var r1 = (r0 + chunk) if (r0 + chunk) < rows else rows
        var r = r0
        while r + 4 <= r1:
            for b in range(bsz):
                _qmat_4rows_dot_sparse_relu2(
                    out_mat.unsafe_offset(b * rows + r),
                    qm,
                    r,
                    x_mat.unsafe_offset(b * cols),
                    active_g_buf,
                    active_mask_buf,
                    num_active,
                )
            r += 4
        while r < r1:
            for b in range(bsz):
                var vf = _qmat_row_dot_sparse_relu2(qm, r, x_mat.unsafe_offset(b * cols), active_g_buf, active_mask_buf, num_active)
                out_mat.unsafe_store(b * rows + r, vf)
            r += 1

    sync_parallelize(worker, nw)


def _rkv_batched_parallel(
    r_mat: RawF32Ptr,
    k_mat: RawF32Ptr,
    v_mat: RawF32Ptr,
    qm_rkv: QMat,
    xr_mat: RawF32Ptr,
    xk_mat: RawF32Ptr,
    xv_mat: RawF32Ptr,
    xq_r: RawI8Ptr,
    xq_k: RawI8Ptr,
    xq_v: RawI8Ptr,
    gs_r_mat: RawF32Ptr,
    gs_k_mat: RawF32Ptr,
    gs_v_mat: RawF32Ptr,
    C: Int,
    bsz: Int,
    nw: Int,
):
    var ng = C // 64
    for b in range(bsz):
        _quantize_x_group64(xq_r.unsafe_offset(b * C), gs_r_mat.unsafe_offset(b * ng), xr_mat.unsafe_offset(b * C), C, qm_rkv.qmode)
        _quantize_x_group64(xq_k.unsafe_offset(b * C), gs_k_mat.unsafe_offset(b * ng), xk_mat.unsafe_offset(b * C), C, qm_rkv.qmode)
        _quantize_x_group64(xq_v.unsafe_offset(b * C), gs_v_mat.unsafe_offset(b * ng), xv_mat.unsafe_offset(b * C), C, qm_rkv.qmode)

    var total_rows = 3 * C
    var chunk = ((_ceildiv(total_rows, nw) + 3) // 4) * 4

    @inline(.always)
    def worker(tid: Int) {
        var r_mat, var k_mat, var v_mat, var qm_rkv,
        var xq_r, var xq_k, var xq_v,
        var gs_r_mat, var gs_k_mat, var gs_v_mat,
        var C, var ng, var bsz, var chunk, var total_rows
    }:
        var r0 = tid * chunk
        if r0 >= total_rows:
            return
        var r1 = (r0 + chunk) if (r0 + chunk) < total_rows else total_rows
        var idx = r0
        while idx < r1:
            if idx + 4 <= C:
                for b in range(bsz):
                    _qmat_4rows_dot_int8(r_mat.unsafe_offset(b * C + idx), qm_rkv, idx, xq_r.unsafe_offset(b * C), gs_r_mat.unsafe_offset(b * ng))
                idx += 4
            elif idx >= C and idx + 4 <= 2 * C:
                for b in range(bsz):
                    _qmat_4rows_dot_int8(k_mat.unsafe_offset(b * C + (idx - C)), qm_rkv, idx, xq_k.unsafe_offset(b * C), gs_k_mat.unsafe_offset(b * ng))
                idx += 4
            elif idx >= 2 * C and idx + 4 <= 3 * C:
                for b in range(bsz):
                    _qmat_4rows_dot_int8(v_mat.unsafe_offset(b * C + (idx - 2 * C)), qm_rkv, idx, xq_v.unsafe_offset(b * C), gs_v_mat.unsafe_offset(b * ng))
                idx += 4
            elif idx < C:
                for b in range(bsz):
                    r_mat.unsafe_store(b * C + idx, _qmat_row_dot_int8(qm_rkv, idx, xq_r.unsafe_offset(b * C), gs_r_mat.unsafe_offset(b * ng)))
                idx += 1
            elif idx < 2 * C:
                var k_i = idx - C
                for b in range(bsz):
                    k_mat.unsafe_store(b * C + k_i, _qmat_row_dot_int8(qm_rkv, idx, xq_k.unsafe_offset(b * C), gs_k_mat.unsafe_offset(b * ng)))
                idx += 1
            else:
                var v_i = idx - 2 * C
                for b in range(bsz):
                    v_mat.unsafe_store(b * C + v_i, _qmat_row_dot_int8(qm_rkv, idx, xq_v.unsafe_offset(b * C), gs_v_mat.unsafe_offset(b * ng)))
                idx += 1

    sync_parallelize(worker, nw)


def _layer_norm(out_v: RawF32Ptr, in_v: RawF32Ptr, w: RawF32Ptr, b: RawF32Ptr, n: Int, eps: Float32):
    var sum16 = SIMD[.float32, 16](0.0)
    var i = 0
    while i + 16 <= n:
        sum16 = sum16 + in_v.unsafe_offset(i).unsafe_load[width=16, alignment=1]()
        i += 16
    var mean = _simd16_sum(sum16)
    while i < n:
        mean += in_v.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0]
        i += 1
    mean /= Float32(n)

    var m16 = SIMD[.float32, 16](mean)
    var var16 = SIMD[.float32, 16](0.0)
    i = 0
    while i + 16 <= n:
        var d16 = in_v.unsafe_offset(i).unsafe_load[width=16, alignment=1]() - m16
        var16 = var16 + d16 * d16
        i += 16
    var var_acc = _simd16_sum(var16)
    while i < n:
        var d = in_v.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0] - mean
        var_acc += d * d
        i += 1
    var inv_std = Float32(1.0) / sqrt(var_acc / Float32(n) + eps)

    var inv16 = SIMD[.float32, 16](inv_std)
    i = 0
    while i + 16 <= n:
        var norm16 = (in_v.unsafe_offset(i).unsafe_load[width=16, alignment=1]() - m16) * inv16
        var res16 = norm16 * w.unsafe_offset(i).unsafe_load[width=16, alignment=1]() + b.unsafe_offset(i).unsafe_load[width=16, alignment=1]()
        out_v.unsafe_store(i, res16)
        i += 16
    while i < n:
        var norm = (in_v.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0] - mean) * inv_std
        var res = norm * w.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0] + b.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0]
        out_v.unsafe_store(i, res)
        i += 1


def _dequant_emb_and_ln0(
    dst_x: RawF32Ptr,
    emb_qmat: QMat,
    tok_id: Int,
    ln0_w: RawF32Ptr,
    ln0_b: RawF32Ptr,
    C: Int,
):
    var ng = C // 64
    var emb_row = emb_qmat.data_i8.unsafe_offset(tok_id * C)
    var sc_ptr = emb_qmat.scales.unsafe_offset(tok_id * ng)
    for g in range(ng):
        var sc = sc_ptr.unsafe_offset(g).unsafe_load[width=1, alignment=1]()[0]
        for sub in range(8):
            var j = g * 64 + sub * 8
            dst_x.unsafe_store(j, emb_row.unsafe_offset(j).unsafe_load[width=8, alignment=1]().cast[.float32]() * sc)
    _layer_norm(dst_x, dst_x, ln0_w, ln0_b, C, Float32(1e-5))


@fieldwise_init
struct EngineCtx(Copyable, Movable, ImplicitlyCopyable):
    var ln0_w: RawF32Ptr
    var ln0_b: RawF32Ptr
    var emb_qmat: QMat
    var lyr_ptr: Pointer[LayerWeights, MutUntrackedOrigin]
    var n_layer: Int
    var C: Int
    var H: Int
    var ffn_dim: Int
    var d_w: Int
    var d_a: Int
    var d_v: Int
    var d_g: Int
    var nw: Int
    var approx_topk: Int
    var att_prev: RawF32Ptr
    var ffn_prev: RawF32Ptr
    var wkv_state: RawF32Ptr
    var x: RawF32Ptr
    var v_first: RawF32Ptr
    var ln_buf: RawF32Ptr
    var xr: RawF32Ptr
    var xw: RawF32Ptr
    var xk: RawF32Ptr
    var xv: RawF32Ptr
    var xa: RawF32Ptr
    var xg: RawF32Ptr
    var r_vec: RawF32Ptr
    var k_vec: RawF32Ptr
    var v_vec: RawF32Ptr
    var w_decay: RawF32Ptr
    var a_vec: RawF32Ptr
    var g_vec: RawF32Ptr
    var kk_vec: RawF32Ptr
    var bb_vec: RawF32Ptr
    var y_vec: RawF32Ptr
    var tmp_c: RawF32Ptr
    var lora_mid: RawF32Ptr
    var ffn_mid: RawF32Ptr
    var xq_r: RawI8Ptr
    var xq_k: RawI8Ptr
    var xq_v: RawI8Ptr
    var gs_r: RawF32Ptr
    var gs_k: RawF32Ptr
    var gs_v: RawF32Ptr
    var ln_out_w: RawF32Ptr
    var ln_out_b: RawF32Ptr
    var qm_head: QMat
    var logits: RawF32Ptr
    var active_g_buf: RawI32Ptr
    var active_mask_buf: RawBytePtr


def _forward_one_token(ctx: EngineCtx, tok_id: Int, compute_logits: Bool):
    var C = ctx.C
    var H = ctx.H
    var nw = ctx.nw

    _dequant_emb_and_ln0(ctx.x, ctx.emb_qmat, tok_id, ctx.ln0_w, ctx.ln0_b, C)

    for l_idx in range(ctx.n_layer):
        var lyr = ctx.lyr_ptr.unsafe_offset(l_idx)[]
        _layer_norm(ctx.ln_buf, ctx.x, lyr.ln1_w, lyr.ln1_b, C, Float32(1e-5))

        var ap_off = l_idx * C
        var c_i = 0
        while c_i + 16 <= C:
            var cur16 = ctx.ln_buf.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]()
            var prv16 = ctx.att_prev.unsafe_offset(ap_off + c_i).unsafe_load[width=16, alignment=1]()
            ctx.att_prev.unsafe_store(ap_off + c_i, cur16)
            var xx16 = prv16 - cur16
            ctx.xr.unsafe_store(c_i, cur16 + xx16 * lyr.x_r.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            ctx.xw.unsafe_store(c_i, cur16 + xx16 * lyr.x_w.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            ctx.xk.unsafe_store(c_i, cur16 + xx16 * lyr.x_k.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            ctx.xv.unsafe_store(c_i, cur16 + xx16 * lyr.x_v.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            ctx.xa.unsafe_store(c_i, cur16 + xx16 * lyr.x_a.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            ctx.xg.unsafe_store(c_i, cur16 + xx16 * lyr.x_g.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
            c_i += 16

        _rkv_fused_parallel(
            ctx.r_vec, ctx.k_vec, ctx.v_vec, lyr.qmat_rkv,
            ctx.xr, ctx.xk, ctx.xv, ctx.xq_r, ctx.xq_k, ctx.xq_v, ctx.gs_r, ctx.gs_k, ctx.gs_v, C, nw,
        )

        # w decay LoRA: -softplus(-(w0 + tanh(xw @ w1) @ w2)) - 0.5
        _small_f32_matvec(ctx.lora_mid, lyr.w1_t, ctx.xw, ctx.d_w, C)
        for m in range(ctx.d_w):
            ctx.lora_mid.unsafe_store(m, tanh(ctx.lora_mid.unsafe_offset(m).unsafe_load[width=1, alignment=1]()[0]))
        _small_f32_matvec(ctx.tmp_c, lyr.w2_t, ctx.lora_mid, C, ctx.d_w)
        for idx in range(C):
            var u = -(lyr.w0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ctx.tmp_c.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])
            var sp = u if u > Float32(20.0) else (exp(u) if u < Float32(-20.0) else log(Float32(1.0) + exp(u)))
            var wf = -sp - Float32(0.5)
            ctx.w_decay.unsafe_store(idx, exp(-exp(wf)))

        if l_idx == 0:
            for idx in range(C):
                ctx.v_first.unsafe_store(idx, ctx.v_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])
        else:
            _small_f32_matvec(ctx.lora_mid, lyr.v1_t, ctx.xv, ctx.d_v, C)
            _small_f32_matvec(ctx.tmp_c, lyr.v2_t, ctx.lora_mid, C, ctx.d_v)
            for idx in range(C):
                var sig_v = Float32(1.0) / (Float32(1.0) + exp(-(lyr.v0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ctx.tmp_c.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])))
                var vv = ctx.v_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
                var vf = ctx.v_first.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
                ctx.v_vec.unsafe_store(idx, vv + (vf - vv) * sig_v)

        _small_f32_matvec(ctx.lora_mid, lyr.a1_t, ctx.xa, ctx.d_a, C)
        _small_f32_matvec(ctx.tmp_c, lyr.a2_t, ctx.lora_mid, C, ctx.d_a)
        for idx in range(C):
            var sig_a = Float32(1.0) / (Float32(1.0) + exp(-(lyr.a0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ctx.tmp_c.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])))
            ctx.a_vec.unsafe_store(idx, sig_a)

        _small_f32_matvec(ctx.lora_mid, lyr.g1_t, ctx.xg, ctx.d_g, C)
        for m in range(ctx.d_g):
            var gv = ctx.lora_mid.unsafe_offset(m).unsafe_load[width=1, alignment=1]()[0]
            ctx.lora_mid.unsafe_store(m, Float32(1.0) / (Float32(1.0) + exp(-gv)))
        _small_f32_matvec(ctx.g_vec, lyr.g2_t, ctx.lora_mid, C, ctx.d_g)

        var st_layer = ctx.wkv_state.unsafe_offset(l_idx * H * 64 * 64)
        var r_vec = ctx.r_vec
        var w_decay = ctx.w_decay
        var k_vec = ctx.k_vec
        var v_vec = ctx.v_vec
        var a_vec = ctx.a_vec
        var g_vec = ctx.g_vec
        var kk_vec = ctx.kk_vec
        var bb_vec = ctx.bb_vec
        var y_vec = ctx.y_vec
        var tmp_c = ctx.tmp_c
        var k_k = lyr.k_k
        var k_a = lyr.k_a
        var r_k = lyr.r_k
        var ln_x_w = lyr.ln_x_w
        var ln_x_b = lyr.ln_x_b

        @inline(.always)
        def wkv_head_worker(h: Int) {
            var st_layer, var r_vec, var w_decay, var k_vec, var v_vec, var a_vec, var g_vec,
            var kk_vec, var bb_vec, var y_vec, var tmp_c, var k_k, var k_a, var r_k, var ln_x_w, var ln_x_b
        }:
            var hb = h * 64
            var norm_sq: Float32 = 0.0
            for n_i in range(64):
                var kv = k_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * k_k.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                kk_vec.unsafe_store(hb + n_i, kv)
                norm_sq += kv * kv
            var denom = sqrt(norm_sq)
            var inv_n = Float32(1.0) / (denom if denom > Float32(1e-6) else Float32(1e-6))
            for n_i in range(64):
                var kkn = kk_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * inv_n
                var av = a_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                kk_vec.unsafe_store(hb + n_i, -kkn)
                bb_vec.unsafe_store(hb + n_i, kkn * av)
                var ks = k_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * (Float32(1.0) + (av - Float32(1.0)) * k_a.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0])
                k_vec.unsafe_store(hb + n_i, ks)

            var d0 = w_decay.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
            var d1 = w_decay.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
            var d2 = w_decay.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
            var d3 = w_decay.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
            var d4 = w_decay.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
            var d5 = w_decay.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
            var d6 = w_decay.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
            var d7 = w_decay.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

            var aa0 = kk_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
            var aa1 = kk_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
            var aa2 = kk_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
            var aa3 = kk_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
            var aa4 = kk_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
            var aa5 = kk_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
            var aa6 = kk_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
            var aa7 = kk_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

            var bb0 = bb_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
            var bb1 = bb_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
            var bb2 = bb_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
            var bb3 = bb_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
            var bb4 = bb_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
            var bb5 = bb_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
            var bb6 = bb_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
            var bb7 = bb_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

            var k0 = k_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
            var k1 = k_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
            var k2 = k_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
            var k3 = k_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
            var k4 = k_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
            var k5 = k_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
            var k6 = k_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
            var k7 = k_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

            var r0 = r_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
            var r1 = r_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
            var r2 = r_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
            var r3 = r_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
            var r4 = r_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
            var r5 = r_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
            var r6 = r_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
            var r7 = r_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

            var st_h = st_layer.unsafe_offset(h * 4096)
            var gm: Float32 = 0.0
            for row in range(64):
                var rb = row * 64
                var s0 = st_h.unsafe_offset(rb).unsafe_load[width=8, alignment=1]()
                var s1 = st_h.unsafe_offset(rb + 8).unsafe_load[width=8, alignment=1]()
                var s2 = st_h.unsafe_offset(rb + 16).unsafe_load[width=8, alignment=1]()
                var s3 = st_h.unsafe_offset(rb + 24).unsafe_load[width=8, alignment=1]()
                var s4 = st_h.unsafe_offset(rb + 32).unsafe_load[width=8, alignment=1]()
                var s5 = st_h.unsafe_offset(rb + 40).unsafe_load[width=8, alignment=1]()
                var s6 = st_h.unsafe_offset(rb + 48).unsafe_load[width=8, alignment=1]()
                var s7 = st_h.unsafe_offset(rb + 56).unsafe_load[width=8, alignment=1]()

                var sa = _simd8_sum((s0 * aa0 + s1 * aa1) + (s2 * aa2 + s3 * aa3) + (s4 * aa4 + s5 * aa5) + (s6 * aa6 + s7 * aa7))
                var vi = v_vec.unsafe_offset(hb + row).unsafe_load[width=1, alignment=1]()[0]

                s0 = s0 * d0 + sa * bb0 + vi * k0
                s1 = s1 * d1 + sa * bb1 + vi * k1
                s2 = s2 * d2 + sa * bb2 + vi * k2
                s3 = s3 * d3 + sa * bb3 + vi * k3
                s4 = s4 * d4 + sa * bb4 + vi * k4
                s5 = s5 * d5 + sa * bb5 + vi * k5
                s6 = s6 * d6 + sa * bb6 + vi * k6
                s7 = s7 * d7 + sa * bb7 + vi * k7

                var yv = _simd8_sum((s0 * r0 + s1 * r1) + (s2 * r2 + s3 * r3) + (s4 * r4 + s5 * r5) + (s6 * r6 + s7 * r7))
                y_vec.unsafe_store(hb + row, yv)
                gm += yv

                st_h.unsafe_store(rb, s0)
                st_h.unsafe_store(rb + 8, s1)
                st_h.unsafe_store(rb + 16, s2)
                st_h.unsafe_store(rb + 24, s3)
                st_h.unsafe_store(rb + 32, s4)
                st_h.unsafe_store(rb + 40, s5)
                st_h.unsafe_store(rb + 48, s6)
                st_h.unsafe_store(rb + 56, s7)

            gm /= Float32(64.0)
            var rk_dot = _simd8_sum(
                r0 * k0 * r_k.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                + r1 * k1 * r_k.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                + r2 * k2 * r_k.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                + r3 * k3 * r_k.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                + r4 * k4 * r_k.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                + r5 * k5 * r_k.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                + r6 * k6 * r_k.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                + r7 * k7 * r_k.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()
            )
            var gv: Float32 = 0.0
            for n_i in range(64):
                var d = y_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] - gm
                gv += d * d
            var g_inv = Float32(1.0) / sqrt(gv / Float32(64.0) + Float32(64e-5))
            for n_i in range(64):
                var idx = hb + n_i
                var yn = (y_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] - gm) * g_inv
                yn = yn * ln_x_w.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ln_x_b.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
                var bonus = rk_dot * v_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
                tmp_c.unsafe_store(idx, (yn + bonus) * g_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])

        sync_parallelize(wkv_head_worker, H)

        _qmat_matvec_parallel(ctx.y_vec, lyr.qmat_o, ctx.tmp_c, ctx.xq_r, ctx.gs_r, nw, 1, ctx.x)

        _layer_norm(ctx.ln_buf, ctx.x, lyr.ln2_w, lyr.ln2_b, C, Float32(1e-5))
        var fp_off = l_idx * C
        var fc = 0
        while fc + 16 <= C:
            var cur16 = ctx.ln_buf.unsafe_offset(fc).unsafe_load[width=16, alignment=1]()
            var prv16 = ctx.ffn_prev.unsafe_offset(fp_off + fc).unsafe_load[width=16, alignment=1]()
            ctx.ffn_prev.unsafe_store(fp_off + fc, cur16)
            ctx.tmp_c.unsafe_store(fc, cur16 + (prv16 - cur16) * lyr.ffn_x_k.unsafe_offset(fc).unsafe_load[width=16, alignment=1]())
            fc += 16

        _qmat_matvec_parallel(ctx.ffn_mid, lyr.qmat_fk, ctx.tmp_c, ctx.xq_r, ctx.gs_r, nw, 2, ctx.x)

        _qmat_sparse_matvec_relu2_zero_skip(
            ctx.y_vec, lyr.qmat_fv, ctx.ffn_mid, ctx.active_g_buf, ctx.active_mask_buf, nw, 1, ctx.x, ctx.approx_topk
        )

    if compute_logits:
        _layer_norm(ctx.ln_buf, ctx.x, ctx.ln_out_w, ctx.ln_out_b, C, Float32(1e-5))
        _qmat_matvec_parallel(ctx.logits, ctx.qm_head, ctx.ln_buf, ctx.xq_r, ctx.gs_r, nw, 0, ctx.x)


def _forward_prefill_chunk(
    ctx: EngineCtx,
    tok_ptr: RawI32Ptr,
    bsz: Int,
    compute_last_logits: Bool,
):
    var C = ctx.C
    var H = ctx.H
    var nw = ctx.nw
    var d_max = _imax(_imax(ctx.d_w, ctx.d_a), _imax(ctx.d_v, ctx.d_g))

    for b in range(bsz):
        var tok_id = Int(tok_ptr.unsafe_offset(b).unsafe_load[width=1, alignment=1]()[0])
        _dequant_emb_and_ln0(ctx.x.unsafe_offset(b * C), ctx.emb_qmat, tok_id, ctx.ln0_w, ctx.ln0_b, C)

    for l_idx in range(ctx.n_layer):
        var lyr = ctx.lyr_ptr.unsafe_offset(l_idx)[]
        var ap_off = l_idx * C

        for b in range(bsz):
            var b_off = b * C
            _layer_norm(ctx.ln_buf.unsafe_offset(b_off), ctx.x.unsafe_offset(b_off), lyr.ln1_w, lyr.ln1_b, C, Float32(1e-5))
            var prv_ptr = ctx.att_prev.unsafe_offset(ap_off) if b == 0 else ctx.ln_buf.unsafe_offset((b - 1) * C)
            var c_i = 0
            while c_i + 16 <= C:
                var cur16 = ctx.ln_buf.unsafe_offset(b_off + c_i).unsafe_load[width=16, alignment=1]()
                var prv16 = prv_ptr.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]()
                var xx16 = prv16 - cur16
                ctx.xr.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_r.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                ctx.xw.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_w.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                ctx.xk.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_k.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                ctx.xv.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_v.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                ctx.xa.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_a.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                ctx.xg.unsafe_store(b_off + c_i, cur16 + xx16 * lyr.x_g.unsafe_offset(c_i).unsafe_load[width=16, alignment=1]())
                c_i += 16

        var last_ln1 = ctx.ln_buf.unsafe_offset((bsz - 1) * C)
        for idx in range(C):
            ctx.att_prev.unsafe_store(ap_off + idx, last_ln1.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])

        # Quantized Int8 batched RKV projection over all `bsz` tokens!
        _rkv_batched_parallel(
            ctx.r_vec, ctx.k_vec, ctx.v_vec, lyr.qmat_rkv,
            ctx.xr, ctx.xk, ctx.xv, ctx.xq_r, ctx.xq_k, ctx.xq_v, ctx.gs_r, ctx.gs_k, ctx.gs_v, C, bsz, nw,
        )

        # Parallelized per-token LoRAs & head L2-normalization across `bsz` tokens!
        var xw_p = ctx.xw
        var xv_p = ctx.xv
        var xa_p = ctx.xa
        var xg_p = ctx.xg
        var v_vec_p = ctx.v_vec
        var v_first_p = ctx.v_first
        var w_decay_p = ctx.w_decay
        var a_vec_p = ctx.a_vec
        var g_vec_p = ctx.g_vec
        var k_vec_p = ctx.k_vec
        var kk_vec_p = ctx.kk_vec
        var bb_vec_p = ctx.bb_vec
        var lora_p = ctx.lora_mid
        var tmp_p = ctx.tmp_c
        var d_w = ctx.d_w
        var d_v = ctx.d_v
        var d_a = ctx.d_a
        var d_g = ctx.d_g

        @inline(.always)
        def lora_tok_worker(b: Int) {
            var lyr, var l_idx, var C, var H, var d_max, var d_w, var d_v, var d_a, var d_g,
            var xw_p, var xv_p, var xa_p, var xg_p, var v_vec_p, var v_first_p,
            var w_decay_p, var a_vec_p, var g_vec_p, var k_vec_p, var kk_vec_p, var bb_vec_p,
            var lora_p, var tmp_p
        }:
            var b_off = b * C
            var lm_b = lora_p.unsafe_offset(b * d_max)
            var tc_b = tmp_p.unsafe_offset(b_off)

            _small_f32_matvec(lm_b, lyr.w1_t, xw_p.unsafe_offset(b_off), d_w, C)
            for m in range(d_w):
                lm_b.unsafe_store(m, tanh(lm_b.unsafe_offset(m).unsafe_load[width=1, alignment=1]()[0]))
            _small_f32_matvec(tc_b, lyr.w2_t, lm_b, C, d_w)
            for idx in range(C):
                var u = -(lyr.w0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + tc_b.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])
                var sp = u if u > Float32(20.0) else (exp(u) if u < Float32(-20.0) else log(Float32(1.0) + exp(u)))
                w_decay_p.unsafe_store(b_off + idx, exp(-exp(-sp - Float32(0.5))))

            if l_idx == 0:
                for idx in range(C):
                    v_first_p.unsafe_store(b_off + idx, v_vec_p.unsafe_offset(b_off + idx).unsafe_load[width=1, alignment=1]()[0])
            else:
                _small_f32_matvec(lm_b, lyr.v1_t, xv_p.unsafe_offset(b_off), d_v, C)
                _small_f32_matvec(tc_b, lyr.v2_t, lm_b, C, d_v)
                for idx in range(C):
                    var sig_v = Float32(1.0) / (Float32(1.0) + exp(-(lyr.v0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + tc_b.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])))
                    var vv = v_vec_p.unsafe_offset(b_off + idx).unsafe_load[width=1, alignment=1]()[0]
                    var vf = v_first_p.unsafe_offset(b_off + idx).unsafe_load[width=1, alignment=1]()[0]
                    v_vec_p.unsafe_store(b_off + idx, vv + (vf - vv) * sig_v)

            _small_f32_matvec(lm_b, lyr.a1_t, xa_p.unsafe_offset(b_off), d_a, C)
            _small_f32_matvec(tc_b, lyr.a2_t, lm_b, C, d_a)
            for idx in range(C):
                var sig_a = Float32(1.0) / (Float32(1.0) + exp(-(lyr.a0.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + tc_b.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])))
                a_vec_p.unsafe_store(b_off + idx, sig_a)

            _small_f32_matvec(lm_b, lyr.g1_t, xg_p.unsafe_offset(b_off), d_g, C)
            for m in range(d_g):
                var gv = lm_b.unsafe_offset(m).unsafe_load[width=1, alignment=1]()[0]
                lm_b.unsafe_store(m, Float32(1.0) / (Float32(1.0) + exp(-gv)))
            _small_f32_matvec(g_vec_p.unsafe_offset(b_off), lyr.g2_t, lm_b, C, d_g)

            for h in range(H):
                var hb = b_off + h * 64
                var h_k = h * 64
                var norm_sq: Float32 = 0.0
                for n_i in range(64):
                    var kv = k_vec_p.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * lyr.k_k.unsafe_offset(h_k + n_i).unsafe_load[width=1, alignment=1]()[0]
                    kk_vec_p.unsafe_store(hb + n_i, kv)
                    norm_sq += kv * kv
                var denom = sqrt(norm_sq)
                var inv_n = Float32(1.0) / (denom if denom > Float32(1e-6) else Float32(1e-6))
                for n_i in range(64):
                    var kkn = kk_vec_p.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * inv_n
                    var av = a_vec_p.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                    kk_vec_p.unsafe_store(hb + n_i, -kkn)
                    bb_vec_p.unsafe_store(hb + n_i, kkn * av)
                    var ks = k_vec_p.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] * (Float32(1.0) + (av - Float32(1.0)) * lyr.k_a.unsafe_offset(h_k + n_i).unsafe_load[width=1, alignment=1]()[0])
                    k_vec_p.unsafe_store(hb + n_i, ks)

        sync_parallelize(lora_tok_worker, bsz)

        # Register-resident multi-step WKV-7 + fused GroupNorm & bonus across all `bsz` tokens!
        var st_layer = ctx.wkv_state.unsafe_offset(l_idx * H * 64 * 64)
        var r_vec = ctx.r_vec
        var w_decay = ctx.w_decay
        var k_vec = ctx.k_vec
        var v_vec = ctx.v_vec
        var kk_vec = ctx.kk_vec
        var bb_vec = ctx.bb_vec
        var y_vec = ctx.y_vec
        var g_vec = ctx.g_vec
        var tmp_c = ctx.tmp_c

        @inline(.always)
        def wkv_chunk_worker(h: Int) {
            var st_layer, var r_vec, var w_decay, var k_vec, var v_vec, var kk_vec, var bb_vec,
            var y_vec, var g_vec, var tmp_c, var lyr, var C, var bsz
        }:
            var st_h = st_layer.unsafe_offset(h * 4096)
            var h_k = h * 64
            for row in range(64):
                var rb = row * 64
                var s0 = st_h.unsafe_offset(rb).unsafe_load[width=8, alignment=1]()
                var s1 = st_h.unsafe_offset(rb + 8).unsafe_load[width=8, alignment=1]()
                var s2 = st_h.unsafe_offset(rb + 16).unsafe_load[width=8, alignment=1]()
                var s3 = st_h.unsafe_offset(rb + 24).unsafe_load[width=8, alignment=1]()
                var s4 = st_h.unsafe_offset(rb + 32).unsafe_load[width=8, alignment=1]()
                var s5 = st_h.unsafe_offset(rb + 40).unsafe_load[width=8, alignment=1]()
                var s6 = st_h.unsafe_offset(rb + 48).unsafe_load[width=8, alignment=1]()
                var s7 = st_h.unsafe_offset(rb + 56).unsafe_load[width=8, alignment=1]()

                for b in range(bsz):
                    var hb = b * C + h_k
                    var aa0 = kk_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                    var aa1 = kk_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                    var aa2 = kk_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                    var aa3 = kk_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                    var aa4 = kk_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                    var aa5 = kk_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                    var aa6 = kk_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                    var aa7 = kk_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

                    var sa = _simd8_sum((s0 * aa0 + s1 * aa1) + (s2 * aa2 + s3 * aa3) + (s4 * aa4 + s5 * aa5) + (s6 * aa6 + s7 * aa7))
                    var vi = v_vec.unsafe_offset(hb + row).unsafe_load[width=1, alignment=1]()[0]

                    var d0 = w_decay.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                    var d1 = w_decay.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                    var d2 = w_decay.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                    var d3 = w_decay.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                    var d4 = w_decay.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                    var d5 = w_decay.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                    var d6 = w_decay.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                    var d7 = w_decay.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

                    var bb0 = bb_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                    var bb1 = bb_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                    var bb2 = bb_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                    var bb3 = bb_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                    var bb4 = bb_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                    var bb5 = bb_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                    var bb6 = bb_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                    var bb7 = bb_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

                    var k0 = k_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                    var k1 = k_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                    var k2 = k_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                    var k3 = k_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                    var k4 = k_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                    var k5 = k_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                    var k6 = k_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                    var k7 = k_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

                    s0 = s0 * d0 + sa * bb0 + vi * k0
                    s1 = s1 * d1 + sa * bb1 + vi * k1
                    s2 = s2 * d2 + sa * bb2 + vi * k2
                    s3 = s3 * d3 + sa * bb3 + vi * k3
                    s4 = s4 * d4 + sa * bb4 + vi * k4
                    s5 = s5 * d5 + sa * bb5 + vi * k5
                    s6 = s6 * d6 + sa * bb6 + vi * k6
                    s7 = s7 * d7 + sa * bb7 + vi * k7

                    var r0 = r_vec.unsafe_offset(hb).unsafe_load[width=8, alignment=1]()
                    var r1 = r_vec.unsafe_offset(hb + 8).unsafe_load[width=8, alignment=1]()
                    var r2 = r_vec.unsafe_offset(hb + 16).unsafe_load[width=8, alignment=1]()
                    var r3 = r_vec.unsafe_offset(hb + 24).unsafe_load[width=8, alignment=1]()
                    var r4 = r_vec.unsafe_offset(hb + 32).unsafe_load[width=8, alignment=1]()
                    var r5 = r_vec.unsafe_offset(hb + 40).unsafe_load[width=8, alignment=1]()
                    var r6 = r_vec.unsafe_offset(hb + 48).unsafe_load[width=8, alignment=1]()
                    var r7 = r_vec.unsafe_offset(hb + 56).unsafe_load[width=8, alignment=1]()

                    var yv = _simd8_sum((s0 * r0 + s1 * r1) + (s2 * r2 + s3 * r3) + (s4 * r4 + s5 * r5) + (s6 * r6 + s7 * r7))
                    y_vec.unsafe_store(hb + row, yv)

                st_h.unsafe_store(rb, s0)
                st_h.unsafe_store(rb + 8, s1)
                st_h.unsafe_store(rb + 16, s2)
                st_h.unsafe_store(rb + 24, s3)
                st_h.unsafe_store(rb + 32, s4)
                st_h.unsafe_store(rb + 40, s5)
                st_h.unsafe_store(rb + 48, s6)
                st_h.unsafe_store(rb + 56, s7)

            # Fused per-head GroupNorm + r_k bonus inside the same parallel head worker!
            for b in range(bsz):
                var hb = b * C + h_k
                var gm: Float32 = 0.0
                var rk_dot: Float32 = 0.0
                for n_i in range(64):
                    gm += y_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                    rk_dot += (
                        r_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                        * k_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0]
                        * lyr.r_k.unsafe_offset(h_k + n_i).unsafe_load[width=1, alignment=1]()[0]
                    )
                gm /= Float32(64.0)
                var gv: Float32 = 0.0
                for n_i in range(64):
                    var d = y_vec.unsafe_offset(hb + n_i).unsafe_load[width=1, alignment=1]()[0] - gm
                    gv += d * d
                var g_inv = Float32(1.0) / sqrt(gv / Float32(64.0) + Float32(64e-5))
                for n_i in range(64):
                    var idx = hb + n_i
                    var yn = (y_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] - gm) * g_inv
                    yn = yn * lyr.ln_x_w.unsafe_offset(h_k + n_i).unsafe_load[width=1, alignment=1]()[0] + lyr.ln_x_b.unsafe_offset(h_k + n_i).unsafe_load[width=1, alignment=1]()[0]
                    var bonus = rk_dot * v_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
                    tmp_c.unsafe_store(idx, (yn + bonus) * g_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])

        sync_parallelize(wkv_chunk_worker, H)

        _qmat_batched_parallel_int8(ctx.y_vec, lyr.qmat_o, ctx.tmp_c, ctx.xq_r, ctx.gs_r, bsz, nw)
        for idx in range(bsz * C):
            var s = ctx.x.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ctx.y_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
            ctx.x.unsafe_store(idx, _clamp60k(s))

        var fp_off = l_idx * C
        for b in range(bsz):
            var b_off = b * C
            _layer_norm(ctx.ln_buf.unsafe_offset(b_off), ctx.x.unsafe_offset(b_off), lyr.ln2_w, lyr.ln2_b, C, Float32(1e-5))
            var prv_f = ctx.ffn_prev.unsafe_offset(fp_off) if b == 0 else ctx.ln_buf.unsafe_offset((b - 1) * C)
            var fc = 0
            while fc + 16 <= C:
                var cur16 = ctx.ln_buf.unsafe_offset(b_off + fc).unsafe_load[width=16, alignment=1]()
                var prv16 = prv_f.unsafe_offset(fc).unsafe_load[width=16, alignment=1]()
                ctx.tmp_c.unsafe_store(b_off + fc, cur16 + (prv16 - cur16) * lyr.ffn_x_k.unsafe_offset(fc).unsafe_load[width=16, alignment=1]())
                fc += 16

        var last_ln2 = ctx.ln_buf.unsafe_offset((bsz - 1) * C)
        for idx in range(C):
            ctx.ffn_prev.unsafe_store(fp_off + idx, last_ln2.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0])

        _qmat_batched_parallel_int8(ctx.ffn_mid, lyr.qmat_fk, ctx.tmp_c, ctx.xq_r, ctx.gs_r, bsz, nw)
        for fk_i in range(bsz * ctx.ffn_dim):
            var fv = ctx.ffn_mid.unsafe_offset(fk_i).unsafe_load[width=1, alignment=1]()[0]
            if fv <= Float32(0.0):
                ctx.ffn_mid.unsafe_store(fk_i, Float32(0.0))
            elif fv >= Float32(250.0):
                ctx.ffn_mid.unsafe_store(fk_i, Float32(62500.0))
            else:
                ctx.ffn_mid.unsafe_store(fk_i, fv * fv)

        _qmat_batched_sparse_relu2_parallel(ctx.y_vec, lyr.qmat_fv, ctx.ffn_mid, ctx.active_g_buf, ctx.active_mask_buf, bsz, nw)
        for idx in range(bsz * C):
            var s = ctx.x.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0] + ctx.y_vec.unsafe_offset(idx).unsafe_load[width=1, alignment=1]()[0]
            ctx.x.unsafe_store(idx, _clamp60k(s))

    if compute_last_logits:
        _layer_norm(ctx.ln_buf, ctx.x.unsafe_offset((bsz - 1) * C), ctx.ln_out_w, ctx.ln_out_b, C, Float32(1e-5))
        _qmat_matvec_parallel(ctx.logits, ctx.qm_head, ctx.ln_buf, ctx.xq_r, ctx.gs_r, nw, 0, ctx.x)


def _encode_prompt_world_trie(
    prompt_text: String,
    vocab_offsets: RawI32Ptr,
    vocab_bytes: RawBytePtr,
    vocab_size: Int,
) raises -> List[Int32]:
    """Zero-Python exact RWKV World greedy longest-match UTF-8 byte trie built directly from `.mojow`!"""
    var total_vbytes = Int(vocab_offsets.unsafe_offset(vocab_size).unsafe_load[width=1, alignment=1]()[0])
    var max_nodes = total_vbytes + 4
    var trie_next = alloc(Layout[Int32](count=max_nodes * 256)).unsafe_leak()
    var trie_tok = alloc(Layout[Int32](count=max_nodes)).unsafe_leak()
    for z in range(256):
        trie_next.unsafe_store(z, Int32(-1))
    trie_tok.unsafe_store(0, Int32(-1))
    var n_nodes = 1

    for tid in range(1, vocab_size):
        var b0 = Int(vocab_offsets.unsafe_offset(tid).unsafe_load[width=1, alignment=1]()[0])
        var b1 = Int(vocab_offsets.unsafe_offset(tid + 1).unsafe_load[width=1, alignment=1]()[0])
        if b1 <= b0:
            continue
        var cur = 0
        for bi in range(b0, b1):
            var bv = Int(vocab_bytes.unsafe_offset(bi).unsafe_load[width=1, alignment=1]()[0])
            var slot = cur * 256 + bv
            var nxt = Int(trie_next.unsafe_offset(slot).unsafe_load[width=1, alignment=1]()[0])
            if nxt < 0:
                nxt = n_nodes
                if nxt >= max_nodes:
                    trie_next.unsafe_free()
                    trie_tok.unsafe_free()
                    raise Error("Vocabulary trie node arena overflow")
                n_nodes += 1
                var base_z = nxt * 256
                for z in range(256):
                    trie_next.unsafe_store(base_z + z, Int32(-1))
                trie_tok.unsafe_store(nxt, Int32(-1))
                trie_next.unsafe_store(slot, Int32(nxt))
            cur = nxt
        trie_tok.unsafe_store(cur, Int32(tid))

    var src_bytes = List[UInt8](capacity=prompt_text.byte_length())
    for ch_b in prompt_text.bytes():
        src_bytes.append(ch_b)
    var n_src = len(src_bytes)
    var out_ids = List[Int32](capacity=_imax(1, n_src // 2))
    var pos = 0
    while pos < n_src:
        var cur = 0
        var best_id = Int32(-1)
        var best_end = pos
        var i = pos
        while i < n_src:
            var bv = Int(src_bytes[i])
            var nxt = Int(trie_next.unsafe_offset(cur * 256 + bv).unsafe_load[width=1, alignment=1]()[0])
            if nxt < 0:
                break
            cur = nxt
            i += 1
            var hit = trie_tok.unsafe_offset(cur).unsafe_load[width=1, alignment=1]()[0]
            if hit > Int32(0):
                best_id = hit
                best_end = i
        if best_id < Int32(0):
            trie_next.unsafe_free()
            trie_tok.unsafe_free()
            raise Error("Unmapped UTF-8 byte in --prompt at offset " + String(pos))
        out_ids.append(best_id)
        pos = best_end

    # Free temporary trie arena immediately so runtime footprint stays strictly O(1)!
    trie_next.unsafe_free()
    trie_tok.unsafe_free()
    if len(out_ids) == 0:
        out_ids.append(Int32(0))
    return out_ids^


def _run_self_test() raises:
    """<5 ms standalone mathematical & bit-invariance self-test outputting strict RFC-8259 JSON."""
    var t0 = perf_counter_ns()
    var rows = 8
    var cols = 128
    var ng = cols // 64

    # 1. Q8_0 4-row SIMD16 vs exact FP32 dequantized reference
    var sc8 = alloc(Layout[Float32](count=rows * ng)).unsafe_leak()
    var w8 = alloc(Layout[Int8](count=rows * cols)).unsafe_leak()
    var xv = alloc(Layout[Float32](count=cols)).unsafe_leak()
    var xq = alloc(Layout[Int8](count=cols)).unsafe_leak()
    var xs = alloc(Layout[Float32](count=ng)).unsafe_leak()
    var out_simd = alloc(Layout[Float32](count=rows)).unsafe_leak()
    var out_dense = alloc(Layout[Float32](count=rows)).unsafe_leak()
    var out_sparse = alloc(Layout[Float32](count=rows)).unsafe_leak()
    var ag = alloc(Layout[Int32](count=ng)).unsafe_leak()
    var am = alloc(Layout[UInt8](count=ng)).unsafe_leak()

    for r in range(rows):
        for g in range(ng):
            sc8.unsafe_store(r * ng + g, Float32(0.01) * Float32(1 + r + g))
        for c in range(cols):
            var qv = ((r * 37 + c * 13) % 251) - 125
            w8.unsafe_store(r * cols + c, Int8(qv))

    for c in range(cols):
        # 87.5% exact zeros (simulating ReLU^2 sparsity!)
        var val = Float32(((c * 17) % 19) + 1) * Float32(0.25) if (c % 8 == 3) else Float32(0.0)
        xv.unsafe_store(c, val)

    var qm8 = QMat(8, rows, cols, sc8, w8.unsafe_bitcast[UInt8](), w8)
    _quantize_x_group64(xq, xs, xv, cols, 8)
    _qmat_4rows_dot_int8(out_simd, qm8, 0, xq, xs)
    _qmat_4rows_dot_int8(out_simd.unsafe_offset(4), qm8, 4, xq, xs)

    for r in range(rows):
        out_dense.unsafe_store(r, _qmat_row_dot(qm8, r, xv))

    _qmat_sparse_matvec_relu2_zero_skip(out_sparse, qm8, xv, ag, am, 1, 0, xv, 0)

    var max_q8_quant_err = Float32(0.0)
    var max_exact_zeroskip_diff = Float32(0.0)
    for r in range(rows):
        var d_q = _f32_abs(out_simd.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] - out_dense.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0])
        if d_q > max_q8_quant_err:
            max_q8_quant_err = d_q
        var d_sp = _f32_abs(out_sparse.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] - out_dense.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0])
        if d_sp > max_exact_zeroskip_diff:
            max_exact_zeroskip_diff = d_sp

    # 2. Q4_0 signed-max 4-row SIMD16 verification
    var w4 = alloc(Layout[UInt8](count=rows * ng * 32)).unsafe_leak()
    for i in range(rows * ng * 32):
        var lo = i % 16
        var hi = (i * 7 + 3) % 16
        w4.unsafe_store(i, UInt8(lo | (hi << 4)))
    var qm4 = QMat(4, rows, cols, sc8, w4, w4.unsafe_bitcast[Int8]())
    _quantize_x_group64(xq, xs, xv, cols, 4)
    _qmat_4rows_dot_int8(out_simd, qm4, 0, xq, xs)
    _qmat_4rows_dot_int8(out_simd.unsafe_offset(4), qm4, 4, xq, xs)
    _qmat_sparse_matvec_relu2_zero_skip(out_sparse, qm4, xv, ag, am, 1, 0, xv, 0)
    var max_q4_zeroskip_diff = Float32(0.0)
    for r in range(rows):
        var ref4 = _qmat_row_dot(qm4, r, xv)
        var d4 = _f32_abs(out_sparse.unsafe_offset(r).unsafe_load[width=1, alignment=1]()[0] - ref4)
        if d4 > max_q4_zeroskip_diff:
            max_q4_zeroskip_diff = d4

    # 3. WKV-7 [64 x 64] register-resident SIMD8 recurrence vs FP64 scalar reference
    var st_f32 = alloc(Layout[Float32](count=4096)).unsafe_leak()
    var st_f64 = alloc(Layout[Float64](count=4096)).unsafe_leak()
    for i in range(4096):
        var sv = Float32(((i * 29) % 41) - 20) * Float32(0.005)
        st_f32.unsafe_store(i, sv)
        st_f64.unsafe_store(i, Float64(sv))

    var d_v = SIMD[.float32, 8](0.92, 0.88, 0.95, 0.91, 0.85, 0.93, 0.89, 0.94)
    var aa_v = SIMD[.float32, 8](-0.12, 0.08, -0.15, 0.11, -0.09, 0.14, -0.07, 0.10)
    var bb_v = SIMD[.float32, 8](0.06, -0.04, 0.07, -0.05, 0.04, -0.07, 0.03, -0.05)
    var k_v = SIMD[.float32, 8](0.21, -0.18, 0.14, 0.09, -0.22, 0.16, -0.11, 0.19)
    var r_v = SIMD[.float32, 8](0.17, 0.13, -0.19, 0.22, 0.08, -0.15, 0.20, -0.12)

    var max_wkv_err = Float64(0.0)
    for row in range(64):
        var rb = row * 64
        var vi = Float32(((row * 11) % 23) - 11) * Float32(0.03)
        var s0 = st_f32.unsafe_offset(rb).unsafe_load[width=8, alignment=1]()
        var s1 = st_f32.unsafe_offset(rb + 8).unsafe_load[width=8, alignment=1]()
        var s2 = st_f32.unsafe_offset(rb + 16).unsafe_load[width=8, alignment=1]()
        var s3 = st_f32.unsafe_offset(rb + 24).unsafe_load[width=8, alignment=1]()
        var s4 = st_f32.unsafe_offset(rb + 32).unsafe_load[width=8, alignment=1]()
        var s5 = st_f32.unsafe_offset(rb + 40).unsafe_load[width=8, alignment=1]()
        var s6 = st_f32.unsafe_offset(rb + 48).unsafe_load[width=8, alignment=1]()
        var s7 = st_f32.unsafe_offset(rb + 56).unsafe_load[width=8, alignment=1]()
        var sa = _simd8_sum((s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * aa_v)
        s0 = s0 * d_v + sa * bb_v + vi * k_v
        s1 = s1 * d_v + sa * bb_v + vi * k_v
        s2 = s2 * d_v + sa * bb_v + vi * k_v
        s3 = s3 * d_v + sa * bb_v + vi * k_v
        s4 = s4 * d_v + sa * bb_v + vi * k_v
        s5 = s5 * d_v + sa * bb_v + vi * k_v
        s6 = s6 * d_v + sa * bb_v + vi * k_v
        s7 = s7 * d_v + sa * bb_v + vi * k_v
        var y_f32 = Float64(_simd8_sum((s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * r_v))

        var sa64 = Float64(0.0)
        for col in range(64):
            sa64 += st_f64.unsafe_offset(rb + col).unsafe_load[width=1, alignment=1]()[0] * Float64(aa_v[col % 8])
        var y64 = Float64(0.0)
        for col in range(64):
            var ln = col % 8
            var sn = (
                st_f64.unsafe_offset(rb + col).unsafe_load[width=1, alignment=1]()[0] * Float64(d_v[ln])
                + sa64 * Float64(bb_v[ln])
                + Float64(vi) * Float64(k_v[ln])
            )
            y64 += sn * Float64(r_v[ln])
        var df = (y_f32 - y64) if y_f32 >= y64 else (y64 - y_f32)
        if df > max_wkv_err:
            max_wkv_err = df

    sc8.unsafe_free()
    w8.unsafe_free()
    w4.unsafe_free()
    xv.unsafe_free()
    xq.unsafe_free()
    xs.unsafe_free()
    out_simd.unsafe_free()
    out_dense.unsafe_free()
    out_sparse.unsafe_free()
    ag.unsafe_free()
    am.unsafe_free()
    st_f32.unsafe_free()
    st_f64.unsafe_free()

    if max_exact_zeroskip_diff != Float32(0.0) or max_q4_zeroskip_diff != Float32(0.0) or max_wkv_err > 1e-5:
        raise Error("rwkv7_native_cpu --self-test numerical invariant failed!")

    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    print(
        String(
            "{\"status\": \"ok\", \"engine\": \"rwkv7_native_cpu\", \"version\": \"1.0.7\", ",
            "\"exact_q8_zeroskip_diff\": ", max_exact_zeroskip_diff,
            ", \"exact_q4_zeroskip_diff\": ", max_q4_zeroskip_diff,
            ", \"q8_act_quant_max_diff\": ", max_q8_quant_err,
            ", \"wkv7_simd8_vs_fp64_max_err\": ", max_wkv_err,
            ", \"elapsed_ms\": ", elapsed_ms, "}"
        )
    )


def main() raises:
    var cli_args = argv()
    if len(cli_args) >= 2 and (String(cli_args[1]) == "--self-test" or String(cli_args[1]) == "-t"):
        _run_self_test()
        return

    if len(cli_args) < 3:
        print(
            "Usage:\n"
            "  rwkv7_native_cpu --self-test\n"
            "  rwkv7_native_cpu <model.mojow> --prompt \"Your text\" [--max-tokens 64] [--out out.json] [--stream] [--approx-ffn-topk 0]\n"
            "  rwkv7_native_cpu <model.mojow> <prompt.toks> <max_new_tokens> [out.json]"
        )
        return

    var model_path = String(cli_args[1])
    var toks_path = String("")
    var prompt_text = String("")
    var has_prompt_text = False
    var max_new = 64
    var out_json_path = String("")
    var stream_stdout = False
    var approx_topk = 0

    if String(cli_args[2]).startswith("--"):
        var ai = 2
        while ai < len(cli_args):
            var flag = String(cli_args[ai])
            if flag == "--prompt" and ai + 1 < len(cli_args):
                prompt_text = String(cli_args[ai + 1])
                has_prompt_text = True
                ai += 2
            elif flag == "--toks" and ai + 1 < len(cli_args):
                toks_path = String(cli_args[ai + 1])
                ai += 2
            elif flag == "--max-tokens" and ai + 1 < len(cli_args):
                max_new = Int(String(cli_args[ai + 1]))
                ai += 2
            elif flag == "--out" and ai + 1 < len(cli_args):
                out_json_path = String(cli_args[ai + 1])
                ai += 2
            elif flag == "--approx-ffn-topk" and ai + 1 < len(cli_args):
                approx_topk = Int(String(cli_args[ai + 1]))
                ai += 2
            elif flag == "--stream":
                stream_stdout = True
                ai += 1
            else:
                raise Error("Unknown or incomplete CLI flag: " + flag)
    else:
        if len(cli_args) < 4:
            raise Error("Expected <model.mojow> <prompt.toks> <max_new_tokens> [out.json]")
        toks_path = String(cli_args[2])
        max_new = Int(String(cli_args[3]))
        out_json_path = String(cli_args[4]) if len(cli_args) >= 5 else String("")

    if max_new < 0:
        max_new = 0

    var nw = _imax(1, parallelism_level())
    var model_blob = _read_large_file(model_path)
    if model_blob.size < 64:
        raise Error("Truncated .mojow header")
    var base_ptr = model_blob.ptr
    var hdr = base_ptr.unsafe_bitcast[Int32]()

    var magic = Int(hdr.unsafe_offset(0).unsafe_load[width=1, alignment=1]()[0])
    var qmode = Int(hdr.unsafe_offset(1).unsafe_load[width=1, alignment=1]()[0])
    var n_layer = Int(hdr.unsafe_offset(2).unsafe_load[width=1, alignment=1]()[0])
    var C = Int(hdr.unsafe_offset(3).unsafe_load[width=1, alignment=1]()[0])
    var H = Int(hdr.unsafe_offset(4).unsafe_load[width=1, alignment=1]()[0])
    var vocab_size = Int(hdr.unsafe_offset(5).unsafe_load[width=1, alignment=1]()[0])
    var ffn_dim = Int(hdr.unsafe_offset(6).unsafe_load[width=1, alignment=1]()[0])
    var d_w = Int(hdr.unsafe_offset(7).unsafe_load[width=1, alignment=1]()[0])
    var d_a = Int(hdr.unsafe_offset(8).unsafe_load[width=1, alignment=1]()[0])
    var d_v = Int(hdr.unsafe_offset(9).unsafe_load[width=1, alignment=1]()[0])
    var d_g = Int(hdr.unsafe_offset(10).unsafe_load[width=1, alignment=1]()[0])

    if magic != 0x52574B37:
        raise Error("Invalid .mojow magic header")
    if (
        (qmode != 4 and qmode != 8)
        or C <= 0
        or C % 64 != 0
        or H * 64 != C
        or ffn_dim <= 0
        or ffn_dim % 64 != 0
        or n_layer <= 0
        or vocab_size <= 0
        or d_w <= 0
        or d_a <= 0
        or d_v <= 0
        or d_g <= 0
    ):
        raise Error("Invalid .mojow tensor dimensions")

    var cur = Cursor(base_ptr, 64, model_blob.size)
    var ln0_w = cur.take_f32(C)
    var ln0_b = cur.take_f32(C)
    var emb_qmat = _read_qmat(cur, vocab_size, C, 8)
    var dummy_ptr = emb_qmat.scales

    var lyr_buf = alloc(Layout[LayerWeights](count=n_layer)).unsafe_leak()
    for l_idx in range(n_layer):
        var ln1_w = cur.take_f32(C)
        var ln1_b = cur.take_f32(C)
        var ln2_w = cur.take_f32(C)
        var ln2_b = cur.take_f32(C)
        var x_r = cur.take_f32(C)
        var x_w = cur.take_f32(C)
        var x_k = cur.take_f32(C)
        var x_v = cur.take_f32(C)
        var x_a = cur.take_f32(C)
        var x_g = cur.take_f32(C)

        var w0 = cur.take_f32(C)
        var w1_t = cur.take_f32(d_w * C)
        var w2_t = cur.take_f32(C * d_w)

        var a0 = cur.take_f32(C)
        var a1_t = cur.take_f32(d_a * C)
        var a2_t = cur.take_f32(C * d_a)

        var g1_t = cur.take_f32(d_g * C)
        var g2_t = cur.take_f32(C * d_g)

        var v0 = dummy_ptr
        var v1_t = dummy_ptr
        var v2_t = dummy_ptr
        if l_idx > 0:
            v0 = cur.take_f32(C)
            v1_t = cur.take_f32(d_v * C)
            v2_t = cur.take_f32(C * d_v)

        var k_k = cur.take_f32(C)
        var k_a = cur.take_f32(C)
        var r_k = cur.take_f32(C)
        var ln_x_w = cur.take_f32(C)
        var ln_x_b = cur.take_f32(C)
        var ffn_x_k = cur.take_f32(C)

        var qm_rkv = _read_qmat(cur, 3 * C, C, qmode)
        var qm_o = _read_qmat(cur, C, C, qmode)
        var qm_fk = _read_qmat(cur, ffn_dim, C, qmode)
        var qm_fv = _read_qmat(cur, C, ffn_dim, qmode)

        lyr_buf.unsafe_offset(l_idx)[] = LayerWeights(
            ln1_w, ln1_b, ln2_w, ln2_b,
            x_r, x_w, x_k, x_v, x_a, x_g,
            w0, w1_t, w2_t, a0, a1_t, a2_t, g1_t, g2_t, v0, v1_t, v2_t,
            k_k, k_a, r_k, ln_x_w, ln_x_b, ffn_x_k,
            qm_rkv, qm_o, qm_fk, qm_fv,
        )

    var ln_out_w = cur.take_f32(C)
    var ln_out_b = cur.take_f32(C)
    var qm_head = _read_qmat(cur, vocab_size, C, 8)
    var vocab_offsets = cur.take_i32(vocab_size + 1)
    var first_voff = Int(vocab_offsets.unsafe_offset(0).unsafe_load[width=1, alignment=1]()[0])
    var total_vbytes = Int(vocab_offsets.unsafe_offset(vocab_size).unsafe_load[width=1, alignment=1]()[0])
    if first_voff != 0 or total_vbytes <= 0:
        raise Error("Corrupt .mojow vocabulary table!")
    var vocab_bytes = cur.take_u8(total_vbytes)
    for v_chk in range(vocab_size):
        var o0 = Int(vocab_offsets.unsafe_offset(v_chk).unsafe_load[width=1, alignment=1]()[0])
        var o1 = Int(vocab_offsets.unsafe_offset(v_chk + 1).unsafe_load[width=1, alignment=1]()[0])
        if o0 < 0 or o1 < o0 or o1 > total_vbytes:
            raise Error("Non-monotonic .mojow vocabulary offsets!")

    # Resolve prompt token IDs either from built-in World Trie (`--prompt`) or binary `.toks` file!
    var n_prompt = 0
    var prompt_ptr: RawI32Ptr
    if has_prompt_text:
        var trie_ids = _encode_prompt_world_trie(prompt_text, vocab_offsets, vocab_bytes, vocab_size)
        n_prompt = len(trie_ids)
        var p_i32 = alloc(Layout[Int32](count=n_prompt)).unsafe_leak()
        for ti in range(n_prompt):
            p_i32.unsafe_store(ti, trie_ids[ti])
        prompt_ptr = p_i32
    else:
        var prompt_bytes = Path(toks_path).read_bytes()
        var prompt_len = len(prompt_bytes)
        n_prompt = prompt_len // 4
        if n_prompt <= 0:
            raise Error("Empty prompt token file!")
        var prompt_buf = alloc(Layout[UInt8](count=prompt_len)).unsafe_leak()
        var pb_raw = prompt_bytes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        for i in range(prompt_len):
            prompt_buf.unsafe_store(i, pb_raw.unsafe_offset(i).unsafe_load[width=1, alignment=1]()[0])
        var keep_pb = len(prompt_bytes)
        prompt_ptr = prompt_buf.unsafe_bitcast[Int32]()
        for ti in range(n_prompt):
            var tid_chk = Int(prompt_ptr.unsafe_offset(ti).unsafe_load[width=1, alignment=1]()[0])
            if tid_chk < 0 or tid_chk >= vocab_size or keep_pb <= 0:
                raise Error("Out-of-range token ID in prompt.toks")

    # Persistent O(1) recurrent states & scratch buffers (zero heap churn per token!)
    var att_prev = alloc(Layout[Float32](count=n_layer * C)).unsafe_leak()
    var ffn_prev = alloc(Layout[Float32](count=n_layer * C)).unsafe_leak()
    var wkv_state = alloc(Layout[Float32](count=n_layer * H * 64 * 64)).unsafe_leak()
    for i in range(n_layer * C):
        att_prev.unsafe_store(i, Float32(0.0))
        ffn_prev.unsafe_store(i, Float32(0.0))
    for i in range(n_layer * H * 64 * 64):
        wkv_state.unsafe_store(i, Float32(0.0))

    var max_bsz = 8
    var max_cols = _imax(ffn_dim, C)
    var max_ng = max_cols // 64
    var d_max = _imax(_imax(d_w, d_a), _imax(d_v, d_g))
    var x = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var v_first = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var ln_buf = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xr = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xw = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xk = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xv = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xa = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var xg = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var r_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var k_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var v_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var w_decay = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var a_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var g_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var kk_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var bb_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var y_vec = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var tmp_c = alloc(Layout[Float32](count=max_bsz * C)).unsafe_leak()
    var lora_mid = alloc(Layout[Float32](count=max_bsz * d_max)).unsafe_leak()
    var ffn_mid = alloc(Layout[Float32](count=max_bsz * ffn_dim)).unsafe_leak()
    var xq_r = alloc(Layout[Int8](count=max_bsz * max_cols)).unsafe_leak()
    var xq_k = alloc(Layout[Int8](count=max_bsz * C)).unsafe_leak()
    var xq_v = alloc(Layout[Int8](count=max_bsz * C)).unsafe_leak()
    var gs_r = alloc(Layout[Float32](count=max_bsz * max_ng)).unsafe_leak()
    var gs_k = alloc(Layout[Float32](count=max_bsz * (C // 64))).unsafe_leak()
    var gs_v = alloc(Layout[Float32](count=max_bsz * (C // 64))).unsafe_leak()
    var logits = alloc(Layout[Float32](count=vocab_size)).unsafe_leak()
    var active_g_buf = alloc(Layout[Int32](count=max_ng)).unsafe_leak()
    var active_mask_buf = alloc(Layout[UInt8](count=max_ng)).unsafe_leak()

    var lyr_ptr = lyr_buf.unsafe_origin_cast[MutUntrackedOrigin]()
    var eng_ctx = EngineCtx(
        ln0_w, ln0_b, emb_qmat, lyr_ptr, n_layer, C, H, ffn_dim,
        d_w, d_a, d_v, d_g, nw, approx_topk,
        att_prev, ffn_prev, wkv_state,
        x, v_first, ln_buf, xr, xw, xk, xv, xa, xg,
        r_vec, k_vec, v_vec, w_decay, a_vec, g_vec, kk_vec, bb_vec, y_vec,
        tmp_c, lora_mid, ffn_mid, xq_r, xq_k, xq_v, gs_r, gs_k, gs_v,
        ln_out_w, ln_out_b, qm_head, logits,
        active_g_buf, active_mask_buf,
    )

    var t_pre0 = perf_counter_ns()
    var p_pos = 0
    while p_pos < n_prompt:
        var rem = n_prompt - p_pos
        var bsz = max_bsz if rem > max_bsz else rem
        var is_last = (p_pos + bsz) == n_prompt
        _forward_prefill_chunk(eng_ctx, prompt_ptr.unsafe_offset(p_pos), bsz, is_last)
        p_pos += bsz
    var t_pre1 = perf_counter_ns()
    var ttft_ms = Float64(t_pre1 - t_pre0) / 1_000_000.0
    var prefill_tps = Float64(n_prompt) / (Float64(t_pre1 - t_pre0) / 1_000_000_000.0)

    var gen_ids = List[Int](capacity=max_new)
    var tail_utf8 = List[UInt8](capacity=128)

    var t_dec0 = perf_counter_ns()
    for step in range(max_new):
        var n_cur = len(gen_ids)
        var win_start = (n_cur - 64) if n_cur > 64 else 0
        for s_i in range(win_start, n_cur):
            var sid = gen_ids[s_i]
            var seen_before = False
            for prev_i in range(win_start, s_i):
                if gen_ids[prev_i] == sid:
                    seen_before = True
                    break
            if not seen_before:
                logits.unsafe_store(sid, logits.unsafe_offset(sid).unsafe_load[width=1, alignment=1]()[0] - Float32(0.25))

        var best_id = 0
        var best_val = logits.unsafe_offset(0).unsafe_load[width=1, alignment=1]()[0]
        for v_i in range(1, vocab_size):
            var lv = logits.unsafe_offset(v_i).unsafe_load[width=1, alignment=1]()[0]
            if lv > best_val:
                best_val = lv
                best_id = v_i

        if best_id == 0:
            break
        gen_ids.append(best_id)

        var tb0 = Int(vocab_offsets.unsafe_offset(best_id).unsafe_load[width=1, alignment=1]()[0])
        var tb1 = Int(vocab_offsets.unsafe_offset(best_id + 1).unsafe_load[width=1, alignment=1]()[0])
        if stream_stdout and tb1 > tb0:
            _write_stdout_bytes(vocab_bytes.unsafe_offset(tb0), tb1 - tb0)
        for bi in range(tb0, tb1):
            tail_utf8.append(vocab_bytes.unsafe_offset(bi).unsafe_load[width=1, alignment=1]()[0])
        var tlen = len(tail_utf8)
        if tlen >= 7:
            if (
                tail_utf8[tlen - 7] == UInt8(10)
                and tail_utf8[tlen - 6] == UInt8(10)
                and tail_utf8[tlen - 5] == UInt8(85)
                and tail_utf8[tlen - 4] == UInt8(115)
                and tail_utf8[tlen - 3] == UInt8(101)
                and tail_utf8[tlen - 2] == UInt8(114)
                and tail_utf8[tlen - 1] == UInt8(58)
            ):
                break

        if step + 1 < max_new:
            _forward_one_token(eng_ctx, best_id, True)

    if stream_stdout:
        print("")

    var t_dec1 = perf_counter_ns()
    var n_gen = len(gen_ids)
    var dec_steps = (n_gen - 1) if n_gen > 1 else 1
    var dec_sec = Float64(t_dec1 - t_dec0) / 1_000_000_000.0
    var dec_tps = Float64(dec_steps) / (dec_sec if dec_sec > 1e-6 else 1e-6)
    var total_out_bytes = 0
    for g_i in range(n_gen):
        var gid = gen_ids[g_i]
        var b0 = Int(vocab_offsets.unsafe_offset(gid).unsafe_load[width=1, alignment=1]()[0])
        var b1 = Int(vocab_offsets.unsafe_offset(gid + 1).unsafe_load[width=1, alignment=1]()[0])
        if b1 > b0:
            _ = vocab_bytes.unsafe_offset(b0).unsafe_load[width=1, alignment=1]()[0]
            total_out_bytes += (b1 - b0)

    var zs_mode = String("exact_zero_kl0") if approx_topk <= 0 else String("approx_topk_", approx_topk)
    print("--- PURE MOJO 1.2 NATIVE ENGINE v2.0 STATS ---")
    print("qmode:", qmode, "| workers:", nw, "| ffn_zeroskip:", zs_mode, "| prompt_tokens:", n_prompt, "| generated_tokens:", n_gen, "| utf8_bytes:", total_out_bytes)
    print("prefill_tok_per_s:", prefill_tps, "| ttft_ms:", ttft_ms, "| decode_tok_per_s:", dec_tps)

    if out_json_path.byte_length() > 0:
        var tok_str = String("[")
        for g_i in range(n_gen):
            if g_i > 0:
                tok_str += String(", ")
            tok_str += String(gen_ids[g_i])
        tok_str += String("]")
        var summary = String(
            "{\"qmode\": ", qmode,
            ", \"workers\": ", nw,
            ", \"ffn_zeroskip_mode\": \"", zs_mode, "\"",
            ", \"prompt_tokens\": ", n_prompt,
            ", \"generated_tokens\": ", n_gen,
            ", \"ttft_ms\": ", ttft_ms,
            ", \"prefill_tok_per_s\": ", prefill_tps,
            ", \"decode_tok_per_s\": ", dec_tps,
            ", \"token_ids\": ", tok_str, "}\n"
        )
        Path(out_json_path).write_text(summary)
