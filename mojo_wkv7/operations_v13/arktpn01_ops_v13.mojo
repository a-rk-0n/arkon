# ===----------------------------------------------------------------------=== #
# SPDX-License-Identifier: Apache-2.0
# ARKTPN01 (`16`-Row Base-3, `1.60 bpw`) Zero-SMEM SWAR `dp4a.u32.s32` Kernels
# for Mojo 1.3.0 + MAX 26.8.0 (`Arkon v1.0.21` / `Paper #17`)
#
# Verified `0 LSB` bit-identical to `arkond_native/src/hal_openset_panel_q14_18.c`
# (`Scalar` & `AVX2`) across all matrices (`1024x4096`, `4096x16384`, `8192x16384`),
# sparsities (`0%, 50%, 75%, 90%`), and batch sizes (`M=1, 8`) on `Tesla T4 sm_75`:
#   - `arktpn_v5_u32_nosmem_2d`     : Portable Mojo (`0` PTX, `0 B` SMEM, cross-vendor)
#   - `arktpn_v8_dp4a_4super_mreuse`: 4-lane `lcm(20,32)=160` Split-K + SWAR `dp4a` + M-reuse
#                                     (fastest at `M=8` and `8192x16384 sp75 M=1`: `0.6549 ms`,
#                                      `1.64x` vs cuBLAS FP16, `18.09x` vs C11 AVX2)
#   - `arktpn_v9_dp4a_8super_mreuse`: 8-lane `lcm(20,32)=160` Split-K + SWAR `dp4a` + M-reuse
#                                     (fastest at `M=1`: `8192x16384 sp0` `0.9942 ms`,
#                                      `1.09x` vs cuBLAS FP16, `17.32x` vs C11 AVX2!)
# ===----------------------------------------------------------------------=== #

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.warp import shuffle_down
from std.memory import Pointer
from std.sys._assembly import inlined_assembly

comptime PtrU8 = Pointer[UInt8, ImmUnsafeUntrackedOrigin]
comptime PtrI8 = Pointer[Int8, ImmUnsafeUntrackedOrigin]
comptime PtrI32 = Pointer[Int32, ImmUnsafeUntrackedOrigin]
comptime PtrI64 = Pointer[Int64, MutUnsafeUntrackedOrigin]


@inline(.always)
def _ashr64(x: Int64, s: Int) -> Int64:
    if s <= 0:
        return x
    if s >= 63:
        return Int64(0) if x >= 0 else Int64(-1)
    return (x >> Int64(s)) if x >= 0 else ~((~x) >> Int64(s))


@inline(.always)
def _dp4a_u32_s32(trits4: UInt32, q4: UInt32, acc: Int32) -> Int32:
    return inlined_assembly[
        "dp4a.u32.s32 $0, $1, $2, $3;",
        Int32,
        constraints="=r,r,r,r",
        has_side_effect=False,
    ](trits4, q4, acc)


@inline(.always)
def _swar_unpack4(st: UInt32) -> Tuple[UInt32, UInt32]:
    """Carry-free 4-byte Base-3 step (`max 242*3=726 < 65536`): `(trits4_u8, next_state)`."""
    var pe = (st & UInt32(0x00FF00FF)) * UInt32(3)
    var po = ((st >> UInt32(8)) & UInt32(0x00FF00FF)) * UInt32(3)
    var trits4 = ((pe >> UInt32(8)) & UInt32(0x00FF00FF)) | (po & UInt32(0xFF00FF00))
    var nxt = (pe & UInt32(0x00FF00FF)) | ((po & UInt32(0x00FF00FF)) << UInt32(8))
    return (trits4, nxt)


@inline(.always)
def _shfl_down_i64(v: Int64, off: UInt32) -> Int64:
    var u = v.cast[.uint64]()
    var lo = shuffle_down(u.cast[.uint32](), off)
    var hi = shuffle_down((u >> UInt64(32)).cast[.uint32](), off)
    return (hi.cast[.uint64]() << UInt64(32) | lo.cast[.uint64]()).cast[.int64]()


def _arktpn_v5_u32_nosmem_2d(
    out_p: PtrI64, pan_p: PtrU8, aq_p: PtrI8, aneg_p: PtrI32, ash_p: PtrI32, anz_p: PtrI32,
    rows_d: Int32, nck_d: Int32, nblk_d: Int32, pstr_d: Int32,
):
    """Portable Mojo (`0` PTX, `0 B` SMEM): aligned UInt32 weight + act_q + 2D grid."""
    var row = Int(block_idx.x) * 64 + Int(thread_idx.x)
    var r_tot = Int(rows_d)
    if row >= r_tot:
        return
    var t_idx = Int(block_idx.y)
    var p = row >> 4; var r_in = row & 15
    var nck_v = Int(nck_d); var nblk_v = Int(nblk_d)
    var p_u32 = pan_p.unsafe_bitcast[UInt32]()
    var sc_i32 = pan_p.unsafe_bitcast[Int32]()
    var aq_u32 = aq_p.unsafe_bitcast[UInt32]()
    var p_u32_base = (p * Int(pstr_d)) >> 2
    var sc_i32_base = p_u32_base + nck_v * 16
    var nz_b = t_idx * nblk_v
    var q_u32_base = t_idx * nblk_v * 8

    var tot: Int64 = 0
    var acc: Int32 = 0
    var step_s = 0
    for c in range(nck_v):
        var b_lo = (c * 20) >> 5; var b_hi = (c * 20 + 19) >> 5
        if anz_p.unsafe_offset(nz_b + b_lo)[] == 0 and anz_p.unsafe_offset(nz_b + b_hi)[] == 0:
            step_s += 5
            continue
        var st = p_u32.unsafe_offset(p_u32_base + c * 16 + r_in)[]
        for _ in range(5):
            var u = _swar_unpack4(st)
            var t4 = u[0]; st = u[1]
            var b_cur = step_s >> 3
            var nz_cur = anz_p.unsafe_offset(nz_b + b_cur)[]
            if nz_cur != 0:
                var q4 = aq_u32.unsafe_offset(q_u32_base + step_s)[].cast[.int32]()
                var c0 = Int32(t4 & UInt32(0xFF))
                var c1 = Int32((t4 >> UInt32(8)) & UInt32(0xFF))
                var c2 = Int32((t4 >> UInt32(16)) & UInt32(0xFF))
                var c3 = Int32(t4 >> UInt32(24))
                var q0 = (q4 << Int32(24)) >> Int32(24)
                var q1 = (q4 << Int32(16)) >> Int32(24)
                var q2 = (q4 << Int32(8)) >> Int32(24)
                var q3 = q4 >> Int32(24)
                acc += c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3
            if (step_s & 7) == 7:
                if nz_cur != 0:
                    var g = b_cur >> 2
                    var sc_val = sc_i32.unsafe_offset(sc_i32_base + g * 16 + r_in)[]
                    var bsh = Int64(ash_p.unsafe_offset(nz_b + b_cur)[])
                    var acc_full = acc + aneg_p.unsafe_offset(nz_b + b_cur)[]
                    tot += _ashr64((Int64(acc_full) << bsh) * Int64(sc_val) + Int64(32768), 16)
                acc = 0
            step_s += 1
    out_p.unsafe_offset(t_idx * r_tot + row)[] = tot


def _arktpn_dp4a_super_mreuse_impl[n_lanes: Int, use_m8: Bool](
    out_p: PtrI64, pan_p: PtrU8, aq_p: PtrI8, aneg_p: PtrI32, ash_p: PtrI32, anz_p: PtrI32,
    rows_d: Int32, nck_d: Int32, nblk_d: Int32, pstr_d: Int32,
):
    """`lcm(20, 32) = 160` super-chunk Split-K + SWAR Base-3 + `dp4a.u32.s32` + single-read M-reuse."""
    var gtid = Int(block_idx.x) * 64 + Int(thread_idx.x)
    var row = gtid // n_lanes
    var lane = gtid % n_lanes
    var r_tot = Int(rows_d)
    if row >= r_tot:
        return
    var p = row >> 4; var r_in = row & 15
    var nck_v = Int(nck_d); var nblk_v = Int(nblk_d)
    var n_super = nck_v >> 3
    var p_u32 = pan_p.unsafe_bitcast[UInt32]()
    var sc_i32 = pan_p.unsafe_bitcast[Int32]()
    var aq_u32 = aq_p.unsafe_bitcast[UInt32]()
    var p_u32_base = (p * Int(pstr_d)) >> 2
    var sc_i32_base = p_u32_base + nck_v * 16
    var q_stride = nblk_v * 8

    var tot0: Int64 = 0; var tot1: Int64 = 0; var tot2: Int64 = 0; var tot3: Int64 = 0
    var tot4: Int64 = 0; var tot5: Int64 = 0; var tot6: Int64 = 0; var tot7: Int64 = 0

    var sc_idx = lane
    while sc_idx < n_super:
        var c0 = sc_idx * 8
        var b0 = sc_idx * 5
        var a0: Int32 = 0; var a1: Int32 = 0; var a2: Int32 = 0; var a3: Int32 = 0
        var a4: Int32 = 0; var a5: Int32 = 0; var a6: Int32 = 0; var a7: Int32 = 0

        var any_s: Int32 = 0
        comptime for jb in range(5):
            any_s |= anz_p.unsafe_offset(0 * nblk_v + b0 + jb)[]
            comptime if use_m8:
                any_s |= anz_p.unsafe_offset(1 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(2 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(3 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(4 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(5 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(6 * nblk_v + b0 + jb)[]
                any_s |= anz_p.unsafe_offset(7 * nblk_v + b0 + jb)[]
        if any_s == 0:
            sc_idx += n_lanes
            continue

        var step_s = c0 * 5
        for lc in range(8):
            var c = c0 + lc
            var b_lo = (c * 20) >> 5; var b_hi = (c * 20 + 19) >> 5
            var any_c = anz_p.unsafe_offset(0 * nblk_v + b_lo)[] | anz_p.unsafe_offset(0 * nblk_v + b_hi)[]
            comptime if use_m8:
                any_c |= anz_p.unsafe_offset(1 * nblk_v + b_lo)[] | anz_p.unsafe_offset(1 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(2 * nblk_v + b_lo)[] | anz_p.unsafe_offset(2 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(3 * nblk_v + b_lo)[] | anz_p.unsafe_offset(3 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(4 * nblk_v + b_lo)[] | anz_p.unsafe_offset(4 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(5 * nblk_v + b_lo)[] | anz_p.unsafe_offset(5 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(6 * nblk_v + b_lo)[] | anz_p.unsafe_offset(6 * nblk_v + b_hi)[]
                any_c |= anz_p.unsafe_offset(7 * nblk_v + b_lo)[] | anz_p.unsafe_offset(7 * nblk_v + b_hi)[]
            if any_c == 0:
                step_s += 5
                continue
            var st = p_u32.unsafe_offset(p_u32_base + c * 16 + r_in)[]
            for _ in range(5):
                var u = _swar_unpack4(st)
                var t4 = u[0]; st = u[1]
                var b_cur = step_s >> 3
                a0 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(0 * q_stride + step_s)[], a0)
                comptime if use_m8:
                    a1 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(1 * q_stride + step_s)[], a1)
                    a2 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(2 * q_stride + step_s)[], a2)
                    a3 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(3 * q_stride + step_s)[], a3)
                    a4 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(4 * q_stride + step_s)[], a4)
                    a5 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(5 * q_stride + step_s)[], a5)
                    a6 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(6 * q_stride + step_s)[], a6)
                    a7 = _dp4a_u32_s32(t4, aq_u32.unsafe_offset(7 * q_stride + step_s)[], a7)
                if (step_s & 7) == 7:
                    var sc_val = Int64(sc_i32.unsafe_offset(sc_i32_base + (b_cur >> 2) * 16 + r_in)[])
                    if anz_p.unsafe_offset(0 * nblk_v + b_cur)[] != 0:
                        tot0 += _ashr64((Int64(a0 + aneg_p.unsafe_offset(0 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(0 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                    a0 = 0
                    comptime if use_m8:
                        if anz_p.unsafe_offset(1 * nblk_v + b_cur)[] != 0:
                            tot1 += _ashr64((Int64(a1 + aneg_p.unsafe_offset(1 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(1 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(2 * nblk_v + b_cur)[] != 0:
                            tot2 += _ashr64((Int64(a2 + aneg_p.unsafe_offset(2 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(2 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(3 * nblk_v + b_cur)[] != 0:
                            tot3 += _ashr64((Int64(a3 + aneg_p.unsafe_offset(3 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(3 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(4 * nblk_v + b_cur)[] != 0:
                            tot4 += _ashr64((Int64(a4 + aneg_p.unsafe_offset(4 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(4 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(5 * nblk_v + b_cur)[] != 0:
                            tot5 += _ashr64((Int64(a5 + aneg_p.unsafe_offset(5 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(5 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(6 * nblk_v + b_cur)[] != 0:
                            tot6 += _ashr64((Int64(a6 + aneg_p.unsafe_offset(6 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(6 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        if anz_p.unsafe_offset(7 * nblk_v + b_cur)[] != 0:
                            tot7 += _ashr64((Int64(a7 + aneg_p.unsafe_offset(7 * nblk_v + b_cur)[]) << Int64(ash_p.unsafe_offset(7 * nblk_v + b_cur)[])) * sc_val + Int64(32768), 16)
                        a1 = 0; a2 = 0; a3 = 0; a4 = 0; a5 = 0; a6 = 0; a7 = 0
                step_s += 1
        sc_idx += n_lanes

    comptime if n_lanes >= 8:
        tot0 += _shfl_down_i64(tot0, UInt32(4))
        comptime if use_m8:
            tot1 += _shfl_down_i64(tot1, UInt32(4)); tot2 += _shfl_down_i64(tot2, UInt32(4)); tot3 += _shfl_down_i64(tot3, UInt32(4))
            tot4 += _shfl_down_i64(tot4, UInt32(4)); tot5 += _shfl_down_i64(tot5, UInt32(4)); tot6 += _shfl_down_i64(tot6, UInt32(4)); tot7 += _shfl_down_i64(tot7, UInt32(4))
    comptime if n_lanes >= 4:
        tot0 += _shfl_down_i64(tot0, UInt32(2))
        comptime if use_m8:
            tot1 += _shfl_down_i64(tot1, UInt32(2)); tot2 += _shfl_down_i64(tot2, UInt32(2)); tot3 += _shfl_down_i64(tot3, UInt32(2))
            tot4 += _shfl_down_i64(tot4, UInt32(2)); tot5 += _shfl_down_i64(tot5, UInt32(2)); tot6 += _shfl_down_i64(tot6, UInt32(2)); tot7 += _shfl_down_i64(tot7, UInt32(2))
    comptime if n_lanes >= 2:
        tot0 += _shfl_down_i64(tot0, UInt32(1))
        comptime if use_m8:
            tot1 += _shfl_down_i64(tot1, UInt32(1)); tot2 += _shfl_down_i64(tot2, UInt32(1)); tot3 += _shfl_down_i64(tot3, UInt32(1))
            tot4 += _shfl_down_i64(tot4, UInt32(1)); tot5 += _shfl_down_i64(tot5, UInt32(1)); tot6 += _shfl_down_i64(tot6, UInt32(1)); tot7 += _shfl_down_i64(tot7, UInt32(1))
    if lane == 0:
        out_p.unsafe_offset(0 * r_tot + row)[] = tot0
        comptime if use_m8:
            out_p.unsafe_offset(1 * r_tot + row)[] = tot1
            out_p.unsafe_offset(2 * r_tot + row)[] = tot2
            out_p.unsafe_offset(3 * r_tot + row)[] = tot3
            out_p.unsafe_offset(4 * r_tot + row)[] = tot4
            out_p.unsafe_offset(5 * r_tot + row)[] = tot5
            out_p.unsafe_offset(6 * r_tot + row)[] = tot6
            out_p.unsafe_offset(7 * r_tot + row)[] = tot7


@extensibility.register("arktpn01_gemm_q16_portable")
struct Arktpn01PortableV13:
    @staticmethod
    def execute(out_q16: Some[Output & Tensor], panels: Some[Input & Tensor], act_q: Some[Input & Tensor], act_neg_asum: Some[Input & Tensor], act_b_shift: Some[Input & Tensor], act_nz: Some[Input & Tensor], ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(out_q16), TileTensorable) and conforms_to(type_of(panels), TileTensorable) and conforms_to(type_of(act_q), TileTensorable) and conforms_to(type_of(act_neg_asum), TileTensorable) and conforms_to(type_of(act_b_shift), TileTensorable) and conforms_to(type_of(act_nz), TileTensorable)
        comptime if ctx.target.is_gpu():
            var ot = out_q16.to_tile_tensor[.int64](); var pt = panels.to_tile_tensor[.uint8]().as_imm()
            var qt = act_q.to_tile_tensor[.int8]().as_imm(); var nt = act_neg_asum.to_tile_tensor[.int32]().as_imm()
            var st = act_b_shift.to_tile_tensor[.int32]().as_imm(); var zt = act_nz.to_tile_tensor[.int32]().as_imm()
            var bsz = Int(qt.dim[0]()); var rows = Int(ot.dim[1]()); var nblk = Int(zt.dim[1]())
            var kpad = nblk * 32; var nck = kpad // 20; var pstr = nck * 64 + (kpad // 128) * 64
            ctx.enqueue_function[_arktpn_v5_u32_nosmem_2d](
                ot.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](), pt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                qt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), nt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                st.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), zt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Int32(rows), Int32(nck), Int32(nblk), Int32(pstr), grid_dim=((rows + 63) // 64, bsz), block_dim=64,
            )
        else:
            raise Error("Unsupported target for arktpn01_gemm_q16_portable")


@extensibility.register("arktpn01_gemm_q16_dp4a")
struct Arktpn01Dp4aV13:
    """Adaptive `dp4a.u32.s32` dispatcher: `8`-lane Split-K for `B=1`, `4`-lane for `B=8` (`sm_75+`)."""
    @staticmethod
    def execute(out_q16: Some[Output & Tensor], panels: Some[Input & Tensor], act_q: Some[Input & Tensor], act_neg_asum: Some[Input & Tensor], act_b_shift: Some[Input & Tensor], act_nz: Some[Input & Tensor], ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(out_q16), TileTensorable) and conforms_to(type_of(panels), TileTensorable) and conforms_to(type_of(act_q), TileTensorable) and conforms_to(type_of(act_neg_asum), TileTensorable) and conforms_to(type_of(act_b_shift), TileTensorable) and conforms_to(type_of(act_nz), TileTensorable)
        comptime if ctx.target.is_gpu():
            var ot = out_q16.to_tile_tensor[.int64](); var pt = panels.to_tile_tensor[.uint8]().as_imm()
            var qt = act_q.to_tile_tensor[.int8]().as_imm(); var nt = act_neg_asum.to_tile_tensor[.int32]().as_imm()
            var st = act_b_shift.to_tile_tensor[.int32]().as_imm(); var zt = act_nz.to_tile_tensor[.int32]().as_imm()
            var bsz = Int(qt.dim[0]()); var rows = Int(ot.dim[1]()); var nblk = Int(zt.dim[1]())
            var kpad = nblk * 32; var nck = kpad // 20; var pstr = nck * 64 + (kpad // 128) * 64
            if bsz == 1:
                ctx.enqueue_function[_arktpn_dp4a_super_mreuse_impl[8, False]](
                    ot.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](), pt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    qt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), nt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    st.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), zt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    Int32(rows), Int32(nck), Int32(nblk), Int32(pstr), grid_dim=(rows * 8 + 63) // 64, block_dim=64,
                )
            elif bsz == 8:
                ctx.enqueue_function[_arktpn_dp4a_super_mreuse_impl[4, True]](
                    ot.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](), pt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    qt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), nt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    st.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](), zt.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    Int32(rows), Int32(nck), Int32(nblk), Int32(pstr), grid_dim=(rows * 4 + 63) // 64, block_dim=64,
                )
            else:
                raise Error("arktpn01_gemm_q16_dp4a supports B=1 or B=8 (use arktpn01_gemm_q16_portable for arbitrary B)")
        else:
            raise Error("Unsupported target for arktpn01_gemm_q16_dp4a")
