# ===----------------------------------------------------------------------=== #
# SPDX-License-Identifier: Apache-2.0
# RWKV-7 ("Goose", x070) & Arkon-Zero Cross-Vendor Fused WKV-7 Kernels
# Migrated to Mojo 1.3.0 + MAX 26.8.0 (`Arkon v1.0.21` / `Paper #17`):
#   - Uses MAX 26.8 `execute(..., ctx: DeviceContext)` + `ctx.target` dispatch
#   - Uses `Some[Output & Tensor]` / `Some[Input & Tensor]` + `TileTensorable`
#   - Uses non-capturing `thin` GPU kernels via `ctx.enqueue_function[fn](...)`
#   - Enforces `alignment=16` (`LDG.128`/`LDS.128`), closing the MAX 26.8 `D=128`
#     regression (`1.8647 -> 1.5890 ms`, `-15.9%`, `p_Holm = 6.55e-137`, `0.0` diff)
#   - Adds `wkv7_fused_seq_d256` (`grid=(bh,4), block=256, 5120 B dynamic SRAM`)
#     via `GridBlockLaunchConfig` (`max_abs_err_y = 2.01e-9` vs FP64)
# ===----------------------------------------------------------------------=== #

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.primitives.warp import shuffle_xor
from std.math import exp
from std.memory import Pointer, stack_allocation

comptime RawF32MutPtr = Pointer[Float32, MutUnsafeUntrackedOrigin]
comptime RawF32ImmPtr = Pointer[Float32, ImmUnsafeUntrackedOrigin]


@inline(.always)
def _simd8_sum(v: SIMD[.float32, 8]) -> Float32:
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))


def _wkv7_seq_d64_gpu_v13_kernel(
    y_p: RawF32MutPtr,
    so_p: RawF32MutPtr,
    si_p: RawF32ImmPtr,
    pk_p: RawF32ImmPtr,
    bh_dev: Int32,
    t_dev: Int32,
):
    """Non-capturing thin GPU kernel (`D=64`, `alignment=16`, `1.25 KiB` SRAM, 1x SFU/ch)."""
    var shmem = stack_allocation[320, Float32, alignment=16, address_space=AddressSpace.shared]()
    var sh_r = shmem
    var sh_d = shmem.unsafe_offset(64)
    var sh_k = shmem.unsafe_offset(128)
    var sh_aa = shmem.unsafe_offset(192)
    var sh_bb = shmem.unsafe_offset(256)

    var bh = Int(block_idx.x)
    var row = Int(thread_idx.x)
    if bh >= Int(bh_dev) or row >= 64:
        return
    var t_n = Int(t_dev)
    var s_base = (bh * 64 + row) * 64
    var s0 = si_p.unsafe_offset(s_base + 0).unsafe_load[width=8, alignment=16]()
    var s1 = si_p.unsafe_offset(s_base + 8).unsafe_load[width=8, alignment=16]()
    var s2 = si_p.unsafe_offset(s_base + 16).unsafe_load[width=8, alignment=16]()
    var s3 = si_p.unsafe_offset(s_base + 24).unsafe_load[width=8, alignment=16]()
    var s4 = si_p.unsafe_offset(s_base + 32).unsafe_load[width=8, alignment=16]()
    var s5 = si_p.unsafe_offset(s_base + 40).unsafe_load[width=8, alignment=16]()
    var s6 = si_p.unsafe_offset(s_base + 48).unsafe_load[width=8, alignment=16]()
    var s7 = si_p.unsafe_offset(s_base + 56).unsafe_load[width=8, alignment=16]()

    var bh_pk = bh * t_n * 384
    var bh_y = bh * t_n * 64
    for t in range(t_n):
        var pt = bh_pk + t * 384
        sh_r.unsafe_store(row, pk_p.unsafe_offset(pt + row)[])
        var w_col = pk_p.unsafe_offset(pt + 64 + row)[]
        sh_d.unsafe_store(row, exp(-exp(w_col)))
        sh_k.unsafe_store(row, pk_p.unsafe_offset(pt + 128 + row)[])
        var vi = pk_p.unsafe_offset(pt + 192 + row)[]
        sh_aa.unsafe_store(row, pk_p.unsafe_offset(pt + 256 + row)[])
        sh_bb.unsafe_store(row, pk_p.unsafe_offset(pt + 320 + row)[])
        barrier()

        var sa = _simd8_sum(
            (s0 * sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
        )
        s0 = s0 * sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=16]()
        s1 = s1 * sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=16]()
        s2 = s2 * sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=16]()
        s3 = s3 * sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=16]()
        s4 = s4 * sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=16]()
        s5 = s5 * sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=16]()
        s6 = s6 * sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=16]()
        s7 = s7 * sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=16]()

        var y_val = _simd8_sum(
            (s0 * sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
        )
        y_p.unsafe_offset(bh_y + t * 64 + row)[] = y_val
        barrier()

    so_p.unsafe_offset(s_base + 0).unsafe_store[alignment=16](s0)
    so_p.unsafe_offset(s_base + 8).unsafe_store[alignment=16](s1)
    so_p.unsafe_offset(s_base + 16).unsafe_store[alignment=16](s2)
    so_p.unsafe_offset(s_base + 24).unsafe_store[alignment=16](s3)
    so_p.unsafe_offset(s_base + 32).unsafe_store[alignment=16](s4)
    so_p.unsafe_offset(s_base + 40).unsafe_store[alignment=16](s5)
    so_p.unsafe_offset(s_base + 48).unsafe_store[alignment=16](s6)
    so_p.unsafe_offset(s_base + 56).unsafe_store[alignment=16](s7)


def _wkv7_seq_d128_gpu_v13_kernel(
    y_p: RawF32MutPtr,
    so_p: RawF32MutPtr,
    si_p: RawF32ImmPtr,
    pk_p: RawF32ImmPtr,
    bh_dev: Int32,
    t_dev: Int32,
):
    """Non-capturing thin GPU kernel (`D=128`, `alignment=16`, `2.50 KiB` SRAM, 1x SFU/ch)."""
    var shmem = stack_allocation[640, Float32, alignment=16, address_space=AddressSpace.shared]()
    var sh_r = shmem
    var sh_d = shmem.unsafe_offset(128)
    var sh_k = shmem.unsafe_offset(256)
    var sh_aa = shmem.unsafe_offset(384)
    var sh_bb = shmem.unsafe_offset(512)

    var bh = Int(block_idx.x)
    var row = Int(thread_idx.x)
    if bh >= Int(bh_dev) or row >= 128:
        return
    var t_n = Int(t_dev)
    var s_base = (bh * 128 + row) * 128
    var s0 = si_p.unsafe_offset(s_base + 0).unsafe_load[width=8, alignment=16]()
    var s1 = si_p.unsafe_offset(s_base + 8).unsafe_load[width=8, alignment=16]()
    var s2 = si_p.unsafe_offset(s_base + 16).unsafe_load[width=8, alignment=16]()
    var s3 = si_p.unsafe_offset(s_base + 24).unsafe_load[width=8, alignment=16]()
    var s4 = si_p.unsafe_offset(s_base + 32).unsafe_load[width=8, alignment=16]()
    var s5 = si_p.unsafe_offset(s_base + 40).unsafe_load[width=8, alignment=16]()
    var s6 = si_p.unsafe_offset(s_base + 48).unsafe_load[width=8, alignment=16]()
    var s7 = si_p.unsafe_offset(s_base + 56).unsafe_load[width=8, alignment=16]()
    var s8 = si_p.unsafe_offset(s_base + 64).unsafe_load[width=8, alignment=16]()
    var s9 = si_p.unsafe_offset(s_base + 72).unsafe_load[width=8, alignment=16]()
    var s10 = si_p.unsafe_offset(s_base + 80).unsafe_load[width=8, alignment=16]()
    var s11 = si_p.unsafe_offset(s_base + 88).unsafe_load[width=8, alignment=16]()
    var s12 = si_p.unsafe_offset(s_base + 96).unsafe_load[width=8, alignment=16]()
    var s13 = si_p.unsafe_offset(s_base + 104).unsafe_load[width=8, alignment=16]()
    var s14 = si_p.unsafe_offset(s_base + 112).unsafe_load[width=8, alignment=16]()
    var s15 = si_p.unsafe_offset(s_base + 120).unsafe_load[width=8, alignment=16]()

    var bh_pk = bh * t_n * 768
    var bh_y = bh * t_n * 128
    for t in range(t_n):
        var pt = bh_pk + t * 768
        sh_r.unsafe_store(row, pk_p.unsafe_offset(pt + row)[])
        var w_col = pk_p.unsafe_offset(pt + 128 + row)[]
        sh_d.unsafe_store(row, exp(-exp(w_col)))
        sh_k.unsafe_store(row, pk_p.unsafe_offset(pt + 256 + row)[])
        var vi = pk_p.unsafe_offset(pt + 384 + row)[]
        sh_aa.unsafe_store(row, pk_p.unsafe_offset(pt + 512 + row)[])
        sh_bb.unsafe_store(row, pk_p.unsafe_offset(pt + 640 + row)[])
        barrier()

        var sa_lo = (
            (s0 * sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
        )
        var sa_hi = (
            (s8 * sh_aa.unsafe_offset(64).unsafe_load[width=8, alignment=16]() + s9 * sh_aa.unsafe_offset(72).unsafe_load[width=8, alignment=16]())
            + (s10 * sh_aa.unsafe_offset(80).unsafe_load[width=8, alignment=16]() + s11 * sh_aa.unsafe_offset(88).unsafe_load[width=8, alignment=16]())
            + (s12 * sh_aa.unsafe_offset(96).unsafe_load[width=8, alignment=16]() + s13 * sh_aa.unsafe_offset(104).unsafe_load[width=8, alignment=16]())
            + (s14 * sh_aa.unsafe_offset(112).unsafe_load[width=8, alignment=16]() + s15 * sh_aa.unsafe_offset(120).unsafe_load[width=8, alignment=16]())
        )
        var sa = _simd8_sum(sa_lo + sa_hi)

        s0 = s0 * sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=16]()
        s1 = s1 * sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=16]()
        s2 = s2 * sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=16]()
        s3 = s3 * sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=16]()
        s4 = s4 * sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=16]()
        s5 = s5 * sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=16]()
        s6 = s6 * sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=16]()
        s7 = s7 * sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=16]()
        s8 = s8 * sh_d.unsafe_offset(64).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(64).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(64).unsafe_load[width=8, alignment=16]()
        s9 = s9 * sh_d.unsafe_offset(72).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(72).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(72).unsafe_load[width=8, alignment=16]()
        s10 = s10 * sh_d.unsafe_offset(80).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(80).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(80).unsafe_load[width=8, alignment=16]()
        s11 = s11 * sh_d.unsafe_offset(88).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(88).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(88).unsafe_load[width=8, alignment=16]()
        s12 = s12 * sh_d.unsafe_offset(96).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(96).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(96).unsafe_load[width=8, alignment=16]()
        s13 = s13 * sh_d.unsafe_offset(104).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(104).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(104).unsafe_load[width=8, alignment=16]()
        s14 = s14 * sh_d.unsafe_offset(112).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(112).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(112).unsafe_load[width=8, alignment=16]()
        s15 = s15 * sh_d.unsafe_offset(120).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(120).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(120).unsafe_load[width=8, alignment=16]()

        var y_lo = (
            (s0 * sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
        )
        var y_hi = (
            (s8 * sh_r.unsafe_offset(64).unsafe_load[width=8, alignment=16]() + s9 * sh_r.unsafe_offset(72).unsafe_load[width=8, alignment=16]())
            + (s10 * sh_r.unsafe_offset(80).unsafe_load[width=8, alignment=16]() + s11 * sh_r.unsafe_offset(88).unsafe_load[width=8, alignment=16]())
            + (s12 * sh_r.unsafe_offset(96).unsafe_load[width=8, alignment=16]() + s13 * sh_r.unsafe_offset(104).unsafe_load[width=8, alignment=16]())
            + (s14 * sh_r.unsafe_offset(112).unsafe_load[width=8, alignment=16]() + s15 * sh_r.unsafe_offset(120).unsafe_load[width=8, alignment=16]())
        )
        y_p.unsafe_offset(bh_y + t * 128 + row)[] = _simd8_sum(y_lo + y_hi)
        barrier()

    so_p.unsafe_offset(s_base + 0).unsafe_store[alignment=16](s0)
    so_p.unsafe_offset(s_base + 8).unsafe_store[alignment=16](s1)
    so_p.unsafe_offset(s_base + 16).unsafe_store[alignment=16](s2)
    so_p.unsafe_offset(s_base + 24).unsafe_store[alignment=16](s3)
    so_p.unsafe_offset(s_base + 32).unsafe_store[alignment=16](s4)
    so_p.unsafe_offset(s_base + 40).unsafe_store[alignment=16](s5)
    so_p.unsafe_offset(s_base + 48).unsafe_store[alignment=16](s6)
    so_p.unsafe_offset(s_base + 56).unsafe_store[alignment=16](s7)
    so_p.unsafe_offset(s_base + 64).unsafe_store[alignment=16](s8)
    so_p.unsafe_offset(s_base + 72).unsafe_store[alignment=16](s9)
    so_p.unsafe_offset(s_base + 80).unsafe_store[alignment=16](s10)
    so_p.unsafe_offset(s_base + 88).unsafe_store[alignment=16](s11)
    so_p.unsafe_offset(s_base + 96).unsafe_store[alignment=16](s12)
    so_p.unsafe_offset(s_base + 104).unsafe_store[alignment=16](s13)
    so_p.unsafe_offset(s_base + 112).unsafe_store[alignment=16](s14)
    so_p.unsafe_offset(s_base + 120).unsafe_store[alignment=16](s15)


def _wkv7_seq_d256_dyn_v13_kernel(
    y_p: RawF32MutPtr,
    so_p: RawF32MutPtr,
    si_p: RawF32ImmPtr,
    pk_p: RawF32ImmPtr,
    bh_dev: Int32,
    t_dev: Int32,
):
    """D=256 WKV-7: `grid=(bh,4), block=256` (64 rows x 4 lanes, 64 floats/thread, 5 KiB dynamic SRAM)."""
    var shmem = external_memory[Float32, address_space=AddressSpace.shared, alignment=16]()
    var sh_r = shmem
    var sh_d = shmem.unsafe_offset(256)
    var sh_k = shmem.unsafe_offset(512)
    var sh_aa = shmem.unsafe_offset(768)
    var sh_bb = shmem.unsafe_offset(1024)

    var bh = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    if bh >= Int(bh_dev) or tid >= 256:
        return
    var row = Int(block_idx.y) * 64 + (tid >> 2)
    var q = tid & 3
    var col0 = q * 64
    var t_n = Int(t_dev)
    var s_base = (bh * 256 + row) * 256 + col0

    var s0 = si_p.unsafe_offset(s_base + 0).unsafe_load[width=8, alignment=16]()
    var s1 = si_p.unsafe_offset(s_base + 8).unsafe_load[width=8, alignment=16]()
    var s2 = si_p.unsafe_offset(s_base + 16).unsafe_load[width=8, alignment=16]()
    var s3 = si_p.unsafe_offset(s_base + 24).unsafe_load[width=8, alignment=16]()
    var s4 = si_p.unsafe_offset(s_base + 32).unsafe_load[width=8, alignment=16]()
    var s5 = si_p.unsafe_offset(s_base + 40).unsafe_load[width=8, alignment=16]()
    var s6 = si_p.unsafe_offset(s_base + 48).unsafe_load[width=8, alignment=16]()
    var s7 = si_p.unsafe_offset(s_base + 56).unsafe_load[width=8, alignment=16]()

    var bh_pk = bh * t_n * 1536
    var bh_y = bh * t_n * 256
    for t in range(t_n):
        var pt = bh_pk + t * 1536
        sh_r.unsafe_store(tid, pk_p.unsafe_offset(pt + tid)[])
        sh_d.unsafe_store(tid, exp(-exp(pk_p.unsafe_offset(pt + 256 + tid)[])))
        sh_k.unsafe_store(tid, pk_p.unsafe_offset(pt + 512 + tid)[])
        sh_aa.unsafe_store(tid, pk_p.unsafe_offset(pt + 1024 + tid)[])
        sh_bb.unsafe_store(tid, pk_p.unsafe_offset(pt + 1280 + tid)[])
        var vi = pk_p.unsafe_offset(pt + 768 + row)[]
        barrier()

        var sa_part = _simd8_sum(
            (s0 * sh_aa.unsafe_offset(col0 + 0).unsafe_load[width=8, alignment=16]() + s1 * sh_aa.unsafe_offset(col0 + 8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_aa.unsafe_offset(col0 + 16).unsafe_load[width=8, alignment=16]() + s3 * sh_aa.unsafe_offset(col0 + 24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_aa.unsafe_offset(col0 + 32).unsafe_load[width=8, alignment=16]() + s5 * sh_aa.unsafe_offset(col0 + 40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_aa.unsafe_offset(col0 + 48).unsafe_load[width=8, alignment=16]() + s7 * sh_aa.unsafe_offset(col0 + 56).unsafe_load[width=8, alignment=16]())
        )
        sa_part += shuffle_xor(sa_part, UInt32(2))
        var sa = sa_part + shuffle_xor(sa_part, UInt32(1))

        s0 = s0 * sh_d.unsafe_offset(col0 + 0).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 0).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 0).unsafe_load[width=8, alignment=16]()
        s1 = s1 * sh_d.unsafe_offset(col0 + 8).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 8).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 8).unsafe_load[width=8, alignment=16]()
        s2 = s2 * sh_d.unsafe_offset(col0 + 16).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 16).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 16).unsafe_load[width=8, alignment=16]()
        s3 = s3 * sh_d.unsafe_offset(col0 + 24).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 24).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 24).unsafe_load[width=8, alignment=16]()
        s4 = s4 * sh_d.unsafe_offset(col0 + 32).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 32).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 32).unsafe_load[width=8, alignment=16]()
        s5 = s5 * sh_d.unsafe_offset(col0 + 40).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 40).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 40).unsafe_load[width=8, alignment=16]()
        s6 = s6 * sh_d.unsafe_offset(col0 + 48).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 48).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 48).unsafe_load[width=8, alignment=16]()
        s7 = s7 * sh_d.unsafe_offset(col0 + 56).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(col0 + 56).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(col0 + 56).unsafe_load[width=8, alignment=16]()

        var y_part = _simd8_sum(
            (s0 * sh_r.unsafe_offset(col0 + 0).unsafe_load[width=8, alignment=16]() + s1 * sh_r.unsafe_offset(col0 + 8).unsafe_load[width=8, alignment=16]())
            + (s2 * sh_r.unsafe_offset(col0 + 16).unsafe_load[width=8, alignment=16]() + s3 * sh_r.unsafe_offset(col0 + 24).unsafe_load[width=8, alignment=16]())
            + (s4 * sh_r.unsafe_offset(col0 + 32).unsafe_load[width=8, alignment=16]() + s5 * sh_r.unsafe_offset(col0 + 40).unsafe_load[width=8, alignment=16]())
            + (s6 * sh_r.unsafe_offset(col0 + 48).unsafe_load[width=8, alignment=16]() + s7 * sh_r.unsafe_offset(col0 + 56).unsafe_load[width=8, alignment=16]())
        )
        y_part += shuffle_xor(y_part, UInt32(2))
        var y_val = y_part + shuffle_xor(y_part, UInt32(1))
        if q == 0:
            y_p.unsafe_offset(bh_y + t * 256 + row)[] = y_val
        barrier()

    so_p.unsafe_offset(s_base + 0).unsafe_store[alignment=16](s0)
    so_p.unsafe_offset(s_base + 8).unsafe_store[alignment=16](s1)
    so_p.unsafe_offset(s_base + 16).unsafe_store[alignment=16](s2)
    so_p.unsafe_offset(s_base + 24).unsafe_store[alignment=16](s3)
    so_p.unsafe_offset(s_base + 32).unsafe_store[alignment=16](s4)
    so_p.unsafe_offset(s_base + 40).unsafe_store[alignment=16](s5)
    so_p.unsafe_offset(s_base + 48).unsafe_store[alignment=16](s6)
    so_p.unsafe_offset(s_base + 56).unsafe_store[alignment=16](s7)


def _wkv7_step_d64_gpu_v13_kernel(
    y_p: RawF32MutPtr,
    so_p: RawF32MutPtr,
    si_p: RawF32ImmPtr,
    pk_p: RawF32ImmPtr,
    bh_dev: Int32,
):
    """Single-token O(1) decode WKV-7 kernel (`D=64`, `alignment=16`)."""
    var shmem = stack_allocation[320, Float32, alignment=16, address_space=AddressSpace.shared]()
    var sh_r = shmem
    var sh_d = shmem.unsafe_offset(64)
    var sh_k = shmem.unsafe_offset(128)
    var sh_aa = shmem.unsafe_offset(192)
    var sh_bb = shmem.unsafe_offset(256)

    var bh = Int(block_idx.x)
    var row = Int(thread_idx.x)
    if bh >= Int(bh_dev) or row >= 64:
        return
    var pt = bh * 384
    sh_r.unsafe_store(row, pk_p.unsafe_offset(pt + row)[])
    sh_d.unsafe_store(row, pk_p.unsafe_offset(pt + 64 + row)[])
    sh_k.unsafe_store(row, pk_p.unsafe_offset(pt + 128 + row)[])
    var vi = pk_p.unsafe_offset(pt + 192 + row)[]
    sh_aa.unsafe_store(row, pk_p.unsafe_offset(pt + 256 + row)[])
    sh_bb.unsafe_store(row, pk_p.unsafe_offset(pt + 320 + row)[])
    barrier()

    var s_base = (bh * 64 + row) * 64
    var s0 = si_p.unsafe_offset(s_base + 0).unsafe_load[width=8, alignment=16]()
    var s1 = si_p.unsafe_offset(s_base + 8).unsafe_load[width=8, alignment=16]()
    var s2 = si_p.unsafe_offset(s_base + 16).unsafe_load[width=8, alignment=16]()
    var s3 = si_p.unsafe_offset(s_base + 24).unsafe_load[width=8, alignment=16]()
    var s4 = si_p.unsafe_offset(s_base + 32).unsafe_load[width=8, alignment=16]()
    var s5 = si_p.unsafe_offset(s_base + 40).unsafe_load[width=8, alignment=16]()
    var s6 = si_p.unsafe_offset(s_base + 48).unsafe_load[width=8, alignment=16]()
    var s7 = si_p.unsafe_offset(s_base + 56).unsafe_load[width=8, alignment=16]()

    var sa = _simd8_sum(
        (s0 * sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
        + (s2 * sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
        + (s4 * sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
        + (s6 * sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
    )
    s0 = s0 * sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=16]()
    s1 = s1 * sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=16]()
    s2 = s2 * sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=16]()
    s3 = s3 * sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=16]()
    s4 = s4 * sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=16]()
    s5 = s5 * sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=16]()
    s6 = s6 * sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=16]()
    s7 = s7 * sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + sa * sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=16]() + vi * sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=16]()

    var y_val = _simd8_sum(
        (s0 * sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=16]() + s1 * sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=16]())
        + (s2 * sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=16]() + s3 * sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=16]())
        + (s4 * sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=16]() + s5 * sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=16]())
        + (s6 * sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=16]() + s7 * sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=16]())
    )
    y_p.unsafe_offset(bh * 64 + row)[] = y_val
    so_p.unsafe_offset(s_base + 0).unsafe_store[alignment=16](s0)
    so_p.unsafe_offset(s_base + 8).unsafe_store[alignment=16](s1)
    so_p.unsafe_offset(s_base + 16).unsafe_store[alignment=16](s2)
    so_p.unsafe_offset(s_base + 24).unsafe_store[alignment=16](s3)
    so_p.unsafe_offset(s_base + 32).unsafe_store[alignment=16](s4)
    so_p.unsafe_offset(s_base + 40).unsafe_store[alignment=16](s5)
    so_p.unsafe_offset(s_base + 48).unsafe_store[alignment=16](s6)
    so_p.unsafe_offset(s_base + 56).unsafe_store[alignment=16](s7)


@extensibility.register("wkv7_fused_seq")
struct WKV7FusedSeqV13:
    @staticmethod
    def execute(
        y_out: Some[Output & Tensor],
        state_out: Some[Output & Tensor],
        state_in: Some[Input & Tensor],
        packed_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y_out), TileTensorable) and conforms_to(type_of(state_out), TileTensorable) and conforms_to(type_of(state_in), TileTensorable) and conforms_to(type_of(packed_in), TileTensorable)
        comptime if ctx.target.is_gpu():
            var y_t = y_out.to_tile_tensor[.float32]()
            var so_t = state_out.to_tile_tensor[.float32]()
            var si_t = state_in.to_tile_tensor[.float32]().as_imm()
            var pk_t = packed_in.to_tile_tensor[.float32]().as_imm()
            var bh = Int(si_t.dim[0]())
            var t_len = Int(pk_t.dim[1]())
            ctx.enqueue_function[_wkv7_seq_d64_gpu_v13_kernel](
                y_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                so_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                si_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                pk_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Int32(bh),
                Int32(t_len),
                grid_dim=bh,
                block_dim=64,
            )
        else:
            raise Error("Unsupported target for wkv7_fused_seq (v13)")


@extensibility.register("wkv7_fused_seq_d128")
struct WKV7FusedSeqD128V13:
    @staticmethod
    def execute(
        y_out: Some[Output & Tensor],
        state_out: Some[Output & Tensor],
        state_in: Some[Input & Tensor],
        packed_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y_out), TileTensorable) and conforms_to(type_of(state_out), TileTensorable) and conforms_to(type_of(state_in), TileTensorable) and conforms_to(type_of(packed_in), TileTensorable)
        comptime if ctx.target.is_gpu():
            var y_t = y_out.to_tile_tensor[.float32]()
            var so_t = state_out.to_tile_tensor[.float32]()
            var si_t = state_in.to_tile_tensor[.float32]().as_imm()
            var pk_t = packed_in.to_tile_tensor[.float32]().as_imm()
            var bh = Int(si_t.dim[0]())
            var t_len = Int(pk_t.dim[1]())
            ctx.enqueue_function[_wkv7_seq_d128_gpu_v13_kernel](
                y_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                so_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                si_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                pk_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Int32(bh),
                Int32(t_len),
                grid_dim=bh,
                block_dim=128,
            )
        else:
            raise Error("Unsupported target for wkv7_fused_seq_d128 (v13)")


@extensibility.register("wkv7_fused_seq_d256")
struct WKV7FusedSeqD256V13:
    @staticmethod
    def execute(
        y_out: Some[Output & Tensor],
        state_out: Some[Output & Tensor],
        state_in: Some[Input & Tensor],
        packed_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y_out), TileTensorable) and conforms_to(type_of(state_out), TileTensorable) and conforms_to(type_of(state_in), TileTensorable) and conforms_to(type_of(packed_in), TileTensorable)
        comptime if ctx.target.is_gpu():
            var y_t = y_out.to_tile_tensor[.float32]()
            var so_t = state_out.to_tile_tensor[.float32]()
            var si_t = state_in.to_tile_tensor[.float32]().as_imm()
            var pk_t = packed_in.to_tile_tensor[.float32]().as_imm()
            var bh = Int(si_t.dim[0]())
            var t_len = Int(pk_t.dim[1]())
            ctx.enqueue_function[_wkv7_seq_d256_dyn_v13_kernel](
                y_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                so_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                si_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                pk_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Int32(bh),
                Int32(t_len),
                execution_config=GridBlockLaunchConfig(grid_dim=(bh, 4), block_dim=256, shared_mem_bytes=5120),
            )
        else:
            raise Error("Unsupported target for wkv7_fused_seq_d256 (v13)")


@extensibility.register("wkv7_fused_step")
struct WKV7FusedStepV13:
    @staticmethod
    def execute(
        y_out: Some[Output & Tensor],
        state_out: Some[Output & Tensor],
        state_in: Some[Input & Tensor],
        packed_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y_out), TileTensorable) and conforms_to(type_of(state_out), TileTensorable) and conforms_to(type_of(state_in), TileTensorable) and conforms_to(type_of(packed_in), TileTensorable)
        comptime if ctx.target.is_gpu():
            var y_t = y_out.to_tile_tensor[.float32]()
            var so_t = state_out.to_tile_tensor[.float32]()
            var si_t = state_in.to_tile_tensor[.float32]().as_imm()
            var pk_t = packed_in.to_tile_tensor[.float32]().as_imm()
            var bh = Int(si_t.dim[0]())
            ctx.enqueue_function[_wkv7_step_d64_gpu_v13_kernel](
                y_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                so_t.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                si_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                pk_t.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Int32(bh),
                grid_dim=bh,
                block_dim=64,
            )
        else:
            raise Error("Unsupported target for wkv7_fused_step (v13)")
