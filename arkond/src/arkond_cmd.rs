//! Sprint 3 (`arkond v3.0`) — `arkond_native/src/arkond_cmd.rs`
//! ============================================================
//! Zero-Crate, Zero-Float (`0` `f32`/`f64`) Implementation of:
//!   1. `SlotPool<T>`: Pre-allocated generational `(slot, generation)` cartridge table
//!      with two-phase `detach` -> `finish_detached_recycle` (`vrooom-sched` P1 `"No-OOM"` policy).
//!   2. `TokenChunk` (`128 KiB`, `#[repr(C, align(64))]`): 64B-aligned Direct-Threaded
//!      command-token stream (`16 B TokenHeader { fn_ptr, opcode, flags, byte_len } + inline POD + end_sentinel`)
//!      with bounded tail-chain trampoline (`MAX_CP_TAIL_CHAIN = 16`, `vrooom-cmd` P1).
//!   3. `extern "C"` FFI Bindings & Coupled Differential Gate (`--self-test-all`) across ALL 11
//!      Zero-Float C11 modules (`arkond_mosaic_q18`, `arkond_int34_ar`, `hal_jacobi_unit_v12`,
//!      `hal_diloco_moe_merge_q18`, `hal_net2arkon_growth_q18`, `hal_hnet_dc_q14_18`,
//!      `hal_int34_sym_bitplane_q14_18`, `hal_ternary_wval_sparse_q14_18`, `hal_unhobblex_dag_q14_18`,
//!      `hal_openset_panel_q14_18`, `hal_q14_18`), plus `arkql_engine` & native CLI subcommands!

use crate::arkdb_imprint::{bytes_to_hex, json_escape, Sha256Hasher};
use crate::arkql_engine;
use crate::arktok02::{ArkTok02, Utf8StreamDecoder};
use crate::intfmt;
use crate::openset_accel;
use crate::rosa256::AlphabetRosa256;
use std::cell::UnsafeCell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Read, Seek, SeekFrom, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

// ============================================================================
// 1. Pre-Allocated Lock-Free Generational `SlotPool<T>` (Atomic Reader Epoch +
//    Two-Phase `&self` `detach` -> `finish_detached_recycle`, `vrooom-sched` P1)
// ============================================================================

const SL_FREE: u32 = 0;
const SL_WRITING: u32 = 1;
const SL_LIVE: u32 = 2;
const SL_DETACHED: u32 = 3;
const SL_RECYCLING: u32 = 4;
const SL_RETIRED: u32 = 5;
const SL_STATE_MASK: u64 = 0x7;

#[inline]
fn pack_slot_tag(gen: u32, state: u32) -> u64 {
    ((gen as u64) << 3) | ((state as u64) & SL_STATE_MASK)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenHandle {
    pub slot: u32,
    pub generation: u32,
}

#[repr(align(128))]
struct SlotEntry<T> {
    /// Atomically packs `(generation << 3) | state` to eliminate TOCTOU/ABA between `generation` and `state` checks!
    tag: AtomicU64,
    active_readers: AtomicU32,
    payload: UnsafeCell<Option<T>>,
}

// SAFETY: Concurrent access to `payload` is mediated by the single-word `AtomicU64` `SeqCst` Dekker state machine
// (`FREE(g) -> WRITING(g) -> LIVE(g) -> DETACHED(g) -> RECYCLING(g) -> FREE(g+1) | RETIRED`) and `active_readers`.
unsafe impl<T: Send + Sync> Sync for SlotEntry<T> {}
unsafe impl<T: Send> Send for SlotEntry<T> {}

pub struct SlotReadGuard<'a, T> {
    active_readers: &'a AtomicU32,
    val_ref: &'a T,
}

impl<'a, T> Deref for SlotReadGuard<'a, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        self.val_ref
    }
}

impl<'a, T> Drop for SlotReadGuard<'a, T> {
    fn drop(&mut self) {
        self.active_readers.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct SlotPool<T> {
    entries: Vec<SlotEntry<T>>,
    total_recycled: AtomicU64,
}

impl<T> SlotPool<T> {
    /// Pre-allocates `capacity` 128B-aligned slots upfront so runtime `insert` / `detach` / `recycle` perform `0` heap allocs.
    pub fn with_fixed_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let mut entries = Vec::with_capacity(cap);
        for _ in 0..cap {
            entries.push(SlotEntry {
                tag: AtomicU64::new(pack_slot_tag(1, SL_FREE)),
                active_readers: AtomicU32::new(0),
                payload: UnsafeCell::new(None),
            });
        }
        Self {
            entries,
            total_recycled: AtomicU64::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Lock-free `&self` slot allocation (`0` heap allocs, `"No-OOM"` fallible error if full).
    pub fn insert(&self, val: T) -> Result<GenHandle, &'static str> {
        for (idx, e) in self.entries.iter().enumerate() {
            let cur = e.tag.load(Ordering::Acquire);
            if (cur & SL_STATE_MASK) != SL_FREE as u64 {
                continue;
            }
            let gen = (cur >> 3) as u32;
            if e.tag
                .compare_exchange(
                    pack_slot_tag(gen, SL_FREE),
                    pack_slot_tag(gen, SL_WRITING),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                debug_assert_eq!(e.active_readers.load(Ordering::SeqCst), 0);
                // SAFETY: Exclusive ownership of `e.payload` is guaranteed while `tag == WRITING(gen)`
                // and `active_readers == 0` (enforced before transitioning to `FREE(gen)`).
                unsafe {
                    *e.payload.get() = Some(val);
                }
                e.tag.store(pack_slot_tag(gen, SL_LIVE), Ordering::SeqCst);
                return Ok(GenHandle {
                    slot: idx as u32,
                    generation: gen,
                });
            }
        }
        Err("ARK_ERR_SLOTPOOL_EXHAUSTED")
    }

    /// Lock-free atomic reader acquisition with `Acquire` pre-check (avoids cache-line ping-pong on stale handles).
    pub fn try_acquire_read(&self, h: GenHandle) -> Option<SlotReadGuard<'_, T>> {
        let e = self.entries.get(h.slot as usize)?;
        let want = pack_slot_tag(h.generation, SL_LIVE);
        if e.tag.load(Ordering::Acquire) != want {
            return None;
        }
        e.active_readers.fetch_add(1, Ordering::SeqCst);
        if e.tag.load(Ordering::SeqCst) == want {
            // SAFETY: `tag == LIVE(gen)` was observed AFTER `active_readers.fetch_add(1, SeqCst)`.
            // Any subsequent `finish_detached_recycle` transitions `DETACHED(gen) -> RECYCLING(gen)` and checks
            // `active_readers == 0` with `SeqCst`, so `payload` cannot be mutated or dropped until `SlotReadGuard::drop`.
            let opt_ref = unsafe { &*e.payload.get() };
            if let Some(ref val) = opt_ref {
                return Some(SlotReadGuard {
                    active_readers: &e.active_readers,
                    val_ref: val,
                });
            }
        }
        e.active_readers.fetch_sub(1, Ordering::SeqCst);
        None
    }

    pub fn is_live(&self, h: GenHandle) -> bool {
        let Some(e) = self.entries.get(h.slot as usize) else {
            return false;
        };
        e.tag.load(Ordering::Acquire) == pack_slot_tag(h.generation, SL_LIVE)
    }

    pub fn get_mut(&mut self, h: GenHandle) -> Option<&mut T> {
        let e = self.entries.get_mut(h.slot as usize)?;
        if e.tag.load(Ordering::Acquire) == pack_slot_tag(h.generation, SL_LIVE) {
            e.payload.get_mut().as_mut()
        } else {
            None
        }
    }

    /// Phase 1 (`&self` lock-free, ABA-free single `AtomicU64` CAS): `LIVE(g) -> DETACHED(g)`.
    pub fn detach(&self, h: GenHandle) -> bool {
        let Some(e) = self.entries.get(h.slot as usize) else {
            return false;
        };
        e.tag
            .compare_exchange(
                pack_slot_tag(h.generation, SL_LIVE),
                pack_slot_tag(h.generation, SL_DETACHED),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }

    /// Phase 2 (`&self` lock-free): Reclaims detached slots ONLY where `active_readers == 0`
    /// and bumps `generation` monotonically (retires slot at `u32::MAX` so generation can NEVER wrap/ABA!).
    pub fn finish_detached_recycle(&self) -> usize {
        let mut count = 0usize;
        for e in &self.entries {
            let cur = e.tag.load(Ordering::Acquire);
            if (cur & SL_STATE_MASK) != SL_DETACHED as u64
                || e.active_readers.load(Ordering::SeqCst) != 0
            {
                continue;
            }
            let gen = (cur >> 3) as u32;
            if e.tag
                .compare_exchange(
                    pack_slot_tag(gen, SL_DETACHED),
                    pack_slot_tag(gen, SL_RECYCLING),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_err()
            {
                continue;
            }
            // Symmetric Dekker re-check after publishing `RECYCLING(gen)`
            if e.active_readers.load(Ordering::SeqCst) != 0 {
                e.tag.store(pack_slot_tag(gen, SL_DETACHED), Ordering::SeqCst);
                continue;
            }
            // SAFETY: `tag == RECYCLING(gen)` (`!= LIVE`) and `active_readers == 0` under `SeqCst`,
            // so zero readers hold or can acquire a reference to `e.payload`.
            unsafe {
                *e.payload.get() = None;
            }
            self.total_recycled.fetch_add(1, Ordering::Relaxed);
            if gen == u32::MAX {
                e.tag.store(pack_slot_tag(gen, SL_RETIRED), Ordering::SeqCst);
            } else {
                e.tag.store(pack_slot_tag(gen + 1, SL_FREE), Ordering::SeqCst);
            }
            count += 1;
        }
        count
    }

    pub fn live_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| (e.tag.load(Ordering::Acquire) & SL_STATE_MASK) == SL_LIVE as u64)
            .count()
    }

    pub fn total_recycled_count(&self) -> u64 {
        self.total_recycled.load(Ordering::Acquire)
    }
}

// ============================================================================
// 2. 64B-Aligned `128 KiB` Direct-Threaded `TokenChunk` (`MAX_CP_TAIL_CHAIN = 16`)
// ============================================================================

pub const TOKEN_CHUNK_BYTES: usize = 131_072; // 128 KiB flat 64B-aligned command stream
pub const MAX_CP_TAIL_CHAIN: u32 = 16;

pub const OP_END_SENTINEL: u16 = 0;
pub const OP_ROUTE_MODE: u16 = 1;
pub const OP_DISCARD_INACTIVE_BRICKS: u16 = 2;
pub const OP_SAVEPOINT_CORE: u16 = 3;
pub const OP_BILATERAL_STAGE: u16 = 4;
pub const OP_CALLOSUM_BRIDGE: u16 = 5;
pub const OP_REALITY_VETO_CHECK: u16 = 6;
pub const OP_ARKQL_TOMOGRAPHY_PROBE: u16 = 7;
pub const OP_BILATERAL_READOUT: u16 = 8;

pub type TokenHandlerFn = fn(ctx: &mut ExecTraceCtx, payload_ptr: *const u8) -> bool;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TokenHeader {
    pub fn_ptr: Option<TokenHandlerFn>, // 8 B on 64-bit
    pub opcode: u16,                    // 2 B
    pub flags: u16,                     // 2 B
    pub byte_len: u32,                  // 4 B -> exact 16 B header!
}

#[repr(C, align(64))]
pub struct TokenChunk {
    buf: [u8; TOKEN_CHUNK_BYTES],
    write_cursor: usize,
    token_count: u32,
    sealed: bool,
}

pub struct LiveChunkExecParams {
    pub raw_handle: *mut c_void,
    pub chunk_s0: usize,
    pub chunk_t: i32,
    pub is_first_chunk: bool,
    pub is_final_chunk: bool,
    pub compute_last_logits: bool,
    pub auto_rollback_on_veto: bool,
    pub target_tok_for_veto: i32,
    pub gate_v3_q18: i32,
    pub gate_agentic_q18: i32,
    pub gate_step_commit_q18: i32,
    pub origin_tr_ptr: *const i32,
    pub rosa_ptr_ptr: *const i32,
    pub rosa_valid_ptr: *const i32,
    pub out_lp_mix_ptr: *mut i32,
}

pub struct ExecTraceCtx {
    pub routed_mode: i32,
    pub active_brick_mask: u32,
    pub executed_tokens: u32,
    pub trampoline_reentries: u32,
    pub callosum_bridges_fired: u32,
    pub savepoints_taken: u32,
    pub veto_checks: u32,
    pub arkql_probes_run: u32,
    pub rollbacks_triggered: u32,
    pub discarded_brick_kib: i32,
    pub last_veto_score_q18: i32,
    pub c11_error_code: i32,
    pub readout_count: u32,
    pub readout_valid: bool,
    pub stats_valid: bool,
    pub cached_stats3_q18: [i32; 3],
    pub last_arkql_probe_sha256: [u8; 32],
    pub live: Option<LiveChunkExecParams>,
    pub trace_hasher: Sha256Hasher,
}

impl ExecTraceCtx {
    pub fn new() -> Self {
        Self {
            routed_mode: 0,
            active_brick_mask: 0,
            executed_tokens: 0,
            trampoline_reentries: 0,
            callosum_bridges_fired: 0,
            savepoints_taken: 0,
            veto_checks: 0,
            arkql_probes_run: 0,
            rollbacks_triggered: 0,
            discarded_brick_kib: 0,
            last_veto_score_q18: 0,
            c11_error_code: 0,
            readout_count: 0,
            readout_valid: false,
            stats_valid: false,
            cached_stats3_q18: [0i32; 3],
            last_arkql_probe_sha256: [0u8; 32],
            live: None,
            trace_hasher: Sha256Hasher::new(),
        }
    }
}

fn th_end_sentinel(_ctx: &mut ExecTraceCtx, _payload: *const u8) -> bool {
    false
}

fn th_route_mode(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let mode = unsafe { i32::from_le_bytes(*(payload as *const [u8; 4])) };
    let mask = unsafe { u32::from_le_bytes(*(payload.add(4) as *const [u8; 4])) };
    ctx.routed_mode = mode;
    ctx.active_brick_mask = mask;
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"ROUTE:");
    ctx.trace_hasher.update(&mode.to_le_bytes());
    ctx.trace_hasher.update(&mask.to_le_bytes());
    true
}

fn th_discard_bricks(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let keep_mask = unsafe { u32::from_le_bytes(*(payload as *const [u8; 4])) };
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"DISCARD:");
    ctx.trace_hasher.update(&keep_mask.to_le_bytes());
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() && lv.is_first_chunk {
            ctx.discarded_brick_kib = unsafe {
                arkond_mosaic_q18_discard_inactive_bricks(lv.raw_handle, keep_mask)
            };
        }
    }
    true
}

fn th_savepoint(ctx: &mut ExecTraceCtx, _payload: *const u8) -> bool {
    ctx.savepoints_taken += 1;
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"SAVEPOINT;");
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() && lv.is_first_chunk {
            let rc = unsafe { arkond_mosaic_q18_state_op_us(lv.raw_handle, 3) };
            if rc < 0 {
                ctx.c11_error_code = rc as i32;
                return false;
            }
        }
    }
    true
}

fn th_bilateral_stage(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let layer = unsafe { u16::from_le_bytes(*(payload as *const [u8; 2])) };
    let brick_mask = unsafe { u16::from_le_bytes(*(payload.add(2) as *const [u8; 2])) };
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"STAGE:");
    ctx.trace_hasher.update(&layer.to_le_bytes());
    ctx.trace_hasher.update(&brick_mask.to_le_bytes());
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() {
            let rc = unsafe {
                arkond_mosaic_q18_chunk_exec_bilateral_layer(
                    lv.raw_handle,
                    layer as i32,
                    lv.chunk_t,
                    lv.origin_tr_ptr.add(lv.chunk_s0),
                    lv.rosa_ptr_ptr.add(lv.chunk_s0),
                    lv.rosa_valid_ptr.add(lv.chunk_s0),
                    lv.gate_v3_q18,
                    lv.gate_agentic_q18,
                    lv.gate_step_commit_q18,
                )
            };
            if rc != 0 {
                ctx.c11_error_code = rc;
                return false;
            }
        }
    }
    true
}

fn th_callosum_bridge(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let anchor = unsafe { u16::from_le_bytes(*(payload as *const [u8; 2])) };
    ctx.callosum_bridges_fired += 1;
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"CALLOSUM:");
    ctx.trace_hasher.update(&anchor.to_le_bytes());
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() {
            let rc = unsafe {
                arkond_mosaic_q18_chunk_exec_callosum(lv.raw_handle, anchor as i32, lv.chunk_t)
            };
            if rc != 0 {
                ctx.c11_error_code = rc;
                return false;
            }
        }
    }
    true
}

fn th_arkql_probe(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let hemi = unsafe { u16::from_le_bytes(*(payload as *const [u8; 2])) };
    let layer = unsafe { u16::from_le_bytes(*(payload.add(2) as *const [u8; 2])) };
    let head = unsafe { u16::from_le_bytes(*(payload.add(4) as *const [u8; 2])) };
    ctx.arkql_probes_run += 1;
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"ARKQL_PROBE:");
    ctx.trace_hasher.update(&hemi.to_le_bytes());
    ctx.trace_hasher.update(&layer.to_le_bytes());
    ctx.trace_hasher.update(&head.to_le_bytes());
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() && lv.is_final_chunk {
            let mut wkv64 = vec![0i32; 4096];
            let rc = unsafe {
                arkond_mosaic_q18_export_layer_head64_q18(
                    lv.raw_handle,
                    hemi as i32,
                    layer as i32,
                    head as i32,
                    wkv64.as_mut_ptr(),
                )
            };
            if rc == 0 {
                if let Ok(mut qeng) = arkql_engine::ArkqlLiveEngine::new(1, 1, wkv64, None, Vec::new(), None) {
                    if qeng.execute_script_json("INSPECT HEADS LIMIT 1;").is_ok() {
                        ctx.last_arkql_probe_sha256 = qeng.state_sha256_bytes();
                    }
                }
            }
        }
    }
    true
}

fn th_bilateral_readout(ctx: &mut ExecTraceCtx, _payload: *const u8) -> bool {
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"READOUT;");
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() && lv.is_final_chunk && lv.compute_last_logits && !lv.out_lp_mix_ptr.is_null() {
            let last_idx = lv.chunk_s0 + (lv.chunk_t as usize) - 1;
            let rp = unsafe { *lv.rosa_ptr_ptr.add(last_idx) };
            let rv = unsafe { *lv.rosa_valid_ptr.add(last_idx) };
            let mut st3 = [0i32; 3];
            let stats_ptr = if lv.auto_rollback_on_veto { st3.as_mut_ptr() } else { std::ptr::null_mut() };
            let rc = unsafe {
                arkond_mosaic_q18_chunk_readout_last(
                    lv.raw_handle,
                    lv.chunk_t,
                    rp,
                    rv,
                    lv.target_tok_for_veto,
                    lv.out_lp_mix_ptr,
                    stats_ptr,
                )
            };
            if rc != 0 {
                ctx.c11_error_code = rc;
                return false;
            }
            ctx.readout_count += 1;
            ctx.readout_valid = true;
            if lv.auto_rollback_on_veto {
                ctx.cached_stats3_q18 = st3;
                ctx.stats_valid = true;
            }
        }
    }
    true
}

fn th_veto_check(ctx: &mut ExecTraceCtx, payload: *const u8) -> bool {
    let thresh_q18 = unsafe { i32::from_le_bytes(*(payload as *const [u8; 4])) };
    ctx.veto_checks += 1;
    ctx.executed_tokens += 1;
    ctx.trace_hasher.update(b"VETO:");
    ctx.trace_hasher.update(&thresh_q18.to_le_bytes());
    if let Some(ref lv) = ctx.live {
        if !lv.raw_handle.is_null() && lv.is_final_chunk && lv.compute_last_logits {
            let mut st3 = ctx.cached_stats3_q18;
            // Reuse cached bilateral readout if `OP_BILATERAL_READOUT` already ran (`readout_count == 1` invariant!)
            let need_compute = !ctx.readout_valid || (lv.auto_rollback_on_veto && !ctx.stats_valid);
            if need_compute {
                let last_idx = lv.chunk_s0 + (lv.chunk_t as usize) - 1;
                let rp = unsafe { *lv.rosa_ptr_ptr.add(last_idx) };
                let rv = unsafe { *lv.rosa_valid_ptr.add(last_idx) };
                let stats_ptr = if lv.auto_rollback_on_veto {
                    st3.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let rc = unsafe {
                    arkond_mosaic_q18_chunk_readout_last(
                        lv.raw_handle,
                        lv.chunk_t,
                        rp,
                        rv,
                        lv.target_tok_for_veto,
                        lv.out_lp_mix_ptr,
                        stats_ptr,
                    )
                };
                if rc != 0 {
                    ctx.c11_error_code = rc;
                    return false;
                }
                ctx.readout_count += 1;
                ctx.readout_valid = true;
                if lv.auto_rollback_on_veto {
                    ctx.cached_stats3_q18 = st3;
                    ctx.stats_valid = true;
                }
            }
            if lv.auto_rollback_on_veto {
                let v1 = ((st3[1] as i64 * 2) / 11) as i32;
                let jn = (((st3[0] as i64) * (st3[1] as i64) + (1 << 17)) >> 18) as i32;
                let veto_q18 = v1.max(jn);
                ctx.last_veto_score_q18 = veto_q18;
                if thresh_q18 > 0 && veto_q18 > thresh_q18 {
                    let rc_rb = unsafe { arkond_mosaic_q18_state_op_us(lv.raw_handle, 4) };
                    if rc_rb < 0 {
                        ctx.c11_error_code = rc_rb as i32;
                        return false;
                    }
                    ctx.rollbacks_triggered += 1;
                    ctx.readout_valid = false;
                    ctx.stats_valid = false;
                }
            }
        }
    }
    true
}

impl TokenChunk {
    pub fn new_boxed() -> Box<Self> {
        let mut b = Box::new(Self {
            buf: [0u8; TOKEN_CHUNK_BYTES],
            write_cursor: 0,
            token_count: 0,
            sealed: false,
        });
        b.reset();
        b
    }

    pub fn reset(&mut self) {
        self.write_cursor = 0;
        self.token_count = 0;
        self.sealed = false;
    }

    pub fn is_64b_aligned(&self) -> bool {
        (self.buf.as_ptr() as usize) & 63 == 0
    }

    pub fn push_token(&mut self, fn_ptr: TokenHandlerFn, opcode: u16, flags: u16, pod: &[u8]) -> Result<(), &'static str> {
        if self.sealed {
            return Err("ARK_ERR_CHUNK_ALREADY_SEALED");
        }
        let hdr_sz = std::mem::size_of::<TokenHeader>();
        debug_assert_eq!(hdr_sz, 16);
        let raw_len = hdr_sz + pod.len();
        let aligned_len = (raw_len + 15) & !15; // 16B alignment for every TokenHeader
        // Reserve 16 B at the end for mandatory `end_sentinel` (`0` runtime bounds checks!)
        if self.write_cursor + aligned_len + 16 > TOKEN_CHUNK_BYTES {
            return Err("ARK_ERR_CHUNK_OVERFLOW");
        }
        let hdr = TokenHeader {
            fn_ptr: Some(fn_ptr),
            opcode,
            flags,
            byte_len: aligned_len as u32,
        };
        unsafe {
            let dst = self.buf.as_mut_ptr().add(self.write_cursor);
            std::ptr::write(dst as *mut TokenHeader, hdr);
            if !pod.is_empty() {
                std::ptr::copy_nonoverlapping(pod.as_ptr(), dst.add(hdr_sz), pod.len());
            }
            if aligned_len > raw_len {
                std::ptr::write_bytes(dst.add(raw_len), 0, aligned_len - raw_len);
            }
        }
        self.write_cursor += aligned_len;
        self.token_count += 1;
        Ok(())
    }

    pub fn seal_with_end_sentinel(&mut self) -> Result<(), &'static str> {
        if self.sealed {
            return Ok(());
        }
        if self.write_cursor + 16 > TOKEN_CHUNK_BYTES {
            return Err("ARK_ERR_CHUNK_OVERFLOW");
        }
        let sentinel = TokenHeader {
            fn_ptr: Some(th_end_sentinel),
            opcode: OP_END_SENTINEL,
            flags: 0,
            byte_len: 16,
        };
        unsafe {
            let dst = self.buf.as_mut_ptr().add(self.write_cursor);
            std::ptr::write(dst as *mut TokenHeader, sentinel);
        }
        self.write_cursor += 16;
        self.sealed = true;
        Ok(())
    }

    /// Compiles the Bilateral `Arkon-Mosaic 2x2` execution graph for `mode in 0..3` once at `route_prompt`!
    pub fn compile_mosaic_2x2_graph(&mut self, mode: i32, n_layers: u16, include_b9_b10: bool) -> Result<(), &'static str> {
        self.compile_mosaic_2x2_graph_for_handle(std::ptr::null_mut(), mode, n_layers, include_b9_b10, false)
    }

    /// Compiles a live Direct-Threaded `TokenChunk` bound to the exact layer/Callosum topology of `raw_handle`
    /// (with optional `OP_ARKQL_TOMOGRAPHY_PROBE` read-only live head inspection!).
    pub fn compile_mosaic_2x2_graph_for_handle(
        &mut self,
        raw_handle: *mut c_void,
        mode: i32,
        fallback_n_layers: u16,
        include_b9_b10: bool,
        include_arkql_probe: bool,
    ) -> Result<(), &'static str> {
        self.reset();
        let n_layers = if !raw_handle.is_null() {
            (unsafe { arkond_mosaic_q18_n_layers(raw_handle) }).max(1) as u16
        } else {
            fallback_n_layers.max(1)
        };
        let mut active_mask: u32 = match mode {
            0 => 0x03, // B1..B4 Domain Bricks
            1 => 0x04, // B5/B6 Echo-First ROSA
            2 => 0x07, // Domain + Echo-First
            _ => 0x0C, // Mode 3: B5/B6 + B7/B8 Multi-Step Agentic
        };
        if include_b9_b10 && mode >= 2 {
            active_mask |= 0x10; // B9/B10 Echo-Step-Probe Step-Commit
        }

        let mut pod8 = [0u8; 8];
        pod8[0..4].copy_from_slice(&mode.to_le_bytes());
        pod8[4..8].copy_from_slice(&active_mask.to_le_bytes());
        self.push_token(th_route_mode, OP_ROUTE_MODE, 0, &pod8)?;
        self.push_token(th_discard_bricks, OP_DISCARD_INACTIVE_BRICKS, 0, &active_mask.to_le_bytes())?;
        if mode >= 2 {
            self.push_token(th_savepoint, OP_SAVEPOINT_CORE, 0, &[])?;
        }

        let default_anchors: [u16; 4] = [0, 3, 6, 9];
        let probe_layer = n_layers.saturating_sub(1);
        for li in 0..n_layers {
            let mut st_pod = [0u8; 4];
            st_pod[0..2].copy_from_slice(&li.to_le_bytes());
            st_pod[2..4].copy_from_slice(&(active_mask as u16).to_le_bytes());
            self.push_token(th_bilateral_stage, OP_BILATERAL_STAGE, 0, &st_pod)?;

            let anc_opt: Option<u16> = if !raw_handle.is_null() {
                let s = unsafe { arkond_mosaic_q18_anchor_slot_for_layer(raw_handle, li as i32) };
                if s >= 0 { Some(s as u16) } else { None }
            } else {
                default_anchors.iter().position(|&a| a == li).map(|ai| ai as u16)
            };
            if let Some(anc_slot) = anc_opt {
                self.push_token(th_callosum_bridge, OP_CALLOSUM_BRIDGE, 0, &anc_slot.to_le_bytes())?;
            }
            if include_arkql_probe && li == probe_layer {
                let mut pr_pod = [0u8; 6];
                pr_pod[0..2].copy_from_slice(&0u16.to_le_bytes()); // hemi 0 (Left)
                pr_pod[2..4].copy_from_slice(&li.to_le_bytes());
                pr_pod[4..6].copy_from_slice(&0u16.to_le_bytes()); // head 0
                self.push_token(th_arkql_probe, OP_ARKQL_TOMOGRAPHY_PROBE, 0, &pr_pod)?;
            }
        }
        if mode >= 2 {
            let veto_thresh_q18: i32 = 222_822; // 0.85 * 2^18
            self.push_token(th_veto_check, OP_REALITY_VETO_CHECK, 0, &veto_thresh_q18.to_le_bytes())?;
        } else {
            self.push_token(th_bilateral_readout, OP_BILATERAL_READOUT, 0, &[])?;
        }
        self.seal_with_end_sentinel()
    }

    /// Executes a complete multi-token `Q14.18` forward pass strictly through the Direct-Threaded
    /// `TokenChunk` trampoline (`MAX_CP_TAIL_CHAIN = 16`) across `T_chunk <= 32` windows (`0` C layer-loop!).
    pub fn execute_live_mosaic_prefill(
        &self,
        raw_handle: *mut c_void,
        token_ids: &[i32],
        origin_trusted_q18: &[i32],
        rosa_ptr_tok: &[i32],
        rosa_valid_q18: &[i32],
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        compute_last_logits: bool,
        auto_rollback_on_veto: bool,
        out_last_lp_mix_q18: Option<&mut [i32]>,
    ) -> Result<ExecTraceCtx, String> {
        self.execute_live_mosaic_prefill_ex(
            raw_handle,
            token_ids,
            origin_trusted_q18,
            rosa_ptr_tok,
            rosa_valid_q18,
            gate_v3_q18,
            gate_agentic_q18,
            gate_step_commit_q18,
            compute_last_logits,
            auto_rollback_on_veto,
            true,
            out_last_lp_mix_q18,
        )
    }

    pub fn execute_live_mosaic_prefill_ex(
        &self,
        raw_handle: *mut c_void,
        token_ids: &[i32],
        origin_trusted_q18: &[i32],
        rosa_ptr_tok: &[i32],
        rosa_valid_q18: &[i32],
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        compute_last_logits: bool,
        auto_rollback_on_veto: bool,
        run_first_chunk_ops: bool,
        out_last_lp_mix_q18: Option<&mut [i32]>,
    ) -> Result<ExecTraceCtx, String> {
        self.execute_live_mosaic_prefill_v323(
            raw_handle,
            token_ids,
            origin_trusted_q18,
            rosa_ptr_tok,
            rosa_valid_q18,
            gate_v3_q18,
            gate_agentic_q18,
            gate_step_commit_q18,
            compute_last_logits,
            auto_rollback_on_veto,
            run_first_chunk_ops,
            false,
            out_last_lp_mix_q18,
        )
    }

    pub fn execute_live_mosaic_prefill_v323(
        &self,
        raw_handle: *mut c_void,
        token_ids: &[i32],
        origin_trusted_q18: &[i32],
        rosa_ptr_tok: &[i32],
        rosa_valid_q18: &[i32],
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        compute_last_logits: bool,
        auto_rollback_on_veto: bool,
        run_first_chunk_ops: bool,
        allow_l_only: bool,
        out_last_lp_mix_q18: Option<&mut [i32]>,
    ) -> Result<ExecTraceCtx, String> {
        if raw_handle.is_null() {
            return Err("ARK_ERR_NULL_HANDLE".to_string());
        }
        if token_ids.is_empty() {
            return Ok(ExecTraceCtx::new());
        }
        let t_cap = (unsafe { arkond_mosaic_q18_workspace_t_cap(raw_handle) }).max(1) as usize;
        let n_tokens = token_ids.len();
        let out_ptr: *mut i32 = match out_last_lp_mix_q18 {
            Some(sl) => sl.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };

        let mut agg_ctx = ExecTraceCtx::new();
        let mut s0 = 0usize;
        while s0 < n_tokens {
            let chunk_t = (n_tokens - s0).min(t_cap);
            let is_first = run_first_chunk_ops && (s0 == 0);
            let is_final = (s0 + chunk_t) == n_tokens;

            let rc_b = unsafe {
                arkond_mosaic_q18_chunk_begin_ex(
                    raw_handle,
                    token_ids.as_ptr().add(s0),
                    origin_trusted_q18.as_ptr().add(s0),
                    rosa_ptr_tok.as_ptr().add(s0),
                    rosa_valid_q18.as_ptr().add(s0),
                    gate_v3_q18,
                    gate_agentic_q18,
                    gate_step_commit_q18,
                    chunk_t as i32,
                    if allow_l_only { 1 } else { 0 },
                )
            };
            if rc_b != 0 {
                return Err(format!("arkond_mosaic_q18_chunk_begin_ex failed: rc={}", rc_b));
            }
            agg_ctx.live = Some(LiveChunkExecParams {
                raw_handle,
                chunk_s0: s0,
                chunk_t: chunk_t as i32,
                is_first_chunk: is_first,
                is_final_chunk: is_final,
                compute_last_logits,
                auto_rollback_on_veto,
                target_tok_for_veto: 0,
                gate_v3_q18,
                gate_agentic_q18,
                gate_step_commit_q18,
                origin_tr_ptr: origin_trusted_q18.as_ptr(),
                rosa_ptr_ptr: rosa_ptr_tok.as_ptr(),
                rosa_valid_ptr: rosa_valid_q18.as_ptr(),
                out_lp_mix_ptr: out_ptr,
            });
            let tr_res = self.execute_trampoline(&mut agg_ctx);
            unsafe {
                arkond_mosaic_q18_chunk_end(raw_handle);
            }
            tr_res.map_err(|e| e.to_string())?;
            if agg_ctx.c11_error_code != 0 {
                return Err(format!("TokenChunk C11 handler failed: rc={}", agg_ctx.c11_error_code));
            }
            s0 += chunk_t;
        }
        agg_ctx.live = None;
        Ok(agg_ctx)
    }

    /// Executes the sealed `TokenChunk` using a bounded tail-chain trampoline (`MAX_CP_TAIL_CHAIN = 16`,
    /// `0` slice bounds checks per token via mandatory `end_sentinel`, `0` Win32 1 MB stack overflow!).
    pub fn execute_trampoline(&self, ctx: &mut ExecTraceCtx) -> Result<(), &'static str> {
        if !self.sealed {
            return Err("ARK_ERR_CHUNK_NOT_SEALED");
        }
        let mut cursor_ptr = self.buf.as_ptr();
        loop {
            ctx.trampoline_reentries += 1;
            let mut budget = MAX_CP_TAIL_CHAIN;
            let mut keep_running = true;
            while budget > 0 {
                let hdr = unsafe { std::ptr::read(cursor_ptr as *const TokenHeader) };
                let Some(handler) = hdr.fn_ptr else {
                    keep_running = false;
                    break;
                };
                if !handler(ctx, unsafe { cursor_ptr.add(16) }) {
                    keep_running = false;
                    break;
                }
                cursor_ptr = unsafe { cursor_ptr.add(hdr.byte_len as usize) };
                budget -= 1;
            }
            if !keep_running {
                break;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 3. `extern "C"` FFI Bindings to the 8 Newly Unified Zero-Float C11 Modules
// ============================================================================

extern "C" {
    // Module 11: `arkond_mosaic_q18.c`
    pub fn arkon_q18_simd_backend_name() -> *const c_char;
    pub fn arkon_q18_bench_power_gemm_mt_us(
        u16_in: *const u16,
        al_in_f32_bits: *const u32,
        d_in1: i32,
        d_mid: i32,
        u16_out: *const u16,
        al_out_f32_bits: *const u32,
        d_out2: i32,
        hb_q18: *const i32,
        neg_m8: *const u64,
        t_toks: i32,
        n_threads: i32,
        use_zero_skip: i32,
        force_scalar: i32,
        n_iters: i32,
        y_out_q18: *mut i32,
    ) -> u64;
    pub fn arkond_mosaic_q18_write_synthetic_arkpwr02(path: *const c_char, mini: i32, seed: u64) -> i32;
    pub fn arkond_mosaic_q18_write_synthetic_arkpwr03(path: *const c_char, mini: i32, seed: u64) -> i32;
    pub fn arkon_q18_unpack_4in13_row16(pk13: *const u8, lut8192: *const u16, out16: *mut u8);
    pub fn arkond_mosaic_q18_open_arkpwr02_mmap(path: *const c_char, n_threads: i32, out_err: *mut i32) -> *mut c_void;
    pub fn arkond_mosaic_q18_set_use_coarse4(handle: *mut c_void, enabled: i32);
    pub fn arkond_mosaic_q18_set_force_scalar(handle: *mut c_void, force_scalar: i32);
    pub fn arkond_mosaic_q18_is_arkpwr03(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_get_container_flags(handle: *mut c_void) -> u32;
    pub fn arkond_mosaic_q18_set_active_threads(handle: *mut c_void, act_t1: i32, act_pf: i32);
    pub fn arkond_mosaic_q18_get_active_threads(handle: *mut c_void, out_t1: *mut i32, out_pf: *mut i32, out_max: *mut i32);
    pub fn arkond_mosaic_q18_autotune_threads(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_get_autotune_stats(handle: *mut c_void, out4_us: *mut u64, out_probe_kib: *mut u32);
    pub fn arkond_mosaic_q18_set_early_exit(handle: *mut c_void, enabled: i32, thresh_lp_q18: i32, min_rosa_q18: i32);
    pub fn arkond_mosaic_q18_set_early_exit_margin(handle: *mut c_void, hi_conf_lp_q18: i32, min_margin_lp_q18: i32);
    pub fn arkond_mosaic_q18_is_causal_r2l_zero(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_get_early_exit_stats(handle: *mut c_void, out_hits: *mut u64, out_total: *mut u64);
    pub fn arkond_mosaic_q18_set_swork_i16(handle: *mut c_void, enabled: i32) -> i32;
    pub fn arkond_mosaic_q18_get_swork_i16(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_get_coarse4_avg_kept(handle: *mut c_void) -> u64;
    pub fn arkond_mosaic_q18_set_profiler(handle: *mut c_void, enabled: i32);
    pub fn arkond_mosaic_q18_get_profiler(handle: *mut c_void, out11: *mut u64);
    pub fn arkond_mosaic_q18_destroy(handle: *mut c_void);
    pub fn arkond_mosaic_q18_vocab_size(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_n_layers(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_anchor_slot_for_layer(handle: *mut c_void, li: i32) -> i32;
    pub fn arkond_mosaic_q18_workspace_t_cap(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_host_ram_mib() -> u64;
    pub fn arkond_mosaic_q18_discard_inactive_bricks(handle: *mut c_void, active_brick_mask: u32) -> i32;
    pub fn arkond_mosaic_q18_state_op_us(handle: *mut c_void, op_code: i32) -> i64;
    pub fn arkond_mosaic_q18_pad_slot_op_us(handle: *mut c_void, slot_idx: i32, is_save: i32) -> i64;
    pub fn arkond_mosaic_q18_chunk_begin_ex(
        handle: *mut c_void,
        token_ids: *const i32,
        origin_trusted_q18: *const i32,
        rosa_ptr_tok: *const i32,
        rosa_valid_q18: *const i32,
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        t_toks: i32,
        allow_l_only: i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_chunk_exec_bilateral_layer(
        handle: *mut c_void,
        li: i32,
        t_toks: i32,
        origin_trusted_q18: *const i32,
        rosa_ptr_tok: *const i32,
        rosa_valid_q18: *const i32,
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_chunk_exec_callosum(handle: *mut c_void, anc_slot: i32, t_toks: i32) -> i32;
    pub fn arkond_mosaic_q18_chunk_readout_last(
        handle: *mut c_void,
        t_toks: i32,
        rosa_ptr_tok: i32,
        rosa_valid_q18: i32,
        target_tok_for_veto: i32,
        out_lp_mix_q18: *mut i32,
        out_stats3_q18: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_chunk_end(handle: *mut c_void);
    pub fn arkond_mosaic_q18_export_layer_head64_q18(
        handle: *mut c_void,
        hemi_id: i32,
        li: i32,
        head_idx: i32,
        out_4096_q18: *mut i32,
    ) -> i32;
    pub fn arkon_q18_shared_cache64k_self_test(out_discarded_kib: *mut i32, out_api_kind: *mut i32) -> i32;
    pub fn arkon_q18_rosa256_shiftxor(
        row: *const i32,
        t_len: i32,
        out_ptr_tok: *mut i32,
        out_order: *mut i32,
    );
    pub fn arkond_mosaic_q18_route_prompt(
        handle: *mut c_void,
        tail_ids: *const i32,
        n_tail: i32,
        struct_feats_q18: *const i32,
        out_mode: *mut i32,
        out_probs_q18: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_prefill_tokens(
        handle: *mut c_void,
        token_ids: *const i32,
        origin_trusted_q18: *const i32,
        rosa_ptr_tok: *const i32,
        rosa_valid_q18: *const i32,
        n_tokens: i32,
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        compute_last_logits: i32,
        target_ids: *const i32,
        veto_s0: i32,
        veto_e0: i32,
        out_last_lp_mix_q18: *mut i32,
        out_veto2_q18: *mut i32,
        out_span_preds: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_step_token(
        handle: *mut c_void,
        token_id: i32,
        origin_trusted_q18: i32,
        rosa_ptr_tok: i32,
        rosa_valid_q18: i32,
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        compute_logits: i32,
        target_tok_for_veto: i32,
        out_lp_mix_q18: *mut i32,
        out_stats2_q18: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_unit_teach(
        handle: *mut c_void,
        key_utf8: *const u8,
        key_len: usize,
        val_utf8: *const u8,
        val_len: usize,
        ctx_hash: u32,
    ) -> i32;
    pub fn arkond_mosaic_q18_unit_query(
        handle: *mut c_void,
        key_utf8: *const u8,
        key_len: usize,
        out_gate_q18: *mut i32,
        out_slot_id: *mut i32,
        out_y_head8_q18: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_unit_sleep(handle: *mut c_void, out_sweeps: *mut i32, out_fnv64: *mut u64) -> i32;
    pub fn arkond_mosaic_q18_spec_save_exact(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_spec_abort_exact(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_spec_commit_exact(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_verify_draft_k(
        handle: *mut c_void,
        draft_ids: *const i32,
        k_in: i32,
        origin_trusted_q18: *const i32,
        rosa_ptr_tok: *const i32,
        rosa_valid_q18: *const i32,
        gate_v3_q18: i32,
        gate_agentic_q18: i32,
        gate_step_commit_q18: i32,
        out_accepted: *mut i32,
        out_next_tok: *mut i32,
        out_last_lp_mix_q18: *mut i32,
    ) -> i32;
    pub fn arkond_mosaic_q18_unit_export_le(handle: *mut c_void, dst: *mut u8, cap: usize) -> usize;
    pub fn arkond_mosaic_q18_unit_import_le(handle: *mut c_void, src: *const u8, len: usize) -> i32;
    pub fn arkond_mosaic_q18_state_fnv64(handle: *mut c_void, hemi_id: i32) -> u64;
    pub fn arkond_mosaic_q18_state_fnv64_noflush(handle: *mut c_void, hemi_id: i32) -> u64;
    pub fn arkond_mosaic_q18_get_pending_r_count(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_flush_pending_r(handle: *mut c_void);
    pub fn arkond_mosaic_q18_get_last_best_tok(handle: *mut c_void) -> i32;
    pub fn arkond_mosaic_q18_self_test(
        tmp_arkpwr2_path: *const c_char,
        out_simd_state_fnv64: *mut u64,
        out_scalar_state_fnv64: *mut u64,
        out_logits_fnv64: *mut u64,
        out_discarded_kib: *mut i32,
        out_unit_sleep_fnv64: *mut u64,
    ) -> i32;

    // Module 10: `arkond_int34_ar.c`
    pub fn arkond_arkar_cli_entry(argc: c_int, argv: *mut *mut c_char) -> c_int;

    // Module 7: `hal_jacobi_unit_v12.c`
    pub fn hal_jacobi_svd_q18_v12(
        s_in: *const i32,
        conv_shift: i32,
        r_trunc: i32,
        max_sweeps: i32,
        u_out: *mut i32,
        sigma_out: *mut i32,
        v_out: *mut i32,
        sr_out: *mut i32,
        fnv_per_sweep: *mut u64,
        out_sweeps: *mut i32,
        out_total_rot: *mut i32,
        out_max_unitarity_lsb: *mut i32,
    ) -> i32;

    // Module 8: `hal_diloco_moe_merge_q18.c`
    pub fn hal_diloco_outer_nesterov_kw_q18(
        w_base: *const i32,
        w_workers_flat: *const i32,
        alphas_q18: *const i32,
        k_workers: i32,
        u_outer_io: *mut i32,
        w_merged_out: *mut i32,
        n_elems: i32,
        mu_nesterov_q18: i32,
        eta_outer_q18: i32,
        ties_sign_guard: i32,
        out_sign_conflicts: *mut i32,
    ) -> u64;
    pub fn hal_moe_align_worker_to_ref_q18(
        n_exp: i32,
        d_model: i32,
        d_ff_exp: i32,
        r_ref: *const i32,
        win_ref: *const i32,
        wout_ref: *const i32,
        r_k: *const i32,
        rb_k: *const i32,
        win_k: *const i32,
        wout_k: *const i32,
        align_experts: i32,
        align_neurons: i32,
        r_aligned_out: *mut i32,
        rb_aligned_out: *mut i32,
        win_aligned_out: *mut i32,
        wout_aligned_out: *mut i32,
        expert_perm_out: *mut i32,
    ) -> i32;

    // Module 9: `hal_net2arkon_growth_q18.c`
    pub fn hal_net2arkon_widen_ffn_2x_q18(
        d_model: i32,
        d_ff: i32,
        win_parent: *const i32,
        wout_parent: *const i32,
        seed: u64,
        asym_shift: i32,
        win_2x_out: *mut i32,
        wout_2x_out: *mut i32,
    ) -> u64;
    pub fn hal_net2arkon_upcycle_moe_2x_q18(
        n_exp: i32,
        d_model: i32,
        d_ff_exp: i32,
        r_parent: *const i32,
        rb_parent: *const i32,
        win_parent: *const i32,
        wout_parent: *const i32,
        seed: u64,
        asym_shift: i32,
        preserve_2w_sum: i32,
        r_2e_out: *mut i32,
        rb_2e_out: *mut i32,
        win_2e_out: *mut i32,
        wout_2e_out: *mut i32,
    ) -> u64;
    pub fn hal_net2arkon_forward_stack_q18(
        n_tokens: i32,
        n_layers: i32,
        d_model: i32,
        d_ff_sh: i32,
        n_exp: i32,
        d_ff_exp: i32,
        top_k: i32,
        x_seq_in: *const i32,
        decay_q18: *const i32,
        w_tm_in: *const i32,
        w_tm_out: *const i32,
        w_sh_in: *const i32,
        w_sh_out: *const i32,
        w_router: *const i32,
        w_exp_in: *const i32,
        w_exp_out: *const i32,
        x_seq_out: *mut i32,
    ) -> u64;

    // Module 4: `hal_hnet_dc_q14_18.c`
    pub fn arkhnet_routing_lowrank_step_q18(
        h_prev_q18: *const i32,
        h_cur_q18: *const i32,
        u_q_q18: *const i32,
        v_q_q18: *const i32,
        u_k_q18: *const i32,
        v_k_q18: *const i32,
        d: c_int,
        r: c_int,
        has_seen: c_int,
        raw_byte: u8,
        enforce_utf8_atomic: c_int,
        q_scratch_q18: *mut i32,
        k_scratch_q18: *mut i32,
        z_scratch_q18: *mut i32,
        out_p_q18: *mut i32,
        h_prev_next_q18: *mut i32,
    ) -> i32;

    // Module 6: `hal_int34_sym_bitplane_q14_18.c`
    pub fn arkint_pack_4plane_to_nibble(
        sg: *const u8,
        m0: *const u8,
        m1: *const u8,
        m2: *const u8,
        nib_out: *mut u8,
        d_in: i32,
        d_out: i32,
    );
    pub fn arkint_int4_4plane_colmajor_u16_q24(
        x_q18: *const i32,
        sg: *const u8,
        m0: *const u8,
        m1: *const u8,
        m2: *const u8,
        scales_u16: *const u16,
        acc_scratch: *mut i32,
        out_q18: *mut i32,
        d_in: i32,
        d_out: i32,
    );
    pub fn arkint_int4_nibble_colmajor_u16_q24(
        x_q18: *const i32,
        nib: *const u8,
        scales_u16: *const u16,
        acc_scratch: *mut i32,
        out_q18: *mut i32,
        d_in: i32,
        d_out: i32,
    );

    // Module 5: `hal_ternary_wval_sparse_q14_18.c`
    pub fn arkwval_bitmask_zeroskip_q18(
        pos_rows: *const u64,
        neg_rows: *const u64,
        act_mask: *const u64,
        x_q18: *const i32,
        d_in: c_int,
        d_out: c_int,
        out_q18: *mut i32,
    ) -> c_int;

    // Module 2: `hal_openset_panel_q14_18.c`
    pub fn arktpn_kpad(k: usize) -> usize;
    pub fn arktpn_panel_stride(k: usize) -> usize;
    pub fn arktpn_repack_from_i8(
        w_i8: *const i8,
        grp_scale_q16: *const i32,
        rows: usize,
        k: usize,
        out_panels: *mut u8,
    );
    pub fn arktpn_quantize_act_q16(
        x_q16: *const i64,
        k: usize,
        out_blocks: *mut ArktpnActBlock32C,
    );
    pub fn arktpn_gemm_q16(
        panels: *const u8,
        rows: usize,
        k: usize,
        act_batch: *const ArktpnActBlock32C,
        b_tokens: i32,
        skip_zero_blocks: i32,
        out_q16: *mut i64,
    ) -> i64;
    pub fn arktpn_reference_scalar_q16(
        w_i8: *const i8,
        grp_scale_q16: *const i32,
        rows: usize,
        k: usize,
        act_batch: *const ArktpnActBlock32C,
        b_tokens: i32,
        out_q16: *mut i64,
    );

    // Module 3: `hal_unhobblex_dag_q14_18.c`
    pub fn arkuhx_dag_serial_ref_q18(
        slots_q18: *mut i32,
        n_slots_total: usize,
        tasks: *const ArkuhxSlotTaskC,
        n_tasks: usize,
    );
    pub fn arkuhx_dag_exec_q18(
        slots_q18: *mut i32,
        n_slots_total: usize,
        tasks: *const ArkuhxSlotTaskC,
        n_tasks: usize,
        n_threads: c_int,
        min_tasks_for_parallel: usize,
    ) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArktpnActBlock32C {
    pub q: [i8; 32],
    pub neg_asum: i32,
    pub b_shift: i32,
    pub nonzero: u32,
}

impl Default for ArktpnActBlock32C {
    fn default() -> Self {
        Self {
            q: [0i8; 32],
            neg_asum: 0,
            b_shift: 7,
            nonzero: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArkuhxSlotTaskC {
    pub slots: [i32; 4],
    pub n_slots: i32,
    pub decay_q18: i32,
    pub delta_q18: i32,
    pub work_iters: i32,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn sha256_i32_le(xs: &[i32]) -> String {
    let mut h = Sha256Hasher::new();
    for &v in xs {
        h.update(&v.to_le_bytes());
    }
    bytes_to_hex(&h.finalize())
}

// ============================================================================
// 4. Native Subcommands: `run-arkar`, `merge-diloco`, `grow-ckpt`, `chat`,
//    and Coupled Differential Gate `--self-test-all`
// ============================================================================

pub fn cmd_run_arkar(arkar_args: &[String]) -> Result<(), String> {
    let mut cstrings: Vec<CString> = Vec::with_capacity(arkar_args.len() + 1);
    cstrings.push(CString::new("arkond-arkar").unwrap());
    for a in arkar_args {
        cstrings.push(CString::new(a.as_str()).map_err(|e| format!("Invalid arg: {}", e))?);
    }
    let mut ptrs: Vec<*mut c_char> = cstrings.iter().map(|cs| cs.as_ptr() as *mut c_char).collect();
    let rc = unsafe { arkond_arkar_cli_entry(ptrs.len() as c_int, ptrs.as_mut_ptr()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("arkond_arkar_cli_entry exited with code {}", rc))
    }
}

pub fn cmd_merge_diloco(
    k_workers: usize,
    n_elems: usize,
    mu_q18: i32,
    eta_q18: i32,
    ties: bool,
    out_bin: Option<&Path>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let kw = k_workers.clamp(2, 16);
    let ne = n_elems.clamp(16, 1_048_576);
    let mut seed: u64 = 0x2026_1228_D110_C001;

    let mut w_base = vec![0i32; ne];
    for v in &mut w_base {
        *v = ((splitmix64(&mut seed) % 262_144) as i32) - 131_072;
    }
    let mut w_workers = vec![0i32; kw * ne];
    for wk in 0..kw {
        for i in 0..ne {
            let delta = ((splitmix64(&mut seed) % 32_768) as i32) - 16_384;
            w_workers[wk * ne + i] = w_base[i].saturating_add(delta);
        }
    }
    let base_alpha = 262_144i32 / (kw as i32);
    let mut alphas = vec![base_alpha; kw];
    alphas[0] += 262_144 - base_alpha * (kw as i32);

    let mut u_outer = vec![0i32; ne];
    let mut w_merged = vec![0i32; ne];
    let mut conflicts: i32 = 0;

    let fnv64 = unsafe {
        hal_diloco_outer_nesterov_kw_q18(
            w_base.as_ptr(),
            w_workers.as_ptr(),
            alphas.as_ptr(),
            kw as i32,
            u_outer.as_mut_ptr(),
            w_merged.as_mut_ptr(),
            ne as i32,
            mu_q18,
            eta_q18,
            if ties { 1 } else { 0 },
            &mut conflicts,
        )
    };

    // Also verify 2-level Hungarian MoE worker alignment (`E=4, D=16, D_ff=8`)
    let (e_cnt, dm, df) = (4usize, 16usize, 8usize);
    let mut r_ref = vec![0i32; dm * e_cnt];
    let mut rb_ref = vec![0i32; e_cnt];
    let mut win_ref = vec![0i32; e_cnt * dm * df];
    let mut wout_ref = vec![0i32; e_cnt * df * dm];
    for v in &mut r_ref { *v = ((splitmix64(&mut seed) % 131_072) as i32) - 65_536; }
    for v in &mut rb_ref { *v = ((splitmix64(&mut seed) % 16_384) as i32) - 8_192; }
    for v in &mut win_ref { *v = ((splitmix64(&mut seed) % 131_072) as i32) - 65_536; }
    for v in &mut wout_ref { *v = ((splitmix64(&mut seed) % 131_072) as i32) - 65_536; }

    // Permute worker B's experts `[2, 0, 3, 1]` and recover exact alignment!
    let perm_true = [2usize, 0, 3, 1];
    let mut r_b = vec![0i32; dm * e_cnt];
    let mut rb_b = vec![0i32; e_cnt];
    let mut win_b = vec![0i32; e_cnt * dm * df];
    let mut wout_b = vec![0i32; e_cnt * df * dm];
    for e_dst in 0..e_cnt {
        let e_src = perm_true[e_dst];
        rb_b[e_dst] = rb_ref[e_src];
        for i in 0..dm {
            r_b[i * e_cnt + e_dst] = r_ref[i * e_cnt + e_src];
        }
        win_b[e_dst * dm * df..(e_dst + 1) * dm * df]
            .copy_from_slice(&win_ref[e_src * dm * df..(e_src + 1) * dm * df]);
        wout_b[e_dst * df * dm..(e_dst + 1) * df * dm]
            .copy_from_slice(&wout_ref[e_src * df * dm..(e_src + 1) * df * dm]);
    }
    let mut r_al = vec![0i32; dm * e_cnt];
    let mut rb_al = vec![0i32; e_cnt];
    let mut win_al = vec![0i32; e_cnt * dm * df];
    let mut wout_al = vec![0i32; e_cnt * df * dm];
    let mut perm_rec = [0i32; 4];
    let swapped = unsafe {
        hal_moe_align_worker_to_ref_q18(
            e_cnt as i32, dm as i32, df as i32,
            r_ref.as_ptr(), win_ref.as_ptr(), wout_ref.as_ptr(),
            r_b.as_ptr(), rb_b.as_ptr(), win_b.as_ptr(), wout_b.as_ptr(),
            1, 1,
            r_al.as_mut_ptr(), rb_al.as_mut_ptr(), win_al.as_mut_ptr(), wout_al.as_mut_ptr(),
            perm_rec.as_mut_ptr(),
        )
    };

    if let Some(op) = out_bin {
        let mut raw = Vec::with_capacity(ne * 4);
        for &v in &w_merged {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(op, &raw).map_err(|e| format!("Write error {}: {}", op.display(), e))?;
    }

    let sha = sha256_i32_le(&w_merged);
    let aligned_sha = sha256_i32_le(&win_al);
    let ref_sha = sha256_i32_le(&win_ref);
    let elapsed_us = intfmt::scaled(t0.elapsed().as_nanos(), 1_000, 2);
    println!(
        "{{\"status\":\"ok\",\"subcommand\":\"merge-diloco\",\"zero_float\":true,\"k_workers\":{},\"n_elems\":{},\"ties_sign_guard\":{},\"sign_conflicts\":{},\"merged_fnv64\":\"{:016x}\",\"merged_sha256\":\"{}\",\"hungarian_swapped_experts\":{},\"hungarian_exact_recovery\":{},\"elapsed_us\":{}}}",
        kw,
        ne,
        if ties { "true" } else { "false" },
        conflicts,
        fnv64,
        sha,
        swapped,
        if aligned_sha == ref_sha { "true" } else { "false" },
        elapsed_us
    );
    Ok(())
}

pub fn cmd_grow_ckpt(n_layers_base: usize, d_model: usize, out_json: Option<&Path>) -> Result<(), String> {
    let t0 = Instant::now();
    let nl = n_layers_base.clamp(2, 6);
    let dm = d_model.clamp(8, 32);
    let d_sh = dm * 2;
    let n_exp = 4usize;
    let d_exp = dm;
    let n_tok = 4usize;
    let mut seed: u64 = 0x2026_1228_6800_7718;

    let mk = |n: usize, sd: &mut u64, amp: u64| -> Vec<i32> {
        (0..n).map(|_| ((splitmix64(sd) % (2 * amp)) as i32) - (amp as i32)).collect()
    };

    let x_in = mk(n_tok * dm, &mut seed, 65_536);
    let dec = vec![196_608i32; nl * dm];
    let tmi = mk(nl * dm * dm, &mut seed, 32_768);
    let tmo = mk(nl * dm * dm, &mut seed, 32_768);
    let shi = mk(nl * dm * d_sh, &mut seed, 32_768);
    let sho = mk(nl * d_sh * dm, &mut seed, 32_768);
    let rot = mk(nl * dm * n_exp, &mut seed, 32_768);
    let rb_dummy = vec![0i32; n_exp];
    let exi = mk(nl * n_exp * dm * d_exp, &mut seed, 32_768);
    let exo = mk(nl * n_exp * d_exp * dm, &mut seed, 32_768);

    // 1. Baseline `L` layers (`Top-1 of 4E`, `D_sh`)
    let mut out_base = vec![0i32; n_tok * dm];
    let fnv_base = unsafe {
        hal_net2arkon_forward_stack_q18(
            n_tok as i32, nl as i32, dm as i32, d_sh as i32, n_exp as i32, d_exp as i32, 1,
            x_in.as_ptr(), dec.as_ptr(), tmi.as_ptr(), tmo.as_ptr(),
            shi.as_ptr(), sho.as_ptr(), rot.as_ptr(), exi.as_ptr(), exo.as_ptr(),
            out_base.as_mut_ptr(),
        )
    };

    // 2. Depth `L -> 2L` + Width `D_sh -> 2*D_sh` + MoE `Top-1/4E -> Top-2/8E` simultaneously!
    let nl2 = nl * 2;
    let d_sh2 = d_sh * 2;
    let n_exp2 = n_exp * 2;
    let mut dec2 = vec![196_608i32; nl2 * dm];
    let mut tmi2 = vec![0i32; nl2 * dm * dm];
    let mut tmo2 = vec![0i32; nl2 * dm * dm];
    let mut shi2 = vec![0i32; nl2 * dm * d_sh2];
    let mut sho2 = vec![0i32; nl2 * d_sh2 * dm];
    let mut rot2 = vec![0i32; nl2 * dm * n_exp2];
    let mut rb2 = vec![0i32; n_exp2];
    let mut exi2 = vec![0i32; nl2 * n_exp2 * dm * d_exp];
    let mut exo2 = vec![0i32; nl2 * n_exp2 * d_exp * dm];

    for l in 0..nl {
        let e_l = 2 * l;
        let o_l = 2 * l + 1;
        dec2[e_l * dm..(e_l + 1) * dm].copy_from_slice(&dec[l * dm..(l + 1) * dm]);
        tmi2[e_l * dm * dm..(e_l + 1) * dm * dm].copy_from_slice(&tmi[l * dm * dm..(l + 1) * dm * dm]);
        tmo2[e_l * dm * dm..(e_l + 1) * dm * dm].copy_from_slice(&tmo[l * dm * dm..(l + 1) * dm * dm]);

        unsafe {
            hal_net2arkon_widen_ffn_2x_q18(
                dm as i32,
                d_sh as i32,
                shi.as_ptr().add(l * dm * d_sh),
                sho.as_ptr().add(l * d_sh * dm),
                0xABCD_0000 + l as u64,
                3,
                shi2.as_mut_ptr().add(e_l * dm * d_sh2),
                sho2.as_mut_ptr().add(e_l * d_sh2 * dm),
            );
            hal_net2arkon_upcycle_moe_2x_q18(
                n_exp as i32,
                dm as i32,
                d_exp as i32,
                rot.as_ptr().add(l * dm * n_exp),
                rb_dummy.as_ptr(),
                exi.as_ptr().add(l * n_exp * dm * d_exp),
                exo.as_ptr().add(l * n_exp * d_exp * dm),
                0xDCBA_0000 + l as u64,
                3,
                1,
                rot2.as_mut_ptr().add(e_l * dm * n_exp2),
                rb2.as_mut_ptr(),
                exi2.as_mut_ptr().add(e_l * n_exp2 * dm * d_exp),
                exo2.as_mut_ptr().add(e_l * n_exp2 * d_exp * dm),
            );
        }
        // Odd child layer `2l+1`: non-zero input projections, exact zero output projections -> `0`-bit drift!
        tmi2[o_l * dm * dm..(o_l + 1) * dm * dm].copy_from_slice(&tmi[l * dm * dm..(l + 1) * dm * dm]);
        shi2.copy_within(e_l * dm * d_sh2..(e_l + 1) * dm * d_sh2, o_l * dm * d_sh2);
        rot2.copy_within(e_l * dm * n_exp2..(e_l + 1) * dm * n_exp2, o_l * dm * n_exp2);
        exi2.copy_within(e_l * n_exp2 * dm * d_exp..(e_l + 1) * n_exp2 * dm * d_exp, o_l * n_exp2 * dm * d_exp);
    }

    let mut out_grown = vec![0i32; n_tok * dm];
    let fnv_grown = unsafe {
        hal_net2arkon_forward_stack_q18(
            n_tok as i32, nl2 as i32, dm as i32, d_sh2 as i32, n_exp2 as i32, d_exp as i32, 2,
            x_in.as_ptr(), dec2.as_ptr(), tmi2.as_ptr(), tmo2.as_ptr(),
            shi2.as_ptr(), sho2.as_ptr(), rot2.as_ptr(), exi2.as_ptr(), exo2.as_ptr(),
            out_grown.as_mut_ptr(),
        )
    };

    let sha_base = sha256_i32_le(&out_base);
    let sha_grown = sha256_i32_le(&out_grown);
    if sha_base != sha_grown || fnv_base != fnv_grown {
        return Err(format!("Net2Arkon 0-drift gate failed: {} != {}", sha_base, sha_grown));
    }

    let elapsed_us = intfmt::scaled(t0.elapsed().as_nanos(), 1_000, 2);
    let rep = format!(
        "{{\"status\":\"ok\",\"subcommand\":\"grow-ckpt\",\"zero_float\":true,\"layers_before\":{},\"layers_after\":{},\"ffn_before\":{},\"ffn_after\":{},\"experts_before\":{},\"experts_after\":{},\"zero_bit_drift\":true,\"forward_fnv64\":\"{:016x}\",\"forward_sha256\":\"{}\",\"elapsed_us\":{}}}",
        nl, nl2, d_sh, d_sh2, n_exp, n_exp2, fnv_grown, sha_grown, elapsed_us
    );
    if let Some(jp) = out_json {
        fs::write(jp, &rep).map_err(|e| e.to_string())?;
    }
    println!("{}", rep);
    Ok(())
}

// ============================================================================
// 4B. Crash-Safe A/B Double-Buffered `ARKUNIT02` `.arkunit` Cartridge Store
//     (2 x 64 KiB page-isolated header slots + FIPS SHA-256 + `sync_all()`!)
// ============================================================================

pub const ARKUNIT02_MAGIC: &[u8; 8] = b"ARKUNIT2";
pub const ARKUNIT02_VERSION: u32 = 2;
pub const ARKUNIT02_HEADER_SLOT: usize = 65_536;
pub const ARKUNIT02_COMMIT_MARKER: u32 = 0x434F_4D54; // "COMT"

pub struct ArkUnit02Store;

impl ArkUnit02Store {
    #[inline]
    fn bank_stride(state_len: usize) -> usize {
        ARKUNIT02_HEADER_SLOT + ((state_len + 63) & !63usize)
    }

    fn try_read_bank(f: &mut fs::File, bank_off: u64) -> Option<(Vec<u8>, u64)> {
        if f.seek(SeekFrom::Start(bank_off)).is_err() {
            return None;
        }
        let mut hdr = [0u8; 64];
        if f.read_exact(&mut hdr).is_err() {
            return None;
        }
        if &hdr[0..8] != ARKUNIT02_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let commit = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        if ver != ARKUNIT02_VERSION || commit != ARKUNIT02_COMMIT_MARKER {
            return None;
        }
        let gen = u64::from_le_bytes([
            hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
        ]);
        let slen = u64::from_le_bytes([
            hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
        ]) as usize;
        if slen == 0 || slen > 16 * 1024 * 1024 {
            return None;
        }
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(&hdr[32..64]);

        let pay_off = bank_off.checked_add(ARKUNIT02_HEADER_SLOT as u64)?;
        if f.seek(SeekFrom::Start(pay_off)).is_err() {
            return None;
        }
        let mut payload = vec![0u8; slen];
        if f.read_exact(&mut payload).is_err() {
            return None;
        }
        let mut h = Sha256Hasher::new();
        h.update(&payload);
        if h.finalize() != expected_sha {
            return None;
        }
        Some((payload, gen))
    }

    pub fn load(path: &Path) -> Result<Option<(Vec<u8>, u64, u8)>, String> {
        if !path.is_file() {
            return Ok(None);
        }
        let mut f = fs::File::open(path).map_err(|e| format!("Open ARKUNIT02 {} failed: {}", path.display(), e))?;
        let flen = f.metadata().map_err(|e| e.to_string())?.len();
        if flen < ARKUNIT02_HEADER_SLOT as u64 {
            return Ok(None);
        }
        let a = Self::try_read_bank(&mut f, 0);
        // Peek bank A state_len if valid, else probe default 108552 LE size for bank B recovery.
        let stride_guess = a
            .as_ref()
            .map(|(v, _)| Self::bank_stride(v.len()))
            .unwrap_or_else(|| Self::bank_stride(108_552));
        let b = if flen >= (stride_guess + ARKUNIT02_HEADER_SLOT) as u64 {
            Self::try_read_bank(&mut f, stride_guess as u64)
        } else {
            None
        };
        match (a, b) {
            (Some((da, ga)), Some((db, gb))) => {
                if gb >= ga { Ok(Some((db, gb, 1))) } else { Ok(Some((da, ga, 0))) }
            }
            (Some((da, ga)), None) => Ok(Some((da, ga, 0))),
            (None, Some((db, gb))) => Ok(Some((db, gb, 1))),
            (None, None) => Ok(None),
        }
    }

    pub fn save(path: &Path, state_bytes: &[u8]) -> Result<(u64, u8), String> {
        let (prev_gen, prev_bank) = match Self::load(path)? {
            Some((_, g, b)) => (g, Some(b)),
            None => (0, None),
        };
        let next_gen = prev_gen.saturating_add(1);
        let target_bank: u8 = if prev_bank == Some(0) { 1 } else { 0 };
        let stride = Self::bank_stride(state_bytes.len());
        let bank_off = (target_bank as u64) * (stride as u64);

        let mut h = Sha256Hasher::new();
        h.update(state_bytes);
        let sha = h.finalize();

        let mut hdr = vec![0u8; ARKUNIT02_HEADER_SLOT];
        hdr[0..8].copy_from_slice(ARKUNIT02_MAGIC);
        hdr[8..12].copy_from_slice(&ARKUNIT02_VERSION.to_le_bytes());
        // Write commit_marker = 0 BEFORE payload so torn writes never look committed!
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        hdr[16..24].copy_from_slice(&next_gen.to_le_bytes());
        hdr[24..32].copy_from_slice(&(state_bytes.len() as u64).to_le_bytes());
        hdr[32..64].copy_from_slice(&sha);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)
            .map_err(|e| format!("Save ARKUNIT02 {} failed: {}", path.display(), e))?;
        f.seek(SeekFrom::Start(bank_off)).map_err(|e| e.to_string())?;
        f.write_all(&hdr).map_err(|e| e.to_string())?;
        f.write_all(state_bytes).map_err(|e| e.to_string())?;
        let pad_len = ((state_bytes.len() + 63) & !63usize) - state_bytes.len();
        if pad_len > 0 {
            let z = [0u8; 64];
            f.write_all(&z[..pad_len]).map_err(|e| e.to_string())?;
        }
        // Flush payload + uncommitted header to disk BEFORE flipping commit_marker!
        f.sync_all().map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(bank_off + 12)).map_err(|e| e.to_string())?;
        f.write_all(&ARKUNIT02_COMMIT_MARKER.to_le_bytes()).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        Ok((next_gen, target_bank))
    }
}

// ============================================================================
// 5. Native `arkond chat --mosaic` Engine Wrapper (`0` Python, `SlotPool` + `TokenChunk`)
// ============================================================================

/// Pure-integer causal `ROSA-256` (`0` FP, `0` MUL): invokes audited C11 `arkon_q18_rosa256_shiftxor`
/// for `mlen >= 3` (`order 2/3/4 -> 0.50/0.75/1.00` in Q14.18) plus exact 2-gram fallback (`0.25` = `65_536`)
/// matching `arkond_build_causal_rosa` (`row[t] >= 256`).
fn build_causal_rosa_q18(seq: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let t_len = seq.len();
    let mut ptr_tok = vec![0i32; t_len];
    let mut order = vec![0i32; t_len];
    if t_len >= 3 {
        unsafe {
            arkon_q18_rosa256_shiftxor(
                seq.as_ptr(),
                t_len as i32,
                ptr_tok.as_mut_ptr(),
                order.as_mut_ptr(),
            );
        }
    }
    let mut valid_q18 = vec![0i32; t_len];
    for t in 0..t_len {
        valid_q18[t] = match order[t] {
            4 => 262_144,
            3 => 196_608,
            2 => 131_072,
            _ => 0,
        };
    }
    // 2-gram fallback (`order == 0 && seq[t] >= 256`) using pure shift-xor hash (`HT_SIZE = 8192`).
    if t_len >= 3 {
        const HT_SIZE: usize = 8192;
        const HT_MASK: usize = HT_SIZE - 1;
        let mut ht2_tag = vec![0u32; HT_SIZE];
        let mut ht2_pos = vec![0i32; HT_SIZE];
        for t in 2..t_len {
            if order[t] == 0 && seq[t] >= 256 {
                let b = seq[t - 1] as u32;
                let c = seq[t] as u32;
                let h2 = ((b << 7) ^ (b >> 3)) ^ (c ^ (c << 13));
                let tag2 = h2 | 1u32;
                let mut best_p2: i32 = -1;
                for pr in 0..4usize {
                    let s2 = ((h2 as usize).wrapping_add(pr)) & HT_MASK;
                    if ht2_tag[s2] == 0 {
                        break;
                    }
                    if ht2_tag[s2] == tag2 {
                        let p2 = ht2_pos[s2];
                        if p2 >= 1 && (p2 + 1) < (t as i32) {
                            let pu = p2 as usize;
                            if seq[pu] == seq[t] && seq[pu - 1] == seq[t - 1] && p2 > best_p2 {
                                best_p2 = p2;
                            }
                        }
                    }
                }
                if best_p2 >= 1 {
                    ptr_tok[t] = seq[(best_p2 as usize) + 1];
                    valid_q18[t] = 65_536;
                }
            }
            let ins = t - 1;
            let ib = seq[ins - 1] as u32;
            let ic = seq[ins] as u32;
            let ih2 = ((ib << 7) ^ (ib >> 3)) ^ (ic ^ (ic << 13));
            let itag2 = ih2 | 1u32;
            let mut slot2 = (ih2 as usize) & HT_MASK;
            for pr in 0..4usize {
                let s2 = ((ih2 as usize).wrapping_add(pr)) & HT_MASK;
                if ht2_tag[s2] == 0 || ht2_tag[s2] == itag2 {
                    slot2 = s2;
                    break;
                }
            }
            ht2_tag[slot2] = itag2;
            ht2_pos[slot2] = ins as i32;
        }
    }
    (ptr_tok, valid_q18)
}

/// `arkond v3.24` (`P1`): Stateful `O(1)`-per-token incremental causal `ROSA-256` (`0` FP, `0` MUL, `0` heap allocs
/// per decode step or speculative draft probe!), `100.000000%` `0`-bit identical to `build_causal_rosa_q18`.
struct CausalRosa256State {
    seq: Vec<i32>,
    ht3_tag: Vec<u32>,
    ht3_pos: Vec<i32>,
    ht2_tag: Vec<u32>,
    ht2_pos: Vec<i32>,
}

impl CausalRosa256State {
    const HT_SIZE: usize = 8192;
    const HT_MASK: usize = 8191;
    const MAX_ROSA_CTX: usize = 2048;

    fn new() -> Self {
        Self {
            seq: Vec::with_capacity(Self::MAX_ROSA_CTX + 32),
            ht3_tag: vec![0u32; Self::HT_SIZE],
            ht3_pos: vec![0i32; Self::HT_SIZE],
            ht2_tag: vec![0u32; Self::HT_SIZE],
            ht2_pos: vec![0i32; Self::HT_SIZE],
        }
    }

    fn clear(&mut self) {
        self.seq.clear();
        self.ht3_tag.fill(0);
        self.ht2_tag.fill(0);
    }

    #[inline]
    fn len(&self) -> usize {
        self.seq.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }

    #[inline]
    fn rosa_h3(a: u32, b: u32, c: u32) -> u32 {
        ((a << 11) ^ (a >> 3)) ^ ((b << 5) ^ (b << 2) ^ (b >> 7)) ^ (c ^ (c << 13))
    }

    #[inline]
    fn rosa_h2(b: u32, c: u32) -> u32 {
        ((b << 7) ^ (b >> 3)) ^ (c ^ (c << 13))
    }

    /// Evaluates causal ROSA at already-present `self.seq[t]` (`t < self.seq.len()`) and advances `ht3`/`ht2`.
    /// Optionally records overwritten `(slot, old_tag, old_pos)` for `O(K)` zero-alloc speculative rollback!
    #[inline]
    fn eval_and_advance_at(
        &mut self,
        t: usize,
        mut undo3: Option<&mut (usize, [(usize, u32, i32); 16])>,
        mut undo2: Option<&mut (usize, [(usize, u32, i32); 16])>,
    ) -> (i32, i32) {
        if t < 2 {
            return (0, 0);
        }
        let a = self.seq[t - 2] as u32;
        let b = self.seq[t - 1] as u32;
        let c = self.seq[t] as u32;
        let h3 = Self::rosa_h3(a, b, c);
        let tag3 = h3 | 1u32;
        let mut best_mlen = 0usize;
        let mut best_p: i32 = -1;
        for pr in 0..4usize {
            let s3 = ((h3 as usize).wrapping_add(pr)) & Self::HT_MASK;
            if self.ht3_tag[s3] == 0 {
                break;
            }
            if self.ht3_tag[s3] == tag3 {
                let p = self.ht3_pos[s3];
                if p >= 2 && (p + 1) < (t as i32) {
                    let pu = p as usize;
                    if self.seq[pu] == self.seq[t]
                        && self.seq[pu - 1] == self.seq[t - 1]
                        && self.seq[pu - 2] == self.seq[t - 2]
                    {
                        let mut mlen = 3usize;
                        while mlen < 10 && pu >= mlen && t >= mlen && self.seq[pu - mlen] == self.seq[t - mlen] {
                            mlen += 1;
                        }
                        if mlen > best_mlen || (mlen == best_mlen && p > best_p) {
                            best_mlen = mlen;
                            best_p = p;
                        }
                    }
                }
            }
        }
        let mut ptr_t = 0i32;
        let mut ord_t = 0i32;
        let mut val_t = 0i32;
        if best_p >= 2 {
            ptr_t = self.seq[(best_p as usize) + 1];
            ord_t = if best_mlen >= 5 { 4 } else if best_mlen == 4 { 3 } else { 2 };
            val_t = match ord_t {
                4 => 262_144,
                3 => 196_608,
                2 => 131_072,
                _ => 0,
            };
        }
        if t >= 3 {
            let ins = t - 1;
            let ia = self.seq[ins - 2] as u32;
            let ib = self.seq[ins - 1] as u32;
            let ic = self.seq[ins] as u32;
            let ih3 = Self::rosa_h3(ia, ib, ic);
            let itag3 = ih3 | 1u32;
            let mut slot3 = (ih3 as usize) & Self::HT_MASK;
            for pr in 0..4usize {
                let s3 = ((ih3 as usize).wrapping_add(pr)) & Self::HT_MASK;
                if self.ht3_tag[s3] == 0 || self.ht3_tag[s3] == itag3 {
                    slot3 = s3;
                    break;
                }
            }
            if let Some(ref mut u3) = undo3 {
                u3.1[u3.0] = (slot3, self.ht3_tag[slot3], self.ht3_pos[slot3]);
                u3.0 += 1;
            }
            self.ht3_tag[slot3] = itag3;
            self.ht3_pos[slot3] = ins as i32;
        }
        if ord_t == 0 && self.seq[t] >= 256 {
            let h2 = Self::rosa_h2(b, c);
            let tag2 = h2 | 1u32;
            let mut best_p2: i32 = -1;
            for pr in 0..4usize {
                let s2 = ((h2 as usize).wrapping_add(pr)) & Self::HT_MASK;
                if self.ht2_tag[s2] == 0 {
                    break;
                }
                if self.ht2_tag[s2] == tag2 {
                    let p2 = self.ht2_pos[s2];
                    if p2 >= 1 && (p2 + 1) < (t as i32) {
                        let pu = p2 as usize;
                        if self.seq[pu] == self.seq[t] && self.seq[pu - 1] == self.seq[t - 1] && p2 > best_p2 {
                            best_p2 = p2;
                        }
                    }
                }
            }
            if best_p2 >= 1 {
                ptr_t = self.seq[(best_p2 as usize) + 1];
                val_t = 65_536;
            }
        }
        {
            let ins = t - 1;
            let ib = self.seq[ins - 1] as u32;
            let ic = self.seq[ins] as u32;
            let ih2 = Self::rosa_h2(ib, ic);
            let itag2 = ih2 | 1u32;
            let mut slot2 = (ih2 as usize) & Self::HT_MASK;
            for pr in 0..4usize {
                let s2 = ((ih2 as usize).wrapping_add(pr)) & Self::HT_MASK;
                if self.ht2_tag[s2] == 0 || self.ht2_tag[s2] == itag2 {
                    slot2 = s2;
                    break;
                }
            }
            if let Some(ref mut u2) = undo2 {
                u2.1[u2.0] = (slot2, self.ht2_tag[slot2], self.ht2_pos[slot2]);
                u2.0 += 1;
            }
            self.ht2_tag[slot2] = itag2;
            self.ht2_pos[slot2] = ins as i32;
        }
        (ptr_t, val_t)
    }

    fn rebuild_current_window(&mut self) -> (i32, i32) {
        self.ht3_tag.fill(0);
        self.ht2_tag.fill(0);
        let mut last = (0i32, 0i32);
        let n = self.seq.len();
        for t in 0..n {
            last = self.eval_and_advance_at(t, None, None);
        }
        last
    }

    /// `O(1)` single-token append & causal `(rosa_ptr_tok, rosa_valid_q18)` lookup (`0` heap allocs!).
    fn push_one(&mut self, tok: i32) -> (i32, i32) {
        if self.seq.len() < Self::MAX_ROSA_CTX {
            let t = self.seq.len();
            self.seq.push(tok);
            self.eval_and_advance_at(t, None, None)
        } else {
            self.seq.push(tok);
            let drop_n = self.seq.len() - Self::MAX_ROSA_CTX;
            self.seq.drain(..drop_n);
            self.rebuild_current_window()
        }
    }

    /// Appends `toks` (`prefill_toks`) and returns `(rp_vec, rv_vec)` for `toks` (`0`-bit identical to `build_causal_rosa_q18`).
    fn push_slice(&mut self, toks: &[i32]) -> (Vec<i32>, Vec<i32>) {
        if toks.is_empty() {
            return (Vec::new(), Vec::new());
        }
        if self.seq.len() + toks.len() <= Self::MAX_ROSA_CTX {
            let mut rp = Vec::with_capacity(toks.len());
            let mut rv = Vec::with_capacity(toks.len());
            for &tk in toks {
                let t = self.seq.len();
                self.seq.push(tk);
                let (p, v) = self.eval_and_advance_at(t, None, None);
                rp.push(p);
                rv.push(v);
            }
            (rp, rv)
        } else {
            self.seq.extend_from_slice(toks);
            let drop_n = self.seq.len() - Self::MAX_ROSA_CTX;
            self.seq.drain(..drop_n);
            self.ht3_tag.fill(0);
            self.ht2_tag.fill(0);
            let n = self.seq.len();
            let keep_from = n.saturating_sub(toks.len());
            let mut rp = Vec::with_capacity(n - keep_from);
            let mut rv = Vec::with_capacity(n - keep_from);
            for t in 0..n {
                let (p, v) = self.eval_and_advance_at(t, None, None);
                if t >= keep_from {
                    rp.push(p);
                    rv.push(v);
                }
            }
            (rp, rv)
        }
    }

    /// `O(K)` zero-alloc speculative probe for `draft_ids` (`K <= 16`) with exact stack undo!
    fn probe_draft(&mut self, draft_ids: &[i32], out_rp: &mut [i32], out_rv: &mut [i32]) {
        let k = draft_ids.len().min(16).min(out_rp.len()).min(out_rv.len());
        if k == 0 {
            return;
        }
        let orig_len = self.seq.len();
        let mut u3 = (0usize, [(0usize, 0u32, 0i32); 16]);
        let mut u2 = (0usize, [(0usize, 0u32, 0i32); 16]);
        for i in 0..k {
            let t = self.seq.len();
            self.seq.push(draft_ids[i]);
            let (p, v) = self.eval_and_advance_at(t, Some(&mut u3), Some(&mut u2));
            out_rp[i] = p;
            out_rv[i] = v;
        }
        while u3.0 > 0 {
            u3.0 -= 1;
            let (sl, tg, ps) = u3.1[u3.0];
            self.ht3_tag[sl] = tg;
            self.ht3_pos[sl] = ps;
        }
        while u2.0 > 0 {
            u2.0 -= 1;
            let (sl, tg, ps) = u2.1[u2.0];
            self.ht2_tag[sl] = tg;
            self.ht2_pos[sl] = ps;
        }
        self.seq.truncate(orig_len);
    }

    fn commit_accepted(&mut self, accepted_ids: &[i32]) {
        if accepted_ids.is_empty() {
            return;
        }
        if self.seq.len() + accepted_ids.len() <= Self::MAX_ROSA_CTX {
            for &tk in accepted_ids {
                let t = self.seq.len();
                self.seq.push(tk);
                let _ = self.eval_and_advance_at(t, None, None);
            }
        } else {
            self.seq.extend_from_slice(accepted_ids);
            let drop_n = self.seq.len() - Self::MAX_ROSA_CTX;
            self.seq.drain(..drop_n);
            let _ = self.rebuild_current_window();
        }
    }
}

pub struct NativeMosaicSession {
    raw_handle: *mut c_void,
    vocab_size: usize,
    chunk: Box<TokenChunk>,
    tokenizer: Option<ArkTok02>,
    unit_cartridge_path: Option<PathBuf>,
    pending_token: Option<i32>,
    rosa_state: CausalRosa256State,
    rosa_drafter: AlphabetRosa256,
    pub enable_spec_draft: bool,
    pub enable_calc_shunt: bool,
    pub enable_early_exit: bool,
    pub enable_swork_i16: bool,
    pub enable_pad_cache: bool,
    pub ee_thresh_lp_q18: i32,
    pub ee_min_rosa_q18: i32,
    pub ee_hi_conf_q18: i32,
    pub ee_margin_q18: i32,
    pub mode_override: Option<i32>,
    pub sft_align_override: Option<bool>,
    pub sync_r_override: Option<bool>,
    pub rep_penalty_q18: i32,
    pub rep_window: usize,
    pub stop_seqs: Vec<String>,
    pub last_spec_accepted: u64,
    pub last_spec_steps: u64,
    pub last_spec_throttled_skips: u64,
    pub last_ee_hits: u64,
    pub last_ee_total: u64,
    pub total_ee_hits: u64,
    pub total_ee_total: u64,
    pub last_pad_cached_toks: usize,
    pub total_pad_cache_hits: u64,
    pub last_state_l_fnv64: u64,
    pub last_r_pending_toks: i32,
    pub host_ram_mib: u64,
    pub active_threads_t1: i32,
    pub active_threads_pf: i32,
    pub pool_max_threads: i32,
    pub autotune_t1_4_us: u64,
    pub autotune_t1_max_us: u64,
    pub autotune_pf_4_us: u64,
    pub autotune_pf_max_us: u64,
    pub autotune_probe_kib: u32,
    pub is_arkpwr03: bool,
    pub is_causal_r2l_zero: bool,
    pub arkpwr_flags: u32,
    pub last_calc_events: u32,
    pub last_mode: i32,
    pub last_discarded_kib: i32,
    pub last_prompt_toks: usize,
    pub last_completion_toks: usize,
    pub last_stopped_on_eos: bool,
    pub last_gen_ids: Vec<i32>,
    pub cold_boot_us: u64,
    state_is_clean_zero: bool,
    pad_slot_meta: [Option<(usize, i32, i32, i32, bool)>; 5],
}

impl Drop for NativeMosaicSession {
    fn drop(&mut self) {
        if !self.raw_handle.is_null() {
            unsafe {
                arkond_mosaic_q18_destroy(self.raw_handle);
            }
            self.raw_handle = std::ptr::null_mut();
        }
    }
}

impl NativeMosaicSession {
    pub fn open_arkpwr02_mmap(path: &Path, n_threads: i32) -> Result<Self, String> {
        let t0 = Instant::now();
        let path_s = path.to_str().ok_or_else(|| "Non-UTF8 path".to_string())?;
        let c_p = CString::new(path_s).map_err(|e| e.to_string())?;
        let mut err: i32 = 0;
        let h = unsafe { arkond_mosaic_q18_open_arkpwr02_mmap(c_p.as_ptr(), n_threads, &mut err) };
        if h.is_null() {
            return Err(format!("arkond_mosaic_q18_open_arkpwr02_mmap({}) failed: err={}", path.display(), err));
        }
        let cold_boot_us = t0.elapsed().as_micros() as u64;
        let vs = unsafe { arkond_mosaic_q18_vocab_size(h) }.max(256) as usize;
        let mut act_t1: i32 = 1;
        let mut act_pf: i32 = 1;
        let mut max_th: i32 = 1;
        let mut at4: [u64; 4] = [0; 4];
        let mut at_kib: u32 = 0;
        let (is_p3, p3_flags, is_causal, ram_mib) = unsafe {
            arkond_mosaic_q18_get_active_threads(h, &mut act_t1, &mut act_pf, &mut max_th);
            arkond_mosaic_q18_get_autotune_stats(h, at4.as_mut_ptr(), &mut at_kib);
            (
                arkond_mosaic_q18_is_arkpwr03(h) != 0,
                arkond_mosaic_q18_get_container_flags(h),
                arkond_mosaic_q18_is_causal_r2l_zero(h) != 0,
                arkond_mosaic_q18_host_ram_mib(),
            )
        };
        // Auto-discover optional trailing `ARKTOK02` footer (zero impact on v3.0/v3.1 files!).
        let auto_tok = ArkTok02::open_from_arkpwr02_footer(path).unwrap_or(None);
        // `arkond v3.22`: Auto-enable calibrated Dual-Criterion margin gate (`hi=-0.25 nats, margin=+2.25 nats`,
        // `100.0%` hit & `100.0%` `L == Arm 6` agreement on `Gen-3`) ONLY when `gamma_r2l == 0`, preserving `Gen-2` `0`-bit hashes!
        let default_margin_q18 = if is_causal { 589_824 } else { 0 };
        Ok(Self {
            raw_handle: h,
            vocab_size: vs,
            chunk: TokenChunk::new_boxed(),
            tokenizer: auto_tok,
            unit_cartridge_path: None,
            pending_token: None,
            rosa_state: CausalRosa256State::new(),
            rosa_drafter: AlphabetRosa256::with_capacity(4096),
            enable_spec_draft: false,
            enable_calc_shunt: false,
            enable_early_exit: false,
            enable_swork_i16: false,
            enable_pad_cache: true,
            ee_thresh_lp_q18: -524_288,
            ee_min_rosa_q18: 196_608,
            ee_hi_conf_q18: -65_536,
            ee_margin_q18: default_margin_q18,
            mode_override: None,
            sft_align_override: None,
            sync_r_override: None,
            rep_penalty_q18: 0,
            rep_window: 64,
            stop_seqs: Vec::new(),
            last_spec_accepted: 0,
            last_spec_steps: 0,
            last_spec_throttled_skips: 0,
            last_ee_hits: 0,
            last_ee_total: 0,
            total_ee_hits: 0,
            total_ee_total: 0,
            last_pad_cached_toks: 0,
            total_pad_cache_hits: 0,
            last_state_l_fnv64: 0,
            last_r_pending_toks: 0,
            host_ram_mib: ram_mib,
            active_threads_t1: act_t1,
            active_threads_pf: act_pf,
            pool_max_threads: max_th,
            autotune_t1_4_us: at4[0],
            autotune_t1_max_us: at4[1],
            autotune_pf_4_us: at4[2],
            autotune_pf_max_us: at4[3],
            autotune_probe_kib: at_kib,
            is_arkpwr03: is_p3,
            is_causal_r2l_zero: is_causal,
            arkpwr_flags: p3_flags,
            last_calc_events: 0,
            last_mode: 0,
            last_discarded_kib: 0,
            last_prompt_toks: 0,
            last_completion_toks: 0,
            last_stopped_on_eos: false,
            last_gen_ids: Vec::new(),
            cold_boot_us,
            state_is_clean_zero: true,
            pad_slot_meta: [None; 5],
        })
    }

    pub fn attach_tokenizer_file(&mut self, path: &Path) -> Result<(), String> {
        self.tokenizer = Some(ArkTok02::open_mmap(path)?);
        Ok(())
    }

    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    pub fn set_swork_i16(&mut self, enabled: bool) -> Result<(), String> {
        let rc = unsafe { arkond_mosaic_q18_set_swork_i16(self.raw_handle, if enabled { 1 } else { 0 }) };
        if rc != 0 {
            return Err(format!("arkond_mosaic_q18_set_swork_i16 failed: rc={}", rc));
        }
        self.enable_swork_i16 = enabled;
        Ok(())
    }

    pub fn set_profiler(&mut self, enabled: bool) {
        unsafe { arkond_mosaic_q18_set_profiler(self.raw_handle, if enabled { 1 } else { 0 }) };
    }

    pub fn get_profiler(&self) -> [u64; 11] {
        let mut out = [0u64; 11];
        unsafe { arkond_mosaic_q18_get_profiler(self.raw_handle, out.as_mut_ptr()) };
        out
    }

    pub fn attach_unit_cartridge(&mut self, path: &Path) -> Result<Option<u64>, String> {
        self.unit_cartridge_path = Some(path.to_path_buf());
        if let Some((bytes, gen, _bank)) = ArkUnit02Store::load(path)? {
            let rc = unsafe { arkond_mosaic_q18_unit_import_le(self.raw_handle, bytes.as_ptr(), bytes.len()) };
            if rc != 0 {
                return Err(format!("arkond_mosaic_q18_unit_import_le failed: rc={}", rc));
            }
            return Ok(Some(gen));
        }
        Ok(None)
    }

    pub fn persist_unit_cartridge(&self) -> Result<Option<(u64, u8)>, String> {
        let Some(ref path) = self.unit_cartridge_path else {
            return Ok(None);
        };
        let need = unsafe { arkond_mosaic_q18_unit_export_le(self.raw_handle, std::ptr::null_mut(), 0) };
        let mut buf = vec![0u8; need];
        let got = unsafe { arkond_mosaic_q18_unit_export_le(self.raw_handle, buf.as_mut_ptr(), buf.len()) };
        if got != need {
            return Err(format!("arkond_mosaic_q18_unit_export_le size mismatch: got={} need={}", got, need));
        }
        Ok(Some(ArkUnit02Store::save(path, &buf)?))
    }

    pub fn pending_token_id(&self) -> Option<i32> {
        self.pending_token
    }

    pub fn reset_session(&mut self) {
        unsafe {
            let _ = arkond_mosaic_q18_state_op_us(self.raw_handle, 0);
        }
        self.pending_token = None;
        self.rosa_state.clear();
        self.last_spec_accepted = 0;
        self.last_spec_steps = 0;
        self.last_spec_throttled_skips = 0;
        self.last_ee_hits = 0;
        self.last_ee_total = 0;
        self.last_pad_cached_toks = 0;
        self.last_r_pending_toks = 0;
        self.last_calc_events = 0;
        self.last_prompt_toks = 0;
        self.last_completion_toks = 0;
        self.last_stopped_on_eos = false;
        self.last_gen_ids.clear();
        self.state_is_clean_zero = true;
    }

    pub fn current_pending_r_toks(&self) -> i32 {
        unsafe { arkond_mosaic_q18_get_pending_r_count(self.raw_handle) }
    }

    pub fn generate_reply(&mut self, prompt: &str, max_new_tokens: usize) -> Result<(String, i32, String, u64), String> {
        self.generate_reply_ex(prompt, max_new_tokens, true)
    }

    pub fn generate_reply_ex(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        include_ids_trailer: bool,
    ) -> Result<(String, i32, String, u64), String> {
        let mut collected = String::new();
        let (mode, fnv, us) = self.generate_reply_stream(prompt, max_new_tokens, include_ids_trailer, |chunk| {
            collected.push_str(chunk);
        })?;
        Ok((collected, mode, fnv, us))
    }

    pub fn generate_reply_stream<F>(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        include_ids_trailer: bool,
        on_chunk: F,
    ) -> Result<(i32, String, u64), String>
    where
        F: FnMut(&str),
    {
        self.generate_reply_stream_cancellable(prompt, max_new_tokens, include_ids_trailer, || false, on_chunk)
    }

    pub fn generate_reply_stream_cancellable<C, F>(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        include_ids_trailer: bool,
        mut should_cancel: C,
        mut on_chunk: F,
    ) -> Result<(i32, String, u64), String>
    where
        C: FnMut() -> bool,
        F: FnMut(&str),
    {
        let t0 = Instant::now();
        self.last_prompt_toks = 0;
        self.last_completion_toks = 0;
        self.last_stopped_on_eos = false;
        self.last_gen_ids.clear();
        // Handle interactive slash commands (`/teach`, `/mem`, `/sleep`, `/savepoint`, `/rollback`, `/commit`)
        let trimmed = prompt.trim();
        if let Some(rest) = trimmed.strip_prefix("/teach ") {
            self.last_stopped_on_eos = true;
            let parts: Vec<&str> = rest.splitn(2, '=').collect();
            let (k, v) = if parts.len() == 2 {
                (parts[0].trim(), parts[1].trim())
            } else {
                (rest.trim(), "consolidated")
            };
            let c_fusi = unsafe {
                arkond_mosaic_q18_unit_teach(
                    self.raw_handle,
                    k.as_bytes().as_ptr(),
                    k.len(),
                    v.as_bytes().as_ptr(),
                    v.len(),
                    (k.len() as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A,
                )
            };
            let st_fnv = unsafe { arkond_mosaic_q18_state_fnv64(self.raw_handle, 0) };
            let msg = format!("[ArkUnit2x2 /teach] stored key='{}' -> '{}' (c_fusi={})", k, v, c_fusi);
            on_chunk(&msg);
            return Ok((self.last_mode, format!("{:016x}", st_fnv), t0.elapsed().as_micros() as u64));
        }
        if let Some(rest) = trimmed.strip_prefix("/mem ") {
            self.last_stopped_on_eos = true;
            let k = rest.trim();
            let mut gate_q18 = 0i32;
            let mut slot_id = -1i32;
            let mut yh8 = [0i32; 8];
            let v_key = unsafe {
                arkond_mosaic_q18_unit_query(
                    self.raw_handle,
                    k.as_bytes().as_ptr(),
                    k.len(),
                    &mut gate_q18,
                    &mut slot_id,
                    yh8.as_mut_ptr(),
                )
            };
            let msg = format!("[ArkUnit2x2 /mem] key='{}' slot={} doubt_v_q18={} mackay_gate_q18={} y0={}", k, slot_id, v_key, gate_q18, yh8[0]);
            on_chunk(&msg);
            return Ok((self.last_mode, format!("{:016x}", yh8[0] as u64), t0.elapsed().as_micros() as u64));
        }
        if trimmed == "/sleep" {
            self.last_stopped_on_eos = true;
            let mut sweeps = 0i32;
            let mut fnv64 = 0u64;
            unsafe {
                arkond_mosaic_q18_unit_sleep(self.raw_handle, &mut sweeps, &mut fnv64);
            }
            let persist_note = match self.persist_unit_cartridge()? {
                Some((gen, bank)) => format!(", saved ARKUNIT02 gen={} bank={}", gen, if bank == 0 { 'A' } else { 'B' }),
                None => String::new(),
            };
            let msg = format!("[ArkUnit2x2 /sleep] Jacobi-SVD S_core consolidated in {} sweeps (fnv64={:016x}{})", sweeps, fnv64, persist_note);
            on_chunk(&msg);
            return Ok((self.last_mode, format!("{:016x}", fnv64), t0.elapsed().as_micros() as u64));
        }
        if trimmed == "/savepoint" {
            self.last_stopped_on_eos = true;
            let us = unsafe { arkond_mosaic_q18_state_op_us(self.raw_handle, 3) };
            let msg = format!("[Dual-State] SAVEPOINT_CORE ok ({} us)", us);
            on_chunk(&msg);
            return Ok((self.last_mode, "savepoint".to_string(), us as u64));
        }
        if trimmed == "/rollback" {
            self.last_stopped_on_eos = true;
            let us = unsafe { arkond_mosaic_q18_state_op_us(self.raw_handle, 4) };
            self.state_is_clean_zero = false;
            let msg = format!("[Dual-State] ROLLBACK_WITH_ANTISCAR ok ({} us)", us);
            on_chunk(&msg);
            return Ok((self.last_mode, "rollback".to_string(), us as u64));
        }
        if trimmed == "/commit" {
            self.last_stopped_on_eos = true;
            let us = unsafe { arkond_mosaic_q18_state_op_us(self.raw_handle, 5) };
            let msg = format!("[Dual-State] COMMIT_WORK_TO_CORE ok ({} us)", us);
            on_chunk(&msg);
            return Ok((self.last_mode, "commit".to_string(), us as u64));
        }

        let raw_bytes = if prompt.is_empty() { b"Arkon" as &[u8] } else { prompt.as_bytes() };
        let toks: Vec<i32> = if let Some(ref tok) = self.tokenizer {
            tok.encode(raw_bytes)
                .into_iter()
                .map(|id| id.clamp(0, (self.vocab_size as i32) - 1))
                .collect()
        } else {
            raw_bytes.iter().map(|&b| (b as i32) % (self.vocab_size as i32)).collect()
        };
        self.last_prompt_toks = toks.len();
        if self.enable_spec_draft {
            self.rosa_drafter.ingest_scope("prompt", raw_bytes);
        }

        let st_feats = [
            if prompt.contains("fn ") || prompt.contains("def ") { 262_144 } else { 0 },
            if prompt.contains('?') { 262_144 } else { 0 },
            ((toks.len().min(256) as i32) * 1024),
            0, 65_536, 0, 0,
            if prompt.contains("step") || prompt.contains("agent") { 262_144 } else { 0 },
            0, 65_536,
        ];
        let mut mode: i32 = 0;
        let mut probs = [0i32; 4];
        if let Some(ov) = self.mode_override {
            mode = ov.clamp(0, 3);
        } else {
            unsafe {
                arkond_mosaic_q18_route_prompt(
                    self.raw_handle,
                    toks.as_ptr(),
                    toks.len() as i32,
                    st_feats.as_ptr(),
                    &mut mode,
                    probs.as_mut_ptr(),
                );
            }
        }
        self.last_mode = mode;

        let (g_v3, g_ag, g_sc) = match mode {
            0 => (0, 0, 0),
            1 => (262_144, 0, 0),
            2 => (262_144, 0, 0),
            _ => (0, 262_144, 0),
        };
        let sft_align_active = self.sft_align_override.unwrap_or(self.tokenizer.is_some());

        let sw_rc = unsafe { arkond_mosaic_q18_set_swork_i16(self.raw_handle, if self.enable_swork_i16 { 1 } else { 0 }) };
        if sw_rc != 0 {
            return Err(format!("arkond_mosaic_q18_set_swork_i16 failed: rc={}", sw_rc));
        }

        let want_arkql_probe = std::env::var("ARKOND_ENABLE_CHAT_ARKQL_PROBE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
            || trimmed.starts_with("/arkql");
        // `arkond v3.24` (`P1`): `hL`-only `verify_draft_k` unlocks `Mode 1E + ROSA-Draft` simultaneously on `Gen-3` (`is_causal_r2l_zero`)!
        let ee_active = self.enable_early_exit && (!self.enable_spec_draft || self.is_causal_r2l_zero) && mode == 1;
        let l_only_pf_ok = ee_active && self.is_causal_r2l_zero && !want_arkql_probe;
        if ee_active {
            unsafe {
                arkond_mosaic_q18_set_early_exit(
                    self.raw_handle,
                    1,
                    self.ee_thresh_lp_q18,
                    self.ee_min_rosa_q18,
                );
                arkond_mosaic_q18_set_early_exit_margin(
                    self.raw_handle,
                    self.ee_hi_conf_q18,
                    self.ee_margin_q18,
                );
            }
        }

        // Multi-turn fix (`v3.2` + `v3.24` `O(1)` incremental causal ROSA-256): flush last unstepped token BEFORE new prompt prefill.
        if let Some(pt) = self.pending_token.take() {
            let (rp_p, rv_p) = self.rosa_state.push_one(pt);
            let orig_p = if sft_align_active && self.rosa_state.len() > 24 { 0 } else { 262_144 };
            let rc_p = unsafe {
                arkond_mosaic_q18_step_token(
                    self.raw_handle,
                    pt,
                    orig_p,
                    rp_p,
                    rv_p,
                    g_v3,
                    g_ag,
                    g_sc,
                    0,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if rc_p != 0 {
                if ee_active {
                    unsafe { arkond_mosaic_q18_set_early_exit(self.raw_handle, 0, 0, 0); }
                }
                return Err(format!("pending_token flush failed: rc={}", rc_p));
            }
            self.state_is_clean_zero = false;
        }

        // Compile & execute Direct-Threaded `TokenChunk` (`MAX_CP_TAIL_CHAIN = 16`); drop unused `B9/B10` (`0x10`, `-25 MB`) when `g_sc <= 4`!
        let need_b9_b10 = g_sc > 4;
        if let Err(e) = self
            .chunk
            .compile_mosaic_2x2_graph_for_handle(self.raw_handle, mode, 21, need_b9_b10, want_arkql_probe)
        {
            if ee_active {
                unsafe { arkond_mosaic_q18_set_early_exit(self.raw_handle, 0, 0, 0); }
            }
            return Err(e.to_string());
        }

        // Exact `Gen-2 v1.3` / `Gen-3 v1.4` `SFT` `pad_id=10` window alignment (`256` Mode 1/2, `448` Mode 3) on turn 1 when tokenizer is loaded;
        // skipped (`pad_n = 0`, `0 B` `s_pad_t` RAM!) on `Gen-3.1+` models with `ARKPWR03_FLAG_UNPADDED_SFT` (`512`)!
        let turn1_empty_ctx = self.rosa_state.is_empty();
        let unpadded_sft_model = (self.arkpwr_flags & ARKPWR03_FLAG_UNPADDED_SFT) != 0;
        let mut prefill_toks: Vec<i32> = Vec::new();
        let pad_n = if sft_align_active && !unpadded_sft_model && turn1_empty_ctx && mode > 0 {
            let target_win = if mode == 3 { 448usize } else { 256usize };
            target_win.saturating_sub(toks.len())
        } else {
            0
        };
        if pad_n > 0 {
            prefill_toks.resize(pad_n, 10i32);
        }
        prefill_toks.extend_from_slice(&toks);

        let tr_vec: Vec<i32> = if sft_align_active {
            let base_len = self.rosa_state.len();
            (0..prefill_toks.len())
                .map(|i| if base_len + i < 24 { 262_144 } else { 0 })
                .collect()
        } else {
            vec![262_144i32; prefill_toks.len()]
        };

        let (rp_vec_owned, rv_vec_owned) = self.rosa_state.push_slice(&prefill_toks);
        let rp_vec = &rp_vec_owned[..];
        let rv_vec = &rv_vec_owned[..];
        let mut lp_mix = vec![0i32; self.vocab_size];

        // `arkond v3.23`: Multi-Tier `0`-Bit `SFT pad_id=10` Prefix Ladder (`64/128/160/192` Mode 1/2 + `<=320` Mode 3)
        // + `hL`-only Batched `TokenChunk` Tail Prefill on `Gen-3` (`causal_r2l_zero && early_exit`)!
        const TIERS_256: [usize; 4] = [64, 128, 160, 192];
        let t_cap_pf = (unsafe { arkond_mosaic_q18_workspace_t_cap(self.raw_handle) }).max(1) as usize;
        let multi_slot_ok = self.host_ram_mib >= 6144 || self.enable_swork_i16;
        let target_pad_opt: Option<(usize, usize)> = if mode == 1 || mode == 2 {
            let mut best_ti: Option<usize> = None;
            for (ti, &tl) in TIERS_256.iter().enumerate() {
                if pad_n >= tl && prefill_toks.len() > tl {
                    best_ti = Some(ti);
                }
            }
            best_ti.map(|ti| {
                let phys_slot = if multi_slot_ok { ti } else { 0usize };
                (phys_slot, TIERS_256[ti])
            })
        } else if mode == 3 {
            let tl3 = (pad_n & !31usize).min(320usize);
            if tl3 >= 64 && prefill_toks.len() > tl3 {
                Some((4usize, tl3))
            } else {
                None
            }
        } else {
            None
        };
        let can_use_pad_cache = self.enable_pad_cache
            && sft_align_active
            && turn1_empty_ctx
            && self.state_is_clean_zero
            && !want_arkql_probe
            && t_cap_pf == 32
            && target_pad_opt.is_some();
        self.last_pad_cached_toks = 0;

        let mut active_mask: u32 = match mode {
            0 => 0x03,
            1 => 0x04,
            2 => if g_v3 >= 262_140 && g_ag == 0 && g_sc == 0 { 0x04 } else { 0x07 },
            _ => 0x0C,
        };
        if need_b9_b10 {
            active_mask |= 0x10;
        }

        let pf_res: Result<ExecTraceCtx, String> = (|| {
            if let (true, Some((pslot, pad_cache_len))) = (can_use_pad_cache, target_pad_opt) {
                let want_meta = (pad_cache_len, g_v3, g_ag, g_sc, self.enable_swork_i16);
                if self.pad_slot_meta[pslot] == Some(want_meta) {
                    let disc = unsafe { arkond_mosaic_q18_discard_inactive_bricks(self.raw_handle, active_mask) };
                    if mode >= 2 {
                        let rc_sp = unsafe { arkond_mosaic_q18_state_op_us(self.raw_handle, 3) };
                        if rc_sp < 0 {
                            return Err(format!("pad_cache savepoint failed: rc={}", rc_sp));
                        }
                    }
                    let rc_ld = unsafe { arkond_mosaic_q18_pad_slot_op_us(self.raw_handle, pslot as i32, 0) };
                    if rc_ld < 0 {
                        return Err(format!("pad_cache slot {} restore failed: rc={}", pslot, rc_ld));
                    }
                    let mut tctx = self.chunk.execute_live_mosaic_prefill_v323(
                        self.raw_handle,
                        &prefill_toks[pad_cache_len..],
                        &tr_vec[pad_cache_len..],
                        &rp_vec[pad_cache_len..],
                        &rv_vec[pad_cache_len..],
                        g_v3,
                        g_ag,
                        g_sc,
                        true,
                        false,
                        false,
                        l_only_pf_ok,
                        Some(&mut lp_mix),
                    )?;
                    tctx.discarded_brick_kib = disc;
                    self.last_pad_cached_toks = pad_cache_len;
                    self.total_pad_cache_hits = self.total_pad_cache_hits.saturating_add(1);
                    Ok(tctx)
                } else {
                    // Populate bilateral (`hL + hR`) pad prefix checkpoints so every cached tier serves both Mode 1/1E and Mode 2!
                    if ee_active {
                        unsafe { arkond_mosaic_q18_set_early_exit(self.raw_handle, 0, 0, 0); }
                    }
                    let mut cur_pos = 0usize;
                    let mut head_disc = 0i32;
                    if multi_slot_ok && (mode == 1 || mode == 2) {
                        for (ti, &tl) in TIERS_256.iter().enumerate() {
                            if tl < pad_cache_len && self.pad_slot_meta[ti] == Some((tl, g_v3, g_ag, g_sc, self.enable_swork_i16)) {
                                cur_pos = tl;
                            }
                        }
                        if cur_pos > 0 {
                            let lo_ti = TIERS_256.iter().position(|&x| x == cur_pos).unwrap_or(0);
                            head_disc = unsafe { arkond_mosaic_q18_discard_inactive_bricks(self.raw_handle, active_mask) };
                            if mode >= 2 {
                                let rc_sp = unsafe { arkond_mosaic_q18_state_op_us(self.raw_handle, 3) };
                                if rc_sp < 0 {
                                    return Err(format!("pad_cache partial savepoint failed: rc={}", rc_sp));
                                }
                            }
                            let rc_ld = unsafe { arkond_mosaic_q18_pad_slot_op_us(self.raw_handle, lo_ti as i32, 0) };
                            if rc_ld >= 0 {
                                self.last_pad_cached_toks = cur_pos;
                                self.total_pad_cache_hits = self.total_pad_cache_hits.saturating_add(1);
                            } else {
                                cur_pos = 0;
                            }
                        }
                        for (ti, &tl) in TIERS_256.iter().enumerate() {
                            if tl <= cur_pos || tl > pad_cache_len {
                                continue;
                            }
                            let tctx_step = self.chunk.execute_live_mosaic_prefill_v323(
                                self.raw_handle,
                                &prefill_toks[cur_pos..tl],
                                &tr_vec[cur_pos..tl],
                                &rp_vec[cur_pos..tl],
                                &rv_vec[cur_pos..tl],
                                g_v3,
                                g_ag,
                                g_sc,
                                false,
                                false,
                                cur_pos == 0,
                                false,
                                None,
                            )?;
                            if cur_pos == 0 {
                                head_disc = tctx_step.discarded_brick_kib;
                            }
                            if unsafe { arkond_mosaic_q18_pad_slot_op_us(self.raw_handle, ti as i32, 1) } >= 0 {
                                self.pad_slot_meta[ti] = Some((tl, g_v3, g_ag, g_sc, self.enable_swork_i16));
                            }
                            cur_pos = tl;
                        }
                    } else {
                        let tctx_head = self.chunk.execute_live_mosaic_prefill_v323(
                            self.raw_handle,
                            &prefill_toks[..pad_cache_len],
                            &tr_vec[..pad_cache_len],
                            &rp_vec[..pad_cache_len],
                            &rv_vec[..pad_cache_len],
                            g_v3,
                            g_ag,
                            g_sc,
                            false,
                            false,
                            true,
                            false,
                            None,
                        )?;
                        head_disc = tctx_head.discarded_brick_kib;
                        if unsafe { arkond_mosaic_q18_pad_slot_op_us(self.raw_handle, pslot as i32, 1) } >= 0 {
                            self.pad_slot_meta[pslot] = Some(want_meta);
                        }
                    }
                    if ee_active {
                        unsafe {
                            arkond_mosaic_q18_set_early_exit(
                                self.raw_handle,
                                1,
                                self.ee_thresh_lp_q18,
                                self.ee_min_rosa_q18,
                            );
                            arkond_mosaic_q18_set_early_exit_margin(
                                self.raw_handle,
                                self.ee_hi_conf_q18,
                                self.ee_margin_q18,
                            );
                        }
                    }
                    let mut tctx_tail = self.chunk.execute_live_mosaic_prefill_v323(
                        self.raw_handle,
                        &prefill_toks[pad_cache_len..],
                        &tr_vec[pad_cache_len..],
                        &rp_vec[pad_cache_len..],
                        &rv_vec[pad_cache_len..],
                        g_v3,
                        g_ag,
                        g_sc,
                        true,
                        false,
                        false,
                        l_only_pf_ok,
                        Some(&mut lp_mix),
                    )?;
                    tctx_tail.discarded_brick_kib = head_disc;
                    Ok(tctx_tail)
                }
            } else {
                self.chunk.execute_live_mosaic_prefill_v323(
                    self.raw_handle,
                    &prefill_toks,
                    &tr_vec,
                    rp_vec,
                    rv_vec,
                    g_v3,
                    g_ag,
                    g_sc,
                    true,
                    false,
                    true,
                    l_only_pf_ok,
                    Some(&mut lp_mix),
                )
            }
        })();
        let trace_ctx = match pf_res {
            Ok(tc) => tc,
            Err(e) => {
                if ee_active {
                    unsafe { arkond_mosaic_q18_set_early_exit(self.raw_handle, 0, 0, 0); }
                }
                return Err(e);
            }
        };
        self.state_is_clean_zero = false;
        self.last_discarded_kib = trace_ctx.discarded_brick_kib;

        let gen_n = max_new_tokens.clamp(1, 512);
        let mut gen_ids: Vec<i32> = Vec::with_capacity(gen_n);
        let mut utf8_dec = Utf8StreamDecoder::new();
        let rep_pen_q18 = self.rep_penalty_q18.max(0);
        let rep_win = self.rep_window.clamp(0, 512);
        fn is_penalty_exempt_tok(vi: i32, mode: i32, tok_opt: Option<&ArkTok02>) -> bool {
            if vi == 0 {
                return true; // EOS always exempt
            }
            let Some(tok) = tok_opt else { return false; };
            let bs = tok.token_bytes(vi);
            if bs.is_empty() {
                return true;
            }
            // Whitespace/newlines and structural punctuation/markers are always exempt.
            if bs.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'#' | b'<' | b'>' | b'/' | b':' | b'.' | b',' | b'-')) {
                return true;
            }
            if let Ok(s) = std::str::from_utf8(bs) {
                let t = s.trim();
                if matches!(t, "think" | "</think" | "<think" | "<think>" | "</think>" | "###" | "Конец" | "End" | "—" | "1." | "2." | "3." | "4." | "5." | "6." | "7." | "8.") {
                    return true;
                }
                if mode == 2 && !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'=' | b'(' | b')' | b'[' | b']' | b'.' | b',' | b'x' | b'y' | b'n' | b'k')) {
                    return true; // Never penalize digits/operators in Mode 2 math/calc!
                }
            }
            false
        }
        fn tok_rep_penalty_q18(
            vi: i32,
            slice: &[i32],
            last_tok: i32,
            rep_pen: i32,
            mode: i32,
            tok_opt: Option<&ArkTok02>,
        ) -> i64 {
            if is_penalty_exempt_tok(vi, mode, tok_opt) {
                return 0;
            }
            let mut occ = 0i64;
            let mut bi_occ = 0i64;
            for j in 0..slice.len() {
                if slice[j] == vi {
                    occ += 1;
                    if j > 0 && slice[j - 1] == last_tok {
                        bi_occ += 1;
                    }
                }
            }
            let mut pen = 0i64;
            if occ > 0 {
                // Mode-scoped presence + capped freq + adjacent/bigram loop breaker (0 FP!).
                pen += (rep_pen as i64) + ((occ - 1).min(3) * ((rep_pen as i64) >> 2));
            }
            if vi == last_tok {
                pen += rep_pen as i64;
            }
            if bi_occ > 0 {
                pen += (rep_pen as i64) * 2;
            }
            pen
        }
        fn pick_next_tok_rep_q18(
            lp: &[i32],
            hist: &[i32],
            rep_pen: i32,
            win: usize,
            vocab_sz: usize,
            mode: i32,
            tok_opt: Option<&ArkTok02>,
        ) -> i32 {
            if vocab_sz == 0 {
                return 0;
            }
            let h_len = hist.len();
            let start = h_len.saturating_sub(win);
            let slice = &hist[start..];
            let last_tok = hist.last().copied().unwrap_or(-1);
            let mut bf = [0u64; 16];
            if rep_pen > 0 && win > 0 {
                for &t in slice {
                    let h1 = ((t as u32).wrapping_mul(2654435761u32) >> 22) as usize;
                    let h2 = ((t as u32).wrapping_mul(2246822519u32) >> 22) as usize;
                    bf[h1 >> 6] |= 1u64 << (h1 & 63);
                    bf[h2 >> 6] |= 1u64 << (h2 & 63);
                }
            }
            let mut best_id = 0usize;
            let mut best_sc = (lp[0] as i64)
                - if rep_pen > 0 && !slice.is_empty() {
                    tok_rep_penalty_q18(0, slice, last_tok, rep_pen, mode, tok_opt)
                } else {
                    0
                };
            for v in 1..vocab_sz {
                let mut sc = lp[v] as i64;
                if rep_pen > 0 && !slice.is_empty() {
                    let h1 = ((v as u32).wrapping_mul(2654435761u32) >> 22) as usize;
                    let h2 = ((v as u32).wrapping_mul(2246822519u32) >> 22) as usize;
                    if (bf[h1 >> 6] & (1u64 << (h1 & 63))) != 0
                        && (bf[h2 >> 6] & (1u64 << (h2 & 63))) != 0
                    {
                        sc -= tok_rep_penalty_q18(v as i32, slice, last_tok, rep_pen, mode, tok_opt);
                    }
                }
                if sc > best_sc {
                    best_sc = sc;
                    best_id = v;
                }
            }
            best_id as i32
        }
        fn emit_decoded_token<G: FnMut(&str)>(
            tok_opt: Option<&ArkTok02>,
            utf8_dec: &mut Utf8StreamDecoder,
            on_chunk: &mut G,
            tid: i32,
        ) {
            if let Some(tok) = tok_opt {
                let s = utf8_dec.push_bytes(tok.token_bytes(tid));
                if !s.is_empty() {
                    on_chunk(&s);
                }
            } else {
                let b = (tid & 0xFF) as u8;
                let ch = if (0x20..=0x7E).contains(&b) { b } else { b'.' };
                let s = [ch];
                if let Ok(st) = std::str::from_utf8(&s) {
                    on_chunk(st);
                }
            }
        }

        let fast_pf_best = unsafe { arkond_mosaic_q18_get_last_best_tok(self.raw_handle) };
        let mut next_tok = if fast_pf_best >= 0 && (fast_pf_best as usize) < self.vocab_size {
            fast_pf_best
        } else {
            let mut best_id = 0usize;
            for v in 1..self.vocab_size {
                if lp_mix[v] > lp_mix[best_id] {
                    best_id = v;
                }
            }
            best_id as i32
        };
        let mut draft_ctx_bytes: Vec<u8> = if self.enable_spec_draft { raw_bytes.to_vec() } else { Vec::new() };
        let mut calc_watch = String::new();
        let mut calc_env: std::collections::BTreeMap<String, i128> = std::collections::BTreeMap::new();
        let mut eos_tail = String::new();
        let is_ru_prompt = prompt.contains("### Вопрос:") || prompt.contains("Вычисли") || prompt.contains("Реши");
        let mut spec_miss_streak: u32 = 0;
        let mut spec_cooldown: u32 = 0;
        self.last_spec_accepted = 0;
        self.last_spec_steps = 0;
        self.last_spec_throttled_skips = 0;
        self.last_ee_hits = 0;
        self.last_ee_total = 0;
        self.last_calc_events = 0;
        let decode_res: Result<(), String> = (|| {
        while gen_ids.len() < gen_n {
            if should_cancel() {
                break;
            }
            let rem = gen_n - gen_ids.len();
            if self.enable_spec_draft && !self.enable_calc_shunt && !(rep_pen_q18 > 0 && rep_win > 0) && rem >= 3 {
                if spec_cooldown > 0 {
                    spec_cooldown -= 1;
                    self.last_spec_throttled_skips += 1;
                } else {
                    let mut draft_ids = vec![next_tok];
                    if let Some(ref tok) = self.tokenizer {
                        draft_ctx_bytes.extend_from_slice(tok.token_bytes(next_tok));
                    } else {
                        draft_ctx_bytes.push((next_tok & 0xFF) as u8);
                    }
                    let max_b = (rem - 1).min(7);
                    let burst = self.rosa_drafter.draft_burst(&draft_ctx_bytes, max_b, None);
                    let proposed: Vec<i32> = if let Some(ref tok) = self.tokenizer {
                        tok.encode(&burst.predicted_bytes)
                            .into_iter()
                            .take(max_b)
                            .map(|id| id.clamp(0, (self.vocab_size as i32) - 1))
                            .collect()
                    } else {
                        burst.predicted_bytes
                            .iter()
                            .take(max_b)
                            .map(|&b| (b as i32) % (self.vocab_size as i32))
                            .collect()
                    };
                    if !proposed.is_empty() {
                        draft_ids.extend_from_slice(&proposed);
                        let base_ctx_len = self.rosa_state.len();
                        let mut d_orig = [0i32; 16];
                        let mut d_rp = [0i32; 16];
                        let mut d_rv = [0i32; 16];
                        let kd = draft_ids.len().min(16);
                        for i in 0..kd {
                            d_orig[i] = if sft_align_active && (base_ctx_len + i) >= 24 { 0 } else { 262_144 };
                        }
                        self.rosa_state.probe_draft(&draft_ids[..kd], &mut d_rp[..kd], &mut d_rv[..kd]);
                        let mut got_acc: i32 = 0;
                        let mut got_nxt: i32 = 0;
                        let rc_v = unsafe {
                            arkond_mosaic_q18_verify_draft_k(
                                self.raw_handle,
                                draft_ids.as_ptr(),
                                kd as i32,
                                d_orig.as_ptr(),
                                d_rp.as_ptr(),
                                d_rv.as_ptr(),
                                g_v3,
                                g_ag,
                                g_sc,
                                &mut got_acc,
                                &mut got_nxt,
                                lp_mix.as_mut_ptr(),
                            )
                        };
                        if rc_v != 0 {
                            return Err(format!("verify_draft_k failed: rc={}", rc_v));
                        }
                        let acc_n = (got_acc as usize).clamp(1, kd).min(rem);
                        self.rosa_state.commit_accepted(&draft_ids[..acc_n]);
                        let mut hit_eos = false;
                        for &dtid in &draft_ids[..acc_n] {
                            gen_ids.push(dtid);
                            let mut sp_piece = String::new();
                            emit_decoded_token(self.tokenizer.as_ref(), &mut utf8_dec, &mut |s| {
                                on_chunk(s);
                                if mode > 0 || !self.stop_seqs.is_empty() {
                                    sp_piece.push_str(s);
                                }
                            }, dtid);
                            if (mode > 0 || !self.stop_seqs.is_empty()) && !sp_piece.is_empty() {
                                eos_tail.push_str(&sp_piece);
                                if eos_tail.len() > 128 {
                                    let drop_n = eos_tail.len() - 96;
                                    if let Some((ci, _)) = eos_tail.char_indices().find(|&(i, _)| i >= drop_n) {
                                        eos_tail.drain(..ci);
                                    }
                                }
                                if (mode > 0 && eos_tail.contains("### Конец"))
                                    || self.stop_seqs.iter().any(|ss| !ss.is_empty() && eos_tail.contains(ss.as_str()))
                                {
                                    hit_eos = true;
                                }
                            }
                        }
                        // Keep `draft_ctx_bytes` synced with accepted tokens only (roll back rejected suffix).
                        if acc_n > 1 {
                            spec_miss_streak = 0;
                            spec_cooldown = 0;
                            for &dtid in &draft_ids[1..acc_n] {
                                if let Some(ref tok) = self.tokenizer {
                                    draft_ctx_bytes.extend_from_slice(tok.token_bytes(dtid));
                                } else {
                                    draft_ctx_bytes.push((dtid & 0xFF) as u8);
                                }
                            }
                        } else {
                            spec_miss_streak = spec_miss_streak.saturating_add(1);
                            spec_cooldown = if spec_miss_streak >= 2 { 8 } else { 3 };
                        }
                        self.last_spec_accepted += acc_n as u64;
                        self.last_spec_steps += 1;
                        next_tok = got_nxt;
                        if hit_eos {
                            self.last_stopped_on_eos = true;
                            break;
                        }
                        continue;
                    }
                }
            }

            gen_ids.push(next_tok);
            let mut emitted_piece = String::new();
            emit_decoded_token(self.tokenizer.as_ref(), &mut utf8_dec, &mut |s| {
                on_chunk(s);
                if self.enable_calc_shunt || mode > 0 || !self.stop_seqs.is_empty() {
                    emitted_piece.push_str(s);
                }
            }, next_tok);

            if (mode > 0 || !self.stop_seqs.is_empty()) && !emitted_piece.is_empty() {
                eos_tail.push_str(&emitted_piece);
                if eos_tail.len() > 128 {
                    let drop_n = eos_tail.len() - 96;
                    if let Some((ci, _)) = eos_tail.char_indices().find(|&(i, _)| i >= drop_n) {
                        eos_tail.drain(..ci);
                    }
                }
                if (mode > 0 && eos_tail.contains("### Конец"))
                    || self.stop_seqs.iter().any(|ss| !ss.is_empty() && eos_tail.contains(ss.as_str()))
                {
                    self.last_stopped_on_eos = true;
                    break;
                }
            }

            // Optional pure-integer `[CALC: ...]` shunt (`0` floats, `#![forbid(unsafe_code)]`-clean, default OFF!)
            let mut calc_inject_toks: Vec<i32> = Vec::new();
            if self.enable_calc_shunt && !emitted_piece.is_empty() {
                calc_watch.push_str(&emitted_piece);
                if let Some(st) = calc_watch.rfind("[CALC:") {
                    if let Some(rel_end) = calc_watch[st..].find(']') {
                        let expr = calc_watch[st + 6..st + rel_end].trim().to_string();
                        calc_watch.clear();
                        if let Some(ans_str) = eval_pure_int_calc_tag_with_env(&expr, &mut calc_env) {
                            let inject_txt = if is_ru_prompt {
                                format!(" => Точный ответ: {}", ans_str)
                            } else {
                                format!(" => Exact answer: {}", ans_str)
                            };
                            on_chunk(&inject_txt);
                            self.last_calc_events += 1;
                            if let Some(ref tok) = self.tokenizer {
                                calc_inject_toks = tok
                                    .encode(inject_txt.as_bytes())
                                    .into_iter()
                                    .map(|id| id.clamp(0, (self.vocab_size as i32) - 1))
                                    .collect();
                            }
                        }
                    }
                }
                if calc_watch.len() > 512 {
                    let drop_n = calc_watch.rfind("[CALC:").unwrap_or(calc_watch.len() - 256);
                    if drop_n > 0 {
                        if let Some((ci, _)) = calc_watch.char_indices().find(|&(i, _)| i >= drop_n) {
                            calc_watch.drain(..ci);
                        }
                    }
                }
            }

            if gen_ids.len() < gen_n {
                let mut feed_tok = next_tok;
                if !calc_inject_toks.is_empty() {
                    let (rp_c, rv_c) = self.rosa_state.push_one(next_tok);
                    let orig_c = if sft_align_active && self.rosa_state.len() > 24 { 0 } else { 262_144 };
                    let rc_c = unsafe {
                        arkond_mosaic_q18_step_token(
                            self.raw_handle,
                            next_tok,
                            orig_c,
                            rp_c,
                            rv_c,
                            g_v3, g_ag, g_sc, 0, 0,
                            std::ptr::null_mut(), std::ptr::null_mut(),
                        )
                    };
                    if rc_c != 0 {
                        return Err(format!("calc shunt pre-step failed: rc={}", rc_c));
                    }
                    let last_ci = calc_inject_toks.len() - 1;
                    for (ci, &ctid) in calc_inject_toks.iter().enumerate() {
                        if gen_ids.len() >= gen_n {
                            break;
                        }
                        gen_ids.push(ctid);
                        if ci < last_ci {
                            let (rp_k, rv_k) = self.rosa_state.push_one(ctid);
                            let orig_k = if sft_align_active && self.rosa_state.len() > 24 { 0 } else { 262_144 };
                            let rc_k = unsafe {
                                arkond_mosaic_q18_step_token(
                                    self.raw_handle,
                                    ctid,
                                    orig_k,
                                    rp_k,
                                    rv_k,
                                    g_v3, g_ag, g_sc, 0, 0,
                                    std::ptr::null_mut(), std::ptr::null_mut(),
                                )
                            };
                            if rc_k != 0 {
                                return Err(format!("calc shunt token step failed: rc={}", rc_k));
                            }
                        } else {
                            feed_tok = ctid;
                        }
                    }
                    if gen_ids.len() >= gen_n {
                        next_tok = feed_tok;
                        break;
                    }
                }
                let (rp_s, rv_s) = self.rosa_state.push_one(feed_tok);
                let orig_s = if sft_align_active && self.rosa_state.len() > 24 { 0 } else { 262_144 };
                let rc_step = unsafe {
                    arkond_mosaic_q18_step_token(
                        self.raw_handle,
                        feed_tok,
                        orig_s,
                        rp_s,
                        rv_s,
                        g_v3,
                        g_ag,
                        g_sc,
                        1,
                        0,
                        lp_mix.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                if rc_step != 0 {
                    return Err(format!("arkond_mosaic_q18_step_token failed: rc={}", rc_step));
                }
                if self.enable_spec_draft {
                    if let Some(ref tok) = self.tokenizer {
                        draft_ctx_bytes.extend_from_slice(tok.token_bytes(feed_tok));
                    } else {
                        draft_ctx_bytes.push((feed_tok & 0xFF) as u8);
                    }
                }
                let fast_step_best = unsafe { arkond_mosaic_q18_get_last_best_tok(self.raw_handle) };
                next_tok = if rep_pen_q18 > 0 && rep_win > 0 {
                    pick_next_tok_rep_q18(&lp_mix, &gen_ids, rep_pen_q18, rep_win, self.vocab_size, mode, self.tokenizer.as_ref())
                } else if fast_step_best >= 0 && (fast_step_best as usize) < self.vocab_size {
                    fast_step_best
                } else {
                    let mut nb = 0usize;
                    for v in 1..self.vocab_size {
                        if lp_mix[v] > lp_mix[nb] {
                            nb = v;
                        }
                    }
                    nb as i32
                };
            }
        }
        Ok(())
        })();
        if ee_active {
            let mut hits: u64 = 0;
            let mut tot: u64 = 0;
            unsafe {
                arkond_mosaic_q18_get_early_exit_stats(self.raw_handle, &mut hits, &mut tot);
                arkond_mosaic_q18_set_early_exit(self.raw_handle, 0, 0, 0);
            }
            self.last_ee_hits = hits;
            self.last_ee_total = tot;
            self.total_ee_hits = self.total_ee_hits.saturating_add(hits);
            self.total_ee_total = self.total_ee_total.saturating_add(tot);
        }
        decode_res?;

        // Save final emitted unstepped token so the next turn stays 100% causally continuous!
        self.pending_token = gen_ids.last().copied();
        self.last_completion_toks = gen_ids.len();
        self.last_gen_ids = gen_ids.clone();
        if self.tokenizer.is_some() {
            let tail = utf8_dec.flush();
            if !tail.is_empty() {
                on_chunk(&tail);
            }
        }

        // `arkond v3.23`: True Deferred `Lazy R` on `Gen-3` (`is_causal_r2l_zero`) unless `sync_r` is explicitly requested!
        // On `Gen-2` (`!is_causal_r2l_zero`), `do_sync_r` defaults to `true`, preserving 100% backward `0`-bit hashes.
        let do_sync_r = self.sync_r_override.unwrap_or(!self.is_causal_r2l_zero);
        let st_fnv = unsafe {
            if do_sync_r {
                arkond_mosaic_q18_flush_pending_r(self.raw_handle);
            }
            let fnv_l = arkond_mosaic_q18_state_fnv64_noflush(self.raw_handle, 0);
            let fnv_r = arkond_mosaic_q18_state_fnv64_noflush(self.raw_handle, 1);
            self.last_state_l_fnv64 = fnv_l;
            self.last_r_pending_toks = arkond_mosaic_q18_get_pending_r_count(self.raw_handle);
            fnv_l ^ fnv_r
        };
        if include_ids_trailer {
            let ids_csv = gen_ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
            on_chunk(&format!(" [ids={}]", ids_csv));
        }
        Ok((mode, format!("{:016x}", st_fnv), t0.elapsed().as_micros() as u64))
    }
}

/// Pure-integer (`i128`, `0` FP, `#![forbid(unsafe_code)]`) `[CALC: ...]` evaluator & multi-step chain engine.
/// Supports:
///   - Chained expressions separated by `;` (e.g. `a = 12*4; b = a+7; 2*x + a = 74`)
///   - Named variable bindings (`a = (12 + 8) * 3`) persisted across `[CALC:]` tags in the same turn
///   - Full integer operator precedence: `+`, `-`, `*`, exact `/`, `**` (cap `<= 62`), unary `+/-`, `(...)`
///   - Affine linear equations on either side (`3*x + 5 = 26`, `26 = 3*x + 5`, `2*x + 3*x - 5 = 20`)
#[allow(dead_code)]
fn eval_pure_int_calc_tag(expr_raw: &str) -> Option<String> {
    let mut env = std::collections::BTreeMap::new();
    eval_pure_int_calc_tag_with_env(expr_raw, &mut env)
}

fn eval_pure_int_calc_tag_with_env(
    expr_raw: &str,
    env: &mut std::collections::BTreeMap<String, i128>,
) -> Option<String> {
    let mut last_ans: Option<String> = None;
    for stmt in expr_raw.split(';') {
        let s: String = stmt.chars().filter(|c| !c.is_whitespace()).collect();
        if s.is_empty() {
            continue;
        }
        if let Some((lhs, rhs)) = s.split_once('=') {
            if rhs.contains('=') {
                return None;
            }
            if is_calc_ident(lhs) && lhs != "x" {
                let (a, b) = eval_affine_i128(rhs, env, None)?;
                if a != 0 {
                    return None;
                }
                env.insert(lhs.to_string(), b);
                last_ans = Some(b.to_string());
                continue;
            }
            let (la, lb) = eval_affine_i128(lhs, env, Some('x'))?;
            let (ra, rb) = eval_affine_i128(rhs, env, Some('x'))?;
            let coef = la.checked_sub(ra)?;
            let rhs_c = rb.checked_sub(lb)?;
            if coef != 0 {
                if rhs_c % coef == 0 {
                    let xv = rhs_c / coef;
                    env.insert("x".to_string(), xv);
                    last_ans = Some(format!("x = {}", xv));
                    continue;
                }
                return None;
            }
            return None;
        } else {
            let (a, b) = eval_affine_i128(&s, env, None)?;
            if a != 0 {
                return None;
            }
            last_ans = Some(b.to_string());
        }
    }
    last_ans
}

fn is_calc_ident(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn eval_affine_i128(
    expr: &str,
    env: &std::collections::BTreeMap<String, i128>,
    solve_var: Option<char>,
) -> Option<(i128, i128)> {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
        env: &'a std::collections::BTreeMap<String, i128>,
        solve_var: Option<char>,
    }
    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.b.get(self.pos).copied()
        }
        fn parse_expr(&mut self) -> Option<(i128, i128)> {
            let (mut a, mut b) = self.parse_term()?;
            while let Some(op) = self.peek() {
                if op == b'+' || op == b'-' {
                    self.pos += 1;
                    let (ra, rb) = self.parse_term()?;
                    if op == b'+' {
                        a = a.checked_add(ra)?;
                        b = b.checked_add(rb)?;
                    } else {
                        a = a.checked_sub(ra)?;
                        b = b.checked_sub(rb)?;
                    }
                } else {
                    break;
                }
            }
            Some((a, b))
        }
        fn parse_term(&mut self) -> Option<(i128, i128)> {
            let (mut a, mut b) = self.parse_power()?;
            while let Some(op) = self.peek() {
                if op == b'*' && self.b.get(self.pos + 1).copied() != Some(b'*') {
                    self.pos += 1;
                    let (ra, rb) = self.parse_power()?;
                    if a != 0 && ra != 0 {
                        return None;
                    }
                    let na = a.checked_mul(rb)?.checked_add(b.checked_mul(ra)?)?;
                    let nb = b.checked_mul(rb)?;
                    a = na;
                    b = nb;
                } else if op == b'/' {
                    self.pos += 1;
                    let (ra, rb) = self.parse_power()?;
                    if ra != 0 || rb == 0 || (a % rb != 0) || (b % rb != 0) {
                        return None;
                    }
                    a /= rb;
                    b /= rb;
                } else {
                    break;
                }
            }
            Some((a, b))
        }
        fn parse_power(&mut self) -> Option<(i128, i128)> {
            let (a, b) = self.parse_unary()?;
            if self.peek() == Some(b'*') && self.b.get(self.pos + 1).copied() == Some(b'*') {
                self.pos += 2;
                let (ea, eb) = self.parse_power()?;
                if a != 0 || ea != 0 || eb < 0 || eb > 62 {
                    return None;
                }
                let v = b.checked_pow(eb as u32)?;
                return Some((0, v));
            }
            Some((a, b))
        }
        fn parse_unary(&mut self) -> Option<(i128, i128)> {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    self.parse_unary()
                }
                Some(b'-') => {
                    self.pos += 1;
                    let (a, b) = self.parse_unary()?;
                    Some((a.checked_neg()?, b.checked_neg()?))
                }
                _ => self.parse_atom(),
            }
        }
        fn parse_atom(&mut self) -> Option<(i128, i128)> {
            match self.peek()? {
                b'(' => {
                    self.pos += 1;
                    let v = self.parse_expr()?;
                    if self.peek() != Some(b')') {
                        return None;
                    }
                    self.pos += 1;
                    Some(v)
                }
                c if c.is_ascii_digit() => {
                    let s0 = self.pos;
                    while matches!(self.peek(), Some(d) if d.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    let num = std::str::from_utf8(&self.b[s0..self.pos]).ok()?.parse::<i128>().ok()?;
                    Some((0, num))
                }
                c if c.is_ascii_alphabetic() || c == b'_' => {
                    let s0 = self.pos;
                    while matches!(self.peek(), Some(d) if d.is_ascii_alphanumeric() || d == b'_') {
                        self.pos += 1;
                    }
                    let id = std::str::from_utf8(&self.b[s0..self.pos]).ok()?;
                    if let Some(sv) = self.solve_var {
                        if id.len() == 1 && id.as_bytes()[0] == sv as u8 {
                            return Some((1, 0));
                        }
                    }
                    let val = *self.env.get(id)?;
                    Some((0, val))
                }
                _ => None,
            }
        }
    }
    let mut p = Parser { b: expr.as_bytes(), pos: 0, env, solve_var };
    let res = p.parse_expr()?;
    if p.pos != p.b.len() {
        return None;
    }
    Some(res)
}

pub fn self_test_multistep_calc_chains() -> bool {
    let mut env = std::collections::BTreeMap::new();
    let r1 = eval_pure_int_calc_tag_with_env("3*x + 5 = 26", &mut env);
    if r1.as_deref() != Some("x = 7") { return false; }
    env.clear();
    if eval_pure_int_calc_tag_with_env("(12 + 8) * 3 - 4", &mut env).as_deref() != Some("56") { return false; }
    if eval_pure_int_calc_tag_with_env("2**10 + 5", &mut env).as_deref() != Some("1029") { return false; }
    if eval_pure_int_calc_tag_with_env("a = 12 * 4", &mut env).as_deref() != Some("48") { return false; }
    if eval_pure_int_calc_tag_with_env("b = a + 7", &mut env).as_deref() != Some("55") { return false; }
    if eval_pure_int_calc_tag_with_env("2*x + a = 74", &mut env).as_deref() != Some("x = 13") { return false; }
    if eval_pure_int_calc_tag_with_env("26 = 3*x + 5", &mut env).as_deref() != Some("x = 7") { return false; }
    if eval_pure_int_calc_tag_with_env("2*x + 3*x - 5 = 20", &mut env).as_deref() != Some("x = 5") { return false; }
    if eval_pure_int_calc_tag_with_env("x = (a + b) - 3", &mut env).as_deref() != Some("100") {
        // Note: `x = expr` falls into linear-equation branch (`x - expr = 0`)
        if eval_pure_int_calc_tag_with_env("x = (a + b) - 3", &mut env).as_deref() != Some("x = 100") { return false; }
    }
    true
}

// ============================================================================
// 5B. Pure-Rust Offline `ARKPWR02` -> `ARKPWR03` Packer (`0` crates, `0` FP!)
//     Interleaves `(w_tiles, alpha_q20)` into AoSoA `1152 B`/`640 B` blocks,
//     packs exact lossless `int16 << 6` LoRA (fallback `int32` if needed),
//     builds optional block-32 coarse `int4` LM Head + exact `ceil(r_l2)`,
//     and preserves any trailing `ARKTOK02` footer verbatim!
// ============================================================================

pub const ARKPWR03_FLAG_BRICK_64K: u32 = 1;
pub const ARKPWR03_FLAG_AOSOA: u32 = 2;
pub const ARKPWR03_FLAG_LORA_I16S6: u32 = 4;
pub const ARKPWR03_FLAG_ALPHA_I16: u32 = 8;
pub const ARKPWR03_FLAG_LM_COARSE4: u32 = 16;
pub const ARKPWR03_FLAG_LORA_I16SC: u32 = 32;
pub const ARKPWR03_FLAG_WIDE256_OUT: u32 = 64;
pub const ARKPWR03_FLAG_WIDE256_BRICK_OUT: u32 = 128;
pub const ARKPWR03_FLAG_PACK_4IN13: u32 = 256;
pub const ARKPWR03_FLAG_UNPADDED_SFT: u32 = 512;
pub const ARKPWR03_FLAG_EMB_I4_G32: u32 = 1024;

/// Canonical `ARKPWR04 v2` profile name replacing magic flag combinations (`107/235/491/1771/2027`).
pub fn arkpwr_profile_name(flags: u32) -> &'static str {
    if (flags & ARKPWR03_FLAG_PACK_4IN13) != 0 {
        "compact"
    } else if (flags & ARKPWR03_FLAG_WIDE256_OUT) != 0 {
        "speed_aligned64"
    } else {
        "legacy_c32"
    }
}

pub fn arkpwr_schema_name(flags: u32) -> &'static str {
    if (flags & (ARKPWR03_FLAG_UNPADDED_SFT | ARKPWR03_FLAG_EMB_I4_G32)) != 0 {
        "arkpwr04_v2"
    } else {
        "legacy_arkpwr"
    }
}

/// Deterministic integer MSE-optimal Block-32 `INT4` (`[-8..+7]`, `qstep in 1..=20`, `0` FP!) embedding quantizer.
/// Tie-breaks toward the smallest `qstep`; half-way values round away from zero via `(2 * |x| + qg) / (2 * qg)`
/// (exact bit-for-bit match with Python `Gen-3.1` GPU QAT!).
fn p3_quantize_emb_i8_to_i4_g32(emb_i8_bytes: &[u8], vs: usize, dm: usize) -> Result<(Vec<u8>, Vec<u8>, i32, u64), String> {
    if dm < 32 || (dm & 31) != 0 {
        return Err(format!("emb_i4_g32 requires d_model multiple of 32, got {}", dm));
    }
    if emb_i8_bytes.len() != vs * dm {
        return Err("emb_i4_g32 input slice size mismatch".to_string());
    }
    let n_blk = dm >> 5;
    let row_pk = dm >> 1;
    let mut pk = vec![0u8; vs * row_pk];
    let mut qs = vec![0u8; vs * n_blk];
    let mut max_abs_err: i32 = 0;
    let mut sum_sq_err: u64 = 0;
    for v in 0..vs {
        let row = &emb_i8_bytes[v * dm..(v + 1) * dm];
        let pk_row = &mut pk[v * row_pk..(v + 1) * row_pk];
        let qs_row = &mut qs[v * n_blk..(v + 1) * n_blk];
        for b in 0..n_blk {
            let blk = &row[b * 32..b * 32 + 32];
            let mut best_qg: i32 = 1;
            let mut best_err: i64 = i64::MAX;
            for qg in 1..=20i32 {
                let two_qg = 2 * qg;
                let mut err: i64 = 0;
                for k in 0..32 {
                    let x = blk[k] as i8 as i32;
                    let ax = x.abs();
                    let mag = (2 * ax + qg) / two_qg;
                    let c = (if x >= 0 { mag } else { -mag }).clamp(-8, 7);
                    let d = (x - c * qg) as i64;
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best_qg = qg;
                    if err == 0 {
                        break;
                    }
                }
            }
            qs_row[b] = best_qg as u8;
            let two_qg = 2 * best_qg;
            for k in 0..16 {
                let x0 = blk[k * 2] as i8 as i32;
                let x1 = blk[k * 2 + 1] as i8 as i32;
                let m0 = (2 * x0.abs() + best_qg) / two_qg;
                let m1 = (2 * x1.abs() + best_qg) / two_qg;
                let c0 = (if x0 >= 0 { m0 } else { -m0 }).clamp(-8, 7);
                let c1 = (if x1 >= 0 { m1 } else { -m1 }).clamp(-8, 7);
                let e0 = (x0 - c0 * best_qg).abs();
                let e1 = (x1 - c1 * best_qg).abs();
                if e0 > max_abs_err { max_abs_err = e0; }
                if e1 > max_abs_err { max_abs_err = e1; }
                sum_sq_err += (e0 as u64) * (e0 as u64) + (e1 as u64) * (e1 as u64);
                pk_row[b * 16 + k] = ((c0 & 0x0F) as u8) | (((c1 & 0x0F) as u8) << 4);
            }
        }
    }
    let tot_elems = (vs * dm).max(1) as u128;
    let mse_x1000 = (((sum_sq_err as u128) * 1000u128 + (tot_elems / 2)) / tot_elems) as u64;
    Ok((pk, qs, max_abs_err, mse_x1000))
}

fn p3_dequantize_emb_i4_g32_to_i8(pk: &[u8], qs: &[u8], vs: usize, dm: usize) -> Result<Vec<u8>, String> {
    let n_blk = dm >> 5;
    let row_pk = dm >> 1;
    if pk.len() != vs * row_pk || qs.len() != vs * n_blk {
        return Err("emb_i4_g32 slice length mismatch during i8 reconstruction".to_string());
    }
    let mut out = vec![0u8; vs * dm];
    for v in 0..vs {
        for b in 0..n_blk {
            let qg = qs[v * n_blk + b] as i32;
            let bp = &pk[v * row_pk + b * 16..v * row_pk + b * 16 + 16];
            let dst = &mut out[v * dm + b * 32..v * dm + b * 32 + 32];
            for k in 0..16 {
                let ub = bp[k];
                let lo = (((ub & 0x0F) ^ 0x08) as i32) - 8;
                let hi = (((ub >> 4) ^ 0x08) as i32) - 8;
                dst[k * 2] = (lo * qg).clamp(-128, 127) as i8 as u8;
                dst[k * 2 + 1] = (hi * qg).clamp(-128, 127) as i8 as u8;
            }
        }
    }
    Ok(out)
}

const P3_CODE9_TO_NIB: [u8; 9] = [0x0, 0x4, 0x5, 0x6, 0x7, 0xC, 0xD, 0xE, 0xF];
const P3_NIB_TO_CODE9: [u8; 16] = [
    0, 0xFF, 0xFF, 0xFF, 1, 2, 3, 4,
    0xFF, 0xFF, 0xFF, 0xFF, 5, 6, 7, 8,
];

#[inline]
fn p3_pack_4in13_row16(in16: &[u8]) -> Result<[u8; 13], String> {
    if in16.len() != 16 {
        return Err("p3_pack_4in13_row16 expected 16 bytes".to_string());
    }
    let mut idx = [0u64; 8];
    for m in 0..8 {
        let b0 = in16[m * 2];
        let b1 = in16[m * 2 + 1];
        let c0 = P3_NIB_TO_CODE9[(b0 & 0x0F) as usize];
        let c1 = P3_NIB_TO_CODE9[(b0 >> 4) as usize];
        let c2 = P3_NIB_TO_CODE9[(b1 & 0x0F) as usize];
        let c3 = P3_NIB_TO_CODE9[(b1 >> 4) as usize];
        if ((c0 | c1 | c2 | c3) & 0xF0) != 0 {
            return Err(format!("Invalid non-Base-9 nibble in row bytes [{:#04x}, {:#04x}]", b0, b1));
        }
        idx[m] = (c0 as u64) + 9 * (c1 as u64) + 81 * (c2 as u64) + 729 * (c3 as u64);
    }
    let lo64: u64 = idx[0] | (idx[1] << 13) | (idx[2] << 26) | (idx[3] << 39) | ((idx[4] & 0xFFF) << 52);
    let hi40: u64 = (idx[4] >> 12) | (idx[5] << 1) | (idx[6] << 14) | (idx[7] << 27);
    let mut out = [0u8; 13];
    out[0..8].copy_from_slice(&lo64.to_le_bytes());
    out[8..12].copy_from_slice(&(hi40 as u32).to_le_bytes());
    out[12] = ((hi40 >> 32) & 0xFF) as u8;
    let chk = p3_unpack_4in13_row16(&out)?;
    if chk[..] != in16[..] {
        return Err("4-in-13 internal roundtrip mismatch".to_string());
    }
    Ok(out)
}

#[inline]
fn p3_unpack_4in13_row16(pk13: &[u8]) -> Result<[u8; 13 + 3], String> {
    if pk13.len() != 13 {
        return Err("p3_unpack_4in13_row16 expected 13 bytes".to_string());
    }
    let mut b8 = [0u8; 8];
    b8.copy_from_slice(&pk13[0..8]);
    let lo64 = u64::from_le_bytes(b8);
    let hi32 = u32::from_le_bytes([pk13[8], pk13[9], pk13[10], pk13[11]]) as u64;
    let hi40 = hi32 | ((pk13[12] as u64) << 32);
    let idx = [
        (lo64 & 0x1FFF) as u32,
        ((lo64 >> 13) & 0x1FFF) as u32,
        ((lo64 >> 26) & 0x1FFF) as u32,
        ((lo64 >> 39) & 0x1FFF) as u32,
        (((lo64 >> 52) | ((hi40 & 1) << 12)) & 0x1FFF) as u32,
        ((hi40 >> 1) & 0x1FFF) as u32,
        ((hi40 >> 14) & 0x1FFF) as u32,
        ((hi40 >> 27) & 0x1FFF) as u32,
    ];
    let mut out = [0u8; 16];
    for m in 0..8 {
        let mut v = idx[m];
        if v >= 6561 {
            return Err(format!("Invalid 4-in-13 code {} >= 6561", v));
        }
        let c0 = (v % 9) as usize; v /= 9;
        let c1 = (v % 9) as usize; v /= 9;
        let c2 = (v % 9) as usize; v /= 9;
        let c3 = (v % 9) as usize;
        out[m * 2] = P3_CODE9_TO_NIB[c0] | (P3_CODE9_TO_NIB[c1] << 4);
        out[m * 2 + 1] = P3_CODE9_TO_NIB[c2] | (P3_CODE9_TO_NIB[c3] << 4);
    }
    Ok(out)
}

#[inline]
fn p3_align(x: usize, a: usize) -> usize {
    (x + (a - 1)) & !(a - 1)
}
#[inline]
fn p3_aosoa_al_off(gl: usize) -> usize {
    p3_align(gl * 16, 64)
}
#[inline]
fn p3_isqrt_ceil_u64(x: u64) -> u64 {
    let mut r: u64 = 0;
    let mut b: u64 = 1u64 << 62;
    let mut rem = x;
    while b > rem {
        b >>= 2;
    }
    while b != 0 {
        if rem >= r + b {
            rem -= r + b;
            r = (r >> 1) + b;
        } else {
            r >>= 1;
        }
        b >>= 2;
    }
    if r * r < x { r + 1 } else { r }
}
#[inline]
fn p3_read_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn p3_read_i32_ok(b: &[u8], off: usize) -> Result<i32, String> {
    let end = off.checked_add(4).ok_or_else(|| "ARKPWR02 offset overflow".to_string())?;
    if end > b.len() {
        return Err(format!("ARKPWR02 truncated read at offset {}", off));
    }
    Ok(p3_read_i32(b, off))
}
#[inline]
fn p3_read_dim_pos(b: &[u8], off: usize, max_v: usize, name: &str) -> Result<usize, String> {
    let v = p3_read_i32_ok(b, off)?;
    if v <= 0 || (v as usize) > max_v {
        return Err(format!("ARKPWR02 invalid {}={} (expected 1..={})", name, v, max_v));
    }
    Ok(v as usize)
}
#[inline]
fn p3_read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn p3_write_pad<W: Write>(w: &mut W, off: &mut usize, align: usize) -> Result<(), String> {
    let rem = *off & (align - 1);
    if rem == 0 {
        return Ok(());
    }
    let mut pad = align - rem;
    let z = [0u8; 256];
    while pad > 0 {
        let ch = pad.min(z.len());
        w.write_all(&z[..ch]).map_err(|e| e.to_string())?;
        *off += ch;
        pad -= ch;
    }
    Ok(())
}

fn p3_mat_span(di: usize, do_: usize) -> (usize, usize, usize, usize) {
    let dop = p3_align(do_, 32);
    let nt = dop >> 5;
    let gl = if di % 64 == 0 { 64 } else if di % 32 == 0 { 32 } else { di };
    let ng = di / gl;
    (nt, ng, gl, nt * ng * gl * 16)
}

fn p3_check_mat_alpha_i16(src: &[u8], off: &mut usize, di: usize, do_: usize) -> Result<bool, String> {
    let (nt, ng, _, w_bytes) = p3_mat_span(di, do_);
    let a_bytes = nt * ng * 128;
    *off = p3_align(*off, 64);
    *off = p3_align(*off + w_bytes, 64);
    let a_start = *off;
    *off = p3_align(*off + a_bytes, 64);
    if *off > src.len() {
        return Err("ARKPWR02 matrix slice out of bounds in pass 0".to_string());
    }
    let lim: i64 = 32767i64 << 16;
    for k in 0..(nt * ng * 32) {
        let v = (p3_read_i32(src, a_start + k * 4) as i64).abs();
        if v > lim {
            return Ok(false);
        }
    }
    Ok(true)
}

struct P3CanonMat {
    nt32: usize,
    ng: usize,
    gl: usize,
    w16: Vec<u8>,                     // canonical `[nt32, ng, gl, 16]`
    alpha_i32: Option<Vec<i32>>,      // `[nt32, ng, 32]`
    alpha_i16: Option<(Vec<u8>, Vec<i16>)>, // `(sh[nt32*ng], q16[nt32*ng*32])` in canonical `ti * ng + b` order
}

fn p3_read_canon_mat(
    src: &[u8],
    in_off: &mut usize,
    di: usize,
    do_: usize,
    src_aosoa: bool,
    src_alpha16: bool,
    src_w256: bool,
    src_pack13: bool,
) -> Result<P3CanonMat, String> {
    let (nt32, ng, gl, w16_bytes) = p3_mat_span(di, do_);
    let n_blk = nt32 * ng;
    *in_off = p3_align(*in_off, 64);
    if !src_aosoa {
        let a_bytes = n_blk * 128;
        let w_start = *in_off;
        *in_off = p3_align(*in_off + w16_bytes, 64);
        let a_start = *in_off;
        *in_off = p3_align(*in_off + a_bytes, 64);
        if *in_off > src.len() {
            return Err("ARKPWR02 matrix slice out of bounds".to_string());
        }
        let w16 = src[w_start..w_start + w16_bytes].to_vec();
        let mut a32 = Vec::with_capacity(n_blk * 32);
        for k in 0..(n_blk * 32) {
            a32.push(p3_read_i32(src, a_start + k * 4));
        }
        return Ok(P3CanonMat { nt32, ng, gl, w16, alpha_i32: Some(a32), alpha_i16: None });
    }

    let mut sh_raw = vec![0u8; n_blk];
    if src_alpha16 {
        if *in_off + n_blk > src.len() {
            return Err("ARKPWR03 alpha_sh slice out of bounds".to_string());
        }
        sh_raw.copy_from_slice(&src[*in_off..*in_off + n_blk]);
        for &sv in &sh_raw {
            if sv > 16 {
                return Err(format!("Invalid alpha_sh={} > 16", sv));
            }
        }
        *in_off = p3_align(*in_off + n_blk, 64);
    }

    let row_b = if src_pack13 { 13usize } else { 16usize };
    let mut w16 = vec![0u8; w16_bytes];
    if src_w256 {
        if (do_ & 255) != 0 || (nt32 & 7) != 0 {
            return Err(format!("wide256 input matrix invalid d_out={}", do_));
        }
        *in_off = p3_align(*in_off, 128);
        let nt256 = nt32 >> 3;
        let wide_row_b = 8 * row_b;
        let al_off = p3_align(gl * wide_row_b, 128);
        let a_wide = if src_alpha16 { 512usize } else { 1024usize };
        let blk_stride = al_off + a_wide;
        let tot_b = nt256 * ng * blk_stride;
        if *in_off + tot_b > src.len() {
            return Err("ARKPWR03 wide256 matrix slice out of bounds".to_string());
        }
        let blk_base = *in_off;
        *in_off = p3_align(*in_off + tot_b, 64);
        let mut sh_can = vec![0u8; n_blk];
        let mut q16_can = if src_alpha16 { vec![0i16; n_blk * 32] } else { Vec::new() };
        let mut a32_can = if !src_alpha16 { vec![0i32; n_blk * 32] } else { Vec::new() };
        for t256 in 0..nt256 {
            for b in 0..ng {
                let gb256 = t256 * ng + b;
                let bp = blk_base + gb256 * blk_stride;
                for tk in 0..8 {
                    let ti = t256 * 8 + tk;
                    let gb = ti * ng + b;
                    if src_alpha16 {
                        sh_can[gb] = sh_raw[gb256 * 8 + tk];
                    }
                    for u in 0..gl {
                        let rs = bp + u * wide_row_b + tk * row_b;
                        let rd = (gb * gl + u) * 16;
                        if src_pack13 {
                            let dec = p3_unpack_4in13_row16(&src[rs..rs + 13])?;
                            w16[rd..rd + 16].copy_from_slice(&dec);
                        } else {
                            w16[rd..rd + 16].copy_from_slice(&src[rs..rs + 16]);
                        }
                    }
                    if src_alpha16 {
                        let ao = bp + al_off + tk * 64;
                        for c in 0..32 {
                            q16_can[gb * 32 + c] = i16::from_le_bytes([src[ao + c * 2], src[ao + c * 2 + 1]]);
                        }
                    } else {
                        let ao = bp + al_off + tk * 128;
                        for c in 0..32 {
                            a32_can[gb * 32 + c] = p3_read_i32(src, ao + c * 4);
                        }
                    }
                }
            }
        }
        if src_alpha16 {
            Ok(P3CanonMat { nt32, ng, gl, w16, alpha_i32: None, alpha_i16: Some((sh_can, q16_can)) })
        } else {
            Ok(P3CanonMat { nt32, ng, gl, w16, alpha_i32: Some(a32_can), alpha_i16: None })
        }
    } else {
        let al_off = p3_align(gl * row_b, 64);
        let a_blk = if src_alpha16 { 64usize } else { 128usize };
        let blk_stride = al_off + a_blk;
        let tot_b = n_blk * blk_stride;
        if *in_off + tot_b > src.len() {
            return Err("ARKPWR03 AoSoA matrix slice out of bounds".to_string());
        }
        let blk_base = *in_off;
        *in_off = p3_align(*in_off + tot_b, 64);
        let mut q16_can = if src_alpha16 { vec![0i16; n_blk * 32] } else { Vec::new() };
        let mut a32_can = if !src_alpha16 { vec![0i32; n_blk * 32] } else { Vec::new() };
        for gb in 0..n_blk {
            let bp = blk_base + gb * blk_stride;
            for u in 0..gl {
                let rs = bp + u * row_b;
                let rd = (gb * gl + u) * 16;
                if src_pack13 {
                    let dec = p3_unpack_4in13_row16(&src[rs..rs + 13])?;
                    w16[rd..rd + 16].copy_from_slice(&dec);
                } else {
                    w16[rd..rd + 16].copy_from_slice(&src[rs..rs + 16]);
                }
            }
            if src_alpha16 {
                let ao = bp + al_off;
                for c in 0..32 {
                    q16_can[gb * 32 + c] = i16::from_le_bytes([src[ao + c * 2], src[ao + c * 2 + 1]]);
                }
            } else {
                let ao = bp + al_off;
                for c in 0..32 {
                    a32_can[gb * 32 + c] = p3_read_i32(src, ao + c * 4);
                }
            }
        }
        if src_alpha16 {
            Ok(P3CanonMat { nt32, ng, gl, w16, alpha_i32: None, alpha_i16: Some((sh_raw, q16_can)) })
        } else {
            Ok(P3CanonMat { nt32, ng, gl, w16, alpha_i32: Some(a32_can), alpha_i16: None })
        }
    }
}

fn p3_write_canon_mat<W: Write>(
    cm: &P3CanonMat,
    w: &mut W,
    out_off: &mut usize,
    do_: usize,
    dst_alpha_i16: bool,
    dst_w256: bool,
    dst_pack13: bool,
    alpha_max_abs_err: &mut i64,
    alpha_max_tile_rel_ppm: &mut u64,
) -> Result<(), String> {
    let (nt32, ng, gl) = (cm.nt32, cm.ng, cm.gl);
    let n_blk = nt32 * ng;
    if dst_pack13 && gl > 64 {
        return Err(format!("4-in-13 packing requires group_len <= 64, got {}", gl));
    }
    let row_b = if dst_pack13 { 13usize } else { 16usize };

    // Resolve canonical `(sh_can, q16_can)` or `a32_can` (`0` re-quantization when input is already `alpha_i16`!)
    let mut sh_can = vec![0u8; n_blk];
    let mut q16_can = vec![0i16; if dst_alpha_i16 { n_blk * 32 } else { 0 }];
    let mut a32_can = vec![0i32; if !dst_alpha_i16 { n_blk * 32 } else { 0 }];
    if dst_alpha_i16 {
        if let Some((ref sh_in, ref q16_in)) = cm.alpha_i16 {
            sh_can.copy_from_slice(sh_in);
            q16_can.copy_from_slice(q16_in);
        } else if let Some(ref a32_in) = cm.alpha_i32 {
            for gb in 0..n_blk {
                let mut mx_a: i64 = 0;
                for c in 0..32 {
                    let av = (a32_in[gb * 32 + c] as i64).abs();
                    if av > mx_a { mx_a = av; }
                }
                let mut sh: u8 = 0;
                while sh < 16 && mx_a > (32767i64 << sh) { sh += 1; }
                sh_can[gb] = sh;
                let sh_i = sh as i32;
                let hb: i64 = if sh_i > 0 { 1i64 << (sh_i - 1) } else { 0 };
                let mut mx_e: i64 = 0;
                for c in 0..32 {
                    let v = a32_in[gb * 32 + c] as i64;
                    let q = (if sh_i == 0 { v } else if v >= 0 { (v + hb) >> sh_i } else { -((-v + hb) >> sh_i) }).clamp(-32767, 32767);
                    let err = (v - (q << sh_i)).abs();
                    if err > mx_e { mx_e = err; }
                    q16_can[gb * 32 + c] = q as i16;
                }
                if mx_e > *alpha_max_abs_err { *alpha_max_abs_err = mx_e; }
                if mx_a > 0 {
                    let ppm = ((mx_e as u128 * 1_000_000u128) / (mx_a as u128)) as u64;
                    if ppm > *alpha_max_tile_rel_ppm { *alpha_max_tile_rel_ppm = ppm; }
                }
            }
        } else {
            return Err("Missing alpha data in P3CanonMat".to_string());
        }
    } else if let Some(ref a32_in) = cm.alpha_i32 {
        a32_can.copy_from_slice(a32_in);
    } else if let Some((ref sh_in, ref q16_in)) = cm.alpha_i16 {
        for gb in 0..n_blk {
            let sh = sh_in[gb] as i32;
            for c in 0..32 {
                a32_can[gb * 32 + c] = (q16_in[gb * 32 + c] as i32) << sh;
            }
        }
    }

    p3_write_pad(w, out_off, 64)?;
    let z128 = [0u8; 128];
    if dst_w256 {
        if (do_ & 255) != 0 || (nt32 & 7) != 0 {
            return Err(format!("wide256 requires d_out multiple of 256, got {}", do_));
        }
        let nt256 = nt32 >> 3;
        if dst_alpha_i16 {
            let mut sh_w = vec![0u8; n_blk];
            for t256 in 0..nt256 {
                for b in 0..ng {
                    for tk in 0..8 {
                        let ti = t256 * 8 + tk;
                        sh_w[(t256 * ng + b) * 8 + tk] = sh_can[ti * ng + b];
                    }
                }
            }
            w.write_all(&sh_w).map_err(|e| e.to_string())?;
            *out_off += sh_w.len();
        }
        p3_write_pad(w, out_off, 128)?;
        let wide_row_b = 8 * row_b;
        let al_off = p3_align(gl * wide_row_b, 128);
        let mut row_buf = [0u8; 128];
        let mut a16_buf = [0u8; 64];
        let mut a32_buf = [0u8; 128];
        for t256 in 0..nt256 {
            for b in 0..ng {
                for u in 0..gl {
                    for tk in 0..8 {
                        let ti = t256 * 8 + tk;
                        let gb = ti * ng + b;
                        let s16 = &cm.w16[(gb * gl + u) * 16..(gb * gl + u + 1) * 16];
                        if dst_pack13 {
                            let pk13 = p3_pack_4in13_row16(s16)?;
                            row_buf[tk * 13..(tk + 1) * 13].copy_from_slice(&pk13);
                        } else {
                            row_buf[tk * 16..(tk + 1) * 16].copy_from_slice(s16);
                        }
                    }
                    w.write_all(&row_buf[..wide_row_b]).map_err(|e| e.to_string())?;
                    *out_off += wide_row_b;
                }
                if al_off > gl * wide_row_b {
                    let pd = al_off - gl * wide_row_b;
                    w.write_all(&z128[..pd]).map_err(|e| e.to_string())?;
                    *out_off += pd;
                }
                for tk in 0..8 {
                    let ti = t256 * 8 + tk;
                    let gb = ti * ng + b;
                    if dst_alpha_i16 {
                        for c in 0..32 {
                            a16_buf[c * 2..c * 2 + 2].copy_from_slice(&q16_can[gb * 32 + c].to_le_bytes());
                        }
                        w.write_all(&a16_buf).map_err(|e| e.to_string())?;
                        *out_off += 64;
                    } else {
                        for c in 0..32 {
                            a32_buf[c * 4..c * 4 + 4].copy_from_slice(&a32_can[gb * 32 + c].to_le_bytes());
                        }
                        w.write_all(&a32_buf).map_err(|e| e.to_string())?;
                        *out_off += 128;
                    }
                }
            }
        }
        p3_write_pad(w, out_off, 64)
    } else {
        if dst_alpha_i16 {
            w.write_all(&sh_can).map_err(|e| e.to_string())?;
            *out_off += sh_can.len();
            p3_write_pad(w, out_off, 64)?;
        }
        let wb_blk = gl * row_b;
        let al_off = p3_align(wb_blk, 64);
        let mut a16_buf = [0u8; 64];
        let mut a32_buf = [0u8; 128];
        for gb in 0..n_blk {
            for u in 0..gl {
                let s16 = &cm.w16[(gb * gl + u) * 16..(gb * gl + u + 1) * 16];
                if dst_pack13 {
                    let pk13 = p3_pack_4in13_row16(s16)?;
                    w.write_all(&pk13).map_err(|e| e.to_string())?;
                } else {
                    w.write_all(s16).map_err(|e| e.to_string())?;
                }
            }
            *out_off += wb_blk;
            if al_off > wb_blk {
                let pd = al_off - wb_blk;
                w.write_all(&z128[..pd]).map_err(|e| e.to_string())?;
                *out_off += pd;
            }
            if dst_alpha_i16 {
                for c in 0..32 {
                    a16_buf[c * 2..c * 2 + 2].copy_from_slice(&q16_can[gb * 32 + c].to_le_bytes());
                }
                w.write_all(&a16_buf).map_err(|e| e.to_string())?;
                *out_off += 64;
            } else {
                for c in 0..32 {
                    a32_buf[c * 4..c * 4 + 4].copy_from_slice(&a32_can[gb * 32 + c].to_le_bytes());
                }
                w.write_all(&a32_buf).map_err(|e| e.to_string())?;
                *out_off += 128;
            }
        }
        p3_write_pad(w, out_off, 64)
    }
}

pub fn cmd_pack_arkpwr3(in_path: &Path, out_path: &Path, with_coarse4: bool, with_wide256: bool, want_json: bool) -> Result<(), String> {
    cmd_pack_arkpwr3_ex(in_path, out_path, Some(with_coarse4), with_wide256, true, true, false, want_json)
}

pub fn cmd_pack_arkpwr3_ex(
    in_path: &Path,
    out_path: &Path,
    with_coarse4_opt: Option<bool>,
    with_wide256: bool,
    with_wide256_brick: bool,
    with_pack13: bool,
    want_arkpwr4: bool,
    want_json: bool,
) -> Result<(), String> {
    cmd_pack_arkpwr3_ex2(
        in_path,
        out_path,
        with_coarse4_opt,
        with_wide256,
        with_wide256_brick,
        with_pack13,
        None,
        None,
        want_arkpwr4,
        want_json,
    )
}

pub fn cmd_pack_arkpwr3_ex2(
    in_path: &Path,
    out_path: &Path,
    with_coarse4_opt: Option<bool>,
    with_wide256: bool,
    with_wide256_brick: bool,
    with_pack13: bool,
    unpadded_sft_opt: Option<bool>,
    emb_i4_opt: Option<bool>,
    want_arkpwr4: bool,
    want_json: bool,
) -> Result<(), String> {
    cmd_pack_arkpwr3_impl(
        in_path,
        out_path,
        with_coarse4_opt,
        with_wide256,
        with_wide256_brick,
        with_pack13,
        unpadded_sft_opt,
        emb_i4_opt,
        want_arkpwr4,
        want_json,
        true,
    )
}

fn cmd_pack_arkpwr3_impl(
    in_path: &Path,
    out_path: &Path,
    with_coarse4_opt: Option<bool>,
    with_wide256: bool,
    with_wide256_brick: bool,
    with_pack13: bool,
    unpadded_sft_opt: Option<bool>,
    emb_i4_opt: Option<bool>,
    want_arkpwr4: bool,
    want_json: bool,
    emit_stdout: bool,
) -> Result<(), String> {
    let t0 = Instant::now();
    let f = fs::File::open(in_path).map_err(|e| format!("Open {} failed: {}", in_path.display(), e))?;
    let in_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
    let mm = crate::arkdb_imprint::RawFileMmap::map_readonly(f, in_len, false)?;
    let src = mm.as_slice();
    if src.len() < 128 {
        return Err("Input container is shorter than 128-byte header".to_string());
    }
    let src_is_v3 = if &src[0..8] == b"ARKPWR02" {
        false
    } else if &src[0..8] == b"ARKPWR03" || &src[0..8] == b"ARKPWR04" {
        true
    } else {
        return Err("Input is not a valid ARKPWR02/ARKPWR03/ARKPWR04 container".to_string());
    };
    let src_flags = if src_is_v3 { p3_read_u32(src, 12) } else { 0 };
    let src_aosoa    = src_is_v3 && (src_flags & ARKPWR03_FLAG_AOSOA) != 0;
    let src_alpha16  = src_is_v3 && (src_flags & ARKPWR03_FLAG_ALPHA_I16) != 0;
    let src_coarse4  = src_is_v3 && (src_flags & ARKPWR03_FLAG_LM_COARSE4) != 0;
    let src_w256     = src_is_v3 && (src_flags & ARKPWR03_FLAG_WIDE256_OUT) != 0;
    let src_w256_br  = src_is_v3 && (src_flags & ARKPWR03_FLAG_WIDE256_BRICK_OUT) != 0;
    let src_pack13   = src_is_v3 && (src_flags & ARKPWR03_FLAG_PACK_4IN13) != 0;
    let src_unpadded = src_is_v3 && (src_flags & ARKPWR03_FLAG_UNPADDED_SFT) != 0;
    let src_emb_i4   = src_is_v3 && (src_flags & ARKPWR03_FLAG_EMB_I4_G32) != 0;
    let src_lora_mode: u32 = if !src_is_v3 {
        0
    } else if (src_flags & ARKPWR03_FLAG_LORA_I16SC) != 0 {
        2
    } else if (src_flags & ARKPWR03_FLAG_LORA_I16S6) != 0 {
        1
    } else {
        0
    };
    if ((src_alpha16 || src_w256 || src_w256_br || src_pack13 || src_emb_i4) && !src_aosoa) || (src_emb_i4 && src_coarse4) {
        return Err("Invalid source ARKPWR03 flags".to_string());
    }

    let dm = p3_read_dim_pos(src, 16, 2048, "d_model")?;
    let db = p3_read_dim_pos(src, 20, 2048, "d_bus")?;
    let dsh = p3_read_dim_pos(src, 24, 16384, "d_ff_sh")?;
    let dexp = p3_read_dim_pos(src, 28, 16384, "d_ff_exp")?;
    let dbr = p3_read_dim_pos(src, 32, 16384, "d_brick")?;
    let lr = p3_read_dim_pos(src, 36, 64, "lora_r")?;
    let nl = p3_read_dim_pos(src, 40, 21, "n_layers")?;
    let nexp = p3_read_dim_pos(src, 44, 6, "n_exp")?;
    let nbr_i32 = p3_read_i32_ok(src, 48)?;
    if nbr_i32 < 0 || nbr_i32 > 5 {
        return Err(format!("ARKPWR02 invalid n_bricks={} (expected 0..=5)", nbr_i32));
    }
    let nbr = nbr_i32 as usize;
    let vs = p3_read_dim_pos(src, 52, 262144, "vocab_size")?;
    let cr = p3_read_dim_pos(src, 56, 64, "callosum_r")?;
    let nm = p3_read_dim_pos(src, 60, 4, "n_modes")?;
    let nst = p3_read_dim_pos(src, 64, 256, "n_st_feats")?;
    let bmask = [p3_read_u32(src, 68), p3_read_u32(src, 72)];

    let has_tok = src.len() >= 24 && &src[src.len() - 8..] == b"ARKTOK02";
    let (tok_off, tok_len) = if has_tok {
        let to = u64::from_le_bytes(src[src.len() - 24..src.len() - 16].try_into().unwrap()) as usize;
        let tl = u64::from_le_bytes(src[src.len() - 16..src.len() - 8].try_into().unwrap()) as usize;
        if to.checked_add(tl).and_then(|x| x.checked_add(24)) != Some(src.len()) {
            return Err("Invalid trailing ARKTOK02 footer in source container".to_string());
        }
        (to, tl)
    } else {
        (0, 0)
    };

    let mut lora_all_i16s6 = true;
    let mut lora_all_i16sc = true;
    let mut lora_max_sc_col: i64 = 1;
    let mut alpha_all_i16 = true;
    if !src_is_v3 {
        let mut off = 128usize;
        for hi in 0..2 {
            off = p3_align(off, 64);
            off = p3_align(off + vs * dm, 64);
            off = p3_align(off + vs * 4, 64);
            off = p3_align(off + (5 * dm + 6) * 4, 64);
            for _li in 0..nl {
                let has_rosa = p3_read_i32_ok(src, off)? != 0;
                off = p3_align(off + 4, 64);
                let vc = 19 * dm + 8 * dm * lr + 64 + 4 * dm + dm * nexp + nexp + 3 * dm + 3
                    + if has_rosa { 2 * dm * cr + dm + 1 } else { 0 };
                let vec_end = off.checked_add(vc * 4).ok_or_else(|| "ARKPWR02 vec_end overflow".to_string())?;
                if vec_end > src.len() {
                    return Err("ARKPWR02 layer vector slab out of bounds in pass 0".to_string());
                }
                let mut lp = off + 19 * dm * 4;
                for _m in 0..4 {
                    for &(di, do_) in &[(dm, lr), (lr, dm)] {
                        for j in 0..do_ {
                            let mut cm: i64 = 0;
                            for i in 0..di {
                                let v = p3_read_i32(src, lp + (i * do_ + j) * 4);
                                if (v & 63) != 0 || (v >> 6) < -32768 || (v >> 6) > 32767 {
                                    lora_all_i16s6 = false;
                                }
                                let av = (v as i64).abs();
                                if av > cm { cm = av; }
                            }
                            let sc = ((cm + 32766) / 32767).max(1);
                            if sc > lora_max_sc_col { lora_max_sc_col = sc; }
                            if sc > 4096 || (di as i64).saturating_mul(sc) > (1280i64 * 4096i64) {
                                lora_all_i16sc = false;
                            }
                        }
                        lp += di * do_ * 4;
                    }
                }
                off = p3_align(vec_end, 64);
                for &(di, do_) in &[(dm, dm), (dm, dm), (dm, dm), (dm, dm), (dm, dsh), (dsh, dm), (dm, db), (db, dm)] {
                    if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
                }
                for _e in 0..nexp {
                    for &(di, do_) in &[(dm, dexp), (dexp, dm)] {
                        if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
                    }
                }
            }
            for b in 0..nbr {
                if ((bmask[hi] >> b) & 1) == 0 { continue; }
                off = p3_align(off, 65536);
                let bs = off;
                for _li in 0..nl {
                    off = p3_align(off + 20, 64);
                    off = p3_align(off + db * 4, 64);
                    for &(di, do_) in &[(db, dbr), (dbr, db)] {
                        if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
                    }
                    for _ci in 0..4 {
                        for &(di, do_) in &[(db, 32), (32, db)] {
                            if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
                        }
                    }
                    for &(di, do_) in &[(db, 8), (8, db)] {
                        if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
                    }
                }
                if off - bs < 65536 { off = p3_align(off, 65536); }
            }
        }
        off = p3_align(off, 65536);
        for _s in 0..nl.min(4) {
            for &(di, do_) in &[(dm, cr), (cr, dm), (dm, cr), (cr, dm)] {
                if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
            }
        }
        off = p3_align(off + 60, 64);
        off = p3_align(off + 2 * dm * 4, 64);
        for &(di, do_) in &[(dm, nm), (nst, nm)] {
            if !p3_check_mat_alpha_i16(src, &mut off, di, do_)? { alpha_all_i16 = false; }
        }
    } else {
        alpha_all_i16 = src_alpha16;
    }

    let lora_mode: u32 = if src_is_v3 {
        src_lora_mode
    } else if lora_all_i16s6 {
        1
    } else if lora_all_i16sc {
        2
    } else {
        0
    };
    let mut all_gl_le_64 = true;
    for &di in &[dm, dsh, db, dexp, dbr, 32usize, 8usize, cr, nst] {
        let gl = if di % 64 == 0 { 64 } else if di % 32 == 0 { 32 } else { di };
        if gl > 64 { all_gl_le_64 = false; }
    }
    let do_emb_i4 = emb_i4_opt.unwrap_or(src_emb_i4) && dm >= 32 && (dm & 31) == 0;
    let do_unpadded = unpadded_sft_opt.unwrap_or(src_unpadded);
    let with_coarse4 = with_coarse4_opt.unwrap_or(src_coarse4);
    let do_coarse4 = !do_emb_i4 && with_coarse4 && dm >= 32 && (dm & 31) == 0;
    let do_wide256 = with_wide256 && dm >= 256 && (dm & 255) == 0;
    let do_wide256_br = with_wide256_brick && db >= 256 && (db & 255) == 0;
    let do_pack13 = with_pack13 && all_gl_le_64;

    let mut flags = ARKPWR03_FLAG_BRICK_64K | ARKPWR03_FLAG_AOSOA;
    if lora_mode == 1 {
        flags |= ARKPWR03_FLAG_LORA_I16S6;
    } else if lora_mode == 2 {
        flags |= ARKPWR03_FLAG_LORA_I16SC;
    }
    if alpha_all_i16 {
        flags |= ARKPWR03_FLAG_ALPHA_I16;
    }
    if do_coarse4 {
        flags |= ARKPWR03_FLAG_LM_COARSE4;
    }
    if do_wide256 {
        flags |= ARKPWR03_FLAG_WIDE256_OUT;
    }
    if do_wide256_br {
        flags |= ARKPWR03_FLAG_WIDE256_BRICK_OUT;
    }
    if do_pack13 {
        flags |= ARKPWR03_FLAG_PACK_4IN13;
    }
    if do_unpadded {
        flags |= ARKPWR03_FLAG_UNPADDED_SFT;
    }
    if do_emb_i4 {
        flags |= ARKPWR03_FLAG_EMB_I4_G32;
    }
    let mut alpha_max_abs_err: i64 = 0;
    let mut alpha_max_tile_rel_ppm: u64 = 0;
    let mut lora_max_col_rel_ppm: u64 = 0;
    let mut emb_i4_max_abs_err: i32 = 0;
    let mut emb_i4_mse_x1000: u64 = 0;

    let out_f = fs::File::create(out_path).map_err(|e| format!("Create {} failed: {}", out_path.display(), e))?;
    let mut w = io::BufWriter::with_capacity(4 * 1024 * 1024, out_f);
    let mut hdr = [0u8; 128];
    hdr.copy_from_slice(&src[0..128]);
    hdr[0..8].copy_from_slice(if want_arkpwr4 { b"ARKPWR04" } else { b"ARKPWR03" });
    hdr[8..12].copy_from_slice(&(if want_arkpwr4 { 4u32 } else { 3u32 }).to_le_bytes());
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    w.write_all(&hdr).map_err(|e| e.to_string())?;

    let xfer_mat = |in_o: &mut usize, w_out: &mut io::BufWriter<fs::File>, out_o: &mut usize,
                    di: usize, do_: usize, sw256: bool, dw256: bool,
                    a_err: &mut i64, a_ppm: &mut u64| -> Result<(), String> {
        let cm = p3_read_canon_mat(src, in_o, di, do_, src_aosoa, src_alpha16, sw256, src_pack13)?;
        p3_write_canon_mat(&cm, w_out, out_o, do_, alpha_all_i16, dw256, do_pack13, a_err, a_ppm)
    };

    let mut in_off = 128usize;
    let mut out_off = 128usize;
    for hi in 0..2 {
        in_off = p3_align(in_off, 64);
        p3_write_pad(&mut w, &mut out_off, 64)?;
        let mut recon_emb_i8: Option<Vec<u8>> = None;
        let emb_i8_slice_opt: Option<(usize, usize)> = if src_emb_i4 {
            let pk_b = vs * (dm >> 1);
            let qs_b = vs * (dm >> 5);
            let pk_s = in_off;
            in_off = p3_align(in_off + pk_b, 64);
            let qs_s = in_off;
            in_off = p3_align(in_off + qs_b, 64);
            if in_off > src.len() {
                return Err("ARKPWR03 emb_i4_g32 slice out of bounds".to_string());
            }
            if do_emb_i4 {
                w.write_all(&src[pk_s..pk_s + pk_b]).map_err(|e| e.to_string())?;
                out_off += pk_b;
                p3_write_pad(&mut w, &mut out_off, 64)?;
                w.write_all(&src[qs_s..qs_s + qs_b]).map_err(|e| e.to_string())?;
                out_off += qs_b;
                p3_write_pad(&mut w, &mut out_off, 64)?;
            } else {
                let rec = p3_dequantize_emb_i4_g32_to_i8(&src[pk_s..pk_s + pk_b], &src[qs_s..qs_s + qs_b], vs, dm)?;
                w.write_all(&rec).map_err(|e| e.to_string())?;
                out_off += rec.len();
                p3_write_pad(&mut w, &mut out_off, 64)?;
                recon_emb_i8 = Some(rec);
            }
            None
        } else {
            let emb_start = in_off;
            let emb_bytes = vs * dm;
            if emb_start + emb_bytes > src.len() {
                return Err("ARKPWR02/03 emb_i8 slice out of bounds".to_string());
            }
            in_off = p3_align(in_off + emb_bytes, 64);
            if do_emb_i4 {
                let (pk, qs, mx_e, mse_k) = p3_quantize_emb_i8_to_i4_g32(&src[emb_start..emb_start + emb_bytes], vs, dm)?;
                if mx_e > emb_i4_max_abs_err { emb_i4_max_abs_err = mx_e; }
                if mse_k > emb_i4_mse_x1000 { emb_i4_mse_x1000 = mse_k; }
                w.write_all(&pk).map_err(|e| e.to_string())?;
                out_off += pk.len();
                p3_write_pad(&mut w, &mut out_off, 64)?;
                w.write_all(&qs).map_err(|e| e.to_string())?;
                out_off += qs.len();
                p3_write_pad(&mut w, &mut out_off, 64)?;
            } else {
                w.write_all(&src[emb_start..emb_start + emb_bytes]).map_err(|e| e.to_string())?;
                out_off += emb_bytes;
                p3_write_pad(&mut w, &mut out_off, 64)?;
            }
            Some((emb_start, emb_bytes))
        };

        let sc_bytes = vs * 4;
        w.write_all(&src[in_off..in_off + sc_bytes]).map_err(|e| e.to_string())?;
        in_off = p3_align(in_off + sc_bytes, 64);
        out_off += sc_bytes;
        p3_write_pad(&mut w, &mut out_off, 64)?;

        if src_coarse4 {
            let pk_b = vs * (dm >> 1);
            let qs_b = vs * (dm >> 5);
            let rl_b = vs * 4;
            let pk_s = in_off; in_off = p3_align(in_off + pk_b, 64);
            let qs_s = in_off; in_off = p3_align(in_off + qs_b, 64);
            let rl_s = in_off; in_off = p3_align(in_off + rl_b, 64);
            if in_off > src.len() {
                return Err("ARKPWR03 coarse4 slice out of bounds".to_string());
            }
            if do_coarse4 {
                w.write_all(&src[pk_s..pk_s + pk_b]).map_err(|e| e.to_string())?; out_off += pk_b; p3_write_pad(&mut w, &mut out_off, 64)?;
                w.write_all(&src[qs_s..qs_s + qs_b]).map_err(|e| e.to_string())?; out_off += qs_b; p3_write_pad(&mut w, &mut out_off, 64)?;
                w.write_all(&src[rl_s..rl_s + rl_b]).map_err(|e| e.to_string())?; out_off += rl_b; p3_write_pad(&mut w, &mut out_off, 64)?;
            }
        } else if do_coarse4 {
            let emb_src_ref: &[u8] = if let Some((es, eb)) = emb_i8_slice_opt {
                &src[es..es + eb]
            } else {
                recon_emb_i8.as_deref().ok_or("Missing emb_i8 source for coarse4")?
            };
            let n_blk = dm >> 5;
            let mut pk = vec![0u8; vs * (dm >> 1)];
            let mut qs = vec![0u8; vs * n_blk];
            let mut rl2 = vec![0u8; vs * 4];
            for v in 0..vs {
                let row = &emb_src_ref[v * dm..(v + 1) * dm];
                let mut r2: u64 = 0;
                for b in 0..n_blk {
                    let mut mx: i32 = 0;
                    for k in 0..32 {
                        let a = (row[b * 32 + k] as i8 as i32).abs();
                        if a > mx { mx = a; }
                    }
                    let qg = ((mx + 6) / 7).max(1);
                    qs[v * n_blk + b] = qg as u8;
                    for k in 0..16 {
                        let x0 = row[b * 32 + k * 2] as i8 as i32;
                        let x1 = row[b * 32 + k * 2 + 1] as i8 as i32;
                        let c0 = (if x0 >= 0 { (x0 + qg / 2) / qg } else { -((-x0 + qg / 2) / qg) }).clamp(-8, 7);
                        let c1 = (if x1 >= 0 { (x1 + qg / 2) / qg } else { -((-x1 + qg / 2) / qg) }).clamp(-8, 7);
                        let r0 = x0 - c0 * qg;
                        let r1 = x1 - c1 * qg;
                        r2 += (r0 * r0 + r1 * r1) as u64;
                        pk[v * (dm >> 1) + b * 16 + k] = ((c0 & 0x0F) as u8) | (((c1 & 0x0F) as u8) << 4);
                    }
                }
                let rv = p3_isqrt_ceil_u64(r2) as i32;
                rl2[v * 4..v * 4 + 4].copy_from_slice(&rv.to_le_bytes());
            }
            w.write_all(&pk).map_err(|e| e.to_string())?; out_off += pk.len(); p3_write_pad(&mut w, &mut out_off, 64)?;
            w.write_all(&qs).map_err(|e| e.to_string())?; out_off += qs.len(); p3_write_pad(&mut w, &mut out_off, 64)?;
            w.write_all(&rl2).map_err(|e| e.to_string())?; out_off += rl2.len(); p3_write_pad(&mut w, &mut out_off, 64)?;
        }

        let g_bytes = (5 * dm + 6) * 4;
        w.write_all(&src[in_off..in_off + g_bytes]).map_err(|e| e.to_string())?;
        in_off = p3_align(in_off + g_bytes, 64);
        out_off += g_bytes;
        p3_write_pad(&mut w, &mut out_off, 64)?;

        for _li in 0..nl {
            let has_rosa = p3_read_i32_ok(src, in_off)? != 0;
            w.write_all(&src[in_off..in_off + 4]).map_err(|e| e.to_string())?;
            in_off = p3_align(in_off + 4, 64);
            out_off += 4;
            p3_write_pad(&mut w, &mut out_off, 64)?;

            let vc = 19 * dm + 8 * dm * lr + 64 + 4 * dm + dm * nexp + nexp + 3 * dm + 3
                + if has_rosa { 2 * dm * cr + dm + 1 } else { 0 };
            if src_is_v3 {
                let src_vb = if src_lora_mode == 0 {
                    vc * 4
                } else if src_lora_mode == 1 {
                    (vc - 4 * dm * lr) * 4
                } else {
                    let pre_b = 19 * dm * 4;
                    let qb = p3_align(dm * lr * 2, 4);
                    let lora_b = 4 * (qb + lr * 4) + 4 * (qb + dm * 4);
                    let post_w = 64 + 4 * dm + dm * nexp + nexp + 3 * dm + 3
                        + if has_rosa { 2 * dm * cr + dm + 1 } else { 0 };
                    pre_b + lora_b + post_w * 4
                };
                if in_off + src_vb > src.len() {
                    return Err("ARKPWR03 layer vec slab out of bounds".to_string());
                }
                w.write_all(&src[in_off..in_off + src_vb]).map_err(|e| e.to_string())?;
                out_off += src_vb;
                in_off = p3_align(in_off + src_vb, 64);
                p3_write_pad(&mut w, &mut out_off, 64)?;
            } else {
                if lora_mode == 1 {
                    let pre_b = 19 * dm * 4;
                    w.write_all(&src[in_off..in_off + pre_b]).map_err(|e| e.to_string())?;
                    out_off += pre_b;
                    let lp = in_off + pre_b;
                    let ln = 8 * dm * lr;
                    let mut lbuf = Vec::with_capacity(ln * 2);
                    for k in 0..ln {
                        let q16 = (p3_read_i32(src, lp + k * 4) >> 6) as i16;
                        lbuf.extend_from_slice(&q16.to_le_bytes());
                    }
                    w.write_all(&lbuf).map_err(|e| e.to_string())?;
                    out_off += lbuf.len();
                    let post_start = lp + ln * 4;
                    let post_b = vc * 4 - pre_b - ln * 4;
                    w.write_all(&src[post_start..post_start + post_b]).map_err(|e| e.to_string())?;
                    out_off += post_b;
                } else if lora_mode == 2 {
                    let pre_b = 19 * dm * 4;
                    w.write_all(&src[in_off..in_off + pre_b]).map_err(|e| e.to_string())?;
                    out_off += pre_b;
                    let mut lp = in_off + pre_b;
                    for _m in 0..4 {
                        for &(di, do_) in &[(dm, lr), (lr, dm)] {
                            let mut sc_col = vec![1i32; do_];
                            let mut col_max = vec![0i64; do_];
                            for j in 0..do_ {
                                let mut cm: i64 = 0;
                                for i in 0..di {
                                    let av = (p3_read_i32(src, lp + (i * do_ + j) * 4) as i64).abs();
                                    if av > cm { cm = av; }
                                }
                                col_max[j] = cm;
                                sc_col[j] = ((cm + 32766) / 32767).max(1) as i32;
                            }
                            let qb = p3_align(di * do_ * 2, 4);
                            let mut qbuf = vec![0u8; qb];
                            for i in 0..di {
                                for j in 0..do_ {
                                    let v = p3_read_i32(src, lp + (i * do_ + j) * 4) as i64;
                                    let sc = sc_col[j] as i64;
                                    let hb = sc / 2;
                                    let q = (if v >= 0 { (v + hb) / sc } else { -((-v + hb) / sc) }).clamp(-32767, 32767);
                                    let err = (v - q * sc).abs();
                                    if col_max[j] > 0 {
                                        let ppm = ((err as u128 * 1_000_000u128) / (col_max[j] as u128)) as u64;
                                        if ppm > lora_max_col_rel_ppm { lora_max_col_rel_ppm = ppm; }
                                    }
                                    let o = (i * do_ + j) * 2;
                                    qbuf[o..o + 2].copy_from_slice(&(q as i16).to_le_bytes());
                                }
                            }
                            w.write_all(&qbuf).map_err(|e| e.to_string())?;
                            out_off += qbuf.len();
                            let mut sc_bytes = Vec::with_capacity(do_ * 4);
                            for &sc in &sc_col { sc_bytes.extend_from_slice(&sc.to_le_bytes()); }
                            w.write_all(&sc_bytes).map_err(|e| e.to_string())?;
                            out_off += sc_bytes.len();
                            lp += di * do_ * 4;
                        }
                    }
                    let post_start = in_off + pre_b + 8 * dm * lr * 4;
                    let post_b = vc * 4 - pre_b - 8 * dm * lr * 4;
                    w.write_all(&src[post_start..post_start + post_b]).map_err(|e| e.to_string())?;
                    out_off += post_b;
                } else {
                    w.write_all(&src[in_off..in_off + vc * 4]).map_err(|e| e.to_string())?;
                    out_off += vc * 4;
                }
                in_off = p3_align(in_off + vc * 4, 64);
                p3_write_pad(&mut w, &mut out_off, 64)?;
            }

            for (mi, &(di, do_)) in [
                (dm, dm), (dm, dm), (dm, dm), (dm, dm),
                (dm, dsh), (dsh, dm), (dm, db), (db, dm),
            ].iter().enumerate() {
                let sw = src_w256 && mi == 5 && (dm & 255) == 0;
                let dw = do_wide256 && mi == 5;
                xfer_mat(&mut in_off, &mut w, &mut out_off, di, do_, sw, dw, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
            }
            for _e in 0..nexp {
                xfer_mat(&mut in_off, &mut w, &mut out_off, dm, dexp, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                let sw = src_w256 && (dm & 255) == 0;
                xfer_mat(&mut in_off, &mut w, &mut out_off, dexp, dm, sw, do_wide256, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
            }
        }
        for b in 0..nbr {
            if ((bmask[hi] >> b) & 1) == 0 {
                continue;
            }
            in_off = p3_align(in_off, 65536);
            p3_write_pad(&mut w, &mut out_off, 65536)?;
            let in_bs = in_off;
            let out_bs = out_off;
            for _li in 0..nl {
                w.write_all(&src[in_off..in_off + 20]).map_err(|e| e.to_string())?;
                in_off = p3_align(in_off + 20, 64);
                out_off += 20;
                p3_write_pad(&mut w, &mut out_off, 64)?;
                w.write_all(&src[in_off..in_off + db * 4]).map_err(|e| e.to_string())?;
                in_off = p3_align(in_off + db * 4, 64);
                out_off += db * 4;
                p3_write_pad(&mut w, &mut out_off, 64)?;
                xfer_mat(&mut in_off, &mut w, &mut out_off, db, dbr, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                let sw_br = src_w256_br && (db & 255) == 0;
                xfer_mat(&mut in_off, &mut w, &mut out_off, dbr, db, sw_br, do_wide256_br, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                for _ci in 0..4 {
                    xfer_mat(&mut in_off, &mut w, &mut out_off, db, 32, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                    xfer_mat(&mut in_off, &mut w, &mut out_off, 32, db, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                }
                xfer_mat(&mut in_off, &mut w, &mut out_off, db, 8, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
                xfer_mat(&mut in_off, &mut w, &mut out_off, 8, db, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
            }
            if in_off - in_bs < 65536 {
                in_off = p3_align(in_off, 65536);
            }
            if out_off - out_bs < 65536 {
                p3_write_pad(&mut w, &mut out_off, 65536)?;
            }
        }
    }
    in_off = p3_align(in_off, 65536);
    p3_write_pad(&mut w, &mut out_off, 65536)?;
    let n_anc = nl.min(4);
    for _s in 0..n_anc {
        xfer_mat(&mut in_off, &mut w, &mut out_off, dm, cr, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
        xfer_mat(&mut in_off, &mut w, &mut out_off, cr, dm, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
        xfer_mat(&mut in_off, &mut w, &mut out_off, dm, cr, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
        xfer_mat(&mut in_off, &mut w, &mut out_off, cr, dm, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
    }
    w.write_all(&src[in_off..in_off + 60]).map_err(|e| e.to_string())?;
    in_off = p3_align(in_off + 60, 64);
    out_off += 60;
    p3_write_pad(&mut w, &mut out_off, 64)?;
    w.write_all(&src[in_off..in_off + 2 * dm * 4]).map_err(|e| e.to_string())?;
    in_off = p3_align(in_off + 2 * dm * 4, 64);
    out_off += 2 * dm * 4;
    p3_write_pad(&mut w, &mut out_off, 64)?;
    xfer_mat(&mut in_off, &mut w, &mut out_off, dm, nm, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
    xfer_mat(&mut in_off, &mut w, &mut out_off, nst, nm, false, false, &mut alpha_max_abs_err, &mut alpha_max_tile_rel_ppm)?;
    w.write_all(&src[in_off..in_off + 16]).map_err(|e| e.to_string())?;
    out_off += 16;
    p3_write_pad(&mut w, &mut out_off, 64)?;

    if has_tok {
        let new_tok_off = out_off as u64;
        w.write_all(&src[tok_off..tok_off + tok_len]).map_err(|e| e.to_string())?;
        w.write_all(&new_tok_off.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(tok_len as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"ARKTOK02").map_err(|e| e.to_string())?;
        out_off += tok_len + 24;
    }
    w.flush().map_err(|e| e.to_string())?;
    let elapsed_ms = intfmt::ms3(t0.elapsed().as_micros() as u64);
    let lora_mode_s = match lora_mode { 1 => "i16s6", 2 => "i16sc", _ => "i32" };
    let magic_s = if want_arkpwr4 { "ARKPWR04" } else { "ARKPWR03" };
    let saved_bytes = (src.len() as i64) - (out_off as i64);
    if emit_stdout {
        if want_json {
            println!(
                "{{\"status\":\"ok\",\"subcommand\":\"pack-arkpwr3\",\"magic\":\"{}\",\"container_schema\":\"{}\",\"arkpwr_profile\":\"{}\",\"src_flags\":{},\"in_bytes\":{},\"out_bytes\":{},\"saved_bytes\":{},\"flags\":{},\"aosoa\":true,\"alpha_i16\":{},\"alpha_max_abs_err\":{},\"alpha_max_tile_rel_ppm\":{},\"lora_mode\":\"{}\",\"lora_i16s6\":{},\"lora_i16sc\":{},\"lora_max_sc_col\":{},\"lora_max_col_rel_ppm\":{},\"lm_coarse4\":{},\"wide256_out\":{},\"wide256_brick_out\":{},\"pack_4in13\":{},\"unpadded_sft\":{},\"emb_i4_g32\":{},\"emb_i4_max_abs_err\":{},\"emb_i4_mse_x1000\":{},\"arktok02_preserved\":{},\"elapsed_ms\":{}}}",
                magic_s, arkpwr_schema_name(flags), arkpwr_profile_name(flags), src_flags, src.len(), out_off, saved_bytes, flags, alpha_all_i16, alpha_max_abs_err, alpha_max_tile_rel_ppm,
                lora_mode_s, lora_mode == 1, lora_mode == 2, lora_max_sc_col, lora_max_col_rel_ppm,
                do_coarse4, do_wide256, do_wide256_br, do_pack13, do_unpadded, do_emb_i4, emb_i4_max_abs_err, emb_i4_mse_x1000, has_tok, elapsed_ms
            );
        } else {
            println!("Packed {} v3.26: {} B -> {} B (saved={} B, flags={}, alpha_i16={}, lora={}, coarse4={}, wide256={}, wide256_brick={}, pack_4in13={}, unpadded_sft={}, emb_i4_g32={}, arktok02={}, {} ms)",
                magic_s, src.len(), out_off, saved_bytes, flags, alpha_all_i16, lora_mode_s, do_coarse4, do_wide256, do_wide256_br, do_pack13, do_unpadded, do_emb_i4, has_tok, elapsed_ms);
        }
    }
    Ok(())
}

pub fn cmd_chat_mosaic(
    mosaic_path: Option<&Path>,
    make_synth_mini: Option<&Path>,
    tokenizer_path: Option<&Path>,
    unit_cartridge_path: Option<&Path>,
    spec_draft: bool,
    calc_shunt: bool,
    early_exit: bool,
    swork_i16: bool,
    enable_pad_cache: bool,
    ee_thresh_lp_q18: i32,
    ee_min_rosa_q18: i32,
    ee_hi_conf_opt: Option<i32>,
    ee_margin_opt: Option<i32>,
    mode_override: Option<i32>,
    sft_align_override: Option<bool>,
    n_threads: i32,
    one_shot_prompt: Option<&str>,
    max_tokens: usize,
    want_json: bool,
) -> Result<(), String> {
    if let Some(sp) = make_synth_mini {
        let cp = CString::new(sp.to_str().ok_or("Invalid path")?).map_err(|e| e.to_string())?;
        let rc = unsafe { arkond_mosaic_q18_write_synthetic_arkpwr02(cp.as_ptr(), 1, 20261228) };
        if rc != 0 {
            return Err(format!("write_synthetic_arkpwr02 failed: rc={}", rc));
        }
    }

    let target_path = mosaic_path
        .or(make_synth_mini)
        .ok_or_else(|| "Usage: arkond chat --mosaic <model.arkpwr2> [--tokenizer <tok.arktok2>] [--unit-cartridge <mem.arkunit>] [--spec-draft] [--early-exit] [--mmap] [--threads N] [--prompt \"...\"]".to_string())?;

    // Manage session inside our generational `SlotPool` (`No-OOM` P1 verification!)
    let mut pool: SlotPool<NativeMosaicSession> = SlotPool::with_fixed_capacity(4);
    let mut sess = NativeMosaicSession::open_arkpwr02_mmap(target_path, n_threads)?;
    if let Some(tp) = tokenizer_path {
        sess.attach_tokenizer_file(tp)?;
    }
    if let Some(up) = unit_cartridge_path {
        let _ = sess.attach_unit_cartridge(up)?;
    }
    sess.enable_spec_draft = spec_draft;
    sess.enable_calc_shunt = calc_shunt;
    sess.enable_early_exit = early_exit;
    sess.enable_pad_cache = enable_pad_cache;
    if swork_i16 {
        sess.set_swork_i16(true)?;
    }
    sess.ee_thresh_lp_q18 = ee_thresh_lp_q18;
    sess.ee_min_rosa_q18 = ee_min_rosa_q18;
    if let Some(hc) = ee_hi_conf_opt {
        sess.ee_hi_conf_q18 = hc;
    }
    if let Some(mg) = ee_margin_opt {
        sess.ee_margin_q18 = mg;
    }
    sess.mode_override = mode_override;
    sess.sft_align_override = sft_align_override;
    let boot_us = sess.cold_boot_us;
    let t_cap = unsafe { arkond_mosaic_q18_workspace_t_cap(sess.raw_handle) };
    let h = pool.insert(sess).map_err(|e| e.to_string())?;

    if let Some(prompt) = one_shot_prompt {
        let s = pool.get_mut(h).ok_or("SlotPool lookup failed")?;
        let (reply, mode, state_fnv, gen_us) = s.generate_reply(prompt, max_tokens)?;
        let disc_kib = s.last_discarded_kib;
        let spec_acc = s.last_spec_accepted;
        let spec_stp = s.last_spec_steps;
        let spec_skp = s.last_spec_throttled_skips;
        let ee_hits = s.last_ee_hits;
        let ee_tot = s.last_ee_total;
        let pad_toks = s.last_pad_cached_toks;
        let sw_i16 = s.enable_swork_i16;
        let act_t1 = s.active_threads_t1;
        let act_pf = s.active_threads_pf;
        let at_t1_4 = s.autotune_t1_4_us;
        let at_t1_mx = s.autotune_t1_max_us;
        let at_pf_4 = s.autotune_pf_4_us;
        let at_pf_mx = s.autotune_pf_max_us;
        let at_kib = s.autotune_probe_kib;
        let is_p3 = s.is_arkpwr03;
        let is_causal = s.is_causal_r2l_zero;
        let p3_fl = s.arkpwr_flags;
        let unpadded_sft = (p3_fl & ARKPWR03_FLAG_UNPADDED_SFT) != 0;
        let emb_i4_g32 = (p3_fl & ARKPWR03_FLAG_EMB_I4_G32) != 0;
        let calc_ev = s.last_calc_events;
        let has_tok = s.has_tokenizer();
        if want_json {
            println!(
                "{{\"status\":\"ok\",\"engine\":\"arkond_mosaic_q18_v3\",\"zero_python\":true,\"zero_float\":true,\"mmap\":true,\"arktok02_loaded\":{},\"is_arkpwr03\":{},\"causal_r2l_zero\":{},\"arkpwr_flags\":{},\"container_schema\":\"{}\",\"arkpwr_profile\":\"{}\",\"unpadded_sft\":{},\"emb_i4_g32\":{},\"swork_i16\":{},\"pad_cached_toks\":{},\"active_threads_t1\":{},\"active_threads_pf\":{},\"autotune_t1_4_us\":{},\"autotune_t1_max_us\":{},\"autotune_pf_4_us\":{},\"autotune_pf_max_us\":{},\"autotune_probe_kib\":{},\"cold_boot_ms\":{},\"t_chunk_cap\":{},\"routed_mode\":{},\"discarded_inactive_brick_kib\":{},\"spec_accepted\":{},\"spec_steps\":{},\"spec_throttled_skips\":{},\"early_exit_hits\":{},\"early_exit_total\":{},\"calc_events\":{},\"state_fnv64\":\"{}\",\"elapsed_ms\":{},\"reply\":\"{}\"}}",
                has_tok,
                is_p3,
                is_causal,
                p3_fl,
                arkpwr_schema_name(p3_fl),
                arkpwr_profile_name(p3_fl),
                unpadded_sft,
                emb_i4_g32,
                sw_i16,
                pad_toks,
                act_t1,
                act_pf,
                at_t1_4,
                at_t1_mx,
                at_pf_4,
                at_pf_mx,
                at_kib,
                intfmt::ms3(boot_us),
                t_cap,
                mode,
                disc_kib,
                spec_acc,
                spec_stp,
                spec_skp,
                ee_hits,
                ee_tot,
                calc_ev,
                state_fnv,
                intfmt::ms3(gen_us),
                json_escape(&reply)
            );
        } else {
            println!("{}", reply);
        }
        let _ = pool.detach(h);
        let _ = pool.finish_detached_recycle();
        return Ok(());
    }

    println!(
        "arkond v{} — Native Zero-Python Zero-Float Q14.18 Bilateral Mosaic 2x2 REPL (cold_boot={} ms, T_chunk={})\nCommands: /teach k=v | /mem k | /sleep | /savepoint | /rollback | /commit | /quit",
        env!("CARGO_PKG_VERSION"),
        intfmt::ms3(boot_us),
        t_cap
    );
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("arkon> ");
        let _ = stdout.flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let tr = line.trim();
        if tr.is_empty() {
            continue;
        }
        if tr == "/quit" || tr == "/exit" {
            break;
        }
        let s = pool.get_mut(h).ok_or("SlotPool lookup failed")?;
        let (reply, mode, state_fnv, gen_us) = s.generate_reply(tr, max_tokens)?;
        println!("[mode={} | {} ms | fnv={}] {}", mode, intfmt::ms3(gen_us), state_fnv, reply);
    }
    let _ = pool.detach(h);
    let _ = pool.finish_detached_recycle();
    Ok(())
}

// ============================================================================
// 6. Coupled Differential Gate: `arkond --self-test-all` (All 11 C11 Modules + Rust)
// ============================================================================

/// Canonical `0-MUL` Power-GEMM Cross-ISA Fixture (`SHA-256` identical across `ARM64 NEON == x86_64 AVX2 == Scalar` & `1,4,8` threads!)
fn verify_canonical_0mul_power_gemm() -> Result<(String, u64, u64), String> {
    let (d_in1, d_mid, d_out2, t_toks) = (512usize, 1024usize, 512usize, 4usize);
    let mut seed: u64 = 0x2026_1228_0000_0001;

    let n_u16_1 = (d_in1 * d_mid + 4) / 5;
    let n_u16_2 = (d_mid * d_out2 + 4) / 5;
    let mut u16_1 = vec![0u16; n_u16_1];
    let mut u16_2 = vec![0u16; n_u16_2];
    for w in &mut u16_1 {
        *w = (splitmix64(&mut seed) % 59049) as u16; // 9^5 = 59049
    }
    for w in &mut u16_2 {
        *w = (splitmix64(&mut seed) % 59049) as u16;
    }
    // Exact IEEE-754 binary32 bit pattern `0x3C800000` = `1/64` (`0.015625`, exact dyadic power, `0` floats in Rust!)
    let al1_bits = vec![0x3C80_0000u32; (d_in1 / 64) * d_mid];
    let al2_bits = vec![0x3C80_0000u32; (d_mid / 64) * d_out2];

    let mut hb_q18 = vec![0i32; t_toks * d_in1];
    for (idx, v) in hb_q18.iter_mut().enumerate() {
        *v = if idx % 3 == 0 { 0 } else { ((splitmix64(&mut seed) % 262_144) as i32) - 131_072 };
    }
    let mut neg_m8 = vec![0u64; t_toks * 8];
    for m in &mut neg_m8 {
        *m = splitmix64(&mut seed);
    }

    let mut y_ref = vec![0i32; t_toks * d_out2];
    let us_1t_scalar = unsafe {
        arkon_q18_bench_power_gemm_mt_us(
            u16_1.as_ptr(), al1_bits.as_ptr(), d_in1 as i32, d_mid as i32,
            u16_2.as_ptr(), al2_bits.as_ptr(), d_out2 as i32,
            hb_q18.as_ptr(), neg_m8.as_ptr(), t_toks as i32,
            1, 0, 1, 2, y_ref.as_mut_ptr(),
        )
    };
    let sha_ref = sha256_i32_le(&y_ref);

    let mut us_8t_skip = 0u64;
    for &(nt, zskip, fscal) in &[(1i32, 1i32, 0i32), (4, 0, 0), (4, 1, 0), (8, 1, 0)] {
        let mut y_cur = vec![0i32; t_toks * d_out2];
        let us = unsafe {
            arkon_q18_bench_power_gemm_mt_us(
                u16_1.as_ptr(), al1_bits.as_ptr(), d_in1 as i32, d_mid as i32,
                u16_2.as_ptr(), al2_bits.as_ptr(), d_out2 as i32,
                hb_q18.as_ptr(), neg_m8.as_ptr(), t_toks as i32,
                nt, zskip, fscal, 2, y_cur.as_mut_ptr(),
            )
        };
        if nt == 8 && zskip == 1 {
            us_8t_skip = us;
        }
        let sha_cur = sha256_i32_le(&y_cur);
        if sha_cur != sha_ref {
            return Err(format!(
                "0-MUL Power-GEMM parity mismatch at threads={} zeroskip={}: {} != {}",
                nt, zskip, sha_cur, sha_ref
            ));
        }
    }
    Ok((sha_ref, us_1t_scalar, us_8t_skip))
}

pub fn cmd_self_test_all(out_json: Option<&Path>) -> Result<(), String> {
    let t0 = Instant::now();

    // 1. Atomic Lock-Free Reader-Epoch `SlotPool` two-phase generational ABA & zero-alloc recycle check
    let sp: SlotPool<u64> = SlotPool::with_fixed_capacity(2);
    let h0 = sp.insert(0xCAFE_0001).map_err(|e| e.to_string())?;
    {
        // Hold an in-flight lock-free reader guard across Phase-1 `detach(&self)`:
        // new lookups MUST fail immediately while the active reader remains safe, and Phase-2 recycle MUST defer until drop!
        let rguard = sp.try_acquire_read(h0).ok_or("SlotPool try_acquire_read failed")?;
        if *rguard != 0xCAFE_0001 {
            return Err("SlotPool reader value mismatch".to_string());
        }
        if !sp.detach(h0) || sp.is_live(h0) || sp.try_acquire_read(h0).is_some() {
            return Err("SlotPool detach failed to invalidate stale handle".to_string());
        }
        if sp.finish_detached_recycle() != 0 {
            return Err("SlotPool recycled slot while active_readers > 0".to_string());
        }
    }
    let recycled = sp.finish_detached_recycle();
    let h0_new = sp.insert(0xCAFE_0002).map_err(|e| e.to_string())?;
    // Verify stale `h0` detach CANNOT affect newly inserted `h0_new` (single AtomicU64 packed ABA guard!)
    if recycled != 1 || sp.is_live(h0) || h0_new.generation <= h0.generation || sp.detach(h0) || !sp.is_live(h0_new) {
        return Err("SlotPool AtomicU64 ABA generation guard failed".to_string());
    }

    // 1b. Built-in Positive-Allowlist Disassembly Opcode Gate Self-Test (`0` external crates, `0` floats)
    verify_positive_allowlist_auditor_selftest()?;

    // 1.3. `ARKTOK02` Zero-Alloc Flat-Trie Tokenizer + `Utf8StreamDecoder` + Footer Auto-Discovery (`v3.2`)
    let _arktok_js = crate::arktok02::run_arktok02_selftest()?;

    // 1d. `ARKUNIT02` Crash-Safe A/B Double-Buffered Cartridge Persistence & Torn-Write Fallback (`v3.2`)
    let tmp_unit_p = std::env::temp_dir().join(format!("arkond_v32_unit_{}.arkunit", std::process::id()));
    let _ = fs::remove_file(&tmp_unit_p);
    let mut st_a = vec![0x11u8; 4096];
    let mut st_b = vec![0x22u8; 4096];
    st_a[0] = 0xAA;
    st_b[0] = 0xBB;
    let (g1, b1) = ArkUnit02Store::save(&tmp_unit_p, &st_a)?;
    let (g2, b2) = ArkUnit02Store::save(&tmp_unit_p, &st_b)?;
    if g1 != 1 || b1 != 0 || g2 != 2 || b2 != 1 {
        let _ = fs::remove_file(&tmp_unit_p);
        return Err(format!("ARKUNIT02 A/B alternation failed: g1={} b1={} g2={} b2={}", g1, b1, g2, b2));
    }
    let loaded_g2 = ArkUnit02Store::load(&tmp_unit_p)?.ok_or("ARKUNIT02 load gen2 returned None")?;
    if loaded_g2.1 != 2 || loaded_g2.0 != st_b {
        let _ = fs::remove_file(&tmp_unit_p);
        return Err("ARKUNIT02 gen2 payload/generation mismatch".to_string());
    }
    // Simulate a torn/corrupted write in Bank B payload -> MUST recover intact gen1 from Bank A!
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&tmp_unit_p).map_err(|e| e.to_string())?;
        let bank_b_pay = (ArkUnit02Store::bank_stride(st_b.len()) + ARKUNIT02_HEADER_SLOT) as u64;
        f.seek(SeekFrom::Start(bank_b_pay)).map_err(|e| e.to_string())?;
        f.write_all(&[0xFFu8]).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    let recovered_g1 = ArkUnit02Store::load(&tmp_unit_p)?.ok_or("ARKUNIT02 fallback load returned None")?;
    let _ = fs::remove_file(&tmp_unit_p);
    if recovered_g1.1 != 1 || recovered_g1.2 != 0 || recovered_g1.0 != st_a {
        return Err("ARKUNIT02 crash-safe fallback to Bank A failed".to_string());
    }

    // 2. `TokenChunk` 64B-aligned Direct-Threaded `MAX_CP_TAIL_CHAIN = 16` trampoline check (`21L + 4 Callosum + Route + Discard + Savepoint + Veto = 29 tokens -> 2 trampoline slices!`)
    let mut chunk = TokenChunk::new_boxed();
    if !chunk.is_64b_aligned() {
        return Err("TokenChunk 64B alignment invariant violated".to_string());
    }
    chunk.compile_mosaic_2x2_graph(3, 21, true).map_err(|e| e.to_string())?;
    let mut tctx = ExecTraceCtx::new();
    chunk.execute_trampoline(&mut tctx).map_err(|e| e.to_string())?;
    let chunk_trace_sha = bytes_to_hex(&tctx.trace_hasher.finalize());
    if tctx.executed_tokens != 29 || tctx.callosum_bridges_fired != 4 || tctx.trampoline_reentries != 2 {
        return Err(format!(
            "TokenChunk trampoline trace mismatch: toks={} bridges={} reentries={}",
            tctx.executed_tokens, tctx.callosum_bridges_fired, tctx.trampoline_reentries
        ));
    }

    // 3. `ARKQL` (`arkql_engine.rs`) live tomography & reversible patch SHA-256 roundtrip
    let _arkql_js = arkql_engine::run_internal_selftest().map_err(|e| e.to_string())?;

    // 4. Module 2 (`hal_openset_panel_q14_18.c` / `ARKTPN01` `M=1 == M=8 == Scalar` + `openset_accel` Bayesian Q18)
    let mut bctrl = openset_accel::BayesianSpecDepthControllerQ18::new_default(1_000, 140);
    if bctrl.select_depth(false).value_tok_per_s_q18 <= 0 {
        return Err("BayesianSpecDepthControllerQ18 failed sanity check".to_string());
    }
    let mut seed: u64 = 2026_1228;
    let (rows_p, k_p) = (64usize, 256usize);
    let kp_p = unsafe { arktpn_kpad(k_p) };
    let nblk_p = kp_p / 32;
    let ngrp_p = kp_p / 128;
    let npan_p = (rows_p + 15) / 16;
    let pstr_p = unsafe { arktpn_panel_stride(k_p) };
    let w_p: Vec<i8> = (0..rows_p * k_p).map(|_| ((splitmix64(&mut seed) % 3) as i8) - 1).collect();
    let sc_p: Vec<i32> = (0..ngrp_p * rows_p).map(|_| 16_384).collect();
    let mut pan_raw = vec![0u8; npan_p * pstr_p + 64];
    let pan_off = (64 - ((pan_raw.as_ptr() as usize) % 64)) % 64;
    let pan_ptr = unsafe { pan_raw.as_mut_ptr().add(pan_off) };
    unsafe {
        arktpn_repack_from_i8(w_p.as_ptr(), sc_p.as_ptr(), rows_p, k_p, pan_ptr);
    }
    let x_p: Vec<i64> = (0..8 * k_p).map(|i| if i % 4 == 0 { 32_768 } else { 0 }).collect();
    let mut act_b = vec![ArktpnActBlock32C::default(); 8 * nblk_p];
    for t in 0..8 {
        unsafe {
            arktpn_quantize_act_q16(x_p[t * k_p..].as_ptr(), k_p, act_b[t * nblk_p..].as_mut_ptr());
        }
    }
    let mut out_p_ref = vec![0i64; 8 * rows_p];
    let mut out_p_fast = vec![0i64; 8 * rows_p];
    unsafe {
        arktpn_reference_scalar_q16(w_p.as_ptr(), sc_p.as_ptr(), rows_p, k_p, act_b.as_ptr(), 8, out_p_ref.as_mut_ptr());
        let _ = arktpn_gemm_q16(pan_ptr as *const u8, rows_p, k_p, act_b.as_ptr(), 8, 1, out_p_fast.as_mut_ptr());
    }
    if out_p_ref != out_p_fast {
        return Err("ARKTPN01 panel vs scalar mismatch".to_string());
    }
    let arktpn_sha = {
        let mut h = Sha256Hasher::new();
        for &v in &out_p_fast { h.update(&v.to_le_bytes()); }
        bytes_to_hex(&h.finalize())
    };

    // 5. Module 3 (`hal_unhobblex_dag_q14_18.c`: 4-thread non-commutative DAG == serial ref)
    let mut slots_ser = vec![65_536i32; 32];
    let mut slots_par = slots_ser.clone();
    let mut dag_tasks = Vec::with_capacity(24);
    for ti in 0..24i32 {
        dag_tasks.push(ArkuhxSlotTaskC {
            slots: [(ti * 3) & 31, (ti * 5 + 1) & 31, -1, -1],
            n_slots: 2,
            decay_q18: 229_376,
            delta_q18: (ti - 12) * 2048,
            work_iters: 2,
        });
    }
    unsafe {
        arkuhx_dag_serial_ref_q18(slots_ser.as_mut_ptr(), 32, dag_tasks.as_ptr(), dag_tasks.len());
        let rc_u = arkuhx_dag_exec_q18(slots_par.as_mut_ptr(), 32, dag_tasks.as_ptr(), dag_tasks.len(), 4, 2);
        if rc_u < 0 || slots_ser != slots_par {
            return Err("UnhobbleX 4-thread DAG vs serial mismatch".to_string());
        }
    }
    let uhx_sha = sha256_i32_le(&slots_par);

    // 6. Module 4 (`hal_hnet_dc_q14_18.c`: UTF-8 continuation guard + low-rank Q14.18 router)
    let h_prev = vec![131_072i32; 16];
    let h_cur = vec![-131_072i32; 16];
    let u_zk = vec![0i32; 16 * 4];
    let v_zk = vec![0i32; 4 * 16];
    let mut p_out = 0i32;
    let mut h_nxt = vec![0i32; 16];
    let b_ascii = unsafe {
        arkhnet_routing_lowrank_step_q18(
            h_prev.as_ptr(), h_cur.as_ptr(), u_zk.as_ptr(), v_zk.as_ptr(), u_zk.as_ptr(), v_zk.as_ptr(),
            16, 4, 1, b'A', 1, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            &mut p_out, h_nxt.as_mut_ptr(),
        )
    };
    let b_utf8_cont = unsafe {
        arkhnet_routing_lowrank_step_q18(
            h_prev.as_ptr(), h_cur.as_ptr(), u_zk.as_ptr(), v_zk.as_ptr(), u_zk.as_ptr(), v_zk.as_ptr(),
            16, 4, 1, 0x80, 1, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            &mut p_out, h_nxt.as_mut_ptr(),
        )
    };
    if b_ascii != 1 || b_utf8_cont != 0 {
        return Err(format!("H-Net UTF-8 boundary guard failed: ascii={} cont={}", b_ascii, b_utf8_cont));
    }

    // 7. Module 5 (`hal_ternary_wval_sparse_q14_18.c`: 0-MUL dual bitmask + ReLU^2 zero-skip)
    let pos_r = [0x5555_5555_5555_5555u64; 16];
    let neg_r = [0xAAAA_AAAA_AAAA_AAAAu64; 16];
    let act_m = [0x0000_0000_FFFF_FFFFu64; 1];
    let x_t = vec![4096i32; 64];
    let mut out_ter = vec![0i32; 16];
    let rc_ter = unsafe {
        arkwval_bitmask_zeroskip_q18(pos_r.as_ptr(), neg_r.as_ptr(), act_m.as_ptr(), x_t.as_ptr(), 64, 16, out_ter.as_mut_ptr())
    };
    if rc_ter != 0 || out_ter.iter().any(|&v| v != 0) {
        return Err("hal_ternary_wval_sparse_q14_18 alternating +-4096 check failed".to_string());
    }

    // 8. Module 6 (`hal_int34_sym_bitplane_q14_18.c`: `4plane == nibble` 0-bit parity)
    let (din4, dout4) = (64usize, 16usize);
    let rb4 = dout4 / 8;
    let sg4: Vec<u8> = (0..din4 * rb4).map(|_| splitmix64(&mut seed) as u8).collect();
    let m04: Vec<u8> = (0..din4 * rb4).map(|_| splitmix64(&mut seed) as u8).collect();
    let m14: Vec<u8> = (0..din4 * rb4).map(|_| splitmix64(&mut seed) as u8).collect();
    let m24: Vec<u8> = (0..din4 * rb4).map(|_| splitmix64(&mut seed) as u8).collect();
    let mut nib4 = vec![0u8; din4 * (dout4 / 2)];
    let sc16 = vec![(256u16 << 6) | 24u16; dout4];
    let x4: Vec<i32> = (0..din4).map(|i| if i % 2 == 0 { 0 } else { ((splitmix64(&mut seed) % 65536) as i32) - 32768 }).collect();
    let mut acc4 = vec![0i32; dout4];
    let mut out_4p = vec![0i32; dout4];
    let mut out_nb = vec![0i32; dout4];
    unsafe {
        arkint_pack_4plane_to_nibble(sg4.as_ptr(), m04.as_ptr(), m14.as_ptr(), m24.as_ptr(), nib4.as_mut_ptr(), din4 as i32, dout4 as i32);
        arkint_int4_4plane_colmajor_u16_q24(x4.as_ptr(), sg4.as_ptr(), m04.as_ptr(), m14.as_ptr(), m24.as_ptr(), sc16.as_ptr(), acc4.as_mut_ptr(), out_4p.as_mut_ptr(), din4 as i32, dout4 as i32);
        arkint_int4_nibble_colmajor_u16_q24(x4.as_ptr(), nib4.as_ptr(), sc16.as_ptr(), acc4.as_mut_ptr(), out_nb.as_mut_ptr(), din4 as i32, dout4 as i32);
    }
    if out_4p != out_nb {
        return Err("hal_int34_sym_bitplane 4plane vs nibble mismatch".to_string());
    }
    let int4_sha = sha256_i32_le(&out_4p);

    // 9. Module 7 (`hal_jacobi_unit_v12.c`: 64x64 Q14.18 Jacobi-SVD unitarity `<= 2 LSB`)
    let mut s64 = vec![0i32; 64 * 64];
    for i in 0..64 {
        s64[i * 64 + i] = ((64 - i) as i32) * 4096;
        if i + 1 < 64 {
            s64[i * 64 + i + 1] = 2048;
        }
    }
    let mut u64_m = vec![0i32; 64 * 64];
    let mut sig64 = vec![0i32; 64];
    let mut v64_m = vec![0i32; 64 * 64];
    let mut sr64 = vec![0i32; 64 * 64];
    let mut fnv_sw = [0u64; 32];
    let (mut sw_j, mut rot_j, mut ul_j) = (0i32, 0i32, 0i32);
    unsafe {
        hal_jacobi_svd_q18_v12(
            s64.as_ptr(), 14, 16, 16,
            u64_m.as_mut_ptr(), sig64.as_mut_ptr(), v64_m.as_mut_ptr(), sr64.as_mut_ptr(),
            fnv_sw.as_mut_ptr(), &mut sw_j, &mut rot_j, &mut ul_j,
        );
    }
    let jacobi_sha = sha256_i32_le(&sr64);

    // 10. Modules 8 & 9 (`hal_diloco_moe_merge_q18.c` & `hal_net2arkon_growth_q18.c`)
    let w_b = [65_536i32, -65_536, 131_072, -131_072];
    let w_wk = [70_000i32, -60_000, 140_000, -120_000, 68_000, -62_000, 135_000, -125_000];
    let al_wk = [131_072i32, 131_072];
    let mut w_m_out = [0i32; 4];
    let mut conf_d = 0i32;
    let diloco_fnv = unsafe {
        hal_diloco_outer_nesterov_kw_q18(
            w_b.as_ptr(), w_wk.as_ptr(), al_wk.as_ptr(), 2,
            std::ptr::null_mut(), w_m_out.as_mut_ptr(), 4, 0, 262_144, 1, &mut conf_d,
        )
    };
    let diloco_sha = sha256_i32_le(&w_m_out);

    let win_g = [16_384i32, -24_576, 32_768, -8_192];
    let wout_g = [12_345i32, -23_456, 34_567, -45_678];
    let mut win_g2 = [0i32; 8];
    let mut wout_g2 = [0i32; 8];
    unsafe {
        hal_net2arkon_widen_ffn_2x_q18(2, 2, win_g.as_ptr(), wout_g.as_ptr(), 20261228, 3, win_g2.as_mut_ptr(), wout_g2.as_mut_ptr());
    }
    if wout_g2[0] + wout_g2[2] != wout_g[0] || wout_g2[1] + wout_g2[3] != wout_g[1] {
        return Err("Net2Arkon antithetic exact sum conservation violated".to_string());
    }

    // 11. Module 11 (`arkond_mosaic_q18.c`: `0-MUL` Power-GEMM `1,4,8` threads == Scalar + `ArkSharedCachePool64K` + `ARKPWR02 mmap` + `TokenChunk == prefill_tokens` 0-bit parity!)
    let (power_gemm_sha, us_1t, us_8t) = verify_canonical_0mul_power_gemm()?;

    let (mut cache64k_disc_kib, mut cache64k_api_kind) = (0i32, 0i32);
    let rc_cache64k = unsafe { arkon_q18_shared_cache64k_self_test(&mut cache64k_disc_kib, &mut cache64k_api_kind) };
    if rc_cache64k != 0 || cache64k_disc_kib != 256 || cache64k_api_kind <= 0 {
        return Err(format!(
            "ArkSharedCachePool64K self-test failed: rc={} disc_kib={} api={}",
            rc_cache64k, cache64k_disc_kib, cache64k_api_kind
        ));
    }

    let tmp_dir = std::env::temp_dir();
    let tmp_p = tmp_dir.join(format!("arkond_v3_selftest_{}.arkpwr2", std::process::id()));
    let c_tmp = CString::new(tmp_p.to_str().ok_or("Bad temp path")?).map_err(|e| e.to_string())?;
    let (mut fnv_simd, mut fnv_scal, mut fnv_logits, mut u_sleep_fnv) = (0u64, 0u64, 0u64, 0u64);
    let mut disc_kib = 0i32;
    let rc_mos = unsafe {
        arkond_mosaic_q18_self_test(
            c_tmp.as_ptr(),
            &mut fnv_simd,
            &mut fnv_scal,
            &mut fnv_logits,
            &mut disc_kib,
            &mut u_sleep_fnv,
        )
    };
    if rc_mos != 0 || fnv_simd != fnv_scal {
        let _ = fs::remove_file(&tmp_p);
        return Err(format!("arkond_mosaic_q18_self_test failed: rc={} simd={:016x} scalar={:016x}", rc_mos, fnv_simd, fnv_scal));
    }

    // Prove Direct-Threaded `TokenChunk` (with live `OP_ARKQL_TOMOGRAPHY_PROBE`!) matches C11 `arkond_mosaic_q18_prefill_tokens` to 0 differing bits!
    let mut err_tc = 0i32;
    let h_tc = unsafe { arkond_mosaic_q18_open_arkpwr02_mmap(c_tmp.as_ptr(), 4, &mut err_tc) };
    if h_tc.is_null() {
        let _ = fs::remove_file(&tmp_p);
        return Err(format!("TokenChunk open_arkpwr02_mmap failed: err={}", err_tc));
    }
    let mut live_chunk = TokenChunk::new_boxed();
    live_chunk
        .compile_mosaic_2x2_graph_for_handle(h_tc, 3, 2, true, true)
        .map_err(|e| e.to_string())?;
    let toks_6 = [17i32, 42, 108, 255, 17, 42];
    let tr_6 = [262_144i32; 6];
    let rp_6 = [0i32, 0, 0, 0, 108, 255];
    let rv_6 = [0i32, 0, 0, 0, 196_608, 262_144];
    let mut lp_tc = vec![0i32; 512];
    let tc_exec = live_chunk.execute_live_mosaic_prefill(
        h_tc,
        &toks_6,
        &tr_6,
        &rp_6,
        &rv_6,
        65_536,
        65_536,
        65_536,
        true,
        false,
        Some(&mut lp_tc),
    )?;
    let fnv_tc_state = unsafe {
        arkond_mosaic_q18_state_fnv64(h_tc, 0) ^ arkond_mosaic_q18_state_fnv64(h_tc, 1)
    };
    unsafe {
        arkond_mosaic_q18_destroy(h_tc);
    }
    // Test `NativeMosaicSession` `pending_token` multi-turn causal tracking + `/teach` -> `/sleep` `.arkunit` persistence!
    let tmp_u2 = tmp_dir.join(format!("arkond_v32_sess_{}.arkunit", std::process::id()));
    let _ = fs::remove_file(&tmp_u2);
    {
        let mut sess = NativeMosaicSession::open_arkpwr02_mmap(&tmp_p, 2)?;
        let _ = sess.attach_unit_cartridge(&tmp_u2)?;
        let (_r1, _m1, _f1, _u1) = sess.generate_reply("turn1", 4)?;
        if sess.pending_token_id().is_none() {
            let _ = fs::remove_file(&tmp_u2);
            let _ = fs::remove_file(&tmp_p);
            return Err("NativeMosaicSession pending_token not recorded after turn1".to_string());
        }
        let (_r2, _m2, _f2, _u2) = sess.generate_reply("/teach v32=ok", 1)?;
        let (_r3, _m3, _f3, _u3) = sess.generate_reply("/sleep", 1)?;
        if !tmp_u2.is_file() {
            let _ = fs::remove_file(&tmp_p);
            return Err("NativeMosaicSession /sleep did not persist .arkunit cartridge".to_string());
        }
        let mut sess2 = NativeMosaicSession::open_arkpwr02_mmap(&tmp_p, 2)?;
        let loaded_gen = sess2.attach_unit_cartridge(&tmp_u2)?;
        if loaded_gen != Some(1) {
            let _ = fs::remove_file(&tmp_u2);
            let _ = fs::remove_file(&tmp_p);
            return Err(format!("ARKUNIT02 reload expected gen=1, got {:?}", loaded_gen));
        }
        // `arkond v3.22`: Verify `192`-token `SFT pad_id=10` prefix state cache `0`-bit parity (`uncached == miss == hit`) across `i32` & `i16`!
        let mut sess_pc = NativeMosaicSession::open_arkpwr02_mmap(&tmp_p, 2)?;
        sess_pc.mode_override = Some(2);
        sess_pc.sft_align_override = Some(true);
        for &sw_flag in &[false, true] {
            sess_pc.set_swork_i16(sw_flag)?;
            sess_pc.reset_session();
            sess_pc.enable_pad_cache = false;
            let (rep_nc, _, fnv_nc, _) = sess_pc.generate_reply("pad192_q", 4)?;
            sess_pc.reset_session();
            sess_pc.enable_pad_cache = true;
            let (rep_ms, _, fnv_ms, _) = sess_pc.generate_reply("pad192_q", 4)?;
            let cached_ms = sess_pc.last_pad_cached_toks;
            sess_pc.reset_session();
            let (rep_ht, _, fnv_ht, _) = sess_pc.generate_reply("pad192_q", 4)?;
            let cached_ht = sess_pc.last_pad_cached_toks;
            if fnv_nc != fnv_ms || fnv_nc != fnv_ht || rep_nc != rep_ms || rep_nc != rep_ht || cached_ms != 0 || cached_ht != 192 {
                let _ = fs::remove_file(&tmp_u2);
                let _ = fs::remove_file(&tmp_p);
                return Err(format!(
                    "pad192 prefix cache parity failed (sw={}): nc={} ms={}({}) ht={}({})",
                    sw_flag, fnv_nc, fnv_ms, cached_ms, fnv_ht, cached_ht
                ));
            }
        }
    }
    let _ = fs::remove_file(&tmp_u2);
    let _ = fs::remove_file(&tmp_p);

    // Compute FNV-1a64 of `lp_tc` (`512 * 4` bytes) and assert 0-bit parity with `fnv_simd` & `fnv_logits`!
    let mut fnv_tc_logits: u64 = 14_695_981_039_346_656_037;
    for &v in &lp_tc {
        for &b in &v.to_le_bytes() {
            fnv_tc_logits ^= b as u64;
            fnv_tc_logits = fnv_tc_logits.wrapping_mul(1_099_511_628_211);
        }
    }
    if fnv_tc_state != fnv_simd || fnv_tc_logits != fnv_logits || tc_exec.arkql_probes_run != 1 {
        return Err(format!(
            "TokenChunk live execution vs prefill_tokens mismatch: state={:016x}/{:016x} logits={:016x}/{:016x} probes={}",
            fnv_tc_state, fnv_simd, fnv_tc_logits, fnv_logits, tc_exec.arkql_probes_run
        ));
    }
    let arkql_probe_sha = bytes_to_hex(&tc_exec.last_arkql_probe_sha256);

    let simd_backend = unsafe {
        let ptr = arkon_q18_simd_backend_name();
        if ptr.is_null() {
            "unknown"
        } else {
            std::ffi::CStr::from_ptr(ptr).to_str().unwrap_or("unknown")
        }
    };

    let calc_ok = self_test_multistep_calc_chains();
    if !calc_ok {
        return Err("multistep_calc_shunt_ok self-test failed".to_string());
    }
    // `arkond v3.24` (`P1`): Differential self-test for `O(1)` incremental `CausalRosa256State` vs `build_causal_rosa_q18`
    // across `2,120` tokens (crossing `MAX_ROSA_CTX = 2048`, mixed `<256` & `>=256` repeated 2..10-grams + speculative `probe_draft` undo!).
    {
        let mut inc = CausalRosa256State::new();
        let mut ref_ctx: Vec<i32> = Vec::with_capacity(2100);
        let mut rng_s: u64 = 0x2026_1229_3240_A55A;
        let mut all_toks = Vec::with_capacity(2120);
        let motif_hi = [512, 777, 1024, 2048, 4096, 8191, 333];
        let motif_lo = [17, 42, 99, 128, 255];
        for i in 0..2120usize {
            rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let r = z ^ (z >> 31);
            let tk = if i % 29 < 7 {
                motif_hi[i % 29]
            } else if i % 19 < 5 {
                motif_lo[i % 19]
            } else if (r & 3) == 0 {
                (r % 256) as i32
            } else {
                256 + ((r % 2000) as i32)
            };
            all_toks.push(tk);
        }
        // 1. Initial slice prefill (`64` tokens)
        let (rp0, rv0) = inc.push_slice(&all_toks[..64]);
        ref_ctx.extend_from_slice(&all_toks[..64]);
        let (rrp0, rrv0) = build_causal_rosa_q18(&ref_ctx);
        if rp0 != rrp0 || rv0 != rrv0 {
            return Err("CausalRosa256State initial push_slice mismatch vs build_causal_rosa_q18".to_string());
        }
        // 2. Step through `64..2120` mixing `push_one`, `probe_draft` + partial `commit_accepted`, and `MAX_ROSA_CTX` sliding window!
        let mut pos = 64usize;
        while pos < all_toks.len() {
            if pos + 6 <= all_toks.len() && (pos % 17 == 0) {
                let draft = &all_toks[pos..pos + 6];
                let mut prp = [0i32; 6];
                let mut prv = [0i32; 6];
                inc.probe_draft(draft, &mut prp, &mut prv);
                let mut tmp_ref = ref_ctx.clone();
                tmp_ref.extend_from_slice(draft);
                let (trp, trv) = build_causal_rosa_q18(&tmp_ref);
                let off = trp.len() - 6;
                if prp[..] != trp[off..] || prv[..] != trv[off..] {
                    return Err(format!("CausalRosa256State probe_draft mismatch at pos={}", pos));
                }
                let acc = 1 + (pos % 4); // accept 1..4 tokens, reject suffix -> tests undo exactness!
                inc.commit_accepted(&draft[..acc]);
                ref_ctx.extend_from_slice(&draft[..acc]);
                if ref_ctx.len() > CausalRosa256State::MAX_ROSA_CTX {
                    let dn = ref_ctx.len() - CausalRosa256State::MAX_ROSA_CTX;
                    ref_ctx.drain(..dn);
                }
                pos += acc;
            } else {
                let tk = all_toks[pos];
                let (gp, gv) = inc.push_one(tk);
                ref_ctx.push(tk);
                if ref_ctx.len() > CausalRosa256State::MAX_ROSA_CTX {
                    let dn = ref_ctx.len() - CausalRosa256State::MAX_ROSA_CTX;
                    ref_ctx.drain(..dn);
                }
                if pos >= 2040 || pos % 31 == 0 {
                    let (rrp, rrv) = build_causal_rosa_q18(&ref_ctx);
                    if Some(gp) != rrp.last().copied() || Some(gv) != rrv.last().copied() {
                        return Err(format!("CausalRosa256State push_one mismatch at pos={}", pos));
                    }
                }
                pos += 1;
            }
        }
    }

    // `arkond v3.25` (`P2`): End-to-end `256`-dim synthetic `ARKPWR02 -> ARKPWR03 (flags=107) -> ARKPWR03/04 (flags=491: WIDE256_OUT | WIDE256_BRICK_OUT | PACK_4IN13)`
    // byte-exact roundtrip (`SHA-256(flags=107) == SHA-256(repack_to_107(flags=491))`) AND `Mode 1 / 1E / 3` `0`-bit `state_fnv64` parity!
    {
        let pid = std::process::id();
        let p2_256 = tmp_dir.join(format!("arkond_v325_256_{}.arkpwr2", pid));
        let p3_107 = tmp_dir.join(format!("arkond_v325_107_{}.arkpwr3", pid));
        let p3_491 = tmp_dir.join(format!("arkond_v325_491_{}.arkpwr3", pid));
        let p3_rt  = tmp_dir.join(format!("arkond_v325_rt_{}.arkpwr3", pid));
        let cleanup_p2 = || {
            let _ = fs::remove_file(&p2_256);
            let _ = fs::remove_file(&p3_107);
            let _ = fs::remove_file(&p3_491);
            let _ = fs::remove_file(&p3_rt);
        };
        let c_p2 = CString::new(p2_256.to_str().ok_or("Bad p2_256 path")?).map_err(|e| e.to_string())?;
        let rc_w = unsafe { arkond_mosaic_q18_write_synthetic_arkpwr02(c_p2.as_ptr(), 2, 20261229) };
        if rc_w != 0 {
            cleanup_p2();
            return Err(format!("write_synthetic_arkpwr02(mini=2) failed: rc={}", rc_w));
        }
        if let Err(e) = cmd_pack_arkpwr3_impl(&p2_256, &p3_107, Some(false), true, false, false, None, None, false, true, false)
            .and_then(|_| cmd_pack_arkpwr3_impl(&p3_107, &p3_491, None, true, true, true, None, None, true, true, false))
            .and_then(|_| cmd_pack_arkpwr3_impl(&p3_491, &p3_rt, None, true, false, false, None, None, false, true, false))
        {
            cleanup_p2();
            return Err(format!("Stage P2 pack/repack roundtrip failed: {}", e));
        }
        let b_107 = fs::read(&p3_107).map_err(|e| { cleanup_p2(); e.to_string() })?;
        let b_491 = fs::read(&p3_491).map_err(|e| { cleanup_p2(); e.to_string() })?;
        let b_rt  = fs::read(&p3_rt).map_err(|e| { cleanup_p2(); e.to_string() })?;
        if b_107 != b_rt || b_491.len() >= b_107.len() || &b_491[0..8] != b"ARKPWR04" {
            let l107 = b_107.len();
            let l491 = b_491.len();
            let lrt = b_rt.len();
            cleanup_p2();
            return Err(format!("Stage P2 byte-exact roundtrip failed: l107={} l491={} lrt={}", l107, l491, lrt));
        }
        let mut s_107 = NativeMosaicSession::open_arkpwr02_mmap(&p3_107, 4).map_err(|e| { cleanup_p2(); e })?;
        let mut s_491 = NativeMosaicSession::open_arkpwr02_mmap(&p3_491, 4).map_err(|e| { cleanup_p2(); e })?;
        if (s_491.arkpwr_flags & (ARKPWR03_FLAG_WIDE256_OUT | ARKPWR03_FLAG_WIDE256_BRICK_OUT | ARKPWR03_FLAG_PACK_4IN13))
            != (ARKPWR03_FLAG_WIDE256_OUT | ARKPWR03_FLAG_WIDE256_BRICK_OUT | ARKPWR03_FLAG_PACK_4IN13)
        {
            let fl = s_491.arkpwr_flags;
            cleanup_p2();
            return Err(format!("Stage P2 expected flags 64|128|256, got {}", fl));
        }
        for &(m_ov, ee_on) in &[(1i32, false), (1i32, true), (3i32, false)] {
            s_107.reset_session();
            s_491.reset_session();
            s_107.mode_override = Some(m_ov);
            s_491.mode_override = Some(m_ov);
            s_107.enable_early_exit = ee_on;
            s_491.enable_early_exit = ee_on;
            let (r_a, _, f_a, _) = s_107.generate_reply("Arkon Stage P2 4-in-13 + wide256_brick test", 5).map_err(|e| { cleanup_p2(); e })?;
            let (r_b, _, f_b, _) = s_491.generate_reply("Arkon Stage P2 4-in-13 + wide256_brick test", 5).map_err(|e| { cleanup_p2(); e })?;
            if r_a != r_b || f_a != f_b {
                drop(s_107);
                drop(s_491);
                cleanup_p2();
                return Err(format!("Stage P2 0-bit parity mismatch (mode={} ee={}): {}/{} vs {}/{}", m_ov, ee_on, f_a, r_a, f_b, r_b));
            }
        }
        drop(s_107);
        drop(s_491);
        cleanup_p2();
    }

    // `arkond v3.26` (`P3`): End-to-end `256`-dim `emb_i4_g32 + unpadded_sft` (`flags=2027 <-> flags=1771`) byte-exact roundtrip
    // AND `4T SIMD == 1T Scalar` `0`-bit parity across `Mode 1 / 1E / 3` + speculative `verify_draft_k`!
    {
        let pid = std::process::id();
        let p2_256 = tmp_dir.join(format!("arkond_v326_256_{}.arkpwr2", pid));
        let p3_2027 = tmp_dir.join(format!("arkond_v326_2027_{}.arkpwr3", pid));
        let p3_1771 = tmp_dir.join(format!("arkond_v326_1771_{}.arkpwr3", pid));
        let p3_rt2027 = tmp_dir.join(format!("arkond_v326_rt2027_{}.arkpwr3", pid));
        let cleanup_p3 = || {
            let _ = fs::remove_file(&p2_256);
            let _ = fs::remove_file(&p3_2027);
            let _ = fs::remove_file(&p3_1771);
            let _ = fs::remove_file(&p3_rt2027);
        };
        let c_p2 = CString::new(p2_256.to_str().ok_or("Bad p3 p2_256 path")?).map_err(|e| e.to_string())?;
        let rc_w = unsafe { arkond_mosaic_q18_write_synthetic_arkpwr02(c_p2.as_ptr(), 2, 20261231) };
        if rc_w != 0 {
            cleanup_p3();
            return Err(format!("Stage P3 write_synthetic_arkpwr02(mini=2) failed: rc={}", rc_w));
        }
        if let Err(e) = cmd_pack_arkpwr3_impl(&p2_256, &p3_2027, Some(false), true, true, true, Some(true), Some(true), false, true, false)
            .and_then(|_| cmd_pack_arkpwr3_impl(&p3_2027, &p3_1771, None, true, true, false, None, None, false, true, false))
            .and_then(|_| cmd_pack_arkpwr3_impl(&p3_1771, &p3_rt2027, None, true, true, true, None, None, false, true, false))
        {
            cleanup_p3();
            return Err(format!("Stage P3 pack/repack roundtrip failed: {}", e));
        }
        let b_2027 = fs::read(&p3_2027).map_err(|e| { cleanup_p3(); e.to_string() })?;
        let b_1771 = fs::read(&p3_1771).map_err(|e| { cleanup_p3(); e.to_string() })?;
        let b_rt   = fs::read(&p3_rt2027).map_err(|e| { cleanup_p3(); e.to_string() })?;
        if b_2027 != b_rt || b_2027.len() >= b_1771.len() {
            let l_a = b_2027.len();
            let l_b = b_1771.len();
            let l_c = b_rt.len();
            cleanup_p3();
            return Err(format!("Stage P3 byte-exact roundtrip failed: l2027={} l1771={} lrt={}", l_a, l_b, l_c));
        }
        let mut s_simd = NativeMosaicSession::open_arkpwr02_mmap(&p3_2027, 4).map_err(|e| { cleanup_p3(); e })?;
        let mut s_scal = NativeMosaicSession::open_arkpwr02_mmap(&p3_1771, 1).map_err(|e| { cleanup_p3(); e })?;
        unsafe { arkond_mosaic_q18_set_force_scalar(s_scal.raw_handle, 1); }
        let req_fl = ARKPWR03_FLAG_UNPADDED_SFT | ARKPWR03_FLAG_EMB_I4_G32 | ARKPWR03_FLAG_PACK_4IN13;
        if (s_simd.arkpwr_flags & req_fl) != req_fl {
            let fl = s_simd.arkpwr_flags;
            drop(s_simd);
            drop(s_scal);
            cleanup_p3();
            return Err(format!("Stage P3 expected flags UNPADDED_SFT|EMB_I4_G32|PACK_4IN13, got {}", fl));
        }
        for &(m_ov, ee_on, sp_on) in &[(1i32, false, false), (1i32, true, true), (3i32, false, true)] {
            s_simd.reset_session();
            s_scal.reset_session();
            s_simd.mode_override = Some(m_ov);
            s_scal.mode_override = Some(m_ov);
            s_simd.enable_early_exit = ee_on;
            s_scal.enable_early_exit = ee_on;
            s_simd.enable_spec_draft = sp_on;
            s_scal.enable_spec_draft = sp_on;
            s_simd.sft_align_override = Some(true);
            s_scal.sft_align_override = Some(true);
            let (r_a, _, f_a, _) = s_simd.generate_reply("Arkon Stage P3 emb_i4_g32 unpadded SFT Arkon Stage P3", 6).map_err(|e| { cleanup_p3(); e })?;
            let (r_b, _, f_b, _) = s_scal.generate_reply("Arkon Stage P3 emb_i4_g32 unpadded SFT Arkon Stage P3", 6).map_err(|e| { cleanup_p3(); e })?;
            if r_a != r_b || f_a != f_b || s_simd.last_pad_cached_toks != 0 {
                let pt = s_simd.last_pad_cached_toks;
                drop(s_simd);
                drop(s_scal);
                cleanup_p3();
                return Err(format!("Stage P3 0-bit parity/unpadded mismatch (mode={} ee={} sp={} pad={}): {}/{} vs {}/{}", m_ov, ee_on, sp_on, pt, f_a, r_a, f_b, r_b));
            }
        }
        drop(s_simd);
        drop(s_scal);
        cleanup_p3();
    }

    // `arkond v1.0.32`: Multi-threaded `RVWMO` weak-memory stress gate
    // (`SlotPool<u64>` 4-thread ABA/recycle storm + `arkuhx_dag_exec_q18` `1T == 2T == 4T == 8T` x4 epochs!)
    {
        let pool = SlotPool::<u64>::with_fixed_capacity(64);
        let err_flag = AtomicU32::new(0);
        let total_ops = AtomicU64::new(0);
        std::thread::scope(|sc| {
            for tid in 0u64..4u64 {
                let p_ref = &pool;
                let e_ref = &err_flag;
                let o_ref = &total_ops;
                sc.spawn(move || {
                    for iter in 0u64..500u64 {
                        let magic = (tid << 48) ^ iter.wrapping_mul(0x9E37_79B9);
                        if let Ok(h) = p_ref.insert(magic) {
                            if let Some(rg) = p_ref.try_acquire_read(h) {
                                if *rg != magic {
                                    e_ref.store(1, Ordering::SeqCst);
                                }
                            } else {
                                e_ref.store(2, Ordering::SeqCst);
                            }
                            let _ = p_ref.detach(h);
                            let _ = p_ref.finish_detached_recycle();
                            if p_ref.try_acquire_read(h).is_some() {
                                e_ref.store(3, Ordering::SeqCst);
                            }
                            o_ref.fetch_add(1, Ordering::Relaxed);
                        } else {
                            let _ = p_ref.finish_detached_recycle();
                        }
                    }
                });
            }
        });
        let _ = pool.finish_detached_recycle();
        if err_flag.load(Ordering::SeqCst) != 0 || pool.live_count() != 0 || total_ops.load(Ordering::SeqCst) == 0 {
            return Err(format!(
                "RVWMO SlotPool stress failed: err={} live={} ops={}",
                err_flag.load(Ordering::SeqCst),
                pool.live_count(),
                total_ops.load(Ordering::SeqCst)
            ));
        }

        let n_slots_rv = 128usize;
        let n_tasks_rv = 256usize;
        let mut sd_rv = 0x2027_0101_1032_CAFEu64;
        let mut tasks_rv = Vec::with_capacity(n_tasks_rv);
        for ti in 0..n_tasks_rv {
            sd_rv = sd_rv.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let s0 = (sd_rv % (n_slots_rv as u64)) as i32;
            let s1 = ((sd_rv >> 16) % (n_slots_rv as u64)) as i32;
            let s2 = ((sd_rv >> 32) % (n_slots_rv as u64)) as i32;
            let val = (((sd_rv >> 8) % 65_535) as i32) - 32_767;
            tasks_rv.push(ArkuhxSlotTaskC {
                slots: [s0, s1, s2, -1],
                n_slots: 3,
                decay_q18: 229_376 + ((ti as i32) & 0x1FFF),
                delta_q18: val,
                work_iters: 2,
            });
        }
        let init_rv: Vec<i32> = (0..n_slots_rv).map(|i| ((i as i32) * 199) - 12_000).collect();
        let mut ref_rv = init_rv.clone();
        unsafe {
            let rc_r = arkuhx_dag_exec_q18(ref_rv.as_mut_ptr(), n_slots_rv, tasks_rv.as_ptr(), n_tasks_rv, 1, 8);
            if rc_r < 0 {
                return Err(format!("RVWMO DAG ref failed rc={}", rc_r));
            }
        }
        for _epoch in 0..4 {
            for &nt in &[2i32, 4i32, 8i32] {
                let mut cur_rv = init_rv.clone();
                unsafe {
                    let rc_c = arkuhx_dag_exec_q18(cur_rv.as_mut_ptr(), n_slots_rv, tasks_rv.as_ptr(), n_tasks_rv, nt, 8);
                    if rc_c < 0 {
                        return Err(format!("RVWMO DAG {}T failed rc={}", nt, rc_c));
                    }
                }
                if cur_rv != ref_rv {
                    return Err(format!("RVWMO DAG {}T bit-exactness mismatch vs 1T", nt));
                }
            }
        }
    }
    let elapsed_ms = intfmt::ms3(t0.elapsed().as_micros() as u64);
    let report = format!(
        "{{\"status\":\"ok\",\"gate\":\"self_test_all_v3\",\"version\":\"{}\",\"zero_external_crates\":true,\"zero_float_hal\":true,\"c11_modules_verified\":11,\"simd_backend\":\"{}\",\"slot_pool_aba_ok\":true,\"slot_pool_atomic_reader_epoch_ok\":true,\"rvwmo_stress_ok\":true,\"positive_allowlist_opcode_gate_ok\":true,\"arktok02_ok\":true,\"arkunit02_ab_recovery_ok\":true,\"pending_token_multiturn_ok\":true,\"spec_verify_draft_k_ok\":true,\"multistep_calc_shunt_ok\":true,\"shared_cache_pool_64k_ok\":true,\"shared_cache_pool_64k_discarded_kib\":{},\"shared_cache_pool_64k_api_kind\":{},\"token_chunk_64b_aligned\":true,\"token_chunk_live_exec_eq_prefill\":true,\"token_chunk_arkql_probe_sha256\":\"{}\",\"token_chunk_trace_sha256\":\"{}\",\"arkql_roundtrip_ok\":true,\"arktpn01_sha256\":\"{}\",\"unhobblex_dag_sha256\":\"{}\",\"hnet_utf8_guard_ok\":true,\"ternary_wval_zeroskip_ok\":true,\"int4_4plane_eq_nibble_sha256\":\"{}\",\"jacobi_svd_q18_sha256\":\"{}\",\"jacobi_max_unitarity_lsb\":{},\"diloco_kw_fnv64\":\"{:016x}\",\"diloco_kw_sha256\":\"{}\",\"net2arkon_zero_drift_ok\":true,\"power_gemm_0mul_sha256\":\"{}\",\"power_gemm_1t_scalar_us\":{},\"power_gemm_8t_zeroskip_us\":{},\"mosaic_2x2_q18_simd_eq_scalar\":true,\"mosaic_2x2_state_fnv64\":\"{:016x}\",\"mosaic_2x2_logits_fnv64\":\"{:016x}\",\"mosaic_2x2_unit_sleep_fnv64\":\"{:016x}\",\"arkpwr02_discarded_brick_kib\":{},\"elapsed_ms\":{}}}",
        env!("CARGO_PKG_VERSION"),
        simd_backend,
        cache64k_disc_kib,
        cache64k_api_kind,
        arkql_probe_sha,
        chunk_trace_sha,
        arktpn_sha,
        uhx_sha,
        int4_sha,
        jacobi_sha,
        ul_j,
        diloco_fnv,
        diloco_sha,
        power_gemm_sha,
        us_1t,
        us_8t,
        fnv_simd,
        fnv_logits,
        u_sleep_fnv,
        disc_kib,
        elapsed_ms
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| e.to_string())?;
    }
    println!("{}", report);
    Ok(())
}

// ============================================================================
// 7. Strict Positive-Allowlist Disassembly Opcode Auditor (`arkond --audit-disasm`)
//    (`0` External Crates, `0` Floats — Default-DENY for All `0-MUL` Kernels!)
// ============================================================================

const ARM64_ZERO_MUL_POSITIVE_ALLOWLIST: &[&str] = &[
    // Pure integer add/sub/shift/bitfield/bit-count (ZERO `mul*`, `madd`, `msub`, `smull`, `umull`, `sdiv`, `udiv`!)
    "add", "adds", "sub", "subs", "neg", "negs", "adc", "adcs", "sbc", "sbcs", "ngc", "ngcs",
    "lsl", "lsr", "asr", "ror", "lslv", "lsrv", "asrv", "rorv", "extr",
    "sbfm", "ubfm", "bfm", "sbfiz", "ubfiz", "sbfx", "ubfx", "bfi", "bfxil",
    "sxtb", "sxth", "sxtw", "uxtb", "uxth", "uxtw",
    "cls", "clz", "rbit", "rev", "rev16", "rev32", "rev64", "cnt",
    // Bitwise logical & GP moves
    "and", "ands", "orr", "orn", "eor", "eon", "bic", "bics", "mvn", "tst",
    "mov", "movz", "movn", "movk",
    // Integer comparisons & conditional select
    "cmp", "cmn", "ccmp", "ccmn", "csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg",
    // PC-relative addressing & GP/SIMD loads/stores
    "adr", "adrp",
    "ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw",
    "ldur", "ldurb", "ldurh", "ldursb", "ldursh", "ldursw",
    "ldp", "ldnp", "ld1", "ld1r", "ld2", "ld2r", "ld3", "ld3r", "ld4", "ld4r",
    "str", "strb", "strh", "stur", "sturb", "sturh",
    "stp", "stnp", "st1", "st2", "st3", "st4", "prfm", "prfum",
    // Pure-integer ASIMD / NEON vector ops (ZERO `mul`, `pmul*`, `mla`, `mls`, `sdot`, `udot`, and ZERO `f*`!)
    "dup", "movi", "mvni", "ins", "umov", "smov", "ext", "tbl", "tbx",
    "trn1", "trn2", "uzp1", "uzp2", "zip1", "zip2",
    "shl", "sshl", "ushl", "srshl", "urshl", "sshr", "ushr", "srshr", "urshr",
    "ssra", "usra", "sri", "sli",
    "shll", "shll2", "sshll", "sshll2", "ushll", "ushll2",
    "shrn", "shrn2", "rshrn", "rshrn2",
    "xtn", "xtn2", "sqxtn", "sqxtn2", "uqxtn", "uqxtn2",
    "sxtl", "sxtl2", "uxtl", "uxtl2",
    "addv", "saddlv", "uaddlv", "addp", "saddlp", "uaddlp", "adalp", "uadalp", "sadalp",
    "saddl", "saddl2", "uaddl", "uaddl2", "saddw", "saddw2", "uaddw", "uaddw2",
    "ssubl", "ssubl2", "usubl", "usubl2", "ssubw", "ssubw2", "usubw", "usubw2",
    "cmeq", "cmge", "cmgt", "cmhi", "cmhs", "cmle", "cmlt", "cmtst",
    "abs", "smax", "smin", "umax", "umin", "smaxv", "sminv", "umaxv", "uminv",
    "bsl", "bit", "bif", "not",
    // Branches (GNU `b.<cond>` splits to `b`; MSVC `dumpbin` uses `beq`, `bne`, etc.), frame guards & barriers
    "b", "beq", "bne", "blt", "ble", "bgt", "bge", "bhi", "bls", "bhs", "blo",
    "bcs", "bcc", "bmi", "bpl", "bvs", "bvc", "bal",
    "bl", "br", "blr", "ret", "cbz", "cbnz", "tbz", "tbnz",
    "nop", "hint", "bti", "paciasp", "autiasp", "pacibsp", "autibsp", "dmb", "dsb", "isb",
];

const X86_64_ZERO_MUL_POSITIVE_ALLOWLIST: &[&str] = &[
    // GP moves, extends, conditional moves & stack/addressing
    "mov", "movb", "movw", "movl", "movq", "movabs", "movabsq",
    "movzb", "movzbl", "movzbw", "movzbq", "movzw", "movzwl", "movzwq",
    "movsb", "movsbl", "movsbw", "movsbq", "movsw", "movswl", "movswq", "movslq", "movsxd",
    "cmove", "cmovel", "cmoveq", "cmovne", "cmovnel", "cmovneq",
    "cmovz", "cmovzl", "cmovzq", "cmovnz", "cmovnzl", "cmovnzq",
    "cmovl", "cmovll", "cmovlq", "cmovle", "cmovlel", "cmovleq",
    "cmovg", "cmovgl", "cmovgq", "cmovge", "cmovgel", "cmovgeq",
    "cmovb", "cmovbl", "cmovbq", "cmovbe", "cmovbel", "cmovbeq",
    "cmova", "cmoval", "cmovaq", "cmovae", "cmovael", "cmovaeq",
    "cmovs", "cmovsl", "cmovsq", "cmovns", "cmovnsl", "cmovnsq",
    "lea", "leal", "leaq", "push", "pushq", "pop", "popq", "leave", "leaveq",
    "xchg", "xchgl", "xchgq", "cdqe", "cltq", "cdq", "cltd", "cqo", "cqto",
    // GP integer add/sub/inc/dec/neg (ZERO `mul*`, `imul*`, `mulx`, `div*`, `idiv*`!)
    "add", "addb", "addw", "addl", "addq", "adc", "adcl", "adcq",
    "sub", "subb", "subw", "subl", "subq", "sbb", "sbbl", "sbbq",
    "inc", "incb", "incw", "incl", "incq", "dec", "decb", "decw", "decl", "decq",
    "neg", "negb", "negw", "negl", "negq",
    // GP bitwise, shifts & bit-scan
    "and", "andb", "andw", "andl", "andq", "andn", "andnl", "andnq",
    "or", "orb", "orw", "orl", "orq", "xor", "xorb", "xorw", "xorl", "xorq",
    "not", "notb", "notw", "notl", "notq",
    "shl", "shlb", "shlw", "shll", "shlq", "shr", "shrb", "shrw", "shrl", "shrq",
    "sar", "sarb", "sarw", "sarl", "sarq", "sal", "sall", "salq",
    "rol", "roll", "rolq", "ror", "rorl", "rorq",
    "shlx", "shlxl", "shlxq", "shrx", "shrxl", "shrxq", "sarx", "sarxl", "sarxq", "rorx", "rorxl", "rorxq",
    "bsf", "bsfl", "bsfq", "bsr", "bsrl", "bsrq",
    "tzcnt", "tzcntl", "tzcntq", "lzcnt", "lzcntl", "lzcntq", "popcnt", "popcntl", "popcntq",
    "bt", "btl", "btq", "bextr", "bextrl", "bextrq", "bzhi", "bzhil", "bzhiq",
    "blsr", "blsrl", "blsrq", "blsmsk", "blsmskl", "blsmskq", "blsi", "blsil", "blsiq",
    "bswap", "bswapl", "bswapq",
    // GP compare/test/branch/frame
    "cmp", "cmpb", "cmpw", "cmpl", "cmpq", "test", "testb", "testw", "testl", "testq",
    "sete", "setne", "setz", "setnz", "setl", "setle", "setg", "setge",
    "setb", "setbe", "seta", "setae", "sets", "setns",
    "jmp", "jmpq", "je", "jne", "jz", "jnz", "jl", "jle", "jg", "jge",
    "jb", "jbe", "ja", "jae", "js", "jns", "jo", "jno", "jp", "jnp", "jrcxz", "jecxz",
    "call", "callq", "ret", "retq", "nop", "nopl", "nopw", "endbr64", "pause", "lfence", "sfence", "mfence",
    // SSE2 / AVX / AVX2 pure-integer SIMD + untyped 128/256-bit data-move idioms (ZERO `v?pmul*`, `v?pmadd*`, ZERO arithmetic FP!)
    "movd", "vmovd", "vmovq", "movdqa", "vmovdqa", "movdqu", "vmovdqu",
    "movaps", "vmovaps", "movups", "vmovups", "movapd", "vmovapd", "movupd", "vmovupd",
    "movhlps", "vmovhlps", "movlhps", "vmovlhps",
    "vbroadcasti128", "vpbroadcasti128", "vinserti128", "vextracti128", "vinsertf128", "vextractf128",
    "vperm2i128", "vperm2f128", "vpermd", "vpermq",
    "pshufd", "vpshufd", "pshufb", "vpshufb",
    "vpbroadcastd", "vpbroadcastq", "vpbroadcastb", "vpbroadcastw",
    "pmovzxbd", "vpmovzxbd", "pmovsxbd", "vpmovsxbd", "pmovzxbw", "vpmovzxbw", "pmovsxbw", "vpmovsxbw",
    "pmovzxwd", "vpmovzxwd", "pmovsxwd", "vpmovsxwd", "pmovzxdq", "vpmovzxdq", "pmovsxdq", "vpmovsxdq",
    "punpcklbw", "punpckhbw", "punpcklwd", "punpckhwd", "punpckldq", "punpckhdq", "punpcklqdq", "punpckhqdq",
    "vpunpcklbw", "vpunpckhbw", "vpunpcklwd", "vpunpckhwd", "vpunpckldq", "vpunpckhdq", "vpunpcklqdq", "vpunpckhqdq",
    "packssdw", "vpackssdw", "packsswb", "vpacksswb", "packuswb", "vpackuswb", "packusdw", "vpackusdw",
    "pextrw", "pextrd", "pextrq", "vpextrw", "vpextrd", "vpextrq",
    "pinsrw", "pinsrd", "pinsrq", "vpinsrw", "vpinsrd", "vpinsrq",
    "pmovmskb", "vpmovmskb", "vzeroupper", "vzeroall",
    "pand", "vpand", "pandn", "vpandn", "por", "vpor", "pxor", "vpxor",
    "xorps", "vxorps", "xorpd", "vxorpd", "andps", "vandps", "andnps", "vandnps",
    "andpd", "vandpd", "andnpd", "vandnpd", "orps", "vorps", "orpd", "vorpd",
    "paddb", "paddw", "paddd", "paddq", "vpaddb", "vpaddw", "vpaddd", "vpaddq", "phaddd", "vphaddd",
    "psubb", "psubw", "psubd", "psubq", "vpsubb", "vpsubw", "vpsubd", "vpsubq", "phsubd", "vphsubd",
    "pslld", "psllq", "psllw", "pslldq", "vpslld", "vpsllq", "vpsllw", "vpslldq", "vpsllvd", "vpsllvq",
    "psrld", "psrlq", "psrlw", "psrldq", "vpsrld", "vpsrlq", "vpsrlw", "vpsrldq", "vpsrlvd", "vpsrlvq",
    "psrad", "psraw", "vpsrad", "vpsraw", "vpsravd",
    "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq",
    "pcmpgtb", "pcmpgtw", "pcmpgtd", "pcmpgtq", "vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpcmpgtq",
    "pminsd", "vpminsd", "pmaxsd", "vpmaxsd", "pminud", "vpminud", "pmaxud", "vpmaxud",
    "pabsd", "vpabsd", "psignd", "vpsignd", "vpblendd", "pblendw", "vpblendw", "pblendvb", "vpblendvb",
    "ptest", "vptest",
];

const RISCV64_ZERO_MUL_POSITIVE_ALLOWLIST: &[&str] = &[
    // RV64I / Zba / Zbb pure-integer GP arithmetic, shifts & bitops (ZERO `mul*`, `div*`, `rem*`!)
    "add", "addi", "addw", "addiw", "sub", "subw", "neg", "negw", "lui", "auipc",
    "sll", "slli", "sllw", "slliw", "srl", "srli", "srlw", "srliw", "sra", "srai", "sraw", "sraiw",
    "sh1add", "sh2add", "sh3add",
    "and", "andi", "or", "ori", "xor", "xori", "not", "andn", "orn", "xnor",
    "slt", "slti", "sltu", "sltiu", "seqz", "snez", "sltz", "sgtz",
    "sext", "zext", "clz", "clzw", "ctz", "ctzw", "cpop", "cpopw",
    "min", "minu", "max", "maxu", "rev8", "orc", "rol", "rolw", "ror", "rori", "rorw", "roriw",
    "li", "mv", "la", "lla",
    // RV64I GP loads & stores
    "lb", "lbu", "lh", "lhu", "lw", "lwu", "ld",
    "sb", "sh", "sw", "sd",
    // RV64I branches, jumps, fences & hints
    "beq", "bne", "blt", "bge", "bltu", "bgeu", "bgt", "ble", "bgtu", "bleu",
    "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
    "j", "jal", "jr", "jalr", "call", "tail", "ret", "nop", "fence", "pause",
    // RVC compressed pure-integer aliases
    "c.add", "c.addi", "c.addi16sp", "c.addi4spn", "c.addw", "c.addiw", "c.sub", "c.subw",
    "c.and", "c.andi", "c.or", "c.xor", "c.mv", "c.li", "c.lui", "c.slli", "c.srli", "c.srai",
    "c.lw", "c.ld", "c.lwsp", "c.ldsp", "c.sw", "c.sd", "c.swsp", "c.sdsp", "c.lbu", "c.lhu", "c.lh", "c.sb", "c.sh",
    "c.zext", "c.sext", "c.not",
    "c.j", "c.jr", "c.jalr", "c.beqz", "c.bnez", "c.nop",
    // Ratified RVV 1.0 pure-integer `0-MUL` vector opcodes (ZERO `vmul*`, `vwmul*`, `vmacc*`, `vmadd*`, `vdiv*`, `vf*`, `vmf*`!)
    "vsetvli", "vsetivli", "vsetvl",
    "vle8", "vle16", "vle32", "vle64", "vse8", "vse16", "vse32", "vse64",
    "vlse8", "vlse16", "vlse32", "vlse64", "vsse8", "vsse16", "vsse32", "vsse64",
    "vl1re8", "vl1re16", "vl1re32", "vl1re64", "vl2re8", "vl2re16", "vl2re32", "vl2re64",
    "vl4re8", "vl4re16", "vl4re32", "vl4re64", "vl8re8", "vl8re16", "vl8re32", "vl8re64",
    "vs1r", "vs2r", "vs4r", "vs8r",
    "vmv", "vmv1r", "vmv2r", "vmv4r", "vmv8r", "vmerge",
    "vadd", "vsub", "vrsub", "vwaddu", "vwadd", "vwsubu", "vwsub", "vneg",
    "vand", "vor", "vxor", "vnot",
    "vsll", "vsrl", "vsra", "vnsrl", "vnsra",
    "vzext", "vsext",
    "vmseq", "vmsne", "vmsltu", "vmslt", "vmsleu", "vmsle", "vmsgtu", "vmsgt",
    "vmand", "vmnand", "vmandn", "vmxor", "vmor", "vmnor", "vmorn", "vmxnor", "vmclr", "vmset",
    "vminu", "vmin", "vmaxu", "vmax",
    "vrgather", "vrgatherei16", "vslideup", "vslidedown", "vslide1up", "vslide1down",
    "vredsum", "vredand", "vredor", "vredxor", "vredminu", "vredmin", "vredmaxu", "vredmax", "vwredsumu", "vwredsum",
];

fn is_hex_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_forbidden_fp_mnemonic(mnem: &str, args: &str) -> bool {
    if mnem == "fmov" {
        return args.contains('#');
    }
    // ARM64 scalar/ASIMD FP
    if matches!(
        mnem,
        "fadd" | "faddp" | "fsub" | "fmul" | "fmulx" | "fneg" | "fabs" | "fdiv" | "fsqrt"
            | "fmadd" | "fmsub" | "fnmadd" | "fnmsub" | "fmla" | "fmls"
            | "fmax" | "fmaxnm" | "fmaxp" | "fmaxnmp" | "fmaxv" | "fmaxnmv"
            | "fmin" | "fminnm" | "fminp" | "fminnmp" | "fminv" | "fminnmv"
            | "fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "fcmeq" | "fcmge" | "fcmgt"
            | "fcmle" | "fcmlt" | "facge" | "facgt" | "fcsel"
            | "frecpe" | "frecps" | "frecpx" | "frsqrte" | "frsqrts"
            | "frint" | "frinta" | "frinti" | "frintm" | "frintn" | "frintp" | "frintx" | "frintz"
            | "fjcvtzs" | "scvtf" | "ucvtf"
            // RISC-V 64 RV64F / RV64D / Zfh / RVC-FP / FP-CSR
            | "flw" | "fld" | "flh" | "flq" | "fsw" | "fsd" | "fsh" | "fsq"
            | "c.fld" | "c.fldsp" | "c.flw" | "c.flwsp" | "c.fsd" | "c.fsdsp" | "c.fsw" | "c.fswsp"
            | "fmv" | "fsgnj" | "fsgnjn" | "fsgnjx"
            | "feq" | "flt" | "fle" | "fgt" | "fge" | "fclass"
            | "frcsr" | "fscsr" | "frrm" | "fsrm" | "fsrmi" | "frflags" | "fsflags" | "fsflagsi"
    ) || mnem.starts_with("fcvt") || mnem.starts_with("vf") || mnem.starts_with("vmf")
    {
        return true;
    }
    // x86_64 SSE / AVX / AVX-512 FP math, compare, FMA, conversions & x87 FPU
    let m = mnem.strip_prefix('v').unwrap_or(mnem);
    if (m.ends_with("ps") || m.ends_with("pd") || m.ends_with("ss") || m.ends_with("sd"))
        && (m.starts_with("add")
            || m.starts_with("sub")
            || m.starts_with("mul")
            || m.starts_with("div")
            || m.starts_with("sqrt")
            || m.starts_with("rsqrt")
            || m.starts_with("rcp")
            || m.starts_with("min")
            || m.starts_with("max")
            || m.starts_with("hadd")
            || m.starts_with("hsub")
            || m.starts_with("round")
            || m.starts_with("cmp")
            || m.starts_with("comi")
            || m.starts_with("ucomi")
            || m.starts_with("fmadd")
            || m.starts_with("fmsub")
            || m.starts_with("fnmadd")
            || m.starts_with("fnmsub"))
    {
        return true;
    }
    if m.starts_with("cvt") {
        return true;
    }
    if matches!(
        mnem,
        "fld" | "flds" | "fldl" | "fldt" | "fldz" | "fld1" | "fldpi"
            | "fst" | "fsts" | "fstl" | "fstp" | "fstps" | "fstpl" | "fstpt"
            | "fild" | "filds" | "fildl" | "fildq" | "fistp" | "fistpl" | "fistpq"
            | "fadds" | "faddl" | "faddp" | "fsubs" | "fsubl" | "fsubp"
            | "fmuls" | "fmull" | "fmulp" | "fdivs" | "fdivl" | "fdivp"
            | "fcom" | "fcomp" | "fcompp" | "fucom" | "fucomp" | "fucompp" | "fcomi" | "fucomi"
    ) {
        return true;
    }
    false
}

fn parse_disasm_line(line: &str) -> (Option<&str>, Option<(String, String)>) {
    let trimmed = line.trim();
    // GNU objdump symbol label: `0000000000014a20 <arkon_q18_power_tile32_dot64_avx2>:`
    if trimmed.ends_with(">:") {
        if let (Some(lt), Some(gt)) = (trimmed.find('<'), trimmed.rfind(">:")) {
            if lt + 1 < gt {
                return (Some(&trimmed[lt + 1..gt]), None);
            }
        }
    }
    // MSVC dumpbin symbol label: `arkon_q18_power_tile32_dot64_neon:` (ignore `$LN*` / `.L*` local branch labels!)
    if trimmed.ends_with(':') && !trimmed.contains(' ') && !trimmed.contains('\t') {
        let lbl = &trimmed[..trimmed.len() - 1];
        if !is_hex_token(lbl) {
            if lbl.starts_with('$') || lbl.starts_with('.') {
                return (None, None);
            }
            return (Some(lbl), None);
        }
    }
    // GNU objdump instruction (`<addr>:\t<bytes>\t<mnem>[\t<args>]`)
    let tab_parts: Vec<&str> = line.split('\t').collect();
    if tab_parts.len() >= 3 {
        let ins_col = tab_parts[2].trim();
        if !ins_col.is_empty() {
            let toks: Vec<&str> = ins_col.split_whitespace().collect();
            let mut idx = 0usize;
            while idx + 1 < toks.len() {
                let tl = toks[idx].to_ascii_lowercase();
                if matches!(
                    tl.as_str(),
                    "lock" | "rep" | "repe" | "repz" | "repne" | "repnz"
                        | "data16" | "data32" | "addr16" | "addr32"
                        | "cs" | "ds" | "es" | "fs" | "gs" | "ss"
                        | "bnd" | "notrack"
                ) || tl == "rex" || tl.starts_with("rex.")
                {
                    idx += 1;
                } else {
                    break;
                }
            }
            let mut mnem = toks[idx].to_ascii_lowercase();
            if mnem.starts_with("c.") {
                let mut cp = mnem.split('.');
                let _ = cp.next();
                if let Some(op2) = cp.next() {
                    mnem = format!("c.{}", op2);
                }
            } else if let Some(dot) = mnem.find('.') {
                if dot > 0 {
                    mnem.truncate(dot);
                }
            }
            let inline_args = if idx + 1 < toks.len() {
                toks[idx + 1..].join(" ")
            } else {
                String::new()
            };
            let tab_args = if tab_parts.len() >= 4 {
                tab_parts[3]
                    .split("//")
                    .next()
                    .unwrap_or("")
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string()
            } else {
                String::new()
            };
            let args = if !tab_args.is_empty() { tab_args } else { inline_args };
            return (None, Some((mnem, args.to_ascii_lowercase())));
        }
    }
    // MSVC ARM64 dumpbin instruction (`  00000000: D503201F  nop`)
    if let Some(colon) = trimmed.find(':') {
        let addr = trimmed[..colon].trim();
        if (addr.len() == 8 || addr.len() == 16) && is_hex_token(addr) {
            let rest = trimmed[colon + 1..].trim();
            let mut it = rest.split_whitespace();
            if let (Some(word_hex), Some(raw_mnem)) = (it.next(), it.next()) {
                if word_hex.len() == 8 && is_hex_token(word_hex) {
                    let mut mnem = raw_mnem.to_ascii_lowercase();
                    if let Some(dot) = mnem.find('.') {
                        if dot > 0 {
                            mnem.truncate(dot);
                        }
                    }
                    let args = it.collect::<Vec<_>>().join(" ").to_ascii_lowercase();
                    return (None, Some((mnem, args)));
                }
            }
        }
    }
    (None, None)
}

const ARM64_COND_BASES: &[&str] = &[
    "b", "csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "ccmp", "ccmn",
];
const ARM64_COND_CODES: &[&str] = &[
    "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];

fn is_allowed_in_zero_mul_kernel(arch: &str, mnem: &str, args: &str) -> bool {
    if arch.starts_with("x86_64") {
        X86_64_ZERO_MUL_POSITIVE_ALLOWLIST.contains(&mnem)
    } else if arch.starts_with("riscv") {
        RISCV64_ZERO_MUL_POSITIVE_ALLOWLIST.contains(&mnem)
    } else {
        if mnem == "fmov" {
            return !args.contains('#');
        }
        if ARM64_ZERO_MUL_POSITIVE_ALLOWLIST.contains(&mnem) {
            return true;
        }
        // MSVC ARM64 `dumpbin /disasm` concatenates condition suffixes without a dot (`cselhi`, `ccmpge`, `cinceq`)
        if mnem.len() >= 3 {
            let (base, cond) = mnem.split_at(mnem.len() - 2);
            if ARM64_COND_BASES.contains(&base) && ARM64_COND_CODES.contains(&cond) {
                return true;
            }
        }
        false
    }
}

pub struct DisasmAuditReport {
    pub arch: String,
    pub total_instructions: usize,
    pub fp_violations: Vec<(usize, String)>,
    pub kernels_found: usize,
    pub kernel_ins_audited: usize,
    pub allowlist_violations: Vec<(String, usize, String)>,
    pub missing_kernels: Vec<String>,
}

pub fn audit_disassembly_positive_allowlist(
    txt: &str,
    arch_hint: &str,
    required_kernels: &[&str],
) -> DisasmAuditReport {
    let arch = if arch_hint == "auto" || arch_hint.is_empty() {
        if txt.contains("%xmm") || txt.contains("%ymm") || txt.contains("%rax") || txt.contains("%rdi") {
            "x86_64-gnu"
        } else if txt.contains("elf64-littleriscv") || txt.contains("\tauipc\t") || txt.contains("\tsd\tra,") || txt.contains("vsetivli") {
            "riscv64-gnu"
        } else if txt.contains("\t") {
            "aarch64-gnu"
        } else {
            "arm64-msvc"
        }
    } else {
        arch_hint
    };

    let mut total_ins = 0usize;
    let mut fp_violations = Vec::new();
    let mut cur_fn = String::new();
    let mut seen_kernels: Vec<String> = Vec::new();
    let mut kernel_ins_audited = 0usize;
    let mut allowlist_violations = Vec::new();

    for (idx, line) in txt.lines().enumerate() {
        let lineno = idx + 1;
        let (lbl_opt, ins_opt) = parse_disasm_line(line);
        if let Some(lbl) = lbl_opt {
            cur_fn = lbl.to_string();
            if required_kernels.iter().any(|&k| k == cur_fn) && !seen_kernels.contains(&cur_fn) {
                seen_kernels.push(cur_fn.clone());
            }
            continue;
        }
        let Some((mnem, args)) = ins_opt else {
            continue;
        };
        if mnem.starts_with('.') {
            continue;
        }
        total_ins += 1;
        if is_forbidden_fp_mnemonic(&mnem, &args) {
            fp_violations.push((lineno, format!("{} {}", mnem, args)));
        }
        if required_kernels.iter().any(|&k| k == cur_fn) {
            kernel_ins_audited += 1;
            if !is_allowed_in_zero_mul_kernel(arch, &mnem, &args) {
                allowlist_violations.push((cur_fn.clone(), lineno, format!("{} {}", mnem, args)));
            }
        }
    }

    let mut missing_kernels = Vec::new();
    for &rk in required_kernels {
        if !seen_kernels.iter().any(|s| s == rk) {
            missing_kernels.push(rk.to_string());
        }
    }

    DisasmAuditReport {
        arch: arch.to_string(),
        total_instructions: total_ins,
        fp_violations,
        kernels_found: seen_kernels.len(),
        kernel_ins_audited,
        allowlist_violations,
        missing_kernels,
    }
}

fn verify_positive_allowlist_auditor_selftest() -> Result<(), String> {
    let ok_x86 = "0000000000011000 <arkon_q18_power_tile32_dot64_avx2>:\n   11000:\tc4 e2 65 46 c1\tvpsravd %ymm1,%ymm3,%ymm0\n   11005:\tc5 fd fe c1\tvpaddd %ymm1,%ymm0,%ymm0\n   11009:\tc3\tretq\n";
    let rep_ok = audit_disassembly_positive_allowlist(ok_x86, "x86_64-gnu", &["arkon_q18_power_tile32_dot64_avx2"]);
    if !rep_ok.fp_violations.is_empty() || !rep_ok.allowlist_violations.is_empty() || !rep_ok.missing_kernels.is_empty() {
        return Err("Positive-allowlist selftest rejected valid AVX2 0-MUL block".to_string());
    }

    for bad_ins in &[
        "   11000:\t48 0f af c3\timul %rbx,%rax",
        "   11000:\tc4 e2 7d 40 c1\tvpmulld %ymm1,%ymm0,%ymm0",
        "   11000:\tf2 0f 58 c1\taddsd %xmm1,%xmm0",
        "   11000:\t0f 0b\txyzzy_unlisted %rax,%rbx",
    ] {
        let bad_x86 = format!("0000000000011000 <k0>:\n{}\n", bad_ins);
        let r = audit_disassembly_positive_allowlist(&bad_x86, "x86_64-gnu", &["k0"]);
        if r.allowlist_violations.is_empty() {
            return Err(format!("Positive-allowlist selftest failed to reject x86_64 line: {}", bad_ins));
        }
    }

    let ok_arm = "arkon_q18_power_tile32_dot64_neon:\n  00000000: 4EA14400  sshl v0.4s, v0.4s, v1.4s\n  00000004: 4EA18C00  cmtst v0.4s, v0.4s, v1.4s\n  00000008: D65F03C0  ret\n";
    let rep_arm = audit_disassembly_positive_allowlist(ok_arm, "arm64-msvc", &["arkon_q18_power_tile32_dot64_neon"]);
    if !rep_arm.fp_violations.is_empty() || !rep_arm.allowlist_violations.is_empty() || !rep_arm.missing_kernels.is_empty() {
        return Err("Positive-allowlist selftest rejected valid ARM64 NEON 0-MUL block".to_string());
    }

    for bad_arm in &[
        "  00000000: 1B017C00  mul w0, w0, w1",
        "  00000000: 1E612800  fadd d0, d0, d1",
        "  00000000: 1E6E1000  fmov d0, #1.0e+0",
    ] {
        let s = format!("k_arm:\n{}\n", bad_arm);
        let r = audit_disassembly_positive_allowlist(&s, "arm64-msvc", &["k_arm"]);
        if r.allowlist_violations.is_empty() {
            return Err(format!("Positive-allowlist selftest failed to reject ARM64 line: {}", bad_arm));
        }
    }

    let ok_rv = "0000000000031000 <arkm_tile32_tbl3_bias_rvv10>:\n   31000:\tcd087057\tvsetivli\tzero,16,e16,m2,ta,ma\n   31004:\t32308357\tvrgather.vv\tv6,v3,v1\n   31008:\td2686857\tvwaddu.wv\tv16,v16,v6\n   3100c:\t8082\tret\n";
    let rep_rv = audit_disassembly_positive_allowlist(ok_rv, "riscv64-gnu", &["arkm_tile32_tbl3_bias_rvv10"]);
    if !rep_rv.fp_violations.is_empty() || !rep_rv.allowlist_violations.is_empty() || !rep_rv.missing_kernels.is_empty() {
        return Err("Positive-allowlist selftest rejected valid RISC-V RVV 1.0 0-MUL block".to_string());
    }
    for bad_rv in &[
        "   31000:\t02b50533\tmul\ta0,a0,a1",
        "   31000:\t96a5a457\tvmul.vv\tv8,v10,v10",
        "   31000:\t02b57553\tfadd.d\tfa0,fa0,fa1",
        "   31000:\t00053507\tfld\tfa0,0(a0)",
        "   31000:\t02851457\tvfadd.vv\tv8,v8,v10",
    ] {
        let s = format!("0000000000031000 <k_rv>:\n{}\n", bad_rv);
        let r = audit_disassembly_positive_allowlist(&s, "riscv64-gnu", &["k_rv"]);
        if r.allowlist_violations.is_empty() {
            return Err(format!("Positive-allowlist selftest failed to reject RISC-V line: {}", bad_rv));
        }
    }
    Ok(())
}

pub fn cmd_audit_disasm(
    disasm_path: &Path,
    arch_hint: &str,
    kernels_csv: Option<&str>,
    want_json: bool,
) -> Result<(), String> {
    let txt = fs::read_to_string(disasm_path)
        .map_err(|e| format!("Failed to read {}: {}", disasm_path.display(), e))?;
    let req_vec: Vec<&str> = match kernels_csv {
        Some(csv) if !csv.trim().is_empty() => csv.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect(),
        _ => Vec::new(),
    };
    let rep = audit_disassembly_positive_allowlist(&txt, arch_hint, &req_vec);
    let passed = rep.fp_violations.is_empty()
        && rep.allowlist_violations.is_empty()
        && rep.missing_kernels.is_empty();
    let first_viol = rep
        .allowlist_violations
        .first()
        .map(|(f, l, s)| format!("{}@{}:{}", f, l, s))
        .or_else(|| rep.fp_violations.first().map(|(l, s)| format!("FP@{}:{}", l, s)))
        .or_else(|| rep.missing_kernels.first().map(|k| format!("MISSING_SYMBOL:{}", k)))
        .unwrap_or_default();

    let js = format!(
        "{{\"status\":\"{}\",\"passed\":{},\"arch\":\"{}\",\"total_instructions\":{},\"fp_violations\":{},\"kernels_required\":{},\"kernels_found\":{},\"kernel_instructions_audited\":{},\"allowlist_violations\":{},\"missing_kernels\":{},\"first_violation\":\"{}\"}}",
        if passed { "ok" } else { "failed" },
        if passed { "true" } else { "false" },
        json_escape(&rep.arch),
        rep.total_instructions,
        rep.fp_violations.len(),
        req_vec.len(),
        rep.kernels_found,
        rep.kernel_ins_audited,
        rep.allowlist_violations.len(),
        rep.missing_kernels.len(),
        json_escape(&first_viol),
    );
    if want_json {
        println!("{}", js);
    } else {
        println!("{}", js);
    }
    if passed {
        Ok(())
    } else {
        Err(format!("Positive-allowlist disassembly audit failed: {}", first_viol))
    }
}
