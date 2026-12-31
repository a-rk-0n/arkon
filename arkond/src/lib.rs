//! `Arkon` (`a-rk-on` / `a-rk-0n`) — Deterministic Fixed-Memory Recurrent Engine (`Q14.18`, constant `16.50 MiB` state, `0 B` KV-cache, unified 11-module zero-float / `0-MUL` Mosaic 2x2 runtime).
//! `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`.

#![allow(dead_code)]

#[link(name = "arkon_hal_q14_18", kind = "static")]
extern "C" {}

pub mod arkdb_imprint;
pub use arkdb_imprint as arkdb_arena;
pub mod arkql_engine;
pub mod arktok02;
pub mod intfmt;
pub mod openset_accel;
pub mod rosa256;
