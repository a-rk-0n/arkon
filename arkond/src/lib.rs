//! `Arkon` (`a-rk-on` / `a-rk-0n`) — Deterministic Fixed-Memory Recurrent Engine (`Q14.18`, constant `16.50 MiB` state, `0 B` KV-cache).
//! `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`.

#[link(name = "arkon_hal_q14_18", kind = "static")]
extern "C" {}

pub mod arkdb_arena;
pub mod arkql_engine;
pub mod intfmt;
pub mod openset_accel;
pub mod rosa256;
