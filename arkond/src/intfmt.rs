//! Pure-integer telemetry formatting (`0` floating-point instructions in linked ELF).
//!
//! Standard floating-point formatting/parsing pulls `core::fmt::float` (`flt2dec` / Dragonbox) and
//! `core::num::dec2flt` into the final `arkond` binary (~325 SSE FP instructions on `x86_64`).
//! All helpers below format ratios, milliseconds, microseconds, percentages, `MiB`, and `Q14.18`
//! numbers using pure `u128` arithmetic with exact IEEE-compatible **round-half-to-even**
//! (`ROUND_HALF_EVEN`, matching `hal_q14_18.c`).

#![allow(dead_code)]

use std::cmp::Ordering;
use std::fmt;

/// Pre-rendered decimal string that implements `Display` (accepting `{}` or `{:.N}` templates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixed(pub String);

impl fmt::Display for Fixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for Fixed {
    fn from(s: String) -> Self {
        Fixed(s)
    }
}

/// Exact integer division `round_half_even(prod / den)` using pure `u128` (`0` floats).
#[inline]
pub fn div_round_half_even_u128(prod: u128, den: u128) -> u128 {
    if den == 0 {
        return 0;
    }
    let quot = prod / den;
    let rem = prod % den;
    let diff = den.saturating_sub(rem);
    let round_up = match rem.cmp(&diff) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => (quot & 1) == 1,
    };
    if round_up {
        quot + 1
    } else {
        quot
    }
}

/// Renders `num / den` with `dec` fractional decimal digits (`ROUND_HALF_EVEN`).
pub fn scaled(num: u128, den: u128, dec: u32) -> Fixed {
    let width = dec as usize;
    if den == 0 {
        if width == 0 {
            return Fixed("0".to_string());
        }
        return Fixed(format!("0.{}", "0".repeat(width)));
    }
    let scale = 10u128.pow(dec);
    let v = div_round_half_even_u128(num.saturating_mul(scale), den);
    if width == 0 {
        Fixed(format!("{}", v))
    } else {
        Fixed(format!("{}.{:0width$}", v / scale, v % scale, width = width))
    }
}

/// Microseconds -> `D.DDD` milliseconds (3 decimals).
pub fn ms3(us: u64) -> Fixed {
    scaled(us as u128, 1_000, 3)
}

/// Microseconds -> `D.DDDD` milliseconds (4 decimals).
pub fn ms4(us: u64) -> Fixed {
    scaled(us as u128, 1_000, 4)
}

/// Nanoseconds -> `D.DD` microseconds (2 decimals), or microseconds -> `D.00`.
pub fn us2(us: u64) -> Fixed {
    scaled(us as u128, 1, 2)
}

/// Nanoseconds -> `D.DDD` microseconds (3 decimals).
pub fn ns_to_us3(ns: u64) -> Fixed {
    scaled(ns as u128, 1_000, 3)
}

/// Microseconds -> `D.DDD` (3 decimals).
pub fn us3(us: u64) -> Fixed {
    scaled(us as u128, 1, 3)
}

/// Percentage `100 * num / den` with 2, 3, or 4 decimals.
pub fn pct2(num: u64, den: u64) -> Fixed {
    scaled((num as u128) * 100, den as u128, 2)
}

pub fn pct3(num: u64, den: u64) -> Fixed {
    scaled((num as u128) * 100, den as u128, 3)
}

pub fn pct4(num: u64, den: u64) -> Fixed {
    scaled((num as u128) * 100, den as u128, 4)
}

/// Ratio `num / den` with 2, 3, or 4 decimals.
pub fn ratio2(num: u64, den: u64) -> Fixed {
    scaled(num as u128, den as u128, 2)
}

pub fn ratio3(num: u64, den: u64) -> Fixed {
    scaled(num as u128, den as u128, 3)
}

pub fn ratio4(num: u64, den: u64) -> Fixed {
    scaled(num as u128, den as u128, 4)
}

/// Exact bytes -> `MiB` (`bytes / 1_048_576`) with 2 or 3 decimals.
pub fn mib2(bytes: u64) -> Fixed {
    scaled(bytes as u128, 1024 * 1024, 2)
}

pub fn mib3(bytes: u64) -> Fixed {
    scaled(bytes as u128, 1024 * 1024, 3)
}

/// Exact `KiB` (from Linux `/proc/self/status` `VmRSS: <kB>`) -> `MiB` (`kib / 1024`) with 3 decimals!
pub fn kib_to_mib3(kib: u64) -> Fixed {
    scaled(kib as u128, 1024, 3)
}

/// Signed `Q14.18` fixed-point -> `[-]D.DDDDDD` (6 decimals, `ROUND_HALF_EVEN`, never `-0.000000`).
pub fn q18_6(q: i64) -> Fixed {
    let neg = q < 0;
    let a = q.unsigned_abs() as u128;
    let scaled_val = div_round_half_even_u128(a * 1_000_000, 1u128 << 18);
    let ip = scaled_val / 1_000_000;
    let frac = scaled_val % 1_000_000;
    if neg && scaled_val > 0 {
        Fixed(format!("-{}.{:06}", ip, frac))
    } else {
        Fixed(format!("{}.{:06}", ip, frac))
    }
}

/// Integer nearest-rank quantile over a sorted slice (`num / den`, `ROUND_HALF_EVEN`).
pub fn percentile_u64(sorted: &[u64], num: u64, den: u64) -> u64 {
    if sorted.is_empty() || den == 0 {
        return 0;
    }
    let last = (sorted.len() - 1) as u128;
    let idx = div_round_half_even_u128(last * (num as u128), den as u128) as usize;
    sorted[idx.min(sorted.len() - 1)]
}
