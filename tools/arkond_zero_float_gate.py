#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tools/arkond_zero_float_gate.py`
=================================
Strict Dual-ISA (`x86_64` + `aarch64` / `ARM64`) Zero-Float Disassembly Gate
for **both** `hal_q14_18.o` AND the **entire linked `arkond` release ELF**.

Why both:
  - Checking only `hal_q14_18.o` missed `325` SSE `f64` instructions (`ucomisd`,
    `addsd`, `mulsd`, `divsd`, `cvtsi2sd`) pulled into the final `arkond` ELF by
    Rust's `core::fmt::float` (`flt2dec`) and `core::num::dec2flt` in CLI telemetry.
  - This gate scans every disassembled instruction of the final shipped binary across:
      1. x86-64 x87 FPU (`fld*`, `fst*`, `fadd*`, `fsub*`, `fmul*`, `fdiv*`, `fcom*`);
      2. x86-64 SSE / SSE2 / AVX / VEX / AVX-512 scalar & packed `f32`/`f64` arithmetic,
         comparisons, min/max, FMA, and int<->float conversions (`v?add[sp][sd]`,
         `v?u?comis[sd]`, `v?cvtsi2s[sd]`, `v?fmadd*`, etc.);
      3. ARM64 / AArch64 scalar FP & ASIMD floating-point arithmetic, comparisons, FMA,
         and conversions (`fadd`, `fsub`, `fmul`, `fdiv`, `fsqrt`, `fmadd`, `fmsub`,
         `fnmadd`, `fnmsub`, `fmla`, `fmls`, `fneg`, `fabs`, `fmax*`, `fmin*`, `fcmp*`,
         `fccmp*`, `fcsel`, `fcvt*`, `scvtf`, `ucvtf`).

Note on compiler `memcpy`/`memset` register moves:
  - On `x86_64` (where SSE2 128-bit registers are part of the SysV ABI baseline), LLVM/rustc
    lowers integer `memcpy`/`memset` to untyped 128-bit moves/zeroing (`movups`, `movaps`,
    `xorps`). Likewise on `aarch64`, `ldr q0` / `str q0` / `movi v0.2d, #0` copy raw bytes.
    These perform zero floating-point arithmetic, touch zero IEEE rounding/NaN flags, and
    are reported transparently as data-move idioms rather than arithmetic FP opcodes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import List, Tuple

# Comprehensive x86_64 (x87 + SSE + VEX/AVX + AVX-512) + ARM64 (AArch64 FP/ASIMD) FP arithmetic/conversion regex.
# Matches only actual instruction mnemonics after the objdump tab column (`<addr>:\t<bytes>\t<mnemonic>`).
FP_MNEMONIC_RE = re.compile(
    r"^(?:"
    # x86_64 SSE / AVX / AVX-512 scalar & packed float/double math, compare, sqrt, rcp, rsqrt, round
    r"v?(?:add|sub|mul|div|sqrt|rsqrt|rcp|min|max|hadd|hsub|addsub)[sp][sd]"
    r"|v?round[sp][sd]"
    r"|v?cmp[a-z]*[sp][sd]"
    r"|v?u?comis[sd]"
    # x86_64 FMA (FMA3 / FMA4 / AVX-512)
    r"|v?fm(?:add|sub|addsub|subadd)\d*[sp][sd]"
    r"|v?fnm(?:add|sub)\d*[sp][sd]"
    # x86_64 int <-> float and float <-> double conversions
    r"|v?cvt(?:t?ps2dq|t?pd2dq|dq2ps|dq2pd|t?ps2pi|t?pd2pi|pi2ps|pi2pd|ps2pd|pd2ps"
    r"|s[sd]2si|t?s[sd]2si|si2s[sd]|s[sd]2s[sd]|ph2ps|ps2ph|qq2p[sd]|uqq2p[sd]"
    r"|t?p[sd]2u?qq|t?p[sd]2udq|udq2p[sd]|usi2s[sd]|t?s[sd]2usi)"
    # x86 x87 FPU instructions (with optional AT&T size suffix s/l/t/q)
    r"|f(?:ld[slt]?|st[sl]?|stp[slt]?|ild[slq]?|ist[sl]?|istp[slq]?|bstp|bld"
    r"|add[slp]?|iadd[sl]?|sub[slp]?|subr[slp]?|isub[sl]?|isubr[sl]?"
    r"|mul[slp]?|imul[sl]?|div[slp]?|divr[slp]?|idiv[sl]?|idivr[sl]?"
    r"|sqrt|sin|cos|sincos|ptan|patan|2xm1|yl2x|yl2xp1|scale|prem|prem1|rndint|xtract|abs|chs"
    r"|com[slp]?|compp|ucom[p]?|ucompp|comi[p]?|ucomi[p]?|icomp?|tst|xam"
    r"|init|ninit|ldcw|stcw|nstcw|stsw|nstsw)"
    # ARM64 / AArch64 scalar FP & ASIMD FP math, FMA, compare, select, conversion
    r"|f(?:add|addp|sub|mul|mulx|neg|abs|div|sqrt|madd|msub|nmadd|nmsub|mla|mls"
    r"|max|maxnm|maxp|maxnmp|maxv|maxnmv|min|minnm|minp|minnmp|minv|minnmv"
    r"|cmp|cmpe|ccmp|ccmpe|cmeq|cmge|cmgt|cmle|cmlt|acge|acgt|csel"
    r"|recpe|recps|recpx|rsqrte|rsqrts|rint[aimnpxz]?)"
    r"|fcvt[a-z0-9]*"
    r"|[su]cvtf"
    r")$"
)

SSE_DATA_MOVE_RE = re.compile(r"^(?:v?mov[au]p[sd]|v?movhlps|v?movlhps|v?movsd|v?movss|v?xorp[sd]|v?andn?p[sd]|v?orp[sd])$")


def extract_mnemonic(disasm_line: str) -> str:
    """
    Extracts the instruction mnemonic from an `objdump -d` line:
      - x86_64: `   14a20:\xf2 0f 58 c1          \taddsd  %xmm1,%xmm0` -> `addsd`
      - ARM64 : `   104a8:\t1e622800 \tfadd\td0, d0, d2`               -> `fadd`
    Ignores section headers, symbol labels, and raw data words.
    """
    parts = disasm_line.split("\t")
    if len(parts) < 3:
        return ""
    # On x86_64 parts[2] is `mnemonic args`; on aarch64 parts[2] is `mnemonic` and parts[3] is `args`
    ins_col = parts[2].strip()
    if not ins_col:
        return ""
    toks = ins_col.split()
    # Skip x86 prefixes (`lock`, `rep`, `repz`, `repnz`, `data16`, `cs`, `ds`, `fs`, `gs`)
    idx = 0
    while idx < len(toks) - 1 and toks[idx] in ("lock", "rep", "repe", "repz", "repne", "repnz", "data16", "rex.W"):
        idx += 1
    mnem = toks[idx].lower()
    # Strip AArch64 condition suffixes on `fccmp.eq` if any dot suffix appears
    if "." in mnem and not mnem.startswith("."):
        mnem = mnem.split(".", 1)[0]
    return mnem


def scan_disassembly_text(txt: str) -> Tuple[int, List[Tuple[int, str, str]], int]:
    lines = txt.splitlines()
    fp_hits: List[Tuple[int, str, str]] = []
    move_count = 0
    for lineno, ln in enumerate(lines, 1):
        mnem = extract_mnemonic(ln)
        if not mnem:
            continue
        if FP_MNEMONIC_RE.match(mnem):
            fp_hits.append((lineno, mnem, ln.strip()))
        elif SSE_DATA_MOVE_RE.match(mnem):
            move_count += 1
    return len(lines), fp_hits, move_count


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Float full-ELF disassembly gate for arkond")
    ap.add_argument(
        "disasm_path",
        nargs="?",
        default="/tmp/arkond_full.disasm",
        help="Path to `objdump -d` output file (default: /tmp/arkond_full.disasm)",
    )
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    args = ap.parse_args(argv)

    p = pathlib.Path(args.disasm_path)
    txt = p.read_text(encoding="utf-8", errors="replace")
    total_lines, fp_hits, move_count = scan_disassembly_text(txt)

    print(
        f"disassembly: {p.name} | lines: {total_lines} | "
        f"FP arithmetic/convert instructions: {len(fp_hits)} | "
        f"128-bit memcpy/memset data-move idioms (allowed): {move_count}"
    )

    if args.json_out:
        rep = {
            "disasm_file": str(p),
            "disassembly_lines": total_lines,
            "fp_instruction_count": len(fp_hits),
            "sse_data_move_idioms_allowed": move_count,
            "passed": len(fp_hits) == 0,
            "sample_fp_hits": [
                {"line": ln_no, "mnemonic": mn, "text": s} for ln_no, mn, s in fp_hits[:20]
            ],
        }
        pathlib.Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if fp_hits:
        for ln_no, mn, s in fp_hits[:15]:
            print(f"  FORBIDDEN FP [{mn}] at line {ln_no}: {s}")
        return 1

    print("ZERO-FLOAT FULL-ELF GATE PASSED (0 FP instructions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
