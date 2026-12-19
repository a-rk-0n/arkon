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
    # x86_64 int <-> float and float <-> double conversions (including GNU AT&T `l`/`q` size suffixes, e.g. `cvtsi2sdq`)
    r"|v?cvt(?:t?ps2dq|t?pd2dq|dq2ps|dq2pd|t?ps2pi|t?pd2pi|pi2ps|pi2pd|ps2pd|pd2ps"
    r"|s[sd]2si|t?s[sd]2si|si2s[sd]|s[sd]2s[sd]|ph2ps|ps2ph|qq2p[sd]|uqq2p[sd]"
    r"|t?p[sd]2u?qq|t?p[sd]2udq|udq2p[sd]|usi2s[sd]|t?s[sd]2usi)[lq]?"
    # x86 x87 FPU instructions (including constant loads `fldz`/`fld1`/`fldpi`/`fldl2*` and AT&T suffixes)
    r"|f(?:ld[slt]?|ldz|ld1|ldpi|ldl2[et]|ldlg2|ldln2|st[sl]?|stp[slt]?|ild[slq]?|ist[sl]?|istp[slq]?|bstp|bld"
    r"|add[slp]?|iadd[sl]?|sub[slp]?|subr[slp]?|isub[sl]?|isubr[sl]?"
    r"|mul[slp]?|imul[sl]?|div[slp]?|divr[slp]?|idiv[sl]?|idivr[sl]?"
    r"|sqrt|sin|cos|sincos|ptan|patan|2xm1|yl2x|yl2xp1|scale|prem|prem1|rndint|xtract|abs|chs"
    r"|com[slp]?|compp|ucom[p]?|ucompp|comi[p]?|ucomi[p]?|icomp?|tst|xam|xch"
    r"|init|ninit|ldcw|stcw|nstcw|stsw|nstsw|clex|nclex|wait|free|decstp|incstp)"
    # ARM64 / AArch64 scalar FP & ASIMD FP math, FMA, compare, select, conversion
    # Note: `fmov` is classified operand-sensitively below per ARMv8-A Manual C7.2.132, C7.2.133 & C7.2.134:
    #   - `FMOV (immediate)` (`fmov d0, #1.0e+00`, `fmov v0.4s, #2.0e+00`) synthesizes an IEEE-754 float -> FORBIDDEN FP;
    #   - `FMOV (general)` (`fmov x6, d0`) & `FMOV (register)` (`fmov d1, d0`) copy raw 32/64-bit integer/ASIMD lanes
    #     without conversion and without touching `FPCR`/`FPSR` (exact ARM64 counterparts of x86_64 `movq`/`movsd`/`movaps`) -> data-move idiom.
    r"|f(?:add|addp|sub|mul|mulx|neg|abs|div|sqrt|madd|msub|nmadd|nmsub|mla|mls"
    r"|max|maxnm|maxp|maxnmp|maxv|maxnmv|min|minnm|minp|minnmp|minv|minnmv"
    r"|cmp|cmpe|ccmp|ccmpe|cmeq|cmge|cmgt|cmle|cmlt|acge|acgt|csel"
    r"|recpe|recps|recpx|rsqrte|rsqrts|rint[aimnpxz]?)"
    r"|fcvt[a-z0-9]*"
    r"|fjcvtzs"
    r"|[su]cvtf"
    r")$"
)

SSE_DATA_MOVE_RE = re.compile(r"^(?:v?mov[au]p[sd]|v?movhlps|v?movlhps|v?movsd|v?movss|v?xorp[sd]|v?andn?p[sd]|v?orp[sd])$")


def extract_mnemonic_and_args(disasm_line: str) -> Tuple[str, str]:
    """
    Extracts `(mnemonic, operands)` from an `objdump -d` line:
      - x86_64: `   14a20:\tf2 0f 58 c1          \taddsd  %xmm1,%xmm0` -> `("addsd", "%xmm1,%xmm0")`
      - ARM64 : `   104a8:\t1e622800 \tfadd\td0, d0, d2`               -> `("fadd", "d0, d0, d2")`
    Ignores section headers, symbol labels, and raw data words.
    """
    parts = disasm_line.split("\t")
    if len(parts) < 3:
        return "", ""
    # On x86_64 parts[2] is `mnemonic args`; on aarch64 parts[2] is `mnemonic` and parts[3] is `args`
    ins_col = parts[2].strip()
    if not ins_col:
        return "", ""
    toks = ins_col.split()
    # Skip x86 prefixes (`lock`, `rep`, `repz`, `repnz`, `data16`, `rex.W`)
    idx = 0
    while idx < len(toks) - 1 and toks[idx] in ("lock", "rep", "repe", "repz", "repne", "repnz", "data16", "rex.W"):
        idx += 1
    mnem = toks[idx].lower()
    inline_args = " ".join(toks[idx + 1 :]).strip()
    tab_args = parts[3].split("//", 1)[0].split(";", 1)[0].strip() if len(parts) >= 4 else ""
    args_s = (tab_args if tab_args else inline_args).lower()
    # Strip AArch64 condition suffixes on `fccmp.eq` if any dot suffix appears
    if "." in mnem and not mnem.startswith("."):
        mnem = mnem.split(".", 1)[0]
    return mnem, args_s


def extract_mnemonic(disasm_line: str) -> str:
    return extract_mnemonic_and_args(disasm_line)[0]


def scan_disassembly_text(txt: str) -> Tuple[int, List[Tuple[int, str, str]], int]:
    lines = txt.splitlines()
    fp_hits: List[Tuple[int, str, str]] = []
    move_count = 0
    for lineno, ln in enumerate(lines, 1):
        mnem, args_s = extract_mnemonic_and_args(ln)
        if not mnem:
            continue
        if mnem == "fmov":
            if "#" in args_s:
                fp_hits.append((lineno, mnem, ln.strip()))
            else:
                move_count += 1
        elif FP_MNEMONIC_RE.match(mnem):
            fp_hits.append((lineno, mnem, ln.strip()))
        elif SSE_DATA_MOVE_RE.match(mnem):
            move_count += 1
    return len(lines), fp_hits, move_count


def run_gate_self_test() -> None:
    must_catch = [
        "   14a20:\tf2 0f 58 c1          \taddsd  %xmm1,%xmm0",
        "   14a24:\tf2 48 0f 2a c0       \tcvtsi2sdq %rax,%xmm0",
        "   14a29:\tf2 0f 2a c0          \tcvtsi2sdl %eax,%xmm0",
        "   14a2d:\tc4 e1 fb 2c c0       \tvcvttsd2siq %xmm0,%rax",
        "   14a32:\t66 0f 2e c1          \tucomisd %xmm1,%xmm0",
        "   14a36:\td9 ee                \tfldz",
        "   14a38:\td9 e8                \tfld1",
        "   104a8:\t1e622800 \tfadd\td0, d0, d2",
        "   104ac:\t1e6e1000 \tfmov\td0, #1.000000000000000000e+00",
        "   104b0:\t9e620000 \tscvtf\td0, x0",
    ]
    must_allow = [
        "   11000:\t48 01 d8             \tadd    %rbx,%rax",
        "   11003:\t48 0f af c3          \timul   %rbx,%rax",
        "   11007:\t0f 10 07             \tmovups (%rdi),%xmm0",
        "   1100a:\tc4 e2 7d 04 c1       \tvpmaddubsw %ymm1,%ymm0,%ymm0",
        "   20000:\t4e819400 \tsdot\tv0.4s, v0.16b, v1.16b",
        "   20004:\t4ea19800 \tadd\tv0.4s, v0.4s, v1.4s",
        "   25cc:\t9e660006 \tfmov\tx6, d0",
        "   25d0:\t1e604020 \tfmov\td0, d1",
    ]
    _, hits, _ = scan_disassembly_text("\n".join(must_catch))
    if len(hits) != len(must_catch):
        caught = {h[1] for h in hits}
        raise AssertionError(f"Gate self-test missed FP mnemonics! caught={caught} expected={len(must_catch)}")
    _, false_pos, moves = scan_disassembly_text("\n".join(must_allow))
    if false_pos or moves != 3:
        raise AssertionError(f"Gate self-test false positive={false_pos} moves={moves}")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Float full-ELF disassembly gate for arkond")
    ap.add_argument(
        "disasm_path",
        nargs="?",
        default="/tmp/arkond_full.disasm",
        help="Path to `objdump -d` output file (default: /tmp/arkond_full.disasm)",
    )
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    ap.add_argument("--self-test", action="store_true", help="Run built-in AT&T/ARM64 mnemonic self-test")
    args = ap.parse_args(argv)
    if args.self_test:
        run_gate_self_test()
        print("ZERO-FLOAT GATE REGEX SELF-TEST PASSED (10/10 FP caught, 0/8 integer false positives)")
        return 0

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
