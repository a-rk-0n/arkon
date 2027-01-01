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
import subprocess
import sys
from typing import Any, Dict, List, Set, Tuple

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
    # RISC-V 64 (`RV64F` / `RV64D` / `Zfh` / `RVC-FP` / `RVV 1.0` vector FP) loads, stores, moves, math, compares, CSRs
    r"|fl[wdhq]"
    r"|fs[wdhq]"
    r"|c\.fl(?:d|dsp|w|wsp)"
    r"|c\.fs(?:d|dsp|w|wsp)"
    r"|fmv"
    r"|fsgnj(?:n|x)?"
    r"|f(?:eq|lt|le|gt|ge|class)"
    r"|f(?:rcsr|scsr|rrm|srm|srmi|rflags|sflags|sflagsi)"
    r"|vf[a-z0-9_]*"
    r"|vmf[a-z0-9_]*"
    r")$"
)

SSE_DATA_MOVE_RE = re.compile(r"^(?:v?mov[au]p[sd]|v?movhlps|v?movlhps|v?movsd|v?movss|v?xorp[sd]|v?andn?p[sd]|v?orp[sd])$")

# ==============================================================================
# Strict Positive-Allowlist for `0-MUL` Kernels (Default-DENY! `AGENTS.md` #6/#7)
# ==============================================================================
# Every single instruction inside an audited `0-MUL` kernel MUST be an explicitly
# whitelisted pure-integer / shift / bitwise / load-store / branch / frame opcode.
# ZERO `mul`/`imul`/`madd`/`msub`/`smull`/`umull`/`pmul*`/`pmadd*`/`sdot` and ZERO FP!
ARM64_ZERO_MUL_POSITIVE_ALLOWLIST: Set[str] = {
    "add", "adds", "sub", "subs", "neg", "negs", "adc", "adcs", "sbc", "sbcs", "ngc", "ngcs",
    "lsl", "lsr", "asr", "ror", "lslv", "lsrv", "asrv", "rorv", "extr",
    "sbfm", "ubfm", "bfm", "sbfiz", "ubfiz", "sbfx", "ubfx", "bfi", "bfxil",
    "sxtb", "sxth", "sxtw", "uxtb", "uxth", "uxtw",
    "cls", "clz", "rbit", "rev", "rev16", "rev32", "rev64", "cnt",
    "and", "ands", "orr", "orn", "eor", "eon", "bic", "bics", "mvn", "tst",
    "mov", "movz", "movn", "movk",
    "cmp", "cmn", "ccmp", "ccmn", "csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg",
    "adr", "adrp",
    "ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw",
    "ldur", "ldurb", "ldurh", "ldursb", "ldursh", "ldursw",
    "ldp", "ldnp", "ld1", "ld1r", "ld2", "ld2r", "ld3", "ld3r", "ld4", "ld4r",
    "str", "strb", "strh", "stur", "sturb", "sturh",
    "stp", "stnp", "st1", "st2", "st3", "st4", "prfm", "prfum",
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
    "b", "beq", "bne", "blt", "ble", "bgt", "bge", "bhi", "bls", "bhs", "blo",
    "bcs", "bcc", "bmi", "bpl", "bvs", "bvc", "bal",
    "bl", "br", "blr", "ret", "cbz", "cbnz", "tbz", "tbnz",
    "nop", "hint", "bti", "paciasp", "autiasp", "pacibsp", "autibsp", "dmb", "dsb", "isb",
}

X86_64_ZERO_MUL_POSITIVE_ALLOWLIST: Set[str] = {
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
    "add", "addb", "addw", "addl", "addq", "adc", "adcl", "adcq",
    "sub", "subb", "subw", "subl", "subq", "sbb", "sbbl", "sbbq",
    "inc", "incb", "incw", "incl", "incq", "dec", "decb", "decw", "decl", "decq",
    "neg", "negb", "negw", "negl", "negq",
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
    "cmp", "cmpb", "cmpw", "cmpl", "cmpq", "test", "testb", "testw", "testl", "testq",
    "sete", "setne", "setz", "setnz", "setl", "setle", "setg", "setge",
    "setb", "setbe", "seta", "setae", "sets", "setns",
    "jmp", "jmpq", "je", "jne", "jz", "jnz", "jl", "jle", "jg", "jge",
    "jb", "jbe", "ja", "jae", "js", "jns", "jo", "jno", "jp", "jnp", "jrcxz", "jecxz",
    "call", "callq", "ret", "retq", "nop", "nopl", "nopw", "endbr64", "pause", "lfence", "sfence", "mfence",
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
}

RISCV64_ZERO_MUL_POSITIVE_ALLOWLIST: Set[str] = {
    # RV64I / Zba / Zbb pure-integer GP arithmetic, shifts & bitops (ZERO `mul*`, `div*`, `rem*`!)
    "add", "addi", "addw", "addiw", "sub", "subw", "neg", "negw", "lui", "auipc",
    "sll", "slli", "sllw", "slliw", "srl", "srli", "srlw", "srliw", "sra", "srai", "sraw", "sraiw",
    "sh1add", "sh2add", "sh3add",
    "and", "andi", "or", "ori", "xor", "xori", "not", "andn", "orn", "xnor",
    "slt", "slti", "sltu", "sltiu", "seqz", "snez", "sltz", "sgtz",
    "sext", "zext", "clz", "clzw", "ctz", "ctzw", "cpop", "cpopw",
    "min", "minu", "max", "maxu", "rev8", "orc", "rol", "rolw", "ror", "rori", "rorw", "roriw",
    "li", "mv", "la", "lla",
    # RV64I GP loads & stores
    "lb", "lbu", "lh", "lhu", "lw", "lwu", "ld",
    "sb", "sh", "sw", "sd",
    # RV64I branches, jumps, fences & hints
    "beq", "bne", "blt", "bge", "bltu", "bgeu", "bgt", "ble", "bgtu", "bleu",
    "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
    "j", "jal", "jr", "jalr", "call", "tail", "ret", "nop", "fence", "pause",
    # RVC compressed pure-integer aliases (ZERO `c.mul`, `c.fld*`, `c.fsd*`, `c.flw*`, `c.fsw*`!)
    "c.add", "c.addi", "c.addi16sp", "c.addi4spn", "c.addw", "c.addiw", "c.sub", "c.subw",
    "c.and", "c.andi", "c.or", "c.xor", "c.mv", "c.li", "c.lui", "c.slli", "c.srli", "c.srai",
    "c.lw", "c.ld", "c.lwsp", "c.ldsp", "c.sw", "c.sd", "c.swsp", "c.sdsp", "c.lbu", "c.lhu", "c.lh", "c.sb", "c.sh",
    "c.zext", "c.sext", "c.not",
    "c.j", "c.jr", "c.jalr", "c.beqz", "c.bnez", "c.nop",
    # Ratified RVV 1.0 pure-integer `0-MUL` vector opcodes (ZERO `vmul*`, `vwmul*`, `vmacc*`, `vmadd*`, `vdiv*`, `vf*`, `vmf*`!)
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
}

_ARM64_COND_BASES: Set[str] = {
    "b", "csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "ccmp", "ccmn",
}
_ARM64_COND_CODES: Set[str] = {
    "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
}
_MSVC_ARM64_INS_RE = re.compile(r"^\s*([0-9A-Fa-f]{8,16}):\s+([0-9A-Fa-f]{8})\s+([A-Za-z0-9_.]+)(?:\s+(.*))?$")


def audit_zero_mul_positive_allowlist(
    txt: str,
    arch: str,
    required_kernels: List[str],
) -> Dict[str, Any]:
    """
    Default-DENY Positive-Allowlist Opcode Auditor across `arm64-msvc`, `aarch64-gnu`, and `x86_64-gnu`.
    Every single instruction inside each `required_kernels` function MUST appear in the explicit finite
    integer/shift/bitwise/load-store/branch allowlist; ANY unlisted, `mul*`, or FP mnemonic fails!
    """
    if arch in ("auto", ""):
        if "%xmm" in txt or "%ymm" in txt or "%rax" in txt or "%rdi" in txt:
            arch = "x86_64-gnu"
        elif "elf64-littleriscv" in txt or "\tauipc\t" in txt or "\tsd\tra," in txt or "vsetivli" in txt:
            arch = "riscv64-gnu"
        elif "\t" in txt:
            arch = "aarch64-gnu"
        else:
            arch = "arm64-msvc"

    req_set = set(required_kernels)
    per_kernel: Dict[str, Dict[str, Any]] = {}
    violations: List[Dict[str, Any]] = []
    cur_fn = ""

    for lineno, raw in enumerate(txt.splitlines(), 1):
        s = raw.strip()
        if s.endswith(">:") and "<" in s:
            cur_fn = s.split("<", 1)[1].rsplit(">:", 1)[0]
            if cur_fn in req_set:
                per_kernel.setdefault(cur_fn, {"instruction_count": 0, "distinct_mnemonics": set(), "violations": []})
            continue
        if s.endswith(":") and " " not in s and "\t" not in s and not re.match(r"^[0-9A-Fa-f]{8,16}:$", s):
            lbl = s[:-1]
            # Ignore local basic-block labels (`$LN12:` in MSVC dumpbin, `.LBB0_1:` in GNU/LLVM)
            if lbl.startswith("$") or lbl.startswith("."):
                continue
            cur_fn = lbl
            if cur_fn in req_set:
                per_kernel.setdefault(cur_fn, {"instruction_count": 0, "distinct_mnemonics": set(), "violations": []})
            continue

        if cur_fn not in req_set:
            continue

        mnem, args_s = extract_mnemonic_and_args(raw)
        if not mnem:
            m = _MSVC_ARM64_INS_RE.match(raw)
            if m:
                mnem = m.group(3).lower().split(".", 1)[0]
                args_s = (m.group(4) or "").lower()
        if not mnem or mnem.startswith("."):
            continue

        per_kernel[cur_fn]["instruction_count"] += 1
        per_kernel[cur_fn]["distinct_mnemonics"].add(mnem)

        allowed = False
        if arch.startswith("x86_64"):
            allowed = mnem in X86_64_ZERO_MUL_POSITIVE_ALLOWLIST
        elif arch.startswith("riscv"):
            allowed = mnem in RISCV64_ZERO_MUL_POSITIVE_ALLOWLIST
        else:
            if mnem == "fmov":
                allowed = "#" not in args_s
            elif mnem in ARM64_ZERO_MUL_POSITIVE_ALLOWLIST:
                allowed = True
            elif len(mnem) >= 3 and mnem[:-2] in _ARM64_COND_BASES and mnem[-2:] in _ARM64_COND_CODES:
                allowed = True

        if not allowed:
            v = {"kernel": cur_fn, "line": lineno, "mnemonic": mnem, "text": s}
            per_kernel[cur_fn]["violations"].append(v)
            violations.append(v)

    missing = [k for k in required_kernels if k not in per_kernel or per_kernel[k]["instruction_count"] == 0]
    serializable_kernels = {
        k: {
            "instruction_count": info["instruction_count"],
            "distinct_mnemonics": sorted(info["distinct_mnemonics"]),
            "violation_count": len(info["violations"]),
            "positive_allowlist_passed": len(info["violations"]) == 0,
        }
        for k, info in per_kernel.items()
    }
    return {
        "arch": arch,
        "passed": len(violations) == 0 and len(missing) == 0,
        "required_kernels": required_kernels,
        "missing_kernels": missing,
        "violation_count": len(violations),
        "violations": violations[:25],
        "per_kernel": serializable_kernels,
    }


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
    # Skip x86 instruction/segment/address prefixes (`lock`, `rep*`, `data16`, `cs`, `rex*`, `bnd`, `notrack`)
    idx = 0
    while idx < len(toks) - 1:
        tl = toks[idx].lower()
        if tl in (
            "lock", "rep", "repe", "repz", "repne", "repnz",
            "data16", "data32", "addr16", "addr32",
            "cs", "ds", "es", "fs", "gs", "ss",
            "bnd", "notrack",
        ) or tl == "rex" or tl.startswith("rex."):
            idx += 1
        else:
            break
    mnem = toks[idx].lower()
    inline_args = " ".join(toks[idx + 1 :]).strip()
    tab_args = parts[3].split("//", 1)[0].split(";", 1)[0].strip() if len(parts) >= 4 else ""
    args_s = (tab_args if tab_args else inline_args).lower()
    # Strip AArch64 / RISC-V suffix dots (e.g. `fccmp.eq` -> `fccmp`, `vrgather.vv` -> `vrgather`),
    # while keeping RVC `c.<op>` prefix (`c.fld`, `c.fsd`, `c.add`, `c.zext.b` -> `c.zext`).
    if "." in mnem and not mnem.startswith("."):
        if mnem.startswith("c."):
            c_parts = mnem.split(".")
            mnem = f"c.{c_parts[1]}" if len(c_parts) >= 2 else mnem
        else:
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
        "   30000:\t02b57553 \tfadd.d\tfa0,fa0,fa1",
        "   30004:\t00053507 \tfld\tfa0,0(a0)",
        "   30008:\t6108     \tc.fld\tfa0,0(a0)",
        "   3000a:\tf2050553 \tfmv.d.x\tfa0,a0",
        "   3000e:\t02851457 \tvfadd.vv\tv8,v8,v10",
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

    # Verify Positive-Allowlist rejects `mul`/`imul`/`vpmulld`/FP/unlisted opcodes while accepting pure `0-MUL` shift+bitwise
    pa_ok = audit_zero_mul_positive_allowlist(
        "0000000000011000 <k_avx2>:\n   11000:\tc4 e2 65 46 c1\tvpsravd %ymm1,%ymm3,%ymm0\n   11005:\tc3\tretq\n",
        "x86_64-gnu",
        ["k_avx2"],
    )
    assert pa_ok["passed"], f"Positive allowlist rejected valid AVX2 kernel: {pa_ok}"
    for bad in (
        "   11000:\t48 0f af c3\timul %rbx,%rax",
        "   11000:\tc4 e2 7d 40 c1\tvpmulld %ymm1,%ymm0,%ymm0",
        "   11000:\tf2 0f 58 c1\taddsd %xmm1,%xmm0",
        "   11000:\t0f 0b\tud2_unlisted",
    ):
        r_bad = audit_zero_mul_positive_allowlist(f"0000000000011000 <k_bad>:\n{bad}\n", "x86_64-gnu", ["k_bad"])
        assert not r_bad["passed"], f"Positive allowlist failed to reject: {bad}"

    pa_rv_ok = audit_zero_mul_positive_allowlist(
        "0000000000031000 <k_rvv>:\n   31000:\tcd087057\tvsetivli\tzero,16,e16,m2,ta,ma\n   31004:\t32308357\tvrgather.vv\tv6,v3,v1\n   31008:\td2686857\tvwaddu.wv\tv16,v16,v6\n   3100c:\t8082\tret\n",
        "riscv64-gnu",
        ["k_rvv"],
    )
    assert pa_rv_ok["passed"], f"Positive allowlist rejected valid RVV 1.0 0-MUL kernel: {pa_rv_ok}"
    for bad_rv in (
        "   31000:\t02b50533\tmul\ta0,a0,a1",
        "   31000:\t96a5a457\tvmul.vv\tv8,v10,v10",
        "   31000:\t02b57553\tfadd.d\tfa0,fa0,fa1",
        "   31000:\t02851457\tvfadd.vv\tv8,v8,v10",
    ):
        r_bad_rv = audit_zero_mul_positive_allowlist(f"0000000000031000 <k_bad_rv>:\n{bad_rv}\n", "riscv64-gnu", ["k_bad_rv"])
        assert not r_bad_rv["passed"], f"Positive allowlist failed to reject RISC-V: {bad_rv}"


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Float full-ELF disassembly gate for arkond")
    ap.add_argument(
        "disasm_path",
        nargs="?",
        default="/tmp/arkond_full.disasm",
        help="Path to `objdump -d` output file or ELF/.o binary when `--objdump` is given",
    )
    ap.add_argument("--objdump", default="", help="Optional objdump executable to disassemble an ELF/.o binary directly")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    ap.add_argument("--arch", default="auto", help="Disassembly architecture (auto|arm64-msvc|aarch64-gnu|x86_64-gnu|riscv64-gnu)")
    ap.add_argument("--require-0mul-kernels", default="", help="Comma-separated 0-MUL kernel symbols for strict positive-allowlist audit")
    ap.add_argument("--self-test", action="store_true", help="Run built-in AT&T/ARM64 mnemonic & positive-allowlist self-test")
    args = ap.parse_args(argv)
    if args.self_test:
        run_gate_self_test()
        print("ZERO-FLOAT & POSITIVE-ALLOWLIST 0-MUL GATE SELF-TEST PASSED")
        return 0

    p = pathlib.Path(args.disasm_path)
    raw_head = p.read_bytes()[:4]
    if args.objdump or raw_head == b"\x7fELF":
        objdump_cmd = args.objdump or "objdump"
        txt = subprocess.check_output([objdump_cmd, "-d", str(p)], text=True, errors="replace")
    else:
        txt = p.read_text(encoding="utf-8", errors="replace")
    total_lines, fp_hits, move_count = scan_disassembly_text(txt)
    req_kernels = [k.strip() for k in args.require_0mul_kernels.split(",") if k.strip()]
    allowlist_rep = (
        audit_zero_mul_positive_allowlist(txt, args.arch, req_kernels)
        if req_kernels
        else {"passed": True, "required_kernels": [], "violation_count": 0}
    )

    print(
        f"disassembly: {p.name} | lines: {total_lines} | "
        f"FP arithmetic/convert instructions: {len(fp_hits)} | "
        f"128-bit memcpy/memset data-move idioms (allowed): {move_count} | "
        f"positive-allowlist 0-MUL passed: {allowlist_rep['passed']}"
    )

    if args.json_out:
        rep = {
            "disasm_file": str(p),
            "disassembly_lines": total_lines,
            "fp_instruction_count": len(fp_hits),
            "sse_data_move_idioms_allowed": move_count,
            "positive_allowlist_0mul": allowlist_rep,
            "passed": len(fp_hits) == 0 and bool(allowlist_rep["passed"]),
            "sample_fp_hits": [
                {"line": ln_no, "mnemonic": mn, "text": s} for ln_no, mn, s in fp_hits[:20]
            ],
        }
        pathlib.Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if fp_hits or not allowlist_rep["passed"]:
        for ln_no, mn, s in fp_hits[:15]:
            print(f"  FORBIDDEN FP [{mn}] at line {ln_no}: {s}")
        for v in allowlist_rep.get("violations", [])[:15]:
            print(f"  NON-ALLOWLISTED 0-MUL OPCODE [{v['mnemonic']}] in {v['kernel']}@{v['line']}: {v['text']}")
        if allowlist_rep.get("missing_kernels"):
            print(f"  MISSING 0-MUL KERNEL SYMBOLS: {allowlist_rep['missing_kernels']}")
        return 1

    print("ZERO-FLOAT FULL-ELF GATE PASSED (0 FP instructions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
