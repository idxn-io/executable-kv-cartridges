#!/usr/bin/env python3
"""
borrIR-inspired Static LLVM IR Cartridge-Invariant & Affine-Ownership Verifier.

Validates textual LLVM IR (.ll) against static zero-libc,
bounded-execution, target-ISA, CFG-reducibility, and affine buffer ownership
invariants before lowering into `llvm2weights` / Executable KV Cartridges.

Error Codes:
  V0001  Heap allocation (@malloc/@calloc/@realloc/@free) or dynamic /
         non-entry-block `alloca`
  V0002  Implicit libc / external runtime call (@memcpy/@memset/@llvm.memcpy.*/
         @llvm.memset.*/@printf/undeclared externals; catches LoopIdiomRecognize)
  V0003  Pointer laundering (`inttoptr`, `ptrtoint`, `addrspacecast`) or
         forbidden pointer casts
  V0004  Indirect calls (`call ... %fn_ptr(...)`), `indirectbr`, `callbr`,
         or `blockaddress` dynamic dispatch
  V0005  Affine buffer ownership / aliasing violation (per-function CFG forward
         fixed-point dataflow with NLL semantics across branches & `phi` merges)
  V0006  Direct or mutual recursion (call-graph cycle) and unbounded loops
         (warning by default; error under `--strict-bounds`)
  V0007  Target ISA / opcode violation (`invoke`/`landingpad`/`resume`, `va_arg`,
         `atomicrmw`/`cmpxchg`/`fence`, inline `asm`, SIMD vectors, and
         profile-specific unsupported ops/types)
  V0008  Irreducible CFG (multiple-entry loop) or unlowered `switch`
  V0009  Syscall whitelist / ABI violation: only integer-only `@ikv_syscall`
         (4 integer args -> integer return) and `@ikv_dma_read` (1 integer
         arg -> integer return) are permitted; pointer args/returns (pointer
         escape), wrong arity, OS/exec calls (`@system`, `@popen`, `@syscall`),
         and unauthorized external `ikv_*` calls are hard-rejected

CLI:
  python3 lib/ikv_ir_verifier.py check <file.ll> \
      [--profile llvm2weights] [--strict-bounds] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Diagnostics (Rust / borrIR-style localized rendering)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DiagnosticNote:
    message: str
    line: Optional[int] = None
    col: Optional[int] = None


@dataclass
class Diagnostic:
    code: str
    severity: str  # "error" | "warning"
    message: str
    file: str
    line: int
    col: int
    source_line: str
    span_len: int = 1
    label: str = ""
    help: str = ""
    function: Optional[str] = None
    notes: List[DiagnosticNote] = field(default_factory=list)

    def format(self) -> str:
        line_str = str(self.line)
        pad = " " * len(line_str)
        out = [
            f"{self.severity}[{self.code}]: {self.message}",
            f"{pad}--> {self.file}:{self.line}:{self.col}",
            f"{pad} |",
            f"{line_str} | {self.source_line}",
        ]
        caret_offset = max(self.col - 1, 0)
        caret_len = max(self.span_len, 1)
        caret = "^" * caret_len
        lbl = f" {self.label}" if self.label else ""
        out.append(f"{pad} | {' ' * caret_offset}{caret}{lbl}")
        for note in self.notes:
            loc = f" (line {note.line})" if note.line is not None else ""
            out.append(f"{pad} = note: {note.message}{loc}")
        if self.help:
            out.append(f"{pad} = help: {self.help}")
        return "\n".join(out)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "source_line": self.source_line,
            "span_len": self.span_len,
            "label": self.label,
            "help": self.help,
            "function": self.function,
            "notes": [
                {"message": n.message, "line": n.line, "col": n.col}
                for n in self.notes
            ],
        }


@dataclass
class VerificationResult:
    file: str
    profile: str
    strict_bounds: bool
    diagnostics: List[Diagnostic] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)

    @property
    def errors(self) -> List[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> List[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def format_report(self) -> str:
        parts = [d.format() for d in self.diagnostics]
        if self.ok:
            if self.warnings:
                parts.append(
                    f"verification passed with {len(self.warnings)} warning(s) "
                    f"[{self.profile}]"
                )
            else:
                parts.append(
                    f"ok: 0 errors, 0 warnings [{self.profile}] ({self.file})"
                )
        else:
            parts.append(
                f"error: aborting due to {len(self.errors)} previous error(s)"
                + (
                    f"; {len(self.warnings)} warning(s) emitted"
                    if self.warnings
                    else ""
                )
            )
        return "\n\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "profile": self.profile,
            "strict_bounds": self.strict_bounds,
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "summary": self.summary,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Policy Tables (Profiles, Allocators, Libc, Intrinsics, ISA)
# ──────────────────────────────────────────────────────────────────────────────

VALID_PROFILES = ("llvm2weights",)

HEAP_ALLOC_FUNCS: FrozenSet[str] = frozenset({
    "malloc", "calloc", "realloc", "free", "aligned_alloc",
    "posix_memalign", "valloc", "memalign", "reallocarray",
    "_Znwm", "_Znam", "_ZdlPv", "_ZdaPv", "_ZdlPvm", "_ZdaPvm",
})

FORBIDDEN_LIBC_FUNCS: FrozenSet[str] = frozenset({
    "memcpy", "memset", "memmove", "memcmp", "bzero", "bcmp",
    "strlen", "strnlen", "strcpy", "strncpy", "strcat", "strcmp", "strncmp",
    "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf",
    "puts", "fputs", "putchar", "scanf", "sscanf", "fscanf",
    "fopen", "fclose", "fread", "fwrite", "fflush",
    "exit", "_exit", "abort", "__assert_fail", "__stack_chk_fail",
    "qsort", "bsearch", "getenv", "rand", "srand",
})

ALLOWED_SYSCALL_FUNCS: FrozenSet[str] = frozenset({
    "ikv_syscall",
    "ikv_dma_read",
})

ALLOWED_SYSCALL_ARITY: Dict[str, int] = {
    "ikv_syscall": 4,   # (int nr, int a0, int a1, int a2) -> int
    "ikv_dma_read": 1,  # (int idx) -> int
}

FORBIDDEN_SYSCALL_FUNCS: FrozenSet[str] = frozenset({
    "system", "popen", "syscall",
    "execve", "execl", "execlp", "execle", "execv", "execvp", "execvpe",
    "fork", "vfork", "clone", "posix_spawn", "posix_spawnp",
    "open", "openat", "creat", "read", "write", "close", "ioctl", "fcntl",
    "socket", "connect", "bind", "listen", "accept", "send", "recv", "sendto", "recvfrom",
    "mmap", "munmap", "mprotect", "brk", "sbrk", "dlopen", "dlsym",
    "kill", "ptrace", "prctl", "seccomp",
})

FORBIDDEN_INTRINSIC_PREFIXES: Tuple[str, ...] = (
    "llvm.memcpy",
    "llvm.memset",
    "llvm.memmove",
    "llvm.va_start",
    "llvm.va_end",
    "llvm.va_copy",
    "llvm.stacksave",
    "llvm.stackrestore",
    "llvm.gcroot",
    "llvm.eh.",
)

ALLOWED_INTRINSIC_PREFIXES_COMMON: Tuple[str, ...] = (
    "llvm.dbg.",
    "llvm.lifetime.start",
    "llvm.lifetime.end",
    "llvm.assume",
    "llvm.expect",
    "llvm.invariant.",
    "llvm.experimental.noalias.scope.decl",
    "llvm.abs.",
    "llvm.smin.",
    "llvm.smax.",
    "llvm.umin.",
    "llvm.umax.",
    "llvm.fshl.",
    "llvm.fshr.",
    "llvm.bitreverse.",
    "llvm.bswap.",
    "llvm.ctlz.",
    "llvm.cttz.",
    "llvm.ctpop.",
    "llvm.uadd.sat.",
    "llvm.usub.sat.",
    "llvm.sadd.sat.",
    "llvm.ssub.sat.",
)


UNIVERSAL_FORBIDDEN_OPCODES: FrozenSet[str] = frozenset({
    "invoke", "landingpad", "resume", "catchswitch", "catchpad",
    "cleanuppad", "cleanupret", "catchret",
    "va_arg",
    "atomicrmw", "cmpxchg", "fence",
})

FP_OPCODES: FrozenSet[str] = frozenset({
    "fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg",
    "sitofp", "uitofp", "fptosi", "fptoui", "fpext", "fptrunc",
})

VECTOR_OPCODES: FrozenSet[str] = frozenset({
    "insertelement", "extractelement", "shufflevector",
})

OWNERSHIP_ATTRS: FrozenSet[str] = frozenset({
    '"ikv.own"', '"borrir.own"', "ikv.own", "borrir.own",
})

EXPLICIT_CONSUME_FUNC_PREFIXES: Tuple[str, ...] = (
    "ikv_consume", "ikv_drop", "ikv_move", "borrir_move", "borrir_drop",
)


# ──────────────────────────────────────────────────────────────────────────────
# Lightweight Textual LLVM IR Parser (with Line/Column Provenance)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class IRParam:
    index: int
    name: Optional[str]  # e.g. "%0", "%dst" (None for declarations)
    raw_type: str
    is_ptr: bool
    attrs: Set[str] = field(default_factory=set)

    @property
    def is_explicit_own(self) -> bool:
        return bool(self.attrs & OWNERSHIP_ATTRS)

    @property
    def is_readonly(self) -> bool:
        return "readonly" in self.attrs

    @property
    def is_noalias(self) -> bool:
        return "noalias" in self.attrs

    @property
    def is_nocapture(self) -> bool:
        return "nocapture" in self.attrs


@dataclass
class CallArg:
    index: int
    raw_type: str
    attrs: Set[str]
    value: str  # e.g. "%buf", "0", "@g"
    is_ptr: bool

    @property
    def is_explicit_own(self) -> bool:
        return bool(self.attrs & OWNERSHIP_ATTRS)

    @property
    def is_readonly(self) -> bool:
        return "readonly" in self.attrs


@dataclass
class IRInstruction:
    line: int
    col: int
    raw_line: str
    clean: str          # comment & trailing metadata stripped
    lhs: Optional[str]  # "%x" or None
    opcode: str         # e.g. "add", "call", "alloca", "br", "switch", ...
    rhs: str            # text after "=" (or whole clean line if no lhs)
    block_label: str
    # Parsed optional fields
    call_callee: Optional[str] = None      # "@foo", "%fn", or "asm"
    call_is_indirect: bool = False
    call_is_asm: bool = False
    call_args: List[CallArg] = field(default_factory=list)
    succs: List[str] = field(default_factory=list)
    phi_incomings: List[Tuple[str, str]] = field(default_factory=list)  # (val, pred_label)


@dataclass
class IRBasicBlock:
    label: str
    index: int
    line: int
    instructions: List[IRInstruction] = field(default_factory=list)
    preds: List[str] = field(default_factory=list)
    succs: List[str] = field(default_factory=list)


@dataclass
class IRFunction:
    name: str  # without leading '@'
    line: int
    raw_header: str
    return_type: str
    params: List[IRParam] = field(default_factory=list)
    blocks: List[IRBasicBlock] = field(default_factory=list)
    block_map: Dict[str, IRBasicBlock] = field(default_factory=dict)
    is_declaration: bool = False


@dataclass
class IRModule:
    filename: str
    lines: List[str]
    functions: List[IRFunction] = field(default_factory=list)
    func_map: Dict[str, IRFunction] = field(default_factory=dict)
    declarations: Dict[str, IRFunction] = field(default_factory=dict)
    attribute_groups: Dict[str, str] = field(default_factory=dict)


def _strip_comment(line: str) -> str:
    """Strip LLVM `; ...` comment while respecting double-quoted strings."""
    in_str = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
        elif ch == ";" and not in_str:
            return line[:i]
    return line


def _strip_trailing_metadata(text: str) -> str:
    """Strip trailing `, !tbaa !4`, `, !dbg !12`, `, !llvm.loop !7` metadata."""
    # Iteratively remove trailing `, !<name> !<num>` or `, !<name> !{...}`
    while True:
        m = re.search(r",\s*![A-Za-z0-9_.-]+\s+!(?:\d+|\{[^}]*\})\s*$", text)
        if not m:
            break
        text = text[:m.start()]
    return text.strip()


def _split_top_level_commas(text: str) -> List[str]:
    """Split text by commas outside (), [], {}, <> and double quotes."""
    parts: List[str] = []
    buf: List[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_str:
            buf.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            buf.append(ch)
            continue
        if not in_str:
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(depth_paren - 1, 0)
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack = max(depth_brack - 1, 0)
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace = max(depth_brace - 1, 0)
            elif ch == "<":
                depth_angle += 1
            elif ch == ">":
                depth_angle = max(depth_angle - 1, 0)
            elif (
                ch == ","
                and depth_paren == 0
                and depth_brack == 0
                and depth_brace == 0
                and depth_angle == 0
            ):
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    escaped = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
    return -1


_PARAM_ATTR_TOKENS = {
    "zeroext", "signext", "inreg", "byval", "byref", "preallocated",
    "inalloca", "sret", "align", "noalias", "nocapture", "nofree",
    "nest", "returned", "nonnull", "dereferenceable",
    "dereferenceable_or_null", "swiftself", "swiftasync", "swifterror",
    "immarg", "noundef", "nofpclass", "alignstack", "allocalign",
    "allocptr", "readnone", "readonly", "writeonly", "writable",
    "dead_on_unwind", "range", "nneg", "disjoint",
}


def _tokenize_with_groups(s: str) -> List[str]:
    """Tokenize an LLVM param/arg segment keeping quoted strings, <...>, (...) together."""
    tokens: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        if s[i] == '"':
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                elif s[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            tokens.append(s[start:i])
        elif s[i] in "<[{":
            open_ch = s[i]
            close_ch = {"<": ">", "[": "]", "{": "}"}[open_ch]
            depth = 0
            while i < n:
                if s[i] == open_ch:
                    depth += 1
                elif s[i] == close_ch:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            # Consume trailing '*' if typed pointer to aggregate/vector
            while i < n and s[i] == "*":
                i += 1
            tokens.append(s[start:i])
        else:
            while i < n and not s[i].isspace():
                if s[i] == "(":
                    end_p = _find_matching_paren(s, i)
                    if end_p != -1:
                        i = end_p + 1
                        continue
                i += 1
            tokens.append(s[start:i])
    return tokens


def _is_ptr_type(ty: str) -> bool:
    t = ty.strip()
    return t == "ptr" or t.startswith("ptr ") or t.endswith("*") or t.startswith("ptr(")


def _parse_param_list(param_str: str, is_decl: bool = False) -> List[IRParam]:
    params: List[IRParam] = []
    if not param_str.strip():
        return params
    parts = _split_top_level_commas(param_str)
    for idx, part in enumerate(parts):
        if part == "...":
            continue
        toks = _tokenize_with_groups(part)
        if not toks:
            continue
        raw_type = toks[0]
        name: Optional[str] = None
        rest = toks[1:]
        if not is_decl and rest and (rest[-1].startswith("%") or rest[-1].startswith("@")):
            name = rest[-1]
            rest = rest[:-1]
        elif is_decl and rest and rest[-1].startswith("%"):
            name = rest[-1]
            rest = rest[:-1]
        attrs: Set[str] = set()
        for tok in rest:
            # Normalize attribute base name (e.g. align(4) or dereferenceable(64))
            base = tok.split("(")[0]
            if base in _PARAM_ATTR_TOKENS or tok in OWNERSHIP_ATTRS or tok.startswith('"'):
                attrs.add(tok)
                if base != tok:
                    attrs.add(base)
        # Handle `align 4` where `4` is separate token; already ignored nicely.
        # Also detect `ptr addrspace(N)`
        if raw_type == "ptr" and rest and rest[0].startswith("addrspace("):
            raw_type = f"ptr {rest[0]}"
        params.append(IRParam(
            index=idx,
            name=name,
            raw_type=raw_type,
            is_ptr=_is_ptr_type(raw_type),
            attrs=attrs,
        ))
    return params


def _parse_call_args(args_str: str) -> List[CallArg]:
    args: List[CallArg] = []
    if not args_str.strip():
        return args
    parts = _split_top_level_commas(args_str)
    for idx, part in enumerate(parts):
        toks = _tokenize_with_groups(part)
        if not toks:
            continue
        raw_type = toks[0]
        if raw_type == "metadata":
            continue
        # Handle inline expressions like `inttoptr (i64 4096 to ptr)` or `getelementptr (...)`
        val = toks[-1] if len(toks) >= 2 else ""
        mid = toks[1:-1] if len(toks) >= 2 else []
        # If inline const expr like `inttoptr (...)` was split into `inttoptr` and `(...)`
        if len(toks) >= 3 and toks[-2] in ("inttoptr", "ptrtoint", "bitcast", "getelementptr", "addrspacecast"):
            val = f"{toks[-2]} {toks[-1]}"
            mid = toks[1:-2]
        attrs: Set[str] = set()
        for tok in mid:
            base = tok.split("(")[0]
            if base in _PARAM_ATTR_TOKENS or tok in OWNERSHIP_ATTRS or tok.startswith('"'):
                attrs.add(tok)
                if base != tok:
                    attrs.add(base)
        args.append(CallArg(
            index=idx,
            raw_type=raw_type,
            attrs=attrs,
            value=val,
            is_ptr=_is_ptr_type(raw_type),
        ))
    return args


def _parse_call_details(rhs: str) -> Tuple[Optional[str], bool, bool, List[CallArg]]:
    """
    Extract (callee, is_indirect, is_asm, args) from a `call`/`invoke` RHS.
    """
    # Check inline asm
    if re.search(r"\basm\b", rhs):
        return ("asm", False, True, [])
    # Find the callee right before the argument list '('
    # Pattern: ... (@callee_name | %callee_reg | inttoptr (...)) (args...)
    # Find callee token (`@[^\s(]+` or `%[^\s(]+`) followed by `(`
    # Skip any function-type signature `(...)` preceding the callee.
    m_callee = None
    # Match last `@name(` or `%name(` that is followed by balanced args
    for m in re.finditer(r"([@%](?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*\(", rhs):
        # Ensure this isn't inside a preceding `(...)` or `inttoptr (...)`
        prefix = rhs[:m.start()]
        if prefix.count("(") == prefix.count(")"):
            m_callee = m
            break
    if m_callee is not None:
        callee = m_callee.group(1)
        paren_idx = rhs.find("(", m_callee.start())
        end_paren = _find_matching_paren(rhs, paren_idx)
        args_str = rhs[paren_idx + 1:end_paren] if end_paren != -1 else ""
        is_indirect = callee.startswith("%")
        return (callee, is_indirect, False, _parse_call_args(args_str))
    # Fallback: indirect call via constant expression e.g. `call void inttoptr (...) (...)`
    if "inttoptr" in rhs:
        return ("<inttoptr>", True, False, [])
    return (None, False, False, [])


def _extract_label_refs(text: str) -> List[str]:
    """Extract target block names from `label %foo` occurrences."""
    return [m.group(1) for m in re.finditer(r"\blabel\s+%([A-Za-z0-9_.-]+|\"[^\"]+\")", text)]


def _extract_phi_incomings(rhs: str) -> List[Tuple[str, str]]:
    """Extract [(val, pred_label), ...] from `phi <ty> [ val, %bb ], ...`."""
    out: List[Tuple[str, str]] = []
    for m in re.finditer(r"\[\s*([^,\]]+?)\s*,\s*%([A-Za-z0-9_.-]+|\"[^\"]+\")\s*\]", rhs):
        out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def _first_non_ws_col(raw_line: str) -> int:
    return len(raw_line) - len(raw_line.lstrip(" \t")) + 1


def parse_llvm_ir(ir_text: str, filename: str = "<input>") -> IRModule:
    """Parse textual LLVM IR into an IRModule with exact line/column metadata."""
    lines = ir_text.splitlines()
    mod = IRModule(filename=filename, lines=lines)

    cur_fn: Optional[IRFunction] = None
    cur_bb: Optional[IRBasicBlock] = None
    in_switch_instr: Optional[IRInstruction] = None

    idx = 0
    n = len(lines)
    while idx < n:
        lineno = idx + 1
        raw = lines[idx]
        no_comment = _strip_comment(raw).rstrip()
        stripped = no_comment.strip()
        idx += 1

        if not stripped:
            continue

        # Attribute group definitions: `attributes #0 = { ... }`
        if stripped.startswith("attributes "):
            m_attr = re.match(r"attributes\s+(#\d+)\s*=\s*(.*)", stripped)
            if m_attr:
                mod.attribute_groups[m_attr.group(1)] = m_attr.group(2).strip()
            continue

        # Metadata / module header lines outside functions
        if cur_fn is None:
            if stripped.startswith("declare "):
                m_decl = re.match(
                    r"declare\s+(.*?)\s*@([A-Za-z0-9_.$-]+|\"[^\"]+\")\s*\(",
                    stripped,
                )
                if m_decl:
                    fn_name = m_decl.group(2).strip('"')
                    open_p = stripped.find("(", m_decl.start(2))
                    close_p = _find_matching_paren(stripped, open_p)
                    param_str = stripped[open_p + 1:close_p] if close_p != -1 else ""
                    decl = IRFunction(
                        name=fn_name,
                        line=lineno,
                        raw_header=raw,
                        return_type=m_decl.group(1).strip(),
                        params=_parse_param_list(param_str, is_decl=True),
                        is_declaration=True,
                    )
                    mod.declarations[fn_name] = decl
                continue

            if stripped.startswith("define "):
                # Handle multi-line define headers if '{' is on a subsequent line
                header_clean = stripped
                while "{" not in header_clean and idx < n:
                    next_s = _strip_comment(lines[idx]).strip()
                    header_clean += " " + next_s
                    idx += 1
                m_def = re.match(
                    r"define\s+(.*?)\s*@([A-Za-z0-9_.$-]+|\"[^\"]+\")\s*\(",
                    header_clean,
                )
                if m_def:
                    fn_name = m_def.group(2).strip('"')
                    open_p = header_clean.find("(", m_def.start(2))
                    close_p = _find_matching_paren(header_clean, open_p)
                    param_str = header_clean[open_p + 1:close_p] if close_p != -1 else ""
                    params = _parse_param_list(param_str, is_decl=False)
                    cur_fn = IRFunction(
                        name=fn_name,
                        line=lineno,
                        raw_header=raw,
                        return_type=m_def.group(1).strip(),
                        params=params,
                        is_declaration=False,
                    )
                    mod.functions.append(cur_fn)
                    mod.func_map[fn_name] = cur_fn
                    cur_bb = None
                    in_switch_instr = None
                continue
            continue

        # Inside a function body
        if stripped == "}":
            _finalize_function_cfg(cur_fn)
            cur_fn = None
            cur_bb = None
            in_switch_instr = None
            continue

        # Continuation lines of a multi-line `switch` table
        if in_switch_instr is not None:
            in_switch_instr.succs.extend(_extract_label_refs(stripped))
            if "]" in stripped:
                in_switch_instr = None
            continue

        # Basic block label: e.g. `entry:`, `4:`, `loop.header:`, `"bb":`
        m_label = re.match(r'^([A-Za-z0-9_.-]+|"[^"]+"):\s*$', stripped)
        if m_label:
            lbl = m_label.group(1).strip('"')
            cur_bb = IRBasicBlock(label=lbl, index=len(cur_fn.blocks), line=lineno)
            cur_fn.blocks.append(cur_bb)
            cur_fn.block_map[lbl] = cur_bb
            continue

        # Instruction in an unlabeled entry block (common in Clang output!)
        if cur_bb is None:
            # Compute LLVM's implicit entry block label:
            # If all params are unnamed/numbered (%0, %1, ...), implicit label is str(len(params)).
            unnamed_count = sum(
                1 for p in cur_fn.params
                if p.name is None or re.fullmatch(r"%\d+", p.name)
            )
            implicit_lbl = (
                str(unnamed_count)
                if unnamed_count == len(cur_fn.params)
                else "entry"
            )
            cur_bb = IRBasicBlock(label=implicit_lbl, index=0, line=lineno)
            cur_fn.blocks.append(cur_bb)
            cur_fn.block_map[implicit_lbl] = cur_bb

        clean = _strip_trailing_metadata(stripped)
        col = _first_non_ws_col(raw)

        lhs: Optional[str] = None
        rhs = clean
        m_assign = re.match(r"^(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*=\s*(.+)$", clean)
        if m_assign:
            lhs = m_assign.group(1)
            rhs = m_assign.group(2).strip()

        # Determine opcode (handle `tail call`, `musttail call`, `notail call`)
        rhs_tokens = rhs.split()
        if not rhs_tokens:
            continue
        opcode = rhs_tokens[0]
        if opcode in ("tail", "musttail", "notail") and len(rhs_tokens) >= 2 and rhs_tokens[1] == "call":
            opcode = "call"

        instr = IRInstruction(
            line=lineno,
            col=col,
            raw_line=raw,
            clean=clean,
            lhs=lhs,
            opcode=opcode,
            rhs=rhs,
            block_label=cur_bb.label,
        )

        if opcode in ("call", "invoke"):
            callee, is_ind, is_asm, args = _parse_call_details(rhs)
            instr.call_callee = callee
            instr.call_is_indirect = is_ind
            instr.call_is_asm = is_asm
            instr.call_args = args
            if opcode == "invoke":
                instr.succs = _extract_label_refs(rhs)
        elif opcode == "br":
            instr.succs = _extract_label_refs(rhs)
        elif opcode == "switch":
            instr.succs = _extract_label_refs(rhs)
            if "[" in rhs and "]" not in rhs:
                in_switch_instr = instr
        elif opcode == "indirectbr":
            instr.succs = _extract_label_refs(rhs)
        elif opcode == "callbr":
            instr.succs = _extract_label_refs(rhs)
        elif opcode == "phi":
            instr.phi_incomings = _extract_phi_incomings(rhs)

        cur_bb.instructions.append(instr)

    if cur_fn is not None:
        _finalize_function_cfg(cur_fn)

    return mod


def _finalize_function_cfg(fn: IRFunction) -> None:
    """Populate succs/preds edges for all basic blocks in a function."""
    for bb in fn.blocks:
        bb.succs = []
        bb.preds = []
    for bb in fn.blocks:
        if not bb.instructions:
            continue
        # Collect targets from terminator(s)
        seen: Set[str] = set()
        for ins in bb.instructions:
            if ins.succs:
                for tgt in ins.succs:
                    if tgt in fn.block_map and tgt not in seen:
                        bb.succs.append(tgt)
                        seen.add(tgt)
    for bb in fn.blocks:
        for tgt in bb.succs:
            fn.block_map[tgt].preds.append(bb.label)


# ──────────────────────────────────────────────────────────────────────────────
# CFG Utilities (Reachability, Dominators, Natural Loops, Reducibility)
# ──────────────────────────────────────────────────────────────────────────────

def compute_reachable_blocks(fn: IRFunction) -> List[str]:
    if not fn.blocks:
        return []
    entry = fn.blocks[0].label
    visited: List[str] = []
    seen: Set[str] = {entry}
    q: deque[str] = deque([entry])
    while q:
        u = q.popleft()
        visited.append(u)
        for v in fn.block_map[u].succs:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return visited


def compute_dominators(fn: IRFunction, reachable: Sequence[str]) -> Dict[str, Set[str]]:
    if not reachable:
        return {}
    entry = reachable[0]
    all_nodes = set(reachable)
    dom: Dict[str, Set[str]] = {b: set(all_nodes) for b in reachable}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for b in reachable[1:]:
            preds = [p for p in fn.block_map[b].preds if p in all_nodes]
            if not preds:
                new_dom = {b}
            else:
                inter = set(dom[preds[0]])
                for p in preds[1:]:
                    inter &= dom[p]
                new_dom = inter | {b}
            if new_dom != dom[b]:
                dom[b] = new_dom
                changed = True
    return dom


def find_back_edges(
    fn: IRFunction,
    reachable: Sequence[str],
    dom: Dict[str, Set[str]],
) -> List[Tuple[str, str]]:
    """Return all CFG back-edges (u -> h) where header h dominates u."""
    reach_set = set(reachable)
    back_edges: List[Tuple[str, str]] = []
    for u in reachable:
        for v in fn.block_map[u].succs:
            if v in reach_set and v in dom.get(u, set()):
                back_edges.append((u, v))
    return back_edges


def natural_loop_body(fn: IRFunction, latch: str, header: str) -> Set[str]:
    """Return set of basic blocks in the natural loop of back-edge latch -> header."""
    body: Set[str] = {header, latch}
    if latch == header:
        return body
    stack = [latch]
    while stack:
        cur = stack.pop()
        for p in fn.block_map[cur].preds:
            if p not in body:
                body.add(p)
                stack.append(p)
    return body


def find_irreducible_cycles(
    fn: IRFunction,
    reachable: Sequence[str],
    dom: Dict[str, Set[str]],
) -> List[List[str]]:
    """
    Hecht-Ullman reducibility test:
    Remove all back-edges (u -> v where v dominates u).
    A CFG is reducible iff the remaining graph is acyclic.
    Returns any cycles found in the non-back-edge subgraph (each is a multiple-entry loop).
    """
    reach_set = set(reachable)
    fwd_adj: Dict[str, List[str]] = {b: [] for b in reachable}
    for u in reachable:
        for v in fn.block_map[u].succs:
            if v in reach_set and v not in dom.get(u, set()):
                fwd_adj[u].append(v)

    # 3-color DFS to find cycles in fwd_adj
    color: Dict[str, int] = {b: 0 for b in reachable}  # 0=white, 1=gray, 2=black
    stack: List[str] = []
    cycles: List[List[str]] = []
    reported_sets: List[FrozenSet[str]] = []

    def dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in fwd_adj[u]:
            if color[v] == 1:
                idx = stack.index(v)
                cyc = stack[idx:]
                cset = frozenset(cyc)
                if cset not in reported_sets:
                    reported_sets.append(cset)
                    cycles.append(cyc)
            elif color[v] == 0:
                dfs(v)
        stack.pop()
        color[u] = 2

    for b in reachable:
        if color[b] == 0:
            dfs(b)
    return cycles


# ──────────────────────────────────────────────────────────────────────────────
# V0005: Affine Buffer Ownership & Aliasing (CFG Forward Fixed-Point Dataflow)
# ──────────────────────────────────────────────────────────────────────────────

class OwnStateKind(Enum):
    LIVE = 0
    MOVED = 1
    MAYBE_MOVED = 2


@dataclass(frozen=True)
class OwnState:
    kind: OwnStateKind
    move_line: Optional[int] = None
    move_desc: str = ""

    @staticmethod
    def live() -> "OwnState":
        return OwnState(OwnStateKind.LIVE)

    @staticmethod
    def moved(line: int, desc: str) -> "OwnState":
        return OwnState(OwnStateKind.MOVED, line, desc)

    @staticmethod
    def maybe_moved(line: Optional[int], desc: str) -> "OwnState":
        return OwnState(OwnStateKind.MAYBE_MOVED, line, desc)


def _join_own_state(a: OwnState, b: OwnState) -> OwnState:
    if a.kind == b.kind:
        if a.kind == OwnStateKind.LIVE:
            return a
        # Keep earliest move line for deterministic reporting
        if a.move_line is not None and (b.move_line is None or a.move_line <= b.move_line):
            return a
        return b
    # Different states -> MAYBE_MOVED
    move_src = a if a.kind != OwnStateKind.LIVE else b
    return OwnState.maybe_moved(move_src.move_line, move_src.move_desc)


def _join_env(envs: Sequence[Dict[str, OwnState]], roots: Sequence[str]) -> Dict[str, OwnState]:
    if not envs:
        return {r: OwnState.live() for r in roots}
    out: Dict[str, OwnState] = {}
    for r in roots:
        cur = envs[0][r]
        for env in envs[1:]:
            cur = _join_own_state(cur, env[r])
        out[r] = cur
    return out


def _extract_gep_base(rhs: str) -> Optional[str]:
    """Extract base pointer SSA register from `getelementptr ... ptr %base, ...` or `ty* %base`."""
    # Match `ptr %base` or `<ty>* %base` after first comma
    m = re.search(r",\s*(?:ptr(?:\s+addrspace\(\d+\))?|\S+\*)\s+(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))", rhs)
    if m:
        return m.group(1)
    return None


def _extract_load_ptr(rhs: str) -> Optional[str]:
    m = re.search(r",\s*(?:ptr(?:\s+addrspace\(\d+\))?|\S+\*)\s+(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))", rhs)
    if m:
        return m.group(1)
    return None


def _extract_store_operands(rhs: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (stored_val, dst_ptr) from `store <ty> <val>, ptr <dst>, ...`."""
    parts = _split_top_level_commas(rhs[len("store"):].strip())
    if len(parts) < 2:
        return (None, None)
    val_toks = _tokenize_with_groups(parts[0])
    dst_toks = _tokenize_with_groups(parts[1])
    val = val_toks[-1] if len(val_toks) >= 2 else None
    dst = dst_toks[-1] if len(dst_toks) >= 2 else None
    return (val, dst)


def _extract_select_ptrs(rhs: str) -> List[str]:
    parts = _split_top_level_commas(rhs[len("select"):].strip())
    ptrs: List[str] = []
    for p in parts[1:]:
        toks = _tokenize_with_groups(p)
        if len(toks) >= 2 and _is_ptr_type(toks[0]) and toks[-1].startswith("%"):
            ptrs.append(toks[-1])
    return ptrs


def _arg_consumes_ownership(
    arg: CallArg,
    callee_fn: Optional[IRFunction],
    callee_name: Optional[str],
) -> bool:
    """
    Determine whether passing a pointer as `arg` moves/consumes ownership.
    Rules (borrIR-inspired):
      1. Explicit `"ikv.own"` / `"borrir.own"` at call site OR on callee param -> MOVE.
      2. Call to `@ikv_consume*` / `@ikv_drop*` / `@ikv_move*` / `@borrir_move*` -> MOVE.
      3. Callee param is `noalias` and NOT `readonly` and NOT `nocapture` -> MOVE.
    """
    if not arg.is_ptr:
        return False
    if arg.is_readonly:
        return False
    if arg.is_explicit_own:
        return True
    if callee_fn is not None and arg.index < len(callee_fn.params):
        p = callee_fn.params[arg.index]
        if p.is_explicit_own:
            return True
        if p.is_readonly:
            return False
        if p.is_noalias and not p.is_nocapture:
            return True
    if callee_name is not None:
        bare = callee_name.lstrip("@").strip('"')
        if bare.startswith(EXPLICIT_CONSUME_FUNC_PREFIXES):
            return True
    return False


def _arg_is_readonly_borrow(arg: CallArg, callee_fn: Optional[IRFunction]) -> bool:
    if arg.is_readonly:
        return True
    if callee_fn is not None and arg.index < len(callee_fn.params):
        p = callee_fn.params[arg.index]
        if p.is_readonly and not p.is_explicit_own:
            return True
    return False


def _arg_is_mutable_access(arg: CallArg, callee_fn: Optional[IRFunction]) -> bool:
    """True if call argument may mutate or consume the pointee (not readonly)."""
    if not arg.is_ptr:
        return False
    if _arg_is_readonly_borrow(arg, callee_fn):
        return False
    return True


def _check_affine_ownership(
    fn: IRFunction,
    mod: IRModule,
    reachable: Sequence[str],
    diags: List[Diagnostic],
) -> None:
    """
    V0005: Per-function CFG forward fixed-point affine ownership & aliasing check.

    Tracks:
      - Owned roots: params with "ikv.own" / "borrir.own", `noalias` non-readonly
        ptr params, and static `alloca`s.
      - Readonly borrow roots: `readonly` ptr params (without own attr).
      - Provenance through `getelementptr`, `phi`, `select`, `bitcast`.
      - Forward lattice dataflow over reachable CFG blocks (`LIVE`, `MOVED`, `MAYBE_MOVED`).
      - NLL semantics: `readonly` borrows end at call return; disjoint branch moves
        only conflict if a moved root is used after the merge (or moved again).
    """
    owned_roots: List[str] = []
    readonly_roots: Set[str] = set()
    prov: Dict[str, Set[str]] = defaultdict(set)      # SSA ptr -> set of owned root names
    ro_prov: Dict[str, Set[str]] = defaultdict(set)   # SSA ptr -> set of readonly root names

    for p in fn.params:
        if not p.is_ptr or not p.name:
            continue
        if p.is_explicit_own or (p.is_noalias and not p.is_readonly):
            owned_roots.append(p.name)
            prov[p.name].add(p.name)
        elif p.is_readonly:
            readonly_roots.add(p.name)
            ro_prov[p.name].add(p.name)

    # Also track static entry-block allocas as owned local buffers
    if fn.blocks:
        for ins in fn.blocks[0].instructions:
            if ins.opcode == "alloca" and ins.lhs:
                owned_roots.append(ins.lhs)
                prov[ins.lhs].add(ins.lhs)

    if not owned_roots and not readonly_roots:
        return

    # Fixed-point provenance propagation across SSA def-use (GEP, phi, select, bitcast)
    reach_blocks = [fn.block_map[lbl] for lbl in reachable]
    prov_changed = True
    while prov_changed:
        prov_changed = False
        for bb in reach_blocks:
            for ins in bb.instructions:
                if not ins.lhs:
                    continue
                sources: List[str] = []
                if ins.opcode == "getelementptr":
                    base = _extract_gep_base(ins.rhs)
                    if base:
                        sources.append(base)
                elif ins.opcode == "phi":
                    for val, _ in ins.phi_incomings:
                        if val.startswith("%"):
                            sources.append(val)
                elif ins.opcode == "select":
                    sources.extend(_extract_select_ptrs(ins.rhs))
                elif ins.opcode == "bitcast":
                    m_bc = re.search(r"(?:ptr|\S+\*)\s+(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))", ins.rhs)
                    if m_bc:
                        sources.append(m_bc.group(1))
                for src in sources:
                    before_o = len(prov[ins.lhs])
                    before_r = len(ro_prov[ins.lhs])
                    prov[ins.lhs] |= prov[src]
                    ro_prov[ins.lhs] |= ro_prov[src]
                    if len(prov[ins.lhs]) != before_o or len(ro_prov[ins.lhs]) != before_r:
                        prov_changed = True

    def lookup_callee(callee_tok: Optional[str]) -> Optional[IRFunction]:
        if not callee_tok or not callee_tok.startswith("@"):
            return None
        bare = callee_tok[1:].strip('"')
        return mod.func_map.get(bare) or mod.declarations.get(bare)

    def transfer_block(
        bb: IRBasicBlock,
        in_env: Dict[str, OwnState],
        emit_errors: bool,
    ) -> Dict[str, OwnState]:
        env = dict(in_env)

        def check_live_use(ptr_val: str, ins: IRInstruction, use_verb: str) -> None:
            if not emit_errors:
                return
            for root in sorted(prov.get(ptr_val, ())):
                st = env.get(root, OwnState.live())
                if st.kind == OwnStateKind.MOVED:
                    _emit_v0005(
                        diags, mod, fn, ins, ptr_val,
                        f"use of moved owned buffer `{root}` during {use_verb}",
                        label=f"used here after move of `{root}`",
                        notes=[DiagnosticNote(f"`{root}` was moved here ({st.move_desc})", st.move_line)],
                        help_msg=(
                            f"owned buffer `{root}` has affine (single-consume) semantics; "
                            f"borrow it with `readonly` before moving, or avoid accessing it after consumption"
                        ),
                    )
                elif st.kind == OwnStateKind.MAYBE_MOVED:
                    _emit_v0005(
                        diags, mod, fn, ins, ptr_val,
                        f"use of conditionally moved owned buffer `{root}` during {use_verb}",
                        label=f"`{root}` may have been moved on an incoming branch",
                        notes=[DiagnosticNote(f"`{root}` was moved on a predecessor path ({st.move_desc})", st.move_line)],
                        help_msg=(
                            f"ensure `{root}` is either live along all CFG paths reaching `%{bb.label}` "
                            f"or do not use it after the branch merge"
                        ),
                    )

        for ins in bb.instructions:
            op = ins.opcode

            if op == "load":
                ptr_val = _extract_load_ptr(ins.rhs)
                if ptr_val:
                    check_live_use(ptr_val, ins, "`load`")

            elif op == "store":
                stored_val, dst_ptr = _extract_store_operands(ins.rhs)
                if dst_ptr:
                    check_live_use(dst_ptr, ins, "`store`")
                    if emit_errors and ro_prov.get(dst_ptr):
                        ro_r = sorted(ro_prov[dst_ptr])[0]
                        _emit_v0005(
                            diags, mod, fn, ins, dst_ptr,
                            f"cannot write through `readonly` borrowed buffer `{ro_r}`",
                            label="mutating store through `readonly` borrow",
                            help_msg=(
                                f"remove the write to `{ro_r}` or pass an owned/mutable buffer instead"
                            ),
                        )
                # Storing an owned pointer into memory escapes/captures it if not readonly
                if stored_val and stored_val.startswith("%") and prov.get(stored_val):
                    check_live_use(stored_val, ins, "pointer capture in `store`")

            elif op == "getelementptr":
                base = _extract_gep_base(ins.rhs)
                if base:
                    check_live_use(base, ins, "`getelementptr`")

            elif op == "ret":
                # Check if returning a moved owned pointer
                m_ret = re.match(r"ret\s+(?:ptr|\S+\*)\s+(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))", ins.rhs)
                if m_ret:
                    ret_ptr = m_ret.group(1)
                    check_live_use(ret_ptr, ins, "`ret`")
                    for root in sorted(prov.get(ret_ptr, ())):
                        env[root] = OwnState.moved(ins.line, f"returned by `ret`")

            elif op in ("call", "invoke"):
                callee_fn = lookup_callee(ins.call_callee)
                ptr_args = [a for a in ins.call_args if a.is_ptr and a.value.startswith("%")]

                # 1. Aliasing conflict check across arguments of the same call
                if emit_errors and len(ptr_args) >= 2:
                    reported_pairs: Set[Tuple[int, int]] = set()
                    for i in range(len(ptr_args)):
                        for j in range(i + 1, len(ptr_args)):
                            a1, a2 = ptr_args[i], ptr_args[j]
                            roots1 = prov.get(a1.value, set()) | ro_prov.get(a1.value, set())
                            roots2 = prov.get(a2.value, set()) | ro_prov.get(a2.value, set())
                            overlap = roots1 & roots2
                            if not overlap:
                                continue
                            mut1 = _arg_is_mutable_access(a1, callee_fn)
                            mut2 = _arg_is_mutable_access(a2, callee_fn)
                            if mut1 or mut2:
                                pair_key = (a1.index, a2.index)
                                if pair_key not in reported_pairs:
                                    reported_pairs.add(pair_key)
                                    shared = sorted(overlap)[0]
                                    _emit_v0005(
                                        diags, mod, fn, ins, a2.value,
                                        f"aliasing conflict on buffer `{shared}` in call to `{ins.call_callee}`",
                                        label=f"argument #{a2.index} aliases argument #{a1.index} (root `{shared}`)",
                                        help_msg=(
                                            f"pass disjoint buffers or mark all aliasing arguments `readonly`; "
                                            f"mutable/owned access cannot alias any other reference to `{shared}`"
                                        ),
                                    )

                # 2. Per-argument readonly violation, use-after-move, double-consume, and move transition
                moved_in_this_call: Set[str] = set()
                for arg in ptr_args:
                    consumes = _arg_consumes_ownership(arg, callee_fn, ins.call_callee)
                    is_ro_param = _arg_is_readonly_borrow(arg, callee_fn)

                    # Check passing a readonly-borrowed pointer to a mutable/owned parameter
                    if emit_errors and ro_prov.get(arg.value) and not is_ro_param:
                        ro_r = sorted(ro_prov[arg.value])[0]
                        _emit_v0005(
                            diags, mod, fn, ins, arg.value,
                            f"cannot pass `readonly` borrowed buffer `{ro_r}` as mutable/owned argument to `{ins.call_callee}`",
                            label=f"mutating or consuming call on `readonly` borrow `{ro_r}`",
                            help_msg=(
                                f"mark parameter #{arg.index} of `{ins.call_callee}` as `readonly`, "
                                f"or pass an owned mutable buffer"
                            ),
                        )

                    for root in sorted(prov.get(arg.value, ())):
                        st = env.get(root, OwnState.live())
                        if consumes:
                            if emit_errors and (st.kind != OwnStateKind.LIVE or root in moved_in_this_call):
                                prev_line = ins.line if root in moved_in_this_call else st.move_line
                                prev_desc = (
                                    f"consumed earlier in the same call to `{ins.call_callee}`"
                                    if root in moved_in_this_call
                                    else st.move_desc
                                )
                                qual = (
                                    "conditionally moved "
                                    if st.kind == OwnStateKind.MAYBE_MOVED and root not in moved_in_this_call
                                    else ""
                                )
                                _emit_v0005(
                                    diags, mod, fn, ins, arg.value,
                                    f"double-consume of {qual}owned buffer `{root}` in call to `{ins.call_callee}`",
                                    label=f"`{root}` already consumed",
                                    notes=[DiagnosticNote(f"previous move of `{root}` ({prev_desc})", prev_line)],
                                    help_msg=(
                                        f"each owned buffer may be consumed at most once along any execution path; "
                                        f"use a `readonly` borrow for non-consuming reads"
                                    ),
                                )
                            moved_in_this_call.add(root)
                        else:
                            # Non-consuming borrow / access: must be LIVE (NLL ends after call!)
                            if emit_errors and st.kind != OwnStateKind.LIVE:
                                kind_msg = (
                                    "conditionally moved"
                                    if st.kind == OwnStateKind.MAYBE_MOVED
                                    else "moved"
                                )
                                _emit_v0005(
                                    diags, mod, fn, ins, arg.value,
                                    f"use of {kind_msg} owned buffer `{root}` in call to `{ins.call_callee}`",
                                    label=f"borrowed/used here after move",
                                    notes=[DiagnosticNote(f"`{root}` was moved here ({st.move_desc})", st.move_line)],
                                    help_msg=(
                                        f"perform `readonly` borrows of `{root}` before moving it into a consuming call"
                                    ),
                                )

                # Commit moves after evaluating all args in this call
                for root in moved_in_this_call:
                    env[root] = OwnState.moved(ins.line, f"call to `{ins.call_callee}`")

        return env

    # Forward fixed-point iteration over reachable blocks
    reach_set = set(reachable)
    entry_lbl = reachable[0]
    in_envs: Dict[str, Dict[str, OwnState]] = {}
    out_envs: Dict[str, Dict[str, OwnState]] = {}

    init_live = {r: OwnState.live() for r in owned_roots}
    in_envs[entry_lbl] = dict(init_live)
    out_envs[entry_lbl] = transfer_block(fn.block_map[entry_lbl], in_envs[entry_lbl], emit_errors=False)

    changed = True
    max_iters = max(20, 4 * len(reachable) * (len(owned_roots) + 1))
    iters = 0
    while changed and iters < max_iters:
        changed = False
        iters += 1
        for lbl in reachable:
            bb = fn.block_map[lbl]
            pred_outs = [out_envs[p] for p in bb.preds if p in reach_set and p in out_envs]
            if lbl == entry_lbl:
                # Entry block also starts with initial LIVE state from function entry
                new_in = _join_env([init_live] + pred_outs, owned_roots) if pred_outs else dict(init_live)
            else:
                if not pred_outs:
                    continue
                new_in = _join_env(pred_outs, owned_roots)
            if lbl not in in_envs or new_in != in_envs[lbl]:
                in_envs[lbl] = new_in
                new_out = transfer_block(bb, new_in, emit_errors=False)
                if lbl not in out_envs or new_out != out_envs[lbl]:
                    out_envs[lbl] = new_out
                    changed = True
            elif lbl not in out_envs:
                out_envs[lbl] = transfer_block(bb, new_in, emit_errors=False)
                changed = True

    # Final diagnostic pass with converged IN states
    for lbl in reachable:
        if lbl in in_envs:
            transfer_block(fn.block_map[lbl], in_envs[lbl], emit_errors=True)


def _emit_v0005(
    diags: List[Diagnostic],
    mod: IRModule,
    fn: IRFunction,
    ins: IRInstruction,
    highlight_tok: str,
    message: str,
    label: str,
    help_msg: str,
    notes: Optional[List[DiagnosticNote]] = None,
) -> None:
    col = ins.col
    span = max(len(highlight_tok), 1)
    pos = ins.raw_line.find(highlight_tok)
    if pos != -1:
        col = pos + 1
    diags.append(Diagnostic(
        code="V0005",
        severity="error",
        message=message,
        file=mod.filename,
        line=ins.line,
        col=col,
        source_line=ins.raw_line,
        span_len=span,
        label=label,
        help=help_msg,
        function=fn.name,
        notes=notes or [],
    ))


# ──────────────────────────────────────────────────────────────────────────────
# V0006: Loop Induction / Bound Analysis
# ──────────────────────────────────────────────────────────────────────────────

class LoopBoundKind(Enum):
    STATIC_CONSTANT = "static-constant"
    DYNAMIC_INVARIANT = "dynamic-invariant"
    UNBOUNDED = "unbounded"


def _is_int_literal(tok: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", tok.strip()))


def _classify_loop_bound(
    fn: IRFunction,
    header_lbl: str,
    body: Set[str],
) -> LoopBoundKind:
    """
    Inspect a natural loop for a monotonic induction variable (`phi` + constant-step
    `add`/`sub`) compared via `icmp` against a loop-invariant bound in an exit branch.
    """
    header = fn.block_map[header_lbl]
    body_defs: Set[str] = set()
    body_instrs: Dict[str, IRInstruction] = {}
    for lbl in body:
        for ins in fn.block_map[lbl].instructions:
            if ins.lhs:
                body_defs.add(ins.lhs)
                body_instrs[ins.lhs] = ins

    # Find monotonic induction PHIs in header:
    # %iv = phi iN [ init, %pre ], [ %step, %latch ]
    # where %step = add/sub ... %iv, <const> (non-zero)
    iv_vars: Set[str] = set()
    for ins in header.instructions:
        if ins.opcode != "phi" or not ins.lhs:
            continue
        iv = ins.lhs
        for val, pred in ins.phi_incomings:
            if pred not in body or not val.startswith("%"):
                continue
            step_ins = body_instrs.get(val)
            if not step_ins or step_ins.opcode not in ("add", "sub"):
                continue
            # Check `add/sub [flags] iN op1, op2`
            m_step = re.search(r"\bi\d+\s+([^,]+),\s*(.+)$", step_ins.rhs)
            if not m_step:
                continue
            op1, op2 = m_step.group(1).strip(), m_step.group(2).strip()
            if (op1 == iv and _is_int_literal(op2) and int(op2) != 0) or (
                step_ins.opcode == "add" and op2 == iv and _is_int_literal(op1) and int(op1) != 0
            ):
                iv_vars.add(iv)
                iv_vars.add(val)

    if not iv_vars:
        return LoopBoundKind.UNBOUNDED

    # Check exit branches inside the loop body
    best_kind = LoopBoundKind.UNBOUNDED
    for lbl in body:
        bb = fn.block_map[lbl]
        for ins in bb.instructions:
            if ins.opcode != "br" or len(ins.succs) != 2:
                continue
            exits = [s for s in ins.succs if s not in body]
            if not exits:
                continue
            m_cond = re.match(r"br\s+i1\s+(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))", ins.rhs)
            if not m_cond:
                continue
            cond_var = m_cond.group(1)
            cmp_ins = body_instrs.get(cond_var)
            if not cmp_ins or cmp_ins.opcode != "icmp":
                continue
            m_cmp = re.search(r"\bi\d+\s+([^,]+),\s*(.+)$", cmp_ins.rhs)
            if not m_cmp:
                continue
            lhs_op, rhs_op = m_cmp.group(1).strip(), m_cmp.group(2).strip()
            if lhs_op in iv_vars:
                bound_op = rhs_op
            elif rhs_op in iv_vars:
                bound_op = lhs_op
            else:
                continue
            if _is_int_literal(bound_op):
                return LoopBoundKind.STATIC_CONSTANT
            if bound_op.startswith("%") and bound_op not in body_defs:
                best_kind = LoopBoundKind.DYNAMIC_INVARIANT
    return best_kind


# ──────────────────────────────────────────────────────────────────────────────
# Main Verifier Driver
# ──────────────────────────────────────────────────────────────────────────────

_CALL_RET_SKIP_PREFIXES = {
    "tail", "musttail", "notail", "call", "invoke",
    "fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc",
    "ccc", "fastcc", "coldcc", "webkit_jscc", "anyregcc", "preserve_mostcc",
    "preserve_allcc", "cxx_fast_tlscc", "tailcc", "swiftcc", "swifttailcc",
    "zeroext", "signext", "inreg", "noundef", "nonnull", "noalias",
    "dso_local", "dso_preemptable",
}


def _is_scalar_int_type(ty: str) -> bool:
    return bool(re.fullmatch(r"i\d+", ty.strip()))


def _extract_call_return_type(rhs: str, callee_tok: str) -> str:
    """Extract the return type token appearing before `@callee` in a call RHS."""
    idx = rhs.find(callee_tok)
    if idx == -1:
        return ""
    prefix = rhs[:idx].strip()
    toks = _tokenize_with_groups(prefix)
    # Walk from right to left to find the type right before `@callee`, skipping
    # function-pointer signature `(...)` if present and skipping attributes.
    # For standard direct calls `tail call noundef signext i32 @ikv_syscall(...)`,
    # the last non-attribute token before `@callee` (ignoring `addrspace(...)`
    # and trailing function signature `(...)`) is the return type.
    filtered: List[str] = []
    for tok in toks:
        base = tok.split("(")[0]
        if base in _CALL_RET_SKIP_PREFIXES or base in _PARAM_ATTR_TOKENS:
            continue
        if tok.startswith("addrspace("):
            if filtered and filtered[-1] == "ptr":
                filtered[-1] = f"ptr {tok}"
            continue
        if tok.startswith("(") and tok.endswith(")"):
            # Function-type parameter list in typed call `call i32 (i32, ...) @foo(...)`
            continue
        filtered.append(tok)
    return filtered[-1] if filtered else ""


def _make_diag(
    code: str,
    severity: str,
    message: str,
    mod: IRModule,
    ins: IRInstruction,
    highlight: str,
    label: str,
    help_msg: str,
    fn_name: Optional[str] = None,
    notes: Optional[List[DiagnosticNote]] = None,
) -> Diagnostic:
    col = ins.col
    pos = ins.raw_line.find(highlight) if highlight else -1
    if pos != -1:
        col = pos + 1
        span = len(highlight)
    else:
        span = max(len(ins.clean), 1)
    return Diagnostic(
        code=code,
        severity=severity,
        message=message,
        file=mod.filename,
        line=ins.line,
        col=col,
        source_line=ins.raw_line,
        span_len=span,
        label=label,
        help=help_msg,
        function=fn_name,
        notes=notes or [],
    )


def verify_ir(
    ir_text: str,
    filename: str = "<input>",
    profile: str = "llvm2weights",
    strict_bounds: bool = False,
    extra_allowed_symbols: Optional[Set[str]] = None,
) -> VerificationResult:
    """
    Verify LLVM IR text against all IKV cartridge invariants (V0001–V0009).
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {VALID_PROFILES}")

    mod = parse_llvm_ir(ir_text, filename=filename)
    diags: List[Diagnostic] = []
    allowed_symbols = set(extra_allowed_symbols or ())
    allowed_intrinsics = ALLOWED_INTRINSIC_PREFIXES_COMMON

    # Call graph for V0006 recursion detection: caller -> list of (callee, IRInstruction)
    call_edges: Dict[str, List[Tuple[str, IRInstruction]]] = defaultdict(list)

    total_blocks = 0
    total_loops = 0
    total_calls = 0

    for fn in mod.functions:
        total_blocks += len(fn.blocks)
        reachable = compute_reachable_blocks(fn)
        dom = compute_dominators(fn, reachable)
        back_edges = find_back_edges(fn, reachable, dom)
        total_loops += len(back_edges)

        # ── Per-instruction checks: V0001, V0002, V0003, V0004, V0007, V0008 (switch)
        for bb in fn.blocks:
            for ins in bb.instructions:
                op = ins.opcode
                rhs = ins.rhs

                # --- V0001: Dynamic or non-entry-block alloca ---
                if op == "alloca":
                    if bb.index > 0:
                        diags.append(_make_diag(
                            "V0001", "error",
                            f"non-entry-block `alloca` in block `%{bb.label}` of `@{fn.name}`",
                            mod, ins, "alloca",
                            label="stack allocation outside entry block",
                            help_msg=(
                                "hoist all fixed-size `alloca` instructions into the function entry block "
                                "so frame layout is statically known at compile time"
                            ),
                            fn_name=fn.name,
                        ))
                    else:
                        # Check for dynamic array element count: `alloca <ty>, <int_ty> %count`
                        parts = _split_top_level_commas(rhs[len("alloca"):].strip())
                        if len(parts) >= 2:
                            second = parts[1].strip()
                            if not second.startswith("align ") and not second.startswith("addrspace("):
                                toks = _tokenize_with_groups(second)
                                if len(toks) >= 2 and not _is_int_literal(toks[-1]):
                                    diags.append(_make_diag(
                                        "V0001", "error",
                                        f"dynamic-size `alloca` with runtime count `{toks[-1]}` in `@{fn.name}`",
                                        mod, ins, toks[-1],
                                        label="non-constant allocation count",
                                        help_msg=(
                                            "replace variable-length stack allocation with a fixed compile-time "
                                            "array size or a caller-provided owned buffer"
                                        ),
                                        fn_name=fn.name,
                                    ))

                # --- V0003: Pointer laundering & forbidden pointer casts ---
                if op in ("inttoptr", "ptrtoint", "addrspacecast"):
                    diags.append(_make_diag(
                        "V0003", "error",
                        f"pointer laundering via `{op}` in `@{fn.name}`",
                        mod, ins, op,
                        label="forbidden pointer provenance cast",
                        help_msg=(
                            "use typed `getelementptr` indexing instead of converting between pointers "
                            "and integers or casting across address spaces"
                        ),
                        fn_name=fn.name,
                    ))
                elif re.search(r"\b(inttoptr|ptrtoint|addrspacecast)\s*\(", rhs):
                    m_expr = re.search(r"\b(inttoptr|ptrtoint|addrspacecast)\s*\(", rhs)
                    kw = m_expr.group(1) if m_expr else "inttoptr"
                    diags.append(_make_diag(
                        "V0003", "error",
                        f"inline pointer laundering expression `{kw}(...)` in `@{fn.name}`",
                        mod, ins, kw,
                        label="forbidden pointer provenance cast",
                        help_msg="eliminate integer-to-pointer or pointer-to-integer constant expressions",
                        fn_name=fn.name,
                    ))

                if op == "bitcast":
                    # Forbidden if either source or destination type is a pointer (`ptr` or `*`)
                    m_bc = re.match(r"bitcast\s+(.+?)\s+to\s+(.+)$", rhs)
                    if m_bc:
                        src_seg = m_bc.group(1).strip()
                        dst_ty = m_bc.group(2).strip()
                        src_toks = _tokenize_with_groups(src_seg)
                        src_ty = src_toks[0] if src_toks else ""
                        if _is_ptr_type(src_ty) or _is_ptr_type(dst_ty):
                            diags.append(_make_diag(
                                "V0003", "error",
                                f"forbidden pointer `bitcast` (`{src_ty}` to `{dst_ty}`) in `@{fn.name}`",
                                mod, ins, "bitcast",
                                label="pointer type punning breaks typed spatial buffer layout",
                                help_msg=(
                                    "keep buffer element types uniform or use typed `getelementptr` "
                                    "instead of reinterpreting pointer types"
                                ),
                                fn_name=fn.name,
                            ))

                # --- V0004: Indirect calls, indirectbr, callbr, blockaddress ---
                if op == "indirectbr":
                    diags.append(_make_diag(
                        "V0004", "error",
                        f"dynamic branch `indirectbr` cannot compile to static spatial topology in `@{fn.name}`",
                        mod, ins, "indirectbr",
                        label="computed goto / dynamic branch target",
                        help_msg="replace computed goto / jump tables with structured 2-way branches (`br i1`)",
                        fn_name=fn.name,
                    ))
                elif op == "callbr":
                    diags.append(_make_diag(
                        "V0004", "error",
                        f"dynamic `callbr` target in `@{fn.name}`",
                        mod, ins, "callbr",
                        label="inline-asm indirect control transfer",
                        help_msg="remove `callbr` / asm goto; use explicit scalar branches",
                        fn_name=fn.name,
                    ))
                if "blockaddress(" in rhs:
                    diags.append(_make_diag(
                        "V0004", "error",
                        f"`blockaddress(...)` dynamic label capture in `@{fn.name}`",
                        mod, ins, "blockaddress",
                        label="taking address of basic block for dynamic dispatch",
                        help_msg="remove computed-goto label addresses; control flow must be statically fixed",
                        fn_name=fn.name,
                    ))

                # --- V0007: Universal forbidden ISA instructions ---
                if op in UNIVERSAL_FORBIDDEN_OPCODES:
                    category = (
                        "exception handling / unwinding"
                        if op in ("invoke", "landingpad", "resume", "catchswitch", "catchpad", "cleanuppad", "cleanupret", "catchret")
                        else ("variadic arguments" if op == "va_arg" else "atomic/memory-fence concurrency")
                    )
                    diags.append(_make_diag(
                        "V0007", "error",
                        f"unsupported instruction `{op}` ({category}) for `{profile}` target in `@{fn.name}`",
                        mod, ins, op,
                        label=f"`{op}` is not in the `{profile}` ISA",
                        help_msg=(
                            "compile with `-fno-exceptions -fno-unwind-tables` and avoid varargs/atomics; "
                            "compiled transformer VM execution is deterministic and exception-free"
                        ),
                        fn_name=fn.name,
                    ))

                # --- V0007: SIMD vector instructions / vector types ---
                if op in VECTOR_OPCODES:
                    diags.append(_make_diag(
                        "V0007", "error",
                        f"unsupported SIMD vector instruction `{op}` for `{profile}` profile in `@{fn.name}`",
                        mod, ins, op,
                        label="vector opcode unsupported on scalar integer ALU",
                        help_msg="compile with `-fno-vectorize -fno-slp-vectorize` to keep scalar IR",
                        fn_name=fn.name,
                    ))
                elif re.search(r"<\s*(?:vscale\s+x\s+)?\d+\s+x\s+", rhs):
                    m_vec = re.search(r"<\s*(?:vscale\s+x\s+)?\d+\s+x\s+[^>]+>", rhs)
                    vtok = m_vec.group(0) if m_vec else "<vec>"
                    diags.append(_make_diag(
                        "V0007", "error",
                        f"unsupported SIMD vector type `{vtok}` for `{profile}` profile in `@{fn.name}`",
                        mod, ins, vtok,
                        label="vectorized type synthesized by LLVM vectorizer",
                        help_msg="compile with `-fno-vectorize -fno-slp-vectorize` to disable SIMD synthesis",
                        fn_name=fn.name,
                    ))

                # --- V0007: Profile-specific floating point checks ---
                if profile == "llvm2weights":
                    if op in FP_OPCODES:
                        diags.append(_make_diag(
                            "V0007", "error",
                            f"floating-point instruction `{op}` is unsupported in `llvm2weights` integer profile (`@{fn.name}`)",
                            mod, ins, op,
                            label="requires integer ALU (`i32`/`i1`) in `llvm2weights`",
                            help_msg=(
                                "use fixed-point integer arithmetic for the `llvm2weights` integer profile"
                            ),
                            fn_name=fn.name,
                        ))

                # --- V0008: Unlowered `switch` instruction ---
                if op == "switch":
                    diags.append(_make_diag(
                        "V0008", "error",
                        f"multi-way `switch` instruction must be lowered to 2-way branches for `{profile}` in `@{fn.name}`",
                        mod, ins, "switch",
                        label="unlowered multi-way branch",
                        help_msg=(
                            "compile with `-fno-jump-tables` / run `-passes=lower-switch`, "
                            "or rewrite as a binary if-else decision chain"
                        ),
                        fn_name=fn.name,
                    ))

                # --- Calls: V0001 (heap), V0002 (libc/external/LoopIdiom), V0004 (indirect), V0006 (call graph), V0007 (asm) ---
                if op in ("call", "invoke"):
                    total_calls += 1
                    if ins.call_is_asm:
                        diags.append(_make_diag(
                            "V0007", "error",
                            f"inline assembly `call asm` is forbidden on `{profile}` target in `@{fn.name}`",
                            mod, ins, "asm",
                            label="host-specific inline assembly",
                            help_msg="replace inline assembly with pure portable scalar LLVM IR",
                            fn_name=fn.name,
                        ))
                    elif ins.call_is_indirect:
                        callee_tok = ins.call_callee or "%fn_ptr"
                        diags.append(_make_diag(
                            "V0004", "error",
                            f"indirect call through `{callee_tok}` cannot compile to static spatial topology in `@{fn.name}`",
                            mod, ins, callee_tok,
                            label="dynamic dispatch target",
                            help_msg=(
                                "replace function pointers / virtual dispatch with direct calls "
                                "or static compile-time specialization"
                            ),
                            fn_name=fn.name,
                        ))
                    elif ins.call_callee and ins.call_callee.startswith("@"):
                        bare = ins.call_callee[1:].strip('"')
                        if bare in HEAP_ALLOC_FUNCS:
                            diags.append(_make_diag(
                                "V0001", "error",
                                f"heap allocation / deallocation call `@{bare}` is forbidden in `@{fn.name}`",
                                mod, ins, f"@{bare}",
                                label="dynamic heap allocator call",
                                help_msg=(
                                    "IKV cartridge programs have zero dynamic heap; use static entry-block "
                                    "allocations or caller-owned fixed-size buffers"
                                ),
                                fn_name=fn.name,
                            ))
                        elif bare.startswith(FORBIDDEN_INTRINSIC_PREFIXES):
                            is_mem = bare.startswith(("llvm.memcpy", "llvm.memset", "llvm.memmove"))
                            help_txt = (
                                "LLVM `LoopIdiomRecognize` or Clang struct-copy synthesis injected a memory "
                                "intrinsic; compile with `-ffreestanding -fno-builtin -fno-vectorize "
                                "-fno-slp-vectorize -mllvm -disable-loop-idiom-all` (or replace aggregate "
                                "copies with explicit scalar loops / `ikv_stdlib.ll` primitives)"
                                if is_mem
                                else f"remove intrinsic `@{bare}`; runtime stack/vararg/EH intrinsics are unsupported"
                            )
                            diags.append(_make_diag(
                                "V0002", "error",
                                f"implicit runtime/memory intrinsic `@{bare}` forbidden in freestanding IKV IR (`@{fn.name}`)",
                                mod, ins, f"@{bare}",
                                label="synthesized memory/runtime intrinsic" if is_mem else "forbidden intrinsic",
                                help_msg=help_txt,
                                fn_name=fn.name,
                            ))
                        elif bare in FORBIDDEN_LIBC_FUNCS:
                            diags.append(_make_diag(
                                "V0002", "error",
                                f"libc / runtime call `@{bare}` is forbidden in freestanding IKV IR (`@{fn.name}`)",
                                mod, ins, f"@{bare}",
                                label="external libc runtime dependency",
                                help_msg=(
                                    "compile freestanding with `-ffreestanding -fno-builtin` and replace "
                                    "libc calls with pre-verified primitives from `lib/ikv_stdlib.ll`"
                                ),
                                fn_name=fn.name,
                            ))
                        elif bare in FORBIDDEN_SYSCALL_FUNCS:
                            diags.append(_make_diag(
                                "V0009", "error",
                                f"unauthorized host/OS syscall `@{bare}` violates V0009 syscall whitelist in `@{fn.name}`",
                                mod, ins, f"@{bare}",
                                label="forbidden host/OS call (not in V0009 whitelist)",
                                help_msg=(
                                    "only integer-only `@ikv_syscall(nr, a0, a1, a2)` and "
                                    "`@ikv_dma_read(idx)` are permitted external syscalls"
                                ),
                                fn_name=fn.name,
                            ))
                        elif bare in ALLOWED_SYSCALL_FUNCS:
                            # V0009: enforce strict integer-only ABI (no pointer args or pointer/non-int returns)
                            expected_arity = ALLOWED_SYSCALL_ARITY[bare]
                            ret_ty = _extract_call_return_type(rhs, ins.call_callee)
                            if not ret_ty and bare in mod.declarations:
                                ret_ty = mod.declarations[bare].return_type.split()[-1]
                            if not _is_scalar_int_type(ret_ty):
                                diags.append(_make_diag(
                                    "V0009", "error",
                                    f"syscall `@{bare}` must have scalar integer return type, got `{ret_ty or '<unknown>'}` in `@{fn.name}`",
                                    mod, ins, f"@{bare}",
                                    label="non-integer syscall return type forbidden (prevents pointer escape)",
                                    help_msg=(
                                        f"declare `extern int {bare}(...);` returning a scalar integer (e.g. `i32`)"
                                    ),
                                    fn_name=fn.name,
                                ))
                            if len(ins.call_args) != expected_arity:
                                diags.append(_make_diag(
                                    "V0009", "error",
                                    f"syscall `@{bare}` expects {expected_arity} integer argument(s), got {len(ins.call_args)} in `@{fn.name}`",
                                    mod, ins, f"@{bare}",
                                    label=f"wrong arity for `@{bare}` (expected {expected_arity})",
                                    help_msg=(
                                        "use `int ikv_syscall(int nr, int a0, int a1, int a2)` "
                                        "or `int ikv_dma_read(int idx)`"
                                    ),
                                    fn_name=fn.name,
                                ))
                            for arg in ins.call_args:
                                if arg.is_ptr:
                                    diags.append(_make_diag(
                                        "V0009", "error",
                                        f"pointer argument #{arg.index} (`{arg.raw_type} {arg.value}`) forbidden in `@{bare}` in `@{fn.name}` (prevents pointer escape)",
                                        mod, ins, arg.value or arg.raw_type,
                                        label="pointer argument cannot cross syscall boundary",
                                        help_msg=(
                                            f"`@{bare}` accepts strictly scalar integer arguments; "
                                            "pass integer handles/indices and read data via `@ikv_dma_read(idx)`"
                                        ),
                                        fn_name=fn.name,
                                    ))
                                elif not _is_scalar_int_type(arg.raw_type):
                                    diags.append(_make_diag(
                                        "V0009", "error",
                                        f"non-integer argument #{arg.index} (`{arg.raw_type}`) forbidden in `@{bare}` in `@{fn.name}`",
                                        mod, ins, arg.value or arg.raw_type,
                                        label="syscall arguments must be scalar integers",
                                        help_msg=f"pass only scalar integer arguments to `@{bare}`",
                                        fn_name=fn.name,
                                    ))
                        elif bare in mod.func_map:
                            # Internal direct call — record edge for V0006 recursion check
                            call_edges[fn.name].append((bare, ins))
                        elif bare in allowed_symbols:
                            pass
                        elif bare.startswith(allowed_intrinsics):
                            pass
                        elif bare.startswith("ikv_"):
                            diags.append(_make_diag(
                                "V0009", "error",
                                f"non-whitelisted IKV external call `@{bare}` violates V0009 syscall whitelist in `@{fn.name}`",
                                mod, ins, f"@{bare}",
                                label="unrecognized `ikv_*` external symbol",
                                help_msg=(
                                    "only `@ikv_syscall` and `@ikv_dma_read` are whitelisted external syscalls; "
                                    "define helper functions in-module or link from `lib/ikv_stdlib.ll`"
                                ),
                                fn_name=fn.name,
                            ))
                        else:
                            diags.append(_make_diag(
                                "V0002", "error",
                                f"undeclared or non-allowlisted external call `@{bare}` in `@{fn.name}`",
                                mod, ins, f"@{bare}",
                                label="external symbol outside freestanding IKV allowlist",
                                help_msg=(
                                    f"define `@{bare}` in the module, link it from `lib/ikv_stdlib.ll`, "
                                    f"or pass it explicitly if it is a verified primitive"
                                ),
                                fn_name=fn.name,
                            ))

        # ── V0005: Affine buffer ownership & aliasing dataflow
        _check_affine_ownership(fn, mod, reachable, diags)

        # ── V0006: Loop boundedness check on natural loops
        seen_headers: Set[str] = set()
        for latch_lbl, header_lbl in back_edges:
            if header_lbl in seen_headers:
                continue
            seen_headers.add(header_lbl)
            body = natural_loop_body(fn, latch_lbl, header_lbl)
            bound_kind = _classify_loop_bound(fn, header_lbl, body)
            if bound_kind == LoopBoundKind.STATIC_CONSTANT:
                continue
            header_bb = fn.block_map[header_lbl]
            # Anchor diagnostic on the header's first instruction (or latch terminator)
            anchor_ins = (
                header_bb.instructions[0]
                if header_bb.instructions
                else fn.block_map[latch_lbl].instructions[-1]
            )
            severity = "error" if strict_bounds else "warning"
            if bound_kind == LoopBoundKind.UNBOUNDED:
                msg = (
                    f"unbounded or data-dependent loop at block `%{header_lbl}` in `@{fn.name}` "
                    f"(back-edge `%{latch_lbl}` -> `%{header_lbl}`)"
                )
                lbl_txt = "no monotonic induction variable with static bound"
                help_txt = (
                    "add a compile-time constant trip count bound (e.g. `for (int i = 0; i < N; i++)`) "
                    "so the loop can be statically unrolled onto fixed spatial cells"
                )
            else:
                msg = (
                    f"runtime-bounded loop at block `%{header_lbl}` in `@{fn.name}` "
                    f"(trip count depends on runtime value, not compile-time constant)"
                )
                lbl_txt = "induction variable compared against non-constant bound"
                help_txt = (
                    "use a compile-time constant loop bound for static unrolling "
                    "(or omit `--strict-bounds` when compiling with a fixed `max_unroll` cap)"
                )
            diags.append(Diagnostic(
                code="V0006",
                severity=severity,
                message=msg,
                file=mod.filename,
                line=header_bb.line,
                col=_first_non_ws_col(mod.lines[header_bb.line - 1]),
                source_line=mod.lines[header_bb.line - 1],
                span_len=len(header_lbl) + 1 if mod.lines[header_bb.line - 1].strip().endswith(":") else len(anchor_ins.clean),
                label=lbl_txt,
                help=help_txt,
                function=fn.name,
            ))

        # ── V0008: Irreducible CFG (multiple-entry loop) check
        irred_cycles = find_irreducible_cycles(fn, reachable, dom)
        for cyc in irred_cycles:
            head_lbl = cyc[0]
            head_bb = fn.block_map[head_lbl]
            cyc_str = " -> ".join(f"%{b}" for b in cyc + [cyc[0]])
            diags.append(Diagnostic(
                code="V0008",
                severity="error",
                message=f"irreducible CFG (multiple-entry loop) in `@{fn.name}`: {cyc_str}",
                file=mod.filename,
                line=head_bb.line,
                col=_first_non_ws_col(mod.lines[head_bb.line - 1]),
                source_line=mod.lines[head_bb.line - 1],
                span_len=max(len(head_lbl), 1),
                label="loop has multiple entry edges not dominated by a single header",
                help=(
                    "restructure control flow into single-entry structured loops "
                    "(no `goto` jumping into the middle of another loop)"
                ),
                function=fn.name,
            ))

    # ── V0006: Call-graph cycle detection (direct & mutual recursion)
    _check_recursion(mod, call_edges, diags)

    # Sort diagnostics deterministically by (line, col, code)
    diags.sort(key=lambda d: (d.line, d.col, d.code, d.message))

    return VerificationResult(
        file=filename,
        profile=profile,
        strict_bounds=strict_bounds,
        diagnostics=diags,
        summary={
            "functions": [fn.name for fn in mod.functions],
            "function_count": len(mod.functions),
            "block_count": total_blocks,
            "loop_count": total_loops,
            "call_count": total_calls,
        },
    )


def _check_recursion(
    mod: IRModule,
    call_edges: Dict[str, List[Tuple[str, IRInstruction]]],
    diags: List[Diagnostic],
) -> None:
    """Detect direct and mutual recursion cycles across defined functions."""
    fn_names = [fn.name for fn in mod.functions]
    color: Dict[str, int] = {name: 0 for name in fn_names}  # 0=white, 1=gray, 2=black
    path: List[str] = []
    reported_cycles: Set[Tuple[str, ...]] = set()

    def dfs(u: str) -> None:
        color[u] = 1
        path.append(u)
        for v, ins in call_edges.get(u, []):
            if v not in color:
                continue
            if color[v] == 1:
                idx = path.index(v)
                cyc = path[idx:]
                # Canonicalize rotation to avoid duplicate cycle reports
                min_pos = min(range(len(cyc)), key=lambda i: cyc[i])
                canon = tuple(cyc[min_pos:] + cyc[:min_pos])
                if canon not in reported_cycles:
                    reported_cycles.add(canon)
                    kind = "direct recursion" if len(cyc) == 1 else "mutual recursion"
                    chain = " -> ".join(f"@{c}" for c in cyc + [v])
                    diags.append(_make_diag(
                        "V0006", "error",
                        f"{kind} detected in call graph: {chain}",
                        mod, ins, f"@{v}",
                        label=f"recursive call back into `@{v}`",
                        help_msg=(
                            "compiled transformer VM execution has no dynamic call stack; convert recursion "
                            "into a statically bounded iterative loop"
                        ),
                        fn_name=u,
                    ))
            elif color[v] == 0:
                dfs(v)
        path.pop()
        color[u] = 2

    for name in fn_names:
        if color[name] == 0:
            dfs(name)


def verify_ir_file(
    path: str,
    profile: str = "llvm2weights",
    strict_bounds: bool = False,
    extra_allowed_symbols: Optional[Set[str]] = None,
) -> VerificationResult:
    with open(path, "r", encoding="utf-8") as f:
        ir_text = f.read()
    return verify_ir(
        ir_text,
        filename=path,
        profile=profile,
        strict_bounds=strict_bounds,
        extra_allowed_symbols=extra_allowed_symbols,
    )


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ikv_ir_verifier.py",
        description="borrIR-inspired static LLVM IR verifier for llvm2weights / Executable KV Cartridges",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Verify an LLVM IR (.ll) file against IKV static invariants")
    p_check.add_argument("file", help="Path to LLVM IR (.ll) file (or '-' for stdin)")
    p_check.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="llvm2weights",
        help="Target ISA profile (default: llvm2weights)",
    )
    p_check.add_argument(
        "--strict-bounds",
        action="store_true",
        help="Treat loops without a compile-time constant induction bound as errors (V0006)",
    )
    p_check.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON diagnostics",
    )

    args = parser.parse_args(argv)

    if args.command == "check":
        if args.file == "-":
            ir_text = sys.stdin.read()
            res = verify_ir(
                ir_text,
                filename="<stdin>",
                profile=args.profile,
                strict_bounds=args.strict_bounds,
            )
        else:
            if not os.path.exists(args.file):
                print(f"error: file not found: {args.file}", file=sys.stderr)
                return 2
            res = verify_ir_file(
                args.file,
                profile=args.profile,
                strict_bounds=args.strict_bounds,
            )

        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(res.format_report())

        return 0 if res.ok else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
