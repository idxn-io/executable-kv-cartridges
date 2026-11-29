#!/usr/bin/env python3
"""
Freestanding Clang/Opt Driver & Verification Gate for `llvm2weights` / Executable KV Cartridges.

Pipeline:
  C source
    -> clang -S -emit-llvm -ffreestanding -fno-builtin -fno-vectorize
             -fno-slp-vectorize -fno-jump-tables -fno-stack-protector
             -fno-unwind-tables -fno-asynchronous-unwind-tables
             -mllvm -disable-loop-idiom-all
             -mllvm -disable-loop-idiom-vectorize-all
    -> MANDATORY GATE: ikv_ir_verifier.verify_ir (V0001-V0008)
    -> (optional) scalar canonicalization -> llvm_bridge_v2.ClangIRCompiler -> PyTorch weights

Empirically verified on Clang 19.1.2:
  - Suppresses LLVM LoopIdiomRecognize (@llvm.memset / @llvm.memcpy) on byte-copy & zero-fill loops.
  - Suppresses loop/SLP SIMD vectorization (<16 x i8>, <4 x i32>).
  - Suppresses jump-table `switch` synthesis.
  - Retains `ikv_ir_verifier` as a mandatory post-Clang gate because Clang's own frontend
    CodeGen still lowers aggregate struct assignments (`*dst = *src`) to `@llvm.memcpy` even
    under `-ffreestanding -fno-builtin -mllvm -disable-loop-idiom-all`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from ikv_ir_verifier import (  # noqa: E402
    IRFunction,
    IRInstruction,
    VerificationResult,
    parse_llvm_ir,
    verify_ir,
)


# ──────────────────────────────────────────────────────────────────────────────
# Toolchain Discovery & Empirically Verified Freestanding Flags
# ──────────────────────────────────────────────────────────────────────────────

FREESTANDING_CLANG_FLAGS: Tuple[str, ...] = (
    "-S",
    "-emit-llvm",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-vectorize",
    "-fno-slp-vectorize",
    "-fno-jump-tables",
    "-fno-stack-protector",
    "-fno-unwind-tables",
    "-fno-asynchronous-unwind-tables",
    "-mllvm", "-disable-loop-idiom-all",
    "-mllvm", "-disable-loop-idiom-vectorize-all",
)

VANILLA_CLANG_FLAGS: Tuple[str, ...] = (
    "-S",
    "-emit-llvm",
)


def find_clang(override: Optional[str] = None) -> str:
    """Locate a usable `clang` binary on this host."""
    candidates: List[str] = []
    if override:
        candidates.append(override)
    env_clang = os.environ.get("IKV_CLANG")
    if env_clang:
        candidates.append(env_clang)

    for name in ("clang", "clang-20", "clang-19", "clang-18", "clang-17", "clang-16", "clang-15"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    # Check elan / Lean4 bundled LLVM toolchain (present on this WSL box)
    elan_glob = str(Path.home() / ".elan" / "toolchains" / "*" / "bin" / "clang")
    for p in sorted(glob.glob(elan_glob), reverse=True):
        candidates.append(p)

    # Check standard Linux /usr/lib/llvm-*/bin/clang
    for p in sorted(glob.glob("/usr/lib/llvm-*/bin/clang"), reverse=True):
        candidates.append(p)

    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    raise FileNotFoundError(
        "No usable `clang` binary found. Install clang or set IKV_CLANG=/path/to/clang."
    )


def find_llvm_as() -> Optional[str]:
    for name in ("llvm-as", "llvm-as-20", "llvm-as-19", "llvm-as-18", "llvm-as-17"):
        found = shutil.which(name)
        if found:
            return found
    for p in sorted(glob.glob("/usr/lib/llvm-*/bin/llvm-as"), reverse=True):
        if os.access(p, os.X_OK):
            return p
    return None


def validate_ir_syntax(ir_text: str) -> Tuple[bool, str]:
    """
    Validate LLVM IR syntax via `llvm-as` if installed, or via `llvmlite.binding`
    (LLVM 20 native parser/verifier) as a zero-subprocess fallback.
    """
    llvm_as = find_llvm_as()
    if llvm_as:
        proc = subprocess.run(
            [llvm_as, "-", "-o", os.devnull],
            input=ir_text,
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            return True, f"llvm-as ({llvm_as})"
        return False, proc.stderr.strip()

    try:
        import llvmlite.binding as llvm  # type: ignore
        mod = llvm.parse_assembly(ir_text)
        mod.verify()
        ver = ".".join(str(x) for x in llvm.llvm_version_info)
        return True, f"llvmlite (LLVM {ver})"
    except ImportError:
        return True, "skipped (neither llvm-as nor llvmlite available)"
    except Exception as exc:
        return False, str(exc)


# ──────────────────────────────────────────────────────────────────────────────
# Exceptions & Result Containers
# ──────────────────────────────────────────────────────────────────────────────

class IKVVerificationError(RuntimeError):
    """Raised when the mandatory `ikv_ir_verifier` gate rejects LLVM IR."""

    def __init__(self, result: VerificationResult):
        self.result = result
        super().__init__(result.format_report())


@dataclass
class ClangEmitResult:
    ir_text: str
    command: List[str]
    clang_bin: str
    stderr: str = ""


@dataclass
class CompiledWeightsBundle:
    func_name: str
    ir_text: str
    canonical_func_ir: str
    verification: VerificationResult
    model: object
    var_to_reg: Dict[str, int]
    out_reg: int


# ──────────────────────────────────────────────────────────────────────────────
# C -> LLVM IR Compilation & Mandatory Verification Gate
# ──────────────────────────────────────────────────────────────────────────────

def compile_c_to_ir(
    c_source: str,
    opt_level: str = "O2",
    freestanding: bool = True,
    extra_flags: Optional[Sequence[str]] = None,
    clang_bin: Optional[str] = None,
    filename: str = "input.c",
) -> ClangEmitResult:
    """Compile C source text to textual LLVM IR (.ll)."""
    clang = find_clang(clang_bin)
    opt_flag = opt_level if opt_level.startswith("-") else f"-{opt_level}"

    base_flags = list(FREESTANDING_CLANG_FLAGS if freestanding else VANILLA_CLANG_FLAGS)
    # Place opt_flag BEFORE base_flags so -O2/-O3 cannot re-enable -fvectorize / -fslp-vectorize!
    cmd = [clang, opt_flag] + base_flags
    if extra_flags:
        cmd.extend(extra_flags)

    with tempfile.TemporaryDirectory(prefix="ikv_clang_") as tmpdir:
        base_name = os.path.basename(filename)
        if not base_name.endswith(".c"):
            base_name += ".c"
        c_path = os.path.join(tmpdir, base_name)
        ll_path = os.path.join(tmpdir, base_name[:-2] + ".ll")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_source)

        full_cmd = cmd + ["-o", ll_path, c_path]
        proc = subprocess.run(full_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"clang failed (exit {proc.returncode}):\n"
                f"  cmd: {' '.join(full_cmd)}\n"
                f"  stderr: {proc.stderr.strip()}"
            )
        with open(ll_path, "r", encoding="utf-8") as f:
            ir_text = f.read()

    return ClangEmitResult(
        ir_text=ir_text,
        command=full_cmd,
        clang_bin=clang,
        stderr=proc.stderr,
    )


def compile_and_verify(
    c_source: str,
    profile: str = "llvm2weights",
    opt_level: str = "O2",
    strict_bounds: bool = False,
    freestanding: bool = True,
    extra_flags: Optional[Sequence[str]] = None,
    extra_allowed_symbols: Optional[Set[str]] = None,
    clang_bin: Optional[str] = None,
    filename: str = "input.c",
) -> Tuple[ClangEmitResult, VerificationResult]:
    """
    Compile C source to LLVM IR and run `ikv_ir_verifier` as a mandatory gate.
    Raises `IKVVerificationError` if any verification error is found.
    """
    emit = compile_c_to_ir(
        c_source,
        opt_level=opt_level,
        freestanding=freestanding,
        extra_flags=extra_flags,
        clang_bin=clang_bin,
        filename=filename,
    )
    ll_name = filename[:-2] + ".ll" if filename.endswith(".c") else filename + ".ll"
    ver = verify_ir(
        emit.ir_text,
        filename=ll_name,
        profile=profile,
        strict_bounds=strict_bounds,
        extra_allowed_symbols=extra_allowed_symbols,
    )
    if not ver.ok:
        raise IKVVerificationError(ver)
    return emit, ver


# ──────────────────────────────────────────────────────────────────────────────
# Function Extraction & Scalar Canonicalization for `llvm_bridge_v2`
# ──────────────────────────────────────────────────────────────────────────────

def extract_function_ir(ir_text: str, func_name: str) -> str:
    """Extract the full `define ... @func_name(...) { ... }` block from LLVM IR."""
    pattern = rf"(define\s+[^\n]*@{re.escape(func_name)}\s*\([^\n]*\)[^{{]*\{{.*?\n\}})"
    m = re.search(pattern, ir_text, re.DOTALL)
    if not m:
        raise ValueError(f"Function @{func_name} not found in LLVM IR")
    return m.group(1)


def lower_intrinsics_for_bridge(func_ir: str) -> str:
    """
    Canonicalize Clang 19 pure-scalar idioms into the exact instruction set parsed
    by `lib/llvm_bridge_v2.py` (`add`, `sub`, `mul`, `icmp slt|sgt|eq`, `select`):
      - `@llvm.smax.i32(i32 A, i32 B)` -> `icmp slt` + `select`
      - `@llvm.smin.i32(i32 A, i32 B)` -> `icmp slt` + `select`
      - `@llvm.abs.i32(i32 A, i1 ...)` -> `icmp slt A, 0` + `sub 0, A` + `select`
      - `shl [nsw|nuw] i32 A, K` (const K) -> `mul i32 A, (1 << K)`
    """
    out_lines: List[str] = []
    tmp_id = 0

    for line in func_ir.splitlines():
        s = line.strip()
        # Strip LLVM 19 noundef/disjoint/exact flags inside instructions (preserve define line)
        if not s.startswith("define"):
            s_clean = re.sub(r"\b(nsw|nuw|exact|noundef|disjoint)\b", "", s)
            s_clean = re.sub(r"\s+", " ", s_clean).strip()
        else:
            s_clean = s

        # @llvm.smax.i32(i32 A, i32 B)
        m_smax = re.match(
            r"%(\w+)\s*=\s*(?:tail\s+)?call\s+i32\s+@llvm\.smax\.i32\(\s*i32\s+([^,]+),\s*i32\s+([^)]+)\)",
            s_clean,
        )
        if m_smax:
            dst, a, b = m_smax.group(1), m_smax.group(2).strip(), m_smax.group(3).strip()
            cmp_r = f"__smax_cmp_{tmp_id}"
            tmp_id += 1
            out_lines.append(f"  %{cmp_r} = icmp slt i32 {a}, {b}")
            out_lines.append(f"  %{dst} = select i1 %{cmp_r}, i32 {b}, i32 {a}")
            continue

        # @llvm.smin.i32(i32 A, i32 B)
        m_smin = re.match(
            r"%(\w+)\s*=\s*(?:tail\s+)?call\s+i32\s+@llvm\.smin\.i32\(\s*i32\s+([^,]+),\s*i32\s+([^)]+)\)",
            s_clean,
        )
        if m_smin:
            dst, a, b = m_smin.group(1), m_smin.group(2).strip(), m_smin.group(3).strip()
            cmp_r = f"__smin_cmp_{tmp_id}"
            tmp_id += 1
            out_lines.append(f"  %{cmp_r} = icmp slt i32 {a}, {b}")
            out_lines.append(f"  %{dst} = select i1 %{cmp_r}, i32 {a}, i32 {b}")
            continue

        # @llvm.abs.i32(i32 A, i1 poison/false/true)
        m_abs = re.match(
            r"%(\w+)\s*=\s*(?:tail\s+)?call\s+i32\s+@llvm\.abs\.i32\(\s*i32\s+([^,]+),\s*i1\s+[^)]+\)",
            s_clean,
        )
        if m_abs:
            dst, a = m_abs.group(1), m_abs.group(2).strip()
            cmp_r = f"__abs_cmp_{tmp_id}"
            neg_r = f"__abs_neg_{tmp_id}"
            tmp_id += 1
            out_lines.append(f"  %{cmp_r} = icmp slt i32 {a}, 0")
            out_lines.append(f"  %{neg_r} = sub i32 0, {a}")
            out_lines.append(f"  %{dst} = select i1 %{cmp_r}, i32 %{neg_r}, i32 {a}")
            continue

        # shl i32 A, K (constant shift -> mul by 2^K)
        m_shl = re.match(r"%(\w+)\s*=\s*shl\s+i32\s+([^,]+),\s*(\d+)$", s_clean)
        if m_shl:
            dst, a, k = m_shl.group(1), m_shl.group(2).strip(), int(m_shl.group(3))
            out_lines.append(f"  %{dst} = mul i32 {a}, {1 << k}")
            continue

        out_lines.append(line)

    return "\n".join(out_lines)


def _find_return_var(func_ir: str) -> Optional[str]:
    m = re.search(r"\bret\s+i\d+\s+%(\w+)", func_ir)
    return m.group(1) if m else None


def compile_c_to_weights(
    c_source: str,
    func_name: str,
    opt_level: str = "O1",
    profile: str = "llvm2weights",
    strict_bounds: bool = False,
    num_registers: int = 16,
    d_model: int = 8,
    clang_bin: Optional[str] = None,
    filename: str = "input.c",
) -> CompiledWeightsBundle:
    """
    Full verified pipeline:
      C source -> freestanding Clang -> MANDATORY `ikv_ir_verifier` gate
               -> scalar canonicalization -> `llvm_bridge_v2.ClangIRCompiler`
               -> PyTorch transformer weights .
    """
    emit, ver = compile_and_verify(
        c_source,
        profile=profile,
        opt_level=opt_level,
        strict_bounds=strict_bounds,
        freestanding=True,
        clang_bin=clang_bin,
        filename=filename,
    )

    func_ir = extract_function_ir(emit.ir_text, func_name)
    canon_ir = lower_intrinsics_for_bridge(func_ir)

    # Import existing untouched llvm_bridge_v2
    from llvm_bridge_v2 import ClangIRCompiler  # noqa: E402

    compiler = ClangIRCompiler(num_registers=num_registers, d_model=d_model)
    model, var_to_reg = compiler.compile_ir(canon_ir)

    ret_var = _find_return_var(canon_ir)
    if ret_var and ret_var in var_to_reg:
        out_reg = var_to_reg[ret_var]
    else:
        non_const = [r for name, r in var_to_reg.items() if not name.startswith("__")]
        out_reg = max(non_const) if non_const else max(var_to_reg.values())

    return CompiledWeightsBundle(
        func_name=func_name,
        ir_text=emit.ir_text,
        canonical_func_ir=canon_ir,
        verification=ver,
        model=model,
        var_to_reg=var_to_reg,
        out_reg=out_reg,
    )


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ikv_clang_driver.py",
        description="Freestanding Clang -> ikv_ir_verifier -> llvm2weights / IKV cartridge driver",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile C source freestanding and verify IKV static invariants")
    p_comp.add_argument("file", help="Path to .c source file")
    p_comp.add_argument("--func", default=None, help="Function name to lower/estimate")
    p_comp.add_argument("--opt", default="O2", choices=("O0", "O1", "O2", "O3", "Os"), help="Optimization level")
    p_comp.add_argument("--profile", default="llvm2weights", choices=("llvm2weights",))
    p_comp.add_argument("--strict-bounds", action="store_true")
    p_comp.add_argument("--vanilla", action="store_true", help="Disable freestanding flags (for testing V0002 detection)")
    p_comp.add_argument("--emit-ir", default=None, help="Optional path to write emitted .ll file")
    p_comp.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "compile":
        if not os.path.exists(args.file):
            print(f"error: file not found: {args.file}", file=sys.stderr)
            return 2
        with open(args.file, "r", encoding="utf-8") as f:
            c_src = f.read()

        emit = compile_c_to_ir(
            c_src,
            opt_level=args.opt,
            freestanding=not args.vanilla,
            filename=args.file,
        )
        if args.emit_ir:
            with open(args.emit_ir, "w", encoding="utf-8") as f:
                f.write(emit.ir_text)

        ll_name = args.file[:-2] + ".ll" if args.file.endswith(".c") else args.file + ".ll"
        ver = verify_ir(
            emit.ir_text,
            filename=ll_name,
            profile=args.profile,
            strict_bounds=args.strict_bounds,
        )


        if args.json:
            payload = {
                "clang_bin": emit.clang_bin,
                "command": emit.command,
                "verification": ver.to_dict(),
            }
            print(json.dumps(payload, indent=2))
        else:
            print(ver.format_report())
        return 0 if ver.ok else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
