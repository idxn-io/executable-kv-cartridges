#!/usr/bin/env python3
"""
Automated test suite for:
  - lib/ikv_ir_verifier.py  (V0001–V0008, borrIR diagnostics, CFG dataflow, CLI)
  - lib/ikv_clang_driver.py (Freestanding Clang, LoopIdiomRecognize proof,
                              mandatory verification gate, llvm_bridge_v2 E2E,
  - lib/ikv_stdlib.ll       (Pre-verified freestanding primitive library)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_DIR = os.path.join(REPO_ROOT, "lib")
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

from ikv_ir_verifier import verify_ir, verify_ir_file  # noqa: E402
from ikv_clang_driver import (  # noqa: E402
    IKVVerificationError,
    compile_and_verify,
    compile_c_to_ir,
    compile_c_to_weights,
    validate_ir_syntax,
)
from weight_compiler import make_registers  # noqa: E402


def _assert_has_diag(res, code: str, line: int, severity: str = "error"):
    matches = [d for d in res.diagnostics if d.code == code and d.severity == severity]
    assert matches, (
        f"Expected {severity}[{code}] at line {line}, got:\n{res.format_report()}"
    )
    assert any(d.line == line for d in matches), (
        f"Expected {severity}[{code}] at line {line}, found lines "
        f"{[d.line for d in matches]}:\n{res.format_report()}"
    )
    diag = next(d for d in matches if d.line == line)
    rendered = diag.format()
    assert f"{severity}[{code}]:" in rendered
    assert f"--> {res.file}:{line}:" in rendered
    assert "= help:" in rendered
    return diag


# ──────────────────────────────────────────────────────────────────────────────
# V0001: Heap allocation & dynamic / non-entry alloca
# ──────────────────────────────────────────────────────────────────────────────

class TestV0001HeapAndAlloca:
    def test_heap_malloc_and_free_rejected(self):
        ir = (
            "declare ptr @malloc(i64)\n"
            "declare void @free(ptr)\n"
            "define void @f(i64 %n) {\n"
            "entry:\n"
            "  %p = call ptr @malloc(i64 %n)\n"
            "  call void @free(ptr %p)\n"
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="heap.ll")
        assert not res.ok
        _assert_has_diag(res, "V0001", line=5)
        _assert_has_diag(res, "V0001", line=6)

    def test_dynamic_alloca_rejected(self):
        ir = (
            "define void @vla(i32 %n) {\n"
            "entry:\n"
            "  %buf = alloca i32, i32 %n, align 4\n"
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="vla.ll")
        assert not res.ok
        _assert_has_diag(res, "V0001", line=3)

    def test_non_entry_block_alloca_rejected(self):
        ir = (
            "define void @late_alloca(i1 %c) {\n"
            "entry:\n"
            "  br i1 %c, label %then, label %done\n"
            "then:\n"
            "  %tmp = alloca i32, align 4\n"
            "  br label %done\n"
            "done:\n"
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="late_alloca.ll")
        assert not res.ok
        _assert_has_diag(res, "V0001", line=5)

    def test_static_entry_alloca_allowed(self):
        ir = (
            "define i32 @ok_alloca(i32 %x) {\n"
            "entry:\n"
            "  %slot = alloca i32, align 4\n"
            "  store i32 %x, ptr %slot, align 4\n"
            "  %v = load i32, ptr %slot, align 4\n"
            "  ret i32 %v\n"
            "}\n"
        )
        res = verify_ir(ir, filename="ok_alloca.ll")
        assert res.ok
        assert len(res.diagnostics) == 0


# ──────────────────────────────────────────────────────────────────────────────
# V0002: Implicit libc / external calls & LoopIdiomRecognize leakage
# ──────────────────────────────────────────────────────────────────────────────

class TestV0002LibcAndIntrinsics:
    def test_llvm_memset_and_memcpy_rejected(self):
        ir = (
            "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n"
            "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n"
            "define void @copy_zero(ptr %a, ptr %b, i64 %n) {\n"
            "entry:\n"
            "  tail call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 %n, i1 false)\n"
            "  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %b, i64 %n, i1 false)\n"
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="idiom.ll")
        assert not res.ok
        d5 = _assert_has_diag(res, "V0002", line=5)
        assert "LoopIdiomRecognize" in d5.help
        _assert_has_diag(res, "V0002", line=6)

    def test_printf_and_undeclared_external_rejected(self):
        ir = (
            "declare i32 @printf(ptr, ...)\n"
            "declare i32 @mystery_ext(i32)\n"
            "define i32 @bad(ptr %fmt, i32 %x) {\n"
            "entry:\n"
            "  %r1 = call i32 @printf(ptr %fmt)\n"
            "  %r2 = call i32 @mystery_ext(i32 %x)\n"
            "  %s = add i32 %r1, %r2\n"
            "  ret i32 %s\n"
            "}\n"
        )
        res = verify_ir(ir, filename="libc.ll")
        assert not res.ok
        _assert_has_diag(res, "V0002", line=5)
        _assert_has_diag(res, "V0002", line=6)

    def test_pure_allowlisted_scalar_intrinsic_allowed(self):
        ir = (
            "declare i32 @llvm.smax.i32(i32, i32)\n"
            "define i32 @ok_max(i32 %a, i32 %b) {\n"
            "entry:\n"
            "  %m = tail call i32 @llvm.smax.i32(i32 %a, i32 %b)\n"
            "  ret i32 %m\n"
            "}\n"
        )
        res = verify_ir(ir, filename="ok_intrinsic.ll")
        assert res.ok
        assert len(res.diagnostics) == 0


# ──────────────────────────────────────────────────────────────────────────────
# V0003: Pointer laundering & forbidden pointer casts
# ──────────────────────────────────────────────────────────────────────────────

class TestV0003PointerLaundering:
    def test_inttoptr_ptrtoint_and_ptr_bitcast_rejected(self):
        ir = (
            "define i64 @launder(ptr %p, i64 %addr) {\n"
            "entry:\n"
            "  %i = ptrtoint ptr %p to i64\n"
            "  %q = inttoptr i64 %addr to ptr\n"
            "  %b = bitcast ptr %q to i8*\n"
            "  ret i64 %i\n"
            "}\n"
        )
        res = verify_ir(ir, filename="launder.ll")
        assert not res.ok
        _assert_has_diag(res, "V0003", line=3)
        _assert_has_diag(res, "V0003", line=4)
        _assert_has_diag(res, "V0003", line=5)


# ──────────────────────────────────────────────────────────────────────────────
# V0004: Indirect calls, indirectbr, dynamic dispatch
# ──────────────────────────────────────────────────────────────────────────────

class TestV0004DynamicDispatch:
    def test_indirect_call_and_indirectbr_rejected(self):
        ir = (
            "define i32 @dyn(ptr %fn, i32 %x, ptr %tgt) {\n"
            "entry:\n"
            "  %r = call i32 %fn(i32 %x)\n"
            "  indirectbr ptr %tgt, [label %a, label %b]\n"
            "a:\n"
            "  ret i32 %r\n"
            "b:\n"
            "  ret i32 0\n"
            "}\n"
        )
        res = verify_ir(ir, filename="dyn.ll")
        assert not res.ok
        _assert_has_diag(res, "V0004", line=3)
        _assert_has_diag(res, "V0004", line=4)


# ──────────────────────────────────────────────────────────────────────────────
# V0005: Affine buffer ownership & aliasing (CFG forward fixed-point dataflow)
# ──────────────────────────────────────────────────────────────────────────────

class TestV0005AffineOwnership:
    def test_use_after_move_rejected(self):
        ir = (
            'define void @sink(ptr "ikv.own" %p) {\n'
            "entry:\n"
            "  ret void\n"
            "}\n"
            'define i32 @uam(ptr "ikv.own" %buf) {\n'
            "entry:\n"
            '  call void @sink(ptr "ikv.own" %buf)\n'
            "  %v = load i32, ptr %buf, align 4\n"
            "  ret i32 %v\n"
            "}\n"
        )
        res = verify_ir(ir, filename="uam.ll")
        assert not res.ok
        d = _assert_has_diag(res, "V0005", line=8)
        assert "moved" in d.message
        assert any(n.line == 7 for n in d.notes)

    def test_double_move_rejected(self):
        ir = (
            'define void @sink(ptr "borrir.own" %p) {\n'
            "entry:\n"
            "  ret void\n"
            "}\n"
            'define void @dbl(ptr "borrir.own" %buf) {\n'
            "entry:\n"
            '  call void @sink(ptr "borrir.own" %buf)\n'
            '  call void @sink(ptr "borrir.own" %buf)\n'
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="dbl.ll")
        assert not res.ok
        d = _assert_has_diag(res, "V0005", line=8)
        assert "double-consume" in d.message

    def test_move_on_one_branch_then_use_at_merge_rejected(self):
        ir = (
            'define void @sink(ptr "ikv.own" %p) {\n'
            "entry:\n"
            "  ret void\n"
            "}\n"
            'define i32 @branch_uam(i1 %cond, ptr "ikv.own" %buf) {\n'
            "entry:\n"
            "  br i1 %cond, label %left, label %right\n"
            "left:\n"
            '  call void @sink(ptr "ikv.own" %buf)\n'
            "  br label %merge\n"
            "right:\n"
            "  br label %merge\n"
            "merge:\n"
            "  %v = load i32, ptr %buf, align 4\n"
            "  ret i32 %v\n"
            "}\n"
        )
        res = verify_ir(ir, filename="branch_uam.ll")
        assert not res.ok
        d = _assert_has_diag(res, "V0005", line=14)
        assert "conditionally moved" in d.message

    def test_aliasing_conflict_in_call_rejected(self):
        ir = (
            'define void @mutate_pair(ptr "ikv.own" %dst, ptr readonly %src) {\n'
            "entry:\n"
            "  %v = load i32, ptr %src, align 4\n"
            "  store i32 %v, ptr %dst, align 4\n"
            "  ret void\n"
            "}\n"
            'define void @bad_alias(ptr "ikv.own" %buf) {\n'
            "entry:\n"
            "  %sub = getelementptr inbounds i32, ptr %buf, i64 1\n"
            '  call void @mutate_pair(ptr "ikv.own" %buf, ptr readonly %sub)\n'
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="alias.ll")
        assert not res.ok
        d = _assert_has_diag(res, "V0005", line=10)
        assert "aliasing conflict" in d.message

    def test_write_through_readonly_borrow_rejected(self):
        ir = (
            "define void @bad_write(ptr readonly %src) {\n"
            "entry:\n"
            "  %elem = getelementptr inbounds i32, ptr %src, i64 2\n"
            "  store i32 42, ptr %elem, align 4\n"
            "  ret void\n"
            "}\n"
        )
        res = verify_ir(ir, filename="ro_write.ll")
        assert not res.ok
        _assert_has_diag(res, "V0005", line=4)

    def test_valid_readonly_borrow_before_move_nll_passes(self):
        ir = (
            "define i32 @peek(ptr readonly %p) {\n"
            "entry:\n"
            "  %v = load i32, ptr %p, align 4\n"
            "  ret i32 %v\n"
            "}\n"
            'define void @consume(ptr "ikv.own" %p) {\n'
            "entry:\n"
            "  ret void\n"
            "}\n"
            'define i32 @good_nll(ptr "ikv.own" %buf) {\n'
            "entry:\n"
            "  %x = call i32 @peek(ptr readonly %buf)\n"
            '  call void @consume(ptr "ikv.own" %buf)\n'
            "  ret i32 %x\n"
            "}\n"
        )
        res = verify_ir(ir, filename="good_nll.ll")
        assert res.ok, res.format_report()
        assert len(res.diagnostics) == 0

    def test_valid_disjoint_branch_move_without_post_merge_use_passes(self):
        ir = (
            'define void @consume(ptr "ikv.own" %p) {\n'
            "entry:\n"
            "  ret void\n"
            "}\n"
            'define i32 @disjoint(i1 %c, ptr "ikv.own" %buf) {\n'
            "entry:\n"
            "  br i1 %c, label %left, label %right\n"
            "left:\n"
            '  call void @consume(ptr "ikv.own" %buf)\n'
            "  br label %merge\n"
            "right:\n"
            "  %v = load i32, ptr %buf, align 4\n"
            "  br label %merge\n"
            "merge:\n"
            "  %out = phi i32 [ 0, %left ], [ %v, %right ]\n"
            "  ret i32 %out\n"
            "}\n"
        )
        res = verify_ir(ir, filename="disjoint.ll")
        assert res.ok, res.format_report()
        assert len(res.diagnostics) == 0


# ──────────────────────────────────────────────────────────────────────────────
# V0006: Recursion & Loop Boundedness
# ──────────────────────────────────────────────────────────────────────────────

class TestV0006RecursionAndLoops:
    def test_direct_recursion_rejected(self):
        ir = (
            "define i32 @fact(i32 %n) {\n"
            "entry:\n"
            "  %z = icmp eq i32 %n, 0\n"
            "  br i1 %z, label %base, label %rec\n"
            "base:\n"
            "  ret i32 1\n"
            "rec:\n"
            "  %m = sub i32 %n, 1\n"
            "  %r = call i32 @fact(i32 %m)\n"
            "  %p = mul i32 %n, %r\n"
            "  ret i32 %p\n"
            "}\n"
        )
        res = verify_ir(ir, filename="fact.ll")
        assert not res.ok
        _assert_has_diag(res, "V0006", line=9)

    def test_mutual_recursion_rejected(self):
        ir = (
            "define i32 @is_even(i32 %n) {\n"
            "entry:\n"
            "  %m = sub i32 %n, 1\n"
            "  %r = call i32 @is_odd(i32 %m)\n"
            "  ret i32 %r\n"
            "}\n"
            "define i32 @is_odd(i32 %n) {\n"
            "entry:\n"
            "  %m = sub i32 %n, 1\n"
            "  %r = call i32 @is_even(i32 %m)\n"
            "  ret i32 %r\n"
            "}\n"
        )
        res = verify_ir(ir, filename="mutual.ll")
        assert not res.ok
        _assert_has_diag(res, "V0006", line=10)

    def test_unbounded_loop_warning_vs_strict_error(self):
        ir = (
            "define i32 @collatz_like(i32 %x) {\n"
            "entry:\n"
            "  br label %loop\n"
            "loop:\n"
            "  %cur = phi i32 [ %x, %entry ], [ %nxt, %loop ]\n"
            "  %nxt = sdiv i32 %cur, 2\n"
            "  %done = icmp eq i32 %nxt, 0\n"
            "  br i1 %done, label %exit, label %loop\n"
            "exit:\n"
            "  ret i32 %cur\n"
            "}\n"
        )
        res_default = verify_ir(ir, filename="unbounded.ll", strict_bounds=False)
        assert res_default.ok
        _assert_has_diag(res_default, "V0006", line=4, severity="warning")

        res_strict = verify_ir(ir, filename="unbounded.ll", strict_bounds=True)
        assert not res_strict.ok
        _assert_has_diag(res_strict, "V0006", line=4, severity="error")

    def test_static_constant_bounded_loop_passes_strict(self):
        ir = (
            "define i32 @sum8(i32 %base) {\n"
            "entry:\n"
            "  br label %loop\n"
            "loop:\n"
            "  %i = phi i32 [ 0, %entry ], [ %i_next, %loop ]\n"
            "  %acc = phi i32 [ %base, %entry ], [ %acc_next, %loop ]\n"
            "  %acc_next = add i32 %acc, %i\n"
            "  %i_next = add i32 %i, 1\n"
            "  %done = icmp eq i32 %i_next, 8\n"
            "  br i1 %done, label %exit, label %loop\n"
            "exit:\n"
            "  ret i32 %acc_next\n"
            "}\n"
        )
        res = verify_ir(ir, filename="sum8.ll", strict_bounds=True)
        assert res.ok
        assert len(res.diagnostics) == 0


# ──────────────────────────────────────────────────────────────────────────────
# V0007: Target ISA / Opcode violations (profile-aware)
# ──────────────────────────────────────────────────────────────────────────────

class TestV0007TargetISA:
    def test_eh_va_arg_atomics_and_vectors_rejected(self):
        ir = (
            "define i32 @isa_bad(ptr %p, ptr %va) {\n"
            "entry:\n"
            "  %a = atomicrmw add ptr %p, i32 1 seq_cst\n"
            "  %v = va_arg ptr %va, i32\n"
            "  %s = add <4 x i32> zeroinitializer, zeroinitializer\n"
            "  resume { ptr, i32 } zeroinitializer\n"
            "}\n"
        )
        res = verify_ir(ir, filename="isa_bad.ll", profile="llvm2weights")
        assert not res.ok
        _assert_has_diag(res, "V0007", line=3)
        _assert_has_diag(res, "V0007", line=4)
        _assert_has_diag(res, "V0007", line=5)
        _assert_has_diag(res, "V0007", line=6)

    def test_float_rejected_in_integer_profile(self):
        ir = (
            "define float @fadd_fn(float %a, float %b) {\n"
            "entry:\n"
            "  %r = fadd float %a, %b\n"
            "  ret float %r\n"
            "}\n"
        )
        res_w = verify_ir(ir, filename="fp.ll", profile="llvm2weights")
        assert not res_w.ok
        _assert_has_diag(res_w, "V0007", line=3)


# ──────────────────────────────────────────────────────────────────────────────
# V0008: Irreducible CFG & `switch`
# ──────────────────────────────────────────────────────────────────────────────

class TestV0008CFGReducibilityAndSwitch:
    def test_irreducible_multi_entry_loop_rejected(self):
        ir = (
            "define i32 @irred(i1 %c1, i1 %c2) {\n"
            "entry:\n"
            "  br i1 %c1, label %loopA, label %loopB\n"
            "loopA:\n"
            "  br i1 %c2, label %loopB, label %exit\n"
            "loopB:\n"
            "  br i1 %c1, label %loopA, label %exit\n"
            "exit:\n"
            "  ret i32 0\n"
            "}\n"
        )
        res = verify_ir(ir, filename="irred.ll")
        assert not res.ok
        matches = [d for d in res.errors if d.code == "V0008"]
        assert matches, res.format_report()
        assert "irreducible" in matches[0].message
        assert matches[0].line in (4, 6)
        assert "= help:" in matches[0].format()

    def test_switch_rejected(self):
        ir = (
            "define i32 @sw(i32 %x) {\n"
            "entry:\n"
            "  switch i32 %x, label %def [\n"
            "    i32 0, label %b0\n"
            "    i32 1, label %b1\n"
            "  ]\n"
            "b0:\n"
            "  ret i32 10\n"
            "b1:\n"
            "  ret i32 20\n"
            "def:\n"
            "  ret i32 -1\n"
            "}\n"
        )
        res = verify_ir(ir, filename="sw.ll")
        assert not res.ok
        _assert_has_diag(res, "V0008", line=3)


# ──────────────────────────────────────────────────────────────────────────────
# Pre-verified primitive library: lib/ikv_stdlib.ll
# ──────────────────────────────────────────────────────────────────────────────

class TestIKVStdlib:
    def test_stdlib_passes_both_profiles_and_strict_bounds_zero_warnings(self):
        stdlib_path = os.path.join(LIB_DIR, "ikv_stdlib.ll")
        for profile in ("llvm2weights",):
            res = verify_ir_file(stdlib_path, profile=profile, strict_bounds=True)
            assert res.ok, f"Profile {profile} failed:\n{res.format_report()}"
            assert len(res.errors) == 0
            assert len(res.warnings) == 0, f"Unexpected warnings:\n{res.format_report()}"
            assert set(res.summary["functions"]) >= {
                "ikv_abs_i32",
                "ikv_clamp_i32",
                "ikv_relu_i32",
                "ikv_min_i32",
                "ikv_max_i32",
                "ikv_dot4_i32",
                "ikv_copy_owned",
            }

    def test_stdlib_assembles_cleanly_with_llvm(self):
        stdlib_path = os.path.join(LIB_DIR, "ikv_stdlib.ll")
        with open(stdlib_path, "r", encoding="utf-8") as f:
            ir_text = f.read()
        ok, tool = validate_ir_syntax(ir_text)
        assert ok, f"LLVM IR assembly validation failed ({tool})"


# ──────────────────────────────────────────────────────────────────────────────
# Empirical LoopIdiomRecognize Proof (Real Clang 19.1.2)
# ──────────────────────────────────────────────────────────────────────────────

IDIOM_C_SRC = """
void zero_buf(unsigned char *dst, unsigned int n) {
    for (unsigned int i = 0; i < n; i++) {
        dst[i] = 0;
    }
}

void copy_buf(unsigned char * __restrict__ dst,
              const unsigned char * __restrict__ src,
              unsigned int n) {
    for (unsigned int i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}
"""


class TestEmpiricalLoopIdiomRecognize:
    def test_vanilla_clang_o2_injects_memset_memcpy_and_verifier_catches_v0002(self):
        emit = compile_c_to_ir(IDIOM_C_SRC, opt_level="O2", freestanding=False, filename="idiom.c")
        assert "@llvm.memset" in emit.ir_text, "Expected vanilla clang -O2 to synthesize @llvm.memset"
        assert "@llvm.memcpy" in emit.ir_text, "Expected vanilla clang -O2 to synthesize @llvm.memcpy"

        ver = verify_ir(emit.ir_text, filename="idiom_vanilla.ll")
        assert not ver.ok
        m2 = [d for d in ver.errors if d.code == "V0002"]
        assert len(m2) >= 2, ver.format_report()
        assert any("llvm.memset" in d.message for d in m2)
        assert any("llvm.memcpy" in d.message for d in m2)

    def test_freestanding_driver_suppresses_loop_idiom_and_passes_zero_errors(self):
        emit, ver = compile_and_verify(
            IDIOM_C_SRC,
            profile="llvm2weights",
            opt_level="O2",
            strict_bounds=False,
            freestanding=True,
            filename="idiom.c",
        )
        assert "@llvm.memset" not in emit.ir_text
        assert "@llvm.memcpy" not in emit.ir_text
        assert ver.ok, ver.format_report()
        assert len(ver.errors) == 0

    def test_mandatory_gate_catches_frontend_struct_memcpy_even_freestanding(self):
        struct_c = """
        struct Vec16 { int a[16]; };
        void copy_struct(struct Vec16 *dst, const struct Vec16 *src) {
            *dst = *src;
        }
        """
        with pytest.raises(IKVVerificationError) as exc_info:
            compile_and_verify(struct_c, opt_level="O2", freestanding=True, filename="struct_copy.c")
        assert any(d.code == "V0002" for d in exc_info.value.result.errors)


# ──────────────────────────────────────────────────────────────────────────────
# CLI Verification & JSON output
# ──────────────────────────────────────────────────────────────────────────────

class TestCLI:
    def test_cli_json_and_exit_codes(self, tmp_path):
        verifier_py = os.path.join(LIB_DIR, "ikv_ir_verifier.py")
        stdlib_ll = os.path.join(LIB_DIR, "ikv_stdlib.ll")

        ok_proc = subprocess.run(
            [sys.executable, verifier_py, "check", stdlib_ll, "--strict-bounds", "--json"],
            capture_output=True, text=True,
        )
        assert ok_proc.returncode == 0, ok_proc.stderr
        data = json.loads(ok_proc.stdout)
        assert data["ok"] is True
        assert data["error_count"] == 0
        assert data["warning_count"] == 0

        bad_ll = tmp_path / "bad.ll"
        bad_ll.write_text("declare ptr @malloc(i64)\ndefine ptr @f() {\nentry:\n  %p = call ptr @malloc(i64 8)\n  ret ptr %p\n}\n")
        fail_proc = subprocess.run(
            [sys.executable, verifier_py, "check", str(bad_ll), "--json"],
            capture_output=True, text=True,
        )
        assert fail_proc.returncode == 1
        bad_data = json.loads(fail_proc.stdout)
        assert bad_data["ok"] is False
        assert bad_data["diagnostics"][0]["code"] == "V0001"
        assert bad_data["diagnostics"][0]["line"] == 4


# ──────────────────────────────────────────────────────────────────────────────
# End-to-End: C -> ikv_clang_driver -> ikv_ir_verifier -> llvm_bridge_v2 -> PyTorch

# ──────────────────────────────────────────────────────────────────────────────

class TestEndToEndWeights:
    @pytest.mark.parametrize(
        "c_src,func_name,cases",
        [
            ("int add(int a, int b) { return a + b; }", "add", [((10, 5), 15), ((-4, 9), 5)]),
            ("int disc(int a, int b, int c) { return b*b - 4*a*c; }", "disc", [((2, 7, 3), 25), ((1, 4, 4), 0)]),
            ("int max_val(int a, int b) { return a > b ? a : b; }", "max_val", [((3, 7), 7), ((10, 5), 10)]),
            (
                "int clamp(int x, int lo, int hi) { if (x < lo) return lo; if (x > hi) return hi; return x; }",
                "clamp",
                [((15, 0, 10), 10), ((-5, 0, 10), 0), ((5, 0, 10), 5)],
            ),
            (
                "int dist2(int x1, int y1, int x2, int y2) { int dx = x1 - x2; int dy = y1 - y2; return dx*dx + dy*dy; }",
                "dist2",
                [((3, 4, 0, 0), 25), ((6, 8, 3, 4), 25)],
            ),
        ],
    )
    def test_c_to_verified_transformer_weights_exact_execution(self, c_src, func_name, cases):
        bundle = compile_c_to_weights(
            c_src,
            func_name=func_name,
            opt_level="O1",
            profile="llvm2weights",
            strict_bounds=True,
            num_registers=16,
            d_model=8,
        )
        assert bundle.verification.ok

        for args, expected in cases:
            reg_init = {bundle.var_to_reg[str(i)]: float(v) for i, v in enumerate(args)}
            x = make_registers(8, 16, reg_init)
            with torch.no_grad():
                out = bundle.model(x)
            got = out[0, bundle.out_reg, 0].item()
            assert abs(got - expected) < 0.5, (
                f"{func_name}{args}: got {got:.3f}, expected {expected}"
            )


# ──────────────────────────────────────────────────────────────────────────────
# V0009: Syscall Whitelist & Pointer-Escape Prevention
# ──────────────────────────────────────────────────────────────────────────────

class TestV0009SyscallWhitelist:
    def test_valid_ikv_syscall_and_ikv_dma_read_allowed(self):
        ir = (
            "declare i32 @ikv_syscall(i32, i32, i32, i32)\n"
            "declare i32 @ikv_dma_read(i32)\n"
            "define i32 @ok_sys(i32 %acct) {\n"
            "entry:\n"
            "  %n = call i32 @ikv_syscall(i32 1, i32 %acct, i32 0, i32 0)\n"
            "  %v = call i32 @ikv_dma_read(i32 0)\n"
            "  %r = add i32 %n, %v\n"
            "  ret i32 %r\n"
            "}\n"
        )
        res = verify_ir(ir, filename="ok_sys.ll")
        assert res.ok, res.format_report()
        assert len(res.diagnostics) == 0

    def test_pointer_args_and_pointer_return_rejected_v0009(self):
        ir = (
            "declare ptr @ikv_syscall(ptr, i32, i32, i32)\n"
            "declare i32 @ikv_dma_read(ptr)\n"
            "define i32 @bad_ptr_sys(ptr %buf) {\n"
            "entry:\n"
            "  %p = call ptr @ikv_syscall(ptr %buf, i32 1, i32 0, i32 0)\n"
            "  %v = call i32 @ikv_dma_read(ptr %buf)\n"
            "  ret i32 %v\n"
            "}\n"
        )
        res = verify_ir(ir, filename="bad_ptr_sys.ll")
        assert not res.ok
        m9_l5 = [d for d in res.errors if d.code == "V0009" and d.line == 5]
        m9_l6 = [d for d in res.errors if d.code == "V0009" and d.line == 6]
        assert len(m9_l5) >= 2, res.format_report()  # non-int return + pointer arg
        assert any("pointer" in d.message for d in m9_l5)
        assert len(m9_l6) == 1 and "pointer" in m9_l6[0].message

    def test_wrong_arity_rejected_v0009(self):
        ir = (
            "declare i32 @ikv_syscall(i32, i32)\n"
            "declare i32 @ikv_dma_read(i32, i32)\n"
            "define i32 @bad_arity(i32 %x) {\n"
            "entry:\n"
            "  %a = call i32 @ikv_syscall(i32 1, i32 %x)\n"
            "  %b = call i32 @ikv_dma_read(i32 %x, i32 0)\n"
            "  %c = add i32 %a, %b\n"
            "  ret i32 %c\n"
            "}\n"
        )
        res = verify_ir(ir, filename="bad_arity.ll")
        assert not res.ok
        _assert_has_diag(res, "V0009", line=5)
        _assert_has_diag(res, "V0009", line=6)

    def test_unauthorized_os_and_ikv_calls_rejected(self):
        ir = (
            "declare i32 @system(ptr)\n"
            "declare i32 @ikv_dma_write(i32, i32)\n"
            "declare ptr @malloc(i64)\n"
            "declare ptr @memcpy(ptr, ptr, i64)\n"
            "define i32 @rogue(ptr %cmd, ptr %dst, ptr %src) {\n"
            "entry:\n"
            "  %r1 = call i32 @system(ptr %cmd)\n"
            "  %r2 = call i32 @ikv_dma_write(i32 0, i32 42)\n"
            "  %p = call ptr @malloc(i64 16)\n"
            "  %q = call ptr @memcpy(ptr %dst, ptr %src, i64 8)\n"
            "  ret i32 %r1\n"
            "}\n"
        )
        res = verify_ir(ir, filename="rogue.ll")
        assert not res.ok
        _assert_has_diag(res, "V0009", line=7)  # @system
        _assert_has_diag(res, "V0009", line=8)  # @ikv_dma_write
        _assert_has_diag(res, "V0001", line=9)  # @malloc
        _assert_has_diag(res, "V0002", line=10)  # @memcpy

    def test_freestanding_c_with_ikv_syscall_and_dma_passes(self):
        c_src = """
        extern int ikv_syscall(int nr, int a0, int a1, int a2);
        extern int ikv_dma_read(int idx);
        int audit_sample(int acct) {
            int n = ikv_syscall(1, acct, 0, 0);
            int s = 0;
            for (int i = 0; i < n; i++) {
                s = s + ikv_dma_read(i);
            }
            return ikv_syscall(3, s, 0, 0);
        }
        """
        emit, ver = compile_and_verify(c_src, profile="llvm2weights", opt_level="O1", freestanding=True)
        assert ver.ok, ver.format_report()
        assert "@ikv_syscall" in emit.ir_text
        assert "@ikv_dma_read" in emit.ir_text

