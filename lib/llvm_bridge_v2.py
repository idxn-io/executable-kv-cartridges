"""
LLVM IR Bridge v2 — Parses ACTUAL clang output directly.

Changes from v1:
- Handles 'nsw', 'nuw' flags
- Handles 'sgt' (signed greater than) via inverted CMPL
- Handles numbered registers (%0, %1, ...)
- Auto-discovers function arguments from 'define' line
- Ignores 'ret' instructions (return value is just last write)
- Handles negative constants (e.g., mul i32 %0, -4)
"""
import re
import sys
import subprocess
import tempfile
import os
import torch
import json
from datetime import datetime

sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP
)


class ClangIRCompiler:
    """Compiles clang LLVM IR output directly to transformer weights."""
    
    def __init__(self, num_registers=16, d_model=8):
        self.num_registers = num_registers
        self.d_model = d_model
        self.var_to_reg = {}
        self.next_reg = 0
        self.instructions = []
    
    def alloc_reg(self, var_name):
        if var_name in self.var_to_reg:
            return self.var_to_reg[var_name]
        reg = self.next_reg
        if reg >= self.num_registers:
            raise RuntimeError(f"Register overflow: need reg {reg}, only have {self.num_registers}")
        self.var_to_reg[var_name] = reg
        self.next_reg = reg + 1
        return reg
    
    def resolve_operand(self, operand):
        operand = operand.strip()
        if operand.startswith('%'):
            name = operand[1:]
            if name not in self.var_to_reg:
                raise RuntimeError(f"Undefined variable: %{name}")
            return self.var_to_reg[name]
        else:
            val = float(operand)
            reg = self.alloc_reg(f"__const_{val}_{len(self.instructions)}")
            self.instructions.append((CONST, 0, 0, reg, val))
            return reg
    
    def parse_define(self, line):
        """Parse function definition to discover arguments."""
        # define dso_local i32 @func_name(i32 noundef %0, i32 noundef %1, ...) ...
        m = re.search(r'@\w+\(([^)]*)\)', line)
        if not m:
            return
        args_str = m.group(1)
        # Extract %N parameters
        for arg_match in re.finditer(r'%(\w+)', args_str):
            name = arg_match.group(1)
            self.alloc_reg(name)
    
    def parse_instruction(self, line):
        line = line.strip()
        
        # Skip empty, comments, labels, metadata
        if not line or line.startswith(';') or line.startswith('!') or line.endswith(':'):
            return
        if line.startswith('ret') or line.startswith('br') or line.startswith('}'):
            return
        if 'define' in line:
            self.parse_define(line)
            return
        
        # Strip nsw/nuw flags for parsing
        clean = re.sub(r'\b(nsw|nuw)\b', '', line).strip()
        # Collapse multiple spaces
        clean = re.sub(r'\s+', ' ', clean)
        
        # Pattern: %dst = add i32 operand, operand
        m = re.match(r'%(\w+) = (add|mul|sub) i32 (.+), (.+)', clean)
        if m:
            dst_name, op, src_a, src_b = m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
            reg_a = self.resolve_operand(src_a)
            reg_b = self.resolve_operand(src_b)
            reg_dst = self.alloc_reg(dst_name)
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.instructions.append((opcode, reg_a, reg_b, reg_dst))
            return
        
        # Pattern: %dst = icmp slt/sgt/eq i32 operand, operand
        m = re.match(r'%(\w+) = icmp (slt|sgt|eq) i32 (.+), (.+)', clean)
        if m:
            dst_name, cmp_type, src_a, src_b = m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
            reg_a = self.resolve_operand(src_a)
            reg_b = self.resolve_operand(src_b)
            reg_dst = self.alloc_reg(dst_name)
            
            if cmp_type == 'slt':
                self.instructions.append((CMPL, reg_a, reg_b, reg_dst))
            elif cmp_type == 'sgt':
                # a > b is equivalent to b < a
                self.instructions.append((CMPL, reg_b, reg_a, reg_dst))
            elif cmp_type == 'eq':
                self.instructions.append((CMPE, reg_a, reg_b, reg_dst))
            return
        
        # Pattern: %dst = select i1 %cond, i32 operand, i32 operand
        m = re.match(r'%(\w+) = select i1 (.+), i32 (.+), i32 (.+)', clean)
        if m:
            dst_name = m.group(1)
            cond = m.group(2).strip()
            true_val = m.group(3).strip()
            false_val = m.group(4).strip()
            
            reg_cond = self.resolve_operand(cond)
            reg_true = self.resolve_operand(true_val)
            reg_false = self.resolve_operand(false_val)
            reg_dst = self.alloc_reg(dst_name)
            
            # select = cond ? true : false
            # Default to false, then conditional overwrite with true
            self.instructions.append((MOV, reg_false, 0, reg_dst))
            self.instructions.append((MOV, reg_true, 0, reg_dst, 0, reg_cond))
            return
        
        print(f"  [SKIP] {line}")
    
    def compile_ir(self, ir_text):
        """Compile LLVM IR text to transformer model."""
        for line in ir_text.strip().split('\n'):
            self.parse_instruction(line)
        model = compile_program(self.instructions,
                               num_registers=self.num_registers,
                               d_model=self.d_model)
        return model, dict(self.var_to_reg)
    
    def compile_c(self, c_code, func_name):
        """Full pipeline: C source → clang → IR → transformer weights."""
        with tempfile.NamedTemporaryFile(suffix='.c', mode='w', delete=False) as f:
            f.write(c_code)
            c_file = f.name
        
        ir_file = c_file.replace('.c', '.ll')
        
        try:
            result = subprocess.run(
                ['clang', '-S', '-emit-llvm', '-O1', '-o', ir_file, c_file],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(f"clang error: {result.stderr}")
            
            with open(ir_file) as f:
                ir_text = f.read()
            
            # Extract function
            pattern = rf'define\s+.*@{func_name}\(.*?\)\s*.*?\{{(.*?)\}}'
            match = re.search(pattern, ir_text, re.DOTALL)
            if not match:
                raise RuntimeError(f"Function {func_name} not found in IR")
            
            # Get the full function including define line
            full_pattern = rf'(define\s+.*@{func_name}\(.*?\)\s*.*?\{{.*?\}})'
            full_match = re.search(full_pattern, ir_text, re.DOTALL)
            func_ir = full_match.group(1)
            
            return self.compile_ir(func_ir)
            
        finally:
            os.unlink(c_file)
            if os.path.exists(ir_file):
                os.unlink(ir_file)


# ==================== End-to-End Tests ====================

def run_tests():
    all_results = {}
    all_passed = True
    
    print("=" * 60)
    print("CLANG → TRANSFORMER COMPILER — End-to-End Tests")
    print("=" * 60)
    
    # Test 1: add
    print("\n--- Test 1: int add(int a, int b) { return a + b; } ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c("int add(int a, int b) { return a + b; }", "add")
    print(f"  Disassembly:\n{model.disassemble()}")
    print(f"  Registers: {regs}")
    
    # Clang names args %0, %1
    x = make_registers(8, 16, {regs['0']: 10.0, regs['1']: 5.0})
    out = model(x)
    # Find the output register (highest numbered non-input)
    out_reg = max(r for r in regs.values())
    r = out[0, out_reg, 0].item()
    p = abs(r - 15.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} add(10, 5) = {round(r, 2)} (expected 15)")
    all_results["add"] = {"pass": p}
    
    # Test 2: multiply  
    print("\n--- Test 2: int mul(int a, int b) { return a * b; } ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c("int mul_fn(int a, int b) { return a * b; }", "mul_fn")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    x = make_registers(8, 16, {regs['0']: 17.0, regs['1']: 23.0})
    out = model(x)
    out_reg = max(r for r in regs.values())
    r = out[0, out_reg, 0].item()
    p = abs(r - 391.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} mul(17, 23) = {round(r, 2)} (expected 391)")
    all_results["multiply"] = {"pass": p}
    
    # Test 3: discriminant
    print("\n--- Test 3: int disc(int a, int b, int c) { return b*b - 4*a*c; } ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c(
        "int disc(int a, int b, int c) { return b*b - 4*a*c; }", "disc")
    print(f"  Disassembly:\n{model.disassemble()}")
    print(f"  Registers: {regs}")
    
    x = make_registers(8, 16, {regs['0']: 2.0, regs['1']: 7.0, regs['2']: 3.0})
    out = model(x)
    out_reg = max(r for r in regs.values())
    r = out[0, out_reg, 0].item()
    p = abs(r - 25.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} disc(2, 7, 3) = {round(r, 2)} (expected 25)")
    all_results["discriminant"] = {"pass": p}
    
    # Test 4: max
    print("\n--- Test 4: int max_val(int a, int b) { return a > b ? a : b; } ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c(
        "int max_val(int a, int b) { return a > b ? a : b; }", "max_val")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    for a, b, expected in [(3, 7, 7), (10, 5, 10), (-3, -8, -3), (5, 5, 5)]:
        x = make_registers(8, 16, {regs['0']: float(a), regs['1']: float(b)})
        out = model(x)
        out_reg = max(r for n, r in regs.items() if not n.startswith('__'))
        r = out[0, out_reg, 0].item()
        p = abs(r - expected) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} max({a}, {b}) = {round(r, 2)} (expected {expected})")
    all_results["max"] = {"pass": all_passed}
    
    # Test 5: clamp
    print("\n--- Test 5: clamp(x, lo, hi) ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c("""
        int clamp(int x, int lo, int hi) {
            if (x < lo) return lo;
            if (x > hi) return hi;
            return x;
        }
    """, "clamp")
    print(f"  Disassembly:\n{model.disassemble()}")
    print(f"  Registers: {regs}")
    
    for xv, lo, hi, expected in [(15, 0, 10, 10), (-5, 0, 10, 0), (5, 0, 10, 5), (0, 0, 10, 0)]:
        x = make_registers(8, 16, {regs['0']: float(xv), regs['1']: float(lo), regs['2']: float(hi)})
        out = model(x)
        out_reg = max(r for n, r in regs.items() if not n.startswith('__'))
        r = out[0, out_reg, 0].item()
        p = abs(r - expected) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} clamp({xv}, {lo}, {hi}) = {round(r, 2)} (expected {expected})")
    all_results["clamp"] = {"pass": all_passed}
    
    # Test 6: dist2
    print("\n--- Test 6: dist²(x1, y1, x2, y2) ---")
    compiler = ClangIRCompiler(num_registers=16, d_model=8)
    model, regs = compiler.compile_c("""
        int dist2(int x1, int y1, int x2, int y2) {
            int dx = x1 - x2;
            int dy = y1 - y2;
            return dx*dx + dy*dy;
        }
    """, "dist2")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    for (x1, y1, x2, y2), expected in [((3,4,0,0), 25), ((6,8,3,4), 25), ((0,0,0,0), 0), ((1,1,4,5), 25)]:
        x = make_registers(8, 16, {regs['0']: float(x1), regs['1']: float(y1), regs['2']: float(x2), regs['3']: float(y2)})
        out = model(x)
        out_reg = max(r for n, r in regs.items() if not n.startswith('__'))
        r = out[0, out_reg, 0].item()
        p = abs(r - expected) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} dist²({x1},{y1},{x2},{y2}) = {round(r, 2)} (expected {expected})")
    all_results["dist2"] = {"pass": all_passed}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"C → TRANSFORMER: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        print(f"  {'✓' if v['pass'] else '✗'} {name}")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "compiler": "clang_ir_bridge_v2",
        "pipeline": "C -> clang -O1 -> LLVM IR -> weight compiler -> transformer",
        "tests": {k: {"pass": v["pass"]} for k, v in all_results.items()},
        "overall_pass": all_passed,
    }
    
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_clang_pipeline.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")


if __name__ == "__main__":
    run_tests()
