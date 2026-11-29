#!/usr/bin/env python3
"""
End-to-End Verification Suite for Inkling 2 Mini Looped Transformer Target
==========================================================================
Verifies all 6 benchmarks bit-exact:
  Bench 1: Sum 1..N & Factorial (C -> clang -> LLVM IR -> 1x shared looped weights)
  Bench 2: Euclidean GCD(a, b) (variable-trip-count loop + halt-gate invariance to R=10)
  Bench 3: Collatz step count (branching `if (n % 2 == 0)` inside 1x shared loop)
  Bench 4: Global NoPE `.ikv` Cartridge N-Hop Pointer Chase (position-invariant 0 vs 512 prefix)
  Bench 5: Compiled Expert ABI Coexistence + Precision Sweep (FP32/BF16/MXFP8/NVFP4)
           + NVFP4NativeBitSlicedALU (bit-exact E2M1 XOR/AND/4-bit ADD)
  Bench 6: BPE X-Ray Vision ABI (ReLU Decimal Digit Extractor + PostNormLogitWriter
           attached after final RMSNorm before frozen anisotropic `lm_head`,
           measuring zero prose interference + ridge vs naive gamma margin!)
"""

import math
import os
import sys
import pytest
import torch

LIB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lib"))
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

from inkling_looped_target import (
    IKVCartridge,
    InklingLoopedCompiler,
    NVFP4NativeBitSlicedALU,
    PostNormLogitWriter,
    ReLUDecimalDigitExtractor,
)


C_SUM_TO_N = """
int sum_to_n(int n) {
    int acc = 0;
    for (int i = 1; i <= n; ++i) {
        acc += i;
    }
    return acc;
}
"""

C_FACTORIAL = """
int factorial(int n) {
    int acc = 1;
    for (int i = 1; i <= n; ++i) {
        acc = acc * i;
    }
    return acc;
}
"""

C_GCD = """
int gcd_sub(int a, int b) {
    while (a != b) {
        if (a > b) {
            a = a - b;
        } else {
            b = b - a;
        }
    }
    return a;
}
"""

C_COLLATZ = """
int collatz_steps(int n) {
    int steps = 0;
    while (n > 1) {
        if ((n & 1) == 0) {
            n = n >> 1;
        } else {
            n = 3 * n + 1;
        }
        steps = steps + 1;
    }
    return steps;
}
"""

C_NHOP_CHASE = """
extern int rom_load(int addr);

int n_hop_chase(int start, int hops) {
    int cur = start;
    for (int i = 0; i < hops; ++i) {
        cur = rom_load(cur);
    }
    return cur;
}
"""


def _py_collatz(n: int) -> int:
    s = 0
    while n > 1:
        n = n // 2 if (n % 2 == 0) else (3 * n + 1)
        s += 1
    return s


# ──────────────────────────────────────────────────────────────────────────────
# Bench 1: Sum 1..N & Factorial (1x Shared Looped Weights vs Unrolled)
# ──────────────────────────────────────────────────────────────────────────────

class TestBench1SumAndFactorial:
    def test_sum_to_n_1x_shared_weights_and_compression(self):
        model = InklingLoopedCompiler(big_m=4096.0).compile_c(C_SUM_TO_N, "sum_to_n")
        for n in range(1, 9):
            got = model.run_program(n, R=10)
            exp = n * (n + 1) // 2
            assert got == float(exp), f"sum_to_n({n}): got {got}, exp {exp}"

        # Also verify variable-R intermediate convergence (R == n)
        for n in (1, 3, 5, 8):
            assert model.run_program(n, R=n) == float(n * (n + 1) // 2)

        comp = model.weight_compression_vs_unrolled(R=10)
        assert comp["layer_compression"] >= 4.0
        assert comp["param_compression"] >= 5.0
        assert comp["nonzero_compression"] >= 6.0
        print(
            f"\n[Bench 1a Sum 1..8] PASS | R=10 compression: "
            f"layers={comp['layer_compression']:.2f}x, "
            f"params={comp['param_compression']:.2f}x, "
            f"nnz={comp['nonzero_compression']:.2f}x"
        )

    def test_factorial_1x_shared_weights_with_halt_gated_mul(self):
        model = InklingLoopedCompiler(big_m=65536.0).compile_c(C_FACTORIAL, "factorial")
        for n in range(1, 9):
            got = model.run_program(n, R=10)
            exp = math.factorial(n)
            assert got == float(exp), f"factorial({n}): got {got}, exp {exp}"
        # Even R=15 passes stays 100% invariant (running-gated mul never overflows big_m!)
        assert model.run_program(8, R=15) == 40320.0
        comp = model.weight_compression_vs_unrolled(R=10)
        print(
            f"\n[Bench 1b Factorial 1..8 (incl. R=15)] PASS | R=10 compression: "
            f"layers={comp['layer_compression']:.2f}x, "
            f"params={comp['param_compression']:.2f}x, "
            f"nnz={comp['nonzero_compression']:.2f}x"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Bench 2: Euclidean GCD (Variable Trip Count + Halt Gate Invariance)
# ──────────────────────────────────────────────────────────────────────────────

class TestBench2EuclideanGCD:
    def test_gcd_exact_and_halt_invariant(self):
        model = InklingLoopedCompiler(big_m=4096.0).compile_c(C_GCD, "gcd_sub")
        cases = [(12, 8), (48, 18), (35, 14), (21, 14), (15, 15), (27, 9), (18, 12)]
        for a, b in cases:
            exp = math.gcd(a, b)
            got_r10 = model.run_program(a, b, R=10)
            got_r15 = model.run_program(a, b, R=15)
            assert got_r10 == float(exp), f"gcd({a},{b}) R=10: got {got_r10}, exp {exp}"
            assert got_r15 == float(exp), f"gcd({a},{b}) R=15: got {got_r15}, exp {exp}"

        # Specifically confirm (12, 8) converges by R=2 and stays identical out to R=10
        for r in range(2, 11):
            assert model.run_program(12, 8, R=r) == 4.0
        print("\n[Bench 2 Euclidean GCD] PASS (7 pairs exact; halt-gate invariant R=2..15)")


# ──────────────────────────────────────────────────────────────────────────────
# Bench 3: Collatz Step Count (Branching Inside 1x Shared Loop)
# ──────────────────────────────────────────────────────────────────────────────

class TestBench3Collatz:
    def test_collatz_exact_branching_loop(self):
        model = InklingLoopedCompiler(big_m=4096.0).compile_c(C_COLLATZ, "collatz_steps")
        # Seeds whose stopping times <= 10 (1->0, 2->1, 3->7, 4->2, 5->5, 6->8, 8->3, 10->6, 12->9, 16->4)
        seeds = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
        for s in seeds:
            exp = _py_collatz(s)
            got = model.run_program(s, R=10)
            assert got == float(exp), f"collatz({s}): got {got}, exp {exp}"
        # Extra passes past halt (R=15) remain bit-exact
        assert model.run_program(3, R=15) == 7.0
        print(f"\n[Bench 3 Collatz] PASS ({len(seeds)} seeds exact with 1x shared branching loop)")


# ──────────────────────────────────────────────────────────────────────────────
# Bench 4: Global NoPE .ikv Cartridge N-Hop Pointer Chase (Position-Invariant!)
# ──────────────────────────────────────────────────────────────────────────────

class TestBench4NoPECartridgeNHop:
    def test_nhop_pointer_chase_and_position_invariance(self):
        # 16-entry permutation / pointer table (mirrors Inkling 2 Mini N-Hop Lookup!)
        rom_table = [7, 13, 4, 9, 11, 2, 15, 3, 0, 14, 6, 1, 8, 5, 10, 12]
        cart = IKVCartridge.from_table(rom_table, name="nhop_rom_16")
        # Verify round-trip .ikv serialization
        cart_rt = IKVCartridge.from_ikv_dict(cart.to_ikv_dict())

        model = InklingLoopedCompiler(big_m=4096.0).compile_c(
            C_NHOP_CHASE, "n_hop_chase", cartridge=cart_rt
        )

        # Verify 1..10 hops from multiple start pointers
        for start in (0, 3, 9):
            cur = start
            for hops in range(1, 11):
                cur = rom_table[cur]
                got0 = model.run_program(start, hops, R=10, dummy_prefix_len=0, cartridge=cart_rt)
                assert abs(got0 - float(cur)) < 1e-6, f"nhop(start={start}, hops={hops}): got {got0}, exp {cur}"

        # Prove strict NoPE position invariance: 0 vs 512 dummy context prefix tokens!
        for hops in (1, 5, 10):
            cur = 0
            for _ in range(hops):
                cur = rom_table[cur]
            got_0 = model.run_program(0, hops, R=10, dummy_prefix_len=0, cartridge=cart_rt)
            got_512 = model.run_program(0, hops, R=10, dummy_prefix_len=512, cartridge=cart_rt)
            assert abs(got_0 - float(cur)) < 1e-6
            assert abs(got_512 - float(cur)) < 1e-6, f"Position drift at prefix=512: {got_512} != {cur}"
            assert abs(got_512 - got_0) < 1e-12

        print("\n[Bench 4 NoPE .ikv N-Hop Chase] PASS (30/30 hops exact; 0 vs 512 prefix tokens identical <1e-12)")


# ──────────────────────────────────────────────────────────────────────────────
# Bench 5: Compiled Expert ABI Coexistence + Precision Sweep + NVFP4 Bit-Sliced ALU
# ──────────────────────────────────────────────────────────────────────────────

class TestBench5CoexistenceAndPrecision:
    def test_compiled_expert_abi_zero_interference_on_language_tokens(self):
        model = InklingLoopedCompiler(big_m=4096.0).compile_c(C_SUM_TO_N, "sum_to_n")
        base_only = model.clone_without_compiled_experts()

        # Pure language tokens: route_flag == 0, non-zero random activations ONLY in d_lang
        torch.manual_seed(123)
        x_lang = torch.zeros(2, 16, model.d_model, dtype=torch.float32)
        x_lang[:, :, : model.d_lang] = torch.randn(2, 16, model.d_lang)

        with torch.no_grad():
            y_with = model(x_lang, R=3)
            y_base = base_only(x_lang, R=3)
        max_diff = float((y_with - y_base).abs().max().item())
        assert max_diff == 0.0, f"Compiled experts perturbed language tokens: max_diff={max_diff}"

        # Verify compiled execution still works identically when routed
        assert model.run_program(7, R=10) == 28.0
        print(f"\n[Bench 5a Compiled Expert ABI Coexistence] PASS (non-routed max_diff={max_diff:.1e})")

    def test_honest_precision_sweep_and_nvfp4_native_bitsliced_alu(self):
        # 1) Honest precision sweep on continuous big-M=4096 compiled Sum + GCD
        m_sum = InklingLoopedCompiler(big_m=4096.0).compile_c(C_SUM_TO_N, "sum_to_n")
        m_gcd = InklingLoopedCompiler(big_m=4096.0).compile_c(C_GCD, "gcd_sub")

        sweep = {}
        for prec in ("fp32", "bf16", "mxfp8", "nvfp4"):
            sweep[prec] = {
                "sum_1_5": all(round(m_sum.run_program(n, R=10, precision=prec)) == n * (n + 1) // 2 for n in range(1, 6)),
                "sum_1_8": all(round(m_sum.run_program(n, R=10, precision=prec)) == n * (n + 1) // 2 for n in range(1, 9)),
                "gcd": all(round(m_gcd.run_program(a, b, R=10, precision=prec)) == math.gcd(a, b) for a, b in [(12, 8), (48, 18), (35, 14)]),
            }

        # Mixed-precision Inkling mode: language experts in NVFP4, compiled expert slots in BF16!
        mixed_bf16_ok = (
            all(round(m_sum.run_program(n, R=10, precision="nvfp4", compiled_precision="bf16")) == n * (n + 1) // 2 for n in range(1, 9))
            and all(round(m_gcd.run_program(a, b, R=10, precision="nvfp4", compiled_precision="bf16")) == math.gcd(a, b) for a, b in [(12, 8), (48, 18), (35, 14)])
        )

        # Exact physical precision boundaries:
        # - FP32 & BF16 (7-bit mantissa -> exact ints <= 256): 100% PASS
        # - MXFP8 (E4M3, 3-bit mantissa -> exact ints <= 16): sum(1..5)<=15 PASS, sum(6)=21 rounds to 20!
        # - NVFP4 (E2M1, 1-bit mantissa): continuous big-M breaks completely
        # - Mixed (language=NVFP4, compiled=BF16): 100% PASS (<5 MB overhead for 1-2 compiled experts)
        assert sweep["fp32"]["sum_1_8"] and sweep["fp32"]["gcd"]
        assert sweep["bf16"]["sum_1_8"] and sweep["bf16"]["gcd"]
        assert sweep["mxfp8"]["sum_1_5"] and not sweep["mxfp8"]["sum_1_8"]  # Honest E4M3 3-bit mantissa ceiling at 16
        assert round(m_sum.run_program(6, R=10, precision="mxfp8")) == 20   # 21 -> 20 in E4M3
        assert not (sweep["nvfp4"]["sum_1_8"] or sweep["nvfp4"]["gcd"])     # Honest: big-M breaks in NVFP4
        assert mixed_bf16_ok

        # 2) Pure NVFP4-native bit-sliced ALU (100% E2M1 bit-exact, zero big-M!)
        alu = NVFP4NativeBitSlicedALU(width=4)
        e2m1_info = alu.verify_e2m1_exact()
        assert e2m1_info["all_weights_on_e2m1_grid"]
        assert e2m1_info["all_params_nvfp4_bit_exact"]

        for a in range(16):
            for b in range(16):
                assert alu.and4(a, b, precision="nvfp4") == (a & b)
                assert alu.xor4(a, b, precision="nvfp4") == (a ^ b)
                for cin in (0, 1):
                    s4, cout = alu.add4(a, b, c_in=cin, precision="nvfp4")
                    total = a + b + cin
                    assert s4 == (total & 0xF) and cout == (total >> 4)

        print(
            f"\n[Bench 5b Precision Sweep] fp32={sweep['fp32']} | bf16={sweep['bf16']} | "
            f"mxfp8={sweep['mxfp8']} (E4M3 exact<=16; 21->20) | nvfp4={sweep['nvfp4']} | "
            f"mixed(lang=nvfp4,comp=bf16)={mixed_bf16_ok} | "
            f"NVFP4NativeBitSlicedALU(E2M1)=256/256 AND+XOR, 512/512 ADD4 BIT-EXACT!"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Bench 6: BPE X-Ray Vision ABI (Post-Final-RMSNorm lm_head Writer + ReLU Digits)
# ──────────────────────────────────────────────────────────────────────────────

class TestBench6BPEXRayPostNormABI:
    def test_relu_decimal_digit_extractor_exhaustive_0_to_999(self):
        ext = ReLUDecimalDigitExtractor()
        xs = torch.arange(1000, dtype=torch.float32)
        dh, dt, do = ext(xs)
        reconstructed = (dh * 100 + dt * 10 + do).long()
        assert torch.equal(reconstructed, torch.arange(1000))
        oh_h, oh_t, oh_o = ext.one_hot_digits(xs)
        assert torch.equal(oh_h.argmax(dim=-1), dh.long())
        assert torch.equal(oh_t.argmax(dim=-1), dt.long())
        assert torch.equal(oh_o.argmax(dim=-1), do.long())

    def test_post_norm_logit_writer_zero_interference_and_ridge_vs_naive_benefit(self):
        # Construct realistic ANISOTROPIC frozen lm_head [V=2048, d_lang=64]
        # (shared dominant mean/top-k cone — just like real pretrained LLMs!)
        torch.manual_seed(42)
        V, d_lang = 2048, 64
        common_cone = torch.randn(1, d_lang) * 1.5
        low_rank = torch.randn(V, 4) @ torch.randn(4, d_lang) * 0.6
        lm_head = common_cone + low_rank + torch.randn(V, d_lang) * 0.35
        digit_tids = [100 + d for d in range(10)]

        # Post-RMSNorm background hidden state (unit RMS, strong random prose logits)
        h_prose = torch.randn(d_lang)
        h_prose = h_prose / (h_prose.pow(2).mean().sqrt() + 1e-8)
        base_logits = h_prose @ lm_head.T

        writer_ridge = PostNormLogitWriter(lm_head, digit_tids, gamma=12.0, method="ridge")
        writer_naive = PostNormLogitWriter(lm_head, digit_tids, gamma=12.0, method="naive")

        # 1) Zero-interference proof on non-triggered prose (trigger == 0)
        h_bypass = writer_ridge.write_digit_hidden(
            h_prose, torch.tensor(123.0), digit_pos=0, trigger=torch.tensor(0.0)
        )
        max_logit_diff = float(((h_bypass @ lm_head.T) - base_logits).abs().max().item())
        assert max_logit_diff == 0.0, f"Non-triggered prose mutated: {max_logit_diff}"

        # 2) Measure exact minimum gamma needed for 100% accuracy over 50 random hidden states:
        #    Whitened ridge W_write vs naive lm_head[t] row injection!
        test_hs = torch.randn(50, d_lang)
        test_hs = test_hs / (test_hs.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-8)

        def min_gamma_for_100pct(writer: PostNormLogitWriter) -> float:
            for g in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0, 48.0):
                ok = True
                for d_idx, tid in enumerate(digit_tids):
                    h_mod = test_hs + g * writer.w_write[d_idx]
                    preds = (h_mod @ lm_head.T).argmax(dim=-1)
                    if not bool((preds == tid).all()):
                        ok = False
                        break
                if ok:
                    return g
            return float("inf")

        g_ridge = min_gamma_for_100pct(writer_ridge)
        g_naive = min_gamma_for_100pct(writer_naive)
        assert g_ridge < g_naive, f"Expected whitened ridge ({g_ridge}) to beat naive ({g_naive})!"

        # 3) End-to-end: Compiled Inkling VM outputs -> ReLU digit extraction -> lm_head argmax
        #    across FP32, BF16, and MXFP8!
        m_sum = InklingLoopedCompiler(big_m=4096.0).compile_c(C_SUM_TO_N, "sum_to_n")
        m_fact = InklingLoopedCompiler(big_m=65536.0).compile_c(C_FACTORIAL, "factorial")
        m_gcd = InklingLoopedCompiler(big_m=4096.0).compile_c(C_GCD, "gcd_sub")
        m_col = InklingLoopedCompiler(big_m=4096.0).compile_c(C_COLLATZ, "collatz_steps")

        vm_outputs = [
            ("sum(8)=36", m_sum.run_program(8, R=10), 36),
            ("fact(6)=720", m_fact.run_program(6, R=10), 720),
            ("gcd(48,18)=6", m_gcd.run_program(48, 18, R=10), 6),
            ("collatz(12)=9", m_col.run_program(12, R=10), 9),
        ]

        prec_acc = {}
        for prec in ("fp32", "bf16", "mxfp8"):
            # Test all 4 compiled VM outputs + 100 samples spanning 0..999
            for label, vm_val, exp in vm_outputs:
                dec, _ = writer_ridge.decode_3digits_via_lm_head(
                    h_prose, lm_head, torch.tensor(vm_val), torch.tensor(1.0),
                    precision=prec, gamma=max(g_ridge * 1.5, 12.0),
                )
                assert dec == exp, f"{prec} {label}: decoded {dec} != {exp}"

            hits = 0
            for val in range(0, 1000, 10):
                dec, _ = writer_ridge.decode_3digits_via_lm_head(
                    h_prose, lm_head, torch.tensor(float(val)), torch.tensor(1.0),
                    precision=prec, gamma=max(g_ridge * 1.5, 12.0),
                )
                if dec == val:
                    hits += 1
            prec_acc[prec] = f"{hits}/100"
            assert hits == 100

        print(
            f"\n[Bench 6 BPE X-Ray Post-Norm ABI] PASS | "
            f"non-triggered max_logit_diff={max_logit_diff:.1e} | "
            f"min_gamma(100%): ridge={g_ridge:.1f} vs naive={g_naive:.1f} ({g_naive/g_ridge:.2f}x smaller!) | "
            f"VM->ReLU->lm_head exact={prec_acc}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
