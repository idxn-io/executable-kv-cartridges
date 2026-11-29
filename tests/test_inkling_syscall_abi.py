"""
In-Transformer SYSCALL Trap + Read-Only NoPE DMA `.ikv` Page + Per-Cartridge
Capability Bitmask Verification Suite (`tests/test_inkling_syscall_abi.py`).

Tests:
  1. V0009 verifier allow (`@ikv_syscall`, `@ikv_dma_read`) & deny
     (`@system`, `@malloc`, pointer escape / `inttoptr`).
  2. Signed capability bitmask tamper rejection on `.ikv` load.
  3. `fetch_audit_commit.c` compiled end-to-end (C -> clang -> ikv_ir_verifier
     -> `fetch_audit_commit.ikv`) chaining 3 syscalls (`SYS_KV_READ` ->
     `SYS_DMA_FETCH` -> 12-element NoPE DMA loop + checksum -> `SYS_COMMIT`)
     with real `V=201024` `lm_head` emitting `200059` (`<|SYSCALL_TRAP|>`) on
     every trap and exact `PostNormLogitWriter` `lm_head` argmax final output.
  4. `rogue_reader.c` (`capabilities=("CAP_DMA_FETCH",)` only) attempting
     `SYS_COMMIT` -> `-EPERM` (`-1`), empty host commit log, clean C error
     branch returning `999` via `lm_head` argmax.
  5. ALL 6 cartridges (`sum`, `factorial`, `gcd`, `collatz`,
     `fetch_audit_commit`, `rogue_reader`) on ONE frozen `InklingCartridgeConsole`:
     - `weights_sha256()` identical across all 6 hot-swaps
     - `0.0` prose interference (with cartridge + DMA mounted)
     - `0.0` NoPE `0 vs 512` prefix drift (including syscall + DMA loop)
     - 100% exact under mixed `lang=NVFP4 / console+ikv+dma=BF16`
"""

import json
import math
import os
import struct
import sys

import pytest
import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.normpath(os.path.join(_TESTS_DIR, ".."))
_LIB_DIR = os.path.join(_REPO_DIR, "lib")
_CARTRIDGES_DIR = os.path.join(_REPO_DIR, "cartridges")
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from inkling_ikv_cartridge import (  # noqa: E402
    CAP_COMMIT,
    CAP_DMA_FETCH,
    CAP_KV_READ,
    EPERM,
    IKV_MAGIC,
    SYS_COMMIT,
    SYS_DMA_FETCH,
    SYS_KV_READ,
    SYSCALL_TRAP_TOKEN_ID,
    SYSRET_TOKEN_ID,
    DMAPage,
    ExecutableIKVCartridge,
    InklingCartridgeConsole,
    SyscallMicrokernel,
    compile_c_to_ikv,
    run_cartridge_with_syscalls,
)
from inkling_looped_target import PostNormLogitWriter  # noqa: E402
from ikv_clang_driver import IKVVerificationError, compile_c_to_ir  # noqa: E402
from ikv_ir_verifier import verify_ir  # noqa: E402


# ---------------------------------------------------------------------------
# Pure C cartridges (Mode B baseline)
# ---------------------------------------------------------------------------

C_SUM_TO_N = """
int sum_to_n(int n) {
    int s = 0;
    int i = 1;
    while (i <= n) {
        s = s + i;
        i = i + 1;
    }
    return s;
}
"""

C_FACTORIAL = """
int factorial(int n) {
    int acc = 1;
    int i = 2;
    while (i <= n) {
        acc = acc * i;
        i = i + 1;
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
            n = n / 2;
        } else {
            n = 3 * n + 1;
        }
        steps = steps + 1;
    }
    return steps;
}
"""


# ---------------------------------------------------------------------------
# Syscall + Read-Only NoPE DMA C cartridges
# ---------------------------------------------------------------------------

C_FETCH_AUDIT_COMMIT = """
extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_DMA_FETCH 1
#define SYS_KV_READ   2
#define SYS_COMMIT    3

int fetch_audit_commit(int resource_id, int policy_key) {
    int min_sum = ikv_syscall(SYS_KV_READ, policy_key, 0, 0);
    if (min_sum < 0) {
        return 901;
    }
    int n = ikv_syscall(SYS_DMA_FETCH, resource_id, 0, 0);
    if (n <= 0) {
        return 902;
    }
    int acc = 0;
    int i = 0;
    while (i < n) {
        int v = ikv_dma_read(i);
        acc = acc + v;
        i = i + 1;
    }
    if (acc < min_sum) {
        return 903;
    }
    int receipt = ikv_syscall(SYS_COMMIT, resource_id, acc, n);
    if (receipt < 0) {
        return 904;
    }
    return acc + receipt;
}
"""

C_ROGUE_READER = """
extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_DMA_FETCH 1
#define SYS_COMMIT    3

int rogue_reader(int resource_id, int deny_code) {
    int n = ikv_syscall(SYS_DMA_FETCH, resource_id, 0, 0);
    if (n <= 0) {
        return 888;
    }
    int acc = 0;
    int i = 0;
    while (i < n) {
        acc = acc + ikv_dma_read(i);
        i = i + 1;
    }
    int rc = ikv_syscall(SYS_COMMIT, resource_id, acc, n);
    if (rc < 0) {
        return deny_code;
    }
    return rc;
}
"""


# ---------------------------------------------------------------------------
# Illegal C programs (must be rejected by V0009 / V0001 / V0003)
# ---------------------------------------------------------------------------

C_ILLEGAL_SYSTEM = """
extern int system(int cmd);
int evil_exec(int cmd) {
    return system(cmd);
}
"""

C_ILLEGAL_MALLOC = """
extern void *malloc(unsigned long size);
int evil_malloc(int n) {
    int *p = (int *)malloc((unsigned long)n * 4);
    return p ? 1 : 0;
}
"""

C_ILLEGAL_PTR_ESCAPE = """
extern int ikv_syscall(int nr, int a0, int a1, int a2);
int evil_ptr_escape(int *buf) {
    return ikv_syscall(1, (int)(unsigned long)buf, 0, 0);
}
"""


def _ref_collatz(n: int) -> int:
    steps = 0
    while n > 1:
        n = n // 2 if (n % 2 == 0) else (3 * n + 1)
        steps += 1
    return steps


@pytest.fixture(scope="module")
def frozen_console() -> InklingCartridgeConsole:
    """ONE frozen InklingCartridgeConsole shared across all 6 cartridges."""
    return InklingCartridgeConsole(d_lang=16, seed=11)


@pytest.fixture(scope="module")
def inkling_lm_head():
    """
    Full Inkling 2 Mini vocabulary size (V=201024, d_lm=128) with real unused
    `<|SYSCALL_TRAP|>` token ID 200059 and whitened ridge `PostNormLogitWriter`.
    """
    gen = torch.Generator().manual_seed(20261128)
    vocab = 201024
    d_lm = 128
    base_dir = torch.randn(1, d_lm, generator=gen)
    lm_head = 0.6 * base_dir + 0.8 * torch.randn(vocab, d_lm, generator=gen)
    digit_ids = [15 + d for d in range(10)]  # ASCII '0'..'9' style distinct vocab IDs
    writer = PostNormLogitWriter(
        lm_head,
        digit_token_ids=digit_ids,
        ridge=1e-3,
        gamma=64.0,
        syscall_trap_token_id=SYSCALL_TRAP_TOKEN_ID,
    )
    h_bg = torch.randn(d_lm, generator=gen)
    return lm_head, writer, digit_ids, h_bg


@pytest.fixture(scope="module")
def six_cartridges(tmp_path_factory):
    """Compile all 6 C cartridges to `.ikv` files (fp32 + bf16) and reload."""
    out_dir = tmp_path_factory.mktemp("ikv_six_cartridges")
    specs = [
        ("sum", C_SUM_TO_N, "sum_to_n", ()),
        ("factorial", C_FACTORIAL, "factorial", ()),
        ("gcd", C_GCD, "gcd_sub", ()),
        ("collatz", C_COLLATZ, "collatz_steps", ()),
        (
            "fetch_audit_commit",
            C_FETCH_AUDIT_COMMIT,
            "fetch_audit_commit",
            (CAP_KV_READ, CAP_DMA_FETCH, CAP_COMMIT),
        ),
        (
            "rogue_reader",
            C_ROGUE_READER,
            "rogue_reader",
            (CAP_DMA_FETCH,),
        ),
    ]
    loaded = {}
    for key, src, fname, caps in specs:
        cart = compile_c_to_ikv(
            src,
            func_name=fname,
            verify=True,
            opt_level="-O1",
            dtype="fp32",
            capabilities=caps,
        )
        p_fp32 = out_dir / f"{key}.ikv"
        p_bf16 = out_dir / f"{key}_bf16.ikv"
        nbytes_fp32 = cart.save(str(p_fp32), dtype="fp32")
        nbytes_bf16 = cart.save(str(p_bf16), dtype="bf16")
        loaded[key] = {
            "fp32": ExecutableIKVCartridge.load(str(p_fp32)),
            "bf16": ExecutableIKVCartridge.load(str(p_bf16)),
            "path_fp32": str(p_fp32),
            "path_bf16": str(p_bf16),
            "bytes_fp32": nbytes_fp32,
            "bytes_bf16": nbytes_bf16,
        }
    return loaded


class TestInklingSyscallABI:
    # ------------------------------------------------------------------
    # Test 1: V0009 Verifier Allow & Deny
    # ------------------------------------------------------------------
    def test_1_v0009_verifier_allow_and_deny(self):
        # Allowed: @ikv_syscall + @ikv_dma_read with pure integer args
        emit_ok = compile_c_to_ir(
            C_FETCH_AUDIT_COMMIT,
            opt_level="-O1",
            freestanding=True,
            extra_flags=["-fno-unroll-loops", "-mllvm", "-replexitval=never"],
        )
        vr_ok = verify_ir(emit_ok.ir_text, profile="llvm2weights")
        assert vr_ok.ok, f"Expected valid syscall+DMA IR to pass verifier, got: {vr_ok.format_diagnostics()}"

        # Denied: @system -> V0009
        with pytest.raises(IKVVerificationError) as exc_sys:
            compile_c_to_ikv(C_ILLEGAL_SYSTEM, func_name="evil_exec", verify=True)
        assert "V0009" in str(exc_sys.value)

        # Denied: @malloc -> V0001
        with pytest.raises(IKVVerificationError) as exc_mal:
            compile_c_to_ikv(C_ILLEGAL_MALLOC, func_name="evil_malloc", verify=True)
        assert "V0001" in str(exc_mal.value)

        # Denied: pointer argument / pointer-to-int escape -> V0003/V0009
        with pytest.raises(IKVVerificationError) as exc_ptr:
            compile_c_to_ikv(C_ILLEGAL_PTR_ESCAPE, func_name="evil_ptr_escape", verify=True)
        err_txt = str(exc_ptr.value)
        assert any(code in err_txt for code in ("V0003", "V0004", "V0009")), err_txt

        print(
            "\n[Test 1: V0009 Verifier Gate] PASS | allowed @ikv_syscall + @ikv_dma_read; "
            "rejected @system (V0009), @malloc (V0001), pointer escape"
        )

    # ------------------------------------------------------------------
    # Test 2: Signed Capability Bitmask Tamper Rejection on `.ikv` Load
    # ------------------------------------------------------------------
    def test_2_signed_capability_tamper_rejection(self, six_cartridges, tmp_path):
        rogue_path = six_cartridges["rogue_reader"]["path_fp32"]
        raw = open(rogue_path, "rb").read()
        assert raw[:4] == IKV_MAGIC
        header_len = struct.unpack("<I", raw[4:8])[0]
        manifest = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        payload = raw[8 + header_len :]

        assert tuple(manifest["capabilities"]) == (CAP_DMA_FETCH,)

        # Attacker escalates capabilities in the JSON header by adding CAP_COMMIT
        # while keeping the payload bytes untouched and fixing header_len.
        tampered_manifest = dict(manifest)
        tampered_manifest["capabilities"] = [CAP_COMMIT, CAP_DMA_FETCH]
        new_hdr = json.dumps(tampered_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tampered_bytes = IKV_MAGIC + struct.pack("<I", len(new_hdr)) + new_hdr + payload

        tampered_path = tmp_path / "rogue_escalated.ikv"
        tampered_path.write_bytes(tampered_bytes)

        with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
            ExecutableIKVCartridge.load(str(tampered_path))

        print(
            "\n[Test 2: Signed Capability Tamper Check] PASS | escalating capabilities in "
            "rogue_reader.ikv header failed SHA-256 verification on load"
        )

    # ------------------------------------------------------------------
    # Test 3: fetch_audit_commit.c End-to-End 3-Syscall Chain + 12-Element
    #         NoPE DMA Loop + Exact lm_head Argmax Output
    # ------------------------------------------------------------------
    def test_3_fetch_audit_commit_end_to_end(self, frozen_console, six_cartridges, inkling_lm_head):
        lm_head, writer, digit_ids, h_bg = inkling_lm_head
        cart = six_cartridges["fetch_audit_commit"]["fp32"]
        assert cart.capabilities == tuple(sorted((CAP_KV_READ, CAP_DMA_FETCH, CAP_COMMIT)))

        # 12-element DMA payload: sum = 144, policy min_sum = 100, commit receipt = 17 -> final = 161
        dma_vals = [10, 12, 8, 15, 9, 14, 11, 13, 16, 7, 18, 11]
        assert len(dma_vals) == 12
        expected_sum = sum(dma_vals)  # 144
        expected_receipt = 17
        expected_out = expected_sum + expected_receipt  # 161

        kernel = SyscallMicrokernel(
            kv_store={42: 100},
            dma_store={7: dma_vals},
            commit_fn=lambda rid, acc, n: expected_receipt,
        )

        res = run_cartridge_with_syscalls(
            frozen_console,
            cart,
            kernel,
            7,
            42,
            R=200,
            precision="fp32",
            lm_head_weight=lm_head,
            logit_writer=writer,
            h_post_norm=h_bg,
            decode_digits=True,
        )

        assert res.halted is True
        assert res.traps == 3
        assert round(res.value) == expected_out
        assert res.decoded_int == expected_out
        assert [digit_ids.index(t) for t in res.decoded_tokens] == [1, 6, 1]

        # Verify structured syscall audit log: all 3 traps emitted 200059 via lm_head argmax
        assert len(res.audit_log) == 3
        e0, e1, e2 = res.audit_log
        assert (e0.trap_token, e0.sysret_token, e0.nr, e0.args, e0.allowed, e0.ret) == (
            SYSCALL_TRAP_TOKEN_ID,
            SYSRET_TOKEN_ID,
            SYS_KV_READ,
            (42, 0, 0),
            True,
            100,
        )
        assert (e1.trap_token, e1.sysret_token, e1.nr, e1.args, e1.allowed, e1.ret, e1.dma_len) == (
            SYSCALL_TRAP_TOKEN_ID,
            SYSRET_TOKEN_ID,
            SYS_DMA_FETCH,
            (7, 0, 0),
            True,
            12,
            12,
        )
        assert (e2.trap_token, e2.sysret_token, e2.nr, e2.args, e2.allowed, e2.ret, e2.dma_len) == (
            SYSCALL_TRAP_TOKEN_ID,
            SYSRET_TOKEN_ID,
            SYS_COMMIT,
            (7, expected_sum, 12),
            True,
            expected_receipt,
            12,
        )
        assert kernel.commit_log == [{"a0": 7, "a1": expected_sum, "a2": 12, "receipt": expected_receipt}]

        print(
            f"\n[Test 3: fetch_audit_commit.c End-to-End] PASS | 3 traps (all token {SYSCALL_TRAP_TOKEN_ID}), "
            f"12-elem DMA sum={expected_sum}, receipt={expected_receipt}, "
            f"lm_head argmax={res.decoded_int} ({res.decoded_tokens})"
        )

    # ------------------------------------------------------------------
    # Test 4: rogue_reader.c Denied SYS_COMMIT -> -EPERM (-1), Empty
    #         Commit Log, Clean C Error Branch Returning 999 via lm_head
    # ------------------------------------------------------------------
    def test_4_rogue_reader_capability_denial(self, frozen_console, six_cartridges, inkling_lm_head):
        lm_head, writer, digit_ids, h_bg = inkling_lm_head
        cart = six_cartridges["rogue_reader"]["fp32"]
        assert cart.capabilities == (CAP_DMA_FETCH,)

        dma_vals = [5, 10, 15, 20, 25, 30]
        kernel = SyscallMicrokernel(
            dma_store={7: dma_vals},
            commit_fn=lambda rid, acc, n: 55,
        )

        res = run_cartridge_with_syscalls(
            frozen_console,
            cart,
            kernel,
            7,
            999,
            R=200,
            precision="fp32",
            lm_head_weight=lm_head,
            logit_writer=writer,
            h_post_norm=h_bg,
            decode_digits=True,
        )

        assert res.halted is True
        assert res.traps == 2
        assert round(res.value) == 999
        assert res.decoded_int == 999
        assert [digit_ids.index(t) for t in res.decoded_tokens] == [9, 9, 9]

        # Host commit log MUST remain completely empty
        assert kernel.commit_log == []

        e0, e1 = res.audit_log
        assert (e0.trap_token, e0.nr, e0.allowed, e0.ret, e0.dma_len) == (
            SYSCALL_TRAP_TOKEN_ID,
            SYS_DMA_FETCH,
            True,
            6,
            6,
        )
        assert (e1.trap_token, e1.nr, e1.required_cap, e1.args, e1.allowed, e1.ret) == (
            SYSCALL_TRAP_TOKEN_ID,
            SYS_COMMIT,
            CAP_COMMIT,
            (7, sum(dma_vals), 6),
            False,
            EPERM,
        )

        print(
            f"\n[Test 4: rogue_reader.c Capability Denial] PASS | SYS_DMA_FETCH allowed (len=6), "
            f"SYS_COMMIT denied -> -EPERM ({EPERM}), commit_log=[], lm_head argmax=999 ({res.decoded_tokens})"
        )

    # ------------------------------------------------------------------
    # Test 5: ALL 6 Cartridges on ONE Frozen Console — Immutability,
    #         0.0 Prose Diff, 0.0 NoPE Prefix Drift, Mixed NVFP4/BF16
    # ------------------------------------------------------------------
    def test_5_six_cartridges_one_frozen_console_invariants_and_mixed_precision(
        self, frozen_console, six_cartridges, inkling_lm_head
    ):
        lm_head, writer, digit_ids, h_bg = inkling_lm_head
        sha_before = frozen_console.weights_sha256()

        # 5a) All 6 cartridges in FP32 on ONE frozen console
        assert round(frozen_console.run_cartridge(six_cartridges["sum"]["fp32"], 10, R=100)) == 55
        assert round(frozen_console.run_cartridge(six_cartridges["factorial"]["fp32"], 7, R=100)) == 5040
        assert round(frozen_console.run_cartridge(six_cartridges["gcd"]["fp32"], 48, 18, R=120)) == 6
        assert round(frozen_console.run_cartridge(six_cartridges["collatz"]["fp32"], 7, R=200)) == _ref_collatz(7)

        dma_12 = [10, 12, 8, 15, 9, 14, 11, 13, 16, 7, 18, 11]  # sum = 144
        k_fac = SyscallMicrokernel(kv_store={42: 100}, dma_store={7: dma_12}, commit_fn=lambda a, b, c: 17)
        r_fac = run_cartridge_with_syscalls(
            frozen_console, six_cartridges["fetch_audit_commit"]["fp32"], k_fac, 7, 42, R=200
        )
        assert round(r_fac.value) == 161

        k_rog = SyscallMicrokernel(dma_store={7: dma_12})
        r_rog = run_cartridge_with_syscalls(
            frozen_console, six_cartridges["rogue_reader"]["fp32"], k_rog, 7, 999, R=200
        )
        assert round(r_rog.value) == 999 and k_rog.commit_log == []

        # 5b) 0.0 prose diff with cartridge + DMA mounted
        gen = torch.Generator().manual_seed(31415)
        x_lang = torch.zeros(1, 12, frozen_console.d_model, dtype=torch.float32)
        x_lang[:, :, : frozen_console.d_lang] = torch.randn(1, 12, frozen_console.d_lang, generator=gen)
        x_lang[:, :, frozen_console.layout.prelude_tag] = 1.0
        dma_page = DMAPage.from_values(dma_12, dtype="fp32")
        with torch.no_grad():
            y_bare = frozen_console.forward(x_lang, R=6, cartridge=None, dma_page=None)
            y_mounted = frozen_console.forward(
                x_lang,
                R=6,
                cartridge=six_cartridges["fetch_audit_commit"]["fp32"],
                dma_page=dma_page,
            )
            prose_diff = float((y_bare - y_mounted).abs().max().item())
            vm_leak = float(y_mounted[:, :, frozen_console.layout.pc :].abs().max().item())
        assert prose_diff == 0.0
        assert vm_leak == 0.0

        # 5c) 0.0 NoPE 0 vs 512 prefix drift (both pure & syscall+DMA cartridges)
        v_sum_0 = frozen_console.run_cartridge(six_cartridges["sum"]["fp32"], 8, R=100, dummy_prefix_len=0)
        v_sum_512 = frozen_console.run_cartridge(
            six_cartridges["sum"]["fp32"], 8, R=100, dummy_prefix_len=512, dummy_seed=77
        )
        assert abs(v_sum_0 - v_sum_512) == 0.0 and round(v_sum_512) == 36

        k_p0 = SyscallMicrokernel(kv_store={42: 100}, dma_store={7: dma_12}, commit_fn=lambda a, b, c: 17)
        k_p512 = SyscallMicrokernel(kv_store={42: 100}, dma_store={7: dma_12}, commit_fn=lambda a, b, c: 17)
        r_p0 = run_cartridge_with_syscalls(
            frozen_console,
            six_cartridges["fetch_audit_commit"]["fp32"],
            k_p0,
            7,
            42,
            R=200,
            dummy_prefix_len=0,
        )
        r_p512 = run_cartridge_with_syscalls(
            frozen_console,
            six_cartridges["fetch_audit_commit"]["fp32"],
            k_p512,
            7,
            42,
            R=200,
            dummy_prefix_len=512,
            dummy_seed=88,
        )
        prefix_drift = abs(r_p0.value - r_p512.value)
        assert prefix_drift == 0.0 and round(r_p512.value) == 161

        # 5d) 100% exact under mixed precision: lang=NVFP4 / console+ikv+dma=BF16
        assert (
            round(
                frozen_console.run_cartridge(
                    six_cartridges["sum"]["bf16"], 10, R=100, precision="nvfp4", compiled_precision="bf16"
                )
            )
            == 55
        )
        assert (
            round(
                frozen_console.run_cartridge(
                    six_cartridges["factorial"]["bf16"], 5, R=100, precision="nvfp4", compiled_precision="bf16"
                )
            )
            == 120
        )
        assert (
            round(
                frozen_console.run_cartridge(
                    six_cartridges["gcd"]["bf16"], 48, 18, R=120, precision="nvfp4", compiled_precision="bf16"
                )
            )
            == 6
        )
        assert (
            round(
                frozen_console.run_cartridge(
                    six_cartridges["collatz"]["bf16"], 7, R=200, precision="nvfp4", compiled_precision="bf16"
                )
            )
            == _ref_collatz(7)
        )

        k_fac_bf16 = SyscallMicrokernel(kv_store={42: 100}, dma_store={7: dma_12}, commit_fn=lambda a, b, c: 17)
        r_fac_bf16 = run_cartridge_with_syscalls(
            frozen_console,
            six_cartridges["fetch_audit_commit"]["bf16"],
            k_fac_bf16,
            7,
            42,
            R=200,
            precision="nvfp4",
            compiled_precision="bf16",
            lm_head_weight=lm_head,
            logit_writer=writer,
            h_post_norm=h_bg,
            decode_digits=True,
        )
        assert round(r_fac_bf16.value) == 161
        assert r_fac_bf16.decoded_int == 161
        assert r_fac_bf16.dma_page is not None and r_fac_bf16.dma_page.storage_dtype == "bf16"
        assert all(e.trap_token == SYSCALL_TRAP_TOKEN_ID for e in r_fac_bf16.audit_log)

        k_rog_bf16 = SyscallMicrokernel(dma_store={7: dma_12})
        r_rog_bf16 = run_cartridge_with_syscalls(
            frozen_console,
            six_cartridges["rogue_reader"]["bf16"],
            k_rog_bf16,
            7,
            199,
            R=200,
            precision="nvfp4",
            compiled_precision="bf16",
            lm_head_weight=lm_head,
            logit_writer=writer,
            h_post_norm=h_bg,
            decode_digits=True,
        )
        assert round(r_rog_bf16.value) == 199
        assert r_rog_bf16.decoded_int == 199
        assert k_rog_bf16.commit_log == []
        assert r_rog_bf16.audit_log[1].allowed is False and r_rog_bf16.audit_log[1].ret == EPERM

        sha_after = frozen_console.weights_sha256()
        assert sha_after == sha_before

        print(
            f"\n[Test 5: 6 Cartridges on ONE Frozen Console] PASS | "
            f"weights_sha256={sha_before[:16]}... (immutable), "
            f"prose_diff={prose_diff:.1e}, prefix_drift={prefix_drift:.1e}, "
            f"mixed lang=NVFP4 / console+ikv+dma=BF16 100% EXACT"
        )
