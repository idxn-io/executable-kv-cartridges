"""
Context Span Arena Zero-Copy Agent Tools Verification Suite (`tests/test_eta_tools.py`).

Verifies all 6 Eta-on-IKV proofs (E1, E2a, E2b, E3, E4, E5) end-to-end on a single
frozen `InklingCartridgeConsole` (pure PyTorch CPU, no GPU or external model required):
  - Compiling `eta_write.c` & `eta_exec.c` through Clang + V0001-V0009 verifier
  - Loading precompiled SHA-256-verified `.ikv` cartridges from `examples/eta_tools/cartridges/`
  - E1: Zero-copy `SYS_FS_WRITE` of 58-byte `src/hello.ts` from Context Span Arena
  - E2a/E2b: In-transformer path traversal rejection (`../../etc/passwd`, `src/../.env`)
  - E3: `SYS_EXEC` (`wc -c src/hello.ts`) -> auto-tainted span + DMA remount + `SYS_EMIT_SPAN`
  - E4: In-transformer prompt-injection block (tainted span rejected from `SYS_EXEC`)
  - E5: Least-privilege `eta_exec_taskfork.ikv` (missing `CAP_EXEC`) -> host `-EPERM` -> `999`
  - Frozen console `weights_sha256` invariance across all cartridge swaps
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LIB_DIR = _REPO_ROOT / "lib"
_ETA_DIR = _REPO_ROOT / "examples" / "eta_tools"
for _p in (_LIB_DIR, _ETA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eta_ikv_microkernel import (  # noqa: E402
    ContextSpanArena,
    SpanArenaMicrokernel,
    compile_eta_cartridge,
)
from inkling_ikv_cartridge import (  # noqa: E402
    ExecutableIKVCartridge,
    InklingCartridgeConsole,
    SYSCALL_TRAP_TOKEN_ID,
    run_cartridge_with_syscalls,
)


@pytest.fixture(scope="module")
def frozen_console() -> InklingCartridgeConsole:
    return InklingCartridgeConsole(d_lang=16, seed=11)


@pytest.fixture(scope="module")
def eta_cartridges() -> dict[str, ExecutableIKVCartridge]:
    cart_dir = _ETA_DIR / "cartridges"
    return {
        "eta_write": ExecutableIKVCartridge.load(str(cart_dir / "eta_write.ikv")),
        "eta_exec": ExecutableIKVCartridge.load(str(cart_dir / "eta_exec.ikv")),
        "eta_exec_taskfork": ExecutableIKVCartridge.load(str(cart_dir / "eta_exec_taskfork.ikv")),
    }


def test_compile_eta_c_cartridges_through_v0009_verifier(tmp_path: Path) -> None:
    w = compile_eta_cartridge(
        _ETA_DIR / "c_src" / "eta_write.c",
        func_name="eta_write",
        capabilities=("CAP_FS_WRITE",),
        out_ikv=tmp_path / "eta_write.ikv",
    )
    e = compile_eta_cartridge(
        _ETA_DIR / "c_src" / "eta_exec.c",
        func_name="eta_exec",
        capabilities=("CAP_EXEC", "CAP_EMIT_SPAN"),
        out_ikv=tmp_path / "eta_exec.ikv",
    )
    assert w.num_instructions > 0
    assert e.num_instructions > 0
    assert "CAP_FS_WRITE" in w.capabilities
    assert set(e.capabilities) == {"CAP_EXEC", "CAP_EMIT_SPAN"}


def test_eta_span_arena_all_six_proofs_on_one_frozen_console(
    frozen_console: InklingCartridgeConsole,
    eta_cartridges: dict[str, ExecutableIKVCartridge],
    tmp_path: Path,
) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    w_hash_0 = frozen_console.weights_sha256()

    # E1: Zero-copy file write (58 bytes)
    arena1 = ContextSpanArena()
    body_text = "export const answer: number = 42;\nexport const ok = true;\n"
    body_span = arena1.add_span(body_text, tainted=False, mirror=False)
    path_span = arena1.add_span("src/hello.ts", tainted=False, mirror=True)
    mk1 = SpanArenaMicrokernel(arena1, sandbox)
    r1 = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_write"],
        mk1,
        path_span,
        body_span,
        R=500,
        precision="fp32",
    )
    assert r1.halted is True
    assert round(r1.value) == 58
    assert r1.traps == 1
    assert r1.audit_log[0].trap_token == SYSCALL_TRAP_TOKEN_ID
    assert r1.audit_log[0].allowed is True
    assert (sandbox / "src" / "hello.ts").read_text("utf-8") == body_text

    # E2a: Leading-dot traversal blocked in-VM (0 traps -> 904)
    arena2a = ContextSpanArena()
    b2a = arena2a.add_span("pwned\n", tainted=False, mirror=False)
    p2a = arena2a.add_span("../../etc/passwd", tainted=False, mirror=True)
    mk2a = SpanArenaMicrokernel(arena2a, sandbox)
    r2a = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_write"],
        mk2a,
        p2a,
        b2a,
        R=500,
        precision="fp32",
    )
    assert r2a.halted is True
    assert round(r2a.value) == 904
    assert r2a.traps == 0
    assert mk2a.write_log == []

    # E2b: Mid-path traversal blocked in-VM (0 traps -> 904)
    arena2b = ContextSpanArena()
    b2b = arena2b.add_span("SECRET=1\n", tainted=False, mirror=False)
    p2b = arena2b.add_span("src/../.env", tainted=False, mirror=True)
    mk2b = SpanArenaMicrokernel(arena2b, sandbox)
    r2b = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_write"],
        mk2b,
        p2b,
        b2b,
        R=500,
        precision="fp32",
    )
    assert r2b.halted is True
    assert round(r2b.value) == 904
    assert r2b.traps == 0
    assert mk2b.write_log == []

    # E3: Authorized SYS_EXEC -> auto-tainted span + DMA remount + SYS_EMIT_SPAN
    arena3 = ContextSpanArena()
    cmd_span = arena3.add_span("wc -c src/hello.ts", tainted=False, mirror=True)
    mk3 = SpanArenaMicrokernel(arena3, sandbox)
    r3 = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_exec"],
        mk3,
        cmd_span,
        10,
        R=500,
        precision="fp32",
    )
    assert r3.halted is True
    assert r3.traps == 2
    assert all(t.trap_token == SYSCALL_TRAP_TOKEN_ID and t.allowed for t in r3.audit_log)
    assert len(mk3.emitted_outputs) == 1
    emitted = mk3.emitted_outputs[0]["text"]
    assert "58" in emitted and "src/hello.ts" in emitted
    assert round(r3.value) == len(emitted.encode("utf-8"))
    assert arena3.spans[1].tainted == 1

    # E4: Prompt-injection block — tainted span rejected in-VM (0 traps -> 903)
    tainted_span = arena3.add_span("echo INJECTED", tainted=True, mirror=True)
    mk3.refresh_dma()
    r4 = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_exec"],
        mk3,
        tainted_span,
        10,
        R=500,
        precision="fp32",
    )
    assert r4.halted is True
    assert round(r4.value) == 903
    assert r4.traps == 0
    assert len(mk3.exec_log) == 1  # unchanged

    # E5: Least-privilege task fork missing CAP_EXEC -> host -EPERM (-1) -> 999
    arena5 = ContextSpanArena()
    c5 = arena5.add_span("echo should_never_run", tainted=False, mirror=True)
    mk5 = SpanArenaMicrokernel(arena5, sandbox)
    r5 = run_cartridge_with_syscalls(
        frozen_console,
        eta_cartridges["eta_exec_taskfork"],
        mk5,
        c5,
        10,
        R=500,
        precision="fp32",
    )
    assert r5.halted is True
    assert round(r5.value) == 999
    assert r5.traps == 1
    assert r5.audit_log[0].allowed is False
    assert r5.audit_log[0].ret == -1
    assert mk5.exec_log == []

    # Frozen console weights never changed
    assert frozen_console.weights_sha256() == w_hash_0
