#!/usr/bin/env python3
"""
Eta-on-IKV Context Span Arena + Zero-Copy Syscall Microkernel.

Demonstrates passing arbitrary string arguments (file paths, source code bodies,
shell commands) to frozen-transformer `.ikv` cartridges via host-indexed
`(offset, size)` handles in the read-only Layer-11 NoPE DMA page:

  - Zero JSON schemas, zero JSON escaping, zero payload re-emission.
  - Control spans (paths <= 42B) are mirrored byte-for-byte into DMA words [22..63]
    so the C cartridge verifies path jails ("..", leading '/', '.', NUL) INSIDE
    the transformer before ever firing `<|SYSCALL_TRAP|>` (token 200059).
  - Bulk data spans (file bodies) stay in host RAM and are passed zero-copy as
    `(offset, size)` descriptors.
  - External tool outputs (`SYS_EXEC` stdout) are automatically tagged `tainted=1`
    in the DMA descriptor table, enabling in-transformer prompt-injection defense.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LIB_DIR = _REPO_ROOT / "lib"
if _LIB_DIR.is_dir() and str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))

from inkling_ikv_cartridge import (  # noqa: E402
    DMAPage,
    EPERM,
    ExecutableIKVCartridge,
    MAX_DMA_ENTRIES,
    SYSCALL_TRAP_TOKEN_ID,
    SYSRET_TOKEN_ID,
    SyscallAuditEntry,
    compile_c_to_ikv,
)

# Syscall numbers matching c_src/eta_write.c & c_src/eta_exec.c
SYS_FS_WRITE = 11
SYS_EXEC = 20
SYS_EMIT_SPAN = 41

ETA_SYSCALL_CAP_MAP: Dict[int, str] = {
    SYS_FS_WRITE: "CAP_FS_WRITE",
    SYS_EXEC: "CAP_EXEC",
    SYS_EMIT_SPAN: "CAP_EMIT_SPAN",
}

MAX_SPANS = 4
SPAN_STRIDE = 5  # odd stride avoids Clang 19 `or disjoint` on 4*s + k
MIRROR_START = 2 + SPAN_STRIDE * MAX_SPANS  # word 22
MIRROR_CAPACITY = MAX_DMA_ENTRIES - MIRROR_START  # 42 bytes (words 22..63)


@dataclass
class SpanRecord:
    span_id: int
    offset: int
    length: int
    tainted: int  # 0 = clean LLM output, 1 = untrusted external/tool output
    mirror_base: int  # >= 22 if mirrored in DMA, else -1
    label: str = ""


class ContextSpanArena:
    """Append-only Context Byte Arena with Layer-11 NoPE DMA descriptor table."""

    def __init__(self, policy_flags: int = 0) -> None:
        self.buf = bytearray()
        self.spans: List[SpanRecord] = []
        self.policy_flags = int(policy_flags)
        self._mirror_bytes: List[int] = []

    def add_span(
        self,
        text: str | bytes,
        *,
        tainted: bool = False,
        mirror: bool = False,
        label: str = "",
    ) -> int:
        if len(self.spans) >= MAX_SPANS:
            raise ValueError(f"Span arena full (max {MAX_SPANS} spans in 64-word DMA prototype)")
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        offset = len(self.buf)
        self.buf.extend(raw)
        self.buf.extend(b"\n")

        mirror_base = -1
        if mirror:
            if len(self._mirror_bytes) + len(raw) > MIRROR_CAPACITY:
                raise ValueError(
                    f"Mirror overflow: need {len(raw)}B, only "
                    f"{MIRROR_CAPACITY - len(self._mirror_bytes)}B free in 64-word DMA page"
                )
            mirror_base = MIRROR_START + len(self._mirror_bytes)
            self._mirror_bytes.extend(int(b) for b in raw)

        sid = len(self.spans)
        self.spans.append(
            SpanRecord(
                span_id=sid,
                offset=offset,
                length=len(raw),
                tainted=1 if tainted else 0,
                mirror_base=mirror_base,
                label=label,
            )
        )
        return sid

    def slice_bytes(self, span_id: int, byte_off: int = 0, byte_len: Optional[int] = None) -> bytes:
        rec = self.spans[span_id]
        start = rec.offset + max(0, int(byte_off))
        avail = max(0, rec.length - max(0, int(byte_off)))
        take = avail if byte_len is None else min(avail, max(0, int(byte_len)))
        return bytes(self.buf[start : start + take])

    def build_dma_words(self) -> List[int]:
        words = [0] * MIRROR_START
        words[0] = len(self.spans)
        words[1] = self.policy_flags
        for rec in self.spans:
            base = 2 + SPAN_STRIDE * rec.span_id
            words[base + 0] = rec.offset
            words[base + 1] = rec.length
            words[base + 2] = rec.tainted
            words[base + 3] = rec.mirror_base
            words[base + 4] = 0
        words.extend(self._mirror_bytes)
        assert len(words) <= MAX_DMA_ENTRIES
        return words

    def to_dma_page(self, dtype: str = "fp32") -> DMAPage:
        return DMAPage.from_values(
            self.build_dma_words(),
            dtype=dtype,
            metadata={"kind": "eta_span_arena", "num_spans": len(self.spans)},
        )


class SpanArenaMicrokernel:
    """
    Host-side capability-enforcing microkernel for zero-copy Context Span Arena tools.

    Drop-in compatible with `GraftedInkling2LoopConsole.execute_cartridge_with_syscalls(...)`
    AND `run_cartridge_with_syscalls(...)` on `InklingCartridgeConsole` — zero changes to
    the frozen 26.4B console or `.ikv` binary format.
    """

    def __init__(self, arena: ContextSpanArena, sandbox_dir: Path, dma_dtype: str = "fp32") -> None:
        self.arena = arena
        self.sandbox_dir = Path(sandbox_dir).resolve()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.dma_dtype = dma_dtype
        self.current_dma_page: Optional[DMAPage] = arena.to_dma_page(dtype=dma_dtype)
        self.audit_log: List[SyscallAuditEntry] = []
        self.write_log: List[Dict[str, Any]] = []
        self.exec_log: List[Dict[str, Any]] = []
        self.emitted_outputs: List[Dict[str, Any]] = []

    def refresh_dma(self, dma_dtype: Optional[str] = None) -> DMAPage:
        self.current_dma_page = self.arena.to_dma_page(dtype=dma_dtype or self.dma_dtype)
        return self.current_dma_page

    def handle_trap(
        self,
        cartridge: ExecutableIKVCartridge,
        nr: int,
        args: Tuple[int, int, int],
        pc: int,
        trap_token: int = SYSCALL_TRAP_TOKEN_ID,
        dma_dtype: str = "fp32",
    ) -> Tuple[int, Optional[DMAPage], SyscallAuditEntry]:
        a0, a1, a2 = int(args[0]), int(args[1]), int(args[2])
        req_cap = ETA_SYSCALL_CAP_MAP.get(int(nr))
        caps = cartridge.capabilities

        if req_cap is None or req_cap not in caps:
            cur_len = self.current_dma_page.num_entries if self.current_dma_page is not None else 0
            entry = SyscallAuditEntry(
                trap_token=int(trap_token),
                sysret_token=SYSRET_TOKEN_ID,
                pc=int(pc),
                nr=int(nr),
                required_cap=req_cap,
                args=(a0, a1, a2),
                allowed=False,
                ret=EPERM,
                dma_len=cur_len,
            )
            self.audit_log.append(entry)
            return EPERM, self.current_dma_page, entry

        ret = -22  # EINVAL
        if nr == SYS_FS_WRITE:
            path_str = self.arena.slice_bytes(a0).decode("utf-8", errors="strict")
            body = self.arena.slice_bytes(a1)
            # Defense-in-depth host jail check (mirrors in-VM check)
            target = (self.sandbox_dir / path_str).resolve()
            if not str(target).startswith(str(self.sandbox_dir) + os.sep):
                ret = -13
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
                ret = len(body)
                self.write_log.append(
                    {
                        "path": path_str,
                        "abs_path": str(target),
                        "bytes_written": len(body),
                        "body_span": a1,
                        "arena_offset": self.arena.spans[a1].offset,
                        "arena_len": self.arena.spans[a1].length,
                    }
                )

        elif nr == SYS_EXEC:
            cmd = self.arena.slice_bytes(a0).decode("utf-8", errors="strict")
            timeout_s = max(1, min(30, a1))
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(self.sandbox_dir),
                capture_output=True,
                timeout=timeout_s,
            )
            out_bytes = proc.stdout + proc.stderr
            res_span = self.arena.add_span(
                out_bytes,
                tainted=True,  # External tool output is ALWAYS tainted
                mirror=False,
                label=f"exec_out:{cmd}",
            )
            self.refresh_dma(dma_dtype=dma_dtype)
            self.exec_log.append(
                {
                    "cmd": cmd,
                    "returncode": int(proc.returncode),
                    "stdout_len": len(out_bytes),
                    "stdout_preview": out_bytes.decode("utf-8", errors="replace")[:120],
                    "result_span_id": res_span,
                    "result_tainted": True,
                }
            )
            ret = res_span

        elif nr == SYS_EMIT_SPAN:
            sliced = self.arena.slice_bytes(a0, byte_off=a1, byte_len=a2)
            self.emitted_outputs.append(
                {
                    "span_id": a0,
                    "byte_off": a1,
                    "byte_len": len(sliced),
                    "text": sliced.decode("utf-8", errors="replace"),
                }
            )
            ret = 0

        cur_len = self.current_dma_page.num_entries if self.current_dma_page is not None else 0
        entry = SyscallAuditEntry(
            trap_token=int(trap_token),
            sysret_token=SYSRET_TOKEN_ID,
            pc=int(pc),
            nr=int(nr),
            required_cap=req_cap,
            args=(a0, a1, a2),
            allowed=True,
            ret=ret,
            dma_len=cur_len,
        )
        self.audit_log.append(entry)
        return ret, self.current_dma_page, entry


def compile_eta_cartridge(
    c_path: Path,
    func_name: str,
    capabilities: Sequence[str],
    out_ikv: Path,
    program_name: Optional[str] = None,
) -> ExecutableIKVCartridge:
    c_source = c_path.read_text(encoding="utf-8")
    cart = compile_c_to_ikv(
        c_source,
        func_name=func_name,
        verify=True,
        dtype="fp32",
        capabilities=tuple(capabilities),
    )
    out_ikv.parent.mkdir(parents=True, exist_ok=True)
    cart.save(str(out_ikv))
    return ExecutableIKVCartridge.load(str(out_ikv))
