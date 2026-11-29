"""
Mode B: Console + Hot-Swappable `.ikv` Bytecode Cartridge Architecture
for Thinking Machines Lab's Inkling 2 Mini (`TML-d24-varloop-research`).

Architecture:
  - ONE frozen `InklingCartridgeConsole` (24 stored layers: 6L Prelude ->
    12L x R Middle Core with Kimi AttnRes + Global NoPE Fetch -> 6L Final,
    128 pretrained language experts [0..127] + 1 frozen universal VM expert
    at MoE slot 128) executes ANY compiled C program without modifying a
    single model weight (`weights_sha256()` is 100% invariant!).
  - Verified C programs are compiled via `ikv_clang_driver` + mandatory
    `ikv_ir_verifier` (V0001-V0008 gate) into self-contained binary `.ikv`
    bytecode cartridges (`ExecutableIKVCartridge`) holding Global NoPE
    `(K, V)` tensors plus a SHA-256-verified JSON manifest.
  - Zero Python `if opcode == ...` branching in the VM forward pass: every
    opcode path runs in parallel through analytical ReGLU FFN weights and is
    masked by the NoPE-fetched opcode one-hot vector and `running` halt gate.
  - Zero big-M constants anywhere in the universal VM expert -> bit-exact in
    FP32 (up to 2^24, e.g. fact(7)=5040) AND exact in mixed-precision BF16
    (up to BF16's physical 7-bit mantissa ceiling of 256).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from inkling_looped_target import (  # noqa: E402
    FINAL_LAYERS,
    MIDDLE_LAYERS,
    PRELUDE_LAYERS,
    TOTAL_STORED_LAYERS,
    KimiAttnResMerge,
    PostNormLogitWriter,
    ReLUDecimalDigitExtractor,
    _IRBlock,
    _IRFunc,
    _IRInst,
    _parse_llvm_ir_module,
    quantize_nvfp4,
    quantize_tensor,
    relu_step,
)
from ikv_clang_driver import (  # noqa: E402
    IKVVerificationError,
    compile_c_to_ir,
)
from ikv_ir_verifier import VerificationResult, verify_ir  # noqa: E402

# =============================================================================
# Universal VM ISA Constants
# =============================================================================

IKV_MAGIC = b"IKV1"
ISA_VERSION = "ikv-vm-1.1"

# Inkling 2 Mini unused padded vocab tokens for in-transformer syscall ABI
SYSCALL_TRAP_TOKEN_ID = 200059  # <|SYSCALL_TRAP|>
SYSRET_TOKEN_ID = 200064        # <|SYSRET|>

# Standard syscall numbers & capability names ("seccomp for LLMs")
SYS_DMA_FETCH = 1
SYS_KV_READ = 2
SYS_COMMIT = 3
SYS_TIME = 4
EPERM = -1

CAP_DMA_FETCH = "CAP_DMA_FETCH"
CAP_KV_READ = "CAP_KV_READ"
CAP_COMMIT = "CAP_COMMIT"
CAP_TIME = "CAP_TIME"

SYSCALL_CAP_MAP: Dict[int, str] = {
    SYS_DMA_FETCH: CAP_DMA_FETCH,
    SYS_KV_READ: CAP_KV_READ,
    SYS_COMMIT: CAP_COMMIT,
    SYS_TIME: CAP_TIME,
}

NUM_REGS = 16
MAX_INSTRUCTIONS = 128  # pc in [0, 127] -> exact radix-8 key (hi in 0..15, lo in 0..7)
PC_HI_BINS = 16
PC_LO_BINS = 8
CART_KEY_TAG = 4.0
D_KEY = PC_HI_BINS + PC_LO_BINS + 1  # 25: oh_hi[16] + oh_lo[8] + tag[1]

# Read-only NoPE DMA `.ikv` page geometry (strictly orthogonal key subspace)
MAX_DMA_ENTRIES = 64    # addr in [0, 63] -> exact 1-hot key [oh_dma(64), dma_tag(1)]
DMA_KEY_TAG = 4.0
D_DMA_KEY = MAX_DMA_ENTRIES + 1      # 65: oh_dma[64] + dma_tag[1]

OPCODES: Tuple[str, ...] = (
    "NOP",          # 0:  no-op, pc += 1
    "MOVI",         # 1:  r[dst] = imm
    "MOV",          # 2:  r[dst] = r[src1]
    "ADD",          # 3:  r[dst] = r[src1] + r[src2]
    "SUB",          # 4:  r[dst] = r[src1] - r[src2]
    "MUL",          # 5:  r[dst] = r[src1] * r[src2]
    "ADDI",         # 6:  r[dst] = r[src1] + imm
    "SUBI",         # 7:  r[dst] = r[src1] - imm
    "DIV2_PARITY",  # 8:  r[dst] = floor(r[src1] / 2), r[dst2] = r[src1] % 2
    "CMP_EQ",       # 9:  r[dst] = (r[src1] == r[src2])
    "CMP_LT",       # 10: r[dst] = (r[src1] <  r[src2])
    "CMP_LE",       # 11: r[dst] = (r[src1] <= r[src2])
    "CMP_GT",       # 12: r[dst] = (r[src1] >  r[src2])
    "CMP_NE",       # 13: r[dst] = (r[src1] != r[src2])
    "CMP_GE",       # 14: r[dst] = (r[src1] >= r[src2])
    "JMP",          # 15: pc = target
    "BEQ",          # 16: pc = (r[src1] == r[src2]) ? target : pc + 1
    "BNE",          # 17: pc = (r[src1] != r[src2]) ? target : pc + 1
    "BLT",          # 18: pc = (r[src1] <  r[src2]) ? target : pc + 1
    "BLE",          # 19: pc = (r[src1] <= r[src2]) ? target : pc + 1
    "BGT",          # 20: pc = (r[src1] >  r[src2]) ? target : pc + 1
    "BGE",          # 21: pc = (r[src1] >= r[src2]) ? target : pc + 1
    "HALT",         # 22: running = 0
    "SYSCALL",      # 23: pc += 1, trapped = 1, running = 0 (ABI: r7=nr, r0..r2=args)
    "DMA_LOAD",     # 24: r[dst] = V_dma[r[src1]] via orthogonal Global NoPE DMA head
)
OP_TO_ID: Dict[str, int] = {op: idx for idx, op in enumerate(OPCODES)}
NUM_OPCODES = len(OPCODES)  # 25

# Value tensor V layout: [op_oh(25), dst_oh(16), dst2_oh(16), src1_oh(16), src2_oh(16), imm(1), target(1), halt(1)]
V_OFF_OP = 0
V_OFF_DST = V_OFF_OP + NUM_OPCODES          # 25
V_OFF_DST2 = V_OFF_DST + NUM_REGS           # 41
V_OFF_SRC1 = V_OFF_DST2 + NUM_REGS          # 57
V_OFF_SRC2 = V_OFF_SRC1 + NUM_REGS          # 73
V_OFF_IMM = V_OFF_SRC2 + NUM_REGS           # 89
V_OFF_TARGET = V_OFF_IMM + 1                # 90
V_OFF_HALT = V_OFF_TARGET + 1               # 91
D_VAL = V_OFF_HALT + 1                      # 92

_DTYPE_NAME_TO_TORCH: Dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


@dataclass
class VMInstruction:
    """Single register-machine instruction packed into a `.ikv` cartridge row."""
    op: str
    dst: Optional[int] = None
    src1: Optional[int] = None
    src2: Optional[int] = None
    dst2: Optional[int] = None
    imm: float = 0.0
    target: int = 0

    def format_asm(self, pc: int) -> str:
        parts = [f"{pc:02d}: {self.op}"]
        if self.op == "DIV2_PARITY":
            d1 = f"r{self.dst}" if self.dst is not None else "_"
            d2 = f"r{self.dst2}" if self.dst2 is not None else "_"
            parts.append(f"{d1}, {d2}, r{self.src1}")
        elif self.op == "MOVI":
            parts.append(f"r{self.dst}, #{self.imm:g}")
        elif self.op == "MOV":
            parts.append(f"r{self.dst}, r{self.src1}")
        elif self.op in ("ADDI", "SUBI"):
            parts.append(f"r{self.dst}, r{self.src1}, #{self.imm:g}")
        elif self.op in ("ADD", "SUB", "MUL", "CMP_EQ", "CMP_LT", "CMP_LE", "CMP_GT", "CMP_NE", "CMP_GE"):
            parts.append(f"r{self.dst}, r{self.src1}, r{self.src2}")
        elif self.op == "JMP":
            parts.append(f"@{self.target}")
        elif self.op in ("BEQ", "BNE", "BLT", "BLE", "BGT", "BGE"):
            parts.append(f"r{self.src1}, r{self.src2} -> @{self.target}")
        elif self.op == "SYSCALL":
            parts.append("(r7=nr, r0..r2=args)")
        elif self.op == "DMA_LOAD":
            parts.append(f"r{self.dst}, dma[r{self.src1}]")
        return " ".join(parts)


def encode_pc_key(pc: int) -> torch.Tensor:
    """Encode integer PC in [0, 127] as radix-8 one-hot key [oh_hi(16), oh_lo(8), tag(1)]."""
    if not (0 <= pc < MAX_INSTRUCTIONS):
        raise ValueError(f"PC {pc} out of range [0, {MAX_INSTRUCTIONS - 1}]")
    k = torch.zeros(D_KEY, dtype=torch.float32)
    hi = pc // PC_LO_BINS
    lo = pc % PC_LO_BINS
    k[hi] = 1.0
    k[PC_HI_BINS + lo] = 1.0
    k[PC_HI_BINS + PC_LO_BINS] = CART_KEY_TAG
    return k


def encode_dma_key(addr: int) -> torch.Tensor:
    """Encode integer DMA address in [0, 63] as exact one-hot key [oh_dma(64), dma_tag(1)]."""
    if not (0 <= addr < MAX_DMA_ENTRIES):
        raise ValueError(f"DMA address {addr} out of range [0, {MAX_DMA_ENTRIES - 1}]")
    k = torch.zeros(D_DMA_KEY, dtype=torch.float32)
    k[addr] = 1.0
    k[MAX_DMA_ENTRIES] = DMA_KEY_TAG
    return k


def encode_instruction_value(inst: VMInstruction) -> torch.Tensor:
    """Encode a `VMInstruction` into a D_VAL-dim vector for `.ikv` V tensor."""
    if inst.op not in OP_TO_ID:
        raise ValueError(f"Unknown opcode: {inst.op}")
    v = torch.zeros(D_VAL, dtype=torch.float32)
    v[V_OFF_OP + OP_TO_ID[inst.op]] = 1.0
    if inst.dst is not None:
        assert 0 <= inst.dst < NUM_REGS
        v[V_OFF_DST + inst.dst] = 1.0
    if inst.dst2 is not None:
        assert 0 <= inst.dst2 < NUM_REGS
        v[V_OFF_DST2 + inst.dst2] = 1.0
    if inst.src1 is not None:
        assert 0 <= inst.src1 < NUM_REGS
        v[V_OFF_SRC1 + inst.src1] = 1.0
    if inst.src2 is not None:
        assert 0 <= inst.src2 < NUM_REGS
        v[V_OFF_SRC2 + inst.src2] = 1.0
    v[V_OFF_IMM] = float(inst.imm)
    v[V_OFF_TARGET] = float(inst.target)
    v[V_OFF_HALT] = 1.0 if inst.op == "HALT" else 0.0
    return v


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Deterministic raw bytes for any PyTorch tensor (including bfloat16)."""
    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        return tc.view(torch.uint16).numpy().tobytes()
    return tc.numpy().tobytes()


def _tensor_from_raw_bytes(buf: bytes, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.bfloat16:
        t_u16 = torch.frombuffer(bytearray(buf), dtype=torch.uint16).clone()
        return t_u16.view(torch.bfloat16).reshape(shape)
    return torch.frombuffer(bytearray(buf), dtype=dtype).clone().reshape(shape)


def _canonicalize_capabilities(capabilities: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not capabilities:
        return ()
    if isinstance(capabilities, (str, bytes)):
        raise ValueError("capabilities must be a sequence of capability strings, not a single string")
    return tuple(sorted({str(c).strip() for c in capabilities if str(c).strip()}))


def _sha256_kv(
    K: torch.Tensor,
    V: torch.Tensor,
    capabilities: Optional[Sequence[str]] = None,
) -> str:
    """
    SHA-256 tamper digest over the canonicalized `capabilities` tuple + raw `(K, V)` bytes.
    Editing either the `(K, V)` payload OR the `capabilities` bitmask in a saved `.ikv`
    file invalidates this digest and causes `ExecutableIKVCartridge.load()` to reject it.
    """
    caps = _canonicalize_capabilities(capabilities)
    h = hashlib.sha256()
    h.update(b"IKV1-CAPS\x00")
    h.update(json.dumps(list(caps), separators=(",", ":")).encode("utf-8"))
    h.update(b"\x00KV\x00")
    h.update(_tensor_raw_bytes(K))
    h.update(_tensor_raw_bytes(V))
    return h.hexdigest()


# =============================================================================
# 1. ExecutableIKVCartridge, DMAPage & Binary `.ikv` File Format
# =============================================================================

@dataclass
class DMAPage:
    """
    Read-only Global NoPE `.ikv` DMA page mounted into an orthogonal key/value
    subspace of `ConsoleGlobalNoPEAttention`:
      - `K`: [num_entries, D_DMA_KEY] (one-hot addr[0..63] + DMA_KEY_TAG)
      - `V`: [num_entries, 1]         (scalar integer value at each DMA slot)
      - Zero positional encoding, zero language token exposure, zero weight edits.
    """
    K: torch.Tensor
    V: torch.Tensor
    values: Tuple[int, ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_entries(self) -> int:
        return int(self.K.shape[0])

    @property
    def storage_dtype(self) -> str:
        return str(self.metadata.get("dtype", "fp32"))

    @classmethod
    def from_values(
        cls,
        values: Sequence[Union[int, float]],
        dtype: str = "fp32",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "DMAPage":
        vals = [int(v) for v in values]
        if len(vals) > MAX_DMA_ENTRIES:
            raise ValueError(f"DMA page has {len(vals)} entries (max {MAX_DMA_ENTRIES})")
        tdtype = _DTYPE_NAME_TO_TORCH[dtype.lower()]
        if len(vals) == 0:
            K = torch.zeros((0, D_DMA_KEY), dtype=tdtype)
            V = torch.zeros((0, 1), dtype=tdtype)
        else:
            K = torch.stack([encode_dma_key(i) for i in range(len(vals))], dim=0).to(tdtype)
            V = torch.tensor([[float(v)] for v in vals], dtype=torch.float32).to(tdtype)
        meta = dict(metadata or {})
        meta["dtype"] = dtype.lower()
        meta["num_entries"] = len(vals)
        return cls(K=K, V=V, values=tuple(vals), metadata=meta)

    def to_dtype(self, dtype: str) -> "DMAPage":
        tdtype = _DTYPE_NAME_TO_TORCH[dtype.lower()]
        meta = dict(self.metadata)
        meta["dtype"] = dtype.lower()
        return DMAPage(
            K=self.K.to(tdtype).clone(),
            V=self.V.to(tdtype).clone(),
            values=self.values,
            metadata=meta,
        )


@dataclass
class ExecutableIKVCartridge:
    """
    Self-contained executable `.ikv` bytecode cartridge for `InklingCartridgeConsole`.

    Contains Global NoPE `(K, V)` tensors encoding a verified compiled program:
      - `K`: [num_instructions, D_KEY]  (PC radix-8 keys + cartridge tag)
      - `V`: [num_instructions, D_VAL]  (opcode one-hot, register selectors, imm, target, halt)
      - `manifest`: JSON-serializable metadata + signed `capabilities` + integrity checksums.
    """
    K: torch.Tensor
    V: torch.Tensor
    manifest: Dict[str, object]
    instructions: List[VMInstruction] = field(default_factory=list)

    @property
    def program_name(self) -> str:
        return str(self.manifest["program_name"])

    @property
    def num_instructions(self) -> int:
        return int(self.K.shape[0])

    @property
    def storage_dtype(self) -> str:
        return str(self.manifest.get("dtype", "fp32"))

    @property
    def capabilities(self) -> Tuple[str, ...]:
        raw = self.manifest.get("capabilities", [])
        if raw is None:
            return ()
        return _canonicalize_capabilities(raw)  # type: ignore[arg-type]

    @classmethod
    def from_instructions(
        cls,
        instructions: Sequence[VMInstruction],
        program_name: str,
        verifier_status: str = "verified",
        source_sha256: str = "",
        arg_names: Optional[Sequence[str]] = None,
        capabilities: Optional[Sequence[str]] = None,
        dtype: str = "fp32",
    ) -> "ExecutableIKVCartridge":
        if not instructions:
            raise ValueError("Cartridge must contain at least 1 instruction")
        if len(instructions) > MAX_INSTRUCTIONS:
            raise ValueError(
                f"Program has {len(instructions)} instructions (max {MAX_INSTRUCTIONS})"
            )
        caps = _canonicalize_capabilities(capabilities)
        tdtype = _DTYPE_NAME_TO_TORCH[dtype.lower()]
        K = torch.stack([encode_pc_key(pc) for pc in range(len(instructions))], dim=0).to(tdtype)
        V = torch.stack([encode_instruction_value(inst) for inst in instructions], dim=0).to(tdtype)

        max_reg = 0
        for inst in instructions:
            for r in (inst.dst, inst.dst2, inst.src1, inst.src2):
                if r is not None and r > max_reg:
                    max_reg = r

        manifest: Dict[str, object] = {
            "program_name": program_name,
            "isa_version": ISA_VERSION,
            "num_instructions": len(instructions),
            "max_reg": max_reg,
            "verifier_status": verifier_status,
            "dtype": dtype.lower(),
            "d_k": D_KEY,
            "d_v": D_VAL,
            "capabilities": list(caps),
            "sha256_kv": _sha256_kv(K, V, caps),
            "source_sha256": source_sha256,
            "arg_names": list(arg_names or []),
            "disassembly": [inst.format_asm(pc) for pc, inst in enumerate(instructions)],
        }
        return cls(K=K, V=V, manifest=manifest, instructions=list(instructions))

    def to_dtype(self, dtype: str) -> "ExecutableIKVCartridge":
        """Return a copy of this cartridge cast to `fp32`, `bf16`, or `fp16`."""
        tdtype = _DTYPE_NAME_TO_TORCH[dtype.lower()]
        K = self.K.to(tdtype).clone()
        V = self.V.to(tdtype).clone()
        caps = self.capabilities
        manifest = dict(self.manifest)
        manifest["dtype"] = dtype.lower()
        manifest["capabilities"] = list(caps)
        manifest["sha256_kv"] = _sha256_kv(K, V, caps)
        return ExecutableIKVCartridge(K=K, V=V, manifest=manifest, instructions=list(self.instructions))

    def save(self, path: str, dtype: Optional[str] = None) -> int:
        """
        Write self-contained binary `.ikv` file:
          [4B magic b"IKV1"][4B uint32 header_len][UTF-8 JSON header][K bytes][V bytes]
        Returns total bytes written.
        """
        cart = self.to_dtype(dtype) if dtype is not None else self
        caps = cart.capabilities
        manifest = dict(cart.manifest)
        manifest["capabilities"] = list(caps)
        manifest["sha256_kv"] = _sha256_kv(cart.K, cart.V, caps)
        header_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        k_bytes = _tensor_raw_bytes(cart.K)
        v_bytes = _tensor_raw_bytes(cart.V)

        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            f.write(IKV_MAGIC)
            f.write(struct.pack("<I", len(header_bytes)))
            f.write(header_bytes)
            f.write(k_bytes)
            f.write(v_bytes)
        return 4 + 4 + len(header_bytes) + len(k_bytes) + len(v_bytes)

    @classmethod
    def load(cls, path: str) -> "ExecutableIKVCartridge":
        """Read and integrity-verify a binary `.ikv` cartridge file from disk."""
        with open(path, "rb") as f:
            data = f.read()
        if len(data) < 8 or data[:4] != IKV_MAGIC:
            raise ValueError(f"Invalid .ikv file (bad magic): {path}")
        (header_len,) = struct.unpack("<I", data[4:8])
        if 8 + header_len > len(data):
            raise ValueError(f"Corrupted .ikv header length in {path}")
        manifest = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        if manifest.get("isa_version") != ISA_VERSION:
            raise ValueError(
                f"ISA mismatch: got {manifest.get('isa_version')}, expected {ISA_VERSION}"
            )

        raw_caps = manifest.get("capabilities", [])
        if not isinstance(raw_caps, list) or not all(isinstance(c, str) for c in raw_caps):
            raise ValueError(f"Invalid capabilities field in .ikv manifest: {path}")
        caps = _canonicalize_capabilities(raw_caps)

        n = int(manifest["num_instructions"])
        d_k = int(manifest["d_k"])
        d_v = int(manifest["d_v"])
        dtype_name = str(manifest.get("dtype", "fp32")).lower()
        tdtype = _DTYPE_NAME_TO_TORCH[dtype_name]
        elem_bytes = torch.tensor([], dtype=tdtype).element_size()

        k_size = n * d_k * elem_bytes
        v_size = n * d_v * elem_bytes
        offset = 8 + header_len
        if offset + k_size + v_size != len(data):
            raise ValueError(
                f"Truncated/extra bytes in {path}: expected {offset + k_size + v_size}, got {len(data)}"
            )

        K = _tensor_from_raw_bytes(data[offset : offset + k_size], (n, d_k), tdtype)
        V = _tensor_from_raw_bytes(data[offset + k_size : offset + k_size + v_size], (n, d_v), tdtype)

        actual_sha = _sha256_kv(K, V, caps)
        expected_sha = str(manifest.get("sha256_kv", ""))
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 integrity check failed for {path}: expected {expected_sha}, got {actual_sha}"
            )
        manifest["capabilities"] = list(caps)
        return cls(K=K, V=V, manifest=manifest)


# =============================================================================
# 2. Pure Tensor/FFN Universal VM & InklingCartridgeConsole (ONE Frozen Model)
# =============================================================================

VM_EXPERT_SLOT = 128
DIV2_MAX = 256  # Exact floor(x/2) and x%2 for integers x in [0, 257]


class _ConsoleLayout:
    """Fixed residual-stream channel layout for `InklingCartridgeConsole`."""

    def __init__(self, d_lang: int = 32):
        self.d_lang = d_lang
        c = d_lang

        # Control / routing channels
        self.comp_mode = c; c += 1
        self.one = c; c += 1
        self.prelude_tag = c; c += 1
        self.has_msg = c; c += 1

        # Persistent VM architectural state (carried across Middle passes via AttnRes)
        self.regs = c; c += NUM_REGS  # r[0..15]
        self.pc = c; c += 1
        self.running = c; c += 1
        self.trapped = c; c += 1

        # Transient per-instruction scratchpad (overwritten cleanly every 6-layer cycle)
        self.pc_key = c; c += D_KEY        # [oh_hi(16), oh_lo(8), tag(1)]
        self.pc_lo = c; c += 1
        self.fetch = c; c += D_VAL         # V[pc] from Global NoPE program fetch
        self.val1 = c; c += 1
        self.val2 = c; c += 1

        # Orthogonal Global NoPE DMA fetch scratchpad (Stage 3 -> Stage 4 Attn -> Stage 4 MoE)
        self.dma_key = c; c += D_DMA_KEY   # [oh_dma(64), dma_tag(1)]
        self.dma_val = c; c += 1           # V_dma[r[src1]] from Global NoPE DMA fetch

        # Parallel ALU outputs (9 channels)
        self.alu_movi = c; c += 1
        self.alu_mov = c; c += 1
        self.alu_add = c; c += 1
        self.alu_sub = c; c += 1
        self.alu_mul = c; c += 1
        self.alu_addi = c; c += 1
        self.alu_subi = c; c += 1
        self.alu_div2 = c; c += 1
        self.alu_parity = c; c += 1

        # Parallel integer comparators (6 channels)
        self.cmp_eq = c; c += 1
        self.cmp_lt = c; c += 1
        self.cmp_le = c; c += 1
        self.cmp_gt = c; c += 1
        self.cmp_ne = c; c += 1
        self.cmp_ge = c; c += 1

        # Opcode-masked multiplexed outputs (3 channels)
        self.res1 = c; c += 1
        self.res2 = c; c += 1
        self.branch_taken = c; c += 1

        self.d_model = c

    @property
    def immutable_chs(self) -> List[int]:
        return [self.comp_mode, self.one]

    @property
    def carried_chs(self) -> List[int]:
        return list(range(self.regs, self.regs + NUM_REGS)) + [self.pc, self.running, self.trapped]

    def fetch_op(self, op: str) -> int:
        return self.fetch + V_OFF_OP + OP_TO_ID[op]

    def fetch_dst(self, i: int) -> int:
        return self.fetch + V_OFF_DST + i

    def fetch_dst2(self, i: int) -> int:
        return self.fetch + V_OFF_DST2 + i

    def fetch_src1(self, i: int) -> int:
        return self.fetch + V_OFF_SRC1 + i

    def fetch_src2(self, i: int) -> int:
        return self.fetch + V_OFF_SRC2 + i

    @property
    def fetch_imm(self) -> int:
        return self.fetch + V_OFF_IMM

    @property
    def fetch_target(self) -> int:
        return self.fetch + V_OFF_TARGET

    @property
    def fetch_halt(self) -> int:
        return self.fetch + V_OFF_HALT


class _ReGLUBuilder:
    """Helper to assemble analytical ReGLU FFN matrices (zero big-M, zero biases)."""

    def __init__(self, d_model: int):
        self.d_model = d_model
        self.g_rows: List[Dict[int, float]] = []
        self.u_rows: List[Dict[int, float]] = []
        self.d_cols: List[Dict[int, float]] = []

    def add_unit(
        self,
        gate: Dict[int, float],
        up: Dict[int, float],
        down: Dict[int, float],
    ) -> None:
        self.g_rows.append(gate)
        self.u_rows.append(up)
        self.d_cols.append(down)

    def clear_channel(self, ch: int, one_ch: int) -> None:
        self.add_unit({one_ch: 1.0}, {ch: -1.0}, {ch: 1.0})

    def add_relu_step(
        self,
        x_terms: Dict[int, float],
        threshold: float,
        one_ch: int,
        down: Dict[int, float],
    ) -> None:
        """Adds exact integer indicator 1[x >= threshold] = relu(x - (t-1)) - relu(x - t)."""
        g1 = dict(x_terms)
        g1[one_ch] = g1.get(one_ch, 0.0) - (threshold - 1.0)
        g2 = dict(x_terms)
        g2[one_ch] = g2.get(one_ch, 0.0) - threshold
        self.add_unit(g1, {one_ch: 1.0}, dict(down))
        self.add_unit(g2, {one_ch: 1.0}, {k: -v for k, v in down.items()})

    def build(self) -> "CompiledReGLUExpert":
        h = len(self.g_rows)
        if h == 0:
            return CompiledReGLUExpert(self.d_model)
        W_gate = torch.zeros(h, self.d_model, dtype=torch.float32)
        W_up = torch.zeros(h, self.d_model, dtype=torch.float32)
        W_down = torch.zeros(self.d_model, h, dtype=torch.float32)
        for j in range(h):
            for ch, val in self.g_rows[j].items():
                W_gate[j, ch] = val
            for ch, val in self.u_rows[j].items():
                W_up[j, ch] = val
            for ch, val in self.d_cols[j].items():
                W_down[ch, j] = val
        return CompiledReGLUExpert(self.d_model, W_gate=W_gate, W_up=W_up, W_down=W_down)


class CompiledReGLUExpert(nn.Module):
    """
    Analytical gated FFN expert (ReGLU):
        h = relu(x @ W_gate.T) * (x @ W_up.T)
        out = h @ W_down.T
    Zero Python control flow, zero big-M constants.
    """

    def __init__(
        self,
        d_model: int,
        W_gate: Optional[torch.Tensor] = None,
        W_up: Optional[torch.Tensor] = None,
        W_down: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = d_model
        if W_gate is None or W_gate.shape[0] == 0:
            self.is_identity = True
            self.W_gate = nn.Parameter(torch.zeros(0, d_model), requires_grad=False)
            self.W_up = nn.Parameter(torch.zeros(0, d_model), requires_grad=False)
            self.W_down = nn.Parameter(torch.zeros(d_model, 0), requires_grad=False)
        else:
            self.is_identity = False
            self.W_gate = nn.Parameter(W_gate.to(torch.float32).clone(), requires_grad=False)
            self.W_up = nn.Parameter(W_up.to(torch.float32).clone(), requires_grad=False)
            self.W_down = nn.Parameter(W_down.to(torch.float32).clone(), requires_grad=False)
        self._q_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def forward(self, x: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
        if self.is_identity:
            return torch.zeros_like(x)
        if precision == "fp32":
            g = F.relu(x @ self.W_gate.T)
            u = x @ self.W_up.T
            return (g * u) @ self.W_down.T
        if precision not in self._q_cache:
            self._q_cache[precision] = (
                quantize_tensor(self.W_gate, precision),
                quantize_tensor(self.W_up, precision),
                quantize_tensor(self.W_down, precision),
            )
        Wg, Wu, Wd = self._q_cache[precision]
        xq = quantize_tensor(x, precision)
        g = F.relu(quantize_tensor(xq @ Wg.T, precision))
        u = quantize_tensor(xq @ Wu.T, precision)
        h = quantize_tensor(g * u, precision)
        return quantize_tensor(h @ Wd.T, precision)


def _build_vm_cycle_experts(L: _ConsoleLayout) -> List[CompiledReGLUExpert]:
    """Build the 6 frozen analytical ReGLU FFN layers for 1 universal VM cycle."""
    # Stage 0: PC -> oh_hi[0..15], pc_lo = PC - 8*hi, tag = CART_KEY_TAG
    b0 = _ReGLUBuilder(L.d_model)
    for k in range(PC_HI_BINS):
        b0.clear_channel(L.pc_key + k, L.one)
    b0.clear_channel(L.pc_key + PC_HI_BINS + PC_LO_BINS, L.one)
    b0.clear_channel(L.pc_lo, L.one)
    b0.add_unit(
        {L.one: 1.0},
        {L.one: 1.0},
        {L.pc_key + 0: 1.0, L.pc_key + PC_HI_BINS + PC_LO_BINS: CART_KEY_TAG},
    )
    b0.add_unit({L.one: 1.0}, {L.pc: 1.0}, {L.pc_lo: 1.0})
    for c in range(1, PC_HI_BINS):
        # step(PC, 8*c): subtracts 1 from oh_hi[c-1], adds 1 to oh_hi[c], subtracts 8 from pc_lo
        b0.add_relu_step(
            {L.pc: 1.0},
            float(PC_LO_BINS * c),
            L.one,
            {L.pc_key + (c - 1): -1.0, L.pc_key + c: 1.0, L.pc_lo: -float(PC_LO_BINS)},
        )
    e0 = b0.build()

    # Stage 1: pc_lo -> oh_lo[0..7]
    b1 = _ReGLUBuilder(L.d_model)
    for k in range(PC_LO_BINS):
        b1.clear_channel(L.pc_key + PC_HI_BINS + k, L.one)
    b1.add_unit({L.one: 1.0}, {L.one: 1.0}, {L.pc_key + PC_HI_BINS: 1.0})
    for c in range(1, PC_LO_BINS):
        b1.add_relu_step(
            {L.pc_lo: 1.0},
            float(c),
            L.one,
            {L.pc_key + PC_HI_BINS + (c - 1): -1.0, L.pc_key + PC_HI_BINS + c: 1.0},
        )
    e1 = b1.build()

    # Stage 2 (runs AFTER Global NoPE Program Fetch): Register Read val1, val2
    b2 = _ReGLUBuilder(L.d_model)
    b2.clear_channel(L.val1, L.one)
    b2.clear_channel(L.val2, L.one)
    for i in range(NUM_REGS):
        b2.add_unit({L.fetch_src1(i): 1.0}, {L.regs + i: 1.0}, {L.val1: 1.0})
        b2.add_unit({L.fetch_src2(i): 1.0}, {L.regs + i: 1.0}, {L.val2: 1.0})
    e2 = b2.build()

    # Stage 3: Parallel ALU + DIV2_PARITY + 6 Integer Comparators + DMA Address Key Encode
    b3 = _ReGLUBuilder(L.d_model)
    for ch in (
        L.alu_movi, L.alu_mov, L.alu_add, L.alu_sub, L.alu_mul,
        L.alu_addi, L.alu_subi, L.alu_div2, L.alu_parity,
        L.cmp_eq, L.cmp_lt, L.cmp_le, L.cmp_gt, L.cmp_ne, L.cmp_ge,
    ):
        b3.clear_channel(ch, L.one)
    for k in range(D_DMA_KEY):
        b3.clear_channel(L.dma_key + k, L.one)

    # Linear ALU terms
    b3.add_unit(
        {L.one: 1.0},
        {L.val1: 1.0},
        {L.alu_mov: 1.0, L.alu_add: 1.0, L.alu_sub: 1.0, L.alu_addi: 1.0, L.alu_subi: 1.0, L.alu_parity: 1.0},
    )
    b3.add_unit({L.one: 1.0}, {L.val2: 1.0}, {L.alu_add: 1.0, L.alu_sub: -1.0})
    b3.add_unit(
        {L.one: 1.0},
        {L.fetch_imm: 1.0},
        {L.alu_movi: 1.0, L.alu_addi: 1.0, L.alu_subi: -1.0},
    )
    # Exact signed MUL: relu(v1)*v2 - relu(-v1)*v2 == v1 * v2
    b3.add_unit({L.val1: 1.0}, {L.val2: 1.0}, {L.alu_mul: 1.0})
    b3.add_unit({L.val1: -1.0}, {L.val2: 1.0}, {L.alu_mul: -1.0})

    # DIV2_PARITY staircase for integers in [0, DIV2_MAX+1]
    for c in range(1, DIV2_MAX // 2 + 1):
        b3.add_relu_step(
            {L.val1: 1.0},
            float(2 * c),
            L.one,
            {L.alu_div2: 1.0, L.alu_parity: -2.0},
        )

    # Exact integer comparators from is_gt = 1[v1 - v2 >= 1] and is_lt = 1[v2 - v1 >= 1]
    b3.add_unit({L.one: 1.0}, {L.one: 1.0}, {L.cmp_eq: 1.0, L.cmp_le: 1.0, L.cmp_ge: 1.0})
    b3.add_relu_step(
        {L.val1: 1.0, L.val2: -1.0},
        1.0,
        L.one,
        {L.cmp_gt: 1.0, L.cmp_ne: 1.0, L.cmp_eq: -1.0, L.cmp_le: -1.0},
    )
    b3.add_relu_step(
        {L.val2: 1.0, L.val1: -1.0},
        1.0,
        L.one,
        {L.cmp_lt: 1.0, L.cmp_ne: 1.0, L.cmp_eq: -1.0, L.cmp_ge: -1.0},
    )

    # Orthogonal DMA key encode: val1 in [0..63] -> [oh_dma(64), DMA_KEY_TAG]
    b3.add_unit(
        {L.one: 1.0},
        {L.one: 1.0},
        {L.dma_key + 0: 1.0, L.dma_key + MAX_DMA_ENTRIES: DMA_KEY_TAG},
    )
    for c in range(1, MAX_DMA_ENTRIES):
        b3.add_relu_step(
            {L.val1: 1.0},
            float(c),
            L.one,
            {L.dma_key + (c - 1): -1.0, L.dma_key + c: 1.0},
        )
    e3 = b3.build()

    # Stage 4 (runs AFTER Global NoPE DMA Fetch): Opcode-Masked Multiplexing (res1, res2, branch_taken)
    b4 = _ReGLUBuilder(L.d_model)
    b4.clear_channel(L.res1, L.one)
    b4.clear_channel(L.res2, L.one)
    b4.clear_channel(L.branch_taken, L.one)
    res1_map = (
        ("MOVI", L.alu_movi),
        ("MOV", L.alu_mov),
        ("ADD", L.alu_add),
        ("SUB", L.alu_sub),
        ("MUL", L.alu_mul),
        ("ADDI", L.alu_addi),
        ("SUBI", L.alu_subi),
        ("DIV2_PARITY", L.alu_div2),
        ("CMP_EQ", L.cmp_eq),
        ("CMP_LT", L.cmp_lt),
        ("CMP_LE", L.cmp_le),
        ("CMP_GT", L.cmp_gt),
        ("CMP_NE", L.cmp_ne),
        ("CMP_GE", L.cmp_ge),
        ("DMA_LOAD", L.dma_val),
    )
    for op, src_ch in res1_map:
        b4.add_unit({L.fetch_op(op): 1.0}, {src_ch: 1.0}, {L.res1: 1.0})
    b4.add_unit({L.fetch_op("DIV2_PARITY"): 1.0}, {L.alu_parity: 1.0}, {L.res2: 1.0})
    branch_map = (
        ("JMP", L.one),
        ("BEQ", L.cmp_eq),
        ("BNE", L.cmp_ne),
        ("BLT", L.cmp_lt),
        ("BLE", L.cmp_le),
        ("BGT", L.cmp_gt),
        ("BGE", L.cmp_ge),
    )
    for op, cond_ch in branch_map:
        b4.add_unit({L.fetch_op(op): 1.0}, {cond_ch: 1.0}, {L.branch_taken: 1.0})
    e4 = b4.build()

    # Stage 5: Halt/Trap-Gated Writeback (r[0..15], PC, running, trapped)
    b5 = _ReGLUBuilder(L.d_model)
    for i in range(NUM_REGS):
        b5.add_unit(
            {L.running: 1.0, L.fetch_dst(i): 1.0, L.one: -1.0},
            {L.res1: 1.0, L.regs + i: -1.0},
            {L.regs + i: 1.0},
        )
        b5.add_unit(
            {L.running: 1.0, L.fetch_dst2(i): 1.0, L.one: -1.0},
            {L.res2: 1.0, L.regs + i: -1.0},
            {L.regs + i: 1.0},
        )
    # PC branch target update: relu(running + branch_taken - 1) * (target - PC)
    b5.add_unit(
        {L.running: 1.0, L.branch_taken: 1.0, L.one: -1.0},
        {L.fetch_target: 1.0, L.pc: -1.0},
        {L.pc: 1.0},
    )
    # PC sequential step: relu(running - branch_taken - halt) * (+1)
    # Note: SYSCALL has branch_taken=0, halt=0 -> advances PC <- PC + 1 automatically!
    b5.add_unit(
        {L.running: 1.0, L.branch_taken: -1.0, L.fetch_halt: -1.0},
        {L.one: 1.0},
        {L.pc: 1.0},
    )
    # Halt latch: relu(running + halt - 1) * (-1) -> running becomes 0 and stays 0
    b5.add_unit(
        {L.running: 1.0, L.fetch_halt: 1.0, L.one: -1.0},
        {L.one: -1.0},
        {L.running: 1.0},
    )
    # Syscall trap latch: relu(running + fetch_op("SYSCALL") - 1) -> running -= 1, trapped += 1
    # Fixed point when running == 0 (never double-traps on subsequent cycles!)
    b5.add_unit(
        {L.running: 1.0, L.fetch_op("SYSCALL"): 1.0, L.one: -1.0},
        {L.one: 1.0},
        {L.running: -1.0, L.trapped: 1.0},
    )
    e5 = b5.build()

    return [e0, e1, e2, e3, e4, e5]


class ConsoleGlobalNoPEAttention(nn.Module):
    """
    Global NoPE Attention with strictly orthogonal `.ikv` Program Fetch and DMA Fetch heads:
      - Language heads operate strictly on [0 : d_lang) (causal NoPE).
      - Program Fetch head (active on Middle stages 2 & 8) queries mounted `.ikv` (K, V)
        using q = x[..., pc_key : pc_key + D_KEY] with ZERO positional encoding
        and ZERO sequence key overlap -> 100% invariant to 0..512+ prefix tokens.
      - DMA Fetch head (active on Middle stages 4 & 10) queries mounted read-only `DMAPage`
        using q = x[..., dma_key : dma_key + D_DMA_KEY] in a strictly orthogonal subspace
        with ZERO positional encoding and ZERO language token exposure.
    """

    def __init__(
        self,
        layout: _ConsoleLayout,
        enable_fetch: bool = False,
        enable_dma_fetch: bool = False,
        n_lang_heads: int = 2,
        fetch_scale: float = 30.0,
        seed: int = 0,
    ):
        super().__init__()
        self.layout = layout
        self.d_model = layout.d_model
        self.d_lang = layout.d_lang
        self.enable_fetch = enable_fetch
        self.enable_dma_fetch = enable_dma_fetch
        self.n_lang_heads = n_lang_heads
        self.fetch_scale = float(fetch_scale)

        gen = torch.Generator().manual_seed(5000 + seed)
        scale = 0.05 / math.sqrt(max(1, self.d_lang))
        self.W_q_lang = nn.Parameter(torch.randn(self.d_lang, self.d_lang, generator=gen) * scale, requires_grad=False)
        self.W_k_lang = nn.Parameter(torch.randn(self.d_lang, self.d_lang, generator=gen) * scale, requires_grad=False)
        self.W_v_lang = nn.Parameter(torch.randn(self.d_lang, self.d_lang, generator=gen) * scale, requires_grad=False)
        self.W_o_lang = nn.Parameter(torch.randn(self.d_lang, self.d_lang, generator=gen) * scale, requires_grad=False)

        W_q_fetch = torch.zeros(D_KEY, self.d_model, dtype=torch.float32)
        if enable_fetch:
            for j in range(D_KEY):
                W_q_fetch[j, layout.pc_key + j] = 1.0
        self.W_q_fetch = nn.Parameter(W_q_fetch, requires_grad=False)
        # Orthogonal sequence key projection (identically 0 for all language prefix tokens)
        self.W_k_fetch = nn.Parameter(torch.zeros(D_KEY, self.d_model, dtype=torch.float32), requires_grad=False)

        W_q_dma = torch.zeros(D_DMA_KEY, self.d_model, dtype=torch.float32)
        if enable_dma_fetch:
            for j in range(D_DMA_KEY):
                W_q_dma[j, layout.dma_key + j] = 1.0
        self.W_q_dma = nn.Parameter(W_q_dma, requires_grad=False)
        # Orthogonal sequence key projection for DMA head (identically 0 for all language prefix tokens)
        self.W_k_dma = nn.Parameter(torch.zeros(D_DMA_KEY, self.d_model, dtype=torch.float32), requires_grad=False)

        self._lang_q_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def forward(
        self,
        x: torch.Tensor,
        cartridge: Optional[ExecutableIKVCartridge] = None,
        dma_page: Optional[DMAPage] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        out = x.clone()

        # 1. Language-subspace causal Global NoPE attention (strictly on [0:d_lang))
        if self.d_lang > 0:
            if precision not in self._lang_q_cache:
                self._lang_q_cache[precision] = (
                    quantize_tensor(self.W_q_lang, precision),
                    quantize_tensor(self.W_k_lang, precision),
                    quantize_tensor(self.W_v_lang, precision),
                    quantize_tensor(self.W_o_lang, precision),
                )
            Wql, Wkl, Wvl, Wol = self._lang_q_cache[precision]
            x_lang = x[:, :, : self.d_lang]
            Q = x_lang @ Wql.T
            K = x_lang @ Wkl.T
            V = x_lang @ Wvl.T
            hd = self.d_lang // self.n_lang_heads
            Qh = Q.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            Kh = K.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            Vh = V.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(hd)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, Vh).transpose(1, 2).contiguous().view(B, T, self.d_lang)
            out[:, :, : self.d_lang] = x_lang + ctx @ Wol.T

        # 2. Global NoPE Instruction Fetch from mounted `.ikv` cartridge
        if self.enable_fetch and cartridge is not None:
            c_prec = compiled_precision if compiled_precision is not None else precision
            Q_f = quantize_tensor(x, c_prec) @ quantize_tensor(self.W_q_fetch, c_prec).T  # (B, T, D_KEY)
            K_cart = quantize_tensor(cartridge.K.to(device=x.device, dtype=torch.float32), c_prec)  # (N, D_KEY)
            V_cart = quantize_tensor(cartridge.V.to(device=x.device, dtype=torch.float32), c_prec)  # (N, D_VAL)
            N_cart = K_cart.shape[0]

            K_seq = quantize_tensor(x, c_prec) @ quantize_tensor(self.W_k_fetch, c_prec).T  # (B, T, D_KEY) == 0
            V_seq = torch.zeros(B, T, D_VAL, dtype=torch.float32, device=x.device)

            K_all = torch.cat([K_cart.unsqueeze(0).expand(B, -1, -1), K_seq], dim=1)  # (B, N+T, D_KEY)
            V_all = torch.cat([V_cart.unsqueeze(0).expand(B, -1, -1), V_seq], dim=1)  # (B, N+T, D_VAL)

            logits = torch.bmm(Q_f, K_all.transpose(1, 2)) * self.fetch_scale  # (B, T, N+T)
            seq_causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            mask = torch.zeros(T, N_cart + T, device=x.device, dtype=torch.bool)
            mask[:, N_cart:] = seq_causal
            logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))

            attn_f = F.softmax(logits, dim=-1)
            fetched = quantize_tensor(torch.bmm(attn_f, V_all), c_prec)  # (B, T, D_VAL)

            gate = x[:, :, self.layout.comp_mode : self.layout.comp_mode + 1]
            f0, f1 = self.layout.fetch, self.layout.fetch + D_VAL
            out[:, :, f0:f1] = out[:, :, f0:f1] + gate * (fetched - out[:, :, f0:f1])

        # 3. Global NoPE Read-Only DMA Fetch from mounted `DMAPage` (orthogonal subspace)
        if self.enable_dma_fetch:
            gate = x[:, :, self.layout.comp_mode : self.layout.comp_mode + 1]
            d_ch = self.layout.dma_val
            if dma_page is not None and dma_page.num_entries > 0:
                c_prec = compiled_precision if compiled_precision is not None else precision
                Q_d = quantize_tensor(x, c_prec) @ quantize_tensor(self.W_q_dma, c_prec).T  # (B, T, D_DMA_KEY)
                K_dma = quantize_tensor(dma_page.K.to(device=x.device, dtype=torch.float32), c_prec)  # (M, D_DMA_KEY)
                V_dma = quantize_tensor(dma_page.V.to(device=x.device, dtype=torch.float32), c_prec)  # (M, 1)
                M_dma = K_dma.shape[0]

                K_seq = quantize_tensor(x, c_prec) @ quantize_tensor(self.W_k_dma, c_prec).T  # (B, T, D_DMA_KEY) == 0
                V_seq = torch.zeros(B, T, 1, dtype=torch.float32, device=x.device)

                K_all = torch.cat([K_dma.unsqueeze(0).expand(B, -1, -1), K_seq], dim=1)  # (B, M+T, D_DMA_KEY)
                V_all = torch.cat([V_dma.unsqueeze(0).expand(B, -1, -1), V_seq], dim=1)  # (B, M+T, 1)

                logits = torch.bmm(Q_d, K_all.transpose(1, 2)) * self.fetch_scale  # (B, T, M+T)
                seq_causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
                mask = torch.zeros(T, M_dma + T, device=x.device, dtype=torch.bool)
                mask[:, M_dma:] = seq_causal
                logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))

                attn_d = F.softmax(logits, dim=-1)
                dma_fetched = quantize_tensor(torch.bmm(attn_d, V_all), c_prec)  # (B, T, 1)
                out[:, :, d_ch : d_ch + 1] = out[:, :, d_ch : d_ch + 1] + gate * (
                    dma_fetched - out[:, :, d_ch : d_ch + 1]
                )
            else:
                out[:, :, d_ch : d_ch + 1] = out[:, :, d_ch : d_ch + 1] * (1.0 - gate)

        return out


class ConsoleMoELayer(nn.Module):
    """
    Inkling 2 Mini Sparse Top-k MoE layer:
      - Experts [0 .. n_lang_experts-1] (default 128): frozen pretrained language experts
        operating strictly on [0 : d_lang) (stored batched for fast execution).
      - Expert [128] (`VM_EXPERT_SLOT`): frozen universal VM expert (`CompiledReGLUExpert`)
        operating strictly on [d_lang : d_model).
      - On language tokens (comp_mode == 0): slot 128 router logit = -100 -> NEVER selected
        by top-k -> exact `max_diff == 0.0` vs language-only model!
      - On VM tokens (comp_mode == 1): slot 128 router logit = +100 -> softmax weight 1.000000!
    """

    def __init__(
        self,
        layout: _ConsoleLayout,
        vm_expert: CompiledReGLUExpert,
        n_lang_experts: int = VM_EXPERT_SLOT,
        top_k: int = 8,
        lang_hidden: int = 16,
        seed: int = 0,
        mount_vm: bool = True,
    ):
        super().__init__()
        self.layout = layout
        self.d_model = layout.d_model
        self.d_lang = layout.d_lang
        self.n_lang_experts = n_lang_experts
        self.top_k = min(top_k, n_lang_experts + (1 if mount_vm else 0))
        self.mount_vm = mount_vm

        gen = torch.Generator().manual_seed(7000 + seed)
        scale = 0.08 / math.sqrt(max(1, self.d_lang))
        # Batched language expert weights on orthogonal [0 : d_lang) subspace
        self.W1_lang = nn.Parameter(
            torch.randn(n_lang_experts, lang_hidden, self.d_lang, generator=gen) * scale,
            requires_grad=False,
        )
        self.W2_lang = nn.Parameter(
            torch.randn(n_lang_experts, self.d_lang, lang_hidden, generator=gen) * scale,
            requires_grad=False,
        )
        self.vm_expert = vm_expert

        n_total = n_lang_experts + (1 if mount_vm else 0)
        W_router = torch.zeros(n_total, self.d_model, dtype=torch.float32)
        b_router = torch.zeros(n_total, dtype=torch.float32)
        if self.d_lang > 0:
            W_router[:n_lang_experts, : self.d_lang] = (
                torch.randn(n_lang_experts, self.d_lang, generator=gen) * 0.2
            )
        if mount_vm:
            W_router[n_lang_experts, layout.comp_mode] = 200.0
            b_router[n_lang_experts] = -100.0
        self.W_router = nn.Parameter(W_router, requires_grad=False)
        self.b_router = nn.Parameter(b_router, requires_grad=False)
        self._lang_q_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(
        self,
        x: torch.Tensor,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> torch.Tensor:
        c_prec = compiled_precision if compiled_precision is not None else precision
        B, T, D = x.shape
        logits = x @ self.W_router.T + self.b_router  # (B, T, E)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        topk_w = F.softmax(topk_vals, dim=-1)  # (B, T, k)

        out = torch.zeros_like(x)

        # 1. Batched dispatch for selected language experts (strictly on [0 : d_lang))
        if self.d_lang > 0:
            lang_mask = topk_idx < self.n_lang_experts  # (B, T, k)
            if lang_mask.any():
                safe_idx = topk_idx.clamp(max=self.n_lang_experts - 1)
                w_lang = topk_w * lang_mask.to(topk_w.dtype)  # (B, T, k)
                if precision not in self._lang_q_cache:
                    self._lang_q_cache[precision] = (
                        quantize_tensor(self.W1_lang, precision),
                        quantize_tensor(self.W2_lang, precision),
                    )
                W1_q, W2_q = self._lang_q_cache[precision]
                x_lang = quantize_tensor(x[:, :, : self.d_lang], precision)  # (B, T, d_lang)
                # Gather only active top-k experts per token
                W1_sel = W1_q[safe_idx]  # (B, T, k, H, d_lang)
                W2_sel = W2_q[safe_idx]  # (B, T, k, d_lang, H)
                h = F.silu(torch.einsum("btkhd,btd->btkh", W1_sel, x_lang))
                e_out = torch.einsum("btkdh,btkh->btkd", W2_sel, h)
                out[:, :, : self.d_lang] = torch.einsum("btk,btkd->btd", w_lang, e_out)

        # 2. Frozen universal VM expert at slot `n_lang_experts` (128)
        if self.mount_vm:
            vm_slot = self.n_lang_experts
            vm_mask = topk_idx == vm_slot
            if vm_mask.any():
                w_vm = (topk_w * vm_mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)
                vm_out = self.vm_expert(x, precision=c_prec)
                out = out + w_vm * vm_out

        return out


@dataclass
class SyscallAuditEntry:
    """Structured audit record for a single in-transformer `SYSCALL` trap."""
    trap_token: int
    sysret_token: int
    pc: int
    nr: int
    required_cap: Optional[str]
    args: Tuple[int, int, int]
    allowed: bool
    ret: int
    dma_len: int


@dataclass
class SyscallRunResult:
    """Result of executing a `.ikv` cartridge under `SyscallMicrokernel`."""
    value: float
    halted: bool
    traps: int
    audit_log: List[SyscallAuditEntry]
    dma_page: Optional[DMAPage]
    decoded_int: Optional[int] = None
    decoded_tokens: Optional[List[int]] = None
    final_state: Optional[torch.Tensor] = None


class SyscallMicrokernel:
    """
    Host-side capability-enforcing microkernel ("seccomp for LLMs") for
    `InklingCartridgeConsole` in-transformer `SYSCALL` traps.

    - Reads `(r7, r0, r1, r2, PC)` directly from the VM residual slice (zero text/JSON parsing).
    - Verifies `SYSCALL_CAP_MAP[nr]` against the cartridge's signed `capabilities` bitmask.
    - Denied calls return `-1` (`EPERM`) and leave all host state untouched.
    - Allowed calls execute host handlers (`SYS_DMA_FETCH=1`, `SYS_KV_READ=2`,
      `SYS_COMMIT=3`, `SYS_TIME=4`) and optionally mount a read-only `DMAPage`.
    """

    def __init__(
        self,
        dma_store: Optional[Dict[int, Sequence[int]]] = None,
        kv_store: Optional[Dict[int, int]] = None,
        time_fn: Optional[Callable[[], int]] = None,
        commit_fn: Optional[Callable[[int, int, int], int]] = None,
        initial_time: int = 1700000000,
    ) -> None:
        self.dma_store: Dict[int, List[int]] = {
            int(k): [int(x) for x in v] for k, v in (dma_store or {}).items()
        }
        self.kv_store: Dict[int, int] = {int(k): int(v) for k, v in (kv_store or {}).items()}
        self._time_fn = time_fn
        self._commit_fn = commit_fn
        self._clock = int(initial_time)
        self.commit_log: List[Dict[str, int]] = []
        self.audit_log: List[SyscallAuditEntry] = []
        self.current_dma_page: Optional[DMAPage] = None

    def handle_trap(
        self,
        cartridge: ExecutableIKVCartridge,
        nr: int,
        args: Tuple[int, int, int],
        pc: int,
        trap_token: int = SYSCALL_TRAP_TOKEN_ID,
        dma_dtype: str = "fp32",
    ) -> Tuple[int, Optional[DMAPage], SyscallAuditEntry]:
        """Verify capability bitmask, dispatch host handler, and record structured audit entry."""
        a0, a1, a2 = int(args[0]), int(args[1]), int(args[2])
        req_cap = SYSCALL_CAP_MAP.get(int(nr))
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

        # Authorized host dispatch
        if nr == SYS_DMA_FETCH:
            if a0 not in self.dma_store:
                ret = -2  # -ENOENT
            else:
                payload = self.dma_store[a0]
                self.current_dma_page = DMAPage.from_values(
                    payload,
                    dtype=dma_dtype,
                    metadata={"resource_id": a0, "a1": a1, "a2": a2},
                )
                ret = len(payload)
        elif nr == SYS_KV_READ:
            if a0 not in self.kv_store:
                ret = -2  # -ENOENT
            else:
                ret = int(self.kv_store[a0])
        elif nr == SYS_COMMIT:
            if self._commit_fn is not None:
                ret = int(self._commit_fn(a0, a1, a2))
            else:
                ret = len(self.commit_log) + 1
            self.commit_log.append({"a0": a0, "a1": a1, "a2": a2, "receipt": ret})
        elif nr == SYS_TIME:
            if self._time_fn is not None:
                ret = int(self._time_fn())
            else:
                ret = self._clock
                self._clock += 1
        else:
            ret = EPERM

        cur_len = self.current_dma_page.num_entries if self.current_dma_page is not None else 0
        entry = SyscallAuditEntry(
            trap_token=int(trap_token),
            sysret_token=SYSRET_TOKEN_ID,
            pc=int(pc),
            nr=int(nr),
            required_cap=req_cap,
            args=(a0, a1, a2),
            allowed=True,
            ret=int(ret),
            dma_len=cur_len,
        )
        self.audit_log.append(entry)
        return int(ret), self.current_dma_page, entry


class ConsoleTransformerBlock(nn.Module):
    """Single Inkling 2 Mini layer: Global NoPE Attention + Sparse Top-k MoE."""

    def __init__(self, attn: ConsoleGlobalNoPEAttention, moe: ConsoleMoELayer):
        super().__init__()
        self.attn = attn
        self.moe = moe

    def forward(
        self,
        x: torch.Tensor,
        cartridge: Optional[ExecutableIKVCartridge] = None,
        dma_page: Optional[DMAPage] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> torch.Tensor:
        x = self.attn(
            x,
            cartridge=cartridge,
            dma_page=dma_page,
            precision=precision,
            compiled_precision=compiled_precision,
        )
        x = x + self.moe(x, precision=precision, compiled_precision=compiled_precision)
        return x


class InklingCartridgeConsole(nn.Module):
    """
    Mode B: ONE frozen Inkling 2 Mini Console (`TML-d24-varloop-research`)
    that executes arbitrary verified C programs mounted as hot-swappable `.ikv`
    bytecode cartridges without modifying a single model weight.

    Layout (24 stored layers -> 12 + 12*R effective layers):
      - Prelude (6L)   : runs once -> produces `h_prelude`
      - Middle (12L×R) : 1x shared weights with `KimiAttnResMerge` + 2 complete
                         6-layer universal VM cycles per Middle pass (2 insts/pass!)
                         with orthogonal Global NoPE Program Fetch (stages 2, 8)
                         and Read-Only DMA Fetch (stages 4, 10)
      - Final (6L)     : runs once -> final readout + optional `PostNormLogitWriter`
    """

    def __init__(
        self,
        d_lang: int = 32,
        n_lang_experts: int = VM_EXPERT_SLOT,
        top_k: int = 8,
        lang_hidden: int = 16,
        mount_vm: bool = True,
        seed: int = 0,
        logit_writer: Optional[PostNormLogitWriter] = None,
    ):
        super().__init__()
        self.layout = _ConsoleLayout(d_lang=d_lang)
        self.d_model = self.layout.d_model
        self.d_lang = d_lang
        self.n_lang_experts = n_lang_experts
        self.vm_slot = n_lang_experts
        self.mount_vm = mount_vm
        self.cartridge: Optional[ExecutableIKVCartridge] = None
        self.dma_page: Optional[DMAPage] = None
        self.logit_writer = logit_writer

        # Prelude: 6 layers (language layers active; VM expert is identity)
        prelude_blocks = []
        for idx in range(PRELUDE_LAYERS):
            attn = ConsoleGlobalNoPEAttention(
                self.layout, enable_fetch=False, enable_dma_fetch=False, seed=seed + idx
            )
            moe = ConsoleMoELayer(
                self.layout,
                CompiledReGLUExpert(self.d_model),
                n_lang_experts=n_lang_experts,
                top_k=top_k,
                lang_hidden=lang_hidden,
                seed=seed + idx,
                mount_vm=mount_vm,
            )
            prelude_blocks.append(ConsoleTransformerBlock(attn, moe))
        self.prelude = nn.ModuleList(prelude_blocks)

        # Middle Core: 12 stored layers = 2 identical 6-layer universal VM instruction cycles
        # (layers 0..5 = instruction slot A, layers 6..11 = instruction slot B)
        middle_blocks = []
        for slot in range(2):
            cycle_experts = _build_vm_cycle_experts(self.layout)
            for stage, vm_exp in enumerate(cycle_experts):
                l_idx = PRELUDE_LAYERS + slot * 6 + stage
                attn = ConsoleGlobalNoPEAttention(
                    self.layout,
                    enable_fetch=(stage == 2),
                    enable_dma_fetch=(stage == 4),
                    seed=seed + l_idx,
                )
                moe = ConsoleMoELayer(
                    self.layout,
                    vm_exp,
                    n_lang_experts=n_lang_experts,
                    top_k=top_k,
                    lang_hidden=lang_hidden,
                    seed=seed + l_idx,
                    mount_vm=mount_vm,
                )
                middle_blocks.append(ConsoleTransformerBlock(attn, moe))
        assert len(middle_blocks) == MIDDLE_LAYERS
        self.middle = nn.ModuleList(middle_blocks)

        # Final: 6 layers (language layers active; VM expert is identity)
        final_blocks = []
        for idx in range(FINAL_LAYERS):
            l_idx = PRELUDE_LAYERS + MIDDLE_LAYERS + idx
            attn = ConsoleGlobalNoPEAttention(
                self.layout, enable_fetch=False, enable_dma_fetch=False, seed=seed + l_idx
            )
            moe = ConsoleMoELayer(
                self.layout,
                CompiledReGLUExpert(self.d_model),
                n_lang_experts=n_lang_experts,
                top_k=top_k,
                lang_hidden=lang_hidden,
                seed=seed + l_idx,
                mount_vm=mount_vm,
            )
            final_blocks.append(ConsoleTransformerBlock(attn, moe))
        self.final = nn.ModuleList(final_blocks)

        # Kimi Attention Residuals merge at Middle Core entry
        self.attnres = KimiAttnResMerge(
            d_model=self.d_model,
            d_lang=self.d_lang,
            prelude_tag_ch=self.layout.prelude_tag,
            has_msg_ch=self.layout.has_msg,
            immutable_chs=self.layout.immutable_chs,
            carried_chs=self.layout.carried_chs,
            comp_mode_ch=self.layout.comp_mode,
        )

    def mount(self, cartridge: Optional[ExecutableIKVCartridge]) -> None:
        """Hot-swap the mounted `.ikv` cartridge (ZERO model weights touched)."""
        self.cartridge = cartridge

    def mount_dma(self, dma_page: Optional[DMAPage]) -> None:
        """Hot-swap the mounted read-only NoPE `DMAPage` (ZERO model weights touched)."""
        self.dma_page = dma_page

    def weights_sha256(self) -> str:
        """Deterministic SHA-256 over all parameters & buffers in `state_dict()`."""
        h = hashlib.sha256()
        for name, tensor in sorted(self.state_dict().items()):
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
            h.update(_tensor_raw_bytes(tensor))
        return h.hexdigest()

    def make_input_token(
        self,
        args: Sequence[Union[int, float]],
        dummy_prefix_len: int = 0,
        dummy_seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Build (1, dummy_prefix_len + 1, d_model) with optional random language prefix."""
        if len(args) > NUM_REGS:
            raise ValueError(f"Too many arguments ({len(args)} > {NUM_REGS})")
        T = dummy_prefix_len + 1
        x = torch.zeros(1, T, self.d_model, dtype=torch.float32, device=device)
        if dummy_prefix_len > 0 and self.d_lang > 0:
            gen = torch.Generator().manual_seed(dummy_seed)
            x[0, :dummy_prefix_len, : self.d_lang] = torch.randn(dummy_prefix_len, self.d_lang, generator=gen)
        x[0, :, self.layout.prelude_tag] = 1.0
        # Configure VM compute token at position -1
        x[0, -1, self.layout.comp_mode] = 1.0
        x[0, -1, self.layout.one] = 1.0
        x[0, -1, self.layout.pc] = 0.0
        x[0, -1, self.layout.running] = 1.0
        x[0, -1, self.layout.trapped] = 0.0
        for i, val in enumerate(args):
            x[0, -1, self.layout.regs + i] = float(val)
        return x

    def make_sysret_token(
        self,
        prev_state: torch.Tensor,
        ret_val: Union[int, float],
        initial_prefix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Build `<|SYSRET|>` (200064) resume tensor from a trapped VM residual state:
          - Preserves initial language prefix tokens (if any).
          - Preserves r[1..15] and PC (already incremented to PC_syscall + 1).
          - Writes kernel return value `ret_val` into r[0].
          - Clears `trapped = 0.0` and restores `running = 1.0`.
        """
        L = self.layout
        T = prev_state.shape[1]
        x = torch.zeros(1, T, self.d_model, dtype=torch.float32, device=prev_state.device)
        if initial_prefix is not None and T > 1:
            x[:, :-1, :] = initial_prefix
        x[0, :, L.prelude_tag] = 1.0
        x[0, -1, L.comp_mode] = 1.0
        x[0, -1, L.one] = 1.0
        x[0, -1, L.regs : L.regs + NUM_REGS] = prev_state[0, -1, L.regs : L.regs + NUM_REGS]
        x[0, -1, L.regs + 0] = float(ret_val)
        x[0, -1, L.pc] = float(round(float(prev_state[0, -1, L.pc].item())))
        x[0, -1, L.running] = 1.0
        x[0, -1, L.trapped] = 0.0
        return x

    def forward(
        self,
        x: torch.Tensor,
        R: int = 32,
        cartridge: Optional[ExecutableIKVCartridge] = None,
        dma_page: Optional[DMAPage] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
        stop_on_halt: bool = False,
    ) -> torch.Tensor:
        """
        Execute Prelude(6L) -> Middle(12L x R with Kimi AttnRes) -> Final(6L).
        When `stop_on_halt=True`, exits the Middle loop early once all VM tokens
        have latched `running == 0` (halted or syscall-trapped — both are exact
        mathematical fixed points if extra passes continue).
        """
        assert R >= 1, "R must be >= 1"
        active_cart = cartridge if cartridge is not None else self.cartridge
        active_dma = dma_page if dma_page is not None else self.dma_page

        h = x
        for blk in self.prelude:
            h = blk(
                h,
                cartridge=active_cart,
                dma_page=active_dma,
                precision=precision,
                compiled_precision=compiled_precision,
            )
        h_prelude = h

        h_message = torch.zeros_like(h_prelude)
        for _ in range(R):
            h_cur = self.attnres(h_prelude, h_message, precision=compiled_precision or precision)
            for blk in self.middle:
                h_cur = blk(
                    h_cur,
                    cartridge=active_cart,
                    dma_page=active_dma,
                    precision=precision,
                    compiled_precision=compiled_precision,
                )
            h_message = h_cur.clone()
            h_message[:, :, self.layout.has_msg] = 1.0
            h_message[:, :, self.layout.prelude_tag] = 0.0
            if stop_on_halt:
                vm_toks = h_message[:, :, self.layout.comp_mode] > 0.5
                if vm_toks.any() and float(h_message[:, :, self.layout.running][vm_toks].max().item()) < 0.5:
                    break

        h_out = h_message
        for blk in self.final:
            h_out = blk(
                h_out,
                cartridge=active_cart,
                dma_page=active_dma,
                precision=precision,
                compiled_precision=compiled_precision,
            )
        return h_out

    def run_cartridge(
        self,
        cartridge: Optional[ExecutableIKVCartridge],
        *args: Union[int, float],
        R: int = 80,
        dma_page: Optional[DMAPage] = None,
        dummy_prefix_len: int = 0,
        dummy_seed: int = 42,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
        stop_on_halt: bool = True,
    ) -> float:
        """Run a mounted or passed `.ikv` cartridge and return register r[0]."""
        with torch.no_grad():
            x = self.make_input_token(args, dummy_prefix_len=dummy_prefix_len, dummy_seed=dummy_seed)
            y = self.forward(
                x,
                R=R,
                cartridge=cartridge,
                dma_page=dma_page,
                precision=precision,
                compiled_precision=compiled_precision,
                stop_on_halt=stop_on_halt,
            )
            return float(y[0, -1, self.layout.regs].item())

    def run_cartridge_with_syscalls(
        self,
        cartridge: Optional[ExecutableIKVCartridge],
        microkernel: SyscallMicrokernel,
        *args: Union[int, float],
        R: int = 120,
        max_traps: int = 32,
        dummy_prefix_len: int = 0,
        dummy_seed: int = 42,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
        lm_head_weight: Optional[torch.Tensor] = None,
        logit_writer: Optional[PostNormLogitWriter] = None,
        h_post_norm: Optional[torch.Tensor] = None,
        gamma: Optional[float] = None,
        decode_digits: bool = False,
    ) -> SyscallRunResult:
        """
        Execute a `.ikv` cartridge on the frozen console under `SyscallMicrokernel`:
          - Loops frozen console until `lm_head` argmax emits `200059` (`<|SYSCALL_TRAP|>`)
            or the cartridge executes `HALT`.
          - On `200059`: reads `(r7, r0, r1, r2, PC)` directly from the VM residual slice,
            enforces `cartridge.capabilities`, updates `r0` & mounted `DMAPage`, and resumes
            at `PC` via `<|SYSRET|>` (`200064`).
        """
        active_cart = cartridge if cartridge is not None else self.cartridge
        if active_cart is None:
            raise ValueError("No cartridge mounted or passed to run_cartridge_with_syscalls")

        L = self.layout
        writer = logit_writer if logit_writer is not None else self.logit_writer
        c_prec = compiled_precision if compiled_precision is not None else precision
        dma_dtype = "bf16" if (c_prec == "bf16" or active_cart.storage_dtype == "bf16") else "fp32"

        run_audit: List[SyscallAuditEntry] = []
        traps = 0
        dma_page: Optional[DMAPage] = microkernel.current_dma_page

        with torch.no_grad():
            x = self.make_input_token(args, dummy_prefix_len=dummy_prefix_len, dummy_seed=dummy_seed)
            prefix_slice = x[:, :-1, :].clone() if dummy_prefix_len > 0 else None

            while True:
                y = self.forward(
                    x,
                    R=R,
                    cartridge=active_cart,
                    dma_page=dma_page,
                    precision=precision,
                    compiled_precision=compiled_precision,
                    stop_on_halt=True,
                )
                vm = y[0, -1]
                trapped_tensor = vm[L.trapped]
                is_trapped_flag = float(trapped_tensor.item()) > 0.5
                is_running_flag = float(vm[L.running].item()) > 0.5

                if lm_head_weight is not None and writer is not None and h_post_norm is not None:
                    emitted_tok = writer.emit_trap_token_via_lm_head(
                        h_post_norm,
                        lm_head_weight,
                        trapped_tensor,
                        precision=c_prec,
                        gamma=gamma,
                    )
                    is_trap = emitted_tok == SYSCALL_TRAP_TOKEN_ID
                    if is_trapped_flag and not is_trap:
                        raise RuntimeError(
                            f"VM set trapped=1 but lm_head argmax emitted {emitted_tok} "
                            f"instead of SYSCALL_TRAP_TOKEN_ID ({SYSCALL_TRAP_TOKEN_ID})"
                        )
                else:
                    emitted_tok = SYSCALL_TRAP_TOKEN_ID if is_trapped_flag else -1
                    is_trap = is_trapped_flag

                if is_trap:
                    if traps >= max_traps:
                        raise RuntimeError(
                            f"Cartridge {active_cart.program_name} exceeded max_traps={max_traps}"
                        )
                    nr = int(round(float(vm[L.regs + 7].item())))
                    a0 = int(round(float(vm[L.regs + 0].item())))
                    a1 = int(round(float(vm[L.regs + 1].item())))
                    a2 = int(round(float(vm[L.regs + 2].item())))
                    pc = int(round(float(vm[L.pc].item())))

                    ret_val, dma_page, entry = microkernel.handle_trap(
                        cartridge=active_cart,
                        nr=nr,
                        args=(a0, a1, a2),
                        pc=pc,
                        trap_token=emitted_tok,
                        dma_dtype=dma_dtype,
                    )
                    run_audit.append(entry)
                    traps += 1
                    x = self.make_sysret_token(y, ret_val, initial_prefix=prefix_slice)
                    continue

                if is_running_flag:
                    raise RuntimeError(
                        f"Cartridge {active_cart.program_name} did not halt or trap within R={R} passes "
                        f"(pc={int(round(float(vm[L.pc].item())))})"
                    )

                vm_val = float(vm[L.regs + 0].item())
                dec_int: Optional[int] = None
                dec_toks: Optional[List[int]] = None
                if decode_digits and lm_head_weight is not None and writer is not None and h_post_norm is not None:
                    dec_int, dec_toks = writer.decode_3digits_via_lm_head(
                        h_post_norm,
                        lm_head_weight,
                        torch.tensor(vm_val, dtype=torch.float32),
                        torch.tensor(1.0, dtype=torch.float32),
                        precision=c_prec,
                        gamma=gamma,
                    )

                return SyscallRunResult(
                    value=vm_val,
                    halted=True,
                    traps=traps,
                    audit_log=run_audit,
                    dma_page=dma_page,
                    decoded_int=dec_int,
                    decoded_tokens=dec_toks,
                    final_state=y,
                )

    def run_and_decode_digits(
        self,
        cartridge: Optional[ExecutableIKVCartridge],
        lm_head_weight: torch.Tensor,
        logit_writer: Optional[PostNormLogitWriter],
        h_post_norm: torch.Tensor,
        *args: Union[int, float],
        R: int = 80,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
        gamma: Optional[float] = None,
    ) -> Tuple[float, int, List[int]]:
        """
        End-to-end Mode B + BPE X-Ray ABI:
        Execute `.ikv` cartridge on Console -> feed r[0] into `PostNormLogitWriter`
        -> decode exact 3 decimal vocab tokens via frozen `lm_head` argmax.
        """
        writer = logit_writer if logit_writer is not None else self.logit_writer
        if writer is None:
            raise ValueError("No PostNormLogitWriter provided or attached to console")
        vm_val = self.run_cartridge(
            cartridge,
            *args,
            R=R,
            precision=precision,
            compiled_precision=compiled_precision,
        )
        dec_int, toks = writer.decode_3digits_via_lm_head(
            h_post_norm,
            lm_head_weight,
            torch.tensor(vm_val, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
            precision=compiled_precision or precision,
            gamma=gamma,
        )
        return vm_val, dec_int, toks


def run_cartridge_with_syscalls(
    console: InklingCartridgeConsole,
    cartridge: Optional[ExecutableIKVCartridge],
    microkernel: SyscallMicrokernel,
    *args: Union[int, float],
    **kwargs: Any,
) -> SyscallRunResult:
    """Module-level wrapper for `console.run_cartridge_with_syscalls(...)`."""
    return console.run_cartridge_with_syscalls(cartridge, microkernel, *args, **kwargs)


# =============================================================================
# Compiler: Verified C / LLVM IR -> Executable `.ikv` Bytecode Cartridge
# =============================================================================

_ICMP_TO_OP: Dict[str, str] = {
    "eq": "CMP_EQ",
    "ne": "CMP_NE",
    "slt": "CMP_LT",
    "ult": "CMP_LT",
    "sle": "CMP_LE",
    "ule": "CMP_LE",
    "sgt": "CMP_GT",
    "ugt": "CMP_GT",
    "sge": "CMP_GE",
    "uge": "CMP_GE",
}

_ICMP_TO_BR: Dict[str, str] = {
    "eq": "BEQ",
    "ne": "BNE",
    "slt": "BLT",
    "ult": "BLT",
    "sle": "BLE",
    "ule": "BLE",
    "sgt": "BGT",
    "ugt": "BGT",
    "sge": "BGE",
    "uge": "BGE",
}

_SCRATCH_A = NUM_REGS - 2  # r14
_SCRATCH_B = NUM_REGS - 1  # r15
_MAX_ALLOC_REGS = NUM_REGS - 2  # r0..r13
_SYSCALL_ABI_REGS = (0, 1, 2, 7)
_SYSCALL_SAFE_REGS = tuple(r for r in range(_MAX_ALLOC_REGS) if r not in _SYSCALL_ABI_REGS)  # 10 regs


def _iter_inst_operands(inst: _IRInst) -> List[Tuple[str, Union[str, int]]]:
    opnds: List[Tuple[str, Union[str, int]]] = []
    for k in ("lhs", "rhs", "val", "cond", "t_val", "f_val"):
        if k in inst.args:
            opnds.append(inst.args[k])
    if "args" in inst.args:
        for a in inst.args["args"]:
            opnds.append(a)
    return opnds


def _has_ikv_syscall(fn: _IRFunc) -> bool:
    for blk in fn.blocks.values():
        for inst in blk.insts:
            if inst.op == "call" and inst.args.get("callee") == "ikv_syscall":
                return True
    return False


def _collect_ssa_uses(fn: _IRFunc) -> Dict[str, int]:
    """Count total uses of each SSA register across all blocks (for fusion & liveness)."""
    uses: Dict[str, int] = {}

    def _bump(opnd: Tuple[str, Union[str, int]]) -> None:
        if opnd[0] == "reg":
            name = str(opnd[1])
            uses[name] = uses.get(name, 0) + 1

    for blk in fn.blocks.values():
        for phi in blk.phis:
            for opnd in phi.args["incoming"].values():
                _bump(opnd)
        for inst in blk.insts:
            for opnd in _iter_inst_operands(inst):
                _bump(opnd)
        if blk.terminator is not None:
            for opnd in _iter_inst_operands(blk.terminator):
                _bump(opnd)
    return uses


def _allocate_registers(fn: _IRFunc) -> Tuple[Dict[str, int], bool]:
    """
    Assign VM registers to all function parameters and SSA definitions using
    exact CFG backward-dataflow liveness and interference-graph coloring.
      - Pure functions (no `@ikv_syscall`): parameters stay in r[0..len(params)-1]
        and SSA defs use r[0..13] (100% backward-compatible).
      - Syscall functions: ABI registers `{r0, r1, r2, r7}` are reserved strictly for
        `(a0, a1, a2, nr)` & return value `r0`; all parameters (copied via entry prologue)
        and SSA definitions are allocated strictly from `_SYSCALL_SAFE_REGS` so live
        variables are NEVER clobbered across `SYSCALL` traps.
    Returns `(reg_map, uses_syscall_abi)`.
    """
    uses_syscall = _has_ikv_syscall(fn)
    reg_map: Dict[str, int] = {}

    if uses_syscall:
        pool = list(_SYSCALL_SAFE_REGS)
        if len(fn.params) > len(pool):
            raise ValueError(f"Too many parameters ({len(fn.params)}) for syscall-safe pool ({len(pool)})")
        for idx, p in enumerate(fn.params):
            reg_map[p] = pool[idx]
        next_idx = len(fn.params)
    else:
        pool = list(range(_MAX_ALLOC_REGS))
        for idx, p in enumerate(fn.params):
            reg_map[p] = idx
        next_idx = len(fn.params)

    all_defs: List[str] = []
    for blk in fn.blocks.values():
        for phi in blk.phis:
            if phi.dst and phi.dst not in reg_map:
                all_defs.append(phi.dst)
        for inst in blk.insts:
            if inst.dst and inst.dst not in reg_map:
                all_defs.append(inst.dst)

    # Fast path: if every SSA def fits without any register reuse, assign 1:1
    if next_idx + len(all_defs) <= len(pool):
        for name in all_defs:
            reg_map[name] = pool[next_idx]
            next_idx += 1
        return reg_map, uses_syscall

    # General path: exact CFG backward dataflow liveness + interference graph coloring
    all_vars: List[str] = list(fn.params) + [v for v in all_defs if v not in fn.params]
    succs: Dict[str, List[str]] = {}
    phi_defs: Dict[str, set] = {}
    for b_lbl, blk in fn.blocks.items():
        phi_defs[b_lbl] = {phi.dst for phi in blk.phis if phi.dst}
        term = blk.terminator
        if term is not None and term.op == "br":
            if "target" in term.args:
                succs[b_lbl] = [term.args["target"]]
            elif "true_lbl" in term.args and "false_lbl" in term.args:
                succs[b_lbl] = [term.args["true_lbl"], term.args["false_lbl"]]
            else:
                succs[b_lbl] = []
        else:
            succs[b_lbl] = []

    live_in: Dict[str, set] = {b: set() for b in fn.blocks}
    live_out: Dict[str, set] = {b: set() for b in fn.blocks}

    changed = True
    while changed:
        changed = False
        for b_lbl in reversed(list(fn.blocks.keys())):
            blk = fn.blocks[b_lbl]
            out_set: set = set()
            for s_lbl in succs[b_lbl]:
                if s_lbl not in fn.blocks:
                    continue
                out_set |= live_in[s_lbl]
                for phi in fn.blocks[s_lbl].phis:
                    if b_lbl in phi.args["incoming"]:
                        opnd = phi.args["incoming"][b_lbl]
                        if opnd[0] == "reg":
                            out_set.add(str(opnd[1]))

            cur = set(out_set)
            if blk.terminator is not None:
                for opnd in _iter_inst_operands(blk.terminator):
                    if opnd[0] == "reg":
                        cur.add(str(opnd[1]))
            for inst in reversed(blk.insts):
                if inst.dst:
                    cur.discard(inst.dst)
                for opnd in _iter_inst_operands(inst):
                    if opnd[0] == "reg":
                        cur.add(str(opnd[1]))
            cur -= phi_defs[b_lbl]

            if out_set != live_out[b_lbl] or cur != live_in[b_lbl]:
                live_out[b_lbl] = out_set
                live_in[b_lbl] = cur
                changed = True

    # Build symmetric interference graph over all SSA values + params
    adj: Dict[str, set] = {v: set() for v in all_vars}

    def _add_edge(u: str, v: str) -> None:
        if u != v and u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)

    def _add_clique(nodes: set) -> None:
        lst = list(nodes)
        for i in range(len(lst)):
            u = lst[i]
            for j in range(i + 1, len(lst)):
                _add_edge(u, lst[j])

    for b_lbl, blk in fn.blocks.items():
        cur = set(live_out[b_lbl])
        _add_clique(cur)
        if blk.terminator is not None:
            for opnd in _iter_inst_operands(blk.terminator):
                if opnd[0] == "reg":
                    cur.add(str(opnd[1]))
            _add_clique(cur)
        for inst in reversed(blk.insts):
            if inst.dst:
                for v in cur:
                    _add_edge(inst.dst, v)
                cur.discard(inst.dst)
            for opnd in _iter_inst_operands(inst):
                if opnd[0] == "reg":
                    cur.add(str(opnd[1]))
            _add_clique(cur)
        pdefs = phi_defs[b_lbl]
        if pdefs:
            _add_clique(pdefs)
            for p in pdefs:
                for v in cur:
                    _add_edge(p, v)

    # Function params are simultaneously live at entry
    entry_lbl = next(iter(fn.blocks.keys()))
    _add_clique(set(fn.params) | live_in[entry_lbl])

    # Greedy graph coloring (highest interference degree first)
    uncolored = [v for v in all_defs if v not in reg_map]
    uncolored.sort(key=lambda v: len(adj[v]), reverse=True)
    for v in uncolored:
        forbidden = {reg_map[n] for n in adj[v] if n in reg_map}
        chosen = None
        for r in pool:
            if r not in forbidden:
                chosen = r
                break
        if chosen is None:
            raise ValueError(
                f"Register pressure exceeded {len(pool)} available registers while coloring `{v}` "
                f"(degree={len(adj[v])})"
            )
        reg_map[v] = chosen

    return reg_map, uses_syscall


def _emit_parallel_phi_moves(
    out: List[Tuple[VMInstruction, Optional[str]]],
    moves: List[Tuple[int, Tuple[str, Union[str, int]]]],
    reg_map: Dict[str, int],
) -> None:
    """
    Emit exact parallel assignments `r[dst] <- src_operand` for a CFG edge's PHI nodes,
    breaking any register-copy cycles via `_SCRATCH_B` (`r15`).
    """
    reg_moves: Dict[int, int] = {}
    const_moves: List[Tuple[int, float]] = []
    for dst_r, opnd in moves:
        kind, val = opnd
        if kind == "const":
            const_moves.append((dst_r, float(val)))
        else:
            src_r = reg_map[str(val)]
            if src_r != dst_r:
                reg_moves[dst_r] = src_r

    # First execute register-to-register moves whose destination is not read by any pending move
    while reg_moves:
        src_set = set(reg_moves.values())
        ready = [d for d in reg_moves if d not in src_set]
        if ready:
            for d in ready:
                s = reg_moves.pop(d)
                out.append((VMInstruction("MOV", dst=d, src1=s), None))
        else:
            # Break a pure cycle: save one node into _SCRATCH_B
            start_d = next(iter(reg_moves))
            out.append((VMInstruction("MOV", dst=_SCRATCH_B, src1=start_d), None))
            cur = start_d
            while True:
                nxt = reg_moves.pop(cur)
                if nxt == start_d:
                    out.append((VMInstruction("MOV", dst=cur, src1=_SCRATCH_B), None))
                    break
                out.append((VMInstruction("MOV", dst=cur, src1=nxt), None))
                cur = nxt

    # Finally materialize constant PHI inputs
    for dst_r, cval in const_moves:
        out.append((VMInstruction("MOVI", dst=dst_r, imm=cval), None))


def compile_ir_to_ikv(
    ir_text: str,
    func_name: Optional[str] = None,
    verify: bool = False,
    verifier_status: str = "verified",
    source_sha256: str = "",
    dtype: str = "fp32",
    capabilities: Optional[Sequence[str]] = None,
) -> ExecutableIKVCartridge:
    """
    Lower textual LLVM IR into an `ExecutableIKVCartridge` for `InklingCartridgeConsole`.
    When `verify=True`, enforces `ikv_ir_verifier.verify_ir(..., profile="llvm2weights")`
    first and raises `IKVVerificationError` on any violation.
    """
    if verify:
        vr: VerificationResult = verify_ir(ir_text, profile="llvm2weights")
        if not vr.ok:
            raise IKVVerificationError(vr)
        verifier_status = f"verified(llvm2weights:0err,{len(vr.warnings)}warn)"

    funcs = _parse_llvm_ir_module(ir_text)
    if not funcs:
        raise ValueError("No `define` functions found in LLVM IR")
    if func_name is not None:
        if func_name not in funcs:
            raise KeyError(f"Function @{func_name} not found (available: {list(funcs.keys())})")
        fn = funcs[func_name]
    else:
        fn = next(iter(funcs.values()))

    reg_map, uses_syscall = _allocate_registers(fn)
    uses = _collect_ssa_uses(fn)

    # Instruction stream with symbolic branch targets `(VMInstruction, Optional[target_label])`
    stream: List[Tuple[VMInstruction, Optional[str]]] = []
    label_to_pc: Dict[str, int] = {}
    stub_counter = [0]

    # Entry prologue for syscall-using functions: copy incoming call args r[0..k-1]
    # into their syscall-safe allocated registers via cycle-safe parallel moves.
    if uses_syscall and fn.params:
        param_reg_moves: Dict[int, int] = {}
        for p_idx, p_name in enumerate(fn.params):
            dst_r = reg_map[p_name]
            if dst_r != p_idx:
                param_reg_moves[dst_r] = p_idx
        while param_reg_moves:
            src_set = set(param_reg_moves.values())
            ready = [d for d in param_reg_moves if d not in src_set]
            if ready:
                for d in ready:
                    s = param_reg_moves.pop(d)
                    stream.append((VMInstruction("MOV", dst=d, src1=s), None))
            else:
                start_d = next(iter(param_reg_moves))
                stream.append((VMInstruction("MOV", dst=_SCRATCH_B, src1=start_d), None))
                cur = start_d
                while True:
                    nxt = param_reg_moves.pop(cur)
                    if nxt == start_d:
                        stream.append((VMInstruction("MOV", dst=cur, src1=_SCRATCH_B), None))
                        break
                    stream.append((VMInstruction("MOV", dst=cur, src1=nxt), None))
                    cur = nxt

    def _new_label(prefix: str) -> str:
        stub_counter[0] += 1
        return f"__ikv_{prefix}_{stub_counter[0]}"

    def _opnd_to_reg(opnd: Tuple[str, Union[str, int]], scratch: int) -> int:
        if opnd[0] == "reg":
            return reg_map[str(opnd[1])]
        stream.append((VMInstruction("MOVI", dst=scratch, imm=float(opnd[1])), None))
        return scratch

    def _edge_phi_moves(src_lbl: str, dst_lbl: str) -> List[Tuple[int, Tuple[str, Union[str, int]]]]:
        dst_blk = fn.blocks[dst_lbl]
        mv: List[Tuple[int, Tuple[str, Union[str, int]]]] = []
        for phi in dst_blk.phis:
            if src_lbl in phi.args["incoming"]:
                mv.append((reg_map[phi.dst], phi.args["incoming"][src_lbl]))
        return mv

    # Deferred edge-trampoline stubs for conditional branches into blocks with PHIs
    deferred_stubs: List[Tuple[str, List[Tuple[int, Tuple[str, Union[str, int]]]], str]] = []

    block_labels = list(fn.blocks.keys())
    for b_idx, b_lbl in enumerate(block_labels):
        blk = fn.blocks[b_lbl]
        label_to_pc[b_lbl] = len(stream)
        next_blk_lbl = block_labels[b_idx + 1] if b_idx + 1 < len(block_labels) else None

        # Detect fusable `icmp` feeding a conditional branch terminator
        fused_icmp: Optional[_IRInst] = None
        term = blk.terminator
        if (
            term is not None
            and term.op == "br"
            and "cond" in term.args
            and term.args["cond"][0] == "reg"
            and blk.insts
        ):
            cond_name = str(term.args["cond"][1])
            if uses.get(cond_name, 0) == 1:
                for c_idx in range(len(blk.insts) - 1, -1, -1):
                    cand = blk.insts[c_idx]
                    if cand.dst == cond_name and cand.op == "icmp":
                        # Safe to fuse only if no later instruction overwrites cand's operand regs
                        cand_regs = {
                            reg_map[str(opnd[1])]
                            for opnd in (cand.args["lhs"], cand.args["rhs"])
                            if opnd[0] == "reg"
                        }
                        clobbered = False
                        for later in blk.insts[c_idx + 1:]:
                            if later.dst is not None and reg_map[later.dst] in cand_regs:
                                clobbered = True
                                break
                            if (
                                later.op == "call"
                                and later.args.get("callee") == "ikv_syscall"
                                and (cand_regs & set(_SYSCALL_ABI_REGS))
                            ):
                                clobbered = True
                                break
                        if not clobbered:
                            fused_icmp = cand
                        break

        for inst in blk.insts:
            if inst is fused_icmp:
                continue
            dst = reg_map[inst.dst] if inst.dst else None
            op = inst.op

            if op == "copy":
                v = inst.args["val"]
                if v[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(v[1])), None))
                else:
                    s = reg_map[str(v[1])]
                    if s != dst:
                        stream.append((VMInstruction("MOV", dst=dst, src1=s), None))

            elif op == "add":
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if lhs[0] == "reg" and rhs[0] == "const":
                    stream.append((VMInstruction("ADDI", dst=dst, src1=reg_map[str(lhs[1])], imm=float(rhs[1])), None))
                elif rhs[0] == "reg" and lhs[0] == "const":
                    stream.append((VMInstruction("ADDI", dst=dst, src1=reg_map[str(rhs[1])], imm=float(lhs[1])), None))
                elif lhs[0] == "const" and rhs[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(int(lhs[1]) + int(rhs[1]))), None))
                else:
                    stream.append((VMInstruction("ADD", dst=dst, src1=reg_map[str(lhs[1])], src2=reg_map[str(rhs[1])]), None))

            elif op == "sub":
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if lhs[0] == "reg" and rhs[0] == "const":
                    stream.append((VMInstruction("SUBI", dst=dst, src1=reg_map[str(lhs[1])], imm=float(rhs[1])), None))
                elif lhs[0] == "const" and rhs[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(int(lhs[1]) - int(rhs[1]))), None))
                else:
                    r1 = _opnd_to_reg(lhs, _SCRATCH_A)
                    r2 = _opnd_to_reg(rhs, _SCRATCH_B)
                    stream.append((VMInstruction("SUB", dst=dst, src1=r1, src2=r2), None))

            elif op == "mul":
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if lhs[0] == "const" and rhs[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(int(lhs[1]) * int(rhs[1]))), None))
                else:
                    r1 = _opnd_to_reg(lhs, _SCRATCH_A)
                    r2 = _opnd_to_reg(rhs, _SCRATCH_B)
                    stream.append((VMInstruction("MUL", dst=dst, src1=r1, src2=r2), None))

            elif op == "shl":
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if rhs[0] != "const":
                    raise ValueError(f"Non-constant shl unsupported: {inst.raw}")
                scale = float(1 << int(rhs[1]))
                if lhs[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(int(lhs[1]) << int(rhs[1]))), None))
                else:
                    stream.append((VMInstruction("MOVI", dst=_SCRATCH_A, imm=scale), None))
                    stream.append((VMInstruction("MUL", dst=dst, src1=reg_map[str(lhs[1])], src2=_SCRATCH_A), None))

            elif op in ("and", "srem", "urem"):
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if (op == "and" and rhs == ("const", 1)) or (op in ("srem", "urem") and rhs == ("const", 2)):
                    r1 = _opnd_to_reg(lhs, _SCRATCH_A)
                    stream.append((VMInstruction("DIV2_PARITY", dst=_SCRATCH_B, dst2=dst, src1=r1), None))
                else:
                    raise ValueError(f"Unsupported `{op}` mask/divisor in `{inst.raw}`")

            elif op in ("sdiv", "udiv", "ashr", "lshr"):
                lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                if (op in ("sdiv", "udiv") and rhs == ("const", 2)) or (op in ("ashr", "lshr") and rhs == ("const", 1)):
                    r1 = _opnd_to_reg(lhs, _SCRATCH_A)
                    stream.append((VMInstruction("DIV2_PARITY", dst=dst, dst2=_SCRATCH_B, src1=r1), None))
                else:
                    raise ValueError(f"Unsupported `{op}` divisor/shift in `{inst.raw}`")

            elif op == "icmp":
                pred = inst.args["pred"]
                if pred not in _ICMP_TO_OP:
                    raise ValueError(f"Unsupported icmp predicate `{pred}`")
                r1 = _opnd_to_reg(inst.args["lhs"], _SCRATCH_A)
                r2 = _opnd_to_reg(inst.args["rhs"], _SCRATCH_B)
                stream.append((VMInstruction(_ICMP_TO_OP[pred], dst=dst, src1=r1, src2=r2), None))

            elif op == "select":
                # Branchless-free exact lowering: if cond != 0 -> dst = t_val else dst = f_val
                c_reg = _opnd_to_reg(inst.args["cond"], _SCRATCH_A)
                lbl_t = _new_label("sel_t")
                lbl_done = _new_label("sel_done")
                stream.append((VMInstruction("MOVI", dst=_SCRATCH_B, imm=0.0), None))
                stream.append((VMInstruction("BNE", src1=c_reg, src2=_SCRATCH_B), lbl_t))
                fv = inst.args["f_val"]
                if fv[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(fv[1])), None))
                else:
                    stream.append((VMInstruction("MOV", dst=dst, src1=reg_map[str(fv[1])]), None))
                stream.append((VMInstruction("JMP"), lbl_done))
                label_to_pc[lbl_t] = len(stream)
                tv = inst.args["t_val"]
                if tv[0] == "const":
                    stream.append((VMInstruction("MOVI", dst=dst, imm=float(tv[1])), None))
                else:
                    stream.append((VMInstruction("MOV", dst=dst, src1=reg_map[str(tv[1])]), None))
                label_to_pc[lbl_done] = len(stream)

            elif op == "call":
                callee = str(inst.args.get("callee", ""))
                call_args = list(inst.args.get("args", []))
                if callee == "ikv_syscall":
                    if not (1 <= len(call_args) <= 4):
                        raise ValueError(
                            f"@ikv_syscall expects 1..4 integer args (nr, a0, a1, a2), got {len(call_args)}: {inst.raw}"
                        )
                    # ABI mapping: nr -> r7, a0 -> r0, a1 -> r1, a2 -> r2
                    abi_targets = (7, 0, 1, 2)
                    for idx, abi_r in enumerate(abi_targets):
                        if idx < len(call_args):
                            arg_op = call_args[idx]
                            if arg_op[0] == "const":
                                stream.append((VMInstruction("MOVI", dst=abi_r, imm=float(arg_op[1])), None))
                            else:
                                src_r = reg_map[str(arg_op[1])]
                                if src_r != abi_r:
                                    stream.append((VMInstruction("MOV", dst=abi_r, src1=src_r), None))
                        else:
                            stream.append((VMInstruction("MOVI", dst=abi_r, imm=0.0), None))
                    stream.append((VMInstruction("SYSCALL"), None))
                    if dst is not None and dst != 0:
                        stream.append((VMInstruction("MOV", dst=dst, src1=0), None))
                elif callee == "ikv_dma_read":
                    if len(call_args) != 1:
                        raise ValueError(
                            f"@ikv_dma_read expects exactly 1 index arg, got {len(call_args)}: {inst.raw}"
                        )
                    idx_reg = _opnd_to_reg(call_args[0], _SCRATCH_A)
                    target_dst = dst if dst is not None else _SCRATCH_B
                    stream.append((VMInstruction("DMA_LOAD", dst=target_dst, src1=idx_reg), None))
                else:
                    raise ValueError(f"Unsupported IR call target `@{callee}` in `{inst.raw}`")

            else:
                raise ValueError(f"Unsupported IR op `{op}` in `{inst.raw}`")

        # Lower block terminator
        if term is None:
            raise ValueError(f"Basic block {b_lbl} missing terminator")

        if term.op == "ret":
            rv = term.args["val"]
            if rv[0] == "const":
                stream.append((VMInstruction("MOVI", dst=0, imm=float(rv[1])), None))
            else:
                sr = reg_map[str(rv[1])]
                if sr != 0:
                    stream.append((VMInstruction("MOV", dst=0, src1=sr), None))
            stream.append((VMInstruction("HALT"), None))

        elif term.op == "br" and "target" in term.args:
            tgt = term.args["target"]
            moves = _edge_phi_moves(b_lbl, tgt)
            if moves:
                _emit_parallel_phi_moves(stream, moves, reg_map)
            if tgt != next_blk_lbl:
                stream.append((VMInstruction("JMP"), tgt))

        elif term.op == "br" and "cond" in term.args:
            t_lbl = term.args["true_lbl"]
            f_lbl = term.args["false_lbl"]
            t_moves = _edge_phi_moves(b_lbl, t_lbl)
            f_moves = _edge_phi_moves(b_lbl, f_lbl)

            if t_moves:
                t_stub = _new_label("phi_t")
                deferred_stubs.append((t_stub, t_moves, t_lbl))
                branch_target = t_stub
            else:
                branch_target = t_lbl

            if fused_icmp is not None:
                br_op = _ICMP_TO_BR[fused_icmp.args["pred"]]
                r1 = _opnd_to_reg(fused_icmp.args["lhs"], _SCRATCH_A)
                r2 = _opnd_to_reg(fused_icmp.args["rhs"], _SCRATCH_B)
                stream.append((VMInstruction(br_op, src1=r1, src2=r2), branch_target))
            else:
                c_reg = _opnd_to_reg(term.args["cond"], _SCRATCH_A)
                stream.append((VMInstruction("MOVI", dst=_SCRATCH_B, imm=0.0), None))
                stream.append((VMInstruction("BNE", src1=c_reg, src2=_SCRATCH_B), branch_target))

            # Fallthrough path is `false_lbl`
            if f_moves:
                _emit_parallel_phi_moves(stream, f_moves, reg_map)
            if f_lbl != next_blk_lbl:
                stream.append((VMInstruction("JMP"), f_lbl))
        else:
            raise ValueError(f"Unsupported terminator: {term.raw}")

    # Append deferred conditional-edge PHI trampoline stubs
    for stub_lbl, moves, real_tgt in deferred_stubs:
        label_to_pc[stub_lbl] = len(stream)
        _emit_parallel_phi_moves(stream, moves, reg_map)
        stream.append((VMInstruction("JMP"), real_tgt))

    # Resolve symbolic targets to integer PCs
    instructions: List[VMInstruction] = []
    for inst, sym_tgt in stream:
        if sym_tgt is not None:
            if sym_tgt not in label_to_pc:
                raise KeyError(f"Unresolved branch label {sym_tgt}")
            inst = VMInstruction(
                op=inst.op,
                dst=inst.dst,
                src1=inst.src1,
                src2=inst.src2,
                dst2=inst.dst2,
                imm=inst.imm,
                target=label_to_pc[sym_tgt],
            )
        instructions.append(inst)

    return ExecutableIKVCartridge.from_instructions(
        instructions=instructions,
        program_name=fn.name,
        verifier_status=verifier_status,
        source_sha256=source_sha256,
        arg_names=fn.params,
        dtype=dtype,
        capabilities=capabilities,
    )


def compile_c_to_ikv(
    c_source: str,
    func_name: Optional[str] = None,
    verify: bool = True,
    opt_level: str = "-O1",
    dtype: str = "fp32",
    clang_bin: Optional[str] = None,
    capabilities: Optional[Sequence[str]] = None,
) -> ExecutableIKVCartridge:
    """
    End-to-end Mode B Cartridge Compiler:
      C source -> freestanding clang (-fno-unroll-loops, -mllvm -replexitval=never)
      -> mandatory `ikv_ir_verifier` gate (V0001-V0009, profile="llvm2weights")
      -> register-machine bytecode -> `ExecutableIKVCartridge` (`.ikv`).
    """
    emit = compile_c_to_ir(
        c_source,
        opt_level=opt_level,
        freestanding=True,
        extra_flags=["-fno-unroll-loops", "-mllvm", "-replexitval=never"],
        clang_bin=clang_bin,
    )
    verifier_status = "unverified"
    if verify:
        vr: VerificationResult = verify_ir(emit.ir_text, profile="llvm2weights")
        if not vr.ok:
            raise IKVVerificationError(vr)
        verifier_status = f"verified(llvm2weights:0err,{len(vr.warnings)}warn)"

    src_hash = hashlib.sha256(c_source.encode("utf-8")).hexdigest()
    return compile_ir_to_ikv(
        emit.ir_text,
        func_name=func_name,
        verify=False,
        verifier_status=verifier_status,
        source_sha256=src_hash,
        dtype=dtype,
        capabilities=capabilities,
    )


