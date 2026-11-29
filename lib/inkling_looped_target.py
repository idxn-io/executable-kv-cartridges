"""
Analytical llvm2weights Backend for Thinking Machines Lab's Inkling 2 Mini
(`TML-d24-varloop-research`: Looped MoE + Kimi Attention Residuals + Global NoPE).

Architecture (24 stored layers -> 12 + 12*R effective layers):
  - Prelude     : 6 stored layers, runs once (prologue / arg setup / constants).
  - Middle Core : 12 stored layers (Blocks 2 & 3), 1x SHARED weights, runs R times
                  (R = 1..10+ variable at inference with zero weight duplication).
  - Kimi AttnRes: Depth-attention merge over [h_prelude, h_message] at each Middle
                  pass entry. Pass 1 has h_message = 0 (selects SSA loop-entry PHI
                  values from h_prelude); passes 2..R attend to h_message (selects
                  SSA back-edge state) while a second head retains immutable
                  prelude arguments/constants.
  - Sparse MoE  : Top-k router over N pretrained language experts (on orthogonal
                  subspace d_lang) + compiled expert slots (on orthogonal subspace
                  d_comp). Zero perturbation (max_diff == 0.0) on language tokens.
  - Global NoPE : Zero positional rotation (NoPE). Mounts position-invariant .ikv
                  ROM cartridges (K_rom, V_rom) for exact content-addressed load(addr)
                  regardless of prefix context length (0 vs 512+ dummy tokens).
  - Final Block : 6 stored layers, runs once (epilogue / output readout).

Also includes:
  - Precision simulation helpers: fp32, bf16, mxfp8 (E4M3 block-scaled),
    nvfp4 (E2M1 block-scaled).
  - NVFP4NativeBitSlicedALU: proof-of-concept bit-exact E2M1 binary XOR/AND and
    4-bit ripple-carry ADD with zero big-M constants.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Architecture Constants (Inkling 2 Mini / TML-d24-varloop-research)
# =============================================================================

PRELUDE_LAYERS = 6
MIDDLE_LAYERS = 12
FINAL_LAYERS = 6
TOTAL_STORED_LAYERS = PRELUDE_LAYERS + MIDDLE_LAYERS + FINAL_LAYERS  # 24

# Exact E2M1 (NVFP4) representable magnitude grid (signed: +/- these values)
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
E4M3_MAX = 448.0


# =============================================================================
# Precision / Quantization Simulation (fp32, bf16, mxfp8, nvfp4)
# =============================================================================

def _quantize_e4m3_unit(x: torch.Tensor) -> torch.Tensor:
    """Round tensor values (assumed in [-448, 448]) to FP8 E4M3FN representable grid."""
    if hasattr(torch, "float8_e4m3fn"):
        clamped = x.clamp(-E4M3_MAX, E4M3_MAX)
        return clamped.to(torch.float8_e4m3fn).to(torch.float32)
    # Software fallback for E4M3 (4-bit exp bias=7, 3-bit mantissa)
    sign = torch.sign(x)
    ax = x.abs().clamp(max=E4M3_MAX)
    zero_mask = ax == 0
    exp = torch.floor(torch.log2(ax.clamp(min=2.0 ** -9)))
    exp = exp.clamp(min=-6.0, max=8.0)
    scale = torch.pow(2.0, exp)
    mant = torch.round((ax / scale) * 8.0) / 8.0
    out = sign * mant * scale
    return torch.where(zero_mask, torch.zeros_like(out), out)


def quantize_mxfp8(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Simulated MXFP8: OCP microscaling FP8 E4M3 with power-of-2 E8M0 block scale."""
    if x.numel() == 0:
        return x
    orig_shape = x.shape
    flat = x.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    pad = (-n) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Shared power-of-2 scale so amax / scale <= E4M3_MAX (448)
    safe_amax = amax.clamp(min=1e-30)
    exp = torch.ceil(torch.log2(safe_amax / E4M3_MAX))
    scale = torch.pow(2.0, exp)
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    q_blocks = _quantize_e4m3_unit(blocks / scale) * scale
    out = q_blocks.reshape(-1)[:n].view(orig_shape)
    return out.to(x.dtype)


def _quantize_e2m1_unit(x: torch.Tensor) -> torch.Tensor:
    """Round tensor values to exact E2M1 grid {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}."""
    levels = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=x.device)
    sign = torch.sign(x)
    ax = x.abs().clamp(max=E2M1_MAX)
    # Nearest neighbor in E2M1_MAGNITUDES
    diffs = (ax.unsqueeze(-1) - levels).abs()
    idx = diffs.argmin(dim=-1)
    q = levels[idx]
    return sign * q


def quantize_nvfp4(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Simulated NVFP4: E2M1 {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} with FP8-E4M3 block scale (16)."""
    if x.numel() == 0:
        return x
    orig_shape = x.shape
    flat = x.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    pad = (-n) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Block scale: if block already fits exact in E2M1 with scale=1.0 and values are small,
    # compute standard NVFP4 scale = amax / 6.0 (or 1.0 when amax <= 6.0 and power-of-2 aligned)
    raw_scale = amax / E2M1_MAX
    # If max <= 6.0 and all values are exact E2M1 at scale=1.0, scale=1.0 is optimal;
    # in general NVFP4 uses E4M3-quantized scale (or 1.0 if amax <= 6.0 and raw_scale would distort).
    # Standard NVFP4 hardware sets block_scale = E4M3(amax / 6.0), except when block max == 0.
    # Note: if amax in {1, 2, 3, 4, 6}, check scale=1.0 vs amax/6.0: using power-of-2/E4M3 scale
    # where scale = 1.0 when amax <= 6.0 preserves exact unit-scale E2M1 weights (e.g. {-2,-1,0,1,2})!
    scale = torch.where(
        amax == 0,
        torch.ones_like(amax),
        torch.where(amax <= E2M1_MAX, torch.ones_like(amax), _quantize_e4m3_unit(raw_scale).clamp(min=2.0 ** -6)),
    )
    q_blocks = _quantize_e2m1_unit(blocks / scale) * scale
    out = q_blocks.reshape(-1)[:n].view(orig_shape)
    return out.to(x.dtype)


def quantize_tensor(x: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
    """Quantize a tensor according to precision mode: fp32 | bf16 | mxfp8 | nvfp4."""
    p = precision.lower()
    if p == "fp32":
        return x.to(torch.float32)
    elif p == "bf16":
        return x.to(torch.bfloat16).to(torch.float32)
    elif p == "mxfp8":
        return quantize_mxfp8(x, block_size=32)
    elif p == "nvfp4":
        return quantize_nvfp4(x, block_size=16)
    else:
        raise ValueError(f"Unsupported precision mode: {precision}")


# =============================================================================
# .ikv ROM Cartridge (Global NoPE Position-Invariant Key-Value Memory)
# =============================================================================

@dataclass
class IKVCartridge:
    """
    Position-invariant .ikv ROM cartridge for Inkling Global NoPE Attention.

    Stores read-only (K_rom, V_rom) tensors for content-addressed lookup `rom[addr]`.
    Uses a parabolic key encoding:
        k_rom[j] = [j, -0.5 * j^2, rom_tag]
        q(addr)  = [addr, 1.0, rom_tag]
    so that:
        q(addr) . k_rom[j] = 0.5 * addr^2 - 0.5 * (addr - j)^2 + rom_tag^2
    - Peaks strictly at j == addr with gap >= 0.5 to every other ROM entry.
    - Orthogonal to language keys (k_lang in ROM key subspace == 0), giving gap >= rom_tag^2
      over arbitrary dummy context tokens (0, 512, 4096+ tokens).
    - Zero RoPE / positional encoding -> 100% position invariant!
    """
    table: List[float]
    K_rom: torch.Tensor       # (n_entries, 3)
    V_rom: torch.Tensor       # (n_entries, 1)
    rom_tag: float = 8.0
    name: str = "rom"

    @classmethod
    def from_table(cls, table: Sequence[Union[int, float]], rom_tag: float = 8.0, name: str = "rom") -> "IKVCartridge":
        vals = [float(v) for v in table]
        n = len(vals)
        idx = torch.arange(n, dtype=torch.float32)
        K_rom = torch.stack([idx, -0.5 * idx * idx, torch.full_like(idx, rom_tag)], dim=-1)
        V_rom = torch.tensor(vals, dtype=torch.float32).unsqueeze(-1)
        return cls(table=vals, K_rom=K_rom, V_rom=V_rom, rom_tag=rom_tag, name=name)

    def to_ikv_dict(self) -> dict:
        return {
            "format": "inkling-ikv-v1",
            "name": self.name,
            "rom_tag": self.rom_tag,
            "n_entries": len(self.table),
            "K_rom": self.K_rom.clone(),
            "V_rom": self.V_rom.clone(),
        }

    @classmethod
    def from_ikv_dict(cls, data: dict) -> "IKVCartridge":
        V_rom = data["V_rom"].to(torch.float32)
        return cls(
            table=[float(v) for v in V_rom.squeeze(-1).tolist()],
            K_rom=data["K_rom"].to(torch.float32),
            V_rom=V_rom,
            rom_tag=float(data.get("rom_tag", 8.0)),
            name=str(data.get("name", "rom")),
        )


# =============================================================================
# Core Inkling 2 Mini PyTorch Modules
# =============================================================================

class KimiAttnResMerge(nn.Module):
    """
    Kimi Attention Residuals (AttnRes) pass-merge gate at Middle Core entry.

    Receives depth stack [h_prelude, h_message] where:
      - Pass 1   : h_message == 0 (all zeros)
      - Pass 2..R: h_message == output of previous Middle Core pass (has_msg_ch == 1)

    Uses two analytical depth-attention heads (NO Python branching on pass index):
      1. Prelude Head: attends to prelude_tag_ch -> always selects h_prelude (weight 1.0)
         and projects immutable arg/constant channels into the current pass state.
      2. SSA-PHI Head: pseudo-query scores [prelude_tag_ch, has_msg_ch] with
         [K_prelude=24, K_msg=64]:
           - Pass 1   (has_msg=0): softmax([24, 0])  = [1.0, 0.0] -> selects h_prelude
           - Pass 2..R(has_msg=1): softmax([24, 64]) = [0.0, 1.0] -> selects h_message
         Copies loop-carried SSA state channels + language subspace from the selected depth!
    """

    def __init__(
        self,
        d_model: int,
        d_lang: int,
        prelude_tag_ch: int,
        has_msg_ch: int,
        immutable_chs: Sequence[int],
        carried_chs: Sequence[int],
        comp_mode_ch: int,
        k_prelude: float = 24.0,
        k_msg: float = 64.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_lang = d_lang
        self.prelude_tag_ch = prelude_tag_ch
        self.has_msg_ch = has_msg_ch
        self.comp_mode_ch = comp_mode_ch

        # Pseudo-query projection matrices for depth attention (real parameters)
        # Head 0 (immutable prelude retention)
        q_imm = torch.zeros(d_model, dtype=torch.float32)
        q_imm[prelude_tag_ch] = k_msg
        self.q_imm = nn.Parameter(q_imm, requires_grad=False)

        # Head 1 (SSA PHI selection: pass 1 -> prelude, pass 2..R -> message)
        q_phi = torch.zeros(d_model, dtype=torch.float32)
        q_phi[prelude_tag_ch] = k_prelude
        q_phi[has_msg_ch] = k_msg
        self.q_phi = nn.Parameter(q_phi, requires_grad=False)

        # Channel masks (diagonal projections V_imm, V_phi)
        m_imm = torch.zeros(d_model, dtype=torch.float32)
        for ch in immutable_chs:
            m_imm[ch] = 1.0
        self.m_imm = nn.Parameter(m_imm, requires_grad=False)

        m_phi = torch.zeros(d_model, dtype=torch.float32)
        # Language subspace flows through the recurrent message (pass 1: prelude, 2..R: message)
        for ch in range(d_lang):
            m_phi[ch] = 1.0
        for ch in carried_chs:
            m_phi[ch] = 1.0
        self.m_phi = nn.Parameter(m_phi, requires_grad=False)

    def forward(
        self,
        h_prelude: torch.Tensor,
        h_message: torch.Tensor,
        precision: str = "fp32",
    ) -> torch.Tensor:
        """
        h_prelude: (B, T, D)
        h_message: (B, T, D) — zeros on pass 1, previous Middle output on passes 2..R
        Returns merged state (B, T, D).
        """
        # Stack depth dimension: (B, T, 2, D)
        depth_stack = torch.stack([h_prelude, h_message], dim=2)

        q_imm = quantize_tensor(self.q_imm, precision)
        q_phi = quantize_tensor(self.q_phi, precision)

        # Depth attention logits: (B, T, 2)
        # Note: for language tokens (where prelude_tag_ch == 0 and has_msg_ch == 0),
        # we also want pass 1 -> h_prelude and pass 2..R -> h_message; since prelude_tag_ch
        # is set to 1 on all tokens after Prelude and has_msg_ch is set to 1 on all tokens
        # after Middle pass 1, both language and compute tokens use the exact same AttnRes gate!
        logits_imm = torch.einsum("btsd,d->bts", depth_stack, q_imm)
        alpha_imm = F.softmax(logits_imm, dim=-1)  # (B, T, 2)
        out_imm = torch.einsum("bts,btsd->btd", alpha_imm, depth_stack)

        logits_phi = torch.einsum("btsd,d->bts", depth_stack, q_phi)
        alpha_phi = F.softmax(logits_phi, dim=-1)  # (B, T, 2)
        out_phi = torch.einsum("bts,btsd->btd", alpha_phi, depth_stack)

        return out_imm * self.m_imm + out_phi * self.m_phi


class GlobalNoPEAttention(nn.Module):
    """
    Global NoPE (No Positional Encoding) Attention layer.

    - Language heads operate strictly on [0 : d_lang) with standard causal NoPE attention.
    - Optional compiled ROM lookup head operates strictly on [d_lang : d_model), attending
      with ZERO positional bias over mounted `.ikv` cartridge (K_rom, V_rom) concatenated
      with the sequence's own keys/values.
    - When `rom_addr_ch` is None, the compiled head is inactive (identity on d_comp).
    """

    def __init__(
        self,
        d_model: int,
        d_lang: int,
        n_lang_heads: int = 2,
        rom_addr_ch: Optional[int] = None,
        rom_dst_ch: Optional[int] = None,
        one_ch: Optional[int] = None,
        comp_mode_ch: Optional[int] = None,
        rom_tag: float = 8.0,
        rom_tau: float = 0.02,
        seed: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_lang = d_lang
        self.n_lang_heads = n_lang_heads
        self.rom_addr_ch = rom_addr_ch
        self.rom_dst_ch = rom_dst_ch
        self.one_ch = one_ch
        self.comp_mode_ch = comp_mode_ch
        self.rom_tag = rom_tag
        self.rom_tau = rom_tau

        # Language-subspace NoPE attention weights (strictly inside d_lang)
        gen = torch.Generator().manual_seed(1000 + seed)
        scale = 0.05 / math.sqrt(max(1, d_lang))
        self.W_q_lang = nn.Parameter(torch.randn(d_lang, d_lang, generator=gen) * scale, requires_grad=False)
        self.W_k_lang = nn.Parameter(torch.randn(d_lang, d_lang, generator=gen) * scale, requires_grad=False)
        self.W_v_lang = nn.Parameter(torch.randn(d_lang, d_lang, generator=gen) * scale, requires_grad=False)
        self.W_o_lang = nn.Parameter(torch.randn(d_lang, d_lang, generator=gen) * scale, requires_grad=False)

        # Compiled ROM NoPE query projection: (3, d_model) -> forms [addr, 1.0, rom_tag] linearly
        W_q_rom = torch.zeros(3, d_model, dtype=torch.float32)
        if rom_addr_ch is not None and one_ch is not None:
            W_q_rom[0, rom_addr_ch] = 1.0
            W_q_rom[1, one_ch] = 1.0
            W_q_rom[2, one_ch] = rom_tag
        self.W_q_rom = nn.Parameter(W_q_rom, requires_grad=False)

        # Compiled ROM key projection for normal sequence tokens is identically ZERO
        # (orthogonal to ROM cartridge keys -> zero interference from 0..512+ dummy tokens)
        self.W_k_rom = nn.Parameter(torch.zeros(3, d_model, dtype=torch.float32), requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        cartridge: Optional[IKVCartridge] = None,
        precision: str = "fp32",
    ) -> torch.Tensor:
        B, T, D = x.shape
        out = x.clone()

        # 1. Language-subspace causal Global NoPE attention (only touches [0:d_lang))
        if self.d_lang > 0:
            x_lang = x[:, :, : self.d_lang]
            Q = x_lang @ quantize_tensor(self.W_q_lang, precision).T
            K = x_lang @ quantize_tensor(self.W_k_lang, precision).T
            V = x_lang @ quantize_tensor(self.W_v_lang, precision).T
            hd = self.d_lang // self.n_lang_heads
            Qh = Q.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            Kh = K.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            Vh = V.view(B, T, self.n_lang_heads, hd).transpose(1, 2)
            scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(hd)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, Vh).transpose(1, 2).contiguous().view(B, T, self.d_lang)
            delta_lang = ctx @ quantize_tensor(self.W_o_lang, precision).T
            # Zero out language attention delta on compute tokens? No! Language tokens have
            # x_lang != 0 and compute tokens have x_lang == 0, so delta_lang is naturally 0
            # on compute tokens and untouched on language tokens!
            out[:, :, : self.d_lang] = x_lang + delta_lang

        # 2. Compiled ROM NoPE attention (only when active and cartridge mounted)
        if self.rom_addr_ch is not None and self.rom_dst_ch is not None and cartridge is not None:
            W_q = quantize_tensor(self.W_q_rom, precision)
            W_k = quantize_tensor(self.W_k_rom, precision)
            Q_rom = x @ W_q.T  # (B, T, 3)

            # Concatenate .ikv cartridge KV prefix with sequence tokens' (zero) ROM keys/values
            K_cart = quantize_tensor(cartridge.K_rom.to(x.device), precision)  # (N_rom, 3)
            V_cart = quantize_tensor(cartridge.V_rom.to(x.device), precision)  # (N_rom, 1)
            N_rom = K_cart.shape[0]

            K_seq = x @ W_k.T  # (B, T, 3) — identically zero for dummy context tokens
            V_seq = torch.zeros(B, T, 1, dtype=torch.float32, device=x.device)

            K_all = torch.cat([K_cart.unsqueeze(0).expand(B, -1, -1), K_seq], dim=1)  # (B, N_rom+T, 3)
            V_all = torch.cat([V_cart.unsqueeze(0).expand(B, -1, -1), V_seq], dim=1)  # (B, N_rom+T, 1)

            # Pure Global NoPE dot-product attention (ZERO positional bias / RoPE)
            scores_rom = torch.bmm(Q_rom, K_all.transpose(1, 2)) / self.rom_tau  # (B, T, N_rom+T)
            # Causal mask on the sequence portion only; cartridge prefix is visible to all tokens
            seq_causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            full_mask = torch.zeros(T, N_rom + T, device=x.device, dtype=torch.bool)
            full_mask[:, N_rom:] = seq_causal
            scores_rom = scores_rom.masked_fill(full_mask.unsqueeze(0), float("-inf"))

            attn_rom = F.softmax(scores_rom, dim=-1)  # (B, T, N_rom+T)
            loaded = torch.bmm(attn_rom, V_all).squeeze(-1)  # (B, T)

            # Write only on compute tokens (comp_mode_ch == 1); language tokens have comp_mode_ch == 0
            gate = x[:, :, self.comp_mode_ch] if self.comp_mode_ch is not None else torch.ones_like(loaded)
            # Overwrite rom_dst_ch cleanly via residual delta (gated by comp_mode)
            cur = out[:, :, self.rom_dst_ch]
            out[:, :, self.rom_dst_ch] = cur + gate * (loaded - cur)

        return out


class CompiledFFNExpert(nn.Module):
    """
    Standard 2-layer ReLU MLP expert: ReLU(x @ W1.T + b1) @ W2.T + b2.
    All weights are analytically compiled (no training, no Python control flow).
    Supports precision simulation across fp32, bf16, mxfp8, nvfp4.
    """

    def __init__(
        self,
        d_model: int,
        W1: Optional[torch.Tensor] = None,
        b1: Optional[torch.Tensor] = None,
        W2: Optional[torch.Tensor] = None,
        b2: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = d_model
        if W1 is None or W1.shape[0] == 0:
            self.is_identity = True
            self.W1 = nn.Parameter(torch.zeros(0, d_model), requires_grad=False)
            self.b1 = nn.Parameter(torch.zeros(0), requires_grad=False)
            self.W2 = nn.Parameter(torch.zeros(d_model, 0), requires_grad=False)
            self.b2 = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        else:
            self.is_identity = False
            self.W1 = nn.Parameter(W1.to(torch.float32).clone(), requires_grad=False)
            self.b1 = nn.Parameter(b1.to(torch.float32).clone(), requires_grad=False)
            self.W2 = nn.Parameter(W2.to(torch.float32).clone(), requires_grad=False)
            self.b2 = nn.Parameter(b2.to(torch.float32).clone(), requires_grad=False)

    @property
    def num_hidden(self) -> int:
        return int(self.W1.shape[0])

    @property
    def num_params(self) -> int:
        return self.W1.numel() + self.b1.numel() + self.W2.numel() + self.b2.numel()

    @property
    def num_nonzero_params(self) -> int:
        return int(
            (self.W1 != 0).sum().item()
            + (self.b1 != 0).sum().item()
            + (self.W2 != 0).sum().item()
            + (self.b2 != 0).sum().item()
        )

    def forward(self, x: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
        if self.is_identity:
            return torch.zeros_like(x)
        xq = quantize_tensor(x, precision)
        W1 = quantize_tensor(self.W1, precision)
        b1 = quantize_tensor(self.b1, precision)
        W2 = quantize_tensor(self.W2, precision)
        b2 = quantize_tensor(self.b2, precision)
        h = F.relu(quantize_tensor(xq @ W1.T + b1, precision))
        out = quantize_tensor(h @ W2.T + b2, precision)
        return out


class MockLanguageExpert(nn.Module):
    """
    Mock pretrained MoE language expert operating strictly in the orthogonal
    language subspace [0 : d_lang). Zero weights on compiled channels [d_lang : d_model).
    """

    def __init__(self, d_model: int, d_lang: int, d_hidden: int = 32, seed: int = 0):
        super().__init__()
        self.d_model = d_model
        self.d_lang = d_lang
        gen = torch.Generator().manual_seed(2000 + seed)
        scale = 0.08 / math.sqrt(max(1, d_lang))
        W1 = torch.zeros(d_hidden, d_model)
        W2 = torch.zeros(d_model, d_hidden)
        if d_lang > 0:
            W1[:, :d_lang] = torch.randn(d_hidden, d_lang, generator=gen) * scale
            W2[:d_lang, :] = torch.randn(d_lang, d_hidden, generator=gen) * scale
        self.W1 = nn.Parameter(W1, requires_grad=False)
        self.b1 = nn.Parameter(torch.zeros(d_hidden), requires_grad=False)
        self.W2 = nn.Parameter(W2, requires_grad=False)
        self.b2 = nn.Parameter(torch.zeros(d_model), requires_grad=False)

    def forward(self, x: torch.Tensor, precision: str = "fp32") -> torch.Tensor:
        if self.d_lang == 0:
            return torch.zeros_like(x)
        W1 = quantize_tensor(self.W1, precision)
        W2 = quantize_tensor(self.W2, precision)
        h = F.silu(x @ W1.T + self.b1)
        return h @ W2.T + self.b2


class InklingMoELayer(nn.Module):
    """
    Sparse Top-k MoE layer implementing the Compiled Expert ABI:
      - Experts [0 .. n_lang_experts-1]: mock pretrained language experts (d_lang only)
      - Expert [n_lang_experts]: compiled analytical expert slot (d_comp only)
      - Router: linear gate `x @ W_router.T + b_router` + top-k softmax.
        * On language tokens (comp_mode_ch == 0): compiled expert logit = -50.0,
          so top-k NEVER selects it -> EXACT 0.0 perturbation on language tokens!
        * On compute tokens (comp_mode_ch == 1): compiled expert logit = +50.0,
          so top-k selects compiled expert with softmax weight 1.000000!
    """

    def __init__(
        self,
        d_model: int,
        d_lang: int,
        comp_mode_ch: int,
        compiled_expert: CompiledFFNExpert,
        n_lang_experts: int = 4,
        top_k: int = 2,
        lang_hidden: int = 32,
        seed: int = 0,
        mount_compiled: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_lang = d_lang
        self.comp_mode_ch = comp_mode_ch
        self.n_lang_experts = n_lang_experts
        self.top_k = min(top_k, n_lang_experts + (1 if mount_compiled else 0))
        self.mount_compiled = mount_compiled

        self.lang_experts = nn.ModuleList(
            [MockLanguageExpert(d_model, d_lang, d_hidden=lang_hidden, seed=seed * 31 + i) for i in range(n_lang_experts)]
        )
        self.compiled_expert = compiled_expert

        n_total = n_lang_experts + (1 if mount_compiled else 0)
        gen = torch.Generator().manual_seed(3000 + seed)
        W_router = torch.zeros(n_total, d_model)
        b_router = torch.zeros(n_total)
        if d_lang > 0:
            W_router[:n_lang_experts, :d_lang] = torch.randn(n_lang_experts, d_lang, generator=gen) * 0.2
        if mount_compiled:
            # Compiled expert router row: -50.0 when comp_mode == 0, +50.0 when comp_mode == 1
            W_router[n_lang_experts, comp_mode_ch] = 100.0
            b_router[n_lang_experts] = -50.0
        self.W_router = nn.Parameter(W_router, requires_grad=False)
        self.b_router = nn.Parameter(b_router, requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> torch.Tensor:
        """
        x: (B, T, D)
        precision: precision for language experts / router.
        compiled_precision: optional separate precision for the compiled expert slot
                            (allows testing bf16/mxfp8 compiled slots inside an nvfp4 host!).
        """
        c_prec = compiled_precision if compiled_precision is not None else precision
        B, T, D = x.shape
        logits = x @ self.W_router.T + self.b_router  # (B, T, E)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)  # (B, T, k)
        topk_w = F.softmax(topk_vals, dim=-1)  # (B, T, k)

        out = torch.zeros_like(x)
        # Dispatch each expert only on tokens that routed to it (exact zero if not selected)
        for e_idx in range(self.n_lang_experts):
            mask = (topk_idx == e_idx)  # (B, T, k)
            if mask.any():
                w = (topk_w * mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)  # (B, T, 1)
                e_out = self.lang_experts[e_idx](x, precision=precision)
                out = out + w * e_out

        if self.mount_compiled:
            c_idx = self.n_lang_experts
            mask = (topk_idx == c_idx)
            if mask.any():
                w = (topk_w * mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)
                c_out = self.compiled_expert(x, precision=c_prec)
                out = out + w * c_out

        return out


class InklingTransformerBlock(nn.Module):
    """Single Inkling 2 Mini layer: Global NoPE Attention + Sparse MoE FFN with residuals."""

    def __init__(
        self,
        attn: GlobalNoPEAttention,
        moe: InklingMoELayer,
    ):
        super().__init__()
        self.attn = attn
        self.moe = moe

    def forward(
        self,
        x: torch.Tensor,
        cartridge: Optional[IKVCartridge] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> torch.Tensor:
        c_prec = compiled_precision if compiled_precision is not None else precision
        x = self.attn(x, cartridge=cartridge, precision=c_prec)
        x = x + self.moe(x, precision=precision, compiled_precision=c_prec)
        return x


class InklingLoopedTransformer(nn.Module):
    """
    Thinking Machines Lab Inkling 2 Mini (`TML-d24-varloop-research`) Looped Transformer:
      - Prelude     : 6 stored layers (runs once) -> produces h_prelude
      - Middle Core : 12 stored layers (1x shared weights, runs R times with Kimi AttnRes)
      - Final Block : 6 stored layers (runs once) -> produces final readout

    Total stored layers = 24. Effective depth = 12 + 12 * R (e.g. 48 at R=3, 132 at R=10).
    """

    def __init__(
        self,
        d_model: int,
        d_lang: int,
        prelude_blocks: List[InklingTransformerBlock],
        middle_blocks: List[InklingTransformerBlock],
        final_blocks: List[InklingTransformerBlock],
        attnres_merge: KimiAttnResMerge,
        reg_map: Dict[str, int],
        arg_channels: List[int],
        out_channel: int,
        comp_mode_ch: int,
        one_ch: int,
        prelude_tag_ch: int,
        has_msg_ch: int,
        running_ch: Optional[int] = None,
        cartridge: Optional[IKVCartridge] = None,
        program_meta: Optional[dict] = None,
    ):
        super().__init__()
        assert len(prelude_blocks) == PRELUDE_LAYERS, f"Expected {PRELUDE_LAYERS} prelude layers"
        assert len(middle_blocks) == MIDDLE_LAYERS, f"Expected {MIDDLE_LAYERS} middle layers"
        assert len(final_blocks) == FINAL_LAYERS, f"Expected {FINAL_LAYERS} final layers"

        self.d_model = d_model
        self.d_lang = d_lang
        self.prelude = nn.ModuleList(prelude_blocks)
        self.middle = nn.ModuleList(middle_blocks)
        self.final = nn.ModuleList(final_blocks)
        self.attnres = attnres_merge

        self.reg_map = dict(reg_map)
        self.arg_channels = list(arg_channels)
        self.out_channel = out_channel
        self.comp_mode_ch = comp_mode_ch
        self.one_ch = one_ch
        self.prelude_tag_ch = prelude_tag_ch
        self.has_msg_ch = has_msg_ch
        self.running_ch = running_ch
        self.cartridge = cartridge
        self.program_meta = program_meta or {}

    def mount_cartridge(self, cartridge: Optional[IKVCartridge]) -> None:
        self.cartridge = cartridge

    def make_input_token(
        self,
        args: Sequence[Union[int, float]],
        dummy_prefix_len: int = 0,
        dummy_seed: int = 42,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Build input sequence (1, dummy_prefix_len + 1, d_model):
          - Optional `dummy_prefix_len` random language tokens in [0 : d_lang) with comp_mode = 0.
          - Final compute token with args loaded into arg_channels, comp_mode = 1, one = 1.
        """
        T = dummy_prefix_len + 1
        x = torch.zeros(1, T, self.d_model, dtype=torch.float32, device=device)
        if dummy_prefix_len > 0 and self.d_lang > 0:
            gen = torch.Generator().manual_seed(dummy_seed)
            x[0, :dummy_prefix_len, : self.d_lang] = torch.randn(dummy_prefix_len, self.d_lang, generator=gen)
        # Set prelude_tag = 1 on all tokens (or Prelude sets it) so AttnRes works uniformly
        x[0, :, self.prelude_tag_ch] = 1.0
        # Configure compute token at position -1
        x[0, -1, self.comp_mode_ch] = 1.0
        x[0, -1, self.one_ch] = 1.0
        for ch, val in zip(self.arg_channels, args):
            x[0, -1, ch] = float(val)
        return x

    def forward(
        self,
        x: torch.Tensor,
        R: int = 3,
        cartridge: Optional[IKVCartridge] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
        return_trace: bool = False,
    ):
        """
        Run Prelude(6L) -> Middle(12L x R with AttnRes) -> Final(6L).
        Effective layers = 12 + 12 * R.
        """
        assert R >= 1, "Number of middle passes R must be >= 1"
        active_cart = cartridge if cartridge is not None else self.cartridge

        # Stage 1: Prelude (6 layers, runs once)
        h = x
        for blk in self.prelude:
            h = blk(h, cartridge=active_cart, precision=precision, compiled_precision=compiled_precision)
        h_prelude = h

        # Stage 2: Middle Core (12 layers, 1x shared weights, runs R times with AttnRes)
        h_message = torch.zeros_like(h_prelude)
        trace = []
        for r in range(R):
            h_cur = self.attnres(h_prelude, h_message, precision=compiled_precision or precision)
            for blk in self.middle:
                h_cur = blk(h_cur, cartridge=active_cart, precision=precision, compiled_precision=compiled_precision)
            # Mark h_message as populated (has_msg_ch = 1, prelude_tag_ch = 0)
            # Note: compiled Middle final layer sets has_msg_ch=1 on compute tokens;
            # for language tokens we ensure has_msg_ch=1 and prelude_tag_ch=0 in the message carrier
            # (this is Inkling's architectural message buffer tag).
            h_message = h_cur.clone()
            h_message[:, :, self.has_msg_ch] = 1.0
            h_message[:, :, self.prelude_tag_ch] = 0.0
            if return_trace:
                trace.append(h_message.detach().clone())

        # Stage 3: Final Block (6 layers, runs once)
        h_out = h_message
        for blk in self.final:
            h_out = blk(h_out, cartridge=active_cart, precision=precision, compiled_precision=compiled_precision)

        if return_trace:
            return h_out, trace
        return h_out

    def run_program(
        self,
        *args: Union[int, float],
        R: int = 10,
        dummy_prefix_len: int = 0,
        cartridge: Optional[IKVCartridge] = None,
        precision: str = "fp32",
        compiled_precision: Optional[str] = None,
    ) -> float:
        x = self.make_input_token(args, dummy_prefix_len=dummy_prefix_len)
        with torch.no_grad():
            y = self.forward(
                x,
                R=R,
                cartridge=cartridge,
                precision=precision,
                compiled_precision=compiled_precision,
            )
        return float(y[0, -1, self.out_channel].item())

    def compiled_stats(self) -> dict:
        """Exact stored layer & parameter accounting for compiled expert slots."""
        def _block_stats(blocks: nn.ModuleList) -> Tuple[int, int, int, int]:
            active = sum(1 for b in blocks if not b.moe.compiled_expert.is_identity or b.attn.rom_addr_ch is not None)
            hidden = sum(b.moe.compiled_expert.num_hidden for b in blocks)
            params = sum(b.moe.compiled_expert.num_params for b in blocks)
            nnz = sum(b.moe.compiled_expert.num_nonzero_params for b in blocks)
            return active, hidden, params, nnz

        p_act, p_hid, p_par, p_nnz = _block_stats(self.prelude)
        m_act, m_hid, m_par, m_nnz = _block_stats(self.middle)
        f_act, f_hid, f_par, f_nnz = _block_stats(self.final)
        return {
            "stored_layers": TOTAL_STORED_LAYERS,
            "prelude_active_layers": p_act,
            "middle_active_layers": m_act,
            "final_active_layers": f_act,
            "total_active_layers": p_act + m_act + f_act,
            "prelude_params": p_par,
            "middle_params": m_par,
            "final_params": f_par,
            "total_compiled_params": p_par + m_par + f_par,
            "total_compiled_nonzero": p_nnz + m_nnz + f_nnz,
            "total_hidden_units": p_hid + m_hid + f_hid,
        }

    def weight_compression_vs_unrolled(self, R: int) -> dict:
        """
        Compare 1x shared Inkling looped weights against unrolled llvm2weights
        (which duplicates the loop body weights R times across depth).
        """
        st = self.compiled_stats()
        looped_params = st["total_compiled_params"]
        unrolled_params = st["prelude_params"] + R * st["middle_params"] + st["final_params"]
        looped_nnz = st["total_compiled_nonzero"]
        unrolled_nnz = (
            sum(b.moe.compiled_expert.num_nonzero_params for b in self.prelude)
            + R * sum(b.moe.compiled_expert.num_nonzero_params for b in self.middle)
            + sum(b.moe.compiled_expert.num_nonzero_params for b in self.final)
        )
        looped_layers = st["total_active_layers"]
        unrolled_layers = st["prelude_active_layers"] + R * st["middle_active_layers"] + st["final_active_layers"]
        return {
            "R": R,
            "effective_inkling_layers": 12 + 12 * R,
            "stored_inkling_layers": TOTAL_STORED_LAYERS,
            "looped_active_layers": looped_layers,
            "unrolled_active_layers": unrolled_layers,
            "layer_compression": unrolled_layers / max(1, looped_layers),
            "looped_params": looped_params,
            "unrolled_params": unrolled_params,
            "param_compression": unrolled_params / max(1, looped_params),
            "looped_nonzero": looped_nnz,
            "unrolled_nonzero": unrolled_nnz,
            "nonzero_compression": unrolled_nnz / max(1, looped_nnz),
        }

    def clone_without_compiled_experts(self) -> "InklingLoopedTransformer":
        """Create an identical Inkling model with compiled expert slots unmounted (for ABI zero-perturbation test)."""
        def _strip(blocks: nn.ModuleList) -> List[InklingTransformerBlock]:
            out = []
            for b in blocks:
                attn = GlobalNoPEAttention(self.d_model, self.d_lang, n_lang_heads=b.attn.n_lang_heads)
                attn.W_q_lang.data.copy_(b.attn.W_q_lang.data)
                attn.W_k_lang.data.copy_(b.attn.W_k_lang.data)
                attn.W_v_lang.data.copy_(b.attn.W_v_lang.data)
                attn.W_o_lang.data.copy_(b.attn.W_o_lang.data)
                moe = InklingMoELayer(
                    self.d_model,
                    self.d_lang,
                    self.comp_mode_ch,
                    CompiledFFNExpert(self.d_model),
                    n_lang_experts=b.moe.n_lang_experts,
                    top_k=b.moe.top_k,
                    mount_compiled=False,
                )
                for dst_e, src_e in zip(moe.lang_experts, b.moe.lang_experts):
                    dst_e.W1.data.copy_(src_e.W1.data)
                    dst_e.b1.data.copy_(src_e.b1.data)
                    dst_e.W2.data.copy_(src_e.W2.data)
                    dst_e.b2.data.copy_(src_e.b2.data)
                moe.W_router.data.copy_(b.moe.W_router.data[: b.moe.n_lang_experts])
                moe.b_router.data.copy_(b.moe.b_router.data[: b.moe.n_lang_experts])
                out.append(InklingTransformerBlock(attn, moe))
            return out

        return InklingLoopedTransformer(
            d_model=self.d_model,
            d_lang=self.d_lang,
            prelude_blocks=_strip(self.prelude),
            middle_blocks=_strip(self.middle),
            final_blocks=_strip(self.final),
            attnres_merge=self.attnres,
            reg_map=self.reg_map,
            arg_channels=self.arg_channels,
            out_channel=self.out_channel,
            comp_mode_ch=self.comp_mode_ch,
            one_ch=self.one_ch,
            prelude_tag_ch=self.prelude_tag_ch,
            has_msg_ch=self.has_msg_ch,
            running_ch=self.running_ch,
            cartridge=None,
        )


# =============================================================================
# Analytical FFN Layer Builder & Lightweight LLVM IR Parser
# =============================================================================

Operand = Tuple[str, Union[str, int]]  # ("reg", "%name") or ("const", int_val)


class _FFNLayerSpec:
    """Accumulates analytical ReLU FFN units (and optional Global NoPE ROM load) for 1 Inkling layer."""

    def __init__(self, one_ch: int):
        self.one_ch = one_ch
        self.w1_rows: List[Dict[int, float]] = []
        self.b1_vals: List[float] = []
        self.w2_rows: List[Dict[int, float]] = []
        self.rom_load: Optional[Tuple[int, int]] = None  # (addr_ch, dst_ch)

    def add_unit(
        self,
        w1_terms: Dict[int, float],
        b1_val: float,
        w2_terms: Dict[int, float],
    ) -> None:
        w1_clean = {ch: float(v) for ch, v in w1_terms.items() if v != 0.0}
        w2_clean = {ch: float(v) for ch, v in w2_terms.items() if v != 0.0}
        if not w2_clean:
            return
        self.w1_rows.append(w1_clean)
        self.b1_vals.append(float(b1_val))
        self.w2_rows.append(w2_clean)

    def _merge_terms(self, terms: Dict[int, float], ch: int, coeff: float) -> None:
        if coeff == 0.0:
            return
        terms[ch] = terms.get(ch, 0.0) + float(coeff)
        if terms[ch] == 0.0:
            del terms[ch]

    def emit_linear(
        self,
        dst: int,
        terms: Dict[int, float],
        const: float = 0.0,
        overwrite: bool = False,
    ) -> None:
        """
        Emit exact signed linear delta into `dst` (2 ReLU units, zero big-M):
          if overwrite: dst <- sum(terms) + const   (delta = expr - x[dst])
          else        : dst += sum(terms) + const
        """
        expr = dict(terms)
        if overwrite:
            self._merge_terms(expr, dst, -1.0)
        if not expr and const == 0.0:
            return
        # Put constant on b1 if small, or split cleanly; b1 exact for small ints & powers of 2
        self.add_unit(expr, const, {dst: 1.0})
        neg_expr = {ch: -v for ch, v in expr.items()}
        self.add_unit(neg_expr, -const, {dst: -1.0})

    def emit_cmp(
        self,
        dst: int,
        pred: str,
        lhs_terms: Dict[int, float],
        lhs_const: float,
        rhs_terms: Dict[int, float],
        rhs_const: float,
        overwrite: bool = False,
    ) -> None:
        """
        Emit exact integer comparison predicate -> {0, 1} in 1 layer (2-4 ReLU units, zero big-M).
        Let d = lhs - rhs (integer-valued).
        """
        d_terms: Dict[int, float] = dict(lhs_terms)
        for ch, v in rhs_terms.items():
            self._merge_terms(d_terms, ch, -v)
        d_const = float(lhs_const - rhs_const)

        if overwrite:
            # Clear old dst value (assumes dst in {0, 1} or general signed)
            self.emit_linear(dst, {dst: -1.0}, 0.0, overwrite=False)

        p = pred.lower()
        # Normalize unsigned predicates to signed (identical on non-negative ints)
        if p == "ugt":
            p = "sgt"
        elif p == "uge":
            p = "sge"
        elif p == "ult":
            p = "slt"
        elif p == "ule":
            p = "sle"

        if p == "sgt":
            # 1[d >= 1] = ReLU(d) - ReLU(d - 1)
            self.add_unit(d_terms, d_const, {dst: 1.0})
            self.add_unit(d_terms, d_const - 1.0, {dst: -1.0})
        elif p == "sge":
            # 1[d >= 0] = ReLU(d + 1) - ReLU(d)
            self.add_unit(d_terms, d_const + 1.0, {dst: 1.0})
            self.add_unit(d_terms, d_const, {dst: -1.0})
        elif p == "slt":
            # 1[-d >= 1] = ReLU(-d) - ReLU(-d - 1)
            nd = {ch: -v for ch, v in d_terms.items()}
            self.add_unit(nd, -d_const, {dst: 1.0})
            self.add_unit(nd, -d_const - 1.0, {dst: -1.0})
        elif p == "sle":
            # 1[-d >= 0] = ReLU(-d + 1) - ReLU(-d)
            nd = {ch: -v for ch, v in d_terms.items()}
            self.add_unit(nd, -d_const + 1.0, {dst: 1.0})
            self.add_unit(nd, -d_const, {dst: -1.0})
        elif p == "eq":
            # 1[d == 0] = ReLU(d + 1) - 2*ReLU(d) + ReLU(d - 1)
            self.add_unit(d_terms, d_const + 1.0, {dst: 1.0})
            self.add_unit(d_terms, d_const, {dst: -2.0})
            self.add_unit(d_terms, d_const - 1.0, {dst: 1.0})
        elif p == "ne":
            # 1[d != 0] = ReLU(d) - ReLU(d - 1) + ReLU(-d) - ReLU(-d - 1)
            nd = {ch: -v for ch, v in d_terms.items()}
            self.add_unit(d_terms, d_const, {dst: 1.0})
            self.add_unit(d_terms, d_const - 1.0, {dst: -1.0})
            self.add_unit(nd, -d_const, {dst: 1.0})
            self.add_unit(nd, -d_const - 1.0, {dst: -1.0})
        else:
            raise ValueError(f"Unsupported icmp predicate: {pred}")

    def emit_gated_delta(
        self,
        dst: int,
        cond_ch: int,
        delta_terms: Dict[int, float],
        delta_const: float,
        big_m: float,
    ) -> None:
        """
        Emit exact predicated delta: dst += cond * (sum(delta_terms) + delta_const),
        for cond in {0, 1} and |delta| <= big_m (2 ReLU units):
          ReLU(delta + M*(cond - 1)) - ReLU(-delta + M*(cond - 1))
        """
        if not delta_terms and delta_const == 0.0:
            return
        pos_w1 = dict(delta_terms)
        self._merge_terms(pos_w1, cond_ch, big_m)
        self.add_unit(pos_w1, delta_const - big_m, {dst: 1.0})

        neg_w1 = {ch: -v for ch, v in delta_terms.items()}
        self._merge_terms(neg_w1, cond_ch, big_m)
        self.add_unit(neg_w1, -delta_const - big_m, {dst: -1.0})

    def emit_gated_nonneg(
        self,
        dst: int,
        cond_ch: int,
        terms: Dict[int, float],
        const: float,
        big_m: float,
        out_scale: float = 1.0,
        cond2_ch: Optional[int] = None,
    ) -> None:
        """
        Emit 1-unit gated delta for non-negative expression u >= 0 (|u| <= big_m):
          dst += out_scale * cond * [cond2 *] u = out_scale * ReLU(u + M*(cond - 1) [+ M*(cond2 - 1)])
        """
        w1 = dict(terms)
        self._merge_terms(w1, cond_ch, big_m)
        bias = const - big_m
        if cond2_ch is not None:
            self._merge_terms(w1, cond2_ch, big_m)
            bias -= big_m
        self.add_unit(w1, bias, {dst: out_scale})

    def emit_minmax(self, lo_dst: int, hi_dst: int, a_ch: int, b_ch: int) -> None:
        """
        Emit lo = min(a, b) and hi = max(a, b) into zeroed scratch channels in 1 layer, zero big-M:
          lo = a - ReLU(a - b)
          hi = b + ReLU(a - b)
        """
        self.emit_linear(lo_dst, {a_ch: 1.0}, 0.0, overwrite=False)
        self.emit_linear(hi_dst, {b_ch: 1.0}, 0.0, overwrite=False)
        self.add_unit({a_ch: 1.0, b_ch: -1.0}, 0.0, {lo_dst: -1.0, hi_dst: 1.0})

    def emit_clamp_upper(self, dst: int, src_ch: int, scale: float, upper: float) -> None:
        """
        Emit dst = min(scale * src, upper) = upper - ReLU(upper - scale * src) for src >= 0.
        Writes into zeroed scratch channel `dst` in 1 layer.
        """
        # upper via ReLU(one_ch) * upper
        self.add_unit({self.one_ch: 1.0}, 0.0, {dst: upper})
        self.add_unit({src_ch: -scale, self.one_ch: upper}, 0.0, {dst: -1.0})

    def emit_div16_and_hi_bits(
        self,
        src_ch: int,
        q_dst: int,
        hi_bit_dsts: Optional[List[int]],
        max_q: int = 31,
    ) -> None:
        """
        Emit exact q16 = floor(src / 16) for integer src in [0, 16*(max_q+1)-1],
        plus optional high 4 bits (bits 4..7 of src, i.e., bits 0..3 of q16 for max_q=15),
        all in 1 layer with zero big-M!
        Uses W1[one_ch] = -16*k and b1 in {+1, 0} so powers-of-2 offsets stay exact.
        """
        for k in range(1, max_q + 1):
            w2_pos: Dict[int, float] = {q_dst: 1.0}
            w2_neg: Dict[int, float] = {q_dst: -1.0}
            if hi_bit_dsts is not None and k <= 15:
                for bit_idx, b_ch in enumerate(hi_bit_dsts):
                    diff = ((k >> bit_idx) & 1) - (((k - 1) >> bit_idx) & 1)
                    if diff != 0:
                        w2_pos[b_ch] = float(diff)
                        w2_neg[b_ch] = float(-diff)
            # 1[src >= 16*k] = ReLU(src - 16*k + 1) - ReLU(src - 16*k)
            self.add_unit({src_ch: 1.0, self.one_ch: float(-16 * k)}, 1.0, w2_pos)
            self.add_unit({src_ch: 1.0, self.one_ch: float(-16 * k)}, 0.0, w2_neg)

    def emit_low_nibble_ops(
        self,
        src_ch: int,
        q16_ch: int,
        bit_dsts: Optional[Dict[int, int]] = None,
        rshift_dsts: Optional[Dict[int, int]] = None,
        mask_dsts: Optional[Dict[int, int]] = None,
    ) -> None:
        """
        Given `r = src - 16 * q16` in {0..15}, emit any combination of:
          - bit_dsts[j]   : bit j of r (j in 0..3)
          - rshift_dsts[s]: exact floor(src / 2^s) = (16 >> s) * q16 + floor(r / 2^s)  (s in 1..4)
          - mask_dsts[m]  : exact (src & m) = (r & m)  (for m in {1, 3, 7, 15})
        All computed simultaneously in 1 layer from the shared 16-point ReLU staircase on r!
        """
        # Linear q16 contribution for right-shifts (s in 1..4)
        if rshift_dsts:
            for s, dst in rshift_dsts.items():
                if s < 4:
                    q_scale = float(16 >> s)
                    self.add_unit({q16_ch: 1.0}, 0.0, {dst: q_scale})
                elif s == 4:
                    self.add_unit({q16_ch: 1.0}, 0.0, {dst: 1.0})

        # Shared staircase indicators 1[r >= k] for k = 1..15
        for k in range(1, 16):
            w2_pos: Dict[int, float] = {}
            w2_neg: Dict[int, float] = {}
            if bit_dsts:
                for j, dst in bit_dsts.items():
                    diff = ((k >> j) & 1) - (((k - 1) >> j) & 1)
                    if diff != 0:
                        w2_pos[dst] = w2_pos.get(dst, 0.0) + float(diff)
                        w2_neg[dst] = w2_neg.get(dst, 0.0) - float(diff)
            if rshift_dsts:
                for s, dst in rshift_dsts.items():
                    if s < 4:
                        diff = (k >> s) - ((k - 1) >> s)
                        if diff != 0:
                            w2_pos[dst] = w2_pos.get(dst, 0.0) + float(diff)
                            w2_neg[dst] = w2_neg.get(dst, 0.0) - float(diff)
            if mask_dsts:
                for m, dst in mask_dsts.items():
                    diff = (k & m) - ((k - 1) & m)
                    if diff != 0:
                        w2_pos[dst] = w2_pos.get(dst, 0.0) + float(diff)
                        w2_neg[dst] = w2_neg.get(dst, 0.0) - float(diff)

            if w2_pos:
                self.add_unit({src_ch: 1.0, q16_ch: -16.0}, float(1 - k), w2_pos)
                self.add_unit({src_ch: 1.0, q16_ch: -16.0}, float(-k), w2_neg)

    def emit_update_running(self, running_ch: int, cond_ch: int, invert_cond: bool) -> None:
        """
        Update running_ch in {0, 1} in-place (2 ReLU units, weights in {-1, +1}, zero big-M):
          if not invert_cond: running <- running & cond       = ReLU(running + cond - 1)
          if invert_cond    : running <- running & (1 - cond) = ReLU(running - cond)
        """
        if not invert_cond:
            self.add_unit({running_ch: 1.0, cond_ch: 1.0}, -1.0, {running_ch: 1.0})
        else:
            self.add_unit({running_ch: 1.0, cond_ch: -1.0}, 0.0, {running_ch: 1.0})
        self.add_unit({running_ch: 1.0}, 0.0, {running_ch: -1.0})

    def build_expert(self, d_model: int) -> CompiledFFNExpert:
        n_hid = len(self.w1_rows)
        if n_hid == 0:
            return CompiledFFNExpert(d_model)
        W1 = torch.zeros(n_hid, d_model, dtype=torch.float32)
        b1 = torch.zeros(n_hid, dtype=torch.float32)
        W2 = torch.zeros(d_model, n_hid, dtype=torch.float32)
        b2 = torch.zeros(d_model, dtype=torch.float32)
        for i, (r1, bv, r2) in enumerate(zip(self.w1_rows, self.b1_vals, self.w2_rows)):
            for ch, val in r1.items():
                W1[i, ch] = val
            b1[i] = bv
            for ch, val in r2.items():
                W2[ch, i] = val
        return CompiledFFNExpert(d_model, W1=W1, b1=b1, W2=W2, b2=b2)


# -----------------------------------------------------------------------------
# Lightweight SSA LLVM IR Parser (handles Clang -O1 & hand-written LLVM IR)
# -----------------------------------------------------------------------------

@dataclass
class _IRInst:
    dst: Optional[str]
    op: str
    args: dict = field(default_factory=dict)
    raw: str = ""


@dataclass
class _IRBlock:
    label: str
    phis: List[_IRInst] = field(default_factory=list)
    insts: List[_IRInst] = field(default_factory=list)
    terminator: Optional[_IRInst] = None


@dataclass
class _IRFunc:
    name: str
    params: List[str]
    blocks: "OrderedDict[str, _IRBlock]"


def _parse_operand(tok: str) -> Operand:
    t = tok.strip()
    if t.startswith("%"):
        return ("reg", t)
    if t == "true":
        return ("const", 1)
    if t == "false":
        return ("const", 0)
    return ("const", int(t))


def _strip_ir_line(line: str) -> str:
    # Remove ';' comments
    if ";" in line:
        line = line.split(";", 1)[0]
    # Remove trailing metadata like `, !llvm.loop !4` or `, !dbg !12`
    line = re.sub(r",\s*![a-zA-Z0-9_.]+\s+![0-9]+", "", line)
    return line.strip()


def _parse_llvm_ir_module(ir_text: str) -> Dict[str, _IRFunc]:
    """Parse all `define` functions in textual LLVM IR into structured basic blocks."""
    funcs: Dict[str, _IRFunc] = OrderedDict()
    lines = ir_text.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        raw = _strip_ir_line(lines[i])
        m_def = re.match(r"^define\b.*?@([A-Za-z0-9_$.]+)\s*\(([^)]*)\).*?\{", raw)
        if not m_def:
            i += 1
            continue

        fname = m_def.group(1)
        param_str = m_def.group(2).strip()
        params: List[str] = []
        if param_str:
            for p_idx, part in enumerate(param_str.split(",")):
                m_reg = re.findall(r"%[A-Za-z0-9_$.]+", part)
                if m_reg:
                    params.append(m_reg[-1])
                else:
                    params.append(f"%{p_idx}")

        blocks: "OrderedDict[str, _IRBlock]" = OrderedDict()
        # Implicit unnamed entry block label in LLVM IR is `%len(params)`
        implicit_entry_label = f"%{len(params)}"
        cur_block: Optional[_IRBlock] = None

        i += 1
        while i < n:
            line = _strip_ir_line(lines[i])
            i += 1
            if not line:
                continue
            if line == "}":
                break

            # Explicit basic block label: `foo:` or `4:`
            m_lbl = re.match(r"^\"?([A-Za-z0-9_$.]+)\"?:$", line)
            if m_lbl:
                lbl = "%" + m_lbl.group(1)
                cur_block = _IRBlock(label=lbl)
                blocks[lbl] = cur_block
                continue

            if cur_block is None:
                cur_block = _IRBlock(label=implicit_entry_label)
                blocks[implicit_entry_label] = cur_block

            inst = _parse_ir_inst(line)
            if inst.op == "phi":
                cur_block.phis.append(inst)
            elif inst.op in ("br", "ret"):
                cur_block.terminator = inst
            else:
                cur_block.insts.append(inst)

        funcs[fname] = _IRFunc(name=fname, params=params, blocks=blocks)

    return funcs


def _parse_ir_inst(line: str) -> _IRInst:
    # ret i32 %x  or  ret i32 0
    m_ret = re.match(r"^ret\s+i\d+\s+([^\s,]+)$", line)
    if m_ret:
        return _IRInst(dst=None, op="ret", args={"val": _parse_operand(m_ret.group(1))}, raw=line)

    # Conditional branch: br i1 %cond, label %t, label %f
    m_brc = re.match(r"^br\s+i1\s+([^\s,]+)\s*,\s*label\s+(%[^\s,]+)\s*,\s*label\s+(%[^\s,]+)$", line)
    if m_brc:
        return _IRInst(
            dst=None,
            op="br",
            args={
                "cond": _parse_operand(m_brc.group(1)),
                "true_lbl": m_brc.group(2),
                "false_lbl": m_brc.group(3),
            },
            raw=line,
        )

    # Unconditional branch: br label %target
    m_bru = re.match(r"^br\s+label\s+(%[^\s,]+)$", line)
    if m_bru:
        return _IRInst(dst=None, op="br", args={"target": m_bru.group(1)}, raw=line)

    # Unassigned direct call: [tail|musttail|notail] call ... @callee(args...)
    m_ucall = re.match(r"^(?:(?:tail|musttail|notail)\s+)?call\b.*?@([A-Za-z0-9_$.]+)\s*\(([^)]*)\)", line)
    if m_ucall:
        callee = m_ucall.group(1)
        arg_str = m_ucall.group(2).strip()
        call_args: List[Operand] = []
        if arg_str:
            for part in arg_str.split(","):
                tok = part.strip().split()[-1]
                call_args.append(_parse_operand(tok))
        return _IRInst(dst=None, op="call", args={"callee": callee, "args": call_args}, raw=line)

    # Assignment: %dst = <rhs>
    m_eq = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", line)
    if not m_eq:
        raise ValueError(f"Unsupported LLVM IR instruction: {line}")
    dst, rhs = m_eq.group(1), m_eq.group(2).strip()

    # phi i32 [ %v1, %bb1 ], [ %v2, %bb2 ]
    if rhs.startswith("phi "):
        pairs = re.findall(r"\[\s*([^,\]]+)\s*,\s*(%[^\s\]]+)\s*\]", rhs)
        incoming = {bb: _parse_operand(val) for val, bb in pairs}
        return _IRInst(dst=dst, op="phi", args={"incoming": incoming}, raw=line)

    # icmp <pred> i32 %a, %b
    m_cmp = re.match(r"^icmp\s+([a-z]+)\s+i\d+\s+([^,]+),\s*(.+)$", rhs)
    if m_cmp:
        return _IRInst(
            dst=dst,
            op="icmp",
            args={
                "pred": m_cmp.group(1),
                "lhs": _parse_operand(m_cmp.group(2)),
                "rhs": _parse_operand(m_cmp.group(3)),
            },
            raw=line,
        )

    # select i1 %c, i32 %a, i32 %b
    m_sel = re.match(r"^select\s+i1\s+([^,]+),\s*i\d+\s+([^,]+),\s*i\d+\s+(.+)$", rhs)
    if m_sel:
        return _IRInst(
            dst=dst,
            op="select",
            args={
                "cond": _parse_operand(m_sel.group(1)),
                "t_val": _parse_operand(m_sel.group(2)),
                "f_val": _parse_operand(m_sel.group(3)),
            },
            raw=line,
        )

    # [tail|musttail] call ... i32 @rom_load(i32 [noundef] %addr) [#attr]
    m_call = re.match(r"^(?:(?:tail|musttail|notail)\s+)?call\b.*?@([A-Za-z0-9_$.]+)\s*\(([^)]*)\)", rhs)
    if m_call:
        callee = m_call.group(1)
        arg_str = m_call.group(2).strip()
        call_args: List[Operand] = []
        if arg_str:
            for part in arg_str.split(","):
                tok = part.strip().split()[-1]
                call_args.append(_parse_operand(tok))
        return _IRInst(dst=dst, op="call", args={"callee": callee, "args": call_args}, raw=line)

    # Binary arithmetic / bitwise ops: add, sub, mul, sdiv, udiv, srem, urem, and, shl, lshr, ashr
    m_bin = re.match(
        r"^(add|sub|mul|sdiv|udiv|srem|urem|and|shl|lshr|ashr)\s+(?:(?:nuw|nsw|exact)\s+)*i\d+\s+([^,]+),\s*(.+)$",
        rhs,
    )
    if m_bin:
        return _IRInst(
            dst=dst,
            op=m_bin.group(1),
            args={
                "lhs": _parse_operand(m_bin.group(2)),
                "rhs": _parse_operand(m_bin.group(3)),
            },
            raw=line,
        )

    # zext / sext / trunc (treat as identity on integer channel)
    m_cast = re.match(r"^(?:zext|sext|trunc)\s+(?:(?:nneg|nuw|nsw)\s+)*i\d+\s+([^\s]+)\s+to\s+i\d+$", rhs)
    if m_cast:
        return _IRInst(dst=dst, op="copy", args={"val": _parse_operand(m_cast.group(1))}, raw=line)

    raise ValueError(f"Unsupported LLVM IR RHS in `{line}`")


# =============================================================================
# Analytical Compiler: C / LLVM IR -> Inkling 2 Mini Looped Transformer
# =============================================================================

class InklingLoopedCompiler:
    """
    Analytical llvm2weights compiler targeting Inkling 2 Mini (`TML-d24-varloop-research`):
      - Prelude (6L)     : entry prologue, argument/constant setup, loop-entry guard, PHI init.
      - Middle Core (12L): 1x SHARED weights for the loop body + predicated `running`-flag
                           halt gating (so extra passes past convergence are exact no-ops!)
                           + KimiAttnResMerge separating immutable prelude args from carried PHIs.
      - Global NoPE Attn : mounts optional `.ikv` ROM cartridge for `@rom_load(addr)` inside loops.
      - Final Block (6L) : epilogue & output readout.

    Zero training, zero loop unrolling, zero Python control flow in forward().
    """

    def __init__(
        self,
        d_lang: int = 16,
        n_lang_experts: int = 4,
        top_k: int = 2,
        lang_hidden: int = 32,
        big_m: Optional[float] = None,
        rom_tag: float = 8.0,
        rom_tau: float = 0.02,
        div16_max_q: int = 31,
        div_max_val: float = 4096.0,
        seed: int = 0,
    ):
        self.d_lang = d_lang
        self.n_lang_experts = n_lang_experts
        self.top_k = top_k
        self.lang_hidden = lang_hidden
        self.big_m = big_m
        self.rom_tag = rom_tag
        self.rom_tau = rom_tau
        self.div16_max_q = div16_max_q
        self.div_max_val = div_max_val
        self.seed = seed

    def compile_c(
        self,
        c_source: str,
        func_name: Optional[str] = None,
        cartridge: Optional[IKVCartridge] = None,
        opt_level: str = "O1",
        clang_bin: Optional[str] = None,
    ) -> InklingLoopedTransformer:
        """
        Compile C source via freestanding `clang` (with `-fno-unroll-loops` and
        `-mllvm -replexitval=never` so Clang preserves loops as clean SSA PHIs)
        and analytically lower into an `InklingLoopedTransformer`.
        """
        from ikv_clang_driver import compile_c_to_ir

        emit = compile_c_to_ir(
            c_source,
            opt_level=opt_level,
            freestanding=True,
            extra_flags=["-fno-unroll-loops", "-mllvm", "-replexitval=never"],
            clang_bin=clang_bin,
        )
        model = self.compile_ir(emit.ir_text, func_name=func_name, cartridge=cartridge)
        model.program_meta["c_source"] = c_source
        model.program_meta["clang_bin"] = emit.clang_bin
        model.program_meta["clang_cmd"] = emit.command
        return model

    def compile_ir(
        self,
        ir_text: str,
        func_name: Optional[str] = None,
        cartridge: Optional[IKVCartridge] = None,
    ) -> InklingLoopedTransformer:
        """Analytically compile textual LLVM IR into an `InklingLoopedTransformer`."""
        funcs = _parse_llvm_ir_module(ir_text)
        if not funcs:
            raise ValueError("No `define` functions found in LLVM IR")
        if func_name is not None:
            if func_name not in funcs:
                raise KeyError(f"Function @{func_name} not found (available: {list(funcs.keys())})")
            fn = funcs[func_name]
        else:
            fn = next(iter(funcs.values()))

        # Identify CFG structure: entry block, optional single self-loop block, optional exit block
        block_list = list(fn.blocks.values())
        entry_blk = block_list[0]
        loop_blk: Optional[_IRBlock] = None
        exit_blk: Optional[_IRBlock] = None

        for blk in block_list:
            term = blk.terminator
            if term and term.op == "br":
                if "cond" in term.args:
                    if term.args["true_lbl"] == blk.label or term.args["false_lbl"] == blk.label:
                        loop_blk = blk
                        break
                elif term.args.get("target") == blk.label:
                    loop_blk = blk
                    break

        if loop_blk is not None:
            term = loop_blk.terminator
            assert term is not None and term.op == "br" and "cond" in term.args
            if term.args["true_lbl"] == loop_blk.label:
                exit_lbl = term.args["false_lbl"]
            else:
                exit_lbl = term.args["true_lbl"]
            exit_blk = fn.blocks[exit_lbl]
        else:
            exit_blk = block_list[-1]

        # Select big-M (65536 if non-constant mul is present, else 4096, unless overridden)
        has_var_mul = any(
            inst.op == "mul" and inst.args["lhs"][0] == "reg" and inst.args["rhs"][0] == "reg"
            for blk in block_list
            for inst in blk.insts
        )
        big_m = float(self.big_m) if self.big_m is not None else (65536.0 if has_var_mul else 4096.0)

        # Allocate residual-stream channels in [d_lang : d_model)
        next_ch = self.d_lang
        reg_map: Dict[str, int] = {}

        def alloc_ch(name: str) -> int:
            nonlocal next_ch
            ch = next_ch
            next_ch += 1
            reg_map[name] = ch
            return ch

        comp_mode_ch = alloc_ch("__comp_mode")
        one_ch = alloc_ch("__one")
        prelude_tag_ch = alloc_ch("__prelude_tag")
        has_msg_ch = alloc_ch("__has_msg")
        running_ch = alloc_ch("__running")
        out_channel = alloc_ch("__out")

        arg_channels: List[int] = []
        for p in fn.params:
            arg_channels.append(alloc_ch(p))

        # Immutable channels retained from h_prelude across all Middle Core passes
        immutable_chs: List[int] = [comp_mode_ch, one_ch] + list(arg_channels)
        carried_chs: List[int] = [running_ch]

        # Allocate channels for entry-block SSA temps (immutable if used in loop/exit)
        for inst in entry_blk.insts:
            if inst.dst is not None:
                ch = alloc_ch(inst.dst)
                immutable_chs.append(ch)

        # Allocate channels for loop PHIs (carried) and exit PHIs (carried via ret/exit_phi regs)
        phi_channels: Dict[str, int] = {}
        if loop_blk is not None:
            for phi in loop_blk.phis:
                assert phi.dst is not None
                ch = alloc_ch(phi.dst)
                phi_channels[phi.dst] = ch
                carried_chs.append(ch)

        exit_phi_channels: Dict[str, int] = {}
        if exit_blk is not None and exit_blk is not entry_blk:
            for phi in exit_blk.phis:
                assert phi.dst is not None
                ch = alloc_ch(phi.dst)
                exit_phi_channels[phi.dst] = ch
                carried_chs.append(ch)

        # Helper to resolve an Operand to (terms_dict, const_val)
        def op_to_linear(op: Operand) -> Tuple[Dict[int, float], float]:
            kind, val = op
            if kind == "const":
                return {}, float(val)
            assert isinstance(val, str)
            return {reg_map[val]: 1.0}, 0.0

        # Helper to emit a block's straight-line instructions into a list of _FFNLayerSpec
        def lower_insts(
            insts: List[_IRInst],
            layers: List[_FFNLayerSpec],
            ready_layer: Dict[str, int],
            max_layers: int,
            stage_name: str,
        ) -> int:
            """
            Lower a sequence of SSA instructions with ASAP scheduling into `layers`.
            Returns the earliest layer index after all emitted instructions finish.
            """
            # Per-stage CSE cache for radix-16 q16 decomposition: reg_name -> (q16_ch, q16_ready_layer)
            q16_cache: Dict[str, Tuple[int, int]] = {}

            def ensure_layer(idx: int) -> _FFNLayerSpec:
                if idx >= max_layers:
                    raise RuntimeError(
                        f"Program exceeds Inkling {stage_name} layer budget ({max_layers} layers) at layer {idx}"
                    )
                while len(layers) <= idx:
                    layers.append(_FFNLayerSpec(one_ch))
                return layers[idx]

            def op_ready(op: Operand) -> int:
                kind, val = op
                if kind == "const":
                    return 0
                assert isinstance(val, str)
                return ready_layer.get(val, 0)

            def get_or_emit_q16(reg_name: str) -> Tuple[int, int]:
                if reg_name in q16_cache:
                    return q16_cache[reg_name]
                src_ch = reg_map[reg_name]
                l_idx = ready_layer.get(reg_name, 0)
                q_ch = alloc_ch(f"__q16_{stage_name}_{reg_name}_{len(q16_cache)}")
                ensure_layer(l_idx).emit_div16_and_hi_bits(
                    src_ch=src_ch,
                    q_dst=q_ch,
                    hi_bit_dsts=None,
                    max_q=self.div16_max_q,
                )
                q16_cache[reg_name] = (q_ch, l_idx + 1)
                return q_ch, l_idx + 1

            # Pre-scan for `and`/`lshr`/`ashr` sharing the same source reg so they merge into 1 layer!
            # Group index -> insts that can share low-nibble staircase
            nibble_handled: set = set()
            nibble_groups: Dict[str, List[int]] = {}
            for idx_i, inst in enumerate(insts):
                if inst.op == "and" and inst.args["lhs"][0] == "reg" and inst.args["rhs"][0] == "const":
                    m_val = int(inst.args["rhs"][1])
                    if m_val in (1, 3, 7, 15):
                        nibble_groups.setdefault(str(inst.args["lhs"][1]), []).append(idx_i)
                elif inst.op in ("lshr", "ashr") and inst.args["lhs"][0] == "reg" and inst.args["rhs"][0] == "const":
                    sh = int(inst.args["rhs"][1])
                    if 1 <= sh <= 4:
                        nibble_groups.setdefault(str(inst.args["lhs"][1]), []).append(idx_i)

            max_finish = 0

            for idx_i, inst in enumerate(insts):
                if idx_i in nibble_handled:
                    continue
                assert inst.dst is not None
                if inst.dst not in reg_map:
                    alloc_ch(inst.dst)
                dst_ch = reg_map[inst.dst]

                # Handle grouped low-nibble bitmask/rshift on the same register in 1 shared layer
                if inst.op in ("and", "lshr", "ashr") and inst.args["lhs"][0] == "reg":
                    src_reg = str(inst.args["lhs"][1])
                    grp = nibble_groups.get(src_reg, [])
                    if idx_i in grp:
                        q_ch, q_rdy = get_or_emit_q16(src_reg)
                        src_ch = reg_map[src_reg]
                        rshift_dsts: Dict[int, int] = {}
                        mask_dsts: Dict[int, int] = {}
                        for gi in grp:
                            g_inst = insts[gi]
                            assert g_inst.dst is not None
                            if g_inst.dst not in reg_map:
                                alloc_ch(g_inst.dst)
                            g_ch = reg_map[g_inst.dst]
                            if g_inst.op == "and":
                                mask_dsts[int(g_inst.args["rhs"][1])] = g_ch
                            else:
                                rshift_dsts[int(g_inst.args["rhs"][1])] = g_ch
                            ready_layer[g_inst.dst] = q_rdy + 1
                            nibble_handled.add(gi)
                        ensure_layer(q_rdy).emit_low_nibble_ops(
                            src_ch=src_ch,
                            q16_ch=q_ch,
                            rshift_dsts=rshift_dsts,
                            mask_dsts=mask_dsts,
                        )
                        max_finish = max(max_finish, q_rdy + 1)
                        continue

                if inst.op == "copy":
                    val_op = inst.args["val"]
                    l_idx = op_ready(val_op)
                    t, c = op_to_linear(val_op)
                    ensure_layer(l_idx).emit_linear(dst_ch, t, c, overwrite=False)
                    ready_layer[inst.dst] = l_idx + 1
                    max_finish = max(max_finish, l_idx + 1)

                elif inst.op in ("add", "sub"):
                    lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                    l_idx = max(op_ready(lhs), op_ready(rhs))
                    lt, lc = op_to_linear(lhs)
                    rt, rc = op_to_linear(rhs)
                    sign = 1.0 if inst.op == "add" else -1.0
                    terms = dict(lt)
                    for ch, v in rt.items():
                        terms[ch] = terms.get(ch, 0.0) + sign * v
                        if terms[ch] == 0.0:
                            del terms[ch]
                    ensure_layer(l_idx).emit_linear(dst_ch, terms, lc + sign * rc, overwrite=False)
                    ready_layer[inst.dst] = l_idx + 1
                    max_finish = max(max_finish, l_idx + 1)

                elif inst.op == "shl":
                    lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                    assert rhs[0] == "const", "Dynamic shl shift amount not supported"
                    scale = float(1 << int(rhs[1]))
                    l_idx = op_ready(lhs)
                    lt, lc = op_to_linear(lhs)
                    terms = {ch: v * scale for ch, v in lt.items()}
                    ensure_layer(l_idx).emit_linear(dst_ch, terms, lc * scale, overwrite=False)
                    ready_layer[inst.dst] = l_idx + 1
                    max_finish = max(max_finish, l_idx + 1)

                elif inst.op == "mul":
                    lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                    l_idx = max(op_ready(lhs), op_ready(rhs))
                    if lhs[0] == "const" or rhs[0] == "const":
                        if lhs[0] == "const":
                            c_val = float(lhs[1])
                            vt, vc = op_to_linear(rhs)
                        else:
                            c_val = float(rhs[1])
                            vt, vc = op_to_linear(lhs)
                        terms = {ch: v * c_val for ch, v in vt.items()}
                        ensure_layer(l_idx).emit_linear(dst_ch, terms, vc * c_val, overwrite=False)
                        ready_layer[inst.dst] = l_idx + 1
                        max_finish = max(max_finish, l_idx + 1)
                    else:
                        # General var * var exact multiplication:
                        # 1) lo = min(a, b), hi = max(a, b) (automatically decomposes smaller operand!)
                        # 2) radix-16 high nibble + bits 4..7 of lo (0 <= lo <= 255)
                        # 3) low nibble bits 0..3 of lo
                        # 4) dst = sum_{k=0..7} 2^k * (bit_k * hi)
                        a_ch = reg_map[str(lhs[1])]
                        b_ch = reg_map[str(rhs[1])]
                        lo_ch = alloc_ch(f"__mul_lo_{inst.dst}")
                        hi_ch = alloc_ch(f"__mul_hi_{inst.dst}")
                        q_ch = alloc_ch(f"__mul_q16_{inst.dst}")
                        bit_chs = [alloc_ch(f"__mul_b{k}_{inst.dst}") for k in range(8)]

                        ensure_layer(l_idx).emit_minmax(lo_ch, hi_ch, a_ch, b_ch)
                        ensure_layer(l_idx + 1).emit_div16_and_hi_bits(
                            src_ch=lo_ch,
                            q_dst=q_ch,
                            hi_bit_dsts=bit_chs[4:8],
                            max_q=15,
                        )
                        ensure_layer(l_idx + 2).emit_low_nibble_ops(
                            src_ch=lo_ch,
                            q16_ch=q_ch,
                            bit_dsts={j: bit_chs[j] for j in range(4)},
                        )
                        lay_acc = ensure_layer(l_idx + 3)
                        mul_run_gate = running_ch if stage_name.startswith("Middle") else None
                        for k in range(8):
                            lay_acc.emit_gated_nonneg(
                                dst=dst_ch,
                                cond_ch=bit_chs[k],
                                terms={hi_ch: 1.0},
                                const=0.0,
                                big_m=big_m,
                                out_scale=float(1 << k),
                                cond2_ch=mul_run_gate,
                            )
                        ready_layer[inst.dst] = l_idx + 4
                        max_finish = max(max_finish, l_idx + 4)

                elif inst.op in ("sdiv", "udiv", "srem", "urem"):
                    lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                    l_idx = max(op_ready(lhs), op_ready(rhs))
                    assert lhs[0] == "reg", "Constant dividend in div/rem not expected"
                    a_ch = reg_map[str(lhs[1])]

                    # Fast path: power-of-2 constant divisor
                    if rhs[0] == "const":
                        d_val = int(rhs[1])
                        if d_val in (2, 4, 8, 16):
                            sh = int(math.log2(d_val))
                            q_ch, q_rdy = get_or_emit_q16(str(lhs[1]))
                            if inst.op in ("sdiv", "udiv"):
                                ensure_layer(q_rdy).emit_low_nibble_ops(
                                    src_ch=a_ch, q16_ch=q_ch, rshift_dsts={sh: dst_ch}
                                )
                            else:
                                ensure_layer(q_rdy).emit_low_nibble_ops(
                                    src_ch=a_ch, q16_ch=q_ch, mask_dsts={d_val - 1: dst_ch}
                                )
                            ready_layer[inst.dst] = q_rdy + 1
                            max_finish = max(max_finish, q_rdy + 1)
                            continue

                    # General 12-bit radix-16 restoring division/remainder (7 layers, 0 <= a < 4096, b >= 1):
                    # Layer +0: copy rem <- a; precompute clamped multiples w2=min(256*b, M_div), w1=min(16*b, M_div), w0=b
                    # Layers +1..+6: 3 radix-16 nibble steps (s = 2, 1, 0), 2 layers per nibble (15 parallel flags + 15 gated subs)
                    b_ch = reg_map[str(rhs[1])]
                    m_div = float(self.div_max_val)
                    rem_ch = dst_ch if inst.op in ("srem", "urem") else alloc_ch(f"__div_rem_{inst.dst}")
                    quot_ch = dst_ch if inst.op in ("sdiv", "udiv") else None
                    w2_ch = alloc_ch(f"__div_w2_{inst.dst}")
                    w1_ch = alloc_ch(f"__div_w1_{inst.dst}")

                    l0 = ensure_layer(l_idx)
                    l0.emit_linear(rem_ch, {a_ch: 1.0}, 0.0, overwrite=False)
                    l0.emit_clamp_upper(w2_ch, b_ch, 256.0, m_div)
                    l0.emit_clamp_upper(w1_ch, b_ch, 16.0, m_div)

                    cur_l = l_idx + 1
                    nibble_specs = [(2, w2_ch, 256.0), (1, w1_ch, 16.0), (0, b_ch, 1.0)]
                    for step_idx, w_ch, q_weight in nibble_specs:
                        flag_chs = [alloc_ch(f"__div_f{step_idx}_{m}_{inst.dst}") for m in range(1, 16)]
                        lay_cmp = ensure_layer(cur_l)
                        lay_sub = ensure_layer(cur_l + 1)
                        for m_i, f_ch in enumerate(flag_chs, start=1):
                            # f_m = 1[rem >= m * w_s]
                            lay_cmp.emit_cmp(
                                dst=f_ch,
                                pred="sge",
                                lhs_terms={rem_ch: 1.0},
                                lhs_const=0.0,
                                rhs_terms={w_ch: float(m_i)},
                                rhs_const=0.0,
                            )
                            # rem -= f_m * w_s   (1 ReLU unit since w_s >= 0 and w_s <= m_div)
                            lay_sub.emit_gated_nonneg(
                                dst=rem_ch,
                                cond_ch=f_ch,
                                terms={w_ch: 1.0},
                                const=0.0,
                                big_m=m_div,
                                out_scale=-1.0,
                            )
                            if quot_ch is not None:
                                lay_sub.add_unit({f_ch: 1.0}, 0.0, {quot_ch: q_weight})
                        cur_l += 2

                    ready_layer[inst.dst] = cur_l
                    max_finish = max(max_finish, cur_l)

                elif inst.op == "icmp":
                    lhs, rhs = inst.args["lhs"], inst.args["rhs"]
                    l_idx = max(op_ready(lhs), op_ready(rhs))
                    lt, lc = op_to_linear(lhs)
                    rt, rc = op_to_linear(rhs)
                    ensure_layer(l_idx).emit_cmp(dst_ch, inst.args["pred"], lt, lc, rt, rc)
                    ready_layer[inst.dst] = l_idx + 1
                    max_finish = max(max_finish, l_idx + 1)

                elif inst.op == "select":
                    cond_op = inst.args["cond"]
                    t_op = inst.args["t_val"]
                    f_op = inst.args["f_val"]
                    l_idx = max(op_ready(cond_op), op_ready(t_op), op_ready(f_op))
                    assert cond_op[0] == "reg"
                    cond_ch = reg_map[str(cond_op[1])]
                    tt, tc = op_to_linear(t_op)
                    ft, fc = op_to_linear(f_op)
                    # dst = f_val + cond * (t_val - f_val)
                    lay = ensure_layer(l_idx)
                    lay.emit_linear(dst_ch, ft, fc, overwrite=False)
                    diff_t = dict(tt)
                    for ch, v in ft.items():
                        diff_t[ch] = diff_t.get(ch, 0.0) - v
                        if diff_t[ch] == 0.0:
                            del diff_t[ch]
                    lay.emit_gated_delta(dst_ch, cond_ch, diff_t, tc - fc, big_m)
                    ready_layer[inst.dst] = l_idx + 1
                    max_finish = max(max_finish, l_idx + 1)

                elif inst.op == "call":
                    callee = inst.args["callee"]
                    if callee not in ("rom_load", "load", "ikv_load"):
                        raise ValueError(f"Unsupported external call @{callee} (supported: @rom_load)")
                    addr_op = inst.args["args"][0]
                    assert addr_op[0] == "reg", "@rom_load requires a register address"
                    addr_reg = str(addr_op[1])
                    l_idx = op_ready(addr_op)
                    lay = ensure_layer(l_idx)
                    if lay.rom_load is not None:
                        l_idx += 1
                        lay = ensure_layer(l_idx)
                    # GlobalNoPEAttention runs BEFORE MoE in layer l_idx, so dst_ch is ready in layer l_idx!
                    lay.rom_load = (reg_map[addr_reg], dst_ch)
                    ready_layer[inst.dst] = l_idx
                    max_finish = max(max_finish, l_idx + 1)

                else:
                    raise ValueError(f"Unsupported IR op in lowering: {inst.op}")

            return max_finish

        # =====================================================================
        # Stage 1: Prelude (6L) — entry block + PHI init + exit_phi init + running guard
        # =====================================================================
        prelude_specs: List[_FFNLayerSpec] = []
        prelude_ready: Dict[str, int] = {p: 0 for p in fn.params}
        p_end = lower_insts(entry_blk.insts, prelude_specs, prelude_ready, PRELUDE_LAYERS, "Prelude")

        def ensure_prelude(idx: int) -> _FFNLayerSpec:
            if idx >= PRELUDE_LAYERS:
                raise RuntimeError(f"Prelude exceeded {PRELUDE_LAYERS} layers")
            while len(prelude_specs) <= idx:
                prelude_specs.append(_FFNLayerSpec(one_ch))
            return prelude_specs[idx]

        init_l = p_end
        if loop_blk is not None:
            # Initialize loop PHI registers from entry incoming operands
            for phi in loop_blk.phis:
                assert phi.dst is not None
                init_op = phi.args["incoming"][entry_blk.label]
                t, c = op_to_linear(init_op)
                ensure_prelude(init_l).emit_linear(phi_channels[phi.dst], t, c, overwrite=False)

            # Initialize exit PHI registers from entry incoming operands (handles 0-trip loop!)
            assert exit_blk is not None
            for phi in exit_blk.phis:
                assert phi.dst is not None
                if entry_blk.label in phi.args["incoming"]:
                    init_op = phi.args["incoming"][entry_blk.label]
                    t, c = op_to_linear(init_op)
                    ensure_prelude(init_l).emit_linear(exit_phi_channels[phi.dst], t, c, overwrite=False)

            # Set running_ch from entry branch condition
            e_term = entry_blk.terminator
            assert e_term is not None and e_term.op == "br"
            if "cond" in e_term.args:
                c_op = e_term.args["cond"]
                assert c_op[0] == "reg"
                c_ch = reg_map[str(c_op[1])]
                if e_term.args["true_lbl"] == loop_blk.label:
                    # Enter loop when cond == 1
                    ensure_prelude(init_l).emit_linear(running_ch, {c_ch: 1.0}, 0.0, overwrite=False)
                else:
                    # Enter loop when cond == 0 (e.g., br i1 %lt1, label %exit, label %loop)
                    ensure_prelude(init_l).emit_linear(running_ch, {c_ch: -1.0, one_ch: 1.0}, 0.0, overwrite=False)
            else:
                # Unconditional jump into loop -> running = 1
                ensure_prelude(init_l).emit_linear(running_ch, {one_ch: 1.0}, 0.0, overwrite=False)

        # =====================================================================
        # Stage 2: Middle Core (12L, 1x shared weights) — loop body + halt-gated PHI updates
        # =====================================================================
        middle_specs: List[_FFNLayerSpec] = []
        if loop_blk is not None:
            middle_ready: Dict[str, int] = {p: 0 for p in fn.params}
            for inst in entry_blk.insts:
                if inst.dst is not None:
                    middle_ready[inst.dst] = 0
            for phi in loop_blk.phis:
                assert phi.dst is not None
                middle_ready[phi.dst] = 0

            m_end = lower_insts(loop_blk.insts, middle_specs, middle_ready, MIDDLE_LAYERS, "Middle Core")

            if m_end >= MIDDLE_LAYERS:
                raise RuntimeError(
                    f"Middle Core exceeded {MIDDLE_LAYERS} layers (needed {m_end + 1} with predicated update)"
                )
            while len(middle_specs) <= m_end:
                middle_specs.append(_FFNLayerSpec(one_ch))
            upd_layer = middle_specs[m_end]

            # Predicated update for every loop PHI register: phi <- running ? back_val : phi
            for phi in loop_blk.phis:
                assert phi.dst is not None
                p_ch = phi_channels[phi.dst]
                back_op = phi.args["incoming"][loop_blk.label]
                bt, bc = op_to_linear(back_op)
                delta_t = dict(bt)
                delta_t[p_ch] = delta_t.get(p_ch, 0.0) - 1.0
                if delta_t[p_ch] == 0.0:
                    del delta_t[p_ch]
                upd_layer.emit_gated_delta(p_ch, running_ch, delta_t, bc, big_m)

            # Predicated update for every exit PHI register: exit_phi <- running ? loop_val : exit_phi
            assert exit_blk is not None
            for phi in exit_blk.phis:
                assert phi.dst is not None
                if loop_blk.label in phi.args["incoming"]:
                    ep_ch = exit_phi_channels[phi.dst]
                    lv_op = phi.args["incoming"][loop_blk.label]
                    lt, lc = op_to_linear(lv_op)
                    delta_t = dict(lt)
                    delta_t[ep_ch] = delta_t.get(ep_ch, 0.0) - 1.0
                    if delta_t[ep_ch] == 0.0:
                        del delta_t[ep_ch]
                    upd_layer.emit_gated_delta(ep_ch, running_ch, delta_t, lc, big_m)

            # Update running_ch from loop backedge branch condition (zero big-M!)
            l_term = loop_blk.terminator
            assert l_term is not None and l_term.op == "br" and "cond" in l_term.args
            lc_op = l_term.args["cond"]
            assert lc_op[0] == "reg"
            lc_ch = reg_map[str(lc_op[1])]
            invert = l_term.args["false_lbl"] == loop_blk.label
            upd_layer.emit_update_running(running_ch, lc_ch, invert_cond=invert)

        # =====================================================================
        # Stage 3: Final Block (6L) — exit block instructions + output readout
        # =====================================================================
        final_specs: List[_FFNLayerSpec] = []
        assert exit_blk is not None
        final_ready: Dict[str, int] = {k: 0 for k in reg_map}
        f_end = lower_insts(exit_blk.insts, final_specs, final_ready, FINAL_LAYERS, "Final Block")
        ret_term = exit_blk.terminator
        assert ret_term is not None and ret_term.op == "ret"
        ret_op = ret_term.args["val"]
        ret_l = f_end
        if ret_l >= FINAL_LAYERS:
            raise RuntimeError(f"Final Block exceeded {FINAL_LAYERS} layers")
        while len(final_specs) <= ret_l:
            final_specs.append(_FFNLayerSpec(one_ch))
        rt, rc = op_to_linear(ret_op)
        final_specs[ret_l].emit_linear(out_channel, rt, rc, overwrite=True)

        # =====================================================================
        # Materialize full 24-layer Inkling 2 Mini model
        # =====================================================================
        d_model = next_ch

        def materialize_stage(
            specs: List[_FFNLayerSpec],
            n_layers: int,
            seed_offset: int,
        ) -> List[InklingTransformerBlock]:
            blocks: List[InklingTransformerBlock] = []
            for idx in range(n_layers):
                spec = specs[idx] if idx < len(specs) else None
                rom_addr = spec.rom_load[0] if (spec is not None and spec.rom_load is not None) else None
                rom_dst = spec.rom_load[1] if (spec is not None and spec.rom_load is not None) else None
                attn = GlobalNoPEAttention(
                    d_model=d_model,
                    d_lang=self.d_lang,
                    n_lang_heads=max(1, min(2, self.d_lang)) if self.d_lang > 0 else 1,
                    rom_addr_ch=rom_addr,
                    rom_dst_ch=rom_dst,
                    one_ch=one_ch if rom_addr is not None else None,
                    comp_mode_ch=comp_mode_ch if rom_addr is not None else None,
                    rom_tag=self.rom_tag,
                    rom_tau=self.rom_tau,
                    seed=self.seed + seed_offset + idx,
                )
                expert = spec.build_expert(d_model) if spec is not None else CompiledFFNExpert(d_model)
                moe = InklingMoELayer(
                    d_model=d_model,
                    d_lang=self.d_lang,
                    comp_mode_ch=comp_mode_ch,
                    compiled_expert=expert,
                    n_lang_experts=self.n_lang_experts,
                    top_k=self.top_k,
                    lang_hidden=self.lang_hidden,
                    seed=self.seed + seed_offset + idx,
                    mount_compiled=True,
                )
                blocks.append(InklingTransformerBlock(attn, moe))
            return blocks

        prelude_blocks = materialize_stage(prelude_specs, PRELUDE_LAYERS, 0)
        middle_blocks = materialize_stage(middle_specs, MIDDLE_LAYERS, 100)
        final_blocks = materialize_stage(final_specs, FINAL_LAYERS, 200)

        attnres = KimiAttnResMerge(
            d_model=d_model,
            d_lang=self.d_lang,
            prelude_tag_ch=prelude_tag_ch,
            has_msg_ch=has_msg_ch,
            immutable_chs=immutable_chs,
            carried_chs=carried_chs,
            comp_mode_ch=comp_mode_ch,
        )

        meta = {
            "func_name": fn.name,
            "ir_text": ir_text,
            "has_loop": loop_blk is not None,
            "big_m": big_m,
            "d_model": d_model,
            "d_lang": self.d_lang,
            "d_comp": d_model - self.d_lang,
            "prelude_used": len(prelude_specs),
            "middle_used": len(middle_specs),
            "final_used": len(final_specs),
        }

        return InklingLoopedTransformer(
            d_model=d_model,
            d_lang=self.d_lang,
            prelude_blocks=prelude_blocks,
            middle_blocks=middle_blocks,
            final_blocks=final_blocks,
            attnres_merge=attnres,
            reg_map=reg_map,
            arg_channels=arg_channels,
            out_channel=out_channel,
            comp_mode_ch=comp_mode_ch,
            one_ch=one_ch,
            prelude_tag_ch=prelude_tag_ch,
            has_msg_ch=has_msg_ch,
            running_ch=running_ch,
            cartridge=cartridge,
            program_meta=meta,
        )


# =============================================================================
# NVFP4-Native Bit-Sliced ALU (100% E2M1-Exact, Zero Big-M Constants)
# =============================================================================

class NVFP4NativeBitSlicedALU(nn.Module):
    """
    Proof-of-concept NVFP4-native (E2M1) bit-sliced ALU built from `CompiledFFNExpert` layers.

    Every single weight, bias, and intermediate activation lies strictly on the exact E2M1 grid
    {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} (specifically weights/biases in {-2, -1, 0, +1, +2},
    activations in {-2, -1, 0, 1, 2, 3}) with ZERO big-M constants:
      - 1-bit AND(a, b) = ReLU(a + b - 1)
      - 1-bit XOR(a, b) = ReLU(a - b) + ReLU(b - a)
      - 1-bit Full Adder (s = a + b + c_in):
          COUT = ReLU(s - 1) - ReLU(s - 2)
          SUM  = ReLU(s) - 2*ReLU(s - 1) + 2*ReLU(s - 2)

    Stays 100% bit-exact across all 256 (a, b) in [0..15] x [0..15] pairs after genuine
    `quantize_nvfp4(...)` (block_size=16, E2M1 values, E4M3 block scale).
    """

    def __init__(self, width: int = 4):
        super().__init__()
        self.width = width
        # Channel layout for bitwise ops (XOR / AND): [a0..a_{w-1}, b0..b_{w-1}, out0..out_{w-1}]
        self.d_bitwise = 3 * width

        # 4-bit bitwise AND expert (1 layer, w hidden units)
        W1_and = torch.zeros(width, self.d_bitwise)
        b1_and = torch.full((width,), -1.0)
        W2_and = torch.zeros(self.d_bitwise, width)
        for i in range(width):
            W1_and[i, i] = 1.0
            W1_and[i, width + i] = 1.0
            W2_and[2 * width + i, i] = 1.0
        self.and_expert = CompiledFFNExpert(self.d_bitwise, W1_and, b1_and, W2_and, torch.zeros(self.d_bitwise))

        # 4-bit bitwise XOR expert (1 layer, 2*w hidden units)
        W1_xor = torch.zeros(2 * width, self.d_bitwise)
        b1_xor = torch.zeros(2 * width)
        W2_xor = torch.zeros(self.d_bitwise, 2 * width)
        for i in range(width):
            W1_xor[2 * i, i] = 1.0
            W1_xor[2 * i, width + i] = -1.0
            W2_xor[2 * width + i, 2 * i] = 1.0

            W1_xor[2 * i + 1, i] = -1.0
            W1_xor[2 * i + 1, width + i] = 1.0
            W2_xor[2 * width + i, 2 * i + 1] = 1.0
        self.xor_expert = CompiledFFNExpert(self.d_bitwise, W1_xor, b1_xor, W2_xor, torch.zeros(self.d_bitwise))

        # 4-bit ripple-carry ADD: `width` stacked 1-bit Full Adder layers
        # Channel layout: [a0..a_{w-1}, b0..b_{w-1}, s0..s_{w-1}, c0..c_w]
        self.d_add = 3 * width + (width + 1)
        fa_layers: List[CompiledFFNExpert] = []
        for bit in range(width):
            a_ch = bit
            b_ch = width + bit
            s_ch = 2 * width + bit
            cin_ch = 3 * width + bit
            cout_ch = 3 * width + bit + 1

            W1 = torch.zeros(3, self.d_add)
            b1 = torch.tensor([0.0, -1.0, -2.0], dtype=torch.float32)
            W2 = torch.zeros(self.d_add, 3)

            for r in range(3):
                W1[r, a_ch] = 1.0
                W1[r, b_ch] = 1.0
                W1[r, cin_ch] = 1.0

            # SUM = ReLU(s) - 2*ReLU(s - 1) + 2*ReLU(s - 2)
            W2[s_ch, 0] = 1.0
            W2[s_ch, 1] = -2.0
            W2[s_ch, 2] = 2.0
            # COUT = ReLU(s - 1) - ReLU(s - 2)
            W2[cout_ch, 1] = 1.0
            W2[cout_ch, 2] = -1.0

            fa_layers.append(CompiledFFNExpert(self.d_add, W1, b1, W2, torch.zeros(self.d_add)))
        self.add_layers = nn.ModuleList(fa_layers)

    @staticmethod
    def _int_to_bits(val: int, width: int) -> List[float]:
        return [float((val >> i) & 1) for i in range(width)]

    @staticmethod
    def _bits_to_int(bits: torch.Tensor) -> int:
        res = 0
        for i, v in enumerate(bits.tolist()):
            res |= (int(round(v)) & 1) << i
        return res

    def and4(self, a: int, b: int, precision: str = "nvfp4") -> int:
        x = torch.zeros(1, 1, self.d_bitwise, dtype=torch.float32)
        x[0, 0, : self.width] = torch.tensor(self._int_to_bits(a, self.width))
        x[0, 0, self.width : 2 * self.width] = torch.tensor(self._int_to_bits(b, self.width))
        with torch.no_grad():
            y = x + self.and_expert(x, precision=precision)
        return self._bits_to_int(y[0, 0, 2 * self.width : 3 * self.width])

    def xor4(self, a: int, b: int, precision: str = "nvfp4") -> int:
        x = torch.zeros(1, 1, self.d_bitwise, dtype=torch.float32)
        x[0, 0, : self.width] = torch.tensor(self._int_to_bits(a, self.width))
        x[0, 0, self.width : 2 * self.width] = torch.tensor(self._int_to_bits(b, self.width))
        with torch.no_grad():
            y = x + self.xor_expert(x, precision=precision)
        return self._bits_to_int(y[0, 0, 2 * self.width : 3 * self.width])

    def add4(self, a: int, b: int, c_in: int = 0, precision: str = "nvfp4") -> Tuple[int, int]:
        """Return (sum_4bit, carry_out) via 4-layer ripple-carry Full Adder under `precision`."""
        x = torch.zeros(1, 1, self.d_add, dtype=torch.float32)
        x[0, 0, : self.width] = torch.tensor(self._int_to_bits(a, self.width))
        x[0, 0, self.width : 2 * self.width] = torch.tensor(self._int_to_bits(b, self.width))
        x[0, 0, 3 * self.width] = float(c_in & 1)
        with torch.no_grad():
            h = x
            for layer in self.add_layers:
                h = h + layer(h, precision=precision)
        sum4 = self._bits_to_int(h[0, 0, 2 * self.width : 3 * self.width])
        cout = int(round(h[0, 0, 3 * self.width + self.width].item()))
        return sum4, cout

    def verify_e2m1_exact(self) -> dict:
        """Verify every parameter is strictly on the E2M1 grid with zero big-M and zero NVFP4 quantization error."""
        allowed = set(E2M1_MAGNITUDES)
        max_abs = 0.0
        total_params = 0
        all_on_grid = True
        all_nvfp4_exact = True

        for p in self.parameters():
            if p.numel() == 0:
                continue
            total_params += p.numel()
            max_abs = max(max_abs, float(p.abs().max().item()))
            mags = set(p.abs().reshape(-1).tolist())
            if not mags.issubset(allowed):
                all_on_grid = False
            if not torch.equal(p.data, quantize_nvfp4(p.data)):
                all_nvfp4_exact = False

        return {
            "total_params": total_params,
            "max_abs_weight": max_abs,
            "all_weights_on_e2m1_grid": all_on_grid,
            "all_params_nvfp4_bit_exact": all_nvfp4_exact,
        }


# ──────────────────────────────────────────────────────────────────────────────
# BPE X-Ray Vision ABI: ReLU Decimal Digit Extractor + Post-Final-RMSNorm Writer
# ──────────────────────────────────────────────────────────────────────────────

def relu_step(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Exact integer step indicator: 1 iff integer x >= threshold, else 0 (pure ReLU)."""
    return torch.relu(x - (threshold - 1.0)) - torch.relu(x - threshold)


def relu_eq_int(x: torch.Tensor, k: int) -> torch.Tensor:
    """Exact integer equality indicator: 1 iff integer x == k, else 0 (pure ReLU)."""
    return relu_step(x, float(k)) - relu_step(x, float(k + 1))


class ReLUDecimalDigitExtractor(nn.Module):
    """
    Pure tensor/ReLU decimal digit extractor for integers n in [0, 999]
    (zero Python str(n), zero division — BPE X-Ray Vision staircase recipe).

    Produces exact integer digits (d_hundreds, d_tens, d_ones) AND exact
    10-way one-hot selectors (oh_hundreds, oh_tens, oh_ones) purely from ReLUs.
    """

    def forward(self, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_hundreds = torch.zeros_like(n)
        for c in range(1, 10):
            d_hundreds = d_hundreds + relu_step(n, float(100 * c))
        rem = n - 100.0 * d_hundreds

        d_tens = torch.zeros_like(n)
        for c in range(1, 10):
            d_tens = d_tens + relu_step(rem, float(10 * c))
        d_ones = rem - 10.0 * d_tens
        return d_hundreds, d_tens, d_ones

    def one_hot_digits(self, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_h, d_t, d_o = self.forward(n)
        oh_h = torch.stack([relu_eq_int(d_h, k) for k in range(10)], dim=-1)
        oh_t = torch.stack([relu_eq_int(d_t, k) for k in range(10)], dim=-1)
        oh_o = torch.stack([relu_eq_int(d_o, k) for k in range(10)], dim=-1)
        return oh_h, oh_t, oh_o


class PostNormLogitWriter(nn.Module):
    """
    BPE X-Ray Vision post-final-RMSNorm `lm_head` write-direction ABI.

    Attaches AFTER the model's final RMSNorm and BEFORE a frozen `lm_head` [V, d_lang]:
      - Requires ZERO modifications to pretrained transformer layers or `lm_head`.
      - Requires ZERO reserved residual dimensions inside `lm_head`.
      - When `trigger == 0` (ordinary prose), returns `h_post_norm` untouched
        (bit-identical logits: max_logit_diff == 0.0).
      - When `trigger == 1`, converts a compiled VM integer register (0..999)
        via `ReLUDecimalDigitExtractor` and adds `gamma * W_write[digit_tok]`
        directly into `h_post_norm` so `lm_head` argmax emits the exact decimal token.

    Solves `W_write[t]` analytically against frozen `lm_head` via whitened ridge
    projection `(L^T L + lambda I)^{-1} L^T (e_t - 1/V)` normalized to unit L2,
    strictly beating naive raw `lm_head[t]` injection on anisotropic vocab matrices.
    """

    def __init__(
        self,
        lm_head_weight: torch.Tensor,
        digit_token_ids: Sequence[int],
        gamma: float = 12.0,
        ridge: float = 1e-2,
        method: str = "ridge",
        syscall_trap_token_id: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert len(digit_token_ids) == 10, "Need 10 token IDs for digits '0'..'9'"
        V, d_lang = lm_head_weight.shape
        self.vocab_size = V
        self.d_lang = d_lang
        self.gamma = float(gamma)
        self.digit_token_ids = list(digit_token_ids)
        self.syscall_trap_token_id = syscall_trap_token_id
        self.extractor = ReLUDecimalDigitExtractor()

        L = lm_head_weight.detach().float()  # [V, d_lang]
        L_mean = L.mean(dim=0, keepdim=True)
        L_c = L - L_mean

        if method == "ridge":
            # Solve (L_c^T L_c + ridge * I) w_t = L_c[t]^T  (whitened margin-optimal direction!)
            gram = L_c.T @ L_c + ridge * torch.eye(d_lang, dtype=torch.float32)
            rhs = L_c[self.digit_token_ids].T  # [d_lang, 10]
            W = torch.linalg.solve(gram, rhs).T  # [10, d_lang]
        elif method == "naive":
            # Raw lm_head row (for A/B ablation against whitened ridge)
            W = L[self.digit_token_ids].clone()
        else:
            raise ValueError(f"Unknown method: {method}")

        W = W / (W.norm(dim=-1, keepdim=True) + 1e-12)
        self.register_buffer("w_write", W)  # [10, d_lang]

        if syscall_trap_token_id is not None:
            if not (0 <= int(syscall_trap_token_id) < V):
                raise ValueError(
                    f"syscall_trap_token_id {syscall_trap_token_id} out of range [0, {V - 1}]"
                )
            if method == "ridge":
                w_trap = torch.linalg.solve(gram, L_c[int(syscall_trap_token_id)])  # [d_lang]
            else:
                w_trap = L[int(syscall_trap_token_id)].clone()
            w_trap = w_trap / (w_trap.norm() + 1e-12)
            self.register_buffer("w_syscall_trap", w_trap)
        else:
            self.register_buffer("w_syscall_trap", torch.zeros(d_lang, dtype=torch.float32))

    def write_trap_hidden(
        self,
        h_post_norm: torch.Tensor,
        trapped: torch.Tensor,
        precision: str = "fp32",
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Return modified post-norm hidden state `[..., d_lang]` for `<|SYSCALL_TRAP|>`.
        When `trapped == 0`, returns `h_post_norm` untouched (bit-identical bypass).
        """
        if self.syscall_trap_token_id is None:
            raise ValueError("PostNormLogitWriter was initialized without syscall_trap_token_id")
        if float(trapped.abs().max().item()) == 0.0:
            return h_post_norm
        g = self.gamma if gamma is None else float(gamma)
        w_q = quantize_tensor(self.w_syscall_trap, precision)
        return h_post_norm + trapped.unsqueeze(-1) * (w_q * g)

    def emit_trap_token_via_lm_head(
        self,
        h_post_norm: torch.Tensor,
        lm_head_weight: torch.Tensor,
        trapped: torch.Tensor,
        precision: str = "fp32",
        gamma: Optional[float] = None,
    ) -> int:
        """
        Project post-norm hidden state (with `trapped`-gated `<|SYSCALL_TRAP|>` write)
        through frozen `lm_head` and return argmax token ID (`200059` when trapped == 1).
        """
        L_q = quantize_tensor(lm_head_weight, precision)
        h_mod = self.write_trap_hidden(h_post_norm, trapped, precision=precision, gamma=gamma)
        logits = quantize_tensor(h_mod, precision) @ L_q.T
        return int(logits.argmax(dim=-1).item())

    def write_digit_hidden(
        self,
        h_post_norm: torch.Tensor,
        vm_int: torch.Tensor,
        digit_pos: int,
        trigger: torch.Tensor,
        precision: str = "fp32",
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Return modified post-norm hidden state `[..., d_lang]`.
        `digit_pos`: 0 = hundreds, 1 = tens, 2 = ones.
        `trigger`: scalar/broadcastable {0, 1} gate (0 => bit-identical bypass).
        """
        if float(trigger.abs().max().item()) == 0.0:
            return h_post_norm  # exact zero-overhead bypass -> bit-identical logits

        g = self.gamma if gamma is None else float(gamma)
        oh_h, oh_t, oh_o = self.extractor.one_hot_digits(vm_int.float())
        oh = (oh_h, oh_t, oh_o)[digit_pos]  # [..., 10]
        w_q = quantize_tensor(self.w_write, precision)
        delta = (oh @ w_q) * g
        return h_post_norm + trigger.unsqueeze(-1) * delta

    def decode_3digits_via_lm_head(
        self,
        h_post_norm: torch.Tensor,
        lm_head_weight: torch.Tensor,
        vm_int: torch.Tensor,
        trigger: torch.Tensor,
        precision: str = "fp32",
        gamma: Optional[float] = None,
    ) -> Tuple[int, List[int]]:
        """
        Emit 3 consecutive decimal digit tokens via frozen `lm_head` argmax
        and return (decoded_int, [tok_hundreds, tok_tens, tok_ones]).
        """
        tok_to_digit = {tid: d for d, tid in enumerate(self.digit_token_ids)}
        L_q = quantize_tensor(lm_head_weight, precision)
        toks: List[int] = []
        digits: List[int] = []
        for pos in range(3):
            h_mod = self.write_digit_hidden(
                h_post_norm, vm_int, pos, trigger, precision=precision, gamma=gamma
            )
            logits = quantize_tensor(h_mod, precision) @ L_q.T
            tid = int(logits.argmax(dim=-1).item())
            toks.append(tid)
            digits.append(tok_to_digit.get(tid, -1))
        val = digits[0] * 100 + digits[1] * 10 + digits[2] if all(d >= 0 for d in digits) else -1
        return val, toks


