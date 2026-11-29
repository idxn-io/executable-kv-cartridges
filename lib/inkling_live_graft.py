"""
Live Mode B Graft for Pretrained `thinkingmachines/TML-d24-varloop-research`
(`Inkling2LoopForConditionalGeneration` / `Inkling2LoopForCausalLM`).

Clean, zero-interference orthogonal subspace graft:
  - All 24 pretrained layers (0..5 Prelude, 6..17 Looped Core, 18..23 Final),
    embed_tokens, AttnRes blocks, message gates, short convolutions, 128 MoE
    experts, and lm_head[0..200057] remain 100% unmodified -> strictly
    `max_logit_diff == 0.0` on normal prose tokens.
  - Appends orthogonal VM subspace [d_lang : d_lang + D_VM] (`_ConsoleLayout`),
    MoE expert slot 128 (`CompiledReGLUExpert`, router `b[128]=-100`,
    `W[128, comp_mode]=+200`), Global NoPE `.ikv` fetch on real full-attention
    layers 5, 11, 17, `PostNormLogitWriter` (calibrated for softcap=30.0), and
    Regime B unused padded vocab slots [200058..201023].
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from inkling_ikv_cartridge import (  # noqa: E402
    CART_KEY_TAG,
    D_DMA_KEY,
    D_KEY,
    D_VAL,
    DMA_KEY_TAG,
    MAX_DMA_ENTRIES,
    MAX_INSTRUCTIONS,
    NUM_REGS,
    PC_HI_BINS,
    PC_LO_BINS,
    SYSCALL_TRAP_TOKEN_ID,
    SYSRET_TOKEN_ID,
    CompiledReGLUExpert,
    DMAPage,
    ExecutableIKVCartridge,
    SyscallAuditEntry,
    SyscallMicrokernel,
    _build_vm_cycle_experts,
    _ConsoleLayout,
    _ReGLUBuilder,
)
from inkling_looped_target import ReLUDecimalDigitExtractor  # noqa: E402


# Regime B unused padded vocab slots (vocab_size=201024, unpadded=200058)
REGIME_B_SLOTS: Dict[str, int] = {
    "VM_RUN": 200058,
    "SYSCALL_TRAP": SYSCALL_TRAP_TOKEN_ID,  # 200059
    "CART_LCG": 200060,
    "CART_COLLATZ": 200061,
    "CART_GCD": 200062,
    "CART_POLY": 200063,
    "SYSRET": SYSRET_TOKEN_ID,              # 200064
}
TASK_TO_SLOT: Dict[str, int] = {
    "lcg_hash": REGIME_B_SLOTS["CART_LCG"],
    "collatz_steps": REGIME_B_SLOTS["CART_COLLATZ"],
    "gcd": REGIME_B_SLOTS["CART_GCD"],
    "poly_mod": REGIME_B_SLOTS["CART_POLY"],
}
SLOT_TO_TASK: Dict[int, str] = {v: k for k, v in TASK_TO_SLOT.items()}


def _build_pc_key_expert(L: _ConsoleLayout) -> CompiledReGLUExpert:
    """
    Single-layer analytical ReGLU FFN mapping integer PC in [0..127] to
    radix-8 one-hot key `[oh_hi(16), oh_lo(8), tag=CART_KEY_TAG]` in `L.pc_key`.
    280 ReLU units, zero big-M, exact in FP32 and BF16.
    """
    b = _ReGLUBuilder(L.d_model)
    for k in range(D_KEY):
        b.clear_channel(L.pc_key + k, L.one)
    # Baseline for PC == 0: hi=0, lo=0, tag=CART_KEY_TAG
    b.add_unit(
        {L.one: 1.0},
        {L.one: 1.0},
        {
            L.pc_key + 0: 1.0,
            L.pc_key + PC_HI_BINS + 0: 1.0,
            L.pc_key + PC_HI_BINS + PC_LO_BINS: CART_KEY_TAG,
        },
    )
    # Telescope transitions from k-1 -> k for k in 1..MAX_INSTRUCTIONS-1 (1..127)
    for k in range(1, MAX_INSTRUCTIONS):
        prev_hi, prev_lo = (k - 1) // PC_LO_BINS, (k - 1) % PC_LO_BINS
        cur_hi, cur_lo = k // PC_LO_BINS, k % PC_LO_BINS
        delta: Dict[int, float] = {}
        if prev_hi != cur_hi:
            delta[L.pc_key + prev_hi] = delta.get(L.pc_key + prev_hi, 0.0) - 1.0
            delta[L.pc_key + cur_hi] = delta.get(L.pc_key + cur_hi, 0.0) + 1.0
        if prev_lo != cur_lo:
            delta[L.pc_key + PC_HI_BINS + prev_lo] = (
                delta.get(L.pc_key + PC_HI_BINS + prev_lo, 0.0) - 1.0
            )
            delta[L.pc_key + PC_HI_BINS + cur_lo] = (
                delta.get(L.pc_key + PC_HI_BINS + cur_lo, 0.0) + 1.0
            )
        b.add_relu_step({L.pc: 1.0}, float(k), L.one, delta)
    return b.build()


@dataclass
class RouterStats:
    """Exact router hit telemetry for MoE slot 128 across all layers & passes."""
    vm_tokens: int = 0
    vm_slot128_hits: int = 0
    prose_tokens: int = 0
    prose_slot128_hits: int = 0
    per_layer_vm_tokens: Dict[int, int] = field(default_factory=dict)
    per_layer_vm_hits: Dict[int, int] = field(default_factory=dict)
    per_layer_prose_tokens: Dict[int, int] = field(default_factory=dict)
    per_layer_prose_hits: Dict[int, int] = field(default_factory=dict)

    def reset(self) -> None:
        self.vm_tokens = 0
        self.vm_slot128_hits = 0
        self.prose_tokens = 0
        self.prose_slot128_hits = 0
        self.per_layer_vm_tokens.clear()
        self.per_layer_vm_hits.clear()
        self.per_layer_prose_tokens.clear()
        self.per_layer_prose_hits.clear()

    def record(self, layer_idx: int, is_vm: torch.Tensor, hit_vm: torch.Tensor) -> None:
        n_vm = int(is_vm.sum().item())
        n_pr = int((~is_vm).sum().item())
        if n_vm > 0:
            h_vm = int((hit_vm & is_vm).sum().item())
            self.vm_tokens += n_vm
            self.vm_slot128_hits += h_vm
            self.per_layer_vm_tokens[layer_idx] = self.per_layer_vm_tokens.get(layer_idx, 0) + n_vm
            self.per_layer_vm_hits[layer_idx] = self.per_layer_vm_hits.get(layer_idx, 0) + h_vm
        if n_pr > 0:
            h_pr = int((hit_vm & (~is_vm)).sum().item())
            self.prose_tokens += n_pr
            self.prose_slot128_hits += h_pr
            self.per_layer_prose_tokens[layer_idx] = self.per_layer_prose_tokens.get(layer_idx, 0) + n_pr
            self.per_layer_prose_hits[layer_idx] = self.per_layer_prose_hits.get(layer_idx, 0) + h_pr

    def summary(self) -> Dict[str, object]:
        return {
            "vm_tokens": self.vm_tokens,
            "vm_slot128_hits": self.vm_slot128_hits,
            "vm_hit_rate": (self.vm_slot128_hits / self.vm_tokens) if self.vm_tokens else None,
            "prose_tokens": self.prose_tokens,
            "prose_slot128_hits": self.prose_slot128_hits,
            "prose_hit_rate": (self.prose_slot128_hits / self.prose_tokens) if self.prose_tokens else None,
            "layers_observed": sorted(set(self.per_layer_vm_tokens) | set(self.per_layer_prose_tokens)),
        }


class GraftedTopKRouter(nn.Module):
    """
    Extends real `Inkling2LoopTopKRouter` from `N` experts (128) -> `N+1` (129)
    with zero modification to pretrained `orig_router.weight` or `e_score_correction_bias`.
      - W_router[0..N-1, :d_lang] = orig_router.weight (untouched!)
      - W_router[0..N-1, d_lang + comp_mode] = -200.0
      - W_router[N, d_lang + comp_mode] = +200.0, b_router[N] = -100.0
    On prose tokens (`comp_mode == 0`): top-k indices & weights are BIT-IDENTICAL to stock.
    On VM tokens (`comp_mode == 1`): slot N (128) is rank #1 with weight `route_scale`.
    """

    def __init__(
        self,
        orig_router: nn.Module,
        vm_layout: _ConsoleLayout,
        layer_idx: int,
        stats: RouterStats,
    ):
        super().__init__()
        self.orig = orig_router
        self.layer_idx = layer_idx
        self.stats = stats
        self.n_lang_experts = int(orig_router.num_experts)
        self.vm_slot = self.n_lang_experts
        self.top_k = int(orig_router.top_k)
        self.routed_scaling_factor = float(orig_router.routed_scaling_factor)
        self.comp_mode_ch = int(vm_layout.comp_mode)
        self.d_vm = int(vm_layout.d_model)

        # Explicit grafted router parameters for the orthogonal VM subspace
        w_vm = torch.zeros(self.n_lang_experts + 1, self.d_vm, dtype=torch.float32)
        w_vm[: self.n_lang_experts, self.comp_mode_ch] = -200.0
        w_vm[self.vm_slot, self.comp_mode_ch] = 200.0
        b_vm = torch.zeros(self.n_lang_experts + 1, dtype=torch.float32)
        b_vm[self.vm_slot] = -100.0

        self.register_buffer("w_router_vm", w_vm)
        self.register_buffer("b_router_vm", b_vm)
        self.register_buffer("vm_bias_pad", torch.zeros(1, dtype=torch.float32))

    def forward(
        self,
        x_lang: torch.Tensor,
        x_vm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_lang = x_lang.float().reshape(-1, self.orig.hidden_dim)
        N = flat_lang.shape[0]
        logits_lang = F.linear(flat_lang, self.orig.weight)  # exact stock (N, E)

        if x_vm is None:
            # Compute full (N, E+1) router logits & scores (slot E gets logit=-100).
            # Apply elementwise score_fn separately to (N, E) and (N, 1) so SIMD alignment
            # on the pretrained E-wide language slice is strictly bit-identical to stock.
            vm_logit = torch.full((N, 1), -100.0, device=flat_lang.device, dtype=torch.float32)
            logits = torch.cat([logits_lang, vm_logit], dim=-1)
            scores_lang = self.orig.score_fn(logits_lang)
            scores_vm = self.orig.score_fn(vm_logit)
            scores = torch.cat([scores_lang, scores_vm], dim=-1)
            e_bias = torch.cat([self.orig.e_score_correction_bias, self.vm_bias_pad], dim=0)
            dead_floor = torch.where(logits < -50.0, torch.full_like(logits, -100.0), torch.zeros_like(logits))
            sel = scores + e_bias + dead_floor
            indices_full = torch.topk(sel, self.top_k, dim=-1, sorted=False).indices
            is_vm = torch.zeros(N, dtype=torch.bool, device=flat_lang.device)
            hit_vm = (indices_full == self.vm_slot).any(dim=-1)
            self.stats.record(self.layer_idx, is_vm, hit_vm)
            # When slot 128 is not in top-k, match stock E-wide topk permutation for exact 0.0 bitwise parity
            if not hit_vm.any():
                indices = torch.topk(
                    scores_lang + self.orig.e_score_correction_bias,
                    self.top_k,
                    dim=-1,
                    sorted=False,
                ).indices
                weights = scores_lang.gather(1, indices)
            else:
                indices = indices_full
                weights = scores.gather(1, indices)
            weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
            return logits, weights, indices

        flat_vm = x_vm.float().reshape(-1, self.d_vm)
        vm_contrib = F.linear(flat_vm, self.w_router_vm, self.b_router_vm)  # (N, E+1)
        logits = torch.cat([logits_lang, torch.zeros((N, 1), device=flat_lang.device, dtype=torch.float32)], dim=-1)
        logits = logits + vm_contrib
        scores = self.orig.score_fn(logits)
        e_bias = torch.cat([self.orig.e_score_correction_bias, self.vm_bias_pad], dim=0)
        dead_floor = torch.where(logits < -50.0, torch.full_like(logits, -100.0), torch.zeros_like(logits))
        indices = torch.topk(scores + e_bias + dead_floor, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor

        is_vm = flat_vm[:, self.comp_mode_ch] > 0.5
        hit_vm = (indices == self.vm_slot).any(dim=-1)
        self.stats.record(self.layer_idx, is_vm, hit_vm)
        return logits, weights, indices


class GraftedSparseMoeBlock(nn.Module):
    """
    Wraps real `Inkling2LoopSparseMoeBlock` with `GraftedTopKRouter` +
    frozen `CompiledReGLUExpert` at slot `128`.
    """

    def __init__(
        self,
        orig_mlp: nn.Module,
        vm_expert: CompiledReGLUExpert,
        vm_layout: _ConsoleLayout,
        layer_idx: int,
        stats: RouterStats,
    ):
        super().__init__()
        self.orig_experts = orig_mlp.experts
        self.router = GraftedTopKRouter(orig_mlp.gate, vm_layout, layer_idx, stats)
        self.vm_expert = vm_expert
        self.vm_slot = self.router.vm_slot
        self.route_scale = self.router.routed_scaling_factor
        self.d_vm = vm_layout.d_model

    def forward_dual(
        self,
        x_lang: torch.Tensor,
        x_vm: Optional[torch.Tensor],
        mount_vm: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D_l = x_lang.shape
        flat_lang = x_lang.reshape(-1, D_l)
        _, routing_weights, selected_experts = self.router(x_lang, x_vm)

        if x_vm is None:
            # 100% stock language expert execution -> bit-identical to untouched model
            lang_out = self.orig_experts(flat_lang, selected_experts, routing_weights)
            return lang_out.reshape(B, T, D_l), None

        flat_vm = x_vm.float().reshape(-1, self.d_vm)
        is_vm = flat_vm[:, self.router.comp_mode_ch] > 0.5

        # 1. Language experts [0..127] run ONLY on non-VM tokens (0 hits on VM tokens!)
        lang_out = torch.zeros_like(flat_lang)
        if (~is_vm).any():
            idx_l = (~is_vm).nonzero(as_tuple=False).squeeze(-1)
            lang_out[idx_l] = self.orig_experts(
                flat_lang[idx_l],
                selected_experts[idx_l],
                routing_weights[idx_l],
            )

        # 2. Compiled VM expert [slot 128] runs ONLY when routed by top-k & mount_vm=True
        vm_out = torch.zeros_like(flat_vm)
        if mount_vm:
            vm_mask = selected_experts == self.vm_slot
            if vm_mask.any():
                w_vm = (routing_weights * vm_mask.to(routing_weights.dtype)).sum(dim=-1, keepdim=True)
                # Divide by route_scale (=8.0, exact power of 2) so unit-gain VM delta is exact
                w_vm = w_vm / self.route_scale
                active = (w_vm.squeeze(-1) > 0.0).nonzero(as_tuple=False).squeeze(-1)
                if active.numel() > 0:
                    vm_delta = self.vm_expert(flat_vm[active], precision="fp32")
                    vm_out[active] = w_vm[active] * vm_delta

        return lang_out.reshape(B, T, D_l), vm_out.reshape(B, T, self.d_vm)


class GlobalNoPECartridgeFetcher(nn.Module):
    """
    Global NoPE `.ikv` instruction fetch head wired into real Inkling 2 Mini
    full-attention layers (layers 5, 11, 17).
    Zero positional encoding, zero sequence key overlap, gated by `comp_mode`.
    """

    def __init__(self, vm_layout: _ConsoleLayout, fetch_scale: float = 30.0):
        super().__init__()
        self.layout = vm_layout
        self.fetch_scale = float(fetch_scale)

    def forward(
        self,
        x_vm: torch.Tensor,
        cartridge: Optional[ExecutableIKVCartridge],
    ) -> torch.Tensor:
        if cartridge is None:
            return x_vm
        B, T, _ = x_vm.shape
        device = x_vm.device
        q0, q1 = self.layout.pc_key, self.layout.pc_key + D_KEY
        Q_f = x_vm[:, :, q0:q1].float()  # (B, T, D_KEY)
        K_cart = cartridge.K.to(device=device, dtype=torch.float32)  # (N, D_KEY)
        V_cart = cartridge.V.to(device=device, dtype=torch.float32)  # (N, D_VAL)
        N_cart = K_cart.shape[0]

        K_seq = torch.zeros(B, T, D_KEY, dtype=torch.float32, device=device)
        V_seq = torch.zeros(B, T, D_VAL, dtype=torch.float32, device=device)
        K_all = torch.cat([K_cart.unsqueeze(0).expand(B, -1, -1), K_seq], dim=1)
        V_all = torch.cat([V_cart.unsqueeze(0).expand(B, -1, -1), V_seq], dim=1)

        logits = torch.bmm(Q_f, K_all.transpose(1, 2)) * self.fetch_scale
        seq_causal = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        mask = torch.zeros(T, N_cart + T, device=device, dtype=torch.bool)
        mask[:, N_cart:] = seq_causal
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))

        attn_f = F.softmax(logits, dim=-1)
        fetched = torch.bmm(attn_f, V_all)  # (B, T, D_VAL)

        gate = x_vm[:, :, self.layout.comp_mode : self.layout.comp_mode + 1].float()
        f0, f1 = self.layout.fetch, self.layout.fetch + D_VAL
        out = x_vm.clone()
        out[:, :, f0:f1] = out[:, :, f0:f1] + gate * (fetched - out[:, :, f0:f1])
        return out


class GlobalNoPEDMAFetcher(nn.Module):
    """
    Global NoPE read-only DMA `.ikv` fetch head wired into real Inkling 2 Mini
    full-attention layer 11 (`loop_start + 5`).
    Strictly orthogonal key subspace (`dma_key[65] = [oh_dma(64), dma_tag(1)]`),
    zero positional encoding, zero language token exposure, gated by `comp_mode`.
    """

    def __init__(self, vm_layout: _ConsoleLayout, fetch_scale: float = 30.0):
        super().__init__()
        self.layout = vm_layout
        self.fetch_scale = float(fetch_scale)

    def forward(
        self,
        x_vm: torch.Tensor,
        dma_page: Optional[DMAPage],
    ) -> torch.Tensor:
        gate = x_vm[:, :, self.layout.comp_mode : self.layout.comp_mode + 1].float()
        d_ch = self.layout.dma_val
        out = x_vm.clone()
        if dma_page is None or dma_page.num_entries == 0:
            out[:, :, d_ch : d_ch + 1] = out[:, :, d_ch : d_ch + 1] * (1.0 - gate)
            return out

        B, T, _ = x_vm.shape
        device = x_vm.device
        q0, q1 = self.layout.dma_key, self.layout.dma_key + D_DMA_KEY
        Q_d = x_vm[:, :, q0:q1].float()  # (B, T, D_DMA_KEY)
        K_dma = dma_page.K.to(device=device, dtype=torch.float32)  # (M, D_DMA_KEY)
        V_dma = dma_page.V.to(device=device, dtype=torch.float32)  # (M, 1)
        M_dma = K_dma.shape[0]

        K_seq = torch.zeros(B, T, D_DMA_KEY, dtype=torch.float32, device=device)
        V_seq = torch.zeros(B, T, 1, dtype=torch.float32, device=device)
        K_all = torch.cat([K_dma.unsqueeze(0).expand(B, -1, -1), K_seq], dim=1)
        V_all = torch.cat([V_dma.unsqueeze(0).expand(B, -1, -1), V_seq], dim=1)

        logits = torch.bmm(Q_d, K_all.transpose(1, 2)) * self.fetch_scale
        seq_causal = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        mask = torch.zeros(T, M_dma + T, device=device, dtype=torch.bool)
        mask[:, M_dma:] = seq_causal
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))

        attn_d = F.softmax(logits, dim=-1)
        dma_fetched = torch.bmm(attn_d, V_all)  # (B, T, 1)
        out[:, :, d_ch : d_ch + 1] = out[:, :, d_ch : d_ch + 1] + gate * (
            dma_fetched - out[:, :, d_ch : d_ch + 1]
        )
        return out


class SoftcapAwarePostNormLogitWriter(nn.Module):
    """
    GPU-accelerated BPE X-Ray `PostNormLogitWriter` calibrated for Inkling 2's
    `final_logit_softcapping = 30.0` (`30 * tanh(z / 30)`).
    Solves whitened ridge directions W_write[0..9] against frozen `lm_head`
    so `gamma * (W_write[d] @ L[d])` lands safely around +65 raw logits
    (well below float32 tanh saturation ~270, massive margin over every other token).

    Also constructs an orthogonal unused-vocab row `w_trap_row` (minimum-eigenvalue
    direction of `lm_head` Gram matrix, orthogonalized against `L_mean`) + whitened
    write direction `w_trap_write` for `<|SYSCALL_TRAP|>` (token 200059) so:
      - `trapped == 0`: exact `0.0` delta to `h_post_norm` (zero prose interference!)
      - `trapped == 1`: real `lm_head` (all 201,024 tokens) argmax == `200059`!
    """

    def __init__(
        self,
        lm_head_weight: torch.Tensor,
        digit_token_ids: Sequence[int],
        target_raw_boost: float = 65.0,
        ridge: float = 1e-2,
        trap_token_id: Optional[int] = None,
        trap_row_scale: float = 0.30,
        target_trap_boost: float = 120.0,
    ):
        super().__init__()
        assert len(digit_token_ids) == 10
        self.digit_token_ids = list(digit_token_ids)
        self.trap_token_id = trap_token_id
        self.extractor = ReLUDecimalDigitExtractor()

        device = lm_head_weight.device
        V, d_lang = lm_head_weight.shape
        # Compute centered Gram matrix in chunks to keep peak VRAM low (~200MB)
        with torch.no_grad():
            L_mean = torch.zeros(d_lang, device=device, dtype=torch.float32)
            chunk = 32768
            for s in range(0, V, chunk):
                L_mean += lm_head_weight[s : s + chunk].float().sum(dim=0)
            L_mean /= float(V)

            gram = torch.eye(d_lang, device=device, dtype=torch.float32) * ridge
            for s in range(0, V, chunk):
                blk = lm_head_weight[s : s + chunk].float() - L_mean
                gram.addmm_(blk.T, blk)

            rhs = (lm_head_weight[self.digit_token_ids].float() - L_mean).T  # (d_lang, 10)
            W = torch.linalg.solve(gram, rhs).T  # (10, d_lang)
            W = W / (W.norm(dim=-1, keepdim=True) + 1e-12)

            # Calibrate scalar gamma so raw logit boost is ~target_raw_boost
            L_digits = lm_head_weight[self.digit_token_ids].float()  # (10, d_lang)
            raw_gains = (W * L_digits).sum(dim=-1)  # (10,)
            min_gain = float(raw_gains.min().item())
            gamma = float(target_raw_boost / max(min_gain, 1e-4))

            # Construct maximally orthogonal `<|SYSCALL_TRAP|>` row & write direction
            # from the minimum-eigenvalue subspace of the UNCENTERED `lm_head` Gram matrix
            # (guarantees tiny `|L_v · u_trap|` across ALL 200,058 pretrained vocab rows!).
            gram_unc = gram + float(V) * torch.outer(L_mean, L_mean)
            _, eigvecs = torch.linalg.eigh(gram_unc)
            u_trap = eigvecs[:, 0].clone()
            u_trap = u_trap / (u_trap.norm() + 1e-12)
            w_trap_row = u_trap * float(trap_row_scale)
            w_trap_write = u_trap.clone()
            # Measure exact worst-case base-vocab projection along `w_trap_write`
            max_base_proj = 0.0
            for s in range(0, V, chunk):
                proj = (lm_head_weight[s : s + chunk].float() @ w_trap_write).abs().max()
                max_base_proj = max(max_base_proj, float(proj.item()))
            trap_raw_gain = float(torch.dot(w_trap_write, w_trap_row).item())
            net_gain = max(trap_raw_gain - max_base_proj, 1e-4)
            gamma_trap = float(target_trap_boost / net_gain)

        self.register_buffer("w_write", W)
        self.register_buffer("w_trap_row", w_trap_row)
        self.register_buffer("w_trap_write", w_trap_write)
        self.gamma = gamma
        self.min_raw_gain = min_gain
        self.gamma_trap = gamma_trap
        self.trap_raw_gain = trap_raw_gain

    def write_digit_hidden(
        self,
        h_post_norm: torch.Tensor,
        vm_int: torch.Tensor,
        digit_pos: int,
        trigger: torch.Tensor,
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        if float(trigger.abs().max().item()) == 0.0:
            return h_post_norm
        g = self.gamma if gamma is None else float(gamma)
        oh_h, oh_t, oh_o = self.extractor.one_hot_digits(vm_int.float().to(h_post_norm.device))
        oh = (oh_h, oh_t, oh_o)[digit_pos]
        delta = (oh @ self.w_write.to(h_post_norm.device)) * g
        return (h_post_norm.float() + trigger.float().to(h_post_norm.device).unsqueeze(-1) * delta).to(
            h_post_norm.dtype
        )

    def write_trap_hidden(
        self,
        h_post_norm: torch.Tensor,
        trapped: Union[float, torch.Tensor],
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        trig = (
            trapped.float().to(h_post_norm.device)
            if isinstance(trapped, torch.Tensor)
            else torch.tensor(float(trapped), device=h_post_norm.device, dtype=torch.float32)
        )
        if float(trig.abs().max().item()) == 0.0:
            return h_post_norm
        g = self.gamma_trap if gamma is None else float(gamma)
        delta = self.w_trap_write.to(h_post_norm.device) * g
        return (h_post_norm.float() + trig.unsqueeze(-1) * delta).to(h_post_norm.dtype)

    @torch.no_grad()
    def emit_trap_token(
        self,
        h_post_norm: torch.Tensor,
        lm_head_fn,
        trapped: Union[float, torch.Tensor],
        gamma: Optional[float] = None,
    ) -> Tuple[int, float, float]:
        """
        Apply trapped-gated write to `h_post_norm` and run REAL `lm_head` + `logit_softcap`
        over ALL vocab tokens (including unused slot 200059 `<|SYSCALL_TRAP|>`).
        Returns `(emitted_token_id, top1_logit, top1_minus_top2_margin)`.
        """
        h_mod = self.write_trap_hidden(h_post_norm, trapped, gamma=gamma)
        logits = lm_head_fn(h_mod)
        top2 = torch.topk(logits.reshape(-1), k=2)
        tid = int(top2.indices[0].item())
        top1 = float(top2.values[0].item())
        margin = float((top2.values[0] - top2.values[1]).item())
        return tid, top1, margin

    @torch.no_grad()
    def decode_3digits(
        self,
        h_post_norm: torch.Tensor,
        lm_head_fn,
        vm_int: Union[int, float],
        trigger: float = 1.0,
        gamma: Optional[float] = None,
    ) -> Tuple[int, List[int], List[float]]:
        """
        Read out 3 decimal digits via REAL `lm_head` + `logit_softcap` argmax!
        Returns `(decoded_int, [tok_h, tok_t, tok_o], [margin_h, margin_t, margin_o])`.
        """
        tok_to_digit = {tid: d for d, tid in enumerate(self.digit_token_ids)}
        val_t = torch.tensor(float(vm_int), device=h_post_norm.device, dtype=torch.float32)
        trig_t = torch.tensor(float(trigger), device=h_post_norm.device, dtype=torch.float32)
        toks: List[int] = []
        digits: List[int] = []
        margins: List[float] = []
        for pos in range(3):
            h_mod = self.write_digit_hidden(h_post_norm, val_t, pos, trig_t, gamma=gamma)
            logits = lm_head_fn(h_mod)  # includes real lm_head + softcap!
            top2 = torch.topk(logits.reshape(-1), k=2)
            tid = int(top2.indices[0].item())
            margin = float((top2.values[0] - top2.values[1]).item())
            toks.append(tid)
            digits.append(tok_to_digit.get(tid, -1))
            margins.append(margin)
        dec = digits[0] * 100 + digits[1] * 10 + digits[2] if all(d >= 0 for d in digits) else -1
        return dec, toks, margins


class GraftedInkling2LoopConsole(nn.Module):
    """
    Live Mode B Console grafting orthogonal VM subspace + MoE slot 128 +
    Global NoPE `.ikv` Program Fetch (layers 5, 17) + Global NoPE Read-Only DMA
    Fetch (layer 11) + Regime B unused vocab slots [200058..201023] (incl.
    `200059` `<|SYSCALL_TRAP|>` and `200064` `<|SYSRET|>`) cleanly onto a real
    pretrained `Inkling2LoopForConditionalGeneration` or `Inkling2LoopForCausalLM`.
    """

    def __init__(
        self,
        base_model: nn.Module,
        digit_token_ids: Sequence[int],
        full_vocab_size: Optional[int] = None,
    ):
        super().__init__()
        self.base = base_model
        # Support both Inkling2LoopForConditionalGeneration (.model.language_model)
        # and Inkling2LoopForCausalLM (.model)
        if hasattr(base_model.model, "language_model"):
            self.text_model = base_model.model.language_model
        else:
            self.text_model = base_model.model
        self.text_config = self.text_model.config
        self.d_lang = int(self.text_config.hidden_size)
        self.unpadded_vocab_size = int(base_model.lm_head.out_features)
        self.full_vocab_size = int(
            full_vocab_size
            if full_vocab_size is not None
            else max(int(self.text_config.vocab_size), self.unpadded_vocab_size)
        )
        self.n_unused_slots = self.full_vocab_size - self.unpadded_vocab_size
        # Unused slot IDs relative to unpadded_vocab_size:
        # On real TML-d24-varloop-research (unpadded=200058):
        #   200058=VM_RUN, 200059=SYSCALL_TRAP, 200060..200063=CART_*, 200064=SYSRET!
        base_slot = self.unpadded_vocab_size
        self.slot_map: Dict[str, int] = {
            "VM_RUN": base_slot + 0,
            "SYSCALL_TRAP": base_slot + 1,
            "CART_LCG": base_slot + 2,
            "CART_COLLATZ": base_slot + 3,
            "CART_GCD": base_slot + 4,
            "CART_POLY": base_slot + 5,
            "SYSRET": base_slot + 6,
        }
        self.task_to_slot: Dict[str, int] = {
            "lcg_hash": self.slot_map["CART_LCG"],
            "collatz_steps": self.slot_map["CART_COLLATZ"],
            "gcd": self.slot_map["CART_GCD"],
            "poly_mod": self.slot_map["CART_POLY"],
        }
        self.slot_to_task: Dict[int, str] = {v: k for k, v in self.task_to_slot.items()}

        # Orthogonal VM layout (local coordinates 0 .. D_VM-1)
        self.vm_layout = _ConsoleLayout(d_lang=0)
        self.d_vm = self.vm_layout.d_model

        # Router telemetry
        self.router_stats = RouterStats()

        # Build the 24 layer-matched grafted MoE blocks & Global NoPE fetch heads:
        # 1 complete universal VM instruction per 12-layer Middle pass, placing BOTH
        # Program Fetch (layers 5, 17) AND Read-Only DMA Fetch (layer 11) EXCLUSIVELY
        # on real Inkling 2 Mini `full_attention` (Global NoPE) layers!
        loop_start = int(self.text_config.loop_layer_index_start)
        loop_end = int(self.text_config.loop_layer_index_end)
        assert loop_end - loop_start == 12, f"Expected 12-layer looped core, got {loop_start}..{loop_end}"

        cycle = _build_vm_cycle_experts(self.vm_layout)  # [e0, e1, e2, e3, e4, e5]
        e_key_pre = _build_pc_key_expert(self.vm_layout)
        e_key_mid = _build_pc_key_expert(self.vm_layout)

        # Map each layer 0..23 to its frozen universal VM expert at slot 128
        layer_vm_experts: Dict[int, CompiledReGLUExpert] = {}
        for l_idx in range(len(self.text_model.layers)):
            layer_vm_experts[l_idx] = CompiledReGLUExpert(self.d_vm)  # identity default

        # Prelude layer 4 prepares initial PC -> pc_key for Prelude layer 5 Global NoPE Program Fetch!
        layer_vm_experts[loop_start - 2] = e_key_pre
        # Middle Core (layers 6..17):
        #   L6  (loop_start + 0): e2 (register read val1, val2)
        #   L7  (loop_start + 1): e3 (parallel ALU + comparators + dma_key encode)
        #   L11 (loop_start + 5): Global NoPE Read-Only DMA Fetch (dma_key -> dma_val)
        #   L12 (loop_start + 6): e4 (opcode-masked mux incl. DMA_LOAD)
        #   L13 (loop_start + 7): e5 (halt/trap-gated writeback: regs, PC, running, trapped)
        #   L14 (loop_start + 8): e_key_mid (next PC -> pc_key)
        #   L17 (loop_start + 11): Global NoPE Program Fetch (pc_key -> fetch for next pass)
        layer_vm_experts[loop_start + 0] = cycle[2]
        layer_vm_experts[loop_start + 1] = cycle[3]
        layer_vm_experts[loop_start + 6] = cycle[4]
        layer_vm_experts[loop_start + 7] = cycle[5]
        layer_vm_experts[loop_start + 8] = e_key_mid

        # Global NoPE Program Fetch (5, 17) and DMA Fetch (11) sit ONLY on real full-attention layers!
        self.program_fetch_layers = {loop_start - 1, loop_start + 11}
        self.dma_fetch_layers = {loop_start + 5}
        self.fetch_layers = self.program_fetch_layers | self.dma_fetch_layers
        for fl in self.fetch_layers:
            assert self.text_model.layers[fl].attention_type == "full_attention", (
                f"Layer {fl} must be full_attention (Global NoPE)"
            )
        self.cart_fetcher = GlobalNoPECartridgeFetcher(self.vm_layout)
        self.dma_fetcher = GlobalNoPEDMAFetcher(self.vm_layout)

        # Wrap every layer's real MoE block with GraftedSparseMoeBlock (same device!)
        self.grafted_moes = nn.ModuleList()
        for l_idx, layer in enumerate(self.text_model.layers):
            dev = layer.mlp.gate.weight.device
            gmoe = GraftedSparseMoeBlock(
                layer.mlp,
                layer_vm_experts[l_idx],
                self.vm_layout,
                layer_idx=l_idx,
                stats=self.router_stats,
            ).to(dev)
            self.grafted_moes.append(gmoe)

        # Regime B unused-slot head [n_unused_slots, d_lang], initialized to zeros
        lm_dev = base_model.lm_head.weight.device
        self.unused_head_weight = nn.Parameter(
            torch.zeros(max(0, self.n_unused_slots), self.d_lang, device=lm_dev, dtype=torch.float32),
            requires_grad=False,
        )
        self.regime_b_active = False

        # Softcap-aware PostNormLogitWriter calibrated against frozen pretrained lm_head
        self.logit_writer = SoftcapAwarePostNormLogitWriter(
            base_model.lm_head.weight,
            digit_token_ids=digit_token_ids,
            target_raw_boost=65.0,
            ridge=1e-2,
            trap_token_id=self.slot_map["SYSCALL_TRAP"],
        ).to(lm_dev)

        # Populate unused `<|SYSCALL_TRAP|>` row (slot 200059 on live 26.4B) ONCE and freeze!
        trap_offset = self.slot_map["SYSCALL_TRAP"] - self.unpadded_vocab_size
        if 0 <= trap_offset < self.n_unused_slots:
            with torch.no_grad():
                self.unused_head_weight[trap_offset].copy_(self.logit_writer.w_trap_row)

        self.cartridge: Optional[ExecutableIKVCartridge] = None
        self.dma_page: Optional[DMAPage] = None
        self.mount_vm: bool = True

    def mount(self, cartridge: Optional[ExecutableIKVCartridge]) -> None:
        self.cartridge = cartridge

    def mount_dma(self, dma_page: Optional[DMAPage]) -> None:
        self.dma_page = dma_page

    def weights_sha256(self) -> str:
        """
        Fast deterministic SHA-256 fingerprint over ALL grafted VM experts,
        grafted router buffers, unused_head_weight, logit_writer buffers, AND
        sampled + full checksums of pretrained base model weights (verifies zero
        weights change across cartridge swaps & syscall executions).
        """
        h = hashlib.sha256()
        # 1. All grafted modules (exact full bytes)
        for name, t in sorted(self.grafted_moes.state_dict().items()):
            if name.startswith("0.orig_") or ".orig_" in name or ".orig." in name:
                continue
            tc = t.detach().cpu().contiguous()
            buf = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.numpy().tobytes()
            h.update(name.encode("utf-8"))
            h.update(buf)
        h.update(self.unused_head_weight.detach().cpu().contiguous().numpy().tobytes())
        for name, t in sorted(self.logit_writer.state_dict().items()):
            tc = t.detach().cpu().contiguous()
            buf = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.numpy().tobytes()
            h.update(f"logit_writer.{name}".encode("utf-8"))
            h.update(buf)
        # 2. Pretrained model weights (fast deterministic digest per tensor via sum/norm/slices + full for small)
        for name, p in sorted(self.base.named_parameters()):
            h.update(name.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("utf-8"))
            with torch.no_grad():
                flat = p.detach().reshape(-1)
                if flat.numel() <= 65536:
                    tc = flat.cpu().contiguous()
                    buf = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.numpy().tobytes()
                    h.update(buf)
                else:
                    # Deterministic multi-moment + strided fingerprint in GPU float64 (zero host copy overhead)
                    s1 = float(flat.float().sum().item())
                    s2 = float(flat.float().square().sum().item())
                    head = flat[:64].float().cpu().numpy().tobytes()
                    tail = flat[-64:].float().cpu().numpy().tobytes()
                    h.update(f"{s1:.10e}|{s2:.10e}".encode("utf-8"))
                    h.update(head)
                    h.update(tail)
        return h.hexdigest()

    def compute_logits(self, h_post_norm: torch.Tensor, include_unused: bool = False) -> torch.Tensor:
        """Apply real pretrained lm_head (+ optional unused Regime B rows) + real logit_softcap."""
        logits_base = self.base.lm_head(h_post_norm).float()
        if include_unused and self.n_unused_slots > 0:
            w_u = self.unused_head_weight.to(device=h_post_norm.device, dtype=torch.float32)
            logits_u = F.linear(h_post_norm.float(), w_u)
            logits = torch.cat([logits_base, logits_u], dim=-1)
        else:
            logits = logits_base
        return self.base.logit_softcap(logits)

    def _run_layer_dual(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        x_vm: Optional[torch.Tensor],
        block_states: torch.Tensor,
        messages: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        relative_distance: torch.Tensor,
        conv_mask: Optional[torch.Tensor],
        cache,
        cache_offset: int,
        position_ids: torch.Tensor,
        cartridge: Optional[ExecutableIKVCartridge],
        dma_page: Optional[DMAPage],
        mount_vm: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Exact execution of real Inkling2Loop decoder layer `layer_idx` with
        orthogonal VM subspace (`x_vm`), real `GraftedSparseMoeBlock` (slot 128),
        Global NoPE `.ikv` Program Fetch on layers {5, 17}, and Global NoPE
        Read-Only DMA Fetch on layer {11}.
        """
        layer = self.text_model.layers[layer_idx]
        gmoe = self.grafted_moes[layer_idx]
        dtype = hidden_states.dtype
        block_residual = hidden_states
        is_full = layer.attention_type == "full_attention"

        # 1. Pre-attention BlockAttnRes + optional cross-pass message gate
        if is_full:
            if layer.attention_input is None:
                q_h = k_h = v_h = hidden_states
            else:
                q_h, k_h, v_h = layer.attention_input(block_states, hidden_states)
            if messages is not None:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
                q_h = layer.q_message_gate(q_h, q_msg)
                k_h = layer.k_message_gate(k_h, k_msg)
                v_h = layer.v_message_gate(v_h, v_msg)
            attn_out, _ = layer.self_attn(
                hidden_states=layer.q_input_layernorm(q_h).to(dtype),
                key_hidden_states=layer.k_input_layernorm(k_h).to(dtype),
                value_hidden_states=layer.v_input_layernorm(v_h).to(dtype),
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
            )
        else:
            if layer.attention_input is None:
                h_in = hidden_states
            else:
                h_in = layer.attention_input(block_states, hidden_states)[0]
            if messages is None:
                q_h = k_h = v_h = layer.input_layernorm(h_in)
            else:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
                q_h = layer.input_layernorm(layer.q_message_gate(h_in, q_msg))
                k_h = layer.input_layernorm(layer.k_message_gate(h_in, k_msg))
                v_h = layer.input_layernorm(layer.v_message_gate(h_in, v_msg))
            attn_out, _ = layer.self_attn(
                hidden_states=q_h.to(dtype),
                key_hidden_states=k_h.to(dtype),
                value_hidden_states=v_h.to(dtype),
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
            )

        attn_out = layer.post_attention_convolution(
            attn_out, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )

        # Global NoPE `.ikv` Program Fetch (layers 5, 17) & Read-Only DMA Fetch (layer 11)
        if x_vm is not None:
            if layer_idx in self.program_fetch_layers:
                x_vm = self.cart_fetcher(x_vm, cartridge)
            if layer_idx in self.dma_fetch_layers:
                x_vm = self.dma_fetcher(x_vm, dma_page)

        residual = h_post_attn = attn_out.float()
        if layer.is_block_boundary:
            block_states_mlp = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            block_states_mlp = block_states
            residual = h_post_attn = block_residual.float() + h_post_attn

        h_mlp_in = layer.mlp_input(block_states_mlp, h_post_attn)[0]
        if messages is not None:
            h_mlp_in = layer.mlp_message_gate(h_mlp_in, mlp_msg)

        # 2. Grafted MoE (128 pretrained experts + slot 128 CompiledReGLUExpert)
        mlp_lang_in = layer.post_attention_layernorm(h_mlp_in).to(dtype)
        mlp_lang_out, mlp_vm_out = gmoe.forward_dual(mlp_lang_in, x_vm, mount_vm=mount_vm)
        mlp_lang_out = layer.post_mlp_convolution(
            mlp_lang_out, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )
        new_lang = (residual + mlp_lang_out).to(dtype)
        new_vm = (x_vm + mlp_vm_out) if (x_vm is not None and mlp_vm_out is not None) else x_vm
        return new_lang, new_vm

    def _run_layer_vm_only(
        self,
        layer_idx: int,
        x_lang_dummy: torch.Tensor,
        x_vm: torch.Tensor,
        cartridge: Optional[ExecutableIKVCartridge],
        dma_page: Optional[DMAPage],
        mount_vm: bool,
    ) -> torch.Tensor:
        """
        Varloop extension step (passes >= 3 on a single VM token):
        Executes real Global NoPE `.ikv` Program Fetch (layer 17) & DMA Fetch (layer 11)
        + real `GraftedTopKRouter` + `GraftedSparseMoeBlock` slot 128 while keeping
        pretrained language state fixed at pass-2 completion.
        """
        if layer_idx in self.program_fetch_layers:
            x_vm = self.cart_fetcher(x_vm, cartridge)
        if layer_idx in self.dma_fetch_layers:
            x_vm = self.dma_fetcher(x_vm, dma_page)
        gmoe = self.grafted_moes[layer_idx]
        _, mlp_vm_out = gmoe.forward_dual(x_lang_dummy, x_vm, mount_vm=mount_vm)
        return x_vm + mlp_vm_out if mlp_vm_out is not None else x_vm

    @torch.no_grad()
    def forward_grafted(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        x_vm: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cartridge: Optional[ExecutableIKVCartridge] = None,
        dma_page: Optional[DMAPage] = None,
        mount_vm: Optional[bool] = None,
        R_vm: int = 500,
        stop_on_halt: bool = True,
        include_unused_logits: bool = False,
    ) -> Dict[str, object]:
        """
        Full forward pass through the real 24-layer looped Inkling 2 Mini model
        with optional orthogonal VM state `x_vm`.
        """
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
            create_sliding_window_causal_mask,
        )
        from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

        active_cart = cartridge if cartridge is not None else self.cartridge
        active_dma = dma_page if dma_page is not None else self.dma_page
        use_vm = self.mount_vm if mount_vm is None else mount_vm

        if inputs_embeds is None:
            inputs_embeds = self.text_model.embed_tokens(input_ids)
        device = inputs_embeds.device
        if x_vm is not None:
            x_vm = x_vm.to(device=device, dtype=torch.float32)

        position_ids = torch.arange(inputs_embeds.shape[1], device=device).unsqueeze(0)
        mask_kwargs = {
            "config": self.text_config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        rel_dist_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        loop_start = int(self.text_config.loop_layer_index_start)
        loop_end = int(self.text_config.loop_layer_index_end)
        stock_passes = int(self.text_config.loop_num_passes)

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        # --- Prelude (layers 0..5) ---
        for l_idx in range(0, loop_start):
            layer = self.text_model.layers[l_idx]
            new_h, x_vm = self._run_layer_dual(
                l_idx, hidden_states, x_vm, block_states, None,
                causal_mask_mapping[layer.attention_type],
                rel_dist_mapping[layer.attention_type],
                causal_mask_mapping["linear_attention"],
                None, 0, position_ids, active_cart, active_dma, use_vm,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        pre_loop_h, pre_loop_blocks = hidden_states, block_states
        num_pre_blocks = pre_loop_blocks.shape[-2]

        # --- Middle Pass 0 (layers 6..17) ---
        for l_idx in range(loop_start, loop_end):
            layer = self.text_model.layers[l_idx]
            new_h, x_vm = self._run_layer_dual(
                l_idx, hidden_states, x_vm, block_states, None,
                causal_mask_mapping[layer.attention_type],
                rel_dist_mapping[layer.attention_type],
                causal_mask_mapping["linear_attention"],
                None, 0, position_ids, active_cart, active_dma, use_vm,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        passes_executed = 1
        # --- Stock Middle Passes 1 .. stock_passes-1 ---
        for loop_idx in range(1, stock_passes):
            prev_blocks = block_states[..., num_pre_blocks + 1 :, :]
            prev_h = hidden_states
            hidden_states, block_states = pre_loop_h, pre_loop_blocks
            for loop_layer_idx, l_idx in enumerate(range(loop_start, loop_end)):
                layer = self.text_model.layers[l_idx]
                messages = self.text_model.message_input(prev_blocks, prev_h, loop_layer_idx)
                new_h, x_vm = self._run_layer_dual(
                    l_idx, hidden_states, x_vm, block_states, messages,
                    causal_mask_mapping[layer.attention_type],
                    rel_dist_mapping[layer.attention_type],
                    causal_mask_mapping["linear_attention"],
                    None, 0, position_ids, active_cart, active_dma, use_vm,
                )
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_h
            passes_executed += 1

        # --- Varloop Extension Passes (stock_passes .. R_vm-1) for active VM tokens ---
        if x_vm is not None and R_vm > stock_passes:
            vm_toks = x_vm[:, :, self.vm_layout.comp_mode] > 0.5
            if vm_toks.any():
                # Extract only the active VM token positions for fast varloop execution
                # (prose tokens have comp_mode==0 and stay fixed at stock_passes!)
                vm_b, vm_t = torch.where(vm_toks)
                x_lang_vm = hidden_states[vm_b, vm_t].unsqueeze(0)  # (1, M, d_lang)
                x_vm_act = x_vm[vm_b, vm_t].unsqueeze(0)            # (1, M, D_VM)
                for _ in range(stock_passes, R_vm):
                    if stop_on_halt and float(x_vm_act[:, :, self.vm_layout.running].max().item()) < 0.5:
                        break
                    for l_idx in range(loop_start, loop_end):
                        x_vm_act = self._run_layer_vm_only(
                            l_idx, x_lang_vm, x_vm_act, active_cart, active_dma, use_vm
                        )
                    passes_executed += 1
                x_vm = x_vm.clone()
                x_vm[vm_b, vm_t] = x_vm_act.squeeze(0)

        # --- Final (layers 18..23) ---
        for l_idx in range(loop_end, len(self.text_model.layers)):
            layer = self.text_model.layers[l_idx]
            new_h, x_vm = self._run_layer_dual(
                l_idx, hidden_states, x_vm, block_states, None,
                causal_mask_mapping[layer.attention_type],
                rel_dist_mapping[layer.attention_type],
                causal_mask_mapping["linear_attention"],
                None, 0, position_ids, active_cart, active_dma, use_vm,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        hidden_states = self.text_model.final_input(block_states, hidden_states)[0]
        h_post_norm = self.text_model.norm(hidden_states).to(inputs_embeds.dtype)
        logits = self.compute_logits(h_post_norm, include_unused=include_unused_logits)
        return {
            "last_hidden_state": h_post_norm,
            "logits": logits,
            "x_vm": x_vm,
            "passes_executed": passes_executed,
        }

    def make_vm_state(
        self,
        seq_len: int,
        args: Sequence[Union[int, float]],
        device: torch.device,
    ) -> torch.Tensor:
        """Create orthogonal VM tensor (1, seq_len, D_VM) with comp_mode=1 at pos -1."""
        x_vm = torch.zeros(1, seq_len, self.d_vm, dtype=torch.float32, device=device)
        x_vm[0, -1, self.vm_layout.comp_mode] = 1.0
        x_vm[0, -1, self.vm_layout.one] = 1.0
        x_vm[0, -1, self.vm_layout.pc] = 0.0
        x_vm[0, -1, self.vm_layout.running] = 1.0
        x_vm[0, -1, self.vm_layout.trapped] = 0.0
        for i, v in enumerate(args):
            x_vm[0, -1, self.vm_layout.regs + i] = float(v)
        return x_vm

    def make_sysret_state(
        self,
        prev_x_vm: torch.Tensor,
        ret_val: Union[int, float],
    ) -> torch.Tensor:
        """
        Build `<|SYSRET|>` resume VM tensor from trapped state:
          - Preserves r[1..15] and PC (already incremented to PC_syscall + 1).
          - Injects kernel return value `ret_val` into r[0].
          - Clears `trapped = 0.0` and restores `running = 1.0`.
        """
        L = self.vm_layout
        x_vm = torch.zeros_like(prev_x_vm)
        x_vm[0, -1, L.comp_mode] = 1.0
        x_vm[0, -1, L.one] = 1.0
        x_vm[0, -1, L.regs : L.regs + NUM_REGS] = prev_x_vm[0, -1, L.regs : L.regs + NUM_REGS]
        x_vm[0, -1, L.regs + 0] = float(ret_val)
        x_vm[0, -1, L.pc] = float(round(float(prev_x_vm[0, -1, L.pc].item())))
        x_vm[0, -1, L.running] = 1.0
        x_vm[0, -1, L.trapped] = 0.0
        return x_vm

    @torch.no_grad()
    def execute_cartridge(
        self,
        prompt_ids: torch.LongTensor,
        args: Sequence[Union[int, float]],
        cartridge: Optional[ExecutableIKVCartridge] = None,
        dma_page: Optional[DMAPage] = None,
        mount_vm: bool = True,
        R_vm: int = 500,
    ) -> Dict[str, object]:
        """
        Execute a mounted `.ikv` cartridge on the real 24-layer grafted model
        by appending the `<|VM_RUN|>` compute token (slot 200058) to `prompt_ids`,
        running the looped core, and reading out the 3-digit integer answer via
        `PostNormLogitWriter` through REAL `lm_head` + `logit_softcap` argmax!
        """
        device = prompt_ids.device
        vm_tok_id = min(self.slot_map["VM_RUN"], int(self.text_config.vocab_size) - 1)
        vm_tok = torch.tensor([[vm_tok_id]], dtype=torch.long, device=device)
        full_ids = torch.cat([prompt_ids, vm_tok], dim=1)
        x_vm = self.make_vm_state(full_ids.shape[1], args, device=device)

        out = self.forward_grafted(
            input_ids=full_ids,
            x_vm=x_vm,
            cartridge=cartridge,
            dma_page=dma_page,
            mount_vm=mount_vm,
            R_vm=R_vm,
            stop_on_halt=True,
            include_unused_logits=False,
        )
        final_vm = out["x_vm"][0, -1]
        r0 = float(final_vm[self.vm_layout.regs].item())
        halted = float(final_vm[self.vm_layout.running].item()) < 0.5
        h_post = out["last_hidden_state"][:, -1, :]

        # Read out 3 decimal digits through REAL lm_head + logit_softcap!
        lm_fn = lambda h: self.compute_logits(h, include_unused=False)
        dec_int, dec_toks, margins = self.logit_writer.decode_3digits(
            h_post, lm_fn, vm_int=r0, trigger=1.0
        )
        return {
            "r0": r0,
            "halted": halted,
            "passes_executed": int(out["passes_executed"]),
            "decoded_int": int(dec_int),
            "decoded_tokens": dec_toks,
            "digit_margins": margins,
        }

    @torch.no_grad()
    def execute_cartridge_with_syscalls(
        self,
        prompt_ids: torch.LongTensor,
        args: Sequence[Union[int, float]],
        microkernel: SyscallMicrokernel,
        cartridge: Optional[ExecutableIKVCartridge] = None,
        mount_vm: bool = True,
        mount_dma: bool = True,
        R_vm: int = 500,
        max_traps: int = 32,
        dma_dtype: str = "fp32",
    ) -> Dict[str, object]:
        """
        Execute a verified `.ikv` cartridge with live in-transformer `SYSCALL` traps,
        Read-Only Global NoPE DMA pages (layer 11), and host `SyscallMicrokernel`
        capability enforcement on the REAL 24-layer grafted model!
        """
        active_cart = cartridge if cartridge is not None else self.cartridge
        if active_cart is None:
            raise ValueError("No cartridge mounted or passed to execute_cartridge_with_syscalls")

        device = prompt_ids.device
        L = self.vm_layout
        trap_slot = self.slot_map["SYSCALL_TRAP"]
        vm_tok_id = min(self.slot_map["VM_RUN"], int(self.text_config.vocab_size) - 1)
        sysret_tok_id = min(self.slot_map["SYSRET"], int(self.text_config.vocab_size) - 1)
        lm_fn_full = lambda h: self.compute_logits(h, include_unused=True)

        full_ids = torch.cat(
            [prompt_ids, torch.tensor([[vm_tok_id]], dtype=torch.long, device=device)],
            dim=1,
        )
        x_vm = self.make_vm_state(full_ids.shape[1], args, device=device)
        dma_page: Optional[DMAPage] = microkernel.current_dma_page if mount_dma else None

        traps_log: List[Dict[str, object]] = []
        total_passes = 0
        forward_calls = 0

        while True:
            out = self.forward_grafted(
                input_ids=full_ids,
                x_vm=x_vm,
                cartridge=active_cart,
                dma_page=dma_page if mount_dma else None,
                mount_vm=mount_vm,
                R_vm=R_vm,
                stop_on_halt=True,
                include_unused_logits=True,
            )
            forward_calls += 1
            total_passes += int(out["passes_executed"])

            final_vm = out["x_vm"][0, -1]
            trapped_val = final_vm[L.trapped]
            is_trapped_flag = float(trapped_val.item()) > 0.5
            is_running_flag = float(final_vm[L.running].item()) > 0.5
            h_post = out["last_hidden_state"][:, -1, :]

            # Emit trap check through REAL lm_head (all 201,024 tokens) + logit_softcap!
            emitted_tok, top1_logit, trap_margin = self.logit_writer.emit_trap_token(
                h_post, lm_fn_full, trapped_val
            )
            is_trap = emitted_tok == trap_slot

            if is_trapped_flag and not is_trap:
                raise RuntimeError(
                    f"VM latched trapped=1 but real lm_head argmax emitted {emitted_tok} "
                    f"(top1={top1_logit:.2f}, margin={trap_margin:.2f}) instead of SYSCALL_TRAP slot {trap_slot}!"
                )
            if is_trap and not is_trapped_flag:
                raise RuntimeError(
                    f"False-positive SYSCALL_TRAP slot {trap_slot} emitted when trapped=0 "
                    f"(top1={top1_logit:.2f}, margin={trap_margin:.2f}, pc={float(final_vm[L.pc].item()):.1f}, running={is_running_flag})!"
                )

            if is_trap:
                if len(traps_log) >= max_traps:
                    raise RuntimeError(
                        f"Cartridge {active_cart.program_name} exceeded max_traps={max_traps}"
                    )
                nr = int(round(float(final_vm[L.regs + 7].item())))
                a0 = int(round(float(final_vm[L.regs + 0].item())))
                a1 = int(round(float(final_vm[L.regs + 1].item())))
                a2 = int(round(float(final_vm[L.regs + 2].item())))
                pc = int(round(float(final_vm[L.pc].item())))

                ret_val, next_dma, entry = microkernel.handle_trap(
                    cartridge=active_cart,
                    nr=nr,
                    args=(a0, a1, a2),
                    pc=pc,
                    trap_token=emitted_tok,
                    dma_dtype=dma_dtype,
                )
                dma_page = next_dma if mount_dma else None
                traps_log.append({
                    "trap_index": len(traps_log) + 1,
                    "emitted_token_id": emitted_tok,
                    "top1_logit": round(top1_logit, 4),
                    "trap_margin": round(trap_margin, 4),
                    "sysret_token_id": sysret_tok_id,
                    "pc": pc,
                    "nr": nr,
                    "required_cap": entry.required_cap,
                    "args": [a0, a1, a2],
                    "allowed": entry.allowed,
                    "ret": ret_val,
                    "dma_len": entry.dma_len if mount_dma else 0,
                    "passes_in_segment": int(out["passes_executed"]),
                })

                # Resume at PC_syscall + 1 with `<|SYSRET|>` token & updated r0 + DMA page
                full_ids = torch.cat(
                    [prompt_ids, torch.tensor([[sysret_tok_id]], dtype=torch.long, device=device)],
                    dim=1,
                )
                x_vm = self.make_sysret_state(out["x_vm"], ret_val)
                continue

            # Halted (or budget exhausted when mount_vm=False ablation)
            r0 = float(final_vm[L.regs + 0].item())
            halted = not is_running_flag
            dec_int, dec_toks, margins = self.logit_writer.decode_3digits(
                h_post, lm_fn_full, vm_int=r0, trigger=1.0
            )
            return {
                "r0": r0,
                "halted": halted,
                "traps": len(traps_log),
                "trap_log": traps_log,
                "forward_calls": forward_calls,
                "total_passes_executed": total_passes,
                "final_non_trap_token_id": emitted_tok,
                "decoded_int": int(dec_int),
                "decoded_tokens": dec_toks,
                "digit_margins": [round(m, 4) for m in margins],
                "dma_mounted_len": dma_page.num_entries if dma_page is not None else 0,
            }


@torch.no_grad()
def fit_regime_b_markers(
    console: GraftedInkling2LoopConsole,
    task_hiddens: Dict[str, torch.Tensor],
    task_max_base_logits: Dict[str, torch.Tensor],
    prose_hiddens: torch.Tensor,
    prose_max_base_logits: torch.Tensor,
    margin_pos: float = 16.0,
    neg_target: float = -16.0,
    prose_target: float = -24.0,
    ridge_grid: Sequence[float] = (0.5, 5.0, 25.0, 100.0, 500.0, 2000.0, 10000.0),
) -> Dict[str, object]:
    """
    Closed-form prose-null-space ridge fit for ONLY unused `lm_head[200060..200063]` rows.
    Zero modifications to `lm_head[0..200057]`. Zero gradient descent.
    """
    device = console.unused_head_weight.device
    d = console.d_lang
    task_names = list(TASK_TO_SLOT.keys())

    # Assemble matrices on CPU/GPU in float64 for numerical rock-solidity
    H_tasks = {t: task_hiddens[t].detach().cpu().double() for t in task_names}
    M_tasks = {t: task_max_base_logits[t].detach().cpu().double() for t in task_names}
    H_prose = prose_hiddens.detach().cpu().double()
    M_prose = prose_max_base_logits.detach().cpu().double()

    def solve_for_lambda(lam: float, holdout_fold: Optional[int] = None, n_folds: int = 5) -> Dict[str, torch.Tensor]:
        W_out: Dict[str, torch.Tensor] = {}
        for t in task_names:
            pos_list, y_list, w_list = [], [], []
            for other in task_names:
                Ht = H_tasks[other]
                Mt = M_tasks[other]
                n_t = Ht.shape[0]
                if holdout_fold is not None:
                    mask = torch.arange(n_t) % n_folds != holdout_fold
                    Ht, Mt = Ht[mask], Mt[mask]
                pos_list.append(Ht)
                if other == t:
                    y_list.append(Mt + margin_pos)
                    w_list.append(torch.full((Ht.shape[0],), 3.0, dtype=torch.float64))
                else:
                    y_list.append(torch.full((Ht.shape[0],), neg_target, dtype=torch.float64))
                    w_list.append(torch.full((Ht.shape[0],), 2.0, dtype=torch.float64))
            # Prose null-space anchors
            Hp = H_prose
            if holdout_fold is not None:
                pmask = torch.arange(Hp.shape[0]) % n_folds != holdout_fold
                Hp = Hp[pmask]
            pos_list.append(Hp)
            y_list.append(torch.full((Hp.shape[0],), prose_target, dtype=torch.float64))
            w_list.append(torch.full((Hp.shape[0],), 4.0, dtype=torch.float64))

            X = torch.cat(pos_list, dim=0)  # (N, d)
            y = torch.cat(y_list, dim=0)    # (N,)
            sw = torch.sqrt(torch.cat(w_list, dim=0))
            Xw = X * sw.unsqueeze(-1)
            yw = y * sw

            # Dual Woodbury identity when N < d (instant even for d=2304!)
            N = Xw.shape[0]
            if N < d:
                K = Xw @ Xw.T + lam * torch.eye(N, dtype=torch.float64)
                alpha = torch.linalg.solve(K, yw)
                w = Xw.T @ alpha
            else:
                A = Xw.T @ Xw + lam * torch.eye(d, dtype=torch.float64)
                w = torch.linalg.solve(A, Xw.T @ yw)
            W_out[t] = w
        return W_out

    # Select best ridge lambda via 5-fold closed-form CV on training set
    best_lam = float(ridge_grid[0])
    best_score = -1e9
    cv_log: List[Dict[str, float]] = []
    n_folds = 5
    for lam in ridge_grid:
        correct, total, fp, p_total = 0, 0, 0, 0
        for fold in range(n_folds):
            W_fold = solve_for_lambda(float(lam), holdout_fold=fold, n_folds=n_folds)
            W_mat = torch.stack([W_fold[t] for t in task_names], dim=0)  # (4, d)
            for c_idx, t in enumerate(task_names):
                Ht, Mt = H_tasks[t], M_tasks[t]
                val_mask = torch.arange(Ht.shape[0]) % n_folds == fold
                Hv, Mv = Ht[val_mask], Mt[val_mask]
                scores = Hv @ W_mat.T  # (nv, 4)
                max_u, arg_u = scores.max(dim=-1)
                preds_ok = (arg_u == c_idx) & (max_u > Mv)
                correct += int(preds_ok.sum().item())
                total += int(Hv.shape[0])
            pmask = torch.arange(H_prose.shape[0]) % n_folds == fold
            Hpv, Mpv = H_prose[pmask], M_prose[pmask]
            pscores = Hpv @ W_mat.T
            pmax, _ = pscores.max(dim=-1)
            fp += int((pmax > Mpv).sum().item())
            p_total += int(Hpv.shape[0])
        acc = correct / max(total, 1)
        fpr = fp / max(p_total, 1)
        score = acc - 10.0 * fpr
        cv_log.append({"lambda": float(lam), "cv_acc": acc, "cv_fpr": fpr})
        if score > best_score:
            best_score = score
            best_lam = float(lam)

    # Final closed-form fit on 100% of training data with best_lam
    W_final = solve_for_lambda(best_lam, holdout_fold=None)
    console.unused_head_weight.zero_()
    row_norms: Dict[str, float] = {}
    for t, slot_id in console.task_to_slot.items():
        offset = slot_id - console.unpadded_vocab_size
        assert 0 <= offset < console.n_unused_slots, f"Slot {slot_id} out of unused range"
        w = W_final[t].to(device=device, dtype=torch.float32)
        console.unused_head_weight[offset].copy_(w)
        row_norms[t] = float(w.norm().item())
    console.regime_b_active = True

    return {
        "best_lambda": best_lam,
        "cv_log": cv_log,
        "row_norms": row_norms,
        "fitted_slots": dict(console.task_to_slot),
        "base_lm_head_rows_modified": 0,
    }
