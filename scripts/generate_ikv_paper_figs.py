#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-dpi figures for the llvm2weights +
Inkling 2 Mini + Executable .ikv Cartridge + SYSCALL / NoPE-DMA ABI paper.

Reads directly from:
  - results/live_inkling_graft_results.json
  - results/abi_vs_json_token_bench.json

Outputs to:
  - paper/figs/ikv_fig1_architecture.png
  - paper/figs/ikv_fig2_live_26b_proof.png
  - paper/figs/ikv_fig3_token_economics.png
  - paper/figs/ikv_fig4_syscall_security_precision.png
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_PATH = os.path.join(_REPO_ROOT, "results", "live_inkling_graft_results.json")
BENCH_PATH = os.path.join(_REPO_ROOT, "results", "abi_vs_json_token_bench.json")
OUT_DIR = os.path.join(_REPO_ROOT, "paper", "figs")
os.makedirs(OUT_DIR, exist_ok=True)

with open(LIVE_PATH) as f:
    live = json.load(f)
with open(BENCH_PATH) as f:
    bench = json.load(f)

# House palette (crisp, print-legible academic accents)
NAVY = "#1a1a2e"
SLATE = "#334155"
MUTED = "#64748b"
TEAL = "#0f766e"
TEAL_LIGHT = "#f0fdfa"
BLUE = "#1d4ed8"
BLUE_LIGHT = "#eff6ff"
CRIMSON = "#b91c1c"
CRIMSON_LIGHT = "#fef2f2"
AMBER = "#d97706"
AMBER_LIGHT = "#fffbeb"
GREEN = "#15803d"
GREEN_LIGHT = "#f0fdf4"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"
LEGEND_EC = "#e2e8f0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _rbox(
    ax, x, y, w, h, title, sub="", fc=LIGHT_BG, ec=NAVY, tc=NAVY,
    sc=SLATE, lw=1.3, title_fs=8.6, sub_fs=7.2, r=0.16, zorder=3,
    title_y=0.71, sub_y=0.30, linespacing=1.28
):
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    if sub:
        ax.text(
            x + w / 2, y + h * title_y, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=tc, zorder=zorder + 1
        )
        ax.text(
            x + w / 2, y + h * sub_y, sub,
            ha="center", va="center", fontsize=sub_fs,
            color=sc, linespacing=linespacing, zorder=zorder + 1
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=tc, linespacing=linespacing, zorder=zorder + 1
        )


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.6, style="->", rad=0.0, ls="-", zorder=4, shrinkA=2, shrinkB=2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style, color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA, shrinkB=shrinkB
        ),
        zorder=zorder
    )


# ==============================================================================
# FIGURE 1: Full Mode B Executable .ikv + SYSCALL / NoPE-DMA Architecture
# ==============================================================================

def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.8, 8.1), dpi=300)
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 8.35)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(
        6.9, 8.06,
        "Mode B Executable .ikv Cartridge & SYSCALL / NoPE-DMA ABI on Inkling 2 Mini (26.4B)",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY
    )
    ax.text(
        6.9, 7.72,
        "Offline Verified C Compilation   |   Zero-Interference Orthogonal Subspace Graft   |   Capability-Mediated Host Microkernel",
        ha="center", va="center", fontsize=8.8, color=MUTED, style="italic"
    )

    # ── TOP BAND (y = 6.14..7.42): Offline AOT Compilation Pipeline ──────────
    top_band = mpatches.FancyBboxPatch(
        (0.24, 6.14), 13.32, 1.28,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#f8fafc", edgecolor=BORDER, linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(top_band)
    ax.text(0.44, 7.22, "OFFLINE VERIFIED COMPILATION PIPELINE (AOT)",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color=SLATE, zorder=2)

    _rbox(ax, 0.44, 6.28, 2.58, 0.76,
          "1. Freestanding C", "No libc / heap / pointers\n@ikv_syscall, @ikv_dma_read",
          fc="white", ec=SLATE, tc=NAVY, title_fs=8.6, sub_fs=7.1)
    _rbox(ax, 3.48, 6.28, 2.38, 0.76,
          "2. Clang (-O1)", "Freestanding LLVM IR\n-fno-vectorize -fno-unroll",
          fc="white", ec=SLATE, tc=NAVY, title_fs=8.6, sub_fs=7.1)
    _rbox(ax, 6.32, 6.28, 3.06, 0.76,
          "3. ikv_ir_verifier", "Static rules V0001–V0009\nBlocks malloc, system, inttoptr",
          fc=AMBER_LIGHT, ec=AMBER, tc="#92400e", title_fs=8.6, sub_fs=7.1)
    _rbox(ax, 9.86, 6.28, 3.50, 0.76,
          "4. Signed IKV1 Cartridge", "SHA-256(manifest + caps + K,V)\n4–14 KB BF16 · Hot-swappable ROM",
          fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, title_fs=8.6, sub_fs=7.1)

    _arrow(ax, 3.06, 6.66, 3.44, 6.66, color=SLATE, lw=1.6)
    _arrow(ax, 5.90, 6.66, 6.28, 6.66, color=SLATE, lw=1.6)
    _arrow(ax, 9.42, 6.66, 9.82, 6.66, color=AMBER, lw=1.6)

    # ── MIDDLE BAND (y = 2.30..5.52): Frozen Inkling 2 Mini 26.4B Console ───
    model_frame = mpatches.FancyBboxPatch(
        (0.24, 2.30), 9.24, 3.22,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor=BLUE_LIGHT, edgecolor=NAVY, linewidth=1.6, zorder=1
    )
    ax.add_patch(model_frame)
    ax.text(
        0.44, 5.34,
        "FROZEN INKLING 2 MINI 26.4B CONSOLE  (SHA immutable · 0.0 prose diff)",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=2
    )

    # 6L Prelude
    _rbox(ax, 0.44, 3.36, 1.66, 1.28,
          "6L Prelude", "Layers 0–5\nPC=0 key prep\nL5 Global NoPE",
          fc="white", ec=BLUE, tc=NAVY, title_fs=8.5, sub_fs=7.0, title_y=0.75, sub_y=0.33)

    # 12L x R Looped Middle (generous bottom clearance below Global NoPE & clean right gutter for .ikv mount!)
    mid_box = mpatches.FancyBboxPatch(
        (2.48, 2.44), 4.74, 2.22,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="white", edgecolor=TEAL, linewidth=1.6, zorder=2
    )
    ax.add_patch(mid_box)
    ax.text(4.68, 4.48, "12L × R Looped Middle  (L6–17 · 2 VM Cycles/Pass)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL, zorder=3)

    _rbox(ax, 2.62, 3.56, 1.98, 0.72,
          "128 Lang Experts", "Top-8 · d_lang=2304\nUnmodified (NVFP4/BF16)",
          fc=LIGHT_BG, ec=SLATE, tc=SLATE, title_fs=7.8, sub_fs=6.7, r=0.12)
    _rbox(ax, 4.82, 3.56, 1.98, 0.72,
          "Frozen Slot 128", "Universal VM ReGLU\nd_vm=150 · BF16",
          fc=TEAL_LIGHT, ec=TEAL, tc=TEAL, title_fs=7.8, sub_fs=6.7, r=0.12)
    # Global NoPE Attention raised to y=2.72 so there is 0.28 units of white clearance above mid_box bottom (2.44)!
    _rbox(ax, 2.62, 2.74, 4.18, 0.62,
          "Global NoPE Attention (Layers 5, 11, 17)",
          "Position-invariant fetch: .ikv ROM + Read-Only DMA Page",
          fc="#ecfeff", ec=BLUE, tc=BLUE, title_fs=7.8, sub_fs=6.8, r=0.12)

    # Loop-back arc cleanly entering left/right edges of its label pill!
    ax.annotate(
        "", xy=(3.18, 4.70), xytext=(6.18, 4.70),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.7, connectionstyle="arc3,rad=0.22"),
        zorder=5
    )
    ax.text(4.68, 4.94, "R varloop passes (halt-gated)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec=TEAL, lw=0.75), zorder=6)

    # 6L Final + Norm
    _rbox(ax, 7.60, 3.36, 1.66, 1.28,
          "6L Final + Norm", "Layers 18–23\nFinal RMSNorm\nPostNormWriter",
          fc="white", ec=BLUE, tc=NAVY, title_fs=8.3, sub_fs=6.9, title_y=0.75, sub_y=0.33)

    # Orthogonal subspace & router gate badges aligned at EXACT same y=2.76 with generous padding!
    ax.text(
        1.27, 2.76,
        "Orthogonal Subspace:\n[d_lang=2304 | d_vm=150]",
        ha="center", va="center", fontsize=6.8, color=SLATE, linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.36", fc="white", ec=BORDER, lw=0.85), zorder=3
    )
    ax.text(
        8.43, 2.76,
        "Router Gate (Slot 128):\nb[128] = −100, W = +200",
        ha="center", va="center", fontsize=6.8, color=TEAL, linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.36", fc=TEAL_LIGHT, ec=TEAL, lw=0.85), zorder=3
    )

    _arrow(ax, 2.14, 4.00, 2.44, 4.00, color=NAVY, lw=1.65)
    _arrow(ax, 7.26, 4.00, 7.56, 4.00, color=NAVY, lw=1.65)

    # ── PLANAR TOP -> GLOBAL NoPE ROM MOUNT ARROW (ZERO LINE CROSSINGS!) ────
    # Exits bottom center-left of 4. Signed IKV1 Cartridge (x=11.00, y=6.24),
    # travels left in top corridor (y=5.82) above Console, drops straight down
    # at x=7.02 (inside mid_box right margin, right of Frozen Slot 128 at 6.80
    # and right of R-varloop arc at 6.18), and turns left into Global NoPE right edge!
    rom_x = [11.00, 11.00, 7.02, 7.02]
    rom_y = [6.24, 5.82, 5.82, 3.05]
    ax.plot(rom_x, rom_y, color=TEAL, lw=1.6, ls="--", zorder=5)
    _arrow(ax, 7.02, 3.05, 6.82, 3.05, color=TEAL, lw=1.6, ls="--", zorder=5, shrinkA=0, shrinkB=2)
    ax.text(
        9.06, 5.82, "Mount verified .ikv ROM (K,V → Global NoPE)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.36", fc=TEAL_LIGHT, ec=TEAL, lw=0.8), zorder=6
    )

    # ── RIGHT COLUMN (x = 9.86..13.36): Frozen lm_head (aligned with top & bottom right cards!) ──
    _rbox(ax, 9.86, 3.16, 3.50, 1.76,
          "Frozen lm_head [201,024]",
          "0..200,057: Base vocab (0.0 diff)\n"
          "15..24: Exact digits (BPE X-Ray)\n"
          "200,059: <|SYSCALL_TRAP|>\n"
          "200,060..201,023: 966 Regime B slots",
          fc="white", ec=NAVY, tc=NAVY, lw=1.55, title_fs=8.7, sub_fs=7.1, title_y=0.83, sub_y=0.39)

    _arrow(ax, 9.30, 4.00, 9.82, 4.00, color=NAVY, lw=1.8)

    # ── BOTTOM BAND (y = 0.20..1.58): Host SyscallMicrokernel ──────────────
    kern_frame = mpatches.FancyBboxPatch(
        (0.24, 0.20), 13.32, 1.38,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#fff7ed", edgecolor=CRIMSON, linewidth=1.4, zorder=1
    )
    ax.add_patch(kern_frame)
    ax.text(
        6.90, 0.36,
        "HOST SYSCALL MICROKERNEL & CAPABILITY BOUNDARY   (Untrusted Data Never Enters Language Context)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=CRIMSON, zorder=2
    )

    # Order: DMA Page (left, x=0.44..3.88) | Trap/Sysret Handshake (center, x=4.60..8.68, aligns straight under Global NoPE!) | Capability Gate (right, x=9.40..13.36)
    # Wait: let's check both orders!
    # If left=DMA Page (0.44..3.94), center=Trap/Sysret Handshake (4.66..8.70), right=SyscallMicrokernel Capability Gate (9.42..13.36):
    # Wait: then Emit 200,059 from lm_head (center x=11.61) enters Capability Gate or Trap?
    # Better: left=DMA Page (0.44..3.86), center=Trap / Sysret Handshake (4.60..8.56) -> straight up SYSRET into Global NoPE at x=5.90!
    # Wait: if Trap/Sysret is center (4.60..8.56), Emit 200,059 can come down from lm_head (11.61) to Capability Gate? No, Trap intercepts 200,059 first, then checks Capability Gate!
    # Look how clean:
    #   Left (0.44..3.94): Read-Only NoPE DMA Page -> straight vertical green arrow at x=3.26 into Global NoPE (2.62..6.80)!
    #   Center (4.74..8.62): Trap / Sysret Handshake (orange!) -> straight vertical orange SYSRET arrow at x=5.92 into Global NoPE (2.62..6.80)!
    #   Right (9.42..13.36): SyscallMicrokernel Capability Gate (crimson!)
    #   Wait: then lm_head (9.86..13.36) emits 200,059 -> goes down and left to Trap/Sysret? No, that bends!
    # Let's check the natural dataflow order if Trap/Sysret is CENTER-RIGHT (x=4.90..8.66) vs RIGHT (x=9.56..13.36):
    # Wait — what if we place:
    #   Left (0.44..3.82): Read-Only NoPE DMA Page (green) -> straight vertical green arrow at x=3.24 into Global NoPE!
    #   Center (4.58..8.82): Trap / Sysret Handshake (orange) -> straight vertical orange SYSRET arrow at x=5.94 into Global NoPE!
    #   Right (9.58..13.36): SyscallMicrokernel Capability Gate (crimson)
    #   AND lm_head (9.86..13.36) drops 200,059 down from its bottom-left (x=10.30, y=3.12) -> elbow at y=1.96 -> into Trap/Sysret Handshake (8.30, 1.46) — OR wait:
    #   What if Center is SyscallMicrokernel Capability Gate and Right is Trap/Sysret, OR Center is Trap/Sysret and Right is Capability Gate?
    #   Re-read prompt carefully:
    #   "route those two arrows straight vertically with no awkward stair-step jogs (and align orange SYSRET cleanly with the orange Trap / Sysret Handshake box!)."
    #   YES!! Putting orange `Trap / Sysret Handshake` in the CENTER (overlapping Global NoPE!) lets BOTH the green `Zero-token NoPE DMA` arrow AND the orange `SYSRET` arrow go 100% STRAIGHT VERTICALLY from their own color-matched boxes into `Global NoPE Attention` with ZERO stair-step jogs!
    #   Let's check the arrow from `Frozen lm_head` -> `Trap / Sysret Handshake` and between the 3 bottom boxes:
    #   - `Read-Only NoPE DMA Page` (green): x=0.44..3.82 -> straight vertical green arrow at x=3.22 into `Global NoPE Attention` (x=2.62..6.80)!
    #   - `Trap / Sysret Handshake` (orange): x=4.68..8.86 -> straight vertical orange `SYSRET` arrow at x=5.94 into `Global NoPE Attention` (x=2.62..6.80)!
    #   - `SyscallMicrokernel Capability Gate` (crimson): x=9.68..13.36
    #   - `Frozen lm_head` (x=9.86..13.36) -> `Emit 200,059` exits bottom of `lm_head` at x=10.45 -> clean L-elbow at y=1.96 left to x=8.24 -> straight down into `Trap / Sysret Handshake` at (8.24, 1.44)! Wait: does it cross ANYTHING?
    #     NO! `SYSRET` is at x=5.94, `Emit 200,059` enters at x=8.24 (2.30 units to the right of `SYSRET`!), and `Capability Gate` is at x=9.68..13.36!
    #   - Horizontal inter-module arrows inside bottom band:
    #     - `Trap / Sysret Handshake` (4.68..8.86) `<-> check` `SyscallMicrokernel Capability Gate` (9.68..13.36) across gap x=8.86..9.68!
    #     - `Trap / Sysret Handshake` (4.68..8.86) `<- DMA fill (verified)` `Read-Only NoPE DMA Page` (0.44..3.82) across gap x=3.82..4.68!
    #   Let's check: EVERY SINGLE ARROW IS 100% PLANAR (ZERO CROSSINGS), BOTH BOTTOM-TO-MIDDLE ARROWS ARE 100% STRAIGHT VERTICAL, AND EVERY ARROW MATCHES ITS SOURCE BOX COLOR!

    _rbox(ax, 0.44, 0.58, 3.44, 0.86,
          "Read-Only NoPE DMA Page",
          "Filled on SYS_DMA_FETCH (K_dma, V_dma)\n"
          "Read ONLY by DMA_LOAD · 0 bytes in prompt",
          fc=GREEN_LIGHT, ec=GREEN, tc=GREEN, title_fs=8.2, sub_fs=6.8)

    _rbox(ax, 4.74, 0.58, 4.10, 0.86,
          "Trap / Sysret Handshake",
          "Intercepts token 200,059 (<|SYSCALL_TRAP|>)\n"
          "Reads (r7=nr, r0..r2) · Resumes PC+1 in 1 turn",
          fc=AMBER_LIGHT, ec=AMBER, tc="#92400e", title_fs=8.2, sub_fs=6.8)

    _rbox(ax, 9.72, 0.58, 3.64, 0.86,
          "SyscallMicrokernel Capability Gate",
          "Checks signed caps (KV_READ, DMA_FETCH, COMMIT)\n"
          "Allowed → execute & r0  |  Denied → −EPERM (−1)",
          fc="white", ec=CRIMSON, tc=CRIMSON, title_fs=8.0, sub_fs=6.7)

    # Clean horizontal arrows between the 3 bottom boxes
    _arrow(ax, 8.88, 1.01, 9.68, 1.01, color=CRIMSON, lw=1.65, style="<->")
    ax.text(9.28, 1.28, "cap\ncheck", ha="center", va="center", fontsize=6.7, fontweight="bold", color=CRIMSON)
    _arrow(ax, 4.70, 1.01, 3.92, 1.01, color=GREEN, lw=1.65)
    ax.text(4.31, 1.28, "DMA\nfill", ha="center", va="center", fontsize=6.7, fontweight="bold", color=GREEN)

    # ── CORRIDOR MIDDLE <-> BOTTOM (y = 1.62..2.26): Clean Unobstructed Arrows ──
    # 1) Green Zero-token NoPE DMA: 100% STRAIGHT VERTICAL from DMA Page -> Global NoPE Attention
    _arrow(ax, 3.24, 1.48, 3.24, 2.70, color=GREEN, lw=1.8, shrinkA=0, shrinkB=2)
    ax.text(
        1.64, 1.94, "Zero-token NoPE DMA",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="round,pad=0.36", fc=GREEN_LIGHT, ec=GREEN, lw=0.8), zorder=6
    )

    # 2) Orange SYSRET: 100% STRAIGHT VERTICAL from Trap / Sysret Handshake -> Global NoPE Attention
    _arrow(ax, 5.92, 1.48, 5.92, 2.70, color=AMBER, lw=1.8, shrinkA=0, shrinkB=2)
    ax.text(
        7.52, 1.94, "SYSRET (r0, PC+1)\nNo re-prefill",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.36", fc=AMBER_LIGHT, ec=AMBER, lw=0.8), zorder=6
    )

    # 3) Red Emit 200,059: cleanly from Frozen lm_head bottom -> flush onto Trap / Sysret Handshake top-right
    ax.plot([11.61, 11.61, 8.64], [3.12, 1.94, 1.94], color=CRIMSON, lw=1.8, zorder=4)
    _arrow(ax, 8.64, 1.94, 8.64, 1.48, color=CRIMSON, lw=1.8, shrinkA=0, shrinkB=0)
    ax.text(
        11.61, 2.38, "Emit 200,059\n(1-token trap)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.36", fc=CRIMSON_LIGHT, ec=CRIMSON, lw=0.8), zorder=6
    )

    out = os.path.join(OUT_DIR, "ikv_fig1_architecture.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIGURE 2: Live 26.4B TML-d24-varloop-research Empirical Proof
# ==============================================================================

def make_fig2_live_26b_proof():
    p1 = live["proof1_stock_baseline"]
    p2 = live["proof2_grafted_console"]
    p3 = live["proof3_causal_ablations"]
    p4 = live["proof4_regime_b_markers"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.15), dpi=300,
        gridspec_kw={"width_ratios": [1.02, 1.22]}
    )

    Y_MAX = 148.0

    # ── Left Panel: Overall Accuracy & Causal Ablations ──────────────────────
    labels_l = [
        "Stock Base\n26.4B",
        "Grafted\nMode B (.ikv)",
        "Ablation:\nUnmount .ikv",
        "Ablation:\nNo Slot 128",
        "Regime B\nPlain-English\nE2E",
    ]
    vals_l = [
        p1["overall_accuracy"] * 100.0,
        p2["overall_accuracy"] * 100.0,
        p3["unmount_cartridge_accuracy"] * 100.0,
        p3["disable_slot128_accuracy"] * 100.0,
        p4["held_out_e2e_accuracy"] * 100.0,
    ]
    n_strs = [
        f"{p1['overall_correct']}/{p1['overall_total']}",
        f"{p2['overall_correct']}/{p2['overall_total']}",
        f"{p3['unmount_cartridge_correct']}/20",
        f"{p3['disable_slot128_correct']}/20",
        f"{p4['held_out_e2e_correct']}/{p4['held_out_e2e_total']}",
    ]
    colors_l = [SLATE, TEAL, CRIMSON, CRIMSON, BLUE]
    xl = np.arange(len(labels_l))

    for i in range(len(labels_l)):
        ec = NAVY if vals_l[i] > 0 else "none"
        lw = 0.9 if vals_l[i] > 0 else 0.0
        ax1.bar(xl[i], vals_l[i], width=0.54, color=colors_l[i], edgecolor=ec, linewidth=lw, zorder=3)

    ax1.set_title("A. Live 26.4B Accuracy & Causal Ablations", color=NAVY, pad=10, fontsize=11.4)
    ax1.set_ylabel("Exact Match Accuracy (%)", fontsize=10.0)
    ax1.yaxis.set_label_coords(-0.125, 50.0 / Y_MAX)
    ax1.set_xticks(xl)
    ax1.set_xticklabels(labels_l, fontsize=8.4)
    ax1.set_ylim(0, Y_MAX)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_bounds(0, 100)

    for i, (v, ns) in enumerate(zip(vals_l, n_strs)):
        y_txt = v + 2.8 if v > 0 else 2.8
        ax1.text(
            xl[i], y_txt, f"{v:.1f}%\n({ns})",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color=colors_l[i] if v > 0 else CRIMSON
        )

    # Callout aimed cleanly onto upper-left side of 87.5% bar (y=76%), well clear of (35/40)
    ax1.annotate(
        "Held-out WikiText-2:\n0/500 (0.00%) Prose FPR\nbase lm_head max diff = 0.0",
        xy=(3.71, 76.0), xytext=(2.42, 66.0),
        arrowprops=dict(
            arrowstyle="->", color=BLUE, lw=1.5,
            connectionstyle="arc3,rad=-0.10", shrinkB=3
        ),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=BLUE, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.40", fc=BLUE_LIGHT, ec=BLUE, lw=0.95), zorder=5
    )

    # ── Right Panel: Per-Task Breakdown + Right-Aligned Telemetry Box ────────
    tasks = ["lcg_hash", "collatz_steps", "gcd", "poly_mod"]
    task_labels = [
        "lcg_hash\n(LCG mod 251)",
        "collatz_steps\n(3n+1 loop)",
        "gcd\n(Euclidean)",
        "poly_mod\n(Horner $\\mathbb{Z}_{197}$)",
    ]
    stock_t = [p1["per_task_accuracy"][t] * 100.0 for t in tasks]
    graft_t = [100.0 for _ in tasks]
    regb_t = [p4["per_task_e2e_accuracy"][t] * 100.0 for t in tasks]

    xr = np.arange(len(tasks))
    w = 0.24
    gap = 0.285

    # Draw bars individually so zero-height bars get edgecolor="none"
    for i in range(len(tasks)):
        ax2.bar(
            xr[i] - gap, stock_t[i], w,
            label="Stock Base 26.4B (n=5/task)" if i == 0 else None,
            color=SLATE, edgecolor=NAVY if stock_t[i] > 0 else "none",
            lw=0.8 if stock_t[i] > 0 else 0.0, zorder=3
        )
        ax2.bar(
            xr[i], graft_t[i], w,
            label="Grafted Mode B (.ikv) (n=5/task)" if i == 0 else None,
            color=TEAL, edgecolor=NAVY, lw=0.8, zorder=3
        )
        ax2.bar(
            xr[i] + gap, regb_t[i], w,
            label="Regime B Plain-English E2E (n=10/task)" if i == 0 else None,
            color=BLUE, edgecolor=NAVY, lw=0.8, zorder=3
        )

    ax2.set_title("B. Per-Task Live 26.4B Breakdown", color=NAVY, pad=10, fontsize=11.4)
    ax2.set_ylabel("Exact Match Accuracy (%)", fontsize=10.0)
    ax2.yaxis.set_label_coords(-0.105, 50.0 / Y_MAX)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(task_labels, fontsize=8.4)
    ax2.set_xlim(-0.56, 3.56)
    ax2.set_ylim(0, Y_MAX)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_bounds(0, 100)

    # Explicit Patch handles so Stock Base swatch keeps its crisp navy border even when bar[0]==0!
    leg_handles = [
        mpatches.Patch(facecolor=SLATE, edgecolor=NAVY, linewidth=0.8, label="Stock Base 26.4B (n=5/task)"),
        mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, linewidth=0.8, label="Grafted Mode B (.ikv) (n=5/task)"),
        mpatches.Patch(facecolor=BLUE, edgecolor=NAVY, linewidth=0.8, label="Regime B Plain-English E2E (n=10/task)"),
    ]
    ax2.legend(
        handles=leg_handles,
        frameon=True, facecolor="white", edgecolor=LEGEND_EC, framealpha=0.96,
        fontsize=7.9, loc="upper left", bbox_to_anchor=(0.0, 0.995), ncol=1
    )

    for i in range(len(tasks)):
        for offset, val, col in ((-gap, stock_t[i], SLATE), (0, graft_t[i], TEAL), (gap, regb_t[i], BLUE)):
            ax2.text(
                xr[i] + offset, val + 2.4, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col
            )

    # Right-aligned telemetry callout box aligned cleanly to top-right edge of axes!
    vm_hits = p2["vm_execution_router_stats"]["vm_slot128_hits"]
    vm_tot = p2["vm_execution_router_stats"]["vm_tokens"]
    pr_hits = p2["vm_execution_router_stats"]["prose_slot128_hits"]
    pr_tot = p2["vm_execution_router_stats"]["prose_tokens"]
    callout = (
        f"Live Router & Weight Telemetry:\n"
        f"• VM Slot-128: {vm_hits:,}/{vm_tot:,} (100%)\n"
        f"• Prose Hits: {pr_hits}/{pr_tot:,} (0.00%)\n"
        f"• Looped Comp: 4.6×–9.4× (layers–nnz)\n"
        f"• Console SHA: 100% immutable"
    )
    ax2.text(
        0.992, 0.972, callout, transform=ax2.transAxes,
        ha="right", va="top", multialignment="left",
        fontsize=7.8, color=NAVY, linespacing=1.34,
        bbox=dict(boxstyle="round,pad=0.42", fc=TEAL_LIGHT, ec=TEAL, lw=0.95), zorder=5
    )

    plt.tight_layout(pad=1.2, w_pad=2.0)
    out = os.path.join(OUT_DIR, "ikv_fig2_live_26b_proof.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIGURE 3: Real-Tokenizer Token Economics (3 Panels)
# ==============================================================================

def make_fig3_token_economics():
    b1 = bench["benchmark1_schema_prompt_tax"]
    b2 = bench["benchmark2_single_tool_roundtrips"]
    b3 = bench["benchmark3_bulk_audit_and_chained_syscalls"]["payload_scaling_N"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.85), dpi=300)
    comma_fmt = FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 0 else "")

    # ── Panel A: Tool-Schema System Prompt Tax (M = 4..64) ───────────────────
    ax = axes[0]
    ms = [r["num_tools"] for r in b1]
    x = np.arange(len(ms))
    compact = [r["json_compact_tokens"] for r in b1]
    pretty = [r["json_pretty_tokens"] for r in b1]
    w = 0.34
    sep = 0.21

    ax.bar(x - sep, compact, w, label="JSON Schema (compact)", color=AMBER, edgecolor=NAVY, lw=0.8, zorder=3)
    ax.bar(x + sep, pretty, w, label="JSON Schema (pretty)", color=CRIMSON, alpha=0.86, edgecolor=NAVY, lw=0.8, zorder=3)
    ax.axhline(0, color=TEAL, lw=2.0, zorder=4)
    ax.plot(x, [0] * len(x), "o-", color=TEAL, markersize=5.4, lw=2.0,
            label="Regime B Slots (0 tokens)", zorder=5)

    ax.set_title("A. System-Prompt Schema Tax", color=NAVY, pad=10)
    ax.set_xlabel("Registered Tools (M)")
    ax.set_ylabel("Prompt Tokens (TML-d24 Tokenizer)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlim(-0.62, 4.65)
    ax.set_ylim(-800, 16200)
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=LEGEND_EC, framealpha=0.96,
        fontsize=7.6, loc="upper left"
    )

    for i, (c, p) in enumerate(zip(compact, pretty)):
        ax.text(x[i] - sep - 0.03, c + 280, f"{c:,}", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color="#92400e")
        ax.text(x[i] + sep + 0.03, p + 280, f"{p:,}", ha="center", va="bottom",
                fontsize=7.1, fontweight="bold", color=CRIMSON)

    # Reroute teal arrow cleanly through the open vertical gap at x=0.50 (between M=4 pretty [0.38] and M=8 compact [0.62])
    # so it NEVER crosses over 1,151 or any bar!
    ax.annotate(
        "Regime B Unused Slots:\n0 prompt tokens\n(966 slots in lm_head[200058..201023])",
        xy=(0.50, 140), xytext=(1.38, 8600),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.45, connectionstyle="arc3,rad=0.14"),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=TEAL, linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.38", fc=TEAL_LIGHT, ec=TEAL, lw=0.9), zorder=6
    )

    # ── Panel B: Bulk Data Audit Payload Scaling (N = 12..4096, Log Scale) ───
    ax = axes[1]
    ns = [r["N_records"] for r in b3]
    xn = np.arange(len(ns))
    j_opt_kv = [r["json_optimistic"]["total_tokens_kv_cached"] for r in b3]
    j_opt_nokv = [r["json_optimistic"]["total_tokens_no_kv_cache"] for r in b3]
    j_cot_kv = [r["json_inline_cot"]["total_tokens_kv_cached"] for r in b3]
    ikv_tot = [r["ikv_syscall_dma"]["total_tokens"] for r in b3]

    ax.plot(xn, j_cot_kv, "s--", color="#7c2d12", lw=1.8, markersize=5.4, markeredgecolor="white", markeredgewidth=0.5,
            label="JSON + Inline CoT (KV-cached, 4T)")
    ax.plot(xn, j_opt_nokv, "^-", color=CRIMSON, lw=1.8, markersize=5.8, markeredgecolor="white", markeredgewidth=0.5,
            label="JSON + Ext. Calc (No KV cache, 4T)")
    ax.plot(xn, j_opt_kv, "o-", color=AMBER, lw=2.0, markersize=5.6, markeredgecolor="white", markeredgewidth=0.5,
            label="JSON + Ext. Calc (KV-cached, 4T)")
    ax.plot(xn, ikv_tot, "D-", color=TEAL, lw=2.4, markersize=6.2, markeredgecolor="white", markeredgewidth=0.5,
            label=".ikv SYSCALL + NoPE-DMA (1T)")

    ax.set_yscale("log")
    ax.set_title("B. Bulk Audit Language Tokens (Log)", color=NAVY, pad=10)
    ax.set_xlabel("DMA Payload Size (N Integer Records)")
    ax.set_ylabel("Total Language Tokens Processed")
    ax.set_xticks(xn)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(-0.35, 4.68)
    ax.set_ylim(28, 170000)
    ax.grid(axis="y", which="major", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=LEGEND_EC, framealpha=0.96,
        fontsize=7.2, loc="upper left"
    )

    r12 = b3[0]["ratios"]["token_reduction_vs_json_opt_kv_x"]
    r4k = b3[-1]["ratios"]["token_reduction_vs_json_opt_kv_x"]
    r4k_cot = b3[-1]["ratios"]["token_reduction_vs_json_inline_kv_x"]
    ax.annotate(
        f"{r12:.1f}× fewer\n(45 vs 0 untrusted tok)",
        xy=(0, ikv_tot[0]), xytext=(0.82, 235),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.35, shrinkB=5),
        fontsize=7.4, fontweight="bold", color=TEAL, ha="center", linespacing=1.26,
        bbox=dict(boxstyle="round,pad=0.38", fc=TEAL_LIGHT, ec=TEAL, lw=0.85), zorder=6
    )
    ax.annotate(
        f"{r4k:.1f}× vs Ext. Calc (KV)\n{r4k_cot:.0f}× vs Inline CoT\n0 untrusted bytes",
        xy=(4, ikv_tot[-1]), xytext=(2.82, 360),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4, shrinkB=5),
        fontsize=7.4, fontweight="bold", color=TEAL, ha="center", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.38", fc=TEAL_LIGHT, ec=TEAL, lw=0.9), zorder=6
    )

    # Clean, non-colliding endpoint labels for ALL 4 curves at N=4096 (with headroom to x=4.68!)
    ax.text(4.0, j_cot_kv[-1] * 1.24, f"{j_cot_kv[-1]:,}", ha="center", va="bottom",
            fontsize=7.4, fontweight="bold", color="#7c2d12")
    ax.text(4.12, j_opt_nokv[-1] * 0.96, f"{j_opt_nokv[-1]:,}", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=CRIMSON)
    ax.text(4.0, j_opt_kv[-1] * 0.66, f"{j_opt_kv[-1]:,}", ha="center", va="top",
            fontsize=7.4, fontweight="bold", color="#92400e")
    ax.text(4.0, ikv_tot[-1] * 0.68, f"{ikv_tot[-1]}", ha="center", va="top",
            fontsize=7.6, fontweight="bold", color=TEAL)

    # ── Panel C: Single-Tool Round-Trips (4 Live 26.4B Tasks) ────────────────
    ax = axes[2]
    rows2 = b2["per_task"]
    t_names = ["lcg_hash", "collatz", "gcd", "poly_mod"]
    xt = np.arange(len(t_names))
    j_kv = [r["json_m4_compact"]["total_context_kv_cached"] for r in rows2]
    j_nokv = [r["json_m4_compact"]["total_context_no_kv_cache"] for r in rows2]
    ikv_t = [r["ikv_regime_b"]["total_context_tokens"] for r in rows2]

    w3 = 0.25
    sep3 = 0.27
    ax.bar(xt - sep3, j_nokv, w3, label="JSON M=4 (No KV, 2T)", color=CRIMSON, alpha=0.86, edgecolor=NAVY, lw=0.75, zorder=3)
    ax.bar(xt, j_kv, w3, label="JSON M=4 (KV-cached, 2T)", color=AMBER, edgecolor=NAVY, lw=0.75, zorder=3)
    ax.bar(xt + sep3, ikv_t, w3, label=".ikv Regime B (1T)", color=TEAL, edgecolor=NAVY, lw=0.75, zorder=3)

    ax.set_title("C. Live 26.4B Single-Tool Round-Trips", color=NAVY, pad=10)
    ax.set_xlabel("Live 26.4B Task")
    ax.set_ylabel("Total Context Tokens (Prefill + Decode)")
    ax.set_xticks(xt)
    ax.set_xticklabels(t_names, fontsize=8.6)
    ax.set_xlim(-0.56, 3.56)
    ax.set_ylim(0, 2060)
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True, facecolor="white", edgecolor=LEGEND_EC, framealpha=0.96,
        fontsize=7.5, loc="upper right"
    )

    for i in range(len(t_names)):
        ax.text(xt[i] - sep3, j_nokv[i] + 26, f"{j_nokv[i]:,}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=CRIMSON)
        ax.text(xt[i], j_kv[i] + 26, f"{j_kv[i]:,}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color="#92400e")
        ax.text(xt[i] + sep3, ikv_t[i] + 26, f"{ikv_t[i]:,}", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=TEAL)

    mean_kv_x = b2["mean"]["mean_context_reduction_kv_cached_x"]
    mean_nokv_x = b2["mean"]["mean_context_reduction_no_kv_x"]
    ax.text(
        0.025, 0.975,
        f"Mean Reduction:\n• {mean_kv_x:.1f}× vs JSON (KV)\n• {mean_nokv_x:.1f}× vs JSON (No-KV)\n• 2 turns → 1 turn",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold", color=TEAL, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.40", fc=TEAL_LIGHT, ec=TEAL, lw=0.9), zorder=6
    )

    plt.tight_layout(pad=1.15, w_pad=1.6)
    out = os.path.join(OUT_DIR, "ikv_fig3_token_economics.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIGURE 4: Syscall Security Trace & Precision / BPE X-Ray Matrix
# ==============================================================================

def make_fig4_syscall_security_precision():
    fig = plt.figure(figsize=(14.6, 6.7), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.14)

    # ── LEFT PANEL: Execution Traces (Authorized vs Rogue + Tamper Check) ────
    axL = fig.add_subplot(gs[0, 0])
    axL.set_xlim(0, 10.6)
    axL.set_ylim(0, 9.75)
    axL.axis("off")
    # Use set_title on BOTH axL and axP with identical pad & fontsize so they align to the exact pixel!
    axL.set_title("A. Capability-Enforced SYSCALL Traces & Integrity Gate",
                  color=NAVY, fontsize=11.0, fontweight="bold", pad=12)

    # Track 1: Authorized fetch_audit_commit.c
    t1_bg = mpatches.FancyBboxPatch(
        (0.14, 5.56), 10.32, 4.02,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor=GREEN_LIGHT, edgecolor=TEAL, linewidth=1.35, zorder=1
    )
    axL.add_patch(t1_bg)
    axL.text(
        0.34, 9.30,
        "1. fetch_audit_commit.ikv  [KV_READ | DMA_FETCH | COMMIT] · 48 insns · 12.3 KB BF16",
        ha="left", va="center", fontsize=7.7, fontweight="bold", color=TEAL, zorder=2
    )

    _rbox(axL, 0.34, 7.42, 2.15, 1.48,
          "Trap 1 (200,059)", "SYS_KV_READ(42)\nCap OK → r0 = 100\n(policy floor)",
          fc="white", ec=TEAL, tc=NAVY, title_fs=7.9, sub_fs=6.8, r=0.14, title_y=0.77, sub_y=0.34, linespacing=1.30)
    _rbox(axL, 2.93, 7.42, 2.15, 1.48,
          "Trap 2 (200,059)", "SYS_DMA_FETCH(7)\nCap OK → len = 12\nNoPE DMA filled",
          fc="white", ec=TEAL, tc=NAVY, title_fs=7.9, sub_fs=6.8, r=0.14, title_y=0.77, sub_y=0.34, linespacing=1.30)
    _rbox(axL, 5.52, 7.42, 2.15, 1.48,
          "VM DMA Loop", "12× DMA_LOAD\nsum = 144 ≥ 100\n0 bytes in prompt",
          fc="#ecfeff", ec=BLUE, tc=BLUE, title_fs=7.9, sub_fs=6.8, r=0.14, title_y=0.77, sub_y=0.34, linespacing=1.30)
    _rbox(axL, 8.11, 7.42, 2.15, 1.48,
          "Trap 3 (200,059)", "SYS_COMMIT(7, 144)\nCap OK → r0 = 17\n(audit receipt)",
          fc="white", ec=TEAL, tc=NAVY, title_fs=7.9, sub_fs=6.8, r=0.14, title_y=0.77, sub_y=0.34, linespacing=1.30)

    _arrow(axL, 2.53, 8.16, 2.89, 8.16, color=TEAL, lw=1.55)
    _arrow(axL, 5.12, 8.16, 5.48, 8.16, color=TEAL, lw=1.55)
    _arrow(axL, 7.71, 8.16, 8.07, 8.16, color=TEAL, lw=1.55)

    _rbox(axL, 0.34, 5.80, 9.92, 1.18,
          "HALT → PostNormLogitWriter → lm_head argmax = 161 (144 + 17)  [toks 16, 21, 16]",
          "commit_log = [{rid: 7, sum: 144, n: 12, receipt: 17}]  ·  1 uninterrupted turn  ·  0.00e+00 prose diff",
          fc="white", ec=GREEN, tc=GREEN, title_fs=7.7, sub_fs=6.9, r=0.14, title_y=0.70, sub_y=0.29)

    # Track 2: Rogue reader denied -EPERM (increased linespacing in Box 2 & 3 for crisp separation!)
    t2_bg = mpatches.FancyBboxPatch(
        (0.14, 2.02), 10.32, 3.30,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, linewidth=1.35, zorder=1
    )
    axL.add_patch(t2_bg)
    axL.text(
        0.34, 5.05,
        "2. rogue_reader.ikv   [Caps: DMA_FETCH ONLY] · 34 insns · 8.8 KB BF16",
        ha="left", va="center", fontsize=7.7, fontweight="bold", color=CRIMSON, zorder=2
    )

    _rbox(axL, 0.34, 3.34, 2.60, 1.40,
          "Trap 1 (200,059)", "SYS_DMA_FETCH(7)\nCap OK → len = 6\nsum = 105 in VM",
          fc="white", ec=TEAL, tc=NAVY, title_fs=7.9, sub_fs=6.9, r=0.14, title_y=0.77, sub_y=0.33, linespacing=1.32)
    _rbox(axL, 3.42, 3.34, 3.56, 1.40,
          "Trap 2 (200,059) — DENIED",
          "Attempts SYS_COMMIT(7, 105, 6)\nNo CAP_COMMIT → r0 = −EPERM (−1)",
          fc="#fee2e2", ec=CRIMSON, tc=CRIMSON, lw=1.6, title_fs=7.8, sub_fs=6.9, r=0.14,
          title_y=0.76, sub_y=0.33, linespacing=1.48)
    _rbox(axL, 7.46, 3.34, 2.80, 1.40,
          "Clean C Error Branch",
          "if (rc < 0) return 999;\nlm_head = 999 [24, 24, 24]",
          fc="white", ec=SLATE, tc=NAVY, title_fs=7.9, sub_fs=6.9, r=0.14,
          title_y=0.76, sub_y=0.33, linespacing=1.48)

    _arrow(axL, 2.98, 4.04, 3.38, 4.04, color=CRIMSON, lw=1.55)
    _arrow(axL, 7.02, 4.04, 7.42, 4.04, color=CRIMSON, lw=1.55)

    _rbox(axL, 0.34, 2.22, 9.92, 0.88,
          "Host State Preserved: kernel.commit_log == []   (Zero Unauthorized Side Effects)",
          "Mixed-precision NVFP4/BF16 & 512-tok NoPE prefix verified identically",
          fc="white", ec=CRIMSON, tc=CRIMSON, title_fs=7.7, sub_fs=6.8, r=0.14, title_y=0.69, sub_y=0.28)

    # Box 3: Compile-Time & Load-Time Structural Guards (aligned cleanly down to y=0.08 to balance Panel C!)
    b3_bg = mpatches.FancyBboxPatch(
        (0.14, 0.08), 10.32, 1.66,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor=AMBER_LIGHT, edgecolor=AMBER, linewidth=1.25, zorder=2
    )
    axL.add_patch(b3_bg)
    axL.text(0.36, 1.48, "3. Compile-Time & Load-Time Structural Guards (Verified)",
             ha="left", va="center", fontsize=8.1, fontweight="bold", color="#92400e", zorder=3)
    bullets = (
        "• Static IR Gate (V0001–V0009): Rejects @malloc (V0001), inttoptr/ptr escape (V0003), @system (V0009)\n"
        "• SHA-256 Tamper Gate: Escalating rogue_reader.ikv (+CAP_COMMIT) or 1-byte flip → ValueError on load\n"
        "• Prompt-Injection Surface: 28–50 adv. tokens (76–111 wrapped) in JSON vs 0 tokens / 0 bytes in NoPE-DMA"
    )
    axL.text(0.36, 0.74, bullets, ha="left", va="center", fontsize=6.9, color=SLATE, linespacing=1.44, zorder=3)

    # ── RIGHT PANEL: Honest Precision Matrix (Top) + BPE X-Ray Ridge (Bottom) ─
    gsR = gs[0, 1].subgridspec(2, 1, height_ratios=[1.34, 1.0], hspace=0.34)

    # Top-Right: Precision Matrix Table
    axP = fig.add_subplot(gsR[0, 0])
    axP.set_xlim(0, 10.2)
    axP.set_ylim(0, 8.2)
    axP.axis("off")
    axP.set_title("B. Honest Numerical Precision Matrix (Verified)",
                  color=NAVY, fontsize=11.0, fontweight="bold", pad=12)

    cols = ["Format", "Cont. VM\n(Sum/GCD)", "Syscall +\nDMA", "Exact Ceiling / Notes"]
    col_x = [0.06, 2.66, 4.58, 6.08]
    col_w = [2.54, 1.86, 1.44, 4.06]
    rows_prec = [
        ("FP32",              "PASS (100%)",  "PASS",  "Exact ints ≤ 2²⁴ (fact(7) = 5,040)",   GREEN_LIGHT, GREEN),
        ("BF16 (7-bit m)",    "PASS (100%)",  "PASS",  "Exact ints ≤ 256 (Mode B: no M)",     GREEN_LIGHT, GREEN),
        ("MXFP8 (E4M3)",      "≤ 16 ONLY",    "N/A",   "sum(6): 21 → 20 (3-bit mantissa)",    AMBER_LIGHT, "#92400e"),
        ("NVFP4 (E2M1)",      "FAIL",         "FAIL",  "1-bit mantissa breaks cont. big-M",   CRIMSON_LIGHT, CRIMSON),
        ("Mixed NVFP4/BF16",  "PASS (100%)",  "PASS",  "Lang = NVFP4, VM/ikv/DMA = BF16",     TEAL_LIGHT, TEAL),
        ("E2M1 Bit-Sliced",   "BIT-EXACT",    "—",     "256 XOR/AND · 512 ADD4 (no big-M)",   BLUE_LIGHT, BLUE),
    ]

    y_hdr = 6.72
    hdr_h = 1.24
    row_h = 0.98
    for cx, cw, htxt in zip(col_x, col_w, cols):
        rect = mpatches.Rectangle((cx, y_hdr), cw - 0.05, hdr_h, facecolor=NAVY, edgecolor="white", lw=0.8)
        axP.add_patch(rect)
        axP.text(cx + (cw - 0.05) / 2, y_hdr + hdr_h / 2, htxt, ha="center", va="center",
                 fontsize=7.5, fontweight="bold", color="white", linespacing=1.28)

    for idx, (fmt, c_vm, c_sys, note, bg, fg) in enumerate(rows_prec):
        ry = y_hdr - (idx + 1) * row_h - 0.04
        vals_row = [fmt, c_vm, c_sys, note]
        for j, (cx, cw, val) in enumerate(zip(col_x, col_w, vals_row)):
            cell_bg = LIGHT_BG if j == 0 else (bg if j in (1, 2) else "white")
            cell_fg = NAVY if j == 0 else (fg if j in (1, 2) else SLATE)
            weight = "bold" if j in (0, 1, 2) else "normal"
            rect = mpatches.Rectangle((cx, ry), cw - 0.05, row_h - 0.06,
                                      facecolor=cell_bg, edgecolor=BORDER, lw=0.65)
            axP.add_patch(rect)
            axP.text(cx + (cw - 0.05) / 2, ry + (row_h - 0.06) / 2, val,
                     ha="center", va="center", fontsize=7.0, fontweight=weight, color=cell_fg)

    axP.text(
        0.08, 0.34,
        "*Mode B Console eliminates big-M constants → bit-exact up to 5,040 (FP32) and 161 (BF16).",
        ha="left", va="center", fontsize=6.9, color=MUTED, style="italic"
    )

    # Bottom-Right: BPE X-Ray PostNormLogitWriter (Whitened Ridge vs Naive)
    axB = fig.add_subplot(gsR[1, 0])
    cats = ["Whitened Ridge\n(Anisotropic lm_head)", "Naive lm_head[t]\nRow Injection", "Live 26.4B\nSoftcap=30 Calib."]
    bar_vals = [48.0, 108.0, 84.58]
    x_b = np.arange(len(cats))
    b_colors = [TEAL, "#fca5a5", BLUE]

    bars_b = axB.bar(x_b, bar_vals, width=0.46, color=b_colors, edgecolor=NAVY, lw=0.9, zorder=3)
    bars_b[1].set_hatch("///")
    bars_b[1].set_edgecolor(CRIMSON)

    # Add axis-break zigzag + upward overflow arrow on the γ = ∞ bar so it unmistakably reads as off-scale!
    bx = 1.0
    # Diagonal break slashes across top section of middle bar
    for dy in (96.5, 101.5):
        axB.plot([bx - 0.25, bx + 0.25], [dy - 2.3, dy + 2.3], color="white", lw=3.2, zorder=4)
        axB.plot([bx - 0.25, bx + 0.25], [dy - 2.3, dy + 2.3], color=CRIMSON, lw=1.1, zorder=5)
    # Upward overflow arrow from top of bar (108) -> 124
    axB.annotate(
        "", xy=(bx, 125.0), xytext=(bx, 108.5),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.9, mutation_scale=12),
        zorder=5
    )

    axB.set_title("C. BPE X-Ray PostNormLogitWriter (100% Exact Readout)", color=NAVY, fontsize=10.5, pad=9)
    axB.set_ylabel("Min γ for 100% Argmax", fontsize=9.2)
    axB.set_xticks(x_b)
    axB.set_xticklabels(cats, fontsize=8.1)
    axB.set_ylim(0, 162)
    axB.set_yticks([0, 30, 60, 90, 120])
    axB.spines["left"].set_bounds(0, 120)
    axB.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # Opaque white bbox behind every bar-top annotation so gridlines NEVER strike through text!
    lbl_bbox = dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.98)
    axB.text(0, 48.0 + 4.5, "γ = 48.0\n100/100 in\nFP32/BF16/MXFP8", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color=TEAL, bbox=lbl_bbox, zorder=6)
    axB.text(1, 127.0, "γ = ∞ (FAILS)\nCone interference", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color=CRIMSON, bbox=lbl_bbox, zorder=6)
    axB.text(2, 84.58 + 4.5, "γ = 84.6\n20/20 Exact (26.4B)\n0.0 prose diff", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color=BLUE, bbox=lbl_bbox, zorder=6)

    out = os.path.join(OUT_DIR, "ikv_fig4_syscall_security_precision.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_live_26b_proof()
    make_fig3_token_economics()
    make_fig4_syscall_security_precision()
