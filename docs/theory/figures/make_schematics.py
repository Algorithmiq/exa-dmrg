"""Schematic figures for the theory chapters (no engine required).

Generates SVGs next to this script:
  fig-exponential-wall.svg   FCI dimension 4^K vs K
  fig-superblock.svg         the block-site-site-block superblock at bond b
  fig-sweep.svg              warm-up + sweep schedule over the orbital chain

Run:  python make_schematics.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e8e7e3"
SAVE = dict(bbox_inches="tight", transparent=True)


# ---- 1) The exponential wall -------------------------------------------------------------
def exponential_wall():
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    K = np.arange(2, 61)
    ax.semilogy(K, 4.0**K, color=BLUE, lw=2)
    ax.axhspan(1, 1e10, color=AQUA, alpha=0.12, lw=0)
    ax.text(44, 2e8, "FCI feasible\n($\\lesssim 10^{10}$ determinants)", fontsize=9,
            color=INK2, ha="center", va="center")
    for k, label, dy in [(18, "CAS(18,18)\nCASCI limit", 40), (40, "CAS(40,40)\nDMRG routine", 40),
                         (60, "CAS(~60+)\nDMRG + GPUs/MPI", 40)]:
        ax.axvline(k, color=GRID, lw=1)
        ax.annotate(label, (k, 4.0**k), textcoords="offset points", xytext=(-6, dy),
                    fontsize=8.5, color=INK2, ha="right")
        ax.plot([k], [4.0**k], "o", ms=6, color=ORANGE, zorder=5)
    ax.set_xlabel("active orbitals $K$", fontsize=10, color=INK)
    ax.set_ylabel("Hilbert-space dimension $4^K$", fontsize=10, color=INK)
    ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig("fig-exponential-wall.svg", **SAVE)
    plt.close(fig)


# ---- 2) The superblock at bond b ---------------------------------------------------------
def superblock():
    fig, ax = plt.subplots(figsize=(8.0, 2.1), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.5)
    ax.axis("off")

    def box(x0, x1, color, label, sub):
        ax.add_patch(FancyBboxPatch((x0, 1.0), x1 - x0, 1.2,
                                    boxstyle="round,pad=0.06,rounding_size=0.14",
                                    fc=color, ec="none", alpha=0.24))
        ax.text((x0 + x1) / 2, 1.62, label, fontsize=12, ha="center", va="center", color=INK)
        ax.text((x0 + x1) / 2, 0.55, sub, fontsize=9, ha="center", va="center", color=INK2)

    box(0.2, 4.6, BLUE, "$L=\\{0,\\dots,b-1\\}$", "renormalized block\n$M_L$ states  ·  RenormBlock")
    box(4.9, 5.9, ORANGE, "$b$", "dot site\n4 states")
    box(6.2, 7.2, ORANGE, "$b{+}1$", "dot site\n4 states")
    box(7.5, 11.8, BLUE, "$R=\\{b+2,\\dots,K-1\\}$", "renormalized block\n$M_R$ states  ·  RenormBlock")
    fig.savefig("fig-superblock.svg", **SAVE)
    plt.close(fig)


# ---- 3) Warm-up + sweeps -----------------------------------------------------------------
def sweep():
    K = 10
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    ax.set_xlim(-0.8, K + 1.2)
    ax.set_ylim(-0.6, 4.1)
    ax.axis("off")

    def chain(y, b, label):
        # orbital dots; the active bond (b, b+1) highlighted, blocks shaded
        for i in range(K):
            on = i in (b, b + 1)
            ax.plot([i], [y], "o", ms=9 if on else 6,
                    color=ORANGE if on else INK2, zorder=5)
        if b > 0:
            ax.plot([-0.35, b - 0.45], [y, y], lw=7, color=BLUE, alpha=0.30,
                    solid_capstyle="round")
        if b + 2 < K:
            ax.plot([b + 1.45, K - 0.65], [y, y], lw=7, color=BLUE, alpha=0.30,
                    solid_capstyle="round")
        ax.text(K + 0.35, y, label, fontsize=9.5, va="center", color=INK)

    chain(3.4, 0, "warm-up: seed the $R$ chain right-to-left")
    ax.add_patch(FancyArrowPatch((K - 1.2, 3.05), (0.6, 3.05), arrowstyle="-|>",
                                 mutation_scale=13, color=INK2, lw=1.4))
    chain(2.0, 3, "forward sweep: $b = 0 \\to K{-}2$, grow $L$")
    ax.add_patch(FancyArrowPatch((0.6, 1.65), (K - 1.2, 1.65), arrowstyle="-|>",
                                 mutation_scale=13, color=INK2, lw=1.4))
    chain(0.3, 6, "backward sweep: $b = K{-}2 \\to 0$, grow $R$")
    ax.add_patch(FancyArrowPatch((K - 1.2, -0.05), (0.6, -0.05), arrowstyle="-|>",
                                 mutation_scale=13, color=INK2, lw=1.4))
    fig.savefig("fig-sweep.svg", **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    exponential_wall()
    superblock()
    sweep()
    print("schematics written")
