# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Schematic figures for the theory chapters (no engine required).

Generates SVGs in docs/public/figures:
  fig-exponential-wall.svg   FCI dimension 4^K vs K
  fig-superblock.svg         the block-site-site-block superblock at bond b
  fig-sweep.svg              warm-up + sweep schedule over the orbital chain
  fig-growth-step.svg        one growth step: product basis, kept states, projected operators
  fig-chain-blocks.svg       the stored blocks of the chain during a forward and a backward sweep
  fig-bond-memory.svg        the device sets of one bond and the phases they live through
  fig-mpi-davidson.svg       one iteration of the row-distributed Davidson on three ranks

Run:  python docs/figures/make_schematics.py
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

BLUE, ORANGE, AQUA, INK, INK2, GRID = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#0b0b0b",
    "#52514e",
    "#e8e7e3",
)
SAVE = {"bbox_inches": "tight", "transparent": True}
OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "figures"


# ---- 1) The exponential wall -------------------------------------------------------------
def exponential_wall():
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    K = np.arange(2, 61)
    ax.semilogy(K, 4.0**K, color=BLUE, lw=2)
    ax.axhspan(1, 1e10, color=AQUA, alpha=0.12, lw=0)
    ax.text(
        44,
        2e8,
        "FCI feasible\n($\\lesssim 10^{10}$ determinants)",
        fontsize=9,
        color=INK2,
        ha="center",
        va="center",
    )
    for k, label, dy in [
        (18, "CAS(18,18)\nCASCI limit", 40),
        (40, "CAS(40,40)\nDMRG routine", 40),
        (60, "CAS(~60+)\nDMRG + GPUs/MPI", 40),
    ]:
        ax.axvline(k, color=GRID, lw=1)
        ax.annotate(
            label,
            (k, 4.0**k),
            textcoords="offset points",
            xytext=(-6, dy),
            fontsize=8.5,
            color=INK2,
            ha="right",
        )
        ax.plot([k], [4.0**k], "o", ms=6, color=ORANGE, zorder=5)
    ax.set_xlabel("active orbitals $K$", fontsize=10, color=INK)
    ax.set_ylabel("Hilbert-space dimension $4^K$", fontsize=10, color=INK)
    ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig-exponential-wall.svg", **SAVE)
    plt.close(fig)


# ---- 2) The superblock at bond b ---------------------------------------------------------
def superblock():
    fig, ax = plt.subplots(figsize=(8.0, 2.1), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.5)
    ax.axis("off")

    def box(x0, x1, color, label, sub):
        ax.add_patch(
            FancyBboxPatch(
                (x0, 1.0),
                x1 - x0,
                1.2,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                fc=color,
                ec="none",
                alpha=0.24,
            )
        )
        ax.text(
            (x0 + x1) / 2, 1.62, label, fontsize=12, ha="center", va="center", color=INK
        )
        ax.text(
            (x0 + x1) / 2, 0.55, sub, fontsize=9, ha="center", va="center", color=INK2
        )

    box(
        0.2,
        4.6,
        BLUE,
        "$L=\\{0,\\dots,b-1\\}$",
        "renormalized block\n$M_L$ states  ·  RenormBlock",
    )
    box(4.9, 5.9, ORANGE, "$b$", "dot site\n4 states")
    box(6.2, 7.2, ORANGE, "$b{+}1$", "dot site\n4 states")
    box(
        7.5,
        11.8,
        BLUE,
        "$R=\\{b+2,\\dots,K-1\\}$",
        "renormalized block\n$M_R$ states  ·  RenormBlock",
    )
    fig.savefig(OUT / "fig-superblock.svg", **SAVE)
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
            ax.plot(
                [i], [y], "o", ms=9 if on else 6, color=ORANGE if on else INK2, zorder=5
            )
        if b > 0:
            ax.plot(
                [-0.35, b - 0.45],
                [y, y],
                lw=7,
                color=BLUE,
                alpha=0.30,
                solid_capstyle="round",
            )
        if b + 2 < K:
            ax.plot(
                [b + 1.45, K - 0.65],
                [y, y],
                lw=7,
                color=BLUE,
                alpha=0.30,
                solid_capstyle="round",
            )
        ax.text(K + 0.35, y, label, fontsize=9.5, va="center", color=INK)

    chain(3.4, 0, "warm-up: seed the $R$ chain right-to-left")
    ax.add_patch(
        FancyArrowPatch(
            (K - 1.2, 3.05),
            (0.6, 3.05),
            arrowstyle="-|>",
            mutation_scale=13,
            color=INK2,
            lw=1.4,
        )
    )
    chain(2.0, 3, "forward sweep: $b = 0 \\to K{-}2$, grow $L$")
    ax.add_patch(
        FancyArrowPatch(
            (0.6, 1.65),
            (K - 1.2, 1.65),
            arrowstyle="-|>",
            mutation_scale=13,
            color=INK2,
            lw=1.4,
        )
    )
    chain(0.3, 6, "backward sweep: $b = K{-}2 \\to 0$, grow $R$")
    ax.add_patch(
        FancyArrowPatch(
            (K - 1.2, -0.05),
            (0.6, -0.05),
            arrowstyle="-|>",
            mutation_scale=13,
            color=INK2,
            lw=1.4,
        )
    )
    fig.savefig(OUT / "fig-sweep.svg", **SAVE)
    plt.close(fig)


# ---- 4) Device sets of a bond per phase ---------------------------------------------------
def bond_memory():
    """The sets of kBondLiveSets (cpp/include/compop/memory/phase_table.hpp), one row each.

    A row lists (first phase, last phase, mode-dependent) spans. A mode-dependent span is drawn
    hatched: the set leaves the device there when the plan releases or parks it.
    """
    phases = [
        "read\nblocks",
        "form\n$P$, $Q$",
        "complete\n$S$",
        "build\nmatvec",
        "Davidson",
        "decimate",
        "measure",
        "grow",
        "predict",
    ]
    rows = [
        ("cre/des region", BLUE, [(0, 3, False), (4, 8, True)]),
        ("A/B window", BLUE, [(0, 3, False), (4, 8, True)]),
        ("incoming stash", BLUE, [(0, 2, False), (3, 6, True), (7, 7, False)]),
        ("formed $P$, $Q$", ORANGE, [(1, 4, False)]),
        ("sources of $P$, $Q$", ORANGE, [(1, 4, False)]),
        ("matvec operators", ORANGE, [(3, 6, False)]),
        ("matvec vectors", ORANGE, [(3, 6, False)]),
        ("Davidson subspace", ORANGE, [(4, 4, False)]),
        ("executor pool", AQUA, [(1, 8, False)]),
        ("scratch", AQUA, [(0, 3, False), (7, 8, False)]),
        ("dense batches", AQUA, [(5, 5, False), (8, 8, False)]),
        ("grow context", AQUA, [(7, 7, False)]),
        ("outgoing stash", BLUE, [(7, 8, False)]),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    n = len(rows)
    for r, (_, color, spans) in enumerate(rows):
        y = n - 1 - r
        for first, last, dependent in spans:
            ax.barh(
                y,
                last - first + 1 - 0.08,
                left=first + 0.04,
                height=0.62,
                facecolor="none" if dependent else color,
                alpha=0.85,
                hatch="////" if dependent else None,
                edgecolor=color,
                lw=0.8 if dependent else 0,
            )
    ax.set_yticks(range(n))
    ax.set_yticklabels([name for name, _, _ in reversed(rows)], fontsize=9, color=INK)
    ax.set_xticks([i + 0.5 for i in range(len(phases))])
    ax.set_xticklabels(phases, fontsize=8.5, color=INK)
    ax.xaxis.tick_top()
    ax.set_xlim(0, len(phases))
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(length=0)
    for x in range(len(phases) + 1):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(
        handles=[
            Patch(color=BLUE, alpha=0.85, label="stored operators"),
            Patch(color=ORANGE, alpha=0.85, label="solve"),
            Patch(color=AQUA, alpha=0.85, label="forming and growth"),
            Patch(
                facecolor="none",
                hatch="////",
                edgecolor=INK2,
                lw=0.8,
                label="preferred variant only",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
    )
    fig.savefig(OUT / "fig-bond-memory.svg", **SAVE)
    plt.close(fig)


# ---- 5) Row-distributed Davidson ----------------------------------------------------------
def mpi_davidson():
    """Three ranks, four stages: the stored slice of v, the whole v after the all-gather, the
    partial sigma of the rank's terms, the rank's slice of the completed sigma."""
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=200)
    ax.set_xlim(-1.3, 10.6)
    ax.set_ylim(-0.9, 4.3)
    ax.axis("off")
    w, h = 0.55, 0.9  # one slice
    xs = [0.6, 3.4, 6.2, 9.0]
    heads = [
        "slice of $v$",
        "whole $v$",
        "partial $\\sigma^{(r)}$",
        "slice of $\\sigma$",
    ]
    for x, head in zip(xs, heads):
        ax.text(x + w / 2, 4.0, head, ha="center", va="bottom", fontsize=9.5, color=INK)

    def cell(x, y, color, filled=True, alpha=0.85):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h * 0.28,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor=color if filled else "none",
                edgecolor=color,
                alpha=alpha,
                lw=0.9,
            )
        )

    for r in range(3):
        y0 = 2.6 - 1.45 * r
        ax.text(-1.25, y0 + 0.45, f"rank {r}", fontsize=9.5, va="center", color=INK)
        for q in range(3):
            y = y0 + 0.62 - 0.31 * q
            # the stored slice of v: only the rank's own rows
            cell(xs[0], y, colors[q], filled=q == r, alpha=0.85 if q == r else 0.25)
            # the whole v on every rank
            cell(xs[1], y, colors[q])
            # the partial sigma: full length, the rank's own terms
            cell(xs[2], y, colors[r], alpha=0.45)
            # the completed sigma: only the rank's rows
            cell(xs[3], y, INK2, filled=q == r, alpha=0.85 if q == r else 0.25)
        ax.text(
            (xs[1] + xs[2] + w) / 2,
            y0 + 0.45,
            "own terms",
            ha="center",
            va="center",
            fontsize=8,
            color=INK2,
        )
        ax.add_patch(
            FancyArrowPatch(
                (xs[1] + w + 0.12, y0 + 0.25),
                (xs[2] - 0.12, y0 + 0.25),
                arrowstyle="-|>",
                mutation_scale=11,
                color=INK2,
                lw=1.2,
            )
        )
    for x0, x1, label in [
        (xs[0], xs[1], "all-gather"),
        (xs[2], xs[3], "reduce-scatter"),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                (x0 + w + 0.12, -0.55),
                (x1 - 0.12, -0.55),
                arrowstyle="-|>",
                mutation_scale=13,
                color=INK,
                lw=1.4,
            )
        )
        ax.text(
            (x0 + x1 + w) / 2,
            -0.42,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    fig.savefig(OUT / "fig-mpi-davidson.svg", **SAVE)
    plt.close(fig)


# ---- 6) One growth step ------------------------------------------------------------------
def growth_step():
    fig, ax = plt.subplots(figsize=(8.4, 3.5), dpi=200)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def basis(x0, x1, color, label, sub):
        ax.add_patch(
            FancyBboxPatch(
                (x0, 3.5),
                x1 - x0,
                0.9,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                fc=color,
                ec="none",
                alpha=0.24,
            )
        )
        ax.text(
            (x0 + x1) / 2,
            3.95,
            label,
            fontsize=10.5,
            ha="center",
            va="center",
            color=INK,
        )
        ax.text(
            (x0 + x1) / 2, 3.12, sub, fontsize=8.5, ha="center", va="center", color=INK2
        )

    def matrix(xc, side, color, label):
        ax.add_patch(
            plt.Rectangle(
                (xc - side / 2, 1.45 - side / 2),
                side,
                side,
                fc=color,
                ec=color,
                alpha=0.24,
                lw=0,
            )
        )
        ax.add_patch(
            plt.Rectangle(
                (xc - side / 2, 1.45 - side / 2),
                side,
                side,
                fc="none",
                ec=color,
                lw=1.2,
            )
        )
        ax.text(xc, 0.18, label, fontsize=8.5, ha="center", va="center", color=INK2)

    def arrow(x0, x1, y, label):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y),
                (x1, y),
                arrowstyle="-|>",
                mutation_scale=12,
                color=INK2,
                lw=1.3,
            )
        )
        ax.text(
            (x0 + x1) / 2,
            y + 0.33,
            label,
            fontsize=8.5,
            ha="center",
            va="center",
            color=INK2,
        )

    ax.text(0.0, 4.95, "basis", fontsize=9.5, color=INK, ha="left", va="center")
    ax.text(0.0, 2.55, "an operator", fontsize=9.5, color=INK, ha="left", va="center")

    basis(0.1, 2.2, BLUE, "block $L$", "$M$ states")
    basis(2.4, 3.3, ORANGE, "site", "4 states")
    arrow(3.6, 4.7, 3.95, "combine")
    basis(5.0, 8.2, INK2, "$L \\otimes$ site", "$4M$ product states")
    arrow(8.5, 9.9, 3.95, "keep $M$: $C$")
    basis(10.2, 12.3, BLUE, "block $L'$", "$M$ states")

    matrix(1.15, 0.8, BLUE, "$M \\times M$")
    matrix(2.85, 0.32, ORANGE, "$4 \\times 4$")
    arrow(3.6, 4.7, 1.45, "combine")
    matrix(6.6, 1.9, INK2, "$4M \\times 4M$")
    arrow(8.5, 9.9, 1.45, "$C^\\dagger\\, O\\, C$")
    matrix(11.25, 0.8, BLUE, "$M \\times M$")
    fig.savefig(OUT / "fig-growth-step.svg", **SAVE)
    plt.close(fig)


# ---- 7) The stored blocks during a sweep -------------------------------------------------
def chain_blocks():
    K = 8
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=200)
    ax.set_xlim(-4.6, K + 0.2)
    ax.set_ylim(-1.4, 7.9)
    ax.axis("off")
    OLD = "#b9b8b3"

    def square(x, y, fill, edge=None):
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.27, y - 0.17),
                0.54,
                0.34,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                fc=fill,
                ec="none",
            )
        )
        if edge:
            ax.add_patch(
                FancyBboxPatch(
                    (x - 0.33, y - 0.23),
                    0.66,
                    0.46,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    fc="none",
                    ec=edge,
                    lw=1.8,
                )
            )

    def snapshot(y, b, forward, title):
        ax.text(-4.5, y + 0.02, title, fontsize=9.5, va="center", color=INK)
        ax.text(
            -0.75,
            y - 0.62,
            "left blocks",
            fontsize=8.5,
            va="center",
            ha="right",
            color=INK2,
        )
        ax.text(
            -0.75,
            y - 1.14,
            "right blocks",
            fontsize=8.5,
            va="center",
            ha="right",
            color=INK2,
        )
        for i in range(K):
            on = i in (b, b + 1)
            ax.plot(
                [i], [y], "o", ms=9 if on else 6, color=ORANGE if on else INK2, zorder=5
            )
        for k in range(K - 1):  # the left block of the orbitals 0..k
            new = forward and k < b
            edge = INK if k == b - 1 else (ORANGE if forward and k == b else None)
            square(k, y - 0.62, BLUE if new else OLD, edge)
        for k in range(1, K):  # the right block of the orbitals k..K-1
            new = (not forward) and k > b + 1
            edge = (
                INK
                if k == b + 2
                else (ORANGE if (not forward) and k == b + 1 else None)
            )
            square(k, y - 1.14, BLUE if new else OLD, edge)

    snapshot(7.3, 3, True, "forward sweep, bond 3")
    snapshot(4.7, 4, True, "forward sweep, bond 4")
    snapshot(2.1, 4, False, "backward sweep, bond 4")
    for i in range(K):
        ax.text(i, 7.72, str(i), fontsize=8, ha="center", va="center", color=INK2)

    for x, y0, fill, edge, label in [
        (-4.2, -0.3, BLUE, None, "written in this sweep"),
        (1.0, -0.3, OLD, None, "from the previous sweep"),
        (-4.2, -0.95, "none", INK, "read at this bond"),
        (1.0, -0.95, "none", ORANGE, "written at this bond"),
    ]:
        square(x, y0, fill, edge)
        ax.text(x + 0.55, y0, label, fontsize=8.5, va="center", color=INK2)
    fig.savefig(OUT / "fig-chain-blocks.svg", **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    exponential_wall()
    superblock()
    sweep()
    bond_memory()
    mpi_davidson()
    growth_step()
    chain_blocks()
    print("schematics written")
