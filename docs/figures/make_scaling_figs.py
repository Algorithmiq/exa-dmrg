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

"""Scaling figures of the performance page, in the layout of the release paper.

One figure per series, one row each: the time per sweep with the efficiency at every point
(left) and the sweep by phase (right). The P-cluster figure shows its one- and its
two-dimensional series side by side.

Efficiency, relative to the most efficient point of the series:
  strong scaling   min_m m T(m) / (n T(n))
  weak scaling     min_m T(m) / T(n)               (D^3 grows with n)
  constant memory  R(n) / max_m R(m)                (D^2 grows with n), R = useful
                   operations per unit and second

Reads data/scaling.csv (sweep 3 of every run) and writes SVG files to
docs/public/figures:

    python docs/figures/make_scaling_figs.py [--png DIR]
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "scaling.csv"
OUT = HERE.parent / "public" / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4, S5, S7 = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#4a3aa7",
)
S1_TINT = "#9cc1ec"  # S1 lightened: a part of the matrix-vector product
IDEAL = "#8c8b86"
CORES = 56  # cores of a CPU rank on MareNostrum 5
WIDTH, ROW = 8.6, 3.35  # inches

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 10,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "hatch.linewidth": 1.2,
        "axes.axisbelow": True,
        "svg.fonttype": "path",
        "svg.hashsalt": "scaling",  # the same ids on every run
    }
)

# The sweep by phase: (column, label, colour, hatch)
PARTS = [
    ("matvec compute", "matrix\u2013vector compute", S1, ""),
    ("matvec load imbalance", "matrix\u2013vector load imbalance", S1_TINT, ""),
    ("matvec communication", "matrix\u2013vector communication", S1, "//"),
    ("build (excl. replicated forming)", "forming", S2, ""),
    ("replicated forming", "completion of P, Q, S", S7, ""),
    ("decimate", "decimation", S3, ""),
    ("grow", "renormalization", S4, ""),
    ("predict", "prediction", S5, ""),
    ("other", "other", GRID, ""),
]


def load() -> dict:
    """(series, units) -> row."""
    with open(DATA) as f:
        return {(r["series"], int(r["units"])): r for r in csv.DictReader(f)}


ROWS = load()


def num(r: dict | None, key: str) -> float | None:
    if r is None or not r.get(key):
        return None
    return float(r[key])


def series_units(series: str) -> list[int]:
    return sorted(n for s, n in ROWS if s == series)


def series_d(series: str) -> list[int]:
    return [int(ROWS[(series, n)]["d"]) for n in series_units(series)]


def spaced(d: int) -> str:
    return f"{d:,}".replace(",", " ")


def unit_text(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("s" if n > 1 else "")


def tick_text(n: int, unit: str) -> str:
    """A point on the axis: GPUs, or CPU ranks with their cores."""
    if unit == "rank":
        return f"{unit_text(n, unit)}\n{n * CORES} cores"
    return unit_text(n, unit)


def units_axis(ax, ns: list[int], unit: str) -> None:
    """Log2 axis with a tick at every point of the series."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{n}\n{n * CORES}" if unit == "rank" else str(n) for n in ns])
    if unit == "GPU":
        ax.set_xlabel("GPUs (GH200)")
    else:
        ax.set_xlabel(f"MPI ranks (top) and CPU cores (bottom), {CORES} cores per rank")
    ax.set_xlim(ns[0] / 2**0.4, ns[-1] * 2**0.4)


def plain_log(ax, lo: float, hi: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    steps = (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
    ticks = [v for v in steps if lo <= v <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([str(v) for v in ticks])


def measured(ax, ns, ys, colour=S1, marker="o") -> None:
    ax.plot(ns, ys, color=colour, lw=2, marker=marker, ms=8, mec=SURFACE, mew=2)


def eff_label(ax, n, t, eff, colour=S1, dy=-17) -> None:
    ax.annotate(
        f"{100 * eff:.0f} %",
        (n, t),
        textcoords="offset points",
        xytext=(0, dy),
        ha="center",
        fontsize=8,
        color=colour,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none"},
    )


def note(ax, n, t, text, dy=9) -> None:
    ax.annotate(
        text,
        (n, t),
        textcoords="offset points",
        xytext=(0, dy),
        ha="center",
        fontsize=8,
        color=INK2,
    )


def weak_panel(ax, modes, title, unit="GPU") -> None:
    """Time per sweep at growing D. modes: (series, colour, marker, name); with two
    modes the legend names the D of each."""
    top = 0.0
    handles = []
    many = len(modes) > 1
    ns = series_units(modes[0][0])
    for series, colour, marker, name in modes:
        t = [float(ROWS[(series, n)]["wall"]) for n in ns]
        best = min(t)
        ax.axhline(best, color=colour if many else IDEAL, lw=1.5, ls="--")
        measured(ax, ns, t, colour, marker)
        for n, v in zip(ns, t):
            top = max(top, v)
            eff_label(ax, n, v, best / v, colour, 11 if many and name == "1D" else -17)
        ds = series_d(series)
        label = (
            f"{name}, $D$ = {spaced(ds[0])} to {spaced(ds[-1])}" if many else "measured"
        )
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                lw=2,
                marker=marker,
                ms=7,
                mec=SURFACE,
                mew=1.5,
                label=label,
            )
        )
    ideal = "ideal (shortest time of the series)"
    handles.insert(0, Line2D([], [], color=IDEAL, lw=1.5, ls="--", label=ideal))
    units_axis(ax, ns, unit)
    ax.set_ylim(0, 1.25 * top)
    ax.set_ylabel("time per sweep (s)")
    ax.set_title(title)
    ax.legend(handles=handles, loc="lower right", fontsize=8)


def memory_panel(ax, series, title, unit="GPU") -> None:
    """Time per sweep at D^2 growing with n. The ideal time does the useful operations of
    the point at the best rate per unit of the series."""
    ns = series_units(series)
    t = [float(ROWS[(series, n)]["wall"]) for n in ns]
    work = [float(ROWS[(series, n)]["useful_pflop"]) for n in ns]
    rate = [w / (n * v) for w, n, v in zip(work, ns, t)]
    best = max(rate)
    ax.plot(
        ns,
        [w / (n * best) for w, n in zip(work, ns)],
        color=IDEAL,
        lw=1.5,
        ls="--",
        label="ideal (best rate of useful operations per GPU)",
    )
    measured(ax, ns, t)
    for n, v, r in zip(ns, t, rate):
        eff_label(ax, n, v, r / best)
    units_axis(ax, ns, unit)
    ax.set_ylim(0, 1.25 * max(t))
    ax.set_ylabel("time per sweep (s)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)


def strong_panel(ax, series, title, unit="GPU", legend="upper right") -> None:
    """Time per sweep at fixed D. Ideal proportional to 1/n through the most efficient
    point, speed-up over the smallest point above and efficiency below every point."""
    ns = series_units(series)
    t = [float(ROWS[(series, n)]["wall"]) for n in ns]
    cost = min(n * v for n, v in zip(ns, t))
    ideal = "ideal (∝ 1/n, most efficient point)"
    ax.plot(ns, [cost / n for n in ns], color=IDEAL, lw=1.5, ls="--", label=ideal)
    measured(ax, ns, t)
    for n, v in zip(ns, t):
        if n != ns[0]:
            note(ax, n, v, f"{t[0] / v:.1f}\u00d7")
        eff_label(ax, n, v, cost / (n * v))
    units_axis(ax, ns, unit)
    plain_log(ax, 0.75 * min(*t, cost / ns[-1]), 1.4 * max(t))
    ax.set_ylabel("time per sweep (s, log scale)")
    ax.set_title(title)
    ax.legend(loc=legend, fontsize=8)


def bar(ax, x, r, scale: float, width: float) -> float:
    base = 0.0
    for col, _, colour, hatch in PARTS:
        h = float(r[col]) * scale
        ax.bar(
            x,
            h,
            width,
            bottom=base,
            color=colour,
            edgecolor=SURFACE,
            linewidth=1,
            hatch=hatch,
        )
        base += h
    return base


def rate_text(ax, x, r, scale, unit, fontsize, split=False) -> None:
    """The rate of the matrix-vector products inside their bar: GEMM rate per GPU, or
    the rate per CPU rank."""
    key, name = (
        ("gemm_tf_gpu", "TF/GPU") if unit == "GPU" else ("mv_tf_rank", "TF/rank")
    )
    rate = num(r, key)
    if rate is None:
        return
    mid = float(r["matvec compute"]) * scale / 2
    if split:
        ax.text(
            x, mid, f"{rate:.1f}", ha="center", va="bottom", fontsize=7.5, color=SURFACE
        )
        ax.text(x, mid, name, ha="center", va="top", fontsize=5.5, color=SURFACE)
    else:
        ax.text(
            x,
            mid,
            f"{rate:.1f}\n{name}",
            ha="center",
            va="center",
            fontsize=fontsize,
            color=SURFACE,
        )


def breakdown_panel(ax, series, strong: bool, title, unit="GPU") -> None:
    """The sweep by phase per point: seconds, or unit-hours for strong scaling."""
    ns = series_units(series)
    small = len(ns) > 5
    top = 0.0
    for xi, n in enumerate(ns):
        r = ROWS[(series, n)]
        scale = n / 3600 if strong else 1.0
        total = bar(ax, xi, r, scale, 0.66)
        text = f"{total:.2f} {unit}-h" if strong else f"{total:.0f} s"
        note(ax, xi, total, text, dy=4)
        rate_text(ax, xi, r, scale, unit, 6.5 if small else 7.5, split=small)
        top = max(top, total)
    ax.set_xticks(range(len(ns)))
    if strong:
        labels = [tick_text(n, unit) for n in ns]
    elif small:  # many points: the count and D only, the axis names them
        labels = [f"{n}\n{spaced(d)}" for n, d in zip(ns, series_d(series))]
        ax.set_xlabel(f"{unit}s and $D$")
    else:
        labels = [
            f"{tick_text(n, unit)}\n$D$ = {spaced(d)}"
            for n, d in zip(ns, series_d(series))
        ]
    ax.set_xticklabels(labels, fontsize=9 if strong else 8)
    ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_ylabel(f"{unit}-hours per sweep" if strong else "seconds per sweep")
    ax.set_ylim(0, 1.12 * top)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def breakdown_modes(ax, modes, title) -> None:
    """The sweep by phase, one group of bars per mode: GPUs under each bar, D below,
    the mode under the group."""
    ns = series_units(modes[0][0])
    top = 0.0
    width, sep = 0.74, 0.6
    ticks, labels = [], []
    for k, (series, _, _, name) in enumerate(modes):
        x0 = k * (len(ns) + sep)
        for gi, (n, d) in enumerate(zip(ns, series_d(series))):
            xi = x0 + gi
            r = ROWS[(series, n)]
            total = bar(ax, xi, r, 1.0, width)
            note(ax, xi, total, f"{total:.0f} s", dy=4)
            rate_text(ax, xi, r, 1.0, "GPU", 7.5, split=True)
            top = max(top, total)
            ticks.append(xi)
            labels.append(str(n))
            ax.text(
                xi,
                -0.085,
                spaced(d),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7,
                color=INK2,
            )
        ax.text(
            x0 + (len(ns) - 1) / 2,
            -0.2,
            f"{name}, GPUs and $D$",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color=INK2,
        )
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlim(-0.6, len(modes) * len(ns) + (len(modes) - 1) * sep - 0.4)
    ax.set_ylabel("seconds per sweep")
    ax.set_ylim(0, 1.12 * top)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def row():
    fig, ax = plt.subplots(
        1,
        2,
        figsize=(WIDTH, ROW + 0.75),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.1]},
    )
    fig.get_layout_engine().set(h_pad=0.08, wspace=0.04)
    return fig, ax


def phase_legend(fig) -> None:
    handles = [
        Patch(facecolor=c, edgecolor=SURFACE, hatch=h, label=lab)
        for _, lab, c, h in PARTS
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8)


def save(fig, name: str, png: pathlib.Path | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, transparent=True, metadata={"Date": None})
    # matplotlib ends some path lines with a space, which the whitespace hook removes
    lines = svg.read_text().splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n")
    if png is not None:
        png.mkdir(parents=True, exist_ok=True)
        fig.savefig(png / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"wrote {name}.svg")


def weak(name, series, title, png, unit="GPU") -> None:
    fig, ax = row()
    weak_panel(ax[0], [(series, S1, "o", "")], f"(a) {title}", unit)
    breakdown_panel(ax[1], series, False, "(b) Sweep by phase", unit)
    phase_legend(fig)
    save(fig, name, png)


def strong(name, series, title, png, unit="GPU", legend="upper right") -> None:
    fig, ax = row()
    strong_panel(ax[0], series, f"(a) {title}", unit, legend)
    breakdown_panel(ax[1], series, True, "(b) Sweep by phase", unit)
    phase_legend(fig)
    save(fig, name, png)


def memory(name, series, title, png) -> None:
    fig, ax = row()
    memory_panel(ax[0], series, f"(a) {title}")
    breakdown_panel(ax[1], series, False, "(b) Sweep by phase")
    phase_legend(fig)
    save(fig, name, png)


def pcluster(name, png) -> None:
    fig, ax = row()
    modes = [
        ("pcluster_weak_dav2", S1, "o", "1D"),
        ("pcluster_weak2d12k_dav2", S2, "s", "2D"),
    ]
    weak_panel(ax[0], modes, "(a) P-cluster(114,73), U(1), $D^3 \\propto$ GPUs")
    breakdown_modes(ax[1], modes, "(b) Sweep by phase")
    phase_legend(fig)
    save(fig, name, png)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--png", type=pathlib.Path, help="also write PNG copies here")
    png = parser.parse_args().png
    cube, square = "$D^3 \\propto$", "$D^2 \\propto$"
    weak(
        "fig-scaling-p450-33-weak",
        "cpdie_weak_dav2",
        f"P450(33,31), SU(2), {cube} GPUs",
        png,
    )
    weak(
        "fig-scaling-p450-51-weak",
        "p450_weak_dav2",
        f"P450(51,50), U(1), {cube} GPUs",
        png,
    )
    strong(
        "fig-scaling-p450-51-strong",
        "p450_strong6900_dav2",
        "P450(51,50), U(1), $D$ = 6900",
        png,
    )
    weak(
        "fig-scaling-p450-47-weak",
        "cpdi_weak_dav2",
        f"P450(47,43), SU(2), {cube} GPUs",
        png,
    )
    strong(
        "fig-scaling-p450-47-strong",
        "cpdi_strong9600_dav2",
        "P450(47,43), SU(2), $D$ = 9600",
        png,
    )
    memory(
        "fig-scaling-p450-47-memory",
        "cpdi_memconst_dav2",
        f"P450(47,43), SU(2), {square} GPUs",
        png,
    )
    strong(
        "fig-scaling-femoco-strong",
        "femoco_strong10000_dav2",
        f"FeMoco(113,76), SU(2), $D$ = {spaced(10000)}",
        png,
        legend="lower left",
    )
    pcluster("fig-scaling-pcluster-weak", png)
    weak(
        "fig-scaling-cpu-weak",
        "cpdie_weak_cpu_dist",
        f"P450(33,31), SU(2), CPU, {cube} ranks",
        png,
        unit="rank",
    )
    strong(
        "fig-scaling-cpu-strong",
        "p450_strong2500_cpu_dist",
        "P450(51,50), U(1), CPU, $D$ = 2500",
        png,
        unit="rank",
    )


if __name__ == "__main__":
    main()
