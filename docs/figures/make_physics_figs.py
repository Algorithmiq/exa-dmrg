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

"""Physics figures for the theory chapters — real calculations, no schematics.

Generates SVGs in docs/public/figures:
  fig-h2-schmidt.svg        H2/STO-3G dissociation: exact Schmidt weights of the
                            sigma_g | sigma_u bipartition (2x2 CI, pyscf integrals)
  fig-schmidt-spectrum.svg  H6 chain: exact Schmidt spectrum at the middle bond,
                            near-equilibrium vs stretched (400-det sector CI)
  fig-convergence.svg       H2O/6-31G engine runs: per-sweep energy for several M
  fig-extrapolation.svg     the same runs: E vs discarded weight, linear DW -> 0 fit

Run (devcontainer, engine on PYTHONPATH for the last two):
  PYTHONPATH=<build directory> python docs/figures/make_physics_figs.py
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e8e7e3"
SAVE = {"bbox_inches": "tight", "transparent": True}
OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "figures"


def style(ax):
    ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)


# ---- 1) H2 dissociation: Schmidt weights of the sigma_g | sigma_u bipartition -------------
def h2_schmidt():
    """Minimal-basis H2: |Psi> = cos(t)|sg^2> + sin(t)|su^2>. In the orbital bipartition
    (site sg | site su) the occupation tensor is diagonal -> Schmidt weights cos^2, sin^2.
    The mixing angle comes from the exact 2x2 CI in the MO basis (pyscf integrals).
    """
    from pyscf import ao2mo, gto, scf

    rs = np.linspace(0.5, 3.4, 30)
    w = []
    for r in rs:
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        h = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
        eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), 2)
        # CI in {|sg^2>, |su^2>}: diagonal = 2h_ii + (ii|ii); coupling = (01|01).
        e0 = 2 * h[0, 0] + eri[0, 0, 0, 0]
        e1 = 2 * h[1, 1] + eri[1, 1, 1, 1]
        c = eri[0, 1, 0, 1]
        _, v = np.linalg.eigh(np.array([[e0, c], [c, e1]]))
        w.append(sorted(v[:, 0] ** 2, reverse=True))
    w = np.array(w)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    ax.plot(rs, w[:, 0], color=BLUE, lw=2, label=r"$w_1$ (dominant configuration)")
    ax.plot(rs, w[:, 1], color=ORANGE, lw=2, label=r"$w_2$")
    ax.axhline(0.5, color=GRID, lw=1)
    ax.annotate(
        "single reference:\none Schmidt state suffices",
        (0.55, 0.80),
        fontsize=9,
        color=INK2,
    )
    ax.annotate(
        "dissociation: maximally\nentangled pair, $w_1 = w_2 = \\frac{1}{2}$",
        (2.25, 0.80),
        fontsize=9,
        color=INK2,
    )
    ax.set_xlabel("H-H distance (Å)", fontsize=10, color=INK)
    ax.set_ylabel(
        "Schmidt weights of $\\sigma_g \\,|\\, \\sigma_u$", fontsize=10, color=INK
    )
    ax.set_ylim(-0.04, 1.04)
    style(ax)
    ax.legend(loc="center left", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig-h2-schmidt.svg", **SAVE)
    plt.close(fig)


# ---- 2) H6 chain: exact Schmidt spectrum at the middle bond -------------------------------
def h6_schmidt_spectrum():
    """Exact ground state of an H6 chain (STO-3G, symmetrically orthogonalized local basis),
    built directly in the (N = 6, Sz = 0) determinant sector with SITE-MAJOR spin-orbital
    ordering (bit p = 2*orbital + spin). In that ordering the left|right orbital bipartition
    is a contiguous bit split, so the ground vector reshapes sign-free into the 64 x 64
    coefficient matrix whose SVD is the Schmidt spectrum. 400 determinants -- seconds.
    """
    from pyscf import ao2mo, gto

    def spectrum(r):
        mol = gto.M(
            atom=[("H", (0, 0, i * r)) for i in range(6)], basis="sto-3g", verbose=0
        )
        sao = mol.intor("int1e_ovlp")
        ev, U = np.linalg.eigh(sao)
        X = U @ np.diag(ev**-0.5) @ U.T  # Loewdin orthogonalization (local basis)
        h = X.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ X
        eri = ao2mo.restore(1, ao2mo.kernel(mol, X), 6)

        nso = 12

        def so(i, s_):
            # site-major: orbital-0 alpha, orbital-0 beta, orbital-1 alpha, ...
            return 2 * i + s_

        dets = [
            d
            for d in range(1 << nso)
            if d.bit_count() == 6 and sum((d >> p) & 1 for p in range(0, nso, 2)) == 3
        ]
        idx = {d: i for i, d in enumerate(dets)}

        def apply_ops(d, ops):
            """Apply a normal-ordered op string (rightmost first). ops: (spin-orbital, dagger)."""
            sgn = 1
            for p, dag in ops:
                occ = (d >> p) & 1
                if dag == (occ == 1):
                    return None  # create on occupied / annihilate on empty
                # JW string below p
                sgn *= 1 - 2 * ((d & ((1 << p) - 1)).bit_count() & 1)
                d ^= 1 << p
            return d, sgn

        n = len(dets)
        H = np.zeros((n, n))
        for i in range(6):
            for j in range(6):
                if abs(h[i, j]) > 1e-12:
                    for s_ in range(2):
                        for d in dets:
                            r_ = apply_ops(d, [(so(j, s_), False), (so(i, s_), True)])
                            if r_:
                                H[idx[r_[0]], idx[d]] += h[i, j] * r_[1]
                for k in range(6):
                    for l in range(6):  # noqa: E741 -- ijkl are the chemistry indices
                        v = eri[i, j, k, l]
                        if abs(v) < 1e-12:
                            continue
                        for s_ in range(2):
                            for t_ in range(2):
                                # 1/2 (ij|kl) a+_{i s} a+_{k t} a_{l t} a_{j s}
                                ops = [
                                    (so(j, s_), False),
                                    (so(l, t_), False),
                                    (so(k, t_), True),
                                    (so(i, s_), True),
                                ]
                                for d in dets:
                                    r_ = apply_ops(d, ops)
                                    if r_:
                                        H[idx[r_[0]], idx[d]] += 0.5 * v * r_[1]
        _w, v = np.linalg.eigh(H)
        psi = np.zeros(1 << nso)
        for d, c in zip(dets, v[:, 0]):
            psi[d] = c
        # Bit split: low 6 bits = orbitals 0-2 (left), high 6 bits = orbitals 3-5 (right).
        C = psi.reshape(1 << 6, 1 << 6, order="F")  # d = left + (right << 6)
        sv = np.linalg.svd(C, compute_uv=False)
        return np.sort(sv**2)[::-1]

    w_eq, w_st = spectrum(0.9), spectrum(1.8)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    n = 40
    ax.semilogy(
        range(1, n + 1),
        np.maximum(w_eq[:n], 1e-17),
        "o-",
        ms=4,
        lw=1.2,
        color=BLUE,
        label="near equilibrium (r = 0.9 Å)",
    )
    ax.semilogy(
        range(1, n + 1),
        np.maximum(w_st[:n], 1e-17),
        "s-",
        ms=4,
        lw=1.2,
        color=ORANGE,
        label="stretched (r = 1.8 Å)",
    )
    ax.axhline(1e-8, color=GRID, lw=1)
    nk_eq, nk_st = int((w_eq > 1e-8).sum()), int((w_st > 1e-8).sum())
    ax.annotate(
        f"states above $10^{{-8}}$: {nk_eq} (equilibrium) vs {nk_st} (stretched)\n"
        "stretched: charge fluctuations freeze out — the plateaus\n"
        "are the surviving (degenerate) spin multiplets",
        (2.5, 1.2e-10),
        fontsize=8.5,
        color=INK2,
    )
    ax.set_xlabel(
        "Schmidt state index (middle bond of the H$_6$ chain)", fontsize=10, color=INK
    )
    ax.set_ylabel("density-matrix eigenvalue $w_\\alpha$", fontsize=10, color=INK)
    ax.set_ylim(1e-12, 3)
    style(ax)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig-schmidt-spectrum.svg", **SAVE)
    plt.close(fig)


# ---- 3+4) Engine runs: sweep convergence and DW extrapolation -----------------------------
def engine_figs():
    """N2/STO-3G engine runs. The per-sweep energies come from ONE run per bond dimension:
    the engine prints a per-sweep summary at profiling=1, captured by redirecting stderr
    around compute() and parsed for the Energy lines (no per-sweep restart runs).
    """
    import os
    import re
    import tempfile

    from pyscf import ao2mo, gto, scf

    from gpu_dmrg import _core as q

    # H2O/6-31G (13 orbitals): the classic benign QC-DMRG demonstration system — monotone,
    # smooth convergence in M (N2 at low M is bimodal/sticky and would muddy the picture).
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0
    )
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2 = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    ecore = float(mol.energy_nuc())

    def run_capture(M, sweeps):
        """One engine run; returns the per-sweep energies parsed from the profiling summary."""
        drv = q.Dmrg(
            h1,
            g2,
            ecore,
            mol.nelectron,
            0,
            gpu=True,
            ooc=False,
            n_threads=4,
            profiling=1,
        )
        with tempfile.TemporaryFile(mode="w+") as f:
            old = os.dup(2)
            os.dup2(f.fileno(), 2)
            try:
                e, dw = drv.compute(M, sweeps)
            finally:
                os.dup2(old, 2)
                os.close(old)
            f.seek(0)
            txt = f.read()
        drv.cleanup()
        es = [float(m) for m in re.findall(r"Energy\s+(-?\d+\.\d+) Ha", txt)]
        return es, e, dw

    Ms = [25, 50, 100]
    sweeps = 10
    curves = {M: run_capture(M, sweeps)[0] for M in Ms}

    # DW ladder from one retained state (the production extrapolation workflow).
    drv = q.Dmrg(
        h1, g2, ecore, mol.nelectron, 0, gpu=True, ooc=False, n_threads=4, profiling=0
    )
    e0, dw0 = drv.compute(150, 12, e_conv=1e-10)
    pts = [(150, e0, dw0)]
    for M in [100, 75, 50, 35, 25]:
        e_i, dw_i = drv.project(M, 6, e_conv=1e-10)
        pts.append((M, e_i, dw_i))
    drv.cleanup()

    e_ref = min(*(min(v) for v in curves.values()), *(p_[1] for p_ in pts)) - 1e-9
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    for M, color in zip(Ms, [YELLOW, ORANGE, BLUE]):
        es = np.array(curves[M])
        ax.semilogy(
            range(1, len(es) + 1),
            es - e_ref,
            "o-",
            ms=4,
            lw=1.4,
            color=color,
            label=f"M = {M}",
        )
    ax.set_xlabel("sweep", fontsize=10, color=INK)
    ax.set_ylabel("$E - E_{best}$  (Ha)", fontsize=10, color=INK)
    style(ax)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig-convergence.svg", **SAVE)
    plt.close(fig)

    dws = np.array([p_[2] for p_ in pts])
    es = np.array([p_[1] for p_ in pts])
    k, e_extrap = np.polyfit(dws, es, 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    xs = np.linspace(0, dws.max() * 1.06, 100)
    ax.plot(xs, k * xs, "--", lw=1.4, color=INK2, label="linear fit")
    ax.plot(dws, es - e_extrap, "o", ms=6, color=BLUE, label="DMRG energies")
    for M, e_i, dw_i in pts:
        ax.annotate(
            f"M={M}",
            (dw_i, e_i - e_extrap),
            textcoords="offset points",
            xytext=(6, -11),
            fontsize=8,
            color=INK2,
        )
    ax.plot([0], [0], "*", ms=15, color=ORANGE, label="$E(DW \\to 0)$")
    ax.set_xlabel("discarded weight", fontsize=10, color=INK)
    ax.set_ylabel("$E - E_{extrap}$  (Ha)", fontsize=10, color=INK)
    style(ax)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig-extrapolation.svg", **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    h2_schmidt()
    print("fig-h2-schmidt.svg written")
    h6_schmidt_spectrum()
    print("fig-schmidt-spectrum.svg written")
    engine_figs()
    print("fig-convergence.svg / fig-extrapolation.svg written")
