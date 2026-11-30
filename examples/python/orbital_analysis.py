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

"""Reading an active space with the entanglement diagnostics — and reordering it.

`orbital_entropy()`, `spin_orbital_entropy()` and `mutual_information()` are forwarded from
the engine for two concrete jobs, and this example does both on one system.

1. Which orbitals earn their place in the CAS. The single-orbital entropy S1_p is 0 for an
   orbital that is a plain occupied or virtual spin-orbital pair in every determinant with
   weight, and it grows with how multireference that orbital is. So the S1 profile says
   which orbitals are doing correlation work: a near-zero S1 on an *occupied* orbital means
   it stays doubly occupied and could be frozen into the core, and a near-zero S1 on a
   *virtual* one means it stays empty and could be dropped. Both shrink the active space
   without changing the answer, which is the only reliable way to make a CAS affordable.

2. What order to put them in. DMRG represents a 1D chain: the bond dimension needed at a cut
   is set by the entanglement across that cut, so putting strongly entangled orbitals far
   apart is expensive. The mutual information I_pq is exactly the pairwise entanglement, and
   the standard fix is the fiedler ordering — sort by the second eigenvector of the graph
   Laplacian of I, which minimizes a weighted sum of |p - q| * I_pq. Orbital order is not
   physics: permuting the orbitals leaves the FCI energy invariant, so any improvement at
   fixed `max_bond` is a pure win. This example measures that improvement.

Reordering means permuting `h1e` and `eri` and re-solving. This example does that by hand to show
both orderings side by side; in ordinary use you set `DMRGCI.reorder` and the engine does it for
you, returning every result in your orbital order (`docs/content/docs/pyscf.mdx`).

One caveat, and it is why this example prints the energy check first. All three quantities
describe whatever state the sweep retained, and none of them has a self-check: every
structural bound they satisfy (non-negativity, `S1 <= ln 4`, MI symmetric with zero diagonal)
holds just as well on a wrong state. A trapped or mis-measured run gives a confidently wrong
entanglement picture. The energy-reconstruction invariant is the check that has teeth, so run
it before drawing conclusions from any of this.

`OMP_NUM_THREADS=1` because `get_h1eff()` is not reproducible under threaded BLAS (issue #6).

    OMP_NUM_THREADS=1 .venv/bin/python -u examples/python/orbital_analysis.py --bond 32
    OMP_NUM_THREADS=1 local/dgpu.sh /opt/venv/bin/python -u examples/python/orbital_analysis.py
"""

from __future__ import annotations

import argparse

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf

from exa_dmrg._engine import _import_compop
from exa_dmrg.reorder import (
    ordering_cost as cost,
)
from exa_dmrg.reorder import (
    reorder_integrals as reorder,
)
from exa_dmrg.scf import DMRGCI

# The engine's ordering: what `DMRGCI.reorder` runs.
_core = _import_compop()


def fiedler_order(interaction_matrix):
    return np.asarray(
        _core.fiedler_order(np.ascontiguousarray(interaction_matrix, dtype=float))
    )


def exchange_interaction_matrix(h1e, eri):
    return np.asarray(_core.exchange_interaction_matrix(h1e, eri))


# N2 at 1.6 A: stretched enough that the pi system is genuinely multireference, so the S1
# profile has something to say. At equilibrium almost every S1 is ~0 and the picture is dull.
ATOM, BASIS, NCAS, NELECAS = "N 0 0 0; N 0 0 1.6", "6-31g", 8, 10


def active_space_hamiltonian():
    """RHF -> the CAS integrals, once. Returns everything the engine and the checks need."""
    mol = gto.M(atom=ATOM, basis=BASIS, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    mc.verbose = 0
    h1e, ecore = mc.get_h1eff()
    return (
        mol,
        np.ascontiguousarray(h1e),
        np.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), NCAS)),
        float(ecore),
        mc.nelecas,
    )


def solve(mol, h1e, eri, ecore, nelecas, max_bond, n_sweeps=30, e_conv=1e-9):
    """One DMRG run on a given orbital order. Returns the solver, still holding its MPS."""
    sol = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, n_sweeps=n_sweeps)
    sol.verbose = 0
    energy, token = sol.kernel(h1e, eri, NCAS, nelecas, ecore=ecore)
    return sol, energy, token


def energy_residual(sol, token, h1e, eri, ecore, energy, nelecas):
    """The invariant with teeth: Sum h.gamma + 1/2 Sum g.Gamma + ecore == E.

    Needs no reference wavefunction, so it works at any active-space size — and unlike the
    structural bounds on the entropies, it actually fails when the state is wrong.
    """
    dm1, dm2 = sol.make_rdm12(token, NCAS, nelecas)
    e_rec = (
        np.einsum("pq,pq->", h1e, dm1)
        + 0.5 * np.einsum("pqrs,pqrs->", eri, dm2)
        + ecore
    )
    return abs(e_rec - energy)


# ------------------------------------------------------------------------ Fiedler ordering
#
# The ordering is not redefined here. It is the engine's (`_core.fiedler_order`,
# `_core.exchange_interaction_matrix`) and is what `DMRGCI.reorder` uses, gated against numpy and
# Block2 by `tests/test_orbital_reordering.py` and `examples/compop/reorder_vs_block2.py`.
# An example that carried its own copy would be demonstrating something other than what the
# solver does.
#
# `exchange_interaction_matrix` is the DMRG-free alternative to the measured MI below —
# K_pq = |(pq|qp)|, no state needed, restricted or unrestricted. On this system the measured MI
# is the better order (see the reorder_vs_block2 numbers), which is the point of printing both.

# ------------------------------------------------------------------------------- printing


def bar(value, largest, width=34):
    return "#" * round(width * value / largest) if largest > 0 else ""


def print_s1(sol, nelecas, label):
    """S1 per spatial orbital, next to the natural occupation that explains it."""
    s1 = np.asarray(sol.orbital_entropy(), dtype=float)
    dm1a, dm1b = sol.make_rdm1s(None, NCAS, nelecas)
    occ = np.diag(dm1a) + np.diag(dm1b)
    print(
        "\n  single-orbital entropy S1 (nats, bounded by ln 4 = %.4f) — %s"
        % (np.log(4.0), label)
    )
    print("    orb   occ     S1       ")
    for p in range(NCAS):
        print("    %3d  %5.3f  %6.4f  %s" % (p, occ[p], s1[p], bar(s1[p], s1.max())))
    print("    total S1 = %.4f   (0 would be a single determinant)" % s1.sum())
    quiet = [p for p in range(NCAS) if s1[p] < 0.01]
    if quiet:
        print(
            "    S1 < 0.01 at orbitals %s — near-single-reference, so a CAS without them "
            "would give nearly the same energy%s"
            % (quiet, " (occ ~ 2 -> freeze into the core; occ ~ 0 -> drop)")
        )


def print_mi(mi, label):
    """The MI matrix as a heatmap. Reading it is the point: blocks of mutual dependence are
    what an orbital ordering wants adjacent, and what an active space wants to keep whole.
    """
    mi = np.asarray(mi, dtype=float)
    shades = " .:-=+*#%@"
    top = mi.max()
    print("\n  orbital-pair mutual information I_pq — %s" % label)
    print("       " + "".join("%3d" % p for p in range(NCAS)))
    for p in range(NCAS):
        row = "".join(
            "  "
            + (
                shades[min(int(len(shades) * mi[p, q] / top), len(shades) - 1)]
                if top > 0
                else " "
            )
            for q in range(NCAS)
        )
        print("   %3d %s" % (p, row))
    print(
        '    scale "%s" = 0 .. %.4f   |   sum I_pq*|p-q| = %.3f'
        % (shades.strip() or shades, top, cost(mi))
    )
    flat = [(mi[p, q], p, q) for p in range(NCAS) for q in range(p + 1, NCAS)]
    flat.sort(reverse=True)
    print(
        "    strongest pairs: %s"
        % ", ".join("%d-%d (%.3f)" % (p, q, v) for v, p, q in flat[:4])
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--bond",
        type=int,
        default=16,
        help="max_bond for the ordering comparison. Keep it BELOW the exact "
        "ceiling 4**%d = %d, or both orders are exact and the comparison "
        "is a null." % (NCAS // 2, 4 ** (NCAS // 2)),
    )
    args = ap.parse_args()

    mol, h1e, eri, ecore, nelecas = active_space_hamiltonian()
    ceiling = 4 ** (NCAS // 2)
    print(
        "%s / %s   CAS(%d,%d)   exact-CI ceiling 4**%d = %d"
        % (ATOM, BASIS, sum(nelecas), NCAS, NCAS // 2, ceiling)
    )

    # ---- 1. a converged run, to read the diagnostics off a state worth trusting --------
    print(
        "\n[1] reference solve at the exact ceiling (max_bond = %d), so the entanglement "
        "picture\n    is the true one rather than a truncation artefact" % ceiling
    )
    sol, energy, token = solve(mol, h1e, eri, ecore, nelecas, ceiling)
    resid = energy_residual(sol, token, h1e, eri, ecore, energy, nelecas)
    dw = sol.discarded_weight() or 0.0
    print(
        "    E = %.12f   dw = %.3e   <S^2> = %.6f"
        % (energy, dw, sol.spin_square(token, NCAS, nelecas)[0])
    )
    print(
        "    energy-reconstruction residual = %.2e (tolerance %.2e) -> %s"
        % (resid, max(1e-9, 50 * dw), "OK" if resid < max(1e-9, 50 * dw) else "FAILED")
    )
    print(
        "    ^ this is the check with teeth. Every bound the entropies satisfy below also "
        "holds\n      on a wrong state, so nothing after this means anything without it."
    )

    print_s1(sol, nelecas, "canonical order")
    mi = np.asarray(sol.mutual_information(), dtype=float)
    print_mi(mi, "canonical order")

    # Spin-orbital resolution: same information split by spin. For a closed-shell singlet the
    # alpha and beta halves are identical, which is itself a check — they come from the two
    # separate 1-RDMs, so a difference would mean the spin blocks disagree.
    s1s = np.asarray(sol.spin_orbital_entropy(), dtype=float)
    print(
        "\n  spin-orbital entropy: max |alpha - beta| = %.2e over %d orbitals "
        "(0 expected for a singlet — alpha and beta come from separate RDMs)"
        % (np.abs(s1s[0::2] - s1s[1::2]).max(), NCAS)
    )
    sol.cleanup()

    # ---- 2. the ordering, and whether it buys anything --------------------------------
    order = fiedler_order(mi)
    print("\n[2] Fiedler order from that MI matrix: %s" % order.tolist())
    if order.tolist() in (list(range(NCAS)), list(range(NCAS))[::-1]):
        print(
            "    (identical to the canonical order up to direction — the canonical "
            "orbitals\n     are already well ordered here, so expect no gain)"
        )
    h1e_r, eri_r = reorder(h1e, eri, order)

    # The DMRG-free alternative, for comparison: the same Fiedler algorithm on the exchange
    # integrals instead of on a measured MI. It needs no reference solve at all, which is what
    # makes it usable on an active space too large to probe — the question is only how much
    # ordering quality that costs, and printing both here is how you see it on your system.
    order_k = fiedler_order(exchange_interaction_matrix(h1e, eri))
    h1e_k, eri_k = reorder(h1e, eri, order_k)
    print(
        "    Same algorithm on the exchange integrals K_pq = |(pq|qp)|, no DMRG needed: %s"
        % order_k.tolist()
    )
    print(
        "    judged by the MI above, sum I|p-q|:  canonical %.3f   MI-Fiedler %.3f   "
        "K-Fiedler %.3f" % (cost(mi), cost(mi, order), cost(mi, order_k))
    )
    print(
        "    These are `DMRGCI.reorder = 'fiedler-mi'` and `= 'fiedler'` respectively; "
        "the\n    engine applies the permutation itself and returns every result in your order."
    )

    print(
        "\n    comparing at max_bond = %d, which is BELOW the ceiling so truncation is real:"
        % args.bond
    )
    rows = []
    for label, (h, g) in (
        ("canonical", (h1e, eri)),
        ("MI-Fiedler", (h1e_r, eri_r)),
        ("K-Fiedler", (h1e_k, eri_k)),
    ):
        s, e, _tok = solve(mol, h, g, ecore, nelecas, args.bond)
        d = s.discarded_weight() or 0.0
        c = cost(np.asarray(s.mutual_information(), dtype=float))
        rows.append((label, e, d, s.sweeps_done(), c))
        print(
            "      %-10s E = %.12f   dw = %.3e   sweeps = %2d   sum I|p-q| = %.3f"
            % (label, e, d, s.sweeps_done(), c)
        )
        s.cleanup()

    e_can = rows[0][1]
    for label, e, dw_r, _, c in rows[1:]:
        print(
            "\n    %s - canonical:  dE = %+.3e Ha   dw %.2e -> %.2e   cost %.3f -> %.3f"
            % (label, e - e_can, rows[0][2], dw_r, rows[0][4], c)
        )
    print(
        "    Exact CI is invariant under this permutation, so a NEGATIVE dE is a free "
        "improvement\n    and a positive one means the heuristic misfired on this case — "
        "it is a heuristic,\n    and on a system whose canonical order is already good "
        "there is nothing to win."
    )
    print(
        "\n    Also worth knowing: reordering is one of the untried candidates against the "
        "trapping\n    in issue #5. It changes which fixed point the sweep finds, exactly "
        "as warmup_bond does."
    )


if __name__ == "__main__":
    main()
