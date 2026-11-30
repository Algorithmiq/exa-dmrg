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

"""Validating the orbital-reordering pieces against Block2, one layer at a time.

This is the harness behind `DMRGCI.reorder` (the engine's `_core.fiedler_order` and
`_core.exchange_interaction_matrix`, documented in `docs/content/docs/pyscf.mdx`).
Three things have to be right before an ordering is worth trusting, and they are checked in this
order because each one is only meaningful if the previous one held:

  1. The entanglement measurement.  `orbital_entropy()` and `mutual_information()` are what the
     ordering is computed from. Run both engines at the exact-CI ceiling so they hold the same
     state, then S1, S2 and I_pq must agree to solver precision. If they do not, everything
     downstream is ordering noise. Note the engine has no public two-orbital entropy: we recover
     it as S2_pq = S1_p + S1_q - 2 I_pq, which inverts `session.cpp:203` exactly and therefore
     does test the internal `mi_s2_` rather than restating the MI.

  2. The ordering algorithm.  `fiedler_order` is the second eigenvector of the MI graph
     Laplacian; Block2's `OrbitalOrdering.fiedler` is an independent C++ implementation of the
     same idea. Feed both the same matrix and compare the permutations.

  3. The permutation applied to the integrals.  `numpy.ix_` on `h1e`/`eri` (the convention the
     engine applies: index k reads orbital order[k]) versus Block2's `FCIDUMP.reorder`. A wrong
     convention here (inverse permutation, or transposing only some ERI axes) still gives a
     valid Hamiltonian on a valid orbital set — it just is not the one the ordering asked for,
     and the energy at finite M is then wrong for no visible reason.

Then the question that decides which mode to use: does the cheap surrogate — the
exchange-integral interaction matrix, Block2's `orbital_reordering` cost, computable with no
DMRG at all — pick the same order as the true MI from a converged run? That is what
`reorder='fiedler'` buys over `reorder='fiedler-mi'`: it skips the probe sweep, which for a
large active space is the whole cost of reordering.

Both engines get byte-identical integrals, built once under `OMP_NUM_THREADS=1` because
`get_h1eff()` is not reproducible under threaded BLAS (issue #6). Exits nonzero if any check
in the summary fails.

    OMP_NUM_THREADS=1 local/dgpu.sh /opt/venv/bin/python -u examples/compop/reorder_vs_block2.py
    OMP_NUM_THREADS=1 local/dgpu.sh /opt/venv/bin/python -u examples/compop/reorder_vs_block2.py \
        --system n2-sto3g --trunc 8
"""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf

from exa_dmrg import _core as q

# The functions under test are the engine's, the ones the solver runs, rather than a copy here —
# a harness that validates a copy proves nothing about what ships.
from exa_dmrg.reorder import (
    ordering_cost as cost,
)
from exa_dmrg.reorder import (
    reorder_integrals as reorder,
)


def fiedler_order(interaction_matrix):
    return np.asarray(
        q.fiedler_order(np.ascontiguousarray(interaction_matrix, dtype=float))
    )


def exchange_interaction_matrix(h1e, eri):
    return np.asarray(q.exchange_interaction_matrix(h1e, eri))


# name -> (atom, basis, ncas, nelecas). Both engines run at the exact ceiling 4**(ncas//2), so
# keep ncas small: the point is that the two states are identical, not that they are big.
SYSTEMS = {
    "n2-631g": ("N 0 0 0; N 0 0 1.6", "6-31g", 8, 10),
    "n2-sto3g": ("N 0 0 0; N 0 0 1.6", "sto-3g", 6, 6),
    "h2o-631g": ("O 0 0 0; H 0 0.79 0.61; H 0 -0.79 0.61", "6-31g", 8, 8),
}


# ------------------------------------------------------------------------------- the two engines


def cas_hamiltonian(name):
    atom, basis, ncas, nelecas = SYSTEMS[name]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.verbose = 0
    with lib.with_omp_threads(1):  # issue #6: get_h1eff() is not reproducible threaded
        h1e, ecore = mc.get_h1eff()
        eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    na, nb = mc.nelecas
    return (
        np.ascontiguousarray(h1e),
        np.ascontiguousarray(eri),
        float(ecore),
        na + nb,
        na - nb,
        ncas,
    )


def run_compop(h1e, eri, ecore, nelec, two_sz, max_bond, n_sweeps, warmup, gpu):
    """One compop run; returns (energy, S1, I_pq). Everything is measured off the retained MPS."""
    sol = q.Dmrg(h1e, eri, ecore, nelec, two_sz, gpu=gpu, n_threads=1)
    energy, _ = sol.compute(max_bond, n_sweeps, warmup_bond=warmup, e_conv=1e-12)
    s1 = np.asarray(sol.orbital_entropy(), dtype=float)
    mi = np.asarray(sol.mutual_information(), dtype=float)
    sol.cleanup()
    return float(energy), s1, mi


def run_block2(h1e, eri, ecore, nelec, two_sz, max_bond, n_sweeps, scratch):
    """The same run in Block2 SZ (our engine is SZ-only, so SU2 would not be the same ansatz)."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    n = len(h1e)
    drv = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SZ, n_threads=1)
    drv.initialize_system(n_sites=n, n_elec=nelec, spin=two_sz)
    mpo = drv.get_qc_mpo(h1e=h1e, g2e=eri, ecore=ecore, iprint=0)
    ket = drv.get_random_mps(tag="KET", bond_dim=min(max_bond, 64), nroots=1)
    ramp = max(2, n_sweeps // 3)
    energy = drv.dmrg(
        mpo,
        ket,
        n_sweeps=n_sweeps,
        bond_dims=[min(max_bond, 64)] * ramp + [max_bond] * (n_sweeps - ramp),
        noises=[1e-4] * ramp + [1e-6] * ramp + [0.0] * (n_sweeps - 2 * ramp),
        thrds=[1e-12] * n_sweeps,
        iprint=0,
    )
    s1 = np.asarray(drv.get_orbital_entropies(ket, orb_type=1), dtype=float)
    s2 = np.asarray(drv.get_orbital_entropies(ket, orb_type=2), dtype=float)
    mi = np.asarray(drv.get_orbital_interaction_matrix(ket), dtype=float)
    return float(energy), s1, s2, mi


def block2_fiedler(matrix):
    """Block2's own Fiedler implementation on a given interaction matrix."""
    import block2

    n = len(matrix)
    kmat = block2.VectorDouble(np.asarray(matrix, dtype=float).ravel())
    return np.array(list(block2.OrbitalOrdering.fiedler(n, kmat)), dtype=int)


def block2_reorder_integrals(h1e, eri, ecore, nelec, two_sz, order):
    """Block2's `FCIDUMP.reorder` — the independent implementation of the permutation."""
    import block2

    n = len(h1e)
    fd = block2.FCIDUMP()
    fd.initialize_su2(
        n,
        nelec,
        two_sz,
        1,
        ecore,
        np.ascontiguousarray(h1e).ravel(),
        np.ascontiguousarray(eri).ravel(),
    )
    fd.reorder(block2.VectorUInt16([int(x) for x in order]))
    return (
        np.array(fd.h1e_matrix()).reshape(n, n),
        np.array(fd.g2e_1fold()).reshape(n, n, n, n),
    )


# --------------------------------------------------------------------------------------- report


def verdict(a, b, mi=None, rtol=1e-6):
    """How two orderings compare — and the permutation alone is the wrong question.

    Fiedler fixes the chain only up to direction, so a reversed order is the same ansatz. Less
    obviously, degenerate orbitals (the N2 pi pairs, any symmetry-related set) are interchangeable:
    the two implementations break that tie by whatever their eigensolver happens to return, and the
    resulting permutations differ while describing the same chain. `sum I_pq |p-q|` is what the
    heuristic actually optimizes, so an equal cost at unequal permutation is agreement, not a bug.
    """
    a, b = list(map(int, a)), list(map(int, b))
    if a == b:
        return "identical"
    if a == b[::-1]:
        return "reversed"
    if mi is not None:
        ca, cb = cost(mi, a), cost(mi, b)
        if abs(ca - cb) <= rtol * max(abs(ca), abs(cb)):
            return "equivalent (equal cost, degenerate tie broken differently)"
    return "DIFFERENT"


def print_matrix_diff(label, ours, theirs, mask_diagonal=True):
    d = np.abs(np.asarray(ours) - np.asarray(theirs))
    if mask_diagonal:
        d = d * (1.0 - np.identity(len(d)))
    p, r = np.unravel_index(int(np.argmax(d)), d.shape)
    print(
        "    %-28s max |diff| = %.3e   at (%d,%d)   scale max|theirs| = %.4f"
        % (label, d.max(), p, r, np.abs(theirs).max())
    )
    return float(d.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", default="n2-631g", choices=sorted(SYSTEMS))
    ap.add_argument("--sweeps", type=int, default=24)
    ap.add_argument(
        "--trunc",
        type=int,
        default=0,
        help="also compare the orderings at this max_bond (0 = skip). Must be below "
        "the exact ceiling or every order gives the same energy.",
    )
    ap.add_argument("--cpu", action="store_true", help="run compop on the CPU path")
    args = ap.parse_args()

    h1e, eri, ecore, nelec, two_sz, ncas = cas_hamiltonian(args.system)
    ceiling = 4 ** (ncas // 2)
    atom, basis, _, _ = SYSTEMS[args.system]
    print(
        "%s / %s   CAS(%de, %do)   2Sz = %d   exact-CI ceiling 4**%d = %d"
        % (atom, basis, nelec, ncas, two_sz, ncas // 2, ceiling)
    )
    print(
        "integrals built once under OMP_NUM_THREADS=1 (issue #6) and handed to both engines byte-identically"
    )

    scratch = tempfile.mkdtemp(prefix="b2-reorder-")
    warmup = max(16, ceiling // 8)

    # ---- 0. same Hamiltonian, same ansatz, same M -> the two states must coincide -----------
    print(
        "\n[0] Both engines at the exact ceiling M = %d, so both are FCI and the states are "
        "the same.\n    Everything below is a gate only if this line is ~0." % ceiling
    )
    e_q, s1_q, mi_q = run_compop(
        h1e, eri, ecore, nelec, two_sz, ceiling, args.sweeps, warmup, not args.cpu
    )
    e_b, s1_b, s2_b, mi_b = run_block2(
        h1e, eri, ecore, nelec, two_sz, ceiling, args.sweeps, scratch
    )
    print("    E(compop)   = %.12f" % e_q)
    print("    E(block2) = %.12f" % e_b)
    print("    dE        = %+.3e" % (e_q - e_b))
    same_state = abs(e_q - e_b) < 1e-9
    if not same_state:
        print(
            "    *** the two engines are not on the same state. At the exact ceiling both are "
            "variational\n        over the full CI space, so a positive dE means compop settled "
            "on a non-global fixed point\n        (issue #5) — Block2 escapes it with its "
            "perturbative noise term, and `noise=` is ours. Sections [1]\n        and [3] below then "
            "measure that gap, not the correctness of the entropy code, and are\n        not "
            "gates. Pick a cell where this line is ~0 before reading them."
        )

    # ---- 1. the entanglement measurement ----------------------------------------------------
    print("\n[1] Entanglement measured off that state")
    print("    orb    S1(compop)    S1(block2)     diff")
    for p in range(ncas):
        print(
            "    %3d   %9.6f   %9.6f   %+9.2e"
            % (p, s1_q[p], s1_b[p], s1_q[p] - s1_b[p])
        )
    print("    ---")
    d_s1 = float(np.abs(s1_q - s1_b).max())
    print(
        "    %-28s max |diff| = %.3e   (sum S1: compop %.6f  block2 %.6f)"
        % ("single-orbital entropy S1", d_s1, s1_q.sum(), s1_b.sum())
    )
    # S2 from ours by inverting I_pq = 0.5 (S1p + S1q - S2pq); recovers the engine's mi_s2_.
    s2_q = s1_q[:, None] + s1_q[None, :] - 2.0 * mi_q
    d_s2 = print_matrix_diff("two-orbital entropy S2", s2_q, s2_b)
    d_mi = print_matrix_diff("mutual information I_pq", mi_q, mi_b)
    print(
        "    sum I|p-q| in canonical order: compop %.6f   block2 %.6f"
        % (cost(mi_q), cost(mi_b))
    )

    # ---- 2. the ordering algorithm ----------------------------------------------------------
    print(
        "\n[2] Fiedler ordering — our Laplacian eigenvector vs Block2 OrbitalOrdering.fiedler"
    )
    orders = {
        "ours   on compop MI  ": fiedler_order(mi_q),
        "block2 on compop MI  ": block2_fiedler(mi_q),
        "ours   on block2 MI": fiedler_order(mi_b),
        "block2 on block2 MI": block2_fiedler(mi_b),
    }
    ref = orders["ours   on compop MI  "]
    for label, o in orders.items():
        print(
            "    %-20s %-32s sum I|p-q| = %.6f   %s"
            % (label, str(list(map(int, o))), cost(mi_q, o), verdict(o, ref, mi_q))
        )
    # The permutations may legitimately differ (degenerate orbitals); the cost may not.
    d_order = max(abs(cost(mi_q, o) - cost(mi_q, ref)) for o in orders.values()) / max(
        cost(mi_q, ref), 1e-30
    )

    # ---- 3. the permutation applied to the integrals ----------------------------------------
    print(
        "\n[3] Reordered integrals — numpy.ix_ vs Block2 FCIDUMP.reorder, same permutation"
    )
    h_ours, g_ours = reorder(h1e, eri, ref)
    h_b2, g_b2 = block2_reorder_integrals(h1e, eri, ecore, nelec, two_sz, ref)
    d_int = max(np.abs(h_ours - h_b2).max(), np.abs(g_ours - g_b2).max())
    print("    h1e  max |diff| = %.3e" % np.abs(h_ours - h_b2).max())
    print("    eri  max |diff| = %.3e" % np.abs(g_ours - g_b2).max())
    e_qr, s1_qr, mi_qr = run_compop(
        h_ours, g_ours, ecore, nelec, two_sz, ceiling, args.sweeps, warmup, not args.cpu
    )
    inv = np.argsort(ref)
    print(
        "    E(compop, reordered) - E(compop, canonical) = %+.3e   "
        "(exact CI is permutation-invariant, so this must be ~0)" % (e_qr - e_q)
    )
    print(
        "    S1 pulled back through the inverse permutation: max |diff| = %.3e"
        % np.abs(s1_qr[inv] - s1_q).max()
    )
    print(
        "    I_pq pulled back:                            max |diff| = %.3e"
        % np.abs(mi_qr[np.ix_(inv, inv)] - mi_q).max()
    )
    print(
        "    ^ the pull-back is what DMRGCI will have to do to every RDM and entropy it "
        "returns — a CASSCF gradient built in the permuted order is silently wrong."
    )

    # ---- 4. the point: does the DMRG-free surrogate pick the same order? --------------------
    print(
        "\n[4] Approximated MI — the exchange matrix K_pq = |(pq|qp)|, no DMRG required"
    )
    import block2

    fd = block2.FCIDUMP()
    fd.initialize_su2(
        ncas,
        nelec,
        two_sz,
        1,
        ecore,
        np.ascontiguousarray(h1e).ravel(),
        np.ascontiguousarray(eri).ravel(),
    )
    kmat_ours = exchange_interaction_matrix(h1e, eri)
    kmat_b2 = np.array(fd.abs_exchange_matrix()).reshape(ncas, ncas)
    print(
        "    K vs Block2 abs_exchange_matrix: max |diff| = %.3e   (the 1e-7*|h1e| tie-break "
        "is ours)" % np.abs(kmat_ours - np.abs(h1e) * 1e-7 - kmat_b2).max()
    )
    o_approx = fiedler_order(kmat_ours)
    o_approx_b2 = block2_fiedler(kmat_ours)
    print("    order from K, ours     = %s" % list(map(int, o_approx)))
    print(
        "    order from K, block2   = %s   %s"
        % (list(map(int, o_approx_b2)), verdict(o_approx_b2, o_approx, mi_q))
    )
    print("    order from the true MI = %s" % list(map(int, ref)))
    print("    surrogate vs true MI: %s" % verdict(o_approx, ref, mi_q))
    print(
        "\n    Judged by the true MI, which is the only fair yardstick — sum I_pq|p-q|:"
    )
    for label, o in (
        ("canonical", np.arange(ncas)),
        ("true-MI Fiedler", ref),
        ("surrogate Fiedler", o_approx),
        ("surrogate, block2", o_approx_b2),
    ):
        c = cost(mi_q, o)
        print(
            "      %-18s %.6f   (%+.2f%% vs canonical)"
            % (label, c, 100.0 * (c / cost(mi_q) - 1.0))
        )
    gap = cost(mi_q, o_approx) - cost(mi_q, ref)
    print(
        "      surrogate - true-MI = %+.6f (%+.2f%%). The surrogate is free (no probe sweep); "
        "the\n      true MI costs a full DMRG at the probe bond dimension. That gap is what "
        "the probe\n      buys, and whether it is worth paying is an open decision."
        % (gap, 100.0 * gap / max(cost(mi_q, ref), 1e-30))
    )

    # ---- 5. optional: does any of it buy energy at finite M? --------------------------------
    if args.trunc:
        print(
            "\n[5] At max_bond = %d (below the ceiling, so truncation is real)"
            % args.trunc
        )
        w = max(8, args.trunc // 8)
        rows = []
        for label, o in (
            ("canonical", np.arange(ncas)),
            ("true-MI Fiedler", ref),
            ("surrogate Fiedler", o_approx),
        ):
            hh, gg = reorder(h1e, eri, o)
            e_t, _, _mi_t = run_compop(
                hh, gg, ecore, nelec, two_sz, args.trunc, args.sweeps, w, not args.cpu
            )
            rows.append((label, e_t))
            print(
                "      %-18s E = %.12f   dE vs canonical = %+.3e"
                % (label, e_t, e_t - rows[0][1])
            )
        print(
            "      Exact CI is invariant under all three, so a negative dE is a free "
            "improvement.\n      A positive one means the heuristic misfired on this case; it "
            "is a heuristic."
        )

    # ---- summary -----------------------------------------------------------------------------
    # Tolerances: the integrals and the ordering are pure index algebra and must be exact. The
    # entropies are not — both engines converge the energy to ~1e-13, but the energy is
    # variational (second order in the state error) while an entropy is first order, so a
    # state error of ~1e-6 shows as 1e-13 in E and ~1e-7 in S1. 1e-5 is loose enough to be a
    # convergence-independent gate and tight enough that a real convention bug (a factor of 2,
    # log vs log2, a transposed pair index) cannot hide under it.
    print("\n[summary]  (a gate only if [0] said the states coincide)")
    checks = [
        ("same state at the ceiling", abs(e_q - e_b), 1e-9),
        ("S1   compop vs block2", d_s1, 1e-5),
        ("S2   compop vs block2", d_s2, 1e-5),
        ("I_pq compop vs block2", d_mi, 1e-5),
        ("Fiedler cost, relative spread over 4 implementations/inputs", d_order, 1e-6),
        ("reordered integrals, numpy.ix_ vs FCIDUMP.reorder", d_int, 0.0),
        ("energy invariance under the permutation", abs(e_qr - e_q), 1e-9),
    ]
    ok = True
    for label, value, tol in checks:
        good = value <= tol
        ok = ok and good
        print(
            "    %-56s %.3e  <= %.0e   %s"
            % (label, value, tol, "ok" if good else "FAILED")
        )
    print("    -> %s" % ("all checks pass" if ok else "SOMETHING FAILED — see above"))

    print("\nblock2 scratch: %s" % scratch)
    return 0 if ok else 1


if __name__ == "__main__":
    if "OMP_NUM_THREADS" not in os.environ:
        print(
            "warning: OMP_NUM_THREADS unset — set it to 1 for reproducible integrals (issue #6)"
        )
    raise SystemExit(main())
